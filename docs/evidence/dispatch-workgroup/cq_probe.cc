// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Standalone TT-Metal program; not part of the tt-iree build. Build and run it
// with build_cq_probe.sh next to this file.
//
// Probes three TT-Metal v0.75 command-queue properties on one device:
//  1. Non-blocking EnqueueMeshWorkload on one CQ: do programs on different
//     cores still run one after another (and see the previous program's DRAM
//     writes)?
//  2. Runtime args: changing a program's runtime args after a non-blocking
//     enqueue, then enqueueing it again. Does the first run keep its args?
//  3. Sub-devices: do programs on two sub-devices overlap?
//
// Each program reads a DRAM counter (page 0), spins for `delay` cycles, writes
// {seen counter, its value, marker, slot} to log page 1 + slot, then stores
// its value into the counter.
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/sub_device.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

using namespace tt::tt_metal;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kPage = 64;
constexpr uint32_t kSlots = 64;
constexpr uint32_t kMarker = 0xC0DEu;

constexpr char kKernel[] = R"kernel(
#include <cstdint>
void kernel_main() {
  const uint32_t buf = get_arg_val<uint32_t>(0);
  const uint32_t slot = get_arg_val<uint32_t>(1);
  const uint32_t value = get_arg_val<uint32_t>(2);
  const uint32_t delay = get_arg_val<uint32_t>(3);
  constexpr auto args = TensorAccessorArgs<0>();
  const auto acc = TensorAccessor(args, buf);
  cb_reserve_back(tt::CBIndex::c_0, 2);
  const uint32_t l1 = get_write_ptr(tt::CBIndex::c_0);
  auto counter = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
  auto entry = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + 64);
  noc_async_read_page(0, acc, l1);
  noc_async_read_barrier();
  const uint32_t seen = counter[0];
  auto clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
  const uint32_t t0 = clk[0];
  while (clk[0] - t0 < delay) {}
  entry[0] = seen; entry[1] = value; entry[2] = 0xC0DEu; entry[3] = slot;
  noc_async_write_page(1 + slot, acc, l1 + 64);
  counter[0] = value;
  noc_async_write_page(0, acc, l1);
  noc_async_write_barrier();
}
)kernel";

struct Built {
  Program program;
  KernelHandle kernel;
};

Built build(std::shared_ptr<distributed::MeshBuffer> &buf, CoreCoord core,
            uint32_t slot, uint32_t value, uint32_t delay) {
  Built b{CreateProgram(), 0};
  CreateCircularBuffer(b.program, core,
                       CircularBufferConfig(2 * kPage, {{0, tt::DataFormat::UInt32}})
                           .set_page_size(0, kPage));
  std::vector<uint32_t> ct;
  TensorAccessorArgs(*buf->get_backing_buffer()).append_to(ct);
  b.kernel = CreateKernelFromString(
      b.program, kKernel, core,
      DataMovementConfig{.processor = DataMovementProcessor::RISCV_0,
                         .noc = NOC::RISCV_0_default, .compile_args = ct});
  SetRuntimeArgs(b.program, b.kernel, core,
                 {static_cast<uint32_t>(buf->address()), slot, value, delay});
  return b;
}

std::vector<uint32_t> readAll(distributed::MeshCommandQueue &cq,
                              std::shared_ptr<distributed::MeshBuffer> &buf) {
  std::vector<uint32_t> out;
  distributed::EnqueueReadMeshBuffer(cq, out, buf, true);
  return out;
}

void reset(distributed::MeshCommandQueue &cq,
           std::shared_ptr<distributed::MeshBuffer> &buf) {
  std::vector<uint32_t> zeros((1 + kSlots) * kPage / 4, 0);
  distributed::EnqueueWriteMeshBuffer(cq, buf, zeros, true);
}

struct Entry {
  uint32_t seen, value, marker, slot;
};
Entry entry(const std::vector<uint32_t> &d, uint32_t slot) {
  const uint32_t *p = d.data() + (1 + slot) * kPage / 4;
  return {p[0], p[1], p[2], p[3]};
}

double ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

void enqueueOne(distributed::MeshDevice &mesh, distributed::MeshCommandQueue &cq,
                std::vector<distributed::MeshWorkload> &keep, Program &&p, bool blocking) {
  keep.emplace_back();
  keep.back().add_program(distributed::MeshCoordinateRange(mesh.shape()), std::move(p));
  distributed::EnqueueMeshWorkload(cq, keep.back(), blocking);
}

// 1. Ordering across cores with non-blocking enqueue.
void testOrdering(distributed::MeshDevice &mesh, distributed::MeshCommandQueue &cq,
                  std::shared_ptr<distributed::MeshBuffer> &buf, const char *name,
                  std::vector<CoreCoord> cores, uint32_t n, uint32_t delay) {
  reset(cq, buf);
  std::vector<Built> built;
  for (uint32_t k = 0; k < n; ++k)
    built.push_back(build(buf, cores[k % cores.size()], k, k + 1, delay));
  std::vector<distributed::MeshWorkload> keep;
  keep.reserve(n);
  auto t0 = Clock::now();
  for (uint32_t k = 0; k < n; ++k)
    enqueueOne(mesh, cq, keep, std::move(built[k].program), /*blocking=*/false);
  auto t1 = Clock::now();
  distributed::Finish(cq);
  auto t2 = Clock::now();
  auto d = readAll(cq, buf);
  uint32_t inOrder = 0, overlapped = 0, missing = 0;
  for (uint32_t k = 0; k < n; ++k) {
    Entry e = entry(d, k);
    if (e.marker != kMarker || e.value != k + 1) ++missing;
    else if (e.seen == k) ++inOrder;
    else ++overlapped;
  }
  std::printf("[ordering] %-28s n=%u delay=%u cyc: in-order %u, saw stale counter %u, "
              "missing %u, final counter %u; enqueue calls %.3f ms, until Finish %.3f ms\n",
              name, n, delay, inOrder, overlapped, missing, d[0], ms(t0, t1), ms(t1, t2));
}

// 2. Runtime args changed after a non-blocking enqueue of the same program.
void testRuntimeArgs(distributed::MeshDevice &mesh, distributed::MeshCommandQueue &cq,
                     std::shared_ptr<distributed::MeshBuffer> &buf, uint32_t delay) {
  reset(cq, buf);
  CoreCoord core{0, 0};
  Built b = build(buf, core, 40, 4000, delay);
  distributed::MeshWorkload workload;
  workload.add_program(distributed::MeshCoordinateRange(mesh.shape()), std::move(b.program));
  distributed::EnqueueMeshWorkload(cq, workload, false);
  Program &p = workload.get_programs().begin()->second;
  SetRuntimeArgs(p, b.kernel, core, {static_cast<uint32_t>(buf->address()), 41, 4100, delay});
  distributed::EnqueueMeshWorkload(cq, workload, false);
  // In-place edit through the returned reference, then a third enqueue.
  auto &args = GetRuntimeArgs(p, b.kernel, core);
  args[1] = 42;
  args[2] = 4200;
  distributed::EnqueueMeshWorkload(cq, workload, false);
  distributed::Finish(cq);
  auto d = readAll(cq, buf);
  for (uint32_t slot : {40u, 41u, 42u}) {
    Entry e = entry(d, slot);
    std::printf("[runtime-args] slot %u: marker %s value %u seen %u\n", slot,
                e.marker == kMarker ? "ok" : "absent", e.value, e.seen);
  }
  std::printf("[runtime-args] final counter %u (expected 4200 if all three runs kept their args)\n",
              d[0]);
}

// 3. Two sub-devices: does a short program on sub-device 1 overtake a long one
// on sub-device 0 that was enqueued first?
void testSubDevices(distributed::MeshDevice &mesh, distributed::MeshCommandQueue &cq,
                    std::shared_ptr<distributed::MeshBuffer> &buf, uint32_t longDelay,
                    uint32_t shortDelay) {
  auto grid = mesh.compute_with_storage_grid_size();
  const uint32_t split = grid.x / 2;
  CoreRangeSet left(CoreRange({0, 0}, {split - 1, grid.y - 1}));
  CoreRangeSet right(CoreRange({split, 0}, {grid.x - 1, grid.y - 1}));
  std::array<SubDevice, 2> subs{SubDevice(std::array{left}), SubDevice(std::array{right})};
  SubDeviceManagerId id;
  try {
    id = mesh.create_sub_device_manager(subs, 3200);
    mesh.load_sub_device_manager(id);
  } catch (const std::exception &e) {
    std::printf("[sub-device] create/load failed: %s\n", e.what());
    return;
  }
  std::printf("[sub-device] loaded %u sub-devices: x [0,%u) and [%u,%zu)\n",
              mesh.num_sub_devices(), split, split, grid.x);
  const auto ids = mesh.get_sub_device_ids();
  for (int round = 0; round < 4; ++round) {
    // Rounds 0-1: default stall group (all sub-devices). Rounds 2-3: each
    // program is enqueued with only its own sub-device in the stall group.
    const bool ownGroup = round >= 2;
    reset(cq, buf);
    Built a = build(buf, CoreCoord{0, 0}, 50, 500, longDelay);
    Built b = build(buf, CoreCoord{split, 0}, 51, 510, shortDelay);
    std::vector<distributed::MeshWorkload> keep;
    keep.reserve(2);
    try {
      if (ownGroup) mesh.set_sub_device_stall_group(std::array{ids[0]});
      enqueueOne(mesh, cq, keep, std::move(a.program), false);
      if (ownGroup) mesh.set_sub_device_stall_group(std::array{ids[1]});
      enqueueOne(mesh, cq, keep, std::move(b.program), false);
      if (ownGroup) mesh.reset_sub_device_stall_group();
      distributed::Finish(cq);
    } catch (const std::exception &e) {
      std::printf("[sub-device] enqueue failed: %s\n", e.what());
      break;
    }
    auto d = readAll(cq, buf);
    Entry ea = entry(d, 50), eb = entry(d, 51);
    std::printf("[sub-device] round %d (%s stall group): A(sd0, long) seen %u value %u; B(sd1, short) seen %u value %u; "
                "final counter %u -> %s\n",
                round, ownGroup ? "own" : "default", ea.seen, ea.value, eb.seen, eb.value, d[0],
                eb.seen == 0 ? "B ran while A was still running (overlap)"
                             : "B waited for A");
  }
  mesh.clear_loaded_sub_device_manager();
  mesh.remove_sub_device_manager(id);
}

int main() {
  auto mesh = distributed::MeshDevice::create_unit_mesh(0);
  auto &cq = mesh->mesh_command_queue();
  distributed::DeviceLocalBufferConfig local{.page_size = kPage, .buffer_type = BufferType::DRAM};
  distributed::ReplicatedBufferConfig size{.size = (1 + kSlots) * kPage};
  auto buf = distributed::MeshBuffer::create(size, local, mesh.get());
  auto grid = mesh->compute_with_storage_grid_size();
  std::printf("worker grid %zux%zu\n", grid.x, grid.y);

  const uint32_t delay = 200000;  // ~148 us at 1350 MHz
  // Warm the JIT cache so later timings do not include kernel builds.
  testOrdering(*mesh, cq, buf, "warmup", {{0, 0}}, 2, 1000);
  testOrdering(*mesh, cq, buf, "same core", {{0, 0}}, 16, delay);
  testOrdering(*mesh, cq, buf, "alternating 2 cores", {{0, 0}, {5, 5}}, 16, delay);
  testOrdering(*mesh, cq, buf, "8 distinct cores", {{0, 0}, {1, 0}, {2, 3}, {3, 6}, {4, 9},
                                                     {7, 2}, {9, 8}, {10, 9}}, 16, delay);
  testRuntimeArgs(*mesh, cq, buf, 1000000);
  testSubDevices(*mesh, cq, buf, 2000000, 1000);
  mesh->close();
  return 0;
}
