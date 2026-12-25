// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Execution of TTEX v23 D2M program lists: dispatches compiled by the vendored
// tt-mlir D2M compiler (compiler/plugins/target/tenstorrent/TenstorrentD2M*).
// Included by tt_device.cc.
//
// The command semantics follow tt-mlir's TTMetal runtime
// (runtime/lib/ttmetal/{executor.cpp,executor_utils.h,kernels.cpp,
// arguments.h} at the vendored commit), adapted to tt-metal v0.75 and HAL
// bindings:
// - DRAM buffers are allocated by tt-metal. tt-mlir creates every buffer at
//   its compiler address, which would overlap HAL buffers. L1 buffers stay at
//   their compiler addresses (they only live within one program, as CB
//   backing). Buffer-address kernel arguments resolve to actual addresses.
// - The function's inputs and results are host staging buffers. Where the
//   staging chain allows it, a stage program (tt_d2m_stage_kernel.h) moves
//   them between the HAL binding and the D2M device buffer instead; the
//   others are filled from and copied back to the HAL bindings on the host.
// A dispatch with host staging runs to completion; a device-only one may
// return with its programs queued. Its device buffers and programs stay in the
// export's D2MProgramListState for later dispatches (tt_d2m_program_cache.h).
//
// TT_IREE_D2M_LOG=1 prints every device buffer a dispatch creates (actual and
// compiler address, size, per-bank footprint). TT_IREE_D2M_TIMING=1 prints the
// host time of each dispatch by phase.

namespace {
namespace tt_d2m {

namespace metal = tt::tt_metal;
namespace distributed = tt::tt_metal::distributed;

#define tt_d2m_ns(x) tt_device_ttex_ns(x)

bool DebugEnv(const char *name) {
  const char *value = std::getenv(name);
  return value && value[0] && value[0] != '0';
}

metal::CoreRangeSet ToCoreRangeSet(tt_d2m_ns(D2MCoreRange_vec_t) ranges) {
  std::vector<metal::CoreRange> core_ranges;
  for (size_t i = 0; i < tt_d2m_ns(D2MCoreRange_vec_len(ranges)); ++i) {
    const auto *r = tt_d2m_ns(D2MCoreRange_vec_at(ranges, i));
    metal::CoreCoord start(r->x, r->y);
    metal::CoreCoord end(r->x + r->size_x - 1, r->y + r->size_y - 1);
    core_ranges.emplace_back(start, end);
  }
  return metal::CoreRangeSet(std::move(core_ranges));
}

// tt-mlir common::toDataFormat.
iree_status_t ToDataFormat(uint8_t data_type, tt::DataFormat *out) {
  switch (data_type) {
  case 0: *out = tt::DataFormat::Float32; return iree_ok_status();
  case 1: *out = tt::DataFormat::Float16; return iree_ok_status();
  case 2: *out = tt::DataFormat::Float16_b; return iree_ok_status();
  case 4: *out = tt::DataFormat::Bfp8_b; return iree_ok_status();
  case 9: *out = tt::DataFormat::UInt32; return iree_ok_status();
  case 10: *out = tt::DataFormat::UInt16; return iree_ok_status();
  case 11: *out = tt::DataFormat::UInt8; return iree_ok_status();
  case 12: *out = tt::DataFormat::Int32; return iree_ok_status();
  default:
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "D2M data type %u has no circular-buffer format",
                            data_type);
  }
}

// A device buffer of the program list. DRAM buffers are allocated with the
// device-level allocator that HAL buffers use (the MeshDevice allocator is a
// separate one and would hand out overlapping addresses); `owner` holds that
// allocation and `mesh` is a view at its address for the mesh command queue.
// L1 buffers are views at the compiler address.
//
// A sharded buffer carries both a legacy ShardSpecBuffer and a
// BufferDistributionSpec. tt-metal maps pages with the distribution spec but
// sizes the allocation from the legacy spec when both are present, and the
// legacy spec counts one shard per core. D2M DRAM layouts put several shards on
// each bank, so the owning allocation uses the distribution spec alone.
struct DeviceBuffer {
  std::shared_ptr<metal::Buffer> owner;
  std::shared_ptr<distributed::MeshBuffer> mesh;
};

// tt-mlir createMeshBufferForShardedMetalBuffer /
// createMeshBufferForInterleavedMetalBuffer, for a 1x1 mesh.
DeviceBuffer CreateDeviceBuffer(distributed::MeshDevice *mesh,
                                tt_d2m_ns(D2MBufferDef_table_t) def) {
  const bool l1 = tt_d2m_ns(D2MBufferDef_kind(def)) ==
                  tt_d2m_ns(D2MBufferKind_L1);
  const metal::BufferType type =
      l1 ? metal::BufferType::L1 : metal::BufferType::DRAM;
  DeviceBuffer result;
  auto place = [&](uint64_t size, uint64_t page_size,
                   const metal::BufferShardingArgs &sharding)
      -> std::optional<metal::DeviceAddr> {
    if (l1)
      return tt_d2m_ns(D2MBufferDef_address(def));
    result.owner = metal::Buffer::create(mesh->get_devices().at(0), size,
                                         page_size, type, sharding);
    return result.owner->address();
  };
  if (auto sharded = tt_d2m_ns(D2MBufferDef_sharded(def))) {
    auto shard_shape = tt_d2m_ns(D2MShardedBufferConfig_shard_shape(sharded));
    auto page_shape = tt_d2m_ns(D2MShardedBufferConfig_page_shape(sharded));
    auto tensor_pages =
        tt_d2m_ns(D2MShardedBufferConfig_tensor_shape_in_pages(sharded));
    metal::ShardSpec shard_spec(
        ToCoreRangeSet(tt_d2m_ns(D2MShardedBufferConfig_shard_core_ranges(sharded))),
        {static_cast<uint32_t>(flatbuffers_int32_vec_at(shard_shape, 0)),
         static_cast<uint32_t>(flatbuffers_int32_vec_at(shard_shape, 1))});
    std::array<uint32_t, 2> page = {
        static_cast<uint32_t>(flatbuffers_int32_vec_at(page_shape, 0)),
        static_cast<uint32_t>(flatbuffers_int32_vec_at(page_shape, 1))};
    std::array<uint32_t, 2> pages = {
        static_cast<uint32_t>(flatbuffers_int32_vec_at(tensor_pages, 0)),
        static_cast<uint32_t>(flatbuffers_int32_vec_at(tensor_pages, 1))};
    metal::ShardSpecBuffer shard_spec_buffer(shard_spec, page, pages);

    auto to_shape = [](flatbuffers_uint32_vec_t vec) {
      metal::Shape::Container shape;
      for (size_t i = 0; i < flatbuffers_uint32_vec_len(vec); ++i)
        shape.push_back(flatbuffers_uint32_vec_at(vec, i));
      return metal::Shape(std::move(shape));
    };
    auto dist_cores = tt_d2m_ns(D2MShardedBufferConfig_dist_cores(sharded));
    std::vector<metal::CoreCoord> cores;
    for (size_t i = 0; i + 1 < flatbuffers_int32_vec_len(dist_cores); i += 2) {
      // Stored as (y, x).
      cores.emplace_back(flatbuffers_int32_vec_at(dist_cores, i + 1),
                         flatbuffers_int32_vec_at(dist_cores, i));
    }
    metal::BufferDistributionSpec distribution(
        to_shape(tt_d2m_ns(D2MShardedBufferConfig_dist_tensor_shape_in_pages(
            sharded))),
        to_shape(tt_d2m_ns(D2MShardedBufferConfig_dist_shard_shape_in_pages(
            sharded))),
        std::move(cores));
    metal::BufferShardingArgs sharding(distribution, shard_spec_buffer,
                                       metal::TensorMemoryLayout::BLOCK_SHARDED);
    const uint64_t page_size =
        tt_d2m_ns(D2MShardedBufferConfig_page_size(sharded));
    const uint64_t size = tt_d2m_ns(D2MShardedBufferConfig_size(sharded));
    std::optional<metal::DeviceAddr> address =
        place(size, page_size,
              metal::BufferShardingArgs(std::move(distribution), std::nullopt,
                                        metal::TensorMemoryLayout::BLOCK_SHARDED));
    distributed::DeviceLocalBufferConfig local{
        .page_size = page_size,
        .buffer_type = type,
        .sharding_args = std::move(sharding),
        .bottom_up = std::nullopt};
    distributed::ShardedBufferConfig global{
        .global_size = size,
        .global_buffer_shape = {pages[0], pages[1]},
        .shard_shape = {pages[0], pages[1]},
        .shard_orientation = metal::ShardOrientation::ROW_MAJOR};
    result.mesh = distributed::MeshBuffer::create(global, local, mesh, address);
    return result;
  }
  auto interleaved = tt_d2m_ns(D2MBufferDef_interleaved(def));
  const uint64_t size = tt_d2m_ns(D2MInterleavedBufferConfig_size(interleaved));
  const uint64_t page_size =
      tt_d2m_ns(D2MInterleavedBufferConfig_page_size(interleaved));
  metal::BufferShardingArgs sharding(std::nullopt);
  std::optional<metal::DeviceAddr> address = place(size, page_size, sharding);
  distributed::ShardedBufferConfig global{
      .global_size = size,
      .global_buffer_shape = metal::Shape2D{1, 1},
      .shard_shape = metal::Shape2D{1, 1},
      .shard_orientation = metal::ShardOrientation::ROW_MAJOR};
  distributed::DeviceLocalBufferConfig local{
      .page_size = page_size,
      .buffer_type = type,
      .sharding_args = std::move(sharding),
      .bottom_up = std::nullopt};
  result.mesh = distributed::MeshBuffer::create(global, local, mesh, address);
  return result;
}

uint64_t HostBytes(tt_d2m_ns(D2MBufferDef_table_t) def) {
  return tt_d2m_ns(D2MBufferDef_host_volume(def)) *
         tt_d2m_ns(D2MBufferDef_element_size(def));
}

// Strided copy between two host layouts of the same logical shape
// (memref.copy between a dense and a padded host buffer).
iree_status_t HostCopy(tt_d2m_ns(D2MBufferDef_table_t) src_def,
                       const std::vector<uint8_t> &src,
                       tt_d2m_ns(D2MBufferDef_table_t) dst_def,
                       std::vector<uint8_t> &dst) {
  auto shape = tt_d2m_ns(D2MBufferDef_shape(src_def));
  auto dst_shape = tt_d2m_ns(D2MBufferDef_shape(dst_def));
  auto src_strides = tt_d2m_ns(D2MBufferDef_host_strides(src_def));
  auto dst_strides = tt_d2m_ns(D2MBufferDef_host_strides(dst_def));
  const size_t rank = flatbuffers_int64_vec_len(shape);
  const uint32_t element_size = tt_d2m_ns(D2MBufferDef_element_size(src_def));
  if (rank != flatbuffers_int64_vec_len(dst_shape) ||
      element_size != tt_d2m_ns(D2MBufferDef_element_size(dst_def)))
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "D2M host copy between different shapes");
  for (size_t d = 0; d < rank; ++d)
    if (flatbuffers_int64_vec_at(shape, d) !=
        flatbuffers_int64_vec_at(dst_shape, d))
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "D2M host copy between different shapes");
  if (rank == 0) {
    std::memcpy(dst.data(), src.data(), element_size);
    return iree_ok_status();
  }
  // Iterate all but the innermost dimension; copy innermost rows when both
  // sides are contiguous there.
  const int64_t inner = flatbuffers_int64_vec_at(shape, rank - 1);
  const bool contiguous_rows = flatbuffers_int64_vec_at(src_strides, rank - 1) == 1 &&
                               flatbuffers_int64_vec_at(dst_strides, rank - 1) == 1;
  std::vector<int64_t> index(rank, 0);
  int64_t outer = 1;
  for (size_t d = 0; d + 1 < rank; ++d)
    outer *= flatbuffers_int64_vec_at(shape, d);
  for (int64_t o = 0; o < outer; ++o) {
    int64_t src_base = 0, dst_base = 0;
    for (size_t d = 0; d + 1 < rank; ++d) {
      src_base += index[d] * flatbuffers_int64_vec_at(src_strides, d);
      dst_base += index[d] * flatbuffers_int64_vec_at(dst_strides, d);
    }
    if (contiguous_rows) {
      std::memcpy(dst.data() + dst_base * element_size,
                  src.data() + src_base * element_size, inner * element_size);
    } else {
      const int64_t ss = flatbuffers_int64_vec_at(src_strides, rank - 1);
      const int64_t ds = flatbuffers_int64_vec_at(dst_strides, rank - 1);
      for (int64_t i = 0; i < inner; ++i)
        std::memcpy(dst.data() + (dst_base + i * ds) * element_size,
                    src.data() + (src_base + i * ss) * element_size,
                    element_size);
    }
    for (size_t d = rank - 1; d-- > 0;) {
      if (++index[d] < flatbuffers_int64_vec_at(shape, d))
        break;
      index[d] = 0;
    }
  }
  return iree_ok_status();
}

struct ProgramArgs {
  tt_d2m_ns(D2MProgramDef_table_t) program;
  const std::vector<std::shared_ptr<distributed::MeshBuffer>> *device;
  metal::Program *metal_program;
};

// Device buffer of program operand `index`, or an error for semaphores and
// buffers that are not live.
iree_status_t OperandBuffer(const ProgramArgs &ctx, uint32_t index,
                            distributed::MeshBuffer **out) {
  auto operands = tt_d2m_ns(D2MProgramDef_args(ctx.program));
  if (index >= flatbuffers_uint32_vec_len(operands))
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "D2M buffer index");
  const uint32_t buffer = flatbuffers_uint32_vec_at(operands, index);
  if (buffer >= ctx.device->size() || !(*ctx.device)[buffer])
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "D2M program uses a buffer that is not live");
  *out = (*ctx.device)[buffer].get();
  return iree_ok_status();
}

// tt-mlir processRuntimeArgs / processCompileArgs for the argument kinds the
// compiler emits for tt-iree (CB ports, buffer addresses, tensor accessors,
// local semaphores). Like tt-mlir's runtime, every local semaphore argument
// creates a semaphore on `cores`.
iree_status_t ResolveArgs(const ProgramArgs &ctx,
                          tt_d2m_ns(D2MKernelArg_vec_t) args, bool compile_time,
                          const metal::CoreRangeSet &cores,
                          std::vector<uint32_t> *out) {
  auto cb_ports = tt_d2m_ns(D2MProgramDef_cb_ports(ctx.program));
  auto operands = tt_d2m_ns(D2MProgramDef_args(ctx.program));
  auto semaphores =
      tt_d2m_ns(D2MProgramDef_semaphore_initial_values(ctx.program));
  for (size_t i = 0; i < tt_d2m_ns(D2MKernelArg_vec_len(args)); ++i) {
    const auto *arg = tt_d2m_ns(D2MKernelArg_vec_at(args, i));
    const uint32_t index = arg->operand_index;
    switch (arg->type) {
    case tt_d2m_ns(D2MKernelArgType_CB_PORT):
      if (index >= flatbuffers_uint32_vec_len(cb_ports))
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "D2M CB port index");
      out->push_back(flatbuffers_uint32_vec_at(cb_ports, index));
      break;
    case tt_d2m_ns(D2MKernelArgType_BUFFER_ADDRESS): {
      distributed::MeshBuffer *buffer = nullptr;
      IREE_RETURN_IF_ERROR(OperandBuffer(ctx, index, &buffer));
      out->push_back(static_cast<uint32_t>(buffer->address()));
      break;
    }
    case tt_d2m_ns(D2MKernelArgType_TENSOR_ACCESSOR_ARGS): {
      if (!compile_time)
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "D2M tensor accessor args are compile-time only");
      distributed::MeshBuffer *buffer = nullptr;
      IREE_RETURN_IF_ERROR(OperandBuffer(ctx, index, &buffer));
      std::vector<uint32_t> ct =
          metal::TensorAccessorArgs(*buffer).get_compile_time_args();
      out->insert(out->end(), ct.begin(), ct.end());
      break;
    }
    case tt_d2m_ns(D2MKernelArgType_LOCAL_SEMAPHORE): {
      if (!semaphores || index >= flatbuffers_uint32_vec_len(operands) ||
          flatbuffers_uint32_vec_at(operands, index) !=
              TT_IREE_TTEX_D2M_NO_BUFFER)
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "D2M local semaphore argument names no "
                                "semaphore");
      out->push_back(metal::CreateSemaphore(
          *ctx.metal_program, cores,
          flatbuffers_uint32_vec_at(semaphores, index)));
      break;
    }
    default:
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "D2M kernel argument type %u", arg->type);
    }
  }
  return iree_ok_status();
}

// tt-mlir MCQExecutor::execute(EnqueueProgramCommand), single device.
iree_status_t BuildProgram(
    tt_d2m_ns(D2MProgramDef_table_t) program_def,
    tt_d2m_ns(D2MBufferDef_vec_t) buffer_defs,
    const std::vector<std::shared_ptr<distributed::MeshBuffer>> &device,
    metal::Program *out_program) {
  metal::Program program = metal::CreateProgram();
  ProgramArgs ctx{program_def, &device, &program};
  auto kernels = tt_d2m_ns(D2MProgramDef_kernels(program_def));
  for (size_t k = 0; k < tt_d2m_ns(D2MKernelDef_vec_len(kernels)); ++k) {
    auto kernel = tt_d2m_ns(D2MKernelDef_vec_at(kernels, k));
    metal::CoreRangeSet cores =
        ToCoreRangeSet(tt_d2m_ns(D2MKernelDef_core_ranges(kernel)));
    std::vector<uint32_t> ct, crt, rt;
    IREE_RETURN_IF_ERROR(ResolveArgs(ctx, tt_d2m_ns(D2MKernelDef_ct_args(kernel)),
                                     /*compile_time=*/true, cores, &ct));
    IREE_RETURN_IF_ERROR(
        ResolveArgs(ctx, tt_d2m_ns(D2MKernelDef_common_rt_args(kernel)),
                    /*compile_time=*/false, cores, &crt));
    IREE_RETURN_IF_ERROR(ResolveArgs(ctx, tt_d2m_ns(D2MKernelDef_rt_args(kernel)),
                                     /*compile_time=*/false, cores, &rt));
    std::variant<metal::DataMovementConfig, metal::ComputeConfig> config;
    if (tt_d2m_ns(D2MKernelDef_type(kernel)) ==
        tt_d2m_ns(D2MKernelType_DATA_MOVEMENT)) {
      metal::DataMovementConfig dm;
      dm.processor = static_cast<metal::DataMovementProcessor>(
          tt_d2m_ns(D2MKernelDef_dm_processor(kernel)));
      dm.noc = static_cast<metal::NOC>(tt_d2m_ns(D2MKernelDef_noc_index(kernel)));
      dm.noc_mode = metal::NOC_MODE::DM_DEDICATED_NOC;
      dm.compile_args = ct;
      dm.opt_level = metal::KernelBuildOptLevel::O2;
      config = dm;
    } else {
      metal::ComputeConfig compute;
      compute.math_fidelity = static_cast<metal::MathFidelity>(
          tt_d2m_ns(D2MKernelDef_math_fidelity(kernel)));
      compute.fp32_dest_acc_en = tt_d2m_ns(D2MKernelDef_fp32_dest_acc_en(kernel));
      compute.dst_full_sync_en = tt_d2m_ns(D2MKernelDef_dst_full_sync_en(kernel));
      compute.math_approx_mode = tt_d2m_ns(D2MKernelDef_math_approx_mode(kernel));
      compute.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS,
                                         metal::UnpackToDestMode::Default);
      auto modes = tt_d2m_ns(D2MKernelDef_unpack_to_dest_mode(kernel));
      for (size_t i = 0; i < flatbuffers_uint8_vec_len(modes) &&
                         i < NUM_CIRCULAR_BUFFERS; ++i) {
        if (flatbuffers_uint8_vec_at(modes, i) == 1)
          compute.unpack_to_dest_mode[i] =
              metal::UnpackToDestMode::UnpackToDestFp32;
      }
      compute.compile_args = ct;
      config = compute;
    }
    const char *source = tt_d2m_ns(D2MKernelDef_source(kernel));
    metal::KernelHandle handle = metal::CreateKernelFromString(
        program, source ? source : "", cores, config);
    metal::SetCommonRuntimeArgs(program, handle, crt);
    metal::SetRuntimeArgs(program, handle, cores, rt);
  }

  auto cb_ports = tt_d2m_ns(D2MProgramDef_cb_ports(program_def));
  auto cb_buffers = tt_d2m_ns(D2MProgramDef_cb_buffers(program_def));
  for (size_t i = 0; i < flatbuffers_uint32_vec_len(cb_ports); ++i) {
    const uint32_t port = flatbuffers_uint32_vec_at(cb_ports, i);
    const uint32_t index = flatbuffers_uint32_vec_at(cb_buffers, i);
    auto def = tt_d2m_ns(D2MBufferDef_vec_at(buffer_defs, index));
    auto cb = tt_d2m_ns(D2MBufferDef_circular_buffer(def));
    if (!cb)
      continue;
    if (!device[index])
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "D2M CB buffer is not live");
    tt::DataFormat format;
    IREE_RETURN_IF_ERROR(ToDataFormat(tt_d2m_ns(D2MBufferDef_data_type(def)),
                                      &format));
    metal::CircularBufferConfig config =
        metal::CircularBufferConfig(
            tt_d2m_ns(D2MCircularBufferConfig_total_size(cb)),
            {{static_cast<uint8_t>(port), format}},
            *device[index]->get_reference_buffer())
            .set_page_size(port, tt_d2m_ns(D2MCircularBufferConfig_page_size(cb)));
    metal::CreateCircularBuffer(
        program, ToCoreRangeSet(tt_d2m_ns(D2MCircularBufferConfig_core_ranges(cb))),
        config);
  }
  *out_program = std::move(program);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Device staging (tt_d2m_stage_kernel.h)
//===----------------------------------------------------------------------===//

using iree::hal::tenstorrent::D2MProgramListState;
using iree::hal::tenstorrent::D2MStage;
using iree::hal::tenstorrent::kD2MStageAlignBytes;
using iree::hal::tenstorrent::kD2MStageFixedArgs;
using iree::hal::tenstorrent::kD2MStageHalPageBytes;

constexpr uint32_t kNoCommand = UINT32_MAX;
// L1 for the page slots of one chunk.
constexpr uint32_t kStageChunkBytes = 64 * 1024;

uint32_t AlignUp(uint32_t value, uint32_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// Commands that touch each buffer of the list.
struct BufferUses {
  std::vector<uint32_t> readers;  // host and transfer commands
  std::vector<uint32_t> writers;  // host and transfer commands
  std::vector<uint32_t> programs; // ENQUEUE_PROGRAM commands
};

std::vector<BufferUses> CollectBufferUses(
    tt_d2m_ns(D2MProgramListDef_table_t) list) {
  auto buffer_defs = tt_d2m_ns(D2MProgramListDef_buffers(list));
  auto programs = tt_d2m_ns(D2MProgramListDef_programs(list));
  auto commands = tt_d2m_ns(D2MProgramListDef_commands(list));
  std::vector<BufferUses> uses(tt_d2m_ns(D2MBufferDef_vec_len(buffer_defs)));
  auto add = [&](std::vector<uint32_t> BufferUses::*field, uint32_t buffer,
                 uint32_t command) {
    if (buffer < uses.size())
      (uses[buffer].*field).push_back(command);
  };
  for (uint32_t c = 0; c < tt_d2m_ns(D2MCommand_vec_len(commands)); ++c) {
    const auto *command = tt_d2m_ns(D2MCommand_vec_at(commands, c));
    switch (command->type) {
    case tt_d2m_ns(D2MCommandType_HOST_ALLOC):
      add(&BufferUses::writers, command->dst, c);
      break;
    case tt_d2m_ns(D2MCommandType_WRITE_BUFFER):
    case tt_d2m_ns(D2MCommandType_READ_BUFFER):
    case tt_d2m_ns(D2MCommandType_HOST_COPY):
      add(&BufferUses::readers, command->src, c);
      add(&BufferUses::writers, command->dst, c);
      break;
    case tt_d2m_ns(D2MCommandType_ENQUEUE_PROGRAM): {
      auto program = tt_d2m_ns(D2MProgramDef_vec_at(programs, command->program));
      auto args = tt_d2m_ns(D2MProgramDef_args(program));
      for (size_t i = 0; i < flatbuffers_uint32_vec_len(args); ++i)
        add(&BufferUses::programs, flatbuffers_uint32_vec_at(args, i), c);
      auto cbs = tt_d2m_ns(D2MProgramDef_cb_buffers(program));
      for (size_t i = 0; i < flatbuffers_uint32_vec_len(cbs); ++i)
        add(&BufferUses::programs, flatbuffers_uint32_vec_at(cbs, i), c);
      break;
    }
    default:
      break;
    }
  }
  return uses;
}

// Device-buffer pages and size of a D2M DRAM buffer; false for L1 and host
// buffers.
bool DramPageLayout(tt_d2m_ns(D2MBufferDef_table_t) def, uint64_t *page_bytes,
                    uint64_t *size) {
  if (tt_d2m_ns(D2MBufferDef_kind(def)) != tt_d2m_ns(D2MBufferKind_DRAM))
    return false;
  if (auto sharded = tt_d2m_ns(D2MBufferDef_sharded(def))) {
    *page_bytes = tt_d2m_ns(D2MShardedBufferConfig_page_size(sharded));
    *size = tt_d2m_ns(D2MShardedBufferConfig_size(sharded));
    return true;
  }
  if (auto interleaved = tt_d2m_ns(D2MBufferDef_interleaved(def))) {
    *page_bytes = tt_d2m_ns(D2MInterleavedBufferConfig_page_size(interleaved));
    *size = tt_d2m_ns(D2MInterleavedBufferConfig_size(interleaved));
    return true;
  }
  return false;
}

// The stage kernel's `locate` on the host: dense bytes at the start of `page`
// and their byte offset. `args` are the layout args (from the slot size on).
uint32_t StageLocate(const std::vector<uint32_t> &args, uint32_t page,
                     uint64_t *dense_offset) {
  const uint32_t elem_bytes = args[2], page_elems = args[3],
                 pages_per_row = args[4], inner = args[5], outer_rank = args[6];
  uint64_t row = page / pages_per_row;
  const uint32_t c0 = (page % pages_per_row) * page_elems;
  if (c0 >= inner)
    return 0;
  uint64_t dense_row = 0, scale = 1;
  for (uint32_t d = outer_rank; d-- > 0;) {
    const uint32_t padded = args[7 + 2 * d], logical = args[8 + 2 * d];
    const uint64_t index = d ? row % padded : row;
    row = d ? row / padded : 0;
    if (index >= logical)
      return 0;
    dense_row += index * scale;
    scale *= logical;
  }
  if (row)
    return 0;
  const uint32_t count = std::min(inner - c0, page_elems);
  *dense_offset = (dense_row * inner + c0) * elem_bytes;
  return count * elem_bytes;
}

// Describes how the D2M device buffer `device_def`, filled from (or read into)
// the padded host buffer `padded_def`, maps to the dense tensor `dense_def`,
// in the stage kernel's terms. The description is checked against the host
// copy it replaces element by element. Returns false with a reason when the
// layout is outside what the kernel handles.
bool FoldStageLayout(tt_d2m_ns(D2MBufferDef_table_t) dense_def,
                     tt_d2m_ns(D2MBufferDef_table_t) padded_def,
                     tt_d2m_ns(D2MBufferDef_table_t) device_def,
                     D2MStage *stage, const char **why) {
  uint64_t page_bytes = 0, device_size = 0;
  if (!DramPageLayout(device_def, &page_bytes, &device_size)) {
    *why = "device buffer is not in DRAM";
    return false;
  }
  auto shape = tt_d2m_ns(D2MBufferDef_shape(dense_def));
  auto dense_strides = tt_d2m_ns(D2MBufferDef_host_strides(dense_def));
  auto padded_shape = tt_d2m_ns(D2MBufferDef_shape(padded_def));
  auto strides = tt_d2m_ns(D2MBufferDef_host_strides(padded_def));
  const size_t rank = flatbuffers_int64_vec_len(shape);
  const uint64_t es = tt_d2m_ns(D2MBufferDef_element_size(dense_def));
  const uint64_t volume = tt_d2m_ns(D2MBufferDef_host_volume(padded_def));
  if (!rank || rank > 8 || es == 0 ||
      es != tt_d2m_ns(D2MBufferDef_element_size(padded_def)) ||
      flatbuffers_int64_vec_len(padded_shape) != rank ||
      flatbuffers_int64_vec_len(strides) != rank ||
      flatbuffers_int64_vec_len(dense_strides) != rank) {
    *why = "unsupported host layout";
    return false;
  }
  std::vector<int64_t> S(rank), H(rank), D(rank);
  int64_t dense_volume = 1;
  for (size_t d = rank; d-- > 0;) {
    S[d] = flatbuffers_int64_vec_at(shape, d);
    H[d] = flatbuffers_int64_vec_at(strides, d);
    D[d] = flatbuffers_int64_vec_at(dense_strides, d);
    if (S[d] <= 0 || S[d] != flatbuffers_int64_vec_at(padded_shape, d) ||
        D[d] != dense_volume) {
      *why = "input is not a dense row-major tensor";
      return false;
    }
    dense_volume *= S[d];
  }
  // Row-major padded strides: H[d - 1] = P[d] * H[d] with P[d] >= S[d].
  std::vector<int64_t> P(rank);
  if (H[rank - 1] != 1 || H[0] <= 0 || volume % H[0] != 0) {
    *why = "padded layout is not row-major";
    return false;
  }
  P[0] = static_cast<int64_t>(volume) / H[0];
  for (size_t d = 1; d < rank; ++d) {
    if (H[d] <= 0 || H[d - 1] % H[d] != 0) {
      *why = "padded layout is not row-major";
      return false;
    }
    P[d] = H[d - 1] / H[d];
  }
  for (size_t d = 0; d < rank; ++d)
    if (P[d] < S[d]) {
      *why = "padded layout is not row-major";
      return false;
    }
  const int64_t padded_inner = P[rank - 1];
  if (page_bytes == 0 || page_bytes % es != 0 ||
      device_size != volume * es || padded_inner % (page_bytes / es) != 0) {
    *why = "device pages do not tile the padded rows";
    return false;
  }
  if (device_size > UINT32_MAX || page_bytes > 512 * 1024) {
    *why = "device buffer too large";
    return false;
  }
  const uint32_t page_elems = static_cast<uint32_t>(page_bytes / es);
  stage->page_bytes = static_cast<uint32_t>(page_bytes);
  stage->page_count = static_cast<uint32_t>(device_size / page_bytes);
  stage->layout_args = {
      AlignUp(stage->page_bytes, kD2MStageAlignBytes),
      stage->page_bytes,
      static_cast<uint32_t>(es),
      page_elems,
      static_cast<uint32_t>(padded_inner / page_elems),
      static_cast<uint32_t>(S[rank - 1]),
      static_cast<uint32_t>(rank - 1)};
  for (size_t d = 0; d + 1 < rank; ++d) {
    stage->layout_args.push_back(static_cast<uint32_t>(P[d]));
    stage->layout_args.push_back(static_cast<uint32_t>(S[d]));
  }

  // Every padded element: in bounds exactly where the kernel moves it, and
  // moved from or to its dense position.
  for (uint64_t e = 0; e < volume; ++e) {
    uint64_t rem = e, dense = 0;
    bool valid = true;
    for (size_t d = 0; d < rank; ++d) {
      const uint64_t index = rem / H[d];
      rem %= H[d];
      if (index >= static_cast<uint64_t>(S[d]))
        valid = false;
      dense += index * D[d];
    }
    uint64_t run = 0;
    const uint32_t len = StageLocate(
        stage->layout_args, static_cast<uint32_t>(e / page_elems), &run);
    const uint64_t in_page = (e % page_elems) * es;
    if (valid != (in_page < len) || (valid && run + in_page != dense * es)) {
      *why = "stage layout does not match the host copy";
      return false;
    }
  }
  return true;
}

// Finds the input and result chains the stage kernel can replace:
//   input:  [HOST_ALLOC p; HOST_COPY in -> p;] WRITE in|p -> device
//   result: HOST_ALLOC out; [HOST_ALLOC p;] READ device -> out|p;
//           [HOST_COPY p -> out]
// Stage-ins run before the list's commands and stage-outs after them, so the
// device buffer must not be used by programs on the other side of the
// replaced transfer.
void AnalyzeStaging(tt_d2m_ns(D2MProgramListDef_table_t) list,
                    D2MProgramListState *state, bool log) {
  auto buffer_defs = tt_d2m_ns(D2MProgramListDef_buffers(list));
  auto commands = tt_d2m_ns(D2MProgramListDef_commands(list));
  auto inputs = tt_d2m_ns(D2MProgramListDef_inputs(list));
  auto outputs = tt_d2m_ns(D2MProgramListDef_outputs(list));
  const uint32_t command_count = tt_d2m_ns(D2MCommand_vec_len(commands));
  state->stages.clear();
  state->skip_command.assign(command_count, 0);
  state->input_stage.assign(flatbuffers_uint32_vec_len(inputs), -1);
  state->output_stage.assign(flatbuffers_uint32_vec_len(outputs), -1);
  state->device_only = false;
  state->analyzed = true;
  if (!iree::hal::tenstorrent::D2MDeviceStagingEnabled())
    return;

  const std::vector<BufferUses> uses = CollectBufferUses(list);
  auto command_at = [&](uint32_t c) {
    return tt_d2m_ns(D2MCommand_vec_at(commands, c));
  };
  auto is = [&](uint32_t c, uint8_t type) {
    return c != kNoCommand && command_at(c)->type == type;
  };
  auto def_at = [&](uint32_t b) {
    return tt_d2m_ns(D2MBufferDef_vec_at(buffer_defs, b));
  };
  // Single writer of `buffer` that is not a HOST_ALLOC; `alloc` gets the
  // HOST_ALLOC (or kNoCommand). False on any other writer.
  auto sole_writer = [&](uint32_t buffer, uint32_t *writer, uint32_t *alloc) {
    *writer = kNoCommand;
    *alloc = kNoCommand;
    for (uint32_t c : uses[buffer].writers) {
      if (is(c, tt_d2m_ns(D2MCommandType_HOST_ALLOC)) && *alloc == kNoCommand)
        *alloc = c;
      else if (*writer == kNoCommand)
        *writer = c;
      else
        return false;
    }
    return *writer != kNoCommand &&
           (*alloc == kNoCommand || *alloc < *writer);
  };
  std::vector<uint8_t> staged_device(uses.size(), 0);
  auto report = [&](const char *what, size_t ordinal, const char *why) {
    if (log)
      std::fprintf(stderr, "tt-iree d2m: %s %zu stays on host staging: %s\n",
                   what, ordinal, why);
  };

  // An input may feed several device buffers (one chain per use); it moves on
  // the device only if every chain does.
  for (size_t i = 0; i < state->input_stage.size(); ++i) {
    const uint32_t in = flatbuffers_uint32_vec_at(inputs, i);
    if (!uses[in].writers.empty() || uses[in].readers.empty() ||
        !uses[in].programs.empty()) {
      report("input", i, "input is written or used by a program");
      continue;
    }
    std::vector<D2MStage> chains;
    std::vector<uint32_t> skipped;
    const char *why = nullptr;
    for (uint32_t first : uses[in].readers) {
      uint32_t write = first, copy = kNoCommand, alloc = kNoCommand,
               padded = in;
      if (is(write, tt_d2m_ns(D2MCommandType_HOST_COPY))) {
        copy = write;
        padded = command_at(copy)->dst;
        uint32_t writer;
        if (!sole_writer(padded, &writer, &alloc) || writer != copy ||
            alloc == kNoCommand || uses[padded].readers.size() != 1 ||
            !uses[padded].programs.empty()) {
          why = "padded staging buffer has other uses";
          break;
        }
        write = uses[padded].readers[0];
      }
      if (!is(write, tt_d2m_ns(D2MCommandType_WRITE_BUFFER)) ||
          (copy != kNoCommand && write < copy)) {
        why = "no device write";
        break;
      }
      const uint32_t device = command_at(write)->dst;
      uint32_t writer, unused;
      if (device >= uses.size() || staged_device[device] ||
          !sole_writer(device, &writer, &unused) || writer != write ||
          !uses[device].readers.empty()) {
        why = "device buffer has other transfers";
        break;
      }
      bool used_before = false;
      for (uint32_t c : uses[device].programs)
        used_before |= c < write;
      if (used_before) {
        why = "device buffer is used before the write";
        break;
      }
      D2MStage stage;
      if (!FoldStageLayout(def_at(in), def_at(padded), def_at(device), &stage,
                           &why))
        break;
      stage.out = false;
      stage.ordinal = static_cast<uint32_t>(i);
      stage.device_buffer = device;
      staged_device[device] = 1;
      chains.push_back(std::move(stage));
      skipped.push_back(write);
      if (copy != kNoCommand) {
        skipped.push_back(copy);
        skipped.push_back(alloc);
      }
    }
    if (why) {
      for (const D2MStage &stage : chains)
        staged_device[stage.device_buffer] = 0;
      report("input", i, why);
      continue;
    }
    for (uint32_t c : skipped)
      state->skip_command[c] = 1;
    state->input_stage[i] = static_cast<int32_t>(state->stages.size());
    for (D2MStage &stage : chains)
      state->stages.push_back(std::move(stage));
  }

  for (size_t i = 0; i < state->output_stage.size(); ++i) {
    const uint32_t out = flatbuffers_uint32_vec_at(outputs, i);
    uint32_t last, out_alloc;
    if (!uses[out].readers.empty() || !uses[out].programs.empty() ||
        !sole_writer(out, &last, &out_alloc)) {
      report("output", i, "result has several uses");
      continue;
    }
    uint32_t read = last, copy = kNoCommand, alloc = kNoCommand, padded = out;
    if (is(last, tt_d2m_ns(D2MCommandType_HOST_COPY))) {
      copy = last;
      padded = command_at(copy)->src;
      if (!sole_writer(padded, &read, &alloc) ||
          uses[padded].readers.size() != 1 || !uses[padded].programs.empty() ||
          read > copy) {
        report("output", i, "padded staging buffer has other uses");
        continue;
      }
    }
    if (!is(read, tt_d2m_ns(D2MCommandType_READ_BUFFER))) {
      report("output", i, "no device read");
      continue;
    }
    const uint32_t device = command_at(read)->src;
    if (device >= uses.size() || staged_device[device] ||
        uses[device].readers.size() != 1) {
      report("output", i, "device buffer has other transfers");
      continue;
    }
    bool used_after = false;
    for (uint32_t c : uses[device].programs)
      used_after |= c > read;
    for (uint32_t c : uses[device].writers)
      used_after |= c > read;
    if (used_after) {
      report("output", i, "device buffer is used after the read");
      continue;
    }
    D2MStage stage;
    const char *why = nullptr;
    if (!FoldStageLayout(def_at(out), def_at(padded), def_at(device), &stage,
                         &why)) {
      report("output", i, why);
      continue;
    }
    stage.out = true;
    stage.ordinal = static_cast<uint32_t>(i);
    stage.device_buffer = device;
    staged_device[device] = 1;
    state->skip_command[read] = 1;
    if (out_alloc != kNoCommand)
      state->skip_command[out_alloc] = 1;
    if (copy != kNoCommand) {
      state->skip_command[copy] = 1;
      if (alloc != kNoCommand)
        state->skip_command[alloc] = 1;
    }
    state->output_stage[i] = static_cast<int32_t>(state->stages.size());
    state->stages.push_back(std::move(stage));
  }

  bool device_only = true;
  for (int32_t stage : state->input_stage)
    device_only &= stage >= 0;
  for (int32_t stage : state->output_stage)
    device_only &= stage >= 0;
  for (uint32_t c = 0; c < command_count && device_only; ++c) {
    if (state->skip_command[c])
      continue;
    switch (command_at(c)->type) {
    case tt_d2m_ns(D2MCommandType_HOST_ALLOC):
    case tt_d2m_ns(D2MCommandType_WRITE_BUFFER):
    case tt_d2m_ns(D2MCommandType_READ_BUFFER):
    case tt_d2m_ns(D2MCommandType_HOST_COPY):
      device_only = false;
      break;
    default:
      break;
    }
  }
  state->device_only = device_only;
  if (log)
    std::fprintf(stderr,
                 "tt-iree d2m: %zu of %zu inputs and %zu results staged on "
                 "device%s\n",
                 static_cast<size_t>(std::count_if(
                     state->input_stage.begin(), state->input_stage.end(),
                     [](int32_t s) { return s >= 0; })),
                 state->input_stage.size(),
                 static_cast<size_t>(std::count_if(
                     state->output_stage.begin(), state->output_stage.end(),
                     [](int32_t s) { return s >= 0; })),
                 device_only ? " (device only)" : "");
}

// Builds the stage program of `stage` over the worker grid.
void BuildStageProgram(distributed::MeshDevice *mesh, D2MStage &stage,
                       distributed::MeshBuffer &device_buffer) {
  const metal::CoreCoord grid = mesh->compute_with_storage_grid_size();
  const uint32_t grid_cores = static_cast<uint32_t>(grid.x * grid.y);
  const uint32_t pages_per_core =
      (stage.page_count + grid_cores - 1) / grid_cores;
  const uint32_t cores =
      (stage.page_count + pages_per_core - 1) / pages_per_core;
  const uint32_t slot_bytes = stage.layout_args[0];
  const uint32_t chunk = std::max<uint32_t>(
      1, std::min<uint32_t>(pages_per_core, kStageChunkBytes / slot_bytes));
  const uint32_t cb_bytes =
      AlignUp(kD2MStageAlignBytes + chunk * slot_bytes +
                  kD2MStageHalPageBytes + kD2MStageAlignBytes,
              kD2MStageAlignBytes);

  std::vector<metal::CoreCoord> core_list;
  std::vector<metal::CoreRange> ranges;
  for (uint32_t i = 0; i < cores; ++i) {
    metal::CoreCoord core(i % grid.x, i / grid.x);
    core_list.push_back(core);
    ranges.emplace_back(core, core);
  }
  const metal::CoreRangeSet core_set(std::move(ranges));

  metal::Program program = metal::CreateProgram();
  metal::CreateCircularBuffer(
      program, core_set,
      metal::CircularBufferConfig(cb_bytes, {{0, tt::DataFormat::UInt32}})
          .set_page_size(0, cb_bytes));
  std::vector<uint32_t> ct;
  metal::TensorAccessorArgs::create_dram_interleaved().append_to(ct);
  ct.back() = kD2MStageHalPageBytes;
  std::vector<uint32_t> device_ct =
      metal::TensorAccessorArgs(device_buffer).get_compile_time_args();
  ct.insert(ct.end(), device_ct.begin(), device_ct.end());
  ct.push_back(stage.out ? 1 : 0);
  ct.push_back(chunk);
  stage.kernel = metal::CreateKernelFromString(
      program, iree::hal::tenstorrent::kD2MStageSource, core_set,
      metal::DataMovementConfig{
          .processor = metal::DataMovementProcessor::RISCV_0,
          .noc = metal::NOC::RISCV_0_default,
          .compile_args = std::move(ct)});
  std::vector<uint32_t> common = {
      0, 0, static_cast<uint32_t>(device_buffer.address())};
  common.insert(common.end(), stage.layout_args.begin(),
                stage.layout_args.end());
  metal::SetCommonRuntimeArgs(program, stage.kernel, common);
  for (uint32_t i = 0; i < cores; ++i) {
    const uint32_t first = i * pages_per_core;
    const uint32_t end = std::min(stage.page_count, first + pages_per_core);
    metal::SetRuntimeArgs(program, stage.kernel, core_list[i], {first, end});
  }
  stage.workload = std::make_unique<distributed::MeshWorkload>();
  stage.workload->add_program(distributed::MeshCoordinateRange(mesh->shape()),
                              std::move(program));
}

// Points the stage program at `ref` and enqueues it.
iree_status_t EnqueueStage(distributed::MeshCommandQueue *cq, D2MStage &stage,
                           const iree_hal_buffer_ref_t &ref) {
  tt::tt_metal::Buffer *handle = iree_hal_tt_buffer_handle(ref.buffer);
  if (!handle || handle->page_size() != kD2MStageHalPageBytes ||
      handle->buffer_type() != metal::BufferType::DRAM)
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "D2M device staging needs a TT DRAM binding with %u-byte pages; "
        "set TT_IREE_D2M_DEVICE_STAGING=0 to stage through the host",
        kD2MStageHalPageBytes);
  uint32_t base = 0, offset = 0;
  IREE_RETURN_IF_ERROR(
      iree_hal_tt_get_interleaved_buffer_runtime_args(ref, &base, &offset));
  auto &program = stage.workload->get_programs().begin()->second;
  auto &common = metal::GetCommonRuntimeArgs(program, stage.kernel);
  common[0] = base;
  common[1] = offset;
  distributed::EnqueueMeshWorkload(*cq, *stage.workload, /*blocking=*/false);
  return iree_ok_status();
}

} // namespace tt_d2m
} // namespace

// Runs one D2M dispatch on `state`. Buffers, workloads and stages already in
// `state` are reused; missing ones are created. Inputs and results with a
// stage move on the device: their stage programs run before and after the
// list's commands. The others go through host staging buffers, which needs
// earlier device work to be finished (`inflight` is drained first). A
// device-only dispatch returns without waiting when `nonblocking` is set and
// leaves `inflight` pending.
static iree_status_t iree_hal_tt_run_d2m_program_list(
    iree_hal_tt_device_t *device, tt_d2m_ns(D2MProgramListDef_table_t) list,
    const iree_hal_tt_dispatch_command_t &cmd,
    iree_hal_buffer_binding_table_t binding_table,
    iree::hal::tenstorrent::D2MProgramListState *state,
    iree_hal_tt_inflight_t *inflight, bool nonblocking) {
  using namespace tt_d2m;
  using Clock = std::chrono::steady_clock;
  auto buffer_defs = tt_d2m_ns(D2MProgramListDef_buffers(list));
  auto programs = tt_d2m_ns(D2MProgramListDef_programs(list));
  auto commands = tt_d2m_ns(D2MProgramListDef_commands(list));
  const size_t buffer_count = tt_d2m_ns(D2MBufferDef_vec_len(buffer_defs));
  const size_t command_count = tt_d2m_ns(D2MCommand_vec_len(commands));
  const bool log = DebugEnv("TT_IREE_D2M_LOG");
  const bool timing = DebugEnv("TT_IREE_D2M_TIMING");
  if (!state->analyzed)
    AnalyzeStaging(list, state, log);
  if (!state->ready) {
    state->host.resize(buffer_count);
    state->device.resize(buffer_count);
    state->workloads.resize(command_count);
  }
  auto &host = state->host;
  auto &dev = state->device;
  distributed::MeshDevice *mesh = device->mesh_device.get();
  distributed::MeshCommandQueue *cq = device->mesh_cq;
  const bool wait = !state->device_only || !nonblocking;
  if (!state->device_only) {
    IREE_RETURN_IF_ERROR(iree_hal_tt_drain_inflight(device, inflight));
  }
  const Clock::time_point t_start = Clock::now();
  Clock::duration build_time{};

  auto resolve = [&](const tt_d2m_ns(D2MBindingRef_t) *binding,
                     iree_hal_buffer_ref_t *out_ref) -> iree_status_t {
    if (binding->binding >= cmd.binding_count)
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "D2M binding %u exceeds dispatch binding count %zu",
                              binding->binding, cmd.binding_count);
    iree_hal_buffer_ref_t ref = {};
    IREE_RETURN_IF_ERROR(iree_hal_tt_resolve_transfer_buffer_ref(
        binding_table, cmd.bindings[binding->binding], &ref));
    uint64_t byte_offset = binding->byte_offset;
    if (binding->byte_offset_constant) {
      const size_t constant_offset =
          static_cast<size_t>(binding->byte_offset_constant - 1) *
          sizeof(uint32_t);
      if (constant_offset + sizeof(uint32_t) > cmd.constants_length)
        return iree_make_status(
            IREE_STATUS_OUT_OF_RANGE,
            "D2M byte-offset constant ordinal %u exceeds %zu constant bytes",
            binding->byte_offset_constant - 1, cmd.constants_length);
      uint32_t dynamic_offset = 0;
      std::memcpy(&dynamic_offset, cmd.constants + constant_offset,
                  sizeof(dynamic_offset));
      byte_offset += dynamic_offset;
    }
    if (byte_offset > ref.length ||
        binding->byte_length > ref.length - byte_offset)
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "D2M binding range exceeds the binding");
    ref.offset += byte_offset;
    ref.length = binding->byte_length;
    *out_ref = ref;
    return iree_ok_status();
  };

  auto create_buffer = [&](uint32_t index) {
    if (dev[index])
      return;
    auto def = tt_d2m_ns(D2MBufferDef_vec_at(buffer_defs, index));
    DeviceBuffer buffer = CreateDeviceBuffer(mesh, def);
    if (log) {
      const bool l1 =
          tt_d2m_ns(D2MBufferDef_kind(def)) == tt_d2m_ns(D2MBufferKind_L1);
      std::fprintf(
          stderr,
          "tt-iree d2m: buffer %u %s addr=%llu size=%llu page=%llu "
          "per_bank=%llu compiler_addr=%llu\n",
          index, l1 ? "L1" : "DRAM",
          (unsigned long long)buffer.mesh->address(),
          (unsigned long long)buffer.mesh->size(),
          (unsigned long long)buffer.mesh->page_size(),
          (unsigned long long)(buffer.owner
                                   ? buffer.owner->aligned_size_per_bank()
                                   : 0),
          (unsigned long long)tt_d2m_ns(D2MBufferDef_address(def)));
    }
    if (buffer.owner)
      state->owners.push_back(std::move(buffer.owner));
    dev[index] = std::move(buffer.mesh);
  };
  auto enqueue_stage = [&](D2MStage &stage,
                           const tt_d2m_ns(D2MBindingRef_t) *binding)
      -> iree_status_t {
    if (!stage.workload) {
      const Clock::time_point t_build = Clock::now();
      BuildStageProgram(mesh, stage, *dev[stage.device_buffer]);
      build_time += Clock::now() - t_build;
    }
    iree_hal_buffer_ref_t ref;
    IREE_RETURN_IF_ERROR(resolve(binding, &ref));
    return EnqueueStage(cq, stage, ref);
  };

  // Inputs on host staging: HAL bindings -> dense host staging buffers.
  auto inputs = tt_d2m_ns(D2MProgramListDef_inputs(list));
  auto input_bindings = tt_d2m_ns(D2MProgramListDef_input_bindings(list));
  for (size_t i = 0; i < flatbuffers_uint32_vec_len(inputs); ++i) {
    if (state->input_stage[i] >= 0)
      continue;
    const uint32_t index = flatbuffers_uint32_vec_at(inputs, i);
    auto def = tt_d2m_ns(D2MBufferDef_vec_at(buffer_defs, index));
    iree_hal_buffer_ref_t ref;
    IREE_RETURN_IF_ERROR(
        resolve(tt_d2m_ns(D2MBindingRef_vec_at(input_bindings, i)), &ref));
    if (HostBytes(def) != ref.length)
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "D2M input %zu: %" PRIu64 " host bytes for a "
                              "%" PRIdsz "-byte binding",
                              i, HostBytes(def), ref.length);
    host[index].resize(ref.length);
    IREE_RETURN_IF_ERROR(iree_hal_buffer_map_read(ref.buffer, ref.offset,
                                                  host[index].data(),
                                                  ref.length));
  }
  const Clock::time_point t_staged_in = Clock::now();

  auto outputs = tt_d2m_ns(D2MProgramListDef_outputs(list));
  auto output_bindings = tt_d2m_ns(D2MProgramListDef_output_bindings(list));
  try {
    // Stage-ins write device buffers before any program runs: create every
    // device buffer first.
    if (!state->ready) {
      for (size_t c = 0; c < command_count; ++c) {
        const auto *command = tt_d2m_ns(D2MCommand_vec_at(commands, c));
        if (command->type == tt_d2m_ns(D2MCommandType_CREATE_BUFFER))
          create_buffer(command->dst);
      }
    }
    for (D2MStage &stage : state->stages) {
      if (stage.out)
        continue;
      IREE_RETURN_IF_ERROR(enqueue_stage(
          stage, tt_d2m_ns(D2MBindingRef_vec_at(input_bindings,
                                                stage.ordinal))));
    }

    for (size_t c = 0; c < command_count; ++c) {
      if (state->skip_command[c])
        continue;
      const auto *command = tt_d2m_ns(D2MCommand_vec_at(commands, c));
      const uint32_t src = command->src, dst = command->dst;
      switch (command->type) {
      case tt_d2m_ns(D2MCommandType_HOST_ALLOC): {
        // Zeroed on every dispatch: padding must read as zero even if an
        // earlier dispatch read device data over it.
        auto def = tt_d2m_ns(D2MBufferDef_vec_at(buffer_defs, dst));
        host[dst].assign(HostBytes(def), 0);
        break;
      }
      case tt_d2m_ns(D2MCommandType_CREATE_BUFFER):
        create_buffer(dst);
        break;
      case tt_d2m_ns(D2MCommandType_DEALLOCATE_BUFFER):
        // Kept for later dispatches (or, without the cache, until the state
        // is dropped after the queue finished): a later allocation must not
        // reuse memory an enqueued program still reads.
        break;
      case tt_d2m_ns(D2MCommandType_WRITE_BUFFER): {
        if (!dev[dst] || host[src].size() != dev[dst]->size())
          return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                  "D2M write of %zu host bytes into a "
                                  "%" PRIu64 "-byte buffer",
                                  host[src].size(),
                                  dev[dst] ? uint64_t(dev[dst]->size()) : 0);
        cq->enqueue_write_mesh_buffer(dev[dst], host[src].data(),
                                      /*blocking=*/false);
        break;
      }
      case tt_d2m_ns(D2MCommandType_READ_BUFFER): {
        if (!dev[src] || host[dst].size() != dev[src]->size())
          return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                  "D2M read of a %" PRIu64 "-byte buffer into "
                                  "%zu host bytes",
                                  dev[src] ? uint64_t(dev[src]->size()) : 0,
                                  host[dst].size());
        cq->enqueue_read_mesh_buffer(host[dst].data(), dev[src],
                                     /*blocking=*/true);
        break;
      }
      case tt_d2m_ns(D2MCommandType_HOST_COPY): {
        IREE_RETURN_IF_ERROR(HostCopy(
            tt_d2m_ns(D2MBufferDef_vec_at(buffer_defs, src)), host[src],
            tt_d2m_ns(D2MBufferDef_vec_at(buffer_defs, dst)), host[dst]));
        break;
      }
      case tt_d2m_ns(D2MCommandType_ENQUEUE_PROGRAM): {
        auto &workload = state->workloads[c];
        if (!workload) {
          const Clock::time_point t_build = Clock::now();
          metal::Program program;
          IREE_RETURN_IF_ERROR(BuildProgram(
              tt_d2m_ns(D2MProgramDef_vec_at(programs, command->program)),
              buffer_defs, dev, &program));
          workload = std::make_unique<distributed::MeshWorkload>();
          workload->add_program(distributed::MeshCoordinateRange(mesh->shape()),
                                std::move(program));
          build_time += Clock::now() - t_build;
        }
        distributed::EnqueueMeshWorkload(*cq, *workload, /*blocking=*/false);
        break;
      }
      case tt_d2m_ns(D2MCommandType_FINISH):
        // Orders host reads after device work; without host reads the
        // command queue already runs everything in order.
        if (!state->device_only)
          distributed::Finish(*cq);
        break;
      default:
        return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                                "D2M command type %u", command->type);
      }
    }

    for (D2MStage &stage : state->stages) {
      if (!stage.out)
        continue;
      IREE_RETURN_IF_ERROR(enqueue_stage(
          stage, tt_d2m_ns(D2MBindingRef_vec_at(output_bindings,
                                                stage.ordinal))));
    }
    if (wait)
      distributed::Finish(*cq);
    else
      inflight->pending = true;
  } catch (const std::exception &e) {
    return iree_make_status(IREE_STATUS_INTERNAL, "D2M dispatch failed: %s",
                            e.what());
  }
  const Clock::time_point t_executed = Clock::now();

  // Results on host staging: dense host staging buffers -> HAL bindings.
  for (size_t i = 0; i < flatbuffers_uint32_vec_len(outputs); ++i) {
    if (state->output_stage[i] >= 0)
      continue;
    const uint32_t index = flatbuffers_uint32_vec_at(outputs, i);
    iree_hal_buffer_ref_t ref;
    IREE_RETURN_IF_ERROR(
        resolve(tt_d2m_ns(D2MBindingRef_vec_at(output_bindings, i)), &ref));
    if (host[index].size() != ref.length)
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "D2M output %zu: %zu host bytes for a "
                              "%" PRIdsz "-byte binding",
                              i, host[index].size(), ref.length);
    IREE_RETURN_IF_ERROR(iree_hal_buffer_map_write(ref.buffer, ref.offset,
                                                   host[index].data(),
                                                   ref.length));
  }
  if (timing) {
    auto us = [](Clock::duration d) {
      return std::chrono::duration_cast<std::chrono::microseconds>(d).count();
    };
    const Clock::time_point t_end = Clock::now();
    std::fprintf(stderr,
                 "tt-iree d2m: timing cached=%d device_only=%d waited=%d "
                 "stage_in_us=%lld build_us=%lld execute_us=%lld "
                 "stage_out_us=%lld total_us=%lld\n",
                 state->ready ? 1 : 0, state->device_only ? 1 : 0,
                 wait ? 1 : 0, (long long)us(t_staged_in - t_start),
                 (long long)us(build_time),
                 (long long)us(t_executed - t_staged_in - build_time),
                 (long long)us(t_end - t_executed),
                 (long long)us(t_end - t_start));
  }
  state->ready = true;
  return iree_ok_status();
}

// Runs one D2M dispatch through the export's cached state (or a temporary one
// when the cache is disabled; such a dispatch always waits). A failed
// dispatch drops the cached state.
static iree_status_t iree_hal_tt_execute_d2m_program_list(
    iree_hal_tt_device_t *device, const iree_hal_tt_kernel_params_t *params,
    const iree_hal_tt_dispatch_command_t &cmd,
    iree_hal_buffer_binding_table_t binding_table,
    iree_hal_tt_inflight_t *inflight, bool nonblocking) {
  auto list = static_cast<tt_d2m_ns(D2MProgramListDef_table_t)>(
      params->d2m_program_list);
  if (!list)
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "D2M dispatch without a program list");
  using iree::hal::tenstorrent::D2MProgramCache;
  using iree::hal::tenstorrent::D2MProgramListState;
  std::shared_ptr<D2MProgramListState> state;
  auto *cache = static_cast<D2MProgramCache *>(params->d2m_program_cache);
  if (cache && iree::hal::tenstorrent::D2MProgramCacheEnabled()) {
    state = cache->state;
    if (!cache->registered) {
      std::lock_guard<std::mutex> lock(device->d2m_states_mutex);
      device->d2m_states.push_back(state);
      cache->registered = true;
    }
  } else {
    state = std::make_shared<D2MProgramListState>();
    nonblocking = false;
  }
  std::lock_guard<std::mutex> lock(state->mutex);
  iree_status_t status = iree_hal_tt_run_d2m_program_list(
      device, list, cmd, binding_table, state.get(), inflight, nonblocking);
  if (!iree_status_is_ok(status)) {
    // Programs may still be queued after an error; let them finish before
    // their buffers go away.
    iree_status_ignore(iree_hal_tt_drain_inflight(device, inflight));
    try {
      tt::tt_metal::distributed::Finish(*device->mesh_cq);
    } catch (...) {
    }
    state->Reset();
  }
  return status;
}

#undef tt_d2m_ns
