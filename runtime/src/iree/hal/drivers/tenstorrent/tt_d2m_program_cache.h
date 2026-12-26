// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Per-export state of TTEX v23 D2M program lists (hardware builds only).
//
// A D2M program list is static: its device buffers, circular buffers, kernels
// and kernel arguments do not depend on the HAL bindings, which only feed its
// inputs and take its results. The cache keeps the list's device buffers, one
// MeshWorkload per ENQUEUE_PROGRAM command and the stage programs that move
// inputs and results between the HAL bindings and the list's device buffers
// for the executable's lifetime. Later dispatches of the export only point the
// stage programs at their bindings and re-enqueue everything
// (tt_d2m_dispatch.inc). Device buffers are not released at the list's
// DEALLOCATE commands but kept for the next dispatch: a cached export holds
// all of its device buffers at once.
//
// The executable owns the state. The device also tracks it (weakly) and
// releases its TT-Metal objects before closing the mesh device, in case an
// executable outlives its device.
//
// TT_IREE_D2M_PROGRAM_CACHE=0 disables the cache: every dispatch then
// allocates, builds and releases everything.
//
// Resident constants. An input bound to an immutable HAL buffer
// (IREE_HAL_BUFFER_USAGE_SHARING_IMMUTABLE, which IREE sets on constant
// resources) has the same contents on every dispatch that binds the same
// range. The programs that only read such inputs (tilize, transpose, ...) then
// compute the same results every time. A fold plan groups them with their
// inputs; the group's frontier buffers are the results that other programs
// read. For each set of bindings of a group's inputs, a resident entry keeps
// a copy of the frontier buffers. A later dispatch with the same bindings
// skips the group's stage-ins and programs and points the other programs at
// the entry. Entries retain the HAL buffers they were made from, so a binding
// cannot name a different buffer while its entry exists.
//
// TT_IREE_D2M_RESIDENT_MB bounds the device memory of all entries (default
// 8192); 0 disables resident constants.

#ifndef IREE_HAL_DRIVERS_TENSTORRENT_TT_D2M_PROGRAM_CACHE_H_
#define IREE_HAL_DRIVERS_TENSTORRENT_TT_D2M_PROGRAM_CACHE_H_

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "iree/hal/api.h"
#include "tt-metalium/distributed.hpp"
#include "tt-metalium/host_api.hpp"

namespace iree::hal::tenstorrent {

// Device bytes held by resident entries, across all exports.
inline std::atomic<uint64_t> &D2MResidentBytes() {
  static std::atomic<uint64_t> bytes{0};
  return bytes;
}

inline uint64_t D2MResidentLimitBytes() {
  static const uint64_t limit = [] {
    const char *value = std::getenv("TT_IREE_D2M_RESIDENT_MB");
    uint64_t mb = 8192;
    if (value && value[0])
      mb = std::strtoull(value, nullptr, 10);
    return mb * 1024 * 1024;
  }();
  return limit;
}

// The BUFFER_ADDRESS runtime arguments of one kernel of a cached program, as
// (argument position, buffer index).
struct D2MAddressSlots {
  tt::tt_metal::KernelHandle kernel = 0;
  // The kernel's cores, for per-core runtime arguments.
  std::vector<tt::tt_metal::CoreCoord> cores;
  std::vector<std::pair<uint32_t, uint32_t>> common;
  std::vector<std::pair<uint32_t, uint32_t>> rt;
};

// Copies of a fold group's frontier buffers for one set of input bindings.
struct D2MResidentEntry {
  std::vector<std::shared_ptr<tt::tt_metal::Buffer>> owners;
  // Parallel to D2MFoldGroup::frontier.
  std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>> buffers;
  // The allocated HAL buffers of the key, retained.
  std::vector<iree_hal_buffer_t *> retained;
  uint64_t bytes = 0;

  D2MResidentEntry() = default;
  D2MResidentEntry(const D2MResidentEntry &) = delete;
  D2MResidentEntry &operator=(const D2MResidentEntry &) = delete;
  ~D2MResidentEntry() {
    buffers.clear();
    owners.clear();
    for (iree_hal_buffer_t *buffer : retained)
      iree_hal_buffer_release(buffer);
    D2MResidentBytes() -= bytes;
  }
};

struct D2MFoldGroup {
  // Input ordinals, ascending.
  std::vector<uint32_t> inputs;
  // Indices into D2MProgramListState::stages of the inputs' stage-ins.
  std::vector<uint32_t> stages;
  // ENQUEUE_PROGRAM command indices.
  std::vector<uint32_t> programs;
  // Buffers that programs outside the group read.
  std::vector<uint32_t> frontier;
  uint64_t frontier_bytes = 0;
  // Keyed by (allocated HAL buffer, byte offset, byte length) per input.
  std::map<std::vector<uint64_t>, std::unique_ptr<D2MResidentEntry>> entries;
};

// Fold groups for one set of immutable inputs (bit i: input i).
struct D2MFoldPlan {
  uint64_t mask = 0;
  std::vector<D2MFoldGroup> groups;
};

// A function input or result that a device program moves between its HAL
// binding and the D2M device buffer (tt_d2m_stage_kernel.h), replacing the
// host staging commands around it.
struct D2MStage {
  bool out = false;          // device buffer -> HAL binding
  uint32_t ordinal = 0;      // input or output ordinal
  uint32_t device_buffer = 0;
  uint32_t page_count = 0;
  uint32_t page_bytes = 0;
  // Common runtime args from the slot size on (tt_d2m_stage_kernel.h).
  std::vector<uint32_t> layout_args;
  std::unique_ptr<tt::tt_metal::distributed::MeshWorkload> workload;
  tt::tt_metal::KernelHandle kernel = 0;
};

struct D2MProgramListState {
  std::mutex mutex;
  // The export's kernel name, for profile rows.
  std::string export_name;
  // True once every command of the list ran successfully: the vectors below
  // then hold everything later dispatches need.
  bool ready = false;
  // Indexed by buffer index.
  std::vector<std::vector<uint8_t>> host;
  std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>> device;
  // Device-level allocations behind DRAM entries of `device`.
  std::vector<std::shared_ptr<tt::tt_metal::Buffer>> owners;
  // Indexed by command index; set for ENQUEUE_PROGRAM commands.
  std::vector<std::unique_ptr<tt::tt_metal::distributed::MeshWorkload>>
      workloads;
  // Per command, with `workloads`: buffer-address arguments by kernel.
  std::vector<std::vector<D2MAddressSlots>> address_slots;

  // Resident constants: set by the executor when the cache is on.
  bool resident_allowed = false;
  std::vector<std::unique_ptr<D2MFoldPlan>> fold_plans;
  // Per buffer: a frontier buffer of some fold plan. Its address arguments are
  // rewritten on every dispatch.
  std::vector<uint8_t> patchable;

  // Set by the first dispatch's analysis of the list.
  bool analyzed = false;
  // Every input and result moves on the device and no host command is left:
  // the dispatch can run without waiting for the queue.
  bool device_only = false;
  std::vector<D2MStage> stages;
  // Per command: replaced by a stage (or, for DEALLOCATE, a no-op).
  std::vector<uint8_t> skip_command;
  // Per input / output ordinal: index of its first stage in `stages`, or -1
  // for host staging. An input has one stage per device buffer it feeds.
  std::vector<int32_t> input_stage;
  std::vector<int32_t> output_stage;

  D2MProgramListState() = default;
  D2MProgramListState(const D2MProgramListState &) = delete;
  D2MProgramListState &operator=(const D2MProgramListState &) = delete;
  ~D2MProgramListState() { Reset(); }

  // Releases the TT-Metal objects: programs before the buffers they use, and
  // views before the allocations behind them. Callers hold `mutex`.
  void Reset() {
    ready = false;
    analyzed = false;
    device_only = false;
    stages.clear();
    skip_command.clear();
    input_stage.clear();
    output_stage.clear();
    workloads.clear();
    address_slots.clear();
    fold_plans.clear();
    patchable.clear();
    device.clear();
    owners.clear();
    host.clear();
  }
};

struct D2MProgramCache {
  std::shared_ptr<D2MProgramListState> state =
      std::make_shared<D2MProgramListState>();
  // Set once the device tracks `state`.
  bool registered = false;
};

// TT_IREE_D2M_DEVICE_STAGING=0 keeps every input and result on the host
// staging path.
inline bool D2MDeviceStagingEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("TT_IREE_D2M_DEVICE_STAGING");
    return !value || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

inline bool D2MProgramCacheEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("TT_IREE_D2M_PROGRAM_CACHE");
    return !value || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

} // namespace iree::hal::tenstorrent

#endif // IREE_HAL_DRIVERS_TENSTORRENT_TT_D2M_PROGRAM_CACHE_H_
