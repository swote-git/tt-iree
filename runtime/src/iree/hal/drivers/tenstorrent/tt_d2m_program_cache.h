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

#ifndef IREE_HAL_DRIVERS_TENSTORRENT_TT_D2M_PROGRAM_CACHE_H_
#define IREE_HAL_DRIVERS_TENSTORRENT_TT_D2M_PROGRAM_CACHE_H_

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "tt-metalium/distributed.hpp"
#include "tt-metalium/host_api.hpp"

namespace iree::hal::tenstorrent {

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
