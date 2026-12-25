// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Per-export state of TTEX v23 D2M program lists (hardware builds only).
//
// A D2M program list is static: its device buffers, circular buffers, kernels
// and kernel arguments do not depend on the HAL bindings, which only feed the
// host staging buffers. The cache keeps the list's device buffers and one
// MeshWorkload per ENQUEUE_PROGRAM command for the executable's lifetime, so
// later dispatches of the export only stage inputs, re-enqueue the workloads
// and read back the results (tt_d2m_dispatch.inc). Device buffers are not
// released at the list's DEALLOCATE commands but kept for the next dispatch:
// a cached export holds all of its device buffers at once.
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

  // Releases the TT-Metal objects: programs before the buffers they use, and
  // views before the allocations behind them. Callers hold `mutex`.
  void Reset() {
    ready = false;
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

inline bool D2MProgramCacheEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("TT_IREE_D2M_PROGRAM_CACHE");
    return !value || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

} // namespace iree::hal::tenstorrent

#endif // IREE_HAL_DRIVERS_TENSTORRENT_TT_D2M_PROGRAM_CACHE_H_
