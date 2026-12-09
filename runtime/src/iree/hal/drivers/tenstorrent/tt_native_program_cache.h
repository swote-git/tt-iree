// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Per-export cache of native descriptor programs (hardware builds only).
//
// A native dispatch program (circular buffers, kernels, core grid and the
// per-core work partition) depends only on the export and its workgroup
// count. Between dispatches of the same export only the buffer runtime args
// change. The cache keeps one MeshWorkload per (export, grid) and rewrites
// those args in place before each enqueue. TT-Metal snapshots runtime args at
// enqueue, so rewriting them after a completed or queued enqueue is safe.
//
// TT_IREE_NATIVE_PROGRAM_CACHE=0 disables the cache: every dispatch then
// builds and drops its program, as before.

#ifndef IREE_HAL_DRIVERS_TENSTORRENT_TT_NATIVE_PROGRAM_CACHE_H_
#define IREE_HAL_DRIVERS_TENSTORRENT_TT_NATIVE_PROGRAM_CACHE_H_

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "tt-metalium/distributed.hpp"
#include "tt-metalium/host_api.hpp"

namespace iree::hal::tenstorrent {

struct NativeProgramCacheEntry {
  uint32_t cols = 0;
  uint32_t rows = 0;
  tt::tt_metal::distributed::MeshWorkload workload;
  tt::tt_metal::KernelHandle reader = 0;
  tt::tt_metal::KernelHandle writer = 0;
  // True when the writer's runtime args also start with the buffer args.
  bool writer_has_buffer_args = false;
  // Buffer runtime args (address, byte offset per tensor slot) last written.
  std::vector<uint32_t> buffer_args;
};

struct NativeProgramCache {
  std::vector<std::unique_ptr<NativeProgramCacheEntry>> entries;

  NativeProgramCacheEntry *Find(uint32_t cols, uint32_t rows) {
    for (auto &entry : entries)
      if (entry->cols == cols && entry->rows == rows)
        return entry.get();
    return nullptr;
  }
};

inline bool NativeProgramCacheEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("TT_IREE_NATIVE_PROGRAM_CACHE");
    return !value || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

} // namespace iree::hal::tenstorrent

#endif // IREE_HAL_DRIVERS_TENSTORRENT_TT_NATIVE_PROGRAM_CACHE_H_
