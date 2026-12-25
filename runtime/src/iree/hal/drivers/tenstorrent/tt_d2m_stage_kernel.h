// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Data-movement kernel that moves a D2M dispatch input or result between its
// HAL binding and the D2M device buffer the program list reads or fills,
// replacing the host staging path (tt_d2m_dispatch.inc).
//
// The HAL side is a dense row-major tensor at a byte offset of a HAL buffer
// (interleaved DRAM, 2048-byte pages). The device side is a D2M row-major
// buffer whose page p holds bytes [p * page_bytes, (p + 1) * page_bytes) of the
// tensor's padded host layout. Each page lies within one padded innermost row,
// so a prefix of it is one contiguous dense run and the rest is padding: zero
// on stage-in, dropped on stage-out. Each core moves a contiguous page range.
//
// NOC transfers keep the low address bits of source and destination equal
// (64 bytes covers both L1 and DRAM alignment), which lets writes cover exact
// byte ranges without touching neighbouring tensors of the HAL buffer. Runs
// whose HAL offset does not match their L1 slot go through a shift buffer.
//
// Compile-time args: HAL accessor, device accessor, stage-out flag, pages per
//   chunk.
// Common runtime args: HAL base address, region byte offset, device base
//   address, slot bytes, page bytes, element bytes, page elements, pages per
//   padded row, innermost logical size, outer rank, then (padded, logical)
//   per outer dimension, outermost first.
// Runtime args: first page, end page.

#ifndef IREE_HAL_DRIVERS_TENSTORRENT_TT_D2M_STAGE_KERNEL_H_
#define IREE_HAL_DRIVERS_TENSTORRENT_TT_D2M_STAGE_KERNEL_H_

#include <cstdint>

namespace iree::hal::tenstorrent {

inline constexpr uint32_t kD2MStageHalPageBytes = 2048;
inline constexpr uint32_t kD2MStageAlignBytes = 64;
// Common runtime args before the outer dimensions.
inline constexpr uint32_t kD2MStageFixedArgs = 10;

inline constexpr char kD2MStageSource[] = R"ttd2mstage(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kHalPage = 2048;
constexpr uint32_t kAlign = 64;

void copy_l1(uint32_t dst, uint32_t src, uint32_t n) {
  if (((dst | src | n) & 3) == 0) {
    auto *d = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(dst);
    auto *s = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(src);
    for (uint32_t i = 0; i < n / 4; ++i) d[i] = s[i];
  } else if (((dst | src | n) & 1) == 0) {
    auto *d = reinterpret_cast<volatile tt_l1_ptr uint16_t *>(dst);
    auto *s = reinterpret_cast<volatile tt_l1_ptr uint16_t *>(src);
    for (uint32_t i = 0; i < n / 2; ++i) d[i] = s[i];
  } else {
    auto *d = reinterpret_cast<volatile tt_l1_ptr uint8_t *>(dst);
    auto *s = reinterpret_cast<volatile tt_l1_ptr uint8_t *>(src);
    for (uint32_t i = 0; i < n; ++i) d[i] = s[i];
  }
}

void zero_l1(uint32_t dst, uint32_t n) {
  auto *b = reinterpret_cast<volatile tt_l1_ptr uint8_t *>(dst);
  uint32_t i = 0;
  for (; i < n && ((dst + i) & 3); ++i) b[i] = 0;
  auto *w = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(dst + i);
  const uint32_t words = (n - i) / 4;
  for (uint32_t k = 0; k < words; ++k) w[k] = 0;
  for (i += words * 4; i < n; ++i) b[i] = 0;
}
}  // namespace

void kernel_main() {
  constexpr auto hal_args = TensorAccessorArgs<0>();
  constexpr auto dev_args =
      TensorAccessorArgs<hal_args.next_compile_time_args_offset()>();
  constexpr uint32_t kFlags = dev_args.next_compile_time_args_offset();
  constexpr bool kStageOut = get_compile_time_arg_val(kFlags) != 0;
  constexpr uint32_t kChunk = get_compile_time_arg_val(kFlags + 1);

  const uint32_t hal_base = get_common_arg_val<uint32_t>(0);
  const uint32_t region = get_common_arg_val<uint32_t>(1);
  const uint32_t dev_base = get_common_arg_val<uint32_t>(2);
  const uint32_t slot_bytes = get_common_arg_val<uint32_t>(3);
  const uint32_t page_bytes = get_common_arg_val<uint32_t>(4);
  const uint32_t elem_bytes = get_common_arg_val<uint32_t>(5);
  const uint32_t page_elems = get_common_arg_val<uint32_t>(6);
  const uint32_t pages_per_row = get_common_arg_val<uint32_t>(7);
  const uint32_t inner = get_common_arg_val<uint32_t>(8);
  const uint32_t outer_rank = get_common_arg_val<uint32_t>(9);

  const auto hal = TensorAccessor(hal_args, hal_base, kHalPage);
  const auto dev = TensorAccessor(dev_args, dev_base);
  const uint32_t first = get_arg_val<uint32_t>(0);
  const uint32_t end = get_arg_val<uint32_t>(1);
  const uint32_t slots = (get_write_ptr(0) + kAlign - 1) & ~(kAlign - 1);
  const uint32_t shift = slots + kChunk * slot_bytes;

  // Dense bytes at the start of `page` and their byte offset in the tensor.
  auto locate = [&](uint32_t page, uint32_t &dense_offset) -> uint32_t {
    uint32_t row = page / pages_per_row;
    const uint32_t c0 = (page % pages_per_row) * page_elems;
    if (c0 >= inner) return 0;
    uint32_t dense_row = 0, scale = 1;
    for (uint32_t d = outer_rank; d-- > 0;) {
      const uint32_t padded = get_common_arg_val<uint32_t>(10 + 2 * d);
      const uint32_t logical = get_common_arg_val<uint32_t>(11 + 2 * d);
      const uint32_t index = d ? row % padded : row;
      row = d ? row / padded : 0;
      if (index >= logical) return 0;
      dense_row += index * scale;
      scale *= logical;
    }
    if (row) return 0;
    uint32_t count = inner - c0;
    if (count > page_elems) count = page_elems;
    dense_offset = (dense_row * inner + c0) * elem_bytes;
    return count * elem_bytes;
  };

  for (uint32_t base = first; base < end; base += kChunk) {
    const uint32_t count = end - base < kChunk ? end - base : kChunk;
    if constexpr (!kStageOut) {
      for (uint32_t i = 0; i < count; ++i) {
        const uint32_t slot = slots + i * slot_bytes;
        uint32_t dense = 0;
        const uint32_t len = locate(base + i, dense);
        for (uint32_t q = 0; q < len;) {
          const uint32_t at = region + dense + q;
          const uint32_t in_page = at % kHalPage;
          uint32_t n = kHalPage - in_page;
          if (n > len - q) n = len - q;
          const uint64_t src = hal.get_noc_addr(at / kHalPage, in_page);
          const uint32_t dst = slot + q;
          if (((static_cast<uint32_t>(src) ^ dst) & (kAlign - 1)) == 0) {
            noc_async_read(src, dst, n);
          } else {
            const uint32_t staged =
                shift + (static_cast<uint32_t>(src) & (kAlign - 1));
            noc_async_read(src, staged, n);
            noc_async_read_barrier();
            copy_l1(dst, staged, n);
          }
          q += n;
        }
        zero_l1(slot + len, page_bytes - len);
      }
      noc_async_read_barrier();
      for (uint32_t i = 0; i < count; ++i)
        noc_async_write(slots + i * slot_bytes, dev.get_noc_addr(base + i),
                        page_bytes);
      noc_async_write_barrier();
    } else {
      for (uint32_t i = 0; i < count; ++i) {
        uint32_t dense = 0;
        const uint32_t len = locate(base + i, dense);
        if (len)
          noc_async_read(dev.get_noc_addr(base + i), slots + i * slot_bytes,
                         len);
      }
      noc_async_read_barrier();
      for (uint32_t i = 0; i < count; ++i) {
        const uint32_t slot = slots + i * slot_bytes;
        uint32_t dense = 0;
        const uint32_t len = locate(base + i, dense);
        for (uint32_t q = 0; q < len;) {
          const uint32_t at = region + dense + q;
          const uint32_t in_page = at % kHalPage;
          uint32_t n = kHalPage - in_page;
          if (n > len - q) n = len - q;
          const uint64_t dst = hal.get_noc_addr(at / kHalPage, in_page);
          const uint32_t src = slot + q;
          if (((static_cast<uint32_t>(dst) ^ src) & (kAlign - 1)) == 0) {
            noc_async_write(src, dst, n);
          } else {
            noc_async_write_barrier();
            const uint32_t staged =
                shift + (static_cast<uint32_t>(dst) & (kAlign - 1));
            copy_l1(staged, src, n);
            noc_async_write(staged, dst, n);
          }
          q += n;
        }
      }
      noc_async_write_barrier();
    }
  }
}
)ttd2mstage";

} // namespace iree::hal::tenstorrent

#endif // IREE_HAL_DRIVERS_TENSTORRENT_TT_D2M_STAGE_KERNEL_H_
