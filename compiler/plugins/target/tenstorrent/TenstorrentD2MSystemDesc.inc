// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// ttcore.system_desc of a Blackhole P100A (worker grid 10x11, rows x columns;
// 7 DRAM channels), as ttrt's query reports it for this device. The vendored
// D2M compiler cannot read .ttsys files (no flatbuffers), so the plugin sets
// this attribute on the module it compiles. Captured from a tt-mlir compile
// with the device's system_desc.ttsys on 2026-11-26.

static constexpr const char kTenstorrentP100ASystemDesc[] =
    R"ttdesc(#ttcore.system_desc<[{role = host, target_triple = "x86_64-pc-linux"}], [{arch = <blackhole>, grid = 10x11, coord_translation_offsets = 2x1, l1_size = 1572864, num_dram_channels = 7, dram_channel_size = 4278190080, noc_l1_address_align_bytes = 16, pcie_address_align_bytes = 64, noc_dram_address_align_bytes = 64, l1_unreserved_base = 111616, erisc_l1_unreserved_base = 88896, dram_unreserved_base = 5848704, dram_unreserved_end = 4276276608, supported_data_types = [<f32>, <f16>, <bf16>, <bfp_f8>, <bfp_bf8>, <bfp_f4>, <bfp_bf4>, <bfp_f2>, <bfp_bf2>, <u32>, <u16>, <u8>, <si32>], supported_tile_sizes = [ 4x16,  16x16,  32x16,  4x32,  16x32,  32x32], dst_physical_size_tiles = 16, num_cbs = 64, num_compute_threads = 1, num_datamovement_threads = 2, dram_grid = 1x7, dram_bank_to_logical_worker_noc0 = [(9, 0), (0, 0), (7, 0), (9, 6), (1, 6), (6, 6), (4, 6)], dram_bank_to_logical_worker_noc1 = [(0, 0), (8, 0), (2, 0), (0, 6), (8, 6), (2, 6), (5, 6)]}], [0], [1 : i32], [ 0x0x0x0]>)ttdesc";
