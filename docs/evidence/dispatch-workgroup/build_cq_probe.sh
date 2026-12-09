#!/usr/bin/env bash
# Copyright 2026 The tt-iree Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Builds and runs cq_probe.cc against the tt-metal submodule's Release build.
# Usage: build_cq_probe.sh OUTPUT_DIR
# Needs a Blackhole device. The result lines start with "[" or "worker grid".
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "${1:?usage: build_cq_probe.sh OUTPUT_DIR}")
M=${TT_METAL_ROOT:-$(cd "$here/../../.." && pwd)/third_party/tt-metal}
mkdir -p "$out"
clang++ -DARCH_BLACKHOLE=1 -DSPDLOG_FMT_EXTERNAL=1 -DTT_METAL_VERSIM_DISABLED=1 \
  -I"$M/build_Release/include" -I"$M/build_Release/include/metalium-thirdparty" \
  -I"$M" -I"$M/tt_metal" -I"$M/tt_metal/api" -I"$M/tt_metal/include" \
  -I"$M/tt_metal/common" -I"$M/tt_metal/hw/inc" -I"$M/tt_metal/hw/inc/blackhole" \
  -I"$M/tt_metal/third_party/umd" -I"$M/tt_metal/third_party/fmt" \
  -O2 -std=gnu++20 "$here/cq_probe.cc" -o "$out/cq_probe" \
  -Wl,-rpath,"$M/build_Release/lib" "$M/build_Release/lib/libtt_metal.so" \
  "$M/build_Release/lib/libfmt.so" -ldl
TT_METAL_RUNTIME_ROOT=$M "$out/cq_probe" 2>&1 | tee "$out/run.log" | grep -E '^(worker grid|\[)'
