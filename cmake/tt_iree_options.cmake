# Copyright 2025 The tt-iree Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Shared build options for tt-iree plugins.
# Included by iree_compiler_plugin.cmake and iree_runtime_plugin.cmake.

option(TT_IREE_ENABLE_MOCK "Enable mock mode (no hardware required)" OFF)
option(TT_IREE_ENABLE_TTNN "Enable TT-Metal/TTNN hardware integration" ON)
option(TT_IREE_BUILD_D2M
  "Build the vendored tt-mlir D2M compiler (third_party/tt-mlir-d2m)" ON)
