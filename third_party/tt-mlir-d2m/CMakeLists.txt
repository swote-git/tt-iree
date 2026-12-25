# Copyright 2026 The tt-iree Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Vendored D2M subset of tt-mlir (see README.md), built against IREE's
# LLVM/MLIR. Added from iree_compiler_plugin.cmake, where MLIR targets and the
# MLIR tablegen functions are available.

set(TT_D2M_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(TT_D2M_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR})
set(TT_D2M_TOOLS_DIR ${TT_D2M_BINARY_DIR}/bin)

list(APPEND CMAKE_MODULE_PATH ${TT_D2M_SOURCE_DIR}/cmake/modules)
include(${TT_D2M_SOURCE_DIR}/cmake/tt_mlir_d2m.cmake)

# mlir_tablegen() takes its -I paths from INCLUDE_DIRECTORIES.
include_directories(
  ${TT_D2M_SOURCE_DIR}/include
  ${TT_D2M_BINARY_DIR}/include
  ${MLIR_INCLUDE_DIRS}
  ${LLVM_INCLUDE_DIRS}
)

foreach(_dir
    include/ttmlir/Dialect/TTCore
    include/ttmlir/Dialect/TTIR
    include/ttmlir/Dialect/D2M
    include/ttmlir/Dialect/TTKernel
    include/ttmlir/Dialect/TTMetal
    include/ttmlir/Conversion
    include/ttmlir/Target/TTKernel
    lib/Dialect/TTCore
    lib/Dialect/TTIR
    lib/Dialect/D2M
    lib/Dialect/TTKernel
    lib/Dialect/TTMetal
    lib/Dialect/Linalg
    lib/Conversion/LinalgToD2M
    lib/Conversion/ArithToD2MTileOps
    lib/Conversion/MathToD2MTileOps
    lib/Conversion/TTIRToTTIRDecomposition
    lib/Conversion/TTIRToD2M
    lib/Conversion/D2MToTTKernel
    lib/Conversion/D2MToTTMetal
    lib/Conversion/TTKernelToEmitC
    lib/Target/TTKernel
  )
  add_subdirectory(${_dir})
endforeach()

tt_d2m_finalize_dependencies()

add_subdirectory(tools)

# Lit tests (test/ttmlir/...). tt-iree's test/d2m registers them with ctest.
configure_file(test/lit.site.cfg.py.in ${TT_D2M_BINARY_DIR}/test/lit.site.cfg.py @ONLY)
set(TT_IREE_D2M_LIT_DIR ${TT_D2M_BINARY_DIR}/test CACHE INTERNAL
    "Build directory of the vendored D2M lit tests")
set(TT_IREE_D2M_LLVM_LIT ${LLVM_TOOLS_BINARY_DIR}/llvm-lit CACHE INTERNAL
    "llvm-lit of IREE's LLVM build")
