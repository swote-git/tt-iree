# Copyright 2026 The tt-iree Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# ttmlir-opt / ttmlir-translate equivalents for the vendored subset. The lit
# tests use them under the tt-mlir names. They are built by default although
# IREE's tree (which includes this directory) is EXCLUDE_FROM_ALL.

get_property(_tt_d2m_libs GLOBAL PROPERTY TT_D2M_LIBRARIES)

add_executable(tt-iree-d2m-opt tt-iree-d2m-opt.cpp)
target_link_libraries(tt-iree-d2m-opt PRIVATE
  ${_tt_d2m_libs}
  MLIROptLib
  MLIRLinalgDialect
  MLIRMLProgramDialect
  MLIRAffineToStandard
  MLIRQuantDialect
  MLIRAffineTransforms
  MLIRArithTransforms
  MLIRBufferizationTransforms
  MLIREmitCTransforms
  MLIRFuncInlinerExtension
  MLIRLinalgTransforms
  MLIRMemRefTransforms
  MLIRSCFTransforms
  MLIRTensorTransforms
  MLIRVectorTransforms
  MLIRTransforms
)

add_executable(tt-iree-d2m-translate tt-iree-d2m-translate.cpp)
target_link_libraries(tt-iree-d2m-translate PRIVATE
  ${_tt_d2m_libs}
  MLIRTranslateLib
  MLIRLinalgDialect
)

foreach(_tool tt-iree-d2m-opt tt-iree-d2m-translate)
  target_compile_options(${_tool} PRIVATE ${TT_D2M_COMPILE_OPTIONS})
  set_target_properties(${_tool} PROPERTIES
    EXCLUDE_FROM_ALL FALSE
    RUNTIME_OUTPUT_DIRECTORY ${TT_D2M_TOOLS_DIR}
  )
endforeach()

# The lit tests also need these LLVM tools; IREE does not build all of them.
add_dependencies(tt-iree-d2m-opt FileCheck not count)
