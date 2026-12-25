# Copyright 2025 The tt-iree Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Tenstorrent HAL target backend compiler plugin.
# Depends on tt_executable_builder_util from runtime/src/iree/schema/.

message(STATUS "tt-iree: Configuring Tenstorrent compiler target plugin")

add_library(TenstorrentTarget STATIC
  TenstorrentAOTCompiler.h
  TenstorrentEncoding.h
  TenstorrentEncoding.cpp
  TenstorrentPreprocessingPass.h
  TenstorrentPreprocessingPass.cpp
  TenstorrentTarget.h
  TenstorrentTarget.cpp
  TenstorrentRegistration.cpp
)

if(TT_IREE_ENABLE_TTNN)
  include("${CMAKE_CURRENT_SOURCE_DIR}/../../../../cmake/tt_aot_compiler.cmake")
  tt_iree_add_aot_compiler()
  target_compile_definitions(TenstorrentTarget PRIVATE TT_IREE_ENABLE_AOT=1)
  target_link_libraries(TenstorrentTarget PUBLIC TenstorrentAOTCompiler)
endif()

target_include_directories(TenstorrentTarget
  PUBLIC
    # Own directory: makes #include "TenstorrentTarget.h" work in sibling files
    ${CMAKE_CURRENT_SOURCE_DIR}
    # IREE compiler headers: iree/compiler/Dialect/HAL/...
    # IREE_SOURCE_DIR is set by IREE's own CMakeLists when IREE is the top-level project.
    ${IREE_SOURCE_DIR}/compiler/src
)

target_link_libraries(TenstorrentTarget
  PUBLIC
    iree_compiler_Codegen_Common_Common
    iree_compiler_Codegen_ExternalInterfaces_ExternalModels
    iree_compiler_Dialect_HAL_Target_Target
    iree_compiler_PluginAPI_PluginAPI
    MLIRPass
    MLIRIR
    MLIRSupport
    tt_executable_builder_util
)

# Dispatches compiled by the vendored tt-mlir D2M compiler.
if(TT_IREE_BUILD_D2M)
  target_sources(TenstorrentTarget PRIVATE
    TenstorrentD2M.h
    TenstorrentD2M.cpp
    TenstorrentD2MSerializer.cpp
  )
  target_compile_definitions(TenstorrentTarget PRIVATE TT_IREE_ENABLE_D2M=1)
  # The vendored code is built with assertions; its headers rely on them too.
  set_source_files_properties(TenstorrentD2M.cpp TenstorrentD2MSerializer.cpp
    PROPERTIES
    COMPILE_OPTIONS "-UNDEBUG;-Wno-deprecated-declarations")
  get_property(_tt_d2m_libs GLOBAL PROPERTY TT_D2M_LIBRARIES)
  target_link_libraries(TenstorrentTarget PRIVATE
    ${_tt_d2m_libs}
    MLIRAffineTransforms
    MLIRArithTransforms
    MLIRBufferizationTransforms
    MLIREmitCTransforms
    MLIRFuncInlinerExtension
    MLIRLinalgDialect
    MLIRLinalgTransforms
    MLIRMLProgramDialect
    MLIRMemRefTransforms
    MLIRParser
    MLIRSCFTransforms
    MLIRTensorTransforms
    MLIRVectorTransforms
    MLIRTransforms
  )
endif()

target_compile_features(TenstorrentTarget PUBLIC cxx_std_17)

set_target_properties(TenstorrentTarget PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)

# Match IREE compiler build flags: no RTTI, no exceptions, hidden visibility.
target_compile_options(TenstorrentTarget PRIVATE
  -fno-rtti
  -fno-exceptions
  -fvisibility=hidden
)
