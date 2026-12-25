# Copyright 2025 The tt-iree Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

message(STATUS "tt-iree: Configuring Tenstorrent HAL driver")

#-------------------------------------------------------------------------------
# Source files
#-------------------------------------------------------------------------------

set(TT_HAL_DRIVER_SRCS
  tt_driver.cc
  tt_device.cc
  tt_allocator.cc
  tt_buffer.cc
  tt_executable.cc
  tt_semaphore.cc
  tt_command_buffer.cc
  tt_executable_cache.cc
  tt_runtime_checkpoint.cc
  tt_runtime_profiler.cc
  registration/driver_module.c
)

set(TT_HAL_DRIVER_HDRS
  api.h
  tt_driver.h
  tt_device.h
  tt_native_dispatch.inc
  tt_d2m_dispatch.inc
  tt_d2m_program_cache.h
  tt_d2m_stage_kernel.h
  tt_native_partition.h
  tt_allocator.h
  tt_device_profiler.h
  tt_buffer.h
  tt_buffer_transfer.h
  tt_fill.h
  tt_fill_aot.h
  tt_fill_kernel.h
  tt_executable.h
  tt_semaphore.h
  tt_command_buffer.h
  tt_executable_cache.h
  tt_runtime_checkpoint.h
  tt_runtime_profiler.h
  registration/driver_module.h
)

#-------------------------------------------------------------------------------
# Build library
#-------------------------------------------------------------------------------

# Create HAL driver library
add_library(iree_hal_tenstorrent STATIC
  ${TT_HAL_DRIVER_SRCS}
  ${TT_HAL_DRIVER_HDRS}
)

# TT-Metal requires C++20 (CMAKE_CXX_STANDARD 20 in tt-metal/CMakeLists.txt).
target_compile_features(iree_hal_tenstorrent PRIVATE cxx_std_20)
# The driver does not use C++ modules and should not require clang-scan-deps.
set_property(TARGET iree_hal_tenstorrent PROPERTY CXX_SCAN_FOR_MODULES OFF)

if(TT_IREE_ENABLE_TTNN)
  target_include_directories(iree_hal_tenstorrent BEFORE
    PRIVATE
      "${TT_METAL_HOME}/tt_metal/api"
      "${TT_METAL_HOME}/tt_metal/api/tt-metalium"
      "${TT_METAL_HOME}/tt_metal"
      "${TT_METAL_HOME}/tt_metal/llrt"
      "${TT_METAL_HOME}/tt_metal/hostdevcommon/api"
      "${TT_METAL_HOME}/tt_stl"
      ${TT_METAL_INCLUDE_DIRS}
  )

  target_link_libraries(iree_hal_tenstorrent
    PRIVATE
      ${TT_METAL_LIBRARIES}
      "${TT_METAL_LIB_DIR}/libfmt.so"
      # ttsl containers (tt::tt_metal::Shape) used by D2M program lists.
      "${TT_METAL_LIB_DIR}/libtt_stl.so"
  )

  target_compile_definitions(iree_hal_tenstorrent
    PRIVATE
      SPDLOG_FMT_EXTERNAL=1
  )
  target_compile_options(iree_hal_tenstorrent PRIVATE -fsized-deallocation)
  set_target_properties(iree_hal_tenstorrent PROPERTIES
    BUILD_RPATH "${TT_METAL_LIB_DIR}"
    INSTALL_RPATH "${TT_METAL_LIB_DIR}"
  )
endif()

# Build transfer kernels offline even in runtime-only hardware builds. The HAL
# links only embedded artifacts, never the offline compiler or MLIR libraries.
if(TT_IREE_ENABLE_TTNN AND NOT TT_IREE_ENABLE_MOCK)
  get_filename_component(_TT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../.." ABSOLUTE)
  include("${_TT_ROOT}/cmake/tt_aot_compiler.cmake")
  tt_iree_add_aot_compiler()
  add_executable(tt-iree-transfer-aot "${_TT_ROOT}/tools/generate_transfer_aot.cc")
  target_compile_features(tt-iree-transfer-aot PRIVATE cxx_std_20)
  set_property(TARGET tt-iree-transfer-aot PROPERTY CXX_SCAN_FOR_MODULES OFF)
  target_include_directories(tt-iree-transfer-aot PRIVATE
    "${_TT_ROOT}/compiler/plugins/target/tenstorrent")
  target_link_libraries(tt-iree-transfer-aot PRIVATE TenstorrentAOTCompiler)
  set(_TT_FILL_AOT_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/tt_fill_aot_generated.cc")
  add_custom_command(OUTPUT "${_TT_FILL_AOT_SOURCE}"
    COMMAND "${CMAKE_COMMAND}" -E env
      "TT_METAL_CACHE=${CMAKE_CURRENT_BINARY_DIR}/fill-aot-cache"
      $<TARGET_FILE:tt-iree-transfer-aot> "${_TT_FILL_AOT_SOURCE}"
    DEPENDS tt-iree-transfer-aot "${CMAKE_CURRENT_SOURCE_DIR}/tt_fill_kernel.h"
    COMMENT "Offline-compiling embedded HAL fill kernels (Wormhole/Blackhole)"
    VERBATIM)
  target_sources(iree_hal_tenstorrent PRIVATE tt_device_profiler.cc tt_fill.cc
    "${_TT_FILL_AOT_SOURCE}")
endif()

# TTEX parsing is independent of TT-Metal and must also be available in mock
# builds so executable contract tests exercise the production parser.
# Expand the schema target's include dirs without adding it to IREE's install
# export set.
if(TARGET tt_executable_def_c_fbs)
  # Share validation with the descriptor builder without pulling HAL/Metal
  # dependencies into the schema library or requiring headers in non-TTEX builds.
  target_sources(iree_hal_tenstorrent PRIVATE ../../../schema/tt_spatial_plan.cc)
  target_include_directories(iree_hal_tenstorrent PRIVATE
    $<TARGET_PROPERTY:tt_executable_def_c_fbs,INTERFACE_INCLUDE_DIRECTORIES>
  )
  target_link_libraries(iree_hal_tenstorrent PRIVATE flatcc::runtime)
  add_dependencies(iree_hal_tenstorrent tt_executable_def_gen)
  target_compile_definitions(iree_hal_tenstorrent PRIVATE TT_IREE_ENABLE_TTEX=1)
  message(STATUS "  TTEX FlatBuffer support: enabled")
else()
  message(STATUS "  TTEX FlatBuffer support: disabled (schema not built)")
endif()

# Set include directories
# Resolve to absolute path so CMake doesn't warn about relative INTERFACE paths.
get_filename_component(_TT_IREE_RUNTIME_SRC
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
target_include_directories(iree_hal_tenstorrent
  PUBLIC
    # runtime/src — allows: #include "iree/hal/drivers/tenstorrent/tt_buffer.h"
    $<BUILD_INTERFACE:${_TT_IREE_RUNTIME_SRC}>
    $<INSTALL_INTERFACE:include>
)

# Link against IREE HAL
# Note: These targets come from the IREE submodule
target_link_libraries(iree_hal_tenstorrent
  PUBLIC
    iree_base_base
    iree_hal_hal
    iree_hal_utils_files
    iree_hal_utils_semaphore_base
)

# Add math library (for sqrt in tile conversion)
target_link_libraries(iree_hal_tenstorrent
  PRIVATE
    m
)

#-------------------------------------------------------------------------------
# Compile definitions
#-------------------------------------------------------------------------------

# Mock mode flag (already set globally, but repeat for clarity)
if(TT_IREE_ENABLE_MOCK)
  target_compile_definitions(iree_hal_tenstorrent
    PRIVATE
      TT_IREE_ENABLE_MOCK=1
  )
endif()

# TTNN flag (for future hardware mode)
if(TT_IREE_ENABLE_TTNN)
  target_compile_definitions(iree_hal_tenstorrent
    PRIVATE
      TT_IREE_ENABLE_TTNN=1
  )
endif()

#-------------------------------------------------------------------------------
# Installation
#-------------------------------------------------------------------------------

# When included by IREE via iree_register_external_hal_driver(SOURCE_DIR ...),
# the directory inherits IREE_INSTALL_LIBRARY_TARGETS_DEFAULT_COMPONENT and
# IREE_INSTALL_LIBRARY_TARGETS_DEFAULT_EXPORT_SET from the drivers/ scope.
# iree_install_targets() adds iree_hal_tenstorrent to IREE's export set so that
# the CMake generate step doesn't error on missing export set membership.
if(COMMAND iree_install_targets)
  iree_install_targets(
    TARGETS iree_hal_tenstorrent
    HDRS    ${TT_HAL_DRIVER_HDRS}
  )
else()
  install(FILES ${TT_HAL_DRIVER_HDRS}
    DESTINATION include/iree/hal/drivers/tenstorrent
  )
  install(TARGETS iree_hal_tenstorrent
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
  )
endif()

#-------------------------------------------------------------------------------
# Status
#-------------------------------------------------------------------------------

message(STATUS "  Tenstorrent HAL driver configured")
message(STATUS "    Mock mode: ${TT_IREE_ENABLE_MOCK}")
message(STATUS "    TTNN mode: ${TT_IREE_ENABLE_TTNN}")
message(STATUS "    Source files: ${TT_HAL_DRIVER_SRCS}")
