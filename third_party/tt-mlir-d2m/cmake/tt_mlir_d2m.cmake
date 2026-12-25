# Copyright 2026 The tt-iree Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Build helpers for the vendored tt-mlir D2M subset.
#
# tt_d2m_add_library() takes the arguments of MLIR's add_mlir_*_library() and
# makes a plain static library. MLIR's own functions would put the libraries
# into MLIR's install/export set (LLVM_INSTALL_TOOLCHAIN_ONLY is OFF in IREE's
# bundled LLVM); these libraries are linked into the tt-iree compiler plugin
# and are never installed.

set(TT_D2M_COMPILE_OPTIONS
  -fno-rtti
  -fno-exceptions
  -fvisibility=hidden
  # tt-mlir always builds with assertions (-UNDEBUG, also in Release) and some
  # of its code computes results inside assert(), e.g. the broadcast shape in
  # TTIR/Transforms/Broadcast.cpp. Keep assertions on to match. IREE's LLVM
  # itself is built with NDEBUG; layouts do not depend on it
  # (LLVM_ENABLE_ABI_BREAKING_CHECKS does).
  -UNDEBUG
  # tt-mlir targets an older LLVM. The OpBuilder::create<Op>() deprecation is
  # silenced until the builder calls are converted.
  -Wno-deprecated-declarations
)

function(tt_d2m_add_library name)
  cmake_parse_arguments(ARG
    "ENABLE_AGGREGATION;DISABLE_INSTALL;EXCLUDE_FROM_LIBMLIR;PARTIAL_SOURCES_INTENDED;SHARED;OBJECT"
    ""
    "ADDITIONAL_HEADERS;ADDITIONAL_HEADER_DIRS;DEPENDS;LINK_COMPONENTS;LINK_LIBS"
    ${ARGN})
  add_library(${name} STATIC ${ARG_UNPARSED_ARGUMENTS} ${ARG_ADDITIONAL_HEADERS})
  set_target_properties(${name} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_options(${name} PRIVATE ${TT_D2M_COMPILE_OPTIONS})
  target_compile_definitions(${name} PUBLIC TTMLIR_NO_FLATBUFFERS=1)
  target_include_directories(${name} PUBLIC
    ${TT_D2M_SOURCE_DIR}/include
    ${TT_D2M_BINARY_DIR}/include
  )
  if(ARG_DEPENDS)
    add_dependencies(${name} ${ARG_DEPENDS})
  endif()
  if(ARG_LINK_COMPONENTS)
    llvm_map_components_to_libnames(_llvm_libs ${ARG_LINK_COMPONENTS})
    target_link_libraries(${name} PUBLIC ${_llvm_libs})
  endif()
  if(ARG_LINK_LIBS)
    list(GET ARG_LINK_LIBS 0 _first)
    if(NOT _first MATCHES "^(PUBLIC|PRIVATE|INTERFACE)$")
      list(PREPEND ARG_LINK_LIBS PUBLIC)
    endif()
    target_link_libraries(${name} ${ARG_LINK_LIBS})
  endif()
  set_property(GLOBAL APPEND PROPERTY TT_D2M_LIBRARIES ${name})
endfunction()

# Make every vendored library depend on every tablegen target of the subtree.
# tt-mlir lists most of these in DEPENDS; this covers headers reached through
# other headers.
function(tt_d2m_finalize_dependencies)
  set(_incgen)
  set(_dirs ${TT_D2M_SOURCE_DIR})
  while(_dirs)
    list(POP_FRONT _dirs _dir)
    get_property(_targets DIRECTORY ${_dir} PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_t ${_targets})
      if(_t MATCHES "IncGen$|GeneratedLLKHeaders$")
        list(APPEND _incgen ${_t})
      endif()
    endforeach()
    get_property(_subdirs DIRECTORY ${_dir} PROPERTY SUBDIRECTORIES)
    list(APPEND _dirs ${_subdirs})
  endwhile()
  add_custom_target(TTD2MIncGen DEPENDS ${_incgen})
  get_property(_libs GLOBAL PROPERTY TT_D2M_LIBRARIES)
  foreach(_lib ${_libs})
    add_dependencies(${_lib} TTD2MIncGen)
  endforeach()
endfunction()
