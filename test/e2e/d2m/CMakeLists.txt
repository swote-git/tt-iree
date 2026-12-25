# Copyright 2026 The tt-iree Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

if(_TT_IREE_PYTHON3_EXECUTABLE AND TT_IREE_BUILD_D2M AND TT_IREE_ENABLE_TTNN AND
   NOT TT_IREE_ENABLE_MOCK AND TARGET iree-run-module)
  add_test(NAME tt_e2e_d2m_ops
    COMMAND "${_TT_IREE_PYTHON3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/d2m_ops_test.py"
      --iree-compile $<TARGET_FILE:iree-compile>
      --iree-run-module $<TARGET_FILE:iree-run-module>
      --output-dir "${CMAKE_CURRENT_BINARY_DIR}/d2m_ops")
  set_tests_properties(tt_e2e_d2m_ops PROPERTIES
    LABELS "tt-iree;e2e;hardware;d2m;correctness;bf16"
    RUN_SERIAL TRUE TIMEOUT 900)
endif()
