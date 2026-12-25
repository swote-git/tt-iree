# Copyright 2026 The tt-iree Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Lit tests of the vendored tt-mlir D2M compiler (third_party/tt-mlir-d2m).
# The lit site configuration and tools are set up in that directory.

if(TT_IREE_BUILD_COMPILER AND TT_IREE_BUILD_D2M AND TT_IREE_D2M_LIT_DIR)
  add_test(
    NAME tt_d2m_lit
    COMMAND ${TT_IREE_D2M_LLVM_LIT} -sv ${TT_IREE_D2M_LIT_DIR}
  )
  set_tests_properties(tt_d2m_lit PROPERTIES LABELS "d2m;compiler")
endif()
