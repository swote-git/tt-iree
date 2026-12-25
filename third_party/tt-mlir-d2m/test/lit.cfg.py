# Copyright 2026 The tt-iree Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Lit configuration for the vendored tt-mlir D2M tests (test/ttmlir/...).
# Replaces tt-mlir's test/lit.cfg.py: no ttrt, no system descriptor file (the
# pipelines fall back to the default device), and ttmlir-opt/ttmlir-translate
# resolve to the tt-iree tools built from the vendored sources.

import os

import lit.formats
from lit.llvm import llvm_config
from lit.llvm.subst import FindTool, ToolSubst

config.name = "TT_IREE_D2M"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)
config.suffixes = [".mlir"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.tt_d2m_obj_root, "test")
config.excludes = ["Inputs", "CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py.in"]

# Same default target as tt-mlir's lit config without a system descriptor.
# Directory lit.local.cfg files (Silicon/TTMetal/<target>) read config.targets.
config.targets = {"n150"}
for target in config.targets:
    config.available_features.add(target)

config.substitutions.append(("%PATH%", config.environment["PATH"]))
# tt-mlir tests pass "system-desc-path=%system_desc_path%". Empty selects the
# default device descriptor.
config.substitutions.append(("%system_desc_path%", ""))

llvm_config.use_default_substitutions()
llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)

tool_dirs = [config.tt_d2m_tools_dir, config.llvm_tools_dir]
tools = [
    ToolSubst("ttmlir-opt", command=FindTool("tt-iree-d2m-opt"), unresolved="fatal"),
    ToolSubst("ttmlir-translate", command=FindTool("tt-iree-d2m-translate"),
              unresolved="fatal"),
]
llvm_config.add_tool_substitutions(tools, tool_dirs)
