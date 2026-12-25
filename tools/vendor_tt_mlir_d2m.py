#!/usr/bin/env python3
# Copyright 2026 The tt-iree Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Import the D2M subset of tt-mlir into third_party/tt-mlir-d2m.

The files come from `git archive` of one tt-mlir commit, so the result does
not depend on the state of the tt-mlir working tree. By default the commit is
the one pinned in third_party/tt-mlir.version.

The import replaces the files listed in PATHS and leaves the tt-iree files
listed in LOCAL alone. Local changes to imported files are ordinary tt-iree
commits on top of the import commit. After a re-import, reapply them, for
example with `git diff <import-commit> <last-local-commit> | git apply -3`.

Usage:
  tools/vendor_tt_mlir_d2m.py [--tt-mlir ~/dev/tt-mlir] [--commit SHA]
"""

import argparse
import io
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "third_party/tt-mlir-d2m"

# tt-mlir paths in scope. Directories are imported whole.
PATHS = [
    "LICENSE",
    "cmake/modules/GenerateRawStringHeader.cmake",
    # Header-only helpers used across the scope.
    "include/ttmlir/AffineMapAnalysis.h",
    "include/ttmlir/AffineMapUtils.h",
    "include/ttmlir/Asserts.h",
    "include/ttmlir/FunctionTypes.h",
    "include/ttmlir/LoopUtils.h",
    "include/ttmlir/Utils.h",
    "include/ttmlir/Support/IRHasher.h",
    "include/ttmlir/Support/Logger.h",
    # Dialects.
    "include/ttmlir/Dialect/TTCore",
    "include/ttmlir/Dialect/TTIR",
    "include/ttmlir/Dialect/D2M",
    "include/ttmlir/Dialect/TTKernel",
    "include/ttmlir/Dialect/TTMetal",
    "include/ttmlir/Dialect/Linalg",
    "lib/Dialect/TTCore",
    "lib/Dialect/TTIR",
    "lib/Dialect/D2M",
    "lib/Dialect/TTKernel",
    "lib/Dialect/TTMetal",
    "lib/Dialect/Linalg",
    # Conversions. Passes.td/.h cover every tt-mlir conversion; the local
    # changes trim them to the ones below.
    "include/ttmlir/Conversion/CMakeLists.txt",
    "include/ttmlir/Conversion/Passes.h",
    "include/ttmlir/Conversion/Passes.td",
    "include/ttmlir/Conversion/Utils",
    "include/ttmlir/Conversion/LinalgToD2M",
    "include/ttmlir/Conversion/ArithToD2MTileOps",
    "include/ttmlir/Conversion/MathToD2MTileOps",
    "include/ttmlir/Conversion/TTIRToD2M",
    "include/ttmlir/Conversion/TTIRToTTIRDecomposition",
    "include/ttmlir/Conversion/D2MToTTKernel",
    "include/ttmlir/Conversion/D2MToTTMetal",
    "include/ttmlir/Conversion/TTKernelToEmitC",
    "lib/Conversion/LinalgToD2M",
    "lib/Conversion/ArithToD2MTileOps",
    "lib/Conversion/MathToD2MTileOps",
    "lib/Conversion/TTIRToD2M",
    "lib/Conversion/TTIRToTTIRDecomposition",
    "lib/Conversion/D2MToTTKernel",
    "lib/Conversion/D2MToTTMetal",
    "lib/Conversion/TTKernelToEmitC",
    # TTKernel -> C++ (kernel sources).
    "include/ttmlir/Target/TTKernel",
    "lib/Target/TTKernel",
    # Lit tests for the scope.
    "test/ttmlir/Dialect/TTCore",
    "test/ttmlir/Dialect/TTIR",
    "test/ttmlir/Dialect/D2M",
    "test/ttmlir/Dialect/TTKernel",
    "test/ttmlir/Conversion/LinalgToD2M",
    "test/ttmlir/Conversion/ArithToD2MTileOps",
    "test/ttmlir/Conversion/MathToD2MTileOps",
    "test/ttmlir/Conversion/TTIRToD2M",
    "test/ttmlir/Conversion/D2MToTTKernel",
    "test/ttmlir/Conversion/D2MToTTMetal",
    "test/ttmlir/Conversion/TTKernelToEmitC",
    "test/ttmlir/Translate/TTKernel",
    "test/ttmlir/Silicon/TTMetal",
]

# tt-iree files inside DEST that the import must keep.
LOCAL = ["README.md", "CMakeLists.txt", "cmake/tt_mlir_d2m.cmake", "test/lit.cfg.py",
         "test/lit.site.cfg.py.in", "test/CMakeLists.txt", "tools"]


def default_commit():
    for line in (ROOT / "third_party/tt-mlir.version").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line
    sys.exit("no commit in third_party/tt-mlir.version")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tt-mlir", type=Path, default=Path.home() / "dev/tt-mlir")
    ap.add_argument("--commit", default=None)
    a = ap.parse_args()
    commit = a.commit or default_commit()

    archive = subprocess.run(
        ["git", "-C", str(a.tt_mlir), "archive", "--format=tar", commit, "--", *PATHS],
        check=True, capture_output=True).stdout

    # Remove previously imported files, keep local ones.
    if DEST.exists():
        for p in PATHS:
            target = DEST / p
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
    DEST.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(DEST, filter="data")

    (DEST / "IMPORTED_COMMIT").write_text(commit + "\n")
    n = sum(1 for _ in DEST.rglob("*") if _.is_file())
    print(f"imported tt-mlir {commit[:10]} into {DEST.relative_to(ROOT)} ({n} files)")


if __name__ == "__main__":
    main()
