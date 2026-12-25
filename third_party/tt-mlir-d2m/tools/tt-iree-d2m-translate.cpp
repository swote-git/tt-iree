// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// ttmlir-translate for the vendored tt-mlir D2M subset: TTKernel -> C++ only.
// The TTMetal flatbuffer translation is not part of the subset.

#include "mlir/Tools/mlir-translate/MlirTranslateMain.h"

namespace mlir::tt::ttkernel {
void registerTTKernelToCpp();
} // namespace mlir::tt::ttkernel

int main(int argc, char **argv) {
  mlir::tt::ttkernel::registerTTKernelToCpp();
  return mlir::failed(mlir::mlirTranslateMain(
      argc, argv, "tt-iree D2M translate (vendored tt-mlir)"));
}
