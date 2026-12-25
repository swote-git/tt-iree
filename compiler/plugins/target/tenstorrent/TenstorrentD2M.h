// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Compiles one IREE dispatch with the vendored tt-mlir D2M compiler
// (third_party/tt-mlir-d2m).
//
// 1. HAL boundary adapter: the dispatch function (hal.interface.binding.subspan
//    + iree_tensor_ext.dispatch.tensor.load/store around linalg on tensors)
//    becomes `func.func @main(<loaded tensors>) -> (<stored tensors>)`. Every
//    load/store must cover its whole binding.
// 2. The function is re-parsed in a private MLIRContext with the D2M dialects,
//    given the device's ttcore.system_desc, and lowered with
//    ttir-to-ttmetal-pipeline (linalg ingress through LinalgToD2M).
// 3. The resulting TTMetal host function and kernels are returned as a
//    D2MDispatch: an ordered command list over buffers, and per program the
//    kernels with their C++ sources.

#ifndef TT_IREE_COMPILER_TENSTORRENT_D2M_H_
#define TT_IREE_COMPILER_TENSTORRENT_D2M_H_

#include <cstdint>
#include <string>
#include <vector>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Support/LLVM.h"

namespace mlir::iree_compiler::tenstorrent {

struct D2MCompileOptions {
  // Device id as accepted by --iree-tenstorrent-device-id.
  std::string deviceId = "p100a";
  // Options of ttir-to-ttmetal-pipeline, in pass-pipeline syntax.
  std::string pipelineOptions;
  // Optional file holding a #ttcore.system_desc attribute; empty selects the
  // built-in descriptor for deviceId.
  std::string systemDescPath;
  // Directory for <export>.{input,ttmetal}.mlir and <export>.kernels.cpp.
  std::string dumpDir;
};

// A HAL binding of the dispatch as seen by D2M.
struct D2MBindingRef {
  unsigned binding = 0;
  // Static byte offset of the subspan into the binding.
  int64_t byteOffset = 0;
  // Bytes of the tensor in row-major order.
  int64_t byteLength = 0;
};

// Result of the boundary adapter + D2M pipeline. The TTMetal-level contents
// (buffers, programs, commands) are filled by the serializer; see
// TenstorrentD2MSerializer.
struct D2MDispatch {
  // Inputs and outputs of @main, in order.
  std::vector<D2MBindingRef> inputs;
  std::vector<D2MBindingRef> outputs;
  // Textual TTMetal module (generic form), owned here because the private
  // context that produced it is gone.
  std::string ttmetalModule;
};

// Returns the D2M compile of `funcOp`, or failure with diagnostics attached
// to `funcOp`. Thread-safe: each call uses its own MLIRContext.
FailureOr<D2MDispatch> compileDispatchWithD2M(func::FuncOp funcOp,
                                              StringRef exportName,
                                              const D2MCompileOptions &options);

} // namespace mlir::iree_compiler::tenstorrent

#endif // TT_IREE_COMPILER_TENSTORRENT_D2M_H_
