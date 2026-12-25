// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// tt-iree: the TTNN dialect is not part of the vendored subset. tt-mlir checks
// tensor encodings for TTNN layouts where D2M runs inside a TTNN graph; here a
// tensor never carries one, so these checks are always false.

#ifndef TTMLIR_DIALECT_TTCORE_UTILS_TTNNINTEROP_H
#define TTMLIR_DIALECT_TTCORE_UTILS_TTNNINTEROP_H

#include "mlir/IR/Attributes.h"

namespace mlir::tt::ttcore {

// tt-mlir: isa<ttnn::TTNNLayoutAttr>(attr) || isa<ttnn::TTNNNDLayoutAttr>(attr)
inline bool isTTNNLayout(Attribute) { return false; }

} // namespace mlir::tt::ttcore

#endif // TTMLIR_DIALECT_TTCORE_UTILS_TTNNINTEROP_H
