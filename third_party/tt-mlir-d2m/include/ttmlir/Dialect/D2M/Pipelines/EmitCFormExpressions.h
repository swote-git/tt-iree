// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// tt-iree: EmitC form-expressions with the recurring-operand fix. See
// lib/Dialect/D2M/Pipelines/EmitCFormExpressions.cpp.

#ifndef TTMLIR_DIALECT_D2M_PIPELINES_EMITCFORMEXPRESSIONS_H
#define TTMLIR_DIALECT_D2M_PIPELINES_EMITCFORMEXPRESSIONS_H

#include <memory>

namespace mlir {
class Pass;
} // namespace mlir

namespace mlir::tt::ttmetal {

// Upstream emitc form-expressions, without IREE v3.11 LLVM's faulty
// RemoveRecurringExpressionOperands canonicalization.
std::unique_ptr<Pass> createEmitCFormExpressionsPass();

// Registers it as -tt-iree-form-expressions.
void registerEmitCFormExpressionsPass();

} // namespace mlir::tt::ttmetal

#endif // TTMLIR_DIALECT_D2M_PIPELINES_EMITCFORMEXPRESSIONS_H
