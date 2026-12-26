// SPDX-FileCopyrightText: (c) 2024 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#ifndef TTMLIR_CONVERSION_D2MTOTTMETAL_D2MTOTTMETAL_H
#define TTMLIR_CONVERSION_D2MTOTTMETAL_D2MTOTTMETAL_H

#include "ttmlir/Dialect/TTMetal/IR/TTMetalOpsTypes.h"

#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
class SymbolTable;
} // namespace mlir

namespace mlir::tt::d2m {

#define GEN_PASS_DECL_CONVERTD2MTOTTMETAL
#include "ttmlir/Conversion/Passes.h.inc"

} // namespace mlir::tt::d2m

namespace mlir::tt::ttmetal {

// tt-iree: discardable DenseI64ArrayAttr on ttmetal.enqueue_program. It lists
// the args the program writes (the d2m.generic outputs), by index into the
// program's args. A missing attribute means the written args are unknown.
inline constexpr llvm::StringLiteral kOutputArgsAttrName =
    "ttmetal.output_args";

} // namespace mlir::tt::ttmetal

namespace mlir::tt {

void populateD2MToTTMetalPatterns(
    MLIRContext *ctx, RewritePatternSet &patterns, TypeConverter &typeConverter,
    SymbolTable &symbolTable, ttcore::Arch arch,
    ttmetal::MathFidelity mathFidelity = ttmetal::MathFidelity::HiFi4);

void populateD2MToTTMetalSpatialOpPattern(MLIRContext *ctx,
                                          RewritePatternSet &patterns);

std::unique_ptr<OperationPass<ModuleOp>> createConvertD2MToTTMetalPass();
std::unique_ptr<OperationPass<ModuleOp>>
createConvertD2MToTTMetalPass(const d2m::ConvertD2MToTTMetalOptions &options);

} // namespace mlir::tt

#endif // TTMLIR_CONVERSION_D2MTOTTMETAL_D2MTOTTMETAL_H
