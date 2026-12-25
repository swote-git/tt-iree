// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// tt-iree: EmitC form-expressions without the faulty recurring-operand
// canonicalization of IREE v3.11's LLVM.
//
// emitc::ExpressionOp's RemoveRecurringExpressionOperands pattern
// (llvm-project eb64fb6d1208) maps the block arguments of the deduplicated
// expression by each operand's index in the original operand list. Once a
// repeated operand precedes a new one, e.g. get_noc_multicast_addr(x, y0, x,
// y1, ...) in D2M data-movement kernels, the index is out of range and the
// rewrite crashes. llvm-project PR #206001 fixes it upstream.
//
// This pass is upstream form-expressions with that pattern replaced by a fixed
// copy. Remove it once IREE's LLVM contains the fix.

#include "ttmlir/Dialect/D2M/Pipelines/EmitCFormExpressions.h"

#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/EmitC/Transforms/Transforms.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::tt::ttmetal {
namespace {

// Upstream RemoveRecurringExpressionOperands, indexing the deduplicated
// operands by their position in the deduplicated list.
struct RemoveRecurringExpressionOperandsFixed
    : public OpRewritePattern<emitc::ExpressionOp> {
  using OpRewritePattern<emitc::ExpressionOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(emitc::ExpressionOp expressionOp,
                                PatternRewriter &rewriter) const override {
    llvm::SetVector<Value> uniqueOperands;
    DenseMap<Value, unsigned> uniqueIndexOf;
    for (Value operand : expressionOp.getDefs()) {
      if (uniqueOperands.insert(operand)) {
        uniqueIndexOf[operand] = uniqueOperands.size() - 1;
      }
    }
    if (uniqueOperands.size() == expressionOp.getDefs().size()) {
      return failure();
    }

    rewriter.setInsertionPointAfter(expressionOp);
    auto uniqueExpression = emitc::ExpressionOp::create(
        rewriter, expressionOp.getLoc(), expressionOp.getResult().getType(),
        uniqueOperands.getArrayRef(), expressionOp.getDoNotInline());
    Block &uniqueExpressionBody = uniqueExpression.createBody();

    IRMapping mapper;
    for (auto [operand, arg] : llvm::zip(expressionOp.getOperands(),
                                         expressionOp.getBody()->getArguments())) {
      mapper.map(arg, uniqueExpressionBody.getArgument(uniqueIndexOf[operand]));
    }
    rewriter.setInsertionPointToStart(&uniqueExpressionBody);
    for (Operation &opToClone : *expressionOp.getBody()) {
      rewriter.clone(opToClone, mapper);
    }
    rewriter.replaceOp(expressionOp, uniqueExpression);
    return success();
  }
};

struct EmitCFormExpressionsPass
    : public PassWrapper<EmitCFormExpressionsPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EmitCFormExpressionsPass)

  StringRef getArgument() const final { return "tt-iree-form-expressions"; }
  StringRef getDescription() const final {
    return "emitc form-expressions with the recurring-operand fix "
           "(llvm-project PR #206001)";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<emitc::EmitCDialect>();
  }

  void runOnOperation() override {
    Operation *rootOp = getOperation();
    MLIRContext *context = rootOp->getContext();

    // Wrap each C operator op with an expression op (as upstream).
    OpBuilder builder(context);
    rootOp->walk([&](Operation *op) {
      if (isa<emitc::CExpressionInterface>(*op) &&
          !op->getParentOfType<emitc::ExpressionOp>() &&
          op->getNumResults() == 1) {
        emitc::createExpression(op, builder);
      }
    });

    RewritePatternSet patterns(context);
    emitc::populateExpressionPatterns(patterns);
    // Disable upstream's pattern by its debug name (the spelling of the type
    // name depends on the compiler) and add the fixed one.
    std::vector<std::string> disabled;
    for (const std::unique_ptr<RewritePattern> &pattern :
         patterns.getNativePatterns()) {
      if (pattern->getDebugName().ends_with(
              "RemoveRecurringExpressionOperands")) {
        disabled.push_back(pattern->getDebugName().str());
      }
    }
    patterns.add<RemoveRecurringExpressionOperandsFixed>(context);
    FrozenRewritePatternSet frozen(std::move(patterns), disabled);

    if (failed(applyPatternsGreedily(rootOp, frozen))) {
      signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<Pass> createEmitCFormExpressionsPass() {
  return std::make_unique<EmitCFormExpressionsPass>();
}

void registerEmitCFormExpressionsPass() {
  PassRegistration<EmitCFormExpressionsPass>();
}

} // namespace mlir::tt::ttmetal
