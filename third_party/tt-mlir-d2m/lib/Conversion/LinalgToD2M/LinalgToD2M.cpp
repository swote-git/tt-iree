// SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "ttmlir/Conversion/LinalgToD2M/LinalgToD2M.h"

#include "ttmlir/Asserts.h"
#include "ttmlir/Dialect/D2M/IR/D2M.h"
#include "ttmlir/Dialect/D2M/IR/D2MGenericRegionOps.h"
#include "ttmlir/Dialect/D2M/Utils/Utils.h"
#include "ttmlir/Dialect/D2M/Utils/VirtualGrid.h"
#include "ttmlir/Dialect/TTCore/IR/TTCore.h"
#include "ttmlir/Dialect/TTCore/IR/TTCoreOpsTypes.h"
#include "ttmlir/Dialect/TTIR/IR/TTIR.h"
#include "ttmlir/Dialect/TTIR/IR/TTIROps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/LogicalResult.h"

#include <array>
#include <cmath>
#include <optional>

namespace mlir::tt {

namespace {

//===----------------------------------------------------------------------===//
// Shared helpers.
//===----------------------------------------------------------------------===//

// Linalg ops nested inside a d2m.generic are D2M's own tile-level compute and
// must be left alone; only top-level (host tensor) linalg ops are lowered.
bool isTopLevel(Operation *op) {
  return op->getParentOfType<d2m::GenericOp>() == nullptr;
}

// Shaped operands and results must be statically shaped ranked tensors;
// scalar operands (e.g. a fill value) are fine.
bool hasStaticTensorOperands(Operation *op) {
  auto isStatic = [](Type type) {
    if (!mlir::isa<ShapedType>(type)) {
      return true;
    }
    auto tensorType = mlir::dyn_cast<RankedTensorType>(type);
    return tensorType && tensorType.hasStaticShape();
  };
  return llvm::all_of(op->getOperandTypes(), isStatic) &&
         llvm::all_of(op->getResultTypes(), isStatic);
}

bool isAllParallel(linalg::GenericOp op) {
  return llvm::all_of(op.getIteratorTypesArray(), [](utils::IteratorType it) {
    return it == utils::IteratorType::parallel;
  });
}

bool hasReduction(linalg::GenericOp op) {
  return llvm::any_of(op.getIteratorTypesArray(), [](utils::IteratorType it) {
    return it == utils::IteratorType::reduction;
  });
}

// Returns the scalar a linalg.fill writes into `value`, if `value` is the
// result of a linalg.fill of a float constant.
std::optional<APFloat> getFillConstant(Value value) {
  auto fill = value.getDefiningOp<linalg::FillOp>();
  if (!fill) {
    return std::nullopt;
  }
  FloatAttr attr;
  if (!matchPattern(fill.getInputs()[0], m_Constant(&attr))) {
    return std::nullopt;
  }
  return attr.getValue();
}

// The (static) iteration domain of a generic.
SmallVector<int64_t> getLoopRanges(linalg::GenericOp op) {
  return op.getStaticLoopRanges();
}

// A map is in "broadcast-identity" form when it has one result per loop and
// result i is either d_i or the constant 0 (a unit dimension that is
// broadcast). This is the only input map form the D2M lowering accepts.
bool isBroadcastIdentityMap(AffineMap map) {
  if (map.getNumResults() != map.getNumDims() || map.getNumSymbols() != 0) {
    return false;
  }
  for (auto [index, expr] : llvm::enumerate(map.getResults())) {
    if (auto dim = mlir::dyn_cast<AffineDimExpr>(expr)) {
      if (dim.getPosition() != index) {
        return false;
      }
      continue;
    }
    auto cst = mlir::dyn_cast<AffineConstantExpr>(expr);
    if (!cst || cst.getValue() != 0) {
      return false;
    }
  }
  return true;
}

// Returns the loop dims `map` reads, or nullopt if `map` is not a projected
// permutation (every result a distinct loop dim).
std::optional<SmallVector<unsigned>> getProjectedDims(AffineMap map) {
  if (!map.isProjectedPermutation(/*allowZeroInResults=*/false)) {
    return std::nullopt;
  }
  SmallVector<unsigned> dims;
  for (AffineExpr expr : map.getResults()) {
    dims.push_back(mlir::cast<AffineDimExpr>(expr).getPosition());
  }
  return dims;
}

// Groups the dims of a rank-`numLoops` keep-dim shape so that collapsing them
// yields a tensor whose dims are the loop dims in `kept` (sorted). Dims not in
// `kept` are unit dims and join the neighbouring kept dim.
SmallVector<ReassociationIndices>
getKeepDimReassociation(unsigned numLoops, ArrayRef<unsigned> kept) {
  SmallVector<ReassociationIndices> groups(kept.size());
  int64_t group = -1;
  for (unsigned dim = 0; dim < numLoops; ++dim) {
    if (llvm::is_contained(kept, dim)) {
      ++group;
      groups[group].push_back(dim);
    } else {
      groups[std::max<int64_t>(group, 0)].push_back(dim);
    }
  }
  return groups;
}

// Builds the broadcast-identity map that reads loop dims `kept` and holds the
// remaining dims at 0.
AffineMap getKeepDimMap(MLIRContext *ctx, unsigned numLoops,
                        ArrayRef<unsigned> kept) {
  SmallVector<AffineExpr> exprs;
  for (unsigned dim = 0; dim < numLoops; ++dim) {
    exprs.push_back(llvm::is_contained(kept, dim)
                        ? getAffineDimExpr(dim, ctx)
                        : getAffineConstantExpr(0, ctx));
  }
  return AffineMap::get(numLoops, 0, exprs, ctx);
}

// Reduction bodies have the form `yield(combiner(x, out))`.
enum class ReductionKind { Sum, Max };

struct ReductionBody {
  ReductionKind kind;
  Operation *combiner;
  // The value combined into the accumulator, computed from the inputs only.
  Value value;
};

std::optional<ReductionBody> matchReductionBody(linalg::GenericOp op) {
  if (op.getNumDpsInits() != 1) {
    return std::nullopt;
  }
  Block *body = op.getBody();
  auto yield = mlir::cast<linalg::YieldOp>(body->getTerminator());
  if (yield.getNumOperands() != 1) {
    return std::nullopt;
  }
  Operation *combiner = yield.getOperand(0).getDefiningOp();
  if (!combiner || combiner->getBlock() != body) {
    return std::nullopt;
  }
  ReductionKind kind;
  if (mlir::isa<arith::AddFOp>(combiner)) {
    kind = ReductionKind::Sum;
  } else if (mlir::isa<arith::MaximumFOp, arith::MaxNumFOp>(combiner)) {
    kind = ReductionKind::Max;
  } else {
    return std::nullopt;
  }
  Value outArg = body->getArgument(op.getNumDpsInputs());
  if (!outArg.hasOneUse()) {
    return std::nullopt;
  }
  Value lhs = combiner->getOperand(0);
  Value rhs = combiner->getOperand(1);
  if (lhs == outArg && rhs != outArg) {
    return ReductionBody{kind, combiner, rhs};
  }
  if (rhs == outArg && lhs != outArg) {
    return ReductionBody{kind, combiner, lhs};
  }
  return std::nullopt;
}

// A reduction is "trivial" when it reduces a single identity-mapped input
// directly: `yield(combiner(in, out))`.
bool isTrivialReduction(linalg::GenericOp op, const ReductionBody &body) {
  if (op.getNumDpsInputs() != 1 ||
      !op.getIndexingMapsArray().front().isIdentity()) {
    return false;
  }
  return body.value == op.getBody()->getArgument(0) &&
         op.getBody()->getOperations().size() == 2;
}

bool isReductionIdentity(ReductionKind kind, const APFloat &value) {
  switch (kind) {
  case ReductionKind::Sum:
    return value.isZero();
  case ReductionKind::Max:
    // maxnumf's identity is NaN; maximumf's is -inf. A very negative finite
    // value acts as the identity for any realistic input.
    return value.isNaN() || (value.isInfinity() && value.isNegative()) ||
           (value.isNegative() && value.convertToDouble() <= -1.0e30);
  }
  llvm_unreachable("unknown reduction kind");
}

// Contractions are `yield(addf(out, mulf(ext?(a), ext?(b))))`.
bool isMulAddContractionBody(linalg::GenericOp op) {
  if (op.getNumDpsInputs() != 2 || op.getNumDpsInits() != 1) {
    return false;
  }
  Block *body = op.getBody();
  auto yield = mlir::cast<linalg::YieldOp>(body->getTerminator());
  Value a = body->getArgument(0);
  Value b = body->getArgument(1);
  Value out = body->getArgument(2);
  auto add = yield.getOperand(0).getDefiningOp<arith::AddFOp>();
  if (!add) {
    return false;
  }
  Value product;
  if (add.getLhs() == out) {
    product = add.getRhs();
  } else if (add.getRhs() == out) {
    product = add.getLhs();
  } else {
    return false;
  }
  auto mul = product.getDefiningOp<arith::MulFOp>();
  if (!mul) {
    return false;
  }
  auto strip = [](Value v) {
    if (auto ext = v.getDefiningOp<arith::ExtFOp>()) {
      return ext.getIn();
    }
    return v;
  };
  Value x = strip(mul.getLhs());
  Value y = strip(mul.getRhs());
  if (!((x == a && y == b) || (x == b && y == a))) {
    return false;
  }
  // ext, ext, mul, add, yield at most.
  return body->getOperations().size() <= 5;
}

bool isContraction(linalg::GenericOp op) {
  return hasReduction(op) && isMulAddContractionBody(op);
}

// Returns the canonical loop order (batch..., m, n, k) of a contraction, or
// nullopt if it is not a single-m/n/k contraction.
std::optional<SmallVector<unsigned>>
getCanonicalContractionOrder(linalg::GenericOp op) {
  FailureOr<linalg::ContractionDimensions> dims =
      linalg::inferContractionDims(mlir::cast<linalg::LinalgOp>(*op));
  if (failed(dims) || dims->m.size() != 1 || dims->n.size() != 1 ||
      dims->k.size() != 1) {
    return std::nullopt;
  }
  SmallVector<unsigned> order(dims->batch.begin(), dims->batch.end());
  order.push_back(dims->m.front());
  order.push_back(dims->n.front());
  order.push_back(dims->k.front());
  if (order.size() != op.getNumLoops()) {
    return std::nullopt;
  }
  return order;
}

// After canonicalization a contraction must have loops (batch..., m, n, k) and
// A = (batch..., m, k), B = (batch..., k, n) or (batch..., n, k),
// C = (batch..., m, n). This is the form D2M's matmul lowering produces.
bool hasCanonicalContractionMaps(linalg::GenericOp op) {
  MLIRContext *ctx = op.getContext();
  unsigned numLoops = op.getNumLoops();
  if (numLoops < 3) {
    return false;
  }
  unsigned numBatch = numLoops - 3;
  auto d = [&](unsigned i) { return getAffineDimExpr(i, ctx); };
  auto build = [&](unsigned last0, unsigned last1) {
    SmallVector<AffineExpr> exprs;
    for (unsigned i = 0; i < numBatch; ++i) {
      exprs.push_back(d(i));
    }
    exprs.push_back(d(last0));
    exprs.push_back(d(last1));
    return AffineMap::get(numLoops, 0, exprs, ctx);
  };
  unsigned m = numBatch, n = numBatch + 1, k = numBatch + 2;
  SmallVector<AffineMap> maps = op.getIndexingMapsArray();
  return maps[0] == build(m, k) &&
         (maps[1] == build(k, n) || maps[1] == build(n, k)) &&
         maps[2] == build(m, n);
}

// Recreates `op` with new operands/maps/result types, moving its body.
linalg::GenericOp recreateGeneric(PatternRewriter &rewriter,
                                  linalg::GenericOp op, ValueRange inputs,
                                  ValueRange inits, ArrayRef<AffineMap> maps) {
  auto newOp = rewriter.create<linalg::GenericOp>(
      op.getLoc(), ValueRange(inits).getTypes(), inputs, inits, maps,
      op.getIteratorTypesArray());
  rewriter.inlineRegionBefore(op.getRegion(), newOp.getRegion(),
                              newOp.getRegion().end());
  return newOp;
}

//===----------------------------------------------------------------------===//
// Normalization patterns (tensor level, before the dialect conversion).
//
// They bring every top-level linalg op into one of three forms that map
// directly onto D2M:
//   - elementwise: all-parallel, identity output map, broadcast-identity input
//     maps (d_i or 0 per loop);
//   - contraction: loops (batch..., m, n, k), D2M matmul maps, zero init;
//   - reduction: one identity-mapped input, keep-dim output map,
//     `combiner(in, out)` body, identity init.
// Data movement they factor out (reshapes, transposes) is lowered to TTIR
// tensor manipulation ops.
//===----------------------------------------------------------------------===//

struct DecomposeSoftmaxPattern : public OpRewritePattern<linalg::SoftmaxOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::SoftmaxOp op,
                                PatternRewriter &rewriter) const override {
    if (!isTopLevel(op)) {
      return failure();
    }
    FailureOr<SmallVector<Value>> results = op.decomposeOperation(rewriter);
    if (failed(results)) {
      return failure();
    }
    rewriter.replaceOp(op, *results);
    return success();
  }
};

// Named structured ops (matmul, batch_matmul, add, broadcast, ...) are
// lowered from their generic form. Fill and transpose stay named: fills are
// absorbed into the init of contractions and reductions, and transposes
// become ttir.permute.
struct GeneralizeNamedOpPattern
    : public OpInterfaceRewritePattern<linalg::LinalgOp> {
  using OpInterfaceRewritePattern::OpInterfaceRewritePattern;

  LogicalResult matchAndRewrite(linalg::LinalgOp op,
                                PatternRewriter &rewriter) const override {
    if (mlir::isa<linalg::GenericOp, linalg::FillOp, linalg::TransposeOp>(
            op.getOperation()) ||
        !isTopLevel(op)) {
      return failure();
    }
    if (failed(linalg::generalizeNamedOp(rewriter, op))) {
      return failure();
    }
    return success();
  }
};

// Permutes contraction loops into (batch..., m, n, k).
struct CanonicalizeContractionLoopsPattern
    : public OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (!isTopLevel(op) || !isContraction(op)) {
      return failure();
    }
    std::optional<SmallVector<unsigned>> order =
        getCanonicalContractionOrder(op);
    if (!order) {
      return failure();
    }
    bool isIdentity = llvm::all_of(llvm::enumerate(*order), [](auto pair) {
      return pair.index() == pair.value();
    });
    if (isIdentity) {
      return failure();
    }
    if (failed(linalg::interchangeGenericOp(rewriter, op, *order))) {
      return failure();
    }
    return success();
  }
};

// Splits `out = combiner(f(ins), out)` into an elementwise generic computing
// f(ins) over the whole iteration space and a trivial reduction of it.
struct SplitReductionMapPattern : public OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (!isTopLevel(op) || !hasReduction(op) || isContraction(op) ||
        !hasStaticTensorOperands(op)) {
      return failure();
    }
    std::optional<ReductionBody> body = matchReductionBody(op);
    if (!body || isTrivialReduction(op, *body)) {
      return failure();
    }

    Location loc = op.getLoc();
    MLIRContext *ctx = op.getContext();
    unsigned numLoops = op.getNumLoops();
    SmallVector<int64_t> loopRanges = getLoopRanges(op);
    Type valueType = body->value.getType();

    // Map part: all-parallel, the original input maps, identity output.
    Value mapInit =
        rewriter.create<tensor::EmptyOp>(loc, loopRanges, valueType);
    SmallVector<AffineMap> mapMaps(op.getIndexingMapsArray());
    mapMaps.back() = AffineMap::getMultiDimIdentityMap(numLoops, ctx);
    SmallVector<utils::IteratorType> parallel(numLoops,
                                              utils::IteratorType::parallel);
    Block *srcBody = op.getBody();
    auto mapOp = rewriter.create<linalg::GenericOp>(
        loc, TypeRange{mapInit.getType()}, op.getInputs(), ValueRange{mapInit},
        mapMaps, parallel,
        [&](OpBuilder &builder, Location bodyLoc, ValueRange args) {
          IRMapping mapping;
          for (auto [index, arg] : llvm::enumerate(args)) {
            mapping.map(srcBody->getArgument(index), arg);
          }
          for (Operation &bodyOp : srcBody->without_terminator()) {
            if (&bodyOp == body->combiner) {
              continue;
            }
            builder.clone(bodyOp, mapping);
          }
          builder.create<linalg::YieldOp>(bodyLoc,
                                          mapping.lookupOrDefault(body->value));
        });

    // Reduction part: reduce the map result into the original init.
    SmallVector<AffineMap> reduceMaps{
        AffineMap::getMultiDimIdentityMap(numLoops, ctx),
        op.getIndexingMapsArray().back()};
    bool valueIsLhs = body->combiner->getOperand(0) == body->value;
    Operation *combiner = body->combiner;
    auto reduceOp = rewriter.create<linalg::GenericOp>(
        loc, op.getResultTypes(), ValueRange{mapOp.getResult(0)},
        op.getDpsInits(), reduceMaps, op.getIteratorTypesArray(),
        [&](OpBuilder &builder, Location bodyLoc, ValueRange args) {
          Value in = args[0];
          Value acc = args[1];
          OperationState state(bodyLoc, combiner->getName());
          state.addOperands(valueIsLhs ? ValueRange{in, acc}
                                       : ValueRange{acc, in});
          state.addTypes(combiner->getResultTypes());
          state.addAttributes(combiner->getAttrs());
          Operation *newCombiner = builder.create(state);
          builder.create<linalg::YieldOp>(bodyLoc, newCombiner->getResult(0));
        });
    rewriter.replaceOp(op, reduceOp.getResults());
    return success();
  }
};

// Rewrites a reduction's rank-reducing output map into a keep-dim map (the
// form TTIR reductions use), with reshapes around the init and result.
struct KeepDimReductionPattern : public OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (!isTopLevel(op) || !hasReduction(op) || isContraction(op) ||
        op.getNumDpsInits() != 1 || !hasStaticTensorOperands(op)) {
      return failure();
    }
    AffineMap outMap = op.getIndexingMapsArray().back();
    if (outMap.getNumResults() == op.getNumLoops()) {
      return failure();
    }
    std::optional<SmallVector<unsigned>> kept = getProjectedDims(outMap);
    if (!kept || !llvm::is_sorted(*kept)) {
      return failure();
    }
    SmallVector<utils::IteratorType> iterators = op.getIteratorTypesArray();
    SmallVector<unsigned> parallelDims;
    for (auto [index, it] : llvm::enumerate(iterators)) {
      if (it == utils::IteratorType::parallel) {
        parallelDims.push_back(index);
      }
    }
    if (*kept != parallelDims || kept->empty()) {
      return failure();
    }

    Location loc = op.getLoc();
    unsigned numLoops = op.getNumLoops();
    SmallVector<int64_t> loopRanges = getLoopRanges(op);
    SmallVector<int64_t> keepDimShape;
    for (unsigned dim = 0; dim < numLoops; ++dim) {
      keepDimShape.push_back(iterators[dim] == utils::IteratorType::parallel
                                 ? loopRanges[dim]
                                 : 1);
    }
    auto initType = mlir::cast<RankedTensorType>(op.getDpsInits()[0].getType());
    auto keepDimType =
        RankedTensorType::get(keepDimShape, initType.getElementType());
    SmallVector<ReassociationIndices> reassociation =
        getKeepDimReassociation(numLoops, *kept);

    Value init = rewriter.create<tensor::ExpandShapeOp>(
        loc, keepDimType, op.getDpsInits()[0], reassociation);
    SmallVector<AffineMap> maps(op.getIndexingMapsArray());
    maps.back() = getKeepDimMap(op.getContext(), numLoops, *kept);
    linalg::GenericOp newOp =
        recreateGeneric(rewriter, op, op.getInputs(), ValueRange{init}, maps);
    Value result = rewriter.create<tensor::CollapseShapeOp>(
        loc, initType, newOp.getResult(0), reassociation);
    rewriter.replaceOp(op, result);
    return success();
  }
};

// Computes an elementwise generic with a permuted output map in loop order and
// transposes the result.
struct SplitOutputPermutationPattern
    : public OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (!isTopLevel(op) || !isAllParallel(op) || op.getNumDpsInits() != 1 ||
        !hasStaticTensorOperands(op)) {
      return failure();
    }
    AffineMap outMap = op.getIndexingMapsArray().back();
    if (outMap.isIdentity() || !outMap.isPermutation()) {
      return failure();
    }
    // The init is overwritten, never read.
    if (!op.getBody()->getArgument(op.getNumDpsInputs()).use_empty()) {
      return failure();
    }

    Location loc = op.getLoc();
    auto initType = mlir::cast<RankedTensorType>(op.getDpsInits()[0].getType());
    Value loopOrderInit = rewriter.create<tensor::EmptyOp>(
        loc, getLoopRanges(op), initType.getElementType());
    SmallVector<AffineMap> maps(op.getIndexingMapsArray());
    maps.back() =
        AffineMap::getMultiDimIdentityMap(op.getNumLoops(), op.getContext());
    Value originalInit = op.getDpsInits()[0];
    linalg::GenericOp newOp = recreateGeneric(rewriter, op, op.getInputs(),
                                              ValueRange{loopOrderInit}, maps);
    SmallVector<int64_t> permutation;
    for (AffineExpr expr : outMap.getResults()) {
      permutation.push_back(mlir::cast<AffineDimExpr>(expr).getPosition());
    }
    auto transpose = rewriter.create<linalg::TransposeOp>(
        loc, newOp.getResult(0), originalInit, permutation);
    rewriter.replaceOp(op, transpose->getResults());
    return success();
  }
};

// Brings every input map of an elementwise generic or a reduction into
// broadcast-identity form: transposes operands whose dims are out of loop
// order and inserts unit dims for broadcast loops.
struct NormalizeInputMapsPattern : public OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (!isTopLevel(op) || isContraction(op) || !hasStaticTensorOperands(op)) {
      return failure();
    }
    Location loc = op.getLoc();
    MLIRContext *ctx = op.getContext();
    unsigned numLoops = op.getNumLoops();
    SmallVector<int64_t> loopRanges = getLoopRanges(op);
    SmallVector<AffineMap> maps = op.getIndexingMapsArray();
    SmallVector<Value> inputs(op.getInputs());
    bool changed = false;

    for (auto [index, input] : llvm::enumerate(inputs)) {
      AffineMap map = maps[index];
      if (isBroadcastIdentityMap(map)) {
        continue;
      }
      std::optional<SmallVector<unsigned>> dims = getProjectedDims(map);
      if (!dims) {
        continue;
      }
      auto inputType = mlir::cast<RankedTensorType>(input.getType());

      // Put the operand dims into loop order.
      SmallVector<unsigned> sorted(*dims);
      llvm::sort(sorted);
      if (sorted != *dims) {
        SmallVector<int64_t> permutation;
        SmallVector<int64_t> permutedShape;
        for (unsigned dim : sorted) {
          int64_t position = llvm::find(*dims, dim) - dims->begin();
          permutation.push_back(position);
          permutedShape.push_back(inputType.getDimSize(position));
        }
        Value init = rewriter.create<tensor::EmptyOp>(
            loc, permutedShape, inputType.getElementType());
        input =
            rewriter.create<linalg::TransposeOp>(loc, input, init, permutation)
                ->getResult(0);
        inputType = mlir::cast<RankedTensorType>(input.getType());
      }

      // Insert unit dims for the loops the operand does not read.
      if (sorted.size() != numLoops) {
        SmallVector<int64_t> keepDimShape;
        for (unsigned dim = 0; dim < numLoops; ++dim) {
          keepDimShape.push_back(
              llvm::is_contained(sorted, dim) ? loopRanges[dim] : 1);
        }
        auto keepDimType =
            RankedTensorType::get(keepDimShape, inputType.getElementType());
        if (sorted.empty()) {
          return failure();
        }
        input = rewriter.create<tensor::ExpandShapeOp>(
            loc, keepDimType, input, getKeepDimReassociation(numLoops, sorted));
      }
      maps[index] = getKeepDimMap(ctx, numLoops, sorted);
      changed = true;
    }
    if (!changed) {
      return failure();
    }
    rewriter.modifyOpInPlace(op, [&]() {
      op.getInputsMutable().assign(inputs);
      op.setIndexingMapsAttr(rewriter.getAffineMapArrayAttr(maps));
    });
    return success();
  }
};

// Elementwise generics on rank-1 tensors (IREE collapses elementwise dispatches
// to 1-D) are computed on a 2-D view, since tiles are 2-D.
struct Flatten1DElementwisePattern
    : public OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  static std::optional<std::array<int64_t, 2>> chooseShape(int64_t size) {
    constexpr int64_t tile = 32;
    for (int64_t cols : {1024, 512, 256, 128, 64, 32}) {
      if (size % cols == 0 && (size / cols) % tile == 0) {
        return std::array<int64_t, 2>{size / cols, cols};
      }
    }
    if (size % tile == 0) {
      return std::array<int64_t, 2>{size / tile, tile};
    }
    return std::array<int64_t, 2>{1, size};
  }

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (!isTopLevel(op) || op.getNumLoops() != 1 || !isAllParallel(op) ||
        !hasStaticTensorOperands(op) ||
        !llvm::all_of(op.getIndexingMapsArray(),
                      [](AffineMap map) { return map.isIdentity(); })) {
      return failure();
    }
    std::optional<std::array<int64_t, 2>> shape =
        chooseShape(getLoopRanges(op).front());
    Location loc = op.getLoc();
    SmallVector<ReassociationIndices> reassociation{{0, 1}};
    auto expand = [&](Value value) -> Value {
      auto type = mlir::cast<RankedTensorType>(value.getType());
      return rewriter.create<tensor::ExpandShapeOp>(
          loc, RankedTensorType::get(*shape, type.getElementType()), value,
          reassociation);
    };
    SmallVector<Value> inputs = llvm::map_to_vector(op.getInputs(), expand);
    SmallVector<Value> inits = llvm::map_to_vector(op.getDpsInits(), expand);
    SmallVector<AffineMap> maps(
        op->getNumOperands(),
        AffineMap::getMultiDimIdentityMap(2, op.getContext()));
    auto newOp = rewriter.create<linalg::GenericOp>(
        loc, ValueRange(inits).getTypes(), inputs, inits, maps,
        SmallVector<utils::IteratorType>(2, utils::IteratorType::parallel));
    rewriter.inlineRegionBefore(op.getRegion(), newOp.getRegion(),
                                newOp.getRegion().end());
    SmallVector<Value> results;
    for (auto [result, type] :
         llvm::zip(newOp.getResults(), op.getResultTypes())) {
      results.push_back(rewriter.create<tensor::CollapseShapeOp>(
          loc, type, result, reassociation));
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

// A static reshape of tensor.empty is a tensor.empty of the result type.
template <typename ReshapeOp>
struct FoldReshapeOfEmptyPattern : public OpRewritePattern<ReshapeOp> {
  using OpRewritePattern<ReshapeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ReshapeOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = mlir::cast<RankedTensorType>(op.getResult().getType());
    if (!op.getSrc().template getDefiningOp<tensor::EmptyOp>() ||
        !resultType.hasStaticShape()) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<tensor::EmptyOp>(op, resultType.getShape(),
                                                 resultType.getElementType());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Conversion patterns.
//===----------------------------------------------------------------------===//

class LinalgToD2MRewriterCommon {
protected:
  LinalgToD2MRewriterCommon(ttcore::MemorySpace defaultInputMemSpace,
                            ttcore::MemorySpace defaultOutputMemSpace,
                            bool enableMulticastInference)
      : memorySpaces{defaultInputMemSpace, defaultOutputMemSpace},
        enableMulticastInference(enableMulticastInference) {}

  static Type getTileType(Type type) {
    if (mlir::isa<ttcore::TileType>(type)) {
      return type;
    }
    if (!mlir::isa<FloatType, IntegerType>(type)) {
      return {};
    }
    return ttcore::TileType::get(type, ttcore::TileType::getDefaultShape());
  }

  static RankedTensorType getShardType(Type type) {
    auto tensorType = mlir::cast<RankedTensorType>(type);
    auto layout = mlir::cast<ttcore::MetalLayoutAttr>(tensorType.getEncoding());
    return RankedTensorType::get(layout.getShardShape(tensorType),
                                 tensorType.getElementType());
  }

  static ttcore::MetalLayoutAttr
  getUncollapsedMetalLayout(MLIRContext *ctx, ArrayRef<int64_t> logicalShape,
                            ttcore::MemorySpace memSpace) {
    auto emptyIntervalType =
        RankedTensorType::get({0, 2}, IntegerType::get(ctx, 64));
    auto emptyCollapseIntervals =
        DenseIntElementsAttr::get(emptyIntervalType, ArrayRef<int64_t>{});
    return ttcore::MetalLayoutAttr::get(ctx, logicalShape, memSpace,
                                        ttcore::TensorMemoryLayout::Sharded,
                                        emptyCollapseIntervals);
  }

  // Lays a host tensor out as tiles on a unit grid (D2MGridSelection picks the
  // real grid). Layouts are never collapsed, so broadcast-identity maps keep
  // indexing the logical dims. With a non-Undef `oobVal` the padding of the
  // last two dims is masked with it, as reductions require.
  Value
  createTiledLayoutOp(Value value, ttcore::MemorySpace memSpace,
                      ConversionPatternRewriter &rewriter,
                      ttcore::OOBVal oobVal = ttcore::OOBVal::Undef) const {
    auto tensorType = mlir::cast<RankedTensorType>(value.getType());
    if (mlir::isa_and_nonnull<ttcore::MetalLayoutAttr>(
            tensorType.getEncoding())) {
      return value;
    }

    Location loc = value.getLoc();
    Type elementType = ttcore::TileType::get(
        tensorType.getElementType(), ttcore::TileType::getDefaultShape());
    ttcore::MetalLayoutAttr layout = getUncollapsedMetalLayout(
        rewriter.getContext(), tensorType.getShape(), memSpace);
    constexpr std::array<int64_t, 2> defaultTileShape =
        ttcore::TileType::getDefaultShape();
    SmallVector<int64_t> tileShape(defaultTileShape.begin(),
                                   defaultTileShape.end());
    SmallVector<int64_t> physicalShape = layout.getPhysicalShape(tileShape);
    SmallVector<int64_t> unitGrid(physicalShape.size(), 1);
    SmallVector<int64_t> deviceShape =
        layout.getDeviceShape(unitGrid, tileShape);

    auto emptyOp =
        rewriter.create<d2m::EmptyOp>(loc, deviceShape, elementType, layout);
    if (tensorType.getRank() > 2) {
      auto [forwardMap, inverseMap] =
          ttmlir::d2m::utils::grids::createCoreVirtMaps(rewriter.getContext(),
                                                        unitGrid, {1, 1});
      emptyOp.setVirtualGridInverseMappingAttr(AffineMapAttr::get(inverseMap));
      emptyOp.setVirtualGridForwardMappingAttr(AffineMapAttr::get(forwardMap));
    }

    Value result =
        rewriter.create<d2m::ToLayoutOp>(loc, value, emptyOp).getResult(0);
    if (oobVal != ttcore::OOBVal::Undef) {
      auto resultType = mlir::cast<RankedTensorType>(result.getType());
      auto maskOutput = rewriter.create<d2m::EmptyOp>(
          loc, resultType.getShape(), resultType.getElementType(),
          resultType.getEncoding());
      if (auto attr = emptyOp.getVirtualGridInverseMappingAttr()) {
        maskOutput.setVirtualGridInverseMappingAttr(attr);
      }
      if (auto attr = emptyOp.getVirtualGridForwardMappingAttr()) {
        maskOutput.setVirtualGridForwardMappingAttr(attr);
      }
      result = rewriter
                   .create<d2m::MaskOp>(loc, result, maskOutput,
                                        tensorType.getShape(), oobVal)
                   .getResult();
    }
    return result;
  }

  // A fresh device output for a host result type.
  Value createOutput(Location loc, RankedTensorType hostType,
                     ConversionPatternRewriter &rewriter) const {
    Value empty = rewriter.create<d2m::EmptyOp>(
        loc, hostType.getShape(), hostType.getElementType(), Attribute());
    return createTiledLayoutOp(empty, memorySpaces[1], rewriter);
  }

  static Value createHostLayoutOp(Value value, RankedTensorType hostType,
                                  ConversionPatternRewriter &rewriter) {
    auto emptyOp =
        rewriter.create<d2m::EmptyOp>(value.getLoc(), hostType.getShape(),
                                      hostType.getElementType(), Attribute());
    return rewriter.create<d2m::ToLayoutOp>(value.getLoc(), value, emptyOp)
        .getResult(0);
  }

  static SmallVector<Attribute>
  getD2MIteratorTypes(MLIRContext *ctx,
                      ArrayRef<utils::IteratorType> iterators) {
    return llvm::map_to_vector(iterators, [&](utils::IteratorType it) {
      return mlir::cast<Attribute>(ttcore::IteratorTypeAttr::get(
          ctx, it == utils::IteratorType::parallel
                   ? ttcore::IteratorType::Parallel
                   : ttcore::IteratorType::Reduction));
    });
  }

  // Same inference as TTIRToD2M: an operand indexed by a reduction dim is
  // multicast along the grid dims its parallel dims map to.
  static SmallVector<int64_t>
  getMulticastGridDims(AffineMap map, ArrayRef<utils::IteratorType> iterators) {
    SmallVector<int64_t> gridDims;
    bool foundReduction = false;
    for (auto [gridDim, expr] : llvm::enumerate(map.getResults())) {
      auto dim = mlir::dyn_cast<AffineDimExpr>(expr);
      if (!dim) {
        continue;
      }
      if (iterators[dim.getPosition()] == utils::IteratorType::parallel) {
        gridDims.push_back(static_cast<int64_t>(gridDim));
      } else {
        foundReduction = true;
      }
    }
    return foundReduction ? gridDims : SmallVector<int64_t>{};
  }

  // Creates a d2m.generic over `inputs`/`outputs` and fills its region:
  // remote_load every input shard, let `body` compute one value per output
  // from the shards, then remote_store and yield. Returns the generic.
  d2m::GenericOp createD2MGeneric(
      Location loc, ValueRange inputs, ValueRange outputs,
      ArrayRef<AffineMap> maps, ArrayRef<utils::IteratorType> iterators,
      ConversionPatternRewriter &rewriter,
      llvm::function_ref<SmallVector<Value>(ArrayRef<Value>, ArrayRef<Value>)>
          body) const {
    MLIRContext *ctx = rewriter.getContext();
    auto generic = rewriter.create<d2m::GenericOp>(
        loc, inputs, outputs, /*additionalArgs=*/ValueRange(),
        rewriter.getAffineMapArrayAttr(maps),
        rewriter.getArrayAttr(getD2MIteratorTypes(ctx, iterators)));

    auto insertPoint = rewriter.saveInsertionPoint();
    rewriter.startOpModification(generic);
    {
      Block *block = rewriter.createBlock(&generic->getRegions().front());
      rewriter.setInsertionPointToStart(block);

      SmallVector<Value> inputShards;
      for (auto [index, input] : llvm::enumerate(inputs)) {
        RankedTensorType shardType = getShardType(input.getType());
        Value buffer = rewriter.create<tensor::EmptyOp>(
            loc, shardType.getShape(), shardType.getElementType());
        SmallVector<Value> indices = d2m::utils::buildGridIndices(
            rewriter, loc, generic.getIndexingMap(index));
        SmallVector<int64_t> mcastGridDims;
        if (enableMulticastInference) {
          mcastGridDims = getMulticastGridDims(maps[index], iterators);
        }
        Value loaded;
        if (mcastGridDims.empty()) {
          loaded = rewriter
                       .create<d2m::RemoteLoadOp>(loc, shardType, buffer,
                                                  generic->getOperand(index),
                                                  indices)
                       .getResult();
        } else {
          SmallVector<Value> mcastDims =
              llvm::map_to_vector(mcastGridDims, [&](int64_t dim) -> Value {
                return rewriter.create<arith::ConstantIndexOp>(loc, dim);
              });
          loaded = rewriter
                       .create<d2m::RemoteLoadOp>(loc, shardType, buffer,
                                                  generic->getOperand(index),
                                                  indices, mcastDims)
                       .getResult();
        }
        inputShards.push_back(loaded);
      }
      SmallVector<Value> outputShards;
      for (Value output : outputs) {
        RankedTensorType shardType = getShardType(output.getType());
        outputShards.push_back(rewriter.create<tensor::EmptyOp>(
            loc, shardType.getShape(), shardType.getElementType()));
      }

      SmallVector<Value> results = body(inputShards, outputShards);
      TT_assert(results.size() == outputs.size());

      SmallVector<Value> stored;
      for (auto [outputIndex, result] : llvm::enumerate(results)) {
        std::size_t operandIndex = inputs.size() + outputIndex;
        SmallVector<Value> indices = d2m::utils::buildGridIndices(
            rewriter, loc, generic.getIndexingMap(operandIndex));
        Value operand = generic->getOperand(operandIndex);
        stored.push_back(rewriter
                             .create<d2m::RemoteStoreOp>(loc, operand.getType(),
                                                         operand, indices,
                                                         result)
                             .getResult());
      }
      rewriter.create<d2m::YieldOp>(loc, stored);
    }
    rewriter.finalizeOpModification(generic);
    rewriter.restoreInsertionPoint(insertPoint);
    return generic;
  }

  // A single 32x32 tile filled with `value` (the scaler operand of the tile
  // reduce ops), as a host tensor. Mirrors TTIRToD2M's createScaler.
  Value createScaler(Location loc, Type elementType, double value,
                     ConversionPatternRewriter &rewriter) const {
    auto hostType =
        RankedTensorType::get(ttcore::TileType::getDefaultShape(), elementType);
    Value output = createOutput(loc, hostType, rewriter);
    SmallVector<AffineMap> maps{
        AffineMap::getMultiDimIdentityMap(2, rewriter.getContext())};
    SmallVector<utils::IteratorType> iterators(2,
                                               utils::IteratorType::parallel);
    d2m::GenericOp generic = createD2MGeneric(
        loc, ValueRange{}, ValueRange{output}, maps, iterators, rewriter,
        [&](ArrayRef<Value>, ArrayRef<Value> outputShards) {
          auto shardType =
              mlir::cast<RankedTensorType>(outputShards[0].getType());
          auto tileType =
              mlir::cast<ttcore::TileType>(shardType.getElementType());
          auto inner = rewriter.create<linalg::GenericOp>(
              loc, TypeRange{shardType}, ValueRange{}, outputShards, maps,
              iterators, [&](OpBuilder &builder, Location bodyLoc, ValueRange) {
                Value scalar = builder.create<arith::ConstantOp>(
                    bodyLoc, FloatAttr::get(elementType, value));
                Value tile =
                    builder.create<d2m::TileFillOp>(bodyLoc, tileType, scalar)
                        .getResult();
                builder.create<linalg::YieldOp>(bodyLoc, tile);
              });
          return SmallVector<Value>{inner.getResult(0)};
        });
    return createHostLayoutOp(generic->getResult(0), hostType, rewriter);
  }

  std::array<ttcore::MemorySpace, 2> memorySpaces;
  bool enableMulticastInference;
};

// Converts the scalar body of an elementwise linalg.generic into tile ops.
//
// Constants (in the body or captured from outside) are kept as scalars:
// expressions of constants only are folded at compile time, and a constant
// operand of add/sub/mul/div is passed as the scalar rhs those tile ops accept
// (as D2MScalarizeConstTensors does for TTIR), so it does not occupy a DST
// slice. Only where a tile is unavoidable is it materialized with tile_fill.
class ElementwiseBodyConverter {
public:
  ElementwiseBodyConverter(OpBuilder &builder) : builder(builder) {}

  static bool isSupportedOp(Operation *op) {
    return mlir::isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
                     arith::MaximumFOp, arith::MinimumFOp, arith::MaxNumFOp,
                     arith::MinNumFOp, arith::NegFOp, arith::CmpFOp,
                     arith::ConstantOp, arith::TruncFOp, arith::ExtFOp,
                     math::AbsFOp, math::CosOp, math::ErfOp, math::ExpOp,
                     math::Exp2Op, math::ExpM1Op, math::LogOp, math::Log1pOp,
                     math::RsqrtOp, math::SinOp, math::SqrtOp, math::TanhOp,
                     math::TanOp, math::FloorOp, math::CeilOp>(op);
  }

  // A value from outside the body is supported when it is a scalar constant.
  static bool isSupportedCapture(Value value) {
    FloatAttr attr;
    return matchPattern(value, m_Constant(&attr));
  }

  static LogicalResult checkBody(Block *body) {
    for (Operation &op : body->without_terminator()) {
      if (!isSupportedOp(&op)) {
        return failure();
      }
      for (Value operand : op.getOperands()) {
        if (operand.getParentBlock() != body && !isSupportedCapture(operand)) {
          return failure();
        }
      }
    }
    for (Value operand : body->getTerminator()->getOperands()) {
      if (operand.getParentBlock() != body && !isSupportedCapture(operand)) {
        return failure();
      }
    }
    return success();
  }

  void map(Value from, Value to) { tiles.map(from, to); }

  // Maps `from` to `to` broadcast with `type`; the tile_bcast is created at
  // the first use so unused operands do not get one.
  void mapBroadcast(Value from, Value to, d2m::TileBcastType type) {
    pendingBroadcasts[from] = {to, type};
  }

  // Emits the tile ops for `src` (into the builder's insertion point) and
  // returns the tiles yielded.
  FailureOr<SmallVector<Value>> convert(Block *src) {
    promote = needsF32Promotion(src);
    findGeluIdioms(src);
    for (Operation &op : src->without_terminator()) {
      if (skipped.contains(&op)) {
        continue;
      }
      if (auto it = geluInputs.find(&op); it != geluInputs.end()) {
        FailureOr<Value> input = getTile(it->second);
        if (failed(input)) {
          return failure();
        }
        tiles.map(
            op.getResult(0),
            builder
                .create<d2m::TileGeluOp>(
                    op.getLoc(), tileTypeOf(op.getResult(0).getType()), *input)
                .getResult());
        continue;
      }
      if (failed(convertOp(&op))) {
        return failure();
      }
    }
    SmallVector<Value> yielded;
    for (Value operand : src->getTerminator()->getOperands()) {
      FailureOr<Value> tile = getTile(operand);
      if (failed(tile)) {
        return failure();
      }
      Type outputTileType = storageTileTypeOf(operand.getType());
      if ((*tile).getType() != outputTileType) {
        tile = builder
                   .create<d2m::TileTypecastOp>(operand.getLoc(),
                                                outputTileType, *tile)
                   .getResult();
      }
      yielded.push_back(*tile);
    }
    return yielded;
  }

private:
  static Type storageTileTypeOf(Type scalarType) {
    return ttcore::TileType::get(scalarType,
                                 ttcore::TileType::getDefaultShape());
  }

  // The tile type values are computed in: f32 for every float when the body
  // is promoted.
  Type tileTypeOf(Type scalarType) const {
    if (promote && mlir::isa<FloatType>(scalarType)) {
      return storageTileTypeOf(Float32Type::get(scalarType.getContext()));
    }
    return storageTileTypeOf(scalarType);
  }

  // A body that mixes f32 with narrower floats (an epilogue reading an f32
  // matmul result, a bf16 -> f32 extension, ...) runs with a 32-bit DST. There
  // a bf16 tile op reading one operand from DST and one from a CB takes the
  // FPU dest-reuse path, which does not handle the reinterpreted 32-bit DST
  // value correctly. Computing the whole body in f32 keeps every binary op on
  // the SFPU, which loads both operands from DST; values are rounded to the
  // output type once at the end.
  static bool needsF32Promotion(Block *src) {
    bool hasF32 = false;
    bool hasNarrowFloat = false;
    auto visit = [&](Type type) {
      if (auto floatType = mlir::dyn_cast<FloatType>(type)) {
        (floatType.isF32() ? hasF32 : hasNarrowFloat) = true;
      }
    };
    for (BlockArgument arg : src->getArguments()) {
      if (!arg.use_empty()) {
        visit(arg.getType());
      }
    }
    for (Operation &op : src->without_terminator()) {
      for (Type type : op.getResultTypes()) {
        visit(type);
      }
    }
    for (Value operand : src->getTerminator()->getOperands()) {
      visit(operand.getType());
    }
    return hasF32 && hasNarrowFloat;
  }

  // Value of `value` if it is a constant expression (constants, captured
  // constants and foldable ops of them), without emitting anything.
  std::optional<double> evalConstant(Value value) {
    if (std::optional<FloatAttr> attr = getConstant(value)) {
      return attr->getValueAsDouble();
    }
    Operation *def = value.getDefiningOp();
    if (!def || def->getNumResults() != 1 || def->getNumOperands() == 0 ||
        !llvm::all_of(def->getOperands(), [&](Value operand) {
          return evalConstant(operand).has_value();
        })) {
      return std::nullopt;
    }
    std::optional<FloatAttr> folded = fold(def);
    if (!folded) {
      return std::nullopt;
    }
    return folded->getValueAsDouble();
  }

  bool isConstantNear(Value value, double target) {
    std::optional<double> v = evalConstant(value);
    return v && std::fabs(*v - target) <= 1.0e-2 * std::fabs(target);
  }

  // If `value` is `op(a, c)` or (commutative) `op(c, a)` with c near `target`,
  // returns a.
  template <typename OpTy>
  std::optional<Value> matchWithConstant(Value value, double target,
                                         bool commutative) {
    auto op = value.getDefiningOp<OpTy>();
    if (!op) {
      return std::nullopt;
    }
    if (isConstantNear(op->getOperand(1), target)) {
      return op->getOperand(0);
    }
    if (commutative && isConstantNear(op->getOperand(0), target)) {
      return op->getOperand(1);
    }
    return std::nullopt;
  }

  // Matches `1 + erf(x / sqrt(2))` (or `erf(x * (1/sqrt(2))) + 1`) and
  // returns x, recording the matched ops in `chain`.
  std::optional<Value> matchOnePlusErf(Value value,
                                       SmallVectorImpl<Operation *> &chain) {
    std::optional<Value> erfValue =
        matchWithConstant<arith::AddFOp>(value, 1.0, /*commutative=*/true);
    if (!erfValue) {
      return std::nullopt;
    }
    auto erf = erfValue->getDefiningOp<math::ErfOp>();
    if (!erf) {
      return std::nullopt;
    }
    Value scaled = erf.getOperand();
    std::optional<Value> x = matchWithConstant<arith::DivFOp>(
        scaled, std::sqrt(2.0), /*commutative=*/false);
    if (!x) {
      x = matchWithConstant<arith::MulFOp>(scaled, 1.0 / std::sqrt(2.0),
                                           /*commutative=*/true);
    }
    if (!x) {
      return std::nullopt;
    }
    chain.append({value.getDefiningOp(), erf, scaled.getDefiningOp()});
    return x;
  }

  // Recognizes the erf form of GELU that frontends decompose it into,
  // x * (0.5 * (1 + erf(x / sqrt(2)))) or (x * 0.5) * (1 + erf(x / sqrt(2)))
  // in any operand order, so it lowers to a single tile_gelu like ttir.gelu.
  // Besides being one SFPU op instead of six, this keeps the number of
  // resident DST values per tile at two.
  void findGeluIdioms(Block *src) {
    for (Operation &op : src->without_terminator()) {
      auto mul = mlir::dyn_cast<arith::MulFOp>(op);
      if (!mul) {
        continue;
      }
      for (unsigned side = 0; side < 2; ++side) {
        Value lhs = mul->getOperand(side);
        Value rhs = mul->getOperand(1 - side);
        SmallVector<Operation *> chain;
        std::optional<Value> x;
        // x * (0.5 * (1 + erf(x / sqrt(2))))
        if (std::optional<Value> onePlusErf = matchWithConstant<arith::MulFOp>(
                rhs, 0.5, /*commutative=*/true)) {
          x = matchOnePlusErf(*onePlusErf, chain);
          if (x && *x == lhs) {
            chain.push_back(rhs.getDefiningOp());
          } else {
            x.reset();
          }
        }
        // (x * 0.5) * (1 + erf(x / sqrt(2)))
        if (!x) {
          chain.clear();
          std::optional<Value> halfX =
              matchWithConstant<arith::MulFOp>(lhs, 0.5, /*commutative=*/true);
          std::optional<Value> erfX = matchOnePlusErf(rhs, chain);
          if (halfX && erfX && *halfX == *erfX) {
            x = erfX;
            chain.push_back(lhs.getDefiningOp());
          }
        }
        // Every interior op must feed only the pattern.
        if (!x || !llvm::all_of(chain, [&](Operation *interior) {
              return interior && interior->hasOneUse();
            })) {
          continue;
        }
        geluInputs[&op] = *x;
        skipped.insert(chain.begin(), chain.end());
        break;
      }
    }
  }

  std::optional<FloatAttr> getConstant(Value value) {
    if (auto it = constants.find(value); it != constants.end()) {
      return it->second;
    }
    FloatAttr attr;
    if (matchPattern(value, m_Constant(&attr))) {
      return attr;
    }
    return std::nullopt;
  }

  FloatAttr promoteAttr(FloatAttr attr) const {
    if (promote && !attr.getType().isF32()) {
      return FloatAttr::get(Float32Type::get(attr.getContext()),
                            attr.getValueAsDouble());
    }
    return attr;
  }

  Value getScalar(FloatAttr attr) {
    return builder.create<arith::ConstantOp>(builder.getUnknownLoc(),
                                             promoteAttr(attr));
  }

  FailureOr<Value> getTile(Value value) {
    FailureOr<Value> tile = getStorageTile(value);
    if (failed(tile) || !promote) {
      return tile;
    }
    Type computeType = tileTypeOf(
        mlir::cast<ttcore::TileType>((*tile).getType()).getElementType());
    if ((*tile).getType() == computeType) {
      return tile;
    }
    if (Value cached = promoted.lookup(value)) {
      return cached;
    }
    Value cast =
        builder.create<d2m::TileTypecastOp>(value.getLoc(), computeType, *tile)
            .getResult();
    promoted[value] = cast;
    return cast;
  }

  // The tile for `value` in the type it is stored in (block arguments) or
  // computed in (op results).
  FailureOr<Value> getStorageTile(Value value) {
    if (Value mapped = tiles.lookupOrNull(value)) {
      return mapped;
    }
    if (auto it = pendingBroadcasts.find(value);
        it != pendingBroadcasts.end()) {
      auto [source, type] = it->second;
      // When the body is promoted the broadcast lands directly as an f32
      // tile: the unpacker widens it into the 32-bit DST, while a typecast of
      // the broadcast result would reinterpret those widened bits.
      Type resultType = tileTypeOf(
          mlir::cast<ttcore::TileType>(source.getType()).getElementType());
      Value tile = builder
                       .create<d2m::TileBcastOp>(source.getLoc(), resultType,
                                                 source, type)
                       .getResult();
      tiles.map(value, tile);
      return tile;
    }
    if (std::optional<FloatAttr> attr = getConstant(value)) {
      Location loc = value.getLoc();
      Value tile = builder
                       .create<d2m::TileFillOp>(
                           loc, tileTypeOf(attr->getType()), getScalar(*attr))
                       .getResult();
      tiles.map(value, tile);
      return tile;
    }
    return failure();
  }

  // Folds `op` when all its operands are constants.
  std::optional<FloatAttr> fold(Operation *op) {
    SmallVector<double> args;
    for (Value operand : op->getOperands()) {
      std::optional<FloatAttr> attr = getConstant(operand);
      if (!attr) {
        return std::nullopt;
      }
      args.push_back(attr->getValueAsDouble());
    }
    auto resultType = mlir::dyn_cast<FloatType>(op->getResult(0).getType());
    if (!resultType) {
      return std::nullopt;
    }
    std::optional<double> result =
        llvm::TypeSwitch<Operation *, std::optional<double>>(op)
            .Case<arith::TruncFOp, arith::ExtFOp>([&](auto) { return args[0]; })
            .Case<arith::AddFOp>([&](auto) { return args[0] + args[1]; })
            .Case<arith::SubFOp>([&](auto) { return args[0] - args[1]; })
            .Case<arith::MulFOp>([&](auto) { return args[0] * args[1]; })
            .Case<arith::DivFOp>([&](auto) { return args[0] / args[1]; })
            .Case<arith::NegFOp>([&](auto) { return -args[0]; })
            .Case<arith::MaximumFOp, arith::MaxNumFOp>(
                [&](auto) { return std::max(args[0], args[1]); })
            .Case<arith::MinimumFOp, arith::MinNumFOp>(
                [&](auto) { return std::min(args[0], args[1]); })
            .Case<math::SqrtOp>([&](auto) { return std::sqrt(args[0]); })
            .Case<math::RsqrtOp>([&](auto) { return 1.0 / std::sqrt(args[0]); })
            .Case<math::ExpOp>([&](auto) { return std::exp(args[0]); })
            .Case<math::LogOp>([&](auto) { return std::log(args[0]); })
            .Case<math::TanhOp>([&](auto) { return std::tanh(args[0]); })
            .Case<math::ErfOp>([&](auto) { return std::erf(args[0]); })
            .Case<math::AbsFOp>([&](auto) { return std::fabs(args[0]); })
            .Default([](Operation *) { return std::nullopt; });
    if (!result) {
      return std::nullopt;
    }
    return FloatAttr::get(resultType, *result);
  }

  template <typename TileOp>
  LogicalResult unary(Operation *op) {
    FailureOr<Value> operand = getTile(op->getOperand(0));
    if (failed(operand)) {
      return failure();
    }
    tiles.map(op->getResult(0),
              builder
                  .create<TileOp>(op->getLoc(),
                                  tileTypeOf(op->getResult(0).getType()),
                                  *operand)
                  .getResult());
    return success();
  }

  template <typename TileOp>
  LogicalResult binary(Operation *op) {
    FailureOr<Value> lhs = getTile(op->getOperand(0));
    FailureOr<Value> rhs = getTile(op->getOperand(1));
    if (failed(lhs) || failed(rhs)) {
      return failure();
    }
    tiles.map(op->getResult(0),
              builder
                  .create<TileOp>(op->getLoc(),
                                  tileTypeOf(op->getResult(0).getType()), *lhs,
                                  *rhs)
                  .getResult());
    return success();
  }

  // add/sub/mul/div: a constant operand goes in as the scalar rhs.
  template <typename TileOp>
  LogicalResult binaryWithScalar(Operation *op, bool commutative,
                                 bool negateIfSwapped) {
    Value lhsValue = op->getOperand(0);
    Value rhsValue = op->getOperand(1);
    std::optional<FloatAttr> rhsConst = getConstant(rhsValue);
    std::optional<FloatAttr> lhsConst = getConstant(lhsValue);
    bool swap = !rhsConst && lhsConst && (commutative || negateIfSwapped);
    if (swap) {
      std::swap(lhsValue, rhsValue);
      std::swap(lhsConst, rhsConst);
    }
    if (!rhsConst) {
      return binary<TileOp>(op);
    }
    FailureOr<Value> lhs = getTile(lhsValue);
    if (failed(lhs)) {
      return failure();
    }
    Location loc = op->getLoc();
    Type tileType = tileTypeOf(op->getResult(0).getType());
    Value result =
        builder.create<TileOp>(loc, tileType, *lhs, getScalar(*rhsConst))
            .getResult();
    if (swap && negateIfSwapped) {
      // c - x == -(x - c)
      result = builder.create<d2m::TileNegativeOp>(loc, tileType, result)
                   .getResult();
    }
    tiles.map(op->getResult(0), result);
    return success();
  }

  LogicalResult convertCmpF(arith::CmpFOp op) {
    FailureOr<Value> lhs = getTile(op.getLhs());
    FailureOr<Value> rhs = getTile(op.getRhs());
    if (failed(lhs) || failed(rhs)) {
      return failure();
    }
    Location loc = op.getLoc();
    auto lhsTileType = mlir::cast<ttcore::TileType>((*lhs).getType());
    Type boolTileType = ttcore::TileType::get(
        op.getContext(), lhsTileType.getShape(), ttcore::DataType::Bool);
    Value diff =
        builder.create<d2m::TileSubOp>(loc, (*lhs).getType(), *lhs, *rhs);
    Value result;
    switch (op.getPredicate()) {
    case arith::CmpFPredicate::OEQ:
    case arith::CmpFPredicate::UEQ:
      result = builder.create<d2m::TileEqzOp>(loc, boolTileType, diff);
      break;
    case arith::CmpFPredicate::ONE:
    case arith::CmpFPredicate::UNE:
      result = builder.create<d2m::TileNezOp>(loc, boolTileType, diff);
      break;
    case arith::CmpFPredicate::OGT:
    case arith::CmpFPredicate::UGT:
      result = builder.create<d2m::TileGtzOp>(loc, boolTileType, diff);
      break;
    case arith::CmpFPredicate::OGE:
    case arith::CmpFPredicate::UGE:
      result = builder.create<d2m::TileGezOp>(loc, boolTileType, diff);
      break;
    case arith::CmpFPredicate::OLT:
    case arith::CmpFPredicate::ULT:
      result = builder.create<d2m::TileLtzOp>(loc, boolTileType, diff);
      break;
    case arith::CmpFPredicate::OLE:
    case arith::CmpFPredicate::ULE:
      result = builder.create<d2m::TileLezOp>(loc, boolTileType, diff);
      break;
    default:
      return failure();
    }
    tiles.map(op.getResult(), result);
    return success();
  }

  LogicalResult convertOp(Operation *op) {
    if (mlir::isa<arith::ConstantOp>(op)) {
      return getConstant(op->getResult(0)) ? success() : failure();
    }
    if (std::optional<FloatAttr> folded = fold(op)) {
      constants[op->getResult(0)] = *folded;
      return success();
    }
    if (auto cmp = mlir::dyn_cast<arith::CmpFOp>(op)) {
      return convertCmpF(cmp);
    }
    if (mlir::isa<arith::TruncFOp, arith::ExtFOp>(op)) {
      if (promote) {
        FailureOr<Value> operand = getTile(op->getOperand(0));
        if (failed(operand)) {
          return failure();
        }
        tiles.map(op->getResult(0), *operand);
        return success();
      }
      return unary<d2m::TileTypecastOp>(op);
    }
    if (mlir::isa<arith::AddFOp>(op)) {
      return binaryWithScalar<d2m::TileAddOp>(op, /*commutative=*/true,
                                              /*negateIfSwapped=*/false);
    }
    if (mlir::isa<arith::SubFOp>(op)) {
      return binaryWithScalar<d2m::TileSubOp>(op, /*commutative=*/false,
                                              /*negateIfSwapped=*/true);
    }
    if (mlir::isa<arith::MulFOp>(op)) {
      return binaryWithScalar<d2m::TileMulOp>(op, /*commutative=*/true,
                                              /*negateIfSwapped=*/false);
    }
    if (mlir::isa<arith::DivFOp>(op)) {
      return binaryWithScalar<d2m::TileDivOp>(op, /*commutative=*/false,
                                              /*negateIfSwapped=*/false);
    }
    if (mlir::isa<arith::MaximumFOp, arith::MaxNumFOp>(op)) {
      return binary<d2m::TileMaximumOp>(op);
    }
    if (mlir::isa<arith::MinimumFOp, arith::MinNumFOp>(op)) {
      return binary<d2m::TileMinimumOp>(op);
    }
    if (mlir::isa<arith::NegFOp>(op)) {
      return unary<d2m::TileNegativeOp>(op);
    }
    if (mlir::isa<math::AbsFOp>(op)) {
      return unary<d2m::TileAbsOp>(op);
    }
    if (mlir::isa<math::CosOp>(op)) {
      return unary<d2m::TileCosOp>(op);
    }
    if (mlir::isa<math::ErfOp>(op)) {
      return unary<d2m::TileErfOp>(op);
    }
    if (mlir::isa<math::ExpOp>(op)) {
      return unary<d2m::TileExpOp>(op);
    }
    if (mlir::isa<math::Exp2Op>(op)) {
      return unary<d2m::TileExp2Op>(op);
    }
    if (mlir::isa<math::ExpM1Op>(op)) {
      return unary<d2m::TileExpm1Op>(op);
    }
    if (mlir::isa<math::LogOp>(op)) {
      return unary<d2m::TileLogOp>(op);
    }
    if (mlir::isa<math::Log1pOp>(op)) {
      return unary<d2m::TileLog1pOp>(op);
    }
    if (mlir::isa<math::RsqrtOp>(op)) {
      return unary<d2m::TileRsqrtOp>(op);
    }
    if (mlir::isa<math::SinOp>(op)) {
      return unary<d2m::TileSinOp>(op);
    }
    if (mlir::isa<math::SqrtOp>(op)) {
      return unary<d2m::TileSqrtOp>(op);
    }
    if (mlir::isa<math::TanhOp>(op)) {
      return unary<d2m::TileTanhOp>(op);
    }
    if (mlir::isa<math::TanOp>(op)) {
      return unary<d2m::TileTanOp>(op);
    }
    if (mlir::isa<math::FloorOp>(op)) {
      return unary<d2m::TileFloorOp>(op);
    }
    if (mlir::isa<math::CeilOp>(op)) {
      return unary<d2m::TileCeilOp>(op);
    }
    return failure();
  }

  OpBuilder &builder;
  IRMapping tiles;
  DenseMap<Value, FloatAttr> constants;
  DenseMap<Value, std::pair<Value, d2m::TileBcastType>> pendingBroadcasts;
  // Whether the body is computed in f32 (see needsF32Promotion), and the f32
  // casts of narrower block arguments.
  bool promote = false;
  DenseMap<Value, Value> promoted;
  // GELU idioms: the outer mul and its input, and the interior ops.
  DenseMap<Operation *, Value> geluInputs;
  llvm::SmallPtrSet<Operation *, 8> skipped;
};

class LinalgGenericToD2MRewriter final
    : public OpConversionPattern<linalg::GenericOp>,
      LinalgToD2MRewriterCommon {
public:
  LinalgGenericToD2MRewriter(const TypeConverter &typeConverter,
                             MLIRContext *ctx,
                             ttcore::MemorySpace defaultInputMemSpace,
                             ttcore::MemorySpace defaultOutputMemSpace,
                             bool enableMulticastInference)
      : OpConversionPattern<linalg::GenericOp>(typeConverter, ctx),
        LinalgToD2MRewriterCommon(defaultInputMemSpace, defaultOutputMemSpace,
                                  enableMulticastInference) {}

  LogicalResult
  matchAndRewrite(linalg::GenericOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    if (!isTopLevel(op)) {
      return rewriter.notifyMatchFailure(op,
                                         "already nested inside d2m.generic");
    }
    if (!hasStaticTensorOperands(op) || op.getNumDpsInits() != 1 ||
        op.getNumLoops() < 2) {
      return rewriter.notifyMatchFailure(
          op, "expected a static tensor generic with one output and at least "
              "two loops");
    }
    if (isContraction(op)) {
      return convertContraction(op, adaptor, rewriter);
    }
    if (hasReduction(op)) {
      return convertReduction(op, adaptor, rewriter);
    }
    return convertElementwise(op, adaptor, rewriter);
  }

private:
  LogicalResult convertElementwise(linalg::GenericOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter) const {
    SmallVector<AffineMap> maps = op.getIndexingMapsArray();
    if (!maps.back().isIdentity() ||
        !llvm::all_of(ArrayRef<AffineMap>(maps).drop_back(),
                      isBroadcastIdentityMap)) {
      return rewriter.notifyMatchFailure(
          op, "elementwise input maps must be identity or broadcast unit dims "
              "and the output map must be the identity");
    }
    Block *srcBody = op.getBody();
    if (!srcBody->getArgument(op.getNumDpsInputs()).use_empty()) {
      return rewriter.notifyMatchFailure(op,
                                         "the body reads the output operand");
    }
    if (failed(ElementwiseBodyConverter::checkBody(srcBody))) {
      return rewriter.notifyMatchFailure(op, "unsupported body operation");
    }

    Location loc = op.getLoc();
    SmallVector<int64_t> loopRanges = getLoopRanges(op);
    unsigned numLoops = op.getNumLoops();
    SmallVector<Value> inputs =
        llvm::map_to_vector(adaptor.getInputs(), [&](Value input) {
          return createTiledLayoutOp(input, memorySpaces[0], rewriter);
        });
    auto resultType = mlir::cast<RankedTensorType>(op.getResult(0).getType());
    SmallVector<Value> outputs{createOutput(loc, resultType, rewriter)};

    // In-tile broadcast for operands held at 0 on a tile dim the loop
    // actually iterates over.
    SmallVector<d2m::TileBcastType> bcastTypes;
    for (AffineMap map : ArrayRef<AffineMap>(maps).drop_back()) {
      auto held = [&](unsigned dim) {
        return mlir::isa<AffineConstantExpr>(map.getResult(dim)) &&
               loopRanges[dim] > 1;
      };
      bool row = held(numLoops - 2);
      bool col = held(numLoops - 1);
      bcastTypes.push_back(row && col ? d2m::TileBcastType::Scalar
                           : row      ? d2m::TileBcastType::Row
                           : col      ? d2m::TileBcastType::Col
                                      : d2m::TileBcastType::None);
    }

    SmallVector<utils::IteratorType> iterators = op.getIteratorTypesArray();
    bool bodyFailed = false;
    d2m::GenericOp generic = createD2MGeneric(
        loc, inputs, outputs, maps, iterators, rewriter,
        [&](ArrayRef<Value> inputShards, ArrayRef<Value> outputShards) {
          auto inner = rewriter.create<linalg::GenericOp>(
              loc, ValueRange(outputShards).getTypes(), inputShards,
              outputShards, maps, iterators,
              [&](OpBuilder &builder, Location bodyLoc, ValueRange args) {
                ElementwiseBodyConverter converter(builder);
                for (auto [index, bcast] : llvm::enumerate(bcastTypes)) {
                  if (bcast != d2m::TileBcastType::None) {
                    converter.mapBroadcast(srcBody->getArgument(index),
                                           args[index], bcast);
                  } else {
                    converter.map(srcBody->getArgument(index), args[index]);
                  }
                }
                FailureOr<SmallVector<Value>> yielded =
                    converter.convert(srcBody);
                if (failed(yielded)) {
                  bodyFailed = true;
                  builder.create<linalg::YieldOp>(bodyLoc, args.take_back(1));
                  return;
                }
                builder.create<linalg::YieldOp>(bodyLoc, *yielded);
              });
          return SmallVector<Value>(inner.getResults());
        });
    TT_assertv(!bodyFailed, "elementwise body conversion failed after check");

    rewriter.replaceOp(
        op, createHostLayoutOp(generic->getResult(0), resultType, rewriter));
    return success();
  }

  LogicalResult convertContraction(linalg::GenericOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter) const {
    if (!hasCanonicalContractionMaps(op)) {
      return rewriter.notifyMatchFailure(
          op, "contraction is not in (batch..., m, n, k) matmul form");
    }
    std::optional<APFloat> init = getFillConstant(op.getDpsInits()[0]);
    if (!init || !init->isZero()) {
      return rewriter.notifyMatchFailure(
          op, "only contractions into a zero-filled init are supported");
    }

    Location loc = op.getLoc();
    SmallVector<Value> inputs =
        llvm::map_to_vector(adaptor.getInputs(), [&](Value input) {
          return createTiledLayoutOp(input, memorySpaces[0], rewriter);
        });
    auto resultType = mlir::cast<RankedTensorType>(op.getResult(0).getType());
    SmallVector<Value> outputs{createOutput(loc, resultType, rewriter)};
    SmallVector<AffineMap> maps = op.getIndexingMapsArray();
    SmallVector<utils::IteratorType> iterators = op.getIteratorTypesArray();

    d2m::GenericOp generic = createD2MGeneric(
        loc, inputs, outputs, maps, iterators, rewriter,
        [&](ArrayRef<Value> inputShards, ArrayRef<Value> outputShards) {
          auto inner = rewriter.create<linalg::GenericOp>(
              loc, ValueRange(outputShards).getTypes(), inputShards,
              outputShards, maps, iterators,
              [&](OpBuilder &builder, Location bodyLoc, ValueRange args) {
                Value result = builder.create<d2m::TileMatmulOp>(
                    bodyLoc, args[2].getType(), args[0], args[1], args[2]);
                builder.create<linalg::YieldOp>(bodyLoc, result);
              });
          return SmallVector<Value>(inner.getResults());
        });

    rewriter.replaceOp(
        op, createHostLayoutOp(generic->getResult(0), resultType, rewriter));
    return success();
  }

  LogicalResult convertReduction(linalg::GenericOp op, OpAdaptor adaptor,
                                 ConversionPatternRewriter &rewriter) const {
    std::optional<ReductionBody> body = matchReductionBody(op);
    if (!body || !isTrivialReduction(op, *body)) {
      return rewriter.notifyMatchFailure(
          op, "reduction body must be combiner(in, out) on one input");
    }
    unsigned numLoops = op.getNumLoops();
    SmallVector<utils::IteratorType> iterators = op.getIteratorTypesArray();
    SmallVector<unsigned> parallelDims;
    for (auto [index, it] : llvm::enumerate(iterators)) {
      if (it == utils::IteratorType::parallel) {
        parallelDims.push_back(index);
      }
    }
    AffineMap outMap = op.getIndexingMapsArray().back();
    if (outMap != getKeepDimMap(op.getContext(), numLoops, parallelDims)) {
      return rewriter.notifyMatchFailure(op,
                                         "reduction output is not keep-dim");
    }
    for (unsigned dim = 0; dim + 2 < numLoops; ++dim) {
      if (iterators[dim] == utils::IteratorType::reduction) {
        return rewriter.notifyMatchFailure(
            op, "only reductions over the last two dims are supported");
      }
    }
    std::optional<APFloat> init = getFillConstant(op.getDpsInits()[0]);
    if (!init || !isReductionIdentity(body->kind, *init)) {
      return rewriter.notifyMatchFailure(
          op, "the reduction init must be filled with the identity");
    }
    auto inputType = mlir::cast<RankedTensorType>(op.getInputs()[0].getType());
    Type elementType = inputType.getElementType();
    if (!mlir::isa<FloatType>(elementType)) {
      return rewriter.notifyMatchFailure(op,
                                         "only float reductions are supported");
    }

    bool reduceRows = iterators[numLoops - 2] == utils::IteratorType::reduction;
    bool reduceCols = iterators[numLoops - 1] == utils::IteratorType::reduction;
    d2m::ReduceDim reduceDim = reduceRows && reduceCols ? d2m::ReduceDim::RC
                               : reduceRows             ? d2m::ReduceDim::C
                                                        : d2m::ReduceDim::R;
    ttcore::OOBVal oobVal = body->kind == ReductionKind::Sum
                                ? ttcore::OOBVal::Zero
                                : ttcore::OOBVal::NegInf;

    Location loc = op.getLoc();
    MLIRContext *ctx = rewriter.getContext();
    Value scaler = createScaler(loc, elementType, 1.0, rewriter);
    SmallVector<Value> inputs{
        createTiledLayoutOp(adaptor.getInputs()[0], memorySpaces[0], rewriter,
                            oobVal),
        createTiledLayoutOp(scaler, memorySpaces[0], rewriter)};
    auto resultType = mlir::cast<RankedTensorType>(op.getResult(0).getType());
    SmallVector<Value> outputs{createOutput(loc, resultType, rewriter)};
    AffineExpr zero = getAffineConstantExpr(0, ctx);
    SmallVector<AffineMap> maps{
        AffineMap::getMultiDimIdentityMap(numLoops, ctx),
        AffineMap::get(numLoops, 0, {zero, zero}, ctx), outMap};
    auto reduceDimAttr = d2m::ReduceDimAttr::get(ctx, reduceDim);
    ReductionKind kind = body->kind;

    d2m::GenericOp generic = createD2MGeneric(
        loc, inputs, outputs, maps, iterators, rewriter,
        [&](ArrayRef<Value> inputShards, ArrayRef<Value> outputShards) {
          auto inner = rewriter.create<linalg::GenericOp>(
              loc, ValueRange(outputShards).getTypes(), inputShards,
              outputShards, maps, iterators,
              [&](OpBuilder &builder, Location bodyLoc, ValueRange args) {
                Value result;
                if (kind == ReductionKind::Sum) {
                  result = builder.create<d2m::TileReduceSumOp>(
                      bodyLoc, args[2].getType(), args[0], args[1], args[2],
                      reduceDimAttr);
                } else {
                  result = builder.create<d2m::TileReduceMaxOp>(
                      bodyLoc, args[2].getType(), args[0], args[1], args[2],
                      reduceDimAttr);
                }
                builder.create<linalg::YieldOp>(bodyLoc, result);
              });
          return SmallVector<Value>(inner.getResults());
        });

    rewriter.replaceOp(
        op, createHostLayoutOp(generic->getResult(0), resultType, rewriter));
    return success();
  }
};

// Host-level reshapes become ttir.reshape, which TTIRToD2M lowers.
template <typename ReshapeOp>
class TensorReshapeToTTIRRewriter final
    : public OpConversionPattern<ReshapeOp> {
public:
  using OpConversionPattern<ReshapeOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ReshapeOp op, typename ReshapeOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    if (!isTopLevel(op) || !hasStaticTensorOperands(op)) {
      return failure();
    }
    auto resultType = mlir::cast<RankedTensorType>(op.getResult().getType());
    SmallVector<int32_t> shape(resultType.getShape().begin(),
                               resultType.getShape().end());
    rewriter.replaceOpWithNewOp<ttir::ReshapeOp>(
        op, resultType, adaptor.getSrc(), rewriter.getI32ArrayAttr(shape));
    return success();
  }
};

class LinalgTransposeToTTIRRewriter final
    : public OpConversionPattern<linalg::TransposeOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::TransposeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    if (!isTopLevel(op) || !hasStaticTensorOperands(op)) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<ttir::PermuteOp>(
        op, op->getResult(0).getType(), adaptor.getInput(),
        rewriter.getDenseI64ArrayAttr(op.getPermutation()));
    return success();
  }
};

// A fill that is not absorbed as a contraction or reduction init becomes
// ttir.full. Absorbed fills end up unused and are erased after conversion.
class LinalgFillToTTIRRewriter final
    : public OpConversionPattern<linalg::FillOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::FillOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    if (!isTopLevel(op) || !hasStaticTensorOperands(op)) {
      return failure();
    }
    FloatAttr value;
    if (!matchPattern(op.getInputs()[0], m_Constant(&value))) {
      return rewriter.notifyMatchFailure(op, "fill value is not a constant");
    }
    rewriter.replaceOpWithNewOp<ttir::FullOp>(
        op, op.getResult(0).getType(),
        rewriter.getF32FloatAttr(value.getValueAsDouble()));
    return success();
  }
};

} // namespace

void populateLinalgToD2MNormalizationPatterns(MLIRContext *ctx,
                                              RewritePatternSet &patterns) {
  patterns.add<DecomposeSoftmaxPattern, GeneralizeNamedOpPattern,
               CanonicalizeContractionLoopsPattern, SplitReductionMapPattern,
               KeepDimReductionPattern, SplitOutputPermutationPattern,
               NormalizeInputMapsPattern, Flatten1DElementwisePattern,
               FoldReshapeOfEmptyPattern<tensor::ExpandShapeOp>,
               FoldReshapeOfEmptyPattern<tensor::CollapseShapeOp>>(ctx);
  linalg::GenericOp::getCanonicalizationPatterns(patterns, ctx);
  linalg::FillOp::getCanonicalizationPatterns(patterns, ctx);
  linalg::TransposeOp::getCanonicalizationPatterns(patterns, ctx);
  tensor::ExpandShapeOp::getCanonicalizationPatterns(patterns, ctx);
  tensor::CollapseShapeOp::getCanonicalizationPatterns(patterns, ctx);
  tensor::EmptyOp::getCanonicalizationPatterns(patterns, ctx);
}

void populateLinalgToD2MPatterns(MLIRContext *ctx, RewritePatternSet &patterns,
                                 TypeConverter &typeConverter,
                                 ttcore::MemorySpace defaultInputMemSpace,
                                 ttcore::MemorySpace defaultOutputMemSpace,
                                 bool enableMulticastInference) {
  patterns.add<LinalgGenericToD2MRewriter>(
      typeConverter, ctx, defaultInputMemSpace, defaultOutputMemSpace,
      enableMulticastInference);
  patterns.add<TensorReshapeToTTIRRewriter<tensor::ExpandShapeOp>,
               TensorReshapeToTTIRRewriter<tensor::CollapseShapeOp>,
               LinalgTransposeToTTIRRewriter, LinalgFillToTTIRRewriter>(
      typeConverter, ctx);
}

#define GEN_PASS_DEF_CONVERTLINALGTOD2M
#include "ttmlir/Conversion/Passes.h.inc"

namespace {

class ConvertLinalgToD2MPass final
    : public impl::ConvertLinalgToD2MBase<ConvertLinalgToD2MPass> {
public:
  using Base = impl::ConvertLinalgToD2MBase<ConvertLinalgToD2MPass>;
  using Base::Base;

  void runOnOperation() final {
    MLIRContext *ctx = &getContext();
    ModuleOp module = getOperation();

    bool hasTopLevelLinalg = false;
    module.walk([&](Operation *op) {
      if (mlir::isa<linalg::LinalgDialect>(op->getDialect()) &&
          isTopLevel(op)) {
        hasTopLevelLinalg = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (!hasTopLevelLinalg) {
      return;
    }

    {
      RewritePatternSet patterns(ctx);
      populateLinalgToD2MNormalizationPatterns(ctx, patterns);
      if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
        module.emitError("linalg normalization for D2M did not converge");
        return signalPassFailure();
      }
    }

    TypeConverter typeConverter;
    typeConverter.addConversion([](Type type) { return type; });
    RewritePatternSet patterns(ctx);
    populateLinalgToD2MPatterns(ctx, patterns, typeConverter,
                                defaultInputMemSpace, defaultOutputMemSpace,
                                enableMulticastInference);

    auto nested = [](Operation *op) { return !isTopLevel(op); };
    ConversionTarget target(*ctx);
    target
        .addLegalDialect<BuiltinDialect, func::FuncDialect, arith::ArithDialect,
                         math::MathDialect, ttcore::TTCoreDialect,
                         d2m::D2MDialect, ttir::TTIRDialect>();
    target.addDynamicallyLegalDialect<linalg::LinalgDialect>(nested);
    target.addLegalOp<tensor::EmptyOp>();
    target
        .addDynamicallyLegalOp<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(
            nested);
    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      return signalPassFailure();
    }

    // Inits that the conversion absorbed (fills, empties, captured scalar
    // constants) are now unused.
    IRRewriter rewriter(ctx);
    module.walk([&](func::FuncOp func) {
      if (func.isExternal()) {
        return;
      }
      Block &entry = func.getBody().front();
      bool erased = true;
      while (erased) {
        erased = false;
        for (Operation &op :
             llvm::make_early_inc_range(llvm::reverse(entry.getOperations()))) {
          if (mlir::isa<ttir::FullOp, tensor::EmptyOp, arith::ConstantOp,
                        d2m::EmptyOp>(op) &&
              op.use_empty()) {
            rewriter.eraseOp(&op);
            erased = true;
          }
        }
      }
    });
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createConvertLinalgToD2MPass() {
  return std::make_unique<ConvertLinalgToD2MPass>();
}

std::unique_ptr<OperationPass<ModuleOp>>
createConvertLinalgToD2MPass(const ConvertLinalgToD2MOptions &options) {
  return std::make_unique<ConvertLinalgToD2MPass>(options);
}

} // namespace mlir::tt
