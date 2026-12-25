// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "TenstorrentD2M.h"

#include <fstream>
#include <limits>
#include <optional>

#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/BufferDeallocationOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Linalg/Transforms/SubsetInsertionOpInterfaceImpl.h"
#include "mlir/Dialect/MLProgram/IR/MLProgram.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/SubsetInsertionOpInterfaceImpl.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include "ttmlir/Dialect/D2M/IR/D2M.h"
#include "ttmlir/Dialect/D2M/Pipelines/D2MPipelines.h"
#include "ttmlir/Dialect/Linalg/Transforms/SynchronizableOpInterfaceImpl.h"
#include "ttmlir/Dialect/TTCore/IR/TTCore.h"
#include "ttmlir/Dialect/TTCore/IR/TTCoreOpsTypes.h"
#include "ttmlir/Dialect/TTIR/IR/TTIR.h"
#include "ttmlir/Dialect/TTKernel/IR/TTKernel.h"
#include "ttmlir/Dialect/TTMetal/IR/TTMetal.h"
#include "ttmlir/Target/TTKernel/TTKernelToCpp.h"

namespace mlir::iree_compiler::tenstorrent {
namespace {

#include "TenstorrentD2MSystemDesc.inc"

//===----------------------------------------------------------------------===//
// HAL boundary adapter
//===----------------------------------------------------------------------===//

struct AdaptedDispatch {
  std::string moduleText;
  std::vector<D2MBindingRef> inputs;
  std::vector<D2MBindingRef> outputs;
};

static bool isIREEOrHALOp(Operation *op) {
  StringRef ns = op->getName().getDialectNamespace();
  return ns == "hal" || ns.starts_with("iree");
}

// Follows a subspan byte offset back to a constant or to a push constant
// (hal.interface.constant.load, through index casts and util.assume.int).
// `offsetOps` collects the non-constant ops on the way: they only compute
// binding offsets and stay out of the D2M module.
static LogicalResult traceByteOffset(Value value, D2MBindingRef &ref,
                                     llvm::SetVector<Operation *> &offsetOps) {
  for (unsigned depth = 0; depth < 8; ++depth) {
    APInt constant;
    if (matchPattern(value, m_ConstantInt(&constant))) {
      if (constant.isNegative()) {
        return failure();
      }
      ref.byteOffset += constant.getSExtValue();
      return success();
    }
    Operation *def = value.getDefiningOp();
    if (!def) {
      return failure();
    }
    if (auto load = dyn_cast<IREE::HAL::InterfaceConstantLoadOp>(def)) {
      uint64_t ordinal = load.getOrdinal().getZExtValue();
      if (ordinal + 1 >= std::numeric_limits<uint16_t>::max()) {
        return failure();
      }
      offsetOps.insert(def);
      ref.byteOffsetConstant = static_cast<uint16_t>(ordinal + 1);
      return success();
    }
    if (def->getName().getStringRef() == "util.assume.int") {
      offsetOps.insert(def);
      value = def->getOperand(cast<OpResult>(value).getResultNumber());
      continue;
    }
    if (isa<arith::IndexCastUIOp, arith::IndexCastOp>(def)) {
      offsetOps.insert(def);
      value = def->getOperand(0);
      continue;
    }
    return failure();
  }
  return failure();
}

// Element offset of a static unit-stride slice of a row-major `shape` that is
// one contiguous range: the dims before the first non-unit slice dim are
// unit, and the dims after it are whole.
static FailureOr<int64_t> contiguousSliceOffset(ArrayRef<int64_t> shape,
                                                ArrayRef<OpFoldResult> offsets,
                                                ArrayRef<OpFoldResult> sizes,
                                                ArrayRef<OpFoldResult> strides) {
  const size_t rank = shape.size();
  if (offsets.size() != rank || sizes.size() != rank ||
      strides.size() != rank || ShapedType::isDynamicShape(shape)) {
    return failure();
  }
  SmallVector<int64_t> offset(rank), size(rank);
  for (size_t d = 0; d < rank; ++d) {
    std::optional<int64_t> o = getConstantIntValue(offsets[d]);
    std::optional<int64_t> n = getConstantIntValue(sizes[d]);
    std::optional<int64_t> st = getConstantIntValue(strides[d]);
    if (!o || !n || !st || *st != 1 || *o < 0 || *o + *n > shape[d]) {
      return failure();
    }
    offset[d] = *o;
    size[d] = *n;
  }
  size_t first = 0;
  while (first + 1 < rank && size[first] == 1) {
    ++first;
  }
  for (size_t d = first + 1; d < rank; ++d) {
    if (offset[d] != 0 || size[d] != shape[d]) {
      return failure();
    }
  }
  int64_t linear = 0;
  for (size_t d = 0; d < rank; ++d) {
    linear = linear * shape[d] + offset[d];
  }
  return linear;
}

static FailureOr<D2MBindingRef>
bindingRefFor(Operation *user, Value dispatchTensor, RankedTensorType type,
              ArrayRef<int64_t> sourceShape, ArrayRef<OpFoldResult> offsets,
              ArrayRef<OpFoldResult> sizes, ArrayRef<OpFoldResult> strides,
              llvm::SetVector<Operation *> &offsetOps) {
  auto subspan =
      dispatchTensor.getDefiningOp<IREE::HAL::InterfaceBindingSubspanOp>();
  if (!subspan) {
    return user->emitError("D2M: dispatch tensor is not a binding subspan");
  }
  if (!type.hasStaticShape()) {
    return user->emitError("D2M: dynamic shapes are not supported");
  }
  unsigned bits = type.getElementTypeBitWidth();
  if (bits % 8 != 0) {
    return user->emitError("D2M: sub-byte element types are not supported");
  }
  D2MBindingRef ref;
  ref.binding = subspan.getBinding().getZExtValue();
  if (Value offset = subspan.getByteOffset()) {
    if (failed(traceByteOffset(offset, ref, offsetOps))) {
      return user->emitError("D2M: binding offset must be a constant or a "
                             "push constant");
    }
  }
  FailureOr<int64_t> sliceOffset =
      contiguousSliceOffset(sourceShape, offsets, sizes, strides);
  if (failed(sliceOffset)) {
    return user->emitError(
        "D2M: only static contiguous slices of a binding are supported");
  }
  ref.byteOffset += *sliceOffset * (bits / 8);
  ref.byteLength = type.getNumElements() * (bits / 8);
  return ref;
}

// Pure elementwise dispatches reach the target flattened to rank 1, which D2M
// lays out as a single tile row and cannot fit in L1. When every tensor of
// @main is rank 1 with the same static size and only identity-mapped parallel
// linalg.generic ops and tensor.empty touch them, retype them all to a
// tile-aligned 2D shape (the bytes are the same row-major data).
static void expandRank1Elementwise(func::FuncOp mainFunc) {
  int64_t numElements = -1;
  bool supported = true;
  auto checkType = [&](Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (!tensor) {
      return;
    }
    if (tensor.getRank() != 1 || !tensor.hasStaticShape() ||
        (numElements >= 0 && tensor.getNumElements() != numElements)) {
      supported = false;
      return;
    }
    numElements = tensor.getNumElements();
  };
  for (Type type : mainFunc.getArgumentTypes()) {
    checkType(type);
  }
  mainFunc.walk([&](Operation *op) {
    if (op == mainFunc.getOperation()) {
      return;
    }
    bool touchesTensors = llvm::any_of(op->getOperandTypes(),
                                       llvm::IsaPred<RankedTensorType>) ||
                          llvm::any_of(op->getResultTypes(),
                                       llvm::IsaPred<RankedTensorType>);
    if (!touchesTensors) {
      if (isa<linalg::IndexOp>(op)) {
        supported = false;
      }
      return;
    }
    if (auto generic = dyn_cast<linalg::GenericOp>(op)) {
      if (generic.getNumReductionLoops() != 0 ||
          !llvm::all_of(generic.getIndexingMapsArray(),
                        [](AffineMap map) { return map.isIdentity(); })) {
        supported = false;
      }
    } else if (!isa<tensor::EmptyOp, func::ReturnOp>(op)) {
      supported = false;
    }
    for (Type type : op->getResultTypes()) {
      checkType(type);
    }
  });
  constexpr int64_t kTile = 32 * 32;
  if (!supported || numElements <= 0 || numElements % kTile != 0) {
    return;
  }
  // Split the tiles into rows x cols so the D2M grid selection (the largest
  // divisor of each tile dimension within the worker grid) uses the most
  // cores of the P100A 10x11 worker grid.
  const int64_t tiles = numElements / kTile;
  auto largestDivisorUpTo = [](int64_t n, int64_t bound) {
    for (int64_t d = std::min(n, bound); d > 1; --d) {
      if (n % d == 0) {
        return d;
      }
    }
    return int64_t{1};
  };
  int64_t bestRows = 1, bestScore = 0;
  for (int64_t rows = 1; rows <= tiles; ++rows) {
    if (tiles % rows != 0) {
      continue;
    }
    int64_t score =
        largestDivisorUpTo(rows, 10) * largestDivisorUpTo(tiles / rows, 11);
    if (score > bestScore) {
      bestScore = score;
      bestRows = rows;
    }
  }
  SmallVector<int64_t> shape2d = {bestRows * 32, numElements / (bestRows * 32)};
  auto retype = [&](Value value) {
    if (auto tensor = dyn_cast<RankedTensorType>(value.getType())) {
      value.setType(RankedTensorType::get(shape2d, tensor.getElementType()));
    }
  };
  MLIRContext *ctx = mainFunc.getContext();
  for (BlockArgument arg : mainFunc.getArguments()) {
    retype(arg);
  }
  mainFunc.walk([&](Operation *op) {
    for (Value result : op->getResults()) {
      retype(result);
    }
    if (auto generic = dyn_cast<linalg::GenericOp>(op)) {
      AffineMap identity = AffineMap::getMultiDimIdentityMap(2, ctx);
      SmallVector<Attribute> maps(generic.getNumDpsInputs() +
                                      generic.getNumDpsInits(),
                                  AffineMapAttr::get(identity));
      generic.setIndexingMapsAttr(ArrayAttr::get(ctx, maps));
      Attribute parallel = linalg::IteratorTypeAttr::get(
          ctx, utils::IteratorType::parallel);
      generic.setIteratorTypesAttr(ArrayAttr::get(ctx, {parallel, parallel}));
    }
  });
  Block &entry = mainFunc.getBody().front();
  mainFunc.setType(FunctionType::get(ctx, entry.getArgumentTypes(),
                                     entry.getTerminator()->getOperandTypes()));
}

// Rewrites linalg.generic body ops that D2M's elementwise body conversion
// lacks into equivalent ones it has: math.fpowi and math.powf with a constant
// integer exponent of 1-4 become multiplies, and arith.select between the two
// operands of an ordering arith.cmpf (how torch exports relu, clamp and
// maximum) becomes maximumf / minimumf.
static void canonicalizeGenericBodies(func::FuncOp mainFunc) {
  SmallVector<Operation *> candidates;
  mainFunc.walk([&](Operation *op) {
    if (isa<math::FPowIOp, math::PowFOp, arith::SelectOp>(op) &&
        op->getParentOfType<linalg::GenericOp>()) {
      candidates.push_back(op);
    }
  });
  auto smallExponent = [](Value exponent) -> std::optional<int64_t> {
    APInt intValue;
    if (matchPattern(exponent, m_ConstantInt(&intValue))) {
      int64_t n = intValue.getSExtValue();
      return n >= 1 && n <= 4 ? std::optional<int64_t>(n) : std::nullopt;
    }
    FloatAttr floatValue;
    if (matchPattern(exponent, m_Constant(&floatValue))) {
      double d = floatValue.getValueAsDouble();
      if (d >= 1.0 && d <= 4.0 && d == static_cast<double>(int64_t(d))) {
        return static_cast<int64_t>(d);
      }
    }
    return std::nullopt;
  };
  for (Operation *op : candidates) {
    OpBuilder builder(op);
    Location loc = op->getLoc();
    if (isa<math::FPowIOp, math::PowFOp>(op)) {
      std::optional<int64_t> n = smallExponent(op->getOperand(1));
      if (!n) {
        continue;
      }
      Value base = op->getOperand(0), result = base;
      for (int64_t i = 1; i < *n; ++i) {
        result = builder.create<arith::MulFOp>(loc, result, base);
      }
      op->getResult(0).replaceAllUsesWith(result);
      op->erase();
      continue;
    }
    auto select = cast<arith::SelectOp>(op);
    auto cmp = select.getCondition().getDefiningOp<arith::CmpFOp>();
    if (!cmp || !isa<FloatType>(select.getType())) {
      continue;
    }
    Value onTrue = select.getTrueValue(), onFalse = select.getFalseValue();
    const bool same = cmp.getLhs() == onTrue && cmp.getRhs() == onFalse;
    const bool swapped = cmp.getLhs() == onFalse && cmp.getRhs() == onTrue;
    if (!same && !swapped) {
      continue;
    }
    bool greater;
    switch (cmp.getPredicate()) {
    case arith::CmpFPredicate::OGT:
    case arith::CmpFPredicate::OGE:
    case arith::CmpFPredicate::UGT:
    case arith::CmpFPredicate::UGE:
      greater = true;
      break;
    case arith::CmpFPredicate::OLT:
    case arith::CmpFPredicate::OLE:
    case arith::CmpFPredicate::ULT:
    case arith::CmpFPredicate::ULE:
      greater = false;
      break;
    default:
      continue;
    }
    // select(a > b, a, b) = max(a, b); swapping the arms gives min.
    Value result =
        greater == same
            ? builder.create<arith::MaximumFOp>(loc, onTrue, onFalse)
                  .getResult()
            : builder.create<arith::MinimumFOp>(loc, onTrue, onFalse)
                  .getResult();
    select.replaceAllUsesWith(result);
    select.erase();
    if (cmp->use_empty()) {
      cmp.erase();
    }
  }
}

// D2M grid selection pads a loop dimension that a generic's operands hold on
// different grid axes for min(grid rows, grid cols) cores. A transposed-B
// contraction holds N on B's row axis and on the result's column axis, so the
// result's N is padded for the 10 grid rows of the P100A worker grid, while a
// consumer of the result pads it for the 11 grid columns. Once N spans more
// tiles than the grid has rows, the consumer cannot reblock the result and
// grid selection asserts. Such contractions get an explicitly transposed B
// (a separate transpose generic), which keeps N on the column axis.
static void untransposeContractionRhs(func::FuncOp mainFunc) {
  constexpr int64_t kGridRows = 10;
  constexpr int64_t kTileWidth = 32;
  SmallVector<linalg::LinalgOp> contractions;
  mainFunc.walk([&](linalg::LinalgOp op) {
    if (!isa<linalg::MatmulOp, linalg::BatchMatmulOp>(op) ||
        op.getNumDpsInputs() != 2 || op.getNumDpsInits() != 1 ||
        !op.hasPureTensorSemantics()) {
      return;
    }
    const bool batch = isa<linalg::BatchMatmulOp>(op);
    MLIRContext *ctx = op->getContext();
    auto dims = [&](ArrayRef<unsigned> positions) {
      SmallVector<AffineExpr> exprs;
      for (unsigned p : positions) {
        exprs.push_back(getAffineDimExpr(p, ctx));
      }
      return AffineMap::get(batch ? 4 : 3, 0, exprs, ctx);
    };
    // (b,) m, n, k loops.
    SmallVector<AffineMap> transposedB =
        batch ? SmallVector<AffineMap>{dims({0, 1, 3}), dims({0, 2, 3}),
                                       dims({0, 1, 2})}
              : SmallVector<AffineMap>{dims({0, 2}), dims({1, 2}),
                                       dims({0, 1})};
    if (op.getIndexingMapsArray() != transposedB) {
      return;
    }
    auto rhsType = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
    if (!rhsType || !rhsType.hasStaticShape()) {
      return;
    }
    const int64_t n = rhsType.getShape()[batch ? 1 : 0];
    if ((n + kTileWidth - 1) / kTileWidth <= kGridRows) {
      return;
    }
    contractions.push_back(op);
  });
  for (linalg::LinalgOp op : contractions) {
    OpBuilder builder(op);
    Location loc = op.getLoc();
    Value lhs = op->getOperand(0), rhs = op->getOperand(1);
    Value acc = op.getDpsInits()[0];
    auto rhsType = cast<RankedTensorType>(rhs.getType());
    SmallVector<int64_t> permutation =
        rhsType.getRank() == 3 ? SmallVector<int64_t>{0, 2, 1}
                               : SmallVector<int64_t>{1, 0};
    SmallVector<int64_t> shape;
    for (int64_t p : permutation) {
      shape.push_back(rhsType.getShape()[p]);
    }
    Value init = builder.create<tensor::EmptyOp>(loc, shape,
                                                 rhsType.getElementType());
    Value transposed =
        builder.create<linalg::TransposeOp>(loc, rhs, init, permutation)
            ->getResult(0);
    Operation *replacement;
    if (isa<linalg::BatchMatmulOp>(op)) {
      replacement = builder.create<linalg::BatchMatmulOp>(
          loc, op->getResultTypes(), ValueRange{lhs, transposed},
          ValueRange{acc});
    } else {
      replacement = builder.create<linalg::MatmulOp>(
          loc, op->getResultTypes(), ValueRange{lhs, transposed},
          ValueRange{acc});
    }
    op->replaceAllUsesWith(replacement);
    op->erase();
  }
}

static FailureOr<AdaptedDispatch> adaptDispatch(func::FuncOp funcOp) {
  if (!funcOp.getBody().hasOneBlock()) {
    return funcOp.emitError("D2M: dispatch function must have one block");
  }
  Block &block = funcOp.getBody().front();
  MLIRContext *ctx = funcOp.getContext();

  AdaptedDispatch adapted;
  SmallVector<Value> loads;
  SmallVector<Value> storedValues;
  SmallVector<Operation *> bodyOps;
  llvm::SetVector<Operation *> offsetOps;
  for (Operation &op : block.without_terminator()) {
    if (auto load = dyn_cast<IREE::TensorExt::DispatchTensorLoadOp>(op)) {
      auto type = cast<RankedTensorType>(load.getResult().getType());
      FailureOr<D2MBindingRef> ref = bindingRefFor(
          load, load.getSource(), type, load.getSourceType().getShape(),
          load.getMixedOffsets(), load.getMixedSizes(), load.getMixedStrides(),
          offsetOps);
      if (failed(ref)) {
        return failure();
      }
      adapted.inputs.push_back(*ref);
      loads.push_back(load.getResult());
    } else if (auto store =
                   dyn_cast<IREE::TensorExt::DispatchTensorStoreOp>(op)) {
      auto type = cast<RankedTensorType>(store.getValue().getType());
      FailureOr<D2MBindingRef> ref = bindingRefFor(
          store, store.getTarget(), type, store.getTargetType().getShape(),
          store.getMixedOffsets(), store.getMixedSizes(),
          store.getMixedStrides(), offsetOps);
      if (failed(ref)) {
        return failure();
      }
      adapted.outputs.push_back(*ref);
      storedValues.push_back(store.getValue());
    }
  }
  // Ops that compute binding offsets must not feed anything else (push
  // constants used as dynamic shapes are not supported).
  for (Operation *op : offsetOps) {
    for (Operation *user : op->getUsers()) {
      if (!offsetOps.contains(user) &&
          !isa<IREE::HAL::InterfaceBindingSubspanOp>(user)) {
        return user->emitError("D2M: push constants are only supported as "
                               "binding offsets");
      }
    }
  }
  for (Operation &op : block.without_terminator()) {
    if (isa<IREE::HAL::InterfaceBindingSubspanOp,
            IREE::TensorExt::DispatchTensorLoadOp,
            IREE::TensorExt::DispatchTensorStoreOp>(op) ||
        offsetOps.contains(&op) ||
        op.getName().getStringRef() == "iree_codegen.workgroup_count_hint") {
      continue;
    }
    if (isa<IREE::HAL::InterfaceConstantLoadOp>(op)) {
      return op.emitError(
          "D2M: push constants are only supported as binding offsets");
    }
    WalkResult unsupported = op.walk([&](Operation *nested) {
      return isIREEOrHALOp(nested) ? WalkResult::interrupt()
                                   : WalkResult::advance();
    });
    if (unsupported.wasInterrupted()) {
      return op.emitError("D2M: unsupported op in dispatch: ")
             << op.getName();
    }
    bodyOps.push_back(&op);
  }
  if (storedValues.empty()) {
    return funcOp.emitError("D2M: dispatch stores no result");
  }

  // Build func.func @main(<loads>) -> (<stores>) in a scratch module.
  OpBuilder builder(ctx);
  OwningOpRef<ModuleOp> scratch = ModuleOp::create(funcOp.getLoc());
  builder.setInsertionPointToEnd(scratch->getBody());
  SmallVector<Type> argTypes = llvm::to_vector(
      llvm::map_range(loads, [](Value v) { return v.getType(); }));
  SmallVector<Type> resultTypes = llvm::to_vector(
      llvm::map_range(storedValues, [](Value v) { return v.getType(); }));
  auto mainFunc = builder.create<func::FuncOp>(
      funcOp.getLoc(), "main", builder.getFunctionType(argTypes, resultTypes));
  Block *entry = mainFunc.addEntryBlock();
  IRMapping mapping;
  for (auto [load, arg] : llvm::zip(loads, entry->getArguments())) {
    mapping.map(load, arg);
  }
  builder.setInsertionPointToStart(entry);
  auto empty = DictionaryAttr::get(ctx, {});
  for (Operation *op : bodyOps) {
    Operation *clone = builder.clone(*op, mapping);
    // IREE annotations (lowering configs, Tenstorrent selections) belong to
    // dialects the D2M context does not load.
    clone->walk([&](Operation *nested) { nested->setDiscardableAttrs(empty); });
  }
  SmallVector<Value> results = llvm::to_vector(
      llvm::map_range(storedValues, [&](Value v) {
        return mapping.lookupOrDefault(v);
      }));
  builder.create<func::ReturnOp>(funcOp.getLoc(), results);
  canonicalizeGenericBodies(mainFunc);
  untransposeContractionRhs(mainFunc);
  expandRank1Elementwise(mainFunc);

  llvm::raw_string_ostream os(adapted.moduleText);
  scratch->print(os);
  return adapted;
}

//===----------------------------------------------------------------------===//
// D2M compile in a private context
//===----------------------------------------------------------------------===//

static void registerD2MDialects(DialectRegistry &registry) {
  registry.insert<
      mlir::tt::ttcore::TTCoreDialect, mlir::tt::ttir::TTIRDialect,
      mlir::tt::d2m::D2MDialect, mlir::tt::ttmetal::TTMetalDialect,
      mlir::tt::ttkernel::TTKernelDialect, func::FuncDialect,
      arith::ArithDialect, math::MathDialect, ml_program::MLProgramDialect,
      tensor::TensorDialect, linalg::LinalgDialect, affine::AffineDialect,
      scf::SCFDialect, cf::ControlFlowDialect, vector::VectorDialect,
      memref::MemRefDialect, emitc::EmitCDialect,
      bufferization::BufferizationDialect>();
  func::registerInlinerExtension(registry);
  arith::registerBufferizableOpInterfaceExternalModels(registry);
  arith::registerBufferDeallocationOpInterfaceExternalModels(registry);
  linalg::registerBufferizableOpInterfaceExternalModels(registry);
  linalg::registerSubsetOpInterfaceExternalModels(registry);
  scf::registerBufferizableOpInterfaceExternalModels(registry);
  bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(
      registry);
  tensor::registerBufferizableOpInterfaceExternalModels(registry);
  tensor::registerSubsetOpInterfaceExternalModels(registry);
  vector::registerBufferizableOpInterfaceExternalModels(registry);
  linalg::registerSynchronizableOpInterfaceExternalModels(registry);
}

static FailureOr<std::string> readSystemDescText(const D2MCompileOptions &opts,
                                                 Operation *anchor) {
  if (!opts.systemDescPath.empty()) {
    std::ifstream in(opts.systemDescPath);
    if (!in) {
      return anchor->emitError("D2M: cannot read system descriptor ")
             << opts.systemDescPath;
    }
    std::string text((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    return text;
  }
  StringRef id = opts.deviceId;
  if (id == "p100a" || id == "blackhole") {
    return std::string(kTenstorrentP100ASystemDesc);
  }
  return anchor->emitError("D2M: no built-in system descriptor for device '")
         << id << "'; pass --iree-tenstorrent-d2m-system-desc";
}

static void dumpFile(const D2MCompileOptions &opts, StringRef exportName,
                     StringRef suffix, StringRef contents) {
  if (opts.dumpDir.empty()) {
    return;
  }
  llvm::sys::fs::create_directories(opts.dumpDir);
  SmallString<256> path(opts.dumpDir);
  llvm::sys::path::append(path, (exportName + suffix).str());
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec);
  if (!ec) {
    os << contents;
  }
}

} // namespace

FailureOr<D2MDispatch> compileDispatchWithD2M(func::FuncOp funcOp,
                                              StringRef exportName,
                                              const D2MCompileOptions &options) {
  FailureOr<AdaptedDispatch> adapted = adaptDispatch(funcOp);
  if (failed(adapted)) {
    return failure();
  }
  dumpFile(options, exportName, ".input.mlir", adapted->moduleText);
  FailureOr<std::string> systemDescText = readSystemDescText(options, funcOp);
  if (failed(systemDescText)) {
    return failure();
  }

  DialectRegistry registry;
  registerD2MDialects(registry);
  MLIRContext ctx(registry, MLIRContext::Threading::DISABLED);
  ctx.loadAllAvailableDialects();

  // Collect diagnostics of the private context and report them on the
  // dispatch function.
  std::string diagnostics;
  llvm::raw_string_ostream diagStream(diagnostics);
  ScopedDiagnosticHandler handler(&ctx, [&](Diagnostic &diag) {
    if (diag.getSeverity() == DiagnosticSeverity::Error) {
      diagStream << diag.getLocation() << ": " << diag.str() << "\n";
    }
    return success();
  });
  auto fail = [&](StringRef what) -> FailureOr<D2MDispatch> {
    return funcOp.emitError("D2M: ") << what << "\n" << diagnostics;
  };

  OwningOpRef<ModuleOp> module =
      parseSourceString<ModuleOp>(adapted->moduleText, &ctx);
  if (!module) {
    return fail("cannot re-parse the adapted dispatch");
  }
  Attribute systemDesc = parseAttribute(*systemDescText, &ctx);
  if (!isa_and_nonnull<mlir::tt::ttcore::SystemDescAttr>(systemDesc)) {
    return fail("invalid #ttcore.system_desc");
  }
  (*module)->setAttr(mlir::tt::ttcore::SystemDescAttr::name, systemDesc);

  PassManager pm(&ctx, ModuleOp::getOperationName());
  mlir::tt::ttmetal::D2MPipelineOptions pipelineOptions;
  std::string optionErrors;
  llvm::raw_string_ostream optionErrorStream(optionErrors);
  if (failed(pipelineOptions.parseFromString(options.pipelineOptions,
                                             optionErrorStream))) {
    return fail("invalid D2M pipeline options: " + optionErrors);
  }
  mlir::tt::ttmetal::createTTIRToTTMetalPipeline(pm, pipelineOptions);
  if (failed(pm.run(*module))) {
    return fail("ttir-to-ttmetal-pipeline failed");
  }

  if (!options.dumpDir.empty()) {
    std::string ttmetal;
    llvm::raw_string_ostream ttmetalStream(ttmetal);
    (*module)->print(ttmetalStream, OpPrintingFlags().printGenericOpForm());
    dumpFile(options, exportName, ".ttmetal.mlir", ttmetal);
    std::string kernels;
    llvm::raw_string_ostream os(kernels);
    if (failed(mlir::tt::ttkernel::translateTopLevelKernelsToCpp(*module, os))) {
      return fail("TTKernel to C++ translation failed");
    }
    dumpFile(options, exportName, ".kernels.cpp", kernels);
  }

  D2MDispatch result;
  result.inputBindings = adapted->inputs;
  result.outputBindings = adapted->outputs;
  if (failed(serializeD2MTTMetalModule(*module, result))) {
    return fail("cannot serialize the TTMetal program list");
  }
  if (result.inputBuffers.size() != result.inputBindings.size() ||
      result.outputBuffers.size() != result.outputBindings.size()) {
    return fail("TTMetal function signature does not match the dispatch");
  }
  return result;
}

} // namespace mlir::iree_compiler::tenstorrent
