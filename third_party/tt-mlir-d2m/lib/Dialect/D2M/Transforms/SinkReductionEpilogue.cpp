// SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "ttmlir/Dialect/D2M/IR/D2MGenericRegionOps.h"
#include "ttmlir/Dialect/D2M/IR/D2MOps.h"
#include "ttmlir/Dialect/D2M/Transforms/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/SetVector.h"

namespace mlir::tt::d2m {
#define GEN_PASS_DEF_D2MSINKREDUCTIONEPILOGUE
#include "ttmlir/Dialect/D2M/Transforms/Passes.h.inc"

namespace {

static bool hasReductionIterator(linalg::GenericOp op) {
  return llvm::any_of(op.getIteratorTypesArray(),
                      [](mlir::utils::IteratorType t) {
                        return t == mlir::utils::IteratorType::reduction;
                      });
}

// An op that may run once after the reduction loop instead of once per
// reduction step: elementwise compute, the output store, loads of epilogue
// operands (e.g. a bias or residual), buffer allocation, and side-effect-free
// index arithmetic. Whether a load or store is invariant across reduction
// steps is checked separately: the tail must not use the reduction IV.
static bool isSinkable(Operation *op) {
  if (auto generic = dyn_cast<linalg::GenericOp>(op)) {
    return !hasReductionIterator(generic);
  }
  if (isa<RemoteLoadOp, RemoteStoreOp, memref::AllocOp>(op)) {
    return true;
  }
  return op->getNumRegions() == 0 && isMemoryEffectFree(op);
}

// Moves the epilogue tail of one reduction loop body after the loop. Returns
// true if the loop was changed.
static bool sinkEpilogue(affine::AffineForOp loop, bool sinkPlainStores) {
  Block *body = loop.getBody();
  linalg::GenericOp reduction;
  for (Operation &op : body->without_terminator()) {
    if (auto generic = dyn_cast<linalg::GenericOp>(&op);
        generic && hasReductionIterator(generic)) {
      reduction = generic;
    }
  }
  // Only tile_matmul reductions are handled: they accumulate in place across
  // the loop (packer L1 accumulation into a fixed buffer), so the value after
  // the last step is the result. Other reductions may rely on per-step CB
  // handoff of the partial result.
  if (!reduction ||
      !reduction->walk([](TileMatmulOp) { return WalkResult::interrupt(); })
           .wasInterrupted()) {
    return false;
  }

  llvm::SetVector<Operation *> tail;
  for (Operation *op = reduction->getNextNode(); op != body->getTerminator();
       op = op->getNextNode()) {
    if (!isSinkable(op)) {
      return false;
    }
    tail.insert(op);
  }
  bool hasEpilogue = llvm::any_of(
      tail, [](Operation *op) { return isa<linalg::GenericOp>(op); });
  bool hasStore =
      llvm::any_of(tail, [](Operation *op) { return isa<RemoteStoreOp>(op); });
  if (!hasEpilogue && !(sinkPlainStores && hasStore)) {
    return false;
  }

  // Every value the tail reads from the loop body must either come from the
  // tail itself or be defined by an op that can be hoisted in front of the
  // loop: an argument-free allocation (e.g. the accumulator shared with the
  // reduction) or a side-effect-free op whose operands are all defined outside
  // the loop (e.g. an index constant). In particular the tail must not depend
  // on the reduction IV.
  auto isHoistable = [&](Operation *def) {
    if (auto alloc = dyn_cast<memref::AllocOp>(def)) {
      return alloc->getNumOperands() == 0;
    }
    return def->getNumRegions() == 0 && isMemoryEffectFree(def) &&
           llvm::all_of(def->getOperands(), [&](Value v) {
             return !loop->isAncestor(v.getParentBlock()->getParentOp());
           });
  };
  llvm::SetVector<Operation *> hoist;
  Value iv = loop.getInductionVar();
  bool legal = true;
  for (Operation *op : tail) {
    op->walk([&](Operation *nested) {
      for (Value operand : nested->getOperands()) {
        if (operand == iv) {
          legal = false;
          return WalkResult::interrupt();
        }
        Operation *def = operand.getDefiningOp();
        if (!def || def->getBlock() != body || tail.contains(def)) {
          continue;
        }
        if (!isHoistable(def)) {
          legal = false;
          return WalkResult::interrupt();
        }
        hoist.insert(def);
      }
      return WalkResult::advance();
    });
    if (!legal) {
      return false;
    }
  }

  SmallVector<Operation *> hoistInOrder(hoist.begin(), hoist.end());
  llvm::sort(hoistInOrder,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  for (Operation *def : hoistInOrder) {
    def->moveBefore(loop);
  }
  Operation *insertAfter = loop;
  for (Operation *op : tail) {
    op->moveAfter(insertAfter);
    insertAfter = op;
  }
  return true;
}

class D2MSinkReductionEpilogue
    : public impl::D2MSinkReductionEpilogueBase<D2MSinkReductionEpilogue> {
public:
  using impl::D2MSinkReductionEpilogueBase<
      D2MSinkReductionEpilogue>::D2MSinkReductionEpilogueBase;

  void runOnOperation() final {
    SmallVector<affine::AffineForOp> loops;
    getOperation()->walk([&](GenericOp generic) {
      if (generic.getNumRegions() != 1) {
        return;
      }
      generic->walk([&](affine::AffineForOp loop) {
        if (loop->hasAttr("d2m.reduction_loop")) {
          loops.push_back(loop);
        }
      });
    });
    for (affine::AffineForOp loop : loops) {
      sinkEpilogue(loop, sinkPlainStores);
    }
  }
};

} // namespace
} // namespace mlir::tt::d2m
