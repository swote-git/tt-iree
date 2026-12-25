// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "TenstorrentD2M.h"

#include <fstream>
#include <optional>

#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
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

static FailureOr<D2MBindingRef>
bindingRefFor(Operation *user, Value dispatchTensor, RankedTensorType type) {
  auto subspan =
      dispatchTensor.getDefiningOp<IREE::HAL::InterfaceBindingSubspanOp>();
  if (!subspan) {
    return user->emitError("D2M: dispatch tensor is not a binding subspan");
  }
  D2MBindingRef ref;
  ref.binding = subspan.getBinding().getZExtValue();
  if (Value offset = subspan.getByteOffset()) {
    APInt value;
    if (!matchPattern(offset, m_ConstantInt(&value))) {
      return user->emitError(
          "D2M: binding offset must be a constant (push-constant offsets "
          "are not supported)");
    }
    ref.byteOffset = value.getSExtValue();
  }
  if (!type.hasStaticShape()) {
    return user->emitError("D2M: dynamic shapes are not supported");
  }
  unsigned bits = type.getElementTypeBitWidth();
  if (bits % 8 != 0) {
    return user->emitError("D2M: sub-byte element types are not supported");
  }
  ref.byteLength = type.getNumElements() * (bits / 8);
  return ref;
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
  for (Operation &op : block.without_terminator()) {
    if (isa<IREE::HAL::InterfaceBindingSubspanOp>(op) ||
        op.getName().getStringRef() == "iree_codegen.workgroup_count_hint") {
      continue;
    }
    if (auto load = dyn_cast<IREE::TensorExt::DispatchTensorLoadOp>(op)) {
      if (!load.isLoadOfWholeSource()) {
        return load.emitError(
            "D2M: only loads of a whole binding are supported");
      }
      auto type = cast<RankedTensorType>(load.getResult().getType());
      FailureOr<D2MBindingRef> ref =
          bindingRefFor(load, load.getSource(), type);
      if (failed(ref)) {
        return failure();
      }
      adapted.inputs.push_back(*ref);
      loads.push_back(load.getResult());
      continue;
    }
    if (auto store = dyn_cast<IREE::TensorExt::DispatchTensorStoreOp>(op)) {
      if (!store.isStoreToWholeTarget()) {
        return store.emitError(
            "D2M: only stores of a whole binding are supported");
      }
      auto type = cast<RankedTensorType>(store.getValue().getType());
      FailureOr<D2MBindingRef> ref =
          bindingRefFor(store, store.getTarget(), type);
      if (failed(ref)) {
        return failure();
      }
      adapted.outputs.push_back(*ref);
      storedValues.push_back(store.getValue());
      continue;
    }
    if (isa<IREE::HAL::InterfaceConstantLoadOp>(op)) {
      return op.emitError(
          "D2M: push constants (dynamic shapes or offsets) are not supported");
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
