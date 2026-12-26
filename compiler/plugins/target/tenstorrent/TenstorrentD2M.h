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
// 3. The TTMetal host function and kernels become a D2MDispatch: an ordered
//    command list over buffers, and per program the kernels with their C++
//    sources (TTEX v23, see TenstorrentD2MSerializer.cpp).

#ifndef TT_IREE_COMPILER_TENSTORRENT_D2M_H_
#define TT_IREE_COMPILER_TENSTORRENT_D2M_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "iree/schema/tt_executable_builder_util.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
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
  // Static byte offset into the binding: the subspan offset plus the offset of
  // the loaded or stored slice.
  int64_t byteOffset = 0;
  // Push-constant ordinal + 1 whose value is added to byteOffset (a dynamic
  // subspan offset); 0 for none.
  uint16_t byteOffsetConstant = 0;
  // Bytes of the tensor in row-major order.
  int64_t byteLength = 0;
};

// The TTMetal command list of a D2M dispatch, owning all storage. Mirrors the
// D2M* tables of tt_executable_def.fbs (TTEX v23).
struct D2MShardedBuffer {
  tt_iree_ttex_d2m_sharded_config_t config = {};
  std::vector<tt_iree_ttex_d2m_core_range_t> shardCoreRanges;
  std::vector<uint32_t> distTensorShapeInPages;
  std::vector<uint32_t> distShardShapeInPages;
  std::vector<int32_t> distCores; // (y, x) pairs
};

struct D2MCircularBuffer {
  tt_iree_ttex_d2m_cb_config_t config = {};
  std::vector<tt_iree_ttex_d2m_core_range_t> coreRanges;
};

struct D2MBuffer {
  uint8_t kind = TT_IREE_TTEX_D2M_BUFFER_HOST;
  uint64_t address = 0;
  uint8_t dataType = 0;
  std::vector<int64_t> shape;       // host buffers
  std::vector<int64_t> hostStrides; // host buffers, in elements
  uint64_t hostVolume = 0;
  uint32_t elementSize = 0;
  std::optional<D2MShardedBuffer> sharded;
  std::optional<tt_iree_ttex_d2m_interleaved_config_t> interleaved;
  std::optional<D2MCircularBuffer> circularBuffer;
};

struct D2MKernel {
  std::string symbol;
  std::string source;
  uint8_t type = TT_IREE_TTEX_D2M_KERNEL_DATA_MOVEMENT;
  std::vector<tt_iree_ttex_d2m_core_range_t> coreRanges;
  uint8_t dmProcessor = 0;
  uint8_t nocIndex = 0;
  uint8_t mathFidelity = 0;
  bool fp32DestAccEn = false;
  bool dstFullSyncEn = false;
  bool mathApproxMode = false;
  std::vector<uint8_t> unpackToDestMode;
  std::vector<tt_iree_ttex_d2m_kernel_arg_t> ctArgs;
  std::vector<tt_iree_ttex_d2m_kernel_arg_t> commonRtArgs;
  std::vector<tt_iree_ttex_d2m_kernel_arg_t> rtArgs;
};

struct D2MProgram {
  // Buffer indices; TT_IREE_TTEX_D2M_NO_BUFFER for local semaphores.
  std::vector<uint32_t> args;
  // Per arg; empty when the program has no local semaphores.
  std::vector<uint32_t> semaphoreInitialValues;
  // Indices into args of the buffers the program writes, when known.
  std::optional<std::vector<uint32_t>> writtenArgs;
  std::vector<uint32_t> cbPorts;
  std::vector<uint32_t> cbBuffers;
  std::vector<D2MKernel> kernels;
};

// Result of the boundary adapter + D2M pipeline + TTMetal serialization.
struct D2MDispatch {
  // HAL bindings of @main's inputs and results, in order.
  std::vector<D2MBindingRef> inputBindings;
  std::vector<D2MBindingRef> outputBindings;
  // Host buffers holding @main's inputs and results.
  std::vector<uint32_t> inputBuffers;
  std::vector<uint32_t> outputBuffers;
  std::vector<D2MBuffer> buffers;
  std::vector<D2MProgram> programs;
  std::vector<tt_iree_ttex_d2m_command_t> commands;
};

// C descriptors pointing into a D2MDispatch, for the TTEX builder. Neither the
// dispatch nor this object may move while `desc` is in use.
struct D2MDispatchDesc {
  tt_iree_ttex_d2m_program_list_desc_t desc = {};
  std::vector<tt_iree_ttex_d2m_buffer_desc_t> buffers;
  std::vector<tt_iree_ttex_d2m_program_desc_t> programs;
  std::vector<std::vector<tt_iree_ttex_d2m_kernel_desc_t>> kernels;
  std::vector<tt_iree_ttex_d2m_binding_ref_t> inputBindings;
  std::vector<tt_iree_ttex_d2m_binding_ref_t> outputBindings;
  std::vector<tt_iree_ttex_d2m_sharded_config_t> sharded;
  std::vector<tt_iree_ttex_d2m_cb_config_t> circularBuffers;
};

void buildD2MDispatchDesc(const D2MDispatch &dispatch, D2MDispatchDesc &out);

// Fills `out` from the lowered TTMetal module (TenstorrentD2MSerializer.cpp).
// Errors are emitted on the module's ops.
LogicalResult serializeD2MTTMetalModule(ModuleOp root, D2MDispatch &out);

// Returns the D2M compile of `funcOp`, or failure with diagnostics attached
// to `funcOp`. Thread-safe: each call uses its own MLIRContext.
FailureOr<D2MDispatch> compileDispatchWithD2M(func::FuncOp funcOp,
                                              StringRef exportName,
                                              const D2MCompileOptions &options);

} // namespace mlir::iree_compiler::tenstorrent

#endif // TT_IREE_COMPILER_TENSTORRENT_D2M_H_
