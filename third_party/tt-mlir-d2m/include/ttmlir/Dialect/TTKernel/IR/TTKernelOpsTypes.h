// SPDX-FileCopyrightText: (c) 2024 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#ifndef TTMLIR_DIALECT_TTKERNEL_IR_TTKERNELOPSTYPES_H
#define TTMLIR_DIALECT_TTKERNEL_IR_TTKERNELOPSTYPES_H

#include "ttmlir/Dialect/TTCore/IR/TTCoreOpsTypes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "ttmlir/Dialect/TTCore/IR/TTCoreOpsTypes.h"

#include "ttmlir/Dialect/TTKernel/IR/TTKernelOpsEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "ttmlir/Dialect/TTKernel/IR/TTKernelOpsTypes.h.inc"

#define GET_ATTRDEF_CLASSES
#include "ttmlir/Dialect/TTKernel/IR/TTKernelOpsAttrDefs.h.inc"

namespace mlir::tt::ttkernel {
// Unit attribute on a compute kernel function whose DST register holds 32-bit
// tiles. D2M -> TTKernel lowering sets it from the DST buffer type that
// InsertDstRegisterAccess chose. Host-side lowering then enables
// fp32_dest_acc_en for the kernel.
inline constexpr llvm::StringLiteral kFp32DestAccAttrName =
    "ttkernel.fp32_dest_acc";
} // namespace mlir::tt::ttkernel

#endif
