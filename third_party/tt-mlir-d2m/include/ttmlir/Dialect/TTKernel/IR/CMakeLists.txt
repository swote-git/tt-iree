add_mlir_dialect(TTKernelOps ttkernel)

set(LLVM_TARGET_DEFINITIONS TTKernelOpsTypes.td)
mlir_tablegen(TTKernelOpsAttrDefs.h.inc -gen-attrdef-decls)
mlir_tablegen(TTKernelOpsAttrDefs.cpp.inc -gen-attrdef-defs)
add_public_tablegen_target(MLIRTTKernelOpsAttributesIncGen)

set(LLVM_TARGET_DEFINITIONS TTKernelOpsEnums.td)
mlir_tablegen(TTKernelOpsEnums.h.inc -gen-enum-decls)
mlir_tablegen(TTKernelOpsEnums.cpp.inc -gen-enum-defs)
add_public_tablegen_target(MLIRTTKernelOpsEnumsIncGen)
