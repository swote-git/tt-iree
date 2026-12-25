add_mlir_dialect(TTCoreOps ttcore)

set(LLVM_TARGET_DEFINITIONS TTCoreAttrInterfaces.td)
mlir_tablegen(TTCoreAttrInterfaces.h.inc -gen-attr-interface-decls)
mlir_tablegen(TTCoreAttrInterfaces.cpp.inc -gen-attr-interface-defs)
add_public_tablegen_target(TTCoreAttrInterfacesIncGen)

set(LLVM_TARGET_DEFINITIONS TTCoreOps.td)
mlir_tablegen(TTCoreOpsAttrDefs.h.inc -gen-attrdef-decls)
mlir_tablegen(TTCoreOpsAttrDefs.cpp.inc -gen-attrdef-defs)
add_public_tablegen_target(MLIRTTCoreOpsAttributesIncGen)

set(LLVM_TARGET_DEFINITIONS TTCoreOpsEnums.td)
mlir_tablegen(TTCoreOpsEnums.h.inc -gen-enum-decls)
mlir_tablegen(TTCoreOpsEnums.cpp.inc -gen-enum-defs)
add_public_tablegen_target(MLIRTTCoreOpsEnumsIncGen)
