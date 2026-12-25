add_mlir_dialect(TTMetalOps ttmetal)

set(LLVM_TARGET_DEFINITIONS TTMetalAttrInterfaces.td)
mlir_tablegen(TTMetalAttrInterfaces.h.inc -gen-attr-interface-decls)
mlir_tablegen(TTMetalAttrInterfaces.cpp.inc -gen-attr-interface-defs)
add_public_tablegen_target(TTMetalAttrInterfacesIncGen)

set(LLVM_TARGET_DEFINITIONS TTMetalOpsAttrs.td)
mlir_tablegen(TTMetalOpsAttrDefs.h.inc -gen-attrdef-decls)
mlir_tablegen(TTMetalOpsAttrDefs.cpp.inc -gen-attrdef-defs)
add_public_tablegen_target(MLIRTTMetalOpsAttributesIncGen)

set(LLVM_TARGET_DEFINITIONS TTMetalOpsEnums.td)
mlir_tablegen(TTMetalOpsEnums.h.inc -gen-enum-decls)
mlir_tablegen(TTMetalOpsEnums.cpp.inc -gen-enum-defs)
add_public_tablegen_target(MLIRTTMetalOpsEnumsIncGen)
