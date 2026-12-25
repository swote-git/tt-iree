add_mlir_dialect(TTIROps ttir)

set(LLVM_TARGET_DEFINITIONS TTIROpsAttrs.td)
mlir_tablegen(TTIROpsAttrs.h.inc -gen-attrdef-decls)
mlir_tablegen(TTIROpsAttrs.cpp.inc -gen-attrdef-defs)
add_public_tablegen_target(TTIROpsAttrsIncGen)

set(LLVM_TARGET_DEFINITIONS TTIROpsTypes.td)
mlir_tablegen(TTIROpsTypeDefs.h.inc -gen-typedef-decls)
mlir_tablegen(TTIROpsTypeDefs.cpp.inc -gen-typedef-defs)
add_public_tablegen_target(MLIRTTIROpsTypesIncGen)

set(LLVM_TARGET_DEFINITIONS TTIROpsEnums.td)
mlir_tablegen(TTIROpsEnums.h.inc -gen-enum-decls)
mlir_tablegen(TTIROpsEnums.cpp.inc -gen-enum-defs)
add_public_tablegen_target(MLIRTTIROpsEnumsIncGen)

set(LLVM_TARGET_DEFINITIONS TTIROpsInterfaces.td)
mlir_tablegen(TTIROpsInterfaces.h.inc -gen-op-interface-decls)
mlir_tablegen(TTIROpsInterfaces.cpp.inc -gen-op-interface-defs)
add_public_tablegen_target(TTIROpsInterfacesIncGen)
