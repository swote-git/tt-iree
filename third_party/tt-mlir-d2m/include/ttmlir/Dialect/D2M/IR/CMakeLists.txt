add_mlir_dialect(D2MOps d2m)

set(LLVM_TARGET_DEFINITIONS D2MOpsTypes.td)
mlir_tablegen(D2MOpsTypeDefs.h.inc -gen-typedef-decls)
mlir_tablegen(D2MOpsTypeDefs.cpp.inc -gen-typedef-defs)
add_public_tablegen_target(MLIRD2MOpsTypesIncGen)

set(LLVM_TARGET_DEFINITIONS D2MOpsEnums.td)
mlir_tablegen(D2MOpsEnums.h.inc -gen-enum-decls)
mlir_tablegen(D2MOpsEnums.cpp.inc -gen-enum-defs)
add_public_tablegen_target(MLIRD2MOpsEnumsIncGen)

set(LLVM_TARGET_DEFINITIONS D2MOpsAttrs.td)
mlir_tablegen(D2MOpsAttrs.h.inc -gen-attrdef-decls)
mlir_tablegen(D2MOpsAttrs.cpp.inc -gen-attrdef-defs)
add_public_tablegen_target(MLIRD2MOpsAttrsIncGen)

set(LLVM_TARGET_DEFINITIONS D2MOpsInterfaces.td)
mlir_tablegen(D2MOpsInterfaces.h.inc -gen-op-interface-decls)
mlir_tablegen(D2MOpsInterfaces.cpp.inc -gen-op-interface-defs)
add_public_tablegen_target(D2MOpsInterfacesIncGen)

set(LLVM_TARGET_DEFINITIONS D2MGenericRegionOps.td)
mlir_tablegen(D2MGenericRegionOps.h.inc -gen-op-decls)
mlir_tablegen(D2MGenericRegionOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(D2MGenericRegionOpsIncGen)

set(LLVM_TARGET_DEFINITIONS D2MGenericRegionOpsInterfaces.td)
mlir_tablegen(D2MGenericRegionOpsInterfaces.h.inc -gen-op-interface-decls)
mlir_tablegen(D2MGenericRegionOpsInterfaces.cpp.inc -gen-op-interface-defs)
add_public_tablegen_target(D2MGenericRegionOpsInterfacesIncGen)
