tt_d2m_add_library(TTMLIRLinalgToD2M
  LinalgToD2M.cpp

  DEPENDS
  TTMLIRConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRMathDialect
  MLIRPass
  MLIRTensorDialect
  MLIRTransformUtils
  MLIRTransforms
  MLIRD2MDialect
  MLIRD2MUtils
  MLIRTTCoreDialect
  MLIRTTIRDialect
)
