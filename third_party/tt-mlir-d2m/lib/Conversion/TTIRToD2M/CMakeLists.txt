tt_d2m_add_library(TTMLIRTTIRToD2M
  TTIRToD2M.cpp

  DEPENDS
  TTMLIRConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRTTCoreDialect
  MLIRTTIRDialect
  MLIRD2MAnalysis
  MLIRD2MDialect
  MLIRIR
  MLIRPass
  MLIRLinalgDialect
  MLIRTransformUtils
  MLIRTransforms
)
