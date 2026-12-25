tt_d2m_add_library(MLIRD2MPipelines
  D2MPipelines.cpp
  EmitCFormExpressions.cpp

  ADDITIONAL_HEADER_DIRS
  ${TT_D2M_SOURCE_DIR}/include/ttmlir

  LINK_LIBS PUBLIC
  MLIRTTIRDialect
  MLIRTTMetalDialect
  MLIRTTIRTransforms
  MLIRTTCoreDialect
  MLIRTTTransforms
  MLIRPass
  MLIRTransforms
  MLIREmitCDialect
  MLIREmitCTransforms
)
