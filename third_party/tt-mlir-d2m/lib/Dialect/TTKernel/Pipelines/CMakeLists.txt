tt_d2m_add_library(MLIRTTKernelPipelines
  TTKernelPipelines.cpp

  ADDITIONAL_HEADER_DIRS
  ${TT_D2M_SOURCE_DIR}/include/ttmlir

  LINK_LIBS PUBLIC
  MLIRTTKernelDialect
  MLIREmitCDialect
  MLIREmitCTransforms
  MLIRPass
  MLIRTransforms
)
