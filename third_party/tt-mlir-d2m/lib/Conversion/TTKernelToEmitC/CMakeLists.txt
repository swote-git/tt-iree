tt_d2m_add_library(TTMLIRTTKernelToEmitC
  RemoveDeadEmitCExpressions.cpp
  TTKernelToEmitC.cpp

  ADDITIONAL_HEADER_DIRS
  ${TT_D2M_SOURCE_DIR}/include/ttmlir/Conversion/TTKernelToEmitC

  DEPENDS
  TTMLIRConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
  MLIRArithToEmitC
  MLIRMemRefToEmitC
  MLIRSCFToEmitC
  MLIREmitCDialect
  MLIRTargetCpp
  MLIRTransformUtils
)
