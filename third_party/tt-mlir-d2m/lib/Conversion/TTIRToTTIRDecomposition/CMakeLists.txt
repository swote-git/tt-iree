tt_d2m_add_library(TTMLIRTTIRToTTIRDecomposition
  TTIRToTTIRDecomposition.cpp
  TTIRToTTIRDecompositionPass.cpp

  ADDITIONAL_HEADER_DIRS
  ${TT_D2M_SOURCE_DIR}/include/ttmlir/Conversion/TTIRToTTIR

  DEPENDS
  TTMLIRConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
)
