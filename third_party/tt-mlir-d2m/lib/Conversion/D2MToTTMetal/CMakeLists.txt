tt_d2m_add_library(TTMLIRD2MToTTMetal
  D2MToTTMetal.cpp
  D2MToTTMetalPass.cpp

  ADDITIONAL_HEADER_DIRS
  ${TT_D2M_SOURCE_DIR}/include/ttmlir/Conversion/D2MToTTMetal

  DEPENDS
  TTMLIRConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
)
