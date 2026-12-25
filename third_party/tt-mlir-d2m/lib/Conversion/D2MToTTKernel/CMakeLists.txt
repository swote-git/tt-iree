tt_d2m_add_library(TTMLIRD2MToTTKernel
  D2MToTTKernel.cpp
  D2MToTTKernelPass.cpp

  DEPENDS
  TTMLIRConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
  MLIRD2MAnalysis
  MLIRD2MUtils
)
