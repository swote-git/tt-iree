tt_d2m_add_library(MLIRD2MUtils
  CBUtils.cpp
  DMAUtils.cpp
  DstRegisterAnalysis.cpp
  GridSelectionUtils.cpp
  SpatialOpNormalizeUtil.cpp
  TopKUtils.cpp
  Utils.cpp
  AffineMapAnalysis.cpp
  VirtualGrid.cpp
  SynchronizableOpInterfaceUtils.cpp

  ADDITIONAL_HEADER_DIRS
  ${TT_D2M_SOURCE_DIR}/include/ttmlir

  LINK_LIBS PUBLIC
  MLIRTTCoreDialect
  MLIRIR
  MLIRAffineDialect
  MLIRAffineUtils
  MLIRLinalgDialect
)
