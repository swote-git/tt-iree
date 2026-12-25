add_subdirectory(Allocation)

tt_d2m_add_library(MLIRD2MAnalysis
  BlockFactorAnalysis.cpp
  GenericOpBufferAnalysis.cpp
  CBProducerConsumer.cpp
  GenericInterchangeAnalysis.cpp
  GridAnalysis.cpp
  TopKShardingStrategy.cpp

  ADDITIONAL_HEADER_DIRS
  ${TT_D2M_SOURCE_DIR}/include/ttmlir

  DEPENDS
    MLIRD2MOpsIncGen
    MLIRTTCoreOpsIncGen

  LINK_LIBS PUBLIC
    MLIRAnalysis
    MLIRD2MAllocation
    MLIRD2MUtils
    MLIRTTCoreDialect
    MLIRTTIRDialect
)
