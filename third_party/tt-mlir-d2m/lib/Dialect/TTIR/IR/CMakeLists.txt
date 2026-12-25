tt_d2m_add_library(MLIRTTIRDialect
        TTIRDialect.cpp
        TTIROps.cpp
        TTIROpsTypes.cpp
        TTIRTraits.cpp
        TTIRTMFusionPatterns.cpp

        ADDITIONAL_HEADER_DIRS
        ${TT_D2M_SOURCE_DIR}/include/ttmlir

        DEPENDS
        MLIRTTIROpsIncGen
        TTIROpsInterfacesIncGen
        MLIRTTIRPassesIncGen
        MLIRTTCoreOpsIncGen

        LINK_LIBS PUBLIC
        MLIRTTCoreDialect
        MLIRBufferizationTransforms
        MLIRLinalgDialect
        TTMLIRTTIRUtils
        )
