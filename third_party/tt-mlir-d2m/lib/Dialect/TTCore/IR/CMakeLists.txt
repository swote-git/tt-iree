tt_d2m_add_library(MLIRTTCoreDialect
        TTCoreDialect.cpp
        TTCoreOps.cpp
        TTCoreOpsTypes.cpp
        Utils.cpp

        ADDITIONAL_HEADER_DIRS
        ${TT_D2M_SOURCE_DIR}/include/ttmlir

        DEPENDS
        MLIRTTCoreOpsIncGen

        LINK_LIBS PUBLIC
        MLIRMemRefDialect
        MLIRQuantDialect
        )
