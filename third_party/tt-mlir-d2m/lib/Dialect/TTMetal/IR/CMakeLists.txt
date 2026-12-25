tt_d2m_add_library(MLIRTTMetalDialect
        TTMetalDialect.cpp
        TTMetalOps.cpp
        TTMetalOpsTypes.cpp

        ADDITIONAL_HEADER_DIRS
        ${TT_D2M_SOURCE_DIR}/include/ttmlir

        DEPENDS
        MLIRTTMetalOpsIncGen
        MLIRTTCoreOpsIncGen
        MLIRSupport
        )
