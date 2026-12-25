tt_d2m_add_library(MLIRTTUtils
        AffineMapUtils.cpp
        PopulateArgumentTypes.cpp

        ADDITIONAL_HEADER_DIRS
        ${TT_D2M_SOURCE_DIR}/include/ttmlir

        DEPENDS
        MLIRTTCoreOpsIncGen
        )
