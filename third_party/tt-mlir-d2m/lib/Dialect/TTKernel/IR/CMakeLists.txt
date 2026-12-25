tt_d2m_add_library(MLIRTTKernelDialect
        TTKernelDialect.cpp
        TTKernelOps.cpp
        TTKernelOpsTypes.cpp

        ADDITIONAL_HEADER_DIRS
        ${TT_D2M_SOURCE_DIR}/include/ttmlir

        DEPENDS
        MLIRTTKernelOpsIncGen
        MLIRTTCoreOpsIncGen

        LINK_LIBS PUBLIC
        MLIRTTMetalDialect
        MLIRTTCoreDialect
        )
