tt_d2m_add_library(TTKernelTargetCpp
    TTKernelToCpp.cpp
    TTKernelToCppRegistration.cpp

    ADDITIONAL_HEADER_DIRS
    ${TT_D2M_SOURCE_DIR}/include/Target/TTKernel

    DEPENDS
    TTKernelGeneratedLLKHeaders

    LINK_LIBS PUBLIC
    MLIRTTKernelDialect
    MLIRTTIRDialect
)
