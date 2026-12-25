tt_d2m_add_library(MLIRTTTransforms
        MarkFunctionsAsForward.cpp
        OptimizationBarrierFold.cpp
        TTCoreModuleWrap.cpp
        TTCoreOneShotBufferize.cpp
        TTCoreRegisterDevice.cpp

        ADDITIONAL_HEADER_DIRS
        ${TT_D2M_SOURCE_DIR}/include/ttmlir

        LINK_LIBS PUBLIC
        MLIRBufferizationTransforms
        )
