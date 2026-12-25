tt_d2m_add_library(MLIRTTIREraseInverseOps
        EraseInverseOps.cpp
        ConstevalForwardAnalysis.cpp
        BroadcastCommutePatterns.cpp
        ElementwiseCommutePatterns.cpp
        ConcatCommutePatterns.cpp
        RMSNormCommutePatterns.cpp
        SliceCommutePatterns.cpp
        ReduceCommutePatterns.cpp
        SoftmaxCommutePatterns.cpp

        ADDITIONAL_HEADER_DIRS
        ${TT_D2M_SOURCE_DIR}/include/ttmlir

        DEPENDS
        MLIRTTIROpsIncGen
        MLIRTTIRPassesIncGen
        MLIRTTCoreOpsIncGen
)
