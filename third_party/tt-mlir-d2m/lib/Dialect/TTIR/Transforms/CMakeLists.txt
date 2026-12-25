add_subdirectory(EraseInverseOps)
tt_d2m_add_library(MLIRTTIRTransforms
        Broadcast.cpp
        ConsolidateStaticCacheUpdates.cpp
        CPUBooleanNarrowing.cpp
        DecomposeComplexPermute.cpp
        DecomposeComplexReshape.cpp
        DecomposeComposites.cpp
        GlobalDataFormatConversion.cpp
        ExplicateTMs.cpp
        FlattenSlidingWindow.cpp
        FoldConstantReshapeBroadcast.cpp
        ElementTypeNormalization.cpp
        PredicateTypeAlignment.cpp
        InferKVCacheArgumentTypes.cpp
        PropagateWeightDtype.cpp
        MoveReshapeToConstant.cpp
        Quantization.cpp
        QuantDequantConversion.cpp
        ReductionForceKeepDim.cpp
        Transforms.cpp
        TTIRFusing.cpp
        WhileTripCount.cpp
        Fusing/RoPEFusingPattern.cpp
        Fusing/SDPAFusingPattern.cpp
        Fusing/TopKFusingPattern.cpp
        MultiDeviceTensorAnnotation.cpp

        ADDITIONAL_HEADER_DIRS
        ${TT_D2M_SOURCE_DIR}/include/ttmlir

        DEPENDS
        MLIRTTIROpsIncGen
        MLIRTTIRPassesIncGen
        MLIRTTCoreOpsIncGen

        LINK_LIBS PUBLIC
        MLIRTTIREraseInverseOps
        )
