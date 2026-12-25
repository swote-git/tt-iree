tt_d2m_add_library(MLIRTTKernelTransforms
        ControlDstSection.cpp
        DedupInits.cpp
        HoistInits.cpp
        InsertDeviceZoneScopes.cpp

        DEPENDS
        MLIRTTKernelOpsIncGen
        MLIRTTKernelPassesIncGen
        MLIRTTCoreOpsIncGen
        )
