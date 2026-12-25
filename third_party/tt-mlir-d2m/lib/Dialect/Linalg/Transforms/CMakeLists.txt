tt_d2m_add_library(MLIRLinalgSynchronizableOpInterfaceImpl
        SynchronizableOpInterfaceImpl.cpp

        ADDITIONAL_HEADER_DIRS
        ${TT_D2M_SOURCE_DIR}/include/ttmlir

        LINK_LIBS PUBLIC
        MLIRLinalgDialect
        MLIRD2MDialect
        MLIRIR
        )
