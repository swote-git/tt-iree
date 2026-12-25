tt_d2m_add_library(MLIRD2MDialect
        D2MDialect.cpp
        D2MOps.cpp
        D2MOpsTypes.cpp
        D2MGenericRegionOps.cpp
        D2MGenericRegionOpsInterfaces.cpp
        D2MOpsInterfaces.cpp
        D2MTraits.cpp

        ADDITIONAL_HEADER_DIRS
        ${TT_D2M_SOURCE_DIR}/include/ttmlir

        DEPENDS
        MLIRD2MOpsIncGen
        MLIRD2MOpsTypesIncGen
        MLIRD2MOpsEnumsIncGen
        MLIRD2MOpsAttrsIncGen
        D2MGenericRegionOpsIncGen
        D2MOpsInterfacesIncGen
        D2MGenericRegionOpsInterfacesIncGen

        LINK_LIBS PUBLIC
        MLIRAffineDialect
        MLIRTTCoreDialect
        MLIRIR
        MLIRD2MUtils
        )
