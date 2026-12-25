tt_d2m_add_library(TTMLIRMathToD2MTileOps
  MathToD2MTileOps.cpp

  DEPENDS
  TTMLIRConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
  MLIRLinalgDialect
  MLIRMathDialect
)
