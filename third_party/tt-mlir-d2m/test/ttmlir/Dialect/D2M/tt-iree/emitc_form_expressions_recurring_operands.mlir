// tt-iree: tt-iree-form-expressions (see lib/Dialect/D2M/Pipelines/
// EmitCFormExpressions.cpp). Upstream -form-expressions of IREE v3.11's LLVM
// crashes on this input: %x repeats before %z, a new operand.
// RUN: ttmlir-opt --tt-iree-form-expressions %s | FileCheck %s

// CHECK-LABEL: func.func @recurring_then_new
func.func @recurring_then_new() -> i64 {
  %c0 = "emitc.constant"() <{value = 0 : index}> : () -> !emitc.size_t
  %c1 = "emitc.constant"() <{value = 1 : index}> : () -> !emitc.size_t
  %c3 = "emitc.constant"() <{value = 3 : index}> : () -> !emitc.size_t
  %y = emitc.call_opaque "f"(%c0) : (!emitc.size_t) -> !emitc.size_t
  %x = emitc.call_opaque "g"(%c1) : (!emitc.size_t) -> !emitc.size_t
  %z = emitc.call_opaque "f"(%c3) : (!emitc.size_t) -> !emitc.size_t
  // The expression of "h" takes each operand once: %x, %y, %z.
  // CHECK: emitc.expression %[[X:.*]], %[[Y:.*]], %[[Z:.*]] : (!emitc.size_t, !emitc.size_t, !emitc.size_t) -> i64
  // CHECK-NEXT: call_opaque "h"(%[[X]], %[[Y]], %[[X]], %[[Z]])
  %r = emitc.call_opaque "h"(%x, %y, %x, %z) : (!emitc.size_t, !emitc.size_t, !emitc.size_t, !emitc.size_t) -> i64
  return %r : i64
}
