// RUN: ttmlir-opt --convert-linalg-to-d2m %s | FileCheck %s

// Elementwise body conversion: constant expressions fold at compile time and
// constants are passed as the scalar rhs of add/sub/mul/div; the erf form of
// GELU becomes tile_gelu; a body mixing f32 with bf16 is computed in f32.

#id = affine_map<(d0, d1) -> (d0, d1)>
// constants: folded at compile time (sqrt(2), truncf) and passed as scalar
// rhs; c - x becomes -(x - c)
// CHECK-LABEL: func.func @scalars
// CHECK-NOT: d2m.tile_fill
// CHECK-NOT: d2m.tile_sqrt
// CHECK: %[[SQRT2:.*]] = arith.constant 1.414060e+00 : bf16
// CHECK: %[[D:.*]] = "d2m.tile_div"(%{{.*}}, %[[SQRT2]]) : (!ttcore.tile<32x32, bf16>, bf16)
// CHECK: %[[EPS:.*]] = arith.constant 1.001360e-05 : bf16
// CHECK: %[[A:.*]] = "d2m.tile_add"(%[[D]], %[[EPS]])
// CHECK: %[[TWO:.*]] = arith.constant 2.000000e+00 : bf16
// CHECK: %[[S:.*]] = "d2m.tile_sub"(%[[A]], %[[TWO]])
// CHECK: "d2m.tile_negative"(%[[S]])
func.func @scalars(%x: tensor<64x64xbf16>) -> tensor<64x64xbf16> {
  %two = arith.constant 2.000000e+00 : bf16
  %eps = arith.constant 9.99999974E-6 : f32
  %e = tensor.empty() : tensor<64x64xbf16>
  %0 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<64x64xbf16>) outs(%e : tensor<64x64xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %r = math.sqrt %two : bf16
    %d = arith.divf %in, %r : bf16
    %c = arith.truncf %eps : f32 to bf16
    %a = arith.addf %d, %c : bf16
    %s = arith.subf %two, %a : bf16
    linalg.yield %s : bf16
  } -> tensor<64x64xbf16>
  return %0 : tensor<64x64xbf16>
}
// the erf form of GELU becomes one tile_gelu
// CHECK-LABEL: func.func @gelu
// CHECK-NOT: d2m.tile_erf
// CHECK: "d2m.tile_gelu"(%{{.*}}) : (!ttcore.tile<32x32, bf16>) -> !ttcore.tile<32x32, bf16>
// CHECK-NOT: d2m.tile_mul
func.func @gelu(%x: tensor<64x64xbf16>) -> tensor<64x64xbf16> {
  %two = arith.constant 2.000000e+00 : bf16
  %one = arith.constant 1.000000e+00 : bf16
  %half = arith.constant 5.000000e-01 : bf16
  %e = tensor.empty() : tensor<64x64xbf16>
  %0 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%x : tensor<64x64xbf16>) outs(%e : tensor<64x64xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %r = math.sqrt %two : bf16
    %d = arith.divf %in, %r : bf16
    %f = math.erf %d : bf16
    %g = arith.addf %f, %one : bf16
    %h = arith.mulf %g, %half : bf16
    %y = arith.mulf %in, %h : bf16
    linalg.yield %y : bf16
  } -> tensor<64x64xbf16>
  return %0 : tensor<64x64xbf16>
}
// an f32 matmul result mixed with bf16 operands: computed in f32, rounded to
// bf16 once at the end
// CHECK-LABEL: func.func @mixed
// CHECK: %[[R:.*]] = "d2m.tile_typecast"(%{{.*}}) : (!ttcore.tile<32x32, bf16>) -> !ttcore.tile<32x32, f32>
// CHECK: %[[S:.*]] = "d2m.tile_add"(%[[R]], %{{.*}}) : (!ttcore.tile<32x32, f32>, !ttcore.tile<32x32, f32>) -> !ttcore.tile<32x32, f32>
// CHECK: "d2m.tile_typecast"(%[[S]]) : (!ttcore.tile<32x32, f32>) -> !ttcore.tile<32x32, bf16>
func.func @mixed(%mm: tensor<64x64xf32>, %r: tensor<64x64xbf16>) -> tensor<64x64xbf16> {
  %e = tensor.empty() : tensor<64x64xbf16>
  %0 = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]} ins(%mm, %r : tensor<64x64xf32>, tensor<64x64xbf16>) outs(%e : tensor<64x64xbf16>) {
  ^bb0(%a: f32, %b: bf16, %out: bf16):
    %t = arith.truncf %a : f32 to bf16
    %s = arith.addf %b, %t : bf16
    linalg.yield %s : bf16
  } -> tensor<64x64xbf16>
  return %0 : tensor<64x64xbf16>
}
