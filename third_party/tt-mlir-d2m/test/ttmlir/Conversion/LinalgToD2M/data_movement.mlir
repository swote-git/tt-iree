// RUN: ttmlir-opt --convert-linalg-to-d2m %s | FileCheck %s

// Data movement that the normalization factors out of generics is emitted as
// TTIR tensor manipulation ops for TTIRToD2M to lower: a permuted output map
// becomes a loop-order generic plus ttir.permute, an out-of-order input map a
// ttir.permute of the operand, and a rank-1 elementwise generic is computed
// on a 2-D ttir.reshape view.

// permuted output map: computed in loop order, then ttir.permute
// CHECK-LABEL: func.func @permuted_output
// CHECK: d2m.generic
// CHECK: "d2m.tile_typecast"{{.*}} -> !ttcore.tile<32x32, bf16>
// CHECK: d2m.to_layout {{.*}} into tensor<12x128x64xbf16>
// CHECK: "ttir.permute"({{.*}}) <{permutation = array<i64: 1, 0, 2>}> : (tensor<12x128x64xbf16>) -> tensor<128x12x64xbf16>
func.func @permuted_output(%x: tensor<12x128x64xf32>) -> tensor<128x12x64xbf16> {
  %e = tensor.empty() : tensor<128x12x64xbf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d0, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%x : tensor<12x128x64xf32>) outs(%e : tensor<128x12x64xbf16>) {
  ^bb0(%in: f32, %out: bf16):
    %t = arith.truncf %in : f32 to bf16
    linalg.yield %t : bf16
  } -> tensor<128x12x64xbf16>
  return %0 : tensor<128x12x64xbf16>
}
// transposed input map: the operand is permuted into loop order
// CHECK-LABEL: func.func @transposed_input
// CHECK: "ttir.permute"(%arg0) <{permutation = array<i64: 1, 0>}> : (tensor<64x128xbf16>) -> tensor<128x64xbf16>
// CHECK: d2m.generic
// CHECK: "d2m.tile_add"
func.func @transposed_input(%x: tensor<64x128xbf16>, %y: tensor<128x64xbf16>) -> tensor<128x64xbf16> {
  %e = tensor.empty() : tensor<128x64xbf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%x, %y : tensor<64x128xbf16>, tensor<128x64xbf16>) outs(%e : tensor<128x64xbf16>) {
  ^bb0(%a: bf16, %b: bf16, %out: bf16):
    %s = arith.addf %a, %b : bf16
    linalg.yield %s : bf16
  } -> tensor<128x64xbf16>
  return %0 : tensor<128x64xbf16>
}
// rank-1 elementwise: computed on a 2-D view
// CHECK-LABEL: func.func @flat
// CHECK: "ttir.reshape"(%arg0) <{shape = [64 : i32, 1024 : i32]}>
// CHECK: d2m.generic {{.*}}iterator_types = [#parallel, #parallel]
// CHECK: "ttir.reshape"({{.*}}) <{shape = [65536 : i32]}>
func.func @flat(%x: tensor<65536xf32>) -> tensor<65536xbf16> {
  %e = tensor.empty() : tensor<65536xbf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<65536xf32>) outs(%e : tensor<65536xbf16>) {
  ^bb0(%in: f32, %out: bf16):
    %t = arith.truncf %in : f32 to bf16
    linalg.yield %t : bf16
  } -> tensor<65536xbf16>
  return %0 : tensor<65536xbf16>
}
