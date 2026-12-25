// RUN: ttmlir-opt --convert-linalg-to-d2m %s | FileCheck %s

// Contractions (linalg.matmul, linalg.batch_matmul, or a generic computing
// out + a * b) lower to a d2m.generic over tile_matmul with D2M's matmul maps:
// loops (batch..., m, n, k), A = (.., m, k), B = (.., k, n) or (.., n, k),
// C = (.., m, n). The zero-filled init is absorbed.

// CHECK-DAG: #[[A2:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d0, d2)>
// CHECK-DAG: #[[B2:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d2, d1)>
// CHECK-DAG: #[[C2:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-DAG: #[[A3:map[0-9]*]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
// CHECK-DAG: #[[BT3:map[0-9]*]] = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
// CHECK-DAG: #[[C3:map[0-9]*]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>

// matmul with a zero-filled f32 init over bf16 operands
// CHECK-LABEL: func.func @matmul
// CHECK-NOT: linalg.fill
// CHECK: d2m.generic {{.*}}indexing_maps = [#[[A2]], #[[B2]], #[[C2]]], iterator_types = [#parallel, #parallel, #reduction]
// CHECK: d2m.remote_load {{.*}} mcast[
// CHECK: "d2m.tile_matmul"(%{{.*}}, %{{.*}}, %{{.*}}) : (!ttcore.tile<32x32, bf16>, !ttcore.tile<32x32, bf16>, !ttcore.tile<32x32, f32>) -> !ttcore.tile<32x32, f32>
// CHECK: d2m.to_layout {{.*}} into tensor<128x64xf32>
func.func @matmul(%a: tensor<128x256xbf16>, %b: tensor<256x64xbf16>) -> tensor<128x64xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %e = tensor.empty() : tensor<128x64xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e : tensor<128x64xf32>) -> tensor<128x64xf32>
  %0 = linalg.matmul ins(%a, %b : tensor<128x256xbf16>, tensor<256x64xbf16>) outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}
// batch_matmul with B transposed through its indexing map
// CHECK-LABEL: func.func @batch_matmul_transpose_b
// CHECK: d2m.generic {{.*}}indexing_maps = [#[[A3]], #[[BT3]], #[[C3]]], iterator_types = [#parallel, #parallel, #parallel, #reduction]
// CHECK: "d2m.tile_matmul"
func.func @batch_matmul_transpose_b(%a: tensor<12x128x64xbf16>, %b: tensor<12x128x64xbf16>) -> tensor<12x128x128xbf16> {
  %zero = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<12x128x128xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%e : tensor<12x128x128xbf16>) -> tensor<12x128x128xbf16>
  %0 = linalg.batch_matmul indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>] ins(%a, %b : tensor<12x128x64xbf16>, tensor<12x128x64xbf16>) outs(%init : tensor<12x128x128xbf16>) -> tensor<12x128x128xbf16>
  return %0 : tensor<12x128x128xbf16>
}
// a generic contraction with loops (m, k, n) is interchanged to (m, n, k)
// CHECK-LABEL: func.func @interchanged
// CHECK: d2m.generic {{.*}}indexing_maps = [#[[A2]], #[[B2]], #[[C2]]], iterator_types = [#parallel, #parallel, #reduction]
// CHECK: "d2m.tile_matmul"
func.func @interchanged(%a: tensor<64x96xbf16>, %b: tensor<96x32xbf16>) -> tensor<64x32xbf16> {
  %zero = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<64x32xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%e : tensor<64x32xbf16>) -> tensor<64x32xbf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(m, k, n) -> (m, k)>, affine_map<(m, k, n) -> (k, n)>, affine_map<(m, k, n) -> (m, n)>], iterator_types = ["parallel", "reduction", "parallel"]} ins(%a, %b : tensor<64x96xbf16>, tensor<96x32xbf16>) outs(%init : tensor<64x32xbf16>) {
  ^bb0(%x: bf16, %y: bf16, %acc: bf16):
    %p = arith.mulf %x, %y : bf16
    %s = arith.addf %acc, %p : bf16
    linalg.yield %s : bf16
  } -> tensor<64x32xbf16>
  return %0 : tensor<64x32xbf16>
}
