// RUN: ttmlir-opt --convert-linalg-to-d2m %s | FileCheck %s

// Sum/max reductions over the last one or two dims lower like TTIR
// reductions: the output map is made keep-dim, the input is masked with the
// identity, a 1.0 scaler tile is filled, and tile_reduce_{sum,max} reduces.
// A reduction of f(in) is split into an elementwise generic and a reduction.

// CHECK-DAG: #[[ID2:map[0-9]*]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[SCALER2:map[0-9]*]] = affine_map<(d0, d1) -> (0, 0)>
// CHECK-DAG: #[[KEEP2:map[0-9]*]] = affine_map<(d0, d1) -> (d0, 0)>
// CHECK-DAG: #[[ID3:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG: #[[SCALER3:map[0-9]*]] = affine_map<(d0, d1, d2) -> (0, 0)>
// CHECK-DAG: #[[KEEP3:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d0, d1, 0)>

// row sum: keep-dim output, zero OOB mask, scaler, tile_reduce_sum over R
// CHECK-LABEL: func.func @row_sum
// CHECK-NOT: linalg.fill
// CHECK: d2m.tile_fill(%{{.*}}) : bf16 -> <32x32, bf16>
// CHECK: d2m.mask {{.*}} logical_shape = [128, 768] fill_value = <zero>
// CHECK: d2m.generic {{.*}}indexing_maps = [#[[ID2]], #[[SCALER2]], #[[KEEP2]]], iterator_types = [#parallel, #reduction]
// CHECK: "d2m.tile_reduce_sum"{{.*}}reduce_dim = #d2m<reduce_dim R>
// CHECK: "ttir.reshape"{{.*}}(tensor<128x1xbf16>) -> tensor<128xbf16>
func.func @row_sum(%x: tensor<128x768xbf16>) -> tensor<128xbf16> {
  %zero = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<128xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%e : tensor<128xbf16>) -> tensor<128xbf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%x : tensor<128x768xbf16>) outs(%init : tensor<128xbf16>) {
  ^bb0(%in: bf16, %acc: bf16):
    %s = arith.addf %in, %acc : bf16
    linalg.yield %s : bf16
  } -> tensor<128xbf16>
  return %0 : tensor<128xbf16>
}
// sum of squares: the square becomes its own elementwise generic
// CHECK-LABEL: func.func @sum_of_squares
// CHECK: d2m.generic {{.*}}iterator_types = [#parallel, #parallel]
// CHECK: "d2m.tile_mul"(%[[IN:.*]], %[[IN]])
// CHECK: d2m.generic {{.*}}iterator_types = [#parallel, #reduction]
// CHECK: "d2m.tile_reduce_sum"
func.func @sum_of_squares(%x: tensor<128x768xbf16>) -> tensor<128xbf16> {
  %zero = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<128xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%e : tensor<128xbf16>) -> tensor<128xbf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%x : tensor<128x768xbf16>) outs(%init : tensor<128xbf16>) {
  ^bb0(%in: bf16, %acc: bf16):
    %sq = arith.mulf %in, %in : bf16
    %s = arith.addf %sq, %acc : bf16
    linalg.yield %s : bf16
  } -> tensor<128xbf16>
  return %0 : tensor<128xbf16>
}
// 3-D max with a -inf init: -inf OOB mask, tile_reduce_max
// CHECK-LABEL: func.func @max_3d
// CHECK: d2m.mask {{.*}} logical_shape = [12, 128, 128] fill_value = <neginf>
// CHECK: d2m.generic {{.*}}indexing_maps = [#[[ID3]], #[[SCALER3]], #[[KEEP3]]], iterator_types = [#parallel, #parallel, #reduction]
// CHECK: "d2m.tile_reduce_max"{{.*}}reduce_dim = #d2m<reduce_dim R>
func.func @max_3d(%x: tensor<12x128x128xf32>) -> tensor<12x128xf32> {
  %ninf = arith.constant 0xFF800000 : f32
  %e = tensor.empty() : tensor<12x128xf32>
  %init = linalg.fill ins(%ninf : f32) outs(%e : tensor<12x128xf32>) -> tensor<12x128xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x : tensor<12x128x128xf32>) outs(%init : tensor<12x128xf32>) {
  ^bb0(%in: f32, %acc: f32):
    %m = arith.maximumf %in, %acc : f32
    linalg.yield %m : f32
  } -> tensor<12x128xf32>
  return %0 : tensor<12x128xf32>
}
