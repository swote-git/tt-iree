// RUN: ttmlir-opt --convert-linalg-to-d2m %s | FileCheck %s

// linalg.softmax is decomposed (max, exp(x - max), sum, divide); the
// keep-dim reshapes between the reductions and their consumers cancel.

// CHECK-LABEL: func.func @softmax
// CHECK-NOT: linalg.softmax
// CHECK: d2m.mask {{.*}} fill_value = <neginf>
// CHECK: "d2m.tile_reduce_max"
// CHECK: "d2m.tile_bcast"{{.*}}tile_bcast_type col
// CHECK: "d2m.tile_sub"
// CHECK: "d2m.tile_exp"
// CHECK: d2m.mask {{.*}} fill_value = <zero>
// CHECK: "d2m.tile_reduce_sum"
// CHECK: "d2m.tile_bcast"{{.*}}tile_bcast_type col
// CHECK: "d2m.tile_div"
// CHECK-NOT: ttir.reshape
func.func @softmax(%x: tensor<12x128x128xf32>) -> tensor<12x128x128xf32> {
  %e = tensor.empty() : tensor<12x128x128xf32>
  %0 = linalg.softmax dimension(2) ins(%x : tensor<12x128x128xf32>) outs(%e : tensor<12x128x128xf32>) -> tensor<12x128x128xf32>
  return %0 : tensor<12x128x128xf32>
}
