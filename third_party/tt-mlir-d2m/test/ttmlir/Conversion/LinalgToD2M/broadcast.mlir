// RUN: ttmlir-opt --convert-linalg-to-d2m %s | FileCheck %s

// A rank-reducing input map is turned into a broadcast-identity map over a
// keep-dim operand (ttir.reshape inserts the unit dims). Holding a tile dim
// at 0 broadcasts inside the tile with tile_bcast; holding an outer dim needs
// no in-tile broadcast.

// CHECK-DAG: #[[ID3:map[0-9]*]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG: #[[ROW3:map[0-9]*]] = affine_map<(d0, d1, d2) -> (0, 0, d2)>
// CHECK-DAG: #[[OUTER3:map[0-9]*]] = affine_map<(d0, d1, d2) -> (0, d1, d2)>
// CHECK-DAG: #[[ID2:map[0-9]*]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[COL2:map[0-9]*]] = affine_map<(d0, d1) -> (d0, 0)>

// bias over the last dim: unit dims via ttir.reshape, row tile_bcast
// CHECK-LABEL: func.func @bias_row
// CHECK: "ttir.reshape"(%arg1) <{shape = [1 : i32, 1 : i32, 768 : i32]}>
// CHECK: d2m.generic {{.*}}indexing_maps = [#[[ID3]], #[[ROW3]], #[[ID3]]]
// CHECK: %[[B:.*]] = "d2m.tile_bcast"(%{{.*}}) <{bcast_type = #d2m<tile_bcast_type row>}>
// CHECK: "d2m.tile_add"(%{{.*}}, %[[B]])
func.func @bias_row(%x: tensor<1x128x768xbf16>, %b: tensor<768xbf16>) -> tensor<1x128x768xbf16> {
  %e = tensor.empty() : tensor<1x128x768xbf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%x, %b : tensor<1x128x768xbf16>, tensor<768xbf16>) outs(%e : tensor<1x128x768xbf16>) {
  ^bb0(%in: bf16, %bias: bf16, %out: bf16):
    %s = arith.addf %in, %bias : bf16
    linalg.yield %s : bf16
  } -> tensor<1x128x768xbf16>
  return %0 : tensor<1x128x768xbf16>
}
// per-row value: col tile_bcast
// CHECK-LABEL: func.func @per_row
// CHECK: "ttir.reshape"(%arg1) <{shape = [128 : i32, 1 : i32]}>
// CHECK: d2m.generic {{.*}}indexing_maps = [#[[ID2]], #[[COL2]], #[[ID2]]]
// CHECK: %[[B:.*]] = "d2m.tile_bcast"(%{{.*}}) <{bcast_type = #d2m<tile_bcast_type col>}>
// CHECK: "d2m.tile_sub"(%{{.*}}, %[[B]])
func.func @per_row(%x: tensor<128x768xbf16>, %m: tensor<128xbf16>) -> tensor<128x768xbf16> {
  %e = tensor.empty() : tensor<128x768xbf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%x, %m : tensor<128x768xbf16>, tensor<128xbf16>) outs(%e : tensor<128x768xbf16>) {
  ^bb0(%in: bf16, %mean: bf16, %out: bf16):
    %s = arith.subf %in, %mean : bf16
    linalg.yield %s : bf16
  } -> tensor<128x768xbf16>
  return %0 : tensor<128x768xbf16>
}
// broadcast over an outer dim only: no in-tile broadcast
// CHECK-LABEL: func.func @outer
// CHECK: "ttir.reshape"(%arg1) <{shape = [1 : i32, 36 : i32, 64 : i32]}>
// CHECK: d2m.generic {{.*}}indexing_maps = [#[[ID3]], #[[OUTER3]], #[[ID3]]]
// CHECK-NOT: d2m.tile_bcast
// CHECK: "d2m.tile_add"
// CHECK: return
func.func @outer(%x: tensor<128x36x64xbf16>, %b: tensor<36x64xbf16>) -> tensor<128x36x64xbf16> {
  %e = tensor.empty() : tensor<128x36x64xbf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%x, %b : tensor<128x36x64xbf16>, tensor<36x64xbf16>) outs(%e : tensor<128x36x64xbf16>) {
  ^bb0(%in: bf16, %bias: bf16, %out: bf16):
    %s = arith.addf %in, %bias : bf16
    linalg.yield %s : bf16
  } -> tensor<128x36x64xbf16>
  return %0 : tensor<128x36x64xbf16>
}
