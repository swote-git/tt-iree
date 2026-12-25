// RUN: ttmlir-opt --ttir-to-ttmetal-pipeline --mlir-print-ir-after=convert-d2m-to-ttkernel -o /dev/null %s 2>&1 | FileCheck %s

// The unary scalar SFPU ops (mul_unary_tile, div_unary_tile, ...) work in
// place. When DST allocation places the result of a tile+scalar op in another
// slice than its lhs -- here the lhs is the tile_bcast of an implicitly
// broadcast operand -- the lhs is copied into the result slice first and the
// op runs there. Without the copy the op would run on the lhs slice and the
// pack would read the unwritten result slice.

// CHECK: ttkernel.unary_bcast(%{{.*}}, %{{.*}}, %[[BCAST:c[0-9]+]], <col>)
// CHECK: ttkernel.copy_dest_values_init()
// CHECK: ttkernel.copy_dest_values(%[[BCAST]], %[[RESULT:c[0-9]+]], <bf16>)
// CHECK: ttkernel.mul_unary_tile(%[[RESULT]], %{{.*}})
func.func @bcast_times_scalar(%m: tensor<128x1xbf16>) -> tensor<128x768xbf16> {
  %c = "ttir.constant"() {value = dense<7.680000e+02> : tensor<128x768xbf16>} : () -> tensor<128x768xbf16>
  %0 = "ttir.multiply"(%m, %c) : (tensor<128x1xbf16>, tensor<128x768xbf16>) -> tensor<128x768xbf16>
  return %0 : tensor<128x768xbf16>
}
