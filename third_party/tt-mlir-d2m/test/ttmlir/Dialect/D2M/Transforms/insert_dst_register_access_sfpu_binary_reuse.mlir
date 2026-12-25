// RUN: ttmlir-opt --ttir-to-ttmetal-pipeline --mlir-print-ir-after=convert-d2m-to-ttkernel -o /dev/null %s 2>&1 | FileCheck %s

// An SFPU binary op may write its result over one of its inputs. When one
// operand is copied in from a CB for this op and the other is an
// intermediate, the result reuses the copied operand's DST slice instead of
// taking a new one, so the per-tile DST footprint of a body like this f32
// matmul epilogue (truncf, bias add, residual add) stays at two slices.

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d1)>

// CHECK-LABEL: func.func private @compute_kernel
// CHECK: ttkernel.unary_bcast(%{{.*}}, %{{.*}}, %[[BIAS:c[0-9]+]], <row>)
// CHECK: ttkernel.copy_tile(%{{.*}}, %{{.*}}, %[[X:c[0-9]+]])
// CHECK: ttkernel.copy_tile(%{{.*}}, %{{.*}}, %[[RES:c[0-9]+]])
// CHECK: ttkernel.add_binary_tile(%[[X]], %[[BIAS]], %[[X]])
// CHECK: ttkernel.add_binary_tile(%[[RES]], %[[X]], %[[RES]])
func.func @f32_epilogue(%x: tensor<128x768xf32>, %r: tensor<128x768xbf16>, %b: tensor<768xbf16>) -> tensor<128x768xbf16> {
  %e = tensor.empty() : tensor<128x768xbf16>
  %0 = linalg.generic {indexing_maps = [#id, #id, #row, #id], iterator_types = ["parallel", "parallel"]}
      ins(%r, %x, %b : tensor<128x768xbf16>, tensor<128x768xf32>, tensor<768xbf16>) outs(%e : tensor<128x768xbf16>) {
  ^bb0(%res: bf16, %mm: f32, %bias: bf16, %o: bf16):
    %t = arith.truncf %mm : f32 to bf16
    %s = arith.addf %t, %bias : bf16
    %y = arith.addf %res, %s : bf16
    linalg.yield %y : bf16
  } -> tensor<128x768xbf16>
  return %0 : tensor<128x768xbf16>
}
