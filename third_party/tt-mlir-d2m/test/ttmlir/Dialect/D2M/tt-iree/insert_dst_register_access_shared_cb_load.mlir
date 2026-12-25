// tt-iree: splitSharedCBLoads (lib/Dialect/D2M/Transforms/
// InsertDstRegisterAccess/Shared.cpp). %x feeds the in-place sigmoid chain and
// the multiply after it. With a single CB->DST copy of %x, negative_tile/
// exp_tile/add_unary_tile overwrote the slice the multiply then read, and the
// kernel computed (1 + exp(-x)) * sigmoid(x) * y = y.
// RUN: ttmlir-opt --ttir-to-ttmetal-pipeline --mlir-print-ir-after=convert-d2m-to-ttkernel -o /dev/null %s 2>&1 | FileCheck %s

#id = affine_map<(d0, d1) -> (d0, d1)>

// CHECK-LABEL: func.func private @compute_kernel
// CHECK: ttkernel.copy_tile(%[[X_CB:[0-9]+]], %{{[a-z0-9_]+}}, %[[X:c[0-9]+]])
// CHECK: ttkernel.negative_tile(%[[X]])
// CHECK: ttkernel.exp_tile(%[[X]])
// CHECK: ttkernel.div_binary_tile(
// The multiply by %x reads %x from its CB again.
// CHECK-NOT: ttkernel.mul_binary_tile(%{{[a-z0-9_]+}}, %[[X]],
// CHECK: ttkernel.binary_dest_reuse_tiles(%[[X_CB]], %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, <mul>
func.func @silu_gate(%a: tensor<64x64xbf16>, %b: tensor<64x64xbf16>) -> tensor<64x64xbf16> {
  %one = arith.constant 1.000000e+00 : bf16
  %e = tensor.empty() : tensor<64x64xbf16>
  %0 = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : tensor<64x64xbf16>, tensor<64x64xbf16>) outs(%e : tensor<64x64xbf16>) {
  ^bb0(%x: bf16, %y: bf16, %o: bf16):
    %n = arith.negf %x : bf16
    %ex = math.exp %n : bf16
    %d = arith.addf %ex, %one : bf16
    %s = arith.divf %one, %d : bf16
    %m = arith.mulf %s, %x : bf16
    %r = arith.mulf %m, %y : bf16
    linalg.yield %r : bf16
  } -> tensor<64x64xbf16>
  return %0 : tensor<64x64xbf16>
}
