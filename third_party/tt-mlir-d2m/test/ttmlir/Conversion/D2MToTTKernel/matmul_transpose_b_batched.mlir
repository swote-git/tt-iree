// RUN: ttmlir-opt --ttir-to-ttmetal-pipeline="use-tile-matmul=false" --mlir-print-ir-after=convert-d2m-to-ttkernel -o /dev/null %s 2>&1 | FileCheck %s

// A batched matmul is not replaced by tile_matmul_block, so it stays a raw
// tile_matmul. D2MInsertTileMatmulBlock infers transpose_b from the last
// (K) index of its A and B loads -- index 1 is M/N once there is a batch dim
// -- and the TTKernel lowering passes it as the transpose argument of
// matmul_init.

!lhs = tensor<2x64x96xf32>
!rhs = tensor<2x32x96xf32>
!matmul_result = tensor<2x64x32xf32>

module {
  func.func @batched_matmul_transpose_b(%lhs: !lhs, %rhs: !rhs) -> (!matmul_result) {
    // CHECK: ttkernel.mm_init({{.*}}, %c1_i32{{(_[0-9]+)?}})
    // CHECK: ttkernel.mm_init_short({{.*}}, %c1_i32{{(_[0-9]+)?}})
    // CHECK: ttkernel.matmul_tiles
    %r = "ttir.matmul"(%lhs, %rhs) <{transpose_b = true}> : (!lhs, !rhs) -> (!matmul_result)
    return %r : !matmul_result
  }
}
