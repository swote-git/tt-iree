// RUN: ttmlir-opt --ttcore-register-device --convert-d2m-to-ttkernel --convert-d2m-to-ttmetal -o %t.mlir %s
// RUN: FileCheck %s --input-file=%t.mlir

// fp32_dest_acc_en follows the DST width of the compute kernel, not only the
// generic's operand types. Both generics have bf16 operands. The first one
// keeps an f32 value in DST (e.g. the accumulator of a fused matmul epilogue,
// held in a CB the generic allocates itself), so it needs a 32-bit DST.

#l1_ = #ttcore.memory_space<l1>
#dst_ = #ttcore.memory_space<dst>

module {
  // CHECK-LABEL: func.func @f32_dst
  // CHECK: "ttmetal.enqueue_program"
  // CHECK-SAME: #ttmetal.compute_config<@compute_f32_dst, {{.*}}, hifi4, true, false, false, [default]>
  func.func @f32_dst(%arg0: memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>) -> memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_> {
    %alloc = memref.alloc() {alignment = 64 : i64, address = 0x1000} : memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>
    d2m.generic {block_factors = [], grid = #ttcore.grid<1x1>, indexing_maps = [], iterator_types = [], threads = [#d2m.thread<compute, @compute_f32_dst>]}
        ins(%arg0 : memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>)
        outs(%alloc : memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>)
    return %alloc : memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>
  }

  // CHECK-LABEL: func.func @bf16_dst
  // CHECK: "ttmetal.enqueue_program"
  // CHECK-SAME: #ttmetal.compute_config<@compute_bf16_dst, {{.*}}, hifi4, false, false, false, [default]>
  func.func @bf16_dst(%arg0: memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>) -> memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_> {
    %alloc = memref.alloc() {alignment = 64 : i64, address = 0x2000} : memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>
    d2m.generic {block_factors = [], grid = #ttcore.grid<1x1>, indexing_maps = [], iterator_types = [], threads = [#d2m.thread<compute, @compute_bf16_dst>]}
        ins(%arg0 : memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>)
        outs(%alloc : memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>)
    return %alloc : memref<1x1x1x1x!ttcore.tile<32x32, bf16>, #ttcore.shard<2048x2048, 1>, #l1_>
  }

  // CHECK: func.func private @compute_f32_dst() attributes {ttkernel.arg_spec = #ttkernel.arg_spec<{{[^>]*}}>, ttkernel.fp32_dest_acc, ttkernel.thread = #ttkernel.thread<compute>}
  func.func private @compute_f32_dst() attributes {d2m.thread = #d2m.thread<compute>} {
    %dst = d2m.acquire_dst() : memref<4x!ttcore.tile<32x32, f32>, #dst_>
    return
  }

  // CHECK: func.func private @compute_bf16_dst() attributes {ttkernel.arg_spec = #ttkernel.arg_spec<{{[^>]*}}>, ttkernel.thread = #ttkernel.thread<compute>}
  func.func private @compute_bf16_dst() attributes {d2m.thread = #d2m.thread<compute>} {
    %dst = d2m.acquire_dst() : memref<8x!ttcore.tile<32x32, bf16>, #dst_>
    return
  }
}
