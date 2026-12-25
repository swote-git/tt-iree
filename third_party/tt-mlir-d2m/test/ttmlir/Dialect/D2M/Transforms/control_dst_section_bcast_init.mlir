// RUN: ttmlir-opt --ttkernel-control-dst-section %s | FileCheck %s

// unary_bcast_init resets the math and pack DST pointers to the first DST half.
// When a DST write precedes it in a section, the pass runs a copy of the
// section's first unary_bcast_init right after tile_regs_acquire.

!cbf32 = !ttkernel.cb<4, !ttcore.tile<32x32, f32>>
!cbbf16 = !ttkernel.cb<4, !ttcore.tile<32x32, bf16>>

// CHECK-LABEL: func.func @copy_before_bcast
func.func @copy_before_bcast() attributes {ttkernel.thread = #ttkernel.thread<compute>} {
  // CHECK: %[[BIAS:.*]] = ttkernel.get_compile_time_arg_val(1)
  %in = ttkernel.get_compile_time_arg_val(0) : () -> !cbf32
  %bias = ttkernel.get_compile_time_arg_val(1) : () -> !cbbf16
  %out = ttkernel.get_compile_time_arg_val(2) : () -> !cbbf16
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK: ttkernel.tile_regs_acquire
  // CHECK-NEXT: ttkernel.unary_bcast_init(%[[BIAS]], %[[BIAS]], <row>)
  // CHECK-NEXT: ttkernel.copy_tile
  // CHECK-NEXT: ttkernel.unary_bcast_init(%[[BIAS]], %[[BIAS]], <row>)
  // CHECK-NEXT: ttkernel.unary_bcast
  // CHECK-NEXT: ttkernel.tile_regs_commit
  ttkernel.tile_regs_acquire() : () -> ()
  ttkernel.copy_tile(%in, %c0, %c1) : (!cbf32, index, index) -> ()
  ttkernel.unary_bcast_init(%bias, %bias, <row>) : (!cbbf16, !cbbf16) -> ()
  ttkernel.unary_bcast(%bias, %c0, %c0, <row>) : (!cbbf16, index, index) -> ()
  ttkernel.pack_tile(%c1, %out, %c0, true) : (index, !cbbf16, index) -> ()
  return
}

// The broadcast init is already the first DST op of the section: no copy.
// CHECK-LABEL: func.func @bcast_first
func.func @bcast_first() attributes {ttkernel.thread = #ttkernel.thread<compute>} {
  %in = ttkernel.get_compile_time_arg_val(0) : () -> !cbf32
  %bias = ttkernel.get_compile_time_arg_val(1) : () -> !cbbf16
  %out = ttkernel.get_compile_time_arg_val(2) : () -> !cbbf16
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK: ttkernel.tile_regs_acquire
  // CHECK-NEXT: ttkernel.unary_bcast_init
  // CHECK-NEXT: ttkernel.unary_bcast
  // CHECK-NEXT: ttkernel.copy_tile
  // CHECK-NEXT: ttkernel.tile_regs_commit
  ttkernel.tile_regs_acquire() : () -> ()
  ttkernel.unary_bcast_init(%bias, %bias, <row>) : (!cbbf16, !cbbf16) -> ()
  ttkernel.unary_bcast(%bias, %c0, %c0, <row>) : (!cbbf16, index, index) -> ()
  ttkernel.copy_tile(%in, %c0, %c1) : (!cbf32, index, index) -> ()
  ttkernel.pack_tile(%c1, %out, %c0, true) : (index, !cbbf16, index) -> ()
  return
}

// Shape of a fused matmul epilogue: per DST chunk, the accumulator is copied in
// before the bias is broadcast. The copy lands right after the acquire that
// opens each chunk's section.
// CHECK-LABEL: func.func @chunked_epilogue
func.func @chunked_epilogue() attributes {ttkernel.thread = #ttkernel.thread<compute>} {
  %acc = ttkernel.get_compile_time_arg_val(0) : () -> !cbf32
  %bias = ttkernel.get_compile_time_arg_val(1) : () -> !cbbf16
  %out = ttkernel.get_compile_time_arg_val(2) : () -> !cbbf16
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  // CHECK: scf.for
  scf.for %i = %c0 to %c4 step %c2 {
    // CHECK-NEXT: ttkernel.tile_regs_acquire
    // CHECK-NEXT: ttkernel.unary_bcast_init
    // CHECK-NEXT: scf.for
    // CHECK: ttkernel.copy_tile
    ttkernel.tile_regs_acquire() : () -> ()
    scf.for %j = %c0 to %c2 step %c1 {
      %t = arith.addi %i, %j : index
      %d = arith.addi %j, %c2 : index
      ttkernel.copy_tile(%acc, %t, %d) : (!cbf32, index, index) -> ()
    }
    // CHECK: scf.for
    // CHECK-NEXT: ttkernel.unary_bcast_init
    // CHECK-NEXT: ttkernel.unary_bcast
    scf.for %j = %c0 to %c2 step %c1 {
      ttkernel.unary_bcast_init(%bias, %bias, <row>) : (!cbbf16, !cbbf16) -> ()
      ttkernel.unary_bcast(%bias, %c0, %j, <row>) : (!cbbf16, index, index) -> ()
    }
    // CHECK: ttkernel.tile_regs_commit
    scf.for %j = %c0 to %c2 step %c1 {
      %t = arith.addi %i, %j : index
      %d = arith.addi %j, %c2 : index
      ttkernel.pack_tile(%d, %out, %t, true) : (index, !cbbf16, index) -> ()
    }
  }
  return
}

// Sections are handled one by one: only the second section has a broadcast
// after a DST write.
// CHECK-LABEL: func.func @two_sections
func.func @two_sections() attributes {ttkernel.thread = #ttkernel.thread<compute>} {
  %in = ttkernel.get_compile_time_arg_val(0) : () -> !cbf32
  %bias = ttkernel.get_compile_time_arg_val(1) : () -> !cbbf16
  %out = ttkernel.get_compile_time_arg_val(2) : () -> !cbbf16
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK: ttkernel.tile_regs_acquire
  // CHECK-NEXT: ttkernel.copy_tile
  // CHECK-NEXT: ttkernel.tile_regs_commit
  ttkernel.tile_regs_acquire() : () -> ()
  ttkernel.copy_tile(%in, %c0, %c0) : (!cbf32, index, index) -> ()
  ttkernel.pack_tile(%c0, %out, %c0, true) : (index, !cbbf16, index) -> ()
  // CHECK: ttkernel.tile_regs_release
  // CHECK-NEXT: ttkernel.tile_regs_acquire
  // CHECK-NEXT: ttkernel.unary_bcast_init
  // CHECK-NEXT: ttkernel.copy_tile
  // CHECK-NEXT: ttkernel.unary_bcast_init
  ttkernel.tile_regs_acquire() : () -> ()
  ttkernel.copy_tile(%in, %c0, %c1) : (!cbf32, index, index) -> ()
  ttkernel.unary_bcast_init(%bias, %bias, <row>) : (!cbbf16, !cbbf16) -> ()
  ttkernel.unary_bcast(%bias, %c0, %c0, <row>) : (!cbbf16, index, index) -> ()
  ttkernel.pack_tile(%c1, %out, %c0, true) : (index, !cbbf16, index) -> ()
  return
}
