// RUN: ttmlir-opt --ttcore-register-device --ttir-to-d2m --d2m-grid-selection --canonicalize --d2m-lower-to-layout --d2m-materialize-view-returns "--d2m-generic-fusion=enable-matmul-epilogue-fusion=true" --canonicalize --ttcore-one-shot-bufferize --d2m-generate-outer-loops --d2m-sink-reduction-epilogue %s | FileCheck %s
// RUN: ttmlir-opt --ttcore-register-device --ttir-to-d2m --d2m-grid-selection --canonicalize --d2m-lower-to-layout --d2m-materialize-view-returns "--d2m-generic-fusion=enable-matmul-epilogue-fusion=true" --canonicalize --ttcore-one-shot-bufferize --d2m-generate-outer-loops "--d2m-sink-reduction-epilogue=sink-plain-stores=true" %s | FileCheck %s --check-prefix=PLAIN

// A fused matmul epilogue runs, and the output is stored, once after the
// reduction loop instead of once per reduction step. The accumulator buffer it
// shares with the matmul is hoisted in front of the reduction loop.

module {
  func.func @matmul_relu(%a: tensor<128x256xbf16>, %b: tensor<256x128xbf16>) -> tensor<128x128xbf16> {
    %0 = "ttir.matmul"(%a, %b) : (tensor<128x256xbf16>, tensor<256x128xbf16>) -> tensor<128x128xbf16>
    %1 = "ttir.relu"(%0) : (tensor<128x128xbf16>) -> tensor<128x128xbf16>
    return %1 : tensor<128x128xbf16>
  }

  // CHECK-LABEL: func.func @matmul_relu
  // CHECK:       d2m.generic {block_factors = [1, 1, 8]
  // CHECK:         affine.for %[[M:.*]] = 0 to
  // CHECK-NEXT:      affine.for %[[N:.*]] = 0 to
  // CHECK:             memref.alloc() {{.*}} : memref<1x1x!ttcore.tile<32x32, bf16>>
  // CHECK:             affine.for %[[K:.*]] = 0 to
  // CHECK:               d2m.remote_load
  // CHECK:               d2m.remote_load
  // The epilogue reads the accumulator after the loop, so the verifier also
  // guarantees that its allocation was hoisted out of the loop.
  // CHECK:               linalg.generic {{.*}} outs(%[[ACC:[a-z0-9_]+]] :
  // CHECK:                 "d2m.tile_matmul"
  // CHECK-NOT:           d2m.remote_store
  // CHECK:             } {d2m.blocking_loop = 2 : i64, d2m.reduction_loop}
  // CHECK-NEXT:        linalg.generic {{.*}} ins(%[[ACC]] :
  // CHECK:               "d2m.tile_relu"
  // CHECK:             d2m.remote_store
  // CHECK:           } {d2m.blocking_loop = 1 : i64}

  func.func @matmul_bias(%a: tensor<128x256xbf16>, %b: tensor<256x128xbf16>, %bias: tensor<1x128xbf16>) -> tensor<128x128xbf16> {
    %0 = "ttir.matmul"(%a, %b) : (tensor<128x256xbf16>, tensor<256x128xbf16>) -> tensor<128x128xbf16>
    %1 = "ttir.add"(%0, %bias) : (tensor<128x128xbf16>, tensor<1x128xbf16>) -> tensor<128x128xbf16>
    return %1 : tensor<128x128xbf16>
  }

  // The bias load does not depend on the reduction IV, so it moves after the
  // loop together with the epilogue; the index constant it shares with the
  // loop body is hoisted in front of the loop.
  // CHECK-LABEL: func.func @matmul_bias
  // CHECK:       d2m.generic {block_factors = [1, 1, 8]
  // CHECK:         affine.for
  // CHECK-NEXT:      affine.for
  // CHECK:             %[[C0:.*]] = arith.constant 0 : index
  // CHECK:             affine.for
  // CHECK:               d2m.remote_load
  // CHECK:               d2m.remote_load
  // CHECK:               "d2m.tile_matmul"
  // CHECK-NOT:           d2m.remote_load
  // CHECK:             } {d2m.blocking_loop = 2 : i64, d2m.reduction_loop}
  // CHECK:             d2m.remote_load %{{.*}} %{{.*}}[%[[C0]], %{{.*}}]
  // CHECK:             linalg.generic
  // CHECK:               "d2m.tile_add"
  // CHECK:             d2m.remote_store
  // CHECK:           } {d2m.blocking_loop = 1 : i64}

  func.func @matmul(%a: tensor<128x256xbf16>, %b: tensor<256x128xbf16>) -> tensor<128x128xbf16> {
    %0 = "ttir.matmul"(%a, %b) : (tensor<128x256xbf16>, tensor<256x128xbf16>) -> tensor<128x128xbf16>
    return %0 : tensor<128x128xbf16>
  }

  // Without an epilogue the reduction loop is left unchanged.
  // CHECK-LABEL: func.func @matmul(
  // CHECK:       d2m.generic {block_factors = [1, 1, 8]
  // CHECK:         affine.for
  // CHECK:           "d2m.tile_matmul"
  // CHECK:           d2m.remote_store
  // CHECK-NEXT:    } {d2m.blocking_loop = 2 : i64, d2m.reduction_loop}

  // With sink-plain-stores the output of a plain matmul is stored once, after
  // the reduction loop.
  // PLAIN-LABEL: func.func @matmul(
  // PLAIN:       d2m.generic {block_factors = [1, 1, 8]
  // PLAIN:         affine.for
  // PLAIN:           "d2m.tile_matmul"
  // PLAIN-NOT:       d2m.remote_store
  // PLAIN:         } {d2m.blocking_loop = 2 : i64, d2m.reduction_loop}
  // PLAIN:         d2m.remote_store
  // PLAIN:       } {d2m.blocking_loop = 1 : i64}
}
