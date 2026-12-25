// RUN: ttmlir-opt --ttcore-register-device --ttir-to-d2m --d2m-grid-selection --canonicalize --d2m-lower-to-layout --d2m-materialize-view-returns "--d2m-generic-fusion=enable-matmul-epilogue-fusion=true" %s | FileCheck %s
// RUN: ttmlir-opt --ttcore-register-device --ttir-to-d2m --d2m-grid-selection --canonicalize --d2m-lower-to-layout --d2m-materialize-view-returns --d2m-generic-fusion %s | FileCheck %s --check-prefix=DEFAULT

// An elementwise consumer of a tile_matmul generic is fused into the matmul
// generic: the fused generic keeps the matmul's reduction iteration space and
// block factors, computes the epilogue on the matmul result and stores only
// the epilogue result.

module {
  func.func @matmul_relu(%a: tensor<128x256xbf16>, %b: tensor<256x128xbf16>) -> tensor<128x128xbf16> {
    %0 = "ttir.matmul"(%a, %b) : (tensor<128x256xbf16>, tensor<256x128xbf16>) -> tensor<128x128xbf16>
    %1 = "ttir.relu"(%0) : (tensor<128x128xbf16>) -> tensor<128x128xbf16>
    return %1 : tensor<128x128xbf16>
  }

  // CHECK-LABEL: func.func @matmul_relu
  // CHECK:       d2m.generic {block_factors = [1, 1, 8]
  // CHECK-SAME:    iterator_types = [#parallel, #parallel, #reduction]
  // CHECK:         linalg.generic
  // CHECK-SAME:      iterator_types = ["parallel", "parallel", "reduction"]
  // CHECK:           "d2m.tile_matmul"
  // CHECK-NOT:     d2m.remote_store
  // CHECK:         linalg.generic
  // CHECK-SAME:      iterator_types = ["parallel", "parallel"]
  // CHECK:           "d2m.tile_relu"
  // CHECK:         d2m.remote_store
  // CHECK-NOT:   "d2m.tile_relu"
  // CHECK:       return

  // Without enable-matmul-epilogue-fusion the relu stays in its own generic.
  // DEFAULT-LABEL: func.func @matmul_relu
  // DEFAULT:       "d2m.tile_matmul"
  // DEFAULT:       d2m.remote_store
  // DEFAULT:       d2m.generic {block_factors = [1, 1]
  // DEFAULT:       "d2m.tile_relu"

  func.func @matmul_bias(%a: tensor<128x256xbf16>, %b: tensor<256x128xbf16>, %bias: tensor<1x128xbf16>) -> tensor<128x128xbf16> {
    %0 = "ttir.matmul"(%a, %b) : (tensor<128x256xbf16>, tensor<256x128xbf16>) -> tensor<128x128xbf16>
    %1 = "ttir.add"(%0, %bias) : (tensor<128x128xbf16>, tensor<1x128xbf16>) -> tensor<128x128xbf16>
    return %1 : tensor<128x128xbf16>
  }

  // The broadcast bias operand becomes an input of the fused generic; its map
  // is composed onto the matmul iteration space and ignores the reduction dim.
  // CHECK-LABEL: func.func @matmul_bias
  // CHECK:       d2m.generic {block_factors = [1, 1, 8]
  // CHECK:         "d2m.tile_matmul"
  // CHECK:         d2m.remote_load
  // CHECK:         "d2m.tile_add"
  // CHECK:         d2m.remote_store
  // CHECK-NOT:   "d2m.tile_add"
  // CHECK:       return

  func.func @matmul_two_users(%a: tensor<128x256xbf16>, %b: tensor<256x128xbf16>) -> (tensor<128x128xbf16>, tensor<128x128xbf16>) {
    %0 = "ttir.matmul"(%a, %b) : (tensor<128x256xbf16>, tensor<256x128xbf16>) -> tensor<128x128xbf16>
    %1 = "ttir.relu"(%0) : (tensor<128x128xbf16>) -> tensor<128x128xbf16>
    return %0, %1 : tensor<128x128xbf16>, tensor<128x128xbf16>
  }

  // The matmul result is also returned, so it must still be materialized and
  // the relu is not fused.
  // CHECK-LABEL: func.func @matmul_two_users
  // CHECK:       "d2m.tile_matmul"
  // CHECK-NOT:   "d2m.tile_relu"
  // CHECK:       d2m.remote_store
  // CHECK:       d2m.generic {block_factors = [1, 1]
  // CHECK:       "d2m.tile_relu"

  func.func @matmul_truncate(%a: tensor<128x256xf32>, %b: tensor<256x128xf32>) -> tensor<128x128xbf16> {
    %0 = "ttir.matmul"(%a, %b) : (tensor<128x256xf32>, tensor<256x128xf32>) -> tensor<128x128xf32>
    %1 = "ttir.typecast"(%0) : (tensor<128x128xf32>) -> tensor<128x128xbf16>
    return %1 : tensor<128x128xbf16>
  }

  // Typecasts are otherwise kept out of fusion, but an f32 -> bf16 truncation
  // of the matmul result is fused as an epilogue.
  // CHECK-LABEL: func.func @matmul_truncate
  // CHECK:       d2m.generic {block_factors = [1, 1, 8]
  // CHECK:         "d2m.tile_matmul"
  // CHECK-NOT:     d2m.remote_store
  // CHECK:         "d2m.tile_typecast"{{.*}} -> !ttcore.tile<32x32, bf16>
  // CHECK:         d2m.remote_store
  // CHECK-NOT:   "d2m.tile_typecast"
  // CHECK:       return

  // DEFAULT-LABEL: func.func @matmul_truncate
  // DEFAULT:       "d2m.tile_matmul"
  // DEFAULT:       d2m.remote_store
  // DEFAULT:       d2m.generic {block_factors = [1, 1]
  // DEFAULT:       "d2m.tile_typecast"

  func.func @matmul_cast_to_int(%a: tensor<128x256xf32>, %b: tensor<256x128xf32>) -> tensor<128x128xsi32> {
    %0 = "ttir.matmul"(%a, %b) : (tensor<128x256xf32>, tensor<256x128xf32>) -> tensor<128x128xf32>
    %1 = "ttir.typecast"(%0) : (tensor<128x128xf32>) -> tensor<128x128xsi32>
    return %1 : tensor<128x128xsi32>
  }

  // Only f32 <-> bf16 typecasts are accepted in an epilogue.
  // CHECK-LABEL: func.func @matmul_cast_to_int
  // CHECK:       "d2m.tile_matmul"
  // CHECK-NOT:   "d2m.tile_typecast"
  // CHECK:       d2m.remote_store
  // CHECK:       d2m.generic {block_factors = [1, 1]
  // CHECK:       "d2m.tile_typecast"

  func.func @matmul_truncate_then_add(%a: tensor<128x256xf32>, %b: tensor<256x128xf32>, %bias: tensor<1x128xbf16>) -> tensor<128x128xbf16> {
    %0 = "ttir.matmul"(%a, %b) : (tensor<128x256xf32>, tensor<256x128xf32>) -> tensor<128x128xf32>
    %1 = "ttir.typecast"(%0) : (tensor<128x128xf32>) -> tensor<128x128xbf16>
    %2 = "ttir.add"(%1, %bias) : (tensor<128x128xbf16>, tensor<1x128xbf16>) -> tensor<128x128xbf16>
    return %2 : tensor<128x128xbf16>
  }

  // The truncation ends the fused epilogue. The add would read the truncated
  // bf16 value from the 32-bit DST of the fused generic, so it stays separate.
  // CHECK-LABEL: func.func @matmul_truncate_then_add
  // CHECK:       d2m.generic {block_factors = [1, 1, 8]
  // CHECK:         "d2m.tile_matmul"
  // CHECK:         "d2m.tile_typecast"
  // CHECK-NOT:     "d2m.tile_add"
  // CHECK:         d2m.remote_store
  // CHECK:       d2m.generic {block_factors = [1, 1]
  // CHECK:         "d2m.tile_add"
}
