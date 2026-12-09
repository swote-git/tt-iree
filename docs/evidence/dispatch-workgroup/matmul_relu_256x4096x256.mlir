func.func @main(%a: tensor<256x4096xbf16>, %b: tensor<4096x256xbf16>) -> tensor<256x256xbf16> {
  %zero = arith.constant 0.0 : f32
  %zero_bf16 = arith.constant 0.0 : bf16
  %empty = tensor.empty() : tensor<256x256xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<256x256xf32>) -> tensor<256x256xf32>
  %dot = linalg.matmul ins(%a, %b : tensor<256x4096xbf16>, tensor<4096x256xbf16>)
      outs(%init : tensor<256x256xf32>) -> tensor<256x256xf32>
  %out = tensor.empty() : tensor<256x256xbf16>
  %result = linalg.generic {
      indexing_maps = [affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(i,j)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%dot : tensor<256x256xf32>) outs(%out : tensor<256x256xbf16>) {
    ^bb0(%v: f32, %unused: bf16):
      %r = arith.truncf %v : f32 to bf16
      %positive = arith.cmpf ugt, %r, %zero_bf16 : bf16
      %relu = arith.select %positive, %r, %zero_bf16 : bf16
      linalg.yield %relu : bf16
  } -> tensor<256x256xbf16>
  return %result : tensor<256x256xbf16>
}
