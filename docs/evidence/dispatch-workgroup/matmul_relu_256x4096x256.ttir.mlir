func.func @main(%a: tensor<256x4096xbf16>, %b: tensor<4096x256xbf16>) -> tensor<256x256xbf16> {
  %0 = "ttir.matmul"(%a, %b) : (tensor<256x4096xbf16>, tensor<4096x256xbf16>) -> tensor<256x256xbf16>
  %1 = "ttir.relu"(%0) : (tensor<256x256xbf16>) -> tensor<256x256xbf16>
  return %1 : tensor<256x256xbf16>
}
