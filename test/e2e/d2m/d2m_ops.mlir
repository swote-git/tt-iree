// Small transformer-style ops for the D2M path (--iree-tenstorrent-d2m=all).
// d2m_ops_test.py computes the references.

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// silu(a) * b. IREE flattens the dispatch to rank 1; %x feeds the in-place
// sigmoid chain and the multiply after it.
func.func @silu_gate(%a: tensor<4x32x64xbf16>, %b: tensor<4x32x64xbf16>) -> tensor<4x32x64xbf16> {
  %one = arith.constant 1.000000e+00 : bf16
  %e = tensor.empty() : tensor<4x32x64xbf16>
  %0 = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%a, %b : tensor<4x32x64xbf16>, tensor<4x32x64xbf16>) outs(%e : tensor<4x32x64xbf16>) {
  ^bb0(%x: bf16, %y: bf16, %o: bf16):
    %n = arith.negf %x : bf16
    %ex = math.exp %n : bf16
    %d = arith.addf %ex, %one : bf16
    %s = arith.divf %one, %d : bf16
    %m = arith.mulf %s, %x : bf16
    %r = arith.mulf %m, %y : bf16
    linalg.yield %r : bf16
  } -> tensor<4x32x64xbf16>
  return %0 : tensor<4x32x64xbf16>
}

// erf GELU, as torch exports nn.GELU().
func.func @gelu(%a: tensor<2x32x64xbf16>) -> tensor<2x32x64xbf16> {
  %two = arith.constant 2.000000e+00 : bf16
  %one = arith.constant 1.000000e+00 : bf16
  %half = arith.constant 5.000000e-01 : bf16
  %e = tensor.empty() : tensor<2x32x64xbf16>
  %0 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%a : tensor<2x32x64xbf16>) outs(%e : tensor<2x32x64xbf16>) {
  ^bb0(%x: bf16, %o: bf16):
    %s2 = math.sqrt %two : bf16
    %d = arith.divf %x, %s2 : bf16
    %f = math.erf %d : bf16
    %p = arith.addf %f, %one : bf16
    %h = arith.mulf %p, %half : bf16
    %r = arith.mulf %x, %h : bf16
    linalg.yield %r : bf16
  } -> tensor<2x32x64xbf16>
  return %0 : tensor<2x32x64xbf16>
}

// q @ k^T with q and k sliced out of one packed tensor: the dispatch loads
// slices of a binding.
func.func @packed_qk(%qkv: tensor<3x2x64x32xbf16>) -> tensor<2x64x64xbf16> {
  %q = tensor.extract_slice %qkv[0, 0, 0, 0] [1, 2, 64, 32] [1, 1, 1, 1] : tensor<3x2x64x32xbf16> to tensor<2x64x32xbf16>
  %k = tensor.extract_slice %qkv[1, 0, 0, 0] [1, 2, 64, 32] [1, 1, 1, 1] : tensor<3x2x64x32xbf16> to tensor<2x64x32xbf16>
  %zero = arith.constant 0.000000e+00 : f32
  %e = tensor.empty() : tensor<2x64x64xf32>
  %acc = linalg.fill ins(%zero : f32) outs(%e : tensor<2x64x64xf32>) -> tensor<2x64x64xf32>
  %mm = linalg.batch_matmul
      indexing_maps = [affine_map<(b, m, n, k) -> (b, m, k)>, affine_map<(b, m, n, k) -> (b, n, k)>, affine_map<(b, m, n, k) -> (b, m, n)>]
      ins(%q, %k : tensor<2x64x32xbf16>, tensor<2x64x32xbf16>) outs(%acc : tensor<2x64x64xf32>) -> tensor<2x64x64xf32>
  %eb = tensor.empty() : tensor<2x64x64xbf16>
  %r = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%mm : tensor<2x64x64xf32>) outs(%eb : tensor<2x64x64xbf16>) {
  ^bb0(%x: f32, %o: bf16):
    %t = arith.truncf %x : f32 to bf16
    linalg.yield %t : bf16
  } -> tensor<2x64x64xbf16>
  return %r : tensor<2x64x64xbf16>
}

// center(center(a @ w1) @ w2), like the projection + layernorm blocks of an
// encoder layer: both centerings run one executable on matmul results packed
// into one transient buffer, so IREE passes their binding offsets as push
// constants.
func.func @matmul_center_twice(%a: tensor<64x128xbf16>, %w1: tensor<128x128xbf16>, %w2: tensor<128x128xbf16>) -> tensor<64x128xbf16> {
  %0 = call @matmul(%a, %w1) : (tensor<64x128xbf16>, tensor<128x128xbf16>) -> tensor<64x128xbf16>
  %1 = call @center(%0) : (tensor<64x128xbf16>) -> tensor<64x128xbf16>
  %2 = call @matmul(%1, %w2) : (tensor<64x128xbf16>, tensor<128x128xbf16>) -> tensor<64x128xbf16>
  %3 = call @center(%2) : (tensor<64x128xbf16>) -> tensor<64x128xbf16>
  return %3 : tensor<64x128xbf16>
}

func.func private @matmul(%a: tensor<64x128xbf16>, %w: tensor<128x128xbf16>) -> tensor<64x128xbf16> {
  %zero = arith.constant 0.000000e+00 : f32
  %e = tensor.empty() : tensor<64x128xf32>
  %acc = linalg.fill ins(%zero : f32) outs(%e : tensor<64x128xf32>) -> tensor<64x128xf32>
  %mm = linalg.matmul ins(%a, %w : tensor<64x128xbf16>, tensor<128x128xbf16>) outs(%acc : tensor<64x128xf32>) -> tensor<64x128xf32>
  %eb = tensor.empty() : tensor<64x128xbf16>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
      ins(%mm : tensor<64x128xf32>) outs(%eb : tensor<64x128xbf16>) {
  ^bb0(%x: f32, %o: bf16):
    %t = arith.truncf %x : f32 to bf16
    linalg.yield %t : bf16
  } -> tensor<64x128xbf16>
  return %r : tensor<64x128xbf16>
}

func.func private @center(%a: tensor<64x128xbf16>) -> tensor<64x128xbf16> {
  %zero = arith.constant 0.000000e+00 : bf16
  %n = arith.constant 1.280000e+02 : bf16
  %e = tensor.empty() : tensor<64xbf16>
  %fill = linalg.fill ins(%zero : bf16) outs(%e : tensor<64xbf16>) -> tensor<64xbf16>
  %sum = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]}
      ins(%a : tensor<64x128xbf16>) outs(%fill : tensor<64xbf16>) {
  ^bb0(%x: bf16, %acc: bf16):
    %s = arith.addf %x, %acc : bf16
    linalg.yield %s : bf16
  } -> tensor<64xbf16>
  %eo = tensor.empty() : tensor<64x128xbf16>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
      ins(%a, %sum : tensor<64x128xbf16>, tensor<64xbf16>) outs(%eo : tensor<64x128xbf16>) {
  ^bb0(%x: bf16, %s: bf16, %o: bf16):
    %m = arith.divf %s, %n : bf16
    %c = arith.subf %x, %m : bf16
    linalg.yield %c : bf16
  } -> tensor<64x128xbf16>
  return %r : tensor<64x128xbf16>
}

// x * y + x with x sliced from row 3 of %a: the binding starts 300 bytes into
// %a and rows are 100 bytes, so device staging moves runs whose HAL offsets
// are not 64-byte aligned.
func.func @odd_rows(%a: tensor<6x50xbf16>, %b: tensor<3x50xbf16>) -> tensor<3x50xbf16> {
  %x = tensor.extract_slice %a[3, 0] [3, 50] [1, 1] : tensor<6x50xbf16> to tensor<3x50xbf16>
  %e = tensor.empty() : tensor<3x50xbf16>
  %0 = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%x, %b : tensor<3x50xbf16>, tensor<3x50xbf16>) outs(%e : tensor<3x50xbf16>) {
  ^bb0(%p: bf16, %q: bf16, %o: bf16):
    %m = arith.mulf %p, %q : bf16
    %r = arith.addf %m, %p : bf16
    linalg.yield %r : bf16
  } -> tensor<3x50xbf16>
  return %0 : tensor<3x50xbf16>
}

// relu(x @ w^T) as torch exports a rank-2 nn.Linear + nn.ReLU: B is transposed
// in the indexing maps and relu is cmpf + select. N spans more tiles than the
// worker grid has rows, so the adapter feeds the matmul an explicitly
// transposed B.
func.func @linear_t_relu(%x: tensor<32x64xbf16>, %w: tensor<352x64xbf16>) -> tensor<32x352xbf16> {
  %zero = arith.constant 0.000000e+00 : f32
  %zb = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<32x352xf32>
  %acc = linalg.fill ins(%zero : f32) outs(%e : tensor<32x352xf32>) -> tensor<32x352xf32>
  %mm = linalg.matmul
      indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (n, k)>, affine_map<(m, n, k) -> (m, n)>]
      ins(%x, %w : tensor<32x64xbf16>, tensor<352x64xbf16>) outs(%acc : tensor<32x352xf32>) -> tensor<32x352xf32>
  %eb = tensor.empty() : tensor<32x352xbf16>
  %r = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%mm : tensor<32x352xf32>) outs(%eb : tensor<32x352xbf16>) {
  ^bb0(%v: f32, %o: bf16):
    %t = arith.truncf %v : f32 to bf16
    %c = arith.cmpf ugt, %t, %zb : bf16
    %s = arith.select %c, %t, %zb : bf16
    linalg.yield %s : bf16
  } -> tensor<32x352xbf16>
  return %r : tensor<32x352xbf16>
}

// RMSNorm as torch exports it: x.pow(2) is math.fpowi.
func.func @rmsnorm(%x: tensor<32x64xbf16>, %g: tensor<64xbf16>) -> tensor<32x64xbf16> {
  %zero = arith.constant 0.000000e+00 : bf16
  %n = arith.constant 6.400000e+01 : bf16
  %eps = arith.constant 9.99999997E-7 : f32
  %two = arith.constant 2 : i64
  %e = tensor.empty() : tensor<32xbf16>
  %fill = linalg.fill ins(%zero : bf16) outs(%e : tensor<32xbf16>) -> tensor<32xbf16>
  %sum = linalg.generic {indexing_maps = [#id2, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]}
      ins(%x : tensor<32x64xbf16>) outs(%fill : tensor<32xbf16>) {
  ^bb0(%v: bf16, %acc: bf16):
    %sq = math.fpowi %v, %two : bf16, i64
    %a = arith.addf %sq, %acc : bf16
    linalg.yield %a : bf16
  } -> tensor<32xbf16>
  %eo = tensor.empty() : tensor<32x64xbf16>
  %r = linalg.generic {indexing_maps = [#id2, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%x, %sum, %g : tensor<32x64xbf16>, tensor<32xbf16>, tensor<64xbf16>) outs(%eo : tensor<32x64xbf16>) {
  ^bb0(%v: bf16, %s: bf16, %w: bf16, %o: bf16):
    %m = arith.divf %s, %n : bf16
    %ep = arith.truncf %eps : f32 to bf16
    %a = arith.addf %m, %ep : bf16
    %rs = math.rsqrt %a : bf16
    %y = arith.mulf %v, %rs : bf16
    %z = arith.mulf %y, %w : bf16
    linalg.yield %z : bf16
  } -> tensor<32x64xbf16>
  return %r : tensor<32x64xbf16>
}
