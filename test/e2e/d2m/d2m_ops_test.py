#!/usr/bin/env python3
# Copyright 2026 The tt-iree Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""D2M path hardware gate, using only the Python standard library.

Compiles d2m_ops.mlir with --iree-tenstorrent-d2m=all, so every dispatch is
a TTEX v23 D2M program list, runs each function on the device and compares
the result with a float64 reference by relative L2 error.

The cases cover the D2M boundary forms and fixes:
- silu_gate: rank-1 elementwise dispatch retyped to 2D, and a CB tile read
  by two compute ops (one of them in place).
- gelu: erf GELU on the accurate gelu_tile path.
- packed_qk: q and k loaded as slices of one binding.
- matmul_center_twice: deduplicated executables whose binding offsets are
  push constants, and a multicast matmul with local semaphores.
- odd_rows: a binding offset and rows that are not 64-byte aligned, for the
  device staging of inputs and results.
- linear_t_relu: a transposed-B matmul wider than the grid has rows, and relu
  as cmpf + select (adapter rewrites).
- rmsnorm: math.fpowi in a reduction body (adapter rewrite).
- resident_weights: a generated module whose weights are constants, so IREE
  binds them to immutable buffers. One matmul export runs with W1, W2, a
  runtime input and W1 again; the last call must reuse W1's resident tilized
  copy (checked with TT_IREE_D2M_TIMING).
"""

import argparse
import math
import os
from pathlib import Path
import re
import struct
import subprocess


SOURCE = Path(__file__).with_name("d2m_ops.mlir")
D2M_DISPATCH_KIND = 9  # TT_IREE_TTEX_DISPATCH_KIND_D2M_PROGRAM_LIST


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def bf16_bits(value):
    raw = struct.unpack("<I", struct.pack("<f", value))[0]
    if raw & 0x7fffffff > 0x7f800000:
        return (raw >> 16) | 0x40
    return ((raw + 0x7fff + ((raw >> 16) & 1)) >> 16) & 0xffff


def from_bits(value):
    return struct.unpack("<f", struct.pack("<I", value << 16))[0]


def bf16(value):
    return from_bits(bf16_bits(value))


class Random:
    """Deterministic LCG; values are BF16-exact."""

    def __init__(self, seed):
        self.state = seed

    def uniform(self, count, scale):
        values = []
        for _ in range(count):
            self.state = (self.state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            unit = (self.state >> 11) / float(1 << 53)
            values.append(bf16((2.0 * unit - 1.0) * scale))
        return values


def matmul(a, b, m, k, n, transpose_b=False):
    out = [0.0] * (m * n)
    for i in range(m):
        row = a[i * k:(i + 1) * k]
        for j in range(n):
            if transpose_b:
                col = b[j * k:(j + 1) * k]
            else:
                col = b[j::n]
            out[i * n + j] = math.fsum(x * y for x, y in zip(row, col))
    return out


def center(x, rows, cols):
    out = []
    for r in range(rows):
        row = x[r * cols:(r + 1) * cols]
        mean = math.fsum(row) / cols
        out.extend(v - mean for v in row)
    return out


def case_silu_gate(rng):
    a = rng.uniform(4 * 32 * 64, 4.0)
    b = rng.uniform(4 * 32 * 64, 2.0)
    ref = [x / (1.0 + math.exp(-x)) * y for x, y in zip(a, b)]
    return [("4x32x64", a), ("4x32x64", b)], ref, 1e-2


def case_gelu(rng):
    a = rng.uniform(2 * 32 * 64, 4.0)
    ref = [x * 0.5 * (1.0 + math.erf(x / math.sqrt(2.0))) for x in a]
    return [("2x32x64", a)], ref, 5e-3


def case_packed_qk(rng):
    heads, seq, dim = 2, 64, 32
    qkv = rng.uniform(3 * heads * seq * dim, 1.0)
    head = seq * dim
    ref = []
    for h in range(heads):
        q = qkv[h * head:(h + 1) * head]
        k = qkv[(heads + h) * head:(heads + h + 1) * head]
        ref.extend(matmul(q, k, seq, dim, seq, transpose_b=True))
    return [("3x2x64x32", qkv)], ref, 5e-3


def case_matmul_center_twice(rng):
    a = rng.uniform(64 * 128, 1.0)
    w1 = rng.uniform(128 * 128, 1.0 / math.sqrt(128))
    w2 = rng.uniform(128 * 128, 1.0 / math.sqrt(128))
    # Results are rounded to BF16 at every dispatch boundary, as on the device.
    t0 = [bf16(v) for v in matmul(a, w1, 64, 128, 128)]
    c0 = [bf16(v) for v in center(t0, 64, 128)]
    t1 = [bf16(v) for v in matmul(c0, w2, 64, 128, 128)]
    ref = center(t1, 64, 128)
    return [("64x128", a), ("128x128", w1), ("128x128", w2)], ref, 1e-2


def case_odd_rows(rng):
    a = rng.uniform(6 * 50, 2.0)
    b = rng.uniform(3 * 50, 2.0)
    x = a[3 * 50:]
    ref = [p * q + p for p, q in zip(x, b)]
    return [("6x50", a), ("3x50", b)], ref, 1e-2


def case_linear_t_relu(rng):
    m, n, k = 32, 352, 64
    x = rng.uniform(m * k, 1.0)
    w = rng.uniform(n * k, 1.0 / math.sqrt(k))
    ref = [max(0.0, bf16(v)) for v in matmul(x, w, m, k, n, transpose_b=True)]
    return [("32x64", x), ("352x64", w)], ref, 1e-2


def case_rmsnorm(rng):
    rows, cols = 32, 64
    x = rng.uniform(rows * cols, 2.0)
    g = rng.uniform(cols, 1.0)
    ref = []
    for r in range(rows):
        row = x[r * cols:(r + 1) * cols]
        scale = 1.0 / math.sqrt(math.fsum(v * v for v in row) / cols + 1e-6)
        ref.extend(v * scale * w for v, w in zip(row, g))
    return [("32x64", x), ("64", g)], ref, 1e-2


MATMUL_64X128X128 = """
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
"""


def dense_bf16(values, shape):
    data = struct.pack("<" + "H" * len(values), *map(bf16_bits, values))
    return f'dense<"0x{data.hex().upper()}"> : tensor<{shape}xbf16>'


def case_resident_weights(rng):
    x = rng.uniform(64 * 128, 1.0)
    v = rng.uniform(128 * 128, 1.0 / math.sqrt(128))
    w1 = rng.uniform(128 * 128, 1.0 / math.sqrt(128))
    w2 = rng.uniform(128 * 128, 1.0 / math.sqrt(128))
    module = f"""
func.func @resident_weights(%x: tensor<64x128xbf16>, %v: tensor<128x128xbf16>) -> tensor<64x128xbf16> {{
  %w1 = arith.constant {dense_bf16(w1, "128x128")}
  %w2 = arith.constant {dense_bf16(w2, "128x128")}
  %0 = call @matmul(%x, %w1) : (tensor<64x128xbf16>, tensor<128x128xbf16>) -> tensor<64x128xbf16>
  %1 = call @matmul(%0, %w2) : (tensor<64x128xbf16>, tensor<128x128xbf16>) -> tensor<64x128xbf16>
  %2 = call @matmul(%1, %v) : (tensor<64x128xbf16>, tensor<128x128xbf16>) -> tensor<64x128xbf16>
  %3 = call @matmul(%2, %w1) : (tensor<64x128xbf16>, tensor<128x128xbf16>) -> tensor<64x128xbf16>
  return %3 : tensor<64x128xbf16>
}}
{MATMUL_64X128X128}"""
    t = x
    for w in (w1, w2, v, w1):
        t = [bf16(value) for value in matmul(t, w, 64, 128, 128)]
    return [("64x128", x), ("128x128", v)], t, 1e-2, module


CASES = {
    "silu_gate": case_silu_gate,
    "gelu": case_gelu,
    "packed_qk": case_packed_qk,
    "matmul_center_twice": case_matmul_center_twice,
    "odd_rows": case_odd_rows,
    "linear_t_relu": case_linear_t_relu,
    "rmsnorm": case_rmsnorm,
    "resident_weights": case_resident_weights,
}


def write_bf16(path, values):
    path.write_bytes(struct.pack("<" + "H" * len(values), *map(bf16_bits, values)))


def read_bf16(path):
    data = path.read_bytes()
    return [from_bits(v) for v in struct.unpack("<" + "H" * (len(data) // 2), data)]


def rel_l2(out, ref):
    num = math.fsum((o - r) ** 2 for o, r in zip(out, ref))
    den = math.fsum(r * r for r in ref)
    return math.sqrt(num / den) if den else math.sqrt(num)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iree-compile", required=True)
    parser.add_argument("--iree-run-module", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--case", action="append", choices=sorted(CASES))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def compile_module(source, vmfb):
        subprocess.run(
            [args.iree_compile, str(source), "--iree-hal-target-backends=tenstorrent",
             "--iree-tenstorrent-device-id=p100a", "--iree-tenstorrent-d2m=all",
             "-o", str(vmfb)],
            check=True)

    vmfb = out_dir / "d2m_ops.vmfb"
    compile_module(SOURCE, vmfb)

    env = dict(os.environ, TT_IREE_LOG_DISPATCH="1", TT_IREE_D2M_TIMING="1")
    failures = []
    for index, name in enumerate(CASES):
        if args.case and name not in args.case:
            continue
        inputs, ref, tolerance, *module = CASES[name](Random(0x5eed + index))
        case_vmfb = vmfb
        if module:
            source = out_dir / f"{name}.mlir"
            source.write_text(module[0])
            case_vmfb = out_dir / f"{name}.vmfb"
            compile_module(source, case_vmfb)
        command = [args.iree_run_module, "--device=tenstorrent",
                   f"--module={case_vmfb}", f"--function={name}"]
        for i, (shape, values) in enumerate(inputs):
            path = out_dir / f"{name}.in{i}.bin"
            write_bf16(path, values)
            command.append(f"--input={shape}xbf16=@{path}")
        out_path = out_dir / f"{name}.out.bin"
        command.append(f"--output=@{out_path}")
        run = subprocess.run(command, capture_output=True, text=True, env=env,
                             timeout=600)
        (out_dir / f"{name}.log").write_text(run.stdout + run.stderr)
        require(run.returncode == 0,
                f"{name}: iree-run-module failed:\n{run.stderr[-2000:]}")
        kinds = [int(line.rsplit("kind=", 1)[1].split()[0])
                 for line in run.stderr.splitlines()
                 if "tt-iree: dispatch" in line and "kind=" in line]
        require(kinds and all(k == D2M_DISPATCH_KIND for k in kinds),
                f"{name}: expected only D2M dispatches, got kinds {kinds}")
        resident = sum(int(m) for m in re.findall(r" resident=(\d+)", run.stderr))
        if name == "resident_weights":
            # W1's second call; its first call and W2's make new entries.
            require(resident >= 1,
                    f"{name}: no dispatch reused a resident constant")
        out = read_bf16(out_path)
        require(len(out) == len(ref), f"{name}: {len(out)} results, expected {len(ref)}")
        nonfinite = sum(1 for v in out if not math.isfinite(v))
        error = rel_l2(out, ref) if nonfinite == 0 else math.inf
        ok = error <= tolerance
        print(f"{name}: dispatches={len(kinds)} resident={resident} "
              f"rel_l2={error:.3e} tolerance={tolerance:.0e} "
              f"{'ok' if ok else 'FAIL'}", flush=True)
        if not ok:
            failures.append(name)
    require(not failures, f"failed: {', '.join(failures)}")


if __name__ == "__main__":
    main()
