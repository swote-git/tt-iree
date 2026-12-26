# tt-mlir D2M subset (vendored)

The D2M compiler path of [tt-mlir](https://github.com/tenstorrent/tt-mlir), built in the tt-iree tree against IREE's
LLVM/MLIR. tt-iree uses it in place of running tt-mlir's `ttmlir-opt`, which carries its own LLVM.

- **Origin:** branch `tt-iree-integration` of the tt-mlir fork. The commit is in [IMPORTED_COMMIT](IMPORTED_COMMIT) and is
  the one pinned in [../tt-mlir.version](../tt-mlir.version).
- **License:** Apache-2.0 ([LICENSE](LICENSE)). Imported files keep their SPDX headers; tt-iree files carry the tt-iree header.
- **Import:** [tools/vendor_tt_mlir_d2m.py](../../tools/vendor_tt_mlir_d2m.py) copies the paths it lists from `git archive` of
  one commit.
  - The commit that added this directory is the unmodified import. Every later commit is a local change.
  - After a re-import, reapply the local commits.

## Scope

| Part | Contents |
| --- | --- |
| Dialects | TTCore, TTIR, D2M, TTKernel, TTMetal, tt-mlir's linalg interface extension |
| Conversions | LinalgToD2M, ArithToD2MTileOps, MathToD2MTileOps, TTIRToTTIRDecomposition, TTIRToD2M, D2MToTTKernel, D2MToTTMetal, TTKernelToEmitC |
| Pipelines | `ttir-to-ttmetal-pipeline` and its parts (`lib/Dialect/D2M/Pipelines`) |
| Target | TTKernel to C++ (kernel sources) |
| Tests | the lit tests of the parts above (`test/ttmlir/...`) |

TTIR is in scope because LinalgToD2M lowers data movement (reshape, transpose, fill) to TTIR ops. The TTIR passes and TTIRToD2M lower those afterwards.

Not in scope:
- TTNN, and D2M inside a TTNN graph (`ttnn-mode`)
- StableHLO
- the CPU hoist path (TTIR to LLVM)
- the TTMetal flatbuffer and the tt-mlir runtime
  - tt-iree emits its own executable format.
  - The subset builds with `TTMLIR_NO_FLATBUFFERS`. The system descriptor comes from the module's `ttcore.system_desc` attribute or the default device, not from a `.ttsys` file.

## Build

| File | Role |
| --- | --- |
| `CMakeLists.txt`, `cmake/tt_mlir_d2m.cmake` | tt-iree glue. Added from `iree_compiler_plugin.cmake` when `TT_IREE_BUILD_D2M` is on (the default) |
| `tools/` | `tt-iree-d2m-opt` and `tt-iree-d2m-translate`: `ttmlir-opt` and `ttmlir-translate` reduced to this subset |
| `test/lit.cfg.py` | runs `test/ttmlir/...` with those tools under the tt-mlir names; ctest `tt_d2m_lit` |

- Libraries are plain static libraries made by `tt_d2m_add_library`, which takes the arguments of MLIR's `add_mlir_*_library`. MLIR's functions would put them into MLIR's install/export set.
- Assertions stay on (`-UNDEBUG`) as in tt-mlir's own builds. Some tt-mlir code computes results inside `assert()`, for example the broadcast shape in `lib/Dialect/TTIR/Transforms/Broadcast.cpp`.

## Local changes

The git history of this directory is the authoritative list.

**IREE's LLVM (2026-03, tt-mlir's is 2025-10)**
- `mlir/Dialect/Affine/Passes.h` moved to `mlir/Dialect/Affine/Transforms/Passes.h`.
- TTIRToD2M runs its conversion with `allowPatternRollback = false`. Its matmul-block pattern replaces uses conditionally, which rollback mode no longer allows.
- `tt-iree-form-expressions` replaces upstream `form-expressions` in the EmitC pipeline (`lib/Dialect/D2M/Pipelines/EmitCFormExpressions.cpp`).
  - IREE's LLVM has a bug in the recurring-operand canonicalization of `emitc.expression`, which crashes on D2M multicast kernels.
  - Upstream fix: llvm-project PR #206001. Remove this file once IREE's LLVM has it.

**TTNN cut**
- `isTTNNLayout()` in `include/ttmlir/Dialect/TTCore/Utils/TTNNInterop.h` is always false. It replaces the `isa<ttnn::TTNNLayoutAttr>` checks.
- Code that needs TTNN types is removed: the TTNN-to-metal layout helpers in TTIRToD2M, and the TTNN encoding in PredicateTypeAlignment.
- D2MToTTKernel marks the `ttnn` dialect legal by name.
- `ttnn-mode` is rejected.

**CPU path cut**
- Removed the TTIR pipelines, the CPU hoist passes, and the CPU-module pipeline of `ttir-to-ttmetal-pipeline`.

**Conversion pass list**
- `include/ttmlir/Conversion/Passes.td` and `Passes.h` list only the conversions in scope.

**CMake**
- `add_mlir_*_library` became `tt_d2m_add_library`.
- Docs targets are dropped, and paths are relative to this directory.

**Tests**
- Removed 29 tests of out-of-scope parts: TTNN inputs or passes, const-eval, CPU hoist. Also removed the TTNN case of `grid_selection_spatial.mlir`.
- Dropped the `ttmlir-translate --ttmetal-to-flatbuffer` RUN line from 25 tests.
- Added `test/ttmlir/Dialect/D2M/tt-iree/`.

**Metadata for tt-iree's runtime**
- D2MToTTMetal sets `ttmetal.output_args` on each `ttmetal.enqueue_program`: the indices of the args the program writes (the
  `d2m.generic` outputs), remapped when spatial regions merge. tt-iree serializes it as `D2MProgramDef.written_args`, so its
  runtime knows which buffers a program only reads. Lit test `test/ttmlir/Dialect/D2M/tt-iree/d2m_to_ttmetal_output_args.mlir`.

**Fixes (wrong results on the device)**
- DST register access: a CB tile read by several compute ops is loaded once per consumer (`splitSharedCBLoads`). Before, an in-place
  op overwrote the shared DST slice, and `silu(x) * y` returned `y`.
- `gelu_tile_init<false>` / `gelu_tile<false>`: the tt-metal default `fast_and_approx = true` is a coarse approximation, and the op
  stands for erf GELU.

## Known issues, worked around in tt-iree

[docs/tt-mlir-migration-bugs.md](../../docs/tt-mlir-migration-bugs.md) lists every defect found while moving to D2M, with its
status. The ones below are still in this directory's code. tt-iree's D2M adapter
(`compiler/plugins/target/tenstorrent/TenstorrentD2M.cpp`) rewrites dispatches around them before `ttir-to-ttmetal-pipeline`.

- **Grid selection, transposed-B contraction.**
  - For a matmul with B indexed `(..., n, k)` and N wider than the grid has rows (more than 10 tiles on a P100A), grid
    selection asserts in `reblockShapedType`: `(oldGridShape[idx] * oldShardShape[idx]) % gridDim == 0`.
  - The cause: GridAnalysis caps the cross-axis loop dim N to min(grid rows, cols) when it pads the matmul result. A consumer
    of the result pads N for the full column count, and the result cannot be reblocked to that grid.
  - The adapter gives such matmuls an explicitly transposed B.
- **LinalgToD2M body ops.**
  - `arith.select` is not converted. The adapter turns select-of-cmpf (torch's relu and clamp) into `maximumf` / `minimumf`.
  - `math.fpowi` / `math.powf` are not converted. The adapter turns small constant integer exponents into multiplies.

## Verification (2026-12-25)

- Lit: 531 tests, 511 pass, 20 unsupported (tt-mlir's own `UNSUPPORTED`).
- 11 BERT encoder dispatches through LinalgToD2M, each compiled with and without fusion (22 cases):
  - Status and program counts match tt-mlir's build in all 22. d01 fails in both builds, as before.
  - Kernels are identical. The TTMetal IR differs only in DRAM buffer addresses and `deallocate_buffer` placement.
  - On a P100A, all 20 binaries give bitwise-identical outputs to tt-mlir's build.
  - Details: `reports/2026-12-25/` (local reports directory).
