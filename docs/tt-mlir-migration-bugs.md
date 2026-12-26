# Bugs found while moving tt-iree to tt-mlir's D2M path

This is the running list of defects found since tt-iree started moving its kernels to tt-mlir's D2M compiler (2026-11).
It covers tt-mlir, tt-metal, the LLVM/MLIR that IREE pins, and tt-iree itself.

- **Purpose:** one place to look up what broke, why, and what tt-iree does about it. It replaces filing each one upstream as
  it is found. Entries marked *upstream candidate* have a minimal repro or a fix that could go upstream later.
- **Adding an entry:** append it to its section with the next ID, and add a row to the summary. Say what the symptom looked
  like on the device, since that is how the next person will recognize it.
- **Evidence:** paths under `reports/` are the local, untracked reports directory. Fork branches are in the tt-mlir fork
  (`~/dev/tt-mlir`, see [third_party/tt-mlir.version](../third_party/tt-mlir.version)).

**Status values**
- **Fixed:** the defect is fixed at the location given.
- **Worked around:** the input is rewritten, or the code avoids the faulty path. The defect is still in the component.
- **Avoided:** the current configuration does not reach it. Nothing guards against it.
- **Open:** not fixed and not avoided.

## Summary

| ID | Area | Effect | Status |
| --- | --- | --- | --- |
| [W1](#w1-batched-transposed-b-matmul) | D2M matmul | wrong result | Fixed (fork) |
| [W2](#w2-division-by-a-scalar) | D2M SFPU lowering | wrong result | Fixed (fork) |
| [W3](#w3-scalar-op-result-slot) | D2M SFPU lowering | wrong result | Fixed (fork) |
| [W4](#w4-sfpu-binary-dst-slice-reuse) | D2M SFPU lowering | wrong result | Fixed (fork) |
| [W5](#w5-fp32-dst-not-set-for-scratch-cbs) | D2MToTTMetal | wrong result | Fixed (fork) |
| [W6](#w6-bcast-init-inside-a-dst-section) | D2M DST sections | wrong result | Fixed (fork) |
| [W7](#w7-sticky-packer-l1-accumulation) | D2M matmul regions | wrong result | Fixed (fork, fusion branch) |
| [W8](#w8-shared-cb-load-clobbered-in-dst) | D2M DST access | wrong result | Fixed (vendored) |
| [W9](#w9-gelu-uses-the-approximate-tile-op) | D2MToTTKernel | wrong result | Fixed (vendored) |
| [W10](#w10-fpu-dest-reuse-with-fp32-dst) | D2M FPU lowering | wrong result | Avoided |
| [W11](#w11-typecast-of-a-bcast-result) | D2M typecast | wrong result | Avoided |
| [W12](#w12-tf32-precision-outside-cb0) | D2M typecast kernels | precision loss | Open |
| [W13](#w13-linalgtod2m-f32-promotion) | LinalgToD2M | wrong result | Open |
| [H1](#h1-small-transposed-b-matmul-hangs-the-device) | D2M multicast | device hang | Open |
| [C1](#c1-transposed-b-matmul-wider-than-the-grid) | D2M grid selection | compile crash | Worked around (adapter) |
| [C2](#c2-linalgtod2m-body-op-gaps) | LinalgToD2M | compile failure | Worked around (adapter) |
| [C3](#c3-rank-1-elementwise-exceeds-l1) | D2M layout | compile failure | Worked around (adapter) |
| [C4](#c4-broadcast-shape-computed-inside-assert) | TTIR Broadcast | wrong IR in release builds | Worked around (build) |
| [C5](#c5-unsupported-inputs-crash-instead-of-failing) | LinalgToD2M | crash, no diagnostic | Open |
| [L1](#l1-emitc-recurring-operand-canonicalization) | MLIR EmitC | compile crash | Worked around (vendored) |
| [L2](#l2-conditional-replacement-in-rollback-mode) | MLIR dialect conversion | compile crash | Fixed (vendored) |
| [P1](#p1-per-generic-grid-choice-adds-relayouts) | D2M grid selection | extra programs | Open (tenstorrent/tt-mlir#9399) |
| [P2](#p2-matmul-stores-its-output-every-k-block) | D2M matmul | 7x slower matmul | Fixed (fork, opt-in) |
| [P3](#p3-dma-scheduling-by-op-count) | D2MScheduleDMA | serialized K pipeline | Fixed (fork) |
| [P4](#p4-fusion-gaps) | D2M fusion | extra programs | Open |
| [P5](#p5-last-dim-reductions-use-few-cores) | D2M grid selection | slow reductions | Open |
| [M1](#m1-sharded-buffer-sized-from-the-legacy-shard-spec) | tt-metal buffers | buffers overlap | Worked around (runtime) |
| [M2](#m2-device-profiler-launch-cap) | tt-metal profiler | broken profile, hang | Avoided (profile in chunks) |
| [T1](#t1-hal-map-reads-and-writes-the-whole-allocation) | tt-iree HAL buffer | 0.1-2.2 s per transfer | Avoided (device staging) |
| [T2](#t2-programs-rebuilt-on-every-dispatch) | tt-iree D2M executor | 16.6 s encoder layer | Fixed |
| [T3](#t3-device-staging-moves-64-byte-pages) | tt-iree D2M staging | 39% of BERT device time | Open |
| [R1](#r1-tt-mlir-runtimes-used-for-comparison) | tt-mlir runtimes | misleading timings | Noted |

## Wrong results

### W1. Batched transposed-B matmul
- **Symptom:** batched `A @ B^T` with B stored `(b, n, k)` gave rel-L2 1.39, silently. The TTIR path was affected too.
- **Cause:** the matmul lowering did not infer the transpose from the last index of B's map.
- **Status:** fixed on fork topic `d2m-fix-batched-transpose-b` (b6e0f60411): last-index inference plus a `d2m.transpose_b`
  attribute that selects the transposing `mm_init`. Lit test on TTIR. *Upstream candidate.*
- **Evidence:** `reports/2026-11-26/linalg-d2m-ko.md`, `reports/2026-11-26/d2m-fixes/`.

### W2. Division by a scalar
- **Symptom:** `x / c` gave rel-L2 7.98.
- **Cause:** the lowering passed `c` to `div_unary_tile`, which multiplies by its argument.
- **Status:** fixed on fork topic `d2m-fix-div-scalar-reciprocal` (210b730b7c): pass `1/c`. *Upstream candidate.*

### W3. Scalar op result slot
- **Symptom:** rel-L2 1.0 when a scalar SFPU op wrote a DST slot other than its lhs slot.
- **Cause:** the op computes in place on its lhs slot.
- **Status:** fixed on fork topic `d2m-fix-scalar-op-result-slot` (d1cdb61ecd): `copy_dest_values` into the result slot first.
  *Upstream candidate.*

### W4. SFPU binary DST slice reuse
- **Symptom:** wrong elementwise results from fused binary SFPU ops in LinalgToD2M bodies.
- **Cause:** a binary SFPU op reused a DST slice that a later op still read.
- **Status:** fixed with LinalgToD2M on the fork (`linalg-to-d2m`, 4e280f3591). TTIR fusion splits these ops into separate
  loops, so there is no TTIR repro.

### W5. FP32 DST not set for scratch CBs
- **Symptom:** matmul fused with an f32→bf16 typecast epilogue gave rel-L2 ~1.0 (BERT d03, d05).
- **Cause:** D2MToTTMetal derived `fp32_dest_acc_en` from the generic's ins/outs only. The fused f32 matmul scratch is a
  separate CB, so the kernel got a 16-bit DST, and the typecast needs a 32-bit one.
- **Status:** fixed on fork topic `d2m-fp32-dest-from-dst` (b412f120a9). D2MToTTKernel tags compute functions whose
  `d2m.acquire_dst` is 32-bit with `ttkernel.fp32_dest_acc`, and D2MToTTMetal ORs the tag in. *Upstream candidate.*
- **Evidence:** `reports/2026-11-28/d2m-fixes-ab-ko.md`.

### W6. bcast init inside a DST section
- **Symptom:** in fused epilogues, every chunk after the first got `bf16(previous + bias)`. Seen on BERT d06, d09 and d10. On
  TTIR, the fused f32 expression `x * bcast(y) + bcast(z)` gave rel-L2 1.543.
- **Cause:** a `unary_bcast_init` in the middle of a DST section resets DST sync.
- **Status:** fixed on fork topic `d2m-bcast-section-init` (c65c1acb46). ControlDstSection clones the first
  `unary_bcast_init` to right after `tile_regs_acquire` when a DST write comes before it in the section. *Upstream candidate.*

### W7. Sticky packer L1 accumulation
- **Symptom:** matmul + ReLU in one `d2m.generic` gave rel-L2 9.44.
- **Cause:** `set_l1_accumulate(k != 0)` from the matmul region stays set for a later non-matmul region's pack, so the epilogue
  accumulates into L1.
- **Status:** fixed on fork branch `d2m-matmul-epilogue-fusion` (b89b405c94): non-matmul regions inside a reduction loop
  reset L1 accumulation. Upstream does not fuse epilogues, so only fused code reaches it.
- **Evidence:** `reports/2026-11-26/e1-matmul-epilogue-ko.md`, `reports/2026-11-26/matmul-epilogue-fusion-ko.md`.

### W8. Shared CB load clobbered in DST
- **Symptom:** `silu(x) * y` returned `y` (rel-L2 1.6).
- **Cause:** a CB tile read by several compute ops was copied to DST once. The in-place sigmoid chain (negate, exp, add)
  overwrote that slot, and the multiply read `1 + exp(-x)`.
- **Status:** fixed in the vendored tree (cbab3ee, `splitSharedCBLoads`): each consumer gets its own load. Lit test
  `insert_dst_register_access_shared_cb_load.mlir`. *Upstream candidate.*
- **Evidence:** `reports/2026-12-25/d2m-e2e-ko.md`.

### W9. GELU uses the approximate tile op
- **Symptom:** erf GELU had rel-L2 1.7e-2. A BERT encoder layer had 9.7e-3, against 5.9e-3 after the fix.
- **Cause:** D2M emits `gelu_tile_init()` / `gelu_tile()` without a template argument, and tt-metal's default is
  `fast_and_approx = true`.
- **Status:** fixed in the vendored tree (cbab3ee): emits `<false>`. *Upstream candidate.*

### W10. FPU dest-reuse with FP32 DST
- **Symptom:** TTIR t6, a typecast of an f32 matmul to bf16 plus bias with everything fused, gave rel-L2 0.063.
- **Cause:** FPU dest-reuse reads a bf16 value reinterpreted from an fp32 DST. Not root-caused further.
- **Status:** avoided. Fork topic `d2m-epilogue-typecast` (6a7b7312a6) lets only two typecast forms fuse into matmul epilogues.
- **Evidence:** `reports/2026-11-28/d2m-fixes-ab-ko.md`.

### W11. Typecast of a bcast result
- **Symptom:** a typecast fused after a broadcast gives wrong values in fp32 DST, under every unpack mode.
- **Status:** avoided, for the same reason as W10.
- **Evidence:** `reports/2026-11-26/unpack-mode-ko.md`.

### W12. TF32 precision outside CB0
- **Symptom:** f32 operands of typecast kernels lose precision to tf32 unless they come in through CB0.
- **Status:** open. *Upstream candidate.*
- **Evidence:** `reports/2026-11-26/unpack-mode-ko.md`.

### W13. LinalgToD2M f32 promotion
- **Symptom:** `extf(a_bf16 + b_bf16)` gives rel-L2 0.86 (probe c3). BERT does not use this form.
- **Cause:** LinalgToD2M's f32 promotion of mixed bodies (tt-iree's own code on the fork).
- **Status:** open. Fix before upstreaming LinalgToD2M.
- **Evidence:** `reports/2026-11-29/linalg-to-d2m-evaluation-ko.md`.

## Device hangs

### H1. Small transposed-B matmul hangs the device
- **Symptom:** the MNIST fc dispatch (1x10x128) compiles, and the device hangs (`tt-smi -r 0` needed).
- **Trigger:** a bf16 × bf16 → f32 matmul with transposed B (PyTorch `Linear` weight, N × K) whose matmul grid is 1x1.
  128x128x128 (4x4 grid) is fine.
- **Cause:** multicast inference leaves a multicast load in place after D2MLowerMulticastLoads. A K × N B gets none.
- **Status:** open. `enable-multicast-inference=false` makes it correct. C1's adapter rewrite applies only above 10 tiles of
  N, so a small fc still reaches this path. Not rechecked since vendoring. *Upstream candidate.*
- **Evidence:** `reports/2026-11-29/linalg-to-d2m-evaluation-ko.md` (`linalg-d2m-eval/mnist-iso/`).

## Compile failures

### C1. Transposed-B matmul wider than the grid
- **Symptom:** a matmul with B indexed `(..., n, k)` and N above 10 tiles (P100A grid 10x11) asserts in `reblockShapedType`:
  `(oldGridShape[idx] * oldShardShape[idx]) % gridDim == 0` ("was 30 == 0" for N = 768). BERT's 2D linears failed this way.
  ResNet50's fc (1x1000x2048) crashed at the same assert on 2026-11-29.
- **Cause:** GridAnalysis caps the cross-axis loop dim N to min(grid rows, cols) = 10 when it pads the matmul result. A consumer
  pads N for the full 11 columns, and the result cannot be reblocked to that grid. Same root as P1.
- **Status:** worked around in tt-iree (bd4eed0, `untransposeContractionRhs` in
  [TenstorrentD2M.cpp](../compiler/plugins/target/tenstorrent/TenstorrentD2M.cpp)): such matmuls get an explicit
  `linalg.transpose` of B. Test case `linear_t_relu`. The fc case was not rechecked. *Upstream candidate.*

### C2. LinalgToD2M body op gaps
- **Symptom:** "failed to legalize" for torch's ReLU and clamp (`arith.cmpf` + `arith.select`), and for `x.pow(2)`
  (`math.fpowi`, `math.powf`).
- **Status:** worked around in tt-iree (bd4eed0): select-of-cmpf becomes `maximumf` / `minimumf`, and small constant integer
  exponents become multiplies. Test cases `linear_t_relu` and `rmsnorm`. Other select forms are still rejected.

### C3. Rank-1 elementwise exceeds L1
- **Symptom:** IREE flattens elementwise dispatches to rank 1. D2M places a rank-1 tensor as one row of tiles, which needed
  4.5 MB of L1 (BERT d01, 294912 elements).
- **Status:** worked around in tt-iree (`expandRank1Elementwise`): rank-1 elementwise dispatches are retyped to a
  tile-aligned 2D shape.

### C4. Broadcast shape computed inside assert()
- **Symptom:** with `NDEBUG`, broadcast results get a rank-0 type.
- **Cause:** `lib/Dialect/TTIR/Transforms/Broadcast.cpp` computes the broadcast shape inside `assert()`.
- **Status:** worked around: the vendored tree builds with `-UNDEBUG`, as tt-mlir's own builds do. *Upstream candidate.*

### C5. Unsupported inputs crash instead of failing
- **Symptom:** `tensor.pad` passes through LinalgToD2M and crashes `ttmlir-opt` (LLVM ERROR). `extract_slice` fails late.
  Every rejection reads "failed to legalize ... marked illegal" with no reason.
- **Status:** open. The tt-iree adapter checks dispatch bodies before the pipeline, so the D2M path falls back or fails
  cleanly there.

## LLVM / MLIR (IREE's LLVM is newer than tt-mlir's)

### L1. EmitC recurring-operand canonicalization
- **Symptom:** segfault in `form-expressions` on D2M multicast kernels. 4 lit tests failed.
- **Cause:** `RemoveRecurringExpressionOperands` (MLIR EmitC, eb64fb6d1208, 2026-01) stores each operand's index in the
  original list and uses it for the deduplicated body. Operands after a duplicate index past the end, as in
  `get_noc_multicast_addr(x, y0, x, y1, ...)`.
- **Status:** worked around in the vendored tree: `tt-iree-form-expressions` replaces upstream `form-expressions`. The
  upstream fix is llvm-project PR #206001; drop the copy once IREE's LLVM has it.
- **Evidence:** `reports/2026-12-25/d2m-vendor-probe-ko.md` (10-line upstream-only repro).

### L2. Conditional replacement in rollback mode
- **Symptom:** `LLVM ERROR: conditional value replacement is not supported in rollback mode` in 2 spatial matmul lit tests.
- **Cause:** TTIRToD2M's `D2MMatmulBlockToLinalgGeneric` calls `replaceAllUsesExcept`, which newer MLIR rejects in rollback
  mode.
- **Status:** fixed in the vendored tree (efbb8c4): TTIRToD2M converts with `allowPatternRollback = false`. tt-mlir needs the
  same change when it moves its LLVM.

## Performance defects

### P1. Per-generic grid choice adds relayouts
- **Symptom:** an F32 matmul with K above 320 got untilize, scalar reshard, tilize and a DRAM bounce: 10 programs instead of
  5, and 53% of the S2 F32 time.
- **Cause:** GridAnalysis analyzes each generic alone. A producer on the full 10x11 grid and a matmul that caps the cross axis
  at min(10, 11) get different dim alignments (352 vs 320). LowerToLayout then treats them as a non-simple reblock.
- **Status:** open. Filed by the user as tenstorrent/tt-mlir#9399 (2026-11-17). A follow-up comment draft is in
  `reports/2026-11-17/tt-mlir-issue-9399-followup-comment.md`.
- **Evidence:** `reports/2026-11-17/d2m-grid-mismatch-min-ko.md`.

### P2. Matmul stores its output every K block
- **Symptom:** a 2048³ matmul program took 3122 µs.
- **Cause:** the D2M matmul `remote_store`s its output after every K block, and only the last store is read.
- **Status:** fixed on fork branch `d2m-matmul-epilogue-fusion` (`d2m-sink-reduction-epilogue`, option
  `enable-reduction-store-sinking`, off by default): 411 µs. *Upstream candidate.*
- tt-iree's default `--iree-tenstorrent-d2m-pipeline-options` does not turn it on. With it, BERT-base (12 layers) goes from
  24.8 to 19.1 ms with bitwise-identical output, and its matmul programs take half the time
  (`reports/2026-12-26/d2m-profile-ko.md`).

### P3. DMA scheduling by op count
- **Symptom:** the B read and the output write could land on the same data-movement thread and serialize the K pipeline.
- **Cause:** D2MScheduleDMA balances threads by DMA op count, and breaks ties by DenseMap order.
- **Status:** fixed on the same fork branch: each op is weighted by its trip count. It changed none of 49 default builds.

### P4. Fusion gaps
- `tile_typecast` has `D2M_SkipOpEltwiseFusionTrait`, and every IREE bf16 epilogue starts with `truncf`, so nothing fused.
  The fork's `d2m-epilogue-typecast` allows two safe forms (see W10).
- `ttir-erase-inverse-ops` moves the Q/K/V bias adds below reshape/permute, where they cannot fuse.
- `GenericOp::hasMultiUseInputOperand` counts a `remote_load` nested in another generic as an extra user, so the FF2
  residual add cannot fuse.
- **Status:** open.
- **Evidence:** `reports/2026-11-26/matmul-epilogue-fusion-ko.md`.

### P5. Last-dim reductions use few cores
- **Symptom:** each of BERT's two layernorm reductions over 768 for 128 rows takes 24 µs on 4 cores, 1.2 ms per BERT-base run.
- **Cause:** the grid splits only the parallel dim (4 tile rows). The 24-tile reduction dim is not split across cores.
- **Status:** open.
- **Evidence:** `reports/2026-12-26/d2m-profile-ko.md`.

## tt-metal (v0.75)

### M1. Sharded buffer sized from the legacy shard spec
- **Symptom:** 5.7% of `bmm_qk`'s output was inf/NaN, more for higher head numbers.
- **Cause:** D2M DRAM buffers carry both a legacy `ShardSpecBuffer` and a `BufferDistributionSpec`. With both present, tt-metal
  sizes the allocation from the legacy spec, which counts one shard per core, and maps pages with the distribution spec. D2M
  puts several shards on each bank. Each bank got 4096 B instead of 28672 B, and the next buffer overlapped. tt-mlir's ttrt
  does not show this, because it creates every buffer at its compiler address.
- **Status:** worked around in the tt-iree runtime (a91c815): the owning allocation uses the distribution spec alone
  (`CreateDeviceBuffer` in [tt_d2m_dispatch.inc](../runtime/src/iree/hal/drivers/tenstorrent/tt_d2m_dispatch.inc)).
  *Upstream candidate (tt-metal).*

### M2. Device profiler launch cap
- **Symptom:** above 1,000 program launches per core, profile analysis breaks or the device hangs (`tt-smi -r 0`).
- **Status:** avoided: profile large D2M models in chunks.
- **Evidence:** `reports/2026-11-18/d2m-resnet50-ko.md`.

## tt-iree

### T1. HAL map reads and writes the whole allocation
- **Symptom:** D2M host staging took 0.1-2.2 s per input and ~0.25 s per result. A BERT encoder layer took 16.6 s even with
  programs cached.
- **Cause:** `iree_hal_buffer_map_read` reads the whole physical allocation through the slow `detail::ReadFromBuffer`, and
  `map_write` does a read-modify-write of the whole allocation.
- **Status:** avoided (4a0bb51): D2M inputs and results move on the device with a stage program. The HAL map path is still
  slow for anything else that maps buffers.

### T2. Programs rebuilt on every dispatch
- **Symptom:** 16.6 s per BERT encoder layer.
- **Cause:** the first D2M executor created every Program, kernel, CB and DRAM buffer on every dispatch.
- **Status:** fixed (4ab0614, per-export program cache). With device staging and resident constants, BERT-base (12 layers)
  runs in 24.9 ms.

### T3. Device staging moves 64-byte pages
- **Symptom:** stage-in and stage-out programs take 39% of BERT's device time with store sinking on (7.2 of 18.2 ms):
  552 programs per run at 9.5-18.5 GB/s.
- **Cause:** D2M's row-major DRAM buffers have one shard row per page (64 B for a 128x768 bf16 activation, 192 B for a
  768x768 weight). The stage kernel moves one page per NOC transfer, so each core issues dozens of 64-byte transfers and is
  latency-bound.
- **Status:** open. Candidates: coalesce whole HAL pages and shard runs in the stage kernel, or give D2M dispatches a
  boundary layout that needs no staging.

## Tools used for comparison

### R1. tt-mlir runtimes used for comparison
- ttrt's TTMetal runtime recreates Program, kernels and CBs on every submit: 0.9-2.0 ms host time per call. Compare device
  time, not call time, against tt-iree.
- The TTNN runtime's `wait(tensor)` is a no-op without an event. Time with a blocking `to_host` of the output.
- `ttrt perf` leaves PROGRAM_METADATA / CONST_EVAL empty with the tt-metal that tt-mlir pins.
- **Evidence:** `reports/2026-12-09/d2m-vs-tt-iree-ko.md`, `reports/2026-12-10/ttmlir-ttnn-resnet50-ko.md`.
