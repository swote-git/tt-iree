# IREE Dispatch and Workgroup on Tenstorrent

This document covers four things:

- what IREE means by *dispatch* and *workgroup*
- how tt-iree maps them onto Tenstorrent hardware today
- where the two models agree and where they do not
- what that means for the D2M integration

Every claim points to evidence: a source line, a measurement, or a public issue. Where a statement is a design proposal rather than a measured or cited fact, the text says so.

**Baseline**

| Item | Version |
| --- | --- |
| IREE | v3.11.0 (`third_party/iree`, `e4a3b04`) |
| TT-Metal | v0.75.0 (`third_party/tt-metal`, `d9a6881`) |
| tt-iree | `a0c6ca8` |
| Hardware | Blackhole P100A, 11×10 worker grid (12×10 Tensix after harvesting, one column used by fast dispatch) |
| Date | 2026-11-18 |

**Evidence tags**

| Tag | Kind | Where |
| --- | --- | --- |
| `[I#]` | IREE source | paths relative to `third_party/iree/` |
| `[T#]` | tt-iree source | paths relative to the repository root |
| `[X#]` | TT-Metal source, vendor spec or public issue | as given |
| `[M#]` | Measurement | files in [`docs/evidence/dispatch-workgroup/`](evidence/dispatch-workgroup/) |

Line numbers are valid at the commits above.

## Summary

- **An IREE workgroup is a CUDA thread block.**
  - A dispatch runs one grid of workgroups.
  - IREE defines no ordering, co-residency or synchronization between the workgroups of one dispatch. The only cross-workgroup rule is that overlapping output stores are undefined.
  - Workgroup local memory is transient and exclusive to one workgroup.
  - Only barriers order one dispatch against another.
  - Evidence: [I1]–[I8].
- **What maps cleanly onto Tenstorrent:**
  - dispatch → program
  - workgroup → Tensix core
  - workgroup local memory → that core's L1 scratch and CBs
  - serial barrier → command-queue order [M1]
  - concurrent region → sub-devices with a per-program stall group [M3]
- **Fast Tenstorrent kernels sync across cores inside one program** (multicast, halo, reduction) [X1] [M6].
  - IREE does not guarantee that workgroups run together or in any order, so generic workgroup codegen cannot emit that sync.
  - Such kernels are safe only when the backend owns the kernel and its core grid: a Tenstorrent program launches all of its cores together.
- **The workgroup count can carry the core grid only if one dispatch is one program.** D2M currently lowers one dispatch to several programs on different grids [X2].
- **Keeping tensors in L1 between ops is a HAL buffer placement problem, not a workgroup-memory problem.**
  - Workgroup memory ends with the dispatch [I6].
  - tt-iree buffers are DRAM-only today [T5].
  - TTNN writes every ResNet50 op output to L1 [M5].
  - How Stream's single linear slab maps onto per-bank L1 addresses is an open question [I10] [X4] [M7].

## 1. What IREE defines

| ID | Definition | Source |
| --- | --- | --- |
| I1 | A dispatch is "a dispatch of workgroups across a 3-dimensional grid". The body runs once per workgroup, with a unique ID in `[0, count)` along each of X, Y and Z. No order between the invocations is defined. | `compiler/src/iree/compiler/Dialect/Flow/IR/FlowOps.td:89-94` |
| I2 | Seen from outside, a dispatch has value semantics: it consumes tensors and produces new ones. Inside, several workgroups may load the same input region, but "behavior is undefined if multiple workgroups store to the same regions of the output tensors". | `FlowOps.td:96-104` |
| I3 | At the Flow level the workgroup count is not known yet. Flow records only the workload. The target computes the XYZ count later in the export's `workgroup_count` region. One dispatch may be specialized per target and per variant, "differing workgroup sizes, etc". | `FlowOps.td:106-121`; `compiler/src/iree/compiler/Dialect/HAL/IR/HALOps.td:2742-2745` |
| I4 | Workgroup ID, count and size correspond to SPIR-V `WorkgroupId`/`NumWorkgroups`/`WorkgroupSize` and CUDA `blockIdx`/`gridDim`/`blockDim`. Depending on the backend, the size is a SIMT thread count or a parameter of the inner loop nest. | `HALOps.td:3464-3471`, `3481-3489`, `3500-3508` |
| I5 | For device code linked into CPU executables, the docs state it outright: "Tiles may execute in any order and on any thread; performing fine-grained locking within the tile can lead to deadlocks." This is from the section "Dynamically link target-specific device code (CPU only)". It shows the intent; it is not a rule written for every target. | `docs/website/docs/reference/extensions.md:420`, `449-450` |
| I6 | Workgroup local memory has a static part (`workgroup_local_memory` on the export) and an optional dynamic part per dispatch. On the local HAL it "is transient and exclusive to the workgroup". | `HALOps.td:2774`; `runtime/src/iree/hal/command_buffer.h:473-476`; `runtime/src/iree/hal/local/executable_library.h:341-345` |
| I7 | A dispatch "may execute overlapped with any other transfer operation or dispatch made within the same barrier-defined sequence". | `command_buffer.h:915-918` |
| I8 | Stream to HAL conversion: `stream.cmd.execute` and `stream.cmd.serial` get a barrier after every op. `stream.cmd.concurrent` is inlined with no barriers, as one wave. | `compiler/src/iree/compiler/Dialect/HAL/Conversion/StreamToHAL/Patterns.cpp:1180-1209`, `1371-1374`, `1436-1440`, `1449-1460`; `compiler/src/iree/compiler/Dialect/Stream/IR/StreamOps.td:4088-4091`, `4155-4158` |
| I9 | An export can have a `condition` region. If the condition rejects the device or workload, a `fallback` export runs instead. Fallbacks share the layout and workload but may differ in "workgroup size or translation configuration". | `HALOps.td:2747-2753` |
| I10 | `stream.resource.pack` "packs variable-sized slices into a single slab" and returns "their relative offsets in an aliased linear space". | `StreamOps.td:510-521` |
| I11 | Pass order. The Stream pipeline schedules execution and concurrency, allocates, and lays out the packed slices. All of this runs before HAL. The HAL pipeline then configures executables, translates them, converts the host program to HAL, links executables, and serializes them. | `compiler/src/iree/compiler/Dialect/Stream/Transforms/Passes.cpp:293-295`, `333`, `351`; `compiler/src/iree/compiler/Dialect/HAL/Transforms/Passes.cpp:377`, `435`, `469`, `500`, `575` |

Taken together:

- A workgroup is an independent unit of work. IREE promises nothing about when it runs relative to the other workgroups.
- Its local memory lives only while the dispatch runs.
- Barriers are the only ordering between dispatches.
- Code that needs workgroups to run together or to wait for each other is outside the model. It can only be correct if the backend knows something the model does not.

## 2. How tt-iree uses them today

| ID | Fact | Source |
| --- | --- | --- |
| T1 | `MaterializeMatmulWorkgroupCountPass` sets each builtin dispatch's workgroup count to a core grid. The limit is 11×10 on Blackhole and 8×8 on Wormhole. The grid follows the work size: <br>• BF16 SFPU vector kinds split output tiles (`selectNativeScalarGrid`) <br>• max pool and BF16 padded copy split output rows (tiles for tile layout) <br>• native matrix kinds use the output tile counts, capped at the limit <br>• F32 `MATMUL_LIKE`, `CONVOLUTION` and `LINEAR` use divisors of the tile counts, at most 8 <br>• the remaining non-matrix kinds use (1, 1) | `compiler/plugins/target/tenstorrent/TenstorrentTarget.cpp:2088`, `2110-2111`, `2153-2221` |
| T2 | The runtime reads `workgroup_count[0]` as core columns and `[1]` as core rows. It rejects a count larger than the device's compute grid and any `z != 1`. One workgroup is one Tensix core. | `runtime/src/iree/hal/drivers/tenstorrent/tt_native_dispatch.inc:88-95` |
| T3 | Each dispatch creates a new `Program` and enqueues it with `blocking=true`. The other device paths do the same. | `tt_native_dispatch.inc:100`, `263-264`; `tt_device.cc:1149-1150`, `1641-1642`, `2124`, `2328-2329`; `tt_fill.cc:136` |
| T4 | `execution_barrier` is a no-op. This is correct only because of T3: every dispatch finishes before the next one is enqueued. | `runtime/src/iree/hal/drivers/tenstorrent/tt_command_buffer.cc:137-147` |
| T5 | Outside the mock build, every HAL buffer is a TT-Metal DRAM buffer with 2 KiB pages. | `runtime/src/iree/hal/drivers/tenstorrent/tt_buffer.cc:297-318` |
| T6 | tt-iree generates the device kernels from its own dispatch descriptors (`TenstorrentNativeKernels.cpp`). It does not use IREE's per-workgroup body. The workgroup count only chooses the core rectangle. | `compiler/plugins/target/tenstorrent/TenstorrentNativeKernels.cpp` |
| T7 | Some commands run on the host. `UPDATE` and `COPY` transfers and the F32 host dispatches (padded copy, max pool, global sum, scalar divide) map HAL buffers. A map reads or writes the whole allocation with `detail::ReadFromBuffer`/`WriteToBuffer` [X5]. | `tt_device.cc:200-232`, `370-399`, `1359-1390`, `1512`, `1660`, `1713`, `1754`; `tt_buffer.cc:119-200` |
| T8 | The driver answers `hal.device` queries for `core_count_x`, `core_count_y` (the compute grid) and `dram_size`. | `tt_device.cc:3176-3193` |

[compiler-backend.md](compiler-backend.md#core-grid-mapping) has an older "Core Grid Mapping" sketch (a 12×10 limit and a square-grid heuristic). The current behavior is T1–T2.

## 3. TT-Metal command-queue behavior (measured)

The probe is [`cq_probe.cc`](evidence/dispatch-workgroup/cq_probe.cc); its output is in [`cq_probe_output.txt`](evidence/dispatch-workgroup/cq_probe_output.txt).

How it works:

1. One BRISC kernel reads a DRAM counter.
2. It spins for a fixed number of wall-clock cycles.
3. It logs `{counter it saw, its own value}` to its own page.
4. It overwrites the counter with its own value.

If a program ran after the previous one finished, its log shows the previous program's value. All enqueues use `blocking=false`, followed by one `Finish`.

| ID | Question | Result |
| --- | --- | --- |
| M1 | Do non-blocking programs on one CQ stay ordered, even on different cores? | **Yes.** Tested on the same core, on 2 alternating cores and on 8 distinct cores. All 16/16 programs saw the previous program's DRAM write. <br>Setup: 16 programs of 200,000 cycles each (about 148 µs at 1.35 GHz). <br>Cost: 0.67–0.70 ms in enqueue calls (about 40 µs per call), then 1.81–1.87 ms more until `Finish`, i.e. about 10 µs per program on the device beyond the kernel. These figures are for a minimal program (1 core, 1 kernel, 1 CB). Real dispatches (up to 110 cores, 3 kernels, several CBs) are likely to cost more. |
| M2 | Are runtime args captured at enqueue time? | **Yes.** The same `MeshWorkload` was enqueued three times while the first run was still executing. Between enqueues the args were changed, once with `SetRuntimeArgs` and once by writing through the `GetRuntimeArgs` reference. Each run used the args it was enqueued with (slots 40/41/42, values 4000/4100/4200). <br>Not covered: common runtime args and trace replay. |
| M3 | Do programs on different sub-devices overlap? | **Only with a per-program stall group.** The grid was split into x ∈ [0,5) and [5,11). Program A is long and runs on sub-device 0; program B is short and runs on sub-device 1. <br>With the default stall group, B waited for A (n = 2). With `set_sub_device_stall_group({own})` before each enqueue, B ran while A was still running (n = 2). <br>This is a functional check, not a statistic. |

What follows for IREE semantics:

- **Serial barrier.** Command-queue order already gives what [I7]/[I8] need between device programs, so the blocking enqueue in [T3] is not needed for that.
  - Host-executed commands [T7] are different. They access device memory directly, outside the CQ [X5]. The queue must be drained before each of them (see §6).
- **Program cache.** M2 shows that a cached program can safely take new runtime args per dispatch.
- **Host enqueue cost.** About 40 µs per enqueue was hidden here behind 148 µs kernels. D2M's 256×4096×256 BF16 matmul program runs in 27.5 µs [X2], which is shorter than one enqueue call, so host enqueue becomes the limit.
  - TTNN shows the same effect [M8]. Without trace, it spends about 47 µs per op beyond kernel time (7.90 ms per batch vs a 2.29 ms kernel sum over 118 ops, including host I/O). With trace on 2 CQs, that drops to about 1.3 µs per op (2.45 ms).
  - Removing the per-dispatch enqueue (trace replay) matters more than making each enqueue cheaper.
- **Concurrent region.** Real overlap needs a sub-device per dispatch and a stall group that follows the barriers.
  - In ResNet50 batch 1, Stream forms 22 concurrent waves, but only 4 of them hold two dispatches (8 of 58 dispatches). The other 18 pair one dispatch with a fill [M7].
  - The gain from this path is small for that model.

## 4. Concept mapping

| IREE | Tenstorrent | Fits | Does not fit | Evidence |
| --- | --- | --- | --- | --- |
| dispatch | program: kernels, CBs and runtime args on a core range, launched once | Both are one launch whose inputs and outputs are bound buffers | D2M lowers one dispatch to several programs on different grids | I1, T3, X2 |
| workgroup | one Tensix core (SPMD, static launch) | ID and count map directly to core coordinates and grid | No hardware scheduler, so the count cannot exceed the device grid. Fast kernels need cross-core sync, which the model does not guarantee. | I1, I4, T2, X1, M6 |
| workgroup local memory | the core's L1 (CBs, scratch) | Private per core and lives for one launch | Cannot express data that outlives the dispatch | I6, M5 |
| HAL buffer | DRAM buffer, or an L1 buffer that persists across programs | | tt-iree allocates DRAM only and has no L1 buffer, shard spec or placement decision. Stream's linear slab does not map directly onto per-bank L1. | T5, I10, X4, M5 |
| barrier in a serial region | program order on one CQ | Holds across different cores, even with non-blocking enqueue | Host-executed commands bypass the CQ | I7, I8, M1, T7, X5 |
| concurrent region | sub-devices plus a per-program stall group | Programs on different sub-devices overlap | Each dispatch needs a sub-device (core set), and IREE does not know the core layout. Few waves hold more than one dispatch. | I8, M3, M7 |
| `condition` / `fallback` export | per-board grids (P100A 11×10; other boards differ) | One executable can carry a program per grid and pick one at run time. The driver already reports the grid size. | The compiler does not emit condition regions yet | I9, T1, T8 |

## 5. Where the IREE model does not fit

### 5.1 Cross-core communication inside a program

IREE gives workgroups no ordering, co-residency or synchronization guarantees [I1] [I2] [I4]. Its CPU-side documentation warns that tiles run in any order and that fine-grained locking can deadlock [I5]. Generic workgroup codegen therefore cannot emit code in which one workgroup waits for another.

Tenstorrent matmul and conv kernels are fast because cores in one program do exactly that. TTNN's 2D multicast matmul [X1] shows the pattern:

1. Each program creates sender and receiver semaphores.
2. One core in each row reads the in0 block from DRAM.
3. That core waits for its receivers to be ready.
4. It multicasts the block to the rest of the row.

D2M generates the same kind of kernel [M6]. Its matmul program for 256×4096×256 BF16 has two reader kernels. Each reads its operand from DRAM (`async_read`), multicasts it to other cores (`async_write_multicast`), and synchronizes with semaphore waits, multicast semaphore sets and increments.

M4 shows what happens without this cooperation:

- tt-iree's tile-layout matmul has each core read its own A row and B column from DRAM. Nothing is shared.
- On the 256×4096×256 shape, 64 cores each read 512 KiB, which is 32 MiB in total for 4 MiB of unique data.
- The experiment batched 8 K blocks per read barrier ([`tile_reader_batch.patch`](evidence/dispatch-workgroup/tile_reader_batch.patch), 16-page operand CBs).

| Shape (M×K×N) | Read barriers per core | `rd.noc_wait` (critical core) | Matmul program |
| --- | --- | --- | --- |
| 256×256×256 | 8 → 1 | 9.8 → 9.2 µs | 24.4 → 24.7 µs |
| 256×4096×256 | 128 → 16 | 145.1 → 157.5 µs | 181.5 → 184.5 µs |
| 416×256×416 | 32 → 4 | 27.8 → 25.0 µs | 63.9 → 66.5 µs |

Source: [`tile_reader_batch_results.csv`](evidence/dispatch-workgroup/tile_reader_batch_results.csv); 5-run medians. Outputs were bitwise identical, and the patch was not merged.

What the measurements show:

- Eight times more reads in flight did not reduce the wait. The reader is limited by a shared throughput limit, not by latency.
- Aggregate read throughput stays at about 190–215 GB/s:
  - 256×256×256: 2 MiB / 10.5 µs
  - 256×4096×256: 32 MiB / 156.5 µs
- P100A's specified DRAM bandwidth is 448 GB/s [X3], so this is 42–48% of the spec. This device's achievable DRAM bandwidth was not measured. It is therefore open whether the limit is DRAM itself or the access pattern (2 KiB reads, bank spread, NoC).
- D2M's BF16 matmul for the same shape takes 27.5 µs [X2], about 150 GB/s on the 4 MiB of unique data. That fits the multicast reuse seen in M6.

This is still compatible with IREE, in the same way as CUDA cooperative launch:

- A Tenstorrent program launches all of its cores together.
- Cross-core sync inside one program is therefore safe, as long as the **backend** generates the kernel and chooses its grid.
- It breaks only if IREE's workgroup distribution (`TileAndDistributeToWorkgroups` and the related codegen) emits the kernel. That code assumes independent workgroups.

### 5.2 No hardware scheduler

A GPU runs more blocks than it has SMs by scheduling them in waves. Tenstorrent has no such scheduler: a program names its cores statically. The workgroup count is therefore bounded by the compute grid [T2], and the compiler caps it at 11×10 [T1].

### 5.3 One dispatch, several programs

D2M plans layouts per op (`d2m.generic`), and each generic gets its own grid. One IREE-level matmul + ReLU can become several programs:

- tt-mlir#9399 [X2] shows the 256×4096×256 F32-accumulation variant as 13 programs on four grids: 10×8, 8×11, 8×10 and 8×8.
- The BF16 variant uses 5 programs.

A single workgroup count cannot describe that dispatch, so the count carries no grid information there.

### 5.4 Data that outlives a dispatch

Workgroup local memory is transient [I6]. TTNN's ResNet50 nevertheless writes every op output to L1, never to DRAM [M5]:

| TTNN ResNet50, batch 16, BF16/HiFi4, no trace, v0.75.0 | Count |
| --- | ---: |
| Device ops | 118 |
| Output in L1, height-sharded | 86 |
| Output in L1, block-sharded | 23 |
| Output in L1, width-sharded | 3 |
| Output in L1, interleaved | 6 |
| Output in DRAM | 0 |
| `HaloDeviceOperation` | 21 |
| `ReshardDeviceOperation` | 8 |

Source: [`ttnn_resnet50_b16_memory.csv`](evidence/dispatch-workgroup/ttnn_resnet50_b16_memory.csv): one batch from the device profiler. All 15 profiled iterations have the same op list and placements.

The counts depend on the precision configuration. The upstream Blackhole perf test (BFLOAT8_B, LoFi) has 115 ops: 114 sharded outputs, 1 interleaved, 22 Halo and 9 Reshard. It also has no DRAM outputs. This document uses BF16/HiFi4 because it matches tt-iree's BF16 path and the earlier TTNN comparison.

In IREE terms, the TTNN op outputs are the buffers at dispatch boundaries. To match TTNN, tt-iree needs:

- **An L1 memory type for HAL buffers.**
- **An encoding** that carries the shard grid and shard shape.
- **A mapping from Stream's slab to L1 banks.** This is the first decision to make, and it is open.
  - Stream packs every transient of an execute region into one slab at byte offsets in a linear space [I10]. ResNet50 batch 1 uses a single 4,473,856-byte transient slab [M7].
  - TT-Metal's default (lockstep) L1 allocator gives each buffer one address that is reserved in every L1 bank. The size per bank comes from the buffer size and its shard count [X4]. Per-core addresses exist only in the HYBRID allocator mode.
  - It is not decided how a linear slab offset becomes a per-bank address and shard size. Options include one slab per shard grid, or L1 buffers allocated outside the slab.
- **A planner** that decides placement across the dispatches of a command buffer.

tt-iree has none of these today [T5].

## 6. Consequences for the D2M integration

| Question | Answer | Basis |
| --- | --- | --- |
| Should IREE's workgroup distribution generate Tenstorrent kernels? | No. IREE does not guarantee that workgroups run together or in order, so generic workgroup codegen cannot emit the cross-core sync these kernels need. They are safe only when D2M owns the kernel and the grid. | 5.1, I1, I2, X1, M6 |
| Workgroup count: (1,1,1) or the core grid? | (1,1,1) works today. The core grid works only if one dispatch is one program and D2M's grid choice runs during HAL translation, before serialization. The core grid would let the runtime assign sub-devices to concurrent dispatches and make profiler core counts line up. | I3, T1, T2, 5.3, M3 |
| Can the blocking enqueue be dropped? | Yes, between device programs: CQ order meets the barrier semantics. A program cache can reuse programs, since runtime args are captured per enqueue. <br>**Condition:** host-executed commands (`UPDATE`, `COPY`, F32 host dispatches) read and write device memory outside the CQ. The queue must be drained (`Finish`) before each of them, and they finish before later programs are enqueued. | M1, M2, T3, T4, T7, X5 |
| Is non-blocking enough to hide host cost? | No. Enqueue costs about 40 µs per program, longer than short D2M kernels. Trace replay is what removes it, as TTNN's 47 → 1.3 µs per op shows. | M1, M8, X2 |
| How can concurrent regions overlap? | Measured: programs on different sub-devices overlap when each sets its own stall group. **Design proposal (not measured):** give each dispatch of a concurrent wave its own sub-device, and turn each barrier into "stall on the previous wave's sub-devices". Expected gain is small for ResNet50 batch 1 (4 of 22 waves). | I8, M3, M7 |
| In what order must grid choice and L1 placement happen? | Open dependency. Stream assigns slab offsets before HAL starts [I11]. HAL translation is where D2M would pick grids and CB sizes [I11]. An L1 planner needs both. Either the shard grid is chosen before Stream (as an encoding on the tensors), or L1 placement happens outside Stream's slab after translation, for example at link time. | I10, I11, 5.4 |
| Where should "stays in L1" be expressed? | In HAL buffer placement (memory type, encoding, slab-to-bank mapping, planner), not workgroup local memory. | I6, T5, M5, X4 |
| How should different boards be handled? | Use `condition`/`fallback` exports to choose a grid-specific program at run time. The driver already reports the grid [T8]; the compiler side still has to emit the condition regions. | I9, T8 |

## 7. Reproducing the evidence

**Source citations.** Check out the pinned submodules and open the cited lines:

```bash
git -C third_party/iree checkout v3.11.0
git -C third_party/tt-metal checkout v0.75.0
sed -n 89,104p third_party/iree/compiler/src/iree/compiler/Dialect/Flow/IR/FlowOps.td
```

**M1–M3 (CQ probe).** This needs a Blackhole device and a Release build of the tt-metal submodule.

```bash
docs/evidence/dispatch-workgroup/build_cq_probe.sh /tmp/cq-probe
```

**M4 (tile reader batching).**

1. Compile [`matmul_relu_256x4096x256.mlir`](evidence/dispatch-workgroup/matmul_relu_256x4096x256.mlir) with:

   ```
   --iree-hal-target-backends=tenstorrent
   --iree-tenstorrent-native-bf16-use-tensix=true
   --iree-opt-data-tiling
   --iree-tenstorrent-bf16-tile-layout
   ```

2. Profile it with [tools/tt_iree_profile.py](../tools/tt_iree_profile.py):

   ```bash
   python3 tools/tt_iree_profile.py run --output OUT --include-first -- \
     build-profile/third_party/iree/tools/iree-run-module --device=tenstorrent \
     --module=module.vmfb --function=main \
     --input=256x4096xbf16=@a.bin --input=4096x256xbf16=@b.bin
   ```

3. Read the `NCRISC` `rd.noc_wait` and `rd.noc_issue` rows of the `MATMUL` dispatch in `OUT/kernel_phases.csv`.
4. Repeat with `git apply docs/evidence/dispatch-workgroup/tile_reader_batch.patch` (base `a0c6ca8`) and a rebuilt `build-profile`.

Input values do not affect timing. For the other two shapes (256×256×256 and 416×256×416), edit the shapes in the MLIR.

**M5, M8 (TTNN placement and timing).** Run [scripts/benchmark_ttnn_resnet50.py](../scripts/benchmark_ttnn_resnet50.py) with `--precision bf16_hifi4` at batch 16:

- **Timing [M8]:** run without trace, with `--trace --cqs 1`, and with `--trace --cqs 2`.
- **Placement [M5]:** run it once more under the TT-Metal profiler:

  ```bash
  python -m tracy -p -r --check-exit-code --no-runtime-analysis --op-support-count 4096 -o ARTIFACTS \
    scripts/benchmark_ttnn_resnet50.py --golden-dir GOLDEN --tt-metal-root METAL \
    --output-dir OUT --precision bf16_hifi4 --profile-only --warmup 2 --iterations 5
  ```

  From `ops_perf_results_*.csv`, keep the device-op rows (`OP TYPE` = `tt_dnn_device`) of one 118-op iteration, with `OP CODE`, `INPUT_0_MEMORY` and `OUTPUT_0_MEMORY`.

**M6 (D2M multicast).** Compile [`matmul_relu_256x4096x256.ttir.mlir`](evidence/dispatch-workgroup/matmul_relu_256x4096x256.ttir.mlir) with tt-mlir `f9dc1b3e5`:

```bash
ttmlir-opt --ttir-to-ttmetal-pipeline="system-desc-path=<P100A> set-math-fidelity=HiFi4 default-input-memspace=dram default-output-memspace=dram"
```

Then search the matmul program's reader kernels for `async_write_multicast` and the semaphore calls. The relevant lines are in [`d2m_matmul_multicast_excerpt.txt`](evidence/dispatch-workgroup/d2m_matmul_multicast_excerpt.txt).

**M7 (Stream waves).** Dump ResNet50 batch 1 at `--compile-to=stream` and run [`count_stream_waves.py`](evidence/dispatch-workgroup/count_stream_waves.py) on it. The command and the output are in [`resnet50_b1_stream_waves.txt`](evidence/dispatch-workgroup/resnet50_b1_stream_waves.txt).

## References

- [X1] TTNN 2D multicast matmul:
  - semaphores: `third_party/tt-metal/ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_2d_program_factory.cpp:1831-1833`
  - in0 sender wait and multicast: `third_party/tt-metal/ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in0_sender_padding.cpp:189-199`
- [X2] [tenstorrent/tt-mlir#9399](https://github.com/tenstorrent/tt-mlir/issues/9399): the D2M F32-accumulation matmul on Blackhole splits into 13 programs on mismatched grids. It also gives the 27.5 µs BF16 matmul time.
- [X3] [Tenstorrent Blackhole product page](https://tenstorrent.com/hardware/blackhole): p100a, 28 GB GDDR6, 448 GB/s.
- [X4] TT-Metal L1 allocation:
  - default `AllocatorMode::LOCKSTEP`: `third_party/tt-metal/tt_metal/impl/allocator/allocator_types.hpp:49`
  - per-core addresses only in HYBRID mode: `tt_metal/impl/allocator/allocator.cpp:141-163`
  - L1 lockstep path: `allocator.cpp:169-190`
  - one `size_per_bank` allocation at a single address: `tt_metal/impl/allocator/bank_manager.cpp:433-448`
- [X5] TT-Metal host buffer I/O. `WriteToBuffer` and `ReadFromBuffer` go to `WriteToDevice`/`ReadFromDevice`, which write each page with `WriteToDeviceDRAMChannel`/`WriteToDeviceL1` and read it with the cluster's `read_core`, not through a command queue: `third_party/tt-metal/tt_metal/impl/host_api/tt_metal.cpp:664-681`, `706-721`, `748`, `828-845`.
- [Architecture](architecture.md), [HAL driver](hal-driver.md), [Compiler backend](compiler-backend.md), [Tenstorrent hardware](tenstorrent-hardware.md)
