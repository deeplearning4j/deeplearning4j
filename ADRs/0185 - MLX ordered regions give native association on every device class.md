# ADR 0185: MLX ordered regions give native association on every device class

## Status

Accepted (2026-11-18; owner h-mlx-gpu-fold). Extends ADR-0141 (one meta emitter), ADR-0180 (fold order is a lane
property) and ADR-0184 (rows compose primitives). Does not change ADR-0154's reduction identities or ADR-0182's NaN and
tie rules.

Amended 2026-11-19: the bounded loop is a region on every device class (the staged host loop on
MLX's CPU backend; the CPU-class table no longer supplies BOUNDED_LOOP to a native region), the affine scan
(cumprod_bp, cumprod_bp_scan) is the fourth region, every region reports its size through DSP diagnostics, and the
device class is one authority read per slot's stream (decision 5a).

Amended 2026-11-19: the lane sets MLX's one numeric knob, `MLX_ENABLE_TF32`, from `Environment.mlxTf32Enabled()`
(default off) before MLX's first evaluation and proves the process holds the reading (decision 7).

Amended 2026-11-25 (INC-831c): every value pass the lane admits in a non-trivial host order folds whole.
`canFoldOrderedWhole` / `foldOrderedWhole` (KernelTemplates.h's `LaneFoldsOrderedWhole`) take every pass whose slots
are SUM, PROD, MAX or MIN (extras, a MAX / MIN start away from the identity, NaN-first) and, in a lane tree, MOMENTS, in
both host orders: the contiguous chunks `{1, 1, 1, chunks}` (the equal chunks are the rows of one reshape, so the node
count depends on neither the extent nor the chunk count) and a row kernel's lane tree `{lanes, group, 1, 0}` (two
reshaped lane blocks folded along their rows, then the central `foldTrees`). A chunked MAX / MIN is the one sequential
fold from the start (the strict compare and the lower partial keep a tie and the first NaN), so it is folded as that.
Only ONLINE_SOFTMAX keeps the central leaf-per-element fold (decision 1). A position carrier (FIRST_MATCH / LAST_MATCH,
the long counts), or a last-on-tie / none-unless-positive index pick, in a non-trivial order still needs POSITIONS,
which the lane rejects, so it is declined and runs natively; no such pass reaches an MLX fold.

Amended 2026-11-25 (order-free index picks): a program whose every pass is a first-extreme index pick (ARGMAX / ARGMIN
and their magnitude forms, `indexPickIsFirstExtreme`) folds on MLX in the TRIVIAL order. ADR-0182's pick -- the first
NaN, then the strictly greater (smaller) value, then the lowest index, the same rule on CPU and CUDA -- is a total
order, so native's threadRange chunks, lane tree or block grid all keep the element the whole slice's first-extreme
pick keeps, and reduceKept's argmax / argmin (first occurrence; every NaN keyed above every value; +0 and -0 one key)
is that pick. The decision lives in ONE place: `dispatchFoldOrder` (RowDispatchStages.cpp) returns the trivial order
for such a program when `LaneTableTraits::foldsOrderFreeIndexWhole` holds, which `KernelLane::derivedTraits` derives
from `kernel_templates::LaneFoldsOrderedWhole` (KernelLaneTables.h) and the census mirrors as
`LANE_FOLDS_ORDER_FREE_INDEX_WHOLE`. Admission (admitPasses / admitGeometry), emission (runPasses), the per-call
REDUCE_EXPANDED and FOLD_ORDER_CHUNKED_FOR_CALL facts and the census planner (plannerTraitsOf) all read that one order,
so the index pass is the emitted REDUCE's first-extreme pick and asks no POSITIONS. Only MLX declares the fact: a
global change to `nativeCpuReduceOrder` was rejected, because it would move every lane onto its library argmax, and a
lane whose library argmax lacks NaN-first would then decline rows it admits today through the exact expanded fold.
MlxCentralFoldOrderParityTest#mlxWholeArrayArgMaxAndArgMinKeepTheLowestTieAndTheFirstNaNAcrossChunks pins it: FLOAT,
DOUBLE, HALF and BFLOAT16, counts 2047 (trivial), 2048, 8197 (remainder chunk) and 2^20, a tie, a -0.0 / +0.0 tie
and a first NaN in a later chunk than the first extreme; native eager must pick the expected position and the row
pinned to MLX must return it.

Exactness, per order (the INC-831c invariant: the whole fold computes the very operation sequence the central template
it replaces declares, so it is bit-identical to it, and through it to native):

- Contiguous chunks, SUM / PROD. Chunk t of c is `ThreadsHelper::threadRange(0, count, 1, t, c)`: chunks 0 .. c-2 hold
  `per = count / c` positions each, chunk c-1 the rest. `presentedChunkedPass` folds each chunk from the pass's start
  one element at a time, in index order, then merges the partials left to right from partial 0. The whole fold builds
  the same sequence: the first `(c-1) * per` positions reshaped to `[c-1, per]`, the start prepended to each row, each
  row folded unseeded by the ordered region (one IEEE operation per element in index order, decision 1); the tail
  chunk the same; the c partials concatenated in chunk order and folded unseeded. `per == 0` gives every leading chunk
  the start, as an empty chunk keeps it. Admission already refuses a SUM / PROD start away from the identity under
  this order, so the start is the identity, as native's partials start.
- Contiguous chunks, MAX / MIN. The step keeps the accumulator unless the element strictly beats it (`sdMax(m, acc)`,
  or ADR-0182's NaN-first update), and the merge keeps the lower partial unless the upper strictly beats it (or is the
  first NaN). A fold that keeps the earlier operand on every tie is the first extreme of the sequence, and splitting
  the sequence into contiguous chunks merged lower-first preserves which operand is earliest, so the chunked fold
  equals the one sequential fold of `[start, x0, x1, ...]`. reduceKept computes that first extreme. Its order key
  ties +0 with -0, so the earliest zero keeps its sign, and it returns the element's own bits. Every value MAX / MIN
  row (reduce_max / reduce_min / reduce_amax / reduce_amin / reduce_norm_max) decodes NaN-first (ReduceContract.cpp's
  `pass.nanFirst = decoded.selectIdiom`; ADR-0182, INC-513f). The first NaN wins with its exact bits on FLOAT32 /
  FLOAT64, and with the canonical NaN on the narrow types, whatever chunk it sits in, because reduceKept's key
  orders every NaN above every value and returns the earliest one's element. A pass that is not NaN-first is never a
  value MAX / MIN row: it is a Jaccard-style extra or a predicate row. Its update is the central `reduceUpdate`'s own
  `sdMax(m, acc)` / `sdMin(m, acc)`, under which a NaN element never beats the accumulator. That is the native
  operation the central template declares for such a pass, not a lane mode. A NaN element therefore acts exactly as a
  copy of the start, and it is replaced by the start before the pick, which reproduces that update and nothing
  else.
- Lane tree `{lanes, group}`. `expandedPass` gives lane j of W = min(lanes, presented extent) positions j, j+W, ...
  below the count, folded in order from the start; a lane past the count keeps the start; `foldTrees` then merges the
  W partials. The whole fold forms exactly those lane sequences: lanes [0, rest) as rows of `[rest, full+1]`, lanes
  [rest, W) as rows of `[W-rest, full]`, both cut from one `[full, W]` reshape and transposed, with the start prepended.
  It folds each row by the rule above for its monoid (Welford from the zero state for MOMENTS, mlxregion::orderedMoments
  being the same step graph), and it hands the W partials to the same central `foldTrees`.

MlxCentralFoldOrderParityTest pins every case bit-exactly against native eager, for FLOAT, DOUBLE, HALF and BFLOAT16:
- MAX and MIN whose extreme is a -0.0 / +0.0 tie split across chunks, at counts 2047 (trivial order), 2048 (two
  chunks) and 8197 (a remainder chunk);
- MAX and MIN with a NaN in a late chunk;
- MAX and MIN with two different quiet-NaN payloads (FLOAT, DOUBLE): the first, a negative NaN, in the first chunk or
  in a later chunk, and the second near the end. The test asserts native eager returns the first NaN's exact bits
  (INC-513f) and MLX returns native's bits; every comparison is by raw bits;
- 2^20-element SUM, MAX and MIN on FLOAT and DOUBLE, which the per-element frontier could not build;
- the existing SUM / PROD chunk cases;
- the rms_norm / l2_normalize / skip_rms_norm lane-tree row lengths 1, 31, 255, 256, 257 and 1000, which cover
  lanes past the count and a remainder.

## Context

Native folds a floating SUM or PROD, a prefix scan, and the bounded series and continued-fraction loops of the
incomplete gamma functions one element at a time, rounding every step to nearest. The MLX lane has to reproduce that
association on whichever device the process runs. MLX fixes its default device once per process, and the lane's tables
are built from it, so a process is either a CPU class or a GPU class (Metal on Apple silicon, MLX's CUDA backend
elsewhere).

- On MLX's CPU backend `mx::cumsum` and `mx::cumprod` fold one element at a time (`backend/cpu/scan.cpp`), so the last
  position of a scan is the native fold.
- On a GPU stream no MLX primitive is specified to fold in index order. Metal's simd-group prefix scan and the CUDA
  backend's cooperative-groups scan regroup the line. The lane therefore declared `supplyAssociationSensitiveFolds` on
  a GPU class, and every floating SUM, PROD and prefix scan went back to a native region and split the segment.
- A BOUNDED_LOOP (igamma and igammac, the vision-embedding merge's prefix count) was unrolled into the lazy graph, one
  copy of the body per round masked by the element's continue flag, up to the loop's cap (2000 for igamma). The result
  is exact and the graph is cap times body nodes.
- `MlxTrigPrimitives::fma`, the fused multiply-add the shared sin/cos composition asks for, was `add(mul(x, y), z)`: two
  roundings where `ExprOp::FMA`'s contract names one.

## Decision

### 1. One region API

`MlxKernelRegion.h` (`sd::graph::mlxregion`) holds the four serial regions and the fused multiply-add: `orderedFold`,
`orderedScan`, `orderedAffineScan`, `boundedLoop` (with its admission predicate `loopRegionDecline`) and
`fusedMultiplyAdd`. A region's body is the CENTRAL graph, never a lane-private formula: `reduceStepOf` for a fold,
`scanProgramOfMonoid` for a scan, `scanProgramOfAffine`'s `combineB` for the affine recurrence, the loop's own
standalone `ExprLoopBody` for a bounded loop.

The lane calls the API from `reduceKept`, `foldOrderedWhole` (a pass in a non-trivial host order: the equal chunks of
native's `threadRange` as the rows of one reshape, each folded from the start, then one unseeded fold over the chunk
partials, native's linear merge; or a lane tree's two lane blocks folded along their rows), `sequentialScanAxis`,
`sequentialAffineScanAxis` (cumprod_bp and cumprod_bp_scan's S[k] = a[k] * S[k-1] + b[k], the multiply rounded before
the add) and `kexprBoundedLoop`. It declares no `supplyAssociationSensitiveFolds` on any device: its fold is native's
order, the exact path ADR-0180 calls `NATIVE_ORDER`, and floating SUM, PROD and the scans are IMPLEMENTED in the lane's
own table.

Every region reports what it built through DSP diagnostics (category JIT, no printf): one `mlx.region kind=<fold|scan|
affine_scan|bounded_loop> strategy=<...> extent=<n> nodes=<n> stages=<n>` event per emission, where `nodes` counts the
MLX array nodes reachable from the emission's results down to the leaves it was handed. The count is taken only when the
category is on and is a function of the emission alone, so a test reads the size of what a region built without a
debugger.

### 2. The strategy is a function of the stream's device and the extent

| Strategy | When | Realization |
|---|---|---|
| UNROLL | a fold or scan extent, or a loop cap, of at most `kUnrollBound` (16), on every device | one MLX node per step; each node is one IEEE operation, so the association is the graph's own |
| HOST_SCAN | a longer fold or scan on MLX's CPU backend | `mx::cumsum` / `mx::cumprod`; one identity is padded in front (behind, when reversed) so a seeded fold is (identity op x0) op x1 ..., as native's. The affine recurrence has no MLX primitive: it is one custom `mx::Primitive` whose CPU evaluation walks each dense line serially, the multiply and the add separate statements (every C/C++ compile is `-ffp-contract=off`, so none fuses) |
| HOST_STAGED | a loop longer than `kUnrollBound` on MLX's CPU backend | stages of `kUnrollBound` rounds; the end of each stage is realized by the host (`LoopRegion::realize`, the lane's `tensorizedRealize`), which lets MLX drop the rounds that produced the carried values, and the host stops as soon as no element is active (no round after that changes a value: a stopped element keeps its own) |
| DEVICE_KERNEL | a longer fold, scan, affine scan or loop on a GPU stream | `mx::fast::cuda_kernel` / `mx::fast::metal_kernel`, one thread per slice, line or element |

A fold or scan never depends on an admission decision: every strategy is exact, so a row the lane admits is the row it
builds on every device. A loop is a region on every device class: the same `boundedLoop`, the same admission predicate,
the strategy a function of the stream and the cap. The graph a region holds is one step per round up to the bound, then
one primitive, one launch or one stage, whatever the extent, the cap or the element count (the affine scan used to hold
three statements per position of the scanned axis on every class).

### 3. The kernel text is the printed central graph

- The printer covers the nodes the step graphs and loop bodies are made of: arithmetic, negate, absolute value,
  comparisons, AND / OR / NOT, SELECT, constants and the leaves INPUT, LOOP_CARRIED, OUTPUT_COORD and INPUT_GATHER. An
  integer scope adds the bitwise operations and the shifts and drops the division. A node scoped to a compute type of
  its own is not printable.
- A kernel is named `sdr_<tag>_<hash of dialect header and source>` (MLX caches a compiled kernel by name). Extents are
  read from an int64 `dims` input, so the text does not depend on a shape. Groups are 64 threads wide.
- CUDA: nvrtc contracts a multiply and an add into one fused instruction by default, so every add, subtract, multiply and
  divide is spelled as its round-to-nearest intrinsic (`__fadd_rn`, `__fsub_rn`, `__fmul_rn`, `__fdiv_rn` and the double
  forms), which no contraction reaches. The fused multiply-add is `__fmaf_rn` / `__fma_rn`.
- Metal: `#pragma METAL fp contract(off)`, `metal::fma` for the fused multiply-add, and float comparisons decided on the
  ordered storage bits, because Metal's comparisons flush subnormals (a NaN is unordered in every one).
- Integer scope (int64): wraparound arithmetic through unsigned operands, the bitwise operations, and the shifts with
  `composeIntegerShift`'s count rule (a count of 64 or more gives 0 for a left shift and the sign fill for a right
  shift). Integer division is not printed.

### 4. The bounded-loop kernel

One thread per element of the iteration space: the output extent when the body reads a coordinate, otherwise the
broadcast of the carried values. The carried values live in registers. Each round prints the body, commits its next
values, and leaves the loop when the element's own continue flag is false or the cap is reached, so the result is the
committed state of the last executed round, exactly the masked unroll's, in a node count that does not depend on the cap.
A gather reads the lane's tensor inputs through their own extents.

### 5. Admission

`MlxComputeScope::admit` asks `loopRegionDecline(body, cap, scope, integral, host)` on EVERY class, and the region builds
through the same predicate. On a CPU stream the answer is always "admitted": the staged host loop builds any body the
lane's walk builds, at any cap. On a GPU stream a loop of more than `kUnrollBound` rounds is admitted only when its scope
is float32, float64 or int64 and its body prints; any other such loop is a PRIMITIVE_ADMISSION decline naming the reason,
and is never unrolled. What only a built loop holds (a gathered input's element type, an initial value's element type)
is checked when the region is built and fails loudly there. Neither class's table supplies BOUNDED_LOOP, IGAMMA or
IGAMMAC to a native region.

### 5a. One device authority, a class per slot

`MlxKernelRegion.cpp` is the ONE reader of `mx::default_device()`: `processDevice()` reads it on first use and keeps it,
and three accessors answer from that one read -- `mlxregion::processDeviceIsHost()` (the class),
`mlxregion::processDeviceOrdinal()` (the ordinal `MlxGraphBackend`'s `mlxStreamForCurrentDevice` starts from) and
`mlxregion::processDefaultStream()` (the default stream of that device, which the emission probe builds a GPU-class
profile on). No other file of the lane calls `mx::default_device()`, so the class, the ordinal and the stream are always
one device's, even if MLX's default device is changed after the first read. The table construction (the exact libm
leaves of the CPU class against the portable compositions of a GPU class, the loop mappings, the declared
transcendental evaluator), the stream selection in `MlxGraphBackend` (`mlxStreamForDevice`), the backend label and the
registered device profile all read the class, so a stream a slot runs on is of the class its tables were built for;
there is no second table per device name.

The class that decides a SLOT is the class of the stream that slot runs on, never a process-wide read at the point of
use: `MlxGraphBackend` builds the slot's `DeviceProfile` from the stream it chose (`hostMemory` is that stream's class),
`bindTypes` copies it into `MlxExprLane::hostClass` (the class a per-node decision such as loop admission reads),
`emitMlxKernelExprSlot` declines, with a named reason, a slot whose profile class differs from the class of the stream
it is emitted on, and the emission probe builds on the stream of the profile's class. `processDeviceIsHost()` is
therefore only the default a stream selection starts from; a slot given the other class's stream is admitted and
emitted for that class.

A profile that restricts neither engine nor device (`DeviceProfile::unrestricted()`: a default-constructed profile, a
host lane or an offline sample) names no device and states no class; its `hostMemory` is false only because nothing set
it. It takes the class of the process: `profileIsHostClass` (`MlxKernelExprLane.cpp`) answers `processDeviceIsHost()`
for it and `hostMemory` for every other profile, in `bindTypes` and in the emission probe alike, so on a CPU-class
process it is admitted for the class it is emitted for (a loop body the CPU class runs is admitted at any cap), and the
emission decline above does not judge it. Every profile a backend or the census presents names its engine and device:
`buildMlxDeviceProfile` builds the registered devices (`mlx:CPU:<n>`, `mlx:CUDA:<n>`, `mlx:Metal:<n>`) and the
canonical samples (`mlx:apple-m`, `mlx:cpu`) carry the engine and a device id, so each states its own class.

The emission probe builds a host-class profile on MLX's CPU stream, which every build has, and any other profile on the
process's default stream. A GPU-class profile probed in a process whose default device is the CPU (the `mlx:apple-m`
sample on a CPU-only build) therefore builds on a CPU stream and does not reach the DEVICE_KERNEL strategy: the probe
cannot prove the device strategy there, and the evidence the census holds for it is the printer check the probe shares
with admission (`loopRegionDecline`). The device strategies run on MLX-CUDA or Metal hardware.

What a per-slot class cannot change is a choice made when the table is built: the central registry holds ONE lane table
per engine, so the libm leaves versus the portable compositions and the transcendental evaluator follow the process's
class. A process that mixed a CPU-stream slot with GPU-stream slots would need the registry to hold one table per class;
that is a central change this decision does not make.

The catalog reports the class as `ENGINE_TRANSCENDENTAL_EVALUATOR mlx MLX_DEVICE` (a GPU class) or `EXACT` (the CPU
backend), which is what the tests read.

The libm-backed unary ops a CPU-class table evaluates through the exact libm leaf rather than an MLX primitive are the
central predicate's (`kernelspec::exprMathFunction`) minus the ops the lane maps to an MLX primitive that is libm on that
class (MLX's CPU kernels forward those to `std::<fn>`, the call native's libm makes): sin, cos, exp, erf and erfc, whose
MLX CPU kernels (sincos, Cephes exp, PyTorch-vec256 erf) are not glibc. The set is derived, never spelled in the lane.

### 6. The fused multiply-add

`MlxTrigPrimitives::fma` is `fusedMultiplyAdd`: on a CPU stream a primitive whose CPU evaluation is `std::fma` (single
rounding); on a GPU stream an elementwise kernel with the device's fused instruction. Explicit `ExprOp::FMA` nodes keep
their central composition.

### 7. Process numerics: TF32 is off unless the user opts in

ADR-0184 decision 5 has a translation set every numeric knob its vendor exposes. MLX exposes one, the environment
variable `MLX_ENABLE_TF32` (`mlx/utils.h`, `env::enable_tf32`). MLX reads it once per process, at the first float32 GEMM
it evaluates, keeps it in a function-local static, and defaults it ON. On the CUDA backend ON runs a float32 GEMM,
grouped GEMM and convolution with `CUBLAS_COMPUTE_32F_FAST_TF32`; on the Metal backend it sends float32 matmul,
quantized matmul and scaled-dot-product attention down the tensor-op path. MLX's CPU backend (cblas) has no TF32. MLX
takes no per-call precision argument, so the variable is the only handle.

- **The option.** `DspConfig::mlxTf32Enabled()` is the user's explicit opt-in, and it mirrors `cublasTf32Enabled`: default
  false, env `ND4J_MLX_TF32`, Java `Environment.mlxTf32Enabled()` / `setMlxTf32Enabled(boolean)`, property constant
  `ND4JSystemProperties.MLX_TF32`. It decides no admission, so it is not a DispatchEpoch input.
- **Where it is applied.** `mlxnumerics::ensureConfigured(stream)` (`MlxNumerics.cpp`) runs inside `mlxStreamForDevice`,
  the one place `MlxGraphBackend` decides a stream. Every MLX graph the lane builds is evaluated on such a stream
  (`isAvailable`, `compileSegment`, `executeSegment`; the lane's one `mx::matmul` is `tokenContract`), so the call
  precedes the first evaluation of any of them. The device-profile registration at library load only enumerates
  devices and evaluates nothing, and MLX reads the variable only in its GEMM, convolution, quantized-matmul and
  attention evaluations. The first call sets `MLX_ENABLE_TF32` to `1` or `0` from the option with
  `setenv(..., overwrite = 0)`: a value the user already put in the process environment stands, because it is an
  explicit statement about MLX made before MLX read it. One verbose-level line reports what was chosen.
- **A process that cannot honour the request fails loudly.** `mlxTf32Enabled = true` next to `MLX_ENABLE_TF32=0` in the
  environment is a `NumericsError` naming both, never a silent pick. MLX exposes no accessor a shared build can rely
  on (`env::enable_tf32` is an inline over `env::get_var`, which MLX's hidden-visibility build does not export), so the
  first call also evaluates one float32 matmul whose partial sums are all exact: `left = 1 + 2^-12`, `right = 1`,
  both [128, 128]. Every prefix sum has at most 20 significant bits, so any correct float32 GEMM returns
  `128 + 2^-5 = 128.03125` in any summation order, and a GEMM that reads TF32 operands returns `128.0`. When TF32 is
  not requested and the result differs, MLX was already latched ON (or runs a reduced-precision contraction), and the
  call raises `NumericsError` naming `MLX_ENABLE_TF32`; every later call raises it again. After a successful first
  call, an option changed to a value MLX can no longer take up is refused the same way, so the process never runs
  with a value MLX no longer reads. `isAvailable` lets the error through instead of reporting MLX unavailable.

Under the opt-in the user has chosen TF32 operands for MLX's GPU GEMMs: the default-off tests skip, and the contraction
tests keep comparing the lane through the declared vendor-contraction bound (`MatmulContractionBound`).

## Consequences

- Segments no longer split at a floating SUM, PROD or prefix scan on a GPU class, and MLX folds in native order on every
  device. ADR-0180's permission has nothing to decide for MLX.
- The fused multiply-add step of the shared sin and cos composition rounds once on every device.
- A kernel pays JIT compilation the first time its text is seen in a process (nvrtc on CUDA, the Metal compiler on
  Apple silicon). The text does not depend on an extent or a cap, so a kernel is compiled once per body, element type and
  iteration rank, and the by-name cache serves every later use.
- Metal has no float64. The region kernels print float for a float32 scope and double for a float64 scope, so a Metal
  process must reach them with float32 values; legalizing a DOUBLE-scope program on that device is the device lowering's
  decision (ADR-0184), not this region's. The igamma family computes in a DOUBLE scope on a GPU class and is exercised on
  MLX-CUDA.
- The vision-embedding merge's loop (an int64 scope that builds the full-width token id with a shift and an or) runs as
  a kernel beyond 16 positions on a GPU class and in host stages on MLX's CPU backend, and its gathers must read
  integer inputs.
- cumprod_bp and cumprod_bp_scan hold a number of nodes that does not depend on the scanned extent on every class
  (extent 4096 as one host primitive or one kernel launch), with native's serial association.
- Outside this decision: floating MAX, MIN and MOMENTS (ADR-0182 and the device legalization own their rules), and
  integer division in a loop body (declined at admission on a GPU stream).

## Validation

`MlxOrderedRegionParityTest` (platform-tests):

- the lane's table IMPLEMENTS floating reduce_sum, reduce_prod, cumsum and cumprod for FLOAT and DOUBLE on the device
  class the process runs, and admits the igamma pair through the loop region on every class;
- folds, scans (every axis, exclusive, reverse), signed-zero and non-finite patterns, and the chunked whole-array fold at
  extents that straddle the unroll bound, bit for bit against helpers-off native and against a sequential reference
  computed in Java at the dtype's own width;
- softmax, reduce_sum and rms_norm, bit-exact against native for a trivial reduction order;
- sin, cos and lgamma through the declared transcendental bound, igamma and igammac through the loop region on every
  class, exp, erf and erfc through the exact libm leaves of the CPU class, and a graph holding a DOUBLE slot next to a
  FLOAT slot, every pinned segment compiled by the lane with no native supplier inside;
- the vision-embedding merge with a target id above 2^53 over 5 to 40 positions (on every class, with no native
  supplier), and on a CPU class the staged host loop's own report: the strategy, the stages run (`ceil((seq - 1) / 16)`:
  the early exit) and a node count that does not grow with the cap.

`MlxTf32OffByDefaultTest` (platform-tests) pins the [128, 128] float32 fixture of decision 7 to the MLX lane and
requires every element to be the exact float32 product (128.03125), reads `Environment.mlxTf32Enabled()` back as false,
and shows on any host, with a TF32 operand model, that the fixture separates the TF32 reading (128.0) from float32. The
TF32 reading exists only on a TF32-capable GPU class (MLX-CUDA on Ampere and newer, the Metal tensor-op path); on MLX's
CPU backend the pinned case passes with TF32 on or off, and a process latched ON is caught by the lane's own probe at
its first stream.

`MlxScanBpAndOrderLaneParityTest` runs cumprod_bp and cumprod_bp_scan at extents 16, 17 and 4096, plain and exclusive +
reverse, bit for bit against native, and reads each region's size back from the lane's `mlx.region` event: the bound
extent unrolls, the longer ones do not, and extent 4096 holds exactly the nodes extent 17 holds, at most 32.

The cases run wherever the MLX lane is available; on MLX's CPU backend they reach the unrolled, host-scan and
host-staged realizations. The custom kernels run only on MLX-CUDA or Metal hardware. `MlxElementwiseReduceNormLaneTest`
and `SpecialMathLaneParityTest` state the same device-class conditions. A CPU-stream reroute of a single DOUBLE slot
next to GPU-stream slots, which this decision makes per-slot, can only be exercised on a host with a GPU class and a
backend that reroutes. The suite's mixed-graph case (`mlxDoubleAndFloatSlotsOfOneGraphMatchNativeOnTheProcessClass`)
shows a DOUBLE slot and a FLOAT slot of one graph matching native on the process class, because `mlxStreamForDevice`
hands every slot a stream of that one class.

The class a slot's profile states (`MlxExprLane::hostClass`) is held by two checks. `MlxOrderedRegionParityTest` reads
the profiles the catalog evaluates the MLX lane under (`COVERAGE_LANE_PROFILES mlx` in the inventory report): the
canonical samples `mlx:apple-m` and `mlx:cpu` and the registered devices, each a profile that names its device, and the
registered device is `mlx:CPU:<n>` exactly on a CPU-class process, so the class a slot's profile carries is the class of
the process it runs on. `MlxDeviceClassSourceContractTest` (`source-lint`, any host) pins the rule in the sources:
`profileIsHostClass` answers `processDeviceIsHost()` for an unrestricted profile and `hostMemory` for a named one,
`bindTypes` and `probeEmission` take the class from it, `MlxExprLane::hostClass` is assigned nowhere else, and
`mx::default_device()` is called in `MlxKernelRegion.cpp` alone, once. The admission of a loop longer than the unroll
bound with an integer-division body under an unrestricted profile, and the emission reject of a slot handed the other
class's stream, are presented to the lane by no entry point of the artifact: `findDeviceProfile` never returns an
unrestricted stand-in and the census builds only named profiles, the `BOUNDED_LOOP` builders (the igamma pair, the
vision-embedding merge, the transient elementwise row) have no integer division in a body, and `mlxStreamForDevice`
hands every slot the stream of the process's class.
