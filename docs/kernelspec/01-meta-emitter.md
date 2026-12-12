# KernelSpec developer reference: The meta emitter, the op table and the expression DSL

This file is detail for [ADR 0141](../../ADRs/0141%20-%20KernelSpec%20IR%20and%20lowering.md). The ADR states
the model and the main decisions. This file holds the rules, contracts, named types, per-case decisions,
implementation state and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code
cites those ADRs by number and anchor (`ADR-0184 decision 5`); a heading here carries the anchor text
literally, and the [index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git
history: `git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0141 | One Meta Emitter | Proposed (2026-10-15). |
| ADR-0113 | Single-Source Op Definition and System-Wide Source Collapse | Proposed |
| ADR-0116 | Kernel Expression DSL for the Emitter Lane | Accepted — P0 in progress (2026-10-10). |

## One Meta Emitter (ADR-0141)

**Former status:** Proposed (2026-10-15); amended by ADR-0184 and ADR-0191; supersedes ADR-0137 §1.6, §3 and §7 decision 3, and ADR-0138 P3.1–P3.6.

Each compiled backend owned its own op table, per-op emitter and plan logic, so elementwise math was implemented about nine times and `canFuseSegment` twelve times. The decision: the op table, the meta emitter (the only interpreter of op programs) and the plan layer exist once. A backend supplies only token tables, `TargetInfo` and runtime mechanics, and no backend owns a translator.

**Amendments.** ADR-0184 (2026-11-18, user ruling) withdraws member-by-member admission of delegation ranges. A delegation backend is the vendor's op list plus automatic translation; lowering owns vendor fusion and devices; rows are compositions over primitives; the primitive seal binds lowering lanes only. ADR-0191 (2026-11-24, user ruling) makes caching one artifact layer: one disk store with per-key eviction, one residency LRU, one compile pool, one segment key and one generic `GraphBackend`. An engine implements only compile, load/unload/launch, optional replay recording, its key and its layout.

**Kept.** ADR-0136's preservation and performance contracts (§C, §D), including the D.5 bar (byte-identical Triton IR, or exact parity plus the 250-token sweep); ADR-0139's plan lifecycle and buffer ownership; ADR-0137 §7 decision 2 (build-time legalization), now generated from the op table and token tables; ADR-0116's KernelExpr domain-specific language (DSL) as the scalar tier.

### 1. Three things exist exactly once (ADR-0141 §1)

1. **The op table:** one row per op, holding its definition and emission program.
2. **The meta emitter:** one walk per program tier; the only code that interprets an op's program.
3. **The plan layer:** admission, segmentation, scheduling, binding refresh, replay policy, caching and multi-device placement.

A backend contributes token tables (each shared token mapped to a backend construct, sent to the shared expansion, or rejected, with dtype and capability predicates), `TargetInfo` (capabilities, limits, replay class) and runtime mechanics (compiling an artifact, binding arguments, launching, the replay handle). No backend file may hold a table or switch keyed by op name, descriptor hash or legacy tuple. Lane statements receive token nodes, never slots or op identities. `KernelSpecCatalogConsistencyTest` enforces this with a source scan of the files that implement `GraphBackend`.

### 2. The op table (ADR-0141 §2)

`KernelSpecRegistry` becomes the op table. A row is a "MetaOp".

- **Identity keys:** canonical descriptor hash, legacy `(family, opNum)` tuples, fused codes and descriptor aliases. The legacy identity catalog moves from `VulkanLegacyOpCatalog` into this table. Names are diagnostic metadata only.
- **Contract:** dtype signatures with compute rule; scalar, tArg, iArg and bArg schema; op-local traits (`addTraits` stays the trait authority); output shape rule. Structural ops carry a contract struct: matmul (`TritonMatmulContract`, generalised), attention (`AttentionContract`, per ADR-0136 C.6), view recipe, and reduction axes and order.
- **Program:** one emission definition, a small graph of tensor tokens. Scalar math inside those tokens is an `ExprGraph`.

`KernelCategory` grows into the full tensor-token set and replaces `TritonOpCategory`. `OpCategoryTable.h` is deleted. A slot's category is the top token of its op's program.

### 3. Tokens, in three tiers (ADR-0141 §3)

**Scalar tokens** are `ExprOp`, extended with integral compute (wrapping add, sub and mul; truncating division; C remainder), `XOR`, shifts, `CAST(type)`, `IS_NAN`/`IS_INF`, and floor division and modulus as shared compositions. Contraction and libm/libdevice choice stay lane statements, because they mirror the platform compiler (nvcc for CUDA lanes, the host compiler for CPU lanes). Bit-exactness is therefore defined per platform.

**Tensor tokens** are the op program nodes; a graph-API backend consumes them directly:

- `MAP` (`ExprGraph` body, broadcast rule) replaces UNARY, BINARY, TERNARY, COMPARISON, LOGICAL, IDENTITY and CAST.
- `REDUCE` (init, combine and finalize `ExprGraph`s; axes; accumulation type and order) replaces REDUCTION.
- `CONTRACT` (matmul contract, epilogue `MAP`) replaces MATMUL.
- `LAYOUT` (view recipe) replaces SHAPE_MANIPULATION.
- `CONCAT`, `SPLIT`, `GATHER`, `SCATTER`, `SCAN`, `PAD` and `TILE` (index contract) replace DATA_MOVEMENT.
- `FILL`, `IOTA` and `RNG` (value and seed contract, ADR-0126) replace CONSTANT_GENERATION.
- Composites such as `SOFTMAX`, `LAYER_NORM`, `RMS_NORM`, `ATTENTION`, `ROPE`, `CONV`, `POOL` and `GATED_MLP` each have one contract struct and one shared expansion into the tokens above.

Accumulation order is part of the definition: serial, the native block tree (ADR-0136 A.11), or pairwise. Ordered-reduction correctness (ADR-0136 A.8) therefore holds on every lane that emits the token.

**Kernel tokens** are consumed by kernel-generating backends (Triton, Vulkan, CPU-MLIR, NVRTC, PTX, Hexagon): `ITER_SPACE`, `OFFSET` (view-safe logical coordinates through each operand's strides), masked `LOAD` and `STORE`, `LOOP`, `BLOCK_REDUCE`, `DOT_TILE`, `BARRIER`, `SCRATCH` and `ARG`. Each tensor token has exactly one template written against these tokens, and no backend writes its own. A lane's `Value` decides how a template materialises: a block tile (Triton), a per-invocation scalar (Vulkan, NVRTC, PTX, CPU-MLIR), or a whole tensor node (graph lanes).

**Constant generation (#265).** Admission and emission resolve the same `describe*Contract` against the full plan wiring, including eager execution's single-invocation plan. Integer literals must not round through double. A singleton `lin_space` assigns `start` directly, because `start + step*0` is wrong for negative zero and for NaN or infinite steps. Empty outputs stay device no-ops, not native execution substitutions.

### 4. Lane token tables (ADR-0141 §4)

`ExprLaneTable<Lane>` generalises to `LaneTable<Lane>` with three sections. Every token is assigned exactly once per section: EMIT (a lane statement), EXPAND (the shared expansion or template) or REJECT (with a reason). Sealing fails if any token is unassigned, so a new token fails every lane until each one decides.

- Graph lanes (StableHLO, OpenVINO, oneDNN Graph, NNAPI, MLX, ACL) declare the tensor and scalar sections. Kernel lanes declare all three, EXPAND tensor tokens by default, and EMIT a tensor token only for a backend primitive with an identical contract.
- A lane may EMIT a composite only to a backend-native primitive, for example OpenVINO `ScaledDotProductAttention` or MLX `fast::scaled_dot_product_attention`. Vendor delegation is metadata routing in the KernelLane registration, not a per-op adapter, a procedural pattern or a second op registry.
- A hand-written kernel that implements a composite in a kernel lane is a migration-period exception. Each one is listed in §6 with its deletion gate.

**Legality** of an op on a lane is its program, expanded to the lane's declared level, checked against the lane table and the `TargetInfo` dtype and capability predicates. `metaAdmit(slot, lane)` computes it. ADR-0136 C.7 survives as a separate per-lane policy: "can compile" is legality; "should compile" is lane scope policy, for example decode-time matmul staying out of Triton.

**Central routing (2026-10-26).** `KernelLane::mappings` owns `ProgramApiMapping` data. A mapping selects a central semantic region, declares `TRANSLATE` or `DELEGATE`, names a versioned API entry point, and projects operands, results and typed attributes. It names the ABI revision, the equivalent region, projections and numerical and device constraints, and it never redefines the region's equations. An empty `DeviceProfile::apis` grants no API, including on an offline sample. `resolveProgramMapping` requires a complete operand and result permutation. `ResolvedProgramCall::fingerprint` covers shape, stride, order, storage, quantization, numerical policy, API revision, mapping and device capabilities, and backend artifact caches must include `DispatchKernel::programFingerprint`.

**Projections.** Bare canonical contraction is `CONTRACT/1`, with explicit axes, association and rounding, and exact result descriptors. Non-derivative scan is `PREFIX_SCAN/1`. `FILL/1` and `SCALAR_FILL/1` remain. Missing projections return named declines, never emitted coverage.

**Whole-space lanes.** Whole-tensor lane types declare `static constexpr bool wholeSpace = true`, checked by `LaneWholeSpace<Lane>` against `traits.wholeSpace`. Whole lanes never supply throwing row, index, leader, position or scratch shims. Real SSA scratch (StableHLO) is not such a shim.

### 5. The shared plan layer (ADR-0141 §5)

- **Admission:** `GraphBackend::canFuseSegment` becomes one non-virtual base: range checks, `metaAdmit` per slot, then the lane's scope policy. The twelve copies are deleted.
- **Segmentation and lowering:** segmentation reads token classes from the op table, and `GraphAnalysisUtils::profileSegment` is the only profiler. `executeSegmentWithGpuGraph` and `executeSegmentWithGraphBackend` merge into one GRAPH_BACKEND cascade.
- **Platform hooks:** one portable translation unit. A platform supplies only the multi-device primitives at `NativeDynamicShapePlan.h:4568-4650` and the `DspDeviceDispatch` device, stream and event API.
- **Drift recovery:** one `BindingTable` (ADR-0139) with ARG_REFRESH, BYTE_COPY, REBUILD and BACKEND_HANDLE. Triton's generation-counter refresh is the reference (ADR-0136 C.1–C.3). A lane declares its replay class in `TargetInfo` and does not re-implement refresh.
- **Caching:** one segment cache key, including segment-internal dtypes. Only Triton hashes them today; the shared `computeSegmentShapeKey` hashes boundary dtypes only, a latent stale-hit hazard for every other backend.
- **Multi-device:** placement (`NativeSlot::targetDeviceId`) and migration (`NativeDynamicShapePlan_multidevice.cpp`) are already shared. The peer-access decision, now in eight places, becomes one policy: peer devices use async/direct allocation, non-peer devices use `cudaMallocManaged`, and both are candidates in the same failover loop (AGENTS.md). Segment device selection becomes one function, replacing four copies.

**Implementation state:** The elementwise slice is built on one walk (`kernelspec::emitExpr`), one admission (`admitKernelExpr`) and a sealed per-backend `ExprLaneTable`. Triton is bit-exact with native CUDA on 176/176 cases (`TritonKernelExprLaneParityTest`, 2026-10-15). StableHLO and Vulkan run lanes on the same walk. Central routing is in source but not qualified. At the time of writing, no ADR-0137, ADR-0138 or ADR-0139 type existed in code.

**Open work:** region projections and backend API mappings for the other families; ABI enumeration; artifact-key integration; compile and execute qualification; scan derivatives, collectives, window and contraction DAGs, and remaining family routes; `wholeSpace` on the six whole-tensor lane types, which their owners must update; numerical and performance qualification of the source changes, since syntax checks prove neither equivalence nor performance.

**Rejected alternatives:** N translators per backend (ADR-0137 §1.6); a whole-op `MATMUL/1` ABI callback; a per-op function pointer or second registry for delegation; native substitution after a mapped-call failure; a seven-kind admission whitelist; Triton keeping `buildOpTable` admission and reference-lane status (ADR-0137 §3).

### Migration gates (ADR-0141 §6)
Each phase deletes code only after its gate passes: a per-lane, per-op bit-exact parity suite
(`TritonKernelExprLaneParityTest` generalised to every lane); for Triton, ADR-0136 D.5 (byte-identical
TTIR, or exact parity plus the 250-token sweep), whose oracle for previously wrong hand emitters is the
*fixed* output; and the AGENTS.md DSP regression gate. The plan layer (P) runs beside the emitter phases
under the same gates.

### M0 one op table (ADR-0141 M0)
One row per canonical op, keyed by identity, carries its top token; `metaCategory(slot)` replaces every
name lookup. It deletes `OpCategoryTable.h`, `tritonOpAliasTable`, the CPU name sets, `jitOpCategory`, the
Hexagon whitelist, the OpenVINO mappable set, the NNAPI name chain, the StableHLO structural catalog and the
duplicated `profileSegment`. `buildOpTable` and `mlxOpKey` keep only their emission token role until M1
replaces their lanes.
- Triton's `buildOpTable` category wins where it has a row; otherwise the `OpCategoryTable` entry is kept.
  `broadcast_to` and `stop_gradient` are IDENTITY; `argmax`, `argmin` and `reduce_norm_max` are REDUCTION.
- A legacy tuple that runs a canonical op's kernel is a checked alias via `addLegacyDescriptorAlias`
  (`REDUCE_SAME` Sum/Max/Min/Prod, `REDUCE_FLOAT` Mean/Norm1/Norm2/NormMax, `TRANSFORM_BOOL` Not to
  `boolean_not`). The wrapper must state the target's category trait, so legacy `Not` declares
  `OP_TRAIT_LOGICAL`. Other legacy tuples (SCALAR, SCALAR_BOOL, `LogSigmoid`, `Expm1`, `CopyPws`) keep rows.
- Categories are op-local: the op's own `addTraits` states them. The catalog cross-check reports
  `CATEGORY_TRAIT_MISSING`; a disagreement is fixed in the op, not the table.
- Semantics beat precedent: `where_np` is DATA_MOVEMENT, not TERNARY. Its old `arith.select` and NNAPI
  SELECT lowerings fit none of its forms and are deleted.
- IDENTITY and CAST forward the input named by `metaForwardedInput(row)`. NVRTC and PTX had returned
  input 0 for every IDENTITY op. A legacy SCALAR row binds its scalar from tArg 0; `metaReadCount`
  subtracts that input.
- Admission is row, category and entry (`isMlxMappable` requires all three). No category admits an op
  alone, and an emitter branch that only returns "not lowered" is deleted.

Recorded state: `TritonOpMapping` carries no category, and `getOpCategory` and `OpCategoryTable.h` are
deleted. Every section emitter reads `metaCategory`. CPU-MLIR, OpenVINO, NNAPI, NVRTC, PTX, Hexagon and
StableHLO admit through `metaCategory` plus their own entries.

### M1 scalar tier complete (ADR-0141 M1)
Delivers integral compute, the missing scalar tokens and lanes for CPU-MLIR, NVRTC, PTX, MLX, OpenVINO,
oneDNN Graph, NNAPI and Hexagon. It deletes every per-backend elementwise emitter, among them the Triton
category emitters, `NvrtcEagerMath`, the PTX op emitters, `KernelExprMlirEmitter` and the Vulkan
unary/binary callbacks.

#### Integral tier
- An `INTEGRAL` signature computes in its inputs' one shared integer type. `KernelSpec::validate` admits
  only ops with `exprOpHasIntegralMeaning`; a float signature may not reach an integer-only op.
- The scalar tier adds `BIT_AND`, `BIT_OR`, `BIT_XOR`, `BIT_NOT`, `SHL` and `SHR`. Shift counts of
  `bits(T)` or more are undefined in C; the tokens give 0, or the sign fill for a signed `SHR`.
- `DIV` is C's truncating quotient: `x / 0` is 0 and `MIN / -1` wraps. `mod` thereby becomes C's `%`.
- Triton, Vulkan and StableHLO reject the six bitwise and shift tokens until they gain an integral lane.
- Still undescribed over integers: `IsInf`, `IsFinite`, `Sign`, `Pow`, `square`, `clipbyvalue`, `floordiv`,
  `floormod`, `truncatediv`, `truncatemod`. `FMOD` keeps a float meaning until a row computes C's `%`.

#### Derivatives and parity
- Each derivative is one equation over the forward input, bound by both the legacy strict row and the
  backprop row, which multiplies the incoming gradient by it.
- `expEquation` caps half-precision `exp` at 65504, as native does. `expm1Equation` (`Expm1`, `elu`,
  `selu`) has the same cap; `elu_bp` binds `expEquation`.
- A lane must match the functor, not a platform helper. A helper that differs is a defect in the helper
  and is not admitted; every body matches its functor in F32, F16 and BF16.

#### tanh
`sd_tanh` returned 0 for tiny `x` and lost thousands of ULP near 0 to cancellation. It is now `p_tanh`:
`tanhf` for 16- and 32-bit storage, `tanh` for double. `sdTanh` is the `TANH` token rounded to storage.

#### oneDNN Graph and backend admission
oneDNN `Maximum` and `Minimum` return their second operand on a NaN or a tie. `oneDnnSlotHasOrderedSelectInputRisk`
demotes such a slot to a `NativeSlotRegion` supply before lane mapping when that operand is produced by
another slot in the island (ADR-0141 §7.3). The post-`get_partitions()` check is a hard invariant
(`THROW_EXCEPTION`). NVRTC admits all 44 `LaneOp`s of `TritonKernelExprLaneParityTest`; PTX admits 26 and
declines the 18 that route through rejected `ExprOp`s, which fall back to native. Libm names are spelled
once, in `kernelspec::exprMathFunction`.

### M2 MAP template (ADR-0141 M2)
Delivers one view-safe broadcast/strided MAP template over kernel tokens. It deletes the skeletons duplicated
between Triton `buildModule` and `buildSectionedModule`, the NVRTC/PTX skeletons and the CPU flat-memref
skeleton. The source records no status for M2 in this part.

### M3 REDUCE and NORMALIZATION (ADR-0141 M3)
Delivers a REDUCE template with order, and SOFTMAX, LAYER_NORM and RMS_NORM expansions (the `rms_norm` tree
is a standing fixture). It deletes the Triton reduction and normalization arms, Vulkan `ReduceNDToSpirv` and
the norm patterns, and the CPU, MLX and OpenVINO reductions.
- A reduction is a REDUCE program of (monoid, start, map, finalize) passes. `ReduceContract` decodes it once
  per lane. An axes input that is not a graph constant or frozen-constant output keeps the slot native.
- A normalization is a REDUCE token plus an epilogue (`NormProgram`, decoded by `NormContract` in
  `graph/kernelspec/NormContract.{h,cpp}`). `SOFTMAX` and `LOG_SOFTMAX` state `softmaxnumerics::boundedRow`.
  `skip_rms_norm`, `batchnorm` and `lrn` have no expansion yet.
- Closed 2026-10-24: no compiled lane has its own softmax or norm body. Triton, OpenVINO, ACL, MLX and NNAPI
  lower NORMALIZATION through `emitKernelExprNorm`; NVRTC generates from `NormProgram`; Vulkan routes through
  `kernelExprNormHandler`.
- CPU `fused_layer_norm` and `rms_norm` fold in double; CPU `layer_norm` F32 and CUDA `layer_norm.cu` fold in
  f32. A compensated mean is not adopted yet.

### M4 CONTRACT and Triton reduce geometry (ADR-0141 M4)
Delivers a CONTRACT template with epilogue, with SERIAL_FMA order as a definition. It deletes Triton
`emitMatmulKernel` and `emitPerElementMatmul`, the Vulkan GEMM emitter and `MLIREngine` matmul.
REDUCTION sizes `numWarps` and `blockSize` from the reduced input length through `resolveReduceBlock`, not
the output length. The old output-keyed sizing, plus a one-warp degrade of full-axis reductions, stalled the
JIT for over 10 minutes on a FLOAT16 SUM over 4097 elements. The fix adds `maxReducedLen` to
`selectTileConfig`. It is written, not built or tested.

### M5 data movement, constants and ORDER contract (ADR-0141 M5)
Delivers LAYOUT, CONCAT, SPLIT, GATHER, SCATTER, SCAN, ORDER, FILL, IOTA and RNG. It deletes the Triton
sections, Vulkan `DataMovementToSpirv` and general-stage planners, and the duplicated MLX, OpenVINO and
MLIREngine chains. `OrderContract.h` decodes `legacy_sort`, `top_k` and `in_top_k` once per lane. ORDER has
no map/combine program: the comparator is the op, and each lane reproduces the native compare-exchange
schedule (`BitonicNetwork.h`).

### M6 composites and ATTENTION contract (ADR-0141 M6)
Delivers ATTENTION, ROPE, CONV, POOL and GATED_MLP expansions over `AttentionContract` and the other contracts.
It deletes the Triton attention kernels (~2,950 lines), Vulkan `StructuredComputeToSpirv` and the conv paths.
`AttentionContract` (`graph/kernelspec/AttentionContract.{h,cpp}`) states: query head `h` reads KV head
`h / (H / kvH)`; causal masking is right-aligned, so query row `r` sits at key `r + max(seqK - seqQ, 0)`; a
window keeps the last `window` keys; a row with no key outputs zeros; the bias is additive. MLX emits
`fast::scaled_dot_product_attention` and rejects the KV-cache form. Native `sliding_window_attention` ignored
its window; that native bug is fixed in the op, with the contract as oracle.

### P plan layer, parallel from M0
Delivers base `canFuseSegment`, one policy type, one cascade, portable hooks, one device selector,
`BindingTable`, one cache key and consolidated peer policy. It deletes the copies listed in §5 of the source,
which this part does not reproduce.

**Implementation state:** M0 is done for Triton and MLX; other lanes admit through `metaCategory`. MLX
implements the M1 derivatives, M3 and M6. The integral tier, the NVRTC and PTX lanes and the Triton reduce
change are written but not built or run. The OpenVINO lane compiles but is not wired.

**Open work:** wire the OpenVINO lane into `buildIsland` in `OpenVinoGraphBackend.cpp` and delete the chains
it replaces. Write the oneDNN Graph `emitOneDnnKernelExprSlot` body and its `OneDnnGraphBackend.cpp` wiring;
three API facts are unconfirmed (`GreaterEqual` output encoding, `Round` tie-breaking, `TypeCast` float-to-int
rounding). NNAPI and Hexagon lanes are untouched. Unverified: cuDNN softmax non-finite rows and ARM Compute
`log_softmax`. Expansions for `skip_rms_norm`, `batchnorm` and `lrn` are missing.

**Rejected alternatives:** oneDNN helpers that differ from their functor; `SINH`/`COSH` via `Exp` (not proven
bit-exact); oneDNN Graph emission of `SIN` through `ATAN2`, `ERF`/`ERFC`, `ASINH`/`ACOSH`/`ATANH`,
`EXPM1`/`LOG1P` and the bitwise and shift ops, which the lane rejects; a compensated mean for f32 norms.

### ORDER tie order and index width

An EXPAND lane sorts on `(key, originalIndex)`, so tied keys keep their order on every lane.
An EMIT lane keeps its own native tie order. Sort lengths are `LongType`; no backend narrows a
sort index to 32 bits. CPU-MLIR EMIT consumes the shared ORDER rows. An admitted build or JIT
failure throws through `MlirCpuGraphBackend::failAdmitted`; there is no native fallback.

### 7.1 and 7.2 Backend coverage

Every op gets a row that states its math. Each backend is a translation of that row, and its
hand-written copy is deleted once the translation is in place. Ops whose row has no body (no
KernelSpec math), such as CONTRACT, ATTENTION, LAYOUT, CONV/POOL and RNG, are hand-written by every
backend that lowers them.

### 7.3 Translation gaps (ADR-0141 §7.3)

- **Placement:** every MAP lane reads and stores through `planKernelExprMap` and the one
  `MapTemplates.h` program. `isDeclarableClipByValueSlot` must move onto the row.
- **Multi-output:** only `swish_mul_bp` has one. Its output 1 is a REDUCE, so four lanes reject it.
  The fix is one shared expansion.
- **ABI:** Triton computes in FLOAT32 and DOUBLE only; CPU-MLIR and PTX/NVRTC bind every buffer as
  f32. The fix is typed buffer binding per lane.
- **Hexagon** is an adapter. It emits no kernel and returns CPU-MLIR's module. A strict AOT domain
  rejects any binding other than the one its artifact was imported for.
- **OpenVINO** CPU plugin fuses a Divide or Subtract with a constant left operand into post-ops,
  which broke rms_norm. The lane presents such a constant as `Select(isnan(b), a, a)`.
- **Vocabularies:** a token with no vendor op is REJECT per token. oneDNN Graph has none left.
- **Supplied ops** (`ExprLaneTable::supply(op)`) run as one `NativeSlotRegion` node
  (`graph/NativeSlotRegion.h`). `nativeSlotRegionRejection` is the only admission.
- **Caller memory:** an engine must never write caller-owned input memory. OpenVINO refuses such a
  copy-back (`overlapsCallerOwnedInput`) with `fail(...)`.
- **Multi-output REDUCE** (`reduceOutputRows`, e.g. `moments`): each output resolves through its
  member row, and members are never fused. Vulkan declines these by design.
- **Receipts:** only direct artifact delivery or captured replay publishes an emitted receipt.
  `nd4j.dsp.frozenConstantFolding` (default on) seals constant-only segments, which never dispatch.

**Implementation state:** Partially implemented. Elementwise rows are emitted from KernelSpec on
Triton, OpenVINO and oneDNN Graph; Vulkan, MLX and the no-row ops are still hand-written.

**Open work:** typed buffer binding per lane; a compile-time binding key in Hexagon artifact names
(needs a CACHE_ABI bump); Vulkan multi-output REDUCE; MLX supply of FMOD, EXP, ERF and ERFC; row
signatures for `clipbyvalue` and the predicate rows.

**Rejected alternatives:** a per-op copy in any lane; native fallback after admission; a Vulkan
multi-fold `gpu.launch` without a verified shared-memory proof.

### Reduce association order (ADR-0141 §3)

`reduceAssociationSensitive` and `reduceMonoidAssociationSensitive` (`ReduceContract.h`/`.cpp`) are the one
shared predicate: true only for a SUM/PROD pass with a floating accumulator, because floating add and mul are
not associative under rounding. Bounded integers are never sensitive. OpenVINO routes sensitive SUM/PROD to
native supply, and MLX declines them. OpenVINO widens narrow-integer SUM/PROD to 32 bits so it wraps like native
instead of saturating. It declines DOUBLE and wide-integer accumulators at admission
(`openVinoReduceGeometryNativeReason`), so admission and build agree.

### CONTRACT parity and compile audit

CONTRACT rows are held to `|native - compiled| <= 2 γ_K |α| Σ|x||y| + 4u (|α| Σ|x||y| + Σ|addend|) + floor`,
with `γ_K = K u / (1 - K u)`, defined once in `MatmulContractionBound`; NaN and infinity get no tolerance.
The K-sum is +0-seeded for every K, and the K == 1 bypass in `emitContract` is removed. Native supply is
required only where `matmulArgumentsReason` declines. Every lane's `compileSegment` must reset
`getLastCompilationAudit()` at entry, because `GraphBackendResolver` copies a stale audit into empty segments.

### Structural kind selects lowering (ADR-0141 M0)

The row, not the op name, selects a structural lowering: `structuralKind(row, opHash) == StructuralOpKind::Conv3d`.
The op is registered as `conv3dnew`, so the old name check emitted no node.

### mergemax fold

The fold seeds at input 0; a later operand displaces the accumulator when `operand > acc` or the accumulator is
NaN, so ties keep the earlier input. `ExprOp::TYPE_LIMIT` is deleted outright, since the old
`-DataTypeUtils::max<T>()` seed was not an identity.

### Lowering is for primitives only (ADR-0141 M5)

A lane implements or rejects only the scalar ExprOps, the tensor tokens `READ`, `OFFSET`, `TAKE`, `BROADCAST`,
`WIDEN`, `NARROW`, `SELECT`, `FILL`, `STORE`, `REDUCE`, `CONTRACT`, and backend specifics. An op is never a
primitive: gather is a program over `OFFSET` and `TAKE`. Passes may EMIT a composite as one native primitive
with identical semantics (§4) but never author op math. `MIN`/`MAX` are shared compositions
(`composeMinTernary`/`composeMaxTernary`); no lane defines a max.

**Implementation state:** implemented as the source records it; the ARGMAX/ARGMIN and wide-integer MAX/MIN
admission checks are not build-verified.

**Open work:** a shared "may be dynamic" predicate for ARGMAX/ARGMIN transitive triggers. Min/max still stated
outside the composition in Vulkan (`emitSdOrderedPick`, `emitNanPropagatingMinMax`, `maxTupleCombine`) and in
scatter combiners (`CpuScatterProgram.cpp`).

**Rejected alternatives:** ACL reductions through the shared predicate (unverified; ACL's NaN and accumulation
concerns are wider); declining all floating accumulators over wide-integer input regardless of monoid (wrongly
declines `reduce_mean(INT32)`).

### Attention softmax is one template
- `kernelspec/OnlineSoftmaxTemplates.h` holds the attention softmax once, as `template <typename Lane>` code over
  lane primitives: `constant`, `negativeInfinity`, the arithmetic primitives, `softmaxExp`, `greater`, `equal`,
  `logicalOr` and `select`. A lane supplies nothing else.
- Native CPU and CUDA, native softmax backwards, Triton and Vulkan consume it. A lane keeps only orchestration:
  tiling, reduction order, loads, stores and barriers.
- `softmaxExp` matches native: Vulkan `flashExp` is unclamped for f32 and `emitSdExp` (±88 clamp) for f64.
- Masked scores use `softmaxMaskedScore` (-inf), never `-FLT_MAX`, so a fully masked row outputs zeros as native does.
- Normalization before P@V follows `kernelspec::attentionNormalizeBeforePv`; only HALF defers the reciprocal.

### Row softmax and distillation
- `RowSoftmaxTemplates.h` and `DistillationKlTemplates.h` hold softmax, log_softmax and `distillation_kl_loss(_grad)`.
- A non-finite or all-masked row follows the softmax op, and the sum is floored at 1e-6.

### Token programs
- `kernelspec/TokenPrograms.h` holds `emitTokenSampleProgram`, `emitTokenFilterProgram` and `admitTokenProgram`.
  The last returns the first token a lane cannot state.
- `TokenGate` is OFF, ON or RUNTIME. Drivers hold no math. NVRTC/PTX decline every token row.

### Normalization, matmul and reduction rows
- `NormProgram::paramOutputs` states the parameter gradients of `layer_norm_bp` and `fused_layer_norm_bp`.
- `tensormmul` and `xw_plus_b` run the shared `MatmulProgram`. `fused_attention_projection` is a MATMUL row.
- `reduce_sum_bp`, `reduce_mean_bp` and `reduce_norm1_bp` place gradO by `KernelOperandAlignment::REDUCED_AXES`.
  Broadcast gradients are MAP folds.

### Header changes in M0 (ADR-0141 M0)
- Changes to `KernelSpec.h`, and removing `OpCategoryTable.h` from `SegmentAnalysisTypes.h`, trigger one full
  native rebuild.

### Backends supply primitives, never a program
- Primitives are a device, allocation, copy, launch schedule, storage ABI, RNG engine or vendor entry point.
  The stage list, addressing, fold order and conversions are central.
- An inadmissible token is a REJECT with a reason, and the slot runs as a native gap. There is no fallback.
- Supersedes: ADR-0135 `RecipeImpl` per-op emitter functions.

### Partial migrations (w6-attn-fwd, w6-loss-train)
- `AttentionTemplates.h` owns attention launch coordinates, GQA grouping and the causal predicate. The QK/PV
  stage program and recipe deletion remain.
- `OptimizerUpdaterContract.h` owns the per-position updater program. The loss and training migration remains.

**Implementation state:** The rules above are implemented. Some pieces are syntax-checked only, and no Vulkan
test has run since the layer-norm fixes. Attention addressing and the updater are partial.

**Open work:** native `decoder_masked_mha`, `paged_attention`, `mla_attention`, `shared_kv_attention`,
`moe_routing` and `kv_cache_quantize` still restate softmax. Accelerate `softmax_bp` needs a macOS compile.
Vulkan's INT8 clamp still uses `arith.maximumf/minimumf`. NVRTC/PTX need a SIMT TensorLaneTable. Triton
penalties need a counts workspace binding. A tensor-valued axes operand (input 2) declines on every lane.
`where`, `unique`, `listdiff` and `vision_embedding_merge` need scan-addressed movement.

**Rejected alternatives:** a per-op emitter function per target; a native fallback after admission.

### Scatter position programs (w6-kv, partial)

`ScatterUpdateTemplates.h` and `ScatterIndexTemplates.h` own the scatter per-position programs (duplicate fold,
storage rounding, seed, store). An accumulating in-place output must never serve as the seed's scratch.
KV_CACHE_UPDATE, KV_SCATTER, KV_SCATTER_DYNAMIC and VISION_EMBEDDING_MERGE still use Vulkan recipes.

### Map output and shifted reads (w6-fold, partial)

`MapTemplates.h` owns `storeKernelExprMapResults` and `emitKernelExprMapDriver`; a lane supplies only one result's
storage binding. Output-binding failures after admission must throw, never decline to native.
`bindKernelExprMapShiftedReads` owns shifted-use enumeration and bound-input FILL.

### Random generation contract (w6-rng-sampler, partial)

`RandomGenerationContract.h` owns the Philox relative-draw bridge, integer uniform bounds and dropout noise-index
projection. `jitIsRandomSlot` and `bindJitRandom` read the same `describeRandomGenerationProgram` result, so
admission and build cannot disagree. Stochastic `fused_bias_dropout_residual` (training, p>0) is covered on NVRTC
and PTX. GENERAL_SHUFFLE owns `legacy_shuffle`'s slot program, not `random_shuffle`'s permutation.

### PERMUTATION on compiled lanes (final rule)

PERMUTATION runs on NVRTC, PTX, Triton, Vulkan and native eager, each driving the shared
`kernelspec/PermutationTemplates.h` templates. Per-level passes are sequential same-stream launches. The scratch
index buffer is lane-owned, never in `NativeDynamicShapePlan.*`. The RNG advance is `PermutationPlan::steps()`,
not `nElements`.
Supersedes: the rule that PERMUTATION declines or throws on Triton, NVRTC and PTX.
CHOICE is admitted and buildable on Triton, NVRTC and PTX.
Supersedes: the statement that CHOICE and PERMUTATION throw identically on every lane.

### Convolution, pooling, resize, attention and contraction (partial)

`ConvolutionTemplates.h` owns gather, padding, ordered fold and narrowing (HALF and BFLOAT16 accumulate in
FLOAT32). `PoolingTemplates.h` owns the window scan and reversed-tap gradients; `ResizeTemplates.h` owns
coordinate mapping. `MatmulBackwardProgram` owns gradient contraction order. `quantized_matmul` is an ordinary
`mmul(A,B,C,1,0)`; packed-weight dequantization stays weight-only (ADR-0123). `AttentionTemplates.h` applies the
scale to the completed QK dot product. A causal bound alone is not a sliding window: keys at or below
`queryPosition - window` must also be excluded.

**Implementation state:** PERMUTATION implemented on NVRTC, PTX, Triton and Vulkan; other programs partial. No
runtime parity claimed; validation was syntax and static audit only.

**Open work:** Scatter position binding for Vulkan and Triton axis/ND scatter. Map positional fold on CPU/Triton
launch schedules; streamed CHUNK and LOOP/tree tokens on NVRTC/PTX. RNG: GENERAL_SHUFFLE migration and recipe
retirement. Convolution stage lists and the Vulkan CONVOLUTION planner. Pooling and resize: `TritonWindowProgram.inc`
unconnected. Attention backward: no Vulkan or Triton consumer; GRID bias-gradient folds and mixed-storage legacy
matmul are incomplete and must not become native fallbacks. Attention forward: six Vulkan recipe families, legacy
DPA, full v2 cache ABI. Contraction: EINSUM's Vulkan catalog contract.

**Rejected alternatives:** zero-seeding every scatter destination (it changed negative zero); pre-scaling Q (it
changes rounding and can overflow); a shared `Lane::loop()` for PERMUTATION iota and gather (serializes CUDA,
repeats work per CPU thread); positional folds through the non-staged map overload.

### Norm and layout stages are central

`normStagesOf` owns each norm stage's role, work and fold order. Vulkan supplies only storage, loops, scalar
tokens and launch scheduling; a Vulkan-only layer_norm_bp stage must not be reintroduced. NVRTC/PTX convert
through the lane storage ABI, never by casting sd_half/sd_bf16 or with PTX `cvt` on `b16`.
`LayoutStageTemplates.h` owns output-coordinate decomposition and source selection for Vulkan and NVRTC/PTX.

### Scan and order share one sequence

CPU-MLIR, Triton, NVRTC/PTX and the Vulkan gradient carrier instantiate one streamed scan sequence.
`scanCoordinatesOf` owns the mixed-radix address walk. The cumprod gradient materializes its product and
reversed scan, then divides by the input. Division at zero stays IEEE division (NaN included), never a
lane-local guard. The live scan stage is `ScanStageHooks.h`; `ScanSequence.h` was deleted as unused.
`OrderTemplates.h::emitOrderProgram` owns the GPU order pass list and top-k selection.

### Compaction is one staged program

`CompactionTemplates.h` owns Where/where_np, unique/unique_with_counts, listdiff and in_top_k. A row declares a
`CompactionKind`; no lane selects a program by op name. Native semantics are kept, including first-occurrence
unique order, NaN handling and top-k lower-index tie breaks.

### KV_CACHE_UPDATE contract

`KvCachePositionTemplates.h` states the contract once. `admitKvCacheUpdate` takes plain shape and dtype facts
and declines on extent mismatch. `emitKvCacheUpdateCopy<Lane>` loads both values and selects by the window
predicate; it never branches on data. KV_SCATTER, KV_SCATTER_DYNAMIC and VISION_EMBEDDING_MERGE still use
hand-written Vulkan recipes.

### Triton and JIT admission

Every normalization row needs `.reduceBlock(...)` unless `suppliedMoments=true`, because `nativeOrderOf` throws
on an empty block. Unsigned REDUCTION slots are no longer routed to native. Libm wrappers are spliced after
`.address_size 64`, before `.visible .entry`. A rank-1 or empty MATMUL operand declines at admission, not at bind.

### Loss BROADCAST dLdw is a segmented fold

Under `LossWeightsShape::BROADCAST`, the `dLdw` output of each loss `_grad` row sums over each weights
segment. Declining the whole slot was the bug, because position-at-a-time lanes never present that value
whole.

- `admitLossBroadcastSegmentFold`/`emitLossBroadcastSegmentFold` (`KernelTemplates.h`) serve every lane.
  The broadcast axes must be a trailing run.
- Each lane adds only the outer per-segment loop and its addressing. The inner reduction is shared.
- `lossGradBroadcastWeightsCpuMlir`/`Triton`/`Vulkan` replace the decline tests. Each requires its lane to
  run and match native bit for bit.

**Implementation state:** Written. The loss fold is syntax-checked (PASS). The source records the Triton
syntax re-run without a result. Nothing was built, tested or run for either change.

**Open work:**
- The deleted lane's `cp.async` staging and wide K-loads (`kSerialMatmulStages`, `kPerElementMatmulPrefetch`,
  `kWideLoadBytes`, `kWidePairBytes`) are not reproduced. The source calls this a performance risk against the
  ADR 0122 GB10 baseline.
- Rank-4+ batch shapes need per-axis coordinate decomposition.
- `KernelSpecLaneRowParityTest` needs TRITON matmul-row cells.
- The raw-bit mismatch in `absoluteDifferenceLossGradTriton[7]`/`meanSqErrLossGradTriton[7]` (FLOAT,
  SAME_SHAPE weights) is unfixed. Leading hypothesis: `reduceUpdate` folds `sum(E * weights)` as plain
  `acc + m`. Planned fix: a `separatelyRoundedAccumulate` flag on `ReducePass`, default false, set only on
  loss product-sum passes.

**Rejected alternatives:**
- A per-element matmul lane kept as a fallback beside the tiled path.
- An unconditional `materializedSum` in `reduceUpdate` for every SUM pass. It would disturb REDUCE3/Dot rows
  that match native through FMA contraction.

### Item #2: MEAN_BY_WEIGHT dLdw raw-bit mismatch (ReducePass mapMaterialized)

`ReducePass::mapMaterialized` (default `false`) marks a pass whose map native computed as a separate
kernel launch before a separate reduce kernel consumes it. When it is true, SUM in `reduceUpdate`
returns `materializedSum(acc, m)`, which sets `noContraction` on the ADD node. Admission checks that
flag before any lane FMA policy, so no lane changed. It is set only at the four weighted-pass call
sites in `LossReductionContract.cpp` (three forward passes and the grad-row WEIGHTED_MEAN_BY_WEIGHTS
pass). It must not become a global SUM policy, because REDUCE3/Dot's native kernel is expected to
reflect FMA contraction.

### Item #3: loss broadcast addressing for any axis set

The trailing-axis-only restriction is removed. `KernelTemplates.h` adds `FlatOffsetArith<Index>` and
`lossBroadcastFlatOffset(arith, dataShape, axes, segment, position)`, which decodes in C order and
recombines with `dataShape`'s C-order strides (the `shape::TAD` element order). `lossBroadcastAxesAreTrailing`
is deleted. Each lane changes only its outer segment loop and an `arith` adapter.

### Coverage probes: LaneEmitProbe (replaces the category placeholder)

`classifyLaneCategoryFallback` and its `TYPED_PROBE_GAP` rename are deleted; a rename is not a probe.
`classifyLaneEmitProbe` is the one fallback that every lane's typed probe calls. A probe runs only after
production `canResolveSlot` admits the row. A probe failure after admission yields
`ADMISSION_BUILD_MISMATCH:<lane>`, which is never hidden. A lane with no probe reports
`NO_EMIT_PROBE_REGISTERED:<lane>`. Each probe runs the real build step, stopping short of native
compile or device launch (Triton: `TritonIRBuilder::buildModule`, no ptxas).

**Vulkan: admission is not the build.** Vulkan rows become SPIR-V only at runtime lowering, so the probe
emits MLIR and runs `coverageProbeLowerToSpirv` with permissive `VulkanDeviceCaps`, touching no `VkDevice`.

**NNAPI: `DEVICE_BUILD_UNVERIFIED`.** Legality needs a live Android NNAPI runtime, so no host-side probe
exists. This is a fifth `LaneCoverageVerdict` value, neither `DECLINE` nor `NATIVE_DEFERRED`.

**Dead probes.** The typed probes of NNAPI, ACL, oneDNN Graph, OpenVINO, MLX, StableHLO and CPU-MLIR
returned before `classifyLaneEmitProbe`, so their build probes never ran. All now reach it.
`classifySlotProbeCoverage` and `SlotProbeLowers` had no callers and are deleted. Each cell exports
`typedProbeVerified`.

**Implementation state:** implemented in source; syntax-checked only. Builds, tests and the DSP
regression gate were not run.

**Open work:** build all backends; run `BackpropLossLaneParityTest` and `KernelLaneCoverageTest`; run a
REDUCE3/Dot raw-bit differential; expect real `ADMISSION_BUILD_MISMATCH` rows; wire `typedProbeVerified`
and `DEVICE_BUILD_UNVERIFIED` into `tools/coverage/op_coverage.py`.

**Rejected alternatives:** a global `reduceUpdate` materializedSum policy; the `TYPED_PROBE_GAP` rename;
reusing `NATIVE_DEFERRED` for NNAPI; treating Vulkan admission as the build.

### Delegation helpers read central contracts

Delegation helpers (oneDNN, cuDNN, MIOpen, ACL, Accelerate, MPS) take their inputs from a central
contract (`MatmulContract`, `NormContract`, `ConvolutionContract`, `AttentionContract`) and never
re-read `INT_ARG`, `T_ARG` or `B_ARG`. A missing field is added to the contract, never decoded
locally. A slot is legacy iff `legacyType != LEGACY_NOT_SET && legacyOpNum >= 0`, so a legacy slot
never resolves a declarable by hash.

### Delegation operand admission

Each library decides operand admission once, from `VendorTensorLayout`, its `VendorElementMap` and
`vendorOperandRejection`. An unmapped type is declined, never widened to f32.

### Epilogue fusion

One ledger, `MatmulEpilogueBinding.h`, tags offers with an `EpilogueProducer` (`MATMUL` or
`CONVOLUTION`). A claim rejects another kind, so a convolution's inner GEMM never claims its channel
bias. An activation whose dtype is unknown at detection stays pending until the producer's first
offer (`completePendingEpilogueActivation`); an unrepresentable member is then declined. Declared
activations: cuDNN RELU, SIGMOID, TANH, SILU; ACL CLAMP, LEAKY_RELU; MIOpen RELU, LOGISTIC, TANH;
MPS RELU.

### Float environment

`FloatEnvironment` (`DeviceProfile.h`) records seven per-device facts. A lossy conversion leg is
declined by `floatConversionRejection`. A comparison that does not preserve subnormals is decided on
bit patterns. A lost signed zero declines DIV by a non-literal, POW with a non-literal exponent,
ATAN2 and BITCAST of a computed float. A lost Inf/NaN declines float arithmetic, transcendentals,
rounding and conversions.

### Runtime operand offsets

A view's element offset is a runtime value recorded per argument. It never enters kernel text or a
cache key; shape and strides stay compile-time. Vulkan's MemRef is offset-free, and each stage
carries an `i64` offset table.

### One strided element address

`kernelspec::stridedElementOffset` and `coordinatesInside` are the only addressing path for streamed
lanes. A rank mismatch throws. Shape-1 axes are skipped, and zero-stride axes are skipped unless
`argumentStride` is declared. The store guard checks every axis, since a flat bound is unsound.

**Implementation state:** CPU oneDNN parity: `DspMatmulEpilogueFusionParityTest` 60/60,
`DspConvolutionEpilogueFusionParityTest` 44/44. The ACL and MIOpen consumers, the Vulkan offset table
and the strided-address migration are unverified.

**Open work:** cuDNN conv/pool and MPS attention still decode by hand. `batchnorm_bp` and
`xw_plus_b_bp` decode locally. oneDNN `log_softmax_bp` needs a central row and a per-pass reduction
order. `dot_product_attention_v2` needs `AttentionContract` widened. CUDA-graph replay treats a moved
pointer as drift.

**Rejected alternatives:** a conv-only epilogue ledger; a runtime `elementOffset` on `SlotOperand`
(it would duplicate the offset table).

### bf16 storage is one shared pass
CPU JIT, Hexagon, ARM hybrid and Vulkan share `sd::mlirpasses::addBFloat16SoftwareLowering`. Each pipeline declares only its own bit-moving ops. A module still carrying bf16 after the pass fails.

### Partitioning splits ranges, not capture
Lanes setting `requiresCapabilityPartitioning` split where `planDispatchRange` changes. Only `ModeContract::requiresCompilation` modes drop unadmitted slots from capture; AUTO and PORTABLE_REPLAY keep them on native replay.

### Admission equals emission
A lane refusal in emission pairs with an admission predicate (`ExprLaneTable::map`). A refusal after admission is an admission defect, never a fallback.

### Table facts
- `foldsThrough(carrier)`: integer folds admitted only if exact in the carrier; floating SUM/PROD folds run as native regions.
- `quotientsThrough(carrier)`: INTEGRAL DIV admitted only when `exprIntegerBounds` proves exactness. Supersedes: the blanket refusal of 32-bit INTEGRAL quotients.
- `covers(WIDEN)`, `covers(NARROW)`: decide `conversionRejection`.
- `dataDependentExtents`: required for `OP_TRAIT_DYNAMIC_OUTPUT_SIZE`.
- `nativeRegions`: a supplied op is an island region; an unbuildable one throws.
- `holdsRoundedOutput`: MATMUL on whole-space lanes only; the output ends the island.

### Lane kind sets range shape
Lowering lanes compile a range as one kernel; delegation lanes (oneDNN Graph, OpenVINO, ACL, NNAPI) admit it member by member.

### Vendor units run in dependency order
`scheduleUnits` orders units by tensor dependencies and in-place aliases; a cycle fails closed. Shared output buffers publish in slot order or are staged.

### Operand presentation
Whole-space lanes without `presentsBroadcast()` read lower-rank operands through `expandRead` with no rank-only RESHAPE. `contractPresentedType` picks the storage type when covered.

### Scatter index is central
Collision-policy indexed writes use `ScatterIndexTemplates.h`, not native delegation; ADD/SUB accumulate in AccT and store once.

### Dispatch owns outputs
`beginKernel` resizes a lane's outputs and scratch, never reassigning them. An island with a stateful native region and a central generator draw declines.

### NormProgram pass map layout
A pass map reads an earlier result q at `INPUT(streams + q)`; the epilogue reads it at `INPUT(1 + q)`. Bit-exact rows prove nothing unless the compiled path ran.

### Native CPU fold order
CPU `rms_norm` and `layer_norm` fold rows with `kernelspec::resolveReduceBlock` in `accumulatorType`. `layer_norm_bp` gradients use `layerNormParamChunks(numRows)` chunks merged in chunk order. Native CPU keeps two-rounding `a * b + c`.

### Declared facts
Row dtypes must be a subset of DECLARE_TYPES (`DTYPE_NOT_DECLARED`). OpenVINO marks float MUL/ADD/SUB (`openVinoContractionSite`) so its plugin does not fuse them into FMA.

**Implementation state:** implemented for CPU-MLIR, MLX, oneDNN Graph and OpenVINO; ACL and NNAPI unverified on x86.
**Open work:** ACL and NNAPI keep private conversion gates; NNAPI has no native-region mechanism; ACL and MIOpen epilogue parity unrun.
**Rejected alternatives:** single-rounding FMA in CPU `layerNormVarianceStep`.

### Admission agrees with emission on `order.chunks > 1`

`admitStreamedNormParamOutput` must decline a parameter-gradient stream when `order.chunks > 1` and the lane has
neither `LaneHasParallelChunks<Lane>` nor `LaneFoldsChunksInProgram<Lane>`. An admitted member must actually run.
A declined member runs as a `NativeSlotRegion` (SUPPLY), not a throw. `contiguousChunkedPass` keeps a
`THROW_EXCEPTION` backstop. Triton, Vulkan, `JitSimtLane<Text>` and TPU/StableHLO fold chunks in-program
(`kFoldsChunksInProgram`).

### Loss programs round at native's storage boundaries

Each intermediate that native stores as an NDArray is an explicit `storageRound()` (`ExprOp::STORAGE_ROUND`,
identity at FLOAT32 and DOUBLE). Without it, a HALF intermediate that overflows to Inf gives NaN from `Inf * 0`
or `Inf - Inf` in native, which unrounded float32 does not reproduce. `LossElementProgram` has an optional
`gradElement`, read only when `isGrad` and `hasExplicitGradElement` are both true. `mean_sqerr_loss_grad` needs it.

### Non-finite contraction results are classified

A float K-contraction's non-finite result has four cases. Any NaN term gives NaN. A literal `±inf` with
no overflowing finite sum gives one signed infinity or NaN. When `Σ|a_k·b_k|` exceeds the accumulator maximum,
`+inf`, `-inf`, NaN or a bounded finite value are all legitimate. Otherwise the `gamma_K` bound applies.
Only the third case is relaxed (`MatmulContractionBound.overflowMask`).

### rms_norm_linear scales before the contraction

`rmsNormLinearProgram()` computes `leftPrologue = (x * inv) * gamma` with an identity epilogue. Native normalizes `x` before contracting with `W`. A post-contraction rescale rounds differently and overflows at K=16.
`MatmulProgram::leftPrologueReadsPasses` (default false) feeds pass results into `leftPrologue`.

**Implementation state:** In source. `check_syntax.py` and `pt_test_compile.sh cpu` pass. No build, native test,
DSP gate or runtime parity run.
**Open work:** Runtime parity for `matmul`, `quantized_matmul`, `tensormmul`, `rms_norm_linear`,
`fused_rms_norm_swiglu` and convolution. `RANGE_INT64`/`RANGE_INT64_REVERSE` still decline; `positionProgramOf`'s
`bits` must track the integer width. `OneDnnGraphKernelExprLane` still narrows with `TypeCast` ops.
**Rejected alternatives:** Dropping EDGES values from GEMM operands (deletes coverage). Rescoping MLX nodes to a
second width (MLX binds one dtype per dispatch).

### Ordered-pick check in admitGraph (2026-10-29)

`kernel_templates::admitGraph` runs `orderedPickRejection` for every family after `checkExprLane`, when
`exprs.pickContract()` is set (oneDNN Graph only). A rejection maps through `exprs.orderedPickSupplyReason`.
Unbound `SCALAR_PARAM` second operands are boundary values, bound conservatively. Reason: `hinge_loss` was
demoted by an input-side fusion hazard that output padding cannot fix.

### Admission is a prefix of emission (2026-10-29 W2)

There is no `AdmissionLane<Lane>` wrapper: `ExprLaneTable` holds typed function pointers, and admission never
builds IR or touches a device (`RowDispatch.h:833-842`). Each `emitXxx` calls its `admitXxx` and throws on a
non-empty answer. Closed gaps: the `order.chunks` guard in `admitStreamedNormPasses`, and admission before the
`LossStageHooks.h` part-0 inline fold.

### Reference lane is the oracle (2026-10-29 W1, ADR-0141 W1)

Native stays the permanent SUPPLY/fallback; a correct native helper that differs in its last bit is declared,
not chased. The `SD_CUDA` skip is removed, so the reference lane runs on every backend.

### One arbitrary-call entry point (ADR-0141 Phase 2)

`evaluateOnReferenceLane` requires `RefWholeLane` and `RefStreamedLane` to agree bit-exact (`MODE_DIVERGENCE`
otherwise). `evaluateEagerCallOnReferenceLane` binds through `dispatchEager`. JNI `evaluateOpOnReferenceLane`
returns `""` on success, else a verdict.

### 3. Parity oracle and 4. declared divergence

`KernelSpecLaneRowParityTest` takes EMIT and CENTRAL_TYPED_ADMISSION from the reference lane; SUPPLY stays
native. Unsupported verdicts fall back to the old oracle; any other non-MATCH fails, and `assertRawBitExact` is
never loosened. `KernelSpecBuilder::nativeDivergence(reason)` downgrades only a plain MISMATCH to
`DIVERGENT_DECLARED`, never `MODE_DIVERGENCE`. No row uses it yet.

### 5. FP-contraction policy (not flipped)

FMA fuses only where the shared `FmaSumContraction.h` walk decides `CONTRACT_ONE_PRODUCT` for an ADD/SUB-over-MUL
node, or the reference `refFma` fold runs. The default fuses; CUDA `REDUCE3`/Dot relies on `--fmad=true`. No
`ExprOp::FMA` token exists.

**Implementation state:** In source; touched files pass `check_syntax.py`. Not built; no tests run.
**Open work:** Build CPU and CUDA; run `KernelSpecLaneRowParityTest` (`hinge_loss` cells should reach SUPPLY),
`referenceLaneAgreesWithNative` and the DSP core batch; add the tile-width conformance probe (ADR-0141 W3);
reify `ExprOp::FMA`.
**Rejected alternatives:** an `AdmissionLane<Lane>` wrapper; a `LaneTableTraits` tile opt-out (no valid off
state); an unfused-by-default FMA.

### Reference-lane libm authority (ADR-0141 W1)

Libm leaves use one authority, so CPU and CUDA compare against native.

- `refLibmAuthorityUnaryAt<T>` and `refLibmAuthorityBinaryAt<T>` (`ReferenceLibmAuthority.h`) are one
  `SD_HOST_DEVICE SD_INLINE` switch shared by CPU and CUDA.
- EXP, EXPM1 and LOG1P call raw `p_exp`, `p_expm1`, `p_log1p`. The `[-88, 88]` clamp and the `x == -1`
  pole are composed by the graph (`sdExp`, `sdExpm1`, `sdLog1p`), never inside the leaf.
- CUDA (`ReferenceLibmAuthorityCuda.cu`): synchronous one-shot oracle, never run in DSP plan capture,
  built without `-ffp-contract=off`.
- Vulkan (`ReferenceLibmAuthorityVulkan.cpp`): replays the bare primitive, TRUNC included, via
  `executeResolvedRow` on an unregistered row.
- Selection is compile-time (`#if defined(SD_CUDA)`, Vulkan, host).
- `ExprOp::EXP_SCALED` (`refLibmExpScaled`) must never route through the authority or native.
- `refRequireLibmCompute` throws unless compute is FLOAT32 or DOUBLE; callers widen first.

Supersedes: the host-only treatment of TRUNC.

**Implementation state:** code written; old `refLibmUnaryAt`/`refLibmBinaryAt`/`refLibmUnary`/`refLibmBinary`
removed. Not run: builds, DSP core batch, `KernelSpecCatalogConsistencyTest#referenceLaneAgreesWithNative`,
`KernelSpecLaneRowParityTest`.
**Open work:** corrected cells MISMATCH-to-MATCH unconfirmed; `Pow` integer-narrowing-of-infinity
(`composeIntegralBinaryPromoted<ExprOp::POW>`) open. Not covered: FMA contraction, other backends' libm, TPU.
**Rejected alternatives:** one-primitive SPIR-V compiler for Vulkan; clamped EXP leaf; op-less rows in
`KernelSpecRegistry`; Option B (reject libm-leaf rows), not adopted. `NUMERIC_ANALYTIC` (ADR-0164) stays for
non-comparable backends.

### Static admission (ADR-0141 Phase 1)

Emission calls its own admission and throws; `ExprGraph` legality routes through `admitGraph`. Static facts only.

### Emission probe (ADR-0141 Phase 2)

- After `admitSlot` (`RowDispatchTemplates.h`) answers "", it returns `probeRowEmission(lane, tables, d)`.
- A lane may implement `probeEmission` (`HasProbeEmission<Lane>`) and run its real emission into a throwaway
  context. A throw or failed `verify` is a decline, prefixed `ADR-0141 probe:`.
- A lane without `probeEmission` is a `PROBE_COVERAGE_GAP`, not a decline.
- Cache keys use rank buckets (0, 1, 2+), never exact extents.

**Implementation state:** `admitSlot` wiring built on CPU; CPU-MLIR and OpenVINO `probeEmission` done.
**Open work:** `probeEmission` for MLX, oneDNN, Triton, Vulkan, StableHLO, Hexagon, NVRTC/PTX; the
"admitted but unemittable" gate sweep.
**Rejected alternatives:** `AdmissionLane<Lane>` or a second `ExprLaneTable` (two-walk drift).

### Per-lane primitive conformance (ADR-0141 W3)

A probe cannot catch a hard abort (SIGABRT, segfault); the W3 harness runs every op statement at every dtype
and value form per lane to find crashes. The probe proves one admitted graph is emittable.

### Probe coverage is a registration-time fact (ADR-0141 Phase 2)

`RegisteredLaneTables::hasProbeEmission` is set once by `registerLaneTables<Lane>` from
`HasProbeEmission<Lane>::value`, never from probes that ran earlier. `crossCheckProbeCoverage()` reports
`PROBE_COVERAGE_GAP` for each lane without `probeEmission`. It stays out of `crossCheckKernelSpecCatalog()`, so
the batch preflight never blocks on lanes not yet reached.

### A probe never opens a probe

`EmissionProbe.h` keeps a per-thread probe depth. A nested `probeRowEmission` answers `""` without probing or
caching, because emission re-asks admission per stage and unguarded nesting overflowed the stack.

### Probes reuse the real emitter

Each `probeEmission` calls the real emission entry: `kernelspec::emitDispatch` (MLX, which never calls
`mx::eval()`), `emitOneDnnDispatch` (oneDNN Graph) and `emitDispatchStage` per stage (Triton).
`ProbeResult` and `HasProbeEmission<Lane>` live in `RowDispatch.h`, since defining them in `EmissionProbe.h`
created an include cycle.

### Delegation lanes supply what they cannot compose

`.supply()` runs the slot as one `NativeSlotRegion` node; `.reject()` declines the whole segment. LGAMMA,
DIGAMMA, POLYGAMMA, IGAMMA and IGAMMAC are supplied on oneDNN Graph, ACL and NNAPI. BOUNDED_LOOP stays rejected.
Supersedes: rejecting them as having no vendor native op.

### Composite outcomes are derived at seal time

`seal()` derives COMPOSE when the transitive reach is emittable, else SUPPLY when the lane hosts native regions,
else REJECT. Declaring supply or reject on a composite op is a seal-time error.

### Other rules in this part

- Every lowering lane binds `RUNTIME_STATE` after its tensor inputs; a draw after a native-supplied draw on one
  generator is declined at admission.
- The dense recurrence hidden extent is Wx's gate axis divided by `numGates`.
- `attentionDeviceFoldOrder` declares native's device fold; device lanes still decline ATTENTION until a
  block-cooperative emitter exists.
- The `metal` and `levelzero` re-registrations declare `LOWERING` kind and `DEVICE_BLOCK` fold, not CPU's
  `HOST_CHUNKS`.

**Implementation state:** landed are the probe coverage gate, the re-entry guard, the include-cycle fix,
`probeEmission` on CPU-MLIR, OpenVINO, MLX, oneDNN Graph and Triton, and composite derivation. Syntax checks
only; no build or test ran.

**Open work:** `everyRegisteredLaneProbesEmission` stays red until Vulkan, StableHLO, Hexagon, NVRTC and PTX
probe. Triton is unchecked on CPU, TPU and Vulkan. Precision supply, fixpoint composition and
`kernelspec::RuntimeStateStaging` are in progress.

**Rejected alternatives:** order-dependent runtime probe coverage; the probe gate inside the batch preflight;
flipping ATTENTION admission before an emitter exists, which would throw or fall back to the sequential host fold.

### ONLINE_SOFTMAX attention fold (2026-10-30)

`ReduceMonoid::ONLINE_SOFTMAX` is a coupled (max, mass) monoid built from `OnlineSoftmaxTemplates.h`
and exposed as `onlineSoftmaxPassGraphs()`. It is bit-exact with `fusedGQADecodeKernel` and attention-only.
`reduce_logsumexp` and softmax keep their two-pass `ReduceProgram`s, because the online order rounds differently.

### Extra slots for P@V (2026-10-30)

P@V is softmax probabilities times V. `onlineSoftmaxPassGraphs(scoreMap, extras)` builds `1 + extras.size()`
slots: the max, an unread mass placeholder (`extras[0]`, literal `1.0`), then one headDim-wide accumulator per
`extras[k]`, k >= 1, precomputed by the caller. Shipped with no live caller.

### Device floors (2026-10-30)

`GraphBackendCostModel::clearsAttentionDeviceFloor(int threads)` is the warp-width floor.
`clearsAttentionVulkanSharedMemFloor` declines when the subgroup is narrower than `AttentionDeviceFold::kWarpWidth`
or `requiredBytes` exceeds shared memory. Neither has a live caller.

### DEVICE_BLOCK admission stays declining (2026-10-30)

`AttentionStageHooks.h`'s `admitFamilyStage` declines every `DEVICE_BLOCK` lane. A one-thread-per-row driver would
pass the floor while the cooperative key/value (KV) tiling it gates does not exist: a silent numerical regression.

### Device-block design (design only)

Admission would build `ONLINE_SOFTMAX` with score as slot 0, mass as extra 0 and P@V as extra 1. Lanes supply
geometry and traits only. Gaps, all in shared code: block-cooperative KV tiling; grouped-query attention (GQA)
head mapping `kvHeadIdx = headIdx / (numQHeads / numKvHeads)`; causal masking with `seqK - seqQ`; bias via
`hasBias`/`biasSrc`; `kernelspec::attentionNormalizeBeforePv`; dual-source addressing (`dualBuffer`/`pastKSrc`/
`pastVSrc`); dispatch via `emitDispatchStage`/`emitDispatchRange`. The Triton and Vulkan attention emitters were
deleted from the working tree.

### Shared StageSchedule (2026-10-30)

New `libnd4j/include/graph/kernelspec/StageSchedule.h` holds `nextPowerOfTwo`, `isPowerOfTwo`, `ceilDiv` and
`stageSchedule`; `VulkanRowSchedule.h` and `ReduceBlock.cpp` call it. `TritonExprLane::beginKernel` opens a
grid-stride loop when `rowGroups > gridX` instead of rejecting the stage.

### FUSED_ATTENTION kernels on OpenVINO and oneDNN Graph
A lane must intercept ATTENTION before the generic staged path, which runs the native host row
kernel. Both lanes read `kernelspec::AttentionContract`. OpenVINO emits
`ov::op::v13::ScaledDotProductAttention` with `causal=false` and an explicit band mask, since the
node's causal attribute holds only for seqQ == seqK. oneDNN Graph emits MatMul, Multiply, SoftMax and
MatMul, non-causal only. Both admit FLOAT32 with grouped-query attention (GQA); `dualBuffer`, `gguf`,
`window` and `hasBias` fall through to `NativeSlotRegion`. HALF and BFLOAT16 stay native.

**Open work:** CPU parity tests; oneDNN causal mask (`GenIndex` axis unverified).

### Shared NaN-mask predicate and MLX ARGMAX/ARGMIN fix
`kernelspec::reduceMonoidNanMaskApplies(isRealDtype)` (`KernelTemplates.h`) is the single NaN-mask
test for REDUCE MAX/MIN/ARGMAX/ARGMIN. MLX masked integer ARGMAX/ARGMIN with float `±inf`, which loses
exactness above 2^24. Non-real dtypes now use raw `mx::argmax`/`mx::argmin` in their own dtype. The
MLX test is UNVERIFIED-ON-HOST.

### FMOD exactness per lane
FMOD must be bit-exact to native `fmod`, including subnormals and large quotients. Triton uses
libdevice `__nv_fmod`; NVRTC (NVIDIA runtime compilation) and PTX use the shared libm `fmod`; Vulkan
uses `composeFmodExact`; OpenVINO and oneDNN Graph use the native slot; StableHLO keeps declining. A
shared `composeFmodFloat` is designed but unwritten, needed only if Triton's libdevice test fails.

### One walk, several folds
Passes share a walk only if they read streams or earlier-walk results, keeping outputs bit-identical.
Exact merges (approved, held): rms_norm_bp, batchnorm_bp and weighted loss to one walk, via a shared
`PassSchedule` (`kernelspec/PassSchedule.h`) checked by `validatePassSchedule`.

**Rejected alternatives:** one-pass Σx²/n − mean² (cancels catastrophically); ONLINE_SOFTMAX and
Welford rewrites.

### Emission-time range admission
An emission site without a plan-time shape cache calls
`kernelspec::admitRangeOnRegisteredLane(<kEngineXxx>, members, published)` on the exact range it will
emit, and rejects or throws on a non-empty answer. Greedy growers check each candidate. It is additive
to per-member admission.

### Native fused multiply-add (FMA) policy per lane
Every lane declares `LaneTableTraits::fmaPolicy`; an UNSPECIFIED planner-registered lane raises
`LANE_FMA_POLICY_UNDECLARED`. `SEPARATE` never fuses; `CONTRACT_ONE_PRODUCT` fuses one product into an
adjacent sum; `VENDOR_DECIDES` admits product-fed sums only under
`approximateTranscendentalsPermitted()`. Triton, NVRTC and PTX are CONTRACT_ONE_PRODUCT; CPU-MLIR,
OpenVINO, oneDNN Graph, ACL and MLX are SEPARATE; StableHLO and NNAPI are VENDOR_DECIDES. Metal must
prove no contraction under `MTLMathModeSafe` or declare VENDOR_DECIDES.

**Open work:** native AVX2 `-mfma` builds may contract where CPU-MLIR does not.

### Registered traits reach admission (2026-10-30 entry)

Admission reads the registration's traits, not the source lane's: `erasedAdmit<Lane>` builds a
`KernelLane` view carrying `entry.traits(entry.accessor)` unless the lane's own traits are registered.
Metal admits with `DEVICE_BLOCK`; Level Zero and Hexagon keep `HOST_CHUNKS`.
Supersedes: a required decision change in `checkRegisteredTraitsReachAdmission`; since 2026-11-10 the
override need only admit.

### One index-width rule (2026-10-30 entry)

`kernelspec/IndexWidth.h` is the single rule. A kernel is wide when a count, an address
(`stridedLayoutNeeds64BitIndex`) or an index literal (`indexValueNeeds64Bit`) leaves the narrow signed
range; a reach overflow or rank mismatch is wide. Triton ignored `span.low`, a correctness bug.
NVRTC/PTX, Level Zero and Metal make no decision.

### Operand-list GEMM, one part per pair (2026-10-30 entry)

Each pair of a `batched_gemm` operand list becomes one forward-GEMM part (`RowDispatch::matmulParts`).
`alpha` and `beta` are read at run time, never baked, because a captured plan would replay the capture
step's alpha. CONTRACT_LIST/1 keeps `value_baked_inputs {alpha, beta}`.

### The "metal" lane is retired (2026-11-07 entry)

`kEngineMlx` is the only Metal producer. `kEngineMetal` had none: its pipeline cache was never filled
and `metal.recorderAvailable` was never set. Deleted: `kEngineMetal`,
`graph/metal/MetalPipelineLowering.{cpp,h}`, `graph/metal/MetalReplayHandle.{h,mm}`, `SD_METAL` in CMake.
Per-backend code is a low-level primitive only, never a lane without a producer.

### Bounded numerics admission (2026-11-10 entry, realized 2026-11-18)

`NumericsPermission.h` admits by default a deviation within `kNotSignificantUlpWide` (2 ULP,
FLOAT32/DOUBLE) or `kNotSignificantUlpNarrow` (1 ULP, HALF/BFLOAT16 output). Special values, flushed
subnormals and integer or dtype differences are always significant. `admitFmaSum` admits a
single-product `VENDOR_DECIDES` sum; two-product sums keep `approximateTranscendentalsPermitted()`.
Supersedes: declining MLX GPU `EXP`. It now maps to `mx::exp` under a declared bound, and a flushed
result stays a mismatch.

### Reference oracle on CPU (2026-11-11 entries)

`log_loss_grad` uses `logEquation`/`sdLog1p`, as native does, poles included. `sigmoid_bp`, `softplus_bp`
and `fused_gelu_bp` use the quotient form; `elu_bp` and `selu_bp` divide by uncapped
`sd_exp<AccT, AccT>(-x)`. A call's VALUE-input conversions are leading `cast` nodes of its RowGraph.

**Open work:** 94 rows drift from the `spec-contracts.golden` snapshot (2026-11-08), pending owner
confirmation. Fifteen activation-gradient rows must widen their integer `gradO` input; `silu_bp`,
`fused_gelu_bp` and `squared_relu_bp` need native widened. `KernelSpecCatalogConsistencyTest` must be rerun.

**Implementation state:** Implemented as each entry states; `check_syntax.py` passes on CPU, CUDA and
Vulkan. CPU census: 30828 MATCH of 35099 cells, no MISMATCH. CUDA and Vulkan not measured.

**Rejected alternatives:** traits threaded through every `ExprLaneTable` signature; baked alpha/beta
scalars; `compose(EXP)` for MLX GPU; capped `expEquation` in elu_bp rows; re-adding oneDNN fix-ups.

### Activation gradients admit any gradient type

`backpropIntegerXSignature` admits integer, bool or floating gradients beside integer or bool `x`, with a
floating output. A CONFIGURABLE op with a non-floating keyed input takes the join of its floating value
inputs as output type (`pickOutputDataType`).

### Bitcast of a 16-bit float reinterprets stored bytes

- `bitcastReinterpretsElementwise` admits a float source only if its compute type equals its storage type
  (FLOAT32, DOUBLE). HALF and BFLOAT16 sources keep the LAYOUT byte transport.
- `exprOutputValueType` returns `kspecBitcastResultType` (`ElementTypeTable.h`) for a root BITCAST of an input.
- Only `NO_PROGRAM` and `REFERENCE_DECLINES` skip a reference-oracle error; any other error fails the cell.

### Int8 products are exact only with VNNI

- `oneDnnInt8ProductExact()` (`OneDnnElements.h`) holds for AVX2_VNNI, AVX2_VNNI_2 and AVX512_CORE_VNNI and above.
  Matmul u8/s8 x s8 and quantized convolution rows register only where it holds.
- Without VNNI, int8 kernels saturate byte-pair sums at 16 bits and halve signed weights. The host has no VNNI;
  the exactness comes from oneDNN source, not measurement.

**Implementation state:** Implemented and measured on CPU; the NVRTC fix is verified on the CUDA gate.
Vulkan and CUDA are not measured for the oracle and vendor rows.

**Open work:** `axpy` has no oneDNN helper (its scale operand is a third stream); `bitcast` of a computed node
keeps the old default type; `maximum`, `minimum`, `floordiv`, `floormod`, `mod`, `truncatediv` and `stack`
have no oneDNN mapping.

**Rejected alternatives:** declining 8-byte predicate cells (`StorageTruthOp` answers them); an elementwise
program for 16-bit `bitcast`; a numeric `((float)(...))` conversion of bits in NVRTC.

### Mapped calls are device-checked (item 13)
`mappedCallDeviceRejection` checks operand storage, quantized format and the bound compute type. Reason:
oneDNN Graph's device computes FLOAT32 only, so INT64 convolutions were declined with no native supply.
**Implementation state:** implemented; convolution rows pass on CPU build 32.
**Open work:** the census takes each engine's best verdict across profiles, so one profile's supply can
mask a declining device.

### Unit-extent reductions are copies (item 14)
Sum, mean and product reductions over extent-1 axes execute as oneDNN's reorder. Reason: oneDNN's
reduction refuses identity operations.
**Implementation state:** implemented; `OneDnnContractParityTest` green on CPU build 33.

### Vendor helpers are swept against native (item 15)
`formatDelegationValueSweepReport` (`graph/reference/DelegationValueSweep.h`) runs each helper at every
admitted dtype, shape and value class, helpers off and on, and compares outputs element by element.
The sweep is a separate entry, `kernelSpecDelegationValueSweepReport(rows)`; the helper run must not hold
`BlasHelper::ThreadDelegationOff`. `DelegationValueSweepTest` fails on `MISMATCH`, `HELPER_THREW`,
`INPUT_MODIFIED` and `ADMITTED_NOT_RUN`.
**Implementation state:** implemented; build 37 had 14 `MISMATCH` cells, all FLOAT32 (softmax fix
`rowSoftmaxExponentialIsBounded`, unmeasured).
**Open work:** `lrn`/`lrn_bp` cause; more than one operand retyped in one call; `transform_strict/Swish`
with explicit `beta` never delegates.

### Row bound is derived from leaf tolerance (2026-11-12)
Supersedes: the flat bound (tolerance times sensitivity). `E_i` is the largest output deviation over
displacements of each declared-approximate leaf within its tolerance; the bound is
`max(flat_i, fmaFlat_i + E_i)`. Other categories keep the flat bound.
**Implementation state:** implemented; syntax-checked only, no build or test has run.
**Open work:** whether to replace the maximum by the envelope alone.
**Rejected alternatives:** a larger flat constant.

### Compute scope is a `DataType`
A node's compute scope is `DataType computeType`; `UNKNOWN` inherits. A lane that cannot compute it declines
it or supplies it (`admissionSuppliesComputeType`). Removed, not to reappear: `computeBits`, `doubleCompute`,
`walkFloatBits`, `walkComputeBits`, `admissionSuppliesPrecision`, `exprWalkFloatBits`.

### Forwarding rows are multi-pair CASTs
`identity_n` and variadic passthrough are a CAST with one pair per output; each pair narrows its source to
its own storage, with no arithmetic. A bind failure after admission throws and never falls back. Reason: a
MAP forced an F32 widen that oneDNN Graph declines for bf16/f16. Removed: `describeIdentityN`.

### SEQUENCE_MASK resting binding is storage-only

`familyLaneTypes(SEQUENCE_MASK)` bound the output type as compute, which no step uses. The resting
binding is now storage-only (`storageOnly = true`, `storage` and `compute` both the output type).

### Reference samples are filled before sizing

`SampleInputFill` (`DelegationValueSweep.h`) runs before the shape function, so data-dependent outputs
(`unique`, `listdiff`) are sized from the data the call runs on. `fillReferenceSampleValueClass` is no
longer public.

### Native arithmetic is SEPARATE on every artifact

Supersedes: the 2026-10-30 per-lane native FMA table for Triton, NVRTC, PTX and SPIR-V. nvcc fusion
depends on native source shape, which a KernelSpec body cannot express. Device code uses `--fmad=false`
(`CudaConfiguration.cmake`), host code `-ffp-contract=off` (`CompilerOptimizations.cmake`), NVRTC
`--fmad=false`; every compiled lane declares `SEPARATE`. `TritonTargetDispatch::contractsKernelFloatArithmetic()`
gates LLVM contraction. `CONTRACT_ONE_PRODUCT` stays in the enum, and no lane declares it.

### Storage-view operands

`SlotOperand.liveType` is the bound array's dtype at equal width, beside `type`, the element type read
and written. `operandBindsLive` is the one accept rule. Non-integer operands are viewed as the signed
integer of their width, so equal-width bitcast is bit exact. No numeric conversion touches a view; a
value-to-view edge is a retype, never a conversion.

### Forwarded outputs need a measured copy

oneDNN Graph binds partition outputs only to op-produced tensors, so a forwarded output needs a copy op
whose exactness is measured (`oneDnnQuantizedCopyExact`, `oneDnnF32CopyFacts`, `oneDnnBf16F16CopyFacts`).
A type without one is declined by `forwardedOutputCopyRejection`.

### Admission equals build for presented folds

`admitPresentedFold` is the one admission for a value folded over axes; it asks
`legality(REDUCE, monoid, accumulator)` first. Each admission requires the tokens its emission applies.

### Program primitives are declared data (stage 0)

`kernelspec/ProgramPrimitives.h` declares, per `RowProgramKind` and `ProgramLanePresentation`, the tensor
tokens each program needs. A kind is declared completely or not at all; nothing is inferred for UNDECLARED entries.

**Implementation state:** Saved and syntax-checked on every backend this host compiles. ACL, NNAPI and
Level Zero code is unverified. Nothing is built or run.

**Open work:** Parity cells for `unique`, `listdiff` and the CUDA coverage test are pending. PTX, NVRTC,
SPIR-V, JIT-SIMT, StableHLO and whole-space vendor lanes decline scratch retype until implemented.

**Rejected alternatives:** retyping only `planKernelExprMap` arguments to the same-width integer (plan and
slot typings diverge); a value round trip (quiets signalling NaNs).

### MATMUL predicate and staged unions (ADR-0141)
`CONTRACT_EXPANDED` is retired for the LANE condition `CONTRACT_EXPANDED_FOR_CALL`, which admission
branches on. Callers call the functions admission calls (`dispatchExpandsContract`,
`dispatchContractOrder`) and never re-implement them. A staged dispatch (`d.matmulParts`) answers the
union of its parts. If any part is undeclared or holds `DISPATCH_DECLINED`, the parent reports
`declared == false`, never a partial union. A throwing part is a defect, never UNDECLARED.

### DISPATCH_DECLINED is not coverage (ADR-0141)
The ROW condition `DISPATCH_DECLINED` holds when the dispatch's own contract, plan or program carries a
reason. Translated admission then declines the dispatch on every lane before any token, so
`programTokens` answers `declared == false`. It means NOT covered by translation, except where a
whole-space lane's registered API mapping admits the call.

### Declines and PAD witness (ADR-0141)
R-4 to R-6, N-3 to N-9, L-2, T-1 to T-3 and C-2 still answer their base tokens as declared. They are to
be hoisted into one lane-independent decline function shared by admission and the table. `PAD_REDUCE`,
a seventh transient group (SUM over sample `{6}`), gives the witness test its PAD row.

### Row facts file (ADR-0141)
`libnd4j/KERNELSPEC_ROW_FACTS.<chip>.txt` holds each artifact's row facts. The test fails when the
library and file differ; `-Dnd4j.kernelspec.goldenUpdate=true` rewrites it. LANE conditions are read on
the registered lane type, which can differ from the emitting type.

### Greedy partition into fused runs (ADR-0141)
`planDispatchRuns` and `laneDispatchRuns` (`LaneSegmentAdmission.h`) cut a range into fused runs. Hexagon
and CPU-MLIR run `rangeStorageHazard` over `hostStorageOrigin()`, since an output aliasing a read
argument is overwritten before it is read.

### MATMUL capture and OpenVINO probe (ADR-0141)
MATMUL follows the default compile scope with capture on or off. The carve-out and
`tritonCaptureDecision` are removed, because the source found no evidence for the replay hazard it
assumed. `probeEmission` compiles through `OpenVinoGraphBackend::compileIslandModel` under every precision
`islandPrecisionsOf` allows, so admission equals build. The CPU gate's OpenVINO phase fell from over 96
minutes to 16.5.

**Implementation state:** Implemented: the per-call predicate, `DISPATCH_DECLINED`, the PAD row, row facts,
the run partition and the OpenVINO probe. The MATMUL capture change has no recorded validation.

**Open work:** R-4 to C-2 are not transcribed; `OPTIMIZER_UPDATER` is not declared; the 8
CompareAndSet/CompareAndReplace F16/BF16 cells, the OpenVINO sru (HALF, BFLOAT16) and Atan2 (FLOAT)
refusals remain.

**Rejected alternatives:** a `CONTRACT_EMITTED_FOR_CALL` complement (no token is needed when the call is
not expanded); a partial union for staged programs.

### Held carried values and boolean marks

A held value stays held on both sides of an OpenVINO `Loop`. `tensorizedScatterUnique` holds its data and
updates together (`holdStorageOperand`), and `tokenLoop` holds the initial value of every held merged body
Parameter. Otherwise ConvertPrecision re-types the unheld initial value to f32 while the held updates stay f16.
`markStorageExactIfNarrow` never marks a `v3::ScatterUpdate`, because a marked ScatterUpdate reaches the plugin
with i64 offsets. `StorageExact::is_copyable(to)` refuses a boolean output, so no pass copies the mark onto a
boolean; a held boolean Constant has no JIT load.

### Custom op registration

`openVinoLaneOpExtensions()` (`OpenVinoKernelExprLane.h`) returns one `ov::OpExtension` per `OPENVINO_OP` class,
and the backend constructor registers all of them. Each class keeps its state in `visit_attributes`. The four
`dl4j_expr` storage primitives were unregistered, so every model holding one missed the compiled-model cache.

### Register pressure and fusion groups

- The sweep `openvino_register_sweep::simulate` follows the plugin's own lowering.
- An uncut slot joins a producer's group only when the simulated body fits the 16-register pool; otherwise it
  starts its own group (`ov::SnippetsFusionGroup`).
- An overflowing slot splits into consecutive closed groups (`assignOpenVinoSplitFusionGroups`). Only a node that
  overflows alone stays `SkippedByPlugin`.
- The GPR-budget check (`tokenizerFrontierFits`) was reverted, because its prefix bound over-split. A correct fix
  must replay `tokenize_node`.

### Lane rules for fold order, descriptors and position programs

- `nativeArtifactFoldOrder()` returns DEVICE_BLOCK under `SD_CUDA || (SD_VULKAN && HAVE_VULKAN) || SD_TPU`. A
  reference lane folds in the order of the native artifact it is compared with.
- `MaterializedPlan` allocates `operandLiveType` for every operand, so describing a described descriptor is
  idempotent. The recorder rejects a raw copy when `!dispatch.hasProgram()`.
- `PositionProgram::bodyControls` (`PositionBodyControl`) lets a body read live operand values, so `lin_space` and
  `range` endpoints need not be frozen constants.
- A gradient whose `normParamSumCount` is 1 is written by the row stage as `start + term`
  (`normParamWrittenByRowStage`), with no SUM stage.

**Implementation state:** The fusion split, fold order, descriptor, position and one-term rules are implemented
and validated on the builds cited. The held-value and extension rules await the next CPU gate. TPU conformance
has not run.
**Open work:** `sweep::simulate` undercounts registers by at least 1 on some bodies (scalar/Atan2 F32 is refused).
One 1000-node slot is over-cut. Fenced tanh nodes still run standalone. `igammac` F64 and `CARRIED_LOOP:igamma`
F64 still fail.
**Rejected alternatives:** holding only the body Parameter; fencing every slot; declining Atan2 at admission
(a workaround); a greedy restore pass (quadratic cost); a prefix bound on GPR use.

### Whole-space lanes carry every recurrence on the tensorized region

One central program per domain element serves `RECURRENT_SCAN` and `DENSE_RECURRENCE` in
`TensorizedRegion<Lane>` (`CarriedStageHooks.h`). The WHOLE table entries are the admission rule, lifted by
`LANE_TENSORIZED_CARRIED_REGION`. Its size never declines it. A lane without
`TensorizedCarriedRegionProvider` declines, stating it in `laneReason`.

### Written inputs land before outputs

A whole-space lane lands written inputs first (`LaneTableTraits::writtenInputsBeforeOutputs`), in the order
of `kernelspec::wholeSpacePublishOrder` (`WrittenInputPublishOrder.h`): by last writer, then by phase. A
written input that MAY_OVERLAP an output (`ArrayByteOverlap.h`) has no reproducible order and is refused. An op adding a written input must write identical values to
every aliasing result, or require `LANE_WRITTEN_INPUTS_FIRST`. It must never depend on outputs landing first.

### Narrow floats as storage; declared dtype domain

NVRTC, PTX and Triton carry HALF, BFLOAT16 and FP8 as storage only; arithmetic widens to FLOAT32. Node
scopes are FLOAT32, DOUBLE or an integer type. `declareCarriedStorageDtypeDomain` (`LaneDtypeDomain.h`) runs
after the last `map()` / `compose()` and before `seal()`.

### Flat operands and declared operand extents

`GATHERED_FLAT` (`KernelOperandAlignment`) marks an operand native reads as one flat `lengthOf()` stream;
`resolveFlatGathers` restates it per axis. `OperandExtentCheck` (`OperandExtent.h`) states
what native REQUIREs of an extent, never declines a call native accepts, and covers `ggml_dequantize`,
`quantize_q4_0` / `quantize_q8_0` (count a multiple of 32) and `ggml_qmatmul` / `ggml_qmatmul_lora` (packed
length, `helpers::ggmlQMatMulWeightsMismatch`).

### Explicit edge lists overlay declared values

Only an explicit ordinal list (`kernelSpecOperandEdgeValues`) overlays declared values. Every value and edge
must lie in `KernelSpec::operandDomains` (`OperandDomain`) at each storage type; registration fails by name.

### A composite row's census cell is the conjunction of its RowGraph calls

A multi-RowGraph row sweeps each graph as `<row>@<selector>`; `rowGraphSelector` (RowGraph.h) is a stable
function of its declared sample. The cell is the worst verdict over the row's own call and every
declared graph call native accepts.

**Implementation state:** Syntax-only replay is clean; no native build or test ran. The 2026-11-26 and
2026-11-27 changes are drafts.

**Open work:** Witnesses to run: `WholeLaneRecurrenceParityTest`, `KernelSpecLaneRowParityTest`,
`KernelSpecCatalogConsistencyTest` and `GridSampleWideIndexDomainLaneParityTest` (red until the conjunction
lands). The 17 HALF-z norm cells stay errors until free-dArg keying.

**Rejected alternatives:** a kind-global landing order; the `d mod gcd(strides, widths) != 0` overlap rule (it
calls even and odd FLOAT columns overlapping); moving edges into `sampleInputValues` (loses `NEXT_UP(1)`).

### Free-dArg rows keyed by (dtype, target)

Free D_ARG(0) rows were keyed by input dtype only, so norm(F32 -> F32) verdicts were read for
F32 -> F16. Such rows are keyed `<BASE>><TARGET>` (`nativeCoverageKeyedRow`), and the default call keeps
its key. Never keyed: an iArg-keyed row, a row whose DArgs bind the census dtype, or a row whose dtype cell
is output 0. A legacy alias passes no DArg. `KernelSpecContract.coverage` returns the default cell, not
THROW. An output-type iArg row still THROWs (every call names its target).

### Snippets cycle test by reachability

`tokenize_node`'s cycle test (`cyclicDependencyIsIntoduced`) is an order proxy. `patch_openvino.cmake`
replaces it with reachability: a merge closes a cycle exactly when a path leaves the merged nodes and
returns through a node outside them. A refusal holds for the rest of the merge. Every edge between input
Subgraphs is stitched. Walk and stitch must agree or throw.

### The register sweep runs once per island

The sweep ran per slot, before Results existed; `emitOpenVinoKernel` now only emits. `sweepOpenVinoIsland`
runs once per island and keeps a candidate only when every Subgraph built by
`openvino_register_sweep::TokenizerReplay` simulates within the GPR budget `io + 2 <= available_gprs - 1`.
`mayFeedResult` is deleted.

**Implementation state:** Free-dArg, NNAPI and sweep changes are draft only; reachability patch merge state
is not stated.

**Open work:** Run the listed witnesses; BFLOAT16 narrow awaits a Tensor G3 probe.

**Rejected alternatives:** output-type-only keying; the order proxy; a per-slot sweep.

### Rank-1 and batched matmul operands on delegation lanes (ADR-0141 F2)

Cited by `DspMatmulVectorAndBatchLaneTest`; the ADR text does not define the label. Reconstructed from that
test on 2026-12-11. Every lane canonicalizes matmul shapes through the one shared helper
`kernelspec::promoteMatmulVectorOperands` (`MatmulContract.h/.cpp`): a rank-1 left or right operand is
promoted to its rank-2 view (1xK or Kx1) before `emitContract`, and the result is reshaped back. That
shared helper is why ACL, NNAPI and MLX admit rank-1 operands. Batched (rank > 2) operands differ by
lane. ACL's `NEGEMM` has no batched GEMM, so `AclKernelExprLane.cpp`'s `tokenContract` is restricted to
rank-2 operands and sets `lane.failed`, which the central dispatcher reads as a declined row before any
build. NNAPI's `ANEURALNETWORKS_BATCH_MATMUL` and MLX's `mx::matmul` are batch-capable and admit the
batched case. A decline must reject at admission (`BackendPlanManager#setSegmentBackendOverride` throws).

*Backend-specific parts of this former ADR are in ADR 0071 (Triton), ADR 0175 (NVRTC and PTX), ADR 0110 (Vulkan), ADR 0185 (MLX), ADR 0098 (OpenVINO), ADR 0159 (delegation backends).*

## Single-Source Op Definition and System-Wide Source Collapse (ADR-0113)

**Former status:** Proposed.

libnd4j's op and kernel source multiplies across 926 ops (214 legacy functors, 712 declarable), up to about seven
authored artifacts per op, and up to 15 execution engines, for roughly 280k LOC. The measured duplication is about
209 CPU/CUDA helper stem pairs written twice, about 85.8k LOC in 9 platform-override directories holding 952
`(op, engine)` wrappers, and 2,292 `REQUIRE_TRUE` checks. The decision is "define once, generate the cross-product":
each op is authored once as a spec, and the collapse changes only the authoring surface. No backend, no hand-optimized
kernel, no `legacy_ops.h` opNum and no type list is removed or changed. Runtime dispatch semantics are unchanged:
`KernelDispatchHelper` still selects among candidates.

**Preserved strengths:** op bodies are `#ifdef`-free and select the backend at link time; `DECLARE_PLATFORM`,
`PLATFORM_IMPL` and `PLATFORM_CHECK` register `(op, engine)` helpers; the 214 legacy functors already single-source
across `loops/cpu` and `loops/cuda`; op-codegen already single-sources the Java SD/ND namespaces.

### Layer 0 - CUDA substrate (ADR-0113 Layer 0)

- Add the additive device header `warp_reduce.cuh` (`warpReduceSum`, `warpReduceMax`, `blockReduceSum`).
- Add `SD_CUDA_DISPATCH` (about 501 sites), `SD_SMEM_SHAPE_CACHE` (about 84 sites), `makeTadPacks()` (44 files),
  and validation macros `REQUIRE_RANK_*`, `REQUIRE_SAME_SHAPE`, `REQUIRE_SAME_DTYPE`, `RETURN_OK_IF_EMPTY`.
- Consistency: the 8 files that call raw `atomicAdd` or `atomicCAS` must route through `math::atomics::sd_atomic*`.
  `sparse_blas.cu` re-implements the double CAS, which is a latent bug.
- Retyped sigmoid, GELU and RMS-norm math moves to `math/gelu_constants.h`, `sd_silu` and `sd_invRms`.

### Layers 1-4 (ADR-0113 Layers 1-4)

- **Layer 1, op declaration:** replace the `REQUIRE_TRUE` walls, the 10 duplicated loss reduction blocks
  (`loss_utils.h::applyLossReduction`, `VALIDATE_LOSS_INPUTS`, `LOSS_OUTPUT_SHAPE`), the 154 trivial shape-fns
  (`SAME_SHAPE_AS_INPUT`, `CONSTANT_SCALAR_SHAPE`) and the reduce preambles (`DECLARE_STANDARD_REDUCE_SHAPE_FN`).
- **Layer 2, generic implementation:** author the math once as an `SD_HOST_DEVICE` functor. Shared families
  `DECLARE_HELPER_MAP`, `INDEX_REMAP`, `TAD_REDUCE` and `SCATTER_ACC` consume it. The generic is the fallback for
  all 15 engines. About 87 of the 209 pairs collapse onto about four engines; 114 stay hand-written overrides.
- **Layer 3, platform overrides:** `DEFINE_PLATFORM_OP(engine, name, worker)` makes each override one line plus a
  worker. Requirements become declarative (`supportedDtypes`, `rankRange`, `contiguous`, `expectRankIn`,
  `expectContiguous`) and replace hand-written `PLATFORM_CHECK` bodies. About 25.5k wrapper LOC is collapsible, plus
  about 11k LOC of intra-worker scaffolding in about 98 files. Kernels are untouched.
- **Layer 4, loop engines:** dedupe the 95-98% identical `_bool` and `_int` iteration skeletons and the roughly 70%
  shared `reduce_{float,same,bool,long}` engines. Hard constraint: `legacy_ops.h` opNums are external ABI, serialized
  into SameDiff graphs and ndarray files. A merge must preserve every opNum and add a type-tag branch before the
  `switch`. Renumbering is silent data corruption. Layer 4 is gated on a serialized-model round-trip test. The
  `NativeOps_dsp` JNI facade is excluded.

### Coverage and what stays hand-written (ADR-0113 coverage)

About 362 of 712 declarable ops (about 51%) collapse to a single-source spec. About 350 keep a hand-written kernel
that becomes an override. These stay hand-written: warp-shuffle Welford norms; cuSolver and cuFFT paths (`lup`,
`svd`, 11 LINALG-EXTERNAL ops); sort-based ops (`nth_element`, `top_k`); shared-memory-tiled convolutions (43
CONV/POOL ops); 26 sparse kernels; 45+ LLM and attention kernels; scan and recurrence kernels (`rwkv_wkv6/7`,
`ssm_scan`, `gated_linear_attn`, 31 ops). Their wrappers still collapse under Layer 3.

### Authoring stance (ADR-0113 Appendix A)

**Hybrid-unify (A.3) is recommended.** One op-spec emits both the `SD_HOST_DEVICE` functor (the always-correct floor:
eager, every dtype, standalone calls) and the `OP_TRAIT_<category>` plus opcode registration (the fused fast lane
through `TritonIRBuilder`, `CpuIRBuilder` and `MlxIRBuilder`, gated by `isTritonMappable` over `OpCategoryTable`).
Precedence is chosen per op at DSP compile time by an ORT-style capability query: the fused emitter if the op is
trait-mappable inside a DSP segment, else a `PLATFORM_IMPL` override, else the functor. New infrastructure is the
unified spec generator and the capability partition in `DynamicShapePlanCompiler::compile()`, plus a parity test
asserting functor equals emitter. The source marks this stance "Open decision (for sign-off)". The resolver and AOT
pipeline are specified in ADR-0114.

### Rules and non-goals

- No backend is removed; all 15 engines remain override targets.
- Generic is the fallback that every engine inherits. A backend override shadows it for that backend only.
- Every collapsed op must pass on each engine it targets, not only CPU and CUDA.
- Phases are gated by the DSP regression suite, a benchmark sweep and per-backend op tests. LOC, compile-time and
  binary-size deltas are recorded before expanding.

### Phasing and risks (ADR-0113 phasing)

1. Layer 0 substrate, additive first, with the atomics and formula consistency pass.
2. Layer 3 wrapper collapse: pilot `DEFINE_PLATFORM_OP` on `mlir` or `miopen`, then the ops accelerated by 6+ backends,
   then the intra-worker family workers (`DEFINE_MKLDNN_ELTWISE` first, about 2.4k LOC).
3. Layer 2 pilots: `one_hot` (INDEX_REMAP), one segment op (TAD_REDUCE), one MAP op.
4. Layer 1 macros and the 122 composable `_bp` ops.
5. Layer 4 loop-engine dedupe, last.

Risks: validation macros in `op_boilerplate.h` and Layer 0 device headers force broad recompiles, so batch edits.
Extra nvcc routing costs compile time, so measure it. Dispatch precedence must stay well-defined once the generic
becomes a real fallback. The Layer 4 opNum ABI is a hard blocker.

**Implementation state:** Proposed. The source records no implemented layer; the coverage tables are the census.

**Open work:** sign-off on the authoring stance (A.3 recommended); the unified op-spec generator; the capability query
and partition; data-movement emitter categories for `INDEX_REMAP` and `SCATTER_ACC`, which are not emitter-backed;
a per-op eager fallback for segment-scoped emitters; the functor-equals-emitter parity test; the Layer 4 round-trip
test. The prior-art survey proposes a backend-obligation manifest and a `(init, accumulate, join)` reduction driver.
The source does not decide either.

**Rejected alternatives:** template-library only (A.1) as the whole stance, and compiler-IR only (A.2) as the whole
stance, because hot and unmapped ops still need a hand or library kernel, and eager calls still need a functor.
MLIR JIT or Triton as the mandatory generic fallback; they stay override lanes. Renumbering `legacy_ops.h` opNums.
Deleting a backend or a hand-optimized kernel.

## Kernel Expression DSL for the Emitter Lane (ADR-0116)

**Former status:** Accepted; P0 in progress (2026-10-10). Implements the emitter lane of deferred ADR-0114.

Eight emitters re-derive per-op math, so fixes drift. The decision is a three-layer kernel-authoring
DSL (domain-specific language), additive at each step. Structural kernels (matmul, flash attention,
convolution, sorts, scatter, normalization) stay hand-written.

### Layers (ADR-0116 Decision)

- Layer 1, `KernelSpec` registry: one record per op (aliases, category, `OP_TRAIT_*` mask, dtype
  mask, scalars, math). Generated specs must validate against op-local `addTraits`, never replace it.
- Layer 2, `KernelExpr`: a portable AST of about 30 node kinds. Reductions are `(init, combine,
  finalize)` triples, interpreted by `emitKernelExpr` through an `MlirEmitPolicy`.
- Layer 3, control: per-backend enablement and `handWritten(engine)` pins.

### Spec semantics contract (ADR-0116)

Interpreters must not reinterpret op semantics.

- Pairwise, threshold, clip and `reduce_max` ops use `sdMax(a, b)` = `select(a > b, a, b)` and
  `sdMin` = `select(a < b, a, b)`, never raw `MIN`/`MAX`, which propagate NaN.
- `clamp(x, lo, hi)` = `x > hi ? hi : x < lo ? lo : x`; `relu` = `x < t ? t : x`.
- `STORAGE_ROUND` marks each native rounding of a T-typed intermediate; identity for F32 and F64.

### Staged lowering (ADR-0116 S1 to S4)

S1 Semantics (`KernelSpec`, `KernelExpr`) is shared. S2 Schedule has a shared schema and per-backend
values. S3 Emission is one skeleton per category and IR family, entered only after a parity test.
S4 Target passes stay backend-specific.

### Constraints (ADR-0116)

- No emitter or kernel is removed, ever (ADR-0113); hand kernels shadow DSL emission.
- The `OP_TRAIT_*` 32-bit space is full (bit 31 used); no trait bits are added.
- Ops with non-static traits (3-input `where`) stay outside the DSL. Scalars are baked in v1.

**Implementation state:** Partially implemented; unwired except the TPU StableHLO lowering, which reads
the registry. Four headers in `graph/kernelspec/` build via `GRAPH_SOURCES`; 17 builtin specs register
by `OpDescriptor` hash. The OpCategoryTable consistency leg is asserted by
`KernelSpecCatalogConsistencyTest`. P0 fixed native divergences (sdMax/sdMin, MLX GELU, hardsigmoid
rounding, Triton SiLU clamped `exp`) and removed eager MLIREngine layer_norm/rms_norm.

**Open work:** P0 `buildOpTable` and Vulkan catalog legs; P1 Triton generic case in
`emitUnaryElementwise`/`emitBinaryElementwise`, parity-tested first; P2 CPU and Vulkan interpreters;
P3 `codegen/op-codegen` Kotlin `Op` schema fields; P4 matmul epilogues, Vulkan push constants, MLX
interpreter, integer/bool dtypes. Legacy-transform keying (`mish`, `gelu`) is open.

**Rejected alternatives:** a central traits table replacing `addTraits`; `MIN`/`MAX` for native
max/min; DSL emission of structural kernels; `std::call_once` registration (it masks the first error).
