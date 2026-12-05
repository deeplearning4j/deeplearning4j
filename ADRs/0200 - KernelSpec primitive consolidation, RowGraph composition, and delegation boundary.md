# ADR 0200: KernelSpec primitive consolidation, RowGraph composition, and delegation boundary

## Status

Proposed (2026-11-27).

Amended 2026-11-27: Decision 6 adds seven invariants that bind every work unit and header window. Covered: extent independence, one admission predicate, widen-only node dtypes, emulator-removal coverage, resolution vs fallback, persisted-cache invalidation, and equivalence before deletion. The acceptance metrics and verification backends were extended to match.

Amended 2026-11-27 (second): Decision 7 and Phase 0 are added and run before `HW-1`. Types, admission and lane tests each get one author, so that a compiled-path failure can only be a native op bug, a row-expression bug or a per-backend primitive bug (Context item 6). The evidence cited under Decision 6 invariant 2 is corrected: the k13 cells first cited there rooted to test defects, not to a census-vs-runtime split.

Builds on and consolidates:
- ADR 0141 (*One Meta Emitter*)
- ADR 0155 (*Derived registration for delegation backends*)
- ADR 0156 (*RowGraph composite programs*)
- ADR 0158 (*NORM region for delegation backends*)
- ADR 0159 (*Delegation op inventory and unified backend builder contract*)
- ADR 0182 (*NaN, tie, and index-reduction contracts*)
- ADR 0184 (*KernelSpec scope: delegation is an op list, rows compose primitives*)
- ADR 0194 (*Compiled kernels read runtime shape info*)
- ADR 0195 (*Per-backend pipelines and scheduled header windows*)
- ADR 0196 (*Project-owned log2 and log10 in templatemath*)

---

## Context

The goal of KernelSpec (ADR-0141 / ADR-0184) was to express ops declaratively over a small, reusable primitive alphabet so that fixing a primitive or a lowering rule fixes whole families of ops across every backend, while delegation backends simply match their vendor op list.

An architectural audit of the live tree on 2026-11-27 shows why day-to-day work still gets stuck fixing issues **op by op**:

1. **Op-family proliferation in the middle layer:**
   While the bottom primitive alphabets are compact (~86 `ExprOp`s in `libnd4j/include/graph/kernelspec/KernelExpr.h:98-643`, 27 `TensorOp`s in `libnd4j/include/graph/kernelspec/KernelLaneTables.h:228-265`) and emitter lanes rarely switch on `opName`, the middle dispatcher layer has expanded into:
   - **49 `RowProgramKind` values** (`libnd4j/include/graph/kernelspec/RowDispatch.h:148-197`), including many single-op or tiny-family kinds (`VISION_EMBEDDING_MERGE`, `TAD_SLOT_MOVE`, `INDEPENDENT_COPY`, `PAGED_KV_APPEND`, `KV_CACHE_UPDATE`, `KV_SCATTER`, `KV_SCATTER_DYNAMIC`, `ONE_HOT`, `EYE`, `SEQUENCE_MASK`, `LINSPACE`, `SHAPE_METADATA`, `BROADCAST_SHAPE`, `REDUCTION_SHAPE`, `DTYPE_LIMIT`, `FILL`, `SCALAR_FILL`, `ROTATION`, `POSITION_BIAS`, `TOKEN_FILTER`, `TOKEN_SAMPLER`, `SPATIAL_TRANSFORM`, `CTC`, `LINALG`, `TRIANGULAR_SOLVE`);
   - **~20 family-specific expansion enums and recipe fields** bolted directly onto `struct KernelSpec` (`KernelSpec.h:667-1999`);
   - **35 `*Templates.h`**, **24 `*StageHooks*`** (17 families in `FamilyStageHooks.h:44-60`), **56 `*Contract*`**, and **30 `*Region*`** files under `libnd4j/include/graph/kernelspec/`;
   - **Central multiplexer files** totaling >2.7 MB: `KernelSpecOpTable.cpp` (621 KB), `ProgramPrimitives.cpp` (503 KB), `KernelTemplates.h` (349 KB), `RowDispatchTemplates.h` (332 KB), `RowDispatchSelect.cpp` (309 KB), `RowDispatch.cpp` (292 KB), `RowGraph.cpp` (287 KB).

2. **`RowGraph` composition is incomplete and under-adopted:**
   - Only ~60 declared `RowGraph`s exist in `RowGraph.cpp:4467-4519`.
   - `RowGraphMaterializer::loop` (`U7b`, `RowDispatchSelect.cpp:5061-5068`) lowered `Kind::LOOP` for 1 consumer (`ctc_loss`), `moreResults` (`D2`) has 1 consumer (`fused_gemm_swiglu_bp`), and `Kind::STORE_AT` / `Kind::KEYED_FOLD` still decline unconditionally pending `U7c`.
   - `IArgVariants` (`IArgVariants.h:54-73`) can only select single-output `ExprGraph` MAP bodies — never a `RowGraph`, a multi-result body, or a `NormProgram`.
   - `RowGraph` lacks conditional/optional nodes, forcing 4–10 duplicated static graphs per op (`kPointwiseConv2d*Graph` × 4, `kFusedNormQuantize*Graph` × 4, `kClipByNorm*Graph` × 8, `kNorm*Graph` × 10) and blocking recurrent/attention/quantization ops documented across `KernelSpecRows{AT,AU,LY,MO,QT,RC,SM,VL}.cpp`.

3. **Dual source of truth in `ProgramPrimitives.cpp` across two incompatible lane worlds:**
   - Position-based SIMT lanes (`CPU-MLIR`, `Triton`, `NVRTC`, `PTX`, `Vulkan`, `LevelZero`, `Hexagon`) vs. whole-tensor graph lanes (`OpenVINO`, `oneDNN Graph`, `MLX`, `NNAPI`, `ACL`, `StableHLO`) split every non-elementwise `RowProgramKind` into two lowering paths (or whole-space declines).
   - `ProgramPrimitives.cpp` (503 KB) manually transcribes file:line token checks across `(49 RowProgramKinds × {WHOLE, POSITION})`, while only ~10 of 17 stage-hook families actually consult `programAdmissionOn<>`.

4. **Delegation backends pay a triple tax (compiler emulation + 16 region protocols + host fixups):**
   - Graph delegation lanes act as general-purpose compilers over `ExprOp` + `TensorOp`: `OpenVinoKernelExprLane.cpp` (569 KB, including 16-bit limb `i64`-on-`i32` emulation at `:1900`, Snippets register-pressure splitters at `:3569`, probe-compile caches at `:9326`), `OneDnnGraphKernelExprLane.cpp` (442 KB, including runtime NaN probes at `:5201`, host NaN repair passes at `:5505`, and a `SOFTMAX` fusion matcher at `:6653` that went dormant because `sdExp` micro-expansion broke pattern adjacency), `MlxKernelExprLane.cpp` (253 KB, soft binary64 at `:2251`), `NnapiKernelExprLane.cpp` (150 KB, BF16 LUT widener at `:2178`), `AclKernelExprLane.cpp` (135 KB).
   - `RowDispatch.cpp:659-1730` maintains 16+ bespoke `*RegionMapping` schemas (`CONTRACT/1`, `NORM/1`, `LAYOUT/1`, `RESAMPLE/1`, `WINDOW`, `REDUCE/1`, `INDEX_READ`, `TERNARY_SELECT/1`, `ELEMENTWISE_BINARY`, `DENSE_RECURRENCE/1`, `LINALG/1`, `CTC/1`, `SPATIAL_TRANSFORM/1`, `ATTENTION/1`, `ORDER/1`, `CAST/1`, `FILL/1`).
   - Eager delegation backends (`ops/declarable/platform/{mkldnn,cudnn,miopen,armcompute,accelerate,mps}`) still carry ~1.5 MB of vendor primitive wrappers plus `VendorNativeFixup.h` (36 KB) per-element host repair passes, and graph-partition lanes bridge eager tables with `kGraphPartitionRowDivergesBit` (`DelegationBackendMappings.h:69-70`).

5. **Native op quirks leak into `ExprOp` and block primitive sharing:**
   - `ExprOp` carries op-shaped / native-emulation leaves (`STORAGE_ROUND`, `EXP_SCALED`, `FAST_EXP`, `FAST_EXP_APPROX`, `SQRT_SEED`, `INPUT_SHIFTED`, `INPUT_LAST_AXIS_AT`, `BOUNDED_LOOP`).
   - Minor native divergences (`-1e9` vs `-inf` attention mask sentinels, left vs right causal alignment, `T` vs `AccT` accumulation, ad-hoc RNG seeds in `gpu_top_{k,p}_sample` vs `token_sample` vs `dropout`) block dozens of ops from reusing shared compositions.

6. **The failures that reach the middle layer are not expression or primitive bugs.**
   The 2026-11-27 k13 batch-1 run (`run_test_batch.sh cpu k13-lanes1`, nd4j-native) rooted as follows:

   | Layer | Roots |
   |---|---|
   | Native op | `sru_bp` / `lstmLayer_bp` / `lokr_matmul_bp` mixed-float bodies (one root); `pointwise_conv2d` with a rank-0 bias (`addBias` → `strideAt`) |
   | Row expression | 0 |
   | Per-backend primitive | 0 |
   | Middle layer (describer, part builder, schedule) | `separableConvolutionPart` left `compute`/`storage` unbound, so every part's lane saw `UNKNOWN` (fixed by a hand copy, `RowDispatch.cpp:3563-3567`); `forwardScheduleOf` carried its own `inputType == weightType` rule that rejected native's mixed float GEMM (`ConvolutionSchedule.cpp:294-304`) |
   | Test harness | the FP8 oracle ran out of place on oneDNN while the call under test ran in place on native; CPU_MLIR cells asserted `requireCompiled` before any warm-up; `integerOutputCellsAreNotAdmitted` hand-pinned a non-admission that the widened integer path had made stale; `pointwiseLaneParity[385]` (Triton) built the JVM-wide row census lazily inside its own COMPILE diagnostics scope, so ~9,000 other engines' and dtypes' probe events (1780 s) failed its "no EXPAND" assertion (`KernelSpecContract.java:330-339`) |

   Across the tree there are 308 hand assignments of `.compute`, `.storage` or `.accumulator` in 65 files under `graph/kernelspec/`. That is the measured count of the `\.(compute|storage|accumulator) = ` form; `->compute =` and `.work =` forms are extra. They split into 80 declared `KernelComputeType` rule tags, 139 copies, 28 central-function calls, 47 family-local rules, 11 lane-emitter internals and 3 unclear (`.kompile/worker-reports/adr0200-wu01-hand-typing-inventory.md`). There are also ~67 hand-written `*LaneParityTest` classes, each with its own case list, warm-up, engine pin and oracle. Each is an independent place for an op to go wrong. Phases 1–5 remove the family layer eventually, but until then every new or migrated row reproduces these two classes. Decision 7 and Phase 0 remove them first.

---

## Decisions

### Decision 1: Complete `RowGraph` as the universal composition IR

`RowGraph` is upgraded with five orthogonal capabilities so that **no new op-family `RowProgramKind`, `*Contract`, or `*StageHooks` is ever needed again**:

1. **Lower `STORE_AT` and `KEYED_FOLD` in `RowGraphMaterializer` (`U7c`):**
   - `RowGraphNode::Kind::STORE_AT` lowers to the unified `SCATTER` primitive (with optional mutable-input sink semantics when targeting a mutable input buffer like KV pools).
   - `RowGraphNode::Kind::KEYED_FOLD` lowers to a keyed reduction/scatter-fold over a group/key index tensor (unblocking group-wise quantization `fp8_quantize` mode 2, segment/unsorted-segment ops, and sparse folds).
2. **Conditional / optional nodes (`RowGraphNode::guard`):**
   - Add an optional compile-time/slot-time predicate `RowNodeGuard` on `RowGraphNode` (checking `bArg`, `iArg == v`, `iArg != 0`, `inputPresent(idx)`, `outputPresent(idx)`, or `shapeAxisEq(idx, axis, v)`), evaluated once during `describeRowGraphNodes` before materializing the node, with an explicit fallback `RowValue` when skipped.
   - Replaces static graph proliferation (`kPointwiseConv2d*Graph`, `kFusedNormQuantize*Graph`, `kClipByNorm*Graph`, `kNorm*Graph`) with single parameterized `RowGraph` definitions and unblocks flag-driven recurrent and attention cells (`lstmBlockCell`, `gru`, `sru`, `shared_kv_attention`).
3. **Generalize `IArgVariants` beyond single-output `ExprGraph` MAP bodies:**
   - Extend `IArgVariantFamily` (`IArgVariants.h`) so `build(...)` may populate either a `KernelExpr` body (single- or multi-output), a `const RowGraph*` composite, or any core primitive contract.
   - Move `iArgVariantRow(...)` lookup up from `describeMap` (`RowDispatchSelect.cpp:89`) to the top of `dispatchSlot` so every `RowProgramKind` benefits uniformly.
4. **Heterogeneous-dtype multi-result bodies and nodes:**
   - Allow `KernelSpec` MAP bodies and `RowGraph` `CALL`/`LOOP` nodes to declare per-output `DataType` and per-output shape rules independently (generalizing `RowGraphNode::moreResults` and `KernelOutputSpec`).
   - Unblocks `fp8_quantize` (`INT8` codes + `FLOAT32` scales), `center_and_sharpen_bp`, `two_way_cross_attention`, `windowed_attention`, `causal_conv1d`, and `top_k` inside `RowGraph`.
5. **Uniform `ARG_PARAM`, `OUTPUT_EXTENT`, `INPUT_EXTENT`, and `INPUT_SCALAR` leaves:**
   - Bind integer arguments (`ARG_PARAM`), tensor shape extents (`OUTPUT_EXTENT`, `INPUT_EXTENT`), and rank-0 scalar tensor values (`INPUT_SCALAR`) uniformly across `MAP`, `CONSTANT_GENERATION`, and `RowGraph` via the ADR-0194 runtime shape/arg table (`RuntimeShapeTable.h`).
   - Unblocks `hann_window`, `hamming_window`, `blackman_window`, `mel_filterbank`, `timestep_embedding`, `per_layer_embedding`, and `shared_kv_attention`.

### Decision 2: Collapse `RowProgramKind` from 49 down to 10 core primitives

Every `RowProgramKind` in `RowDispatch.h:148-197` is classified into one of three dispositions:

| Disposition | Count | Kinds |
|---|---|---|
| **Retained core `RowProgramKind`** | **10** | `NATIVE`, `MAP`, `REDUCE`, `SCAN`, `CONTRACT`, `LAYOUT`, `SCATTER`, `ORDER`, `RANDOM_GENERATION`, `ROW_GRAPH` |
| **Folded into `MAP`** (using `OUTPUT_COORD` / `OUTPUT_EXTENT` / `INPUT_EXTENT` / `ARG_PARAM` / `NARROW`) | **14** | `CAST`, `FILL`, `SCALAR_FILL`, `ARITHMETIC_SEQUENCE`, `ONE_HOT`, `EYE`, `SEQUENCE_MASK`, `LINSPACE`, `SHAPE_METADATA`, `BROADCAST_SHAPE`, `REDUCTION_SHAPE`, `DTYPE_LIMIT`, `ROTATION`, `POSITION_BIAS` |
| **Unified into `CONTRACT` or `SCATTER`** | **10** | Into `CONTRACT`: `MATMUL`, `EINSUM`, `CONVOLUTION`, `WINDOW`<br>Into `SCATTER`: `SCATTER_UPDATE`, `SCATTER_INDEX`, `KV_CACHE_UPDATE`, `KV_SCATTER`, `KV_SCATTER_DYNAMIC`, `PAGED_KV_APPEND`, `TAD_SLOT_MOVE`, `INDEPENDENT_COPY` (note: `INDEPENDENT_COPY` is multi-pair identity `MAP` or `ROW_GRAPH` of `identity`; `KV_CACHE_UPDATE` / `KV_SCATTER` are owner-computes `MAP` with `INPUT_GATHER` + `SELECT`; `KV_SCATTER_DYNAMIC` / `PAGED_KV_APPEND` / `TAD_SLOT_MOVE` / `SCATTER_UPDATE` / `SCATTER_INDEX` share one `SCATTER` primitive) |
| **Demoted to `ROW_GRAPH` composites** | **15** | `NORM`, `LOSS_REDUCTION`, `ATTENTION`, `ATTENTION_BP`, `TRIANGULAR_SOLVE`, `DENSE_RECURRENCE`, `RECURRENT_SCAN`, `TOKEN_FILTER`, `TOKEN_SAMPLER`, `VISION_EMBEDDING_MERGE`, `CTC`, `OPTIMIZER_UPDATER`, `SPATIAL_TRANSFORM`, `COMPACTION`, `LINALG` |

Target end-state for `libnd4j/include/graph/kernelspec/`:
- `FamilyStageHooks.h` shrinks from **17** family headers to at most **6** (`Reduce`, `Scan`, `Contract`, `Layout`, `Scatter`, `Order`, `Random` — `MAP` and `ROW_GRAPH` live in core dispatch).
- Single-op stage hooks deleted outright: `VisionEmbeddingMergeStageHooks.h`, `TadSlotMoveStageHooks.h`, `IndependentCopyStageHooks.h`, `PagedKvAppendStageHooks.h`, `KvCacheStageHooks.h`, `ShapeConstantStageHooks.h`, `SpatialTransformStageHooks.h`, `CtcStageHooks.h`, `TokenStageHooks.h`, `UpdaterStageHooks.h`, `LossStageHooks.h`, `AttentionStageHooks.h`, `AttentionBpStageHooks.h`.
- `struct KernelSpec` sheds ~15 bespoke expansion enums/structs in favor of one tagged program union (`MapSpec | ReduceSpec | ScanSpec | ContractSpec | LayoutSpec | ScatterSpec | OrderSpec | RandomSpec | RowGraphSpec`).

### Decision 3: Replace `ProgramPrimitives.cpp` manual transcription with direct template queries

`ProgramPrimitives.cpp` (503 KB) exists only because admission checks were scattered across 49 `RowProgramKind`s and 17 `*StageHooks.h`. Once `RowProgramKind` is reduced to the 9 executable core kinds (`MAP`..`ROW_GRAPH`):
- Each of the 9 core lowering modules implements one `requiredPrimitives(const RowDispatch&, ProgramLanePresentation)` function alongside its admission/emission code (single source of truth).
- `ProgramPrimitives.cpp`'s 503 KB hand-transcribed `file:line` table and `PP_UNDECLARED` scaffolding are deleted; `ProgramAdmission.h` becomes a thin dispatcher over the 9 core primitive queries.
- `ROW_GRAPH` admission is purely recursive: a `ROW_GRAPH` is admitted iff every materialized child node's core primitive is admitted on the lane (and for `LOOP` nodes, the lane supports `TensorOp::LOOP` or staged host-driven loop execution).

### Decision 4: Enforce a hard compiler-lane vs. delegation-backend boundary

We separate **compiler lanes** from **delegation backends** cleanly (extending ADR-0184):

1. **Compiler lanes** (`CPU-MLIR`, `Triton`, `NVRTC`, `PTX`, `Vulkan`, `LevelZero`, `StableHLO`, `Hexagon`):
   - Implement the 9 core primitives via `ExprOp` + `TensorOp` (`RowDispatch.h` Section 5).
   - Execute any `ROW_GRAPH` by lowering its materialized primitive nodes (and fusing adjacent `MAP`/contraction stages via the existing range/fusion planner).
   - Remain the universal fallback for any dtype or op a delegation vendor does not natively support.

2. **Delegation backends** (`oneDNN` eager + graph, `OpenVINO`, `ACL` eager + graph, `NNAPI`, `cuDNN`, `MIOpen`, `Accelerate`, `MPS`, `MLX`):
   - **No software emulation inside delegation lanes:** Delegation lanes MUST NOT carry software carrier/type emulators for dtypes the vendor SDK does not natively support. Specifically:
     - Retire OpenVINO's 16-bit limb `i64`-on-`i32` emulator (`OpenVinoKernelExprLane.cpp:1900`), MLX's software `binary64` emulator (`MlxKernelExprLane.cpp:2251`), and NNAPI's BF16 lookup-table widener (`NnapiKernelExprLane.cpp:2178`).
     - When a call uses a dtype the vendor lacks, the delegation lane declines cleanly (`VendorOpOutcome::REJECT` on the dtype) and the DSP / graph resolver routes that slot to the backend's compiler lane (`CPU-MLIR`, `Triton`, `Vulkan`, etc.) — **never** by narrowing `DECLARE_TYPES`.
   - **Pre-expansion canonical subgraph matching (replaces 16 `*RegionMapping` protocols):**
     - Vendor fusion and delegation matching (`SOFTMAX`, `SDPA`, `LayerNorm`, `RMSNorm`, `MatMul+Bias+Act`, `Conv+Bias+Act`, `LSTM`/`GRU`, `Resize`, `LRN`) MUST run on the **canonical `RowGraph` / core-primitive IR *before* transcendental or rounding micro-expansion** (such as `sdExp`, `ConversionCompositions`, or `STORAGE_ROUND` lowering).
     - This immediately revives dormant matchers (e.g., `OneDnnGraphKernelExprLane.cpp:6653`'s `SOFTMAX` matcher), eliminates 16 bespoke `*RegionMapping` projectors in `RowDispatch.cpp:659-1730`, and unifies eager + graph delegation onto one vendor matcher table per engine (eliminating `kGraphPartitionRowDivergesBit` drift between eager and graph tables in `DelegationBackendMappings.h`).
   - **Retire `VendorNativeFixup.h` per-element host repair passes where ADR-0184 parity bounds apply:**
     - Under ADR-0184's 2026-11-25 amendment (no pre-call per-element domain scans; vendor accuracy is held to declared parity bounds in `TranscendentalUlpBounds.h` / `NumericsPermission.h`), remove redundant host-side `fixupEdges` / `fixupIndexed` second passes in `VendorNativeFixup.h` and `OneDnnGraphKernelExprLane.cpp:5505` for ops governed by declared parity bounds, retaining exact repair only where an explicit bit-exact integer/index contract requires it (e.g., `ARGMAX`/`ARGMIN` tie-break if not natively satisfied, or route to compiler lane instead of paying a host sync + second pass).

### Decision 5: Harmonize native op quirks that block primitive sharing

Instead of adding op-specific `ExprOp`s or duplicating contracts for historical C++/CUDA divergences, standardize the underlying native op contracts (updating both CPU and CUDA helpers together so native == reference == every lane):

1. **RNG stream source unification (`RandomGenerationContract.h`):** Unify `gpu_top_k_sample` / `gpu_top_p_sample` (`seed ^ 0xdeadbeef`) onto `describeRandomStreamSource` as a named stream policy (`LOCAL_SEED_PAIR` alongside `CONTEXT` and `LOCAL_ROOT_SEED`) rather than blocking sampler composition.
2. **Attention & softmax masking normalization:** Keep explicit mask-value and alignment parameters as data inputs to the canonical `RowGraph` attention composition (no separate `AttentionContract` per attention variant; `vlm_cross_attention`, `shared_kv_attention`, `windowed_attention`, `cascade_attention`, `turbo_quant_attention`, `paged_attention`, `kv_cache_attention`, `two_way_cross_attention` all lower as `RowGraph` compositions over `CONTRACT`, `MAP`, `REDUCE`, `LAYOUT`).
3. **Eliminate op-specific `ExprOp` leaks:**
   - Replace `INPUT_SHIFTED` (`cross`, `pre_emphasis`) with standard `INPUT_GATHER` over `OUTPUT_COORD` (already supported by every lane).
   - Replace `INPUT_LAST_AXIS_AT` with `INPUT_GATHER` over `OUTPUT_COORD`.
   - Deprecate `BOUNDED_LOOP` inside scalar `ExprGraph` once `vision_embedding_merge` moves to a `RowGraph` over `SCAN` (`cumsum`) + `MAP` (`INPUT_GATHER` + `SELECT`), keeping scalar `ExprGraph` strictly acyclic.
   - Audit `FAST_EXP`, `FAST_EXP_APPROX`, `EXP_SCALED`, and `SQRT_SEED` — replace with canonical `EXP` / `SQRT` where ADR-0196 / declared ULP bounds already govern accuracy.

### Decision 6: Invariants every unit preserves

Consolidation changes *where* an op is described. It never changes *what* the op computes or which calls it accepts. These seven invariants bind every work unit and every header window. A unit that cannot keep one stops and reports; it never relaxes the invariant.

1. **Extent independence and artifact identity (ADR-0194).**
   - Every core primitive and every `RowGraph` materialization emits extent-independent artifacts.
   - Extents reach kernels as runtime interface values from `RuntimeShapeTable`.
   - No lowering, guard or matcher folds an extent value into a compiled artifact or its cache key.
   - `RowNodeGuard` may test op attributes (`bArg`, `iArg`), operand presence and dtype. It must not test extent values:
     - `AXIS_EQ(idx, axis, v)` as listed in `HW-1` would make the materialized graph, and so the artifact, a function of an extent.
     - Express such a case as a runtime `SELECT` inside the node body, or as a predicate on the plan's existing shape class (rank, unit-axis/broadcast pattern). Never use a raw extent value.
   - The delegation matcher (`WU-4.1`) matches on structure and dtype, not extents. A vendor that runs only fixed extents declines that call at admission. It does not get a matcher specialization.
   - Witness: for every migrated family on every compiler lane, the ADR-0194 artifact-identity check passes. Two calls that differ only in extents share one compiled artifact and one cache entry.

2. **One admission predicate, census included (extends Decision 3).**
   - The coverage census, runtime admission and emission call the same per-primitive query.
   - The census admits by typing at sample shapes and never runs emission (`KernelLaneCoverage.h:73-78`), so census and runtime `probeEmission` can drift apart, and nothing measures the gap today.
   - Correction (second amendment): the k13 cells first cited here as a disagreement rooted elsewhere.
     - `ConvolutionBiasStageLaneParityTest` cpu_mlir `conv2d`/`sconv2d`/`deconv2d` F16 and `conv2d` I32 with an F32 bias ("DSP plan did not compile"): the test asserted `requireCompiled` before any warm-up; it fails the all-HALF control too.
     - `PointwiseConv2dLaneParityTest#integerOutputCellsAreNotAdmitted`: the census was right (`pointwiseConv2dDomain` plus the integral signature); the hand pin was stale.
     - No confirmed disagreement has been observed yet. `WU-0.3` makes it measurable.
   - After `WU-3.1`, a census ADMIT that runtime admission declines fails `KernelPrimitiveConformance`. It is never booked as a lane gap.

3. **Widen-only dtype contract per node.**
   - Every `RowGraph` node and core-primitive payload states its storage, compute and accumulation types explicitly: `RowResultType`, plus an `AccT` for each `REDUCE`, `SCAN` and `CONTRACT`.
   - Composition follows the op's native shape function exactly:
     - a floating gradient keeps its operand's type;
     - a non-floating gradient takes the joined floating type (`widened_gradient_operands.h`, `operand_gradient_type.h`);
     - mixed-type operands are staged into one compute type before any single-storage helper (`ValueInputStage`, `SparseOperandStage`), never reinterpreted through `bufferAsT`.
   - No unit narrows `DECLARE_TYPES`, a lane dtype mask or a node result type to make a migration pass.

4. **Removing an emulator never removes an (op, dtype, device) cell (precondition on Decision 4).**
   - Before a delegation lane drops a software emulator (OpenVINO i64 limbs, MLX soft binary64, NNAPI BF16 LUT), the census must show that every (op, dtype) cell the emulator served is admitted by a compiler lane on the **same device**, reachable by the DSP resolver at admission time.
   - If no same-device compiler lane exists, the emulator stays until one does. Example: MLX on `apple-m` for `DOUBLE`. Cross-device routing is not a substitute.
   - The unit reports its census delta. Zero cells may move from ADMIT to uncovered.

5. **Routing is resolution, never fallback.**
   - A delegation decline happens at admission/probe time. The resolver picks the next admitted lane before execution starts.
   - No unit adds any of: a post-start fallback, a slot-by-slot reroute, a forced `GraphExecutionMode`, a DSP disable, or a mid-inference plan-cache clear (AGENTS.md).
   - A lane that admits a call and then fails at compile or execute has a bug in that lane: `markFailed`, then throw.

6. **A lowering change invalidates persisted artifacts.**
   - Every unit that changes the emitted program for an existing row bumps the lowering identity that the persisted caches key on:
     - the DSP plan disk cache (ADR-0093);
     - the Vulkan SPIR-V and pipeline caches (ADR-0115);
     - the OpenVINO compile cache (`INC-6e9d668e0651`);
     - the Triton, NVRTC and PTX caches.
   - A cache written by the old lowering is then never loaded by the new one.
   - Evidence from a run whose diagnostics show a disk-cache HIT across a lowering change is invalid.

7. **An old path is deleted only after an equivalence witness.**
   - Each migration keeps the old `RowProgramKind` path compile-valid and live until a per-row equivalence run shows two things:
     - the new lowering matches the old on every lane that admitted the old one, either bit-identical or within the row's declared parity bound;
     - no lane lost admission.
   - Only then does `HW-2` delete the old path.
   - Performance-sensitive families (attention, norms, GEMM/conv epilogues, decode) must also, before their old hooks are deleted, pass the DSP regression gate (`/regress`) and a `--tokens 250` benchmark (`/bench`) with no regression.

### Decision 7: Types, admission and lane tests each have one author

After Phase 0, a compiled-path failure has exactly three possible homes: a native op bug, an expression bug in a row body, or a per-backend primitive-cell bug. Every other class is either structurally impossible or fails at catalog init.

1. **One typing pass (`RowTyping`).**
   - After describe and before admission, one pass computes storage, compute and accumulator types for every `RowDispatch`, every composite part and every `RowGraph` node.
   - It uses only the central type system: `resultType`, `operandGradientType`, `valueInputJoinType`, `matmulGemmAccumulator`, `floatAccumulatorOf`, `convolutionComputeType`.
   - Describers, stage hooks, schedules, part builders and region mappings stop assigning `.compute`, `.storage` and `.accumulator`.
   - `HW-1`'s `RowResultType` names *which* rule a node uses (`INFER_FROM_CALL`, `SAME_AS_INPUT`, `FIXED_DTYPE`, `PARENT_OUTPUT`). The pass evaluates it. A node never carries a hand-computed concrete type.
   - Catalog init runs the pass over every row at every declared dtype signature. It fails on any `UNKNOWN`, or on any node whose type the pass cannot derive, naming the row and the node. The separable-part defect of Context item 6 becomes one init failure instead of a failure per lane test.
   - Invariant 3 (widen-only) is checked here, once: the pass result is never narrower than the op's native shape function's type for the same call.
2. **Schedules choose geometry, never types.**
   - A family schedule (`ConvolutionSchedule`, GEMM, attention, norm) reads the types the pass produced. It chooses expansion, tiling and staging.
   - It may reject only by naming a primitive cell the lane lacks, for example `CONTRACT(left, right, acc)` on lane L. That rejection is a primitive-coverage fact the census sees.
   - Dtype-legality rules inside schedules are deleted or moved into the pass.
3. **One admission entry point.**
   - Census, runtime admission and emission call one function per (row, lane, signature). Invariant 2 states the rule; `WU-0.3` implements it.
   - A census verdict stays `CENTRAL_TYPED_ADMISSION` only where the host genuinely cannot emit for the lane (`KernelLaneCoverage.h:73-78`). The generated harness (item 4) turns every such ADMIT into a runtime check.
4. **One generated lane harness.** `KernelSpecLaneRowParityTest` becomes the single lane-parity runner.
   - Cases are row × admitted lane × declared dtype signature × layout (C, F, offset view, stepped view) × in place / out of place, generated from the catalog and the census.
   - The oracle is native eager on the identical call: same in-place-ness, same engine pin.
   - Warm-up, `requireCompiled`, the coverage-contract assertion and diagnostics capture happen in the harness, once.
   - Expected admission comes from the census, never from a hand pin.
   - The per-op `*LaneParityTest` classes migrate into row sample declarations. A class is retired only when its hand-off report maps every one of its cases to a generated case. Invariant 7 applies to tests too: no case is lost.
5. **Primitive cells are tested once.**
   - `KernelPrimitiveConformanceTest` covers every (primitive, lane, dtype signature) cell the rows use.
   - A row that fails while all of its primitive cells pass has an expression bug. A failing cell is that lane's primitive bug. There is no third place to look.
6. **Every RED is tagged with its layer.**
   - Hand-off reports and the coverage ledger tag each failure `NATIVE`, `EXPRESSION`, `PRIMITIVE:<lane>`, `MIDDLE` or `HARNESS`.
   - After Phase 0, a `MIDDLE` or `HARNESS` RED means something escaped items 1–4. The fix goes into the pass, the admission function or the harness, not into the op.

---

## Implementation Plan (Agent Work-Unit Ledger)

This plan follows **ADR-0195** (*Per-backend pipelines and scheduled header windows*):
- Widely included header edits (`RowGraph.h`, `KernelSpec.h`, `RowDispatch.h`, `IArgVariants.h`, `KernelExpr.h`, `KernelLaneTables.h`, `RowDispatchTemplates.h`) are grouped into **three explicit Header Windows (`HW-1`, `HW-2`, `HW-3`)**.
- All other work runs in **normal working rounds** (`.cpp` / `.cu` / isolated new headers) with **disjoint file ownership** so multiple implementation agents can execute units in parallel without edit-lock contention.
- **Mandatory rules for every agent executing any unit below:**
  - Never narrow `DECLARE_TYPES` or dtype masks; always widen or route cleanly to compiler lanes.
  - Never force `GraphExecutionMode.SLOT_BY_SLOT`, disable DSP, or clear DSP plan cache mid-inference.
  - Never run `ccache -C`, `git checkout <file>`, `git reset --hard`, `git stash`, or `make`.
  - Verify touched C++/CUDA/Vulkan files with `lsp action=check` before handing off to a build round.
  - Build and test strictly via `tools/agent-workflow/native_build.sh`, `pt_test_compile.sh`, and `run_test_batch.sh` (delta tests only; never run full registration gate unless requested).
  - Build/verify pipeline order per ADR-0195: `cpu` → `cuda` → `vulkan` → `levelzero`.
  - Syntax-check every backend that compiles a touched file, not only those four. That means `tpu` (StableHLO), `cuda-cudnn` (MLX CUDA), `zluda-miopen` and `cpu-selective` too (`.kompile/lsp-check.json`). Selective builds must keep `NOT_EXCLUDED` guards consistent when a kind or hook is deleted.
  - Hold every Decision 6 invariant. A unit's hand-off report states its census delta (cells gained/lost per engine), its equivalence-witness result, and any lowering-identity bump.
  - Hold Decision 7. From Phase 0 onward no unit assigns a node or part type by hand, and every hand-off report tags each RED with its layer.

---

### Phase 0: One author for types, admission and lane tests (Decision 7)

**Goal:** remove the two failure classes that drive op-by-op fixing (Context item 6) before any new composition capability lands. Phase 1 adds surface; Phase 0 makes that surface type-safe and uniformly tested. Start gate: k13 closed.

#### Working Round 0 (Parallelizable — 3 agents, disjoint files; no header window)

- **Unit `WU-0.1`: `RowTyping` pass and init validator**
  - **Files:** new `graph/kernelspec/RowTyping.h` (included only by the files below), new `impl/RowTyping.cpp`, the single call site in `impl/RowDispatchSelect.cpp` (after describe, before admission), catalog-init validation in `impl/KernelSpec.cpp`.
  - **Phase-in (invariant 7):** the pass first runs in witness mode. It computes types and compares them with the existing hand assignments for every row and signature. Every mismatch is root-caused:
    - a hand assignment that is narrower or `UNKNOWN` is an existing bug, and the pass wins (widen-only);
    - a pass result that is narrower is a pass bug.
  - **Done when:** witness mode shows 0 unexplained mismatches, and the validator finds 0 `UNKNOWN` on the cpu, cuda and vulkan catalogs.
- **Unit `WU-0.2`: Delete hand type assignments and schedule type rules** (after the `WU-0.1` witness is clean; up to 3 agents in disjoint file batches)
  - Batch A: `RowDispatch.cpp`, `RowDispatchStages.cpp`, `RowDispatchSelect.cpp`, `ConvolutionSchedule.cpp`, `ConvolutionContract.cpp`.
  - Batch B: `impl/*StageHooks.cpp` and `impl/*Region*.cpp`.
  - Batch C: `KernelSpecOpTable.cpp`, `KernelSpecRows*.cpp`, `KernelSpecPilots.cpp`, `KernelSpecFusedMembers.cpp`.
  - Header-resident assignments (`KvCacheStageHooks.h`, `AttentionBpTemplates.h`, `RowDispatchTemplates.h`, and the rest) are not edited in a working round. They join `HW-1` as change 5.
  - **Done when:** the only `.compute` / `.storage` / `.accumulator` assignments left under `graph/kernelspec/` are in `RowTyping.cpp` and lane-emitter internals; witness types are unchanged; the ledger has not decreased.
- **Unit `WU-0.3`: One admission entry point**
  - **Files:** `graph/dispatch/impl/KernelLaneCoverage.cpp`, `impl/ProgramAdmission.cpp` (or the runtime admission call site it dispatches to).
  - The census calls the runtime admission function. Where the host can emit for the lane, the census also runs emission and books the central emission witness. `CENTRAL_TYPED_ADMISSION` remains only for device-coupled lanes.
  - **Done when:** the census-vs-runtime disagreement count is reported per engine by the harness, and it is 0.
- **Unit `WU-0.4`: Generated lane harness, conv pilot** (in parallel with `WU-0.1`)
  - **Files:** `platform-tests/.../KernelSpecLaneRowParityTest.java` and new harness support classes beside it.
  - **Pilot:** fold `ConvolutionBiasStageLaneParityTest`, `PointwiseConv2dLaneParityTest`, `ConvGemmLaneParityTest`, `Deconv2dTfIntegerLaneParityTest` and `Deconv3dTfIntegerLaneParityTest` into generated cases, with a case-by-case mapping in the hand-off report. The remaining classes migrate during Phases 1–2, one family per unit, as each family is touched.
  - **Done when:** every pilot case maps to a generated case, and the harness runs on `-Dbackend.artifactId=nd4j-native` and `-Dbackend.artifactId=nd4j-cuda-12.9` with case selection through `CaseFilterExtension`.
- **Unit `WU-0.5`: RED layer tag** (coordinator)
  - **Files:** `tools/agent-workflow/coverage_ledger.py` and its selftest, plus the hand-off report template.
  - Adds the `layer` field and a per-round tally.
- **Phase 0 exit gate:**
  - ledger ≥ 1251 / 500 / 36;
  - validator: 0 `UNKNOWN`; witness mismatches all root-caused;
  - census-vs-runtime disagreements: 0 on the pilot families;
  - conv pilot migrated with no case lost;
  - any row whose emitted program changed bumps the lowering identity (invariant 6).

### Phase 1: Complete `RowGraph` Composition Primitives

**Goal:** Give `RowGraph` and `IArgVariants` full compositional completeness so all blocked ops (`KernelSpecRows{AT,AU,LY,MO,QT,RC,SM,VL}.cpp`) and single-op `RowProgramKind`s can be expressed purely as `RowGraph` or `MAP` data.

#### Header Window `HW-1` (Single coordinated header commit — 1 agent)
- **Files:**
  - `libnd4j/include/graph/kernelspec/RowGraph.h`
  - `libnd4j/include/graph/kernelspec/RowGraphWalk.h`
  - `libnd4j/include/graph/kernelspec/IArgVariants.h`
  - `libnd4j/include/graph/kernelspec/KernelSpec.h` (append-only fields for multi-output dtype specs on `KernelOutputSpec` / `IArgVariants` `RowGraph` return)
- **Changes:**
  1. Add `RowNodeGuard` (`ALWAYS`, `BARG_TRUE`, `BARG_FALSE`, `IARG_EQ`, `IARG_NE`, `INPUT_PRESENT`, `OUTPUT_PRESENT`, `AXIS_EQ`) and `fallback` `RowValue` to `RowGraphNode`.
  2. Add per-result `DataType` binding (`RowResultType`: `INFER_FROM_CALL`, `SAME_AS_INPUT`, `FIXED_DTYPE`, `PARENT_OUTPUT`) to `RowGraphNode` (`resultType`, `moreResultTypes`) and `KernelOutputSpec`.
  3. Add `const RowGraph* composite` support to `IArgVariants` build outputs (`KernelSpec* variant` already has `composite` — lift `variantDefect` restriction that currently requires a single-output MAP body).
  4. Ensure `RowGraphWalk.h` evaluates `RowNodeGuard` before invoking `call` / `callResults` / `loop` / `storeAt` / `keyedFold` and wires `fallback` when skipped.
  5. Remove the header-resident hand type assignments left by `WU-0.2`. `RowResultType` names the rule; `RowTyping` evaluates it.
- **Verification:** `lsp action=check` across `cpu`, `cuda`, `vulkan`, `levelzero`; incremental build + `KernelSpecCatalogConsistencyTest` on `cpu`.

#### Working Round 1 (Parallelizable — 4 agents, disjoint files)

- **Unit `WU-1.1`: Lower `STORE_AT` and `KEYED_FOLD` in `RowGraphMaterializer` (`U7c`)**
  - **Files:** `libnd4j/include/graph/kernelspec/impl/RowDispatchSelect.cpp` (only `RowGraphMaterializer` section), `libnd4j/include/graph/reference/ReferenceLaneHarness.cpp` (`NativeReplayPolicy::storeAt` / `keyedFold`), `libnd4j/include/graph/dispatch/impl/KernelSpecConsistency.cpp` (`crossCheckRowGraphs`).
  - **Scope:** Replace the typed pass-2 decline for `STORE_AT` and `KEYED_FOLD` in `RowDispatchSelect.cpp:5066` with real stage materialization:
    - `STORE_AT` emits a `SCATTER` stage (supporting both real-output targets and mutable-input targets).
    - `KEYED_FOLD` emits a keyed reduction/scatter-add/max/min stage over `(keys, values, numKeys)`.
  - **Witness / Tests:** Add unit tests in `platform-tests/.../KernelSpecRowRegistryTest` and `KernelPrimitiveValueTest` exercising `STORE_AT` and `KEYED_FOLD` across `cpu`, `cuda`, `vulkan`.

- **Unit `WU-1.2`: Generalize `IArgVariants` to `RowGraph` & multi-result bodies**
  - **Files:** `libnd4j/include/graph/kernelspec/impl/IArgVariants.cpp`, `libnd4j/include/graph/kernelspec/impl/MetaOpTable.cpp`, `libnd4j/include/graph/kernelspec/impl/RowDispatchSelect.cpp` (`dispatchSlot` entry point).
  - **Scope:**
    - Lift `variantDefect` in `IArgVariants.cpp` to validate `RowGraph` variants and multi-output `ExprGraph` variants in addition to single-output MAP bodies.
    - Move `iArgVariantRow(...)` resolution to the top of `dispatchSlot` before the category switch so `ROW_GRAPH`, `NORM`, and `MAP` variants all resolve identically.
  - **Witness / Tests:** `BlockDecodeKernelSpecLaneParityTest`, `KernelSpecCatalogConsistencyTest`, plus a new `RowGraph`-backed `IArgVariants` test case (`fp8_quantize` modes 0/1/2).

- **Unit `WU-1.3`: Unify `ARG_PARAM` / `OUTPUT_EXTENT` / `INPUT_EXTENT` / `INPUT_SCALAR` across `CONSTANT_GENERATION` and `RowGraph`**
  - **Files:** `libnd4j/include/graph/kernelspec/impl/ConstantGenerationContract.cpp`, `libnd4j/include/graph/kernelspec/impl/KernelExprTyping.cpp`, `libnd4j/include/graph/kernelspec/impl/RuntimeShapeTable.cpp`, `libnd4j/include/graph/kernelspec/impl/RowDispatchRuntimeState.cpp`.
  - **Scope:** Allow `CONSTANT_GENERATION` rows to carry an `ExprGraph` body using `OUTPUT_COORD`, `OUTPUT_EXTENT`, `ARG_PARAM`, and `INPUT_SCALAR` (read from `RuntimeShapeTable` per ADR-0194) so generator ops don't require bespoke `ConstantGenIotaKind` entries.
  - **Witness / Tests:** `RangeShapeTableWitnessTest`, `KernelPrimitiveValueTest` (`arg_param|scalar_integral|input_extent|output_extent`), and new rows for `hann_window`, `hamming_window`, `blackman_window`, `mel_filterbank`, `timestep_embedding`.

- **Unit `WU-1.4`: Deduplicate static `RowGraph` families using `RowNodeGuard` & register blocked batch ops**
  - **Files:** `libnd4j/include/graph/kernelspec/impl/RowGraph.cpp`, `libnd4j/include/graph/kernelspec/impl/KernelSpecRowsQT.cpp`, `libnd4j/include/graph/kernelspec/impl/KernelSpecRowsAU.cpp`, `libnd4j/include/graph/kernelspec/impl/KernelSpecRowsRC.cpp`, `libnd4j/include/graph/kernelspec/impl/KernelSpecRowsMO.cpp`, `libnd4j/include/graph/kernelspec/impl/KernelSpecRowsAT.cpp`, `libnd4j/include/graph/kernelspec/impl/KernelSpecRowsVL.cpp`.
  - **Scope:**
    - Collapse duplicated static graphs in `RowGraph.cpp` (`kPointwiseConv2d*Graph` 4→1, `kFusedNormQuantize*Graph` 4→1, `kClipByNorm*Graph` 8→2, `kNorm*Graph` 10→2, `kUpsampling*BpGraph` 4→1).
    - Register previously blocked ops as `RowGraph` / `MAP` rows: `fp8_quantize` (all modes), `fp8_matmul`, `a_weighting`, `hann_window`, `hamming_window`, `blackman_window`, `mel_filterbank`, `timestep_embedding`, `per_layer_embedding`, `kv_cache_attention`, `lstmCell`, `lstmBlockCell`, `lstm`, `gru`, `sru`, `causal_conv1d_with_prefix`.
  - **Witness / Tests:** `KernelSpecCatalogConsistencyTest`, `KernelSpecLaneRowParityTest` (`--delta` on newly registered rows), `FusedLlmKernelSpecLaneParityTest`.

---

### Phase 2: Collapse Single-Op & Generator `RowProgramKind`s into `MAP`, `SCATTER`, and `ROW_GRAPH`

**Goal:** Eliminate the 30+ redundant `RowProgramKind`s and 13 single-op `*StageHooks.h` headers in two clean waves so that every op lowers through the 10 core primitives.

#### Working Round 2A (Wave 1 — Generator & Single-Op Migrations; Parallelizable — 3 agents)

- **Unit `WU-2.1`: Fold all 14 generator/position/cast kinds into `MAP`**
  - **Kinds migrated:** `CAST`, `FILL`, `SCALAR_FILL`, `ARITHMETIC_SEQUENCE`, `ONE_HOT`, `EYE`, `SEQUENCE_MASK`, `LINSPACE`, `SHAPE_METADATA`, `BROADCAST_SHAPE`, `REDUCTION_SHAPE`, `DTYPE_LIMIT`, `ROTATION`, `POSITION_BIAS`.
  - **Files:** `libnd4j/include/graph/kernelspec/impl/RowDispatchSelect.cpp` (generator describers emit `RowProgramKind::MAP` with `ExprGraph` over `OUTPUT_COORD`/`OUTPUT_EXTENT`/`ARG_PARAM`/`NARROW`), `libnd4j/include/graph/kernelspec/impl/KernelSpecOpTable.cpp`, delete `ShapeConstantStageHooks.h` + `impl/ShapeConstantStageHooks.cpp` (in `HW-2`).
  - **Witness / Tests:** `KernelSpecLaneRowParityTest` (`--delta` on `fill`, `range`, `linspace`, `eye`, `one_hot`, `sequence_mask`, `shape_of`, `broadcast_dynamic_shape`, `apply_rotary_pos_emb`, `apply_alibi`, `cast`), `TriEyeZeroInputLaneParityTest`.

- **Unit `WU-2.2`: Unify KV-cache, scatter, and slot-move kinds into `SCATTER` + `MAP`/`ROW_GRAPH`**
  - **Kinds migrated:**
    - `KV_CACHE_UPDATE`, `KV_SCATTER` → standard `MAP` (`INPUT_GATHER` + `OUTPUT_COORD` + `SELECT` + `ARG_PARAM`).
    - `INDEPENDENT_COPY` → multi-pair `ROW_GRAPH` of `identity` (or multi-output `MAP`).
    - `SCATTER_UPDATE`, `SCATTER_INDEX`, `KV_SCATTER_DYNAMIC`, `PAGED_KV_APPEND`, `TAD_SLOT_MOVE` → unified `RowProgramKind::SCATTER` (one descriptor: `{target, indices, updates, mode=OVERWRITE|ADD|SUB|MUL|MIN|MAX, mutableInput, snapshotBeforeWrite}`).
  - **Files:** `libnd4j/include/graph/kernelspec/impl/ScatterUpdateContract.cpp`, `libnd4j/include/graph/kernelspec/impl/IndexedWriteStageHooks.cpp`, `libnd4j/include/graph/kernelspec/impl/RowDispatchSelect.cpp` (scatter/KV section); schedule deletion of `KvCacheStageHooks.h`, `KvCachePositionTemplates.h`, `PagedKvAppendStageHooks.h`, `PagedKvAppendContract.{h,cpp}`, `TadSlotMoveStageHooks.h`, `IndependentCopyStageHooks.h` in `HW-2`.
  - **Witness / Tests:** `FusedLlmKernelSpecLaneParityTest`, `KernelSpecDataMovementCoverageTest`, `LayoutViewAliasKernelSpecParityTest`.

- **Unit `WU-2.3`: Demote `VISION_EMBEDDING_MERGE`, `CTC`, `OPTIMIZER_UPDATER`, `SPATIAL_TRANSFORM`, `COMPACTION`, `LINALG` to `ROW_GRAPH`**
  - **Migrations:**
    - `vision_embedding_merge` → `RowGraph` (`eq` → `cast` → `cumsum` (`SCAN`) → `MAP` with `INPUT_GATHER` + `SELECT`). Removes last non-trivial `BOUNDED_LOOP` dependency!
    - `ctc_loss` / `ctc_loss_grad` → `ctc_loss` already uses `kCtcLossGraph` (`RowDispatchSelect.cpp:5065`); migrate `ctc_loss_grad` onto `RowGraph` with `Kind::LOOP` and retire `RowProgramKind::CTC` + `CtcStageHooks.{h,cpp}` + `CtcLatticeTemplates.h`.
    - `OPTIMIZER_UPDATER` (Adam, SGD, RMSProp, AdaGrad, Momentum, Nesterov, AdaDelta, AdaMax, Nadam, AMSGrad) → `RowGraph`s of multi-result `MAP` nodes (each optimizer is pure elementwise arithmetic over `(param, grad, state...)`). Retire `UpdaterStageHooks.h` + `OptimizerUpdaterTemplates.h`.
    - `SPATIAL_TRANSFORM` (`affine_grid`, `grid_sample`) → `RowGraph` (`affine_grid` = `MAP` + `CONTRACT`; `grid_sample` = `MAP` with `INPUT_GATHER` bilinear/nearest weights). Retire `SpatialTransformStageHooks.{h,cpp}`.
    - `COMPACTION` (`where`, `unique`, `unique_counts`, `list_diff`, `in_top_k`) → `RowGraph` over `ORDER` / `SCAN` (`cumsum`) / `SCATTER` (`STORE_AT`).
    - `LINALG` / `TRIANGULAR_SOLVE` → `RowGraph` with `Kind::LOOP` over `CONTRACT` + `MAP` + `STORE_AT`.
  - **Witness / Tests:** `KernelSpecLaneRowParityTest` (`--delta` on each migrated family), `KernelSpecCatalogConsistencyTest`.

#### Working Round 2B (Wave 2 — Contraction, Norm, Attention, Recurrence, Token Consolidation; Parallelizable — 3 agents)

- **Unit `WU-2.4`: Unify `MATMUL`, `EINSUM`, `CONVOLUTION`, `WINDOW` under `RowProgramKind::CONTRACT`**
  - **Scope:** Express `MATMUL`, `EINSUM`, `CONVOLUTION` (im2col/GEMM + direct sliding window), and `WINDOW` (pooling/resize) through one `ContractSchedule` descriptor (`CONTRACT` primitive + window-index `LAYOUT` + optional `REDUCE` for pooling). Retain `ConvolutionSchedule.cpp` as the schedule generator feeding `CONTRACT` rather than a separate dispatch kind.
  - **Witness / Tests:** `KernelSpecLaneRowParityTest` (`--delta` on `matmul`, `tensormmul`, `einsum`, `conv2d`, `conv2d_bp`, `maxpool2d`, `avgpool2d`, `resize_bilinear`, `resize_nearest_neighbor`), `BatchedGemmDelegationParityTest`.

- **Unit `WU-2.5`: Demote `NORM`, `LOSS_REDUCTION`, `ATTENTION`, `ATTENTION_BP` to `ROW_GRAPH`**
  - **Scope:**
    - `NORM` (`softmax`, `log_softmax`, `layer_norm`, `rms_norm`, `batchnorm`, `group_norm`, `instance_norm`, `lrn`, `distillation_kl_loss`, and all `*_bp`) → canonical `RowGraph`s over `REDUCE` + `MAP` (using `RowNodeGuard` for optional gain/bias/beta).
    - `LOSS_REDUCTION` → canonical `RowGraph`s (`MAP` per-element loss → `REDUCE` mean/sum/weighted).
    - `ATTENTION` & `ATTENTION_BP` (including `flash_attention`, `grouped_query_attention`, `sliding_window_attention`, `dot_product_attention`, `onnx_multi_head_attention`, `vlm_cross_attention`, `shared_kv_attention`, `windowed_attention`, `cascade_attention`, `turbo_quant_attention`, `paged_attention`, `two_way_cross_attention`) → canonical `RowGraph`s over `LAYOUT` (head transpose/GQA broadcast) + `CONTRACT` (`Q·K^T`) + `MAP` (scale + mask + bias) + `softmax` (`RowGraph`) + `CONTRACT` (`P·V`).
    - **Crucial performance preservation:** Compiler lanes (`Triton`, `CUDA/NVRTC/PTX`, `Vulkan`) keep online-softmax / FlashAttention fused kernel emission as a **lowering fusion pass** over the canonical `RowGraph` pattern `CONTRACT → [MAP] → softmax → CONTRACT` (ADR-0184 Decision 2: *lowering owns fusion, not the op spec*), so GPU decode tok/s and fused FlashAttention performance never regress!
  - **Witness / Tests:** `AttentionValueDimLaneParityTest`, `FusedLlmKernelSpecLaneParityTest`, `KernelSpecLaneRowParityTest` (`--delta` on norm/loss/attention rows), VLM/LLM decode benchmark check.

- **Unit `WU-2.6`: Demote `DENSE_RECURRENCE`, `RECURRENT_SCAN`, `TOKEN_FILTER`, `TOKEN_SAMPLER` to `ROW_GRAPH`**
  - **Scope:**
    - `DENSE_RECURRENCE` (`lstmLayer`, `gru`, `sru`, `dynamic_rnn`, `simpleRnn`) & `RECURRENT_SCAN` (`selective_scan`, `mamba`/`gla` scans) → `RowGraph` with `Kind::LOOP` over `CONTRACT` + `MAP` + `SCAN` (`TensorOp::PREFIX`).
    - `TOKEN_FILTER` & `TOKEN_SAMPLER` (`token_sample`, `gpu_top_k_sample`, `gpu_top_p_sample`, `top_k_renorm`, `top_p_renorm`) → `RowGraph` over `MAP` + `ORDER` + `SCAN` + `RANDOM_GENERATION` + `REDUCE`.
  - **Witness / Tests:** `KernelSpecLaneRowParityTest` (`--delta` on RNN/scan/token rows).

#### Header Window `HW-2` (Single coordinated header commit — 1 agent)
- **Files:** `RowDispatch.h`, `RowDispatchTemplates.h`, `FamilyStageHooks.h`, `FamilyStageDispatch.h`, `KernelSpec.h`, `ProgramAdmission.h`, plus deletion of retired `*StageHooks.h` / `*Templates.h` / `*Contract.h` files.
- **Changes:**
  - Trim `enum class RowProgramKind` to the **10 core kinds**: `NATIVE`, `MAP`, `REDUCE`, `SCAN`, `CONTRACT`, `LAYOUT`, `SCATTER`, `ORDER`, `RANDOM_GENERATION`, `ROW_GRAPH`.
  - Replace the ~20 expansion fields on `struct KernelSpec` with the tagged core-program payload.
  - Remove dead switch arms in `RowDispatch.cpp`, `RowDispatchSelect.cpp`, `RowDispatchStages.cpp`, `RowDispatchDescribe.cpp`, `KernelLaneCoverage.cpp`, `KernelSpecConsistency.cpp`.
- **Verification:** `lsp action=check` on all 4 backends (`cpu`, `cuda`, `vulkan`, `levelzero`); full per-backend pipeline build (`cpu` → `cuda` → `vulkan` → `levelzero`) + `KernelSpecCatalogConsistencyTest` + `KernelSpecLaneTableCoherenceTest`.

---

### Phase 3: Delete `ProgramPrimitives.cpp` Transcription Layer

**Goal:** Eliminate the 503 KB manual token-transcription file and derive primitive requirements directly from the 9 core lowering modules.

#### Working Round 3 (1–2 agents)

- **Unit `WU-3.1`: Move primitive-requirement queries into the 9 core lowering modules & delete `ProgramPrimitives.cpp`**
  - **Files:**
    - `libnd4j/include/graph/kernelspec/ProgramPrimitives.h` (shrink to thin query interface over the 9 core kinds)
    - `libnd4j/include/graph/kernelspec/impl/ProgramPrimitives.cpp` (503 KB → ~15 KB dispatcher calling each core kind's own `requiredPrimitives(...)`)
    - `libnd4j/include/graph/kernelspec/ProgramAdmission.h`
    - `libnd4j/include/graph/reference/KernelPrimitiveConformance.cpp` (update conformance self-check to validate live admission vs. each core primitive's single query)
  - **Invariant:** Admission and emission call the *exact same* helper for required tokens and lane prerequisites — zero hand-transcribed `file:line` comments that can drift.
  - **Witness / Tests:** `KernelSpecLaneTableCoherenceTest`, `KernelPrimitiveValueTest`, `KernelSpecCatalogConsistencyTest`.

---

### Phase 4: Enforce the Delegation Backend Boundary & Canonical Subgraph Matching

**Goal:** Cut delegation lane code size by >50%, eliminate software carrier emulation inside vendor delegation lanes, retire the 16 bespoke `*RegionMapping` protocols, and match vendor ops on canonical `RowGraph` / core-primitive subgraphs *before* micro-expansion.

#### Working Round 4 (Parallelizable — 4 agents, disjoint backend files)

- **Unit `WU-4.1`: Canonical `RowGraph` / primitive subgraph matcher for delegation (retiring 16 `*RegionMapping` protocols)**
  - **Files:**
    - New: `libnd4j/include/graph/dispatch/DelegationPatternMatcher.h` & `impl/DelegationPatternMatcher.cpp`
    - Modify: `libnd4j/include/graph/kernelspec/impl/RowDispatch.cpp` (replace `:659-1730` 16-way region switch with canonical primitive + `RowGraph` pattern matcher)
    - Modify: `libnd4j/include/graph/dispatch/impl/DerivedDelegationHelper.cpp`, `DelegationBackend.cpp`, `libnd4j/include/graph/kernelspec/impl/DelegationVendorOpList.cpp`
    - Delete (once callers migrated): `*RegionMapping.{h,cpp}`, `NormRegion.{h,cpp}`, `ContractRegion.{h,cpp}`, `ElementwiseBinaryRegion.{h,cpp}`, `StaticViewRegion.{h,cpp}`, `TernarySelectRegion.h`.
  - **Design:** A vendor registers declarative patterns over the 9 core primitives and canonical `RowGraph` templates (e.g., `SOFTMAX`, `LAYER_NORM`, `RMS_NORM`, `SDPA`, `MATMUL_EPILOGUE`, `CONV_EPILOGUE`, `POOL`, `RESAMPLE`, `LSTM`, `GRU`, `ELEMENTWISE`, `REDUCE`, `LAYOUT`). Matching runs **before** any transcendental/rounding micro-expansion (`sdExp`, `ConversionCompositions`).
  - **Witness / Tests:** `DelegationVendorOpListTest`, `DelegationCatalogParityTest`, `DerivedDelegationHelperParityTest`, `DelegationDeclineAttributionTest`.

- **Unit `WU-4.2`: Strip software emulation & revive pre-expansion fusion in `OpenVinoKernelExprLane.cpp` and `OneDnnGraphKernelExprLane.cpp`**
  - **Files:**
    - `libnd4j/include/graph/cpu/OpenVinoKernelExprLane.cpp` (569 KB → target <200 KB)
    - `libnd4j/include/graph/cpu/OpenVinoGraphBackend.cpp`
    - `libnd4j/include/graph/cpu/OneDnnGraphKernelExprLane.cpp` (442 KB → target <160 KB)
    - `libnd4j/include/graph/cpu/OneDnnGraphBackend.cpp`
  - **Scope:**
    1. Remove OpenVINO's 16-bit limb `i64`-on-`i32` software emulator (`OpenVinoKernelExprLane.cpp:1900`); decline unsupported `i64`/`u64` bitwise/limb ops cleanly so `CPU-MLIR` runs them. Keep `INC-6e9d668e0651`'s compile-config cache key invariant intact!
    2. Move OpenVINO SDPA fusion and oneDNN Graph `SOFTMAX` / `SDPA` / `MATMUL_POST_OPS` / `CONV_POST_OPS` matching onto `WU-4.1`'s pre-expansion canonical `RowGraph` matcher — reviving the currently dormant `SOFTMAX` matcher (`OneDnnGraphKernelExprLane.cpp:6653`).
    3. Unify oneDNN eager (`onednnOps.cpp`) and oneDNN Graph (`OneDnnGraphKernelExprLane.cpp`) onto one shared matcher table, eliminating `kGraphPartitionRowDivergesBit` duplication (`DelegationBackendMappings.h`).
    4. Remove oneDNN Graph's host-side `ReduceMax`/`ReduceMin` repair pass (`OneDnnGraphKernelExprLane.cpp:5505`): either the vendor op is within declared parity bounds (ADR-0184) or exact NaN-payload calls route to `CPU-MLIR` without a host sync + second pass.
  - **Witness / Tests:** `OpenVinoCompileConfigCacheKeyTest`, `VendorCentralArtifactEvidenceTest`, `OnednnBlockersDelegationParityTest`, `DelegationLaneRuntimeContractTest`, `DelegationVendorOpListTest`.

- **Unit `WU-4.3`: Strip software emulation in `MlxKernelExprLane.cpp`, `NnapiKernelExprLane.cpp`, and `AclKernelExprLane.cpp`**
  - **Files:**
    - `libnd4j/include/graph/cpu/MlxKernelExprLane.cpp` & `MlxSoftFloat64.h`
    - `libnd4j/include/graph/cpu/NnapiKernelExprLane.cpp`
    - `libnd4j/include/graph/cpu/AclKernelExprLane.cpp` & `ops/declarable/platform/armcompute/aclOps.cpp`
  - **Scope:**
    - Remove MLX's software `binary64` emulator (`MlxKernelExprLane.cpp:2251`, `MlxSoftFloat64.h`); decline `DOUBLE` cleanly on MLX GPU so CPU compiler lane serves `DOUBLE`.
    - Remove NNAPI's BF16 lookup-table widener (`NnapiKernelExprLane.cpp:2178`); decline `BFLOAT16` cleanly on NNAPI devices lacking native BF16.
    - Unify ACL eager (`aclOps.cpp`) and ACL graph (`AclKernelExprLane.cpp`) onto `WU-4.1`'s canonical matcher table.
  - **Witness / Tests:** `AclDerivedDelegationParityTest`, `DelegationVendorOpListTest`, `DelegationLaneRuntimeContractTest` (+ MLX/NNAPI smoke tests where SDK is present).

- **Unit `WU-4.4`: Clean up eager platform delegation (`VendorNativeFixup.h` + `mkldnn`/`cudnn`/`miopen`/`accelerate`/`mps`)**
  - **Files:**
    - `libnd4j/include/ops/declarable/platform/VendorNativeFixup.h`
    - `libnd4j/include/ops/declarable/platform/mkldnn/onednnPrimitives.cpp`
    - `libnd4j/include/ops/declarable/platform/armcompute/aclPrimitives.cpp`
    - `libnd4j/include/ops/declarable/platform/accelerate/acceleratePrimitives.cpp`
    - `libnd4j/include/ops/declarable/platform/cudnn/cudnnOps.cu`, `miopen/miopenOps.cpp`, `mps/mps_blas.mm`
  - **Scope:**
    - Rebind all eager `DelegatedOp` tables onto `WU-4.1`'s canonical matcher predicates.
    - Remove redundant `fixupEdges` / `fixupIndexed` second passes in `VendorNativeFixup.h` for ops governed by ADR-0184's declared parity bounds (`TranscendentalUlpBounds.h`, `NumericsPermission.h`), keeping `VendorNativeFixup.h` only where a genuine non-parity structural invariant requires it (or declining to compiler lane when the vendor kernel cannot be trusted without a full host pass).
  - **Witness / Tests:** `DerivedDelegationHelperParityTest`, `ExactWideningDelegationParityTest`, `CudnnDerivedDelegationParityTest`, `MiopenDerivedDelegationParityTest`, `AccelerateDerivedDelegationParityTest`, `MpsDerivedDelegationParityTest`, `DelegationValueSweepTest`.

---

### Phase 5: Native Quirk Harmonization & `ExprOp` Hygiene

**Goal:** Close the loop on native divergences and retire op-specific `ExprOp` leaks so the scalar IR stays clean and acyclic.

#### Working Round 5 (Parallelizable — 2 agents)

- **Unit `WU-5.1`: Harmonize native RNG stream & accumulation contracts**
  - **Files:** `libnd4j/include/graph/kernelspec/RandomGenerationContract.h`, `impl/RandomGenerationContract.cpp`, `libnd4j/include/ops/declarable/helpers/{cpu,cuda}/token_sample.*`, `libnd4j/include/ops/declarable/helpers/{cpu,cuda}/top_k_renorm.*`, `libnd4j/include/ops/declarable/helpers/{cpu,cuda}/audio.cpp`.
  - **Scope:**
    - Add `LOCAL_SEED_PAIR` to `describeRandomStreamSource` so `gpu_top_k_sample` / `gpu_top_p_sample` compose cleanly without bespoke sampler contracts.
    - Align `audio_normalize` RMS accumulation and `top_k_renorm` / `top_p_renorm` with standard `AggregateType<T>` widening rules (ADR-0182 / ADR-0184; never narrow).
  - **Witness / Tests:** `KernelSpecLaneRowParityTest` (`--delta` on `gpu_top_k_sample`, `gpu_top_p_sample`, `top_k_renorm`, `top_p_renorm`, `audio_normalize`).

- **Unit `WU-5.2`: Migrate `cross` and `pre_emphasis` off `INPUT_SHIFTED` and retire leaky `ExprOp`s**
  - **Files:** `libnd4j/include/graph/kernelspec/impl/KernelSpecOpTable.cpp`, `KernelSpecRowsAU.cpp`, `KernelExpr.cpp`, `KernelExprEmitter.cpp`, `RowDispatchSelect.cpp` (delete `resolveInputShifted` at `:118-140`), plus emitter lanes (`CpuKernelExprLane.cpp`, `TritonKernelExprLane.cpp`, `NvrtcKernelExprLane.h`, `PtxKernelExprLane.h`, `VulkanOpLowerings.cpp`, `StableHloKernelExprEmitter.cpp`, `ReferenceKernelLane.cpp`).
  - **Scope:**
    - Rewrite `cross` and `pre_emphasis` bodies using `INPUT_GATHER` + `OUTPUT_COORD` (deleting `ExprOp::INPUT_SHIFTED` and its `resolveInputShifted` rewrite).
    - Rewrite `INPUT_LAST_AXIS_AT` consumers using `INPUT_GATHER` + `OUTPUT_COORD`.
    - Delete `ExprOp::BOUNDED_LOOP` / `LOOP_RESULT` / `LOOP_CARRIED` once `vision_embedding_merge` (`WU-2.3`) no longer uses it (all loops live at `RowGraphNode::Kind::LOOP` / `TensorOp::LOOP`).
    - Audit and collapse `FAST_EXP`, `FAST_EXP_APPROX`, `EXP_SCALED`, `SQRT_SEED` where canonical `EXP`/`SQRT` satisfies ADR-0196 / ULP bounds.

#### Header Window `HW-3` (Final cleanup window — 1 agent)
- **Files:** `KernelExpr.h`, `KernelLaneTables.h` (remove retired `ExprOp`s and any dead `TensorOp`s made redundant by `RowGraph` lowering), `KernelSpec.h` (remove any leftover deprecated fields).
- **Verification:** `lsp action=check` across all 4 backends; full per-backend build (`cpu` → `cuda` → `vulkan` → `levelzero`); run `KernelSpecCatalogConsistencyTest`, `KernelSpecLaneTableCoherenceTest`, `KernelPrimitiveValueTest`, `DelegationVendorOpListTest`, `DerivedDelegationHelperParityTest`, and targeted `KernelSpecLaneRowParityTest` delta sweeps on all backends.

---

## Dependency Graph & Scheduling Order

```
WU-0.1 (RowTyping pass, witness mode) ──► WU-0.2 (delete hand types; batches A/B/C)
WU-0.3 (one admission entry point)
WU-0.4 (generated lane harness, conv pilot)
WU-0.5 (RED layer tag)
       │  Phase 0 exit gate
       ▼
HW-1 (RowGraph guards, multi-result dtypes, IArgVariants generalization)
 ├── WU-1.1 (STORE_AT / KEYED_FOLD lowering — U7c)
 ├── WU-1.2 (IArgVariants -> RowGraph / multi-result)
 ├── WU-1.3 (ARG_PARAM / OUTPUT_EXTENT / INPUT_SCALAR in generators)
 └── WU-1.4 (Deduplicate RowGraphs + register blocked AT/AU/MO/QT/RC/VL ops)
       │
       ├── WU-2.1 (14 generator/cast kinds -> MAP)
       ├── WU-2.2 (KV/scatter/slot-move -> SCATTER + MAP)
       └── WU-2.3 (VISION_EMBEDDING_MERGE/CTC/UPDATER/SPATIAL/COMPACTION/LINALG -> ROW_GRAPH)
             │
             ├── WU-2.4 (MATMUL/EINSUM/CONVOLUTION/WINDOW -> CONTRACT)
             ├── WU-2.5 (NORM/LOSS/ATTENTION/ATTENTION_BP -> ROW_GRAPH + compiler fusion pass)
             └── WU-2.6 (DENSE_RECURRENCE/RECURRENT_SCAN/TOKEN_* -> ROW_GRAPH)
                   │
                   ▼
                 HW-2 (Trim RowProgramKind 49 -> 10, delete 13 StageHooks headers)
                   │
                   ├── WU-3.1 (Delete 503 KB ProgramPrimitives.cpp transcription)
                   ├── WU-4.1 (Canonical RowGraph/primitive delegation matcher; retire 16 *RegionMappings)
                   │     ├── WU-4.2 (Slim OpenVINO & oneDNN Graph lanes; revive SOFTMAX matcher)
                   │     ├── WU-4.3 (Slim MLX, NNAPI, ACL lanes; drop soft-f64 / BF16 LUT)
                   │     └── WU-4.4 (Rebind eager platform tables; trim VendorNativeFixup.h)
                   └── WU-5.1 + WU-5.2 (Native RNG/accum harmonization + retire leaky ExprOps)
                         │
                         ▼
                       HW-3 (Final KernelExpr.h / KernelLaneTables.h hygiene)
```

---

## Acceptance Metrics (Definition of Done)

| Metric | Baseline (2026-11-27) | Target after ADR-0200 |
|---|---|---|
| `RowProgramKind` count (`RowDispatch.h`) | 49 | **10** |
| `*StageHooks.h` families (`FamilyStageHooks.h`) | 17 | **≤ 6** |
| `ProgramPrimitives.cpp` size | 503 KB (manual transcription) | **< 20 KB** (direct query dispatch) |
| Bespoke `*RegionMapping` / `*Region` protocols (`RowDispatch.cpp`) | 16+ | **0** (replaced by canonical `RowGraph`/primitive matcher) |
| `OpenVinoKernelExprLane.cpp` + `OneDnnGraphKernelExprLane.cpp` | 1,011 KB combined | **< 360 KB combined** |
| `RowGraph` `STORE_AT` / `KEYED_FOLD` / `LOOP` / `moreResults` lowering | `LOOP` only (`U7b`); `U7c` declined | **All 4 lowered & tested across CPU/CUDA/Vulkan** |
| Dormant oneDNN Graph `SOFTMAX` fusion matcher | Dormant (`:6653`) | **Active via pre-expansion canonical match** |
| Blocked batch ops in `KernelSpecRows{AT,AU,MO,QT,RC,SM,VL}.cpp` | Unregistered due to missing primitives | **Registered as `RowGraph`/`MAP` compositions with parity green** |
| KernelSpec correctness ledger (implemented / spec-correct / lane-correct) | 1251 / 500 / 36 | **No count decreases**; every flip attributed per engine |
| Census ADMIT cells that runtime admission declines | Not measured (the k13 cells first cited rooted to test defects; `WU-0.3` measures it) | **0** |
| Hand `.compute` / `.storage` / `.accumulator` assignments under `graph/kernelspec/` | 308 in 65 files (T80 / A139 / B28 / C47 / D11 / E3) | **0 outside `RowTyping.cpp` and lane emitters** |
| `UNKNOWN` node or part types at catalog init | Not checked | **0** (init fails otherwise) |
| Hand-written per-op `*LaneParityTest` classes | ~67 | **0**; every case generated (Phase 0 pilot: 5 conv classes) |
| Compiled-path REDs tagged `MIDDLE` or `HARNESS`, per round | k13 batch 1: 2 middle and 4 harness of 8 roots | **Trending to 0**; one after Phase 0 is fixed in the pass, admission or harness |
| (op, dtype, device) cells lost when an emulator is removed | n/a | **0** |
| Compiled artifacts or cache entries that differ only by extent, migrated families | Not measured | **0** |
| Decode tok/s and fused attention/norm/epilogue throughput (`--tokens 250`) | Current `/bench` baseline | **No regression** |

---

## Consequences

- **Positive:** Adding or fixing an op stops touching 6+ files (`Contract` + `RowDispatchSelect` + `StageHooks` + `ProgramPrimitives` + `RegionMapping` + `Coverage`). Fixing a core primitive or compiler-lane lowering rule automatically fixes every `RowGraph` composite built on top of it. Delegation backends shrink dramatically and stop drifting from eager tables or breaking when transcendental expansions change.
- **Positive (Decision 7):** after Phase 0, a compiled-path failure is a native op bug, a row-expression bug or a primitive-cell bug. Fixes stop being op-by-op, and the per-round layer tally shows whether that holds.
- **Risks & Mitigations:**
  - *Performance regression on fused GPU ops (FlashAttention, fused LayerNorm, GEMM+epilogue):* Mitigated in `WU-2.5` by keeping fused GPU kernels as **compiler-lane lowering passes** triggered on canonical `RowGraph` patterns (ADR-0184 Decision 2), verified by VLM/LLM decode benchmarks before deleting old `AttentionStageHooks` / `NormStageTemplates`.
  - *Build churn from core header changes:* Mitigated by batching all core header changes into exactly 3 announced ADR-0195 Header Windows (`HW-1`, `HW-2`, `HW-3`), while all `.cpp`/`.cu` migrations run in parallelizable normal rounds.
  - *Catalog init failures during incremental migration:* Every unit keeps `KernelSpecCatalogConsistencyTest` and `KernelSpecLaneTableCoherenceTest` green before merging; old `RowProgramKind` enum values remain compile-valid until `HW-2` after all call sites have migrated.
