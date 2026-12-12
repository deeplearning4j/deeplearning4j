# KernelSpec developer reference: Rows, RowGraph and the primitive set

This file is detail for [ADR 0141](../../ADRs/0141%20-%20KernelSpec%20IR%20and%20lowering.md). The ADR states
the model and the main decisions. This file holds the rules, contracts, named types, per-case decisions,
implementation state and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code
cites those ADRs by number and anchor (`ADR-0184 decision 5`); a heading here carries the anchor text
literally, and the [index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git
history: `git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0184 | KernelSpec scope: delegation is an op list, rows compose primitives | Amended (2026-11-25, user ruling): no vendor-exact domains. |
| ADR-0200 | KernelSpec primitive consolidation, RowGraph composition, and delegation boundary | Proposed (2026-11-27). |
| ADR-0205 | Slice-granular runtime-coordinate STORE_AT in RowGraph loops | Proposed (design). |
| ADR-0204 | Keyed fold and run-time input scalars (never filed; reconstructed from code citations) | Never filed; reconstructed from code citations |
| ADR-0150 | Ops described by shared primitives and contracts | Proposed (2026-10-23). |
| ADR-0169 | KernelSpec rows for every declarable op | Accepted (2026-11-10). |
| ADR-0170 | Legacy op identity derived from native tables | Proposed (2026-11-11). |
| ADR-0161 | Row type signatures and value-typed template IR | Proposed (2026-11-05). |
| ADR-0162 | Shared stage geometry | Proposed (2026-11-05). |
| ADR-0156 | Composite row programs and derived backward | Proposed (2026-11-04). |
| ADR-0187 | Dense linear algebra rows are central carried programs | Accepted (2026-11-19). Extends ADR-0141, ADR-0156 and ADR-0159 section 3p; applies ADR-0184 decision 3 (a row composes primitives; a vendor solver appears only as an op-list entry). |
| ADR-0148 | DenseRecurrenceContract for GEMM-based recurrent cells | Partially implemented. |
| ADR-0143 | IEEE remainder and cyclic bit rotation in the KernelSpec DSL | Accepted (2026-10-20). |
| ADR-0146 | Parallel multi-program GRID reduction in the KernelSpec DSL | Partially implemented (2026-10-20). |

## KernelSpec scope: delegation is an op list, rows compose primitives (ADR-0184)

**Former status:** Accepted 2026-11-18; amended 2026-11-25 (no vendor-exact domains). Amends ADR-0141 §4, ADR-0150, ADR-0155 and ADR-0159 §3v; supersedes the ADR-0160 FP64 narrowing (`FP64_WIDEST_FLOAT`).

The KernelSpec layer had outgrown its purpose. Delegation lanes (oneDNN Graph, OpenVINO, ACL, NNAPI) admitted range members one by one, ran native regions inside their segments and composed several vendor ops. Rows were dispatched through 47 op-shaped `RowProgramKind` describers and 18 `NormRegionKind` values, and the census counted native SUPPLY as admitted. The decision: delegation is the vendor's op list; a row is a composition over primitives; every lowering lane implements every primitive; parity is bit-exact apart from declared special cases.

### Delegation is an op list (ADR-0184 decision 1, ADR-0184 §1)

- A delegation backend (oneDNN, oneDNN Graph, cuDNN, MIOpen, OpenVINO, ACL, NNAPI, Accelerate) runs the ops on its list. A listed op runs on every call. The vendor's distance from native is its accuracy, held to a declared bound (`NumericsPermission.h`, `TranscendentalUlpBounds.h`), never a decline.
- A delegation lane never composes, supplies native regions, carries native callbacks or expands primitives. It is not sealed against the primitive vocabulary.
- An op not on the list runs on another lane or as the native op. The pre-call domain scans (`vendordomain::*Rejection`, `delegationDomainRejection`) are removed.

### Lowering owns backend detail (ADR-0184 decision 2)

Lowering handles vendor fusion (for example a oneDNN post-op chain), dispatch variants, devices, placement and streams. It adds no op semantics.

### Rows compose primitives (ADR-0184 decision 3)

- A row is a composition over `TensorOp`, `ExprOp` and RowGraph nodes. It carries no op identity a lane can branch on. A missing capability is added as a primitive that every lowering lane implements, never as an op-shaped describer, stage hook or delegation-only kind.
- Interim exceptions, each removable: `RECURRENT_SCAN`, `DENSE_RECURRENCE`, `LINALG` and `CTC` still run stage hooks. No kind may be added to this list. Each is deleted, and its rows restated as RowGraph programs, when its building blocks land: a `LOOP` node, a store at a computed index, a keyed fold and a data-dependent trip count.
- A RowGraph `LOOP` with a plan-time trip count (LITERAL, SHAPE or PARENT_IARG) lowers as a repeated stage range (`RowGraphMaterializer`, `KernelStages::loops`). Every stage is built once. A lane runs loops only when it declares `LaneTableTraits::stageLoops`; `dispatchStages` declines the program on every other lane. `ctc_loss` lowers this way.
- ORDER is the second loop producer (`OrderTemplates.h`): a bitonic network of T = L(L+1)/2 rounds over P = nextPow2(n) indices. It replaces the O(n^2) per-position rank stage.

### Every lowering lane implements every primitive (ADR-0184 decision 4)

The seal (`TensorLaneTable::seal`, the `ExprLaneTable` seal) applies to lowering lanes only. A lowering lane that rejects or supplies a primitive is an open gap, not a steady state.

### Parity is bit-exact (ADR-0184 decision 5, ADR-0184 §5, ADR-0184 section 5)

- Each lane matches native bit-for-bit, including fold order. A minor ULP tolerance is allowed only for named special cases declared centrally: a transcendental leaf with no correctly rounded implementation (ADR-0179); a contraction the target cannot keep unfused; a vendor contraction whose summation order the API does not expose (user ruling 2026-11-19: "small ULP is fine but within reason").
- The 2026-11-25 amendment withdraws the bit-exact-or-decline reading of this decision. The vendor min/max pick contracts remain open with the user.
- The translation sets op numerics from the row's contract: an accumulator at least as wide as native's; strict or pedantic accumulation; no TF32 unless opted in (`ND4J_CUBLAS_TF32`, `ND4J_MLX_TF32`); no atomic or non-deterministic reduction. Tensor-core products with an FP32 accumulator and fixed-order split-K stay allowed.
- A warp or block reduction tree is stated declaratively through `KernelSpecBuilder::contractAssociation` (`WARP_BUTTERFLY`, `BLOCK_TREE`). A lane that states the tree is bit-exact. A lane that cannot realize it implements it or declines naming the tree; it never substitutes another association.
- A contraction's order comes from its registration (`ENGINE_CONTRACTION_ORDER`: `FRAMEWORK`, `TARGET` or `VENDOR`). Two results owe each other bits only when both are `FRAMEWORK`. Any other pair owes the registrant's residual in `ContractionUlpBounds.h` (`ContractionResidualUlp`, keyed by artifact, registrant and dtype), measured by `ContractionUlpMeasurementTest`. A registrant without a row fails `CONTRACTION_RESIDUAL_UNREGISTERED`. The envelope `contractionCeilingUlp(dtype, K) = (2 gamma_K + 4u) M` is a ceiling, never a steady-state tolerance.
- Folds follow the same rule through `FoldUlpBounds.h` (`FoldOrder`). The per-engine `foldUlpTable` was removed. There are no per-row or per-op tolerance classes.

### Coverage counts what a lane executes (ADR-0184 decision 6, ADR-0184 section 6)

A delegation lane's coverage is its translated op list. A lowering lane's coverage is the rows whose every primitive it lowers. SUPPLY and NATIVE_SUPPLY are never counted as admitted.

### Multi-result nodes (ADR-0184 D2)

Landed 2026-11-26. `RowGraphNode::moreResults` names results 1..R-1 of one row call, and `RowValue::nodeResult(i, k)` reads one. `DispatchIO::write` redirects output k through `RowDispatch::partMoreResultSinks`, so every lane runs it by construction.

### Quantize composites (ADR-0184 Q2)

`fp8_quantize`, `kv_cache_quantize` and `fused_norm_quantize` need no multi-result node: the codes and the scales are two nodes. Native's zero-scale rule is a Where, never a division.

### Building blocks, landed and open

- Landed: a negative `OUTPUT_COORD` axis resolved by `exprOutputCoordAxis` (2026-11-19); `OUTPUT_EXTENT`; the `LOG10` and `LOG2` libm leaves (2026-11-20); `INPUT_LAST_AXIS_AT`, restated by `resolveLastAxisReads` as an `INPUT_GATHER`; `KernelCategory::SHAPE_MAPPED_ELEMENTWISE` for `crelu` and `crelu_bp` (floating storage only).
- Open: a store at a computed index, a keyed fold and a data-dependent trip count (ADR-0168 §6); a nested compiled plan as a loop body (`autoregressive_decode`, routed at plan level by ADR-0169); an integer-argument scalar leaf (`SCALAR_PARAM` reads only tArgs; the source does not record it as landed); LINALG regions on MLX, StableHLO and Hexagon.

### ATTENTION on whole-tensor lanes

Lanes with `LaneTableTraits::wholeSpace` (MLX, StableHLO, the reference whole lane) run the seven attention rows as one composition over their primitives, never as a vendor fused scaled-dot-product. `attention_whole::planOf` is the single decline point for admission, emission and planning. An in-place KV cache (`ATTENTION_CACHE_WRITE`) requires `LANE_INPUT_WRITE`; OpenVINO, oneDNN Graph, ACL and NNAPI decline it. On every lane, a causal cache attention over more than one query row, a non-causal cache attention without a bias, and an INT8 KV cache are declined.

**Implementation state:** Recorded as landed: the lowering-only seal, removal of the pre-call domain scans, stage-loop lowering on the listed executors, the ORDER loop program, the D2 multi-result node, the building blocks listed above, and the whole-tensor attention composition on MLX, StableHLO and the reference lane. Host-artifact contraction residuals (2026-11-28): triton and cpu_mlir 0 u M; mlx, onednn_graph, openvino and the oneDNN helper at most 2.95 u M at FLOAT32.

**Open work:** the computed-index store and keyed fold (`ctc_loss_grad`); a data-dependent trip count; deletion of `RowProgramKind::CTC` and the four interim stage-hook kinds; the LINALG regions; the nested-plan loop body; the integer-argument scalar leaf; the vendor min/max pick contracts.

**Rejected alternatives:** per-row or per-op tolerance classes; the worst-case contraction envelope as a steady-state tolerance; pre-call per-element domain scans that decline a listed op; a lane substituting another association for a declared reduction tree; counting native SUPPLY as admitted.

### Token programs, scans and top-k on whole-tensor lanes

Lanes that declare `HasTensorizedCarriedRegion` (OpenVINO, MLX, StableHLO, the reference whole lane) compose
these rows over their own primitives. None is a vendor fused primitive. ACL, NNAPI and oneDNN Graph declare no
carried region and decline the token programs by name.

- **Token programs** (`token_sample`, `sampling_penalties` with min-p, `typical_p_filter`, `xtc_filter`) are one
  `[rows, vocab]` program in `graph/kernelspec/TokenTensorPrograms.h`. A lane declares `sortAxis`,
  `sortPairsAxis`, `sequentialScanAxis` and `scansSequentially` (`token_tensor::HasTokenRegion`), or it declines
  by name.
- **Scans** (`cumsum`, `cumprod`, `cumsum_bp`, `cumprod_bp`, `cumprod_bp_scan`): a whole-tensor lane owes native's
  strict serial pass for a floating line longer than two elements (`owesSerialFold`). Hillis-Steele regrouping is
  not allowed. The lane declares `sequentialScanAxis` (ADD and MUL, seeded with the identity) and, for the product
  gradients, `sequentialAffineScanAxis` (S[0] = b[0], S[k] = a[k] * S[k-1] + b[k], the multiply rounded before
  the add), or the row declines.
- **top_k / in_top_k**: one ORDER/1 ranking. Value descending, NaN above every value, a tie to the lower index. One
  index array answers the values, the indices and the `in_top_k` membership, so they cannot disagree on a tie.
- **Reference whole lane** (`RefWholeLane`, `graph/reference/ReferenceKernelLane.h`) matches native bit for bit.
  An out-of-range index is an error, never a clamp. `SCATTER_UNIQUE` throws on a duplicate destination.

### Carried-input convolution (`causal_conv1d`, `causal_conv1d_with_prefix`)

The row is a `ConvolutionSchedule` (`ConvolutionCarry`: `OUTPUT`, `STATE`, `PREFIX`), never an op-shaped kind and
never a stage hook. Native's window folds newest lag first, each product and add rounded and never fused; then the
bias, then the optional SiLU. The live length is `clamp(actualLen, 0, L)`. `causal_conv1d_with_prefix` takes an
INT64 `actualLen`; its snapshot is `[W, B, D, K - 1]`. Snapshot slots that a short `actualLen` leaves untouched are
pre-zeroed by the framework. Per-position lanes mask the store with `WHEN`; whole-space lanes store
`SELECT(covered, element, 0)`.

### POOL/1 states only the window programs it can express

`poolRegionRejection` (`impl/RowDispatch.cpp`) declines a POOL/1 region that the vocabulary cannot express, as
`ROWREGION NONE:<reason>`: `pnormpool2d`, `pnormpool2d_bp`, `adaptive_maxpool2d_bp_bp` and `max_pool_with_argmax`.
No vendor entry can resolve them. Max and average pools keep `POOL/1`. A vendor helper is never the reference;
native is. ACL's nearest-neighbour resize is admitted only where `aclNearestIndex` selects native's source index for
every output coordinate.

### CTC (`ctc_loss`, `ctc_loss_grad`) on the carried-region primitives

#### Stage-hook exception (ADR-0184 decision 3)

`RowProgramKind::CTC` is carried by a stage hook. Decision 3 does not allow a row to be one, so CTC is one of the
named exceptions listed in decision 3, not an instance of it.

#### Central lattice program

`CtcLatticeTemplates.h` states native's algorithm once and builds both programs. Streamed lanes with the exact index
bridge (CPU-MLIR, Triton, NVRTC, PTX, Vulkan) run `CarriedRegion`. Whole-space lanes with the tensorized carried
region (reference whole, MLX, StableHLO/TPU, OpenVINO) run `TensorizedRegion`. ACL, NNAPI and oneDNN Graph decline
(`ctc_stage::laneReason`). A sample with `frames` or `labels0` `<= 0` is empty (loss `-inf`, zero gradient). The
logits are log-probabilities and are never normalized. `p_log` substitutes `SD_EPSILON` for a zero sum, and the
gradient finalize is `sd_exp` on every backend.

#### No cuDNN CTC row (ADR-0184 decision 1)

The `cudnnCTCLoss_v8` row and `ctcSoftmaxCompletion` are deleted; cuDNN lists no CTC op (ADR-0159 §3p).
`CUDNN_LOSS_NORMALIZATION_SOFTMAX` computes on `x - lse_t(x)`, where native uses `x`.
`CUDNN_LOSS_NORMALIZATION_NONE` needs `exp(x)`, a value-changing operand. Neither matches native on empty,
past-length or infeasible samples, and the lengths are device operands.

#### Bit-exact parity (ADR-0184 decision 5)

Parity is bit-exact. Its declared exceptions are transcendental leaves and vendor contractions. A vendor's CTC
lattice is neither, which is a fourth reason against a vendor CTC row.

### Device types are legalized exactly, never narrowed

User ruling (2026-11-19): a device or vendor limit is handled in lowering and is never declined at admission, and a
narrowed type is a defect. `DeviceProfile::legalizes` (`graph/kernelspec/DeviceProfile.h`,
`DeviceTypeLegalization.h`) is read by admission, build and probe alike (ADR-0141). A lane declares a bit only where
its lowering does the conversion.

- `FP64_SOFT_EXACT`: a DOUBLE is its 64-bit IEEE pattern, and every operation is the integer sequence of
  `graph/kernelspec/SoftFloat64.h`, bit-identical to native.
- `INT64_WORD_PAIR`, `STORAGE8_PACKED`, `STORAGE16_PACKED`, `FP8_WIDEN_NARROW`: exact word-pair, packed-word and
  FP8-as-UINT8 representations, with `ConversionCompositions.h` for the FP8 conversions.

Removed: `TypeLegalization::FP64_WIDEST_FLOAT` and `fp64WidestFloatBound`. DOUBLE comparisons are bit-exact with no
declared error bound.

### One row is one vendor op (ADR-0184 decision 1)

A call is delegated only when every vendor primitive it invokes computes a distinct output of the op, or is a
prerequisite of that primitive's contract. No output is assembled from several vendor ops, and no vendor result is
edited afterwards by vendor or native code. Layout and dtype operand adapters are translation, not composition.

- Vendor domain: a call outside the vendor-exact domain declines before the vendor runs
  (`platform/VendorDomainAdmission.h`), and native computes the whole op.
- Epilogues: `DelegatedOp::epilogue` exists only on `CONTRACT_EPILOGUE/1` rows. A delegation backend never folds a
  consumer op into a producer's vendor call.
- Vendor gaps run natively; for example, cuDNN has no `sconv2d` row (two cuDNN ops for one op).

### Whole-space NORM gaps (ADR-0184 decision 4)

`lrn`, `lrn_bp`, `distillation_kl_loss` and its gradient state their programs as row data (`NormProgram::windowed`,
`rowFolds`, `positionInput`), never by op identity. The whole-space presentation declines both families until four
missing primitives exist. Each is an open gap, not a steady state: a clipped, zero-filled window along a normalized
axis (`ExprOp::INPUT_SHIFTED` wraps modulo the extent); a fold through a declared `{lanes, group}` tree; a gather at
a per-row data-dependent position; and the class position of a presented element as a value. Until a lane states
them, its coverage cell is the typed decline, never a silent native supply. No vendor LRN is mapped: OpenVINO's
centered window and plugin fold order differ from native.

### ggml_qmatmul serves every GGML block format

`ggml_qmatmul`, `ggml_qmatmul_bp`, `ggml_qmatmul_lora` and `ggml_qmatmul_lora_bp` accepted only Q8_0, Q4_K and Q6_K.
Block geometry now comes from the one table in `GgmlBlockDecodeTemplates.h`, shared by native, the lanes and the
decode. CUDA keeps its dedicated kernels and adds a warp kernel for the 32-element formats and a block kernel
(`blockReduceSum`) for the 256-element formats. The stablehlo, mlx and reference-whole lanes are open.

### Zero-input rows key their variants on output 0

Only a row with `numInputs == 0` may declare signatures with an empty input list. Each uses `ANY_IN_MASK` and computes
in its output's storage class. Output 0's dtype keys the variant. `tri`'s diagonal is `LongType` end to end.
Parity is held by `TriEyeZeroInputLaneParityTest`.

### Held storage view and FLOAT32 scopes in an INTEGRAL walk

A HALF or BFLOAT16 chain that moves words runs as an INTEGRAL program and holds FLOAT32 scopes inside its i32 walk.
OpenVINO rejected `ExprOp::BITCAST` and declined every scope other than its compute element, which would narrow a
cell admitted in value form. The lane already holds `StorageBitcastOp`
(`OpenVinoRealConversionLane::bitcast`, `openVinoStorageRetype`). The resulting rule is stated under
"OpenVINO storage bitcast" below.

**Implementation state:** Token programs and scans are admitted on MLX, StableHLO and the reference whole lane. The
carried convolutions run on every lowering lane the build has. The CTC lattice is a central program. Nothing in this
change was built or run; the statements rest on clangd syntax checks, `javac` and read-throughs.

**Open work:** `POW` and `ATAN2` at DOUBLE on StableHLO and the MLX Metal class decline (open primitive gap, decision
4). A soft bounded loop longer than the unroll bound on a GPU stream has no device kernel (`loopRegionDecline`). MLX
Metal declines `FMOD` and `REMAINDER` until its Prims bind `RemU`. The printed MSL kernels of the soft path were
never executed (Apple-only).

**Rejected alternatives:** Hillis-Steele regrouping of scans. A cuDNN CTC row with a native edit of its loss.
`CUDNN_LOSS_NORMALIZATION_NONE` fed `exp(x)`. Narrowing DOUBLE to float to fit a device limit (`FP64_WIDEST_FLOAT`,
removed). A cuDNN `sconv2d` row.

### FLOAT32 scope of an INTEGRAL walk

A scope is admitted only on its StorageExact proof (`openVinoFloat32ScopeOfIntegralWalk`): the island
compiles under inference_precision(f32); HALF/BFLOAT16 values fed to the integer walk come from the
lane's conversion adapter; operands are scope nodes or exact word values; every value leaves as a T
word, never an output. Or the scope is one comparison (CMP_LT/LE/GT/GE/EQ/NE) of two integers, each
converted once to FLOAT32 (`openVinoFloatComparisonOfIntegers`).

A position statement is never a scope. STORAGE_ROUND and contracting sums decline, since they would
read the INT16 storage view; sums are admitted under SEPARATE only.

### Other FLOAT32 scopes (INC-5316b2c2fb35)

`composeIntegralFloatReturn` (EXP ... ATAN2, POW) and INTEGRAL_AGGREGATE rows stay declined: the
central boundary tags FLOAT32, but native's integral p_* evaluate in DOUBLE, so they disagree above
2^24. Once INC-5316 widens the central scope to FLOAT64 they become DOUBLE scopes, always declined.
Lanes that can reinterpret bits widen; NOT_ADMITTED is reserved for oneDNN Graph, NNAPI and ACL.

**Implementation state:** the OpenVINO HALF/BFLOAT16 cells are raw-exact against native
(`FusedChainStorageWordLaneParityTest`); `ExprOp:bitcast` maps onto `dl4j_expr::StorageBitcast`
(`DelegationVendorOpListTest`).
**Open work:** INC-5316 widening to FLOAT64.
**Rejected alternatives:** admitting the integral-float FLOAT32 scopes on the i32 walk (2^24 defect).

### Labels cited by code but never defined in the ADR-0184 text

Source comments cite the ADR-0184 labels below. The ADR text never defined them; they were work-unit
labels. Each statement is reconstructed from the citing comments in the tree on 2026-12-11.

#### Central row gaps (ADR-0184 P1)

"P1 small rows" are rows that every compiled lane declined for the same reason: the row's central
program or contract could not state the call. No lane lacked a primitive, so the fix is central.
`CentralRowGapKernelSpecLaneParityTest` lists them. `maxpool2d` and `maxpool2d_bp` fold a BOOL window
as the 0/1 UINT8 it holds and need no integer seed constant (ADR-0181 rule 5). `deconv2d` at INT8 is
scheduled with INT32 accumulation and one conversion to FLOAT32. `deconv3d` reads a BOOL input like
every other integral input.

#### Integer-argument scalar leaf `ARG_PARAM` (ADR-0184 P2)

`ARG_PARAM` is an `ExprOp` leaf (`KernelExpr.h`): the integer argument `index` of the call. It is iArg k
under `ExprArgSource::IARG` and bArg k (0 or 1) under `ExprArgSource::BARG`, the value native reads as
`INT_ARG(k)` or `B_ARG(k)`. A call that omits an iArg binds the row's declared native default
(`KernelSpec::iArgDefaults`). No row declares a bArg default, so a call that omits a bArg declines. The
leaf is a value of the call, restated centrally and never walked by a lane. It was added for the
diagonal offset, the upsampling factors and `tri`'s k.

#### Shape arithmetic binding `ARITH` (ADR-0184 P3)

`ArgBinding::Kind::ARITH` (`RowGraph.h`) is one INT64 value resolved at walk time against the call's real
shapes and arguments (`RowGraphWalk.h`). `AFFINE` is `arithConstant + sum_k arithCoefficients[k] *
arithTerms[k]`. `EXACT_QUOTIENT` is `arithTerms[0] / arithTerms[1]`; it declines when the division is
inexact or by zero (`rowArithCombine`) and never rounds. A term is a LITERAL, a parent iArg (or a parent
bArg as 0/1), a single-extent SHAPE (never `allDims`) or another ARITH. Every intermediate is checked
against INT64 overflow, and an overflow declines. ARITH is allowed in iArg slots and `STORE_AT`
coordinates only (`KernelSpecConsistency.cpp` checks it). It was added for extents a native op derives
by arithmetic: `group_norm`'s channels / groups, upsampling's extent * factor, an adaptive pool's window
bounds.

#### Guard argument source (ADR-0184 P4)

`RowValue::GuardSource` (`RowGraph.h`) names which call argument `guardArgIndex` reads. `BARG` is the
default (lora/loha's `transposeWeight`): it reads bArg k, and a call that omits it reads true. `IARG`
reads iArg k tested against 0, as native's `(bool)INT_ARG(k)` does (`fused_batch_norm`'s `isTraining`);
native reads that iArg unconditionally, so a call that omits it declines (`guardRejection`).
`OUTPUT_INTEGRAL` reads no argument: it tests whether the real output's type is an integer type
(`DataTypeUtils::isZ`).

#### Quantize layouts that are not admitted (ADR-0184 D4, ADR-0184 D6)

From `KernelSpecRowsQT.cpp`. `kv_cache_quantize` runs RowGraph's kv_cache_quantize graphs, one per
format (INT4 by row-length parity); its row-inline layout (iArg 1) is not admitted (D4).
`fp8_quantize`'s per-token modes run the two fp8_quantize graphs (E4M3, E5M2); mode 2 is not admitted
(D6 and D7).

*Backend-specific parts of this former ADR are in ADR 0098 (OpenVINO).*

## KernelSpec primitive consolidation, RowGraph composition, and delegation boundary (ADR-0200)

**Former status:** Proposed (2026-11-27). Amended by Decision 6 (seven invariants) and by a second amendment adding Decision 7 and Phase 0, which run before `HW-1`.

KernelSpec rows are still fixed op by op. The middle layer has 49 `RowProgramKind` values (`RowDispatch.h:148-197`), 17 family `*StageHooks` headers and over 2.7 MB of central multiplexers, and `RowGraph` lacks conditional and multi-result nodes. The decision makes `RowGraph` the composition IR, reduces `RowProgramKind` to core primitives, gives types, admission and lane tests one author each, and keeps software emulation out of delegation lanes.

### Decision 1: Complete `RowGraph` as the universal composition IR (ADR-0200 Decision 1)

Five capabilities make new op-family kinds, `*Contract`s and `*StageHooks` unnecessary:

1. `STORE_AT` lowers to `SCATTER`; `KEYED_FOLD` lowers to a keyed scatter-fold (`U7c`).
2. `RowGraphNode` gets a guard (`RowNodeGuard`), evaluated in `describeRowGraphNodes`, with an explicit fallback `RowValue`.
3. `IArgVariants` may build a multi-output `KernelExpr`, a `const RowGraph*` composite or a core primitive contract.
4. MAP bodies and `RowGraph` `CALL`/`LOOP` nodes declare per-output `DataType` and shape rules.
5. `ARG_PARAM`, `OUTPUT_EXTENT`, `INPUT_EXTENT` and `INPUT_SCALAR` bind uniformly through `RuntimeShapeTable.h` (ADR-0194).

### Decision 2: Collapse `RowProgramKind` from 49 to 10 core primitives (ADR-0200 Decision 2)

Retained: `NATIVE`, `MAP`, `REDUCE`, `SCAN`, `CONTRACT`, `LAYOUT`, `SCATTER`, `ORDER`, `RANDOM_GENERATION`, `ROW_GRAPH`. Of the other 39, 14 fold into `MAP`, 10 unify into `CONTRACT` or `SCATTER`, and 15 become `ROW_GRAPH` composites. `FamilyStageHooks.h` shrinks from 17 headers to at most 6, 13 single-op stage-hook headers are deleted, and `struct KernelSpec` uses one tagged program union in place of about 15 expansion enums.

### Decision 3: Replace the `ProgramPrimitives.cpp` transcription with direct queries (ADR-0200 Decision 3)

Each core lowering module implements `requiredPrimitives(const RowDispatch&, ProgramLanePresentation)` beside its admission code. The 503 KB hand table and `PP_UNDECLARED` are deleted. A `ROW_GRAPH` is admitted iff every materialized child node's core primitive is admitted on the lane.

### Decision 4: Compiler-lane vs. delegation-backend boundary (ADR-0200 Decision 4)

Compiler lanes (`CPU-MLIR`, `Triton`, `NVRTC`, `PTX`, `Vulkan`, `LevelZero`, `StableHLO`, `Hexagon`) implement the core primitives and remain the universal fallback. Delegation backends (oneDNN, OpenVINO, ACL, NNAPI, cuDNN, MIOpen, Accelerate, MPS, MLX):

- MUST NOT carry software carrier or type emulators for dtypes the vendor lacks. OpenVINO's `i64`-on-`i32` limbs, MLX's soft `binary64` and NNAPI's BF16 LUT are to be retired. The lane declines (`VendorOpOutcome::REJECT`) and the resolver routes to a compiler lane, never by narrowing `DECLARE_TYPES`.
- MUST run vendor matching (`SOFTMAX`, `SDPA`, `LayerNorm`, `Conv+Bias+Act`, `LSTM`/`GRU`) on the canonical `RowGraph`, before transcendental or rounding micro-expansion. This replaces the 16 `*RegionMapping` protocols and revives the dormant `SOFTMAX` matcher (`OneDnnGraphKernelExprLane.cpp:6653`).
- `VendorNativeFixup.h` per-element host repair is retired where ADR-0184's declared parity bounds apply. Exact repair stays only where a bit-exact integer or index contract requires it.

### Decision 5: Harmonize native quirks that block primitive sharing (ADR-0200 Decision 5)

Native contracts change in the CPU and CUDA helpers together:

- `gpu_top_k_sample` and `gpu_top_p_sample` (`seed ^ 0xdeadbeef`) move to `describeRandomStreamSource` as the named policy `LOCAL_SEED_PAIR`.
- Attention mask value and alignment become data inputs of one `RowGraph` attention composition, with no per-variant `AttentionContract`.
- `INPUT_SHIFTED` and `INPUT_LAST_AXIS_AT` become `INPUT_GATHER` over `OUTPUT_COORD`. `BOUNDED_LOOP` is deprecated so scalar `ExprGraph` stays acyclic. `FAST_EXP`, `FAST_EXP_APPROX`, `EXP_SCALED` and `SQRT_SEED` give way to `EXP`/`SQRT` where declared ULP bounds govern accuracy.

### Decision 6: Invariants every unit preserves (ADR-0200 Decision 6)

Consolidation changes where an op is described, never what it computes or which calls it accepts. A unit that cannot keep an invariant stops and reports.

1. **Extent independence (ADR-0194).** No artifact or cache key folds an extent value. `RowNodeGuard` tests attributes, operand presence and dtype, never extents; `AXIS_EQ` is forbidden (use a runtime `SELECT`). A fixed-extent vendor declines at admission.
2. **One admission predicate.** Census, runtime admission and emission share one per-primitive query. After `WU-3.1`, a census ADMIT that runtime declines fails `KernelPrimitiveConformance`; it is never booked as a lane gap.
3. **Widen-only dtypes.** Nodes state storage, compute and accumulator types. No unit narrows `DECLARE_TYPES`, a lane dtype mask or a node result type.
4. **Emulator removal keeps every cell.** An emulator goes only when a same-device compiler lane admits every (op, dtype) cell it served. MLX on `apple-m` for `DOUBLE` keeps its emulator; cross-device routing is no substitute.
5. **Resolution, never fallback.** Declines happen at admission. No post-start fallback, slot reroute, forced `GraphExecutionMode`, DSP disable or mid-inference plan-cache clear. A lane that admits and then fails calls `markFailed`, then throws.
6. **A lowering change bumps persisted identities.** The DSP plan disk cache (ADR-0093), Vulkan caches (ADR-0115), the OpenVINO compile cache (`INC-6e9d668e0651`), and the Triton, NVRTC and PTX caches key on a lowering identity that a changed program must bump. A disk-cache HIT across a lowering change is invalid evidence.
7. **Delete only after an equivalence witness.** The old path stays live until every lane that admitted it matches bit-identically or within the row's bound, and none loses admission. Attention, norm, GEMM/conv epilogue and decode families also pass `/regress` and `/bench --tokens 250` first.

### Decision 7: Types, admission and lane tests each have one author (ADR-0200 Decision 7)

After Phase 0, a compiled-path failure has three homes: a native op bug, a row-expression bug, or a per-backend primitive-cell bug.

1. **One `RowTyping` pass** runs after describe and before admission, using only `resultType`, `operandGradientType`, `valueInputJoinType`, `matmulGemmAccumulator`, `floatAccumulatorOf` and `convolutionComputeType`. Describers, stage hooks, schedules, part builders and region mappings stop assigning `.compute`, `.storage` and `.accumulator`. Nodes name a `RowResultType` rule (`INFER_FROM_CALL`, `SAME_AS_INPUT`, `FIXED_DTYPE`, `PARENT_OUTPUT`); catalog init fails on any `UNKNOWN`.
2. **Schedules choose geometry, never types.** A schedule may reject only by naming a missing primitive cell.
3. **One admission entry point** per (row, lane, signature). `CENTRAL_TYPED_ADMISSION` remains only where the host cannot emit for the lane.
4. **One harness, `KernelSpecLaneRowParityTest`.** Cases are row × admitted lane × dtype signature × layout (C, F, offset view, stepped view) × in or out of place. The oracle is native eager with the same in-place-ness and engine pin. Admission comes from the census, never a hand pin. A `*LaneParityTest` class retires only when every case maps to a generated case.
5. **`KernelPrimitiveConformanceTest`** tests each (primitive, lane, dtype signature) cell once. A row that fails while its cells pass has an expression bug.
6. **Every RED is tagged** `NATIVE`, `EXPRESSION`, `PRIMITIVE:<lane>`, `MIDDLE` or `HARNESS`. A `MIDDLE` or `HARNESS` RED is fixed in the pass, the admission function or the harness, never in the op.

### Phase 0: One author for types, admission and lane tests (ADR-0200 Phase 0)

Starts after k13 closes. The k13 batch-1 failures rooted in native ops, the middle layer (an unbound `compute`/`storage` in `separableConvolutionPart`, a `forwardScheduleOf` rule that rejected native mixed-float GEMM) and the test harness, not in expressions or primitives. The tree has 308 hand `.compute`/`.storage`/`.accumulator` assignments in 65 files and about 67 hand-written `*LaneParityTest` classes.

#### Unit WU-0.1: `RowTyping` pass and init validator

Runs in witness mode first. A narrower hand assignment or `UNKNOWN` is an existing bug and the pass wins; a narrower pass result is a pass bug. Done at 0 unexplained mismatches and 0 `UNKNOWN` on the cpu, cuda and vulkan catalogs.

#### Unit WU-0.2: Delete hand type assignments and schedule type rules (ADR-0200 WU-0.2)

Starts after the WU-0.1 witness is clean, with up to 3 agents on disjoint batches; header-resident assignments wait for `HW-1`. Done when only `RowTyping.cpp` and lane-emitter internals assign these fields, witness types are unchanged and the ledger has not decreased.

#### Unit WU-0.3: One admission entry point (ADR-0200 WU-0.3)

The census calls the runtime admission function and, where the host can emit for the lane, also runs emission. Done at 0 per-engine census-vs-runtime disagreements.

#### Unit WU-0.4: Generated lane harness, conv pilot

Folds the five conv and deconv `*LaneParityTest` pilot classes into generated cases, with a case-by-case mapping. Done when the harness runs on `nd4j-native` and `nd4j-cuda-12.9` with `CaseFilterExtension`.

#### Unit WU-0.5: RED layer tag

Adds a `layer` field to `tools/agent-workflow/coverage_ledger.py`.

Phase 0 exit: ledger ≥ 1251 / 500 / 36; validator 0 `UNKNOWN`; census-vs-runtime disagreements 0 on pilot families; conv pilot migrated with no case lost; any changed row bumps the lowering identity.

### Phase 1: Complete `RowGraph` composition primitives (ADR-0200 Phase 1)

Goal: express the blocked `KernelSpecRows{AT,AU,LY,MO,QT,RC,SM,VL}.cpp` ops and single-op kinds as `RowGraph` or MAP data.

- `HW-1` (one agent, one header commit): `RowGraph.h`, `RowGraphWalk.h`, `IArgVariants.h`, `KernelSpec.h`. Adds `RowNodeGuard`, `fallback` and `RowResultType` to `RowGraphNode`, lifts the single-output restriction on `IArgVariants` composites, and removes header-resident hand types.
- `WU-1.1` to `WU-1.4` (parallel, disjoint files): lower `STORE_AT` and `KEYED_FOLD`; generalize `IArgVariants` to `RowGraph` and multi-result bodies; unify constant-generation leaves; collapse duplicated static graphs (`kPointwiseConv2d*Graph` 4→1, `kClipByNorm*Graph` 8→2, `kNorm*Graph` 10→2) and register blocked ops such as `fp8_quantize` and `lstmBlockCell`.

Phase 2 (eliminate the 30+ redundant `RowProgramKind`s and 13 single-op stage-hook headers in two waves) continues in the next part.

**Implementation state:** Design only. The status is Proposed, and this part records no completed unit.
**Open work:** `HW-1`, `WU-0.1` to `WU-0.5`, `WU-1.1` to `WU-1.4`, the Phase 0 exit and Phase 2. Source conflicts: Decision 2 retains 10 core kinds, while Decisions 3 and 4 refer to 9 executable core kinds (`MAP` to `ROW_GRAPH`); the `HW-1` list names `AXIS_EQ`, which Decision 6 forbids.

### Working Rounds 2A and 2B: fold kinds into core primitives

- WU-2.1 folds 14 generator, position and cast kinds into `MAP`. WU-2.2 moves `KV_CACHE_UPDATE` and `KV_SCATTER` to
  `MAP`, and `SCATTER_UPDATE`, `SCATTER_INDEX`, `PAGED_KV_APPEND` and `TAD_SLOT_MOVE` to one `SCATTER` descriptor.
- WU-2.3 demotes `VISION_EMBEDDING_MERGE`, `CTC`, `OPTIMIZER_UPDATER`, `SPATIAL_TRANSFORM`, `COMPACTION` and `LINALG`
  to `ROW_GRAPH`. WU-2.4 unifies `MATMUL`, `EINSUM`, `CONVOLUTION` and `WINDOW` under `CONTRACT`.
- WU-2.5 demotes `NORM`, `LOSS_REDUCTION`, `ATTENTION` and `ATTENTION_BP` to RowGraphs. Compiler lanes keep
  FlashAttention-style fusion as a lowering pass over `CONTRACT → [MAP] → softmax → CONTRACT`, because lowering owns
  fusion, not the op spec (ADR-0184 Decision 2). GPU throughput must not regress.
- WU-2.6 demotes `DENSE_RECURRENCE`, `RECURRENT_SCAN`, `TOKEN_FILTER` and `TOKEN_SAMPLER` to RowGraphs.

### HW-2 and Phase 3: header trim and primitive queries

HW-2 is one header commit. It trims `RowProgramKind` from 49 to 10 kinds (`NATIVE`, `MAP`, `REDUCE`, `SCAN`, `CONTRACT`,
`LAYOUT`, `SCATTER`, `ORDER`, `RANDOM_GENERATION`, `ROW_GRAPH`) and deletes the retired `*StageHooks.h` and
`*Templates.h` files. WU-3.1 replaces the 503 KB `ProgramPrimitives.cpp` transcription with a dispatcher of about
15 KB. Admission and emission must call the same helper for required tokens.

### Phase 4: delegation boundary

Vendors register declarative patterns over core primitives and RowGraph templates. Matching runs before transcendental
micro-expansion (WU-4.1). The software emulators are removed: OpenVINO's `i64`-on-`i32` limbs
(`OpenVinoKernelExprLane.cpp:1900`), MLX's `binary64` (`MlxSoftFloat64.h`) and NNAPI's BF16 lookup table. Those ops
decline to the compiler lane. The `ReduceMax`/`ReduceMin` host repair pass in oneDNN Graph
(`OneDnnGraphKernelExprLane.cpp:5505`) is removed.

### Phase 5 and HW-3: native quirks and ExprOp hygiene

WU-5.1 adds `LOCAL_SEED_PAIR` to `describeRandomStreamSource`; accumulation never narrows. WU-5.2 deletes
`ExprOp::INPUT_SHIFTED`, `BOUNDED_LOOP`, `LOOP_RESULT` and `LOOP_CARRIED`. HW-3 removes the retired `ExprOp`s from
`KernelExpr.h`.

**Implementation state:** The source states no implementation state for these units. They are scheduled.

**Open work:** All units and header windows above. Old `RowProgramKind` values stay compile-valid until HW-2. Targets
from the 2026-11-27 baseline: `RowProgramKind` 49 to 10; `ProgramPrimitives.cpp` 503 KB to under 20 KB; decode tok/s
with no regression.

## Slice-granular runtime-coordinate STORE_AT in RowGraph loops (ADR-0205)

**Former status:** Proposed (design). Related: ADR-0184 decision 3, ADR-0168, ADR-0200, ADR-0201.

A RowGraph LOOP writes one slice of a real output per round (`y[t]` for `selective_scan`). No graph can express that
write, so those ops stay body-less rows. The staged lowering declines `STORE_AT` and `KEYED_FOLD` nodes
(`RowDispatchSelect.cpp:5071-5077`). A masked update is rejected because `0 * NaN` poisons the output. A post-loop
copy-back is rejected because it needs a trips-sized scratch.

### 1. ROUND_ORDINAL binding

`ArgBinding::Kind::ROUND_ORDINAL` is the enclosing LOOP's 0-based round ordinal, an INT64 device value. It is legal only
in a `storeCoords` binding of a node in a LOOP body with `ordinalInput >= 0`. It is never resolved to a `LongType`.

### 2. Slice store into a parent real output (ADR-0205 Decision 2)

A body node with `result.kind == OUTPUT`, a parent real output index and non-empty `storeCoords` is a slice store. It is
not carried state and never changes `realOutputs` or `carriedOutputs`.

### 3. One coordinate per leading axis

`storeCoords` has one entry per output axis. One entry is the `ROUND_ORDINAL` binding, alone or summed with `LITERAL`
terms, and a node has at most one ordinal axis. A store with no ordinal term stays declined.

### 4. Lowered steps may write a slice

`RowDispatch::MatmulAddressing` gains `outputSliceAxis = -1` and `outputSliceOrdinal = -1`. The ordinal is read on the
device, never on the host. The defaults keep the whole-output write.

### 5. STORE_AT lowering (ADR-0205 Decision 5)

`lowerSliceStoreAt` lowers a `ROUND_ORDINAL` store to a `copy_Into`-class row call that narrows to the declared type.

### 6. Lanes lower or decline

A lane that cannot write a slice at a device offset declines with a typed reason naming the missing primitive. It must
never silently supply the op from native (ADR-0201).

#### Step 2 gate (ADR-0205 Step 2)

`RowGraphSliceStoreReferenceTest`: a two-round loop lands slices at indices 0 and 1 and changes nothing else.

#### Step 3 gate (ADR-0205 Step 3)

`selective_scan` and `ssm_scan` match native bit-exactly on the reference lane, with trips in {1, 2, 7}.

#### Step 5 gate (ADR-0205 Step 5)

One parity witness per op on every lane that lowers it. The recurrent family follows one op per unit.

**Implementation state:** Design only. The source records no step as landed.

**Open work:** Land steps 1 to 5 in order. A graph that uses the slice store lands at step 3 or later.

**Rejected alternatives:** Masked update; post-loop copy-back.

### Conformance probe for the slice store (ADR-0205 P16)

Cited by code, not defined in the ADR text. `KernelPrimitiveConformance.cpp` names its
primitive-conformance case P16 (`composition_p16_loop_slice_store_body`): a LOOP carries state c
initialized to x, adds `step` each round, and stores each round's updated slice into parent output 0 at
`{ROUND_ORDINAL, 0}` through the slice `STORE_AT`. The graph is in the tree on 2026-12-11, although the
ADR text records no step as landed.

## Keyed fold and run-time input scalars (ADR-0204)

**Former status:** Never filed; reconstructed from the code comments that cite it. The source states no amends or
supersedes.

### Out-of-range segment ids (ADR-0204 (a))

Segment rows treat an id outside `[0, segments)` as DROP_OUTSIDE: it adds nothing and records nothing
(`IndexMovementSlot.cpp:421`). KEYED_FOLD Option (S) matches the `DOUBLE` accumulator of `ReferenceLaneHarness.cpp`
(`RowDispatchSelect.cpp:5043`). A multi-rank keyed fold is declined because it has no consumer yet
(`RowDispatchSelect.cpp:5397`).

### Run-time input scalars (ADR-0204 (f))

A CALL node's tArg bound to `ArgBinding::inputScalar` reads element 0 of a real input at run time. Only a single-result
CALL node may use one (`RowGraphWalk.h:480-483`). It lowers only as a GEMM node's alpha, tArg 0
(`RowDispatchSelect.cpp:4692-4703`). `batched_gemm_bp` fuses its `dLdA` and `dLdB` GEMMs with that alpha
(`KernelSpecRowsLA.cpp:258`).

### Histogram and bincount composites (ADR-0204 (2b))

These composites lower through KEYED_FOLD Option (S) (`KernelSpecRowsSG.cpp:294`, `:334`, `:356`).

**Implementation state:** The source states no ADR-level status. The cited code paths are present.

**Open work:** The multi-rank keyed fold has no consumer yet.

## Ops described by shared primitives and contracts (ADR-0150)

**Former status:** Proposed (2026-10-23). Amended by ADR-0184: delegation lanes translate only their vendor-list ops.

Consumers inferred identity from names and argument counts, because rows shared one category tuple despite different
argument conventions. Rows declare semantics; lanes implement primitives.

### Rows declare semantics; lanes implement primitives

- Math is authored once in KernelSpec ExprGraphs and shared contracts. A lane maps, composes, supplies or rejects
  ExprOp primitives; it never compares operation names or hashes, or adds an operation enum.
- Vendor tables are keyed by primitive or contract kind, never by identity.

### Argument conventions are row data

- `MatmulArgSpec` and `LayoutSliceArgs` declare their conventions; wiring counts never choose an operation.
- Conditional MAPs use `argumentBody`, not an unconditional `hasBody`.

### One resolver; admission equals build

- `describeMap(dispatch, row)` (RowDispatchSelect.cpp) checks each non-REDUCTION body row once for all lanes;
  `kernelspec::admitDispatch` (RowDispatchTemplates.h) is each lane's legality walk.
- A build failure after admission throws its reason. It never routes silently to native execution, another lane or
  a disabled feature.

**Implementation state:** Shared-row code is in source; runtime qualification awaits the lane-parity gate.

**Open work:** remove `StructuralKind` files after the last live consumer migrates.

**Rejected alternatives:** `StructuralOpKind` and its identity/arity tiers, which form a second operation table.

## KernelSpec rows for every declarable op (ADR-0169)

**Former status:** Accepted (2026-11-10); phase R0 landed, row batches in progress. Builds on ADR-0141, ADR-0156,
ADR-0168.

385 declarable ops had no row, hiding 4,117 op x dtype cells from the census. Registration in one
`KernelSpecOpTable.cpp` made parallel authors collide.

### One registration file per batch

Each batch is `impl/KernelSpecRows<Batch>.cpp`, listed in `impl/KernelSpecBatchRows.cpp`; batches never touch
`KernelSpecOpTable.cpp`.

### Body-less categories (ADR-0169 decision 2)

- `CONTROL`, `LIST` and `HOST_EFFECT` rows state only identity (arity, dtypes). Execution is a DSP plan mechanism,
  not a kernel.
- The census reports these cells `NATIVE_DEFERRED`, never declined or missing, and never counts them as admitted.
- Batch E (`impl/KernelSpecRowsE.cpp`) holds 26 such rows: 6 CONTROL, 12 LIST, 8 HOST_EFFECT.
  `autoregressive_decode` is the CONTROL row carrying the host-orchestrated decode loop.

### Backprop rows are derived (ADR-0169 decision 3)

- A central adjoint table (ADR-0156 P2), keyed by primitive, Reduce monoid and data-movement kind, generates each
  `_bp` row through one entry point.
- Hand-written backprop keeps its names, inputs and dtypes; primitives without a backward rule are listed
  explicitly.

**Implementation state:** Phase R0 landed; row batches in progress.

**Open work:** remaining batches. `SEARCH_SORTED`, the sparse family and structural-op programs need design tasks
first, since each needs a new primitive per lane.

## Legacy op identity derived from native tables (ADR-0170)

**Former status:** Proposed (2026-11-11). Nothing in the Decision section is implemented.

`legacy_ops.h`, the Java classes' own `opType()`/`opNum()`, and the `LegacyOpMapper.java` switches disagree. About
3,000 unresolved parity cases have no Java class, and some entries misroute to a class with a different key.

### 1. Derive the Java mapping from class identity

- Build `(opType, opNum, arity) -> class` at class-holder initialization from non-`CustomOp` legacy classes. Arity is
  part of the key (`CompareAndSet` is 13 unary, 12 with `y`); duplicate keys fail initialization.
- `LegacyOpMapper` keeps one named table of pre-renumbering serialized ids; `FlatBuffersMapper` keeps name-first
  resolution.

### 2. Alias legacy kernels to declarables

- A `(family, kernel) -> declarable` map generalizes `legacyIntKernelDeclarable` (`KernelLaneCoverage.cpp`) beyond
  the seven `*_INT` kernels.
- A kernel is aliased only when its declarable provably dispatches to that legacy loop; otherwise it is reported
  unreached, never covered.

### 3. Consistency check

A `platform-tests` test fails on an unmapped native `(family, opNum)`, a misroute, a stale Java class key, or an alias
absent from `OpRegistrator`.

**Implementation state:** Landed: `TRANSFORM_STRICT` 57/58 map to `Mish`/`MishDerivative`; `SCALAR` 36 maps to
`LeakyReLUDerivative`; `LegacyOpMapper.pairwiseTransformOpClass(int)`. Misroutes are documented, not changed.

**Open work:** which unmapped kernels truly dispatch to legacy loops; whether `BaseBroadcastBoolOp.opType()` should
return `BROADCAST_BOOL`.

**Rejected alternatives:** resolving one family by another family's number; any fix must key on `(family, opNum)`.

## Row type signatures and value-typed template IR (ADR-0161)

**Former status:** Proposed (2026-11-05). Extends ADR-0141 (One Meta Emitter), ADR-0151 (op and backend
coverage reporting) and ADR-0154 (central element types and conversion compositions).

Dtype defects surface one KernelSpec lane at a time. One op's dtype contract is restated in the native
`OpDescriptor`, the row signatures, `ConvolutionSchedule.cpp` admission, `floatAccumulatorOf`,
`kernelCoverageProbeInputTypes` and each parity test's `probeDtype`, and nothing checks that they agree.
Template IR values also lack their own type: a stage binds one ambient `LaneTypes`, so INT64 positions,
BOOL predicates and INT32 or FLOAT32 accumulators need special cases in every lane. Lanes check types with
different strictness (PTX rejects register-width mismatches, Triton's MLIR verifier rejects every element-type
and shape mismatch), so one shared bug appears on one lane only. The decision: each row declares one typed
signature, every value carries its element type and shape, the CPU reference lanes gate every row, and a
lane declines a tuple only for a declared physical fact.

### 1. One typed signature per row (ADR-0161 Decision 1)

Each row declares one `RowTypeSignature`: operand roles (DATA, WEIGHTS, BIAS, INDEX, MASK, SCALE,
ZERO_POINT, STATE) and type variables with constraints. Convolution is `conv(x: T, w: W, b: O?) -> O`.
Every other layer is derived from the signature or checked against it:

- **Native admission.** The native descriptor must accept every tuple. The gate fails on a tuple native
  rejects and on a native-accepted combination the signature does not cover.
- **Schedule and template admission** consume the resolved tuple. A schedule may still decline a tuple,
  but only for a stated non-dtype reason.
- **Accumulator and coverage.** The accumulator comes from the signature rule. COVERAGE cells are keyed
  by concrete tuple, not by one swept dtype.
- **Widening only.** No tuple a lane admits today with native-equivalent results may be dropped. An
  undeclared tuple is added to the signature.

### 2. Value-typed template IR (ADR-0161 Decision 2)

Every value that shared templates create carries its element type and shape. Each `ExprOp` / `TensorOp`
has a typing rule in one table beside `ExprOp`. Compare and TRUTH produce BOOL. `REDUCE_POSITION` and
position arithmetic produce INT64 or the position width. WIDEN and NARROW are the only element-type changes,
and they are explicit. Elementwise statements require equal operand types. A lane translates a resolved
`(op, operand types, result type)` into an instruction and never derives a type from ambient state.
`LaneTypes` remains only the default for constants and fills, which are typed at creation. On completion,
`positionCarrierConst`, `rawTruthinessOf`, `PositionRegion` and the per-lane carrier overrides are deleted.

#### Per-node held-type plan

`typeExprWalk` gives every node of a lane's composed body a `heldType` and an `operandType`. BITCAST holds
the opposite-kind type of its operand, CONVERT holds its target, and SELECT holds its arms' type. Every
implicit promotion is an explicit CONVERT (ADR-0165). The admission verifier (`checkComposedExprLane`)
declines through `RouteCause::CENTRAL_COMPUTE_TYPE`, so one central issue is reported per program rather
than one EMISSION_DEFECT per lane. The shared node policy converts an operand only where its held type
differs from the type the plan requires. `emitNode` THROWs when a lane value does not hold `heldType`.
STORAGE_ROUND rounds its operand to the storage dtype and returns the value in the compute dtype
(`KernelExpr.h`); `composeStorageRoundFrom` is its one lowering. The raw-predicate and held declaration
kinds are distinct types that do not convert into each other, because swapping them changes the verdict.

### 3. The CPU reference lanes are the gate (ADR-0161 Decision 3)

The reference lanes (`RefWholeLane` / `RefStreamedLane`, `graph/reference/`) run every row against every
signature tuple on CPU before any device lane. A typing violation is a CONTRACT_VIOLATION cell, reported
apart from numeric MISMATCH, and it fails the KernelSpec gate. Phase 0 wires `refRequireToken`, which had
no call sites, into WIDEN, NARROW, SELECT and `storeTensor`. It also implements `REDUCE_POSITION` and adds
ambient-vs-operand and store-span checks.

### 4. Lane capability is declared data (ADR-0161 §4)

A lane may decline a tuple only through a declared physical fact in its lane table: storable or computable
dtypes (Vulkan without `shaderFloat64`), missing instructions (PTX's `.approx`-only transcendentals, covered
by `PtxLibmModule`), execution geometry (`ContractGeometry::TILES` vs `POSITION_VECTORS`), or resource
limits. Any other DECLINE or EMISSION_DEFECT is a bug in the shared row or in the lane's translation.

A whole-tensor lane also declares the element types its vendor runtime holds. For the rest it declares a
measured equal-width carrier, which generalizes `oneDnnForwardedHolding`. An empty declaration is a gate
failure. Admission must equal build (ADR-0141): a probe runs the vendor's own type-legalizing build step.

### Phases (ADR-0161 Phases 0-3)

0. Reference-lane gaps (section 3). Landed.
1. Signature tuples in coverage. Add `RowTypeSignature`, starting with convolution, mixed-storage GEMV
   (ADR-0127), gather/scatter (ADR-0128), segment ops (ADR-0132), index reductions and the quantized GEMM
   family (ADR-0123). Key COVERAGE by tuple and add the registration gate against native descriptors.
2. Typed values in `KernelTemplates.h` and `RowDispatchTemplates.h`, with lanes receiving resolved types.
3. Delete the ambient special cases once every lane consumes resolved types.

Phases 1 and 2 touch shared headers. Each must pass the KernelSpec gate and the lane parity classes on CUDA
and CPU before the next phase starts.

**Implementation state:** Partially implemented. Phase 0 landed. Phase 1 is partial: when exactly one
signature admits the swept operand-0 dtype, `kernelCoverageProbeInputTypes` takes every position from that
signature; otherwise the union is kept. Phase 2 progress is recorded for the plan, its verifier, the
`emitExpr` cross-check and `exprValueType`. Triton, CPU-MLIR, the reference lanes, ARM ACL, Android NNAPI,
StableHLO and OpenVINO realize the contract. Lane element facts come from `ElementTypeTable` and
`ElementTypeMlir`. The source records no Phase 3 completion.

**Open work:** The SIMT family (NVRTC, PTX, Vulkan, Level Zero) must adopt the held-type contract and delete
`nvNodePolicy` / `valueType`, `ptxNodePolicy` and `emitVulkanNodePolicy`. Tuple-keyed `COVERAGE_TUPLE` cells
and the undeclared integer-input / float-weight convolution signature are not done. The Phase 3 deletions
remain. The source does not state the status of the holdable-type declarations or of the admission-equals-build
probes.

## Shared stage geometry (ADR-0162)

**Former status:** Proposed (2026-11-05). Phase 0 and Phase 4 landed in source; phases 1, 2, 3 and 5 are follow-up. Extends ADR-0141, ADR-0161 §4 and ADR-0160.

A `RowDispatch` stage states `rows` and `lanes` once. Turning them into a launch (grid size, block size, and the tile each program starts at) must be one computation, parameterized only by each lane's `ScheduleLimits`. Vulkan and Level Zero already do this through `stageSchedule()`. Triton computed its own tile from a lane-local `kPositionsPerProgram` (1024), which caused the `[1024] vs [3,9]` shape mismatches. NVRTC/PTX launched through the global, non-device-aware `getGridStrideLaunchDims` registry. The decision is one function, `stageGeometry()`, that turns `(rows, lanes, limits, optional template tile)` into a complete program geometry.

### Decision 1: StageGeometry

`StageSchedule.h` gains `struct StageGeometry` and `stageGeometry(rows, lanes, limits, templateTile = {})`. It wraps `stageSchedule()`: each numeric field is copied or derived from its result, and no arithmetic is duplicated. A supplied `templateTile` becomes `presentedShape`; an empty one gives `{blockSize}`. `wholeSpace` is set by the caller, never derived.

**Origin rule.** `origin(groupIndex)` is `groupIndex * presentedElements()`. Inside a grid-stride loop, `groupIndex` is the loop's induction variable (`programId`, `programId + gridX`, ...). Example: 3 tiles with `gridX = 2`. Program 0 walks tiles 0 and 2; program 1 walks tile 1. If both started at `groupIndex` 0, both would recompute tile 0 and tile 2 would never run.

**Why not `KernelStage`.** `StageSchedule.h` must stay dependency-free so that a `KernelTemplates.h` change does not recompile every TU that includes it. `KernelStage` gains `presentedTile` appended after `space`, because six call sites use positional initializers ending at `space`; an earlier field would shift their values.

### Decision 2: lanes declare limits; they never compute geometry

`ScheduleLimits` holds every per-lane physical fact. A lane-chosen geometry value is only a default for one of those fields (Triton's 1024 becomes the `positionsPerProgram` default). Warp and fold-width counts derive from `StageGeometry::preferredFoldWidth`, never from `stage.lanes` inside a lane.

### Phases

- **Phase 0 (landed):** `StageGeometry`, `stageGeometry()`, and `KernelStage::presentedTile`. No caller consumed them at landing.
- **Phase 1 (follow-up):** Vulkan and Level Zero swap their existing reads for the `StageGeometry` fields.
- **Phase 2 (in source):** Triton declares `tritonScheduleLimits()` and reads one `StageGeometry`. A positions stage now counts the positions it launches, not `rows * 1024`. A presented tile of rank greater than 1 is declined by name until Phase 3.
- **Phase 3 (in source, parts open):**
  - *3a:* `ProgramPresentation` (`WHOLE`, `POSITIONS`, `ROW`, `TILE`) and `heldPerPosition()` decide once what a token's declared shape means. `Emitter::apply` is the single choke point.
  - *3b:* `KernelStage::tiledSpace` gives the tile space; `ScheduleLimits::minTileAxis` (Triton: 16) and `stageTileOf` pick power-of-two axes. The Triton tail mask bounds accesses only where the presentation is not WHOLE.
  - *K-tile floor:* `LaneTableTraits::minContractTile` and `minContractTileBytes` (Triton: 32 bytes) stop a small K tile from double-counting products (a K=8 f16 `tt.dot`).
  - *Plain MATMUL (2026-11-22):* `matmulTiledSpace` declares `[batch * M, N]`, or blocked `[batch, M, N]` when a right operand is read per batch.
  - *Accumulators:* a contraction EXPANDs when the lane lists no tuple matching the admitted accumulator. INT8 × INT8 accumulated in INT64 still EXPANDs on Triton.
- **Phase 4 (landed):** NVRTC/PTX `jitExecuteSegment` uses `kernelspec::stageGeometry`, with limits from `jitDeviceProfile`. `DeviceProfile::maxGroupCountX` is now populated from `cudaDeviceProp::maxGridSize[0]`.
- **Phase 5 (follow-up):** delete the `kPositionsPerProgram` local in `beginKernel`; confirm no lane reads `lane.index.getType()` for shape, except per-invocation addressing.

### Tests

Each landed phase must pass `KernelSpecCatalogConsistencyTest` at 0 issues before the next starts. Proving tests: Phase 1 `KernelSpecLaneRowParityTest`; Phase 2 `JitSimtGroupClosureParityTest` and the Triton DSP matrix; Phase 3 `ConvGemmLaneParityTest`; Phase 4 `JitSimtGroupClosureParityTest` with the NVRTC/PTX suites.

**Implementation state:** Phase 0 and Phase 4 landed. Phase 2 and the Phase 3 parts above are in source. Phases 1 and 5 are follow-up. The source records that no build or test was run for this change.

**Open work:** Phases 1 and 5; move CPU MLIR's per-token `numelOf(shape)` decisions and the shared SIMT `simtPositions` `width==1` branch onto `TensorTokenArgs::perPosition`; run the tests above.

**Rejected alternatives:** a `KernelStage` or `(const KernelStage&, ...)` signature for the geometry functions (it would make `StageSchedule.h` depend on `KernelTemplates.h`); inserting `presentedTile` before `space`; patching the `[1024] vs [3,9]` mismatch in `unifyShapes`.

## Composite row programs and derived backward (ADR-0156)

**Former status:** Proposed (2026-11-04). Amends ADR-0141 ("One Meta Emitter") §2 and §3.

Composite `KernelSpec` rows (e.g. `lora_matmul`) are hand-transcribed into every lane (NVRTC, PTX, Triton)
and every delegation backend, because each must match the hand-written native composite bit for bit. Native is the
correctness oracle. A hand `describe*` function is necessary but not sufficient: 47 rows have zero CUDA lanes. The
decision leaves native op bodies under `libnd4j/include/ops/declarable/generic/**` unchanged. It adds an
emitter-path-only `RowGraph`, a graph whose nodes call other `KernelSpec` rows by name in native's own step order.

### Decision 1: RowGraph nodes are row calls, mirroring native's order (ADR-0156 Decision 1)

- A `RowGraph{inputs, outputs, nodes}` lives in `libnd4j/include/graph/kernelspec/RowGraph.h` and `impl/RowGraph.cpp`.
  Each node names a row and binds its args as `ArgBinding`s: `LITERAL`, `PARENT_IARG`/`PARENT_TARG`/`PARENT_BARG`, or `SHAPE`.
- Nodes name the legacy scalar, pairwise, transform and reduce rows that match the NDArray methods native calls.
- Node order is native's step order. Optional nodes are not allowed: the scale multiply always runs, since
  `x * 1.0 == x` exactly in IEEE.
- Rank-polymorphic composites use `SHAPE` bindings. A C++ branch inside a node is never used.
- `KernelSpec` gains `.composite(RowGraph)`. A `describe*` function builds or looks up a `RowGraph` and never pushes
  onto `RowDispatch` staged fields. Each `describe*`/`build*Composition` a graph replaces is net-deleted in the same
  phase.
- Shape inference is host-side and read-only: each row's `DECLARE_SHAPE_FN` sizes intermediates. No node runs.

### Decision 3: derived backward from per-primitive adjoints

- Each primitive has at most one adjoint `RowGraph`, admitted only if its node order bit-matches native's `_bp`;
  otherwise it is written explicitly to mirror that order.
- `reshape`, `permute`, `transpose` and `pad` have no `_bp` op. Their adjoint is the same row called with inverted or
  original-shape args.
- A composite's backward is the reverse composition of its nodes' adjoints. Contributions are summed with pairwise-add
  nodes in forward node order.
- Elementwise primitives keep hand-registered adjoints (`sigmoid_bp`).

### Decision 4: one generic lane materializer

`rowCallSlot` generalizes the matmul and reduce synthetic slots to any row name. `describeRowGraph` turns each node
into a row-call slot and fills the existing `RowDispatch` staged fields. Each node goes through its own row's central
dispatch; the materializer special-cases no row kind. Decline text is per node:
`"<row> node <i> (<node row>): <reason>"`. `MatmulScratchCombine` is retired. `selectProgram` routes composite rows to `describeRowGraph`.

### Staged part IO and node kinds

- A reshaped view of a real input is staged densely into scratch first (`stagedRealInputCopy`); `rebaseStagedGemmPart`
  rejects it otherwise, since it would mis-address the parent operand.
- A part wider than the scratch type is declined, never narrowed.
- Node kinds: `matmul`, `reduce_sum`, the combine rows (`mul_scalar`, `sqrt`, `add`, `multiply`, `divide`) and
  `reshape`. Every other node is a row-call part whose shape comes from its row's native shape function.
- `multi_lora_matmul` is the first non-MATMUL composite. An out-of-range adapter id is selected as the base through a
  validity mask, never computed.
- Open: separating storage casts from value conversion in Triton's store.

### Decision 6: convolution backward gains lanes with no new primitive

Every `conv*_bp` row is `NO_LANE` on CUDA and Vulkan, while `im2col`, `matmul`, `reduce_sum` and `col2im` each have
passing lanes. `conv2d_bp`'s graph mirrors native's order: `im2col`, `matmul` (gradW), `reduce_sum` (gradB), `matmul`
(gradI), `col2im`. `col2im` is a deterministic gather with no atomics. The fused forward path stays selected first.

The fused input-gradient schedule folds per window through `ConvolutionSchedule::segment`. `col2vol` gathers once
per output element in `simdOps::AggregateType<T>`. Before this, `conv3dnew_bp` and `deconv3d` were up to 30550
BFLOAT16 steps from exact. Nine convolution rows match native on the CPU reference lane.

### Phased plan

Each phase net-deletes a replaced function only after its parity test passes against unchanged native.

### Phase P1: infrastructure and `lora_matmul` forward pilot

Adds `RowGraph`, the shape walk and `KernelSpec::composite()`. `lora_matmul`'s six-node graph (base GEMM, down GEMM,
up GEMM, legacy scalar multiply, legacy pairwise add, reshape) replaces `describeLoraMatmul`. Exit: `lora_matmul`
leaves the zero-lane list, and native output is unchanged.

### Phase P2: adjoint table and derived backward (ADR-0156 P2)

Implements the adjoint table, including explicit-mirror graphs for `reshape`, `permute`, `transpose` and `pad`.
Registers the missing `sqrt` row. Derives backward for `lora`, `loha`, `lokr`, `dora` and `matmul_bp_bp`, and ports
the forward graphs of `loha_matmul`, `lokr_matmul` and `dora_matmul`. Recipe structs such as `LoraMatmulRecipe` are
net-deleted. Exit: zero hand backward `describe*` formulas remain for this set.

### Phase P3: convolution

Backward RowGraphs for `conv2d_bp`, `conv1d_bp`, `depthwise_conv2d_bp`, `deconv2d_bp` and `sconv2d_bp`, plus forward
decompositions of `causal_conv1d`, `sconv2d` and `deconv`, covering the 13 CONVOLUTION rows.
`describeConvolutionFamily` is net-deleted.

### Phase P4: delegation as one subgraph per backend

Each delegation backend hands a composite's `RowGraph` to its own graph or primitive machinery as one subgraph, never
as per-node calls. Progress: the LoRA family (10 ops) uses a shared `buildRowGraphComposition` on the eager-dispatch
path, not yet the per-backend subgraph translation.

### Phase P5: attention and LSTM with the `LOOP` node (ADR-0156 P5)

Attention's softmax over heads and LSTM's time recurrence need bounded iteration. `LOOP` runs a `RowGraph` a bounded
number of times with carried values, and is the only new node kind after P1. It covers the remaining attention, FUSED_LLM
and LSTM rows. `LOOP` needs its own DSP capture and replay design first.

**Implementation state:** Partially implemented. The LoRA-family eager delegation path (P4) is done (2026-11-08 note). The source does not state P1, P2, P3 or P5 status.

**Open work:** per-backend subgraph translation (P4); the `LOOP` node and its DSP capture and replay (P5); the
storage-cast split in Triton's store; `matmul_bp_bp` keeps its hand builder for this pass.

**Rejected alternatives:**
- Inlining composite row calls into the DSP plan before segmentation: plan surgery on DSP lifecycle code. An optional node or C++ branch for the `scaling == 1.0` fast path: the always-run multiply is bit-identical.
- Per-node calls for vendor delegation: each backend takes one subgraph.

### Rows compose whole rows (ADR-0156 Decision 1)

`RowGraph` nodes call whole `KernelSpec` rows, each lowered through the `TensorOp` tokens
(`KernelTemplates.h:207-230`) inside its own emitter lane. The two layers must not be conflated.
`MatmulScratchCombine` is retired as GEMM composites port onto `RowGraph`, since a combine becomes an
ordinary `add` or `multiply` row node.

### Call-built graphs (ADR-0156 Decision 1)

A row declares one graph per branch of its native op (`composite`, then `compositeAlternatives`). Some ops branch on
more arguments than a list can enumerate: `lstmLayer_bp` reads five integer arguments, eight flags and up to seven
floating ones. Such a row states one builder instead. `buildLstmLayerBpGraph` (RowGraph.cpp) states the graph of one
call from that call's own arguments (`LstmLayerBpConfig`, read as native reads them).

- The row still declares graphs: the builder's output over a few sample calls (`lstmLayerBpSample`), so the census,
  the row-parity sweep and the catalog checks have cells to run. Each declared graph's extent admits only its own
  sample's arguments.
- `callBuiltRowGraph(row, call)` (RowGraph.h) builds the graph of any other call the first time dispatch sees its
  arguments, and keeps one graph per distinct argument set for the process. `selectCompositeGraph` and
  `selectedRowGraphFor` try it after the declared graphs.
- A call native refuses is declined with native's own reason; no graph is built for it.

A node of such a graph names the same rows native calls, including the legacy activation rows
(`scalar/RELU`, `transform_strict/SigmoidDerivative`, `lrelu`, ...). The composite envelope bounds a node whose row
it has no closed-form rule for by that row's own body: `EnvelopeRule::BODY` runs the precision walk
(`precisionWalk`, ReferenceLaneHarness.cpp) of the node's MAP program with each operand read within its radius and
the lane's declared vendor share at each transcendental leaf. A native value outside the walk's bound rejects the
node; it is never widened to fit.

### Matmul-family backward forms (ADR-0156 P2)

The P1/P2 rows are the `*_bp` forms of LoRA, LoHa, LoKr and DoRA (`lora_matmul_bp`, `loha_matmul_bp`,
`lokr_matmul_bp`, `dora_matmul_bp`). The P1 op set is `matmul_bp`, `xw_plus_b_bp`, `lora_matmul`,
`loha_matmul`, `lokr_matmul`, `matmul_bp_bp`, `matmul` and `batched_gemm`. `lokr_matmul`,
`lokr_matmul_bp` and `matmul` are checked by signature only.

### Norm, RoPE, attention and convolution rows (ADR-0156 P5)

P5 covers `describeNorm` (batchnorm and lrn only), `describeRope` (`*_bp` and fused rows only) and
`describeAttentionFamily`. Convolution rows are P3. Other row families are out of scope and keep the
per-row contract model of ADR-0141.

**Implementation state:** Appendix A records inspection depth per function only. The source does not
state an implementation status for these rows.

**Open work:** No generic `MAP`/`ExprOp` derivative rule table exists in `graph/kernelspec`. The only
derivative-shaped code is two hard-coded `cumprod_bp` graphs (`ScanStageHooks.h:347-358`). The `MAP`
adjoint rule of Decision 3 is new work.

## Dense linear algebra rows are central carried programs (ADR-0187)

**Former status:** Accepted. Extends ADR-0141, ADR-0156 and ADR-0159 section 3p; applies ADR-0184
decision 3 (a row composes primitives; a vendor solver appears only as an op-list entry).

`lu`, `cholesky`, `qr`, `solve`, `matrix_determinant` and `log_matrix_determinant` were LINEAR_SOLVE rows
that named a LINALG op and had no program, so every lowering lane declined them and native ran. They
become central carried programs in `LinalgTemplates.h`. `matrix_inverse` and `svd` keep the LINALG kind
without a program.

### 1. One carried family, one program per matrix

Each program runs once per matrix over the leading dimensions and speaks only the `CarriedRegion`
vocabulary (`index`, `add`, `mul`, `load`, `store`, `constant`, `apply(ExprGraph)`, `loop`, `scratchLoad`,
`scratchStore`, `indexOfValue`). `LinalgGraphs` holds 26 `ExprGraph`s, every node `noContraction`;
`admitFamilyStage` checks each graph against the lane's table. A numeric change to native arithmetic
changes these graphs in the same commit.

### 2. D3, D4 and D5

- D3: loops use the ADR-0156 LOOP token. Trip counts depend only on (m, n, k). Value-dependent behaviour
  (an unusable pivot, a non-positive radicand) is a 0/1 flag consumed by the next `ExprGraph`.
- D4: a store at a computed index uses `scratchStore` and `scratchLoad` over `LaneComputedScratch`, plus
  `CarriedRegion::indexOfValue`, which NARROWs to INT64 and calls `LaneIndexBridge::index`. Row numbers
  are exact below 2^24 (FLOAT32) and 2^53 (DOUBLE); `linalgReason` declines larger orders. D4 is not an
  `ExprOp` or `TensorOp` token.
- D5: a data-dependent trip count bounded by native's cap. None of the six rows needs it.

### 3. Native arithmetic each program reproduces

Native rounds after every operation in `T` (HALF and BFLOAT16 widen to FLOAT32 and round back), and
builds use `-ffp-contract=off`.

- `lu` (`lup.cpp` `luNN_`): the pivot is the lowest-index row with the strictly largest `abs`; NaN is never
  chosen; with no candidate there is no swap and no elimination for that column.
- `solve` (`solve.cpp`): `A` is transposed first when `adjoint`; substitutions accumulate in `AggregateType<T>`.
- `matrix_determinant`: a pivot gates on `pivotValue > DataTypeUtils::min<T>()`; the product is negated
  for an odd swap count.
- `log_matrix_determinant`: the sum of `log(abs(u_kk))` in `AggregateType<T>`; an exact-zero pivot gives `-infinity`.
- `cholesky` (`lup.cpp` `cholesky_`): reads the lower triangle only and requires `radicand > 0`. On failure
  the lower triangle is NaN and the strict upper triangle is zero (`linalgFillNotPositiveDefinite`).
- `qr` (`qr.cpp` `qrSingle`): modified Gram-Schmidt in `T`; `norm < T(1e-10)` makes Q column j and R row j zero.

### 4. Admission

- `ProgramPrimitives.cpp` declares LINALG on the POSITION presentation with `LANE_INDEX_BRIDGE` required.
  The WHOLE presentation is undeclared, so whole-tensor lanes decline.
- Region-carrying streamed lanes (CPU-MLIR, Triton, NVRTC, PTX, SPIR-V, reference streamed) emit from the
  program; the registry's live `COVERAGE` verdict is the authority. On CUDA, native is vendor-ordered, so
  those cells use a per-(engine, dtype) bound and stay UNVERIFIED until it is measured. They are never
  reported green on bit-equality.
- MLX and StableHLO/TPU decline, and native supplies. Hexagon stays unverified because it has no
  persistent-scratch ABI yet. oneDNN Graph, OpenVINO, ARM Compute and NNAPI have no op-list entry; native
  supplies by rule (ADR-0184 decision 1).

### 5. matrix_inverse and svd

- `matrix_inverse` multiplies through `MmulHelper::mmul`, which calls linked BLAS for FLOAT32 and DOUBLE.
  No central contraction order states that association, so no bit-exact program exists.
- `svd` has data-dependent secular-equation root search and deflation. It needs D5 plus programs for the
  sweep, rotation and sort.

**Implementation state:** Six rows are emitted on every streamed lane. `libnd4j/KERNELSPEC_ROW_FACTS.cpu.txt`
is generated; its LINALG lines stay stale until the generator runs after a native rebuild. The D4 probe
(`KernelPrimitiveTransientLaneProbeTest`) needs a native build to register.

**Open work:** MLX and StableHLO need a tensorized carried-region provider. `HasInputWrite` does not supply
it. Hexagon needs a persistent-scratch check. The RowGraph `LOOP` node is still open, so the outer loops are
unrolled per pivot ordinal and LINALG stays one of ADR-0184 decision 3's stage-hook exceptions.

**Rejected alternatives:** delegation-only rows (lanes decline, and vendor results cannot be compared bit for
bit); a new data-dependent LOOP kind for these rows (trip counts are fixed by shape); a central GEMM contract
for `matrix_inverse` (its association differs from BLAS, giving last-bit differences).

## DenseRecurrenceContract for GEMM-based recurrent cells (ADR-0148)

**Former status:** Partially implemented. Extends the `RecurrentScanContract` and emitter-DSL architecture of ADR-0137 and ADR-0139; does not modify either.

`gru`, `lstmLayer` and `sru` need a per-step GEMM against a recurrent weight, with gate math and a state carry. `RecurrentScanContract` has no GEMM and would silently drop that term. Decision: one `DenseRecurrenceContract` (`libnd4j/include/graph/kernelspec/DenseRecurrenceContract.h`, `impl/DenseRecurrenceContract.cpp`) describes all three ops. Lanes must admit, lower or decline cleanly; a silent native fallback is not allowed.

### Contract shape (ADR-0148 Decision 1)

- GEMM pieces are `MatmulProgram` values from `matmulGemmProgram(1.0, 0.0, accType)`: `inputProjection`, `recurrentProjection`, and `candidateRecurrentProjection` (`gru` with `linearBeforeReset == false` only). The contract never hand-writes a GEMM. The consuming lane adds bias.
- Gate, cell, state, output and output-combine math is `ExprGraph`-driven.
- `kDenseRecurrenceMaxDim = 64` (`DenseRecurrenceContract.h:76`) is the per-lane unrolling bound.

### Lane admission (Decision 2)

| Lane | `lstmLayer` | `gru` | `sru` |
|---|---|---|---|
| Triton (DSP) | uncapped if `retLastC && retFullSeq`, else bounded | uncapped | bounded |
| Vulkan (DSP) | bounded | declined | declined |
| NVRTC, PTX | declined | declined | declined |
| CPU-MLIR | Triton's split | uncapped | declined (see note) |
| oneDNN (CPU) | `cellClip == 0` only | historical defaults only | no consumer |

Native admits all three. Note: Decision 2's text says CPU-MLIR admits `SRU`; the table and Decision 8 say it declines. The source does not resolve this.

### Uncapped runtime loop (Decision 4)

MLIR `scf::ForOp` `iter_args` are a fixed SSA tuple, so per-hidden-unit state unrolls to O(H) IR (O(H^2) for GEMMs). That is the cap.

- `denseRecurrenceUncappedLiftable(contract)` is the single eligibility predicate. It is used by both `isTritonMappable` overloads, the pre-lowering re-check, and `emitDenseRecurrenceTemplate<Lane>`. Admission must equal build (ADR-0141).
- Eligible rows above the cap take a runtime `scf.for` path (`kDenseRecurrenceOverCap`) with O(1) IR.
- `gru` is always eligible: it reads `h_{t-1}` from `hSeqOut[t-1]`. With `linearBeforeReset == false`, `rAtDyn` recomputes `r_k` on demand, raising that gate from O(H) to O(H*(H+I)).
- `lstmLayer` is eligible only with `retLastC && retFullSeq`. It rolls `c_{t-1}` in `cLast`, which is safe because the cell update is element-wise in `h`. Rolling `hLast` the same way is a correctness bug; it is copied from `hSeqOut[seqLen-1]` after the loop.
- Ineligible rows decline at admission with a specific reason.

### Triton and CPU-MLIR lowering (Decisions 5, 6)

- `lowerTritonDenseRecurrence` (`TritonDenseRecurrenceProgram.h`) covers all kinds through `emitDenseRecurrenceTemplate<TritonScalarLane>`. `CpuDenseRecurrenceProgram.cpp` uses `emitDenseRecurrenceTemplate<CpuScalarLane>` for every kind, with no decline.
- `gru` with `linearBeforeReset == false` is two-pass per step: pass 1 resolves every `r`/`u`; pass 2 computes the candidate, because native's `(r*hI)·Whc` contracts over all `r_k`.
- A new `.cpp` under `include/graph/` needs a CMake reconfigure, since `MainBuildFlow.cmake` globs without `CONFIGURE_DEPENDS`.

### Clip and open declines (Decision 11)

`gru` `clip` (`T_ARG(0)`) is wired through `gruGateActivationGraph`, not declined. Still declined: `dataFormat`, `BIDIR_*` direction modes, `hasSeqLen`, `peephole`, and the `sru` dropout mask.

### Per-step GEMM (ADR-0148 Decision 3)

Each lane runs the per-step GEMM as a scalar multiply-accumulate loop, not through `MatmulContract` tiled-dot. All embedded programs are alpha=1, beta=0 today. `denseRecurrenceActivation` binds the same equations as the native functors (Decision 12); `eluEquation` and `expm1Equation` carry the HALF 65504 cap in every lane.

**Implementation state:** The contract and Decisions 1, 11 and 12 are implemented. Lane coverage follows the Decision 2 table. `ContractScratchRequest` is declared and populated (`LSTM_LAYER=2`, `GRU=1`, `SRU=1` slots), but no lane reads it.

**Open work:**
1. Lift the cap for `lstmLayer` with `retFullSeq` only: needs plan-owned scratch for `c` or an ADR-0146 scratch extension.
2. Route the per-step GEMM through tiled-dot or a hoisted plan-owned GEMM.
3. Vulkan `GRU` (admission, rank-2 `Wh`, wider flags, `GRU` branch); Vulkan `SRU` waits on item 4.
4. `sru` on other lanes: per-lane dispatch or a `MatmulContract` to `RecurrentScanContract` composition. The source does not say whether the compiler can express it.
5. NVRTC and PTX coverage; no lane reads `ContractScratchRequest` yet.
6. `BIDIR_*` modes and `T2NS`: no parity test, and they change weight shapes.

**Rejected alternatives:**
- `RecurrentScanContract` for these ops: drops the recurrent-weight term.
- Rolling `hLast` in place: a correctness bug.
- A third `*ScratchBytes` field: replaced by `ContractScratchRequest`.

### Runtime-loop schedule above the unroll budget (ADR-0148 Decision 3d)

Cited by tests, not defined under this label in the ADR text. Reconstructed on 2026-12-11 from
`DenseRecurrenceLstmLayerLaneParityTest` and `GruOneDnnLayerParityTest`. Every DENSE_RECURRENCE kind is
unconditionally eligible for the runtime `scf::ForOp` path in `TritonDenseRecurrenceProgram.cpp`;
`kernelspec::denseRecurrenceUncappedLiftable` no longer requires `retLastC` or `retFullSequence`. The
runtime loop carries h and c in its own scratch ring. The choice between the unrolled and the
runtime-loop schedule is a budget on total unrolled scalar multiply-accumulate terms per step
(`kDenseRecurrenceMaxUnrolledTermsPerStep` == 4096, `DenseRecurrenceContract.h`), not a flat hidden-size
cap. These tests describe a later state than item 1 of the open-work list above.

*Backend-specific parts of this former ADR are in ADR 0175 (NVRTC and PTX), ADR 0110 (Vulkan), ADR 0159 (delegation backends).*

## IEEE remainder and cyclic bit rotation in the KernelSpec DSL (ADR-0143)

**Former status:** Accepted (2026-10-20).

The eleven lanes of the KernelSpec domain-specific language (DSL) map, compose, supply or reject each
`ExprOp`. `ExprLaneTable::legality()` makes a rejected, composed or supplied op illegal wherever it is
reached. The DSL lacked an IEEE `remainder` distinct from `ExprOp::FMOD` and any cyclic rotation, so
`cyclic_shift_bits` and `cyclic_rshift_bits` had no row. The decision adds `ExprOp::REMAINDER`,
`ExprOp::ROTL` and `ExprOp::ROTR`.

### `ExprOp::REMAINDER` (ADR-0143 decision)

- FLOAT meaning is IEEE-754 `remainder` (ties-to-even). INTEGRAL meaning is DIV-based and also
  ties-to-even, as `p_remainder` is.
- A first integral draft used `2|r| >= |y|` (ties away from zero); it disagreed with native on
  even-quotient ties and was replaced.
- MLX must not map it to `mx::remainder` (modulo semantics). MLX composes it from `kexprFmod`.
- CPU-MLIR, NVRTC, PTX and Triton map it to libm. Vulkan composes it, inheriting the tracked inexact
  FMOD gap (unverified). OpenVINO, oneDNN Graph, ACL and NNAPI supply it. StableHLO (TPU) rejects it,
  as `stablehlo.remainder` is not provably bit-exact.
- New rows: `scalar/Remainder`, `pairwise/FMod`, `pairwise/Remainder`.

### `ExprOp::ROTL` / `ExprOp::ROTR` (ADR-0143 decision)

- Bit-exact against `sdRotateBits<T>`. Integral-only, composed from `SHL`, `SHR`, `BIT_AND`, `BIT_OR`,
  `BIT_NOT`. Rows: `cyclic_shift_bits` (ROTL) and `cyclic_rshift_bits` (ROTR).
- oneDNN Graph, ACL and NNAPI must supply them, because a lane that supplies `BIT_AND`, `SHL` or `SHR`
  makes them illegal inside a composition. StableHLO (TPU) rejects them.

**Implementation state:** Implemented in `KernelExprMath.cpp` and `KernelSpecOpTable.cpp`; Vulkan paths
not built or run.
**Open work:** The StableHLO rejection awaits integral compute in that lane.
**Rejected alternatives:** Ties-away-from-zero integral remainder; `mx::remainder` for MLX.

## Parallel multi-program GRID reduction in the KernelSpec DSL (ADR-0146)

**Former status:** Partially implemented (2026-10-20). Syntax checks are not execution evidence.

The old `gridPass` ran up to 512 GRID blocks as rounds of one loop in one program, losing
cross-workgroup parallelism. The decision keeps one arithmetic program; each lane owns dispatch and scratch.

### One arithmetic program (ADR-0146 decision)

- `KernelTemplates.h` owns `streamedFold`, `foldTrees`, state merges and finalization. A GPU lane must
  not create a second reduction algorithm.
- The optional hook `gridPrograms(...)` and `gridProgramsAvailable()` (detected by `LaneHasGridPrograms`)
  is used only when available for the admitted invocation. Backends must not switch after admission.
- `b` is an index coordinate, not an AccT value. Never add `NDArray::offset()` a second time.
- Only the output-owning program's result is meaningful. The lane suppresses other real-output stores.

### Dispatch protocols (ADR-0146 decision)

- Triton: one pass uses a GPU-scope arrival ticket; the last arrival reads scratch, writes the output and resets the ticket. Dependent passes
  use ordered launches. Vulkan uses ordered dispatch with storage-buffer barriers, not a spinning barrier.

### SIMT values are not implicitly uniform (ADR-0146 decision)

Single-instruction multiple-thread (SIMT) leaders alone hold canonical results after a halving tree.
BROADCAST publishes invocation 0's register through shared memory (`simtBroadcast` /
`broadcastFolded`). Treating it as RESHAPE corrupts dependent passes such as shifted LOGSUMEXP.

**Implementation state:** Shared DSL and Triton standalone single-output REDUCTION GRID implemented.
Vulkan REDUCE buffers implemented; affine normalization and scalar BROADCAST hookup pending. NVRTC and
PTX are MAP-only for reductions.
**Open work:** NVRTC and PTX streamed REDUCE consumers; the Vulkan patch; compile-time, PTX-size and
250-token throughput measurements. No all-lanes or native-bit parity claim until NVRTC and PTX exist.
**Rejected alternatives:** A second reduction algorithm in a GPU lane; weakening strict emitted-lane
assertions.
