# ADR 0184: KernelSpec scope: delegation is an op list, rows compose primitives

## Status

**Amended (2026-11-25, user ruling): no vendor-exact domains.** The pre-call per-element domain scans
(`vendordomain::*Rejection` uses in oneDNN eager, ACL, Accelerate; `delegationDomainRejection` for softmax) are removed.
Delegation is the vendor's op list: a listed op runs on every call, and its distance from native is the vendor's accuracy,
held to a declared parity bound (NumericsPermission.h, TranscendentalUlpBounds.h), never a decline. Decision 5's
bit-exact-or-decline reading is withdrawn; the vendor min/max pick contracts are still open with the user.

Accepted (2026-11-18; owner b10b). It records a user ruling of 2026-11-18 on the four KernelSpec design questions
(delegation lane content, what a row is, parity, building-block order). The user stated the design was never meant to
be more than what is written here.

It amends:
- ADR-0141 §4: the "Lane kind" amendment, the member-by-member admission of delegation ranges at `:5895-5902`, and
  native regions inside delegation segments at `:5870-5877` and `:6028-6033`;
- ADR-0150 (`:23`: "map, compose, supply, or reject" now applies to lowering lanes only);
- ADR-0155 (`:315`: a declined graph slot inside a delegation range);
- ADR-0159 §3v (region mappings that compose several vendor ops);
- the in-code contract at `graph/kernelspec/LaneKind.h:25-54`;
- ADR-0160's FP64 entry (the `FP64_WIDEST_FLOAT` narrowing of DOUBLE on a tier without FP64): superseded by the exact
  `FP64_SOFT_EXACT` legalization, see "Device types are legalized exactly, never narrowed" below.

It agrees with ADR-0168 `:485-494`: a vendor covers a row only if a mapping translates it, otherwise native runs it.
It also agrees with ADR-0151 `:190-192`: SUPPLIED does not count as implemented.

## Context

The KernelSpec layer grew past its purpose:

- Delegation lanes (oneDNN Graph, OpenVINO, ACL, NNAPI) were allowed to admit a range member by member, run native
  regions inside their segments, compose several vendor ops behind one region mapping, and map element-wise
  ExprGraphs onto vendor primitives. Both seals (`KernelLaneTables.h` `TensorLaneTable::seal`, `KernelExprEmitter.h`
  `ExprLaneTable` seal) hold every lane, delegation included, to the "every lane assigns every primitive" rule.
- The census counts native SUPPLY as `admitted` (`KernelLaneCoverage.cpp:3014-3017`), so delegation coverage
  numbers include ops the vendor never runs.
- Rows are dispatched through 47 op-shaped `RowProgramKind` describers (`RowDispatch.h:304-353`, "one enumerator per
  describer") and 18 op-shaped `NormRegionKind` values. Several kinds are delegation-only (LINALG, CTC,
  SPATIAL_TRANSFORM) or run stage hooks instead of a lane program. That is an op-identity taxonomy, which ADR-0150
  already rejected.
- Parity text was split between "bit-exact" (NumericsPermission.h, ADR-0155 `:321`, ADR-0159 B9, ADR-0179) and
  proposals for per-row tolerance classes.

## Decision

1. **Delegation is an op list.** A delegation backend (oneDNN, oneDNN Graph, cuDNN, MIOpen, OpenVINO, ACL, NNAPI,
   Accelerate, ...) is the list of ops the vendor implements. Op calls are translated automatically (operands,
   attributes, layouts, dtypes) and the vendor is called.
   - A delegation lane never composes, supplies native regions, carries native callbacks or expands primitives.
   - An op the vendor does not implement is not on its list. The central dispatcher runs it on another lane or as
     the native op, outside the delegation lane.
   - Delegation lanes are not sealed against the primitive vocabulary.
2. **Lowering owns backend detail.** Per-backend lowering handles:
   - vendor fusion (a oneDNN post-op chain, a cuDNN fused graph) and vendor dispatch variants;
   - devices and placement (Vulkan devices, CUDA devices);
   - streams and other target concepts.
   Lowering adds no op semantics.
3. **A row is a composition over primitives.** A KernelSpec row expresses an op as a composition of the primitive
   vocabulary (`TensorOp`, `ExprOp`, RowGraph nodes). That vocabulary is the common language every IR implements.
   - A row carries no op identity that a lane can branch on.
   - A missing capability is filled by adding a primitive that every lowering lane implements, never by an
     op-shaped describer, stage hook or delegation-only kind.
   - Existing op-shaped `RowProgramKind` and `NormRegionKind` values are migrated onto primitives.
   - **Named exceptions (interim, each removable).** Four carried-region kinds are still carried by stage hooks, which
     this decision forbids: `RECURRENT_SCAN`, `DENSE_RECURRENCE`, `LINALG` and `CTC`. They are the only exceptions, and
     each is removed (its hooks deleted and its rows restated as RowGraph programs) when the building blocks it waits on
     land: a RowGraph `LOOP` node, a store at a computed index, a keyed fold, and a data-dependent trip count (see "Missing
     building blocks" below; `ctc_loss` is then `LOOP_t(LOOP_s(step graphs))`). No other kind may be added to this
     list; a new op that needs one of these blocks waits for it.
   - **The RowGraph `LOOP` node lowers as a repeated stage range (amended 2026-11-22, U7 rowgraph-loop).** A `LOOP`
     node with a plan-time trip count (LITERAL, SHAPE or PARENT_IARG) materializes its body once, as ordinary staged
     parts (`RowDispatchSelect.cpp`'s `RowGraphMaterializer`). `RowDispatch::matmulLoops` names the step range and the
     trip count, and `dispatchStages` states it as `KernelStages::loops`. Every stage is built once; the lane repeats
     the range (`stageLaunchOrder`), so module size does not depend on the trip count. Every round binds the same
     arguments:
     - the carried state lives in its own scratch and the body's last steps copy the next state back (`identity` row
       calls, exact at every storage type);
     - the INT64 round ordinal is seeded by `zeros_as`, advanced by `add` and carried the same way.
     No round writes from the host, so a captured graph replays every round unchanged. A lane runs loops only when its
     traits declare `LaneTableTraits::stageLoops`; `dispatchStages` declines the program on every other lane, so no
     lane runs a body once. A loop program never chains with other range members and carries no runtime state.
     `ctc_loss` (`kCtcLossGraph`) lowers this way and no longer routes to the CTC carried program.
     - Until 2026-11-25 every lane declined it: node 4 of `ctcForwardLossLoopBody` (`RowGraph.cpp`) bound three
       inputs to the binary `add` (the probability index is now two binary `add`s). Evidence, proc-011 on
       nd4j-cuda-12.9, Triton/NVRTC/PTX × FLOAT/HALF/BFLOAT16/DOUBLE: every `ctc_loss` cell was
       `CENTRAL_NO_PROGRAM ... add takes 2 inputs, the invocation binds 3`; `ctc_loss_grad`, still on the CTC carried
       program, was admitted on all three lanes and matched native bit-for-bit (12/12).
     - `KernelSpecLaneRowParityTest#ctcLossStageLoopAdmitsAndMatchesNative*` pins admission and raw-bit parity per
       stage-loop lane.
     Executors that run stage loops (amended 2026-11-26, ADR-0194 ORDER phase 1; text from 90a44ca3):
     - the two reference lanes and Triton (GPU and CPU executors), Triton being the reference launch-list form;
     - CPU_MLIR and Hexagon: a lane declaring `LaneStageLoopRegion` (`RowDispatch.h`) emits each loop once as an
       `scf.for` around its stage kernels in one module (`CpuExprLane::beginStageLoop`); Hexagon builds that same
       module with inline row loops (`HexagonIRBuilder`);
     - NVRTC and PTX: emission brackets (`JitSimtLane::beginStageLoop`) record each loop over the module's kernels,
       each stage kernel is built once and the compiled launch list (`jitStageLaunchList`) launches a loop's kernels
       once per round, so a capture records every round. The probe and the compile path reject the same open or
       mis-nested loops and a module holding other than one kernel per declared stage;
     - Vulkan and Level Zero: one dispatch or command per `stageLaunchOrder` entry against one compiled module per
       stage, each entry ordered behind the previous one (Vulkan's hazard barrier, checked; Level Zero's explicit
       barrier).
     Launch-list expansion still happens at compile time; cache identity follows ADR-0194 section 6a: a loop's trips
     are a plan value of the text the artifact identity covers, until ORDER's ADR-0194 migration moves n/P/T onto the
     runtime shape table.
     ORDER is the second loop producer (amended 2026-11-26, ORDER phase 2, `OrderTemplates.h`). SEED writes each
     line's identity permutation padded to P = nextPow2(n) with indices >= n. One loop runs {STEP, COPY} for the
     T = L(L+1)/2 compare-exchange rounds of a bitonic network (P = 2^L): STEP compares the keys TAKEn at the two
     INT64 indices with the composite (key, original index) comparator and keeps one, COPY moves the indices back and
     advances the round words. GATHER then reads each output's ordered index in O(1). An unsorted `top_k` runs a
     second, index-only network over its k selected indices. The program replaces the O(n^2) per-position rank
     stage. Still open: a
     store at a computed index and a keyed fold (`ctc_loss_grad`), a data-dependent trip count, and then the deletion
     of `RowProgramKind::CTC`.
4. **Every lowering lane implements every primitive.** The seal applies to lowering lanes only. A lowering lane that
   rejects or supplies a primitive is an open gap to implement, not a steady state.
5. **Parity is bit-exact.**
   - Each lane matches native bit-for-bit, including fold order (ADR-0141 `:8160-8171` for attention and
     ADR-0180's native order).
   - A minor ULP tolerance is allowed only for named special cases, each declared centrally with its bound:
     - a transcendental leaf whose target has no correctly rounded implementation (ADR-0179);
     - a contraction the target cannot keep unfused;
     - a vendor contraction (MLX/StableHLO `dot_general`, oneDNN, cuBLAS/cuBLASLt, OpenVINO, ACL, NNAPI, MIOpen,
       MPS, Accelerate) whose summation order the vendor API does not expose (user ruling 2026-11-19: "small ULP
       is fine but within reason").
   - The translation configures op-specific numerics. Summation order and the knobs around it are op
     configuration, so the lane's translation (delegation) or lowering sets them from the row's contract
     (`TensorTokenArgs::contractLanes`, the accumulator type), using whatever the vendor exposes:
     - an accumulator at least as wide as native's (`preferred_element_type`, a compute type; never narrower);
     - strict or pedantic accumulation (oneDNN `accumulation_mode::strict` and `fpmath_mode::strict`,
       `CUBLAS_COMPUTE_32F_PEDANTIC`, ACL `fast_math=false`, OpenVINO `ACCURACY` with f32 inference precision,
       NNAPI without fp16 relaxation, StableHLO `HIGHEST` precision);
     - no TF32 (unless the user opts in explicitly: `ND4J_CUBLAS_TF32` for cuBLAS, `ND4J_MLX_TF32` for MLX, whose
       `MLX_ENABLE_TF32` defaults to ON and is set from that option before MLX's first evaluation, ADR-0185
       decision 7); no atomic or otherwise non-deterministic
       reduction (`cublasSetAtomicsMode(..., CUBLAS_ATOMICS_NOT_ALLOWED)`, cuBLASLt deterministic algorithm
       selection, oneDNN `set_deterministic(true)`). Tensor-core products with an FP32 (or wider) accumulator, and a
       split-K whose partials are reduced in a fixed order, are allowed: they change only the association and stay
       within the declared bound. A pedantic compute type is used where a narrower intermediate would otherwise be
       allowed;
      - native's lane association (`contractLanes`) where the IR can express it.
      The ULP left after that configuration is measured per (lane, dtype) and declared centrally, as
      `TranscendentalUlp` does for transcendentals. `MatmulContractionBound`'s worst-case `2 gamma_K` envelope is a
      correctness ceiling only. It is not an acceptable steady-state tolerance for a lane whose translation leaves an
      exposed knob unset.
      - The association is the artifact's (user ruling 2026-11-22: device-specific details happen in the lowering,
        never at describe time). Where native's own kernel folds a contraction through a warp or block reduction
        tree -- an association `contractLanes` alone cannot state -- the row states the tree declaratively
        (`KernelSpecBuilder::contractAssociation` → `MatmulProgram`/`TensorTokenArgs::AssociationTree`:
        `WARP_BUTTERFLY`, the one-warp descending-offset butterfly; `BLOCK_TREE`, blockReduceSum's two-level tree
        with the chain mapping blocked-mod per element block), and the LOWERING resolves the artifact's own
        geometry at emission -- the reference lane reads the same LaunchDims key the native kernel itself reads
        (`ReferenceKernelLane.cpp`'s `tokenContractWhole`, `#ifdef SD_CUDA`), and a CPU artifact folds the plain
        serial chain native's CPU helper keeps. The lane that states the tree is held BIT-EXACT on the artifact
        whose kernel folds it -- no bound, no envelope. A lane that cannot realize the stated tree implements it
        (decision 4's open gap) or declines naming the tree; it never substitutes another association, and a stated
        tree is never enveloped away. The ggml_qmatmul family is the first user (Q8_0: one warp's butterfly over
        32 chains, a format property; Q4_K/Q6_K: the blockDim chains of each 256-element block).
     - The contraction order of each result is read off its registration, not off a per-engine table. A lane's order is
       its own tensor table's CONTRACT token (`ENGINE_CONTRACTION_ORDER`): `FRAMEWORK` if the central template expands it,
       `TARGET` if the lane emits it, `VENDOR` if a vendor primitive supplies it. An eager vendor helper, delegated or
       hand-written, is `VENDOR`. Native's own GEMM (`NATIVE_CONTRACTION_ORDER`, per dtype, read live) is `VENDOR` on CUDA
       (cuBLAS, ZLUDA's rocBLAS included), the descriptor lane's order on Vulkan and TPU, and on a host build `VENDOR` for
       FLOAT32 and DOUBLE while the linked BLAS is enabled, else `FRAMEWORK`.
     - Two results owe each other their bits only when both orders are `FRAMEWORK`. Every other pair owes the residual
       declared for its registrant (amended 2026-11-28, restoring the 2026-11-19 ruling above; the 2026-11-21 text
       had dropped the declaration instead of re-keying it): `ContractionUlpBounds.h` `ContractionResidualUlp`,
       keyed by (artifact, registrant, dtype). The registrant is a lane's registered engine or an eager vendor's
       `DeviceProfile::engine`, never a `samediff::Engine`, which can stand for several vendors (user, 2026-11-21).
       The artifact is part of the key because the association is the artifact's (user ruling 2026-11-22). The figure
       is in units of `u` times `M = |alpha| sum |x_k y_k| + sum |addend|` per output element. It is measured by
       `ContractionUlpMeasurementTest` against native's `FRAMEWORK` fold (BLAS delegation off; `-Dsd.blas.fallback=1`
       on CUDA) and copied from its `CONTRACTION_ULP_MEASURED_REGISTRANT` line (a measured key still declared
       `UNMEASURED` prints `CONTRACTION_ULP_UNDECLARED`), never written by hand. Every registrant of every artifact (each
       registered lane, each eager vendor alias) declares every contraction dtype: `MEASURED` with its figure, or
       `UNMEASURED` with the reason (an artifact not yet measured, a runtime the measuring host cannot run, a dtype the
       registrant does not compute). A registrant with no row fails catalog registration
       (`CONTRACTION_RESIDUAL_UNREGISTERED`). A comparison is held to `min(declared, contractionCeilingUlp(dtype, K))` at
       the call's own K, and to the ceiling alone where `UNMEASURED`; the worst-case envelope
       `contractionCeilingUlp(dtype, K) = (2 gamma_K + 4u) M` bounds every declaration and is never a steady-state
       tolerance. The first figures (2026-11-28) are the host artifact's: triton and cpu_mlir 0 (framework-ordered),
       mlx, onednn_graph, openvino and the oneDNN helper at most 2.95 u M at FLOAT32. The measurement test fails when a
       registrant's measured figure exceeds its declaration. The catalog inventory prints `CONTRACTION_ULP_CEILING`,
       `CONTRACTION_HELPER_ENGINE`, `CONTRACTION_ULP_ARTIFACT` and one `CONTRACTION_ULP_RESIDUAL <registrant> <dtype>
       <figure|UNMEASURED> <source>` line per (registrant, dtype) of the artifact.
     - The native eager-helper sweep (`ReferenceLaneHarness.cpp`, `contractionVerdict`) holds each helper contraction, always
       `VENDOR`, to the envelope at the call's own K over the call's own magnitude `M` (native's op run in DOUBLE over the
       operands' absolute values) and to nothing wider.
     - Amended 2026-11-21: the per-engine contraction table was replaced by registration-derived contraction orders; see above.
     - Folds follow the same rule (amended 2026-11-22, U49: the per-engine fold table `foldUlpTable` was removed).
       `FoldUlpBounds.h` `FoldOrder` is read off each registration: a lane is `VENDOR` exactly when its tensor table
       TRANSLATES REDUCE with a library fold that is not native's order (`LibrarySemantics` with `nativeFoldOrder`
       false: oneDNN Graph, ACL, NNAPI), else `FRAMEWORK` (every lowering lane, OpenVINO's CumSum in native's
       association, Hexagon); an eager vendor helper is `VENDOR` and a lane-backed helper engine takes its lane's
       order; native is `FRAMEWORK`, or the descriptor lane's own order on Vulkan and TPU. A fold owes native its bits
       only when both orders are `FRAMEWORK` (a RECURRENCE also needs both contraction orders `FRAMEWORK`). Otherwise
       the result is held to `foldCeilingUlp(family, dtype, n, aux) × unit × M` at the call's own length
       (`FoldMagnitude.envelopeBound`). The inventory prints `ENGINE_FOLD_ORDER` per lane and `NATIVE_FOLD_ORDER` once,
       next to the unchanged `FOLD_FAMILY`, `FOLD_ULP_CEILING` and `FOLD_ROW`; the `FOLD_ULP` lines are gone.
   - There are no per-row or per-op tolerance classes.
   - The `platform-tests` sweep that enforces this sorts every comparison into three classes:
     - Bit-exact. A lane or a delegation compared with native goes through `KernelCatalogComparison.assertBitExact`
       (shape, dtype and canonical bits: NaN equals NaN, signed zeros are distinct) or `assertLaneMatchesNative`,
       which is bit-exact for every row the lane's engine has no declared bound for. Attention and online softmax
       on a lowering lane compare against native's block-tree fold bit-exactly; only an attention a lane composes
       from vendor contractions (MLX or StableHLO `dot_general`, OpenVINO SDPA) compares through
       `MatmulContractionBound.attentionBound`.
     - A declared special case, read from its one central declaration. A transcendental leaf compares through the
       bound `TranscendentalUlp` declares for the lane's engine (`assertWithinDeclaredEngineBound`,
       `assertDelegationMatchesNative`). A contraction not ordered `FRAMEWORK` on both sides compares through the worst-case envelope
       `contractionCeilingUlp(dtype, K)` at the call's own K, stated by `MatmulContractionBound` (`assertContractionBound`,
       `assertConvolutionContractionBound` given the lane or helper engine; the rms_norm plus linear, swiglu and
       attention composites built on it carry the envelope their chained contractions derive). A lane or a chain with
       no central bound (a chain of vendor GEMMs, an OpenVINO `exp`, an XLA elementary function or `dot`) stays
       bit-exact and fails until its translation closes the gap or its contractions are given the envelope.
     - Not a lane-versus-native parity tolerance, and left where it is: native against a closed form, an fp64 or
       Java reference (the accuracy of the reference itself), an operation parameter (a norm or loss epsilon), a
       fixture-discrimination threshold, a statistical-moment guard, a diagnostics-only count, and the Vulkan-only
       JVM suites that run no native backend in the process. The Vulkan lane's parity with native is pinned by the
       hub tests on `LaneUnderTest.VULKAN`.
6. **Coverage counts what a lane executes.**
   - A delegation lane's coverage is its translated op list.
   - A lowering lane's coverage is the rows whose every primitive it lowers.
   - SUPPLY and NATIVE_SUPPLY are never counted as admitted.

## Consequences

- `LaneKind` feeds the seal: LOWERING lanes are sealed against `TensorOp`/`ExprOp`; DELEGATION lanes register an op
  list and a translator.
- Native regions inside delegation segments, delegation-side composition and element-wise ExprGraph-to-vendor mapping
  are removed. A vendor fusion is a lowering rule over consecutive listed ops.
- The census stops counting SUPPLY as admitted, and the coverage numbers drop to what lanes really execute.
- The missing building blocks are added to the primitive vocabulary and implemented on every lowering lane. The
  known gaps are the inventory in "Building blocks" below.
- Each `RowProgramKind` that only wraps primitives collapses into the generic primitive program. Each one that needs a
  new primitive moves once that primitive exists.

## Building blocks

The primitive gaps found by the 2026-11-18 audit. Each is added to the vocabulary, given a native reference
semantics, implemented on every lowering lane, and tested bit-exact against native:

- an integer-argument scalar leaf (`SCALAR_PARAM` reads only tArgs, `KernelExpr.h:46`);
- a multi-result node (RowGraph nodes are single-result, `RowGraph.h:324-326`). Status (2026-11-26, D2): landed
  centrally. `RowGraphNode::moreResults` names results 1..R-1 of one row call, and `RowValue::nodeResult(i, k)`
  reads one. The walk's `callResults` hook fails closed on a policy without it. One row-call part writes every
  result through `RowDispatch::partMoreResultSinks`, and `DispatchIO::write` redirects output k to its sink. No lane
  reads a part's sinks itself (2026-11-26 audit), so every lane, the whole-space ones included, runs it by
  construction, with no lane trait. Later results are numbered after every result-0 scratch ordinal, so graphs
  declared before D2 keep their numbering (`ROW_GRAPH_ORDINAL_NUMBERING` pins it). Witnesses: the reference
  composition probes P13-P15 (`ROWGRAPH_MULTI_RESULT`), and `fused_gemm_swiglu_bp`'s lane-row parity on every lane.
  A staged part stays a single-stage program (`RowDispatchStages.cpp`), so a result that folds is its own node.
  The Q2 quantize composites (fp8_quantize, kv_cache_quantize, fused_norm_quantize) need no multi-result node: the
  codes and the scales are two nodes, each writing its own output. fused_norm_quantize is eight graphs (normType x
  beta x integer or floating grid; graph 3). Its divisor and both clamp bounds are ruling C's typeMaximum binding,
  and native's zero-scale rule (+0 codes, a HALF scale that rounds to 0 included) is a Where, never a division;
- RowGraph `LOOP` (ADR-0156 P5; `TensorOp::LOOP` exists in the lane tables, the RowGraph node does not). Status: the
  carried-region `LOOP` token (`CarriedRegion::loop`, `CarriedStageHooks.h`) has landed on the streamed lanes and carries
  LINALG and CTC (ADR-0187). The RowGraph `LOOP` node with a plan-time trip count now lowers as a repeated stage
  range on stage-loop lanes (decision 3's 2026-11-22 amendment); the kinds that still need a computed-index store,
  a keyed fold or a data-dependent trip count remain the named stage-hook exceptions of decision 3. Lanes with no LINALG region: MLX and StableHLO (whole-space lowering lanes), and Hexagon,
  which re-registers CPU-MLIR's tables but whose persistent-scratch ABI is unverified (`HexagonLaneTables.cpp`);
- a store at a computed index (ADR-0168 §6);
- a loop with a data-dependent trip count (ADR-0168 §6);
- a call that runs a nested compiled plan as a loop body (`autoregressive_decode` replays backend-owned plans, the MTP
  and draft plans included, with host branching between replays, which `LOOP` over primitives does not state; ADR-0169
  chose the plan-level route as today's route, a body-less CONTROL row whose loop the plan runs as control flow around
  the decoder's body slots -- the plan's live host execution of an `OP_TRAIT_NATIVE_HOST_LOOP` op
  (`NativeDynamicShapePlan.h requiresLiveHostExecution`), not the DSP while-loop region of ADR-0061 "Loops", which
  derives loops from Merge / Switch / NextIteration wiring and is a different mechanism -- so until this block exists a
  lane covers the body rows and not the loop itself);
- a keyed fold (ADR-0168 §6);
- an output-extent leaf (the extent of an output axis as a value; `crelu` / `crelu_bp` need it with the last-axis
  coordinate);
- `LOG10` and `LOG2` expression leaves on the ADR-0179 libm-leaf path (`a_weighting`, `chroma_features`).

Landed (2026-11-19):
- The last-axis-relative coordinate. `OUTPUT_COORD` takes a negative index, counted from the end, numpy-style.
  `exprOutputCoordAxis` (`KernelExpr.h`) is its one resolver, and every lane that maps `OUTPUT_COORD` calls it.
  `alignKernelExprOperands` declines a call whose output cannot hold the axis. `pre_emphasis` uses
  `outputCoord(-1)` at any rank >= 1.
- The output-extent leaf. `OUTPUT_EXTENT` (`KernelExpr.h`, appended after `SQRT_SEED`, `kExprOpCount` follows it) is
  the element count of output axis `index` of output 0, in `OUTPUT_COORD`'s axis encoding (a negative index counts from
  the end) and resolved by the same `exprOutputCoordAxis` against the shape each lane already resolves `OUTPUT_COORD`
  against, so a lane's extent is its own `OUTPUT_COORD`'s `shape[axis]`. It has both meanings like `OUTPUT_COORD` (the
  integer under an integral row, the converted float under a float row) and is lane-bound: CPU-MLIR, Vulkan and Level
  Zero (`kspecOutputAxisExtent`), Triton, NVRTC, PTX, ACL, NNAPI, OpenVINO, MLX (with its ordered-region printer),
  StableHLO and the reference lane map it, and oneDNN Graph declines it with `OUTPUT_COORD`, the position it bounds.
  `alignKernelExprOperands` declines a call whose output cannot hold the axis. A transient probe row isolates it on every
  lane against the reference lane (`KernelPrimitiveTransientLaneProbeTest`). `crelu` and `crelu_bp` read it, and are
  rows (see "The computed last-axis read" and "The shape-mapped category" below).

Landed (2026-11-20):
- The `LOG10` and `LOG2` leaves. `ExprOp::LOG10` and `ExprOp::LOG2` (`KernelExpr.h`, appended after `OUTPUT_EXTENT`)
  are native's raw libm `log10f` / `log2f` at the compute width, with no zero guard (`helpers/cpu/audio.cpp`'s
  `aWeighting_` and `chromaFeatures_` call `std::log10` / `std::log2`). They are ADR-0179 libm leaves: `exprMathFunction`
  names the symbols, so CPU-MLIR, Triton, NVRTC and PTX map them through the one libm statement, MLX maps
  `mx::log10` / `mx::log2` under the `MLX_DEVICE` bound, the reference lane calls the libm function, and the CUDA
  libdevice bounds are the documented 2 and 1 ULP (`TranscendentalUlpBounds.h`). A delegation lane rejects them with the
  vendor reason (oneDNN Graph, OpenVINO, ACL and NNAPI have the natural `Log` only). Amended 2026-11-25 (numerics
  permissions removed: accuracy is a test tolerance, never an admission decline): Vulkan and Level Zero compose
  `KernelExprMath.h`'s `composeLogarithmInBase` -- `ln x` as a double-float (binary32) or double-double (binary64)
  times `1 / ln b` as hi + lo, rounded once, about half an ulp, C99 special values on the bits -- at f32 directly and
  at f64 through the binary64 expansion pass (`math.log10` / `math.log2`); StableHLO emits `log(x)` times the nearest
  `1 / ln b` under the `XLA_TPU` bound, and a DOUBLE node follows `LOG`'s soft-binary64 rule. The always-decline
  admissions `vulkanAdmitNoLogBase` and `admitStableHloNoLogBase` are removed. `a_weighting` is a row over `LOG10`
  (DOUBLE compute, the fold order of `aWeighting_`); `chroma_features` is a scatter-add by a computed bin index and
  waits on the computed-index store and keyed fold above.
- The computed last-axis read. `ExprOp::INPUT_LAST_AXIS_AT(i, f)` reads input `i` at the output element's own
  coordinate on every axis but the last and at `f` on the last, `f` an INT64 subexpression over `OUTPUT_COORD(-1)`,
  `OUTPUT_EXTENT(-1)` and constants. It is resolved per dispatch, never by a lane: `resolveLastAxisReads`
  (`RowDispatchSelect.cpp`, the first rewrite of `describeMap`) restates every such node as an `INPUT_GATHER` over the
  operand's own axes, so a lane reaches the operand through its real shape and strides with the gather it already
  implements. A call whose operand has another rank than the output, another extent on an axis before the last, or a
  non-INT64 coordinate is declined at planning; the row's `operandExtent` keeps `f` inside the operand. `INPUT_SHIFTED`
  (a registration-time constant shift) and `describeLastAxisHalves` (one tensor, `FUSED_LLM`) are not extended.
- The shape-mapped category. `KernelCategory::SHAPE_MAPPED_ELEMENTWISE` carries a body whose reads the body addresses
  and whose output shape may differ from input 0's. It is not a per-element category: `isPerElementCategory` is the
  same-position contract that `FusionPass`'s `isElementwiseSlot`, `NativePlanCompiler`'s in-place alias and the chain
  consumers read from `OP_TRAIT_UNARY_ELEMENTWISE`, so a row of this category is never a chain member or an in-place
  alias and is outside the default Triton scope. `kernelCategoryTrait` returns 0 (no `OP_TRAIT_*` names it), so the op
  states the traits it truthfully has. `crelu` (`FULLY_WRITING | ACTIVATION`) and `crelu_bp` (`... | BACKWARD`) are its
  rows, for floating storage; the integral, boolean and unsigned variants stay native. Lane parity:
  `CreluLaneParityTest`; the values: `KernelPrimitiveValueTest`'s `input_last_axis_at` and `output_extent` cases.

The audit's per-lane and per-kind inventory is appended below as it lands.

### ATTENTION on whole-tensor lanes

A lane whose program holds each operand as one tensor (`LaneTableTraits::wholeSpace`: MLX, StableHLO, the reference
whole lane) runs the seven attention rows (`dot_product_attention`, `dot_product_attention_v2`, `flash_attention`,
`grouped_query_attention`, `multi_head_dot_product_attention`, `onnx_multi_head_attention`,
`sliding_window_attention`) as one composition over the primitives its tables declare. It is never a vendor fused
scaled-dot-product primitive, so no lane carries an attention mapping of its own.

- **Where.** `attention_whole::planOf` (`impl/AttentionStageHooks.cpp`) reads the dispatch once; `attention_whole::admit`
  and `attention_whole::emit` (`AttentionWholeTemplates.h`) are reached through `admitFamilyStage` and
  `emitFamilyStage`; `familyStages` plans the one stage exactly when `planOf` holds. Admission, emission and the plan
  ask the same function, so none of them restates a layout or a decline.
- **Composition.** Operands are read and WIDENed to the compute type and laid out `[B, H, S, F]` (RESHAPE, PERMUTE;
  GQA is a BROADCAST of K and V over the heads of each KV head). `logits = rounded(scaled(CONTRACT(Q, K)))` with the
  contract's scale, then the additive bias, then the key exclusion (causal diagonal and sliding window, computed over
  `[Sq, Sk]` positions in the INT64 coordinate region and picked at `softmaxMaskedScore`). The two ordered passes
  (`attentionDeviceMassPasses`: MAX, then the SUM of `softmaxWeight`) run in ascending key order through the lane's
  REDUCE. P@V is native's binary-scaled numerator: `CONTRACT(weight * 2^-e, V)` times `softmaxInverseMass(mass) * 2^e`.
  A split past/current KV buffer is gathered into one with OFFSET and TAKE. The scalar steps are the host row
  program's own graphs (`attentionHostRowGraphs`); the outputs (and present K/V, scores, logits) are NARROWed into
  their own layouts. Three rows add a few more central steps to that one composition:
  - **Projected** (`multi_head_dot_product_attention`, `ATTENTION_PROJECTED` on the per-position presentation). The raw
    channel-first `[B, nIn, S]` Q, K and V reach their heads through one batched CONTRACT each, in native's
    `multiHeadProject` order (the input features ascending, the matmul's own association) and rounded through the
    storage type native stores them in; the channel-first attention above runs over `[B, H, F | Dv, S]`; the attended
    values, stored in the query's type, leave through a fourth CONTRACT against Wo `[H Dv, O]` and are laid out
    `[B, O, Sq]`. The row needs no token beyond the base list: its CONTRACTs are the base CONTRACT.
  - **A bias wider than the key extent** (`ATTENTION_WHOLE_BIAS_PREFIX`). Native applies the leading `seqK` columns
    (a GGUF prefill sizes its bias for the whole cache), so the composition takes that column prefix with OFFSET
    coordinate grids and a TAKE of the operand at the flat positions `biasAtGraph` computes (READ takes a dense prefix,
    never a column prefix). A bias narrower than the key extent is not a bias to either side (the contract does not
    carry it).
  - **An active in-place KV cache** (`ATTENTION_CACHE_WRITE`, `dot_product_attention_v2`'s `kvInPlaceWrite`). The
    current window's row `r` lands in cache row `position + r` where that lies inside the cache. It is addressed from
    the destination: cache row `c` takes the window's row `c - position` when that lies in `[0, curSeq)` (one TAKE,
    `windowAtGraph` / `windowHitGraph`) and keeps its own value otherwise, through the same select the per-position
    write uses; the updated cache is written once, as a whole tensor, into the aliased cache operand
    (`DispatchIO::writeInput` with no coordinates) and attended over. Its key exclusion reads the position as a
    broadcast grid (`attentionCacheKeyExcludedGraph`): every key at or past `min(position + curSeq, cacheRows)` is
    excluded (native never reads it), and a causal row also excludes `key > position + row`. The written-prefix cap
    applies to EVERY in-place cache call, causal or not (`FlashAttentionHelper.cpp` `writtenKV`/`boundKV`): a
    non-causal call attends exactly the written prefix and the bias is never what masks the rows past it, so the
    composition is bounded for all of them (`AttentionStageHooks.cpp`, `p.bounded = ... || c.gguf`;
    `AttentionValueDimLaneParityTest.inPlaceNonCausalKvCacheDecodeAttendsOnlyTheWrittenPrefix`). No new tensor primitive is
    involved: the write is the framework's own written-input mechanism (below).
- **The written-input mechanism.** `LaneInputWrite<Lane>::available` is a lane's `HasInputWrite` (`storeInputTensor`)
  paired with its `HasOutputRead` (`loadOutputTensor`), or a lane with `MutableArgumentMetadata`. Each whole lane now
  declares the pair, so the existing `DispatchIO::writeInput` / `readOutput` reach it: MLX
  (`MlxExprLane::storeInputTensor` / `loadOutputTensor`, an `MlxKernelExprIo` the graph builder hands the emitter; a
  written input that no slot of the range produces is published by `MlxGraphBackend::executeSegment` into the plan's
  own external input, after the outputs), StableHLO (`StableHloLane::storeInputTensor` / `loadOutputTensor`; the module
  returns each written input as an extra result, `StableHloLoweringResult::writtenInputSources`, and `TpuGraphBackend` /
  `TpuEagerExecutor` publish it back through `moduleResultSources()`), and the reference whole lane
  (`RefLaneCore::storeInputTensor`; the harness compares every written input with native's and publishes it to the
  eager caller, `evaluateOnReferenceLane`).
- **Rows that gain admission with it.** Any row whose program requires `LANE_INPUT_WRITE` is admissible on these three
  lanes now, not only the attention cache write: `kv_scatter` (batched, dynamic), the paged KV append. A row that reads
  the prior content of an output it writes (`readOutput` of the KV status stage) sees it on MLX (the lane reads the
  output NDArray, `MlxKernelExprIo::priorOutput`) and on the reference lane (the zero-initialised stage outputs);
  StableHLO holds no prior content for an output (`loadOutputTensor` reads what the module has stored and throws
  otherwise), so a row that needs it declines there at the emission probe, by that reason.
- **What differs from native.** The exponential carries the central transcendental bound. The two contractions are
  TILED_DOT: a vendor dot chooses its own K order, and `MatmulContractionBound` is where a test states that parity. The
  q . k contraction also states native's own association (`TensorTokenArgs::contractLanes`, the build's
  `attentionDotLanes()`); a lane that folds the contraction itself honors it, so the reference whole lane is bit-exact
  with the streamed presentation of the same row and with native, and a vendor primitive ignores it. The projected
  row's four contractions are TILED_DOT too, and its Wo contraction reads the attended values each side has stored in
  the query's type, so a test states that row's tolerance as the attention bound carried through Wo plus the
  contraction's own (`MlxAttentionComposeLaneTest`'s `outputProjectionBound`).
- **Declined by name** (the `planOf` reason): a layout other than BSHD, packed, channel-first or the projected row's
  raw channel-first operands, a bias narrower than the key extent or one that does not broadcast over
  `[batch, heads, query rows]`, a non-floating dtype, operands not held in the query's storage type, an in-place cache
  whose position is not one INT64 element or whose window or length differs from the key extent, and a projection
  weight that is not one of the slot's own operands. A lane without the written-input write declines an active cache by
  `<lane>: the in-place KV-cache write has no in-place-written-input write primitive on this lane` (OpenVINO, oneDNN
  Graph, ACL and NNAPI declare no `LANE_INPUT_WRITE`; every other composed step they take as their tables allow). Three
  scopes belong to the contract, so every lane declines them the same way: a causal cache attention over more than one
  query row (native's causal mask is per row; the contract admits only a decode row), a non-causal cache attention
  without a bias (the bias is what masks the rows past the window), and an INT8 KV cache (or a dropout, a query/value
  mask, scale caches).
- **Program table.** The WHOLE presentation of ATTENTION states the tokens WIDEN, NARROW, FILL, BROADCAST, RESHAPE,
  PERMUTE, CONTRACT and REDUCE, plus OFFSET and TAKE when the keys are bounded, split, taken from a wider bias or
  written into a cache, plus PAD when the ordered fold is expanded over a key extent that is not a power of two
  (`ATTENTION_WHOLE_BOUNDED`, `ATTENTION_WHOLE_PAST_GATHER`, `ATTENTION_WHOLE_BIAS_PREFIX`, `ATTENTION_CACHE_WRITE`,
  `ATTENTION_WHOLE_DECLINED`; the Java mirror is `PROGRAM_CONDITION_SOURCES`). `ATTENTION_CACHE_WRITE` also requires
  `LANE_INPUT_WRITE`. The closure probe and the census derive the rows on every whole lane.
- **Lane outcome.** MLX's CPU class (`mlx:cpu`), StableHLO and the reference whole lane admit all seven rows (FLOAT;
  HALF and BFLOAT16 are widened), including a key extent that is not a power of two: StableHLO's REDUCE is the central
  expanded fold, which presents a short key extent at the next power of two with `stablehlo.pad` (the high side, no
  interior padding); MLX folds the trivial order with its own REDUCE and needs no pad. MLX's Metal class
  (`mlx:apple-m`) no longer declines at the row-max REDUCE (pass 0 of `attentionDeviceMassPasses`):
  `mlxTensorTable()` declares `comparesFloatFoldsOnBits()`, so `TensorLaneTable::legality` does not refuse a float MAX /
  MIN / ARGMAX / ARGMIN on a device whose float comparisons flush subnormals (`KernelLaneTables.h`: "REDUCE MAX compares
  FLOAT32 in its library fold, and the device's float comparisons are not IEEE-exact"), and `reduceKept` /
  `mlxNanFirstPosition` decide those folds on the monotone integer key of the operands (`MonotoneKey.h`, through
  `mlxsoft::orderKey`: the sign-magnitude flip, an integer MAX / MIN / ARGMAX / ARGMIN, NaN given the extreme key so the
  first extreme is the first NaN, and the two zeros sharing one key so the lowest position wins), never on the library's
  float compare. The engine's census cell is carried by the CPU class; the Metal verdict of each row is the per-profile
  `COVERAGE_PROFILE mlx mlx:apple-m` line (a decline there, if any, is for another primitive and names it). This was
  read from the tables, not run.
- **Tests** (`platform-tests`): `MlxAttentionComposeLaneTest` runs the seven rows through the MLX lane against native
  (causal, GQA, bias, a bias wider than the key extent, sliding window, key extents of 3 to 13, the projected row over
  exact dyadic operands, KV-cache decode with `seqQ == 1` and prefill, and the in-place cache write held bit for bit:
  the rows below the position untouched, the window rows at the position exact, the rows past the window as they were);
  `KernelPrimitiveConformanceTest` asserts the rows are derived, and admitted rather than NATIVE or declined, on MLX
  and StableHLO.

### Token programs, scans and top-k on whole-tensor lanes

A whole-tensor lane that declares the tensorized carried region (`HasTensorizedCarriedRegion`: OpenVINO, MLX,
StableHLO and the reference whole lane) runs these rows as compositions over its own primitives. None is a vendor fused
primitive, and none asks a per-invocation scalar bridge.

- **Token programs** (`token_sample`, `sampling_penalties` with min-p, `typical_p_filter`, `xtc_filter`). One
  `[rows, vocab]` program (`graph/kernelspec/TokenTensorPrograms.h`, reached through `admitTokenStage` /
  `emitTokenStage`). Every column-order float sum is the serial prefix scan read at the last column, so it keeps native's
  association; every order statistic (the row maximum, the k-th largest, the descending cumulative mass) is a sort; the
  sampler draws native's own Philox stream from the runtime-state operands (step seed, generated offset, generator) and
  picks the first column whose cumulative mass reaches the draw; history counts are built in blocks of at most 2^22
  one-hot elements. The lane declares `sortAxis`, `sortPairsAxis`, `sequentialScanAxis` and `scansSequentially`
  (`token_tensor::HasTokenRegion`); a lane without them declines by name. The WHOLE presentation states the tokens
  WIDEN, NARROW, FILL, BROADCAST, RESHAPE and SELECT, lifted by `LANE_TENSORIZED_CARRIED_REGION`.
- **Scans** (`cumsum`, `cumprod`, `cumsum_bp`, `cumprod_bp`, `cumprod_bp_scan`). The tensorized scan route. A whole-tensor
  lane owes native's strict serial pass for a floating line of more than two elements (`owesSerialFold`), never the
  Hillis-Steele regrouping: it declares `sequentialScanAxis` (ADD and MUL, seeded with the identity, so a leading
  -0.0 scans to +0.0) and, for the two product gradients, `sequentialAffineScanAxis` (S[0] = b[0], then
  S[k] = a[k] * S[k-1] + b[k] with the multiply rounded before the add), or the row declines. MLX folds ADD and MUL in
  its ordered scan region and the affine recurrence in its ordered affine scan region (ADR-0185): unrolled up to the
  region's bound, one serial host primitive beyond it on MLX's CPU backend, one device thread per line on a GPU stream --
  a number of nodes that does not depend on the scanned extent; StableHLO runs both as a `stablehlo.while` over the
  axis.
- **top_k / in_top_k.** ORDER/1 TRANSLATE registrations over one ranking: value descending, NaN above every value,
  a tie to the lower index. MLX argsorts the reversed line and maps it back; StableHLO sorts (key, position) once with
  a stable variadic `stablehlo.sort`. One index array answers the values, the indices and `in_top_k`'s membership, so
  they cannot disagree on a tie; `sorted = false` re-emits the same set in ascending index order.
- **The reference whole lane** (`RefWholeLane`, `graph/reference/ReferenceKernelLane.h`). It declares
  `TensorizedCarriedRegionProvider` with native's exact semantics over `RefValue` tensors, so the same rows, and the
  RECURRENT_SCAN and DENSE_RECURRENCE programs that ride the carried region, run on both reference presentations and
  `ReferenceLaneHarness` diffs the whole presentation against the streamed one and against native bit for bit. Index
  algebra, shape and emptiness checks and `GATHER` / `COORDINATE` are exact over the held tensors (an out-of-range index
  is an error, never a clamp); `SCATTER_UNIQUE` throws on a duplicate destination; a bounded loop runs the body for the
  cap with the committed state of the last live round; `sortAxis` and `sortPairsAxis` are stable (NaN the greatest value,
  signed zeros tied, descending the reversed comparator); `sequentialScanAxis` seeds ADD and MUL with the identity and
  honors `exclusive` and `reverse`; `sequentialAffineScanAxis` is S[0] = b[0], then the multiply rounded before the add.
  Whole-tensor scratch cells hold the tensor a program stores between its steps, converted to the scratch's declared
  type.
- **Lane outcome.** MLX (CPU and GPU class), StableHLO and the reference whole lane admit all of the above. OpenVINO
  declares the region, the sorts and the ADD scan, so the token programs reach its admission. ACL, NNAPI and oneDNN
  Graph declare no carried region and decline the token programs by name ("needs the lane's tensorized carried region,
  which this lane does not declare").
- **Tests** (`platform-tests`): `MlxTokenProgramLaneParityTest` and `MlxScanBpAndOrderLaneParityTest` assert the census
  cells (admitted rather than NATIVE) on MLX and StableHLO and run every row through the MLX lane against native's eager
  result bit for bit: ties, NaN, signed zeros, infinities, masks and the sampler's generator stream.
  `ReferenceWholeLaneTensorizedParityTest` runs cumsum, cumprod, cumsum_bp, cumprod_bp (both forms) and top_k through
  `evaluateOpOnReferenceLane`, which answers empty only when the whole and the streamed presentations agree bit for bit,
  and holds the value written to native's. Its backend scope is the CPU build: the serial reference matches native only
  where native's own fold is the serial host loop, so the random 70-extent rows are skipped on CUDA (native's cumsum /
  cumprod is the tiled Kogge-Stone scan there, a rounding a serial reference cannot match bit for bit), while the four
  known-answer rows -- held on both native and the reference lane to bits worked out by hand -- are association-safe at
  three elements on both backends and run everywhere;
  `KernelSpecCatalogConsistencyTest#referenceLaneAgreesWithNative` fails a
  whole-presentation cell that declines for lacking the provider or a serial scan and requires whole-presentation
  MATCH cells of the SCAN, ORDER, RECURRENT_SCAN and DENSE_RECURRENCE kinds.

### Carried-input convolution (`causal_conv1d`, `causal_conv1d_with_prefix`)

A causal temporal convolution carries a history: its leading window reads the `K - 1` steps the caller supplied and its
last window becomes the next call's history. It is a `ConvolutionSchedule` (`ConvolutionCarry`: `OUTPUT` the data output,
`STATE` the updated history, `PREFIX` the per-prefix snapshot), never an op-shaped kind and never a stage hook, so a lane
that maps the convolution's primitives admits it without a row of its own.

- **Where.** `temporalConvolutionScheduleOf` (`impl/ConvolutionSchedule.cpp`) builds one schedule per written output;
  `emitCarriedConvolution` (`ConvolutionSchedule.h`) emits it and `admitCarriedConvolution` (`RowDispatchTemplates.h`)
  asks the lane for what it needs, through `admitScheduledConvolution` and `emitCarriedStage`. The rows are
  `causal_conv1d` and `causal_conv1d_with_prefix` (`KernelSpecOpTable.cpp`, `KernelSpec::convolutionPrefix`).
- **Native's arithmetic.** The window folds newest lag first, the product and the add each rounded and never fused;
  the bias is added, then the optional SiLU; an integer operand is rounded to the floating compute type and widened to
  the accumulator (double if any operand is double, else float); the live length is `clamp(actualLen, 0, L)`;
  `causal_conv1d_with_prefix` takes an INT64 `actualLen` and its snapshot is `[W, B, D, K - 1]`.
- **The snapshot's untouched slots.** Native does not write the snapshot slots a short `actualLen` leaves untouched, so
  the row is not `FULLY_WRITING` and the framework pre-zeroes them. A lane that stores per position masks the store with
  `WHEN` (per lane) and asks that token; a whole-space lane stores each output whole and asks nothing more, because the
  snapshot is `SELECT(covered, element, 0)` over that zero base (the recurrent scan's prefix output is the same
  precedent). So the program table states `WHEN` for the snapshot on the position presentation only.
- **Tests** (`platform-tests`): `CausalConvCarriedLaneParityTest` runs both rows through every lowering lane the build
  has (CPU-MLIR, Triton, NVRTC, PTX, Vulkan, MLX, StableHLO; a lane the build lacks is skipped, never passed) against
  native bit for bit (FLOAT, HALF, BFLOAT16, DOUBLE, INT32 and the mixed state types; decode, prefill and an `actualLen`
  below `L`), and asserts the whole-space lanes' zero base beyond the live length;
  `KernelSpecRowRegistryTest#carriedConvolutionRowsHaveCentralPrograms` asserts both rows have the same central closure
  and that every lane that admits `causal_conv1d` admits the snapshot row.

### POOL/1 states only the window programs it can express

`dispatchProgramMetadata`'s POOL/1 region is a vendor-mapping projection: its `pool` tuple is (average, backward,
includePad, forwardDivides) and its `roles` name one data operand, the one gradient operand a backward row binds, and one
pooled result. The central window program (`d.window`) never reads it, so a row the vocabulary cannot state still runs on
every lane.

- **The rule.** `poolRegionRejection` (`impl/RowDispatch.cpp`) declines the region, as every other projection that cannot
  express a row declines (`ROWREGION NONE:<reason>`), for: a p-norm pool (`pnormpool2d`, `pnormpool2d_bp`: the tuple
  would equal a max pool's and no attribute carries the exponent or epsilon), the adaptive max pool's second-order
  gradient (`adaptive_maxpool2d_bp_bp`: a second operand summed at the winning taps), and a max pool with an index result
  (`max_pool_with_argmax`). No vendor entry could resolve any of them: each pins an `expansion` and binds one operand and
  one result (`resolveProgramRegionMapping` requires a mapping to bind every central operand and result exactly once).
- **Why it matters.** The coverage join reads the describer, not each row's own sample, so it saw `expansion` as a function
  of the sample and read every float dtype group of these rows as a platform-helper candidate of every eager backend.
  That made three rows conditional on every compiled lane. Stating the decline where the facts read it removes the
  candidates, and with them their `BUILD` atoms; the join already reads a `NONE` region as no delegation.
- **What stays conditional, by design.** A max or average pool's float dtype groups remain `PLATFORM_HELPER`
  candidates (a vendor pool takes the call when it is built, enabled and accepts the call's geometry, and native then
  runs that arithmetic order). The convolution rows' `EXPANDED_POSITION_SPAN` on ACL and NNAPI is a per-call condition of
  those lanes' INT32-only index region, which their vendor stacks do not extend to INT64. The rows that stay
  `PLATFORM_HELPER` candidates are, by family: the max / average pools' float groups and the I8 / U8 pools (oneDNN),
  and the six resize rows (ACL); with the carried causal convolution rows moved onto the central program, the
  carried-region candidates fell from 18 to 14.
- **A vendor helper is never the reference: native is.** ACL's nearest-neighbour resize is admitted only on calls it
  reproduces exactly: `aclResamplePrimitives.cpp` ports ACL's documented index rule (`aclNearestIndex`) and admits a call
  only when that rule selects native's source index (`helpers::resizeNearestSourceIndex`) for every output coordinate
  of both spatial axes (`sameNearestIndices`), and declines the `align_corners` with `half_pixel_centers` pair native
  rejects. A nearest resize copies values, so an admitted call equals native bit for bit by construction and needs no
  declared bound; any other call runs native.
- **Test** (`platform-tests`): `PoolRegionVocabularyTest` reads the generator's `ROWFACT` / `ROWREGION` lines and requires
  exactly the four rows above to state `NONE:POOL/1_<reason>` and every max and average pool to keep `POOL/1`.

### CTC (`ctc_loss`, `ctc_loss_grad`) on the carried-region primitives

`ctc_loss` and `ctc_loss_grad` were the one delegation-only kind: every dispatch declined and only a vendor's `CTC/1`
mapping (cuDNN) could serve them. The forward-backward lattice is a composition over primitives the carried-region lanes
already implement (a carried loop over the frames, gathers, selects, the declared log-sum-exp graphs), so the kind now
carries a central program and a lane's `CTC/1` mapping is an op-list entry beside it. The mapped-call route precedes stage
planning in `admitSlot` and is untouched. `RowProgramKind::CTC` is carried by a stage hook, which decision 3 does not
allow a row to be: it is one of the named exceptions listed in decision 3, not an instance of decision 3. No lane registers a `CTC/1`
mapping today: cuDNN's row was `cudnnCTCLoss_v8`, which applies a
softmax where native uses the logits as log-probabilities, followed by `helpers::ctcSoftmaxCompletion`, a native kernel
that edited the vendor's loss and gradient. That edit is what decision 1 rules out, so the row, the completion and its
launch dims are deleted and cuDNN lists no CTC op (ADR-0159 §3p).

No translation of the call's own operands and attributes makes `cudnnCTCLoss_v8` return native's results, so the row
cannot come back without the edit. What the cuDNN documentation states, and what follows:

- `CUDNN_LOSS_NORMALIZATION_SOFTMAX` takes unnormalized activations and applies the softmax itself, so the vendor computes
  on `x - lse_t(x)` where native uses `x`. The two agree only where every frame's `lse_t(x)` is 0, a property of device
  data. The vendor-domain scan reads host values only and never synchronizes, so it cannot establish it for device
  logits; the first cut of the cuDNN row admitted only logits proven log-softmax and declined every call, because nothing
  could set that proof.
- `CUDNN_LOSS_NORMALIZATION_NONE` takes already normalized probabilities, so native's operand would have to be replaced by
  `exp(x)`. That is a value-changing operand, not a layout or dtype adapter (the "One row is one vendor op" rule below),
  and in FLOAT it is zero below about -104 where native's log-space recursion stays finite.
- Neither mode returns native's values for an empty sample (loss `-inf`, zero gradient), for frames past the input length
  (zero gradient) or for an infeasible sample (loss `+inf`, NaN gradient rows; cuDNN's out-of-bound samples keep the
  gradient buffer's earlier contents or get zeros, per `ctcGradMode`). The removed completion existed to write exactly
  those values. The lengths are device operands (never value-baked), so admission cannot pick the samples where the two
  agree.
- Narrowing the row by type, blank or label width (FLOAT only, blank class 0, a label width below 256) would be ordinary
  admission, and none of it touches the three points above. Decision 5 adds a fourth: its parity is bit-exact, its
  declared exceptions are transcendental leaves and vendor contractions, and a vendor's CTC lattice (which the removed
  parity case compared with native at a 2e-4 relative tolerance) is neither.

- **Where.** `CtcLatticeTemplates.h` states native's algorithm once, in its banner, and builds every graph and both
  programs. `emitCtcStreamed` runs one `CarriedRegion` invocation per batch element (alpha, one beta row and the
  per-class gradient fold live in the stage's plan scratch; the frame and state loops are runtime `LOOP`s).
  `emitCtcTensorized` runs the `TensorizedRegion` over `[batch, 2S + 1]` (alpha and alpha + beta are loop-carried
  `[batch, T, 2S + 1]` tensors scattered one frame per step; the per-class fold is `2S + 1` rounds of a unique scatter
  into a `[batch, T, K]` table; the loss and the gradient are pointwise regions). `CtcStageHooks.h` and
  `impl/CtcStageHooks.cpp` are the family hooks (`familyStages`, `ctc_stage::reasonOf`, admission, emission).
  `ProgramPrimitives.cpp` declares the kind on both presentations (WHOLE lifted by `LANE_TENSORIZED_CARRIED_REGION`,
  POSITION requiring `LANE_INDEX_BRIDGE`) and states its expression sources from the same graph list admission walks
  (`ctcLatticeGraphUses`).
- **Native's algorithm.** `frames = min(inputLength, T)` and `labels0 = min(labelLength, S)`; a sample is empty when
  either is `<= 0` (loss `-inf`, every gradient frame 0), otherwise `labels = min(labels0, frames)` and
  `lenSB = 2 * labels + 1`. Alpha computes the states `s >= max(0, lenSB - 2 (frames - t))`, beta the states
  `s <= min(2t + 2, lenSB - 1)`, both with `ctcLogSumExp` / `ctcLogSumExp3` (`CtcContract.h`) and a rounding to the
  logits type after every native operation (HALF and BFLOAT16 compute in FLOAT and round where native rounds). The
  loss is `-lse2(alpha[frames-1][lenSB-1], alpha[frames-1][lenSB-2])`. The gradient folds `alpha + beta` into its class
  in ascending state order, `(g == -inf) ? ab : lse2(g, ab)`, then `exp(P) - exp((g + loss) - P)` through `sd_exp`. The
  blank is `[0, K)` as given, else `K - 1`. The logits are used as log-probabilities, never normalized.
- **Arithmetic kept on purpose.** `p_log` substitutes `SD_EPSILON` for a zero sum, so `lse3(-inf, -inf, -inf)` is
  `log(1e-5)`: a phantom alpha / beta in an unreachable 3-way state that feeds the later frames. The composition has it
  because it is the same arithmetic. The gradient finalize is `sd_exp` (the exponent clamped to `[-88, 88]`, a HALF
  result capped at 65504). The CUDA kernel called the unclamped `p_exp` there; it now calls `sd_exp` as the CPU helper
  does, so one finalize graph is every backend's and a HALF gradient no longer overflows from an exponent of 11.09.
- **Admission by lane.** Streamed lanes with the exact index bridge (CPU-MLIR, Triton, NVRTC, PTX, Vulkan) run the
  `CarriedRegion`. Whole-space lanes that declare the tensorized carried region (the reference lane's whole
  presentation, MLX, StableHLO / TPU, OpenVINO) run the `TensorizedRegion`. ACL, NNAPI and oneDNN Graph carry no region
  and decline with the carried-region reason (`ctc_stage::laneReason`); the native op runs. The rows are body-less, so no
  per-row ULP bound is declared and a lane that takes a cell holds native's bits; a lane that states `exp`, `log` or
  `log1p` only under the approximate-transcendental permission declines for that alone. `ctc_beam` and
  `ctc_greedy_decoder` have no lattice (`ctc_stage::reasonOf`) and keep the contract's decline.
- **Tests** (`platform-tests`): `CtcLatticeLaneParityTest` pins the kind's table entries and each lane's census cell, and
  runs both rows through the reference lane (its two presentations must agree and equal native) and every compiled lane
  against native bit for bit: FLOAT, DOUBLE, HALF and BFLOAT16; repeated labels, an infeasible sample, clamped and empty
  lengths, padded labels that are not classes, one frame, two classes, raw logits, zero-probability logits, a
  stage-crossing sequence, every blank-index variant, INT32 and INT64 labels and lengths in every combination, and the
  loss consumed through none / sum / mean in one plan.

### Device types are legalized exactly, never narrowed

User rulings of 2026-11-19: a device or vendor limit is handled in the lowering and never declined at admission, and
a narrowed type is a defect, so a lane that lacks a type computes it exactly and does not substitute a narrower
one. One shared policy, `DeviceProfile::legalizes` over the engine's `registerEngineTypeLegalizations` declaration
(`graph/kernelspec/DeviceProfile.h`, `DeviceTypeLegalization.h`), is read by every lane's admission and lowering, so
admission, build and probe agree (ADR-0141). A bit is declared by a lane only where its lowering does the conversion.

- **`FP64_SOFT_EXACT`** (a device with no FP64 and with INT64, or with the word pair): a DOUBLE value is its 64-bit IEEE
  pattern, and every operation on it is the integer sequence of `graph/kernelspec/SoftFloat64.h`, the ONE definition of the
  algorithms (addition, subtraction, multiplication, division, fused multiply-add, square root, comparisons, rounding,
  integer and float conversions, bit reinterpretation), bit-identical to native for every operand: round to nearest even,
  subnormals, infinities, NaNs (one canonical quiet NaN), signed zeros. Each IR binds that definition to its own primitive
  set and keeps no copy: SPIR-V (Vulkan without `shaderFloat64`, Level Zero Xe-LP and Xe-HPG) through
  `VulkanSoftFloat64Pass`, which rewrites each f64 value to the i64 holding its pattern; StableHLO as ui64 tensors
  (`stableHloCarrierType` is now only the representation, DOUBLE to UINT64 and FP8 to UINT8, and the PJRT boundary is a
  byte copy); MLX as the uint64 array of the pattern (`graph/cpu/MlxSoftFloat64.h`), which the region boundary views as
  and from float64 on MLX's CPU stream, the one place the library holds f64.
- **`INT64_WORD_PAIR`** (no `shaderInt64`): the exact (low, high) 32-bit word pair (Vulkan, `VulkanWideIntegerPass`).
- **`STORAGE8_PACKED` / `STORAGE16_PACKED`**: an 8- or 16-bit element is a field of a 32-bit word and computes as INT32.
- **`FP8_WIDEN_NARROW`**: an FP8 value is its UINT8 code, widened to FLOAT32 and narrowed back by the central
  compositions (`ConversionCompositions.h`: round to nearest even, saturating). MLX holds no 8-bit float array, so its
  Metal profile's storage list no longer names the FP8 kinds (W8c) and the lowering declares this bit instead.
- **HALF and BFLOAT16 storage** on a device without that arithmetic compute in FLOAT32 and round back with native's
  rounding through the same central compositions (`composeStorageRoundFrom`, `composeNarrowFloat`); no bit is needed
  because nothing is substituted.

Removed: `TypeLegalization::FP64_WIDEST_FLOAT` and the three paths that implemented it (Level Zero
`LevelZeroFloat64Narrowing.cpp` and its pass, the DOUBLE narrowing of StableHLO's `stableHloCarrierType`, MLX's
`doubleCarrier`), with `fp64WidestFloatBound`: a comparison of a DOUBLE result against native has no declared error bound
and is bit-exact. ADR-0160's FP64 entry is rewritten to this contract.

Companions in the same change:
- **MOMENTS** (`moments`, `reduce_variance`, `reduce_stdev`, `SummaryStats*`, `layer_norm_bp`) on MLX, CPU and GPU, through
  the ordered region with native's online Welford association (`mlxregion::orderedMoments`, the (n, mean, M2) triple of
  `SummaryStatsReduce`), with a soft DOUBLE accumulator where the device has no f64; on StableHLO the lane takes the
  central EXPAND route.
- **Metal float MAX / MIN / ARGMAX / ARGMIN** (W7): `mlxTensorTable()` declares `comparesFloatFoldsOnBits()` and the fold
  decides on the monotone integer key (`MonotoneKey.h`), as the attention paragraph above states.

`FMOD` and `REMAINDER` at DOUBLE have one exact soft definition, `SoftFloat64Math.h`: the 64-bit width of
`composeFmodExact` (a chunked unsigned-remainder reduction of the two significands, the remainder form in half units of y
so the quotient's parity decides the tie), bit for bit `std::fmod` and `std::remainder`. StableHLO runs `fmod` as a
`stablehlo.while` over ui64 tensors and REMAINDER composes over it; the MLX Metal class declines both until its Prims bind
`RemU`. The DOUBLE-to-FP8 conversions run their exact form in `ConversionCompositions.h` (`composeToFp8Bits`
over `composeRoundToOddDoubleToFloat`) on every lane that converts an FP8 end, the MLX Metal class included: the
composition's conversions read the soft binary64's pattern directly, so the pair is the round to odd in FLOAT32 then the
one RNE to the FP8 code native itself performs, never a second rounding of a rounded value.

Open (stated, not fixed): a DOUBLE operation with no exact soft form here, namely the libm functions, `POW` and `ATAN2`
on StableHLO and on the MLX Metal class, declines with the primitive named, which is an open primitive gap in the sense
of Decision 4, not a steady state (the SPIR-V lanes expand the libm functions through `VulkanF64Math.cpp`). A soft bounded loop longer than the unroll bound on a GPU stream has no device
kernel (`loopRegionDecline`). The printed MSL kernels of the soft path were never executed (Apple-only), and nothing in
this change was built or run: every statement is a source fact checked by clangd syntax checks, `javac` and read-throughs.

## Implementation note

The delegation backends as built. The code each statement rests on is named beside it.

- **One row is one vendor op.** A call is delegated only when every vendor primitive it invokes computes a distinct
  output of the op, or is a prerequisite the vendor primitive's own contract requires (the paired forward whose workspace
  or destination the backward primitive reads). No output is assembled from the results of several vendor ops, and no
  vendor result is edited afterwards, by another vendor op or by native code. A layout or dtype operand adapter (a dnnl
  reorder, an ACL `NEPermute` of the weights, a staging copy for HALF and BFLOAT16) is translation, not composition.
  Ruling 2026-11-21 (mobile delegation lanes): an ExprOp a lane's list does not name is not off the lane — its one central
  composition (`KernelExprMath.cpp`) expands onto only listed vendor ops before the vendor model is built, `seal()` derives
  it COMPOSE, and it is reported as `DELEGATION_COMPOSED`; that is the central translation of one op, not output assembly,
  so it does not violate this bullet. A lane never writes a formula of its own, and a composition whose reach is inexact
  (e.g. FMOD's division) still derives a reject. The same ruling covers the operand adapters a vendor chain builds on
  the mobile lanes: the vendor's own fix-ups (ACL's `NESelect` rewriting a comparison's 0xff predicate to canonical 1,
  the narrow/widen pair of a storage round) and a gather's per-axis coordinate fold (cast, stride multiply, add,
  reshape — address arithmetic computing the index operand) are translation, not output assembly (`AclLaneMetadata.h`,
  `NnapiLaneMetadata.h`, ruling 2026-11-21). The line this bullet still enforces: a chain each of whose vendor calls
  computes part of the op's own output (the ACL hardsigmoid / thresholded-relu / moments chains, the Accelerate
  activation chains) stays declined, because there the output is assembled from several vendor results.
- **Ops a vendor does not list.** oneDNN has no row for `rsqrt` (two chained eltwise primitives), `prelu`, `axpy`,
  `squared_difference`, `selu_bp`, `xw_plus_b_bp`, `mergeadd`, `sconv2d`, or any attention op. Its primitive API has no
  attention primitive, so `flash_attention`, `dot_product_attention`, `dot_product_attention_v2` and
  `sliding_window_attention` run natively (`mkldnn/onednnOps.cpp:98-102`, `mkldnn/mkldnnUtils.h:72`). cuDNN has no
  `sconv2d` row: a depthwise stage followed by a pointwise stage is two cuDNN ops for one op (`cudnn/cudnnUtils.h:95-96`).
  It has no `ctc_loss` or `ctc_loss_grad` row either: `cudnnCTCLoss_v8` normalizes with a softmax native does not apply
  (its other mode, `CUDNN_LOSS_NORMALIZATION_NONE`, takes probabilities native does not have), and it differs from native
  on empty, past-the-end and infeasible samples whose lengths are device operands, so the only road to native's result was
  a native edit of the vendor's loss and gradient. The CTC section above states the evidence.
  The LINALG/1 rows are Accelerate and cuSOLVER `lu`, `cholesky` and `svd`, one routine per matrix. `qr`, `solve`,
  `matrix_inverse`, `matrix_determinant` and `log_matrix_determinant` have no row: each is several vendor calls or
  completes the vendor result with native code, so the native helper runs (`accelerate/accelerateOps.cpp:201-203`,
  `cusolver/cusolverOps.cu:26-31`).
  Accelerate lists the ops it computes with one vDSP, vForce, BLAS, BNNS or LAPACK function and no others
  (`accelerate/accelerateOps.cpp:29-34`). It has no row for `sigmoid`, `silu`, `elu`, `selu`, `softplus`, `hardsigmoid`,
  `softsign` or `lrelu` (each a chain of vDSP and vForce calls finished by a native loop), nor for the gradients `elu_bp`,
  `selu_bp`, `softplus_bp` and `softsign_bp` (a vendor exp, abs, add, square and divide chain finished by a native `gradO`
  multiply; `sigmoid_bp`, `tanh_bp`, `silu_bp`, `relu_bp`, `lrelu_bp` and `hardsigmoid_bp` have no single vendor kernel
  either). `softmax` and `softmax_bp`, `layer_norm`, `layer_norm_bp` and `batchnorm` (several vDSP calls per row),
  `cumsum` and `cumprod` (a hand loop with no vendor call), `reduce_prod`, `reduce_max`, `reduce_min`, `reduce_norm_max`,
  `reduce_logsumexp`, `reduce_variance`, `reduce_stdev` and `moments` (a hand loop, a native NaN-first scan, or several
  vendor calls whose association differs from native's fold), `concat`, `pad` and `tile` (a vendor fill or copy per
  operand or repetition) and the reduce3 `Dot` (one `cblas_?dot` per native chunk, the partials merged natively) have no
  row either, so the native ops run them (`accelerate/accelerateOps.cpp:64-67`, `:134-137`, `:152-221`). What stays is
  one function per row: `vDSP_vthr` for `relu`, `vDSP_vclip` for `relu6` and `clipbyvalue` over the bounds the call
  names (a runtime pair that is no clamp declines), `vvtanh`, the unary and binary maths, the four whole-buffer
  reductions, and the sort, index, fill, reverse, copy, `axpy`, GEMM, BNNS and LAPACK rows.
  `VendorActivationMap.h` records Accelerate as covering only the `relu` and clamp rows it surveys: its `hardsigmoid` and
  `softsign` cells once recorded the deleted three-call chains as exact coverage and are `UNSUPPORTED`.
  `AccelerateDerivedDelegationParityTest` asserts that no Accelerate helper runs for the ops named here and that the
  result is native's bits (the reduce3 `Dot` excepted: `PlatformRegistrationSourceTest` pins its helper absent), and
  `PlatformRegistrationSourceTest` pins the activation list against the registry column.
- **Epilogues.** `DelegatedOp::epilogue` exists only on `CONTRACT_EPILOGUE/1` rows, and `registerDelegationBackend` throws
  on a row that breaks that rule in either direction (`DelegationBackend.cpp:530-536`). The region's own epilogue is
  admitted by `regionEpilogueRejection` (`:352`, which declines a residual operand the region does not bind) and every
  member of the call must apply it (`requireRegionEpilogueApplied`, `:221`). A delegation backend never folds a consumer
  op into a producer's vendor call: `claimEpilogue` and `consumeEpilogue` have two callers, the native cuBLASLt matmul
  (`helpers/cuda/MmulHelper.cu:931`, `:1948`) and the Vulkan GEMM (`helpers/vulkan/MmulHelper.cpp:156`, `:309`).
- **Vendor domain.** A vendor result is never repaired by native code. Where a vendor kernel differs from native on part
  of the operand domain (non-finite or subnormal operands, an exponential tail), the call declines before the vendor
  runs, through `platform/VendorDomainAdmission.h`, with `<vendor> <op>: an operand element lies outside the vendor-exact
  domain (<domain>); the native op computes the call`, and native computes the whole op. The scan reads host values only
  and never synchronizes; an operand whose newest values are not host-current declines. oneDNN, ACL, Accelerate and MPS
  state their domains in `onednnPrimitives.cpp`, `aclPrimitives.cpp`, `acceleratePrimitives.cpp` and `mps_conv.mm`. No
  source file edits a vendor result after the vendor call, and no `legacy_transform_edges.h` or `ActivationFixup.h`
  exists.
- **Completions.** The completion registry (`DelegationCompletion.h`) holds one entry, `constant_outputs`, which
  zero-fills a region's constant-zero outputs (batchnorm_bp `dLdMean` and `dLdVariance`) without reading a vendor
  result. The softmax row policy is a pre-call admission (`delegationDomainRejection`, `DelegationBackend.cpp:432`).
  ADR-0157 states both. No helper outside the registry completes a vendor result either: the CTC softmax completion
  that cuDNN's `ctcloss.cu` ran after `cudnnCTCLoss_v8` is deleted with its row.
- **Tests** (`platform-tests`). `DspMatmulEpilogueFusionParityTest`, `DspConvolutionEpilogueFusionParityTest` and
  `DspNormEpilogueFusionParityTest` assert that on a backend with no epilogue consumer no chain member is elided and
  every member runs as its own op, and that every result equals the eager reference; elision is legitimate only where a
  native consumer applies the member (cuBLASLt, Vulkan GEMM). `DerivedDelegationHelperParityTest` asserts the oneDNN row
  census and that no oneDNN helper runs for an op without a row. `OneDnnVendorDomainAdmissionTest` asserts the typed
  decline and a native-equal result for edge operands. `LinalgRegionParityTest` asserts that the vendor's engine never
  runs the five LINALG ops without a row. `CtcRegionParityTest.noVendorServesCtcAndNativeComputesTheCall` asserts that no
  helper serves `ctc_loss` or `ctc_loss_grad` on any build, a cuDNN one included, for blank 0 and the last class,
  normalized and raw logits, with and without empty and infeasible samples, and that the result equals native's bits;
  `PlatformRegistrationSourceTest` pins the absence of the cuDNN CTC files and call names.

## Addendum 2026-11-22: the two NORM families and their whole-space gaps

The norm families of `lrn` / `lrn_bp` (windowed) and `distillation_kl_loss(_grad)` (row statistics) state their
programs as row data the shared templates read through the program's own predicates (`NormProgram::windowed`,
`rowFolds`, `positionInput`) — never through the rows' op identity (Decision 3): a lane or row that can state the
same program reuses the primitives. The whole-space presentation still declines both families, and each decline
names the capability it lacks — these are the four missing whole-space primitives, open gaps in the sense of
Decision 4, not a steady state:

1. **A clipped, zero-filled shift/window of a presented value** along a normalized axis (`ExprOp::INPUT_SHIFTED`
   wraps modulo the extent; no TensorOp token states a window). The windowed NORM's per-position fold needs it
   (`admitNorm`'s decline).
2. **A fold of a presented value through a declared {lanes, group} tree.** The row-statistics NORM's per-row
   statistics and the loss's rows fold need it.
3. **A gather of a presented value at a per-row data-dependent position.** The hard-label term's gathered row
   term needs it.
4. **The class position of a presented element as a value.** The gradient's hard-label target needs it.

Until a whole-space lane states one, its coverage cell for the family's rows is the typed decline, never a silent
native supply; the streamed (per-position) lanes lower both families through the declared order primitives
(`nativeNormOrder`, `nativeNormRowsOrder`, the staged window stages).

Per-lane classification of the whole-space lanes against the vendor ops each carries (whole-space-norm unit,
2026-11-22; native's lrn is `x_j / (bias + alpha * S_j)^beta`, `S_j` the squares over the asymmetric window
`[j - depthBefore, j + depthAfter]` clipped to the axis, alpha NOT scaled by the window's length, the sum
ascending by one thread, `bias + alpha * S` two separately rounded steps, the power native's own `sd_pow`):

- **openvino** — the SDK carries `ov::op::v0::LRN` (opset 1), but it is not mapped. The vendored
  openvino-2026.0.0 reference (`openvino/reference/lrn.hpp`) states a CENTERED window of `size` elements
  (`[i - (size-1)/2, i + (size-1)/2]`, so even sizes round down and the window cannot state native's asymmetric
  halves at all), it divides alpha by `size^axes` (compensable by translation), and — decisively — the plugin
  executes it in its own fold order with no documented accumulation order, the same
  "the plugin evaluates ... in the plugin's own order, so its result is bound-close to native, never
  bit-identical" fact `OpenVinoKernelExprLane.cpp` states for its fused SDPA. Parity is bit-exact by default and
  no central measured bound exists for a vendor LRN's fold association (the reduction-ulp-table's to own), so the
  vendor op stays unmapped and the row declines naming the missing primitives.
- **onednn_graph** — the dnnl GRAPH API (`dg::op::kind`) carries no LRN op at all (the eager `dnnl::lrn`
  primitive is not a graph op and this lane builds graph partitions), so there is no vendor op to map.
- **arm_acl** — already stated where the lane declares its vendor facts (`AclLaneMetadata.h`'s "vendor ops the
  SDK carries and this list does not", NORM entry): `NENormalizationLayer` documents the formula and no
  accumulation order for its sums, while native's norm rows fold in a fixed order and parity is bit-exact; no
  vendor result the translation can claim. (`NormalizationLayerInfo` can state the unscaled alpha through
  `is_scaled=false`, but the window is centered symmetric — the asymmetric halves are unstated — and the
  accumulation-order fact stands.)
- **android_nnapi** — `ANEURALNETWORKS_LOCAL_RESPONSE_NORMALIZATION` exists, but the lane already states its
  choice not to use the vendor's normalization/softmax atomics for normalization rows
  (`NnapiKernelExprLane.cpp`'s "deliberately not used" note): a normalization row's program lowers through the
  lane's REDUCE/MAP statements. For a whole presentation those primitives are the four gaps above, and the
  vendor atomic's formula is not verifiable from this tree (no vendored NDK headers), so the decline stands
  naming the missing primitives.

## Addendum 2026-11-26: the ggml_qmatmul family serves every GGML block format

Native `ggml_qmatmul`, `ggml_qmatmul_bp`, `ggml_qmatmul_lora` and `ggml_qmatmul_lora_bp` accepted only Q8_0, Q4_K and
Q6_K. The block geometry (`helpers::ggmlQMatMulBytesPerBlock` / `ggmlQMatMulElemsPerBlock`) switched on three
formats, and the weights rule every forward and backward op REQUIREs (`ggmlQMatMulWeightsMismatch`), which the
RowGraph extent also reads, inherited that narrowing. So every lane declined the other twenty formats, even though
the central decode (`ggmlDequantizeBody`) composes all 23. The geometry now reads `GgmlBlockDecodeTemplates.h`'s one
table, so native, the lanes and the decode share one source.

- CPU was already format-generic (it decodes through `ggml::decode`).
- CUDA keeps its dedicated Q8_0 / Q4_K / Q6_K kernels and adds two generic kernels. Each keeps the reduction
  association of the kernels it generalizes, so decision 5's stated tree stays exact:
  - the 32-element formats (Q4_0..Q8_1, IQ4_NL) run the warp kernel, one warp's 32 chains joined by one butterfly;
  - the 256-element formats run the block kernel, the blockDim chains of each block joined by `blockReduceSum`.
- The staged GEMM part's association switch keys on the format's block length rather than on `quantType == 4`.
- The grid-codebook formats need no constant-table operand. Their codebook bytes are folded into the decode graph
  when it is built (`BlockDecodeCompositions.cpp`, `ggml::gridByte`). A table operand would only shrink the emitted
  kernel, so it is not part of this change.
- **stablehlo / mlx / reference-whole** — lowering lanes: the implementation is open (`stablehlo.reduce_window`
  can state the clipped window; MLX would need array-op restructuring; the reference lane can realize the fold
  host-side the way `tokenContractWhole` realizes a declared tree). Each states the primitives once implemented,
  bit-exact or within the central fold-order bound.

## Addendum 2026-11-26: a zero-input row keys its variants on output 0

`tri` takes no tensor: its output is `[INT_ARG(0), INT_ARG(1)]` of type `D_ARG(0)`, and its values are an equation
of the output position and `INT_ARG(2)` (`ARG_PARAM`, P2). A signature used to need the variant-key input
(`variantKeyInput`), so no zero-input row could carry a body, and a dummy operand would describe a call no caller
makes. Decision:

- A row with `numInputs == 0` may declare signatures with an empty input list, and only such a row may
  (`validateGeneratedSignature`). Each states its output mask (`ANY_IN_MASK`) and computes in that output's own
  storage class: `NATIVE_FLOAT` over float outputs, `INTEGRAL` over integral ones.
- Output 0's dtype keys the variant. Two zero-input variants overlap where their output masks do
  (`signaturesOverlap`), `signatureCovers` matches a call with no tensor on its output alone, and the body's value
  storage is the output's (`admitKernelExpr`).
- The signatures cover every output type native's `DECLARE_TYPES` admits. tri's are `ALL_FLOATS` and `ALL_INTS`.
- A `CONSTANT_GENERATION` row with no value family but a body is a MAP over output 0's index space
  (`describeConstantGeneration`).
- The coverage sample wires no operand for such a row: `kernelCoverageProbeInputTypes` returns no phantom position.
  It binds `sampleDTypeArgumentCount` DArgs to the census dtype, because the row's dtype cell is output 0. That
  field was declared before but never consumed, so `sequence_mask` probed native's BOOL default in every cell.
- tri's diagonal is `LongType` end to end, from `NDArray::fillAsTriangular` to the CPU and CUDA kernels and
  `triu`/`triu_bp`, so a diagonal past int32 is exact. The body compares coordinates and `k` in INT64.
- `eye` called with no tensor (SameDiff `Eye(sd, rows, cols, dtype, batch)`) resolves to the same EYE row through
  `describeEyeContract`'s iArgs branch.

`TriEyeZeroInputLaneParityTest` holds both rows. The checks are: the row and its signatures; native tri against
the triangle, with diagonals of plus and minus (2^31 + 5); the reference lane; and every lane whose census admits
the cell, run on the zero-input SameDiff call. Each is bit-exact against native.

## Addendum 2026-11-28: a delegation lane's held storage view, and FLOAT32 scopes in an INTEGRAL walk

### Context

A HALF/BFLOAT16 fused chain that moves words runs as an INTEGRAL program on its storage words (ADR-0154 chain
words). It reinterprets words as values (BITCAST), and inside its i32 walk it holds FLOAT32 scopes: the comparisons,
the member arithmetic and the constants that decide which word moves. OpenVINO rejected ExprOp::BITCAST ("opset16 has
no bit-reinterpretation op") and declined every scope other than its compute element, so it would have declined a
cell it admits today in value form. That would be narrowing. The lane already holds a real reinterpretation:
StorageBitcastOp, behind OpenVinoRealConversionLane::bitcast and openVinoStorageRetype.

### Decision

- **A held storage view may carry a token no opset op carries.** OpenVINO maps ExprOp::BITCAST onto
  `openVinoStorageRetype` (`kexprBitcast`). That is StorageBitcastOp: an ov::OpExtension the lane registers, a
  reinterpretation of bits that runs no arithmetic, with a narrow-float or 8-byte result held StorageExact. It is
  the token's whole translation, so the vendor op list names it `dl4j_expr::StorageBitcast`. This is not a supplied
  kernel and not a lane-local formula: the view computes nothing, and the backend already applies it to
  storage-view operands (ADR-0141). A storage view still never names a token that an opset op carries.
  - In an INTEGRAL walk, an integer result of 8, 16 or 32 bits goes back onto the i32 carrier in its canonical form
    (`onCarrier`: INT16 sign-extended, UINT16 zero-extended, UINT32 bit-preserving), the form its consumers compute
    in. The emission records the target as it records a CONVERT's.
  - BITCAST's admission (`admitOpenVinoBitcast`) states the retype's refusals before anything is built, with the
    retype's reasons: a result in no known type, a side with no OpenVINO element, unequal storage widths, and BOOL on
    either side except BOOL into an integer. The retype's fourth refusal, a 16-bit integer Select producer, cannot be
    reached: laneSelect selects 16-bit integers on the carrier and hands on a Convert. It stays a build error.
- **A FLOAT32 scope of an INTEGRAL walk is admitted on its StorageExact proof, and only where that proof holds: a
  scope of HALF/BFLOAT16 storage words** (`openVinoFloat32ScopeOfIntegralWalk`, the one predicate admission and
  emission both ask).
  The proof:
  - the island holding an INTEGRAL dispatch compiles under inference_precision(f32) (`islandPrecisionsOf`,
    `islandPrecision`);
  - ConvertPrecision maps f32 to f32 there, so no f32 node of the scope is re-typed;
  - every HALF/BFLOAT16 value the scope hands to the integer walk is built by the lane's one conversion adapter,
    which holds it StorageExact, and StorageBitcastOp marks it too.
  The provenance rule:
  - (a) every operand the scope reads is a node of the scope, or a value that a HALF/BFLOAT16 word holds exactly:
    a HALF word's INT16 bits BITCAST and widened; a BFLOAT16 word shifted into the high half of a FLOAT32 pattern
    and BITCAST; a scope value rounded to HALF/BFLOAT16 and widened back; or a non-finite constant's FLOAT32
    pattern. Its constants are the row's FLOAT32 literals, which the value program emits at f32 in the same scope.
  - (b) every value of the scope leaves it as a T word, through a CONVERT into HALF/BFLOAT16 or as a word SELECT's
    condition. It is never an output.
  - Or (c), on its own: the scope is one comparison (CMP_LT/LE/GT/GE/EQ/NE) of two integers, each converted once
    to FLOAT32 (`openVinoFloatComparisonOfIntegers`). That is the integer signature of the compare scalars
    (neq/gt/gte/lt/lte_scalar), and it states native's own comparison. `neq_scalar.cpp:34` is
    `x->e<float>(0) != y->e<float>(0)`, and the same line holds in its four siblings. e<float> is
    `templatedGet<X, float>` (NDArray.hXX:5866): static_cast<float> of the integer, one round to nearest even per
    operand, and the comparison is made on those floats. The walk's CONVERT is INTEGER_TO_FLOAT, the same one
    rounding. The lane's `realOf` rounds once for every integer of 32 bits or fewer, including a UINT32 on the i32
    carrier (through its 16-bit halves). So the result is native's for every operand, whether or not that operand
    is exact at f32.
  - A position statement is never a scope.
  (a) and (b) describe the storage-word program of ADR-0154 chain words. Its scopes are the member bodies at
  T = float16/bfloat16, which native evaluates in float through T's operators.
  Inside a scope, two statements decline, each with a stated reason, because they would read the walk's INT16
  storage view, which the scope does not rescope:
  - STORAGE_ROUND. The storage-word program restates every member rounding as its two conversions, so none reaches a
    scope.
  - A sum under a contracting arithmetic policy. The lane registers SEPARATE, under which `admitFmaSum` reads no
    width, so sums are admitted under SEPARATE only.
  The scope is admitted and emitted as the FLOAT walk it is (`OvFloat32Scope`, like `OvPositionCarrierScope`).
- **Every other FLOAT32 scope of an i32 INTEGRAL walk stays declined, naming INC-5316b2c2fb35.** That covers the
  integer-storage float primitives (`composeIntegralFloatReturn`: EXP ... ATAN2, POW) and the INTEGRAL_AGGREGATE
  rows. The central integral float boundary tags FLOAT32, but native's integral
  p_* evaluate in DOUBLE (platformmath.h), so the two disagree once a result exceeds 2^24, and an INT32/UINT32
  operand above 2^24 is not exact at f32. Admitting those scopes would carry that defect onto this lane. This is no
  narrowing: OpenVINO declined them before. When INC-5316 widens the central scope to FLOAT64, they become DOUBLE
  scopes, and this lane's DOUBLE policy governs them. A DOUBLE scope is always declined, as before.
- A lane that can reinterpret bits widens; NOT_ADMITTED stays reserved for lanes that cannot (oneDNN Graph, NNAPI,
  ACL).

### Validation

- `FusedChainStorageWordLaneParityTest`: OpenVINO's HALF/BFLOAT16 cells execute the `:words` program and are raw-exact
  against native, ADD_NEG, ADD_RELU and LEAKY_RELU included (the sign flip's BitwiseXor and the word Select run on
  the carrier).
- `DelegationVendorOpListTest`: ExprOp:bitcast maps onto `dl4j_expr::StorageBitcast` and is no reject. Every other
  vendor op is an `ov::op` name.
