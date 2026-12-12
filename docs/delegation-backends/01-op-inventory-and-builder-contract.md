# Delegation backends developer reference: vendor op inventories and the unified builder contract

This file is detail for [ADR 0159](../../ADRs/0159%20-%20Delegation%20backends.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0159 | Delegation op inventory and unified backend builder contract | Proposed (2026-10-30). |

## Delegation op inventory and unified backend builder contract (ADR-0159)

**Former status:** Proposed (2026-10-30). Amended by ADR-0184 (2026-11-18). §3v (2026-11-09) adds
`ProgramRoute::TRANSLATE` and wires the `ORDER/1` sort family for MLX and StableHLO.

About 171 hand-written `PLATFORM_IMPL` files re-decode iArgs, re-choose operand order and repeat admission.
The decision: each vendor's inventory is its own op list, each entry is translated directly against a central
semantic region, and each vendor has one `DelegationBackend` declaration. Hand-written helpers are deleted per
backend and per family. Apart from the §3v route, region/lane pairs stay `DELEGATE`-only, on the four
`DELEGATION`-kind lanes.

### Removed from delegation (ADR-0184)

- Multi-op region mappings, native regions inside a delegation range, and all 0157 completions except
  `constant_outputs` (`completeConstantOutputs`, `DelegationCompletion.cpp`). Native edge fix-ups
  (`legacy_transform_edges.h`, `ActivationFixup.h`, every `fixupEdges*` and `*Fixup` call) are removed.
  No code edits a vendor result after the call.
- Cross-region epilogue claims: `claimEpilogue`, `admitEpilogue`, `consumeEpilogue`, `runWithEpilogue` and
  `epilogueProfile()` have no delegation caller. A `CONTRACT_EPILOGUE/1` region keeps its own epilogue.
- A primitive declines, before the vendor call, any call that touches the part of the domain where its kernel
  differs from native. The reason is a typed `capability()` reason (`platform/VendorDomainAdmission.h`).
  Native runs the whole op.
- Vendor rows: oneDNN eager ATTENTION/1 (`onednn.attention`, `OneDnnSdpaPrimitive`) and the
  `dot_product_attention_v2` composition, cuDNN CTC/1, ACL hardsigmoid, and MPS attention. `flash_attention`
  and `dot_product_attention_v2` run natively.

### 1. Region vocabulary and status (ADR-0159 Section 1)

Wired: `REDUCE/1`, `ELEMENTWISE/1`, `ELEMENTWISE_BINARY/1`, `CONTRACT/1`, `CONTRACT_EPILOGUE/1`,
`CONVOLUTION/1`, `POOL/1` (forward only; backward is gap G3), `NORM/1`, `LAYOUT/*/1`, `INDEX_READ/1`,
`PREFIX_SCAN/1`, `RESAMPLE/1`, `FILL/1`, `VIEW/*/1`, and `ORDER/1` (`OrderRegionMapping.h`, the former
`SORT/1`). `DENSE_RECURRENCE/1` and `SPATIAL_TRANSFORM/1` are landed. `ATTENTION/1` is projection only and
has no vendor row. `CTC/1` has no vendor row. `LINALG/1` has vendor rows for lu, cholesky and svd only; qr,
solve, inverse and the determinants run natively, and rocSOLVER is a documented gap.

#### G2 Gradient body (ADR-0159 G2)

Each `*_bp` activation is `grad ⊙ f'(x)`, classified from the row's derivative body by
`activationGradientMapping` (`ElementwiseBinaryRegion.h`).

### 2. Per-backend inventory (hand-written helpers left, by region)

| Backend | Files | Derived to central rows |
|---|---|---|
| oneDNN (CPU) | ~42 | REDUCE, POOL, ELEMENTWISE |
| cuDNN (CUDA) | 24 | relu, sigmoid, tanh, reduce |
| MIOpen (ZLUDA/AMD) | 7 | relu, relu6, sigmoid, tanh |
| ACL (ARM) | ~77 | relu, relu6, hardtanh, clip_by_value, lrelu, exp, tanh, reduce_sum/mean/prod |
| Accelerate (macOS) | 22 | max/min/norm1/norm2 reductions, activations |
| MPS (macOS) | 3 | none stated |

Accelerate's activation, norm, softmax, scan and concat/pad/tile rows are removed, since each would chain
vendor calls or finish natively. The regions cover all 171 files.

### 3. The unified backend builder contract (ADR-0159 Section 3)

A `DelegationBackend` supplies declarative tables and executors that see only resolved calls. No member
decodes iArgs or names an op. Only the B2 table grows coverage, and every exclusion carries a reason.

- B1 identity: `samediff::Engine`, `DeviceProfile`.
- B2 mapping: `std::vector<ProgramApiMapping>` on route `DELEGATE`, built by the central region builders.
- B3 executor: one `DelegationMappedExecutor` per region family; the artifact is keyed by `call.fingerprint`.
- B4 operand rule in `capabilityRejection` (strides, NHWC/NCHW, alignment, index width). No silent narrowing.
- B8 work floor per family in `capabilityRejection`.

#### B5 Runtime needs (ADR-0159 B5)

`DelegationRuntimeNeeds` (ADR-0155 §5) carries the handle, stream, host-synchronous flag, and capture-safe
algorithm and workspace.

#### B6 Epilogue profile (ADR-0159 B6)

`EpilogueConsumerProfile` applies to `CONTRACT_EPILOGUE/1` rows only. The region's own bias and activation
run inside one vendor call. `registerDelegationBackend` rejects a profile on any other row, and a
`CONTRACT_EPILOGUE/1` row without one.

#### B7 Graph-partition profile (ADR-0159 B7)

The compiled DELEGATION lanes (`OneDnnGraphKernelExprLane`, `OpenVinoKernelExprLane`, `AclKernelExprLane`,
`NnapiKernelExprLane`) resolve the same B2 table for batched DSP-segment fusion.

#### B9 Numerics declaration (ADR-0159 B9)

Declared by `ProgramApiMapping::approximateTranscendental`, `EpilogueConsumerProfile::relaxedNumerics` and
`MatmulContractionBound`. Admission requires bit-exact results unless central permission allows otherwise.

Central pieces (no backend writes these): C1 region projection (`dispatchProgramMetadata`,
`RowDispatch.cpp`); C2 `resolveProgramRegionMapping`; C3 admission order identity, contract, pattern, operand,
capability, floor, build/run (`DerivedDelegationHelper::resolve`); C4 `registerDerivedDelegationHelpers`,
`DerivedDelegationLegacyHelper`, `DeferredHelperPhase`; C5 `applyDelegationCompletions` (constant fill only),
`delegationDomainRejection` and `vendordomain`, with no vendor result edited afterwards; C6
`regionEpilogueRejection` and `requireRegionEpilogueApplied`, which throws on fewer applied members; C7
artifacts plan-slot-owned under DSP, otherwise a bounded per-thread cache; C8 `derivedDelegationCensus` and
`Derived*DelegationParityTest` against `allowHelpers(false)`.

### 3a. The backend builder is composed, never hand-written per op (ADR-0159 Section 3a)

A `DelegatedOp` is a central `ProgramApiMapping` plus one `VendorPrimitive` per primitive kind, with
`OperandBinding` and `ParamBinding` lists. Shared `OperandAdapter`s provide `admit` (pure, folded into
`capabilityRejection`), `adapt`, and `commit` (outputs only). A `VendorPrimitive` exposes `capability`
(vendor-wide limits, never op names), `build` (cached by `call.fingerprint`) and `run`. One
`BoundDelegationExecutor` serves every backend, and `registerDelegationBackend(engine, device, ops)` replaces
each vendor's boilerplate. An algorithm choice is a literal `ParamBinding`. Adding an op is one row.

`CONTRACT/1` and `CONTRACT_EPILOGUE/1` operands are folded to `[b, rows, cols]` as `contract_presentation`
before any backend binding. A partial batch broadcast or interleaved axes still declines.

`eagerContractEpilogueMappings(..., profile)` derives one mapping per fused family. `decodeContractEpilogue`
reads the region's epilogue, and capability rejects unless the profile admits every member. A residual
operand is rejected. No delegation code calls `claimEpilogue`, `admitEpilogue` or `consumeEpilogue`.
`FusionPass` still records the offer (`graph/impl/FusionPass.cpp`). The native claimants are cuBLASLt
(`helpers/cuda/MmulHelper.cu`) and the Vulkan GEMM (`helpers/vulkan/MmulHelper.cpp`).

### 3b. Centralized adapter primitives (ADR-0159 Section 3b)

These are implemented and verified in `graph/kernelspec/DelegationBackend.h` and `impl/DelegationBackend.cpp`.
Every backend calls them. ACL and Accelerate were hand-reviewed only.

- `decodeOfferedActivation(call, EpilogueDescriptor&, rejection)`: the one decode of ELEMENTWISE/1's
  passed-through attributes, including `clamp_bound_inputs`, which the MIOpen and ACL copies omitted.
- `callAttribute(call, name)`: the only resolved-call attribute lookup.
- `epilogueCacheKey(const DelegatedEpilogue&)`: the one artifact-cache suffix for a region's own epilogue.
- `valueBakedDeviceResidentRejection(call, inputs)`: runs centrally before any `capability()`. A value-baked
  operand whose host copy is stale (`hostCurrentValues`) declines with no sync.
- `decodeContractPresentation(call, ContractPresentationFold&)`: reads each operand's `{batch, rows, cols}`
  fold.

#### Item 4 (trusted-domain predicates)

Superseded by ADR-0184. The `ActivationFixup.h` dispatchers and `*FixupDomain` tables are deleted. Pre-call
admissions replace them: `forwardDomainRejection`, `backwardDomainRejection` and `aclDomainRejection`, over
`vendordomain::unaryRejection`, `pairRejection`, `expTrusted`, `sigmoidTailTrusted` and
`zeroOrNormalFinite`. An out-of-domain call declines with a typed `domainRejection` reason.

#### Items 5, 7 and 8

Item 5: `scanRegionMapping` and `fillRegionMapping` live in `graph/kernelspec/ScanFillRegionMapping.h`.
Items 7 and 8: `decodeWindowPoolKind(int excludePad, bool regionForwardOnly) -> WindowPoolKind{average,
backward}` replaces every entry-name pooling branch. `aclKindOfExpansion(ConvolutionExpansion) ->
ConvKind{PLAIN, DEPTHWISE, DECONV, OTHER}` replaces `aclConvEntryIs`.

#### Item 10 (ACL activations)

The pinned ACL is v25.04 (`setup_armcompute()`). Its `ActivationFunction` has `SWISH` and `GELU` but no
`HARD_SIGMOID`.

- `acl_activation_silu` is `SWISH(a=1)`. `acl_activation_gelu` is `GELU_SIGMOID` computed as `SWISH(a=1.702)`,
  not the erf-form `GELU` enumerator. Both decline outside the `sigmoidTailTrusted` bounds (-87 for SILU,
  -51 for GELU).
- `acl_activation_swish` uses `SWISH` with runtime `a=activationAlpha`. `acl_prelu`, `acl_biasadd` and
  `acl_select` (`AclSelectPrimitive`) are rows. Hardsigmoid has no row and runs natively.
- Deleted: seven ACL wrapper files (`silu.cpp`, `hardsigmoid.cpp`, `prelu.cpp`, `bias_add.cpp`, `where.cpp`,
  `swish.cpp`, `gelu.cpp`), `claimArmConvolutionEpilogue` and `armEpilogueActivationInfo`.

**Implementation state:** The §3b items are implemented and verified. ACL and Accelerate are hand-reviewed
only, and Accelerate's LINALG rows are UNVERIFIED-ON-HOST.
**Open work:** backward conv and pool directions (gap G3); rocSOLVER LINALG (documented gap); MIOpen rows
unverified on AMD.
**Rejected alternatives:** cross-region epilogue claims; post-call vendor-result edits; multi-op region
mappings in delegation; a vendor downstream-epilogue claim (gap G4); cuDNN CTC/1 with a native softmax
completion; ACL hardsigmoid as two chained calls; ACL's erf-form `GELU` enumerator for `gelu`.

### 3b-E. DENSE_RECURRENCE/1 central projection (ADR-0159 Section 3b)

`dispatchProgramMetadata` in `RowDispatch.cpp` had no `DENSE_RECURRENCE` case, so no classified row
reached a DELEGATE mapping. The case follows CONVOLUTION/POOL and adds seven pass-through attributes
(operand/output roles, activation ids and parameters, clip, flags, layout), read by
`decodeDenseRecurrenceRegion`.

#### Variadic operand arity (ADR-0159 G6)

Optional operands and results (`cI`, `Wp`, `bRc`, `seqLen`, `hL`, `cL`) are each absent per call. The
mapping sets `variadicOperands` and `variadicResults`, uses `-1` for absent roles, and projects no fixed
`input_storage_0`/`output_storage_0`.

Admission rule: the shared contract must not decline on `hasSeqLen`; each vendor's `capability()` decides
(oneDNN LSTM and GRU decline `seqLenInput >= 0`, lstmLayer `clipValue != 0.0`, GRU `clipValue >= 0.0`).

### 3c. oneDNN convolution rows were dead; hand files deleted

`registerDerivedDelegationHelpers` marks a row `HAND_WRITTEN` when any hand helper exists for its (op,
engine) pair, so one leftover file shadows every dtype combination. `conv2d.cpp`, `conv3d.cpp`,
`depthwiseConv2d.cpp`, `deconv2d.cpp`, `deconv3d.cpp` and `deconv2d_tf.cpp` are deleted. `conv3dnew` and
`depthwise_conv2d` resolve through the same rank-agnostic rows. Convolution rows carry no epilogue, because
`DelegatedOp::epilogue` exists only on `CONTRACT_EPILOGUE/1` rows.

`xw_plus_b` forward is served by its existing `MATMUL` row. `xw_plus_b_bp`, `selu` and `selu_bp` have no row
and run natively: a delegation row is one vendor op, and dnnl has no selu algorithm.

`erf`/`erfc` run on `OneDnnVmlErfPrimitive` (Intel MKL VML, behind `HAVE_MKL_VML`). Constant-exponent powers
classify as `ExprOp::POW` with an `exponent` (2.0, 3.0, -1.0, -0.5). Square and cube use
`kernelspec::integerPowMultiplySteps` (1 and 2 `binary_mul` steps), guarded by `repeatedProductDomainRejection`:
x and every partial product must be zero or normal and finite.

cuDNN matmul is a `CONTRACT/1` row on the backend graph API: FLOAT32; HALF when `cudnnMatmulComputesHalf()`;
BFLOAT16 when `cudnnMatmulComputesBfloat16(deviceId)` holds (sm_80+). REDUCE/1 adds MAX/MIN.

### 3d. cuDNN SILU row and Accelerate shadow cleanup

cuDNN `silu` ran `CUDNN_ACTIVATION_SWISH` without the `approximateTranscendental` permission its sibling
activations declare; it is now a SILU row set (HALF, FLOAT32, DOUBLE) that declares the permission. The
Accelerate `fill` and `transcendental.cpp`/`trigonometric.cpp` hand pairs are deleted because they shadowed
derived rows (`FILL/1`, and the 15 approximate UNARY_MATH rows).

### 3e. LAYOUT/1 and RESAMPLE/1 region-mapping builders; the dense-operand admission rule (ADR-0159 Section 3e)

oneDNN `reorder` silently mis-materializes a non-contiguous permuted view: the SmolDocling patch-embedding
permute `[768,3,16,16] -> [16,16,3,768]` gave 0.00411987 where the correct value is 0.01147461.
`denseInDeclaredOrder()` (`DelegationBackend.h`) declines a non-C-or-F-contiguous operand centrally.
PERMUTE and TRANSPOSE never call oneDNN reorder. SQUEEZE, FLATTEN and FLATTEN_2D keep the C-order-only
`denseRowMajorPair` check, since C-or-F widening would copy elements in the wrong order.

- `LayoutRegionMapping.h`/`.cpp` builds `LAYOUT/1` mappings for fixed-arity sub-kinds only (PERMUTE, TRANSPOSE,
  SQUEEZE, FLATTEN, FLATTEN_2D). CONCAT and SPLIT/SPLIT_V/UNSTACK are excluded (G6).
- `ResampleRegionMapping.h`/`.cpp` mirrors the WINDOW non-pooling attributes of `RowDispatch.cpp` verbatim.
- `IndexReadRegionMapping.h` (INDEX_READ/1) is not started. It opens only where a vendor consumes it (ACL
  `NEGather`, MPS gather); oneDNN Graph has no gather primitive.
- `oneDnnLayoutPrimitive()` is a behavior-preserving port; `transpose.cpp`, `reshape.cpp`, `concat.cpp` and
  `split.cpp` are deleted, so nine ops derive. RESHAPE and EXPAND_DIMS have no row (they never admitted a call).

**Implementation state:** Done: lstmLayer and gru as derived `VendorPrimitive` classes (oneDNN, cuDNN, MIOpen),
the conv hand files, `xw_plus_b`, erf/erfc, square/cube/reciprocal, cuDNN matmul/reduce/silu, the oneDNN LAYOUT
port. Partial: `RowDispatch.cpp` has no LAYOUT/1 case, so end-to-end LAYOUT/1 resolution is unconfirmed. No full
native build is recorded.

**Open work:** Elman RNN (`static_rnn`/`dynamic_rnn`) is in scope, not deferred: add a fourth
`DenseRecurrenceOpKind` and `describeElmanRnn`, add `DenseRecurrenceExpansion::ELMAN_RNN` to `KernelSpec.h` in
one batched header edit, then the row, native-slot wiring, DSP classification and op-local `addTraits()`. Also
open: the LAYOUT/1 dispatch case; cuDNN depthwise and deconv rows (`depthMultiplier != 0` is declined); the MIOpen
asymmetric-pad adapter; MIOpen `log_softmax_bp` (no confirmed `NORM/1` operand order); Accelerate
max/min/clipbyvalue and conv window rows (blocked per `accelerateOps.cpp`); the first caller of
`denseInDeclaredOrder()`.

**Rejected alternatives:** declining the recurrent contract on `hasSeqLen`; deferring Elman RNN for lack of a
`KernelSpec` row; `DelegatedComposition` for `xw_plus_b_bp`; an `eltwise_elu` plus `eltwise_linear` chain for
SELU; `eltwise_pow(beta=-0.5)` or sqrt-then-pow for RSqrt (no row: `pow(-0, -0.5)` gives +inf where native gives
-inf); post-call fixups; widening `denseRowMajorPair` to C-or-F; Accelerate rows for activations other than
RELU/CLAMP/TANH and for gradients, softmax, layer_norm and batchnorm (ADR-0184).

### 3e-2. LAYOUT/1 dispatch and oneDNN layout rows (ADR-0159 Section 3e)

- `dispatchProgramMetadata` (`RowDispatch.cpp`) must have a `case RowProgramKind::LAYOUT:`; without it every
  LAYOUT/1 row was dead. The case projects `expansion` and exactly one sub-kind attribute. A blanket attribute
  set is forbidden (an unconsumed attribute makes its mapping unmatchable).
- The `input_storage_0` constraint is `{stored, QuantFormat::NONE}`; a 1-element form never matched.
- `reorder_concat`, `reorder_split`, `reorder_split_v` and `reorder_unstack` stay dormant under the
  HAND_WRITTEN census until `concat.cpp` and `split.cpp` are deleted.
- `resampling_nearest` (`OneDnnResamplePrimitive`) is the only oneDNN resize row. BILINEAR is out of scope
  (the op computes in DOUBLE, oneDNN linear resampling in f32; ADR-0134). NEAREST `RESAMPLE/1` calls carry
  `nearest_index_rule` (`half_pixel_floor/1` when the op's index equals
  `floor((2y + 1) * in / (2 * out))` on both axes, else `op_rule/1`).

### G6. Variadic operands and results (ADR-0159 G6)

- `ProgramApiMapping` gains `variadicOperands` and `variadicResults` (default false). A variadic side binds
  every actual entry in call order from one uniform `OperandBinding`. CONCAT takes up to 3072 inputs.

### 3f. Shared adapters `windowPadAdapter()` and `denseWeights(bool grouped)`

- `windowPadAdapter()` bakes a trailing pad remainder (`padsEnd` > `padsBegin`) into a dense scratch copy;
  CAUSAL (`padsBegin > padsEnd`) is declined.
- `denseWeights()` bakes a weight permutation into a read-only dense copy; `gradW` outputs are not covered.
- cuDNN binds both and declines CAUSAL and non-canonical `gradW`; MIOpen binds `windowPadAdapter()` only.

### 3g. Deconvolution and depthwise rows (G19)

- cuDNN `runDeconvForward`/`runDeconvBackward` (gradI, gradW, gradB as three calls) are registered in
  `cudnnDeconvolutionRows()`; `deconv2d.cu` was deleted because its `PLATFORM_IMPL` shadowed the row.
- MIOpen deconvolution (rank 2 only) reuses the `miopenConvolutionForwardNd`/`BackwardNd` wrappers; a biased
  forward call is declined.
- `miopenDepthwiseConvolutionRows()` was never added to `miopenDelegationOps()`, so its rows were dead until fixed.

### G12. MPS conv2d and finite inputs (ADR-0159 G12)

- Supersedes the pre-call finiteness decline (`vendorOperandsAllFinite`) and the in-graph
  `mpsAllFiniteFlag`/`mpsFlagSet` reductions, which existed because MPSGraph documents no fast-math control.
  A 2026-11-28 ruling, "All vendor ops should be implemented as the vendor op", deleted both; every admitted
  call keeps its MPSGraph result.
- Declared vendor edge: native non-finite stays non-finite on MPS; finite on both is within the contraction
  bound (ADR-0184 decision 5); native-finite may be non-finite on MPS only with a non-finite operand. NaN from
  finite operands is a vendor defect.
- `MpsDerivedDelegationParityTest` `conv2dNonFiniteOperandRunsOnTheVendorUnderItsDeclaredEdge` asserts this.
- `VendorPickContract::exactOnlyForFiniteInputs` is the trait for finite-input-only vendors; the source does
  not state which use it now.

### 3g. Accelerate `maximum` and `minimum` declined at the row

- The `PLATFORM_CHECK`s for `maximum`/`minimum` return false: native `sd_max`/`sd_min` let the second operand
  win on NaN, and Apple documents no NaN rule for `vDSP_vmax`/`vDSP_vmin`.
- `clipbyvalue` stays enabled (scalar bound; NaN passes through identically). `comparison.cpp` is
  UNVERIFIED-ON-HOST.

**Implementation state:** all items above are in the tree; cuDNN and deconvolution rows are not GPU-tested.

**Open work:** final cpu/cuda `check_syntax` and Java compile verdicts not recorded;
`CudnnDerivedDelegationParityTest` pending; `comparison.cpp` needs macOS.

**Rejected alternatives:** a blanket LAYOUT attribute set; a zero-extent exception in
`denseInDeclaredOrder()`; a single-transform oneDNN NEAREST row; a oneDNN BILINEAR row;
`NDArray::applyBroadcast` bias after the vendor call; `vDSP_vmax`/`vDSP_vmin` for maximum/minimum.

### 3h. Window padding for CAUSAL and bias binding

- `WindowRegion::windowPadBase` (`RowDispatch.h`) is `min(padsBegin, padsEnd)`. The data operand is zero-extended
  by `windowPadFrontExtra` and `windowPadTrailingExtra`, so `windowPadAdapter()` admits CAUSAL.
- A biased convolution is two vendor calls. The cuDNN, MIOpen and MPS `capability()` checks decline it, and the
  native op computes it.
- `kernelspec::matmulBiasBindable` (`MatmulEpilogueBinding.h`) requires rank 1, the reference dtype, the channel
  length and a unit-stride last axis.

### 3h. Fixup removal, MIOpen convolution rows, finite-input admission

- A vendor result is never recomputed natively, so `ActivationFixup.h` and `legacy_transform_edges.h` are gone.
  A pre-call admission declines the whole call instead (`onednnPrimitives.cpp`, `acceleratePrimitives.cpp`;
  shared helpers in `platform/VendorDomainAdmission.h`).
- MIOpen `conv2d.cpp` and `conv3d.cpp` were deleted. A surviving hand `PLATFORM_IMPL` or `PLATFORM_CHECK` blocks
  the central `miopenConvolutionRows()` from registering.
- A call is delegated only when provably finite (`FusionHazards.h::vendorPickAdmittedForFiniteInputs`). A row must
  not be declined unconditionally.

### 3i. Ordered-pick rows: vendors state the contract, the core proves and decides

- "All inputs finite" does not cover the signed-zero tie. Native `sd_max` and `sd_min` return the second operand on
  a NaN and on a +0/-0 tie.
- `vendordomain::hostVendorPickRejection` (`VendorDomainAdmission.h`) only declines, using
  `vendorOperandsAllFinite`, `vendorOperandNeverNaN` and `vendorOperandNeverZero`. The final decision is
  `orderedPickBindingRejection` (`FusionHazards.cpp`).
- Accelerate `vdsp_max` and `vdsp_min` are derived rows, and their hand pairs are deleted, because
  `registerHelper` throws on a hand-plus-derived pair. ACL `acl_minimum` and `acl_maximum` route through
  `hostVendorPickRejection`.
- MPS conv2d has no post-start native recompute. Its `capability()` declines non-finite operands.

### 3j. sconv2d composition, removed (ADR-0159 Section 3j)

Superseded by ADR-0184: one row is one vendor op, and a delegation lane composes nothing. A depthwise stage
followed by a pointwise stage is two vendor ops. `buildSconv2dComposition`, `DelegatedComposition.h`/`.cpp` and
`registerDelegatedCompositions` no longer exist, and `platform/cudnn/sconv2d.cu` is deleted. `sconv2d` runs the
native body on every backend.

### 3k. Replay-safety gate for value-read inputs; DENSE_RECURRENCE rows (ADR-0159 §3k)

- Each input has a value-read fact (`"broadcast"`, `"clamp_bound_inputs"`, `"value_baked_inputs"`) and a stable
  fact (`"value_stable_inputs"`). Resolution forwards both, since an unprojected attribute broke every activation row.
- `VendorPrimitive::replaysWithoutHostRerun()` is the one declaration. `valueBakedReplayRejection` declines a
  replaying vendor whose value-read input is not stable. cuDNN and MIOpen replay only under capture
  (`vendorCaptureActive`).
- DENSE_RECURRENCE/1 carries `dataFormat` and `directionMode`. `denseRecurrenceReason` declines seqLen, non-TNS and
  non-FORWARD, because seqLen there computed unmasked results.
- `DenseRecurrenceNativeGates` and `DenseRecurrenceGateLayout` (`DenseRecurrenceRegionMapping.h`) replace
  per-vendor gate packing. The pack functions throw when a layout cannot hold the native hidden biases.
- MIOpen declines zero-length samples, and samples shorter than sL when per-step `y` is returned. Nothing is
  cleared after the vendor call.
- `DELEGATION_API_NOT_ENUMERATED`, `DELEGATION_VALUE_GATE_SELF_CHECK`, `DELEGATION_ROW_SHADOWED_BY_HAND_HELPER`
  and `DELEGATION_ROW_SAMPLE_DECLINED` are catalog issues that make `kernelspec_gate` fail.
- `contractOutputArity` reads output counts from the op's decode, never from a shape function, which may sync
  the host.

**Implementation state:** Implemented in source. The Elman rows (`CudnnElmanRnnPrimitive`,
`MiopenElmanRnnPrimitive`) replace the hand `static_rnn`/`dynamic_rnn` paths. The MIOpen RNN rows and the Apple
and ARM units (`accelerateUtils.cpp`, `acceleratePrimitives.cpp`, `comparison.cpp`, `aclPrimitives.cpp`,
`mps_conv.mm`) are UNVERIFIED-ON-HOST.

**Open work:** MIOpen RNN parity on AMD hardware (LSTM, GRU, Elman). The source does not confirm that MIOpen GRU
uses cuDNN's linear-before-reset form. An Elman step in the shared DenseRecurrence template. oneDNN LSTM HALF and
u8 rows (the mapping is FLOAT32-only). ACL split, unstack and concat shadows (§3l).

**Rejected alternatives:** A `DelegatedComposition` for sconv2d. A native recompute or a post-call edit of a vendor
result, including memset or memcpy of hFinal. An unconditional `PLATFORM_CHECK` false. A shape-function call for
output arity. `SD_INLINE` for the `FusionHazards.h` helper.

### 3l. ACL LAYOUT rows and one MLIR registry
- ACL concat and split are LAYOUT rows (`acl.layout`, `AclLayoutPrimitive`), FLOAT32 per operand.
  Hand `armcompute/concat.cpp` and `split.cpp` stay until ARM parity is green.
- Every libnd4j `MLIRContext` is created over `graph/MlirContextSetup.h`. Root cause: the TTIR inliner ran
  after llvm dialect load, with no llvm inliner interface, so the JVM aborted.

### 3m. A call's output arity comes from its op's contract
- `contractOutputArity` asks the op's contract, never array state. A CONVOLUTION row's
  `describeConvolutionBindings` raises the arity to cover every bound output role.
- A fast-path output list that mismatches the arity throws; it is never resolved with `max()`. An op with a
  runtime output count and no contract is declined.

**Amendment (ADR-0184, 2026-11-19):** Accelerate elu_bp, selu_bp, softplus_bp and softsign_bp rows are
removed; native runs them. Supersedes: the G2 rows below.

### Accelerate ACTIVATION_GRADIENT rows (ADR-0159 G2)
Superseded by the amendment above.

### 3n. Index reductions through the REDUCE region (ADR-0159 §3n)
#### Index-reduce rows (ADR-0159 G16)
- argmax/argmin are `indexReduceRegionMapping` rows on cuDNN, MIOpen, ACL and Accelerate.
- ACL and Accelerate state tie FIRST, no NaN rule; NaN is discharged per call by
  `vendordomain::vendorOperandNeverNaN`. cuDNN and MIOpen leave both UNPROVEN and decline.
- `delegateUniform` throws on a mapping that pins an output storage type no operand has.

#### Library-semantics probes (ADR-0159 §3n)
- `LibrarySemanticsProbe` runs each library's production launch on tie and NaN slices, once per process.
  Verdicts go to `kernelSpecCatalogReport()`.
- PROMOTE: declare the measured rule for the measured `CUDNN_VERSION` range. CONTRADICTED: a declared rule is
  false. Promotion needs every trial to agree.

### 3o. Hand-written vendor helpers: the census (ADR-0159 §3o)
- A composition of several vendor calls for one op is not a row, so the op runs natively. A vendor result is
  never edited by native code. A hand `PLATFORM_IMPL` makes the derived row skip.
- Retired, native runs: oneDNN `gruCell`, `mergeadd`, `xw_plus_b_bp`; cuDNN `sconv2d`, `ctc_loss`; ACL
  `l2_normalize`; Accelerate `softmax_bp`, `lrelu`, `layer_norm`, `batchnorm`.
- Converted: cuDNN `deconv3d`, `lrn_bp`, `static_rnn`/`dynamic_rnn`; oneDNN `batched_gemm`; Accelerate
  `lu`/`cholesky`/`svd`, `clipbyvalue`; ACL `xw_plus_b`; MPS `conv2d`. ACL, Accelerate and MPS rows are
  UNVERIFIED-ON-HOST.

#### Batched GEMM rows (ADR-0159 G5)
- Batched-GEMM primitives (oneDNN, Accelerate, MPS) run `CONTRACT_LIST/1` MatMulList rows and decline
  alpha == 0. MPS has no HALF row: its f16 accumulator is undocumented.

#### cuDNN deconv3d rank scoping (ADR-0159 B6)
- `cudnnDeconvolutionRows` registers the DECONV tuples at spatial rank 3; the rank-2 scoping in
  `capability()` is removed.

### 3q. B7 unification (ADR-0159 §3q)
#### Shared graph-partition helpers (ADR-0159 B7)
- Shared headers `DelegationBackendMappings.h`, `AttentionVendorProfile.h`, `StaticViewRegion.h` and
  `NativeRegionStaging.h` replace duplicated lane code.
- Not applied: oneDNN Graph's POOL/CONVOLUTION/CONTRACT rows use the Graph op-kind ABI; forcing them onto
  eager rows loses AvgPool rank/dilation pinning.

**Implementation state:** census conversions, probes and shared helpers are in the tree. ACL, Accelerate and
MPS rows are UNVERIFIED-ON-HOST. check_syntax passes on cuda-cudnn, zluda-miopen and cpu; parity runs pending.

**Open work:** graph-lane coverage for POOL, CONVOLUTION, NORM, LAYOUT, FILL and RESAMPLE; fusion proof tests
(closed in §3r); ACL gather-family and reduce_max/min rows; removing `armcompute` concat/split needs a green
ARM parity run.

**Rejected alternatives:** one `dnnl::sum` for mergeadd; chaining vendor calls for sconv2d or ctc_loss; native
edits of vendor results; one row shared by oneDNN Graph and eager window tuples.

### Staging merge and MaxPool row sharing (ADR-0159 B7)

`NativeRegionStaging` owns the dense-C-or-copy decision; `isDenseCOrderOperand` is its only predicate, called by the NNAPI, MLX and ACL dense paths. Three mechanisms stay separate by design:
- NNAPI driver padding needs a padding field that `NativeSlotRegionOperand` lacks; no other lane needs one.
- OpenVINO permuted zero-copy binds any descending-stride order; a dense-C-only primitive would delete it.
- ACL `copyAclTensorBytes` snapshots source bytes on destination overlap; a scratch writeback never overlaps.

The graph partition reuses the eager oneDNN `MaxPool`/`MaxPoolBackward` rows (`onednn.window`). Any other row must carry `kGraphPartitionRowDivergesBit`.

**Implementation state:** implemented; fusion-proof tests added (ReLU NaN semantics, staging byte-exactness, MaxPool row equivalence).
**Rejected alternatives:** a padding field on `NativeSlotRegionOperand`; folding OpenVINO into the dense-C primitive.

### LINALG/1 and CTC/1 contracts (ADR-0159 Section 3p)

Both follow the `NormContract` pattern: one header states native semantics, and every vendor is admitted against it. CTC is connectionist temporal classification.

- LINALG/1 (`kernelspec/LinalgContract.h`): LU, CHOLESKY, QR, SVD, SOLVE, INVERSE, DETERMINANT, LOG_ABS_DETERMINANT. HALF and BFLOAT16 compute in FLOAT32. A dense C-order matrix read by a column-major library is Aᵀ; all vendors convert pivots with `pivotSwapsToPermutation`.
- Singularity is encoded in data, never in a host status, because a host status needs a device-to-host copy that graph capture forbids. `lu` continues LAPACK-style past a zero pivot; `matrix_inverse` NaN-fills only the singular matrix. Previously `lu` threw.
- CTC/1 (`kernelspec/CtcContract.h`): LOSS, LOSS_GRAD, BEAM_SEARCH, GREEDY_DECODE. `normalizeCtcBlankIndex` keeps an index in [0, K) and maps any other value, -1 included, to K-1. Empty samples give loss -inf and zero gradient; gradient frames past the input length are zero.
- cuDNN CTC is retired by ADR-0184: cuDNN applies its own softmax and fixes blank = 0, and correcting that afterwards edits a vendor result, which ADR-0184 forbids. `ctc_loss` and `ctc_loss_grad` run natively.
- MIOpen CTC is a gap: `miopenCTCLoss` reads labels on the host through a blocking copy.

**Implementation state:** cuSOLVER rows (`platform/cusolver/cusolverOps.cu`) for lu, cholesky and svd; Accelerate lu, cholesky and svd rows, UNVERIFIED-ON-HOST. qr, solve, inverse and determinant have no vendor row.
**Open work:** rocSOLVER/hipSOLVER rows (ZLUDA's matrix_inverse and cholesky still throw); a MIOpen CTC entry on device memory.
**Rejected alternatives:** a post-call softmax completion on cuDNN CTC (ruled out by ADR-0184).

### 3u. lrn_bp as NORM/1 and affine_grid/grid_sample as SPATIAL_TRANSFORM/1

- `lrn_bp` is `NormExpansion::LRN_BP` on `NormRegionKind::LOCAL_RESPONSE_BP`, with FLOAT32 compute for HALF and BFLOAT16 storage. cuDNN, oneDNN and MIOpen register rows; each declines asymmetric windows, a gradI sharing storage with an input, and anything but rank 4 with equal shapes.
- `SpatialTransformerKind` {NONE, AFFINE_GRID, GRID_SAMPLE} is stated only by DATA_MOVEMENT rows. The cuDNN primitive declines alignCorners = 0, non-zero mode or padding, 3-D forms and grid extents of 1.
- The hand `PLATFORM_IMPL`/`PLATFORM_CHECK` pair for lrn_bp and the orphan `DECLARE_PLATFORM` lines in `cudnnUtils.h` are deleted.

**Implementation state:** implemented; check_syntax passes, runtime pending.

### TERNARY_SELECT/1, G18 part 1 (ADR-0159 G18)

`TernarySelectRegion.h` declares z = truth(c) ? x : y over three distinct operands; only the condition is read by raw truthiness. oneDNN `binary_select` serves FULL placements in FLOAT32, BFLOAT16 and HALF.

#### Native contraction is build-dependent (ADR-0159 §3o)

GCC's default `-ffp-contract=fast` (with avx2/avx512 `-mfma`) and nvcc's `--fmad=true` fuse `a*b + c`; the reference lane pins `-ffp-contract=off`. Lanes emit explicitly rounded instructions via `NativeFmaPolicy`. This is a project-wide numerics decision, not a per-op fix.

**Rejected alternatives:** oneDNN squared difference as `binary_sub` plus `eltwise_square` (two calls, different HALF/BF16 rounding).
**Open work:** the project-wide contraction decision.

### Constraint attributes and scalar-bound defaults (ADR-0159 §3q)

Constraints reach the call; projections stay the lane ABI. `ResolvedProgramCall::constraints` carries every matched constraint, while `ResolvedProgramCall::attributes` stays exactly the projected list read as the vendor ABI. Accessors read attributes first, then constraints. A constraint name is never also projected.

`DELEGATION_CALL_ATTRIBUTE_UNPROVIDED` audits declared `VendorPrimitive::attributeReads` at registration. `DELEGATION_ROW_SAMPLE_UNRESOLVED` flags rows whose sample never reaches a served program. `CONTRACT_EPILOGUE/1` with no `epilogue_family` is rejected.

#### Scalar-bound defaults and axpy (ADR-0159 G18)

`KernelSpec::scalarBoundInputDefaults` parallels `scalarBoundInputs`; NaN means required. A missing bound takes its tArg, else its default. The `axpy` row computes `in2 * in1 + in0`, matching `params[0] * d1 + d2`, with no new ExprOp.

**Open work:** remaining attribute declarations (Accelerate, ACL, MPS matmul, DENSE_RECURRENCE, operand adapters). The source marks the `ElementwiseBody::IDIOM` classifier done in §3r.

### 3r. Batchnorm feature axes, idiom classifier and attribute reads

Batchnorm (`SUPPLIED_MOMENTS`): `NormRegion::axes` holds the reduced axes, not the channel axis,
so vendor batchnorm declined real layouts. `decodeNormRegion` derives `NormRegion::featureAxes`
once, as the complement of `axes` over the rank of `input_shape_0`, and fails closed when that
input is missing or every axis is reduced. oneDNN, cuDNN and MIOpen take channels from
`featureAxes`. ACL batchnorm is UNVERIFIED-ON-HOST.

`classifyBinaryIdiomBody` recognises exactly three shapes: `SQUARED_DIFFERENCE`, `PRELU` and `AXPY`.
An AXPY scale is declined when it is computed through the output or is not read as one element.
ACL `acl_prelu` admits only finite, sign-clear alphas, because `NEPReluLayer` differs from native
at ±0.

Every attribute read must be declared (`auditDelegatedAttributeReads`). DENSE_RECURRENCE is OPEN
and design only: its files are held by in-flight cuDNN RNN work. Its planned
`denseRecurrenceAttributeReads()` is the single list of seven pass-through names.

### 3s. ACL LAYOUT/1 sub-kinds

ACL LAYOUT/1 covers CONCAT, SPLIT, UNSTACK, PERMUTE/TRANSPOSE, RESHAPE, BROADCAST, TILE, STACK,
PAD, REVERSE and SLICE/STRIDED_SLICE. PAD declines a runtime `pad_value_input` and `pad_linear`;
REVERSE declines a runtime `axes_input`. The `check_syntax --backend android-tensor-g3` PASS is a
compile check, not an ARM parity run. The hand files for these ops are deleted; no other vendor
had pad, reverse or stack hand files.

### 3s. Remaining oneDNN hand helpers

oneDNN has no helper for `axpy`, `prelu`, `xw_plus_b_bp`, `mergeadd`, `squared_difference`,
`flash_attention` or `dot_product_attention_v2`. Each either chains vendor calls for one op or has
no vendor primitive, so all run natively. Supersedes: the oneDNN IDIOM AXPY and PRELU rows, the
composition rows for xw_plus_b and mergeadd, and the oneDNN attention rows (ADR-0184). `identity`
and `gruCell` are retired. `add` keeps one exact `binary_add` row. BF16/F16 `binary_add` and
`binary_mul` rows are not registered.

### 3t. ATTENTION/1 region (ADR-0159 Section 3t)

`projectAttentionRegion` projects `RowProgramKind::ATTENTION` from the shared `AttentionContract`
and never re-decodes the op. Facts common to every lane are declined once in `AttentionContract`:
query/value mask, dropout, INT8 KV and scale caches, and writes to any output but 0. The
projection declines in-place KV-cache writes and ONNX past-KV dual buffers. A backend row declines
the rest in its own `capability()`.

Supersedes: the oneDNN `sdpa` and `sdpa_causal_top_left` rows, the dot_product_attention_v2
composition and the oneDNN Graph attention row. oneDNN's primitive API has no attention operation,
so the Graph lane declines attention (`OneDnnGraphAttentionParityTest` pins the decline).
`mps_attention.mm` is deleted because MPSGraph composed one op from several nodes. cuDNN has no
SDPA row: the `cudnn_frontend` headers are absent.

**Implementation state:** Implemented: batchnorm `featureAxes`, the idiom classifier, ACL LAYOUT/1
rows (compile-checked only) and the shared ATTENTION/1 region. Removed by ADR-0184 and run
natively: the oneDNN attention, axpy, prelu, xw_plus_b_bp, mergeadd and squared_difference rows.
Design only: DENSE_RECURRENCE.

**Open work:** ARM parity run (`AclDerivedDelegationParityTest`) and on-host check of ACL
batchnorm; the attention registration-gate check (SHADOWED, ATTRIBUTE_UNPROVIDED,
SAMPLE_UNRESOLVED), open when the pass landed (the source does not state it closed); the
DENSE_RECURRENCE attribute list, blocked by the cuDNN RNN work.

**Rejected alternatives:** oneDNN attention and SDPA rows; a dot_product_attention_v2 composition
with an additive bias (its NORM/1 softmax returns NaN on a fully excluded row, native returns
zeros); a GRU-cell composition (needs a oneDNN sigmoid row whose numerics differ from native); a
hand sgemv helper for CPU decode (any fix belongs in the CONTRACT/1 row); BF16/F16 binary rows
without a rounding proof.

### 3w. Exact-widening contraction boundary adapter (ADR-0159 §3w)

1. `contractSatisfies` (`KernelLaneTables.h`) keeps exact equality, so HALF and BFLOAT16 contractions are declined when the vendor offers no narrow-float tuple. `contractServedByExactWidening(offered, requested)` also serves such a call from a wider vendor tuple when the operands convert exactly with at least one widening, neither operand is quantized, compute, accumulator, association, rounding and `fusedMultiplyAdd` match, and the accumulator is narrowed once through `ContractNarrowing::STORAGE_ROUND`.

2. Admission states the served boundary (for example `served_boundary = HALF via FLOAT exact widening`). A widened cell is never reported as a native-HALF tuple.

3. One central adapter: `resolveProgramRegionMapping` (`RowDispatch.cpp`) records `ResolvedProgramCall::widening`, and the eager path stages it in `resolveDelegationCall` (`DerivedDelegationHelper.cpp`). No vendor binds or reimplements it.

4. Storage-precision epilogue split: a CONTRACT_EPILOGUE/1 region whose epilogue carries `EPILOGUE_PRODUCT_STORED` or `EPILOGUE_STORAGE_ROUNDS`, with storage different from compute, runs the bare contraction on the vendor, narrows once, then applies its epilogue members at storage precision. This is a composition, not a fallback.

5. Scope: quantized operands, CONTRACT_LIST/1, variadic regions, and tuples whose compute, accumulator, association, rounding or FMA differ keep their own contracts.

6. The split serves every CONTRACT_EPILOGUE/1 region that no mapping serves as stated. A fused vendor epilogue is kept only when the mapping constrains `epilogue_numerics`. The bare CONTRACT/1 returns the accumulator, which is always staged.

7. The applier is native NDArray ops, stream-ordered, one implementation for host and device: alpha scale, beta * C, bias unless PRODUCT_STORED, `real.assign(acc)` as the one storage rounding, then `applyNativeActivation` (`VendorNativeFixup.h`). An unreachable residual throws; it is never declined.

8. Non-contraction regions widen only where `regionExactUnderWidening` proves bit-identity (forward and gradient RELU and CLAMP). A NaN result keeps the passthrough element's bits.

9. Beta * C, decision (a), in force: cells that native evaluates itself (nd4j-native HALF, BFLOAT16, integer) are bit-exact. Cells that a vendor GEMM computes are held to `MatmulContractionBound` through `boundWithVendorBetaTerm`. Mappings are exact only.

10. Compiled lanes share one admission and one emission (`admitWidenedMappedCall`, `emitWidenedMappedCall`, `KernelTemplates.h`). Every widened conversion must be DIRECT (vendor type equal to the bound compute), or it throws.

11. Invariants: `CALIBRATED_CONTRACT/1` is never widened, because its tuple is a quantization. A static presentation step never comes back widened. A residual never projects as CONTRACT_EPILOGUE/1.

12. No numerics permissions: `EpilogueConsumerProfile::relaxedNumerics` is retired with both writes (`mkldnnUtils.cpp`, `MmulHelper.cu`). `EPILOGUE_CLAMPED_EXP` stays a numerics bit that native fix-ups serve.

**Amendment 3w-A (2026-11-28, user direction).** Supersedes Decisions 5, 8, 10 and 11 where they conflict. The lowering casts every operand and result on every delegation and compiled-mapped lane.

- Each operand WIDENs once to native's compute type (`LaneTypes::compute`). Each result NARROWs once at native's narrow point. Neither is a fallback or a decline.
- A wider vendor type W is admitted only for +, -, x, / and sqrt, and only when p_W >= 2p + 2. f32 serves f16 and bf16; f64 serves f32. Other ops run at native's computeType.
- Delegation lanes carry no software emulator. A cell is admitted only when native `DECLARE_TYPES` and the vendor matcher accept it. Any other cell is `NOT_ADMITTED` (ADR-0201 Decision 2) and is routed to another backend or the native op.
- SCALAR_INTEGRAL WIDENs from an exact INT64 SHAPE_TABLE word. A source with no SHAPE_TABLE throws (`RowDispatch.h:482-485`).
- Witnesses: per-lane dtype-by-dtype conversion matrices, bit-compared to native, in `OneDnnGraphKernelExprLaneParityTest`, `OneDnnHelperParityTest` and `DelegationCatalogParityTest`. The AFTER census shows 0 newly declined cells.

### 4. Performance is preserved by construction

#### Fusion, op level (ADR-0159 B6)
Only the bias, activation and residual members that a vendor fuses exactly are claimed. `EPILOGUE_ELIDED_SKIP` marks members that a consumer applied.

#### Fusion, graph level (ADR-0159 B7)
oneDNN Graph, OpenVINO, ACL and NNAPI partition whole segments by resolving the same B2 rows.

#### Exactness (ADR-0159 B9)
Approximate vendor math is admitted only under the central permission. A declined call loses only speed.

**Implementation state:** §3w is implemented in the header-window drafts `adc177f3-3w-exact-widening-adapter-header` and `adc177f3-beta-c-prior-output-contraction`. The source does not state that they are applied. The 3w-A rebinding form (C4) is implemented with its proof.

**Open work:** Option (b), native computing beta * C outside the vendor GEMM so that every backend is bit-exact, is open for the user. The F16 xw_plus_b decline in `DerivedDelegationHelperParityTest` stays open until this lands.

**Rejected alternatives:** one widened call without the epilogue split (not exact); relaxed numerics permissions; software emulation inside delegation lanes and a typed in-plan SUPPLY split (both retired by 13.5a).

### 5. Gaps to close before full deletion (ADR-0159 Section 5)

### G2 gradient classifier (ADR-0159 G2)
CLOSED (`activationGradientMapping`). Vendor rows cover one-call gradients only: oneDNN `relu_bp`,
`relu6_bp`, `hardtanh_bp`, `lrelu_bp`, `softplus_bp`, `hardsigmoid_bp`, `elu_bp`; cuDNN and MIOpen
`elu_bp`. Other `*_bp` activations run natively.

### G5 multi-output projection (ADR-0159 G5)
CLOSED for batched_gemm, which projects as **CONTRACT_LIST/1** (`projectContractListRegion`), distinct
from CONTRACT/1 (exactly two operands, one result). sconv2d has no vendor row and its file is deleted.
Open: no lowering lane admits batched_gemm; the proposed fix is central per-pair expansion into p MATMUL
stages.

### G6 LAYOUT variadic operands (ADR-0159 G6)
CLOSED for oneDNN: `variadicOperands`/`variadicResults` bind every actual operand in call order. Open:
ACL LAYOUT rows (CONCAT, SPLIT, STACK, UNSTACK still HAND_WRITTEN), Accelerate's 4 rows, INDEX_READ/1
(no contract).

### G8 LINALG/1 and sort ORDER/1 (ADR-0159 G8)
A vendor row exists only where the op is one vendor routine per matrix: `lu`, `cholesky`, `svd` on
cuSOLVER and Accelerate. `qr`, `solve`, `matrix_inverse`, `matrix_determinant` run natively. Open:
rocSOLVER; CUDA `lu` host `luNN_` path awaits region-fed getrf.

### G9 standalone activations (ADR-0159 G9)
A vendor row exists only where the vendor has one kernel for the op: oneDNN softplus, hard sigmoid, elu,
erf/erfc; ACL softplus. selu has no matching dnnl algorithm; thresholdedrelu differs from native at or
below theta. Other ops run natively.

### G10 xw_plus_b fold (ADR-0159 G10)
CLOSED for the forward op (oneDNN, ACL, through the region epilogue). `xw_plus_b_bp` has no vendor row.

### G12 MPS conv2d finite check (ADR-0159 G12)
CLOSED, unverified on Mac. The finite check stays, since no documented MPSGraph IEEE-NaN guarantee exists.
The device-side proof and native fallback are removed; `vendorOperandsAllFinite({input, weights})` feeds
the admission in `capability()`.

### G16 index and REDUCE pre-map (ADR-0159 G16)
`reducePreMapRegionMapping` and `indexReduceRegionMapping` have vendor callers. cuDNN and MIOpen decline
index reduction (tie and NaN behaviour unproven) until the §3n probe is measured on hardware. Open: no
`VendorPrimitive` supports an output dtype that differs from its input.

### G18 elementwise idioms (ADR-0159 G18)
CLOSED: `rsqrt` and `cube` are `ExprOp::POW` with `exponent`; `logical_not` is `ExprOp::NOT`; `axpy`,
`prelu` and `squaredsubtract` are named idioms; runtime-beta Swish is `EpilogueActivation::SWISH`. The
ACL `hardsigmoid` row is removed (no HARD_SIGMOID enumerator). Open: vendor idiom coverage.

### Other gap rows
- G1 NORM: CLOSED on oneDNN, cuDNN, MIOpen, ACL.
- G3 CONVOLUTION/1: per-backend conv rows open.
- G4 epilogue claim C6: CLOSED by removal; only `CONTRACT_EPILOGUE/1` carries `DelegatedOp::epilogue`.
- G7 ATTENTION/1: cuDNN row open. DENSE_RECURRENCE/1 vendor rows open. CTC/1 has no vendor.
- G11 ACL copy, identity, logical_not: open.
- G13 oneDNN eltwise dtypes: CLOSED.
- G15 window dilation: ACL depthwise/deconv and MIOpen pooling must set `.dilation = WindowDilation::UNIT`.
- G17 NORM LRN and L2_NORMALIZE: CLOSED; LRN is forward-only and declines asymmetric windows.
- G19 depthwise and deconv: CLOSED for cuDNN ranks 2-3, MIOpen rank 2; MIOpen rank 3 and grouped deconv open.
- G20 asymmetric-pad adapter: PARTIALLY CLOSED; ACL and MPS weight-layout migration open.
- G21 MIOpen `log_softmax_bp` and G22 accumulator policy: CLOSED.

**Open work:** rocSOLVER; batched_gemm lowering; G16 and G18 vendor coverage; ACL/MPS weight migration; MIOpen rank 3.
**Rejected alternatives:** a backend-only emitter for batched_gemm (the fix is central stage expansion).

### Deletion order (ADR-0159 G1, G3)

An op with no mapping row runs native, so deletion is correctness-safe once a backend's executors
exist. Each step deletes a family on every backend at once. G1 deletes NORM files. G3 deletes conv
and pool files, then CONTRACT files.

#### G2 elementwise families (ADR-0159 G2)

Activation `_bp`, ELEMENTWISE_BINARY arithmetic, compare and logical files are deleted. G2 has
landed on every backend.

#### G6 and G8 families (ADR-0159 G6, G8)

LAYOUT and INDEX_READ files, and attention, recurrence, CTC, linalg and sort files, are deleted.

### Normalization (ADR-0159 G1)

- `normRegionMapping` is the one NORM builder. `delegationDomainRejection` declines a softmax row
  that the vendor computes differently (`softmax_policy`).
- `batchnorm_bp` runs natively. oneDNN has no such row, and no native code completes a vendor result.
- `reduce_variance` and `reduce_stdev` are native-owned. oneDNN has no exact variance primitive.

### Contraction and mixed storage (ADR-0159 G3)

- `eagerContractMapping` takes separate `left`, `right` and `result` dtypes. 16-bit pairs are gated
  on the ISA.
- Integer pairs delegate only where K keeps oneDNN's saturating s32 accumulator exact
  (`OneDnnMatmulPrimitive::mixedRejection`). Integer results stay native.

### Convolution (ADR-0159 G3)

- Non-pooling expansions state their accumulator through `matmulGemmAccumulator` (FLOAT32 for float
  storage, DOUBLE for all-DOUBLE). Pools keep `types[2] = UNKNOWN`.
- Implicit GEMM: `groups == 1` uses `admitConvolutionGemm` and `emitConvolutionGemmSchedule`.
  Depthwise (`groups == inChannels`) keeps the per-position MAC loop. `1 < groups < inChannels` must
  decline with a stated reason. Admission and emission evaluate one pure predicate, and neither path
  falls back to the other (ADR-0141).
- Hand files stay until derived rows are proven on a build. `conv2d.cpp`, `conv3d.cpp` and
  `deconv2d_tf.cpp` go after `OneDnnConvolutionParityTest` passes. ACL conv files (`conv2d`,
  `depthwiseConv2d`, `conv1d`, `deconv2d`) are deleted.

### Vendor domain admission (ADR-0159 G9)

- A delegated per-element primitive proves in `capability()` that every element lies where the vendor
  kernel equals the native functor, then makes one vendor call. A vendor result is final; no native
  fix-up runs after it.
- The exact alias is admitted and partial overlap rejected
  (`vendordomain::packedOperandsDisjointOrIdentical`). Supersedes the alias-safe fix-ups, which are
  removed (`fixupEdgesAliasSafe`, `powScalarFixup`, `clampFixup`).
- Accelerate LEAKY_RELU, HARD_SIGMOID and SOFTSIGN rows are removed; those ops run natively.

### Value-baked operands (ADR-0159 G9)

- An operand whose runtime value a vendor bakes into its artifact is keyed by
  `kernelspec::valueBakedCacheKeySuffix`, so a different exponent or bound builds its own primitive.
- Clamp bounds are `EpilogueDescriptor::clampLowInput`/`clampHighInput` ordinals, resolved per call by
  `kernelspec::resolveValueBakedClamp`. Host-resident backends only: a device backend (cuDNN, MIOpen)
  declines a runtime-resident bound.

#### C7 artifact reuse

`DelegationArtifactCache` is thread-local per cache instance, so the hot path takes no lock.
`getOrBuild` accepts a `build` taking `Artifact&`, because ACL artifacts must not move after
`configure()`. A throwing build leaves no LRU key.

#### G14 MIOpen log_softmax_bp

The row runs LOG forward from input 0 into scratch, then a LOG `miopen_bridge::softmaxBackward` that
reads the scratch as y; it binds no input 2. `softmaxBackward` takes y directly: SOFTMAX_BP passes
input 2, LOG_SOFTMAX_BP the LOG forward. ROCm parity is required.

**Implementation state:** NORM rows on oneDNN and cuDNN/MIOpen softmax and batchnorm; G2 on every
backend; the central eager contract; C7 caching for oneDNN matmul, softmax, batchnorm and pooling;
oneDNN `pow`, `clip`, `elu`, `softplus` and `hardsigmoid` as rows. Implicit GEMM phases 1a and 1b and
the `groups == 1` GEMM body are written.

**Open work:** Builds and parity runs are pending: `OneDnnGraphPartitionCountGateTest`,
`DspConvolutionEpilogueFusionParityTest`, `OneDnnContractParityTest`, `OneDnnHelperParityTest`, and
the Vulkan and Triton conv lane tests. `VulkanOpLowerings.cpp` fails its syntax check on unrelated
untracked files. Four rank-0 tuples (ACL `depthwise_conv2d`, `deconv2d`; MIOpen `MAX_POOL`,
`MAX_POOL_BP`) are to set `WindowDilation::UNIT`. Depthwise and deconv keep their uncovered combinations.

**Rejected alternatives:** a `ConvolutionLaneIndexBridge` stand-in in `ConvolutionSchedule.h`; a native
fallback when GEMM declines; sentinel-double clamp ordinals (a literal `1e15` aliased an input); a
saturating s32 accumulator for integer GEMM; a native recompute after a vendor call; a cuDNN fused
bias/RELU epilogue; a batchnorm_bp moment completion; a one-pass variance on oneDNN.

### 3v. TRANSLATE route for LOWERING lanes (ADR-0159 3v)

The nine `*RegionMapping` builders hardcoded `mapping.route = ProgramRoute::DELEGATE;`, which locked
`LOWERING` lanes out of every Region. Each builder now takes a trailing
`ProgramRoute route = ProgramRoute::DELEGATE` parameter and sets `mapping.route = route;`. A `LOWERING`
lane passes `ProgramRoute::TRANSLATE`. Wired for the `ORDER/1` sort family only: MLX
(`MlxKernelExprLane.cpp`, `mx::sort`, `mx::argsort`) and StableHLO (`StableHloKernelExprEmitter.cpp`,
`stablehlo.sort`, no `PAIR_SORT`). The StableHLO text is checked as C++, not as MLIR. `TOP_K`,
`IN_TOP_K` and `LINALG` remain declined (no verified tie pairing; unverified pivot conventions).

### Declared vendor edges (ADR-0159 vendor edges)

Every vendor op is implemented as the vendor op. Run-then-overwrite fix-ups are deleted; each
difference is declared as `ProgramApiMapping::vendorEdges` (`VendorEdgeFact`). A fact is not a tolerance: elements outside its band keep the
row's ULP figure, and an unresolved call parameter accepts nothing. A matmul CLAMP's NaN
pre-activation uses a `PRE_ACTIVATION` fact, because a `NATIVE_OUTPUT` pick would accept a real vendor
error at x >= hi. Rollout: C2b, C2c and C3 deleted oneDNN fix-ups; C4 onward is open.

### ACL NEON transcendental rows: delegated, untested (ADR-0159 3x)

By the 2026-11-25 user ruling, approximate ACL transcendental rows delegate to Arm Compute Library,
neither declined nor recomputed natively. No ARM runner exists and no `ACL_NEON` bound is declared, so
the rows are UNTESTED (`COVERAGE_DELEGATION_UNTESTED`). Exit: an exhaustive binary32 sweep of ACL
TANH, EXP and LOG on an ARM runner.

**Implementation state:** route parameter on all nine builders; ORDER/1 sort wired on MLX and
StableHLO; oneDNN fix-ups deleted through C3; ACL rows UNTESTED.

**Open work:** DELEGATE-route registration on the four DELEGATION lanes (unimplemented); `TOP_K`/`IN_TOP_K`; `LINALG`; MLX multi-axis `TAD_SORT`; StableHLO `PAIR_SORT`; the ACL
sweep; C4 onward. End state: zero `PLATFORM_IMPL` under `ops/declarable/platform/`.

**Rejected alternatives:** a `NATIVE_OUTPUT` pick for matmul CLAMP; stopping the vendor activation
(narrows offload).
