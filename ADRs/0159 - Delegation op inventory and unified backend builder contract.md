# ADR 0159: Delegation op inventory and unified backend builder contract

## Status

Proposed (2026-10-30). Builds on ADR-0155 (derived delegation registration), ADR-0157 (delegation
completions), ADR-0158 (NORM region). Lowering lanes (ADR-0135/0137/0139) were unchanged through §3o;
§3v (2026-11-09, Track B) adds the `ProgramRoute::TRANSLATE` route the Region builders needed to serve
them too, and wires `ORDER/1`'s sort family for MLX and StableHLO. Every other region/lane pair in
this ADR is still `DELEGATE`-only and still targets the four `DELEGATION`-kind lanes exclusively.

Amended by ADR-0184 (2026-11-18, user ruling). A delegation backend's inventory is the vendor's op list, and each
entry is translated directly. The following are removed from delegation:
- region mappings that compose several vendor ops;
- 0157 completions that finish a vendor result (the registry keeps one entry, `constant_outputs`, which zero-fills an
  output the region defines as constant and reads no vendor result: `completeConstantOutputs`, `DelegationCompletion.cpp`);
- native regions inside a delegation range;
- the cross-region epilogue claim. A producer primitive no longer takes a DSP chain's downstream bias, activation or
  residual: `claimEpilogue`, `admitEpilogue`, `consumeEpilogue`, `runWithEpilogue` and a convolution or norm
  primitive's `epilogueProfile()` have no delegation caller. `DspMatmulEpilogueFusionParityTest` asserts that no chain
  member is elided on a CPU backend (cuBLASLt and the Vulkan GEMM are native claimants), and
  `DspConvolutionEpilogueFusionParityTest` and `DspNormEpilogueFusionParityTest` assert none on any backend. The
  sections below that describe a vendor claiming a downstream epilogue (the convolution and norm claims, the fused-conv
  and fused-norm notes, gap G4) record that removed design. A `CONTRACT_EPILOGUE/1` region's own epilogue stays (§3a);
- the native edge fix-ups that ran after a vendor primitive: `legacy_transform_edges.h`, `ActivationFixup.h` and every
  `fixupEdges*` / `*Fixup` call described below. A primitive whose kernel differs from native on part of the input
  domain declines, before the vendor call, every call whose operands touch that part, and native runs the whole op.
  The decline is a typed reason from the primitive's own `capability()` (`platform/VendorDomainAdmission.h`), and the
  per-vendor domain tables name exactly the sets the fix-ups recomputed. The host proofs of §3i
  (`vendorOperandsAllFinite`, the pick-rule and zero-tie checks) live in that header.

The 2026-11-19 pass of ADR-0184 (c2-onednn-graph) applies that rule to the oneDNN eager helpers, the oneDNN Graph
lane, Accelerate and MPS. The sections below that describe the removed rows record the removed design:
- oneDNN: the eager ATTENTION/1 rows (`onednn.attention`: `sdpa`, `sdpa_causal_top_left`, `OneDnnSdpaPrimitive`,
  `mkldnn/onednnAttentionPrimitives.{h,cpp}`) are deleted, and so is the dot_product_attention_v2 composition over the
  backend's CONTRACT/1, ELEMENTWISE_BINARY/1 and NORM/1 rows. oneDNN's primitive API has no attention operation, so
  flash_attention and dot_product_attention_v2 have no oneDNN helper and run natively (§3s rows for those two ops; §3t
  "oneDNN rows", "dot_product_attention_v2 is a composition", and the oneDNN Graph lane's own attention row, which
  built a GQA / bias / causal SDPA graph in native code; `OneDnnGraphAttentionParityTest` now pins that the lane declines
  every attention geometry of its former matrix and the output is native's). The oneDNN Graph lane lists the vendor's
  ops (map / emit rows, `LaneKind::DELEGATION`, sealed with
  `delegatingVendorOps()`) and recognizes the library's SOFTMAX, SDPA, MATMUL_POST_OPS and CONV_POST_OPS fusions as
  lowering rules over consecutive listed ops (`oneDnnApplyFusionRules`, `oneDnnCountSdpaChains`).
- Accelerate: one vDSP / vForce / BLAS / BNNS / LAPACK function per row. Kept: UNARY_MATH and binary math (including
  the ordered picks), the RELU / CLAMP (relu6 and clipbyvalue) / TANH activations, REDUCE/1 sum, mean, norm1 and norm2,
  argmax / argmin, legacy_sort, fill, whole-buffer reverse, axpy, same-dtype assign, matmul, batched_gemm, pooling,
  convolution (conv2d, conv1d, depthwise_conv2d, conv2d_bp) and the lu / cholesky / svd LINALG/1 rows. Removed, because
  Accelerate would chain vendor calls or finish in native code: the activations sigmoid, silu, elu, selu, softplus,
  hardsigmoid, softsign and lrelu; the gradients elu_bp, selu_bp, softplus_bp and softsign_bp (§3m); softmax and
  softmax_bp; layer_norm, layer_norm_bp and batchnorm; cumsum and cumprod; reduce_prod, reduce_max, reduce_min,
  reduce_norm_max, reduce_logsumexp, reduce_variance and reduce_stdev; concat, pad and tile.
  `AccelerateNormPrimitive`, `AccelerateSoftmaxPrimitive`, `AcceleratePrefixScanPrimitive` and
  `AccelerateActivationGradientPrimitive` no longer exist. The Accelerate rows the sections below describe for those
  ops are the removed design.
- MPS: no attention helper (`mps_attention.mm` is deleted); matmul, batched_gemm and conv2d stay, one MPS call each
  (a biased conv2d declines before the call, because the bias is a second MPSGraph node).
- cuDNN: the CTC/1 row is deleted (§3p, "Vendor admission"). `cudnnCTCLoss_v8` applies a softmax where native's
  `ctc_loss` uses its logits as log-probabilities, and the row reached native's result with a native kernel
  (`helpers::ctcSoftmaxCompletion`) that edited the vendor's loss and gradient after the call. cuDNN lists no CTC op;
  `ctc_loss` and `ctc_loss_grad` run natively. The rest of the cuDNN, MIOpen and cuSOLVER rows were reviewed in the same pass
  against the one-vendor-routine-per-row rule and kept; the MIOpen softmax-backward bridge fix is recorded under G14.

Vendor fusion is a per-backend lowering rule over consecutive listed ops.

## Context

Delegation and lowering are two parallel consumers of the same central description of an op:

```
              KernelSpec row  ──►  dispatchProgramMetadata  ──►  semantic region (REDUCE/1, CONVOLUTION/1, ...)
                                                                  │
                    ┌─────────────────────────────────────────────┴───────────────────────────┐
     LOWERING (Triton, Vulkan, CPU-MLIR, OpenVINO-snippet,                     DELEGATION (oneDNN, cuDNN, MIOpen,
     StableHLO, MLX): KernelSpec templates → IR/bytecode emitters              ACL, Accelerate, MPS): region → vendor
     with the central math                                                    ProgramApiMapping row → vendor primitive
```

A DSP segment (or an eager op) that a delegation backend claims is routed to that backend's helper. Nothing
about the op is re-described per backend. What a backend contributes is its table plus a small set of
executors.

The remaining hand-written helpers come to 171 files that contain `PLATFORM_IMPL`. Each one re-decodes iArgs,
re-chooses operand order and repeats admission logic. This ADR lists every hand-written op per backend
against the central region that replaces it. It then fixes the one interface each backend supplies, so the
hand-written files are deleted per backend and per family, not one op at a time.

## Decision

### 1. Region vocabulary and status

| Region | Status | Notes |
|---|---|---|
| `REDUCE/1` | wired | monoid + expansion; accumulator attribute |
| `ELEMENTWISE/1` | wired | activation bodies + unary math (`ElementwiseMapBody`) |
| `ELEMENTWISE_BINARY/1` | wired | arithmetic, compare, logical, pow, broadcast |
| `CONTRACT/1`, `CONTRACT_EPILOGUE/1` | wired | matmul / xw_plus_b; epilogue via `EpilogueConsumerProfile` |
| `CONVOLUTION/1`, `POOL/1` | wired (forward) | `windowRegionMapping`; backward directions are §4 gap G3 |
| `PREFIX_SCAN/1`, `RESAMPLE/1`, `FILL/1`, `VIEW/*/1` | wired | |
| `NORM/1` | wired: `dispatchProgramMetadata`'s NORM case projects through `projectNormRegion` (`RowDispatch.cpp`); vendor rows register through `normRegionMapping` | softmax, log_softmax, layer_norm, batchnorm, lrn, l2_normalize |
| `ELEMENTWISE_BINARY/1` gradient body | wired (G2): `activationGradientMapping` (`ElementwiseBinaryRegion.h`); oneDNN ACTIVATION_GRADIENT rows (`onednnOps.cpp`), MIOpen and cuDNN activation-backward rows | every `*_bp` activation = `grad ⊙ f'(x)`; classified from the row's derivative body |
| `LAYOUT/*/1` | wired (§3e-2): `dispatchProgramMetadata`'s missing `LAYOUT` case added, fixed-arity rows (permute/transpose/squeeze/flatten) and variadic rows (concat/split/split_v/unstack via `ProgramApiMapping.variadicOperands`/`.variadicResults`) both resolve | concat, split, stack, unstack, pad, tile, reverse, slice, strided_slice, transpose/permute, space/batch/depth moves; oneDNN's hand files (`transpose.cpp`/`reshape.cpp`/`concat.cpp`/`split.cpp`) are deleted, so its nine LAYOUT/1 rows register DERIVED, with census + bit-exact + non-contiguous-view parity coverage in `DerivedDelegationHelperParityTest` (ACL's LAYOUT ops are derived rows as well, `aclLayoutPrimitives.cpp`; no hand-written ENGINE_ARM helper remains, `aclOps.cpp`) |
| `INDEX_READ/1` | wired: `projectIndexReadRegion` (`RowDispatch.cpp`), `IndexReadRegionMapping.h`; rows only where a vendor primitive consumes it: ACL `NEGather` (`AclIndexReadPrimitive`) and oneDNN `indexed_reorder` (`onednnIndexReadPrimitives.cpp`); oneDNN Graph has no gather primitive and no row | gather, embedding_lookup, one_hot |
| `ATTENTION/1` | projection wired (`dispatchProgramMetadata`'s ATTENTION case, `AttentionRegionMapping.h`); no vendor registers an ATTENTION/1 row | projected from the existing `AttentionContract` |
| `DENSE_RECURRENCE/1` | central projection wired (§3b-E); oneDNN, cuDNN and MIOpen lstmLayer/gru rows; cuDNN and MIOpen Elman rows (§3k; MIOpen unverified on AMD) | from `DenseRecurrenceExpansion` (lstmLayer, gru, sru; static_rnn/dynamic_rnn = `ELMAN_RNN`) |
| `CTC/1` (was `CTC_LOSS/1`) | contract landed (`CtcContract`, §3p); native CPU/CUDA ctc_loss, ctc_loss_grad, ctc_beam, ctc_greedy_decoder route through it; RowDispatch kind + projection + `CtcRegionMapping` landed; **no vendor row (ADR-0184, 2026-11-19)**: cuDNN's CTC/1 row was `cudnnCTCLoss_v8` plus a native softmax completion over its loss and gradient and is retired, MIOpen has no admissible row | ctc_loss + grad; decoders share the blank rule only |
| `LINALG/1` | contract landed (`LinalgContract`, §3p); RowDispatch kind + projection + `LinalgRegionMapping` + catalog rows landed; cuSOLVER and Accelerate (UNVERIFIED-ON-HOST) are LINALG/1 VendorPrimitive rows for lu, cholesky and svd only (qr, solve, inverse and the determinants have no vendor row after ADR-0184 and run natively); rocSOLVER is a documented gap | lu, cholesky, qr, svd, solve, inverse, determinant, log determinant |
| `SPATIAL_TRANSFORM/1` | landed (§3u): `SpatialTransformerContract`, RowDispatch kind + projection + `SpatialTransformRegionMapping` + affine_grid/grid_sample rows; cuDNN rows (align_corners = 1, bilinear, zero padding) | affine_grid, grid_sample (data-dependent sampling grid, not a RESAMPLE/1 body) |
| `SORT/1` | landed as `ORDER/1` (`OrderRegionMapping.h`: sort, top_k, in_top_k; `dispatchProgramMetadata`'s ORDER case); Accelerate `vdsp_vsort` row (`accelerateOps.cpp` `addOrderRows`) | legacy_sort |

### 2. Per-backend inventory (hand-written helpers left, by region)

ops already derived are listed after the arrow (→). A trailing `bp` means the gradient op is present too.

**oneDNN (CPU, ~42 files)** → derived: REDUCE, POOL (avg/max 2d/3d +bp), ELEMENTWISE (relu…, exp, mish,
logsigmoid, gelu, swish, sigmoid, trig).

| Region | Ops |
|---|---|
| ELEMENTWISE | relu, relu6, lrelu, hardtanh, elu, selu, softplus, hardsigmoid, clipbyvalue, Erf, Erfc, eltwise_misc (5) |
| ELEMENTWISE_BINARY grad | relu_bp, relu6_bp, lrelu_bp, hardtanh_bp, elu_bp, selu_bp, softplus_bp, hardsigmoid_bp |
| ELEMENTWISE_BINARY | Pow, prelu, axpy (scale_add), mergeadd (variadic), comparison ×6 (dead; delete) |
| NORM | softmax bp, log_softmax_bp, layer_norm, lrn, batchnorm bp |
| CONVOLUTION | conv2d, conv3d, depthwise_conv2d, deconv2d, deconv2d_tf, deconv3d (all bp) |
| CONTRACT(_EPILOGUE) | matmul, batched_gemm, xw_plus_b bp |
| LAYOUT | concat, split, split_v, transpose, permute, reshape (5) |
| RESAMPLE | resize_nearest_neighbor |
| ATTENTION | dot_product_attention_v2 (sdpa), flash_attention |
| DENSE_RECURRENCE | lstmLayer, gru, gruCell |

**cuDNN (CUDA, 24 files)** → derived: relu, sigmoid, tanh; reduce.

| Region | Ops |
|---|---|
| ELEMENTWISE | identity, silu |
| ELEMENTWISE_BINARY grad | elu_bp |
| ELEMENTWISE_BINARY | add, subtract, multiply (optensor), biasadd |
| REDUCE | reduce_norm1, reduce_norm2 |
| NORM | softmax bp, log_softmax, batchnorm, lrn bp |
| CONVOLUTION | conv2d, conv3d, depthwise_conv2d, sconv2d, deconv2d, deconv3d (all bp) |
| POOL | avgpool2d, avgpool3d, maxpool2d, maxpool3d (all bp) |
| RESAMPLE | affine_grid, grid_sample (inventory-time label; converted as SPATIAL_TRANSFORM/1, §3u) |
| DENSE_RECURRENCE | lstmLayer, gru, static_rnn, dynamic_rnn |
| CTC_LOSS | ctc_loss, ctc_loss_grad |

**MIOpen (ZLUDA/AMD, 7 files)** → derived: relu, relu6, sigmoid, tanh.

| Region | Ops |
|---|---|
| NORM | softmax, log_softmax (bp), batchnorm bp |
| CONVOLUTION | conv2d, conv3dnew, depthwise_conv2d (all bp) |
| POOL | avg/max 2d/3d (all bp) |

**ACL (ARM, ~77 files)** → derived: relu, relu6, hardtanh, clip_by_value, lrelu, exp, tanh; reduce_sum/mean/prod.

| Region | Ops |
|---|---|
| ELEMENTWISE | silu, sigmoid, softplus, hardsigmoid, swish, gelu, elu, thresholded_relu, log, square, logical_not, identity, assign |
| ELEMENTWISE_BINARY | add, subtract, multiply, divide, maximum, minimum, pow, equals, not_equals, less, less_equal, greater, greater_equal, logical_and, logical_or, prelu, biasadd, select/where |
| REDUCE | reduce_min, reduce_max, moments (multi-output). argmax/argmin derived (§3n) |
| NORM | softmax, log_softmax, layer_norm, batchnorm, l2_normalize. The lrn hand file is deleted (§3n) |
| CONVOLUTION / POOL | conv1d, conv2d, depthwise_conv2d, deconv2d / avgpool2d, maxpool2d |
| CONTRACT(_EPILOGUE) | matmul, xw_plus_b |
| LAYOUT | pad, reverse, tile, split, stack, unstack, concat, slice, strided_slice, transpose, reshape, squeeze, expand_dims, flatten, broadcast_to, space_to_batch, batch_to_space, space_to_depth, depth_to_space |
| INDEX_READ | gather, embedding_lookup, one_hot |
| RESAMPLE / FILL | resize_nearest / fill |

**Accelerate (macOS, 22 files)** → derived: max/min/norm1/norm2 reductions, activations.

| Region | Ops |
|---|---|
| ELEMENTWISE | Exp, Log, Expm1, Log1p, trig ×11, rint, square, lrelu, selu, softplus, hardsigmoid, softsign, clipbyvalue |
| ELEMENTWISE_BINARY grad | elu_bp, softplus_bp, selu_bp, softsign_bp |
| ELEMENTWISE_BINARY | add, subtract, multiply, divide, maximum, minimum, Pow, axpy, Where |
| REDUCE | reduce_norm_max, reduce_variance, reduce_stdev, reduce_logsumexp, moments. argmax/argmin derived (§3n) |
| PREFIX_SCAN | cumsum, cumprod |
| NORM | softmax (+ softmax_bp), layer_norm bp, batchnorm |
| CONVOLUTION / POOL | conv1d, conv2d bp / pooling2d |
| CONTRACT | matmul, batched_gemm |
| LAYOUT / VIEW | pad, tile, concat, reverse / assign |
| FILL / SORT | fill / legacy_sort |
| LINALG | lu, cholesky, qr, svd, solve, matrix_inverse, matrix_determinant |

**MPS (macOS, 3 files)**: CONTRACT (matmul, batched_gemm), CONVOLUTION (conv2d), ATTENTION
(dot_product_attention, multi_head_dot_product_attention).

**Aggregate demand per region** (number of backends with hand-written helpers left): CONVOLUTION 6, NORM 5,
ELEMENTWISE_BINARY 4 (+ grad 4), CONTRACT 4, POOL 4, LAYOUT 3, ELEMENTWISE 4, REDUCE 3, ATTENTION 2,
DENSE_RECURRENCE 2, RESAMPLE 3, CTC 1, INDEX_READ 1, LINALG 1, SORT 1, PREFIX_SCAN 1. The regions above
cover all 171 files; there is no op that needs a backend-specific concept.

### 3. The unified backend builder contract

One `DelegationBackend` declaration per vendor. Everything in it is either a declarative table or an
executor that only sees resolved calls; no member decodes iArgs or names an op.

| # | Supplied by the backend | Type / existing owner | Why the dispatcher needs it |
|---|---|---|---|
| B1 | Identity: engine + API surface | `samediff::Engine`, `DeviceProfile` | engine order, dtype/layout surface, census |
| B2 | Mapping table, one block per region | `std::vector<ProgramApiMapping>` (route `DELEGATE`), built by the central region builders (`elementwiseRegionMapping`, `windowRegionMapping`, `contractRegionMapping`, NORM/LAYOUT/... builders) | the **only** thing that grows coverage; exclusions carry a reason |
| B3 | One executor per region family | `DelegationMappedExecutor` (`capabilityRejection`, `executeMappedCall`) | build-or-reuse artifact keyed by `call.fingerprint`; rebinds live operands each call |
| B4 | Vendor operand rule | `capabilityRejection` (strides, NHWC/NCHW, alignment, index width) | no silent narrowing (ACL gather INT64) |
| B5 | Runtime needs | `DelegationRuntimeNeeds` (ADR-0155 §5): handle, stream (`vendorOpStream` / central oneDNN stream), host-synchronous flag, capture-safe algo + workspace | segment placement: a host-sync helper is a native region in a DSP segment; CUDA vendors may sit inside a captured island |
| B6 | Epilogue profile of a `CONTRACT_EPILOGUE/1` row | `EpilogueConsumerProfile` on the row's `DelegatedOp` (oneDNN, ACL and MPS matmul) | the region's OWN bias/activation is applied inside the one vendor call; no cross-region epilogue offer is claimed (ADR-0184), so a vendor post-op chain is a lowering rule |
| B7 | Graph-partition profile | the backend's compiled DELEGATION lane (`OneDnnGraphKernelExprLane`, `OpenVinoKernelExprLane`, `AclKernelExprLane`, `NnapiKernelExprLane`) resolving the **same** B2 table | batched multi-op fusion (oneDNN Graph partitions) for whole DSP segments |
| B8 | Work floor | per family, in `capabilityRejection` | small calls stay native (Accelerate, MPS, ACL) |
| B9 | Numerics declaration | `ProgramApiMapping::approximateTranscendental`, `EpilogueConsumerProfile::relaxedNumerics`, `MatmulContractionBound` | admission enforces bit-exact unless the central permission allows otherwise |

**Supplied centrally (no backend writes these):**

| # | Central piece | Owner |
|---|---|---|
| C1 | Region projection: slot → region key, member-local operands, resolved attributes | `dispatchProgramMetadata` (`RowDispatch.cpp`) |
| C2 | Resolver: exact-equality constraints, every attribute constrained or projected, numerics permission | `resolveProgramRegionMapping` |
| C3 | Admission stack: identity → contract → pattern → operand → capability → floor → build/run | `DerivedDelegationHelper::resolve` |
| C4 | Registration walker + legacy bridge + phases | `registerDerivedDelegationHelpers`, `DerivedDelegationLegacyHelper`, `DeferredHelperPhase` |
| C5 | Post-pass and pre-call domain | `applyDelegationCompletions` (the constant-output fill only) and `delegationDomainRejection`, plus `vendordomain` (`platform/VendorDomainAdmission.h`) for the vendor domains; no vendor result is edited afterwards (ADR-0157, ADR-0184) |
| C6 | Region-epilogue admission | `regionEpilogueRejection` (`DelegationBackend.cpp`) admits a `CONTRACT_EPILOGUE/1` call's own epilogue against B6, and `requireRegionEpilogueApplied` throws if the primitive applied fewer members; no eager producer claims a downstream member |
| C7 | Artifact ownership | plan-slot-owned under DSP (keyed by shape key, as `OneDnnGraphBackend` partitions); bounded per-thread cache outside a plan |
| C8 | Census + parity enumerator | `derivedDelegationCensus`, `Derived*DelegationParityTest` against `allowHelpers(false)` |

### 3a. The backend builder is composed, never hand-written per op

B2–B4 above are realized by one declarative list per backend plus a fixed set of reusable parts.
No backend writes an executor per op or per family.

```
DelegatedOp  =  ProgramApiMapping            // central: region key, constraints, operand ORDER, attribute projection
              + VendorPrimitive&             // vendor: one per primitive KIND (softmax, eltwise, binary, pooling,
                                             //   convolution, matmul, batch_norm, layer_norm, reduction, concat, ...)
              + OperandBinding[] inputs      // API slot i <- central operand mapping.operands[i]
              + OperandBinding[] outputs     //   each slot: a composed chain of OperandAdapters
              + ParamBinding[]               // vendor parameter <- resolved attribute or literal, via a converter

OperandAdapter (shared library; parameterized, composable):
   admit(call, operand)   -> "" | reason       pure; folded into capabilityRejection
   adapt(ctx, operand)    -> vendor operand    identity, or scratch owned by ctx (dense FLOAT32 copy, layout
                                                permutation, checked index narrowing, per-channel flatten, ...)
   commit(ctx, vendor, real)                   outputs only: write back (reorder, storage-type copy)
   e.g. rankIn{2,4,5}, sameShapeAs(slot), perChannel(axis), denseFloat32, channelAxisFirstOrLast,
        checkedNarrow(INT32), noZeroStride, storageIn(isaComputes), vendorMemory (oneDNN: strided memory desc +
        reorder in/out on the thread stream)

VendorPrimitive (per vendor, one per primitive kind, written once):
   capability(call, bound) -> "" | reason      vendor-wide limits only (never op names)
   build(call, bound)      -> artifact          cached by call.fingerprint (plan-slot-owned under DSP)
   run(artifact, bound)                          launches on the vendor stream
```

A single central `BoundDelegationExecutor` implements `DelegationMappedExecutor` for every backend. It finds the
`DelegatedOp` for the resolved `(api, entry)`. `capabilityRejection` folds every binding's `admit` with the
primitive's `capability`. `executeMappedCall` runs `adapt` for every slot, then build-or-reuse, run, `commit`, and
finally releases the scratch. `registerDelegationBackend(engine, device, ops)` replaces each vendor's
provider/executor boilerplate.

The algorithm choice (for example softmax_log vs softmax_accurate, or eltwise_relu vs eltwise_clip) is a literal
on the op's `ParamBinding`. One oneDNN `eltwise` primitive therefore serves every activation and unary-math op;
`binary` serves arithmetic, comparison and logical ops; `pooling` serves the 8 pool ops; and so on. Adding an op a
backend provides is one `DelegatedOp` row composed from existing parts. A new adapter or primitive is written only
when a genuinely new vendor fact appears, and once written it is shared by every op that needs it.

Contraction operands are presented centrally as well. The eager `CONTRACT/1` / `CONTRACT_EPILOGUE/1` projection
folds each operand's addressing into `[b, rows, cols]` and emits it as `contract_presentation`:
- `b` is the batch, or 1 for an operand shared across the batch (a rank-2 weight against a batched activation).
- `rows`/`cols` are the C-order fold of the operand's outer and inner digits, so xw_plus_b's `[B, S, K]` becomes
  `[B*S, K]`.
- A partially broadcast batch, or interleaved axes, still declines.

The executor applies the fold ahead of every backend's own bindings: a reshape view over a dense operand, or a
dense gather (outputs are written dense and assigned back). No backend binds it, so none can receive a folded
operand in its raw shape. Transposes stay a backend choice: `transposedLastTwo` gives a strided view, while cblas
reads the flags itself.

A `CONTRACT_EPILOGUE/1` region carries its OWN epilogue: a matmul whose bias/activation is one `EpilogueFamily`.
`DelegatedOp::epilogue` (B6) belongs to those rows alone: `registerDelegationBackend` rejects a profile on any other
row, and a `CONTRACT_EPILOGUE/1` row without one. `eagerContractEpilogueMappings(..., profile)` derives one mapping per
family that profile fuses, with the bias as operand 2, so the backend declares what it fuses once, in the profile. The
executor then:
- decodes the region's epilogue (`decodeContractEpilogue`);
- rejects the call at capability time unless the profile admits every member (`regionEpilogueRejection`; a region that
  names a residual operand is rejected, because `CONTRACT_EPILOGUE/1` binds none);
- has the primitive apply the members inside its one vendor call, and throws if fewer were applied
  (`requireRegionEpilogueApplied`).

A cross-region epilogue, a DSP chain's downstream bias, activation or residual offered to the producer, is not
delegation (ADR-0184). No delegation executor or vendor primitive calls `claimEpilogue`, `admitEpilogue` or
`consumeEpilogue`, and `runWithEpilogue` does not exist. A chain's members execute as their own ops, and fusing them is
a lowering rule over consecutive listed ops. FusionPass still records the offer (`graph/impl/FusionPass.cpp`, passes
5, 5b and 5c); the native matmul helpers are the only claimants: cuBLASLt (`helpers/cuda/MmulHelper.cu`) and the
Vulkan GEMM (`helpers/vulkan/MmulHelper.cpp`). The graph-level lanes (B7) resolve the same `ProgramApiMapping` rows.

### 3b. Centralized adapter primitives

An audit of the five composed backends found several facts each had re-decoded, re-derived or
re-keyed independently rather than sharing ONE implementation, plus a device-resident gap in the
existing value-baking helpers. `graph/kernelspec/DelegationBackend.h`/`impl/DelegationBackend.cpp`
gained the following central primitives; every backend now calls them instead of keeping its own
copy:

- **`decodeOfferedActivation(call, EpilogueDescriptor&, rejection)`** -- the one decode of
  ELEMENTWISE/1's five passed-through attributes (`activation`, `activation_parameters`,
  `clamp_nan`, `activation_numerics`, and -- when present -- `clamp_bound_inputs`). The MIOpen and
  ACL copies omitted `clamp_bound_inputs`, so a value-baked CLAMP (clipbyvalue's dynamic min/max
  tensors) would have resolved against `EpilogueDescriptor`'s default/uninitialized bounds instead
  of `resolveValueBakedClamp`'s actual values on those two backends. oneDNN's own copy was already
  feature-complete and became the central implementation; cuDNN's narrower "activation"-only read
  and Accelerate's direct `activation_parameters` read were both migrated too, so every backend
  shares one decode. Fixed in: `miopenPrimitives.cpp`, `aclPrimitives.cpp`, `cudnnPrimitives.cu`,
  `acceleratePrimitives.cpp`, `onednnPrimitives.cpp` (the last two as thin forwarders, to avoid
  touching every one of onednnPrimitives.cpp's ~10 call sites in the same pass).
- **`callAttribute(call, name)`** (pre-existing) is now the ONLY resolved-call attribute lookup;
  every per-file `findAttribute` copy (cuDNN, MIOpen, ACL; oneDNN's forwards to it) is gone.
- **`epilogueCacheKey(const DelegatedEpilogue&)`** (`DelegationBackend.h`/`.cpp`) -- the one
  `DelegationArtifactCache` suffix for the region's OWN epilogue: member count, the epilogue descriptor text
  (`epilogueDescriptorText(epilogue.applied)`) and whether a bias operand is bound. `DelegatedEpilogue` is
  `{applied, members, bias}`; `regionEpilogue(call, inputs)` reads it from a `CONTRACT_EPILOGUE/1` call, the oneDNN
  matmul primitive keys its artifact on `epilogueCacheKey` (`onednnPrimitives.cpp`), and the ACL GEMM primitive
  (`AclGemmPrimitive::run`) reads the same `regionEpilogue`. The convolution-side keys this item once unified
  (`convEpilogueKey`, an `AclConvolutionPrimitive::runWithEpilogue` suffix) and the residual-stride component are
  gone with the cross-region epilogue claim (ADR-0184): no convolution or norm primitive receives an epilogue.
- **`valueBakedDeviceResidentRejection(call, inputs)`**, backed by a shared
  `valueBakedInputIndices(call)` scan (also used by `valueBakedCacheKeySuffix`, so the two can never
  disagree about which operand indices are value-baked) and `ConstantSourceInput.h`'s
  `hostCurrentValues` (the same no-sync host-currency test `constantSourceHostInput` already uses
  at plan-input scope, e.g. cuDNN's `lstmLayer.cu` sequence-length read). Wired into
  `BoundDelegationExecutor::capabilityRejection` centrally, ahead of every vendor's own
  `capability()`: a value-baked operand (a pow exponent, a clipbyvalue bound) whose host copy is
  not current -- i.e. produced upstream on a device backend and never synced -- now declines the
  call with no sync, instead of `appendValueBakedBits`/`resolveValueBakedClamp` silently reading
  stale or absent host bits. This closes the gap for cuDNN and MIOpen (device backends); no vendor
  file needed a change since the guard runs centrally before any primitive is reached.
- **`decodeContractPresentation(call, ContractPresentationFold&)`** -- reads the CONTRACT/1
  region's own `contract_presentation`/`extent` attributes directly, returning each operand's
  `{batch, rows, cols}` fold. `acceleratePrimitives.cpp`'s `AccelerateMatmulPrimitive::capability`
  used to re-derive the batch broadcast from the (already centrally reshaped) NDArrays' own
  rank/size; migrated to read the authoritative fold instead of re-deriving a fact the call already
  carries.

**Every item below is implemented and verified** (compiled where this host can build the backend;
hand-reviewed twice, with an explicit old/new behavior diff per call site, where it cannot: ACL,
Accelerate).

- **Item 4 (trusted-domain predicates) -- the fix-up form is superseded by ADR-0184.** The
  `ops/declarable/platform/ActivationFixup.h` dispatchers (`clampFixup<T>` / `eluFixup<T>` / `sigmoidFixup` /
  `softplusFixup<T>`, the `FixupVendorId` enum and the `*FixupDomain` tables) recomputed an untrusted element natively
  after the vendor call. They are deleted together with `legacy_transform_edges.h`, and no code edits a vendor result
  afterwards. The same facts are stated once as a pre-call admission: oneDNN in `forwardDomainRejection` /
  `backwardDomainRejection` (`mkldnn/onednnPrimitives.cpp`), ACL in `aclDomainRejection` (`armcompute/aclPrimitives.cpp`),
  both over the scan in `platform/VendorDomainAdmission.h` (`vendordomain::unaryRejection`, `pairRejection`,
  `expTrusted`, `sigmoidTailTrusted`, `zeroOrNormalFinite`). A call with any element outside the vendor-exact domain
  declines in the primitive's `capability()`, before the vendor runs, with the typed `domainRejection` reason, and the
  native op computes the whole call. The per-activation bounds the old `*FixupDomain` structs held (the clamp's zero tie,
  ELU's negative bound, the sigmoid tail, softplus's lower and upper bound) are the predicates of those two functions.
- **Item 5 (`scanRegionMapping`/`fillRegionMapping`)**: extracted into
  `graph/kernelspec/ScanFillRegionMapping.h`/`impl/ScanFillRegionMapping.cpp`, built on
  `RowDispatch.h`'s public `programInts`/`programReals`/`programText`. `accelerateOps.cpp` and
  `aclOps.cpp`'s PREFIX_SCAN/1 and FILL/1 rows both call the shared builder now.
- **Items 7/8 (pool kind/direction and entry-name dispatch)**:
  `kernelspec::decodeWindowPoolKind(int excludePad, bool regionForwardOnly) -> WindowPoolKind
  {average, backward}` (`DelegationBackend.h`/`.cpp`) replaced every `call.entry ==
  "MaxPool"/"AvgPool"/...`-style string branch for pooling kind/direction in `cudnnPrimitives.cu`,
  `miopenPrimitives.cpp`, `onednnPrimitives.cpp` (`onednnConvolution.cpp`'s pooling path) and
  `aclPrimitives.cpp`. `AclConvolutionPrimitive`'s own `aclConvEntryIs` entry-string helper was
  deleted outright and replaced by `aclKindOfExpansion(ConvolutionExpansion) -> ConvKind{PLAIN,
  DEPTHWISE, DECONV, OTHER}`, switching on the row's own `WindowRegion::expansion` field instead of
  `call.entry`, across all twelve call sites in `capability()`/`run()`/`runWithEpilogue()`.
  `onednnConvolution.cpp`'s equivalent `kindOfEntry(call.entry)` was renamed `kindOfExpansion
  (ConvolutionExpansion)` on the same basis. `graph/cpu/OpenVinoKernelExprLane.cpp`'s
  `openVinoWindowRegion` migrated its `maxPool`/`avgPool`/`grouped`/`transposed` booleans from
  `call.entry` substring checks to `region.expansion ==
  Expansion::MAX_POOL/AVG_POOL/DEPTHWISE_IM2COL_GEMM/DECONV_GEMM_COL2IM` the same way.

**Item 10's ACL wrapper files are deleted.** All 7
(`silu.cpp`, `hardsigmoid.cpp`, `prelu.cpp`, `bias_add.cpp`, `where.cpp`, `swish.cpp`, `gelu.cpp`)
are deleted, along with their now-dead `DECLARE_PLATFORM`/`DECLARE_PLATFORM_TRANSFORM_STRICT`
entries in `armcomputeUtils.h`. Before deleting, confirmed the pinned ACL release's actual
`ActivationFunction` support rather than assuming it: `libnd4j/cmake/Dependencies.cmake`'s
`setup_armcompute()` pins `ARMCOMPUTE_VERSION "v25.04"` (the same version `SDX_TENSOR_G3_ARMCOMPUTE_VERSION`
independently pins for the Android Tensor G3 provider), and the cached headers
(`~/.libnd4j/dep-cache/armcompute/v25.04-00bea431/install/arm_compute/function_info/
ActivationLayerInfo.h`) show `enum class ActivationFunction` includes `SWISH` and `GELU` but **no**
`HARD_SIGMOID` member at all.
- **SILU and GELU admitted** as two new `AclActivationPrimitive` rows (`acl_activation_silu`,
  `acl_activation_gelu`, `aclOps.cpp`), both direct `ActivationLayerInfo` calls like
  SIGMOID/ELU/SOFTPLUS above (no live `graph::Context` needed, unlike the sealed KernelExpr lane
  the deleted hand files used). SILU is `SWISH(a=1)` (silu.cpp's own `x * sigmoid(x)`), admitted
  with no length floor (silu.cpp's own admission carried none). GELU is admitted as the central
  `GELU_SIGMOID` activation through `SWISH(a=1.702)` -- **not** through ACL's native `GELU`
  enumerator, which computes the erf form (`0.5 x (1 + erf(x/sqrt(2)))`) and differs from the
  swish/sigmoid form by up to ~2e-2 absolute (gelu.cpp's own prior comment, preserved verbatim in
  `aclPrimitives.cpp`); admitting the wrong ACL enumerator here would have silently changed sd's
  `gelu` op's output. Both rows are admitted by `aclDomainRejection` (`aclPrimitives.cpp`), which declines a call
  holding an element outside the vendor-exact domain before ACL runs and leaves it to the native op:
  `vendordomain::sigmoidTailTrusted` with a lower bound of -87 for SILU and -51 for the GELU sigmoid form, the same
  tail bounds oneDNN's `forwardDomainRejection` uses. The earlier post-call `aclSiluFixup` / `aclGeluSigmoidFixup`
  forms no longer exist (ADR-0184).
- **Generic Swish, prelu, bias_add, where have a row; hardsigmoid has none (ADR-0184).** The pinned ACL release has
  no `HARD_SIGMOID` `ActivationFunction` enumerator, and the `acl_activation_hardsigmoid` row ran
  `LINEAR(a=0.2,b=0.5)` then `LU_BOUNDED_RELU(a=1,b=0)` (`runArmBoundedAffineActivation`): two chained ACL calls for
  one op. The row and that function are deleted, so a hardsigmoid call runs the native op (`aclOps.cpp`,
  `armcomputeUtils.h`: an op for which ACL has no single vendor operation has no row). Generic
  (arbitrary-`beta`) Swish is the central `EpilogueActivation::SWISH`, a `KernelExprMath` composition of `MUL` and `SIGMOID`
  (`swish(x, beta)` in `KernelExpr.h`, reached by the "swish"/`Swish` row via
  `g.scalarParam(0)`); its `acl_activation_swish` row reuses the SAME `ActivationFunction::SWISH`
  enumerator SILU and GELU_SIGMOID already admit, with a runtime `a=activationAlpha` (classifier's
  `VendorActivationParamRule::ALPHA`) instead of either specific's fixed constant. prelu (identically
  shaped alpha only; a per-channel/broadcast alpha stays on the sealed lane) is the `acl_prelu` IDIOM
  row. bias_add is `acl_biasadd` (`binaryElementwiseMapping` over the ADD instance, bias-channel
  alignment resolved by `ElementwiseBinaryRegion.h`'s `BROADCAST` placement). where is `acl_select`
  (the new `AclSelectPrimitive`, NESelect-backed, `TernarySelectRegion.h`'s FULL/FULL/FULL mapping).
  None of the four needed the sealed lane's live `graph::Context` after all.
  `claimArmConvolutionEpilogue`/`armEpilogueActivationInfo` (confirmed zero callers) WERE deleted
  from `armcomputeUtils.cpp`/`.h`.

### 3b-E. DENSE_RECURRENCE/1 central projection

G7 listed `DENSE_RECURRENCE/1` as unprojected. Reading the code (not assuming) found the gap was
narrower than "missing": `RowProgramKind::DENSE_RECURRENCE` and `RowDispatch::denseRecurrence`
already existed, and classification was already wired -- `RowDispatchSelect.cpp` calls
`describeDenseRecurrenceContract` and sets `d.kind = RowProgramKind::DENSE_RECURRENCE` whenever a
row declares `denseRecurrenceExpansion != NONE`. The one real gap was that
`RowDispatch.cpp`'s `dispatchProgramMetadata` had no `case RowProgramKind::DENSE_RECURRENCE`, so no
classified row could ever reach a DELEGATE mapping. Fixed in three pieces:

- **`DenseRecurrenceContract.h`/`.cpp`**: added `gateAct`/`cellAct`/`outAct`,
  `gateAlpha`/`gateBeta`/`cellAlpha`/`cellBeta`/`outAlpha`/`outBeta`, `clipValue`,
  `linearBeforeReset` fields. `describeLstmLayer`/`describeGru` already compute these as local
  variables (via the pre-existing `decodeLstmLayerContract`/`decodeGruContract`) before folding
  them into the compiled `program` `ExprGraph` -- exposing them on the contract is a pure
  additive plumb-through, not a new decode, and avoids a vendor primitive ever having to
  reverse-engineer an activation id from a compiled graph shape (the "re-derive a fact from
  internal representation" pattern this ADR eliminates everywhere else).
- **`DenseRecurrenceRegionMapping.h`/`.cpp`** (new files): the DELEGATE-route `ProgramApiMapping`
  builder (`denseRecurrenceRegionMapping`) and shared decode (`decodeDenseRecurrenceRegion`) a
  future cuDNN/oneDNN/MIOpen `VendorPrimitive` calls instead of hand-parsing `callInts`/`callReals`
  itself, mirroring `LayoutRegionMapping.cpp`'s `passThroughAttribute` pattern. Because lstmLayer's
  `cI`/`Wp`/`bRc`/`seqLen` operands and `hL`/`cL` outputs are each independently optional per call
  (no fixed combination the way CONVOLUTION's bias/no-bias split has), the mapping sets
  `variadicOperands`/`variadicResults = true` (ADR-0159 G6) rather than a fixed-position operand
  list, and projects no `input_storage_0`/`output_storage_0` (no position is guaranteed fixed);
  `compute_type`/`storage_type` alone still pin the op's one storage dtype, the same as
  CONVOLUTION/POOL/RESAMPLE's own cases.
- **`RowDispatch.cpp`'s `dispatchProgramMetadata`**: added the `DENSE_RECURRENCE` case, modeled on
  CONVOLUTION/POOL (not MATMUL/SCAN): `result.inputs`/`result.outputs` are the row's full real
  (already-compacted) `0..N-1` range, `result.variadicInputs`/`variadicOutputs = true`, and seven
  pass-through attributes (`dense_recurrence_operand_roles` [9 ints, including the always-(-1)
  seqLen role -- see below], `dense_recurrence_output_roles` [3 ints], `dense_recurrence_activation_ids`
  [3 ints], `dense_recurrence_activation_params` [6 reals], `dense_recurrence_clip` [1 real],
  `dense_recurrence_flags` [1 int], `dense_recurrence_layout` [2 ints: direction, dataFormat]) carry
  which bound position plays which semantic role, exactly like CONVOLUTION's own
  `roles`/`extended_roles` attributes already do for its optional bias/length/historyOutput operands.
  `dense_recurrence_layout` was added after a first pass missed it: `mkldnn/lstmLayer.cpp`'s own
  `lstmLayerMKLDNN(..., params, ...)` reads direction/dataFormat from `params[0]`/`params[1]`, and
  the region had no equivalent attribute until this round. The operand-roles array's 9th slot
  (`seqLenMaskSrc`) carries the real role index whenever the native op's `hasSeqLen` is true (see
  below -- this was `-1` always in an earlier draft of this round, before the decline was removed).

**hasSeqLen/cellClip admission.** Converting the cuDNN hand file
surfaced a real risk in the draft above: `describeLstmLayer`/`describeGru` declined the WHOLE
contract whenever the native op's `hasSeqLen` was true, which would have silently erased cuDNN's
real v8-API seqLen capability the day its `VendorPrimitive` landed (cuDNN's existing hand
`PLATFORM_CHECK` admits `hasSeqLen` and `cellClip >= 0` today). Resolution: the shared,
plan-compiled contract must carry the full semantics and let each vendor's own `capability()`
decide, exactly the way `OperandBinding`/role-based projection already works everywhere else in
this ADR -- the contract is not the place capability floors belong. Fixed in
`DenseRecurrenceContract.cpp`:
  - `describeLstmLayer`/`describeGru` no longer decline on `args.hasSeqLen`; instead each now sets
    `c.seqLenMaskSrc = slot.wiring.inputSourceIndices[args.seqLenInput]` conditionally, mirroring
    the existing `hasInitC`/`bRcInput >= 0` pattern. `args.numInputs` (from the pre-existing,
    shared `decodeLstmLayerContract`/`decodeGruContract`, unchanged) already folds the seqLen slot
    into its count when present, so no index re-derivation was needed.
  - `cellClip` needed no contract-level change for either op: `c.clipValue = cellClip` (lstmLayer)
    and `c.clipValue = clip` (gru) were already unconditional, never declined at this level.
  - No `DenseRecurrenceContract.h`/`DenseRecurrenceRegionMapping.h` struct change was needed:
    `seqLenMaskSrc`/`seqLenInput` fields already existed from the original pass (projected but
    always `-1` until this fix).
  - `OneDnnLstmLayerPrimitive`/`OneDnnGruPrimitive::capability()` already declined
    `region.seqLenInput >= 0` and lstmLayer's `region.clipValue != 0.0` (ported directly from the
    hand `PLATFORM_CHECK`s during the Part 3 conversion below), so no behavior change for oneDNN.
    One latent bug found and fixed in the same pass: `OneDnnGruPrimitive::capability()` checked
    `gateAct`/`cellAct` against sigmoid/tanh defaults but never checked `clipValue` -- a call with
    explicit activation args that kept the default ids but set a real `clip >= 0` would have been
    wrongly admitted, since `gruLayerMKLDNN` takes no clip parameter at all and would have silently
    dropped it. Added `if (region.clipValue >= 0.0) return "oneDNN GRU has no cell-clip
    parameter";` (gru's sentinel convention is `clip < 0` means absent, the opposite of lstmLayer's
    `== 0.0` convention).

A second gap found by reading the actual oneDNN consumer (`mkldnn/lstmLayer.cpp`'s
`lstmLayerMKLDNN`, whose `params = {dataFormat, directionMode, cellClip, gateAct, ...}` vector
already carries both) before converting it: the region had no `direction`/`dataFormat` attribute
at all, even though `DenseRecurrenceContract` already carries both
(`DenseRecurrenceDirection`/`DenseRecurrenceDataFormat`). Fixed the same way as the activation
fields -- a new `dense_recurrence_layout` [2 ints] pass-through attribute (`DenseRecurrenceRegion`
struct, `decodeDenseRecurrenceRegion`, and the `RowDispatch.cpp` case all updated together) -- before
any vendor primitive could have silently ignored direction/layout and only been caught by a
parity test later.

**Done**: `mkldnn/lstmLayer.cpp` and `mkldnn/gru.cpp` converted to derived `OneDnnLstmLayerPrimitive`/
`OneDnnGruPrimitive` `VendorPrimitive` classes consuming `decodeDenseRecurrenceRegion`; the hand
`PLATFORM_IMPL`/`PLATFORM_CHECK(lstmLayer|gru, ENGINE_ONEDNN)` are deleted outright (not kept as an
unreachable fallback alongside), with `DECLARE_PLATFORM` removed from `mkldnnUtils.h` accordingly. The numerically
sensitive vendor-call bodies (`lstmLayerMKLDNN`, `gruLayerMKLDNN`) are byte-for-byte unchanged --
only the parameter-extraction glue moved from `RecurrentLayerContract.h`'s eager
`describeEagerLstmLayerContract` (reading `graph::Context`) to `decodeDenseRecurrenceRegion(call)`
(reading the resolved call's attributes). New header `onednnDenseRecurrencePrimitives.h` declares
the two accessors, registered from `onednnOps.cpp` via `kernelspec::delegate(...)`.

**Also done**: `cudnn/lstmLayer.cu`/`gru.cu` are converted to derived `CudnnLstmLayerPrimitive`/
`CudnnGruPrimitive` `VendorPrimitive` classes consuming the same `decodeDenseRecurrenceRegion`,
handling the host-side sequence-length staging and CUDA-graph-capture coupling
(`block.launchContext()`, `DebugHelper::streamIsBeingCaptured`) inside `run()`. The hand
`PLATFORM_IMPL`/`PLATFORM_CHECK(lstmLayer|gru, ENGINE_CUDA)` are deleted; `capability()`/`run()`
replace them directly. MIOpen has the same pair (`MiopenLstmLayerPrimitive`/`MiopenGruPrimitive`,
`miopenPrimitives.cpp`), plus `MiopenElmanRnnPrimitive`/`CudnnElmanRnnPrimitive` for
`static_rnn`/`dynamic_rnn`. seqLen/cellClip parity cases are covered by
`DenseRecurrenceCudnnParityTest.java`.

**Elman RNN scope -- included, not deferred (2026-10-30, corrected).** `static_dynamic_rnn.cu`'s
own banner comment is direct evidence the vendor primitive shape matches: "cuDNN `CUDNN_RNN_TANH`
with `CUDNN_RNN_DOUBLE_BIAS` computes the same cell" as `CUDNN_LSTM`'s `W`/`R`/`bW`/`bR` layout,
just a strict subset (`ElmanRnnContract`: x, Wx, Wh, b, optional h0; outputs h, hFinal -- no cI,
Wp, bRc, and one activation instead of three). Because every DENSE_RECURRENCE/1 operand/output is
already role-based and variadic (absent roles are `-1`, G6), admitting Elman RNN needs no change to
`DenseRecurrenceRegionMapping`/`RowDispatch.cpp`'s projection at all -- only a fourth
`DenseRecurrenceOpKind` and a `describeElmanRnn` arm in `DenseRecurrenceContract.cpp`. An earlier
draft of this section deferred Elman RNN because `static_rnn`/`dynamic_rnn` have no `KernelSpec`
row or DSP-plan classification today (hand-`PLATFORM_IMPL`-only eager ops) -- that deferral was
wrong: a missing `KernelSpec` row is work to do, not a reason to skip it. Scheduled as the next
piece of this item once the lstmLayer/gru oneDNN+cuDNN conversion (Part 3 below) and its parity
tests (Part C) are green: add a `DenseRecurrenceExpansion::ELMAN_RNN` member to `KernelSpec.h`
(batched into the same edit as any other pending `KernelSpec.h` change, so the
maximum-blast-radius header rebuilds once, not twice), author the `static_rnn`/`dynamic_rnn` row
and native-slot wiring, classify it through the existing DSP machinery, and add op-local
`addTraits()` implementations on `static_rnn`/`dynamic_rnn` themselves (never `OpTraitTable.cpp`,
which is legacy per this repo's trait-authority convention).

### 3c. oneDNN convolution rows were dead; hand files deleted

A delegation audit found that `DerivedDelegationHelper.cpp`'s `registerDerivedDelegationHelpers`
(~366-374) keeps an already-registered hand helper and records the row `HAND_WRITTEN` whenever
`registrator.hasHelper(row->descriptorHash, engine)` is true for that (op, engine) pair -- this
gate is per-op, not per-dtype-combo, so retaining a hand fragment for even one uncovered dtype
combination shadows the row for every dtype combination of that op. `onednnConvolution.cpp`'s
CONVOLUTION/1 rows (added across earlier rounds, including the mixed FLOAT32/BFLOAT16 and
INT8/UINT8 quantized rows) were registering correctly but never resolving, because
`conv2d.cpp`/`conv3d.cpp`/`depthwiseConv2d.cpp`/`deconv2d.cpp`/`deconv3d.cpp` each still registered
a hand `PLATFORM_IMPL`/`PLATFORM_CHECK` for the exact same (op, engine) pair. Those five files
(plus `deconv2d_tf.cpp`, covered by the existing `CONV_IM2COL_GEMM_BP`/`"Conv2DDataBackward"` row)
are **deleted**. `conv3dnew`/`conv3dnew_bp` and `depthwise_conv2d`/`depthwise_conv2d_bp` resolve
through the SAME rank-agnostic rows as `conv2d`/`conv2d_bp` (dispatch matches the classified
KernelSpec body shape via `kernelspec::isDenseConvRow`, not an op-name-tied entry string -- see
`FusionPass.cpp`'s `denseConvolutionSlot`, Section 3c below). `DerivedDelegationHelperParityTest`
now asserts the census records `DERIVED` (not `HAND_WRITTEN`) for all eleven forward/backward op
names across these six files.

**Local epilogue claiming removed, and no central claim replaced it.** All five hand files (and no other caller) called
`claimOnednnConvolutionEpilogue` (`mkldnnUtils.cpp`/`.h`), a per-op wrapper around
`kernelspec::claimEpilogue(EpilogueProducer::CONVOLUTION, ...)`/`admitEpilogue` that bypassed the
central profile. It is deleted. This round routed the conv epilogue (bias, activation, residual) through
`DelegationMappedExecutor::executeMappedCall`, which claimed and admitted it against an
`OneDnnConvolutionPrimitive::epilogueProfile()` and passed it to `runWithEpilogue()`. ADR-0184 removed that central
claim too: a bias, activation or residual that a neighbouring DSP slot offers is not part of the convolution op, and a
delegation row is one vendor op. No convolution primitive has an epilogue profile or a `runWithEpilogue` now.
`DelegatedOp::epilogue` exists only on `CONTRACT_EPILOGUE/1` rows (`registerDelegationBackend`, `DelegationBackend.cpp`
throws on a row that breaks that rule in either direction), and `claimEpilogue` has two callers, the native cuBLASLt
matmul (`helpers/cuda/MmulHelper.cu`) and the Vulkan GEMM (`helpers/vulkan/MmulHelper.cpp`). A convolution row runs the
convolution alone and every chain member executes as its own op.

**Fusion proof, now a no-elision proof.** `FusionPass.cpp` pass 5b (`CONVOLUTION_BIAS_ACTIVATION`) still forms the
chain from `kernelspec::isDenseConvRow` plus the row's own
`convolutionDataInput`/`convolutionSpatialRank`/`convolutionChannelsFirst` decode, and still records the offer on the
producer slot; it was never conv2d-specific. No convolution path consumes that offer, so
`DspConvolutionEpilogueFusionParityTest` (`frameworks/samediff/dsp`) asserts the opposite of what this round first
proved. Across the OWN_BIAS / BIAS_ADD / TRAILING_ADD / NO_BIAS chains, the RELU / GELU activations, the
`ExtendedActivation` family (including the CLAMP family `RELU6` / `HARD_TANH` / `CLIP_BY_VALUE`) and the
`RESIDUAL_ONLY` / `RESIDUAL_THEN_SIGMOID` / `SIGMOID_THEN_RESIDUAL` orders, every result equals the independent eager
reference and no `EPILOGUE_ELIDED_SKIP` diagnostic fires, because that marker is written only for a member a consumer
applied (`NativeDynamicShapePlan_slotexec.cpp`). The `depthwise_conv2d` and `conv3dnew` cases in the same file carry the
same assertion.

**`xw_plus_b.cpp` -- forward converted; `xw_plus_b_bp` has no oneDNN row.** `delegationCore1`'s
centralization landed (the oneDNN primitives read the central `kernelspec::decodeOfferedActivationRegion` and
`kernelspec::epilogueCacheKey` directly). Confirmed by reading
`DelegationBackend.cpp`'s `chain()` (~420-424): whenever a `CONTRACT/1` call carries
`contract_presentation` -- `RowDispatch.cpp` (~467) attaches it unconditionally for every such
call -- the central executor reshapes left/right/output through the `contractPresentation`
`OperandAdapter` (the `{batch, rows, cols}` fold, `decodeContractPresentation`/
`ContractPresentationFold`, `DelegationBackend.h` ~268-296) *before* any vendor `run()`/
`capability()` sees the operands; the `transpose` attribute's `transposedLastTwo` adapter
similarly presents weights pre-transposed into canonical `[K,N]` order as a strided view. This is
exactly `xw_plus_b.cpp`'s own hand-rolled `foldedRowStride`/`foldedUserMd` fold and transpose-via-
permuted-strides, just applied centrally for every `CONTRACT/1` row instead of once per op. So
`OneDnnMatmulPrimitive`'s existing `dnnl::matmul` + post-op path (`runMatmul`) computes the
identical `x @ W(^T) + bias [+ epilogue]` the hand file's `dnnl::inner_product_forward` did.
Deleted: `getOneDNNDataType`'s forward-only callers, `foldedRowStride`/`foldedUserMd`,
`claimOnednnXwPlusBEpilogue`, `xwPlusBiasMKLDNN`, and `PLATFORM_IMPL`/`PLATFORM_CHECK(xw_plus_b,
ENGINE_ONEDNN)`. The existing `{"xw_plus_b", MATMUL, 3, MatmulExpansion::GEMM}` row now derives.
`xw_plus_b_bp` is **not** converted, and has no oneDNN row (ADR-0184): `OneDnnMatmulPrimitive` has no
backward/gradient shape at all (`CONTRACT/1`/`CONTRACT_EPILOGUE/1` are both forward-only), while the hand file's
`xwPlusBiasBp` needed `dnnl::inner_product_backward_weights` *and* `inner_product_backward_data` to produce three
gradient outputs (`dLdx`, `dLdw`, `dLdb`), and the `DelegatedComposition` that replaced it for a time (two `CONTRACT/1`
steps and a `REDUCE/1` step, below) was several vendor calls for one op. The hand
`PLATFORM_IMPL`/`PLATFORM_CHECK(xw_plus_b_bp, ENGINE_ONEDNN)` are deleted, no composition replaces them, and
`mkldnn/xw_plus_b.cpp` now contains only the note that `xw_plus_b_bp` runs natively.

**`selu.cpp` -- deleted; neither SELU row survives (ADR-0184).** SELU exists centrally
(`EpilogueActivation::SELU = 15`, `EpilogueDescriptor.h`/`.cpp`'s `classifyActivation`, populating
`activationScale`/`activationAlpha` with the lambda/alpha constants) -- contrary to this same
round's Accelerate-side comment (`accelerate/elementwise.cpp` ~212) claiming "no EpilogueActivation
member exists for it"; that claim is stale/wrong. dnnl has no selu algorithm: the forward would be `eltwise_elu(alpha)`
with a trailing `eltwise_linear(lambda)` post-op, and `selu_bp` an `eltwise_backward` plus a second scaling pass (the
backward primitive has no post-ops attribute). Neither is one vendor kernel for the op, so `oneDnnOps()` (`onednnOps.cpp`)
registers no SELU row and `selu` and `selu_bp` run natively. The post-call `seluFixup` / `seluBpFixup` and the
`kSeluF32NegativeBound` they carried are gone. `selu.cpp` stays deleted.

*Amended 2026-11-25:* the unreachable SELU forward plumbing is removed too: the `kOnednnActivationTable` SELU row, the
`OnednnEltwiseAlgorithm::hasTrailingLinear` / `trailingScale` pair, `buildEltwiseForward`'s trailing post-op, the
`OneDnnEltwisePrimitive::capability` SELU cases, and `VendorActivationRow::hasTrailingLinearScale` (`TrailingLinearScale`,
`VendorActivationMap.h`), which only that row set. `DerivedDelegationHelperParityTest` states selu as having no oneDNN
row.

**`erf.cpp` -- converted.** Implemented via Intel MKL VML (`vsErf`/`vdErf`/`vsErfc`/`vdErfc`), not
`dnnl::eltwise_forward` -- there is no dnnl algorithm for erf/erfc to bind a row to, so this is a
VML-backed `VendorPrimitive` (`OneDnnVmlErfPrimitive`, `onednnPrimitives.cpp`/`.h`) registered on
the same `ENGINE_ONEDNN` adapter like every dnnl-backed row (`registerDerivedDelegationHelpers`, no
`PLATFORM_IMPL`), gated behind `#ifdef HAVE_MKL_VML` exactly as the deleted hand file was. Two
`ELEMENTWISE/1` UNARY_MATH rows per dtype (`unaryElementwiseMapping(..., ExprOp::ERF/ERFC, ...,
approximateTranscendental=true)`, FLOAT32 and DOUBLE -- DOUBLE is admitted here unlike every
dnnl-eltwise row in this file, since the primitive is VML, not a dnnl CPU eltwise primitive that
cannot create an f64 descriptor). `run()` distinguishes ERF from ERFC off the classified call's own
`unary_op` attribute (`ExprOp::ERF` vs `ExprOp::ERFC`, added to `classifyUnaryMathDispatch`'s
direct-unary set) rather than a second row-specific literal. `erf.cpp` is deleted.

**Reciprocal/RSqrt/Square/Cube -- central classifier unified under POW+exponent.**
`classifyUnaryMathDispatch` (`RowDispatch.cpp`) originally reported only `ExprOp` (`MUL` for
square, `DIV` for reciprocal), which collides once RSqrt and Cube both need to share the signal
(RSqrt's body is `DIV(CONST_F(1), STORAGE_ROUND(SQRT(x)))`; Cube's is
`STORAGE_ROUND(MUL(STORAGE_ROUND(MUL(x,x)), x))` -- both distinct shapes, but the *reported*
`ExprOp` for reciprocal/rsqrt would otherwise both be `DIV`, and square/cube both `MUL`). Fixed by
adding an explicit `exponent` out-parameter: every constant-exponent power idiom now reports
`op=ExprOp::POW` with `exponent` 2.0 (square), 3.0 (cube), -1.0 (reciprocal), -0.5 (rsqrt); direct
unary ops (`NEG`/`ABS`/`SQRT`/...,/`ERF`/`ERFC`) keep reporting their own raw `ExprOp` with
`exponent` left at 0.0. `unaryElementwiseMapping` gained a trailing `exponent` parameter, added as
a `reals("unary_exponent", {exponent})` constraint alongside the existing `ints("unary_op", {op})`
-- a row match now requires both to agree, so square/cube/reciprocal/rsqrt no longer collide under
one `ExprOp`. The `mapIsReciprocalSqrt` RMS-norm lineage matcher (`ProgramIdioms.cpp`) was left
untouched (narrower, proven-correct already, unrelated risk surface) in favor of a dedicated
structural match added directly in `classifyUnaryMathDispatch`.
- Reciprocal (`eltwise_misc.cpp`): the hand function's own comment had already measured it exact
  (bit-identical to native over the whole domain, no fix-up). Deleted; now the
  `unaryRow("eltwise_reciprocal", ExprOp::POW, "eltwise_pow", 1.0, -1.0, ...)` row in `onednnOps.cpp` (dnnl
  `eltwise_pow(alpha=1, beta=-1)`, which computes `alpha / x`). RSqrt has no row (ADR-0184): `eltwise_pow` at
  `beta=-0.5` is a general power (`pow(-0, -0.5)` is +inf where native's `1 / sqrt(-0)` is -inf, and it rounds once where
  native rounds twice), and `eltwise_sqrt` chained into `eltwise_pow(beta=-1)` is two vendor calls for one op, so rsqrt
  runs the native op (`unaryRow`'s comment in `onednnOps.cpp`).
- Square (`onednnOps.cpp`, `accelerateOps.cpp`, `aclOps.cpp`): all three already-registered rows
  updated to classify as `POW`/`exponent=2.0` instead of bare `MUL` (no vendor algorithm change at
  that step -- Accelerate keeps `vDSP_vsq`, ACL keeps its existing square call; oneDNN's square moved to
  the `integerPowRow` form in the next item).
- Cube/square: the measurement above was correct (`eltwise_pow`
  at beta=3 is 36/256 1-ulp off), but the conclusion "keep the hand file" was wrong -- the
  hand file's OWN bit-exact recipe (`dnnl::binary(binary_mul)` + a `binary_mul` post-op,
  `(x*x)*x` in one primitive) is itself expressible centrally, since it is not a oneDNN special
  case at all: it is "an integer exponent means repeated multiplication, not a general power
  algorithm" -- true for every delegation backend's own power primitive, not just oneDNN's.
  `kernelspec::integerPowMultiplySteps(double exponent)` (`RowDispatch.h`/`.cpp`) is the one
  shared place that fact now lives: 1 step for square (`exponent=2.0`), 2 for cube
  (`exponent=3.0`), 0 otherwise (reciprocal/rsqrt, which stay on `eltwise_pow` -- a true inverse/
  inverse-sqrt, not an integer power, so this decomposition does not apply to them). oneDNN's
  `onednnOps.cpp` gained `integerPowRow(entry, exponent)`, replacing square's old
  `eltwise_square`-algorithm row and adding cube's row for the first time, both routed through a
  NEW shared `onednnPrimitives.cpp` primitive (`IntegerPowMultiplyArtifact`/
  `buildIntegerPowMultiply`/`runIntegerPowMultiply`): one `dnnl::binary(binary_mul)` primitive_desc
  with `steps - 1` chained `binary_mul` post-ops, generalizing the deleted cube hand file's exact
  shape to an arbitrary step count. Because the x64 JIT binary kernel can flush a subnormal `x*x`
  intermediate under FTZ/DAZ where the OLD `eltwise_square` algorithm never did, square carries the
  SAME trusted-domain rule cube's hand file always needed -- a correctness requirement the naive
  "just swap the algorithm" reading of this task would have missed. It is a pre-call admission,
  `repeatedProductDomainRejection` (`onednnPrimitives.cpp`, over `vendordomain::unaryRejection`): `x` and every
  partial product must be zero or normal and finite, otherwise the call declines before the vendor runs and native
  computes it. The post-call `integerPowMultiplyFixup` this item first landed with no longer exists (ADR-0184).
  `eltwise_misc.cpp`'s cube hand file (`cubeMKLDNN`,
  `PLATFORM_IMPL`/`PLATFORM_CHECK(cube, ENGINE_ONEDNN)`) is deleted.
- Parity: `OneDnnHelperParityTest` gained `squareIsBitExact`/`cubeIsBitExact`/
  `reciprocalIsBitExact`/`rsqrtIsBitExact` (raw `Float.floatToRawIntBits` comparison against the
  non-helper path, not tolerance-based); `squareIsBitExact`/`cubeIsBitExact` sweep 256 values
  (`seqFloats(256, -12.75f, 0.1f)`, crossing zero and the subnormal-square range
  `repeatedProductDomainRejection` declines) per the lead's explicit request for a 256-value 0-ulp cell.

**`xw_plus_b_bp` composition -- removed; superseded by ADR-0184.** This round built a `DelegatedComposition`
mechanism (`graph/kernelspec/DelegatedComposition.h` + `impl/DelegatedComposition.cpp`: `CompositionStep`,
`admitComposition`, `runComposition`, `buildXwPlusBBackwardComposition`, and a `registerDelegatedCompositions` hook in
`registerDerivedDelegationHelpers`) that served `xw_plus_b_bp` as two `CONTRACT/1` steps (`dLdx = dLdz . w^T`,
`dLdw = x^T . dLdz`) and one `REDUCE/1` step (`dLdb`) over the oneDNN matmul and reduction rows. A delegation row is one
vendor op, and no output is assembled from the results of several vendor ops (ADR-0184 decision 1 and its
Implementation note), so the mechanism, its builders and the registration hook no longer exist: no source under
`libnd4j/` names `DelegatedComposition`, and `xw_plus_b_bp` runs the native op. The same removal covers the `sconv2d`,
`mergeadd` and `dot_product_attention_v2` compositions described below. The oneDNN and cuDNN matmul and reduction rows
this round added stay, each one vendor op.

- **cuDNN**: cuDNN has its own CONTRACT/1
  row (`CudnnMatmulPrimitive`, `cudnnPrimitives.h`/`.cu`/`cudnnOps.cu`'s `cudnnMatmulRows()`) --
  FLOAT32 storage/compute always, HALF storage computed at FLOAT32 when
  `cudnnMatmulComputesHalf()` (`CudnnVersionProvider`'s `FLOAT16_COMPUTE` capability) holds -- built
  on `cudnn_graph.h`'s backend descriptor graph API (`cudnnBackendCreateDescriptor` family), the one
  row family in the file not built on the legacy per-call `cudnnXDescriptor` family every other
  cuDNN primitive here uses, because that legacy API has no GEMM entry point. Batch dims broadcast
  through the backend graph API's own per-tensor strides (no broadcast attribute of its own exists --
  `CUDNN_ATTR_OPERATION_MATMUL_IRREGULARLY_STRIDED_BATCH_COUNT` is `CUDNN_DEPRECATED_ENUM` precisely
  because an ordinary `CUDNN_BACKEND_TENSOR_DESCRIPTOR`'s own `CUDNN_ATTR_TENSOR_STRIDES` already
  expresses it): a batch axis whose real size is 1 against a larger output extent is inflated to that
  extent with a zero stride (`backendTensorDimsStrides`, `cudnnPrimitives.cu`), covering rank-
  mismatched batch prefixes (left-padded with 1, same as a plain 2D operand's implicit batch of one)
  and size-1 broadcast alike, numpy/`matmul`-style. A third row adds BFLOAT16 storage computed at
  FLOAT32, gated by `cudnnMatmulComputesBfloat16(deviceId)` -- the one sm -> capability derivation the
  Triton and NVRTC/PTX GPU-JIT lanes already share (`applyCudaSmCapabilities`, `DeviceProfile.h`),
  sm_80+ (Ampere) only -- read per call from the operand's own device, never at registration time:
  unlike HALF's library-version gate, BFLOAT16 support is a per-device hardware fact, so the row is
  always registered (like FLOAT32) and `CudnnMatmulPrimitive::capability()` alone declines it on a
  pre-Ampere device. REDUCE/1 now also
  covers the bare MAX/MIN monoid (`reduce_max`/`reduce_min`, FLOAT32/DOUBLE, through the SAME
  `CudnnReducePrimitive`/`reduceTensorCUDNN` SUM/MEAN/PROD/NORM1/NORM2/AMAX already used) beside the
  already-present SUM/MEAN/PROD/NORM1/NORM2/AMAX rows; fixing the MAX/MIN dispatch arm also surfaced
  that `reduceTensorCUDNN` had hardcoded `CUDNN_PROPAGATE_NAN` for every reduce op, including the
  already-landed AMAX/norm_max (MAX monoid) rows, when `RowDispatch.h`'s own reduceRegionMapping/
  reducePreMapRegionMapping contract pins MAX/MIN monoid rows to skip-to-identity -- `reduceOp` now
  selects `CUDNN_NOT_PROPAGATE_NAN` for MIN/MAX/AMAX and `CUDNN_PROPAGATE_NAN` otherwise. cuDNN has no
  `xw_plus_b` or `xw_plus_b_bp` row at all (no file under `platform/cudnn` names either op): the gradient triple is
  not one vendor op, so it runs natively.

### 3d. cuDNN SILU row and Accelerate FILL/UNARY_MATH shadow cleanup

**cuDNN `silu` was a numerics bypass, now a row.** `transform.cu`'s `PLATFORM_IMPL(silu,
ENGINE_CUDA)` ran `CUDNN_ACTIVATION_SWISH` unconditionally with no `approximateTranscendental`
permission check -- unlike every other vendor-transcendental activation in this file family
(oneDNN's ELU/SOFTPLUS rows, cuDNN's own sigmoid/tanh rows a few lines away in `cudnnOps.cu`),
which all declare the permission explicitly. Fixed: `CudnnActivationPrimitive` (`cudnnPrimitives.h`/
`.cu`) gained a `CUDNN_VERSION >= 8000`-gated `SILU` case (`activationSiluCUDNN`, lifted verbatim
from the deleted hand body, including the `CUDNN_VERSION >= 8200` explicit
`cudnnSetActivationDescriptorSwishBeta` call), and `cudnnOps.cu`'s `cudnnElementwiseRows()` gained
three `elementwiseRegionMapping(..., EpilogueActivation::SILU, /*approximateTranscendental=*/true)`
rows (HALF/FLOAT32/DOUBLE). `transform.cu`'s hand `PLATFORM_IMPL`/`PLATFORM_CHECK(silu,
ENGINE_CUDA)` pair is deleted; `DECLARE_PLATFORM(silu, ENGINE_CUDA)` in `cudnnUtils.h` is left
unused-but-harmless, matching the precedent already set for `relu`/`sigmoid`/`tanh`/`elu_bp` in the
same header. Verified with `check_syntax.py --backend cuda-cudnn` (PASS for `cudnnOps.cu`,
`transform.cu`, `cudnnPrimitives.cu`; the header `cudnnPrimitives.h` itself hit a tool-side
dependents-discovery failure unrelated to this change, but both of its including `.cu` TUs passed).
No full native build was run this pass against a cuDNN-enabled profile -- see the note at the end
of Section 5.

**Accelerate `fill` shadow deleted.** `accelerateOps.cpp`'s own provenance comment claimed
`utilities.cpp`'s hand `PLATFORM_IMPL`/`PLATFORM_CHECK(fill, ENGINE_ACCELERATE)` pair was "removed
in this same change" when the derived `FILL/1` row (`fillMapping`/`AccelerateFillPrimitive`) was
added, but the pair was still present in the tree. Deleted now, so the derived row (previously
recorded `HAND_WRITTEN` by `DerivedDelegationHelper.cpp`'s `registrator.hasHelper()` check) can
register and run.

**Accelerate's 15 approximate UNARY_MATH rows were dead; `transcendental.cpp`/`trigonometric.cpp`
deleted.** `accelerateOps.cpp`'s own comment called these two files' `PLATFORM_TRANSFORM_STRICT_IMPL`/
`CHECK` pairs (Exp/Log/Expm1/Log1p; Sin/Cosine/Tan/ASin/ACos/ATan/Sinh/Cosh/ATanh/ASinh/ACosh) "an
architecturally distinct dispatch path this ADR does not cover, left untouched" -- that claim does
not hold up: `platform_boilerplate.h`'s `PLATFORM_TRANSFORM_STRICT_IMPL` macro registers via
`OpRegistrator::registerHelperLegacy` on `(LegacyOpFamily::TRANSFORM_STRICT,
transform::StrictOps::<Op>, ENGINE_ACCELERATE)` -- the EXACT slot `unaryElementwiseMapping`'s rows
reach through `DerivedDelegationLegacyHelper` (`DerivedDelegationHelper.cpp`'s
`kDerivedLegacyFamilies` bridge, ADR-0155 Section 9, same file's own "legacy ~408" shadow check
used for every other backend's legacy ops in this ADR). The hand pairs register first and win;
`registrator.getPlatformHelperLegacy(...)` finds them and the census records all 15 derived rows
`HAND_WRITTEN`, never `DERIVED`. Both files are deleted (their only other content -- `Pow` in
`transcendental.cpp` -- was already removed by an earlier pass). `accelerateOps.cpp`'s provenance
comment is corrected in place. `kAccelerateTrigMinElementsPerThread`/
`kAccelerateExpLogMinElementsPerThread` are left declared-but-unused in `accelerateUtils.h` (header
edits avoided per the header-discipline rule; same precedent as the unused `DECLARE_PLATFORM(Pow,
ENGINE_ACCELERATE)`). `PlatformRegistrationSourceTest.accelerateLegacyTransformsUseTypedFamilyRegistrations`
and `OpenVinoPlatformExactNamesSourceTest.namedPowerHelpersRegisterTheActualBinaryDeclaration`
(platform-tests) asserted file content from the now-deleted files; both updated to assert the
files are gone instead. Neither Accelerate nor Apple tooling exists on this host; these two
deletions were verified by hand (twice, against the registration-mechanics trace above and the
vendor API docs already embedded in the deleted files' own comments), never by a build.

**Not attempted this pass (explicitly deferred, not silently dropped):**
- cuDNN `DEPTHWISE_IM2COL_GEMM`/`DECONV_GEMM_COL2IM` rows (`depthwiseConv2d.cu`, `deconv2d.cu`,
  `deconv3d.cu`). `CudnnConvolutionPrimitive::capability()` explicitly declines
  `region.depthMultiplier != 0` today (`cudnnPrimitives.cu` ~804); depthwise needs a grouped-conv
  descriptor path (`cudnnSetConvolutionGroupCount`, a `filterDims[1] = iC / groupCount` weight
  layout distinct from the dense `[oC,iC,k...]` the existing forward/backward artifacts assume) and
  the native depthwise weight permutation oneDNN's `DepthwiseForward`/`DepthwiseBackward` tuples
  already handle (`onednnConvolution.cpp` ~726-743) as the reference. Deconv needs the
  backward-data-as-forward substitution (`cudnnConvolutionBackwardData` driving what the native op
  presents as a forward call) layered onto `CudnnConvolutionPrimitive::runBackward`'s existing
  artifact/algorithm-selection code. Both are real, correctness-sensitive new vendor code (wrong
  weight-layout assumptions silently produce wrong numbers, not a compile error) that this pass did
  not write un-benchmarked and un-tested against real GPU data; see gap G19 below.
- MIOpen's asymmetric-pad `OperandAdapter` (shared by `conv2d.cpp`/`conv3d.cpp`/MIOpen's own
  `miopenCausalPrePad`, and cuDNN's `cudnnPrimitives.cu` ~793-798 symmetric-padding decline) was
  not designed or written this pass; see gap G20. The `MiopenConvolutionPrimitive::epilogueProfile()` this
  item also named is not part of the contract (ADR-0184): a convolution row carries no epilogue, and
  `epilogueProfile()` has no definition or caller anywhere under `libnd4j/`.
- MIOpen `softmax.cpp`'s `log_softmax_bp` -> `NormRegionKind::LOG_SOFTMAX_BP` row. The file's own
  comment (added by an earlier pass) already states the blocker precisely: "`NormRegionKind::
  LOG_SOFTMAX_BP` has no confirmed `NORM/1` operand order yet." This pass did not do the
  `NormContract.h`/`NormRegion.cpp` study needed to confirm one safely; see gap G21.
- MIOpen `depthwiseConv2d.cpp` -> a `DEPTHWISE_IM2COL_GEMM` row: same grouped-conv weight-layout gap
  as cuDNN above, not attempted; see gap G19.
- Accelerate `elementwise.cpp` (LEAKY_RELU/SELU/SOFTPLUS/HARD_SIGMOID/SOFTSIGN rows),
  `gradients.cpp` (5 `*_bp` entries), `layer_norm.cpp`/`batchnorm.cpp` (NORM rows), `conv1d.cpp`/
  `conv2d.cpp` (window rows, `conv2d_bp`), `comparison.cpp` (max/min/clipbyvalue rows), and the BNNS
  `EpilogueConsumerProfile` for conv/matmul: `accelerateOps.cpp`'s own "NOT ported" ledger (its
  header comment, lines ~68-136) already lists every one of these with a specific, already-studied
  blocking reason (NaN/tie-pick behavior undocumented without execution for max/min/clipbyvalue;
  `NormRegionKind` classification needing more study for layer_norm/batchnorm; no
  `CONTRACT_EPILOGUE/1` builder yet for BNNS fusion). None of those blockers were resolved this
  pass; none of these files were touched. ADR-0184 settles the list by its one-row-one-vendor-op rule instead:
  the activations other than RELU / CLAMP / TANH, the gradients elu_bp, selu_bp, softplus_bp and softsign_bp,
  softmax, layer_norm and batchnorm are not Accelerate rows (each chains vendor calls or finishes in native code;
  see Status), and there is no BNNS
  epilogue profile to build, because `acceleratePrimitives.h` states that no Accelerate row is a
  `CONTRACT_EPILOGUE/1` row or names an epilogue profile (BNNS convolution reads its bias as an ordinary
  `CONVOLUTION/1` operand).

### 3e. LAYOUT/1 and RESAMPLE/1 region-mapping builders; the dense-operand admission rule

- **The regression that motivated this section.** oneDNN's `reorder` primitive silently
  mis-materializes a non-contiguous permuted VIEW: the CPU vision-encoder patch-embedding weight
  permute `[768,3,16,16] -> [16,16,3,768]` (a real SmolDocling checkpoint) produced `0.00411987`
  where the correct (and CUDA-agreeing) value is `0.01147461`, corrupting every downstream vision
  feature into degenerate VLM output. `transpose.cpp`'s existing fix bypasses oneDNN's reorder
  entirely for every PERMUTE/TRANSPOSE call, unconditionally materializing through
  `NDArray::permute` + `assign` instead (the same path the generic op uses, correct for any input
  layout). `split.cpp` hit the identical bug class and fixed it a different way: densify
  (`dup('c')`) a non-contiguous input before handing it to oneDNN's reorder, rather than bypassing
  oneDNN. Both fixes pre-date this pass and were previously vendor-local, undocumented outside
  their own file comments.
- **Central rule, generalized.** `DelegationBackend.h` gained `denseInDeclaredOrder()`: an
  `OperandAdapter` that REJECTS (declines centrally, falls back to native/generic) a non-C-or-F-
  contiguous operand, the reusable form of transpose.cpp's bypass for any vendor primitive whose
  reorder is not proven correct even on a freshly-materialized copy. A vendor whose primitive CAN
  tolerate an arbitrary-stride operand by first materializing a correct dense copy (split.cpp's own
  fix) binds the EXISTING `denseAs()`/`denseC()` adapters instead (confirmed already implemented in
  `DelegationBackend.cpp`'s `DenseAs` class before this pass -- no new vendor-local `dup()` was
  needed or added). This pass's own oneDNN LAYOUT migration below does not yet bind
  `denseInDeclaredOrder()` anywhere: PERMUTE/TRANSPOSE keeps the exact pre-existing native-bypass
  body (never reaches oneDNN's reorder at all, so the rule is vacuously satisfied), and
  SQUEEZE/FLATTEN/FLATTEN_2D keep their own pre-existing, narrower C-order-only
  `denseRowMajorPair` check (widening to the broader C-or-F `denseInDeclaredOrder()` would be a
  real correctness regression for these three: their flat 1-D `dnnl::reorder` copy assumes
  C-order element sequencing, so an F-order operand would silently copy elements in the wrong
  order). `denseInDeclaredOrder()`'s first real caller is intended to be a future
  real-oneDNN-reorder PERMUTE/TRANSPOSE rewrite (currently out of scope -- no build verification
  was available this pass to prove one correct) or split.cpp's own eventual migration.
- **`LayoutRegionMapping.h`/`.cpp`** (new, sibling to `ScanFillRegionMapping.h`'s pattern):
  `permuteLayoutMapping`/`flatCopyLayoutMapping` build a `LAYOUT/1` `ProgramApiMapping` for the
  FIXED-arity (one input, one output) sub-kinds only -- PERMUTE, TRANSPOSE, and the RESHAPE-family
  aliases that perform a real copy (SQUEEZE, FLATTEN, FLATTEN_2D). CONCAT (variadic inputs) and
  SPLIT/SPLIT_V/UNSTACK (variadic outputs) are explicitly NOT covered -- see G6's updated row;
  inventing a variadic-arity convention for `ProgramApiMapping.operands`/`.results` without
  coordinating with centralRegions1/delegationCore1 was judged too large a unilateral design
  decision for this pass. Every attribute LayoutContract.h already decodes for these sub-kinds
  (`permutation`, `flatCopy`, `fortranOrderFlatten`) passes through unchanged, plus the full
  per-operand `input_shape_0`/`input_strides_0`/`input_order_0`/`output_shape_0`/
  `output_strides_0`/`output_order_0` set (the same names `scanRegionMapping` already uses) so a
  vendor can bind `denseInDeclaredOrder()` against real shape/stride data once it has a primitive
  that needs it. **Caveat:** `RowDispatch.cpp`'s `dispatchProgramMetadata` has no `LAYOUT/1` case
  yet (unlike `PREFIX_SCAN/FILL/RESAMPLE`, which already existed before their vendor-facing
  builders were written) -- centralRegions1 owns that central dispatch wiring concurrently with
  this pass. This builder's attribute names are this pass's best-effort match to the established
  convention, NOT yet confirmed against a landed `LAYOUT/1` dispatch case; reconcile the two before
  trusting any LAYOUT/1 row to actually resolve end to end.
- **`ResampleRegionMapping.h`/`.cpp`** (new): `resampleRegionMapping` builds a `RESAMPLE/1`
  `ProgramApiMapping` for oneDNN resize / ACL resize_nearest / cuDNN spatial_transformer.
  `RESAMPLE/1` is lower-risk than LAYOUT/1: `RowDispatch.cpp`'s WINDOW/non-pooling branch already
  produces this exact semantic and attribute set (`method`/`input_shape`/`output_shape`/
  `data_layout`/`coordinate_transform`/`spatial_scales`/`index_rounding`/`arithmetic`/`types`,
  from `ResizeTemplates.h`'s `ResizeProgram`) -- this builder mirrors it verbatim. No vendor row
  was registered against it this pass (oneDNN's own resize primitive was not written -- deferred
  behind the LAYOUT regression-test-first sequencing below); the builder itself has no known
  open question, unlike LAYOUT/1's.
- **`IndexReadRegionMapping.h`/`.cpp` (INDEX_READ/1): not started, scope corrected 2026-10-30
  (Lead).** Unlike LAYOUT (`LayoutContract.h`) and RESAMPLE (`ResizeTemplates.h`'s `ResizeProgram`),
  there is no existing kernelspec-level gather/scatter contract to derive this builder from --
  confirmed by grep, no `GatherContract`/`ScatterContract`/equivalent file exists anywhere under
  `graph/kernelspec`. The Lead's explicit correction: open INDEX_READ/1 ONLY where a vendor
  primitive actually exists to consume it -- ACL `NEGather` and MPS gather are the only two
  candidates; oneDNN Graph has NO gather primitive at all, so there is no third consumer and no
  oneDNN row is possible here, ever (not a sequencing deferral -- a hard "there is nothing to
  migrate to"). Defer behind ACL sequencing (oneDNN LAYOUT proven green first, per the Lead's
  ordering) and do not invent a contract shape without an identified vendor consumer driving it;
  fabricating one from gather/embedding_lookup/one_hot/where's shared *shape* alone, with no ACL
  `NEGather` call site reviewed yet, would bake in guesses this pass has no way to validate.
- **oneDNN vendor migration (`onednnLayoutPrimitives.h`/`.cpp`, new sibling file -- not added to
  `onednnPrimitives.h`/`.cpp` to avoid a lock conflict with delegationCore1's concurrent fixup
  there).** `oneDnnLayoutPrimitive()` is a single `VendorPrimitive` whose `run()` is a DELIBERATE,
  behavior-preserving port, not a rewrite: PERMUTE/TRANSPOSE still never calls oneDNN's reorder
  (same native permute+assign body as transpose.cpp); SQUEEZE/FLATTEN/FLATTEN_2D keep
  reshape.cpp's existing flat `dnnl::reorder` copy restricted to the same dense-row-major FLOAT32
  admission. Registered in `onednnOps.cpp`'s `oneDnnOps()` table ALONGSIDE, never in place of, the
  existing hand-written `PLATFORM_IMPL`s for the same ops: `OpRegistrator::hasHelper` sees those
  rows already claimed (hand-written files register via a static global constructor, which runs
  before any deferred-provider registration), so `registerDerivedDelegationHelpers` records them
  `HAND_WRITTEN` in the census and never calls `registerHelper` a second time -- confirmed safe by
  reading `PLATFORM_IMPL`'s macro expansion (`platform_boilerplate.h`) and
  `DerivedDelegationHelper.cpp`'s own `hasHelper` guard. `transpose.cpp`, `reshape.cpp`,
  `concat.cpp` and `split.cpp` are now deleted outright (each had already been reduced to a
  comment pointing at `onednnLayoutPrimitives.cpp` as the live implementation), so
  `OpRegistrator::hasHelper` no longer sees any of the nine ops claimed and
  `registerDerivedDelegationHelpers` records every one of them `DERIVED` in the census.
- **`reshape.cpp`'s RESHAPE and EXPAND_DIMS bodies never registered a row (dead code, not
  migrated).** Both `PLATFORM_CHECK`s unconditionally returned `expectFalse(true, "DISABLED")` --
  confirmed by reading the file before deletion, neither ever admitted a single call on any input,
  because the generic op's own same-buffer-view fast path already beats a oneDNN reorder round
  trip. No derived row exists for either op either, for the identical reason. SQUEEZE/FLATTEN/
  FLATTEN_2D (which DO run) are unaffected and fully covered by `onednnLayoutPrimitives.cpp`.
- **Sequencing: regression tests exist before the hand files are deleted, and the coordinator's
  CPU test batch is the green-build confirmation this relies on.** `DerivedDelegationHelperParityTest.java`
  carries a non-contiguous-view PERMUTE/TRANSPOSE parity sweep documenting the exact SmolDocling
  regression numbers, a non-contiguous SPLIT_V parity case, a CONCAT sweep over every dtype the
  table supports, a SQUEEZE/FLATTEN parity case against contiguous input, and a SQUEEZE/FLATTEN
  case asserting the row declines a non-contiguous (permuted-view) input and still agrees with
  native through the fallback. The census assertions
  (`eagerDelegationCensusStatesDerivedAndHandWrittenRows`) pin all nine ops `DERIVED`. ACL's 20
  LAYOUT ops are untouched here, tracked separately from oneDNN's.

### 3e-2. LAYOUT/1's missing dispatch case (the real blocker), G6 variadic arity, and a oneDNN RESAMPLE/1 NEAREST row

- **The actual, larger gap behind 3e's "Caveat."** 3e's own caveat flagged that
  `dispatchProgramMetadata`'s switch had no `LAYOUT/1` case and left it as "centralRegions1 owns
  that... concurrently." Re-investigated this pass: centralRegions1 confirmed (direct message)
  they were never working on it (their "central region concepts" pass was NORM/LRN/REDUCE-side,
  never LAYOUT). So every LAYOUT/1 row registered in 3e -- PERMUTE, TRANSPOSE, SQUEEZE, FLATTEN,
  FLATTEN_2D -- was genuinely DEAD at runtime the whole time: `resolveProgramMapping` always calls
  `dispatchProgramMetadata(d)` first, and with no `case RowProgramKind::LAYOUT:` in that switch,
  every LAYOUT-kind slot fell to `default: result.reason = "... has no complete central API
  projection"`, so `region.semantic` was always empty and `resolveProgramRegionMapping` always
  returned false before ever consulting the mapping table. This was true independent of G6; fixing
  it was a prerequisite for ANY LAYOUT/1 row, not just the variadic ones.
- **Fixed by adding the case** (`RowDispatch.cpp`'s `dispatchProgramMetadata`, between the
  `WINDOW`/`CONVOLUTION` and `NORM` cases): reads `d.layout` (the SAME `LayoutContract` the eager
  path already decodes via `describeEagerLayoutContract`, built for the plan path by
  `describeLayoutContract`), builds `result.inputs`/`.outputs` from `LayoutContract::dataSrcs`/
  `outSlots`/`outSlot` through the existing `dispatchInputOf`/`dispatchOutputOf` helpers
  (`RowDispatchStages.cpp`, already public, already used by SCAN/NORM/ATTENTION/etc. for the exact
  same plan-source-to-slot-index translation), and projects `expansion` always, plus exactly one of
  `permutation` (PERMUTE/TRANSPOSE) / `flat_copy`+`fortran_order_flatten` (RESHAPE) /
  `axis`[+`chunk_extents`] (CONCAT/SPLIT/SPLIT_V/UNSTACK/STACK) -- never a blanket attribute set,
  because `resolveProgramRegionMapping`'s own rule ("for every `region.attributes` entry, if no
  mapping constraint/projection consumes it by name, reject") means an attribute irrelevant to a
  sub-kind would make every mapping for that sub-kind permanently unmatchable.
- **A second, independent latent bug found and fixed in 3e's own `fixedArityLayoutEnvelope`:**
  its `input_storage_0`/`output_storage_0` constraints were 1-element (`{stored}`), but the common
  tail's actual region attribute of the same name is `{type, quantFormat}` (2 elements) for inputs
  and `{type}` (1 element) for outputs (`RowDispatch.cpp`'s per-index projection, unchanged by this
  pass). `sameAttribute` compares the full serialized attribute, not a prefix, so a 1-vs-2-element
  mismatch is always "different" -- every PERMUTE/TRANSPOSE/SQUEEZE/FLATTEN/FLATTEN_2D row would
  have failed its own constraint check even with the dispatch case landed. Fixed by widening
  `input_storage_0`'s constraint to `{stored, QuantFormat::NONE}` (`output_storage_0`'s shape was
  already correct). Neither bug was caught by `check_syntax` in 3e, since both are runtime
  semantic mismatches, not compile errors -- a reminder that "compiles" and "the row actually
  resolves" are different claims, and 3e's status line should have said so more plainly.
- **G6 (CONCAT N-inputs / SPLIT-family N-outputs), closed as planned, not deferred again.** Added
  `bool variadicOperands`/`variadicResults` to `ProgramApiMapping` (`KernelTemplates.h`, additive,
  default false, zero behavior change for any other row) and a matching branch in
  `resolveProgramRegionMapping`'s `project()` lambda (`RowDispatch.cpp`): when the flag is set for
  a side, that side binds every actual `region.inputs`/`.outputs` entry in call order instead of
  requiring a literal permutation sized to this call's exact arity -- the structural reason a
  single static registration could never cover concat's own documented range (up to 3072 inputs,
  `concat.cpp`'s existing `PLATFORM_CHECK` bound). The dispatch side mirrors this with its own
  `DispatchProgramMetadata::variadicInputs`/`variadicOutputs` (skips the common tail's per-index
  attribute projection for that side only, since a vendor mapping cannot declare a fixed attribute
  name per index when the count varies per call -- the bounds check itself is still run
  unconditionally either way). `DelegationBackend.cpp`'s `chain()`/`admitSlots`/registration guard
  were generalized the same way: a variadic side may register exactly one uniform `OperandBinding`,
  applied to every actual slot, instead of one binding per fixed index. New
  `concatLayoutMapping`/`splitLikeLayoutMapping` builders (`LayoutRegionMapping.h`/`.cpp`) use this.
  **Collision-avoided:** this touches the SAME `dispatchProgramMetadata` switch delegationCore1 was
  concurrently adding their own `DENSE_RECURRENCE` case to; confirmed via direct message before
  editing (different `RowProgramKind` values, serialized by the edit-coordinator lock, no semantic
  overlap) and released the lock promptly after landing.
- **Vendor side: `onednnLayoutPrimitives.cpp`'s `OneDnnLayoutPrimitive` extended** with
  `concatCopy`/`splitCopy` (ported verbatim from `concat.cpp`'s `concatMKLDNN` and `split.cpp`'s
  `splitMKLDNN`/`splitMemoryDesc`, including split's existing non-contiguous-input densify-before-
  reorder fix). Neither binds `denseInDeclaredOrder()`/`denseC()` via an `OperandBinding`: CONCAT
  never needed a dense-operand rule (`onednnUtils::setBlockStrides` already tolerates an arbitrary-
  stride operand in oneDNN's own memory descriptor -- `concat.cpp`'s own `PLATFORM_CHECK` never had
  one either, confirmed by reading it), and SPLIT's `shape::strideDescendingCAscendingF` check is
  called directly inside the primitive rather than through an adapter chain, because
  `split.cpp`'s own `splitOutputsAdmitted` carries a zero-extent-output exception (`split_v`'s
  allowed empty parts) that `denseInDeclaredOrder()`'s own call site does not, and changing that
  shared adapter's behavior to add the exception was judged riskier than keeping the inline check
  every other LAYOUT sub-kind (RESHAPE's `denseRowMajorPair`) already uses the same way. Four new
  rows registered in `onednnOps.cpp`: `reorder_concat`, `reorder_split`, `reorder_split_v`,
  `reorder_unstack` (same coexistence-safe HAND_WRITTEN-census dormancy as 3e's rows, until
  `concat.cpp`/`split.cpp` are deleted).
- **RESAMPLE/1: a real oneDNN NEAREST vendor row, not deferred.** Discovered an EXISTING, already-
  correct hand-written `platform/mkldnn/resize.cpp` (`PLATFORM_IMPL(resize_nearest_neighbor,
  ENGINE_ONEDNN)`) before writing anything from scratch -- its own header comment already states
  the reason there is no oneDNN BILINEAR row: the op interpolates in DOUBLE (ADR-0134) and oneDNN's
  linear resampling interpolates in f32, a precision mismatch, not a missing feature. So "nearest/
  linear" from the assignment is NEAREST only for oneDNN; BILINEAR is out of scope here by a
  pre-existing, documented constraint, not this pass's choice. Ported `nhwcImageDesc`/
  `onednnNearestIndex`/`sameNearestIndices` verbatim into a new sibling pair
  `onednnResamplePrimitives.h`/`.cpp` (`OneDnnResamplePrimitive`, new `kResampleApi` row
  `resampling_nearest`), reading `coordinate_transform`'s `{alignCorners, halfPixelCenters}` off
  the resolved call (already projected by 3e's `resampleRegionMapping`, confirmed correct against
  `RowDispatch.cpp`'s existing WINDOW/non-pooling RESAMPLE/1 projection and against
  `KernelSpecOpTable.cpp`'s own comment that `resize_bilinear`/`resize_nearest_neighbor` are
  single-data-input ops -- the arity mismatch risk G6 fixed for LAYOUT does not apply here,
  verified rather than assumed). `capability()` re-runs the exact same exhaustive
  per-axis-index-agreement check `resize.cpp`'s own `PLATFORM_CHECK` already does (never a new
  derivation), declining centrally exactly when oneDNN's fixed nearest-rounding formula would
  disagree with the op's own `resizeNearestSourceIndex` anywhere. ACL's own resize (NEResize,
  nearest) is untouched this pass -- ACL is unbuildable on this host and is explicitly sequenced
  AFTER oneDNN LAYOUT is proven green, per the Lead's own ordering; noting that sequencing here
  rather than guessing at ACL's row.
- **RESAMPLE/1 `nearest_index_rule` (2026-11-15).** The oneDNN row passed `coordinate_transform` through,
  i.e. claimed every transform, but oneDNN's one nearest rule is the half-pixel-centers rule
  (`floor((2y + 1) * in / (2 * out))`, proof beside `onednnNearestIndex`), which the op's default and
  aligned-corners rules equal only at some sizes (identity, integer-factor upscale, an axis of one pixel).
  The row's own 4x4 -> 6x5 default-transform sample is not one of them, so the gate reported
  `DELEGATION_ROW_SAMPLE_DECLINED` for it. Constraining the mapping to one transform would drop oneDNN's
  default-mode integer upscales and identity resizes; instead the central describer states the fact. A
  NEAREST `RESAMPLE/1` call (`RowDispatch.cpp`, `resampleNearestIndexRule`) now carries the text attribute
  `nearest_index_rule`: `half_pixel_floor/1` when the op's own per-call index sequence,
  `resizeNearestSourceIndex(y, in, out, align_corners, half_pixel_centers)`, equals that integer expression
  for every `y` on both spatial axes (compared exactly, extents in `[1, 2^24]`), otherwise `op_rule/1`;
  `image_resize` calls (their own coordinate-transform/nearest-mode contract) and DOUBLE-work-type calls are
  `op_rule/1` without comparison, since that function is not their index. BILINEAR/BICUBIC/AREA calls do not
  carry it. **Claim rule:** a mapping constrains it or projects it, like any region attribute
  (`resolveAgainstMapping`'s closed-world check). `resampleNearestRegionMapping` (oneDNN) constrains it to
  `half_pixel_floor/1`, `coordinate_transform` staying a pass-through that `capability()` reads, so the
  exhaustive `sameNearestIndices` check now decides only oneDNN's float evaluation of its rule. ACL's NEScale
  index equals the op's in all three transforms (`aclResamplePrimitives.cpp`), so the unconstrained
  `resampleRegionMapping` projects the attribute and takes every call. Registration probes a NEAREST row
  whose size is iArgs 0 / 1 also at an integer-factor upscale (`ProbeExtents::resizeUpscale`, 2x), the
  default-transform call the claim must serve, so the oneDNN mapping is registered and reached
  (`DELEGATION_MAPPING_UNREACHED`) while the declared non-integer-scale sample still proves every lane.
- **Parity tests added** (`DerivedDelegationHelperParityTest.java`): `concatOverFourInputsIsBitExact`
  (a genuine >2-input call, since the earlier 2-input concat test could have passed through a
  fixed-arity coincidence and would not have exercised `variadicOperands` at all),
  `splitWithEqualChunksIsBitExact` (plain SPLIT, the earlier test only covered SPLIT_V),
  `unstackIsBitExact` (a third, previously untested `LayoutExpansion`), and
  `resizeNearestNeighborIsBitExact` (parameterized over the three legal `alignCorners`/
  `halfPixelCenters` combinations, upsampling one axis and downsampling the other so a transposed
  row/column mix-up would show). All compile-checked via `pt_test_compile.sh cpu`; **not run** --
  same no-green-CPU-build constraint as 3e, unchanged this pass.
- **Verification this pass:** `check_syntax --backend vulkan` on every shared `kernelspec/*` file
  touched (`KernelTemplates.h`, `LayoutRegionMapping.h`/`.cpp`, `RowDispatch.h`/`.cpp`,
  `DelegationBackend.cpp`): all PASS. `check_syntax --backend cpu`/`--backend cuda` on the same set
  plus the mkldnn-specific files were launched and are the long pole (RowDispatch.h's own fan-out
  touches hundreds of dependent TUs); their exact PASS/FAIL verdicts were still pending when this
  section was written -- **[fill in final cpu/cuda verdicts once proc-9731/proc-9733 complete;
  do not claim green before they do]**. Java compile check (`pt_test_compile.sh cpu`,
  `WORKFLOW_LANE_WAIT=7200`) was launched as proc-9755; **[fill in result]**.
- **Task 3 (fusion-under-DSP check) -- superseded by ADR-0184.** This task added a per-call proof (a `helperRan`
  check over the op-timing CSV, beside the `convolutionRanOnOneDnn` / `producerRanOnOneDnn` gates) that oneDNN itself
  executed a fused conv or matmul node with the offered post-ops attached, because the `EPILOGUE_ELIDED_SKIP` marker and
  the not-DSP-compiled check only proved that `FusionPass` had decided to fold the chain. No delegation primitive
  applies a cross-region epilogue any more, so there is no fused vendor node to prove, and those helpers no longer
  exist in `DspConvolutionEpilogueFusionParityTest` or `DspMatmulEpilogueFusionParityTest`. Both classes now assert
  that on a CPU backend, which has no epilogue consumer, every chain member executes as its own op, no
  `EPILOGUE_ELIDED_SKIP` fires, and each result equals an independent eager reference. Elision is legitimate only on the
  native consumers (cuBLASLt on CUDA, the Vulkan GEMM), which the same eager-reference comparison covers.
  `DspNormEpilogueFusionParityTest` asserts the same for the batchnorm activation offer.

### 3f. Shared `windowPadAdapter()`/`denseWeights()` adapters; MIOpen `log_softmax_bp` and conv epilogue centralization (the conv epilogue part is removed, ADR-0184)

This closes the asymmetric-pad and weight-layout pieces of G19/G20 for cuDNN and MIOpen, confirms
G21's operand order with the requested header citation, and (in its first form, removed by ADR-0184, see the
epilogue bullet below) extended MIOpen's CONVOLUTION/1 row to fuse epilogues. Depthwise/deconv grouped-conv rows (the
other half of G19) and the MIOpen asymmetric-pad-as-`WindowPadAdapter` idea's CAUSAL case remain open; see the
updated gap rows.

- **`kernelspec::windowPadAdapter()` (`DelegationBackend.h`/`.cpp`).** Generalizes cuDNN's own
  `checkConv2dCUDNNPadAsymmetric` (`cudnnUtils.h`/`.cu`, 2D/3D-specific, hand-written) into one
  vendor-neutral `OperandAdapter`: every vendor's convolution descriptor here accepts exactly ONE
  symmetric pad value per spatial axis (`WindowRegion::padsBegin`), so a call whose resolved
  `padsEnd` exceeds `padsBegin` (the common odd-total-padding SAME remainder, which this
  codebase's pad resolution always places on the trailing side) could not run through the central
  row before. `adapt()` bakes that trailing remainder into a zero-initialized, front-aligned dense
  scratch copy of the data operand; for a backward row's matching data-gradient OUTPUT, `commit()`
  crops the vendor's enlarged write back to the real extents -- derivable from the `vendor`/`real`
  shapes alone, so (like every other adapter here) it needs no per-call state. Deliberately
  narrower than CAUSAL (`padsBegin > padsEnd`: the entire kernel-minus-one extent pads the front,
  not a one-element trailing remainder) -- `admit()` declines that case, so CAUSAL still falls
  back to the hand files' own `miopenCausalPrePad`/`checkConv2dCUDNNPadCausal`.
- **`kernelspec::denseWeights(bool grouped)` (`DelegationBackend.h`/`.cpp`).** `RowDispatch.h`'s
  existing `windowWeights()` states the permutation into a vendor's canonical weight order; MIOpen
  already consumes it as a `weightsOrder` API parameter with no physical copy, and oneDNN reads it
  as memory-descriptor strides, also with no copy. cuDNN has no such strided-read escape hatch
  (`cudnnSetFilterNdDescriptor` needs an already-dense buffer), so it used to decline wFormat 0
  outright (`cudnnPrimitives.cu`'s old `weightLayoutMatchesData` check). This adapter bakes the
  permutation into a genuinely dense scratch copy -- read-only by design: a weight-GRADIENT OUTPUT
  (backward conv's `gradW`) is NOT covered, because round-tripping its permutation on `commit()`
  would need the call's own region, which `OperandAdapter::commit(vendor, real)` does not carry
  (unlike `adapt()`) and a shared, stateless adapter instance cannot cache per-call. A backward
  call that also requests `gradW` in a non-canonical layout still declines in
  `CudnnConvolutionPrimitive::capability()`, now scoped to exactly that case.
- **cuDNN wiring (`cudnnOps.cu`, `cudnnPrimitives.cu`).** `cudnnConvolutionRows()` binds
  `windowPadAdapter()` to the data input (and, for backward, the data-gradient output) slot and
  `denseWeights(/*grouped=*/false)` to the weight input slot, on every forward/backward
  conv2d/conv3d row. `CudnnConvolutionPrimitive::capability()`'s two unconditional declines are
  narrowed to: (a) `padsBegin[i] > padsEnd[i]` only (CAUSAL-shaped), and (b) the original
  `weightLayoutMatchesData` check, now gated behind `gradW != nullptr` only (gradW's own layout,
  which `denseWeights()` does not adapt).
- **MIOpen wiring (`miopenOps.cpp`, `miopenPrimitives.cpp`/`.h`).** `miopenConvolutionRows()`
  binds `windowPadAdapter()` the same way (no `denseWeights()` needed -- MIOpen's own API already
  takes an arbitrary weight order). `MiopenConvolutionPrimitive::capability()`'s padding decline
  narrows from `padsBegin != padsEnd` to `padsBegin > padsEnd` only, so the central row now covers
  the odd-total SAME remainder; `conv2d.cpp`/`conv3d.cpp` stay (CAUSAL only, down from CAUSAL +
  SAME-remainder).
- **MIOpen conv epilogue centralization -- removed (ADR-0184).** This round gave `MiopenConvolutionPrimitive` an
  `epilogueProfile()` (the shared `miopenConvEpilogueProfile()`) and a `runWithEpilogue()` override, so the central
  claim/admit in `executeMappedCall` fused bias+RELU/SIGMOID/TANH into `miopenConvolutionForwardNd`'s own `epilogue`
  parameter, and the hand `conv2d.cpp`/`conv3d.cpp` path fused through its own per-op
  `claimMiopenConvolutionEpilogue` wrapper. None of the four exists any more: a bias, activation or residual that a
  neighbouring DSP slot offers is not part of the convolution op, so `MiopenConvolutionPrimitive` runs the convolution
  alone and every chain member executes as its own op. `epilogueProfile()`, `runWithEpilogue()`,
  `miopenConvEpilogueProfile()` and `claimMiopenConvolutionEpilogue` have no definition under `libnd4j/`, and
  `DspConvolutionEpilogueFusionParityTest` asserts that no member is elided.
- **MIOpen `log_softmax_bp` operand-order citation (gap G21, now closed).** Native's
  `log_softmax_bp` (`ops/declarable/generic/nn/logSoftmax.cpp`,
  `CONFIGURABLE_OP_IMPL(log_softmax_bp, 3, 1, true, 0, 0)`) takes 3 inputs (`x`, `gradO`, and a
  third "softmaxOut" operand) but `NormRegion.cpp`'s own `LOG_SOFTMAX_BP` special case in
  `projectNormRegion`/`normRegionMapping` caps the row at 2 operands (`x`, `gradO`) because
  `NormContract.cpp`'s `logSoftmaxBpProgram()` recomputes `s = softmax(x)` itself and never reads a
  caller-supplied forward output -- the third operand is contractually dead. The MIOpen side of
  this (`miopenPrimitives.cpp`'s new `logSoftmaxBpMIOpen`) therefore runs MIOpen's own forward
  softmax (`miopen_bridge::softmaxForward`, `miopenBridge.h:136-137`) to get `s`, then calls the
  shared `softmaxBpMIOpen(..., isLog=true)`, which binds `s`/`gradO`/`gradI` to
  `miopenSoftmaxBackward_V2`'s `y`/`dy`/`dx` parameters respectively (header cited verbatim:
  `~/.libnd4j/dep-cache/rocm-10.1.0-gfx1150/install/include/miopen/miopen.h:3785-3795`,
  `miopenStatus_t miopenSoftmaxBackward_V2(handle, alpha, yDesc, y, dyDesc, dy, beta, dxDesc, dx,
  algorithm, mode)`; the matching forward signature at the same file's lines 3760-3768,
  `miopenSoftmaxForward_V2(handle, alpha, xDesc, x, beta, yDesc, y, algorithm, mode)`, confirms
  `softmaxForward` takes no `graphCaptureActive`-equivalent scratch parameter, unlike the backward
  call -- it never allocates a scratch workspace). `miopen/softmax.cpp` (now fully dead: its
  `softmax`/`softmax_bp`/`log_softmax`/`log_softmax_bp` bodies had already migrated or stayed
  deleted) is deleted; `softmaxBpMIOpen`/`miopenSoftmaxTensor` moved to `miopenPrimitives.h`/`.cpp`
  (no longer `static`, since both `SOFTMAX_BP` and `LOG_SOFTMAX_BP` rows call them now).
- **Verification.** `check_syntax.py --backend cuda-cudnn` PASS on `cudnnOps.cu`/`cudnnPrimitives.cu`;
  `--backend cpu` and `--backend cuda-cudnn` both PASS on `DelegationBackend.cpp`;
  `--backend zluda-miopen` PASS on `miopenOps.cpp`/`miopenPrimitives.cpp`/`conv2d.cpp` (confirmed
  genuine, not vacuous: `zluda-miopen`'s `compile_commands.json` carries `-DHAVE_MIOPEN=1` for real
  now that `delegationCore1` fixed `ZludaConfiguration.cmake`'s ROCm detection). **Not GPU-tested**:
  the `cuda-cudnn` native build (`proc-9516`/successor) has not yet linked successfully (blocked on
  `decodeWindowPoolKind` being defined by another in-flight worker), so none of this round's cuDNN
  changes have run against a real GPU yet; `CudnnDerivedDelegationParityTest` is still pending that
  build.
- **MPS epilogue routing -- superseded by ADR-0184.** This bullet recorded that `conv2dMPS` (`mps_conv.mm`) was a hand
  `PLATFORM_IMPL` body calling `kernelspec::claimEpilogue`/`admitEpilogue` through a per-op
  `claimMpsConvolutionEpilogue` wrapper (`mps/mpsUtils.mm`), with no `MpsConvolutionPrimitive` class, and it named a
  full `MpsConvolutionPrimitive` + `CONVOLUTION/1` row as the migration that would let the framework claim and admit
  the epilogue centrally. The row now exists without the claim: `MpsConvolutionPrimitive` (`mps_conv.mm`, the
  `mps.conv` CONVOLUTION/1 row) runs one `MPSGraph` convolution node, `claimMpsConvolutionEpilogue` is gone, and a
  call that carries a bias declines in `MpsConvolutionPrimitive::capability` (the bias is a second MPSGraph node over
  the output, not part of the one convolution node), so native computes the biased convolution. This Linux host
  cannot validate the row: it needs a Metal-capable macOS toolchain (MPSGraph,
  `MPSGraphConvolution2DOpDescriptor`), and `check_syntax.py` has no MPS/Objective-C++ backend.
- **Accelerate items 7/8 -- re-investigated with fresh, dated evidence (not "previously
  documented").** `accelerateOps.cpp`'s own "NOT ported" ledger (its header comment) is being
  actively extended by another concurrent worker this same day (its matmul/conv2d-forward entries
  now describe ports that landed AFTER this ADR's Section 3d was written, confirming the file is
  live under concurrent edit). For the hardest remaining blocker -- `comparison.cpp`'s
  `maximum`/`minimum`/`clipbyvalue`, declined because "`vDSP_vmax`/`vDSP_vmin`/`vDSP_vclip`'s
  NaN/tie-pick rule... is undocumented by Apple" -- this round fetched Apple's current public
  documentation directly rather than trusting the inherited claim: `vDSP_vclip`
  (developer.apple.com/documentation/accelerate/vdsp_vclip) and `vDSP_vmax`
  (.../vdsp_vmax) both state only a plain-comparison pseudocode algorithm with no NaN clause at
  all. This codebase's own `WindowMaxSeed` policy (`RowDispatch.h`'s own doc comment: "the seed
  wins a NaN or a tie") shows native's reduction convention is deliberately NON-default (a NaN
  must NOT win), which plain IEEE `<`/`>` comparisons -- the only algorithm Apple documents -- do
  NOT reproduce (IEEE comparison with NaN returns false, so a NaN operand would pass through
  un-clipped/unbeaten, the OPPOSITE of "seed wins"). The deferral is confirmed correct with fresh,
  citable evidence; it was not re-attempted.

### 3g. G19 closed for cuDNN+MIOpen deconv; a build-lane pom bug; G12 re-evidenced; Accelerate maximum/minimum declined at the row

G19 (depthwise + deconv) was half-closed (depthwise only) because the `cuda-cudnn`
native build kept failing to link. The lead traced that failure to `nd4j-cuda/pom.xml` and
`nd4j-cuda-backend-common/pom.xml` hardcoding `${libnd4jhome}/blasbuild/cuda` for JavaCPP's
include/link paths instead of honoring `-Dlibnd4j.outputPath`, so the `cuda-cudnn` flavor's JNI
was being generated and linked against the **plain** flavor's stale `blasbuild/cuda` tree
(`config.h` with `HAVE_CUDNN=OFF`, and a `libnd4jcuda.so` that does not export the new symbol the
link was failing on) — every earlier "cuda-cudnn" test/build result in this campaign predates the
fix and must be treated as invalid. `nd4j-zluda/pom.xml` had the identical hardcoded-path bug
(`:401` includePath, `:416` linkPath, `:422` compiler `-L`); fixed the same way (all three now read
`${libnd4j.outputPath}`), confirmed `nd4j-zluda` shares the already-fixed `nd4j-cuda-backend-common`
module, and confirmed `tools/agent-workflow/native_build.sh` already passes the correct
`-Dlibnd4j.outputPath` per flavor (`blasbuild/cuda-cudnn` vs `blasbuild/zluda-miopen`), so no
further pom changes were needed. Rebuilding `cuda-cudnn` (tag `vendorRows1c`) after the fix:
**BUILD SUCCESS**, `COMMAND_STATUS=0`.

**G19 now closed for both directions, both vendors.** cuDNN has no deconvolution primitive, so
`CudnnConvolutionPrimitive::runDeconvForward` (new) services `DECONV_GEMM_COL2IM` via
`cudnnConvolutionBackwardData` with the data roles swapped — deconv's own input plays the API's
`dy` argument, deconv's own output plays `dx` — ported from the deleted `deconv2d.cu`'s
`deconv2dCUDNN`. `runDeconvBackward` (new) services `DECONV_GEMM_COL2IM_BP` with THREE separate
calls, mirroring the deleted `deconv2dBpCUDNN`'s own decomposition exactly: gradI via
`cudnnConvolutionForward` (gradO plays the forward call's "x", weights unchanged, gradI is the
"y"), gradW via `cudnnConvolutionBackwardFilter` (gradO plays "x", the original input plays "dy"),
gradB via `cudnnConvolutionBackwardBias` (reduces gradO directly). The filter descriptor's
`[K, C, k...]` dims are `[iC, oC, k...]` — deconv's own input/output channel counts, in that
order, the opposite of regular conv's `[oC, iC/groups, k...]` — confirmed this is exactly what
`denseWeights(false)`'s `windowWeights()` call already bakes for a DECONV region with **no new
adapter variant needed**: `ConvolutionContract.cpp`'s `convolutionWeightsToFormat1` is purely
wFormat-driven (axis positions only), never channel-role-aware (its own comment: "the deconv2d.cpp
channel-role swap... only changes which slot is read by `ConvolutionUtils::inChannels/outChannels`,
never this axis"), so a DECONV region's own wFormat-1 convention already means `[iC, oC, k...]`
physically, matching the deleted hand file's manual repack exactly. New rows registered in
`cudnnOps.cu`'s `cudnnDeconvolutionRows()` (`deconv2d`/`deconv2d_bp`, spatial rank 2 only this
pass at the time this was written; rank 3 is now also converted (see the authoritative census
table below: `deconv3d`/`deconv3d_bp` are CONVERTED on `CudnnConvolutionPrimitive` at spatial rank
3). `deconv2d.cu` deleted (registration-shadowing: a surviving hand
`PLATFORM_IMPL(deconv2d, ENGINE_CUDA)` blocks the new row from ever registering, the same mechanism
as the depthwise deletions above). `check_syntax.py --backend cuda-cudnn` on `cudnnPrimitives.cu`/
`cudnnOps.cu` passes.

MIOpen has no deconvolution primitive **and no existing deconv hand file to port from at all**
(confirmed: no `deconv2d.cpp` ever existed in `platform/miopen/`). `MiopenConvolutionPrimitive`'s
existing `run()` routes a deconv-shaped region to two new free functions
(`runMiopenDeconvForward`/`runMiopenDeconvBackward`, `miopenPrimitives.cpp`) built entirely from
the EXISTING `miopenConvolutionForwardNd`/`miopenConvolutionBackwardNd` wrappers (`miopenUtils.h`,
not touched) with roles swapped/aliased: forward calls `BackwardNd` with `output` aliased into
BOTH the "input"-shape-template role and the real `gradI` write target (verified against
`miopenBridge.cpp`'s `runConvolutionBackward`: the `gradInput != nullptr` branch never
dereferences the `input` data pointer, only `inputDescriptor`'s shape, so aliasing is safe) and
`input` (deconv's real x) playing `gradO`; `miopenConvGeometryFromRegion`'s own `(input,
outputOrGradO)` argument order always means "(the regular-direction-larger side, the smaller
side)" regardless of forward/backward, which for deconv is `(output, input)` — the opposite order
of every non-deconv call site in this file, confirmed consistent with
`onednnConvolution.cpp`'s own `buildConvGeometry`'s `deconv` bool swap. Backward needs three
separate calls (gradI via a plain `ForwardNd`, gradW and gradB via two separate `BackwardNd` calls
with DIFFERENT, mutually-inconsistent role assignments for the "gradO" argument — gradW's wants
deconv's real x there, gradB's wants the real upstream gradO there — confirmed by reading
`miopenBridge.cpp`'s `gradWeights`/`gradBias` branches directly: the former reads
`(gradOutput="x", input="dy")`, matching MIOpen's own `miopenConvolutionBackwardWeights(x, dy, dw)`
convention; the latter only ever reads `gradOutput`). The three backward calls each write a
distinct output (gradI, gradW, gradB), so each stays one vendor call. A forward bias is a second
operation over the output (a broadcast add after the backward-data call), so a biased forward call
is declined in `MiopenConvolutionPrimitive::capability` ("MIOpen CONVOLUTION forward bias is a
second operation over the output, not part of one vendor call") and `runMiopenDeconvForward` never
applies one. An earlier form of this row added the bias afterwards with
`NDArray::applyBroadcast(broadcast::Add, ...)`; that native edit of the vendor result is removed
(ADR-0184: one row is one vendor op). New rows in `miopenOps.cpp`'s
`miopenDeconvolutionRows()` (FLOAT32/HALF, spatial rank 2 only; `capability()` defensively declines
rank 3). **UNVERIFIED beyond `check_syntax.py --backend zluda-miopen`** — no ROCm GPU on this
host; GPU parity for deconv is cuDNN's job.

**Bug found and fixed while wiring the new MIOpen rows in:**
`miopenDepthwiseConvolutionRows()` (`DEPTHWISE_IM2COL_GEMM(_BP)`) was written and syntax-checked
but **never added to `miopenDelegationOps()`'s aggregator loop** — its rows were dead code, never
actually registered. Fixed alongside adding `miopenDeconvolutionRows` to the same loop.

**G12 (MPS conv2d's device-side finite check) re-investigated per the coordinator's decision tree,
kept OPEN with new evidence, NOT migrated.** The question was whether `MPSGraphConvolution2DOpDescriptor`
either documents IEEE NaN/Inf propagation or exposes a disable-fast-math knob that would make
`mps_conv.mm`'s own `mpsAllFiniteFlag`/`mpsFlagSet` device-side all-finite reduction + native
fallback (lines ~166-182, ~274-279) provably redundant. It does not: `MPSGraphCompilationDescriptor`'s
only documented precision-adjacent property is `optimizationLevel` (graph fusion/CSE pass count,
not numerical precision), and there is no documented `fastMathEnabled`/equivalent on
`MPSGraphCompilationDescriptor` or `MPSGraphExecutionDescriptor`. Real-world corroboration that
this is a live, not theoretical, concern: PyTorch's MPS backend needed its own
`PYTORCH_MPS_FAST_MATH` env var / `torch.backends.mps.use_fast_math` precisely because Apple's own
Metal/MPSGraph kernels defaulted to a fast-math mode good enough to produce wrong results
(pytorch#84936), MPS convolution has had confirmed NaN-from-finite-input bugs on real hardware
(pytorch#84138), and this class of regression recurred as recently as this month (Apple Developer
Forums thread 841213, "MPS bf16 softmax produces NaN on M5 Max — regression from M4," reported
Oct 2026). Per the coordinator's explicit decision rule ("if it's undocumented or fast-math is
forced, keep G12 open with your citations plus the doc evidence — that's an evidenced,
unverifiable-platform decision, not a deferral"), `mps_conv.mm` was left as-is in this pass (NOT
migrated to `MpsConvolutionPrimitive`), with its device-side finite check and native fallback.

**Superseded by §3i and ADR-0184.** The evidence above stands, and it is why the proof is a pre-call
admission and never a repair of the vendor result. `MpsConvolutionPrimitive::capability`
(`mps_conv.mm`) runs the shared host proof `vendordomain::vendorOperandsAllFinite({input, weights})`
(`platform/VendorDomainAdmission.h`) and decides with
`kernelspec::vendorPickAdmittedForFiniteInputs(kMpsConv2dPickContract, ...)` (`FusionHazards.h`). A
call with a non-finite operand is declined before invocation and the native op computes it.
`mpsAllFiniteFlag`/`mpsFlagSet`, the in-graph reductions and the post-run native recompute no longer
exist.

**Amended 2026-11-28 (user ruling: "All vendor ops should be implemented as the vendor op").** The
tree had reintroduced the in-graph `mpsAllFiniteFlag`/`mpsFlagSet` reductions and the post-run
`mpsConv2dNative` overwrite. They are deleted again, and no pre-call finiteness decline replaces them:
every admitted MPS conv2d call runs on MPSGraph and keeps its result. The non-finite propagation
difference is a declared vendor edge fact (`mps_conv.mm`): every output native computes non-finite is
non-finite on MPS too; an output finite on both sides is within the contraction bound (ADR-0184
decision 5, registrant `MPS`); an output native computes finite may be non-finite on MPS only in a call
holding a non-finite operand (the vendor's Winograd/FFT-class spread); and the NaN-or-Inf class of a
non-finite output is the vendor's. `MpsDerivedDelegationParityTest`
`conv2dNonFiniteOperandRunsOnTheVendorUnderItsDeclaredEdge` asserts that fact and prints
`MPS_CONV_NONFINITE_EDGE` counts (spread, class changes) so a macOS run can narrow it. The pytorch#84138
class (NaN from finite operands) is not covered by this fact. It would break the contraction bound,
and the parity tests report it as a vendor defect.

**New cross-vendor concept, named per the coordinator's request: "vendor kernel exact only for
finite inputs."** Hit twice now, independently, on two different vendors: MPS conv2d above (G12)
and Accelerate's `vDSP_vmax`/`vDSP_vmin` below. Both share the same shape — a vendor's documented
behavior for a binary numeric kernel is silent on NaN/Inf, and the only way to know for certain
is either (a) a host- or device-side value scan before/after the call (expensive, and for MPS
specifically an architectural mismatch with the static `capability()` model), or (b) a vendor
doc/API guarantee that does not exist today. This became a central lane trait: a declared
"finite-input-exactness" capability (`VendorPickContract::exactOnlyForFiniteInputs`) a
`VendorPrimitive` reports, that the shared pre-call admission (`vendordomain::hostVendorPickRejection`,
`platform/VendorDomainAdmission.h`, §3i) uses to gate admission generically instead of every vendor
file re-deriving the same undocumented-NaN-rule argument by hand. The check only ever declines: a
call whose operands are not proven finite runs the native op, and a vendor result is never repaired
afterwards (ADR-0184).

**Accelerate `maximum`/`minimum` (`comparison.cpp`): declined at the row, not merely left
un-ported.** These two rows are undocumented-NaN-risky and were not originally added to the
central `ELEMENTWISE_BINARY/1` migration list, but their PRE-EXISTING hand
`PLATFORM_CHECK(maximum, ENGINE_ACCELERATE)` / `PLATFORM_CHECK(minimum, ENGINE_ACCELERATE)` still
admitted ANY shape/dtype-matching call, NaN or not — the same value-independent-admission flaw,
just in the old file rather than a new row. Per the coordinator's instruction ("a
value-independent admission can't prove NaN-free input, so remove or decline them at the row"),
both `PLATFORM_CHECK`s now unconditionally `return false`, with the full derivation recorded
inline: native's `pairwise::MaxPairwise`/`MinPairwise` is `sd_max`/`sd_min`
(`SD_PROMOTE_FUNC(sd_max, promoted_val1 > promoted_val2 ? promoted_val1 : promoted_val2)`,
`templatemath.h:156`) — a plain `>`/`<` comparison, which is false whenever EITHER operand is
NaN, so the SECOND operand always wins on any NaN involvement (`sd_max(5,NaN)==NaN`,
`sd_max(NaN,5)==5`): an asymmetric rule that happens to match x86 `MAXPS`'s documented
second-operand-wins convention, but Apple does not document which rule (if any) `vDSP_vmax`/
`vDSP_vmin` use on ARM64 (NEON offers both a NaN-propagating `FMAX` and a NaN-ignoring, symmetric
`FMAXNM`), and a full host scan to prove NaN-freedom first would cost as much as just running
native. (`PLATFORM_IMPL`/`PLATFORM_CHECK(maximum|minimum, ENGINE_ACCELERATE)` are later deleted
outright in §3i below, once the central `VendorPickContract`/`hostVendorPickRejection` mechanism
covers the NaN/tie proof with verifiable evidence.) `clipbyvalue` in the SAME file is explicitly NOT declined — proven, not just
assumed, to match: native's `clipByValue_<T>` (`helpers/cpu/clip.cpp`) is the SAME plain `>`/`<`
comparison idiom `vDSP_vclip`'s own documented pseudocode uses, and clip's "second operand" on
each side is a scalar bound (not another array element that could itself be NaN), so there is no
`sd_max`/`sd_min`-style asymmetry to worry about — a NaN input provably passes through unclamped
identically on both sides. This reasoning is recorded inline in `comparison.cpp` above each
`PLATFORM_CHECK`. All of `comparison.cpp` remains **UNVERIFIED-ON-HOST** (Accelerate is
macOS-only; `check_syntax.py` reports "zero translation units checked" for it on this Linux host,
which is not a pass — confirmed directly with the coordinator). The edit touches no Apple API at
all (both changed bodies are a bare `return false;`), and the one shared header dependency
(`kernelspec::describeEagerScalars`, used unchanged by `clipbyvalue`) is exercised and verified
elsewhere on the `cpu` backend already.

### 3h. Window padding CAUSAL generalization; `matmulBiasBindable` centralization; sconv2d investigated

A concept review found the same two shapes duplicated, with varying strictness, across vendors:
window padding's trailing-extent math, and a "bias operand bindable" shape check. Both are now
centralized. A third finding, a residual-aliasing check in `DelegationBackend.cpp` that compared
`buffer()` instead of `dataBuffer()`, was a correctness bug fixed first with a regression test
(`DspConvolutionEpilogueFusionParityTest.residualAliasingIsDetectedByDataBufferIdentityNotOffsetBuffer`).
It belonged to the convolution residual-epilogue claim, and both the check and the test are gone
with that claim (ADR-0184): a CONTRACT_EPILOGUE/1 row binds no residual operand, and
`regionEpilogueRejection` (`DelegationBackend.cpp`) declines a region whose epilogue names one
("the region's epilogue names a residual operand CONTRACT_EPILOGUE/1 does not bind").

- **`WindowRegion::windowPadBase/windowPadFrontExtra/windowPadTrailingExtra` (`RowDispatch.h`).**
  `base = min(padsBegin[axis], padsEnd[axis])` is the one symmetric pad value a vendor whose
  descriptor accepts only one pad per axis should pass, with the data operand zero-extended by
  `frontExtra = padsBegin - base` / `trailingExtra = padsEnd - base` so running the vendor with
  that symmetric pad over the (possibly front-and/or-trailing-enlarged) operand reproduces the
  region's true, possibly-asymmetric intent exactly. This generalizes `windowPadAdapter()`
  (`DelegationBackend.cpp`), which previously only enlarged the TRAILING edge (`base` implicitly
  pinned to `padsBegin`, declining outright whenever `padsBegin > padsEnd`, i.e. CAUSAL) to also
  enlarge the FRONT edge for CAUSAL. `OperandAdapter::commit()`'s virtual signature grew a
  `const ResolvedProgramCall&` parameter (matching `adapt()`'s own first parameter) because a
  front-offset enlargement is not recoverable from the vendor/real shape difference alone — a
  pure front-shift and a pure trailing-shift produce the identical size delta. Every other
  existing `commit()` override (`DenseAs`, `FlatVector`, `ContractPresentation`) and the one call
  site (`executeMappedCall`) were updated to the new signature; none of them use the parameter.
  Routed `cudnnPrimitives.cu`'s and `miopenPrimitives.cpp`'s forward/backward CONVOLUTION/1 rows'
  own descriptor pad argument from `padsBegin[i]` to `windowPadBase(i)` to match (identical for
  every pre-existing passing case; only CAUSAL's behavior is new). Lifted the three CAUSAL
  declines this unblocked: `DelegationBackend.cpp`'s `WindowPadAdapter::admit()`,
  `cudnnPrimitives.cu`'s and `miopenPrimitives.cpp`'s own `capability()` checks.
- **`miopenCausalPrePad` deleted (`miopenUtils.h`) — confirmed genuinely dead, not merely
  superseded.** Repo-wide grep found zero call sites. The stale doc comments in `miopenOps.cpp`
  and the `MiopenConvolutionPrimitive` class comment (`miopenPrimitives.h`) claiming
  "conv2d.cpp/conv3d.cpp stay hand-written... CAUSAL padding is still served only by those files'
  own miopenCausalPrePad" were simply wrong by the time this pass started: `conv2d.cpp`/
  `conv3d.cpp` in the miopen directory had already been deleted in an earlier pass (confirmed via
  glob — no such files exist), which is WHY `miopenCausalPrePad` had no callers left. Updated
  both stale comments to the current state.
  **cuDNN's equivalent functions (`checkConv2dCUDNNPadCausal`/`checkConv2dCUDNNPadAsymmetric`,
  `cudnnUtils.cu`) are NOT dead** — confirmed via grep that `sconv2d.cu` (ENGINE_CUDA) still calls
  both directly; see below.
- **`kernelspec::matmulBiasBindable(bias, referenceType, channels)`
  (`MatmulEpilogueBinding.h`/`.cpp`, next to `claimEpilogue`).** Takes `const NDArray*`
  (`const_cast` internally to reach NDArray's own non-const-qualified `rankOf`/`dataType`/
  `lengthOf`/`strideAt` — the SAME idiom `accelerateUtils.cpp`'s own `denseFloat32`/`sameOps`
  already use for this exact reason, not a new pattern). Checks `rank == 1`, dtype equals
  `referenceType`, `lengthOf() == channels`, and the LAST axis is unit-stride. This pass gave it a
  `maxRank` parameter (default 1, 2 for MPS's `[1, channels]` convolution bias); the parameter went
  away with the MPS bias admission (see the call-site list below), so the rank-1 rule is the only
  rule.
  The callers that remain (the header comment in `MatmulEpilogueBinding.h` lists them): the two
  native epilogue claimers, cuBLASLt (`helpers/cuda/MmulHelper.cu`, `claimCublasLtEpilogue`, which
  already had the full rule) and **Vulkan (`helpers/vulkan/MmulHelper.cpp`,
  `claimVulkanMatmulEpilogue`, where this pass fixed a genuinely missing contiguous-stride check —
  a strided bias VIEW previously bound as-is to a shader that assumes a packed buffer)**, and
  Accelerate's BNNS convolution (`accelerateUtils.cpp`: the convolution's own bias operand and its
  bias gradient, both of which gained the rank==1 check they never had; the reference dtype is the
  output's, respectively the upstream gradient's, dtype). Accelerate had been left as an un-routed,
  independently-tightened duplicate because of a const-correctness mismatch; making the shared
  function itself const-correct closed it instead of tolerating the duplicate.
  The other three call sites this pass routed through the function no longer exist, because a
  biased forward convolution is two operations (the convolution, then a bias add) and ADR-0184
  gives one row one vendor op: cuDNN's own-bias-role and fused-bias-epilogue checks, MIOpen's
  own-bias-role and claimed-epilogue-bias checks, and MPS's own convolution bias admission are
  replaced by a decline of the biased call in `CudnnConvolutionPrimitive::capability`
  (`cudnnPrimitives.cu`: "cuDNN CONVOLUTION forward plus a bias operand is two vendor calls
  (cudnnConvolutionForward, cudnnAddTensor)"), `MiopenConvolutionPrimitive::capability`
  (`miopenPrimitives.cpp`) and `MpsConvolutionPrimitive::capability` (`mps_conv.mm`: "MPS
  CONVOLUTION bias is a second MPSGraph node over the output, not part of one convolution node"),
  and the native op computes the biased call.
  **Verification:** `accelerateUtils.cpp` and `mps_conv.mm` remain **UNVERIFIED-ON-HOST**
  (`check_syntax.py --backend cpu accelerateUtils.cpp` reports "zero translation units checked" —
  confirmed directly, not assumed; there is no macOS/Accelerate or MPS/Objective-C++ backend in
  this tool at all on this Linux host). The cuBLASLt and Vulkan call sites were `check_syntax`-clean
  on their respective backends (`cuda`, `vulkan`) as of this writing.
- **`sconv2d.cu` investigated: both of its stages are covered by existing rows, and the
  composition this pass planned for it is superseded by ADR-0184 (sconv2d has no delegated row).**
  `sconv2d` (TF/Keras separable convolution: depthwise stage, then an OPTIONAL 1x1 pointwise stage,
  bias added after whichever stage runs last) was a hand `PLATFORM_IMPL`/`PLATFORM_CHECK` pair, not a
  `DelegatedOp` — there is no single CONVOLUTION/1 call it could bind `windowPadAdapter()` to
  directly, because it is inherently TWO (conditionally one) region calls, not one. Its depthwise
  stage (groupCount = iC) is the shape `cudnnOps.cu`'s/`miopenOps.cpp`'s G19 `DEPTHWISE_IM2COL_GEMM`
  rows serve, and its pointwise stage (plain 1x1, stride 1, no padding, groupCount 1) is a plain
  `CONV_IM2COL_GEMM` CONVOLUTION/1 call. The plan was a `DelegatedComposition`
  (`buildSconv2dComposition`, registered through `registerDelegatedCompositions`) that ran those two
  already-registered rows in sequence, with the bias bound to the LAST stage; §3j built it. ADR-0184
  removed compositions: one row is one vendor op, and a depthwise stage followed by a pointwise stage
  is two vendor ops for one op. `DelegatedComposition.h`/`.cpp` no longer exist, the hand
  `platform/cudnn/sconv2d.cu` is deleted, and no vendor registers a sconv2d row. The cuDNN directory
  records the outcome: `cudnnUtils.h` ("No sconv2d helper: sconv2d is a depthwise stage followed
  (pointwise wired) by a 1x1 conv2d stage, two cuDNN ops for one op, so it has no delegated row. No
  sconv2d_bp helper: it would be the native body with no cuDNN call") and the header comment of
  `cudnnOps.cu`. `sconv2d` therefore runs the native body on every backend.
  `checkConv2dCUDNNPadCausal`/`checkConv2dCUDNNPadAsymmetric` (`cudnnUtils.cu`/`.h`) lost their last
  caller with the deleted `sconv2d.cu`: no call site remains under `libnd4j/include`, and the
  CONVOLUTION/1 rows pad through `windowPadAdapter()` / `WindowRegion::windowPadBase`.

### 3h. RELU fixup consolidation; MIOpen `conv2d`/`conv3d` direct migration; shared finite-input admission contract wired up; `CudnnDerivedDelegationParityTest` depthwise/deconv coverage

Four items, in order.

**RELU/RELU6 fixup consolidation (the fix-up form is superseded by ADR-0184).** `onednnPrimitives.cpp`
and `accelerate/acceleratePrimitives.cpp` each carried their own local `reluFixup`/`relu6Fixup`
template, duplicating the trusted-domain-plus-`legacyedges::fixupEdgesAliasSafe<T>` shape that
`ActivationFixup.h` centralized for CLAMP/ELU/SIGMOID/SOFTPLUS. This pass folded them into a shared
`ReluFixupDomain`/`reluFixup<T>` (with `FixupVendorId::ACCELERATE`) and gave `legacy_transform_edges.h` a
`DataType`-aware `vendorScalarUsable(DataType, double)` overload (DOUBLE gets its own
`std::numeric_limits<double>::min()` floor; everything else narrows to the `float` overload). ADR-0184
removed the repair design itself: `ActivationFixup.h`, `FixupVendorId` and `legacy_transform_edges.h` no
longer exist, because a vendor result is never recomputed natively. What survives is the one decision
"which values does this vendor's function trust", now a pre-call admission that declines the whole call
and leaves it to the native op. It lives once per vendor: oneDNN's `forwardDomainRejection` /
`backwardDomainRejection` (`onednnPrimitives.cpp`; RELU needs `|x| >= FLT_MIN`, so NaN, +-0 and
subnormals decline) and Accelerate's `accelerateDomainRejection` (`acceleratePrimitives.cpp`; vDSP_vthr
RELU and the relu6-shaped vDSP_vclip CLAMP over [0, 6] need a finite, normal, nonzero magnitude at float
precision), both built on `vendordomain::unaryRejection` / `floatStorageRejection`. The two
`vendorScalarUsable` overloads (float, and `DataType`-aware with the DOUBLE floor) live in
`platform/VendorDomainAdmission.h`.

**MIOpen `conv2d.cpp`/`conv3d.cpp` deleted; central `miopenConvolutionRows()` now serves both.**
Registration-shadowing (any surviving hand `PLATFORM_IMPL`/`PLATFORM_CHECK` for an (op, engine)
blocks the central row for that op from ever registering, regardless of the hand file's own
narrower admission) meant the already-working central row for `conv2d`/`conv2d_bp`/
`conv3dnew`/`conv3dnew_bp` was dead code while these hand files existed. Deleted both. CAUSAL
padding has no service now and falls to native — the same accepted precedent as cuDNN's own
already-deleted plain `conv2d.cu` (its CAUSAL case also falls to native today); confirmed via
direct read that `conv3d.cpp`'s own `PLATFORM_CHECK` never admitted CAUSAL in the first place
(`paddingMode` restricted to `{0,1}`), so there is zero CAUSAL regression from this deletion.
`check_syntax.py --backend zluda-miopen` on `miopenPrimitives.cpp`+`miopenOps.cpp` after the
deletion: PASS, both files, confirming no dangling references to either deleted file's own
anonymous-namespace-local helpers.

**Shared "exact only for finite inputs" admission, wired up (not just named).** The concept and
`VendorPickContract::exactOnlyForFiniteInputs` existed but no caller consulted it, and Accelerate's
`maximum`/`minimum` were declined unconditionally, which isn't the goal (an unconditional
`PLATFORM_CHECK` false means the row is never delegated). Added
`FusionHazards.h::vendorPickAdmittedForFiniteInputs(contract, allFinite)`, a one-line shared
decision function, and wired it into both vendors that independently hit this fact:
  - **Accelerate `comparison.cpp`** (the hand bodies are superseded by §3i and ADR-0184): this pass
    restored the hand `PLATFORM_IMPL(maximum/minimum, ENGINE_ACCELERATE)` bodies (the
    `vDSP_vmax`/`vDSP_vmaxD`/`vDSP_vmin`/`vDSP_vminD` calls), with a new `accelerateAllFinite(NDArray*)`
    host-buffer scan (`std::isfinite` over the FLOAT32/DOUBLE buffer — Accelerate operands are always
    CPU-resident, no device copy) feeding
    `vendorPickAdmittedForFiniteInputs(kAccelerateMax/MinPickContract, allFinite)`. Admission was
    "delegate when provably finite," not "never delegate" — an O(n) comparison-only scan is cheap
    relative to the O(n) vDSP call it gates. Both the hand bodies and `accelerateAllFinite` are gone:
    maximum/minimum are the `vdsp_max`/`vdsp_min` ELEMENTWISE_BINARY/1 rows
    (`AccelerateBinaryMathPrimitive`, `accelerate/acceleratePrimitives.cpp`), whose `capability()`
    calls `vendordomain::hostVendorPickRejection(region.pick, kVdspMaxPick|kVdspMinPick, ...)`
    (`platform/VendorDomainAdmission.h`); the decision is the same
    `vendorPickAdmittedForFiniteInputs`, and a call that is not proven finite is declined to native.
  - **MPS `conv2d` (`mps_conv.mm`)** (the device-side proof is superseded by §3i and ADR-0184): this
    pass kept its device-side proof (`mpsAllFiniteFlag`/`mpsFlagSet`, computed in the same `MPSGraph`
    run as the convolution) and replaced the ad-hoc `if (!mpsFlagSet(a) || !mpsFlagSet(b))`
    native-fallback condition with
    `if (!kernelspec::vendorPickAdmittedForFiniteInputs(kMpsConv2dPickContract, operandsFinite))` —
    the same contract shape and the same shared decision helper as Accelerate; only the PROOF
    mechanism differed per backend. The in-graph flags and the post-run native recompute are gone.
    `MpsConvolutionPrimitive::capability` takes the proof host-side before the call
    (`vendordomain::vendorOperandsAllFinite({input, weights})`, the operands are host-resident) and
    decides with the same `vendorPickAdmittedForFiniteInputs(kMpsConv2dPickContract, ...)`.
  - Self-caught build bug: the first version of the shared helper was declared `SD_INLINE`, but
    that macro (`system/common.h`) is not yet defined at `FusionHazards.h`'s own include point
    from several call sites (`ContractRegion.cpp`'s chain pulls in `system/common.h` only later,
    via `KernelTemplates.h`/`IndexMovement.h`) — a real `cpu` check_syntax failure
    (`FusionHazards.h:119: error: 'SD_INLINE' does not name a type`). Fixed with plain `inline`
    (the function is host-only and needs no `SD_HOST`/`SD_DEVICE` qualifier, and plain `inline`
    has no include-order dependency).
  - `comparison.cpp`/`mps_conv.mm` syntax checks on this Linux host: "zero translation units
    checked" (Apple-only frameworks, no compile DB entry) — UNVERIFIED-ON-HOST per the
    coordinator's standing rule, not a pass, not retried, no donor TU faked.

**`CudnnDerivedDelegationParityTest.java` extended directly:**
added `cudnnDepthwiseConv2dForward/BackwardIsDerivedAndAgrees` (parameterized NCHW/NHWC × dilation
1/2, multiplier `mC=2`) and `cudnnDeconv2dForward/BackwardIsDerivedAndAgrees` (same NCHW/NHWC ×
dilation 1/2 matrix). Each checks numeric parity against native, the `DERIVED` census state, and
that the cuDNN helper actually ran (op-timing CSV via `helperRan`) — the exact three-part proof
`ConvExplicitPaddingParityTest`'s existing depthwise/deconv coverage never performs (it checks
numeric parity only). Confirmed before writing, not assumed: `WindowRegionTuple::dilation`
(`RowDispatch.h:629`) defaults to `WindowDilation::ANY`, and neither
`cudnnDepthwiseConvolutionRows()` nor `cudnnDeconvolutionRows()`'s positional literal sets it
narrower (both only populate `expansion/entry/inputs/outputs/pool/average/backward/rank/
includePad`); `CudnnConvolutionPrimitive`'s only `dilations[i]` guard is in cuDNN POOL (`< 0`
only) — so dilation=2 is expected to admit, not decline, for these rows. Deconv weight shape
`[kH,kW,oC,iC]` matches `DeConv2DConfig`'s own default (no explicit `weightsFormat` builder call),
the same literal order `ConvExplicitPaddingParityTest`'s own deconv2d tests already use.

### 3i. Ordered-pick rows: vendors state the contract, the core proves and decides

Accelerate's `maximum`/`minimum` admission above is a hand-written `PLATFORM_CHECK` with
its own proof, and it had two defects found on review:

- **Out-of-bounds read.** `accelerateAllFinite` scanned `lengthOf()` packed elements from
  `bufferAsT`, but `Requirements::expectTrue` evaluates its argument before the earlier
  contiguity checks have any effect, so a zero-stride broadcast `y` (one-element allocation,
  length n) was read past its end.
- **The signed-zero tie was ignored.** Native `sd_max`/`sd_min` return the SECOND operand on a NaN
  *and* on a `+0`/`-0` tie (`FusionHazards.cpp::exprOpOrderedPick`). "All inputs finite" removes the
  NaN case, but not the tie, and vDSP documents neither rule.

Resolution, following "the core decides; vendors state facts":

- **Shared host proofs** in `ops/declarable/platform/VendorDomainAdmission.h` (namespace
  `vendordomain`; this pass first put them in `legacy_transform_edges.h`, which no longer exists):
  `vendorOperandsAllFinite`, `vendorOperandNeverNaN` and `vendorOperandNeverZero`. Each is a framework
  reduction (`NDArray::isFinite`/`hasNaNs`/`reduceNumber(CountZero)`), so it is stride-correct and
  multi-threaded, and it skips null, empty and integral operands.
- **Central decision** `vendordomain::hostVendorPickRejection(native pick, VendorPickContract,
  a, b)` (`VendorDomainAdmission.h`; it only ever declines):
  1. If the contract is `exactOnlyForFiniteInputs`, every operand must be finite, which also proves
     `neverNaN`.
  2. If the stated NaN/tie rule alone reproduces native, no scan runs.
  3. Otherwise it runs the per-operand `neverNaN` and `neverSignedZero` proofs. The second operand
     is scanned only when the first holds a zero.
  4. `orderedPickBindingRejection` (FusionHazards.cpp) makes the final decision. This is the same
     function fusion partitioners already use, so eager and fused admission share one rule.
- **Accelerate `maximum`/`minimum` are now derived rows.** `vdsp_max`/`vdsp_min` are
  ELEMENTWISE_BINARY/1 entries in `accelerateOps.cpp::addBinaryMathRows`, served by
  `AccelerateBinaryMathPrimitive`. The primitive's contracts are `UNSPECIFIED`/`UNSPECIFIED` with
  `exactOnlyForFiniteInputs=true`. `capability()` decodes the region and returns
  `hostVendorPickRejection(region.pick, ...)`, after the joint dense/one-dtype/same-shape checks.
  The hand `PLATFORM_IMPL`/`PLATFORM_CHECK(maximum|minimum, ENGINE_ACCELERATE)` pairs in
  `comparison.cpp` and their `DECLARE_PLATFORM` lines in `accelerateUtils.h` are deleted.
  `registerHelper` throws on a hand+derived pair for one (op, engine), so the deletion is required.
  `clipbyvalue` was left hand-written in this pass; it is now the ELEMENTWISE/1 ACTIVATION CLAMP row
  (`AccelerateActivationPrimitive`, `acceleratePrimitives.cpp`), admitted through the pre-call
  `accelerateDomainRejection`, and its hand pair is deleted from `comparison.cpp`.
- **ACL `acl_minimum`/`acl_maximum` correctness bug fixed.** `AclArithmeticPrimitive::capability`
  admitted MIN/MAX unconditionally. `NEElementwiseMin/Max` use NEON FMIN/FMAX on the vector body
  (NaN propagates; `-0 < +0`) and `std::min/std::max` on the leftover tail (first operand on a NaN
  and on a tie). That makes the result position-dependent, and both paths differ from native.
  Fix: contracts `kAclMin/MaxPick` (`UNSPECIFIED`/`UNSPECIFIED`, finite-only false, because +-Inf
  compares exactly on both paths) are admitted through `hostVendorPickRejection`.
- **MPS `conv2d`: the proof moved into the CHECK.** The previous IMPL ran the MPSGraph convolution
  plus two in-graph `isFinite` reductions. When either flag was false it then recomputed natively
  with `ConvolutionUtils::conv2d`, which is a post-start fallback the platform-helper contract
  forbids. The operands are host-resident (the IMPL stages them from `buffer()`), so the CHECK now
  ends with `vendorPickAdmittedForFiniteInputs(kMpsConv2dPickContract,
  vendordomain::vendorOperandsAllFinite({input, weights}))`. Removed: `mpsAllFiniteFlag`, `mpsFlagSet`,
  the two extra graph targets, the native fallback, and the now-dead `MpsConv2dGeometry::paddingMode`.
  The conv2d row has since moved to the composed delegation builder, so that check is today's
  `MpsConvolutionPrimitive::capability` (`mps_conv.mm`): a call with a non-finite operand is declined
  before invocation and the native op computes it.
- **Tests.**
  - `AccelerateDerivedDelegationParityTest` gains `derivedAcceleratePickEdgesMatchNative`
    (NaN in either position, +0/-0 ties in both orders, +-Inf; bit-exact including the sign of
    zero) and `derivedAcceleratePickRunsOnFiniteZeroFreeOperands` (admitted, asserted through
    op timing when `HAVE_ACCELERATE`).
  - `AclDerivedDelegationParityTest` gains `derivedAclPickEdgesMatchNativeBitForBit`.
  - `CudnnDerivedDelegationParityTest`'s fully-qualified `java.util.*` names were replaced by
    imports.
- **Verification.** When this pass was checked, the shared proofs lived in `legacy_transform_edges.h`
  (included by `OpRegistrator.cpp` on every backend and checked on cpu and cuda-cudnn). That header is
  gone; its proofs are `VendorDomainAdmission.h`, which the oneDNN (`onednnPrimitives.cpp`,
  `onednnOps.cpp`), ACL (`aclPrimitives.cpp`), Accelerate (`acceleratePrimitives.cpp`) and MPS
  (`mps_conv.mm`) translation units include. `acceleratePrimitives.cpp`, `accelerateOps.cpp`,
  `comparison.cpp`, `aclPrimitives.cpp` and `mps_conv.mm` are UNVERIFIED-ON-HOST (Apple/ARM-only
  translation units).

### 3j. sconv2d is a derived composition of two central CONVOLUTION/1 regions (2026-10-30, mlir-cpu-worker)

**Superseded by ADR-0184 (one row is one vendor op, and a delegation lane composes nothing):
`buildSconv2dComposition`, `DelegatedComposition.h`/`.cpp`, `registerDelegatedCompositions` and the two
composition parity tests named below no longer exist, and sconv2d has no delegated row on any vendor
(`cudnn/cudnnUtils.h`, `cudnn/cudnnOps.cu`), so the native body runs it; the rest of this section
records the removed design.**

This section implements the next step §3h left open. sconv2d's own region is SEPARABLE_IM2COL_GEMM,
and no vendor row matches it, so `sampleResolvesMapping` declines the row. `registerDelegatedCompositions`
now builds it from two regions every delegation vendor already registers:

- **`buildSconv2dComposition`** (`DelegatedComposition.cpp`). Every fact comes from sconv2d's own
  central contract, `describeEagerConvolutionContract(helper.hash(), block, output)`: the operand roles
  (`ConvolutionBindings`: data, depthwise weights, pointwise, bias), kernel/stride/dilation/padBefore,
  `padMode`, `isNCHW`, `wFormat` and `depthMultiplier`. The builder makes up to two steps, each one
  described by the sub-op's own KernelSpec row:
  1. **depthwise.** `depthwise_conv2d(x, weightsDepth[, bias])` takes sconv2d's geometry. Its output
     is sconv2d's output, or an owned intermediate when a pointwise operand is wired. The intermediate
     follows native `convolutions_sconv2d.*`: the input's dtype, the output's order, iC*mC channels,
     and the output's spatial extent.
  2. **pointwise** (only when wired). `conv2d(intermediate, weightsPoint[, bias])` runs with a 1x1
     kernel, stride 1, no padding and unit dilation, in the same layout, wFormat and padding mode.

  The bias goes on the last stage, as in native. The weight layouts need no local permutation: at the
  same wFormat, sconv2d's depthwise weights ARE depthwise_conv2d's weights, and its pointwise weights
  ARE conv2d's. Each step is described through `describedStep`. That is the same identity →
  `EagerInvocation` → `dispatchEager` → `dispatchProgramMetadata` stack that `resolveDelegationCall`
  uses for a single-call helper, run over a fresh fast-path Context that holds only that step's
  operands. The vendor therefore resolves each step against its existing `DEPTHWISE_IM2COL_GEMM` and
  `CONV_IM2COL_GEMM` rows, including their `windowPadAdapter()`/`denseWeights()` bindings and the
  SAME/CAUSAL handling from §3h. There is no sconv2d-specific vendor code.
- **Declines.** The builder declines when:
  - the contract is unsupported;
  - the input or output is empty (native's no-op);
  - iC == 1 and a pointwise operand is wired. Native routes iC == 1 to plain conv2d over the depthwise
    weights and ignores the pointwise operand, which is a different program. Without a pointwise
    stage, iC == 1 depthwise equals that conv2d, so the composition still serves it.
- **Mechanism changes, shared with `xw_plus_b_bp`:**
  - `CompositionStep` is move-only and owns its scratch (`owned`). This also fixes
    `buildXwPlusBBackwardComposition`'s per-call leak of its transpose/reshape view objects.
  - `admitComposition` now binds each step's operand-ordered arrays into the resolved call's own
    order (`boundInputs`/`boundOutputs` through `ResolvedProgramCall::inputs/outputs`, the projection
    `resolveDelegationCall` applies). It also rejects a call that leaves a step output unwritten.
  - Builders receive the backend's `DeviceProfile`.
  - Each composition registers with its own representative sample (`compositionFor`). The sconv2d
    sample is FLOAT32 NCHW VALID with both stages and a bias.
- **Where it registers.** It registers wherever both rows admit the sample and no hand-written sconv2d
  helper occupies the engine: oneDNN (CPU, census `oneDNN sconv2d` → DERIVED) and MIOpen. On cuDNN it
  registers only once `platform/cudnn/sconv2d.cu` is deleted, because hand helpers take precedence
  at registration. The hand file admitted only mC == 1; the composition inherits the depthwise row's
  mC > 1 support.
- **Tests.**
  - `DerivedDelegationHelperParityTest#sconv2dCompositionMatchesNative` (CPU/oneDNN) and
    `CudnnDerivedDelegationParityTest#cudnnSconv2dCompositionMatchesNative` (cuda-cudnn) each run 48
    cases: pointwise on/off × bias on/off × NCHW/NHWC × VALID/SAME/CAUSAL × {mC=1, dilation 1;
    mC=2, dilation 2}.
  - The oracle is native sconv2d with helpers off. Each case asserts that the helper ran (op timing)
    and that the census shows DERIVED.
  - The CPU bound is a reassociation bound: `4 · terms · eps · partial-sum bound`. The cuDNN bound is
    the same 1e-2 relative bound as the depthwise/conv rows.
- **Status.** `check_syntax` is clean for `DelegatedComposition.h` (both including TUs) and
  `DelegatedComposition.cpp` on cpu and cuda-cudnn. The parity runs and the `sconv2d.cu` deletion
  are pending the lead's builds (see the G5 row).

### 3k. One replay-safety gate for value-read inputs; DENSE_RECURRENCE vendor rows; dead-row gate (2026-10-30, delegation-core)

- **The value-read facts.** A vendor primitive that reads an input's host VALUE (and bakes it into an artifact)
  learns which inputs those are from the core, never from its own decode. The core states two independent
  facts:
  - *Value-read*: `"broadcast"` SINGLE_ELEMENT (pow's exponent), `"clamp_bound_inputs"` (clipbyvalue's tensor
    bounds), and `"value_baked_inputs"` (DENSE_RECURRENCE/1's seqLen, emitted whenever a seqLen role exists).
  - *Stable*: `"value_stable_inputs"`, from `SlotOperand::valuesKeyed` (the frozen-constant / external
    shape-control rule `describeSlot` already computes). It is emitted by `ElementwiseBinaryRegion.cpp`, the
    ELEMENTWISE/1 CLAMP case and the DENSE_RECURRENCE case.
- **Resolution forwards them.** `resolveProgramRegionMapping` rejects any region attribute a mapping does not
  project. `"clamp_bound_inputs"` is emitted on every ELEMENTWISE/1 ACTIVATION region, even as `{-1,-1}`, and no
  mapping projected it, so every vendor activation row stopped resolving. Pow with a constant exponent and seqLen
  calls broke the same way. Resolution now forwards the three facts itself, remapped from region-input position to
  API-operand position through the mapping's own `operands` (identity for a variadic mapping). They are admission
  facts read only by `DelegationBackend.cpp`'s shared gates, so no mapping builder projects them.
- **The gate.** `VendorPrimitive::replaysWithoutHostRerun()` is each vendor's single declaration.
  `valueBakedReplayRejection(call, replays)` runs in `capabilityRejection`, after the device-resident gate and
  before the vendor's `capability()`. It declines when the vendor replays and any value-read input is absent from
  `"value_stable_inputs"`.
  - oneDNN, ACL and Accelerate re-run `run()` on every call, so the gate returns `""` and their admissions are
    unchanged. A changed value is only a different `valueBakedCacheKeySuffix`; multi-element operands are now
    hashed whole (length-prefixed FNV-1a).
  - cuDNN declares it once, in `cudnnVendorPrimitive.h` (`CudnnVendorPrimitive`, the base of every cuDNN
    primitive). Its artifact replays exactly when the call is being captured (`vendorCaptureActive`, the forward
    to `DebugHelper::streamIsBeingCaptured` on the vendor op stream). Eager delegation binds operands as `SOURCE_PLACEHOLDER`, so nothing is
    stable there. This reproduces the deleted cuDNN lstmLayer rule: admit host-current seqLen outside capture,
    decline it under capture.
  - MIOpen declares it once too, in `miopenPrimitives.h` (`MiopenVendorPrimitive`, the base of every MIOpen
    primitive), with the same capture rule.
- **DENSE_RECURRENCE/1 contract.** lstmLayer's dataFormat/directionMode are now carried (`c.direction`,
  `c.dataFormat`), not declined. The translated step loop is forward-TNS-only and never masks seqLen. Its
  admission (`CarriedStageHooks.cpp`'s `denseRecurrenceReason`) now declines seqLen, non-TNS and non-FORWARD. Before
  this, admitting seqLen in the contract had let lowering lanes compute unmasked results. Vendors regain the
  batch-major and bidirectional coverage their hand checks had. `denseRecurrenceRegionMapping` gained a
  (storage, compute) overload: HALF storage computes FLOAT32.
- **cuDNN rows.** `lstmLayer.cu`/`gru.cu` are `CudnnLstmLayerPrimitive`/`CudnnGruPrimitive`. Their
  `capability()` is the deleted PLATFORM_CHECK, decline for decline. `cudnn_lstm_old`, `cudnn_lstm_v8`,
  `placeLstmWeights`, `cudnn_gru_*` and the `CUDNN_VERSION` branching are unchanged. seqLen goes through
  `isValueBakedInput`, the central device-resident and replay gates, and a [0, sL] range check, so the
  `NativeSlot`/`EagerInvocation` dependency is gone.
  - gru now admits explicit activation args that equal the defaults (sigmoid/tanh, clip < 0). The old check
    declined any explicit args.
  - Registered in `cudnnOps.cu` (`cudnn.dense_recurrence`, HALF/FLOAT32/DOUBLE). The `DECLARE_PLATFORM`s are
    removed.
- **MIOpen rows (UNVERIFIED-ON-HOST: no AMD parity run yet).** `MiopenLstmLayerPrimitive` /
  `MiopenGruPrimitive` (`miopenPrimitives.cpp`) run through a new bridge entry point,
  `miopen_bridge::rnnForward`. It uses MIOpen's sequence-tensor API (`miopenSetRNNDataSeqTensorDescriptor` +
  `miopenRNNForward(miopenRNNInference)`), which takes per-sample lengths, so seqLen is admitted.
  - seqLen must lie in [1, sL]. A zero length declines: MIOpen documents no empty-sequence contract.
  - Weights are placed with `miopenSetRNNLayerParam/Bias` over a zeroed weight space, so no offset units are
    assumed. Native gates map to MIOpen paramIDs: LSTM (i,f,g,o) -> (0,1,3,2); GRU (r,u,c) -> (1,0,2), with
    bRc as the new-memory hidden bias.
- **One vendor gate-packing helper (2026-10-30).** Every vendor RNN primitive used to write its own weight
  transpose, gate swap and recurrent-bias placement: cuDNN `gruTransposedC`/`lstmTransposedC`/
  `elmanTransposedC` and the per-layer `bRc` pointer, MIOpen `miopenRnnTransposedC` + `kMiopen*Param`, and
  oneDNN `gruGatePermuteColumns` + its hand 4-gate LBR bias. They are now one declaration plus two pack calls
  in `DenseRecurrenceRegionMapping.h`:
  - `DenseRecurrenceNativeGates` (`denseRecurrenceNativeGates(op, splitBias)`) fixes the native side: the
    gate count, the gate whose hidden bias is `bRc` (gru's candidate), and split Elman biases.
  - `DenseRecurrenceGateLayout` is what the vendor declares: `vendorGates` (vendor slot -> native gate), the
    matrix orientation (`GATE_ROWS`: transposed dense c-order row blocks, for cuDNN/MIOpen; `GATE_COLUMNS`:
    oneDNN ldigo column blocks) and the bias layout (`DOUBLE`: G input + G hidden blocks, for cuDNN/MIOpen;
    `CANDIDATE_HIDDEN_BLOCK`: oneDNN lbr_gru's `[b_u, b_r, b_cx, b_ch]`; `FOLDED`: oneDNN vanilla gru's
    `bc + bRc`).
  - `packDenseRecurrenceWeights` / `packDenseRecurrenceBias` build the dense vendor buffers (any input
    strides, rank-3 bidirectional included). Absent biases are zero blocks. A layout that cannot hold the
    native hidden biases throws.
  - Declared layouts: cuDNN gru/lstm/Elman identity order with `DOUBLE`; MIOpen LSTM `{0,1,3,2}`, GRU
    `{1,0,2}` and TANH `{0}` with `DOUBLE`; oneDNN gru `{1,0,2}` `GATE_COLUMNS` with `CANDIDATE_HIDDEN_BLOCK`
    / `FOLDED` by `linearBeforeReset`.
  - Behavior changes: cuDNN and MIOpen now pass real zero bias blocks where they passed null (null meant
    zero). The oneDNN pack is always c-order; `gruGatePermuteColumns` used `ulike()`, which kept an f-order
    input's order under an ldigo descriptor that assumes c-order.
  - check_syntax PASS: `DenseRecurrenceRegionMapping.cpp` (cpu, cuda, cuda-cudnn, tpu, vulkan,
    zluda-miopen), `mkldnn/gru.cpp` (cpu), cuDNN `gru.cu`/`lstmLayer.cu`/`static_dynamic_rnn.cu`
    (cuda-cudnn), `miopenPrimitives.cpp` (zluda-miopen). No parity run.
  - `capability()` proves, host-only, that MIOpen's parameter descriptors for this shape are the dense
    row-major [hidden, inner] blocks `run()` fills (`miopen_bridge::rnnParameterLayout`). It never assumes
    that layout.
  - A sample shorter than the sequence length is declined whenever the call returns the per-step `y`
    (`miopenRnnHostSeqLengths`, `miopenPrimitives.cpp`): MIOpen writes none of the rows past a sample's length
    (the `paddingMarker` of `miopenSetRNNDataSeqTensorDescriptor` is unused), native zeroes them, and clearing
    them after the vendor call would edit the vendor's result. This replaces the earlier post-call
    `hipMemset2DAsync` of the padded rows (ADR-0184).
  - Declines: cell clipping, peepholes, non-sigmoid/tanh activations, directionMode other than 0/3,
    reset-before-linear GRU, and anything other than FLOAT32.
  - Registered as `miopen.dense_recurrence` (FLOAT32), enumerated by the MIOpen device.
  - MIOpen's GRU is taken to be cuDNN's linear-before-reset form. That and the hy/cy-at-last-valid-step
    behaviour need an AMD parity receipt.
- **Dead rows are a catalog issue.** oneDNN's device never listed `onednn.dense_recurrence`, so its lstm/gru rows
  never resolved. cuDNN's `cudnn.lrn` was missing the same way. `registerDerivedDelegationHelpers` now records
  `DELEGATION_API_NOT_ENUMERATED` for any row api/revision its device does not enumerate.
  `delegationRegistrationDefects()` adds `DELEGATION_VALUE_GATE_SELF_CHECK`, the gate's contract checked on
  synthetic calls. `crossCheckKernelSpecCatalog` reports both, so kernelspec_gate fails instead of running native.
  "Every primitive is reachable from a row" is not checkable at runtime: primitives are function-local statics,
  created only when a registered row names them.
  - `DELEGATION_ROW_SHADOWED_BY_HAND_HELPER`: a derived row resolves the vendor's mappings, but a hand-written
    `PLATFORM_IMPL` (or legacy helper) already holds the same (op, engine). The hand helper then serves every
    call and bypasses the central gates; the oneDNN/ACL LRN numerics-permission bypass was this case.
  - `DELEGATION_ROW_SAMPLE_DECLINED`: each DERIVED canonical registration is re-run at catalog-check time. Its
    own sample, at every dtype whose sample structurally resolved, runs end-to-end through the real eager stack:
    `contractOutputArity` -> `resolveDelegationCall` -> `capabilityRejection`, with the numerics permission not
    consulted.
    - The run also covers the optional-operand variant the declared sample omits. Today that is an ordinary
      convolution's bias at input 2, plus gradB at output 2 for a gradient row.
    - A decline or a throw means the registration claims a shape class it never takes; conv2d_bp with a bias
      was this case.
    - A typed vendor-exact-domain decline (ADR-0184, Vendor domain; `VendorDomainAdmission.h`'s
      `kDomainRejectionPhrase`) is not one: the sample's data lies outside the vendor's exact domain and native
      computes the call. The gate does not record it; the delegation value sweep and
      `OneDnnVendorDomainAdmissionTest` own the domain.
  - Both kinds are catalog ISSUEs. The only exceptions are entries in one justified allow-list,
    `registrationGateAllowList()` in `DerivedDelegationHelper.cpp`, which is empty.
- **Tests.** `ValueBakedReplayGateTest` covers oneDNN pow following a runtime exponent across eager calls and
  across executions of one plan, plus the catalog self-check. `DenseRecurrenceOneDnnParityTest` gained op-timing
  admission assertions; its earlier cases passed even while the rows were dead. `DenseRecurrenceCudnnParityTest`
  covers lstmLayer default/double/batch-major/bidir-concat/cellClip/seqLen and declines, plus gru default/bRc and
  declines. Shared probe: `DelegationHelperProbe`.
- **Output arity comes from the op's own decode (2026-10-30).** `contractOutputArity`
  (DerivedDelegationHelper.cpp) reads the count from `argumentVariadicArity`, never from a shape-function call,
  because a shape function may read values, a host sync. Two classes are covered:
  - Flag-variadic ops, which declare a fixed count but write more per argument:
    - lstmLayer: `LstmLayerContract::numOutputs`.
    - svd: `calcUV`.
    - batchnorm_bp: `applyScale` / `applyOffset`.
    - layer_norm_bp: width 4.
    - cumprod_bp: width 3 (the axis gradient).
  - Runtime-count ops, which declare -1:
    - split: `num_split` = iArg 0.
    - split_v: the LENGTH of the sizes operand.
    - unstack: iArg 1, else the extent along the wrapped axis.
    - cumsum_bp: width 3.
    - dot_product_attention: + weights when `withWeights`.
    - dot_product_attention_v2: + mask when `dropout > 0`.

  The split family keys on the row's `LayoutExpansion`. The attention ops have no vendor row and are stated
  ahead of one. Before this change every derived split/split_v/unstack/cumsum_bp row declined on the declared -1.
  An audit of every other -1 op (batched_gemm, concat_bp, meshgrid, tear, toggle_bits, the MHA ops,
  dot_product_attention_v2_bp, mixture_of_experts, windowed_attention, shapes_of, create_view, legacy_shuffle)
  found no eager delegation row.
- **oneDNN split/split_v hand helpers retired.** `mkldnn/split.cpp`'s PLATFORM_IMPL(split|split_v) shadowed the
  reorder_split / reorder_split_v rows (DELEGATION_ROW_SHADOWED_BY_HAND_HELPER). The derived primitive ports its
  densify and zero-extent handling verbatim over the same FLOAT32 set, and the DECLARE_PLATFORMs are removed.
- **The remaining oneDNN LAYOUT shadows retired, no allow-list (2026-10-30, second window).**
  - `mkldnn/reshape.cpp` (squeeze, flatten, flatten_2d), `transpose.cpp` (transpose, permute) and `concat.cpp`
    are comment-only; their PLATFORM_IMPL/CHECKs and `mkldnnUtils.h` DECLARE_PLATFORMs are gone.
  - The derived flat copy now declines a Fortran-order flatten (`fortran_order_flatten`, which the hand flatten
    declined), and `concatCopy` takes its oneDNN type from the central `onednnUtils::storageType` table instead of
    a switch that fell through to s8.
  - reorder_transpose / reorder_permute / reorder_concat are widened to the hand helpers' dtypes: FLOAT32, s8, u8,
    INT32, plus HALF and BF16 registered only when `kernelspec::oneDnnIsaComputes` (OneDnnElements.h, the one
    shared ISA predicate) says the host computes them. A host without the ISA never registers those rows and so
    never reaches SAMPLE_DECLINED on them.
  - The concat capability declines more than 3072 inputs, the hand helper's bound.
  - `DerivedDelegationHelperParityTest#integerLayoutRowsRunOnOneDnnAndAreBitExact` covers concat, transpose and
    permute at INT32 and u8, asserting `helperRanOn(op, ONEDNN)` and bit-exactness.
  - ACL split/unstack/concat remain (mlir-cpu-worker's §3l).
- **Elman rnn rows and contract (2026-10-30 window).** `DenseRecurrenceExpansion::ELMAN_RNN` /
  `DenseRecurrenceOpKind::ELMAN_RNN` exist, and static_rnn / dynamic_rnn have FUSED_LLM rows.
  `describeElmanRnn` decodes through `decodeElmanRnnContract`, binding:
  - h0 to `hISrc`;
  - maxTimeStep to `seqLenMaskSrc`, with lstmLayer's seqLen/hL semantics;
  - h and hFinal to `outSlot` and `lastHSlot`;
  - dynamic_rnn's timeMajor to TNS/NTS;
  - `splitBias` for the [2*nU] bias.

  The cell is `tanh((zx + zh) + bR)`, in native's order. `describeDenseRecurrenceContract` now takes the input
  ranks, because a width-5 call's input 4 is h0 or maxTimeStep by rank. The translated lowering
  (`denseRecurrenceReason`) declines ELMAN_RNN explicitly: the shared template's gate/bias indexing is
  lstmLayer/gru/sru's.
- **Elman vendor primitives (2026-10-30, second window).**
  - `splitBias` is now projected: `dense_recurrence_flags` = {linearBeforeReset, splitBias}, decoded into
    `DenseRecurrenceRegion::splitBias`.
  - cuDNN: `CudnnElmanRnnPrimitive` (static_dynamic_rnn.cu) runs CUDNN_RNN_TANH with CUDNN_RNN_DOUBLE_BIAS
    (bW = b[0:nU], bR = b[nU:2nU], required by `region.splitBias`), in both layouts (TNS = SEQ_MAJOR, NTS =
    BATCH_MAJOR).
    - h0 is hx. maxTimeStep becomes per-sample sequence lengths with a zero padding fill, read through
      `cudnnRnnHostSeqLengths`. That reader is now shared with lstmLayer and keeps the value-baked gates and the
      [0, time] range.
    - A zero-length sample is declined by `capability()` (`static_dynamic_rnn.cu`: "cuDNN Elman RNN does not
      write hFinal of a zero-length sample, where native keeps its initial state"). The earlier form restored
      that hFinal row to h0's row (memcpyAsync) or zeroed it (memsetAsync) after the vendor call; the
      post-call edit is removed (ADR-0184).
    - Rows: HALF/F32, F32/F32 and F64/F64 in `cudnnDenseRecurrenceRows`.
    - The hand PLATFORM_IMPL/CHECK(static_rnn|dynamic_rnn), `checkElmanRnnCommon`, `invokeElmanRnn` and the
      `cudnnUtils.h` DECLAREs are deleted. The hand path had declined every maxTimeStep call; the primitive
      admits them.
    - Tests: `DenseRecurrenceCudnnParityTest#elmanRnnDelegatedMatchesNative` and the updated
      `PlatformRegistrationSourceTest` identities.
  - MIOpen: `MiopenElmanRnnPrimitive` runs miopenRNNTANH (paramID 0 = Wx^T with b[0:nU], 1 = Wh^T with b[nU:]).
    It is FLOAT32 only, both layouts, with lengths in [1, time]. A zero length declines
    (`miopenRnnHostSeqLengths`): MIOpen documents no empty-sequence contract and does not write hFinal of an
    empty sample, where native keeps h0 or zero; a length below the sequence length declines too, because the
    per-step rows past it are rows MIOpen does not write. Neither is cleared after the vendor call. It is
    registered in `miopenDenseRecurrenceRows`.
- **Open.**
  - MIOpen RNN parity on AMD hardware (lstm, gru, Elman).
  - An Elman step in the shared DenseRecurrence template.
  - oneDNN lstm HALF/u8 rows: the mapping is FLOAT32-only, where the hand check took HALF and u8/s8.
  - ACL split/unstack/concat shadows (§3l).

### 3l. ACL LAYOUT rows, and one MLIR registry for every libnd4j context (2026-10-30, mlir-cpu-worker)

- **ACL concat/split are LAYOUT rows (UNVERIFIED-ON-HOST).** `aclLayoutPrimitives.h/.cpp` defines
  `AclLayoutPrimitive` ("acl.layout"). CONCAT runs `NEConcatenateLayer`: empty inputs are skipped, a rank-0 input is
  staged as a [1] vector, and one non-empty input is a plain copy. SPLIT runs `NESplit` with the axis normalized.
  The ACL axis is `rank-1-axis`. Admission is `armOperandRejection` FLOAT32 per operand. `aclOps.cpp` registers
  `concatLayoutMapping("acl.layout","acl_concat",1,FLOAT32)` and `splitLikeLayoutMapping(...,"acl_split",1,FLOAT32,
  SPLIT)`. No ARM host is available, so check_syntax has no TU for these files. The hand-written
  `armcompute/concat.cpp`/`split.cpp` stay until an ARM parity run is green.
- **One MLIR registry.** `graph/MlirContextSetup.h` (header-only) is the shared dialect-extension setup:
  - `registerSharedMlirExtensions(registry)`: the llvm/func inliner interfaces; the ConvertToLLVM interfaces for
    arith, cf, func, index, math, memref, ub, vector, gpu and nvvm; and the bufferization, allocation, subset and
    value-bounds models that used to live only in MLIREngine.
  - `newSharedMlirContext(threading)` and `attachSharedMlirExtensions(ctx)`.

  Every libnd4j `MLIRContext` is now created over it: `TritonIRBuilder::createMlirContext` (Triton GPU/CPU and
  the Triton lane probes), the TritonCpuTarget probe, MLIREngine, the CpuKernelExprLane probe, and the Vulkan
  probe, admission and pipeline contexts. TritonCpuTarget adds Triton-CPU's ScalarizeInterface models (as
  `triton_cpu.cc` `load_dialects()` does), and MLIREngine adds the AMX conversion interface.

  Root cause: TritonCpuTarget runs the TTIR inliner and the *-to-LLVM conversions in one PassManager, and the
  PassManager loads every pass's dependent dialects, llvm included, before the inliner runs. No context had the
  llvm inliner interface registered, so `isTritonAvailable()` → TritonCpuGraphBackend self-check aborted the JVM
  ("interface ... promised by dialect 'llvm' but never implemented"). The phase-4-only registration in
  TritonTargetDispatch.cpp, which only papered over this on GPU, is removed. The static MinGW Vulkan graph defines
  `SD_MLIR_STATIC_SPIRV_GRAPH` (FindMLIR.cmake): it loads none of the promising dialects, so it gets an empty set.

### 3m. A call's output arity comes from its op's contract; Accelerate activation-gradient rows

Amended by ADR-0184 (2026-11-19): the Accelerate activation-gradient rows this section describes (elu_bp, selu_bp,
softplus_bp, softsign_bp on `AccelerateActivationGradientPrimitive`) are removed design. Each gradient was a vendor exp /
abs / add / square / divide chain finished by a native gradO multiply, so Accelerate has no row for them and native runs
them (`AccelerateDerivedDelegationParityTest.activationGradientsHaveNoRowAndRunNative`). The optional-outputs arity fix
below is unaffected.

**Optional outputs.**
- *Defect.* `DerivedDelegationHelper::resolve` sized every eager invocation by `OpDescriptor::getNumberOfOutputs()`.
  That count is only the op's minimum. conv2d_bp, deconv2d_bp, depthwise_conv2d_bp, conv3dnew_bp and conv1d_bp
  declare 2 outputs and write gradB as output 2 when the bias role is bound; sconv2d_bp adds its pointwise and
  bias gradients the same way. gradB therefore never reached `dispatchEager`, the 4-in/3-out `*BackwardBias`
  mappings named an output outside the call, and every vendor's biased BP row declined on every call (oneDNN,
  cuDNN, MIOpen). The decline was logged only under debug+verbose, so the parity tests saw native results with
  `helper = 0`.
- *Fix.* `contractOutputArity` (DerivedDelegationHelper.cpp) asks the op's own contract.
  - For a CONVOLUTION row, `describeConvolutionBindings` over the call's operand shapes states every bound output
    role (data/weight/pointwise/bias gradient, history). The arity is the declared count, raised to cover those
    roles.
  - The arity is never inferred from environment state, such as preallocated, stale or lazily allocated arrays.
  - A fast-path call's output list is cross-checked against it. A mismatch throws; it is not resolved with
    `max()`. An in-place call with no output list is exempt, because `getZ` forwards its inputs.
  - An op that declares a runtime output count while no contract states one is declined.
  - `uncoveredOutput` still requires the resolved call to write every output.
  - Any other family with optional outputs states them through its own contract in this function.
- *Catalog coverage.* A declared row that never admits for a supported shape class is a catalog ISSUE, not a
  debug-only line: `DerivedDelegationHelper.h`'s `DELEGATION_ROW_SAMPLE_DECLINED` kind
  (`crossCheckKernelSpecCatalog`) covers exactly this case -- a row that registered, but whose own
  registration sample then declines end-to-end through the same stack a real call takes.

**Accelerate ACTIVATION_GRADIENT rows (gap G2).**
- *Rows.* gradients.cpp's elu_bp/selu_bp/softplus_bp/softsign_bp hand pairs are deleted, together with
  `sdExpAccelerate`, `accelerateBpAlpha` and their `DECLARE_PLATFORM`s. They are now
  `accelerate.activation_gradient/{vforce_elu_bp, vforce_selu_bp, vforce_softplus_bp, vdsp_softsign_bp}_{f32,f64}`
  (`activationGradientMapping`), served by `AccelerateActivationGradientPrimitive`. The device enumerates the new
  API.
- *Admission.*
  - `capability()` needs packed, same-shape operands with no partial overlap; exact aliases are allowed.
  - ELU/SELU/SOFTPLUS are admitted only when the region states `EPILOGUE_CLAMPED_EXP`. Softsign is admitted only
    without it.
  - Any numerics fact other than storage rounds or the clamped exp declines.
- *Run.*
  - Alpha, lambda and alpha·lambda come from the decoded region: elu_bp's float-read alpha, and SELU's constants
    formed in T, as `seluDerivativeEquation` does.
  - The run is blocked through `accelerateVendorBlocks`, so it is threaded and exact-alias safe.
- *Defects removed.*
  - The vForce rows are approximate. The central permission now gates them; the hand pairs never consulted it.
  - softsign_bp wrote `(1 + |x|)^2` into gradI before multiplying by gradO, so it was wrong whenever gradI aliased
    gradO.
  - Softsign's factor is now `vDSP_vabs`/`vsadd`/`vsq`/`svdiv`: exact IEEE steps in native's order, where the hand
    pair used `vvrec`.
- *Tests* (`AccelerateDerivedDelegationParityTest`):
  - `accelerateActivationGradientsDeclineWithoutPermission`;
  - `accelerateActivationGradientsRunWithinUlpBoundWhenPermitted` (8 ulp, aliased and not);
  - `derivedAccelerateSoftsignGradientIsBitExact` (aliased and not).
- *Verification.* acceleratePrimitives.cpp, accelerateOps.cpp, gradients.cpp and accelerateUtils.h are
  UNVERIFIED-ON-HOST: no Linux translation unit compiles them.

### 3n. Index reductions through the REDUCE region; hand helpers that shadowed derived rows; a measured library-semantics receipt

**Index reductions (G16).**
- *Rows.* argmax/argmin are `indexReduceRegionMapping` rows on four vendors. Each row covers declared index type INT64 (the default) and INT32 (the dArg) times the vendor's storage types:

  | Vendor | Rows | Storage | Result binding | Semantics |
  |---|---|---|---|---|
  | cuDNN | `cudnnOps.cu` `cudnnIndexReduceRows` | FLOAT32, DOUBLE | `denseAs(INT32)` | {nan UNPROVEN, tie UNPROVEN} |
  | MIOpen | `miopenOps.cpp` `miopenIndexReduceRows` | FLOAT32 | `denseAs(INT32)` | {nan UNPROVEN, tie UNPROVEN} |
  | ACL | `aclOps.cpp` | FLOAT32, INT32 | `denseAs(INT32)` | {nan UNPROVEN, tie FIRST} |
  | Accelerate | `accelerateOps.cpp` | FLOAT32, DOUBLE | `denseAs(INT64)` | {nan UNPROVEN, tie FIRST} |

- *Dtype translation.* The op's index dtype is the core's translation. `DenseAs` presents dense scratch in the vendor's index type and casts it into the op's declared type on commit. A primitive never sees the op's index dtype.
- *Uniform-adapter guard.* `delegateUniform` (DelegationBackend.cpp) now throws when a mapping pins `output_storage_<r>` to a type that no operand is stored in. A uniform float adapter can therefore never be bound to an index result.
- *Admission.* Every capability() calls `reduceMonoidLegality` with its library's declared `LibraryReduceSemantics`.
  - ACL and Accelerate state tie FIRST. ACL's comes from NEArgMinMaxLayer; Accelerate's comes from vDSP_maxvi/minvi's documented strict compare.
  - Neither ACL nor Accelerate states a NaN rule. Their rows discharge the NaN rule per call only through the host proof `vendordomain::vendorOperandNeverNaN` (`platform/VendorDomainAdmission.h`), which declines the call when it cannot prove the operand NaN-free.
  - vDSP never writes a position for a slice where nothing beats -inf/+inf, so the primitive seeds 0, which is native's answer.
  - Accelerate admits full reductions only; ACL admits one axis.
- *Deleted.* `armcompute/argmax.cpp`, `armcompute/argmin.cpp`, the argmax/argmin pairs in `accelerate/comparison.cpp`, and their DECLARE_PLATFORM lines.
- *Missing apis.* Three rows had been registered with an api missing from the device's `apis`, so they could never resolve: `cudnn.lrn`, `accelerate.index_reduce` and `acl.index_reduce`. All three are added.

**Hand helpers that shadowed derived rows (LRN).**
- *Defect.* `DerivedDelegationHelper` skips a derived row whose (hash, engine) a hand PLATFORM_IMPL already holds. The hand LRN files (`mkldnn/lrn.cpp`, `armcompute/lrn.cpp`, and the forward half of `cudnn/lrn.cu`) therefore shadowed the `lrnRegionMapping` rows. They also bypassed those rows' `approximateTranscendental` permission: vendor pow ran with the permission off. This was found by `DerivedDelegationHelperParityTest.oneDnnLrnDeclinesWithoutPermission`.
- *Fix.* The forward hand files are deleted, which supersedes G17's note that they stay in place.
- *lrn_bp.* cuDNN `lrn_bp` stayed hand-written at first because no NORM backward region existed. Its PLATFORM_CHECK asked the same `approximateTranscendentalRejection` the region uses. It has since been superseded: lrn_bp is a derived NORM/1 LOCAL_RESPONSE_BP row (§3u).
- *Catalog check.* The delegation-core catalog check is asked to flag "derived row shadowed by a hand PLATFORM_IMPL".

**Why cuDNN and MIOpen decline, and the evidence that would change it.**
- *Undocumented behavior.* CUDNN_REDUCE_TENSOR_FLATTENED_INDICES and miopenReduceTensor document neither a tie rule nor what CUDNN_NOT_PROPAGATE_NAN writes for an all-NaN slice.
  - Partial (value, index) pairs merge in an implementation-defined order.
  - A device operand cannot be scanned for NaN without a sync.
  - So both rules are UNPROVEN and the rows decline.
  - This is acceptable only as an interim, and only because the decision is now measured instead of argued.
- *Probe registry.* `LibrarySemanticsProbe.h/.cpp` (graph/kernelspec) adds the registry.
  - A library registers a probe that runs its production launch on the shared crafted slices from `indexReduceProbeBatches`.
  - Lengths are 7, 33, 257, 1025, 4099 and 65537, straddling warp and block boundaries.
  - Tie slices: constant slices, all-seed slices, extremes at both ends, extremes at every 32nd and every 256th position.
  - NaN slices: NaN before or after a unique extreme, NaN interleaved, all-NaN.
- *Classification.* The core classifies the written positions against native's fold, `nativeIndexReducePosition`, and appends one line per measurement to `kernelSpecCatalogReport()`:
  `LIBRARY_SEMANTICS <lib> <primitive> <monoid> <storage> version=… declared_* measured_* trials=… verdict=MATCH|PROMOTE|CONTRADICTED evidence=…`
  - The probes run once per process, never on an op path.
- *cuDNN probe.* `cudnnFlattenedIndicesProbe` (cudnnPrimitives.cu) runs the same `launchFlattenedIndexReduce` that `run()` uses: 4 repeats × {ARGMAX, ARGMIN} × {FLOAT32, DOUBLE}.
- *Gating test.* `CudnnDerivedDelegationParityTest.cudnnFlattenedIndicesSemanticsProbeMatchesDeclaration` fails on anything but MATCH.
  - **PROMOTE** means the device measured FIRST/SKIPS_TO_IDENTITY (or another rule) that the declaration leaves UNPROVEN. In that case, declare the measured rule scoped to the measured `CUDNN_VERSION` range, and turn `cudnnIndexReduceRowsAreRegisteredAndDecline` into an admission test.
  - **CONTRADICTED** means a declared rule is false on the device.
- *Rule promotion.* A rule is promoted only when every trial at every length, repeat and dtype agrees. One disagreeing trial leaves it UNPROVEN, and the evidence field names the first such trial.
- *MIOpen.* `miopenFlattenedIndicesProbe` (miopenPrimitives.cpp) is the same shape over `miopen_bridge::reduceTensorIndices`, through the `launchMiopenIndexReduce` that `run()` uses: FLOAT32, ARGMAX and ARGMIN, 4 repeats. It passes zluda-miopen check_syntax; runtime is UNVERIFIED-ON-HOST.

**Verification.**
- check_syntax:
  - cuda-cudnn PASS: cudnnPrimitives.cu, cudnnOps.cu, lrn.cu, and cudnnUtils.h (12 TUs).
  - zluda-miopen PASS: miopenPrimitives.cpp, miopenOps.cpp, miopenBridge.cpp.
  - cpu PASS: DelegationBackend.cpp, mkldnnUtils.h (24 TUs), LibrarySemanticsProbe.cpp, NativeOps_dsp_shared.cpp.
  - ACL and Accelerate files are UNVERIFIED-ON-HOST.
- Parity tests:
  - `CudnnDerivedDelegationParityTest`: 24 index-reduce cases, 12 lrn_bp cases, and the probe gate.
  - `AclDerivedDelegationParityTest`: 16 admit cases, 4 NaN-decline cases, and a census check.
  - `AccelerateDerivedDelegationParityTest`: 40 admit cases, 12 decline cases, and a census check.
  - Each test asserts helperRan or the census, plus a Java reference of native's fold.
  - Runs are pending on the lead's cpuB2 and cuda-cudnn lanes.

### 3o. Remaining hand-written vendor helpers: the authoritative census

This table is the remaining-work list for delegation vendors. It covers every `PLATFORM_IMPL`/`PLATFORM_CHECK` pair
still present under `ops/declarable/platform/`, taken from a grep of the tree.

- **Region** says whether a central `ProgramApiMapping` builder already exists for the op's body:
  - *yes*: a builder exists; the conversion is vendor-side work only.
  - *partial*: a builder exists but lacks a fact this vendor needs.
  - *no*: the core has no region for the body.
- **Owner** marks work assigned to another worker this round. "—" means unowned (vendor-rows).
- **Not in the table:**
  - MIOpen has no hand-written pairs left; its gaps are cuDNN-parity gaps, listed after the table.
  - cuBLASLt and the Vulkan `MmulHelper` paths are dispatch inside `MmulHelper`, not `PlatformHelper`s, so this framework does not cover them.
  - `mkldnnEltwise.h`'s `DEFINE_MKLDNN_ELTWISE_*` macros have zero invocations; they are dead text, not helpers.

| Engine | Op(s) | File | Region | Blocker / next step | Owner |
|---|---|---|---|---|---|
| oneDNN | mergeadd | mkldnn/sum.cpp (comment only) | no row (ADR-0184) | A single `dnnl::sum` is not proven to reproduce native's left-to-right fold from 0 (`helpers/cpu/merge.cpp`'s `mergeAdd_`), and chaining the `add` row over the inputs is several vendor calls for one op, so mergeadd runs natively. | — |
| oneDNN | concat, transpose, permute, squeeze, flatten, flatten_2d, split, split_v | ~~mkldnn/{concat,transpose,reshape,split}.cpp~~ | yes (LAYOUT/1) | **CONVERTED (2026-10-30).** reorder_* rows widened to the hand dtypes (ISA-gated HALF/BF16 via `oneDnnIsaComputes`); hand helpers and DECLAREs deleted (§3k). | delegation-core-worker |
| oneDNN | flash_attention, dot_product_attention_v2 | mkldnn/flash_attention.cpp, sdpa.cpp (comment only) | no row (ADR-0184) | oneDNN's primitive API has no attention operation, so neither op has a oneDNN helper and both run natively. The oneDNN Graph lane recognizes the library's SDPA pattern as a lowering rule over consecutive listed ops (`oneDnnCountSdpaChains`). | — |
| oneDNN | gruCell | mkldnn/gru.cpp (note at the top; the file's rows are the `gru` layer) | no row (retired) | **RETIRED (ADR-0184).** No vendor RNN primitive publishes gruCell's r / u / c outputs, so it runs natively (`mkldnn/gru.cpp`, `mkldnnUtils.h`). `gru` and `lstmLayer` are DENSE_RECURRENCE/1 rows. | delegation-core-worker |
| oneDNN | batched_gemm | mkldnn/batched_gemm.cpp | yes (CONTRACT_LIST/1) | **CONVERTED (2026-10-30, G5).** `OneDnnBatchedGemmPrimitive` (one `dnnl::matmul` per pair, eltwise_linear alpha + sum beta post-ops, each operand described by its own strides) on `onednn.matmul` "MatMulList" rows for FLOAT32 and the ISA-gated HALF/BF16 (FLOAT32 accumulator). Declines alpha == 0 (native forms no product). Hand PLATFORM_IMPL/CHECK and DECLARE deleted. Parity: `BatchedGemmDelegationParityTest`. | delegation-core-worker |
| oneDNN | axpy | mkldnn/scale_add.cpp | no | `alpha*x + y` is affine; `classifyBinaryElementwiseBody` only proves two-leaf ops and compare idioms. | — |
| oneDNN | resize_nearest_neighbor | ~~mkldnn/resize.cpp~~ | yes (RESAMPLE/1) | **CONVERTED.** The hand file shadowed the existing `onednn.resample` row (OneDnnResamplePrimitive, which ports its per-axis index check); file and DECLARE_PLATFORM deleted. | vendorRows1 |
| oneDNN | prelu | mkldnn/prelu.cpp | no | `select(x<0, alpha*x, x)` with a broadcast alpha tensor is not a classified binary body. Needs a PRELU idiom in the binary classifier. | — |
| oneDNN | squaredsubtract | mkldnn/eltwise_misc.cpp | no | `(x-y)^2` is a composed binary body (the classifier declines composed roots). | — |
| oneDNN | identity | mkldnn/eltwise_misc.cpp | partial | IDENTITY/copy has no delegation region. A vendor copy has no value over native's; candidate for deletion. | — |
| oneDNN | xw_plus_b_bp | mkldnn/xw_plus_b.cpp (comment only) | no row (ADR-0184) | dLdx = dLdz . W^T and dLdw = x^T . dLdz (two contractions) plus dLdb = REDUCE_SUM(dLdz, 0) are several vendor calls for one op, so it runs natively; the `DelegatedComposition` of §3c is removed. | — |
| cuDNN | affine_grid, grid_sample | cudnn/spatial_transformer.cu | yes (SPATIAL_TRANSFORM/1, §3u) | **CONVERTED (2026-10-30, linalg-ctc-worker).** `CudnnSpatialTransformPrimitive` runs on `cudnn.spatial_transform` rows (`cudnnSpatialTransformRows`): affine_grid FLOAT32, and grid_sample HALF/FLOAT32/DOUBLE. It admits only 2-D, align_corners = 1, bilinear and zero padding, with grid extents of at least 2. The hand PLATFORM_IMPL/CHECK pair, the unused Bp helpers and the DECLAREs are deleted. | linalg-ctc-worker |
| cuDNN | sconv2d | ~~cudnn/sconv2d.cu~~ | no row (ADR-0184) | **RETIRED (2026-10-30).** The file and DECLARE_PLATFORM are deleted. The composition that was to register in its place (`buildSconv2dComposition`, §3j: depthwise_conv2d, then 1x1 conv2d) is removed: two cuDNN ops for one op is not a row (`cudnnUtils.h`, `cudnnOps.cu`), so sconv2d runs natively. `cudnnSconv2dCompositionMatchesNative` no longer exists. | linalg-ctc-worker |
| cuDNN | deconv3d, deconv3d_bp | ~~cudnn/deconv3d.cu~~ | yes (CONVOLUTION/1 DECONV_GEMM_COL2IM(_BP), rank 3) | **CONVERTED (2026-10-30).** `cudnnDeconvolutionRows` registers the four DECONV tuples at spatial rank 3 on `CudnnConvolutionPrimitive`. Its rank-2 scoping in `capability()` is removed (B6); `runDeconvForward`/`runDeconvBackward` were already rank-generic. The file and DECLAREs are deleted. Parity: `cudnnDeconv3dForwardIsDerivedAndAgrees` and `cudnnDeconv3dBackwardIsDerivedAndAgrees`, NCDHW/NDHWC × dilation 1/2. | linalg-ctc-worker |
| cuDNN | identity | ~~cudnn/transform.cu~~ | no row (retired) | **RETIRED (2026-10-30).** The helper was a `cudnnTransformTensor` copy: native's traffic plus host descriptor setup, and no region states a pure copy. The file and DECLARE_PLATFORM are deleted. `cudnnIdentityHelperIsRetired` asserts that no CUDA helper runs and that the result is bit-exact. | linalg-ctc-worker |
| cuDNN | static_rnn, dynamic_rnn | cudnn/static_dynamic_rnn.cu | yes (DENSE_RECURRENCE/1 ELMAN_RNN) | **CONVERTED (2026-10-30).** `CudnnElmanRnnPrimitive` (CUDNN_RNN_TANH + DOUBLE_BIAS from `splitBias`, both layouts, h0, maxTimeStep lengths) registered in `cudnnDenseRecurrenceRows`; hand PLATFORM_IMPL/CHECK + DECLAREs deleted. MIOpen twin `MiopenElmanRnnPrimitive` (§3k). | delegation-core-worker |
| cuDNN | ctc_loss, ctc_loss_grad | ~~cudnn/ctcloss.cu~~ | no row (retired) | **RETIRED (2026-11-19, c2-onednn-graph, ADR-0184).** `cudnnCTCLoss_v8` applies a softmax to its input where native uses the logits as log-probabilities. The row reached native's result with `helpers::ctcSoftmaxCompletion`, a native kernel that edited the vendor's loss and gradient after the call and wrote native's own values for empty, past-the-end and infeasible samples. A vendor result is never edited by native code, so the file, `cudnnCtcPrimitives.h`, the completion helper, the `cudnn_ctc_pack` and `ctc_softmax_completion` launch dims, `CTCLossDesc`, `CudnnFamily::CTC_LOSS` and `ctcSoftmaxVendorRejection` are deleted and the native op runs. `CtcRegionParityTest.noVendorServesCtcAndNativeComputesTheCall` asserts that no helper serves the ops and that the result is native's bits. | c2-onednn-graph |
| cuDNN | lrn_bp | cudnn/lrn.cu | yes (NORM/1 LOCAL_RESPONSE_BP, §3u) | **CONVERTED (2026-10-30, linalg-ctc-worker).** `CudnnLrnBackwardPrimitive` runs on `lrnBackwardRegionMapping` rows (`cudnnLrnBackwardRows`): HALF→FLOAT32, FLOAT32 and DOUBLE. It calls cudnnLRNCrossChannelBackward, declining an asymmetric window and a gradI that aliases an input. The hand PLATFORM_IMPL/CHECK pair and the DECLARE are deleted. oneDNN (`OneDnnLrnBackwardPrimitive`, lrn_backward) and MIOpen (`MiopenLrnBackwardPrimitive`, miopenLRNBackward through the bridge) register the same mapping. | linalg-ctc-worker |
| ACL | tile, reverse, pad, squeeze, reshape, batch_to_space, space_to_batch, identity, slice, split, unstack, strided_slice, stack, concat, broadcast_to, assign, expand_dims, transpose, space_to_depth, depth_to_space, flatten, gather, embedding_lookup, onehot | armcompute/*.cpp | yes (LAYOUT/1) for the layout ops; partial for gather/embedding_lookup/onehot | ACL LAYOUT rows (§3l) are in progress. Gather-family needs index-read facts. | mlir-cpu-worker |
| ACL | boolean_not | armcompute/logical_not.cpp | no | A BOOL unary map is not a classified UNARY_MATH/ACTIVATION body. | — |
| ACL | l2_normalize | ~~armcompute/l2_normalize.cpp~~ | no row (ADR-0184) | **RETIRED.** The `acl.norm` L2_NORMALIZE row ran `AclNormPrimitive`'s `runL2Normalize`, a chain of ACL functions (SUM_SQUARE, LINEAR(+eps), SQRT, a division). `NEL2NormalizeLayer` computes x / sqrt(max(sum(x^2), eps)) where native computes x / sqrt(sum(x^2) + eps), so no single ACL function serves the op and it runs natively (`aclOps.cpp`, `aclPrimitives.cpp`). | vendorRows1 |
| ACL | thresholdedrelu | ~~armcompute/thresholded_relu.cpp~~ | no row (ADR-0184) | **RETIRED.** The row ran `NEElementwiseComparison(Greater, broadcast theta)` and then `NESelect(mask, x, 0)`: two vendor calls for one op, and ACL has no THRESHOLDED_RELU `ActivationFunction` enumerator, so the op runs natively (`aclOps.cpp`). | vendorRows1 |
| ACL | reduce_max, reduce_min | armcompute/reduce_{max,min}.cpp | partial | REDUCE/1 MAX/MIN rows need the `LibraryReduceSemantics` NaN/tie declaration (§3n) before admission. | central-regions-worker (reduce semantics) |
| ACL | moments | armcompute/moments.cpp | no | Two-output composed reduction (mean + variance). | — |
| ACL | xw_plus_b | ~~armcompute/xw_plus_b.cpp~~ | yes (CONTRACT_EPILOGUE/1) | **CONVERTED (UNVERIFIED-ON-HOST).** Epilogue rows now register with transposes; AclGemmPrimitive declines a transposed left operand, runs NEGEMM untransposed, and runs a transposed right operand with exactly a bias as the hand file's NEFullyConnectedLayer(transpose_weights). | vendorRows1 |
| ACL | resize_nearest_neighbor | ~~armcompute/resize_nearest.cpp~~ | yes (RESAMPLE/1) | **CONVERTED (UNVERIFIED-ON-HOST).** New `acl.resample` row, AclResamplePrimitive (aclResamplePrimitives.cpp): NEScale NEAREST with the hand CHECK's per-axis index-equality admission. | vendorRows1 |
| Accelerate | softmax_bp | ~~accelerate/gradients.cpp~~ | no row (ADR-0184) | The vDSP chain is several vendor calls assembling one result, so softmax and softmax_bp run natively (`accelerateOps.cpp`, `accelerateUtils.h`). | — |
| Accelerate | lu, cholesky, svd | accelerate/linalg.cpp | yes: LINALG/1 rows (`accelerateLinalgRows`, §3p) | **CONVERTED (UNVERIFIED-ON-HOST).** One `AccelerateLinalgPrimitive` per op, one LAPACK routine per matrix, admitting from `decodeLinalgRegion`; the hand pairs are removed. | linalg-ctc-worker |
| Accelerate | qr, solve, matrix_inverse, matrix_determinant | accelerate/linalg.cpp | no row (ADR-0184) | Each takes several LAPACK calls, or a native edit of the LAPACK result, so the four run natively (`accelerateOps.cpp`). | linalg-ctc-worker |
| Accelerate | clipbyvalue | ~~accelerate/comparison.cpp~~ | yes (ELEMENTWISE/1 CLAMP) | **CONVERTED.** The CLAMP row of `AccelerateActivationPrimitive` runs one `vDSP_vclip` over runtime bound operands or the relu6 shape [0, 6]; a static clamp to other bounds declines in `capability()` and runs natively. `vDSP_vclip` is the compare native's `clipByValue_<T>` uses, so a NaN passes through identically and the row needs no NaN proof. The hand pair is deleted. | — |
| Accelerate | reduce_norm_max | ~~accelerate/comparison.cpp~~ | no row (ADR-0184) | `cblas_i?amax` returns an index and documents no NaN behavior, so max(\|x\|) under the central NaN-first rule needs a native read and scan, which is not one vendor operation; the op runs natively. | — |
| Accelerate | axpy | accelerate/axpy.cpp | no | Affine body (see oneDNN axpy). | — |
| Accelerate | lrelu | ~~accelerate/elementwise.cpp~~ | no row (ADR-0184) | **RETIRED.** `max(alpha*x, x)` is a `vDSP_vsmul` plus a `vDSP_vmax` finished by a native loop, with an undocumented NaN/±0 rule for vmax, so lrelu runs natively. Defect found before the retirement: the hand CHECK admitted alpha < 0, where x = -0 makes vmax pick between +0 and -0 against native's -0. | — |
| Accelerate | hardsigmoid, softsign | ~~accelerate/elementwise.cpp~~ | no row (ADR-0184) | **RETIRED.** Each body is a chain of vDSP calls finished by a native loop (several vendor calls for one op), so both run natively. | — |
| Accelerate | reduce_max, reduce_min | accelerate/reductions.cpp (comment only) | no row (ADR-0184) | `vDSP_maxv`/`vDSP_minv` document no NaN position, and the central MAX/MIN contract (the first NaN wins with its exact bits, ADR-0182) can only be met by an explicit native scan, which is a native region and not a vendor operation, so both run natively. | central-regions-worker |
| Accelerate | layer_norm, layer_norm_bp, batchnorm | ~~accelerate/layer_norm.cpp, batchnorm.cpp~~ | no row (ADR-0184) | **RETIRED.** The bodies were vDSP_meanv / vsadd / vsq / vsmul / vmul / vadd sequences per row (and a BNNS layer-normalization filter, NCHW only, for batchnorm): several vendor calls assembling one result. Both files are deleted and the ops run natively (`accelerateOps.cpp`). | — |
| Accelerate | assign | accelerate/blas_extra.cpp | partial | Copy; no value over native; candidate for deletion. | — |
| Accelerate | reverse, legacy_sort | accelerate/utilities.cpp (comment only) | yes: LAYOUT/1 `accelerate_reverse` and ORDER/1 `vdsp_vsort` rows (`accelerateOps.cpp`) | No hand helper is left in `utilities.cpp`. | mlir-cpu-worker (reverse) |
| Accelerate | conv2d_bp | accelerate/conv2d.cpp | yes (CONVOLUTION/1 backward; arity fixed in §3m) | Vendor conversion onto BNNS backward. | — |
| Accelerate | Where | accelerate/select.cpp | no | Ternary select idiom. | central-regions-worker |
| Accelerate | pad, tile, concat | accelerate/select.cpp (comment only) | no row (ADR-0184) | vDSP has no single concatenate / pad / tile function: the removed bodies were a `vDSP_vfill` plus a cblas copy (pad), a copy per repetition (tile) and a copy per operand (concat), several vendor calls assembling one result. The generic ops run. | mlir-cpu-worker |
| Accelerate | reduce_variance, reduce_stdev, reduce_logsumexp, moments | accelerate/statistical_reductions.cpp | no | Composed (two-pass / log-sum-exp) reductions; REDUCE/1 is one pre-map plus one monoid. | — |
| Accelerate | conv1d, depthwise_conv2d | accelerate/conv1d.cpp | yes (CONVOLUTION/1) | conv1d: NCW default not verified against `decodeWindowRegion`. depthwise: the BNNS groups layout needs its own row. | — |
| Accelerate | batched_gemm | accelerate/batch_ops.cpp | yes (CONTRACT_LIST/1) | **CONVERTED (2026-10-30, G5, UNVERIFIED-ON-HOST).** `AccelerateBatchedGemmPrimitive` (looped `cblas_sgemm`/`cblas_dgemm`, the hand helper's calls verbatim) on `accelerate.matmul` "MatMulList" rows for FLOAT32/DOUBLE. Admission ports the hand CHECK ('f'-packed operands, int extents, no output overlap) and adds the alpha == 0 decline. Hand pair and DECLARE deleted. | delegation-core-worker |
| MPS | conv2d | mps/mps_conv.mm | yes (CONVOLUTION/1) | **CONVERTED (UNVERIFIED-ON-HOST).** `MpsConvolutionPrimitive` on the `mps.conv` row: one MPSGraph convolution node. `capability()` declines a biased call (the bias is a second MPSGraph node) and any call with a non-finite operand (§3i, host-side `vendordomain::vendorOperandsAllFinite`); the hand pair is deleted. | — |
| MPS | batched_gemm | mps/mps_blas.mm | yes (CONTRACT_LIST/1) | **CONVERTED (2026-10-30, G5, UNVERIFIED-ON-HOST: no Apple toolchain).** `MpsBatchedGemmPrimitive` on an `mps.matmul` "MatMulList" FLOAT32 row. It stages every pair into one batched MPSMatrix (the region guarantees uniform pair shapes), using the column-major-as-transposed-row-major trick, and encodes one `MPSMatrixMultiplication` per run of pairs sharing (alpha, beta == 0) over `batchStart`/`batchSize`. The staged C is beta*0 (native's nullified output), never the output's prior content. Declines alpha == 0, non-'f'-packed operands, and work below `kMpsMinGemmWork`. HALF is not registered because MPS does not document its f16 GEMM accumulator precision, while native accumulates in FLOAT32. Hand pair deleted, along with the orphaned matmul DECLARE in mpsUtils.h. Parity: `BatchedGemmDelegationParityTest` (MPS engine, 1024^3 extents) and `MpsDerivedDelegationParityTest`, whose census test now expects DERIVED matmul/batched_gemm. | delegation-core-worker |
| MPS | dot_product_attention, multi_head_dot_product_attention | ~~mps/mps_attention.mm~~ | no row (ADR-0184) | **RETIRED.** MPS has no attention helper; `mps_attention.mm` is deleted and both ops run natively. | — |

**MIOpen parity gaps versus cuDNN.** No hand-written MIOpen pairs remain. Re-audited 2026-10-30: no PLATFORM_IMPL or PLATFORM_CHECK exists under `platform/miopen/`. The 24 orphaned `DECLARE_PLATFORM(..., ENGINE_ZLUDA_AMD)` lines in `miopenUtils.h` declared classes that nothing defined or registered, and they are deleted. Those ops were conv2d/3d (+bp), depthwise_conv2d (+bp), avg/max pool 2d/3d (+bp), batchnorm (+bp), relu, relu6, sigmoid, tanh, softmax (+bp) and log_softmax (+bp). Every one is served by a derived row in `miopenDelegationOps`, except softmax and log_softmax forward, which stay native by design. `PlatformRegistrationSourceTest#miopenHasNoHandHelpersOnlyDerivedRows` asserts this. The remaining gaps are cuDNN rows MIOpen has no row for:

- *elu_bp (ACTIVATION_GRADIENT): done* (see below).
- *REDUCE value rows (sum, mean, prod, norm1, norm2, norm_max).*
  - Needs a `miopen_bridge::reduceTensor` value entry. `miopenReduceTensor` supports ADD/MUL/AVG/NORM1/NORM2/AMAX.
  - FLOAT32/HALF only; MIOpen has no DOUBLE.
- *op_tensor add/mul/biasadd.*
  - Needs `miopenOpTensor` in the bridge. MIOpen's `miopenTensorOp` has ADD/MUL/MIN/MAX; SUB is ADD with beta = -1.
- *Not portable:* SILU and DOUBLE storage have no MIOpen counterpart, so those cuDNN rows have no MIOpen row.

**Vendor conversions (correctness first).**

- *Accelerate selu/softplus → `vforce_selu` / `vforce_softplus` ELEMENTWISE/1 rows (superseded by ADR-0184: neither row exists, and selu and softplus run natively).*
  - The hand pairs ran vForce expm1/exp/log1p with no approximate-transcendental permission check (a numerics bypass).
  - The bodies moved verbatim into `AccelerateActivationPrimitive` with a native fallback for subnormals and |x| >= 87. That fallback edited the vendor's result, and a chain of vForce calls finished by a native loop is not one vendor operation. Both rows are removed: `AccelerateActivationPrimitive` lists RELU, CLAMP and TANH only (`acceleratePrimitives.cpp`).
  - `elementwise.cpp`'s pairs and their `DECLARE_PLATFORM` lines are deleted.
  - The test `AccelerateDerivedDelegationParityTest.approximateTranscendentalCases` no longer exists; `activationsWithoutAVendorFunctionRunNative` pins that these activations have no row and the output is native's.
  - UNVERIFIED-ON-HOST.
- *cuDNN elu_bp rows → approximate.*
  - `activationBpCUDNN` recomputes y with cuDNN's own device exp and forms `gradO * (y + alpha)`: a different rounding than native's `alpha * exp(x)`, and no [-88, 88] clamp.
  - The rows were declared exact, so elu_bp reached cuDNN with the permission off. They are now `approximateTranscendental = true`.
  - `CudnnDerivedDelegationParityTest.cudnnEluBpIsDerivedAndAgrees` now asserts a decline without the permission and a run with it.
  - check_syntax cuda-cudnn PASS (`cudnnOps.cu`).
- *MIOpen elu_bp (cuDNN parity).*
  - New `miopen_bridge::activationBackward`: it recomputes y with `miopenActivationForward` into a stream-ordered `Workspace` (capture fails closed), then calls `miopenActivationBackward`.
  - New `MiopenActivationGradientPrimitive`, with capability equal to cuDNN's: packed same-shape FLOAT32/HALF/BFLOAT16, ELU with alpha == 1 only.
  - New `miopen.activation_gradient/miopen_elu_bp` rows, approximate, FLOAT32/HALF/BFLOAT16; the device enumerates the api.
  - Test: `MiopenDerivedDelegationParityTest.miopenEluBpIsPermissionGatedAndAgrees` (decline without the permission, run and agree with it).
  - check_syntax zluda-miopen PASS: `miopenBridge.cpp`, `miopenPrimitives.cpp`, `miopenOps.cpp`; `miopenBridge.h` and `miopenPrimitives.h` are checked through those TUs.
- *Accelerate lrelu.* The CHECK now declines alpha < 0 (the signed-zero defect in the table). UNVERIFIED-ON-HOST.

### 3q. B7 unification: shared registry accessor, attention profile, static-view region (2026-10-30, graph-partition worker)

B7's four graph-partition lanes (`OneDnnGraphKernelExprLane`, `OpenVinoKernelExprLane`,
`NnapiKernelExprLane`, `AclKernelExprLane`) each kept private, hand-maintained copies of logic
that was either identical across lanes or identical to an eager B2 table. This round replaces the
proven duplicates with three new shared headers, applied where the duplication was real (not
every private table was one -- see the ACL/NNAPI note below).

- **`graph/kernelspec/DelegationBackendMappings.h`** (+ `DelegationBackend.cpp`):
  `delegationBackendMappings(samediff::Engine)` returns every `ProgramApiMapping` row registered
  for that engine's eager B2 table (`registerDelegationBackend`), forcing any still-pending
  `registerDelegationBackendProvider` to run first. `BackendRecord` (DelegationBackend.cpp,
  internal) gained an `engine` field to make this possible. `kGraphPartitionRowDivergesBit` is a
  lane-local bit on `ProgramApiMapping::capabilities` above `kDeviceCapabilityCount` (admission-
  neutral: `DeviceProfile::lacks` only ever tests bits below that), reserved for a row whose
  graph-partition behavior genuinely diverges from its eager one.
  - **Audit finding, not yet applied**: close reading showed oneDNN Graph's own POOL/CONVOLUTION/
    CONTRACT rows are NOT byte-identical to oneDNN's eager rows after all -- eager's `poolMappings`/
    `appendOneDnnConvolutionOps` target the oneDNN *primitive* ABI (open rank, real dilation,
    entries like `Conv2DForward`), while the graph lane's `appendOneDnnWindowMappings`/matmul rows
    target the oneDNN *Graph* op-kind ABI (AvgPool rank/dilation pinned -- the Graph op has no
    dilation attribute -- entries like `Convolution`/`MaxPool`, `dnnl_graph_op_matmul`). Two of the
    ten+ window tuples (`MaxPool`, `MaxPoolBackward`) are literally identical; the rest are not.
    Forcing all of them onto one row via `delegationBackendMappings` would either lose the
    AvgPool rank/dilation pinning the Graph op needs or silently narrow the eager primitive's open
    rank. Left unconverted; flagged here rather than forced. ACL's graph lane has only one CONTRACT
    row (`acl.neon.negemm`) built via the same `denseContractMapping` central helper the eager
    `acl.contract`/`acl_matmul` row's sibling `eagerContractMapping` parallels -- not a private
    duplicate of the eager row, just a different, narrower ABI target; the real gap is coverage
    (eager also has POOL/CONVOLUTION/NORM/LAYOUT/FILL/RESAMPLE with no graph-lane counterpart at
    all), which is new emitter work, not deduplication. NNAPI and OpenVINO have no eager B2 table
    to compare against (no `registerDelegationBackendProvider` call for either engine exists).
- **`graph/kernelspec/AttentionVendorProfile.h`** (+ impl): `oneDnnAttentionRejection` and
  `openVinoAttentionRejection` both call `kernelspec::attentionProfileRejection(dispatch, profile)`
  over the same `dispatch.attention` (`AttentionContract`), each `AttentionVendorProfile` stating
  only where its lowering differs. Both admit causal attention: OpenVINO through an explicit
  additive mask; oneDNN Graph through the implicit GenIndex/GreaterEqual/Select idiom when
  `seqK <= seqQ` and a per-compiled-segment `[seqQ, seqK]` additive-mask constant when
  `seqK > seqQ` (the right-aligned KV-cache decode case). ACL and NNAPI have no attention admission
  of their own (confirmed: no `AttentionContract`/`StaticView` references in either lane file), so
  nothing to convert there.
- **`graph/kernelspec/StaticViewRegion.h`** (+ impl): `staticViewRegionMapping(api, semantic, entry)`
  replaces oneDNN Graph's and OpenVINO's identical inline VIEW/RESHAPE+VIEW/PERMUTE(+VIEW/BROADCAST)
  row-building loops. `decodeStaticViewCall(call, valueMatchesInputShape, valueMatchesInputType)`
  replaces `oneDnnStaticView`'s and `openVinoStaticView`'s identical central-side attribute/shape/
  dtype validation ladder; each lane still makes its own one vendor-SDK comparison (dg::logical_tensor
  dims/dtype vs. ov::PartialShape/ov::element::Type) and its own op-kind emission switch
  (`StaticTranspose`/`StaticReshape` vs. `Transpose`/`Reshape`/`Broadcast`) -- that part is not
  duplicated and stays per-lane. The builder holds no list of element types: it is
  `staticViewRegionMapping(api, semantic, entry, storageMapped)`, and each lane passes a predicate over
  its vendor's one storage table (`openVinoStorageElements()`, `oneDnnGraphStorage`), so a view row
  carries exactly the types its vendor spells. OpenVINO's `Transpose` and `Broadcast` take the mapped
  types of at most 4 bytes (the CPU plugin keeps their data port in a oneDNN memory, which has no
  8-byte element); `Reshape` takes every mapped type.
- **Contiguity (B7 native-region/vendor-operand checks)**: `OneDnnGraphBackend.cpp`,
  `NnapiGraphBackend.cpp` and `MlxIRBuilder.cpp` (2 sites) switched from
  `ordering()=='c' && shape::strideDescendingCAscendingF(...)` to
  `kernelspec::VendorTensorLayout::of(*arr).isDenseC()`, which ignores size-1 axes the way
  cuDNN/MPS/Accelerate's layout checks already do. `AclGraphBackend.cpp` already used
  `VendorTensorLayout`; unchanged.
- **`graph/NativeRegionStaging.h`** (+ impl): `isDenseCOrderOperand`, `makeDenseNativeRegionInput`,
  `makeDenseNativeRegionOutput`/`NativeRegionOutputWriteback` -- lifted verbatim from
  `OneDnnGraphBackend.cpp`'s private `isDenseCOrderNativeOperand`/`makeDenseNativeRegion{Input,
  Output}`/`OneDnnNativeRegionOutputWriteback` (now a type alias onto the shared struct) -- is the
  one NativeSlotRegion operand dense-check-and-stage helper. NNAPI's own
  `isDenseCOrder`/dup('c') staging and its separate aligned/padded driver I/O staging
  (`NnapiGraphBackend.cpp`), OpenVINO's `ovCopyPhysical`/`ovStageInput`/`ovUnstageOutput`
  (`OpenVinoGraphBackend.cpp`, permutation-based physical reordering through `NDArray::permute`+
  `assign`), and ACL's `copyAclTensorBytes` (coordinate-walk byte copy with overlap-safe
  snapshotting for a forwarded input/output alias) are mechanically distinct from the oneDNN
  dup('c')-or-zero-copy pattern -- see 3r below for the closed decision on each.
- **`graph/GraphBackendCommon.h`'s `planSourceArray`**: folded in as the one bounds-checked
  wiring-source resolution for `NnapiGraphBackend.cpp`'s `resolveSourceArray` (3 call sites),
  `OneDnnGraphBackend.cpp`'s `resolveWiringArray`/`resolveArray` (13 call sites), and ONE of
  `AclGraphBackend.cpp`'s inline sites (the `inputArrays[i]` loop). The other ACL sites inspected
  (`slotToTensor`/`extToTensor` map iteration, the `-1` "no output" sentinel) use a plain,
  already-disambiguated slot index, not the signed source-index convention `planSourceArray`
  normalizes -- converting them would have been a behavior change, not a refactor, so they were
  left alone.

Deferred, out of this round's scope: the multi-op fusion proof tests (OpenVINO compiled-graph
primitive-count parity test, oneDNN Graph relu-fusion case, ACL/NNAPI `assumeTrue`-gated
partition/segment-count gates); closed in 3r below.

### 3r. B7 close-out: staging-merge decision, MaxPool row-sharing proof, fusion tests

Closes the two items 3q left open: the "not yet migrated" `NativeRegionStaging` note and the
deferred fusion-proof tests. Also re-verified, against the live source (not the prior round's
notes), the eager-table hookup 3q's audit finding above describes: `OneDnnGraphKernelExprLane.cpp`'s
`appendOneDnnWindowMappings` (lines ~2334-2374) pulls the `MaxPool`/`MaxPoolBackward` rows directly
out of `kernelspec::delegationBackendMappings(ENGINE_ONEDNN)` (the eager oneDNN POOL/1 table,
`onednnOps.cpp`'s `poolMappings`) by `(semantic, entry)` match, re-namespacing only `row.api` to
`"onednn.window"`; every other row it builds (`CONV_IM2COL_GEMM`/`DEPTHWISE`/`DECONV` families,
`AvgPool`/`AvgPoolBackward`) is marked `kernelspec::kGraphPartitionRowDivergesBit`. Each lives in
`std::vector<kernelspec::ProgramApiMapping>& mappings` via `oneDnnApiMappings()` (line 2379), fed to
`oneDnnKernelLane()` (line 2400) and registered once (`kOneDnnGraphLaneTablesRegistered`, line 2428).
`oneDnnGraphPartitionRowDivergenceIssues()` (line 2646) walks that exact registered list and reports
any row that neither resolves from the eager table nor carries the bit; it is wired into
`KernelSpecConsistency.cpp::crossCheckKernelSpecCatalog()` (line 773), which the KernelSpec
registration gate (`tools/agent-workflow/kernelspec_gate.sh`) runs. This was already complete and
correct when this round started; no change was needed.

**Staging-merge decision (final, not deferred).** Audited each of the three "not yet migrated"
mechanisms against `NativeRegionStaging.h`'s actual contract (one NDArray, one dense-C-or-copy
decision, one `NativeSlotRegionOperand`/writeback record) and against each other:

- **Folded (real, verified-by-inspection, zero behavior change):** `NnapiGraphBackend.cpp`'s
  `isDenseCOrder` (was `arr != nullptr && kernelspec::VendorTensorLayout::of(*arr).isDenseC()`,
  byte-identical to `graph::isDenseCOrderOperand`'s own body in `NativeRegionStaging.cpp`) and
  `MlxIRBuilder.cpp`'s two inline `kernelspec::VendorTensorLayout::of(*arr).isDenseC()` call sites
  (`ndArrayToMlxArray`'s copy decision, `mlxArrayToNDArray`'s memcpy-vs-scatter decision) now call
  `isDenseCOrderOperand` (both files are inside `namespace sd { namespace graph {`, so the call is
  unqualified; `NativeRegionStaging.h` added to both files' includes). This removes the last two
  private re-implementations of the predicate `NativeRegionStaging.h`'s doc comment already claimed
  to centralize; the decision each makes (copy or not) is identical before and after since the called
  function's body is textually the same expression.
- **Not folded, by design, not by time pressure** -- each mechanism solves a problem
  `NativeRegionStaging`'s `makeDenseNativeRegionInput`/`Output` does not:
  - **NNAPI's driver padding** (`NnapiGraphBackend.cpp` lines ~2011-2070, 2225-2401): applies AFTER
    getting a dense buffer (via the now-shared predicate), rounding the byte length up to
    `ANeuralNetworksCompilation_getPreferredMemoryPadding{For,}Input/Output`'s driver-reported
    alignment/padding and writing prefix/suffix guard bytes (`kNnapiOutputGuardBytes`/`Value`).
    `NativeSlotRegionOperand` carries only `(buffer, dtype, shape)` -- it has no alignment/padding
    field, and no other lane needs one (oneDNN Graph, MLX and ACL all bind a buffer whose size is
    exactly the tensor's byte length). Adding one would be a `NativeSlotRegion.h`/`NativeRegionStaging.h`
    contract change serving exactly one caller.
  - **OpenVINO's permuted zero-copy** (`OpenVinoGraphBackend.cpp`'s `ovPhysicalOrder`/`ovCopyPhysical`/
    `ovStageInput`/`ovUnstageOutput`, lines 154-290): binds a non-dense-C array zero-copy whenever ITS
    OWN strides pack it in ANY descending-stride order (`ovPhysicalOrder`'s stable-sort over strides),
    not only plain C order -- a strictly more general, more copy-avoiding staging decision than
    `isDenseCOrderOperand`'s binary "is it C, or copy". Downgrading OpenVINO to the shared dense-C-only
    primitive would not be a refactor, it would delete a real zero-copy path (every array OpenVINO
    currently binds zero-copy in F order or a transposed view would start copying), and there's no
    safe way to generalize `NativeRegionStaging`'s contract to carry an arbitrary physical order without
    a build to confirm no OpenVINO regression -- disallowed by this round's no-build constraint. Left
    as its own mechanism, by design, not as a gap.
  - **ACL's overlap-safe byte copy** (`graph/cpu/AclGraphBackend.cpp`'s `copyAclTensorBytes`, lines
    46-101): the dense-fast-path branch (lines 63-67) already reads `VendorTensorLayout::of(array).isDenseC()`
    directly (3q already noted ACL "already used `VendorTensorLayout`; unchanged"); the part
    `NativeRegionStaging` has no equivalent for is the non-dense SLOW path's alias handling (lines
    68-100): when the destination NDArray's own backing allocation overlaps the ACL tensor's buffer
    (a forwarded input bound in-place as an output), it snapshots every source byte before scattering
    any destination byte so no view order can clobber a source element still to be read.
    `makeDenseNativeRegionOutput`'s writeback (`target->assign(*scratch)`) has no such guard: a fresh
    `scratch` buffer from `NDArrayFactory::create` never aliases `target`, so the two never needed the
    same guard for the same reason. `AclGraphBackend.cpp` is one of ACL's `graph/cpu/Acl*` files, not
    listed under either this round's `graph/cpu/{OneDnnGraph,OpenVino,Nnapi,Mlx}*` glob or `acl-slice`'s
    `platform/armcompute/*` one; flagged to `acl-slice` via `edit_coordinator`/`SendMessage` before
    touching it, who confirmed the file is outside their assigned scope (slice/strided_slice deletion)
    and cleared it to be edited directly. Line 63's dense fast-path check now reads
    `isDenseCOrderOperand(&array)` (same fold as NNAPI/MLX below); the overlap-snapshot logic (lines
    68-100) stays ACL-only for the structural reason above.

**Fusion-proof tests** (closing 3q's other deferred item) -- see the new `platform-tests` classes in
this round's report: `OneDnnGraphReluFusionNaNTest` (ReLU stays unfused when fusing would change NaN
semantics), `NativeRegionStagingByteExactTest` (the three staging copies -- NNAPI padded, OpenVINO
permuted, ACL overlap-safe -- are byte-exact against native, parameterized per mechanism) and
`OneDnnGraphMaxPoolRowEquivalenceTest` (the eager and graph-partition `MaxPool`/`MaxPoolBackward`
rows this section re-verified above produce identical output).

### 3p. LINALG/1 and CTC/1 contracts; Accelerate linalg and native CTC correctness (2026-10-30, linalg-ctc-worker)

Both regions follow the same pattern as `NormContract` and `DenseRecurrenceContract`. One header states the native
semantics, the native helpers use it, and every vendor is admitted against it.

- *Landed:* the contracts, plus the mapping builders and decoders:
  - `LinalgRegionMapping.h/.cpp`: `linalgRegionMapping`, `decodeLinalgRegion` → `LinalgContract`;
  - `CtcRegionMapping.h/.cpp`: `ctcRegionMapping`, `decodeCtcRegion` → `CtcContract`.
- *Attribute vocabulary:* each header fixes the exact names the `dispatchProgramMetadata` case must project. LINALG uses `linalg_op`, `linalg_extents`, `linalg_flags`, `linalg_pivot`, `linalg_layout`. CTC uses `ctc_op`, `ctc_extents`, `ctc_blank`, `ctc_index_types`, `ctc_normalization`, `ctc_results`.
- *Incomplete calls:* both decoders read through `callAttribute`, so an incomplete call becomes a decline reason, not a throw.
- *Waiting for the shared-header window:* the RowDispatch kind, the `dispatchProgramMetadata` case and the KernelSpec rows.

**LINALG/1 (`kernelspec/LinalgContract.h`, `impl/LinalgContract.cpp`).**

- *Op kinds:* LU, CHOLESKY, QR, SVD, SOLVE, INVERSE, DETERMINANT, LOG_ABS_DETERMINANT.
- *Facts carried:*
  - batch and the m/n/k/nrhs extents, the matrix stride, and a LOOP vs BATCHED policy;
  - storage and work dtype: HALF/BFLOAT16 compute in FLOAT32 and DOUBLE stays DOUBLE, because no LAPACK or cuSOLVER entry takes 16-bit floats;
  - flags: `fullMatrices` (qr B_ARG 0; svd INT_ARG 0, forced off without computeUV), `computeUV`, `adjoint` (solve B_ARG 0);
  - the pivot output type, `factorRawBuffer`, `vendorUplo`, `swapUV`, `normalizeRSigns`, `workspaceQuery`.
- *Row-major vs column-major rule.* A dense C-order matrix read by a column-major library is Aᵀ.
  - Cholesky factors the raw buffer as 'U'. For symmetric A this is the same matrix, and the result read back row-major is L.
  - SVD factors the raw buffer (Aᵀ = V S Uᵀ), so the library's VT is native U and the library's U is native V.
  - Solve with adjoint factors the raw buffer; otherwise it factors a transposed copy.
  - LU, QR, inverse and determinant factor a transposed copy.
- *Pivots.* Every vendor uses ONE conversion: `pivotSwapsToPermutation` (`SD_HOST_DEVICE`). It turns a 1-based or 0-based swap sequence into native's 0-based permutation, where row i of PA = row perm[i] of A. `pivotSwapsOddParity` gives the determinant sign.
- *Status (`classifyLinalgInfo` → `LinalgInfoOutcome`):*
  - info < 0 → BAD_ARGUMENT.
  - LU/SOLVE singular → SINGULAR_CONTINUES: LAPACK getrf's rule — a pivot column that is exactly zero gets no exchange and no scaling, U_kk = 0, and the factorization continues (see **Behaviour change** below).
  - INVERSE singular → SINGULAR_NAN_INVERSE: that matrix's inverse is all NaN and the status is OK. Singularity is judged by `linalgFactorsSingular` (`|U_kk| <= min_positive`), the one predicate in `LinalgContract.h` that CPU, CUDA and Accelerate all call.
  - DETERMINANT → zero.
  - CHOLESKY → NOT_POSITIVE_DEFINITE: the lower triangle is NaN-filled and the upper triangle zeroed (`linalgFillNotPositiveDefinite`).
  - SVD → NOT_CONVERGED.
- *Declined by the describer, with the native op still running:*
  - empty inputs;
  - outputs whose dtype differs from storage (except the lu permutation);
  - non-square inputs where the op requires square;
  - an lu pivot type other than INT32/INT64;
  - a solve rhs row-count mismatch;
  - QR reduced with m < n, and full with m > n. Native leaves elements of Q/R unwritten there, so no vendor can match it bit for bit.

**Native semantics unified while writing the contract.**

- *Cholesky.* CPU read the UPPER triangle and NaN-cascaded only the failing tail. CUDA read the lower triangle and ignored `potrfBatched`'s info.
  - Both now read the LOWER triangle and, when the matrix is not positive definite, NaN-fill the whole lower triangle.
  - CPU checks `!(radicand > 0)`, which also catches NaN. CUDA adds `choleskyNotPositiveDefiniteKernel`, which runs on-stream from the device info array with no host read.
  - CPU's `unique_ptr` temporary became a raw pointer.
- *`doolitleLU` (cpu and cuda lup):* the accumulator was `LongType`, which truncated every partial sum. It is now `simdOps::AggregateType<T>::type`.
- *CUDA lup:* the dead `fillUpPermutation`, the cuSOLVER `lup_` and its template list, and the uncalled `helpers::lup` (cpu and cuda) are removed. The `lup.h` declaration goes in the header window.
- *Dtype coverage.* lu, determinant, log determinant, inverse and logdet selectors on CUDA moved from `SD_FLOAT_NATIVE` to `SD_FLOAT_TYPES` (bf16 was rejected before). `processColumns<bfloat16>` was instantiated.

**Accelerate `linalg.cpp` (UNVERIFIED-ON-HOST).**

- *The bug:* it passed row-major buffers to column-major LAPACK.
  - lu factored Aᵀ and output LAPACK's swap sequence (ipiv-1), not native's permutation.
  - cholesky ran `potrf('L')`, which wrote the factor into the row-major upper triangle, then zeroed that triangle.
  - qr used lda = n, which is invalid for m > n, and ignored fullMatrices.
  - svd transposed or swapped U and V.
  - solve solved Aᵀx = b with an invalid ldb = nrhs, and ignored adjoint.
  - inverse and determinant were correct only by the identities (A⁻¹)ᵀ = (Aᵀ)⁻¹ and det Aᵀ = det A.
- *The rewrite applies the contract's transpose conventions:*
  - every lda/ldb is correct;
  - qr (geqrf + orgqr) and inverse (getri) use workspace queries;
  - pivots go through `pivotSwapsToPermutation`;
  - QR R-sign normalization (R_jj >= 0) matches native MGS;
  - the singular/info outcomes follow `classifyLinalgInfo`;
  - cholesky NaN-fills when not positive definite.
- *Declined in CHECK:* lu with a non-dense P or P of the wrong length; determinant output length != batch; extents beyond `lapack_int`; and the QR full/reduced shapes declined above.
- *Not verified:* Accelerate cannot compile on a Linux host, so check_syntax reports zero translation units. That is recorded as NOT verified, not as a pass. The file is pattern-identical to the verified `cpu/lup.cpp` conventions.

**CTC/1 (`kernelspec/CtcContract.h`, `impl/CtcContract.cpp`).**

- *Op kinds:* LOSS, LOSS_GRAD, BEAM_SEARCH, GREEDY_DECODE.
- *One blank rule (`normalizeCtcBlankIndex`):* an index in [0, K) is used as given; anything else, -1 included, means K-1.
  - The CPU/CUDA loss, beam and greedy decoders each had their own rule.
  - The maxLenS bug: CPU `ctcLoss.cpp` compared the blank against `maxLenS`, the label width, instead of the class count. CPU and CUDA therefore disagreed for blank = -1 and for any blank between S and K.
  - The off-by-one OOB: CUDA `ctcLoss.cu` and `ctcBeam.cpp` remapped only `blank > K`, so blank == K read one past the class axis.
  - The greedy decoders remapped only negative values.
- *Effective lengths (`ctcEffectiveLengths`):*
  - frames = min(inputLength, T) and labels = min(labelLength, S).
  - A sample with frames <= 0 or labels <= 0 is empty.
  - Otherwise labels = min(labels, frames).
- *Empty sample:* loss = -inf (native's value) and an all-zero gradient.
- *Gradient frames t >= frames are written as zero.* Before, the CPU and CUDA helpers never wrote those rows or skipped samples' rows, so an `ctc_loss_grad` output buffer kept stale memory there. Fixed in `cpu/ctcLoss.cpp` (`zeroGradientFrames`) and `cuda/ctcLoss.cu` (zeroed before the early return).
- *Index dtype:* the label and length arrays are each read at their own index type. `ctcLoss()` casts the lengths to the labels' type rather than reinterpreting the buffer.
- *One log-sum-exp:* `ctcLogSumExp`/`ctcLogSumExp3`, `SD_HOST_DEVICE`. `ctc.h` and the CUDA `d_log_sum_exp*` wrappers delegate to them, and the unused `local_log*` helpers are gone.
- *Other fixes:*
  - `softmax_normalization_term` starts its max at -inf, not 0.
  - The strided branch of `ctcBeam.cpp` now instantiates `inner_beam_search<true, ...>`. It called `<false>`, which ignores the class stride.
  - `cpu/ctc_decode.cpp` honors the sequence-length and log-prob strides.

**Vendor admission.**

- *cuDNN (`cudnn/ctcloss.cu`): RETIRED 2026-11-19 by ADR-0184; cuDNN lists no CTC op.*
  - cuDNN applies its own softmax (`CUDNN_LOSS_NORMALIZATION_SOFTMAX`) and fixes blank = 0, where native's `ctc_loss` uses the logits as log-probabilities. The first cut of this section admitted it only for logits PROVEN log-softmax and samples PROVEN non-empty. Nothing could ever set those proofs, so every call declined. The second cut closed that with a SOFTMAX COMPLETION (`helpers::ctcSoftmaxCompletion`), run on `vendorOpStream` right after `cudnnCTCLoss_v8`: over a sample's frames `loss -= sum_t lse_t(x)` and `grad += exp(x) - exp(x - lse_t(x))`, plus native's own values for an empty sample (-inf loss, zero gradient), frames past a sample's length (zero gradient) and an infeasible sample (+inf loss, NaN gradient rows).
  - ADR-0184 rules the second cut out: no vendor result is edited afterwards by native code, and the completion is exactly that. The completion and its `ctc_softmax_completion` launch dims, the label-packing kernel and its `cudnn_ctc_pack` dims, `CudnnCtcLossPrimitive`, `cudnnCtcRows()`, `cudnnCtcPrimitives.h`, `ctcloss.cu`, `CTCLossDesc`, `CudnnFamily::CTC_LOSS`, `CUDNN_CTC_DEVICE_API_VERSION` and `ctcSoftmaxVendorRejection` are deleted. `ctc_loss` and `ctc_loss_grad` run natively, and the carried-region lattice serves them on the lanes that carry a region.
  - `CtcContract.h` keeps the statement of how native and a softmax-applying vendor differ. The CTC/1 mapping builder (`ctcRegionMapping`, `decodeCtcRegion`) and the central projection stay for a vendor whose CTC loss takes the logits as log-probabilities, as the op does. None registers one.
  - No translation closes the gap, so the row cannot come back without the edit; ADR-0184 (CTC section) states the evidence. `CUDNN_LOSS_NORMALIZATION_SOFTMAX` computes on `x - lse_t(x)` and agrees with native only where every frame's `lse_t(x)` is 0, which admission cannot read from device logits. `CUDNN_LOSS_NORMALIZATION_NONE` takes normalized probabilities, so the operand would have to be replaced by `exp(x)`: a value-changing operand, not a layout or dtype adapter. Neither mode writes native's values for an empty sample, for frames past the input length or for an infeasible sample (cuDNN's out-of-bound samples keep the gradient buffer's earlier contents or get zeros, per `ctcGradMode`), and the lengths are device operands. FLOAT only, blank 0 and a label width below 256 are admission narrowing and do not change that.
- *MIOpen CTC: gap, no row (re-examined 2026-10-30 against MIOpen `src/ctc.cpp`).*
  - `miopenCTCLoss` and `miopenGetCTCLossWorkspaceSize` take HOST `int*` labels, labelLengths and inputLengths, and read them on the host. They validate each sample there and throw `miopenStatusBadParm` for: inputLengths > T, a label id >= classes, and labelLength + repeats > inputLength (an infeasible sample).
  - It then copies the five derived int lists (input lengths, label lengths, label offsets, repeats, flattened labels) to the workspace with `hipMemcpyWithStream`. That call is host-blocking: every call stalls the host until the stream drains, and it cannot be captured into a graph.
  - probs/gradients are packed `[T, N, C]`.
  - `apply_softmax_layer = true` computes on log_softmax(x) with the gradient taken w.r.t. the pre-softmax activations, the same contract as cuDNN SOFTMAX mode. A MIOpen row would therefore need the native correction the retired cuDNN row used, which ADR-0184 does not allow, so the softmax rules MIOpen out as well.
  - A row is still not admissible. CTC/1 states device-resident, capture-safe length operands, and its central projection deliberately emits no `value_baked_inputs`. Adding them centrally would also put cuDNN's device-only rows under `valueBakedReplayRejection`.
  - The vendor's own blocking copy breaks the no-host-synchronization rule even outside capture.
  - The bridge gap, exactly: `miopenBridge.h` has no CTC entry, and MIOpen offers no device-pointer CTC API to wrap.
  - A row becomes possible only if MIOpen ships a device-memory CTC entry (cuDNN's `_v8` equivalent), or if the project explicitly accepts a host-blocking, never-captured MIOpen path for host-current label arrays. That path would need a per-vendor value-baked fact for CTC/1's inputs 0/2/3.
- *rocSOLVER/hipSOLVER.* The headers exist in the ROCm 10.1 dep-cache tree (`rocsolver/rocsolver.h`, `rocsolver-functions.h`, `hipsolver/hipsolver.h`), so LINALG/1 rows for getrf/getrs/potrf/gesvd are feasible under the same contract. They come with the mapping builder.

**Behaviour change: singular results are encoded in the data, never in a host status (2026-10-30).**

| Op | Old behaviour | New behaviour (CPU, CUDA, Accelerate identical) |
|---|---|---|
| `lu` (and `solve`'s factorization), a pivot column exactly zero at and below the diagonal before the last row | threw `helpers::luNN_: input matrix is singular.` | continues like LAPACK getrf: no row exchange and no scaling for that column, so U_kk = 0 and the L column stays exactly 0. `solve` then divides by U_kk (inf/NaN), as `getrs` does |
| `matrix_inverse`, a matrix singular under `linalgFactorsSingular` | returned `Status::VALIDATION` for the whole batch (and printed a message) | that matrix's inverse is all NaN; every other matrix of the batch is inverted; `Status::OK` |
| `matrix_determinant` / `log_matrix_determinant`, `cholesky` | unchanged: 0 / -inf, and a NaN lower triangle with zero upper triangle | unchanged |

- *Why.* A host-visible status that depends on a factorization needs the device info word on the host, which means a D2H copy and a stream synchronization. CUDA graph capture/replay forbids that, and so does the project's no-sync rule. The cholesky NOT_POSITIVE_DEFINITE result already followed this precedent.
- *Shared rules.* `classifyLinalgInfo` no longer has a throwing outcome (`SINGULAR_THROW` and `linalgOutcomeThrows` are removed). `linalgPivotSingular` / `linalgFactorsSingular` / `linalgSingularInverseValue` are `SD_HOST_DEVICE` and are the only statement of the rule.
- *Tests.* They assert the new contract positively:
  - `LinalgRegionParityTest.luZeroPivotColumnContinuesLapackStyle`: exact zero U_00 and L column, exact copied rows, the remaining entries within γ_k.
  - `inverseOfSingularIsNaN`.
  - `singularMatrixInABatchLeavesItsNeighboursBitExact`: the singular member follows the contract; its neighbours are bit-identical to running them alone.

**Synchronization removed from the CUDA LINALG helpers (2026-10-30).** Everything below is in `helpers/cuda/lup.cu`.

- *`lu`.* It no longer runs host `luNN_`, which needed a D2H/H2D round trip and ran serially over the batch. The new path is:
  - `linalgColumnMajorGatherKernel`: a view-safe, column-major copy of A in the LINALG work type;
  - `luBatch_`: cuSOLVER `getrf` on the context stream, with the info words left on the device;
  - `linalgColumnMajorScatterKernel` back through the output's strides;
  - `luPermutationKernel`, which applies the shared `pivotSwapsToPermutation` on the device.
  - A null permutation output uses getrf's no-pivot mode. HALF/BFLOAT16 factor in FLOAT32 (`linalgWorkType`).
- *`matrix_inverse`.* The `cudaMemcpyAsync` of the info words plus `cudaStreamSynchronize` in `invertBatch_` are gone, and so is `inverse_`'s `PointersManager::synchronize`. The new path:
  - factor a column-major copy of A, so the pivots match the native helpers and the singularity rule judges the same factorization;
  - `identityBatchKernel`, so no host-staged identity matrix;
  - `getrs` with `CUBLAS_OP_T`;
  - `singularInverseKernel`, which NaN-fills on the device;
  - a strided scatter into the output.
  - Temporaries are pool allocations freed stream-ordered.
- *`cholesky`.* It now uses the launch context's cuSOLVER handle, bound to the context stream under the device mutex (`contextPotrfBatched`), instead of a per-call `cusolverDnCreate`/`cusolverDnDestroy` (a device-wide implicit synchronization). Its padded-copy launches use `getLaunchDims("lup")` instead of a hard-coded size.
- *Capture proof.* `platform-tests/.../samediff/dsp/DspLinalgCaptureReplayTest` runs lu, matrix_inverse and cholesky in a compiled DSP plan; on CUDA that is CUDA_GRAPHS. It requires:
  - every linalg segment is captured;
  - the measured steps replay;
  - every replay equals eager execution bit for bit, with fresh placeholder values each step and batches containing a singular / not-positive-definite member.
- *ZLUDA (gap).* ZLUDA has no cuSOLVER. Its build keeps the host `luNN_` lu (now LAPACK-continuing) as its only lu implementation. matrix_inverse and cholesky still throw "requires cuSolver" there. A rocSOLVER/hipSOLVER LINALG/1 row closes this.

**Header window (landed 2026-10-30).**

- *RowDispatch kinds.* `RowProgramKind::LINALG` and `CTC` (with `LinalgContract linalg` / `CtcContract ctc` members), `KernelSpec::linalgOp` / `ctcOp` with the `linalgProgram()` / `ctcProgram()` builders (the enums live in `LinalgOpKind.h` / `CtcOpKind.h`), the `RowDispatchSelect.cpp` arms, and the `LINALG/1` / `CTC/1` metadata in `RowDispatch.cpp`. Both kinds take the default family hooks (`missingCentralProgramReason`): there is no central program, only delegation.
- *Catalog rows.* `KernelSpecOpTable.cpp` gains ten LINEAR_SOLVE / REDUCTION rows: lu, matrix_inverse, cholesky, qr, svd, solve, matrix_determinant, log_matrix_determinant, ctc_loss, ctc_loss_grad. The ctc rows carry literal label / length samples so their registrations run end to end.
- *VendorPrimitives.* `platform/cusolver/cusolverOps.cu` (new; not built under ZLUDA) registers cuSOLVER as a LINALG/1 delegation backend on ENGINE_CUDA. This pass registered rows for lu, matrix_inverse, cholesky, matrix_determinant, log_matrix_determinant, qr and solve (HALF/BFLOAT16/FLOAT32/DOUBLE) plus svd (FLOAT32/DOUBLE). ADR-0184 gives a row one cuSOLVER routine, so the rows today are lu and cholesky (HALF/BFLOAT16/FLOAT32/DOUBLE) and svd (FLOAT32/DOUBLE).
  - lu, cholesky and svd run the stream-ordered `helpers/cuda/lup.cu` / `svd.cu` bodies (getrf per matrix on a column-major gather of A, potrfBatched per batch, gesvdj per matrix).
  - qr (geqrf + orgqr, then a native R-sign normalization), solve (getrf + getrs), matrix_inverse (getrf + getrs, then a native singular fill), matrix_determinant and log_matrix_determinant (getrf, then a native reduction of the factors) have no row: each is several cuSOLVER calls or completes the vendor result with native code, so those ops run their native CUDA helpers (`cusolverOps.cu`). The qr and solve bodies this pass wrote in that file (device gather/scatter around geqrf + orgqr and getrf + getrs) are removed.
  - No body reads an info word on the host. Accelerate's `linalg.cpp` hand `PLATFORM_IMPL`/`PLATFORM_CHECK` pairs are replaced by `AccelerateLinalgPrimitive` rows on `accelerate.linalg` (lu, cholesky and svd for FLOAT32/DOUBLE; UNVERIFIED-ON-HOST; qr, solve, matrix_inverse and matrix_determinant have no Accelerate row, `accelerateOps.cpp`), and the stale `DECLARE_PLATFORM` lines are removed.
- *Dead code removed.* The LAPACKE/cuSOLVER `gesvd`/`gesdd` pointers are gone from `BlasHelper`, and the Java factories now pass 6 (CPU) / 9 (CUDA) slots. The uncalled `helpers::lup` declaration is gone too.
- *CUDA CTC launch configuration.* `ctc_loss` and `ctc_greedy_decode` are registered in `LaunchDims.h` / `LaunchDims.cu`:
  - `ctcLossKernel` is grid-stride over the batch;
  - the greedy decoder grid-strides over the batch, sizes its block as a power of two over the class count, and caps shared memory;
  - environment-overridden dimensions are validated;
  - zero batches are rejected before launch;
  - the greedy decoder now reads `sequenceLength` and the log-probability output through their own strides.

**Still open.**

- *MIOpen CTC (gap).* No admissible row: `miopenCTCLoss` reads the label arrays on the host and copies them with a host-blocking `hipMemcpyWithStream` (see the MIOpen CTC entry above).
- *cuDNN hand helpers (closed 2026-10-30, §3u).* `lrn_bp` is now NORM/1 LOCAL_RESPONSE_BP, and `affine_grid`/`grid_sample` are SPATIAL_TRANSFORM/1. No `PLATFORM_IMPL`/`PLATFORM_CHECK` is left under `platform/cudnn/`, and `cudnnUtils.h` no longer declares any orphan `DECLARE_PLATFORM`.
- *rocSOLVER (gap).* `librocsolver` and its headers are in the ROCm dep-cache, but nothing links rocsolver/rocblas in CMake, and a HIP bridge like `miopenBridge` is needed. ZLUDA's matrix_inverse/cholesky gap stays open until then.
- *Parity tolerances (closed for QR/SVD):* `LinalgRegionParityTest` derives every QR/SVD bound from the type's unit roundoff u and γ_k = ku/(1−ku). The test matrices are built as U·diag(σ)·Vᵀ with known σ, so κ₂ = 100 and the gaps are exact. The bounds:
  - QR backward error γ_{mn} (Higham Thm 19.4/19.13);
  - MGS orthogonality √k·γ_{mn}·κ;
  - first-order QR perturbation for vendor-vs-native (Sun 1991);
  - SVD backward error γ_{mn} plus max(m,n)·τ, where τ is each solver's stopping threshold (2·eps for `jacobiSVD.cpp`, `solverTolerance` for gesvdj);
  - Weyl for singular values;
  - Wedin (2√2·‖E‖/gap) for sign-aligned singular vectors.
  - LU/solve/inverse/determinant parity still use the per-type tolerance table.

**Tests (`platform-tests/.../linalg/mixed/`).**

- `LinalgRegionParityTest`: for each op and storage dtype (D/F/HALF/BF16), square and non-square, batched, the device-encoded singular results, fullMatrices/adjoint. It asserts the delegated primitive ran (`DelegationHelperProbe.helperRan`) wherever a vendor is compiled in, and native-only otherwise.
- `CtcRegionParityTest`: blank in {0, K-1, -1, K, K+7}; empty label and empty frame samples; gradients outside frames are zero (output pre-filled with NaN); mixed length index types; no vendor serves ctc_loss / ctc_loss_grad, normalized or raw logits, and the result is native's bits (`noVendorServesCtcAndNativeComputesTheCall`); decoders follow the blank rule; F-order class stride in the beam search.
- Results are recorded from the lead's tee logs once the cpu/cuda/cuda-cudnn batches land.

### 3u. lrn_bp as NORM/1 LOCAL_RESPONSE_BP; affine_grid/grid_sample as SPATIAL_TRANSFORM/1 (2026-10-30, linalg-ctc-worker)

This closes the last two cuDNN hand helpers. No vendor gets a one-off: every vendor whose bridge exposes the primitive registers the same central mapping.

**lrn_bp: NORM/1 LOCAL_RESPONSE_BP.**
- *Row.* `NormExpansion::LRN_BP` (KernelSpec.h), with one param, gradO. The `lrn_bp` row lives in KernelSpecPilots.cpp: NORMALIZATION, 2 inputs, BACKWARD trait.
  - The catalog test expects `norm("LRN_BP", 1, "", "<empty>")`, and `normalizations` is now 16.
- *Contract.* NormContract reads lrn_bp through the forward's LRN_WINDOW convention. It requires exactly the input and the gradient, and puts the axis on the last dimension. The program is empty: there is no central body.
- *Region.* `NormRegionKind::LOCAL_RESPONSE_BP` (NormRegion.h). `projectLocalResponseRegion` binds x and gradO as operands 0/1 with per-input storage, and `decodeNormRegion` decodes both LRN kinds.
- *Mapping.* `lrnBackwardRegionMapping(api, entry, revision, storage, accumulator)` is a wrapper around the same builder as `lrnRegionMapping`, and declares `approximateTranscendental` like it. Every row therefore declines without the central permission.
- *Compute type.* NORM projects `compute_type` = the contract accumulator (FLOAT32 for HALF/BFLOAT16 storage). A row has to register that accumulator type, not the storage type.
  - The MIOpen LRN forward rows had been registered as (storage, storage) for HALF/BFLOAT16, so they could never resolve. They now register FLOAT32 compute.
  - The other MIOpen NORM rows (batchnorm, softmax_bp) have not been re-audited for the same mismatch.
- *Vendors.*
  - cuDNN: `CudnnLrnBackwardPrimitive` runs cudnnLRNCrossChannelBackward on `cudnn.lrn` "cudnn_lrn_bp" rows: HALF→FLOAT32, FLOAT32 and DOUBLE.
  - oneDNN: `OneDnnLrnBackwardPrimitive` on `onednn.norm` "LrnBackward", FLOAT32. It runs a forward_training lrn_forward hint, then lrn_backward with a WORKSPACE scratch, the same pattern as the max-pool backward.
  - MIOpen: a new bridge entry `miopen_bridge::lrnBackward` runs miopenLRNForward(do_backward=true) into a scratch output and workspace, then miopenLRNBackward. `MiopenLrnBackwardPrimitive` uses it on `miopen.norm` "miopen_lrn_bp" rows: FLOAT32, HALF and BFLOAT16, all with FLOAT32 compute.
  - Every vendor declines:
    - an asymmetric window (depthBefore != depthAfter);
    - a gradI that shares storage with an input;
    - anything but rank 4 with equal shapes.
  - ACL and Accelerate expose no LRN backward primitive, so they have no row.
- *Deleted.* The hand `PLATFORM_IMPL`/`PLATFORM_CHECK(lrn_bp, ENGINE_CUDA)` and its DECLARE.

**affine_grid / grid_sample: SPATIAL_TRANSFORM/1.**
- *Kind.* `SpatialTransformerKind` {NONE, AFFINE_GRID, GRID_SAMPLE} lives in its own lean header, `SpatialTransformerKind.h`, which KernelSpec.h and RecurrentLayerContract.h both include.
  - `KernelSpec::spatialTransformOp` and the `spatialTransformProgram()` builder use it.
  - Validation: only a DATA_MOVEMENT row may state one. It must be body-less with no resize window. A row states at most one of LINALG, CTC and spatial-transform.
- *Contract.* `describeSpatialTransformerContract` (RecurrentLayerContract.cpp) checks:
  - affine_grid: theta is [N,2,3] or [N,3,4]; the grid is [N, spatial..., rank] in theta's type.
  - grid_sample: input and grid are rank 4 or 5; the grid is [N, spatial..., rank]; the output is [N, C, gridSpatial...]; there is one floating type.
- *RowDispatch.*
  - `RowProgramKind::SPATIAL_TRANSFORM`, with the `spatialTransformer` member, the RowDispatchSelect arm and `bindTypes(storage, storage)`.
  - The projection (RowDispatch.cpp) emits `spatial_transform_op`, `spatial_transform_extents`, `spatial_transform_input`, `spatial_transform_output` and `spatial_transform_sampling` {mode, paddingMode, alignCorners}.
  - It also adds the `missingCentralProgramReason` and FamilyStageDispatch cases. No lane emits the data-dependent sampling gather.
- *Mapping.* `SpatialTransformRegionMapping.h/.cpp`: `spatialTransformRegionMapping(api, entry, revision, storage, op)` and `decodeSpatialTransformRegion(call)`. The decode returns region-local roles: theta = 0, or data = 0 and grid = 1.
- *Rows.* affine_grid and grid_sample in KernelSpecOpTable.cpp. They are DATA_MOVEMENT and body-less, and their samples state alignCorners = 1. `grid_sample`'s traits are now DATA_MOVEMENT | FULLY_WRITING (addTraits; the OpTraitTable entry agrees).
- *cuDNN.* `CudnnSpatialTransformPrimitive` (spatial_transformer.cu) runs on `cudnn.spatial_transform`: affine_grid FLOAT32, and grid_sample HALF/FLOAT32/DOUBLE.
  - cuDNN's generator and sampler compute exactly align_corners = 1, with bilinear sampling and zero padding.
  - The primitive declines alignCorners = 0, mode != 0, paddingMode != 0, the 3-D forms, grid extents of 1 (native writes 0; cuDNN divides by W - 1), non-dense operands and int overflow.
  - The hand pair and the unused backward helpers are deleted.
- *Other vendors.* MIOpen, oneDNN, ACL and Accelerate expose no spatial-transformer primitive, so they have no row.

**cudnnUtils.h.** Every orphan `DECLARE_PLATFORM` is removed: conv, pooling, softmax, lrn_bp, deconv, activation bp, reduce, biasadd, binary, silu, affine_grid and grid_sample. None had a `PLATFORM_IMPL`. A comment block keeps the "why no row" notes.

**MIOpen CTC** stays the documented gap above. CTC/1 gains no `value_baked_inputs`.

**Verification (check_syntax; runtime pending on the lead's lanes).**
- PASS on cpu/cuda/cuda-cudnn/tpu/vulkan/zluda-miopen: KernelSpec.cpp, NormContract.cpp, NormRegion.cpp, KernelSpecPilots.cpp, KernelSpecOpTable.cpp, grid_sample.cpp, OpTraitTable.cpp and SpatialTransformRegionMapping.cpp.
- PASS on cpu/cuda/vulkan: RecurrentLayerContract.cpp, RowDispatch.cpp, RowDispatchSelect.cpp and KernelSpecConsistency.cpp.
- PASS on cuda-cudnn: lrn.cu, cudnnOps.cu and spatial_transformer.cu.
- PASS on zluda-miopen: miopenBridge.cpp, miopenPrimitives.cpp and miopenOps.cpp.
- PASS on cpu: onednnPrimitives.cpp and onednnOps.cpp.
- Tests:
  - `CudnnDerivedDelegationParityTest`: the lrn_bp cases (now including HALF) and the asymmetric-window decline.
  - affine_grid: admit and agree for 3 sizes, and 3 declines.
  - grid_sample: admit and agree for HALF/FLOAT/DOUBLE × 2 shapes, and 4 declines.
  - Each admit case asserts the census reports DERIVED; each decline case asserts a bit-exact native result.

### 3o. TERNARY_SELECT/1 (G18 part 1) and the native-contraction open item

**The region.**
- `TernarySelectRegion.h` declares the region. It is implemented in `ElementwiseBinaryRegion.cpp` so it shares that file's leaf recognizers and `classifyElementwisePlacement`.
- It is z = truth(c) ? x : y over three tensor streams. The body must be `SELECT(TRUTH(INPUT c) | INPUT c, INPUT x, INPUT y)` with three distinct operands. Only the condition is read by raw truthiness.
- Attributes:
  - `select_policy` = `truth_nonzero_nan_true_subnormal_true_then_exact_copy/1`
  - `condition_storage`
  - `broadcast` {c, x, y}
  - `operand_reading`
  - `input_aligned_shape/strides_0..2`
- It is reached from two places in `dispatchProgramMetadata`:
  - The MAP case when there are exactly three streams (`select`). Before this, every 3-stream MAP declined.
  - A new COMPACTION case (`projectCompactionSelectRegion`). `Where` carries a coordinate-compaction program for its one-input form, so `selectProgram` dispatches every arity of `Where` as COMPACTION, and the 3-input form never built a MAP plan. Only the same-shape element selection projects; the coordinate, count and where_np replacement/row-selection forms, and a broadcast selection, decline.
- Both projections publish the same attribute set (`ternarySelectAttributes`).

**Vendors.**
- oneDNN `binary_select` (oneDNN 3.8.1, `OneDnnSelectPrimitive`): dst = src2 ? src0 : src1.
  - The BOOL condition is bound as s8.
  - FULL placements only, in FLOAT32, BFLOAT16 and HALF. capability() also builds the descriptor with `allow_empty`, so an unsupported (dtype, ISA) pair declines.
- The Accelerate `PLATFORM_IMPL(Where)` (`select.cpp`) is deleted. It was a plain C loop with no vDSP call, so there was nothing to delegate.
- Tests: `DerivedDelegationHelperParityTest.oneDnnSelectIsDerivedAndBitExact` (select and Where × FLOAT/HALF/BF16, bit-exact, census) and `oneDnnSelectDeclinesPerRowCondition`.

**G18 part 2 (idioms).** prelu, squaredsubtract and axpy are planned for the shared header window:
- `ElementwiseBody::IDIOM`, a `BinaryIdiom` field, and the classifier in the .cpp.
- An axpy KernelSpec row: `.inputs(3).scalarBoundInput(2)` with a default of 1.0.
- oneDNN squared difference as `binary_sub` + `eltwise_square`, FLOAT32 only, was part of that plan. It is two vendor calls for one op, so oneDNN has no squaredsubtract row (`mkldnnUtils.h`, ADR-0184) and the op runs natively. For HALF/BF16, native storage-rounds a−b before the multiply, which an f32 post-op chain does not.

**Open item: native floating-point contraction is build-dependent.**
- CPU: libnd4j's C++ is compiled by GCC with `-std=c++17`. GCC sets `-ffp-contract=off` only for ISO **C** (`flag_iso && !c_dialect_cxx()`), so C++ keeps the default `-ffp-contract=fast`. The avx2 and avx512 extension builds add `-mfma` (PlatformOptimizations.cmake, CompilerOptimizations.cmake). Any `a*b + c` in ops.h, such as `Axpy`'s `params[0] * d1 + d2`, can therefore be one FMA rounding there and two roundings in the generic x86-64 build.
- CUDA: nvcc defaults to `--fmad=true`, so it contracts.
- The reference lane pins `-ffp-contract=off` for itself (MainBuildFlow.cmake).
- The shared ExprOp layer models native per backend through `NativeFmaPolicy` (FmaSumContraction.h):
  - CONTRACT_ONE_PRODUCT on NVRTC, PTX, Triton and Vulkan.
  - SEPARATE on CPU-MLIR.
  - `noContraction` forces separate rounding.
- No lane contracts implicitly; each one emits explicitly rounded instructions. The CPU -mfma GCC build is the one place where native may differ from its lane's declared policy, and that applies to every `a*b + c`, not just axpy.
- This is a project-wide numerics decision, raised with the user. It is recorded here, not fixed per op.
- KernelSpec.h:1421 already uses exactly this case as the example cause for `nativeDivergence`.
- axpy therefore gets a plain MUL+ADD body under each lane's `NativeFmaPolicy`. It does not get a new ExprOp FMA or an ops.h edit.

### 3q. One attribute mechanism for constraints; two registration ISSUEs; the axpy row (2026-10-30, centralRegions1 header window)

**Constraints reach the call; projections stay the lane ABI.** cpuB2 found primitives reading names that only a mapping *constraint* named (`elementwise_body`, `expansion`; also `monoid`, `reduce_finalize`, `accumulator`, `dense_recurrence_op`, `epilogue_family`). Before this, the resolver consumed a matched constraint without carrying it, so those reads threw at run time (or a decoder silently declined).
- `ResolvedProgramCall::constraints` (KernelTemplates.h) carries every matched constraint, renamed to the constraint's own name.
- `ResolvedProgramCall::attributes` stays exactly the projected list. Mapped-translate lanes treat it as the vendor ABI: NNAPI counts it, oneDNN Graph maps every name to an enum, and the static-view lanes need exactly 7. So constraints never enter it.
- Every accessor reads attributes first, then constraints: `callAttribute` / `callInts` / `callReals` / `callText` (DelegationBackend.cpp), and `findAttribute` (DelegationCompletion.cpp). Every decoder that builds a name map adds the constraints: window, elementwise-binary, activation-gradient, ternary-select, norm, and contract-epilogue (`decodeContractEpilogue`).
- The interim dual-role pass-throughs were removed, so a constraint name is never also projected: reduce `monoid` / `reduce_finalize` / `accumulator`, scan `monoid`, `dense_recurrence_op`, `epilogue_family` / `epilogue_bias`, `elementwise_body`, and LAYOUT `expansion`. Two dual roles predate this pass and remain: `reduce_premap`, and the window mappings' `expansion` / `unit_dilation`.
- `regionEpilogueRejection` fails closed. A `CONTRACT_EPILOGUE/1` call with no decodable `epilogue_family` is rejected; it is no longer run as a bare contraction that silently drops the bias. Test: `DerivedDelegationHelperParityTest.oneDnnXwPlusBAppliesItsOwnBias`, with a negative control against the bare matmul.

**`DELEGATION_CALL_ATTRIBUTE_UNPROVIDED`** (static half of the contract).
- `VendorPrimitive::attributeReads(mapping)` lists the names a primitive (and the shared decoders it calls) reads through the throwing accessors when serving that mapping.
- `registerDelegationBackend` calls `auditDelegatedAttributeReads`. For each op, it records a defect for every declared read that the mapping neither projects (target name, literals included) nor constrains.
- Declared so far:
  - oneDNN eltwise: `elementwise_body` on `ELEMENTWISE_BINARY/1`, otherwise `onednn_shape` plus the per-shape literals.
  - oneDNN layout: `expansion`, plus `axis` or `permutation` by the row's expansion.
  - oneDNN resample: `coordinate_transform`.
  - oneDNN VML erf: `unary_op`.
  - ACL layout: `expansion`, `axis`. UNVERIFIED-ON-HOST.
- Not yet declared:
  - Accelerate and ACL primitives declared in headers.
  - MPS matmul.
  - The DENSE_RECURRENCE decoder's seven reads.
  - Operand adapters. `TransposedLastTwo` reads `transpose` and `ContractPresentation` reads `contract_presentation` / `extent`, and `OperandAdapter` has no `attributeReads` yet.

**`DELEGATION_ROW_SAMPLE_UNRESOLVED`.**
- A row's own registration sample may never reach a program because its family's describer declines it. lrn was the example: it had no window / bias / alpha / beta arguments.
- `registerDerivedDelegationHelpers` records such a row when the vendor demonstrably serves that program family, i.e. some other row's sample resolved there. This is distinct from `DELEGATION_ROW_SAMPLE_DECLINED`, where the sample resolves but capability declines.
- Rows fixed so far: lrn, batchnorm, batchnorm_bp, layer_norm, layer_norm_bp.
- Limitation: a family in which every row is unresolved shows no served evidence and is not flagged.
- The KernelLaneCoverage TArg shortfall line now counts the TArgs the sample actually supplies: max tArgIndex + 1, else `sampleTArgs`. It no longer uses the row's scalar count.

**Scalar-bound defaults and the axpy row (G18 part 2, central half).**
- `KernelSpec::scalarBoundInputDefaults` parallels `scalarBoundInputs`; NaN means required. `validate()` enforces that the two are parallel and that no required bound follows a defaulted one.
- A missing bound is taken from its tArg when the call has one, else from its default. The rule is applied the same way in:
  - `kernelExprTArgInputCount`
  - `kernelExprTArgInputRejection`
  - `bindKernelExprTArgInputs`
  - `describeEagerScalars`, where `boundTArgs` no longer reads past the call's tArgs
- `metaCategory` demotes a BINARY row to UNARY only when exactly one tensor stream remains.
- Row (KernelSpecPilots.cpp): `axpy`, `.inputs(3)`, SAME_SHAPE x / y, `.scalarBoundInput(2, 1.0)`, body `in2 * in1 + in0`. This matches `params[0] * d1 + d2` in Z with a cast to Z.
- Still to do: the `ElementwiseBody::IDIOM` / `BinaryIdiom` classifier (prelu, squared difference, axpy) and its vendor rows. Done in §3r.

### 3r. Batchnorm feature axes, the binary idiom classifier, and every attribute read declared (2026-10-30, centralRegions1 window 2)

**Batchnorm feature axes come from one derivation.**
- Problem: for the batchnorm family (`SUPPLIED_MOMENTS`), `NormRegion::axes` holds the REDUCED axes, which are native's excludedAxes complement. Every vendor batchnorm read `axes` as the channel axis. As a result oneDNN, MIOpen and ACL declined every real layout. cuDNN classified NCHW `{0,2,3}` as per-activation, which ran the wrong cuDNN mode.
- Fix: `decodeNormRegion` derives `NormRegion::featureAxes` once, as the complement of `axes` over the rank of `input_shape_0`. It fails closed when there is no `input_shape_0` or when every axis is reduced.
- Consumers:
  - oneDNN `batchnormLayout`: channels = `featureAxes[0]`.
  - cuDNN capability and run: spatial = one feature axis at 1 or rank-1; per-activation = rank-1 feature axes starting at 1.
  - MIOpen: `miopenBatchnormChannelAxis(featureAxes)`, for forward and backward.
  - ACL batchnorm. UNVERIFIED-ON-HOST.
- Tests:
  - `DerivedDelegationHelperParityTest.oneDnnBatchnormRunsOnItsChannelAxis*` requires `helperRanOn(batchnorm, ONEDNN)` on NCHW, NHWC, 2-D, NCDHW and non-affine layouts. The helper output equals native bit for bit (`KernelCatalogComparison.assertBitExact`: a vendor normalization has no declared special case), and it also lies within 8·eps·((|x|+|m|)·inv·|g|+|b|) of a double reference, which is a check of the reference formula and not a tolerance on the lane.
  - `CudnnDerivedDelegationParityTest.cudnnBatchnormRunsOnItsFeatureAxes*` covers spatial and per-activation layouts with the same two checks: bit-exact against native, and a 16·eps double-reference check.

**`ElementwiseBody::IDIOM` / `BinaryIdiom`.**
- Some bodies are a fixed two-stream composition rather than one ExprOp. `classifyBinaryIdiomBody` (ElementwiseBinaryRegion.h/.cpp) recognises exactly three ExprGraph shapes:
  - `SQUARED_DIFFERENCE`: `MUL(n, n)`, where `n = STORAGE_ROUND(SUB(a, b))`.
  - `PRELU`: `SELECT(CMP_LT(x, 0), MUL(alpha, x), x)`.
  - `AXPY`: `ADD(MUL(s, y), x)`.
- Precision policy: `native_composition_storage_rounded_per_body/1`.
- Projection order in `projectElementwiseBinaryRegion`: BINARY_OP, then IDIOM, then ACTIVATION_GRADIENT. `projectTernarySelectRegion` routes a non-SELECT three-stream AXPY (tensor scale) to the idiom projection.
- AXPY scale:
  - Projected as `idiom_scalar_operand` (0 = a bound real `idiom_scalar`; 1 = operand 2, which is then a value-stable input under §3k's replay gate).
  - Declined when the scale is computed via the output, held outside the element storage, or not read as one element.
- `binaryIdiomMapping(api, entry, revision, idiom, storage, placements, scalarOperand)` builds the vendor row. `decodeBinaryIdiomRegion` decodes it.
- Vendor rows:
  - **oneDNN `squared_difference`** (FLOAT32, FULL/FULL; removed by ADR-0184, no oneDNN row): `OneDnnSquaredDifferencePrimitive` used binary_sub into a dense f32 intermediate, then eltwise_square, the same two-primitive sequence as the deleted hand helper. That is two dnnl primitives for one op, so the primitive and its row are deleted and squared_difference runs natively (`mkldnn/eltwise_misc.cpp`). The `squaredsubtract` PLATFORM_IMPL and its `DECLARE_PLATFORM` stay deleted.
  - **ACL `acl_squared_difference` / `acl_prelu`** (`AclIdiomPrimitive`): NEElementwiseSquaredDiff and NEPReluLayer. NEPReluLayer computes `x > 0 ? x : alpha*x`, which differs from native's `x < 0` at x = ±0 unless alpha·(±0) equals ±0 bit-for-bit. So capability admits only when every alpha is finite and sign-clear (a host proof). Only a FULL alpha is covered; a broadcast alpha stays on the sealed lane. UNVERIFIED-ON-HOST.
  - **Accelerate `cblas_axpy_f32[_scale_operand]`** (FLOAT32 and DOUBLE, bound or operand scale): `AccelerateAxpyPrimitive`, ported from `accelerate/axpy.cpp`. That hand helper and its `DECLARE_PLATFORM` are deleted. UNVERIFIED-ON-HOST.
- oneDNN has no axpy row (ADR-0184): `mkldnn/scale_add.cpp` is a comment. The bit-exact form is `binary_mul` into a dense f32 intermediate followed by `binary_add`, two vendor calls for one op; one `binary_add` with a runtime scale is a single call, but nothing proves the JIT kernel never contracts the scale and the add into an FMA. axpy runs natively on oneDNN.
- Tests: `KernelSpecLaneRowParityTest.axpyAlphaFormParity*` runs each alpha source as its own `laneRowParity` case on the device lane set (TRITON/NVRTC/PTX, VULKAN or CPU_MLIR), crossed with FLOAT/HALF/DOUBLE:
  - TENSOR: three operands, no tArg, and a different alpha every call, so a lane that binds the first call's alpha fails.
  - TARG: tArg −1.75.
  - DEFAULT: no alpha at all, so 1.0 applies.
  - DECLINE or SUPPLY on any of them is a failure. The generic axpy cases now also feed a per-iteration alpha.

**Every attribute read is declared (closes §3q's "Not yet declared").**
- `OperandAdapter::attributeReads(mapping)`: `TransposedLastTwo` declares `transpose`; `ContractPresentation` declares `contract_presentation` / `extent`.
- `auditDelegatedAttributeReads` audits the primitive and every adapter bound in the op's input and output bindings, using the same unprovided-name rule.
- Accelerate: unary math `unary_op`, reduce `reduce`, index reduce `axes`, scan `scan`, fill `value`, matmul `transpose`. ACL GEMM: `transpose`. MPS matmul: `transpose`. UNVERIFIED-ON-HOST.
- DENSE_RECURRENCE (OPEN; the files are held by the in-flight delegation-core cuDNN RNN work). Planned design:
  - `denseRecurrenceAttributeReads()` in DenseRecurrenceRegionMapping.h/.cpp is the decoder's single list of the seven pass-through names: operand/output roles, activation ids/params, clip, flags, layout.
  - The mapping's pass-through loop iterates that same list.
  - Every `decodeDenseRecurrenceRegion` reader returns it from `attributeReads`: the oneDNN, cuDNN and MIOpen LSTM-layer and GRU primitives.

### 3s. ACL LAYOUT/1 widened to six more sub-kinds; a real on-host compile verdict (2026-10-30, ACL-CONVERSION)

- **The host now has an ACL compile_commands.json.** Unlike every "UNVERIFIED-ON-HOST" row above (§3l
  included -- "No ARM host is available, so check_syntax has no TU for these files"), this pass runs
  under `libnd4j/blasbuild/android-tensor-g3/compile_commands.json`, which DOES compile
  `platform/armcompute/*.cpp` (`check_syntax.py --backend android-tensor-g3`). `aclLayoutPrimitives.h/.cpp`
  and `aclOps.cpp` are syntax-check-verified: `check_syntax --backend android-tensor-g3` PASSed (see
  below). This does not replace an actual ARM device parity run
  (`AclDerivedDelegationParityTest`), but it is a real step up from "no TU matched."
- **`AclLayoutPrimitive` widened from 2 to 8 sub-kinds.** On top of §3l's CONCAT/SPLIT:
  - **UNSTACK** reuses the identical `splitRun` body SPLIT already had (unstack's outputs are already the
    squeezed shape `getArmTensorInfo` reads off each output's own NDArray, so no extra reshape step).
    Registered via `splitLikeLayoutMapping(..., "acl_unstack", 1, FLOAT32, UNSTACK)` -- already fully wired
    centrally, since `RowDispatch.cpp`'s `splitLike` (§3e-2) already includes UNSTACK. Ported from
    `unstack.cpp`'s `PLATFORM_IMPL`/`PLATFORM_CHECK` (rank > 1, unlike SPLIT's rank > 0).
  - **PERMUTE/TRANSPOSE** (`permuteLayoutMapping`, already wired per §3e-2): `NEPermute`, ported verbatim
    from `transpose.cpp`. Only TRANSPOSE is registered (no ACL `permute.cpp` hand file exists).
  - **RESHAPE** (`flatCopyLayoutMapping`, already wired): ONE `NEReshapeLayer` flat-copy function now serves
    BOTH `squeeze.cpp` and `flatten.cpp`'s PLATFORM_IMPLs, the same unification
    `onednnLayoutPrimitives.cpp`'s RESHAPE row already uses for its two hand files (both pass `expansion =
    RESHAPE` to the resolved call; `fortran_order_flatten != 0` declines to native, matching flatten's
    column-major mode). This closes a real admission gap: `squeeze.cpp`'s own `PLATFORM_CHECK` never
    verified a dense row-major pair even though its `PLATFORM_IMPL` stages through the same
    unconditional-copy `NEReshapeLayer` `flatten.cpp` already guards with `shape::isDenseRowMajor`; the new
    row's `capability()` enforces it for both (`denseRowMajorPair`).
  - **BROADCAST / TILE are new LAYOUT/1 sub-kinds for ACL, needing a new (but zero-risk) central builder.**
    `broadcast_to.cpp`/`tile.cpp` both derive their ACL `Multiples` purely from the input/output NDArray
    shapes already passed through unconditionally by every fixed-arity LAYOUT/1 row
    (`input_shape_0`/`output_shape_0`, projected by `dispatchInputOf`/`dispatchOutputOf` regardless of
    `expansion` -- confirmed by reading `RowDispatch.cpp`'s `LAYOUT` case directly, not inferred). Added
    `kernelspec::shapeRatioLayoutMapping(api, entry, revision, storage, expansion)`
    (`LayoutRegionMapping.h/.cpp`) -- a one-line wrapper around the existing (already-`static`,
    now-exposed-by-name) `fixedArityLayoutEnvelope` with **no new attribute**, so it cannot hit §3e-2's
    "an attribute irrelevant to a sub-kind makes the mapping permanently unmatchable" trap: it declares
    exactly the attribute set `RowDispatch.cpp` already projects unconditionally, nothing more. `NETile`
    runs both (ACL has no dedicated broadcast primitive): BROADCAST left-pads the input shape with leading
    1s for a numpy-style rank mismatch before dividing; TILE (same rank both sides) divides directly. Both
    ported verbatim from their hand files' `PLATFORM_IMPL`s. Registered as
    `shapeRatioLayoutMapping("acl.layout", "acl_broadcast_to"/"acl_tile", 1, FLOAT32, BROADCAST/TILE)`.
  - Every hand file above (`concat.cpp`, `split.cpp`, `unstack.cpp`, `transpose.cpp`, `squeeze.cpp`,
    `flatten.cpp`, `broadcast_to.cpp`, `tile.cpp`) stays UNVERIFIED-ON-HOST per §3l's own rule: none are
    deleted pending an ARM parity run.
- **PAD, REVERSE, STACK and SLICE/STRIDED_SLICE are NOT converted this pass -- confirmed central gaps, not
  ACL-side decisions.** Read `RowDispatch.cpp`'s `LAYOUT` case directly (not inferred from this ADR's prose
  elsewhere, which can be stale under concurrent edits -- see the Accelerate inventory row below):
  - **PAD** needs `padAxes`/`boundary`/`padConstant`/`padValueInput` (`LayoutContract.h`); REVERSE needs
    `axes`. Neither is projected by any branch of `RowDispatch.cpp`'s LAYOUT `if`/`else if` chain today (it
    only ever adds `permutation` / `flat_copy`+`fortran_order_flatten` / `axis`[+`chunk_extents`] on top of
    the unconditional expansion+shape attributes) -- registering an ACL PAD/REVERSE row today without that
    central emission would either never resolve or (worse) silently resolve against the wrong attribute and
    needs auditing by whoever owns `RowDispatch.cpp` before any vendor writes a row.
  - **STACK is a *probable, separate dispatch bug*, not a missing feature.** `RowDispatch.cpp`'s LAYOUT case
    already emits STACK's `axis` attribute (the `else if (concatLike || splitLike || expansion ==
    LayoutExpansion::STACK)` branch), but `result.variadicInputs` is set from `concatLike` alone
    (`c.expansion == LayoutExpansion::CONCAT`), never `|| expansion == LayoutExpansion::STACK`. STACK takes
    N inputs exactly like CONCAT (`LayoutContract.h`'s own `axis` field comment groups
    `CONCAT/SPLIT/SPLIT_V/STACK/UNSTACK/REPEAT` together), so a STACK row registered today would have its
    N real inputs collected into `result.inputs` by the existing `for (int src : c.dataSrcs) ...` loop but
    the dispatcher would treat the row as fixed-arity (one literal operand position) -- the same class of
    "compiles but does not resolve correctly" risk §3e-2 called out for the storage-attribute-width bug.
    Flagging rather than fixing `RowDispatch.cpp` myself: it is both actively locked by another worker in
    this session and listed as a header-adjacent file this role may not edit without coordinating first.
  - **SLICE/STRIDED_SLICE** need `LayoutSliceArgs::BEGIN_SIZE` or `MASKED_BEGIN_END_STRIDE` begin/end/stride
    data (`LayoutContract.h`), also not projected centrally today.
  - `pad.cpp`, `reverse.cpp`, `stack.cpp`, `slice.cpp` and `strided_slice.cpp` are therefore untouched.
  - Note for whoever reconciles the per-backend table below (§3o-area): its `Accelerate | pad, tile, concat
    | accelerate/select.cpp | yes (LAYOUT/1)` row claims Accelerate's PAD already has LAYOUT/1 support, but
    this pass's direct `RowDispatch.cpp` read found no `padAxes`/`boundary`/`padConstant` projection for
    PAD under any backend. Either Accelerate's PAD takes a different, not-yet-central path, or that table
    row is ahead of (or stale against) the dispatcher. Worth a direct check with mlir-cpu-worker before
    trusting it as precedent for an ACL PAD row. Resolved by ADR-0184: that census row now reads
    `no row` (Accelerate has no pad, tile or concat row, `accelerateOps.cpp`), so it is not a precedent.
- **Tests.** `AclDerivedDelegationParityTest`: the `eagerDelegationCensusStatesDerivedAndUnmappedRows` census
  now asserts `DERIVED` for `concat`/`split`/`unstack`/`transpose`/`squeeze`/`flatten`/`broadcast_to`/`tile`
  (§3l only ever registered the mapping rows; this is the first test coverage for any of the eight). Eight
  new bit-exact value tests (`derivedAcl*IsBitExact`) compare helpers-off native against helpers-on output
  for each op -- every one of these rows is pure data movement with no float arithmetic reordering, so
  (unlike NORM/REDUCE rows elsewhere in this file) the bound is exact equality, not a tolerance.

**The `check_syntax --backend android-tensor-g3` PASS verdicts landed: the eight hand files above
are DELETED, and STACK/PAD/REVERSE are now also converted.**

- **The eight PASS verdicts landed.** `check_syntax --backend android-tensor-g3` confirmed PASS for
  `aclLayoutPrimitives.h` (via `--donor aclLayoutPrimitives.h=aclLayoutPrimitives.cpp`, the new-header "zero
  TU" case this same section already called out), `aclLayoutPrimitives.cpp`, and `aclOps.cpp`. `concat.cpp`,
  `split.cpp`, `unstack.cpp`, `transpose.cpp`, `squeeze.cpp`, `flatten.cpp`, `broadcast_to.cpp` and `tile.cpp`
  are deleted (confirmed via `git status`: `D` for all eight); the rows above are their only
  `(descriptorHash, ENGINE_ARM)` registration now.
- **STACK/PAD/REVERSE's central gap is closed.** triton-cuda-worker landed `RowDispatch.cpp`'s fix (PASS on
  cpu/cuda/vulkan): `concatLike` now includes `LayoutExpansion::STACK`, so `result.variadicInputs` is finally
  set for it (the "probable, separate dispatch bug" flagged just above is now fixed, not just flagged). PAD's
  `if (c.expansion == LayoutExpansion::PAD)` branch now projects `paddings` (flattened `(rank,2)`
  before/after), `pad_mode` (`LayoutBoundaryRule`), `pad_constant` (REALS), `pad_value_input`, and
  `pad_linear`. REVERSE's branch now projects `axes` and `axes_input`.
- **ACL converts all three.** `LayoutRegionMapping.h/.cpp` gained `stackLayoutMapping` (mirrors
  `concatLayoutMapping`: `variadicOperands`, `axis` pass-through), `padLayoutMapping` and
  `reverseLayoutMapping` (both `fixedArityLayoutEnvelope` plus their five/two pass-through attributes).
  `aclLayoutPrimitives.cpp` gained `stackRun` (`arm_compute::NEStackLayer` -- a dedicated ACL stack
  primitive, ported verbatim from `stack.cpp`'s own `PLATFORM_IMPL`, not an insert-axis-then-concat trick),
  `padRun` (`arm_compute::NEPadLayer`, widened from `pad.cpp`'s CONSTANT-only to every
  `arm_compute::PaddingMode` -- confirmed CONSTANT/REFLECT/SYMMETRIC map 1:1 onto `LayoutBoundaryRule` by
  reading `arm_compute/core/Types.h` directly), and `reverseRun` (`arm_compute::NEReverse`, collapsed from
  `reverse.cpp`'s per-axis temp-tensor chain into one call across every axis -- the ACL header's own doc
  confirms the axis `ITensor` already takes every axis together).
- **Two typed declines, not silent gaps.** PAD declines a runtime `pad_value_input` (`NEPadLayer` bakes its
  `PixelValue` in at `configure()` time, not a tensor it re-reads per `run()`) and mirror_pad's `pad_linear`
  branch (no confirmed correspondence to ACL's single REFLECT/SYMMETRIC algorithm). REVERSE declines a
  runtime `axes_input`: `NEReverse::configure()`'s axis argument is an `ITensor*` bound once, and there is no
  established pattern yet in this codebase for re-populating it from a second runtime NDArray operand inside
  `run()` -- a real gap (not ACL-API-mandated: the header's axis parameter is a tensor, not a host list, so a
  future row could in principle wire the runtime operand straight through), left as a decline rather than an
  unverified guess.
- **pad.cpp, reverse.cpp and stack.cpp are also now deleted** (confirmed via `git status`: `D` for all
  three), following the same `check_syntax --backend android-tensor-g3` PASS pattern as the eight above.
- **SLICE/STRIDED_SLICE are also converted.** `RowDispatch.cpp` gained a `LayoutExpansion::SLICE`
  LAYOUT case projecting `LayoutSliceArgs::BEGIN_SIZE`/`MASKED_BEGIN_END_STRIDE` centrally as
  `slice_begin`/`slice_end`/`slice_stride`/`slice_output_axis`. `aclLayoutPrimitives.cpp`'s SLICE row
  covers both `slice.cpp`'s BEGIN_SIZE form (`NESlice`) and `strided_slice.cpp`'s masked form
  (`NEStridedSlice`); both hand files are deleted.
- **Vendor survey (as requested): oneDNN/cuDNN/MIOpen/OpenVINO have no hand pad/reverse/stack helpers to
  migrate.** `find`-equivalent glob for `platform/*/{pad,reverse,stack,mirror_pad}.cpp` across every vendor
  directory matches nothing outside Accelerate; a `PLATFORM_IMPL(pad|reverse|stack, ...)` grep across
  `ops/declarable/platform/` likewise only matches `accelerate/select.cpp` (pad) and
  `accelerate/utilities.cpp` (reverse) -- both already tracked by this ADR's per-backend table under
  mlir-cpu-worker. oneDNN/cuDNN/MIOpen/OpenVINO never had standalone pad/reverse/stack hand files; nothing
  for the LAYOUT/1 rows above to supersede on those backends.
- **Tests.** Three more bit-exact value tests (`derivedAclStackIsBitExact`, `derivedAclPadConstantIsBitExact`,
  `derivedAclReverseIsBitExact`) and three more census assertions (`stack`/`pad`/`reverse` now `DERIVED`,
  moved out of the "stay HAND_WRITTEN" list). `pt_test_compile.sh cpu`: `COMMAND_STATUS=0`.

### 3s. The remaining oneDNN hand helpers: converted, retired, or pending ATTENTION/1 (2026-10-30, centralRegions1 mkldnn pass)

Each item below was derived through a central region or composition, or retired, and has a parity
case in `DerivedDelegationHelperParityTest`. The composition rows and the rows that chain vendor calls are amended
by ADR-0184 in the notes below the table.

| op | was | now | evidence |
|---|---|---|---|
| axpy | `scale_add.cpp`: one binary_add with a runtime src scale; nothing proved it was free of contraction | IDIOM AXPY rows `axpy` / `axpy_scale_operand`; `OneDnnAxpyPrimitive` (scale_add.cpp). binary_mul(y, broadcast a) into a dense f32 intermediate, then binary_add(product, x) | oneDNN 3.8.1 `jit_uni_binary_kernel.cpp` emits vmulps / vaddps, with an FMA only in the sum post-op injector (unused). No 3.8.1 source touches MXCSR. `oneDnnAxpyIsDerivedAndBitExact*` (tensor / tArg / default scale) |
| prelu | `prelu.cpp`: prelu_forward (an FMA of min(0,x)·α + max(0,x)) plus per-element repairs | IDIOM PRELU rows (FULL / BROADCAST / SINGLE_ELEMENT α); `OneDnnPreluPrimitive` (onednnIdiomPrimitives.cpp). binary_mul, binary_lt into s8, binary_select. Exact, no fix-up | `oneDnnPreluIsDerivedAndBitExact*`: 5 α forms over -0 / NaN / ±inf / subnormals |
| xw_plus_b_bp | `xw_plus_b.cpp`: inner_product_backward_{weights,data} | retired. Its hand helper shadowed the existing composition (2×CONTRACT/1 + REDUCE_SUM), which now registers | `oneDnnXwPlusBBackwardRunsTheDerivedComposition*`: small-integer data, so bit-exact |
| mergeadd | `sum.cpp`: one dnnl::sum. Order unproven; getFormat without setBlockStrides, so views were read as dense | composition `buildMergeAddComposition`: z = x0 + 0, then z = z + x_i over the `add` row. The exact `OneDnnBinaryArithmeticPrimitive` rows `binary_add` / `binary_add_single` (FLOAT32) serve every step. The 0 seed reproduces native's 0 + (-0) = +0. Declines when z aliases x_i for i ≥ 1 | `oneDnnMergeAddRunsTheDerivedChain*` (including all -0), `oneDnnMergeAddReadsViewsThroughTheirStrides`, `oneDnnAddIsDerivedAndBitExact*` |
| identity | `eltwise_misc.cpp`: a dnnl::reorder copy | retired (the cuDNN precedent, §3o): no region states a pure copy, and a vendor copy has no value over native's | `oneDnnIdentityHelperIsRetired` |
| gruCell | `gru.cpp`: matmul + sum / eltwise_logistic / eltwise_tanh post-ops | retired. The op publishes r, u, c and h, and **no vendor RNN primitive exposes per-gate activations** (oneDNN: implementation-defined forward_training workspace; cuDNN: opaque reserve space). DENSE_RECURRENCE/1's GRU output is h alone, so even a T=1 call cannot serve the cell. A CONTRACT + ELEMENTWISE composition would need a oneDNN sigmoid row, and none exists, because vendor logistic numerics differ from native's | `oneDnnGruCellHelperIsRetired` |
| flash_attention | `flash_attention.cpp`: a oneDNN Graph SDPA partition, falling back to FlashAttentionHelper inside the helper | deleted. ATTENTION/1 rows `sdpa` / `sdpa_causal_top_left` on `OneDnnSdpaPrimitive` (§3t below) | `oneDnnSdpaServesFlashAttention*`, plus one negative case per typed decline |
| dot_product_attention_v2 | `sdpa.cpp`: mostly MKL cblas (sgemm_batch_strided / sgemv) with hand softmax loops, f16/bf16 promoted through f32 copies, a narrow oneDNN Graph partition, and two FlashAttentionHelper (native) fallbacks inside the helper | deleted. The derived composition helper, two alternatives in order: its own ATTENTION/1 region (aux outputs elided), else Q·Kᵀ → ×scale → +causal mask → softmax → ·V over the backend's CONTRACT/1, ELEMENTWISE_BINARY/1, NORM/1 rows (§3t, ATTENTION/1 below) | `oneDnnDotProductAttentionCompositionPublishesScoresAndLogits*`, plus negative cases |

BF16/F16 `binary_add` / `binary_mul` rows are not registered. They would be exact only if native also
rounds an f32-computed result once to storage, and that has not been shown here.

Amended by ADR-0184 (2026-11-19): the flash_attention and dot_product_attention_v2 rows above record removed design.
Neither op has a oneDNN helper, an ATTENTION/1 row or a composition any more (oneDNN has no attention operation), so
both run natively. `oneDnnSdpaServesFlashAttention*` and `oneDnnDotProductAttentionCompositionPublishesScoresAndLogits*`
are replaced by `oneDnnFlashAttentionRunsNative*` and `oneDnnLeavesDotProductAttentionWithScoresAndLogitsToNative`
(`DerivedDelegationHelperParityTest`), which assert that no oneDNN helper ran and that the result is native's.

The same ADR-0184 rule removes the axpy, prelu, xw_plus_b_bp and mergeadd rows above, which chain vendor calls for
one op. oneDNN has no helper for any of the four (`mkldnn/mkldnnUtils.h`; `scale_add.cpp`, `prelu.cpp`,
`xw_plus_b.cpp` and `sum.cpp` are comments): axpy was `binary_mul` into an f32 intermediate then `binary_add`
(`OneDnnAxpyPrimitive`, the IDIOM AXPY rows), prelu was `binary_mul`, `binary_lt` into s8 and `binary_select`
(`OneDnnPreluPrimitive`, the IDIOM PRELU rows), xw_plus_b_bp was two CONTRACT/1 products plus a REDUCE_SUM (the
`DelegatedComposition`) and mergeadd was `buildMergeAddComposition`, a chain of `add` rows. All four run natively. The
cases `oneDnnAxpyIsDerivedAndBitExact*`, `oneDnnPreluIsDerivedAndBitExact*`,
`oneDnnXwPlusBBackwardRunsTheDerivedComposition*` and `oneDnnMergeAddRunsTheDerivedChain*` are replaced by
`oneDnnLeavesAxpyToNative`, `oneDnnLeavesPreluToNative`, `oneDnnLeavesXwPlusBBackwardToNative`,
`oneDnnLeavesMergeAddToNative` and `oneDnnLeavesMergeAddOverViewsToNative`, which assert that no oneDNN helper ran,
that the oneDNN census lists no row and that the result is native's bits. `oneDnnAddIsDerivedAndBitExact*` stays, because
the `add` row is one exact `binary_add`.

### 3t. ATTENTION/1: the delegation region, the oneDNN SDPA rows, and dot_product_attention_v2 as a composition (2026-10-30, centralRegions1 mkldnn pass)

Amended by ADR-0184 (2026-11-19). The central ATTENTION/1 region below (`projectAttentionRegion`,
`AttentionContract`) is unchanged, but nothing in oneDNN consumes it any more: "oneDNN rows" (`OneDnnSdpaPrimitive`,
`onednn.attention`), "dot_product_attention_v2 is a composition" and the oneDNN Graph lane's own attention row
(`oneDnnAttentionRejection` / `emitOneDnnAttention`) are removed design. oneDNN's primitive API has no attention
operation, and its Graph API implements scaled-dot-product attention only as a fusion pattern over listed ops, which
the lane recognizes as a lowering rule (`oneDnnCountSdpaChains`); an attention row is declined on that lane and
`OneDnnGraphAttentionParityTest` pins the decline. MPS's attention helper (`mps_attention.mm`) is deleted for the same
reason (several MPSGraph nodes for one op).


**The region.** `RowProgramKind::ATTENTION` now has a `dispatchProgramMetadata` case (RowDispatch.cpp, one
line) that calls `projectAttentionRegion` (graph/kernelspec/AttentionRegionMapping.h/.cpp). The projection
reads `RowDispatch::attention` — the shared `AttentionContract` — and never re-decodes the op. Its
attributes:

| attribute | value |
|---|---|
| `attention_causal` | `AttentionCausalAlignment`: NONE=0, TOP_LEFT=1, BOTTOM_RIGHT=2 (`attentionCausalAlignment(contract)`) |
| `attention_window` | the sliding window (0 = none) |
| `attention_layout` | {qIsBSHD, kIsBSHD} |
| `attention_roles` | the input positions of {q, k, v, bias} (bias −1 when absent) |
| `attention_heads` | {B, qHeads, kvHeads, Sq, Sk, D} |
| `attention_scale` | the resolved scale (`scale > 0 ? scale : 1/sqrt(D)`) |
| `attention_softmax_policy` | {fullyExcludedRowIsZero = 1, normalizeBeforePv} |
| `compute_type`, `storage_type` | from the shared tail |

Inputs are variadic (every slot input, in call order); the output is output 0 alone. The contract is
right-aligned: query row r sees keys up to r + max(Sk − Sq, 0). The alignment is NONE for a non-causal call
or a causal Sq = 1 call without a window (every key is visible), TOP_LEFT when Sk ≤ Sq (the offset is 0),
and BOTTOM_RIGHT otherwise. `attentionRegionMapping(api, entry, revision, storage, compute, causal)` builds a
row: variadic operands/results, `approximateTranscendental = true`, constraints on compute/storage type,
`attention_causal`, `attention_window = 0` and `attention_layout = {1, 1}`, with the four attribute reads
passed through (`attentionAttributeReads()`).

**Decline placement.** Facts no ATTENTION/1 row can state decline once, centrally:
- in `AttentionContract` (every lane — Triton, oneDNN Graph, OpenVINO, eager): "query/value mask"
  (AttentionContract.cpp has the string once), "dropout", the INT8 KV cache / scale caches, and "output N
  is read; only output 0 is written" (`optionalOutputMask` elides dot_product_attention_v2's scores/logits
  when the DSP plan does not read them);
- in the projection: the in-place KV-cache write (`attentionRegionCacheWriteDecline()`) and ONNX past-KV
  dual-buffer concatenation (`attentionRegionDualBufferDecline()`).
A backend row then states only what its library builds, and declines in its own `capability()` for the rest.
Triton (`AttentionStageHooks` reading `d.attention`), the oneDNN Graph / OpenVINO lanes (reading
`dispatch.attention`) and eager dispatch all consume the same decoder, `describeAttentionContractOver`, via
two overloads: `describeAttentionFamily` requests every output, `describeEagerAttentionContract` only the
outputs the caller names.

**oneDNN rows (removed by ADR-0184; the amendment at the head of this section applies).** `onednn.attention` (`kAttentionApi`, listed in the oneDNN device profile) registered `sdpa`
(NONE) and `sdpa_causal_top_left` (TOP_LEFT), both f32 storage/compute, on `OneDnnSdpaPrimitive`
(mkldnn/onednnAttentionPrimitives.cpp). It builds oneDNN 3.8.1's `float_sdp_fusion_cpu` pattern: MatMul →
Multiply(scale) → [GenIndex(2), GenIndex(3), GreaterEqual, Select(cond, logits, −inf)] → [Add(bias)] →
SoftMax(axis −1, mode `inf_as_zero`) → MatMul. The template is benchdnn's
`sdpa-plain-implicit-causal-mask-fp32-bs1.json`. `inf_as_zero` gives a fully excluded row zero weights, as
native does. Q/K/V are bound as [B, H, S, D] views of their own BSHD buffers (rank 3 [B, S, H·D] too); no copy
is made. The compiled partition is cached per thread, keyed by the call's shapes and strides
(`DelegationArtifactCache`). Typed declines in `capability()`: BOTTOM_RIGHT (3.8.1's CPU pattern has
top-left implicit causal only), a window, grouped KV heads ("grouped KV heads are not built by this row"),
a non-BSHD layout, non-f32, ranks outside 3–4 (bias 2–4; rank 2/3 bias only for batch 1), output aliasing
an input, and any partition oneDNN refuses to compile. The binary rows grew to
`binary_{add,mul}{,_single,_broadcast}` on `OneDnnBinaryArithmeticPrimitive` (exact: one vaddps/vmulps per
element; a broadcast right operand is bound at its right-aligned shape and must be dense C).

**dot_product_attention_v2 is a composition (lead decision, "Option D"; removed by ADR-0184 with
`buildDotProductAttentionComposition` and `buildDotProductAttentionRegion`, so the rest of this paragraph records the
removed design).** `compositionFor` registered two builders, tried in order:
1. `buildDotProductAttentionRegion`: when the call publishes no scores, logits or keep mask, one step of
   the op's own ATTENTION/1 row (on oneDNN, the SDPA partition).
2. `buildDotProductAttentionComposition`: otherwise the program native runs, over the backend's rows:
   `qk` CONTRACT/1 (logits = Q·Kᵀ) → `scale` ELEMENTWISE_BINARY/1 MUL (skipped at scale 1) → `causal mask`
   BROADCAST ADD of a composition-owned [1, 1, Sq, Sk] (rank 3: [1, Sq, Sk]) 0/−inf right-aligned mask →
   `softmax` NORM/1 into scores → `pv` CONTRACT/1. Rank 4 operands contract through permuted [B, H, S, D]
   views. Logits and scores land in outputs 2 / 1. Declines: a keep mask, in-place cache, dual buffer,
   an additive bias (the softmax region returns NaN for a row a bias excludes entirely; native returns
   zeros — a NORM/1 fully-excluded-row policy would lift this), a window, grouped KV heads, non-f32,
   mismatched ranks, and published outputs of the wrong shape or dtype.
If neither admits, native runs. The registration sample is admitted structurally
(`admitComposition(..., enforceNumericsPermission = false)`, `setStructuralProbe`), because the softmax
step is approximate and the permission defaults off; at runtime both alternatives need
`allowApproximateTranscendentals(true)`. A composition that registers is removed from the
SAMPLE_UNRESOLVED list (DerivedDelegationHelper.cpp). Eager dot_product_attention_v2 always publishes
scores and logits (the shape function allocates them), so alternative 1 runs only under DSP output elision.
The retired MKL sgemv decode path is not replaced by a hand helper: if the composition's GEMV regresses on
CPU decode, the fix belongs in the CONTRACT/1 row.

**Other backends.**
- cuDNN: no SDPA row is possible on this install. cuDNN 9.10 ships only the backend C API
  (`cudnn_graph.h`); the `cudnn_frontend` header library that builds SDPA graphs is not present, and
  cuDNN's flash SDPA is fp16/bf16 only. Adding a row needs the frontend headers vendored or installed.
- MPSGraph: no attention row and no hand helper (ADR-0184): `mps_attention.mm` composed the projection matmuls, QK^T,
  softmax and value matmul as several MPSGraph nodes for one op, so it is deleted and the op runs natively.

**Tests of the removed oneDNN attention rows** (`DerivedDelegationHelperParityTest`; replaced by
`oneDnnFlashAttentionRunsNative*` and `oneDnnLeavesDotProductAttentionWithScoresAndLogitsToNative`, which assert that no
oneDNN helper ran and that the result is native's): parity was bound-based against an independent double
reference, with the bound derived per element from the dot-product length, the logit magnitudes and the
softmax row length; native and the vendor were each checked against it. Positive: flash_attention
(TOP_LEFT, non-causal, Sq < Sk, Sq = 1 decode, Sq > Sk) asserting the oneDNN engine ran; the composition
(rank 3 and 4, causal and not, right-aligned Sq < Sk, scale 1) checking out, scores and logits, with
excluded logits exactly −inf; binary add broadcast and multiply full/single/broadcast, bit-exact. The rows
do not run without the permission (`oneDnnSdpaNeedsTheApproximateTranscendentalPermission`). Negative,
each asserting no oneDNN helper ran and every output bit-exact against helpers off: grouped KV heads,
BOTTOM_RIGHT, sliding window, HALF storage, value mask, training dropout, the inference keep mask, additive
bias with scores/logits, and the in-place KV-cache write (both caches compared too).

Superseded by ADR-0184: the eager alternatives and the oneDNN Graph lane's attention row that the next paragraph
describes are removed, so no GQA row is open on oneDNN and the registration-gate item below no longer applies to
them.

Open when this pass landed: the kernelspec registration gate must confirm no SHADOWED / ATTRIBUTE_UNPROVIDED / SAMPLE_UNRESOLVED
defect for the new rows and the dot_product_attention_v2 / onnx-MHA samples; GQA is still declined by both
eager alternatives above (`OneDnnSdpaPrimitive`'s `capability()` and `buildDotProductAttentionComposition`
both state "grouped KV heads are not built by this row/this composition") -- neither has a GQA row.
The oneDNN Graph lane is a separate, third mechanism this section does not otherwise cover:
`OneDnnGraphKernelExprLane.cpp`'s `oneDnnAttentionRejection`/`emitOneDnnAttention` builds oneDNN 3.8.1's
GQA pattern directly (the `[B, kvHeads, group, Sq, D]` / `[B, kvHeads, 1, Sk, D]` static reshape, applied
to the bias operand too when it carries a per-head extent), an additive logits bias (a runtime `Add` on
the scaled scores -- oneDNN Graph's documented explicit-mask case), a causal mask built one of two ways depending on alignment: oneDNN Graph's own implicit
(`GenIndex`/`GreaterEqual`/`Select`, top-left aligned) when that coincides with the contract's right
alignment, i.e. `seqK <= seqQ`; when `seqK > seqQ` (KV-cache decode: seqQ=1, seqK=N is the common case)
no oneDNN Graph op accepts GenIndex's s32 output arithmetically, so the row offset cannot be built that
way -- instead a host-precomputed `[seqQ,seqK]` additive mask constant (0.0/-inf per the contract's
`col <= row + (seqK-seqQ)` rule) is applied with the same runtime `Add` the bias uses, both cases
admitted. BFLOAT16 (admitted when `kernelspec::oneDnnIsaComputes(BFLOAT16)`, via MatMul/SoftMax's own
documented dst-dtype conversion, never the TypeCast this file's own top-of-file essay proved lossy on
this build).
Parity: `OneDnnGraphAttentionParityTest` (a causal x bias x group x dtype matrix, the seqQ/seqK
axis-convention cases, and the bias-broadcast-across-heads case). The CPU decode benchmark is the lead's.

### 3w. Exact-widening contraction boundary adapter; the storage-precision epilogue split (2026-11-25, adc177f3)

**Status.** Design approved by the coordinator (30977528) on 2026-11-25. Implemented in the header-window drafts
`adc177f3-3w-exact-widening-adapter-header` and `adc177f3-beta-c-prior-output-contraction`. Implementation
decisions 6-11 below were each approved separately on 2026-11-25. This section applies
ADR-0178's widen-never-narrow policy (ADR-0151 §8) to delegation contractions: a narrow-float call is served
by a wider vendor tuple through an exact widening. It is never declined because the tuple is wider, and never narrowed.

**Problem.** `contractSatisfies` (`KernelLaneTables.h`) accepts an offered `ContractSignature` only when it
equals the requested one, `inputPrecision` aside. On a host whose vendor offers no narrow-float contraction
tuple, every HALF/BFLOAT16 contraction is declined. For oneDNN that is `oneDnnIsaHalfTypes` without the fp16/bf16
ISA. The decline reads "requested boundary left=HALF ... closest mapping tuple offers left=FLOAT ..."
(`RowDispatch.cpp` `contractTupleMismatchReason`). The vendor offers an f32 tuple, and f16/bf16 -> f32 is
exact (`conversionIsExact`), so the cell is servable.

The exact form is not "one widened call". Take xw_plus_b at HALF:
- native computes `round_h(round_h(sum_f32(x*w)) + b)` (`xw_plus_b.cpp:58/150/166`, `AggregateType<float16>` =
  float at `op_types.h:222`, sequential-k accumulation at `MmulHelper.cpp:147-164`);
- the region states this as the epilogue numerics `EPILOGUE_PRODUCT_STORED` (`storageRound(acc) + bias`);
- an f32 vendor GEMM with a fused bias post-op narrowed once gives `round_h(sum + b)`, which differs whenever
  the first rounding moves the sum across a HALF rounding boundary.

The same single rounding happens today on fp16-ISA hosts, where oneDNN registers native-HALF tuples (storage HALF,
compute FLOAT). `onednnEpilogueProfile()` (`mkldnnUtils.cpp:466`) declares
`relaxedNumerics = EPILOGUE_PRODUCT_STORED | EPILOGUE_STORAGE_ROUNDS | ...`, a numerics permission. Under the
no-numerics-permission rule (2026-11-25) that permission is a defect of the same class.

**Decision.**

1. *A matching rule, not a relaxation.* `contractSatisfies` keeps exact equality. A second predicate,
   `contractServedByExactWidening(offered, requested)`, sits beside it. It holds when all of these hold:
   - `conversionIsExact(requested.left, offered.left)` and `conversionIsExact(requested.right, offered.right)`,
     with at least one of them widening;
   - neither operand is quantized (`leftQuant`/`rightQuant == NONE`);
   - `offered.compute == requested.compute`, `offered.accumulator == requested.accumulator`, and association,
     rounding and `fusedMultiplyAdd` are equal, so the K-contraction is the one the request already states;
     the shared vendor-vs-own contraction classification plus `MatmulContractionBound` (INC-6a8e) applies
     exactly as for the un-widened tuple;
   - `offered.result == requested.accumulator` with `offered.narrowing == NONE`, and the requested result is the
     narrow storage reached by `ContractNarrowing::STORAGE_ROUND`: the vendor stores the accumulator unrounded and
     the adapter narrows once;
   - an integer or BOOL operand is also served when the offered type IS the requested float compute. Native
     reads such an operand with `static_cast<compute>` (`MmulHelper.cpp` usualGemm's AccT loads;
     `ProductAccumulator` = `AggregateType<promote_type3>`, int-v-float -> float, `DataTypeJoin.h:222-224`). The
     staging converts through `assign` -> `simdOps::Assign` -> `sd_cast`, which is `static_cast` for every
     int -> float pair (`ops.h:1396-1406`). That is the identical conversion, rounding included (2^24 + 1 and the
     INT64 extremes round identically on both sides);
   - `inputPrecision` follows `contractSatisfies`' own rule.
   It keys only on the tuples a vendor offers, never on an ISA or engine name. `oneDnnIsaHalfTypes` already
   decides which tuples oneDNN offers, so an fp16-ISA host matches exactly and never reaches this rule.

2. *Admission states the served boundary.* A call admitted through rule 1 carries the adapter on its resolved
   call, e.g. `served_boundary = HALF via FLOAT exact widening`. The admission verdict, the derived-helper census
   and the coverage ledger print it. A widened cell is visible as such, never reported as a native-HALF tuple.

3. *One central adapter, not a vendor copy.* The resolver produces it: the public
   `resolveProgramRegionMapping` (`RowDispatch.cpp`) wraps the exact match and records the adapter on
   `ResolvedProgramCall::widening`, folded into the call's fingerprint. The eager path stages it in
   `resolveDelegationCall` (`DerivedDelegationHelper.cpp`), before capability admission, into a
   `DelegationCallScratch` whose arrays are allocated once from the call's LaunchContext. On CUDA they are
   retired through `freeGpuOnStream` (the `MmulHelper::deleteTemporary` rule): no sync and no tick/syncTo.
   Staging works as follows:
   - each widened contraction operand is staged into an owned dense scratch of the offered type (the existing
     `denseAs` adapter; the conversion is exact);
   - the vendor's attribute view of the call (storage/compute/`input_storage_*`/`output_storage_0`) is the
     offered tuple's, so the vendor primitive is the unchanged f32 primitive;
   - the output is an owned scratch of `requested.compute`, narrowed ONCE into the real output on commit. That
     is native's `storageRound(acc)`, round-to-nearest-even through the framework conversion.
   oneDNN, ACL, MPS and any later delegation vendor get it from the executor. No vendor binds or re-implements it.

4. *The storage-precision epilogue split.* When a CONTRACT_EPILOGUE/1 call's epilogue carries
   `EPILOGUE_PRODUCT_STORED` or `EPILOGUE_STORAGE_ROUNDS`, and its storage differs from its compute (widened by
   rule 1, or a native-HALF tuple with compute FLOAT):
   - the vendor runs the bare contraction only, with no post-ops;
   - the narrow-once commit produces native's first rounding;
   - the region's own epilogue members (bias, then any activation, in `EpilogueDescriptor` order) are then
     applied at storage precision by one central epilogue applier. Each member rounds to storage exactly where
     native's separate op does: native's second rounding.
   The applier is the region's own epilogue evaluated with native's scalar semantics. It is part of the call
   (a composition: vendor contraction + region epilogue), not a fallback after a vendor failure.
   `EPILOGUE_PRODUCT_STORED` and `EPILOGUE_STORAGE_ROUNDS` leave every vendor profile's `relaxedNumerics`;
   oneDNN's goes first (`mkldnnUtils.cpp:466`). `EPILOGUE_CLAMPED_EXP` belongs to the activation special-value
   fix-up (d2366c0b, approved 2026-11-25) and is not decided here. For FLOAT32/DOUBLE storage these numerics
   are the identity and nothing changes: the fused post-op path stays.

5. *Scope.* This rule covers:
   - CONTRACT/1 and CONTRACT_EPILOGUE/1, with every `conversionIsExact` operand pair (HALF/BFLOAT16 ->
     FLOAT32, FLOAT32 -> DOUBLE, ...) plus native's integer read cast (rule 1);
   - the non-contraction regions decision 8 proves.
   These are outside the rule and keep their own contracts:
   - quantized operands, including CALIBRATED_CONTRACT/1;
   - CONTRACT_LIST/1 and variadic regions;
   - a vendor tuple whose compute, accumulator, association, rounding or FMA differs from native's.

6. *The split serves every CONTRACT_EPILOGUE/1 region no mapping serves as stated* (amends 4). A mapping match
   never compares epilogue numerics, so a storage-precision region keeps a fused vendor epilogue only when the
   matched mapping CONSTRAINS `epilogue_numerics`; any other match goes on to the split. The split's bare
   CONTRACT/1 returns the ACCUMULATOR, not T. Native's store is `T3(alpha*acc + (betaPresent ? beta*C : AccT(0)))`
   (`MmulHelper.cpp:163`), and a vendor's own `T(acc)` reproduces neither `alpha != 1` nor the `+0` add (the sign
   of an acc = -0 result). The result is always staged, even at the block output's own type, because the applier
   still reads the block output (an eager GEMM's C) after the vendor wrote the accumulator.

7. *The applier is native ops* (supersedes 4's "native scalar semantics"; ruling (A)). It runs on NDArrays,
   backend-agnostic and stream-ordered, with one implementation for host and device:
   - scalar Multiply by alpha (skipped at 1);
   - with a prior output: `Cw = C` cast/dup to the accumulator, `Cw *= beta`, `acc += Cw` (no `+0`); without one,
     scalar Add of betaTerm, or `+0`;
   - the bias, unless PRODUCT_STORED;
   - `real.assign(acc)`, the one storage rounding;
   - a PRODUCT_STORED bias as `real += bias` (cast to T when its dtype differs);
   - `applyNativeActivation(d, real)` (`VendorNativeFixup.h`, d2366c0b's one table of native's per-member ops).
   Steps are ordered so that every read of an aliased C happens before the first write. This is native's own
   evaluation: the host is built with `-ffp-contract=off` (`CompilerOptimizations.cmake:61`; the CUDA host through
   `-Xcompiler`, `CudaConfiguration.cmake:1354`), and the library has no `-ffast-math`, so native's
   `alpha*acc + beta*C` is two roundings in AccT, which the applier's separate ops reproduce. A residual is
   unreachable: the classifier's operands are the accumulator and the bias. A bias projected unequal to the
   region's bias operands, or an activation `nativeActivationOpAvailable` rejects, is an invariant violation and
   throws; it is never declined.

8. *Non-contraction regions* widen only where `regionExactUnderWidening` (d2366c0b; one definition, a fact about
   native) proves that computing at the wide type and narrowing once is bit-identical to native: forward
   RELU / CLAMP and gradient RELU / CLAMP-HIGH_BOUND today. Scalar parameters stay as stated. Every bound native
   compares or stores is already a storage value: `activation_parameters` carries `T(b)` and the T-grid compare
   thresholds `ceil_T(b_lo)` / `floor_T(b_hi)`, materialized at row build against the ORIGINAL storage (the
   thresholdedrelu_bp precedent, 2026-11-25). A select region whose result is NaN returns its passthrough
   element's own bits: the eager commit applies `pairwise::ReplaceNans`, and a compiled lane uses
   `SELECT(isnan(wide), stored operand, narrowed)`. A widening conversion canonicalizes a 16-bit NaN payload.

9. *An eager GEMM's beta * C* is the prior-output epilogue member: `EpilogueDescriptor::priorOutput` /
   `priorScale`, projected as the optional `epilogue_prior = {1, beta}` and recognised as `ADD(MUL(constant,
   INPUT(prior)))` ahead of betaTerm. It is served by the split. Mappings are exact only: oneDNN's sum post-op is
   never exact (it evaluates in its own accumulator), and cuBLAS's beta is used only where native uses it.
   **Native finding (recorded for the user):** native itself differs by backend and type:
   - nd4j-native HALF / BFLOAT16 / integer GEMMs run `usualGemm` and evaluate beta * C in AccT on the host
     (decision 7);
   - nd4j-native FLOAT32 / DOUBLE pass beta into BLAS `sgemm` / `dgemm` (`MmulHelper.cpp:484`, `:561`);
   - CUDA passes beta into `cublasGemmEx` / `cublasLtMatmul` (`MmulHelper.cu` :2015-2106, :872, gemmAlgo :2004).
   In the last two, the vendor GEMM computes beta * C, possibly fused.
   **Decision (a), in force:** the applier stays native ops. A cell whose beta * C native evaluates itself
   (usualGemm: nd4j-native HALF / BFLOAT16 / integer) is asserted bit-exact. A cell whose beta * C a vendor GEMM
   computed (cuBLAS, or the CPU BLAS for FLOAT32 / DOUBLE) is held to the shared `MatmulContractionBound` through
   `boundWithVendorBetaTerm` / `toleranceWithVendorBetaTerm`. The vendor documents no rounding for its
   `alpha*acc + beta*C` epilogue, and a split-K reduction or a destination seeded with beta * C folds the term
   into the K accumulation as one more summand. So the bound takes `M + |beta C|` over `K + 1` terms through
   `boundFromMagnitude`: `2 gamma_{K+1} (M + |beta C|) + 4u (M + |beta C| + sum|addend|) + MIN_NORMAL`, with
   `|beta C|` in the finite magnitude for ADR-0141's case (3). The separately rounded addend term
   (`4u |beta * C|`) alone is sound only where both sides round beta * C separately. This is ONE implementation
   (INC-6a8e), landing in the same apply as its first callers (the §3w tests). **Option (b), open for the user:** make native compute beta * C outside the vendor GEMM, so every
   backend and type is bit-exact.

10. *Compiled lanes honor the same record* (one admission and one emission, `KernelTemplates.h`
    `admitWidenedMappedCall` / `emitWidenedMappedCall`). A widened operand WIDENs from its own storage into the
    bound compute; the adapter records the view's compute (`WideningAdapter::compute`), and the mapped stage binds
    it. Every widened conversion on a compiled lane is DIRECT: its vendor type IS the bound compute.
    `requireDirectWideningOperand` / `requireDirectWideningResult` throw otherwise, naming the lane, the entry,
    its API revision, the position and the types (ruling (ii), 2026-11-25). The rebinding forms are deleted. The
    census (2026-11-25) found every compiled-lane widened call DIRECT: oneDNN Graph's FLOAT32 contract tuple
    registers ahead of the BF16/HALF tuples `oneDnnIsaHalfTypes` appends; OpenVINO, ACL and NNAPI offer FLOAT32
    only; and no producer rebinds. The non-DIRECT form is unreachable only by that registration order, so a
    reordering surfaces as the throw, never as a silent rebinding. A widened result NARROWs once; the NaN
    passthrough is as in 8.
    Admission uses the lane's own conversion pairs (`conversionRejection`). A storage-epilogue split runs on a
    compiled lane as the contraction-region composition the whole MATMUL route already emits: `contractRegions`
    resolves the bare CONTRACT through the same resolver, then `emitContract` maps the program epilogue on the
    lane's tokens and narrows once. `mappedCall` routes it there.

11. *Invariants.* CALIBRATED_CONTRACT/1 is never widened: its tuple is a quantization, not a storage dtype.
    A static presentation step never comes back widened (no layout region is proven exact). A residual never
    projects as CONTRACT_EPILOGUE/1.

12. *No numerics permissions.* `EpilogueConsumerProfile::relaxedNumerics` had no reader: `admitEpilogue` treats
    every numerics bit as a report fact. It is retired together with both of its writes:
    - oneDNN's (`mkldnnUtils.cpp`, this set);
    - the DSP cuBLASLt fused-epilogue profile's (`MmulHelper.cu`), removed by
      `adc177f3-adc177f3-cublaslt-epilogue-profi`, which applies before or with this set.
    An activation's special-value behaviour (`EPILOGUE_CLAMPED_EXP`) stays a numerics bit the activation states. It
    is served by native fix-ups (d2366c0b's, and the oneDNN exp-family fix-ups), never by a profile permission.

13. *Amendment 3w-A (2026-11-28, adc177f3; user direction, coordinator 30977528 rulings 0f41264a / 999928c6).*
    The user asked: "The lowering for a given delegation backend SHOULD be handling a cast to a valid data type
    for that op's input." Decisions 1-12 cast only exact contractions and an allow-list of four non-contraction
    regions. Every other dtype mismatch declined. 3w-A makes the cast the lowering's job on every delegation and
    compiled-mapped lane. It supersedes decisions 5, 8, 10 (the DIRECT-only rule) and 11 wherever they conflict.

    *13.1 The rule.* Each operand WIDENs once from its storage into native's compute type for that op and call
    (the row's bound compute, `LaneTypes::compute`, ADR-0131's computeType). The vendor op runs at that type.
    Each result NARROWs once into its storage at native's own narrow point. The cast is a conversion inside the
    lowering: it is neither a fallback nor a decline. A multi-op region narrows wherever native narrows. Those
    points are the body's own per-node types. They are not the region boundary.

    *13.2 Proof obligation: what the vendor may compute at.* The WIDEN target is native's computeType. A WIDER
    vendor type W is admitted only for {+, -, x, /, sqrt}, and only when p_W >= 2p + 2. Under that bound,
    computing in W and rounding once to the p-bit target equals the correctly rounded p-bit result (S. A. Figueroa,
    "When is double rounding innocuous?", SIGNUM 1995). f32 (p=24) serves f16 (p=11) and bf16 (p=8). f64 (p=53)
    serves f32. Every other op runs at exactly native's computeType. Native's per-op-family compute, nd4j-native
    host (the reference the CPU delegation lanes are compared to):
    - HALF / BFLOAT16 +, *, /: f32, then one round (`types/float16.h:522-536`, `types/bfloat16.h:282-296`).
      These are the Figueroa-exact ops, so a native-f16 vendor op equals them too.
    - exp, log, sqrt, tanh: `static_cast<T>(f(float))`, one round (`math/platformmath.h:584`, `:594`, `:982`,
      `:1571`, `:1606`, `:1615`). The vendor computes f32 and narrows once.
    - sigmoid: f32 exp, add and divide, narrowed once (`math/templatemath.h:326-332`, stated as a policy).
    - every other family proves its own narrow points with file:line in the per-lane drafts' tables before the
      lane admits it at a wider W. An op whose native form narrows between primitives gets a NARROW + WIDEN at
      each of those points.
    - native on EVERY artifact, CUDA included, is float-evaluate-then-narrow-once. The `SD_NATIVE_HALFS`
      branches (`hexp` / `hsqrt` / `__hadd`: `platformmath.h:582`, `:1559`, `float16.h:502-519`) are dead code:
      that macro is read in 17 places and defined nowhere. The only definition is the differently spelled, unread
      `NATIVE_HALFS` (INC-2bb819b8cb18, a latent hazard owned by that incident's unit; this ADR defines neither
      spelling). A device delegation lane is compared against the same float-then-narrow form.

    *13.3 Where a lane cannot express native's computeType.* There is no decline and no fallback (ADR-0178 Phase
    4(a): lanes accept). The endpoint is one of two:
    - (a) exact emulation in the lane. Examples: soft binary64 where the vendor lacks f64 (MLX and StableHLO
      already do this via `FP64_SOFT_EXACT`), or an integer type held as exact limbs. *Superseded for delegation
      lanes by ADR-0200 Decision 4 (13.5a): (a) is a compiler-lane endpoint only. A delegation lane's existing
      emulator stays only under ADR-0200 Decision 6 invariant 4, until a same-device compiler lane admits every
      cell it served (MLX DOUBLE on apple-m).*
    - (b) a real in-plan split. *Retired by ADR-0201 Decisions 1-2 (13.5a): there is no SUPPLY admission state.
      A cell the lane does not compute natively is `NOT_ADMITTED`, and the resolver routes the slot to the next
      same-device backend or runs it as the native op. Whether a backend can interleave a native slot between two
      compiled islands is a segment-partitioning capability of the GraphBackend, not a verdict. The text below is
      kept as the record of the retired design.* That op runs on native supply between the lane's compiled pieces, and the rest of
      the region still compiles and executes on the lane. There is no whole-segment fallback and no decline. The
      lane's bindTypes answers `RouteVerdict::supply(SUPPLY_PRECISION, ...)` (`RouteVerdict.h:60-66`, `:235`),
      never a DECLINE cause. Two mechanisms realize that answer:
      - on a lane with a native-region mechanism (`LaneTableTraits::nativeRegions`, `KernelLaneTables.h:2867`), the
        supplied op runs as a region inside the lane's own graph, admitted by `nativeRegionAdmission`
        (`RowDispatch.h:2981-2992`; `RowDispatch.cpp:4027-4052`) on a device that computes on host memory. Only
        MLX registers one (`MlxKernelExprLane.cpp:3683-3686`, the lazy `MlxNativeSlotRegion`); on an MLX GPU
        stream the second mechanism applies.
      - on a lane without one (oneDNN Graph; OpenVINO `OpenVinoKernelExprLane.cpp:10426-10429`; ACL
        `AclLaneMetadata.cpp:155-157`; NNAPI `NnapiKernelExprLane.cpp:149-160`), buildSegments cuts the range
        before placement. Between capturable slots it splits wherever no backend admits [start, i]
        (`NativeDynamicShapePlan.cpp:15420-15424`), with the lane-program boundary and its demotion pass
        (`:15403-15417`, `:15689-15720`). The supplied slot runs as its own native slot, and its neighbours form
        lane segments on either side, each compiled by the lane.
      Part of this unit, because it is missing today:
      - the census class. `KernelLaneCoverage.cpp:1556-1558` reports a SUPPLY verdict on a regionless lane as
        DECLINED. It becomes a SPLIT cell (route NATIVE_SPLIT, naming the buildSegments cut), so the AFTER census
        can tell a ratified (b) from a decline.
      - the late-admission guard. A dtype SUPPLY is known when the plan is built (LaneTypes come from the slot
        dtypes), so it must cut the segment there. A segment that admission rejects only after warmup
        (`NativeDynamicShapePlan_segments.cpp:1745-1833`, `markNotFusible`) must never be how a (b) cell runs. The
        model check asserts that every SUPPLY_PRECISION cell is cut at build.
    Every gap in 13.6 names (a) or (b) with its reason. A finding exists only to say why (b) was chosen over (a).
    Ratified 2026-11-28 (5377cbe6):
    - (b): oneDNN DOUBLE and integer compute; ACL DOUBLE; NNAPI INT64 / DOUBLE; OpenVINO DOUBLE arithmetic.
    - ~~(a): ACL INT64 compute as S32 limbs under WRAP.~~ Superseded by 13.5a: ACL INT64 compute is
      `NOT_ADMITTED` on ACL. The resolver offers it to a compiler lane or runs the native op.
    - CALIBRATED_CONTRACT carries code + scale unchanged (13.5 C1).

    *13.4 The conversion rules every lane reproduces* (one per pair, native's):
    - int -> float: `static_cast`, i.e. RNE_T(v) for every carrier. BFLOAT16 rounds to odd through f32 first
      (`ReferenceArithmetic.h:101-110`, `:131-136`; `float16.h:309-311`; `bfloat16.h:138-140`;
      `round_to_odd.h:43-73`). INT64 -> f32 / f16 / bf16 is exact with no limit: the oneDNN byte assembly
      (word pick, 3 chunks, borrow-chain magnitude, TwoSum RNE, round-to-odd for bf16) is that lane's generic
      WIDEN. *Superseded by 13.5a: the assembly is software emulation inside a delegation lane and is cancelled. A
      conversion oneDNN Graph's TypeCast does not perform exactly is `NOT_ADMITTED` on oneDNN Graph.*
    - float -> int: `saturatingFloatToInt` (`types/saturating_cast.h:94-145`, entered via `sd_cast` at
      `:168-183`). NaN -> 0. Otherwise truncate toward zero and clamp to [min Z, max Z], so +-inf saturates.
      HALF / BF16 / FP8 sources widen to f32 exactly first (`:172-176`). The reference lane does the same
      (`ReferenceArithmetic.h:80-94`, `:144-145`).
    - int -> int: `static_cast` (wrap). float -> float narrowing: RNE through the framework type's constructor.
      Anything -> FP8: the FP8 constructor's rounding and saturation (`types/float8.h`; DOUBLE rounds to odd
      through f32 first, `ReferenceArithmetic.h:146-149`).
    - BOOL: 0 / 1 in, `x != 0` out.
    - a widened NaN passthrough keeps decision 8's form: `SELECT(isnan(wide), stored operand, narrowed)`.
    - `conversionRejection` keeps only string <-> numeric. `uncomputableConversion_` is retired as a decline
      source: a vendor conversion that is not native's is fixed inside the lane's conversion module.

    *13.5 Central resolver changes* (census 2026-11-28, coordinator-accepted):
    - C1 (`RowDispatch.cpp:2616-2618`): CONTRACT_LIST/1, CALIBRATED_CONTRACT/1 and variadic regions take the same
      WIDEN/NARROW. "Never widened" is retired. A calibrated operand's code + scale is the contract and is carried
      unchanged. Every other operand and result is cast.
    - C2 (`contractServedByExactWidening`, `KernelLaneTables.h:521-544`): equal compute, accumulator,
      association, rounding and FMA stay required. They are native's computeType for a contraction. Operand
      admission widens from `conversionIsExact` pairs to every storage type, through the lane's generic WIDEN.
    - C3 (`regionExactUnderWidening`, `RegionWideningExactness.cpp:78-146`): retired as a gate. Its NaN passthrough
      stays inside NARROW. 13.2 replaces the allow-list.
    - C4 (`requireDirectWideningOperand` / `Result`, `KernelTemplates.h:5114`, `:5127`; callers `:5177`, `:5186`,
      `:5229`, `:5242`): the rebinding form is implemented with its proof. A vendor type that differs from the
      bound compute is a WIDEN storage -> compute followed by a further exact WIDEN compute -> vendor. It is
      admitted only under 13.2. It never throws on a reachable cell.
    - C5 (`conversionRejection`, `KernelLaneTables.h:1748-1761`): string <-> numeric only (13.4).

    *13.5a Superseded by ADR-0200 Decision 4 and ADR-0201 Decisions 1-2 (user rulings 2026-11-28; coordinator
    30977528, 61816611 and cf228a4a).* A delegation lane (ADR-0200 Decision 4 item 2: oneDNN eager and Graph,
    OpenVINO, ACL, NNAPI, cuDNN, MIOpen, Accelerate, MPS, MLX) carries no software carrier or type emulator. It
    admits a call only when native `DECLARE_TYPES` accepts the call's dtypes and the vendor's canonical op or
    subgraph matcher matches them (ADR-0201 Decision 1 item 2). 13.1's cast stays the lowering's job exactly where
    the vendor's own conversion is native's (13.4); it is never an assembly of other vendor ops. Every other cell is
    `NOT_ADMITTED` (ADR-0201 Decision 2: `RouteOutcome` is `{ADMIT, NOT_ADMITTED}`, and SUPPLY with its six
    `SUPPLY_*` causes is retired). The resolver routes the slot to the next eligible backend on the same device, a
    compiler lane (CPU-MLIR, Triton, Vulkan, ...), or runs it as the native op (ADR-0201 Decision 1 item 3; ADR-0200
    Decision 6 invariant 5). That is routing, never a fallback after start, and never a narrowed `DECLARE_TYPES`.
    On a complete-lowering lane (ADR-0201 Decision 7 item 1) a `NOT_ADMITTED` cell fails the plan closed.
    Consequently:
    - 13.3 (b) and its `RouteVerdict::supply(SUPPLY_PRECISION, ...)` answer are retired. Whether a backend can place
      a native slot between two compiled islands is a segment-partitioning capability of the GraphBackend
      (ADR-0201 Decision 2 item 1), not an admission verdict.
    - 13.6's per-lane software conversion modules are cancelled for delegation lanes: oneDNN Graph's u8 / s8 / s32
      byte views with Dequantize assembly, its Veltkamp / magic-number f32 -> f16 / bf16 NARROW and FP8 assembly;
      ACL's S32 / U32 word pairs and S32-limb INT64; NNAPI's BF16 RNE assembly; OpenVINO's FP8 byte views and
      its inf-repair SELECT. Where 13.6 below names such a module, read the cell as `NOT_ADMITTED`. Where it names
      a vendor's native type (HALF / BF16 compute at f32 under 13.2 through the vendor's own convert), it stands.
    - existing emulators are removed under ADR-0200 Decision 6 invariant 4: only once a same-device compiler
      lane admits every (op, dtype) cell the emulator served, with zero cells moving from ADMIT to uncovered.
    - 13.8's per-lane conversion matrix applies to the conversions a lane admits natively. A `NOT_ADMITTED` cell is
      witnessed by positive AUTO parity with native (ADR-0201 Decision 5), never by a decline assertion.
    - discarded drafts, none applied: oneDNN Graph conversion module r7 (440c009b56) and its witnesses
      (f62e382d5d, 47ed1628b5); the OpenVINO SUPPLY_PRECISION segment cut (23d828d48f); the typed SUPPLY cut
      placement, k13j item 3 (feb703745c). The oneDNN Graph computeTypeDecline -> SUPPLY_PRECISION flip is
      cancelled.

    *13.6 Per-lane conversion modules and gap endpoints* (superseded for delegation lanes by 13.5a; kept as the
    record of each lane's gaps). Each lane has ONE conversion module that implements
    WIDEN and NARROW for every dtype pair: INT8 / UINT8 / INT16 / UINT16 / INT32 / UINT32 / INT64 / UINT64,
    BOOL, FP8 e4m3 / e5m2, HALF, BFLOAT16, FLOAT32 and DOUBLE, over the full signed range. There are no scattered
    forms. A storage type converts at the boundary. The bindTypes storage/compute declines below are all retired:
    - oneDNN Graph (`OneDnnGraphKernelExprLane.cpp`):
      - storage via u8 / s8 / s32 byte views + Dequantize assembly. This fills the 12-type x 2-direction table
        gap (`:5553-5697`) and the storage-only declines in bindTypes (`:490-557`: DOUBLE, INT16, INT64,
        UINT16 / 32 / 64).
      - f32 -> f16 / bf16 NARROW: exact RNE assembled from f32 Add / Mul / Select (Veltkamp split
        t = x(2^k + 1), hi = t - (t - x); a magic-number add for subnormals; Select for overflow and NaN). This
        retires `oneDnnExactWidenLimit` / `oneDnnExactNarrowLimit`, `oneDnnUncomputableConversion`
        (`:5556-5565`) and the same gate in `admitOneDnnRound` / `admitOneDnnStorageRound`. If TypeCast
        mis-converts an exactly representable value, the lane assembles the bytes instead, with the evidence
        recorded. A byte form that fails its own measurement is a bug to fix.
      - computeTypeDecline. HALF / BF16 / FP8 compute: f32 under 13.2. DOUBLE compute: (b). oneDNN Graph has
        only f32 arithmetic, so soft binary64 would need 24-bit-limb f32 arithmetic per op, tens of nodes for an
        add and hundreds for a divide. Integer compute: (b). There is no integer Eltwise, and exact wrap needs
        12-bit limbs for a multiply. Each (b) is recorded with that reason.
    - ACL (`AclLaneMetadata.h:486-537`; `AclLaneMetadata.cpp:51`; `AclKernelExprLane.cpp:731-743`):
      - storage: 8-type gap + NARROW -> INT64 via S32 / U32 word pairs.
      - WIDEN from INT64 -> F32 via the exact assembly (ruling R1). S32 takes the low word (wrap).
      - `aclLaneStorageDomain` / `dataTypeToArmCode` UNKNOWN become boundary conversions.
      - HALF / BF16 / FP8 compute: f32 under 13.2. INT64 compute: (a), S32 limb pairs with carry under
        ConvertPolicy::WRAP. DOUBLE compute: (b). ACL has no f64 arithmetic, and soft binary64 on S32 limbs would
        turn each f64 op into tens to hundreds of ACL kernels, slower than native supply in the same plan.
    - NNAPI (`NnapiLaneMetadata.h:506-576`; `NnapiLaneMetadata.cpp:47-63`; `NnapiKernelExprLane.cpp:704-721`):
      - storage: as for ACL. WIDEN from INT64 via the assembly.
      - NARROW -> BF16: the exact f32 -> bf16 RNE assembly. This retires `nnapiBf16NarrowLimit` and the
        LANE_TABLE_NARROW decline.
      - NNAPI_COMPUTE_TYPE: HALF / BF16 / FP8 compute at f32 under 13.2. INT64 / DOUBLE compute: (b), because
        NNAPI leaves INT32 overflow unspecified, so limb arithmetic cannot be proved exact. NNAPI_STORAGE_TYPE
        becomes a boundary conversion.
    - OpenVINO (`OpenVinoKernelExprLane.cpp:7680-7772`):
      - HALF / BF16 compute without the ISA: f32 under 13.2.
      - ConvertPrecision's +-inf -> +-FLT_MAX clamp (`:7726-7729`) is a vendor defect. The lane's WIDEN / NARROW
        fixes it with `SELECT(isinf(x), +-inf, converted)`, which retires the F32 / BF16 -> DOUBLE decline.
      - DOUBLE arithmetic: (b), because the CPU plugin runs f64 as f32 and the lane has no 8-byte Eltwise (a held
        Convert into DOUBLE stays (a)).
      - FP8 storage (`:7708`): the generic FP8 WIDEN / NARROW over u8 byte views.
    - MLX (`MlxKernelExprLane.cpp:2199-2201`): HALF / BF16 / FP8 compute run at f32 under 13.2 via exact `astype`.
      DOUBLE keeps its soft binary64 (a).
    - StableHLO (`StableHloKernelExprEmitter.cpp:356-382`): an empty `stableHloElementType` becomes a boundary
      conversion through a held exact type. FP8 -> integer (`kStableHloConversionSupport`) becomes FP8 -> f32
      exact, then 13.4's float -> int.

    *13.7 SCALAR_INTEGRAL* is a consumer of 13.6 and has no bespoke path. Its source is an exact INT64 (the
    SHAPE_TABLE word), followed by the lane's generic WIDEN into native's compute. A bound may choose a cheaper
    exact cast. A bound never admits or declines. A dispatch with a source and no SHAPE_TABLE is an invariant
    violation and THROWs (`RowDispatch.h:482-485`). This replaces the held SCALAR_INTEGRAL set (d9ce5fa171,
    5ca33c2711, 4d5bddd8b0, 27be693436, 0ee6c8d711, 23e3d27d27, cdbef1189d, f12bc1edbd, d51db02d2c).

    *13.8 Witnesses* (nd4j-native; ACL / NNAPI are metadata-only on x86):
    - per lane, a dtype x dtype conversion matrix of edge values over the conversions the lane admits natively
      (13.5a), bit-compared to native. Values: 0, -0, +-1,
      +-min / max of each integer type, INT64_MIN, 2^24 +- 1, 2^53 +- 1, the RNE ties, f16 65504 / 65520,
      subnormals, +-inf and NaN. float -> int rows assert 13.4's saturatingFloatToInt; FP8 rows assert the
      constructors' rounding and saturation.
    - real-execution rows in `OneDnnGraphKernelExprLaneParityTest`, `OneDnnHelperParityTest` and
      `DelegationCatalogParityTest`.
    - a model check in `KernelSpecConsistency`: every cell 13.6 lists is admitted or split, and none declines on
      dtype.
    - one (b) row per lane: a DOUBLE (or integer) op mid-region between two ops the lane compiles. The plan audit
      shows the lane compiled the remainder, the native-supplied op ran between those pieces (a SPLIT cell, or an
      MLX NATIVE_REGION), and the outputs are bit-identical to native.
    - the AFTER census: 0 newly declined cells. Retired declines are counted per lane, and each (b) split is
      listed with its reason.

**Consequences.**
- Narrow-float contractions on hosts without the narrow ISA run on the vendor, bit-exact against native up to
  the shared contraction bound, instead of running native.
- Each call copies the widened operands, twice their narrow size. Per-call scratch is released with the call
  (`DelegationScratch`). Caching a widened weight across calls is a later optimization keyed like any other
  value-baked operand; it is not part of this decision.
- On fp16-ISA hosts a biased HALF GEMM loses its fused bias post-op: the bias runs at storage precision after
  the contraction. That is the price of matching native's double rounding.
- The F16 decline in DerivedDelegationHelperParityTest's xw_plus_b case is open work until this lands, not an
  accepted state.

**Validation** (nd4j-native, test-only drafts):
- F16 and BF16 `xw_plus_b` and plain `mmul`, bit-exact against native, with a non-zero bias chosen so single
  and double rounding differ. Example for HALF: x = w = 1 + 2^-10 (K = 1 contribution), giving
  sum = 1 + 2^-9 + 2^-20. With b = 2^-11, native gives round_h(1 + 2^-9 + 2^-11) = 1 + 2^-9 (a tie, ties to
  even), while a single rounding gives 1 + 3*2^-10. BF16 uses the same construction at its 2^-7 ulp. The cases
  must assert that the served boundary is the widening adapter, so a native run cannot pass them.
- The census shows the widened cells as `DERIVED` with their served boundary.
- On nd4j-native AND nd4j-cuda-12.9:
  - F16/BF16 x {xw_plus_b, mmul} x each epilogue member;
  - alpha != 1 with acc = -0; the betaTerm `+0`;
  - beta in {0.5, -1, 1} x C != 0 x {F32, F16 widened, BF16 widened}, plus an in-place C at beta = -1;
  - a mismatched-dtype bias;
  - 2^24 + 1 and the INT64 extremes through the integer read;
  - the NaN-payload passthrough;
  - a residual never projecting as CONTRACT_EPILOGUE/1.
  Operands are chosen so every FLOAT32 intermediate is exact, so every case is bit-exact on both backends. The one
  rounding-sensitive beta * C case is bit-exact where native evaluates beta * C itself (usualGemm: HALF, BFLOAT16).
  Where a vendor GEMM computes it (cuBLAS; the CPU BLAS for FLOAT32 / DOUBLE), it is held to
  `MatmulContractionBound.boundWithVendorBetaTerm` (decision 9).
- On a host with the narrow ISA, the same cases pass through the native-HALF tuple plus the epilogue split.

### 4. Performance is preserved by construction

- **Replay.** C7 makes a derived helper inside a frozen DSP segment reuse its built primitive on every
  replay. Most hand-written oneDNN files rebuild their descriptor on every call, so the derived path is no
  slower and often faster. CUDA vendors (cuDNN, MIOpen) take B5's capture-safe algorithm selection and
  workspace, so they stay inside a captured island.
- **Fusion, op level.** C6 + B6 let a CONTRACT/CONVOLUTION/NORM delegation producer claim the bias/activation/residual
  members its vendor fuses exactly; ADR-0184 removed that claim. Only the two native matmul paths claim a DSP chain's
  downstream members now (cuBLASLt `claimCublasLtEpilogue`, `helpers/cuda/MmulHelper.cu`; the Vulkan GEMM
  `claimVulkanMatmulEpilogue`, `helpers/vulkan/MmulHelper.cpp`), and the elision is written only for members a consumer
  applied (`EPILOGUE_ELIDED_SKIP`). A delegation primitive applies only its own region's epilogue
  (`CONTRACT_EPILOGUE/1`), and vendor fusion across ops is a per-backend lowering rule over consecutive listed ops.
- **Fusion, graph level.** B7: oneDNN Graph, OpenVINO, ACL and NNAPI lanes partition whole segments by
  resolving the same B2 rows. A row added to the table therefore grows eager coverage and graph-partition
  coverage at once.
- **Exactness.** B9 + C2: approximate vendor math is admitted only under the central permission. Native is
  the ground truth, so a declined call loses only speed and never gives a wrong answer.

### 5. Gaps to close before full deletion

| Gap | Blocks |
|---|---|
| G1 NORM wired into C1, with C5's pre-call softmax domain admission (`delegationDomainRejection`) and its constant-output fill. CLOSED | NORM rows on oneDNN, cuDNN, MIOpen and ACL; Accelerate has none after ADR-0184 (2026-11-19) |
| G2 ELEMENTWISE_BINARY gradient classifier. CLOSED (`activationGradientMapping`). The rows are the gradients whose vendor kernel is one backward call (ADR-0184, 2026-11-19): oneDNN relu_bp, relu6_bp, hardtanh_bp, lrelu_bp, softplus_bp, hardsigmoid_bp and elu_bp (`onednnOps.cpp`), and elu_bp on cuDNN (`cudnnOps.cu`) and MIOpen (`miopenOps.cpp`). Accelerate has none (§3m) and selu_bp has none on any vendor | nothing: every other `*_bp` activation runs natively |
| G3 CONVOLUTION/1 mappings. The region already carries every direction (the `_BP` expansions plus the gradient/weight-gradient/bias-gradient roles); the blocker was `windowRegionMapping` pinning a conv's accumulator to UNKNOWN, so no conv mapping could resolve. Fixed 2026-10-30, with the empty epilogue now constrained. Remaining: per-backend conv rows | every conv `_bp` and conv forward file |
| G4 Epilogue claim C6. CLOSED by removal (ADR-0184, 2026-11-19): a delegation primitive applies only its own region's epilogue, and only a `CONTRACT_EPILOGUE/1` row carries `DelegatedOp::epilogue` (`regionEpilogueRejection`, `requireRegionEpilogueApplied`, `DelegationBackend.cpp`). No oneDNN/cuDNN/MIOpen/MPS/ACL matmul or conv row claims a downstream chain member; the elision is written only for members a consumer applied (`EPILOGUE_ELIDED_SKIP`), and the only consumers are cuBLASLt (`claimCublasLtEpilogue`, `helpers/cuda/MmulHelper.cu`) and the Vulkan GEMM (`claimVulkanMatmulEpilogue`, `helpers/vulkan/MmulHelper.cpp`). `DspMatmulEpilogueFusionParityTest` asserts that no chain member is elided on a CPU backend, and `DspConvolutionEpilogueFusionParityTest` and `DspNormEpilogueFusionParityTest` assert none on any backend | nothing: the chain's bias/activation/residual members run as their own listed ops |
| G5 Multi-region / multi-output projection. sconv2d has no delegated row on any vendor (§3j, superseded by ADR-0184, 2026-11-19): it is a depthwise stage then a pointwise stage, two vendor calls for one op, so `platform/cudnn/sconv2d.cu` is deleted (2026-10-30) and the op runs the native body (`cudnnUtils.h`: "No sconv2d helper"). The compiled lanes stage its two MAC loops through plan-owned scratch (`dispatchSeparableConvolutionParts`, consumed by `dispatchStages` in `RowDispatchStages.cpp`). batched_gemm CLOSED 2026-10-30: the operand-list contraction projects as **CONTRACT_LIST/1**, the CONTRACT family's list form (`projectContractListRegion`, RowDispatch.cpp). Region inputs are p lefts, then p rights, then alpha and beta; outputs 0..p-1; both sides variadic. Attributes are `transpose`, `contraction_order`, `extent {p, M, K, N}`, `contract_list {p, 2p, 2p+1}`, `value_baked_inputs {2p, 2p+1}` (alpha/beta are host-read), and `value_stable_inputs` when the plan keys them. One bare TILED_DOT `ContractSignature` covers every pair, and the resolver checks it against each pair's boundary. It is a distinct semantic, not CONTRACT/1, because CONTRACT/1 is exactly two operands and one result and its call is offered a MATMUL epilogue chain (`EpilogueProducer::MATMUL`), which a CONTRACT_LIST/1 call with p results never is (`ContractRegion.h`). Shared pieces (ContractRegion.h): `contractListMapping`, `decodeContractListRegion`, `contractListScalar`/`contractListScalarsReason`. The -1 output arity is `matmulOperandListPairs(width)`, keyed on `MatmulArgSpec::operandLists` in `argumentVariadicArity`. oneDNN, Accelerate and MPS are converted. Catalog-rule audit (2026-10-30): batched_gemm has exactly one catalog row, the central KernelSpecOpTable `{batched_gemm, MATMUL, 4, GEMM}` with `matmulArgs.operandLists`. No backend-only row exists, and no Triton, Vulkan, CPU-MLIR or OpenVINO source names it. No lowering lane admits it: the shared MATMUL admission (RowDispatchTemplates.h, `case RowProgramKind::MATMUL`) returns `matmulAddressing.reason`, which describeMatmul sets for every operand-list row. The reference harness records that stage-0 decline. Native covers it on CPU (helpers/cpu/batched_gemm.cpp) and CUDA (helpers/cuda/batched_gemm.cu). `VulkanKernelEmitterStrictReplayTest`'s single-pair batched_gemm cases expect a Vulkan dispatch that this admission refuses. The proposed fix (not done) is a central per-pair stage expansion: p MATMUL stages, each pair a plain rank-2 GEMM with its own addressing and alpha/beta scalars. That would serve every lowering lane at once; a backend-only emitter is not the fix | moments, batched_gemm lowering (per-pair stage expansion) |
| G6 LAYOUT/* variadic operands CLOSED for oneDNN (Section 3e-2): `ProgramApiMapping.variadicOperands`/`.variadicResults` (`KernelTemplates.h`) + a matching branch in `resolveProgramRegionMapping`'s `project()` + `DispatchProgramMetadata.variadicInputs`/`.variadicOutputs` in the shared dispatch tail -- a per-call-varying arity binds every actual operand/result in call order instead of a registered literal permutation. Also fixed, same pass: `dispatchProgramMetadata` had NO `LAYOUT/1` case at all (3e's own rows were dead at runtime before this), and 3e's `input_storage_0` constraint shape mismatched the actual region attribute (both latent bugs, neither caught by `check_syntax`). oneDNN's `reorder_concat`/`reorder_split`/`reorder_split_v`/`reorder_unstack` rows register `DERIVED` now that `concat.cpp`/`split.cpp` are deleted. Cross-validated the same session by delegationCore1's independent DENSE_RECURRENCE/1 projection (§3b-E), which also sets `variadicInputs`/`variadicOutputs` for lstmLayer/gru's optional operands -- two independent consumers, same mechanism, no field-name collision. INDEX_READ's variadic question is untouched (no contract exists yet, G-row unchanged below) | ACL 22 (20 LAYOUT incl. CONCAT/SPLIT/STACK/UNSTACK -- still HAND_WRITTEN, migration tracked separately from oneDNN's), Accelerate 4, INDEX_READ/1 (no builder, no contract, ACL-only, still fully open) |
| G7 ATTENTION/1, DENSE_RECURRENCE/1, CTC_LOSS/1 | ATTENTION/1 landed 2026-10-30 (§3t, ATTENTION/1): projection, oneDNN SDPA rows, dot_product_attention_v2 composition; oneDNN sdpa.cpp/flash_attention.cpp deleted. **ADR-0184 (2026-11-19) removed every oneDNN consumer of it**: the eager SDPA rows, the dot_product_attention_v2 composition and the oneDNN Graph lane's own ATTENTION row (a native-code GQA / bias / causal graph build) are gone, because oneDNN has no attention operation (its Graph API fuses SDPA only as a pattern over listed ops, now the lane's SDPA lowering rule). Remaining: a cuDNN row (needs cudnn_frontend). MPS has no attention row (the helper was several MPSGraph nodes for one op). oneDNN lstm/gru, cuDNN rnn. DENSE_RECURRENCE/1's central projection (classification + `dispatchProgramMetadata` case + `DenseRecurrenceRegionMapping`) landed 2026-10-30 (§3b-E); vendor rows (cuDNN/oneDNN/MIOpen) and parity tests remain. CTC/1's contract landed (§3p); no vendor serves it (ADR-0184, 2026-11-19): cuDNN's row needed a native softmax completion over the vendor's loss and gradient and is retired, and MIOpen CTC has no admissible row (host label arrays, and the same softmax) |
| G8 LINALG/1, and the sort region (projected as ORDER/1 from the shared `OrderContract`, `OrderRegionMapping.h`). LINALG/1's contract, RowDispatch kind/projection and `LinalgRegionMapping` landed (§3p). A vendor row exists only where the op is one vendor routine per matrix (ADR-0184, 2026-11-19): `lu`, `cholesky` and `svd` on cuSOLVER (`cusolverOps.cu`) and on Accelerate (`accelerateLinalgRows`); `qr`, `solve`, `matrix_inverse` and `matrix_determinant` have no vendor row and run natively on every backend. Remaining: rocSOLVER (no CMake linkage or HIP bridge), and the CUDA `lu` op's host `luNN_` path replaced by region-fed getrf. Accelerate `legacy_sort` is the whole-buffer ORDER/1 row `accelerate.order` (`addOrderRows`, `AccelerateSortPrimitive`) | the cuSOLVER calls inside helpers/cuda/lup.cu and svd.cu |
| G9 Standalone activation vocabulary (SELU, softplus, hard sigmoid, softsign, thresholded relu, erf) forward and backward. Settled op by op: a vendor row exists only where the vendor has one kernel for the op (ADR-0184, 2026-11-19). oneDNN has the softplus (FLOAT32/BFLOAT16/HALF forward, softplus_bp FLOAT32), hard sigmoid and elu rows and the VML-backed erf/erfc rows (`onednnOps.cpp`, `HAVE_MKL_VML`); selu has no matching dnnl algorithm, and thresholdedrelu differs from native at every element at or below theta (`mkldnn/thresholdedrelu.cpp`). ACL has the softplus row (`acl_activation_softplus`) and no hard sigmoid (two NEActivationLayer calls) or thresholded relu (a comparison, then a select) row (`aclOps.cpp`). Accelerate has no selu, softplus, hard sigmoid or softsign row (each was a vForce or vDSP chain finished by a native loop). cuDNN, MIOpen and MPS have no row for any of the six | nothing: each op above without a row runs natively |
| G10 xw_plus_b fold beyond `contract_presentation`. CLOSED for the forward op: oneDNN (the derived CONTRACT_EPILOGUE/1 row; `mkldnn/xw_plus_b.cpp` holds only a comment) and ACL (`xw_plus_b.cpp` deleted; `AclGemmPrimitive` runs the rank>2 and transposed-weight cases) serve it through the region's own epilogue, and no other backend registers an xw_plus_b row. `xw_plus_b_bp` has no row on any vendor: two contractions plus a REDUCE_SUM are several vendor calls for one op (ADR-0184, 2026-11-19) | nothing: native runs every call a row does not admit |
| G11 Eager identity / logical NOT idioms, and a VIEW/* path from eager dispatch | ACL copy/identity/logical_not (no central region reaches them) |
| G12 CLOSED (Section 3i): no documented MPSGraph IEEE-NaN guarantee or fast-math-disable knob exists for `mps_conv.mm`'s convolution; real PyTorch MPS precedent (fast-math env var, confirmed conv NaN-from-finite bugs, a recurrence as recent as Oct 2026) corroborates the risk is live, not theoretical, so the finite check is not dropped. The device-side PROOF mechanism (`mpsAllFiniteFlag`/`mpsFlagSet`) and the native fallback are removed; the host-side `vendorOperandsAllFinite({input, weights})` result now feeds `vendorPickAdmittedForFiniteInputs(kMpsConv2dPickContract, ...)` directly in `capability()` (same shared helper Accelerate's `maximum`/`minimum` use). Needs a Mac to verify | MPS conv2d row (closed, unverified on Mac) |
| G13 oneDNN eltwise primitive was FLOAT32-only | Closed: the hand files are deleted, and `kOnednnActivationTable` (`mkldnnUtils.cpp`) admits FLOAT32, BFLOAT16 and HALF forward for CLAMP, ELU, SOFTPLUS and HARD_SIGMOID, and backward for ELU and HARD_SIGMOID (ISA-gated by `wideStorageOk()`); TANH has no standalone row (`tanh.cpp`) |
| G15 Vendor window-dilation migration to the new explicit `WindowRegionTuple::dilation` field (RowDispatch.h, 2026-10-30). ACL's `depthwise_conv2d`/`deconv2d` (rank-0 CONVOLUTION/1 tuples) and MIOpen's `MAX_POOL`/`MAX_POOL_BP` (rank-0 POOL/1 tuples) still rely solely on their own hand `capability()` to decline a non-unit dilation call; the central `unit_dilation` mechanism exists but these four tuples have not yet set `.dilation = WindowDilation::UNIT` | ACL depthwise/deconv, MIOpen pooling (`aclOps.cpp`, `miopenOps.cpp`) |
| G16 REDUCE pre-map (ABS/SQUARE) + SQRT finalize, and INDEX REDUCE (ARGMAX/ARGMIN), as declarative builders (`reducePreMapRegionMapping`, `indexReduceRegionMapping`, RowDispatch.h). `reducePreMapRegionMapping` has real callers -- cuDNN `reduce_tensor_norm1`/`reduce_tensor_norm2` (replacing the deleted `reduce_norms.cu` hand file) and a `reduce_tensor_norm_max` row (MAX monoid + ABS premap -> `CUDNN_REDUCE_TENSOR_AMAX`, no prior hand file existed for this op on cuDNN at all), plus Accelerate `cblas_asum`/`cblas_nrm2` rows for norm1/norm2 (`accelerateOps.cpp`/`acceleratePrimitives.cpp`). `indexReduceRegionMapping` (§3n) has callers on cuDNN, MIOpen, ACL and Accelerate. The output index dtype is the core's translation (`denseAs(<vendor index type>)`), and ACL `argmax.cpp`/`argmin.cpp` and Accelerate's argmax/argmin hand pairs are deleted. cuDNN/MIOpen decline (tie/NaN UNPROVEN) pending the measured receipt §3n defines | cuDNN/MIOpen admission waits on the §3n probe's verdict on real hardware; Accelerate `reduce_norm_max` has no row (ADR-0184, 2026-11-19: `cblas_i?amax` returns an index and documents no NaN rule, so max(abs(x)) needs a native read and scan, `comparison.cpp`) and runs natively |
| G17 NORM/1 LRN and L2_NORMALIZE kinds (`NormRegionKind::LRN`/`L2_NORMALIZE`, NormRegion.h). L2_NORMALIZE CLOSED: `NormExpansion::L2_NORMALIZE` + `KernelSpecPilots.cpp`'s `l2_normalize` row + `classifyNormRegionKind`'s case are all wired end to end; `NormRegionKind::L2_NORMALIZE` is reachable. LRN (`NormRegionKind::LOCAL_RESPONSE`) CLOSED, per an explicit safety ruling: the full-channel-extent tail is NOT safe for a sliding window (sums over 2*depth_radius+1 channels, edge-clamped, never the full channel axis), so `NormRegion.cpp`'s new `projectLocalResponseRegion` branches BEFORE `projectNormRegion`'s kind-independent `resolveReduceBlock`/`hasVariancePass` tail entirely, projecting its own geometry from the pre-existing `NormContract::args` (`NormArguments`, `NormArgConvention::LRN_WINDOW`) as `lrn_window`/`lrn_params`/`lrn_alpha_times_window` attributes (the last one centrally normalizes cuDNN/MIOpen/oneDNN's divide-by-window-width alpha convention against native's undivided one, computed exactly once). `classifyNormRegionKind`'s `NormExpansion::LRN` case now resolves to `LOCAL_RESPONSE` (no longer declines); a new `lrnRegionMapping` builder (NormRegion.h/.cpp, mirroring but NOT reusing `normRegionMapping` -- LOCAL_RESPONSE's attribute set has none of `row`/`prologue`/`hidden_output`/`params`/`param_storage`/`epsilon`/`association`/`row_block`/variance/softmax-policy that the general builder assumes) and a `decodeNormRegion` LOCAL_RESPONSE branch (new `NormRegion` fields `lrnDepthBefore`/`lrnDepthAfter`/`lrnBias`/`lrnAlpha`/`lrnBeta`/`lrnAlphaTimesWindow`, returned before the general `row`-pair check LOCAL_RESPONSE would otherwise always fail) complete the central side. Vendor rows added: oneDNN `OneDnnLrnPrimitive` (`onednnPrimitives.h`/`.cpp`, `dnnl::lrn_forward` across_channels, FLOAT32 only, registered in `onednnOps.cpp`'s `normMappings()`/dispatch loop) and cuDNN `CudnnLrnPrimitive` (`cudnnPrimitives.h`/`.cu`, `cudnnLRNCrossChannelForward`, FLOAT32/DOUBLE, `cudnnOps.cu`'s new `cudnnLrnRows()`), both forward-only (backward stays native: cuDNN's backward needs the SAME forward call's own output, which the region contract has no slot for; oneDNN's eager hand file already proved there is no asymmetric-window oneDNN form either) and both declining the asymmetric-window case (`depthAfter != depthBefore`) exactly like their pre-existing eager `PLATFORM_CHECK`/`PLATFORM_IMPL` hand files (`mkldnn/lrn.cpp`, `cudnn/lrn.cu`) already did -- those hand files are UNCHANGED and stay in place for eager (non-DSP) execution; the new primitives only serve a DSP-compiled plan. **Caught and fixed in the same pass (two separate reachability bugs, neither catchable by check_syntax)**:
(1) adding `KernelSpecPilots.cpp`'s `require(KernelSpecBuilder("lrn")...normExpansion(NormExpansion::LRN)...)` row left a pre-existing bare `{"lrn", NORMALIZATION, 0}` row in `KernelSpecOpTable.cpp`'s unconditional `for (const auto& row : rows) require(categoryRow(row).registerSpec(&err));` loop (no skip-if-already-registered check exists), which would have double-registered "lrn" -- removed the op-table row, matching every other norm-expansion op (softmax/layer_norm/rms_norm/l2_normalize), none of which are in that table either.
(2) FAR more serious: `NormContract.cpp`'s `normProgramOf`'s `case NormExpansion::LRN:` (added in an earlier "inert decode" pass, before the safety ruling above) unconditionally set `program.error` and returned -- that was the deliberate pre-ruling decline. `RowDispatchSelect.cpp:389-390` (`d.normProgram = normProgramOf(...); if (!d.normProgram.ok()) return decline(...)`) and `projectNormRegion`'s own `if (!program.ok())` check (NormRegion.cpp:182) BOTH gate on `NormProgram::ok()` (error-empty) before `classifyNormRegionKind`/`projectLocalResponseRegion` is ever reached. Left unfixed, every LOCAL_RESPONSE row would have been silently declined at the `normProgramOf` gate, two call frames before `projectLocalResponseRegion`'s own branch -- the entire LRN feature would compile cleanly and never execute. Fixed by returning the default-constructed (empty-error) `program` for `NormExpansion::LRN` instead of setting an error: `NormProgram::ok()` only requires `error.empty()`, never a non-empty `passes` vector, and `projectLocalResponseRegion` never reads `d.normProgram` at all, so an empty-but-ok program is exactly right.
ACL's `lrn` row (`AclLrnPrimitive`, `aclPrimitives.cpp`) and the parity tests (depth_radius 1/2/5, non-multiple channel counts, fp32; `DerivedDelegationHelperParityTest`'s `lrnSymmetricCases`/`oneDnnLrnDeclinesWithoutPermission`/`oneDnnLrnRunsWithinBoundWhenPermitted`/`oneDnnLrnAsymmetricWindowDeclinesEvenWithPermission`) are both written; ACL's row is UNVERIFIED-ON-HOST (no ARM build on this host) | ACL `lrn` (written, unverified on ARM hardware) |
| G18 CLOSED. `rsqrt` and `cube` are reported as `ExprOp::POW` with `exponent` set (`RowDispatch.cpp`'s `integerPowMultiplySteps`), rather than reusing `classifyUnaryMathDispatch`'s `unary_op` attribute, since square/cube/reciprocal/rsqrt all collide on that bare `DIV`/`MUL` value; `logical_not` (bare `ExprOp::NOT`) is a `classifyUnaryMathDispatch` addition with no such collision. `axpy` (`ADD(MUL(const,x),y)`), `prelu` (`SELECT(CMP_LT(x,0),MUL(alpha,x),x)`) and `squaredsubtract`/`SQUARED_DIFFERENCE` are named idiom branches in `classifyBinaryIdiomBody` (`ElementwiseBinaryRegion.cpp`), parallel to `classifyBinaryElementwiseBody`. `where`/TERNARY_SELECT/1 has its own region (`TernarySelectRegion.h`, §3o above), with its condition operand's BOOL/i8 storage reusing `kspecRawTruthDataType` (`KernelExprMlirEmitter.h`). The vendor rows that consume these idioms after ADR-0184 (2026-11-19) are ACL `acl_prelu` and `acl_squared_difference` (`AclIdiomPrimitive`) and `acl_select` (`AclSelectPrimitive`), Accelerate `cblas_axpy` (`addAxpyRows`, `AccelerateAxpyPrimitive`) and oneDNN `binary_select` (`OneDnnSelectPrimitive`, `onednnPrimitives.cpp`). oneDNN axpy, prelu and squared_difference have no row (each is several dnnl primitives chained, `onednnOps.cpp`), and Accelerate has no `where` row (`accelerate/select.cpp` holds only the comment). **G18 part 3 (2026-10-31) also closed**: generic runtime-beta Swish is the central, parameterized `EpilogueActivation::SWISH` (a `KernelExprMath` composition of `MUL` and `SIGMOID` -- `swish(x, beta)` in `KernelExpr.h`, no new `ExprOp`), with one native row each on `AclActivationPrimitive` (ACL's own `SWISH` `ActivationFunction` enumerator, runtime `a=activationAlpha`), `OneDnnEltwisePrimitive` (`eltwise_swish`, `VendorActivationParamRule::ALPHA`) and `cudnnPrimitives.cu`'s `activationSwishCUDNN` (explicit beta via `cudnnSetActivationDescriptorSwishBeta`). ACL additionally gained `bias_add` (`acl_biasadd`, `binaryElementwiseMapping` FULL/BROADCAST over the existing ADD instance) and `where` (`acl_select`, the new `AclSelectPrimitive` over `TernarySelectRegion.h`'s FULL/FULL/FULL mapping). A `hardsigmoid` row (`runArmBoundedAffineActivation`: LINEAR then LU_BOUNDED_RELU) was part of this pass and is removed by ADR-0184: ACL has no HARD_SIGMOID enumerator, so the op would be two vendor calls, and `hardsigmoid` runs natively (`aclOps.cpp`). None of these rows needed the sealed KernelExpr lane's live `graph::Context` after all | per-vendor idiom row coverage tracked in the authoritative census above |
| G19 CLOSED (Section 3g) for cuDNN and MIOpen, both directions, spatial rank 2; cuDNN additionally closed at rank 3 (per the authoritative census above: `deconv3d`/`deconv3d_bp` CONVERTED). Depthwise and deconv both reuse the SAME `CudnnConvolutionPrimitive`/`MiopenConvolutionPrimitive` + `windowPadAdapter()`/`denseWeights()` adapters as plain conv; deconv needed a cuDNN backward-data-as-forward / MIOpen BackwardNd-with-aliased-roles trick (no native deconv primitive on either vendor) in `runDeconvForward`/`runDeconvBackward` (cuDNN) and `runMiopenDeconvForward`/`runMiopenDeconvBackward` (MIOpen). `CudnnDerivedDelegationParityTest` covers depthwise multiplier>1, deconv, dilation 1/2, NCHW/NHWC, both directions, rank 2 and rank 3; also deleted MIOpen `conv2d.cpp`/`conv3d.cpp` (plain conv, not depthwise/deconv) so the pre-existing central `miopenConvolutionRows()` registers at all (was previously shadowed). Remaining: MIOpen rank 3, grouped deconv (not attempted). oneDNN's own tuples (Section 3c) and ARM Compute's equivalents (`aclOps.cpp` ~451, ~465) remain the reference implementations this cross-checked against | cuDNN depthwise/deconv (closed, rank 2+3), MIOpen depthwise/deconv (closed, rank 2, unverified on-host; rank 3 open) |
| G20 Shared asymmetric-pad `OperandAdapter`. PARTIALLY CLOSED (Section 3f): `kernelspec::windowPadAdapter()` now bakes the asymmetric-SAME trailing-pad remainder centrally for both cuDNN and MIOpen conv rows (narrowing, not eliminating, their symmetric-padding declines to the CAUSAL-shaped case only). The `MiopenConvolutionPrimitive::epilogueProfile()`/`runWithEpilogue()` pair this row once tracked, which routed MIOpen conv fusion through `admitEpilogue`, is removed by ADR-0184 (2026-11-19): a MIOpen conv row applies no epilogue and declines a forward call that carries a bias (`MiopenConvolutionPrimitive::capability`, `miopenPrimitives.cpp`). MIOpen CAUSAL: the CAUSAL front deficit (padsBegin > padsEnd) now goes through the same adapter into a zero-padded scratch copy (`miopenOps.cpp` file header, `miopenPrimitives.cpp`'s padding block), and MIOpen's `conv2d.cpp`/`conv3d.cpp` and their `miopenCausalPrePad` helper are deleted. STILL OPEN: ACL's own hand weight-permute code (`aclPrimitives.cpp` ~1285-1299) and MPS's hand repack (`mps_conv.mm`) have NOT been migrated to the new shared `denseWeights()` adapter (no ACL/MPS build on this host to verify the migration; see Section 3f's MPS note) | MIOpen `conv2d.cpp`/`conv3d.cpp` (deleted; CAUSAL through the pad adapter, closed), cuDNN/MIOpen asymmetric-SAME coverage (closed), ACL/MPS weight-layout migration (open) |
| G21 `NormRegionKind::LOG_SOFTMAX_BP`'s `NORM/1` operand order. CLOSED (Section 3f): confirmed via `NormRegion.cpp`'s own `LOG_SOFTMAX_BP` special case (caps operands at `[x(unused), gradO]`, since `NormContract.cpp`'s `logSoftmaxBpProgram()` recomputes softmax internally) plus the `miopen.h` header citation for `miopenSoftmaxForward_V2`/`miopenSoftmaxBackward_V2`'s exact parameter order. `miopen/softmax.cpp` deleted; the row lives in `miopenOps.cpp`/`miopenPrimitives.cpp`/`.h` | MIOpen `log_softmax_bp` (closed) |
| G22 Accumulator-type policy consolidation. CLOSED: a concept review found the "widen storage to its accumulator type" decision duplicated inline across contracts as three distinct, named rules (no fourth variant found). Added `FloatAccumulatorPolicy` (`WIDEN_HALF_BF16`, `DOUBLE_OR_FLOAT32`, `INTEGER_PROMOTING`) and `floatAccumulatorOf(storage, policy)` next to `gemmAccumulator` (`MatmulContract.h`/`.cpp`), and routed every named site through it with no behaviour change (each policy reproduces its site's original expression bit-for-bit, verified by reading all 16 call-site statements across 11 files before touching any of them): `WIDEN_HALF_BF16` -- `EinsumTemplates.h`'s `einsumAccumulatorType`, `ConvolutionContract.cpp`'s im2col/col2im column-program accumulator, `RecurrentScanContract.cpp`'s `recurrentScanComputeType`, `ReduceContract.cpp`'s `aggregate` lambda (shared by the plain reduction accumulator AND an index reduction's search-value accumulator); `DOUBLE_OR_FLOAT32` -- `OptimizerUpdaterContract.h`'s `optimizerUpdaterComputeType`, `NormContract.cpp`'s normalization-family accumulator, `AttentionContract.cpp` + `AttentionBpStageHooks.h` (forward and backward, two sites) attention accumulator, `TokenSamplerContract.cpp`'s sampler and filter `accType` (two sites), `RowDispatchSelect.cpp`'s optimizer-updater lane bind, `RowDispatch.cpp`'s `DTYPE_LIMIT`/`ARITHMETIC_SEQUENCE` floating-output sub-decision (two sites, each nested inside a larger ternary whose non-float branch was left untouched); `INTEGER_PROMOTING` -- `ScatterUpdateTemplates.h`'s `scatterUpdateComputeType` (the only site with integer-specific cases: BOOL/narrow-int promotes to INT32, INT32/UINT32/INT64/UINT64 pass through). No cross-site inconsistency within the same op family was found (attention forward/backward and sampler/filter are each internally consistent; the `WIDEN_HALF_BF16` sites belong to four unrelated op families, so there is no same-family pair to compare), so nothing was flagged rather than silently resolved. The index reduction's own per-result output dtype (ARGMAX/ARGMIN writing a dtype different from its input) was checked in the same pass and found to be a SEPARATE, already-correct mechanism: `ReduceContract.cpp`'s `describeReduceContractCore` validates `c.outputType == declaredIndexOutputType` independently of the `WIDEN_HALF_BF16` search-value accumulator the index reduction also uses -- a doc comment now states that distinction explicitly on both the `FloatAccumulatorPolicy::WIDEN_HALF_BF16` enumerator and the `aggregate` lambda so a future reader does not conflate the two. `check_syntax` (cpu) launched for all 14 touched files, result pending. This closes the accumulator-policy part of the original "index-reduce" item; G16's vendor-wiring gap (no `VendorPrimitive` yet supports a differing output dtype) is unrelated and still open | none remaining for the policy consolidation itself; G16 (vendor index-reduce primitives) and G18 (ELEMENTWISE_BINARY/TERNARY_SELECT idioms) remain open, separately scoped, undertakings |

**Build-lane gap found and closed:** `tools/agent-workflow/native_build.sh`
originally only accepted `cpu|cuda|vulkan`; its `cuda` case had no cuDNN-enabling flag, so it
configured `HAVE_CUDNN=OFF` and could not compile (or test) any `platform/cudnn` file, including
the SILU row added in Section 3d. `native_build.sh`/`workflow_common.sh`/`run_test_batch.sh` gained `cuda-cudnn` and
`zluda-miopen` CHIP cases (classifier-distinct artifacts, `-Dlibnd4j.helper=cudnn`/MIOpen's
equivalent, the same Triton/chip/compiler-cache contract as plain `cuda`), and
`check_syntax.py`'s existing `cuda-cudnn`/`zluda-miopen` compile databases are now reachable
through the same tooling used for every other backend. `zluda-miopen`'s `HAVE_MIOPEN` detection
was separately fixed by `delegationCore1` in `ZludaConfiguration.cmake` (ROCm path + static
`libhsakmt.a` defaults). As of this round, `cuda-cudnn`'s native build still has not linked
successfully end to end (an unrelated `decodeWindowPoolKind` undefined-symbol link failure from
another in-flight worker's uncommitted change, not this ADR's own work), so a real GPU test run
for any cuDNN change in this ADR remains pending that build.

### 6. Deletion order

Deletion is correctness-safe once a backend's executors exist: an op with no mapping row runs native. The
only cost is acceleration until the row lands. Each step deletes **every** file of a family on **every**
backend at once:

1. G1 → delete NORM files on oneDNN, cuDNN, MIOpen, ACL, Accelerate.
2. G2 → delete every activation `_bp` file; with ELEMENTWISE_BINARY tables, delete ACL/Accelerate/cuDNN
   arithmetic, compare and logical files and oneDNN Pow/prelu/axpy/mergeadd; delete oneDNN comparison
   (dead) now. Pow keeps domain-admitted rows (`exponentDomainRejection`, `repeatedProductDomainRejection`);
   prelu, axpy and mergeadd leave no oneDNN row under ADR-0184 (each was several dnnl primitives for one op)
   and run natively.
3. G3 → delete conv/pool files (forward + bp) on all six backends; with G4 closed by removal (a matmul/conv
   row applies only its own region's epilogue, `CONTRACT_EPILOGUE/1`), delete CONTRACT files.
4. G6 → delete LAYOUT/INDEX_READ files (mostly ACL).
5. G7/G8 → delete the attention, recurrence, CTC, linalg and sort files.

**Progress (2026-10-30).** Step 1 (NORM) and the oneDNN half of step 2 are in one batch:
- NORM/1 is wired into `dispatchProgramMetadata`, and `DerivedDelegationHelper` runs the
  completion registry once, after an OK vendor call. ADR-0184 (2026-11-19) cut that registry to one entry,
  `constant_outputs` (`completeConstantOutputs`, `DelegationCompletion.cpp`), which zero-fills an output the region
  defines as constant; no completion repairs a vendor result.
- The five per-kind mapping builders were replaced by one `normRegionMapping`. It binds every
  operand and result, consumes exactly the attributes the projection emits, and carries the softmax row policy
  (`softmax_policy`) into the resolved call, where `delegationDomainRejection` declines a call holding a row the
  vendor softmax computes differently, before the vendor runs.
- The batchnorm_bp moment completion recorded at this point is removed: oneDNN has no batchnorm_bp row
  (`normMappings`, `onednnOps.cpp`), because the vendor alone does not return the op's input gradient and no native
  code completes a vendor result, so batchnorm_bp runs natively.
- oneDNN's norm rows (`normMappings`, `onednnOps.cpp`) serve softmax, log_softmax, softmax_bp and batchnorm
  (2/4 params), plus LRN and lrn_bp (FLOAT32).
  `softmax.cpp`, `log_softmax.cpp`, `layer_norm.cpp`, `batchnorm.cpp` and the dead
  `eltwise_comparison.cpp` are deleted.
- In flight in the same batch:
  - cuDNN/MIOpen: softmax deleted, batchnorm derived.
  - ACL: NORM tables. Accelerate has no NORM row after ADR-0184 (its layer_norm, layer_norm_bp and batchnorm
    bodies were several vDSP calls per row), so those ops run natively.
  - The ELEMENTWISE_BINARY gradient classifier (G2), with oneDNN's activation family moved to
    the table and its files deleted.

**Progress (2026-10-30, continued).**
- Every backend now registers through the composed builder: oneDNN (`onednnOps.cpp`), cuDNN/MIOpen
  (`cudnnOps.cu`, `miopenOps.cpp`), ACL (`aclOps.cpp`) and Accelerate/MPS. G2 has landed.
- The eager contract is central and covers three cases:
  - transposed operands;
  - the batch-shared and folded presentations (`contract_presentation`), which closes the oneDNN matmul gap
    left by deleting `matmul.cpp`;
  - region-owned epilogues (`eagerContractEpilogueMappings`).
- G9 is in flight.
- C7 artifact reuse:
  - `DelegationArtifactCache` was a plain member of process-wide primitives, so concurrent plans raced on its map.
    Its entries now live in thread-local storage keyed by the cache instance, so there is no lock on the hot path.
  - It takes a key suffix for state the call fingerprint does not carry: the attached epilogue and the residual
    strides.
  - oneDNN matmul, softmax (forward/backward), batch normalization (forward/backward) and pooling
    (forward/backward) now cache their primitive descriptors and primitives.
  - Pooling's geometry comes straight from the window region (`poolGeometry`), and the old
    `onednnUtils::poolingONEDNN` / `poolingBpONEDNN` builders are gone.
  - Eltwise caching is in flight with G9.
- The conv mapping fix (G3) also makes the OpenVINO and oneDNN Graph lanes' conv tuples resolvable for the
  first time. Before, those translators were registered but unreachable. Partition counts and conv fusion
  results are expected to change, and are verified by `OneDnnGraphPartitionCountGateTest` and
  `DspConvolutionEpilogueFusionParityTest`.
- Mixed-precision / quantized window tuples: `WindowRegionTuple` gains per-role `inputType` / `weightType` /
  `outputType` and per-slot `inputStorages` / `outputStorages`. The region already stated per-role types in its
  `types` attribute; only the mapping builder had collapsed them to one dtype, which kept oneDNN depthwise and
  deconv (INT8/UINT8, mixed FLOAT32/BFLOAT16) hand-written. Unset fields keep every existing single-dtype tuple
  unchanged.
- The projection's common tail no longer appends a second `compute_type` / `storage_type` when a family
  states its own (POOL/1). Previously resolution read the first and silently consumed the duplicate.
- `mkldnn/moments.cpp` (deleted) held oneDNN `reduce_variance` / `reduce_stdev`, not moments. It computed
  E[x²] − E[x]² in one pass, which cancels catastrophically against native's two-pass variance, and it ignored the
  bias-correction argument. oneDNN has no exact variance primitive, so these ops are native-owned. There is no
  row to add.
- Mixed-storage contractions: `eagerContractMapping` takes separate `left` / `right` / `result` dtypes
  (the uniform overload forwards to it). The deleted `matmul.cpp` admitted BFLOAT16 / HALF → FLOAT32 and
  quantized u8/s8 × s8 → FLOAT32, which the first matmul rows did not cover. oneDNN now offers those
  combinations at native's compute (`mixedGemmComputeType`: FLOAT32 whenever a boundary is floating).
  - `OneDnnMatmulPrimitive::mixedRejection` gates the 16-bit pairs on the ISA (`oneDnnIsaComputes`).
  - It bounds the integer pair's K where oneDNN's saturating s32 accumulator cannot overflow. Below that
    bound the s32 sum is exact.
  - Integer results (s8 × s8 → s8 / s32) are native-owned. Native accumulates same-type integers wrapping in
    that type and mixed integers in INT64, and a saturating s32 accumulator reproduces neither.
  - `OneDnnContractParityTest` asserts that the helper runs exactly when the ISA admits the dtype. Before,
    it required uniform HALF / BFLOAT16 to delegate even on CPUs that cannot compute them.
- G9 eltwise retirement: `mkldnn/elu.cpp`, `softplus.cpp` and `hardsigmoid.cpp` are deleted. ELU,
  SOFTPLUS and HARD_SIGMOID rows cover FLOAT32 / BFLOAT16 / HALF forward. ELU and HARD_SIGMOID backward cover
  the same three types, and SOFTPLUS backward covers FLOAT32 only, as the hand file did. `eltwiseBpMKLDNN` is
  gone. `tanh`, `erf`, `selu`, `thresholdedrelu`, `pow`, `clip` and `eltwise_misc` stay hand-written or
  native, for the reasons recorded in each file.
- In-place eltwise: `OneDnnEltwisePrimitive::capability` (`onednnPrimitives.cpp`) admits the exact alias (z == x
  forward, gradI == gradO backward) for every activation row. The domain scan (`forwardDomainRejection`,
  `backwardDomainRejection`) reads every element before oneDNN writes any, so an in-place call whose elements all
  lie in the vendor-exact domain keeps the helper. An element outside the domain declines the whole call before the
  vendor runs; no native result is captured or restored, because a vendor result is final (ADR-0184, 2026-11-19).
  The earlier form of this entry ran every fix-up through `legacyedges::fixupEdgesAliasSafe` (forward) and
  `fixupEdgesBinaryAliasSafe` (backward), and both helpers are removed.
  - Capability admits the exact alias for every activation. Before, only LEAKY_RELU admitted it, so
    in-place ELU / SOFTPLUS dropped to native once their alias-safe hand files were gone.
  - Partial overlap, and x overlapping gradI, are rejected (`vendordomain::packedOperandsDisjointOrIdentical` for
    the forward pair and for gradO against gradI, `vendordomain::packedOperandsDisjoint` for x against gradI).
  - `OneDnnHelperParityTest#inPlaceEltwiseKeepsTheHelperAndAgrees` pins this.
- Shared rule, pre-call domain admission (ADR-0184, 2026-11-19; it replaces the alias-safe trusted-domain fix-ups this
  entry first recorded): a delegated per-element primitive proves in `capability()` that every element lies in the
  domain where the vendor kernel equals the native functor, then makes one vendor call. A vendor result is final: no
  native loop recomputes an element afterwards, and the vendor call is not a callback inside a fix-up driver.
  - The exact alias is admitted and partial overlap is not, through `vendordomain::packedOperandsDisjointOrIdentical`
    (`VendorDomainAdmission.h`): the scan reads every element of x before the vendor writes any element of z.
  - Applied to oneDNN eltwise (forward and backward: `forwardDomainRejection`, `backwardDomainRejection`), ACL
    activations and log (`aclDomainRejection`, `aclLogDomainRejection`, `aclPrimitives.cpp`) and Accelerate
    activations (`accelerateDomainRejection`, `acceleratePrimitives.cpp`).
  - Two ports of the fix-up design were wrong rather than merely slow, and the defects went with that design:
    Accelerate ReLU / ReLU6 had lost their `vDSP_vthr` / `vDSP_vclip` calls (only the untrusted elements were
    written), and Accelerate sigmoid / SiLU and ACL log admitted in-place calls whose fix-up re-read the overwritten
    input. A scan-then-one-call primitive has neither failure: nothing is written before the scan finishes.
  - ACL `elu` / `sigmoid` / `softplus` are `AclActivationPrimitive` rows (`acl_activation_elu`,
    `acl_activation_sigmoid`, `acl_activation_softplus`, `aclOps.cpp`), ACL `prelu` is the `acl_prelu` IDIOM row, and
    oneDNN `clip` and `pow` are rows with their own domain admission (`eltwise_clamp`, `exponentDomainRejection`,
    `repeatedProductDomainRejection`). The activation and pow rows admit the exact alias through the same predicate.
- In-place artifact construction: `DelegationArtifactCache::getOrBuild` also accepts a `build` that takes
  `Artifact&`. The artifact is default-constructed in its map node, which never moves, before `build` fills
  it.
  - Every ACL artifact needs this, because its NEON functions are configured with `&artifact.tensor`.
    Before, all 16 ACL caches returned the artifact by value, so the cache moved it after `configure()` had
    captured the old addresses, and every replay ran on dangling `ITensor*`. It went unseen because ACL is
    not built on x86 hosts.
  - Value-type artifacts (oneDNN, cuDNN, MPS) keep the by-value form.
  - A build that throws now leaves no LRU key behind.
- Convolution accumulator (the real G3 root): `describeConvolutionContract` set `accumulatorType` only on
  the causal-temporal and column-transform paths. The general conv / depthwise / deconv / separable path left
  it UNKNOWN, so the region stated `types[2] = UNKNOWN` while `compute_type` fell back to storage, and no
  CONVOLUTION/1 tuple could match both. The earlier G3 mapping change fixed only the consumer side.
  - Every non-pooling expansion now states native's im2col / col2im GEMM accumulator through
    `matmulGemmAccumulator` (MatmulContract.h). That is the one rule `describeMatmulContract` already used:
    FLOAT32 for float storage including f16 / bf16, and DOUBLE for all-DOUBLE.
  - oneDNN and MIOpen conv rows that declared `compute = HALF` / `BFLOAT16` now declare FLOAT32, which is
    also what those vendors accumulate in.
  - A pool keeps `types[2] = UNKNOWN` and its own window `compute_type`.
- oneDNN conv: `onednnConvolution.cpp` covers conv / depthwise / deconv, forward and backward, at spatial rank
  1-3. All six hand files stay until the derived rows are proven on a build, because hand helpers win at
  registration.
  - `conv2d.cpp`, `conv3d.cpp` and `deconv2d_tf.cpp` are fully covered and are deleted once
    `OneDnnConvolutionParityTest` passes against the derived rows.
  - `depthwiseConv2d.cpp` and `deconv2d.cpp` / `deconv3d.cpp` still own their INT8 / UINT8 and mixed f32 / bf16
    combinations. The INT8 / UINT8 x INT8 -> FLOAT32 subset (the only quantized combination whose accumulator
    is native FLOAT32, by the same `matmulGemmAccumulator` rule above) now has rows, using the mixed-dtype
    window tuple's `inputType` / `weightType` / `inputStorages` fields and a `capability()` bound mirroring
    `OneDnnMatmulPrimitive::mixedRejection`'s s32-saturation check. The -> {UINT8, INT8, INT32} requantized
    forward combinations remain hand-written only (no accumulator this rule's own FLOAT32/INT64 split can
    express covers them). `depthwise_conv2d_bp.cpp` / `deconv2d_bp.cpp` / `deconv3d_bp.cpp` (2026-10-30,
    continued) each now ALSO carry one mixed `inputStorages`/`outputStorages` row (`onednnConvolution.cpp`):
    x/weights/gradOutput BFLOAT16, gradInput/gradWeights[/gradBias] FLOAT32 -- oneDNN's standard bf16-training
    split, where `dnnl::convolution_backward_data`/`_weights` (and their `deconvolution_backward_*` siblings)
    keep the forward-path tensors in one shared bf16 family while the diff_src/diff_weights accumulators
    widen to f32. The hand files' own CHECKs admit x/weights/gradO independently as F32 OR BF16 with NO
    cross-operand equality at all -- a combinatorially wider matrix (8 input x 4 output combinations for the
    3-in/2-out shape) no single dnnl primitive descriptor can express as one data-type pairing. Only that one
    combination is ported; the hand files stay, unmodified, for every other combination capability() does not
    register a row for (declined by the central dispatch's own non-match, not an enumerated per-combination
    reason -- enumerating placeholder-decline rows for all ~32 remaining combinations was out of scope for
    this pass).
- cuDNN conv fusion correction -- removed by ADR-0184 (2026-11-19). This entry recorded a fused-convolution path:
  `cudnnConvolutionBiasActivationForward` (which fuses RELU only: IDENTITY is legal solely with
  IMPLICIT_PRECOMP_GEMM, and SIGMOID / TANH / SWISH are NOT_SUPPORTED) behind a RELU-only `cudnnEpilogueProfile()`,
  with every other call running conv plus a bias add and `applied = 0`. None of that code exists now. A cuDNN
  convolution row runs the convolution alone and declines a forward call that carries a bias
  (`CudnnConvolutionPrimitive::capability`, `cudnnPrimitives.cu`), and the chain's members run as their own ops.
  `claimCudnnConvolutionEpilogue` and `cudnnEpilogueProfileWithoutResidual` stay deleted.
- cuDNN: `conv2d.cu` and `conv3d.cu` are deleted. Forward and backward are rows, and pooling covers HALF /
  FLOAT32 / DOUBLE at rank 2 and 3, with max-pool rank pinned so dilation is constrained.
- MIOpen conv: forward and backward rows for symmetric padding at FLOAT32 / HALF. `conv2d.cpp`, `conv3d.cpp` and
  `depthwiseConv2d.cpp` are deleted; every MIOpen convolution row is `miopenConvolutionRows()` (see "MIOpen
  `conv2d.cpp`/`conv3d.cpp` deleted" above).
- G14 (closed in code; ROCm parity run required), MIOpen `log_softmax_bp`: native never reads input 2 and recomputes `softmax(input)`. The
  MIOpen hand file computes from input 2 as the log-softmax output instead.
  - That agrees on every in-repo path, because `LogSoftMax.doDiff` passes its forward output, but not for a
    direct `LogSoftMaxDerivative(INDArray...)` call with another array there.
  - The derived row as built (`logSoftmaxBpMIOpen`, `miopenPrimitives.cpp`) runs MIOpen's LOG forward
    (`miopen_bridge::softmaxForward`, `logSoftmax=true`) from input 0 into scratch, then one LOG
    `miopen_bridge::softmaxBackward` that reads that scratch as its y operand. It binds no input 2, which the region
    rightly treats as dead. Coordinator ruling: this is allowed. ADR-0184's implementation note ("One row is one
    vendor op") admits a vendor primitive that is a prerequisite the backward primitive's own contract requires, and
    `miopenSoftmaxBackward_V2` reads y = log_softmax(x); no native code edits a vendor result. It is the same reading
    that keeps cuDNN and MIOpen `elu_bp` (a vendor forward producing the y their activation backward takes).
  - Bridge contract fix: `miopen_bridge::softmaxBackward` used to re-run the forward on its input before the backward,
    while both callers passed the forward result, so SOFTMAX_BP's backward saw softmax(s) and LOG_SOFTMAX_BP's saw
    log_softmax(softmax(x)). It now takes y itself (one `miopenSoftmaxBackward_V2` call); SOFTMAX_BP passes native's
    input 2 (s) and LOG_SOFTMAX_BP passes the LOG forward above. Parity against native needs a ROCm run.
- ACL conv retirement: `armcompute/conv2d.cpp`, `depthwiseConv2d.cpp`, `conv1d.cpp` and `deconv2d.cpp` are
  deleted; `AclConvolutionPrimitive` keeps their FLOAT32, forward-only admission. Depthwise and deconv
  keep unit dilation. Single-call reductions are cached (`AclReductionPrimitive` declines a multi-axis SUM, PROD,
  MAX or MIN, because `NEReductionOperation` folds one axis per call), and layer_norm has no ACL row (ADR-0184,
  `aclOps.cpp`). ACL GEMM stays FLOAT32: NEGEMM
  computes no mixed-storage combination.
- ACL elementwise forward cleanup (2026-10-30): `elu.cpp`, `sigmoid.cpp` and `softplus.cpp` are deleted.
  Each is now an ELEMENTWISE/1 row on the existing `AclActivationPrimitive` (`aclOps.cpp`/`aclPrimitives.cpp`),
  reusing the same `NEActivationLayer` dispatch and the same pre-call domain admission CLAMP/EXP use
  (`aclDomainRejection`, ADR-0184); the admitted trusted-domain predicate for each is ported from the deleted file's
  own header comment (ELU: `v > -87`; SIGMOID: `sigmoidTailTrusted(v, -87)`; SOFTPLUS:
  `[-1, 88) && zeroOrNormalFinite`), and a call that holds any element outside it declines before ACL runs, so no
  native recompute follows the vendor call. The capability upgrades from the hand files' strict no-aliasing check to
  `vendordomain::packedOperandsDisjointOrIdentical`, so an exact in-place call (previously rejected) now keeps the
  ACL path. All three keep the hand files' own
  `kArmLegacyTranscendentalMinLength` floor and gate on `approximateTranscendentalRejection`, same as TANH/EXP.
  `prelu.cpp`'s identically-shaped-alpha case is now the `acl_prelu` IDIOM row
  (`AclIdiomPrimitive`, `NEPReluLayer`); its SHARED_AXES broadcast-alpha case has no row and is translated by the
  sealed ACL KernelExpr lane (`AclLaneMetadata.h`), since no central ELEMENTWISE_BINARY/1 or other region
  expresses that shape as a delegation row.
- oneDNN CLAMP / clip retirement (2026-10-30): `mkldnn/clip.cpp` is deleted. `clipbyvalue` is the CLAMP shape
  `kernelspec::EpilogueDescriptor.cpp` already recognizes for relu6 / hardtanh (never keyed on the op name);
  the CLAMP case of `forwardDomainRejection` (`onednnPrimitives.cpp`) scans the storage type the call holds,
  widening CLAMP from FLOAT32-only to FLOAT32 / BFLOAT16 / HALF under `isSupportedEltwiseType` +
  `floatStorageScanCompiled` -- the same pair `clip.cpp`'s own CHECK used. Its zero-tie handling is a strict
  superset of `clip.cpp`'s own (a zero element declines only when a clip bound is also zero, instead of always), so
  it replaces rather than reproduces the hand file's check, and a call that holds a declined element runs natively
  as a whole (ADR-0184; the earlier `clampFixup` recompute after the vendor call is removed).
  `OneDnnConvolutionPrimitive`'s header trace describing the CONVOLUTION/1
  types[2]-vs-compute_type mismatch as unresolved is now stale: `describeConvolutionContract` assigns
  `accumulatorType` for every non-pooling expansion (see the convolution accumulator bullet above), and
  `RowDispatchSelect.cpp`'s `bindTypes` consumes it directly, so the rows in `onednnConvolution.cpp` are
  load-bearing once a hand file is gone -- the doc comment is corrected accordingly.
  `pow.cpp` is now ported and deleted (2026-10-30, continued), closing the deferral an earlier pass of this
  work left open. The missing piece was a general "value-baked operand" mechanism, not anything oneDNN- or
  pow-specific: an operand whose runtime VALUE (not shape/dtype) a vendor bakes into its artifact, the same
  case as clipbyvalue's dynamic min/max below, or a future cuDNN/MIOpen/ACL eltwise alpha/beta read from a
  tensor. `kernelspec::valueBakedCacheKeySuffix` (`DelegationBackend.h`/`.cpp`) reads whichever of two central
  attributes marks an operand value-baked -- `ElementwiseBinaryRegion.h`'s existing "broadcast"
  (`{placements.a, placements.b}`, already written for every `SINGLE_ELEMENT` operand) for pow's exponent, or
  the new "clamp_bound_inputs" (`RowDispatch.cpp`) for clipbyvalue's bounds below -- and appends that
  operand's exact host bits to `DelegationArtifactCache::getOrBuild`'s suffix argument (already supported,
  no signature change), so a different exponent/bound builds or looks up its own `dnnl::eltwise_forward`
  rather than replaying a stale one. `onednnOps.cpp` registers `eltwise_pow` once per storage type via
  `binaryElementwiseMapping(..., ExprOp::POW, ..., {FULL, SINGLE_ELEMENT})`; `OneDnnEltwisePrimitive`
  disambiguates it from the existing ACTIVATION_GRADIENT 2-input shape via the "elementwise_body" attribute
  (`ElementwiseBody::BINARY_OP`, never an op name) and ports pow.cpp's special-exponent cases into
  `capabilityPow` and `exponentDomainRejection` (`onednnPrimitives.cpp`): exponents -1, 0.5 and 2 are admitted only
  inside the domain where the x64 JIT's closed form is correctly rounded, every other exponent is exact away from
  NaN, and a call holding an element outside the domain declines before the vendor runs (ADR-0184; the earlier
  `powScalarFixup` recompute is removed). The in-place admission is
  `vendordomain::packedOperandsDisjointOrIdentical`, so an in-place pow keeps the vendor path too. Tests
  (`OneDnnHelperParityTest`): the five special
  exponents, two different exponents on the same x shape in sequence (the stale-artifact regression), and
  in-place.
- oneDNN value-baked scalar-bound operands, second consumer (2026-10-30, continued): `clipbyvalue`'s dynamic
  min/max tensors (the ONNX 3-input calling convention, `clip_by_value.cpp`) were never reaching the CLAMP
  row above -- `RowDispatch.cpp`'s MAP/ELEMENTWISE-1 case counted them as ordinary tensor streams (3 total)
  and rejected at "ELEMENTWISE/1 admits at most two tensor stream inputs" before ever reaching the activation
  classifier. Fixed centrally, additively, with every existing literal-bound CLAMP row (relu6, hardtanh)
  untouched: `KernelExprMapInput` (`KernelExprEmitter.h`/`.cpp`) gains `valueBaked`, set from the row's own
  `KernelSpec::scalarBoundInputs` ordinals; `RowDispatch.cpp`'s stream-count and single-stream-pick loops
  exclude it exactly as they already exclude a tArg-literal `bound` input, and the registration-sample path
  (the same code, shape/type-only) resolves for free -- no sample value is ever invented.
  `classifyActivationBody` (`EpilogueDescriptor.cpp`) gains an optional `valueBakedInputs` ordinal list,
  defaulted empty (every other caller unaffected). A value-baked input is never a constant to the epilogue
  walk, so it cannot fold into arithmetic or reach another activation's parameter. The clamp matcher alone
  accepts one, as a bare (storage-rounded) input: `clampForm`'s bounds are a `ClampBound` {constant value, or
  input ordinal}, and two bounds match only as the same input or equal constants. A first pass encoded the
  ordinals as sentinel doubles in `[1e15, 1e15+64)`; it was replaced the same day because a genuine literal
  bound of `1e15` aliased an input, and a non-clamp use of the input baked `1e15` into the primitive. The
  ordinal becomes `EpilogueDescriptor::clampLowInput`/`clampHighInput` (default -1) with `clampLow`/`clampHigh`
  NaN. Classification skips the `lo <= hi` and `[0, 0]` checks for a value-baked bound and requires one +0/-0
  tie rule for every bound that can be zero. `kernelspec::resolveValueBakedClamp` (`DelegationBackend.h`)
  reads the scalar bounds at call time and applies the two deferred checks; any delegation backend uses it,
  not a per-vendor copy. `RowDispatch.cpp`'s activation
  branch appends the named bound operand(s) to `result.inputs` and emits the "clamp_bound_inputs" attribute
  (result.inputs indices) `valueBakedCacheKeySuffix` and `onednnPrimitives.cpp`'s `decodeOffered` read.
  `OneDnnEltwisePrimitive` resolves the real bound(s) once per call through `resolveValueBakedClamp`, declines
  when it rejects, folds them into the cache key, and runs the same CLAMP forward the literal-bound path runs,
  after `capability()` has proved that every bound operand is a scalar exact in storage and every element lies in
  the resolved clamp's domain. Value baking reads the operand on the host, so it fits host-resident delegation (oneDNN, ACL,
  Accelerate). A device delegation backend (cuDNN, MIOpen) needs the operand to be a constant source known at
  plan time; a device-resident runtime bound must decline there rather than synchronize to read it. Only
  oneDNN's own `decodeOffered` reads the new attribute; MIOpen/ACL/accelerate's separate `decodeOffered`
  copies do not, so a row of theirs that somehow matched this shape would see NaN bounds and fail loudly
  rather than silently -- never a concern today, since no such row currently resolves for clipbyvalue's
  3-tensor form at all. Tests (`OneDnnHelperParityTest`): a real tensor-bound clipbyvalue call, and two calls
  with different bounds on the same shape (the stale-artifact regression).
- Legacy-keyed rows were never registered (2026-10-30). `registerDerivedDelegationHelpers` skipped every
  non-CANONICAL row on its first line. `KernelSpec::validate` allows a legacy family exactly on LEGACY identity,
  so the legacy branch below that line (exp, mish, logsigmoid, precise_gelu, swish, gelu reached through
  TRANSFORM_STRICT) could never run. Every legacy call ran native whatever the permission. CANONICAL rows now
  take the descriptorHash branch and LEGACY rows the `registerHelperLegacy` branch.
- `sd_log1p` is a pole select in the row bodies: `select(a == -1, log(SD_EPSILON), log1p(a))`
  (`KernelExpr.cpp sdLog1p`). The central activation classifier (`EpilogueDescriptor.cpp`) only matched a bare
  LOG1P, so canonical softplus, and mish and log_sigmoid through it, were never recognised; the deleted hand
  files had hidden that. `EpilogueWalk::log1pOf` accepts the pole select when the argument is an exp result
  (>= +0 or NaN, never -1), and SOFTPLUS and MISH share one recogniser (`softplusArgument`). Every vendor
  consuming ELEMENTWISE/1 or an epilogue gets the fix.
- The elu and softplus forward rows declare `approximateTranscendental`: the vendor computes exp in a few-ulp
  form (elu also takes the naive `exp(x) - 1`), the same situation as EXP/MISH. The deleted hand files ran
  them without the permission; the rows do not. Tests run them under the permission and assert they decline
  to native's exact bits without it.
- Window dilation is implied, not declared. `windowRegionMapping` pins unit dilations whenever a tuple pins a
  spatial rank. The oneDNN eager average-pool tuples were per-rank, so every dilated avgpool declined although
  dnnl pooling takes dilation; they now leave the rank open (capability still admits spatial rank 2 or 3).
  Across vendors, unit dilation is stated three ways: rank-pinned tuples (cuDNN pool, ACL pool, Accelerate,
  oneDNN Graph AvgPool), capability strings (MIOpen pooling, ACL depthwise/deconv), and nothing for rank-0
  tuples. The next step makes dilation an explicit `WindowRegionTuple` field (UNIT or ANY) checked centrally,
  independent of rank, and turns the capability strings into declarations.
- Window dilation is now an explicit field (2026-10-30, resolving the item above). `WindowRegionTuple` gets a
  `WindowDilation dilation` member (`ANY` default, `UNIT` opt-in) appended LAST so every existing positional
  aggregate-init call site is unaffected. `windowRegionMapping` derives `unitDilation = rank > 0 ||
  dilation == UNIT`: a fixed-rank tuple keeps pinning its exact all-1 `dilations` vector exactly as before
  (bit-identical for every existing row); a rank-0 tuple with `dilation == UNIT` instead pins a new
  rank-independent `unit_dilation` attribute, which `dispatchProgramMetadata`'s window branch always projects
  as a derived `all(dilation[i] == 1)` fact so the constraint needs no fixed-length vector to check against.
  cuDNN pool (already rank-pinned, a prior fix) and oneDNN conv/depthwise/deconv/pool (dnnl genuinely takes
  real dilation at every rank used) needed no change. The two real "capability string" gaps the prior bullet
  named -- ACL's `depthwise_conv2d`/`deconv2d` (rank-0 CONVOLUTION/1 tuples, today declined only by
  `AclConvolutionPrimitive`'s own hand `capability()` reading `region.dilations`) and MIOpen's `MAX_POOL`/
  `MAX_POOL_BP` (rank-0, today declined only by `MiopenPoolingPrimitive`'s own `capability()`, with no
  declarative statement at all) -- are queued for the vendor pass that owns `aclOps.cpp`/`miopenOps.cpp` to
  set `.dilation = WindowDilation::UNIT` on those four tuples specifically (they use positional aggregate
  init, so a named local tuple with the field set afterward, not an inline brace literal). Their existing
  hand `capability()` checks stay in place as defense in depth until the declarative constraint is
  confirmed to cover every case.
- Accelerate's LEAKY_RELU, HARD_SIGMOID and SOFTSIGN rows (2026-10-30, vendor rows pass) are removed by ADR-0184
  (2026-11-19); `elementwise.cpp`'s hand-written lrelu pair stays deleted. The lrelu row computed `vDSP_vsmul`'s
  `alpha * x` per block plus native's own `x < 0` element pick, and hard sigmoid and softsign went through the same
  `AccelerateActivationPrimitive` switch: each is a chain of vDSP calls finished by a native loop, several vendor
  calls for one op. The single-call form of lrelu, `max(alpha * x, x)`, is exact only for `0 <= alpha <= 1` and
  rests on `vDSP_vmax`'s undocumented NaN and +-0 rule. `VendorActivationMap.h` records hard sigmoid and softsign as
  UNSUPPORTED for Accelerate, `addActivationRows` (`accelerateOps.cpp`) registers RELU, CLAMP and TANH only, and the
  three ops run natively.
- Convolution as implicit GEMM (ADR-0159 gap 3, option A) landed in two phases.
  **Phase 1a** (`graph/kernelspec/ConvolutionSchedule.{h,cpp}`, `ConvolutionContract.{h,cpp}`, new
  2026-10-30): one shared forward-convolution schedule every compiled lane is meant to emit --
  a gather on the left, GEMM-contracted against the weight. Taps use the SAME
  `forwardTapBase`/`forwardTapPosition` formula (`ConvolutionTemplates.h`) the pre-existing backward
  pass (`ConvolutionContract.cpp:650`) already used, never a second copy. The quantized path pins
  `accumulator = INT32` (exact for int8, `ConvolutionSchedule.cpp:188-189`); the float path pins
  `floatAccumulatorOf(inputType, WIDEN_HALF_BF16)` (`ConvolutionSchedule.cpp:198-200`), native's own
  accumulation contract. `admitStreamedContract`/`emitStreamedContract` (today's dense-CHUNK streamed
  matmul template) cannot take a gathered left operand with per-element padding validity, so phase 1a
  emits it as a plain multiply-accumulate loop instead (a deliberate, temporary departure from the
  single streamed-matmul template every other op uses) and is wired into `RowDispatch` as the
  `CONVOLUTION` program kind (`RowDispatchSelect.cpp:918-921`).
  **Phase 1b** (`KernelTemplates.h`, 2026-10-30): adds `StreamedLeftTileReader<Lane>`, an optional
  policy struct carrying one `read` callback, as a trailing parameter on both
  `admitStreamedContract` and `emitStreamedContract` (`KernelTemplates.h:5366-5420`). Supplied,
  it replaces the K-loop's dense `read(start, leftTileShape, 0)` left-tile read
  (`KernelTemplates.h:5569-5571`) with the caller's gather; the template's own tail-round
  `keepValid` still runs on the result unchanged (an orthogonal validity concern -- the K-tile's own
  last-round count, not padding), so `read` only has to get padding right, never the tail round.
  Admission typed-declines a supplied reader when the lane's CONTRACT token is not EMIT-mode
  (`KernelTemplates.h:5395-5398`): an EXPAND-mode lane broadcasts raw unmapped tiles and has no
  per-position Expr to substitute a gather into. The default (`nullptr`) is unchanged for every
  existing caller (`CarriedStageHooks.h`, `AttentionBpStageHooks.h`, `RowDispatchTemplates.h`), so
  this is additive, not a behavior change, by construction. Consumed by `ConvolutionGemmTemplates.h`
  (below) for `groups == 1` rows; `groups == inChannels` (depthwise) never supplies a reader and
  keeps running phase 1a's MAC loop, by the same geometry argument the next bullet gives.
- **Schedule selection, G=1 vs. depthwise (2026-10-30, coordinator-reviewed).** Phase 1b's GEMM
  tiling applies to `ConvolutionSchedule::groups == 1` (conv1d/conv2d/conv3dnew) only, decided from
  the schedule's own geometry, never from the op name: `inputAddress`'s own `group = out.channel /
  outPerGroup` term (`ConvolutionSchedule.cpp:214`) is the constant 0 for every channel exactly when
  `outPerGroup == oC`, i.e. `groups == 1` -- the one precondition a `StreamedLeftTileReader`-backed
  GEMM needs (the left/im2col tile read must be identical regardless of which output channel the
  round folds toward). `groups == inChannels` (depthwise_conv2d, the only other shape any native op
  produces) is a batch of `groups` independent small GEMMs, each `K_g = taps` and `N_g =
  depthMultiplier` -- a shape `emitStreamedContract`'s single `(M,K)x(K,N)` template does not
  express -- so depthwise keeps `emitConvolutionSchedule`'s existing per-position MAC loop
  unchanged, not as a fallback-by-omission but as the architecturally correct choice for that
  geometry. A hypothetical `1 < groups < inChannels` row (no native op requests this today, per
  this file's own header comment) is neither case and must decline with a stated reason at
  whichever call site makes the GEMM-vs-MAC-loop choice, never fall through to either path silently.
  **Status: implemented.** The `groups == 1` GEMM admission and emission live in a new header,
  `graph/kernelspec/ConvolutionGemmTemplates.h`, rather than in `ConvolutionSchedule.h` itself, for a
  circular-include reason: the weight (right) tile's address depends on the output channel
  (`position`), so its per-round read has to convert the K-loop's round counter back from the
  lane's `Index` domain into the `ExprGraph` `Value` domain `schedule.weightAddress` evaluates in,
  and the only correct conversion for both unified-representation lanes (`Value == Index`) and
  split lanes is `RowDispatch.h`'s own `LaneIndexBridge` (`RowDispatch.h:1624`). `RowDispatch.h`
  includes `ConvolutionSchedule.h` in its own alphabetical include block, before its own
  `LaneIndexBridge` is declared, so `ConvolutionSchedule.h` cannot include `RowDispatch.h` back
  without putting that lookup at a point in `RowDispatch.h`'s single top-to-bottom parse that
  precedes the declaration. `ConvolutionGemmTemplates.h` instead guards on
  `LIBND4J_KERNELSPEC_ROW_DISPATCH_TEMPLATES_H` already being defined (the same pattern
  `FamilyStageDispatch.h` uses) and is included from `RowDispatchTemplates.h`, after `RowDispatch.h`
  has already declared `LaneIndexBridge`.

  `admitConvolutionGemm(lane, tables, schedule)` declines when `schedule.groups != 1` or the lane
  has no `LaneIndexBridge`, then builds a `MatmulProgram`/`ContractSignature`/`ContractOrder`
  (identity epilogue, `TILED_DOT` association, `NATIVE_DOT` rounding, `EXACT` input precision) and
  calls `admitStreamedContract`. `emitConvolutionGemmSchedule` builds the identical program, runs
  the quantized Σw pre-stage through a second stream binding
  (`ConvolutionSchedule::kWeightFlatStream`, below), supplies a `StreamedLeftTileReader` whose
  `read` callback re-derives the im2col gather from `schedule.inputAddress` (the SAME graph the MAC
  loop uses, never a second copy), and calls `emitStreamedContract` with that reader. The epilogue
  (correction, widen/narrow, bias add) mirrors `emitConvolutionSchedule`'s tail exactly.

  Two bugs surfaced and were fixed while implementing this (both are now load-bearing design
  constraints, not just history): **(1) weight-stream self-recursion.** `emitScheduledConvolution`
  (`RowDispatchTemplates.h`) binds `ConvolutionSchedule::kWeightStream` once for the ordinary
  flat-address read every row uses. The GEMM path needs a SECOND binding of the stream for
  round-relative (CHUNK-compatible) reads, routed back through `weightAddress`; this second binding
  cannot be expressed by rebinding `kWeightStream` itself and then calling `.take()`/`.chunk()` on
  it from inside its own callback -- `.take()` resolves through the same `lane.bindStream`
  registration table, so that call would re-enter the callback being defined. `ConvolutionSchedule`
  therefore declares a fourth stream ordinal, `kWeightFlatStream = 3`, bound to the SAME weight
  operand via the unmodified flat-address callback, reserved for the Σw pre-stage; `kWeightStream`
  itself is then safely rebound to the round-relative callback, which reads through the raw
  `pio->read(...)` primitive `bindOperand` itself uses, never through another TAKE/CHUNK on the
  stream it is defining. **(2) double-widen.** `emitStreamedContract`'s own generic tile read
  already widens a chunk's raw value to the stream's declared type once; an early draft of the
  rebind callback widened it a second time before returning. The rebind callback returns the raw
  `pio->read(...)` result unwidened, matching the contract every other `StreamedLeftTileReader`
  caller's `read` observes.

  ADR-0141 ("admission == build") forbids a try-then-fall-back between GEMM and the MAC loop at
  EMIT time. The choice is made once, at admission: `admitScheduledConvolution` evaluates
  `admitConvolutionGemm(...).empty()` for `groups == 1` rows and records a decline (if any) purely
  as a `DSP_DIAG(COMPILE, ...)` diagnostic -- the row is admitted through the MAC loop's own
  requirements either way, since the MAC loop's primitives are also what the GEMM path's Σw
  pre-stage and bias epilogue use, so a GEMM decline never fails the row. `emitScheduledConvolution`
  then re-evaluates the IDENTICAL predicate -- `admitConvolutionGemm` is a pure function of
  `(lane, tables, schedule)`, so the same inputs always give the same answer, exactly how
  `dispatchConvolutionSchedule(d)` itself is independently recomputed in both admission and
  emission today -- and emits EXACTLY ONE of `emitConvolutionGemmSchedule` or
  `ConvolutionSchedule.h`'s `emitConvolutionSchedule`; neither falls back to the other inside one
  emission call, and `emitConvolutionGemmSchedule` itself throws rather than falling back if
  reached unadmitted. `admitScheduledConvolution` now logs a `DSP_DIAG(COMPILE, ...)` line for
  every outcome (GEMM admitted, GEMM declined with its reason, or MAC loop admitted because
  `groups != 1`), which `QuantizedConvolutionParityTest`'s lane-pinned tests assert on directly
  (next bullet) to prove the admitted schedule from the Java side, not just from this comment.

  Verification to date: `check_syntax.py` single-TU syntax checks pass for every lane this header
  can be included by -- `NvrtcGraphBackend.cu`/`PtxGraphBackend.cu` (cuda),
  `StableHloKernelExprEmitter.cpp` (tpu), `OneDnnGraphKernelExprLane.cpp`/`OpenVinoKernelExprLane.cpp`
  and `CpuKernelExprLane.cpp` (cpu). `VulkanOpLowerings.cpp` (vulkan) currently fails `check_syntax.py`,
  but not from this change: the errors are in `SpirvExprLane.h`/`SpirvSimtLane.h` (undeclared
  `vulkanFmaPolicy`/`kVulkanContractVectorWidth`, a missing `template` keyword), both untracked files
  mid-edit by a concurrent worker on the Vulkan SPIR-V lane, unrelated to `ConvolutionGemmTemplates.h`
  or `RowDispatchTemplates.h`; needs a re-check once that work lands. A full `mvn` build and the
  parity tests below still need to run (this worker's scope is syntax/import gates only; the
  coordinator runs builds).
- `miopen/miopenUtils.h`'s `miopenConvTrailingInputPadding` (2026-10-30) was a fifth independent copy
  of the convolution padding/output-size relation (b6-cuda-vendor's `ConvolutionPadding.h` already
  deduped four others: oneDNN conv, oneDNN pool, cuDNN x2, MPS). Routed through
  `kernelspec::convolutionEffectiveKernel`/`convolutionOutputSize` instead (`miopenUtils.h:359-368`),
  same relation, no behavior change.
- **Phase 1b GEMM body, implemented (2026-10-31).** The `groups == 1` GEMM wiring described above
  is now written, in `ConvolutionGemmTemplates.h` as detailed above; `groups == inChannels`
  (depthwise) still runs `emitConvolutionSchedule`'s per-position MAC loop unchanged, selected at
  admission for the architectural reason given earlier (its `K_g`/`N_g` never form one GEMM tile),
  never as a fallback. An earlier attempt in this pass added a `ConvolutionLaneIndexBridge` stand-in
  directly in `ConvolutionSchedule.h` to dodge the `RowDispatch.h` circular-include problem; it was
  wrong on two counts -- its `static_assert` fired at template instantiation for every lane regardless
  of the runtime admission check (templates compile every branch of a runtime `if`, not just the
  taken one), and its premise that CPU/CUDA/Triton/Vulkan lanes are all `Value == Index`-unified was
  false for every one of them. It was deleted outright rather than patched; the real fix is the
  `ConvolutionGemmTemplates.h` placement described above, which sees `RowDispatch.h`'s own
  `LaneIndexBridge` and therefore needs no lane-specific stand-in at all.
- **Compiled-lane parity coverage, extended for the GEMM body (2026-10-31).** The four tests added in
  an earlier pass -- `conv2dLaneVulkanMatchesIntegerReference`, `conv2dLaneTritonMatchesIntegerReference`
  (both `groups == 1`), `depthwiseConv2dLaneVulkanMatchesIntegerReference`,
  `depthwiseConv2dLaneTritonMatchesIntegerReference` (both `groups == inChannels`) -- each pinning
  `GraphExecutionMode.VULKAN`/`TRITON`, asserting every DSP segment actually compiled on that backend
  (`DspHandle.segmentCompiledBackend`), and comparing the result bit-exact (UINT8/INT8 x INT8, INT32
  accumulation, SAME and VALID padding) against the same integer reference the native-only tests in
  that file already use -- now additionally assert, via `DspDiagnostics`'s `COMPILE` category (the
  `DSP_DIAG` lines `admitScheduledConvolution` emits for every outcome), WHICH schedule admission
  actually chose: `conv2dLane*` assert the report contains `"convolution groups=1 GEMM admitted"`,
  `depthwiseConv2dLane*` assert it contains `"MAC loop admitted (depthwise geometry)"`. This is sound
  specifically because `admitConvolutionGemm(lane, tables, schedule)` is a pure function of its three
  arguments -- same lane, same tables, same schedule always gives the same answer -- so the choice
  admission recorded and the choice emission independently re-derives are provably identical, and the
  test is checking that provable fact, not a coincidence of one run. The `conv2dLane*` tests also gained
  a second geometry per case, `convGatherGeometry` (non-square kernel, stride > 1 AND dilation > 1 on
  BOTH spatial axes, explicit non-zero VALID padding on both axes), since the pre-existing
  `convGeometry` left the W axis trivial (stride 1, dilation 1) and so under-exercised
  `ConvolutionGemmTemplates.h`'s `StreamedLeftTileReader` gather address in that dimension. A separate
  non-zero-zero-point case was not added as new test methods: `INPUT_TYPES` already includes `UINT8` in
  every existing iteration of these four tests, and `QuantizedConvolutionContract` sets
  `zeroPointShift = kQuantizedU8ZeroPoint` (128, non-zero) for `UINT8` (0 for `INT8`), so the `UINT8`
  iterations already exercise the shift/correction graphs against a non-trivial weight sum; this is
  now stated explicitly in the tests' own javadoc rather than left implicit. CPU and CUDA lane coverage
  for both group values already existed before this pass (`conv2dMatchesIntegerReference` /
  `depthwiseConv2dMatchesIntegerReference` run the native op directly on whichever backend the JVM is
  built for); float-type lane-pinned coverage for both group values across Vulkan/Triton/CPU-MLIR/oneDNN
  already existed in `ConvPoolBackpropLaneParityTest`. `worker_gate.py` passes on the test file; builds
  and the parity run itself still need the coordinator's `mvn` cycle on a Vulkan-active and a
  Triton-active JVM to confirm pass/fail.

After each step: CPU build, `Derived*DelegationParityTest` on the running backend, then the existing
oneDNN/DSP fusion tests (`DspMatmulEpilogueFusionParityTest`, `DspConvolutionEpilogueFusionParityTest`,
`OneDnnGraphPartitionCountGateTest`). The end state is zero `PLATFORM_IMPL` under
`ops/declarable/platform/`. The census reports every row as `DERIVED`.

### 3v. TRANSLATE route for `LOWERING` whole lanes (Track B, 2026-11-09, track-b-worker)

Every `*RegionMapping.{h,cpp}` builder in §3 (`OrderRegionMapping`, `AttentionRegionMapping`,
`LinalgRegionMapping`, `DenseRecurrenceRegionMapping`, `SpatialTransformRegionMapping`,
`CtcRegionMapping`, `LayoutRegionMapping`, `ResampleRegionMapping`, `ScanFillRegionMapping`)
hardcoded `mapping.route = ProgramRoute::DELEGATE;`. `ProgramRoute::TRANSLATE` (`KernelTemplates.h`,
"TRANSLATE builds target IR") was defined and already the one the *consuming* side handles fully
generically -- `KernelLane`'s constructor only rejects `DELEGATE` on a `LaneKind::LOWERING` lane
(`LaneKind.cpp`'s `laneRouteRejection`), `mappedCall`/`dispatchStages(dispatch, tables)` try a
registered mapping before the per-kind decline for every `RowProgramKind` (not only `MATMUL`'s
existing bespoke whole-space wiring), and `resolveProgramMapping`/`KernelLaneCoverage.cpp` already
classify a resolved non-`DELEGATE` call as `LaneRouteClass::MAPPED_TRANSLATE` -- but **no builder ever
produced one**, so `LOWERING` lanes (Triton, Vulkan, cpu_mlir, MLX, StableHLO/TPU, Hexagon, NVRTC,
PTX, LevelZero) were architecturally locked out of every Region mechanism in this ADR, independent of
whether their own native IR has a matching op.

**Central change (mechanical, all 9 builders):** every builder above now takes a trailing
`ProgramRoute route = ProgramRoute::DELEGATE` parameter (threaded through the Layout/DenseRecurrence
shared private envelopes too) and sets `mapping.route = route;` instead of the hardcoded literal. The
default preserves every existing call site (all still `DELEGATE`, all still in the eager
platform-helper files this ADR tracks); a `LOWERING` lane now passes `ProgramRoute::TRANSLATE`
explicitly. This is the "small, mechanical widening" the mapped-call resolution path was already built
to take -- zero changes to `mappedCall`, `contractRegions`, `resolveProgramMapping`, or the coverage
census.

**Wired (Track B, this pass):** `ORDER/1`'s sort family only, for the two `LOWERING` lanes with a
verified native sort primitive:

- **MLX** (`MlxKernelExprLane.cpp`, `mlxOrderApiMappings`/`MlxExprLane::emitMappedCall`): `FULL_SORT`/
  `TAD_SORT` via `mx::sort`; `PAIR_SORT`/`PAIR_TAD_SORT` via one `mx::argsort` + two `mx::take_along_axis`
  (key and companion gathered by the SAME index array, so they stay paired by construction);
  `descending` flips that index (or the plain-sort result) once via `mx::flip` rather than re-sorting.
  `FULL_SORT`/`PAIR_SORT`'s "whole flattened line" reshapes to rank 1, sorts axis 0, reshapes back --
  `legacy_sort`'s own `DECLARE_SHAPE_FN` keeps the input shape, so the native contract is "sort as if
  flattened, same output shape," not a literal rank-1 result. `TAD_SORT`/`PAIR_TAD_SORT` register
  regardless of `region.axes.size()`, but the handler throws for more than one axis (MLX's `sort`/
  `argsort` take exactly one axis, and no transpose+collapse composition for the general multi-axis
  case was verified in this pass); the throw is caught by that row's own admission-time
  `probeEmission` and surfaces as a decline, not a crash. One mapping row is registered per `(storage
  type MLX actually holds via `mlxStorageElements()`, paired, tad)` combination -- the same
  one-row-per-variant idiom a `DELEGATE` vendor already uses.
- **StableHLO** (`StableHloKernelExprEmitter.cpp`, `stableHloOrderApiMappings`/
  `StableHloLane::emitMappedCall`/`emitStableHloSort`): `FULL_SORT` (rank <= 1 only) and `TAD_SORT`
  (any rank, exactly one axis) via a region-bearing `stablehlo.sort` with an ascending `LT` comparator
  over the operand's scalar type, reusing this file's own established `compare()`/`reverseAxis()`
  attribute spelling (`compare_type`/`comparison_direction`, `stablehlo.reverse`'s
  `dimensions = array<i64: N>`) rather than inventing a new one; `descending` calls the SAME
  `reverseAxis` this file already uses for its tensorized scan. `PAIR_SORT`/`PAIR_TAD_SORT` are
  deliberately **not** registered for StableHLO: the dialect's variadic multi-operand/multi-result sort
  assembly (paired block arguments, multiple result SSA names) is a materially different text shape
  than any single-operand pattern already proven in this file, and this pass only reuses proven
  patterns. `FULL_SORT` above rank 1 also declines (thrown, caught by `probeEmission`, surfaced as a
  decline): this lane has no verified reshape-to-rank-1 primitive the way MLX's `mx::reshape` is.

Both lanes needed a `DeviceProfile.apis` entry before `resolveProgramMapping`'s `device.hasApi(mapping.api,
mapping.revision)` check would ever let a registered mapping resolve: `buildMlxDeviceProfile`
(`MlxGraphBackend.cpp`) now sets `profile.apis = {{"mlx.core", 1}}`; `applyStableHloCapabilities`
(`DeviceProfile.cpp`, the one function both the live `PjrtClientManager` registration and the offline
`canonicalProfiles` samples call) now sets `profile.apis = {{"stablehlo", 1}}`. Neither probes an SDK
revision the way `openVinoAvailableApis()` does -- both name this process's own linked/emitted API
text, so revision 1 is a pin on this pass's call/attribute spelling, bumped only alongside a real
grammar change.

**Known, pre-existing limitation this pass does not change:** `StableHloKernelExprEmitter.cpp`'s own
`probeEmission` doc comment states it plainly -- "this lane never builds MLIR IR and has no verifier
of its own... the probe's only check is that the real statement bodies run to completion without
throwing." The new `stablehlo.sort` text is therefore syntax-checked as C++ (the emitter compiles and
the probe's dry run does not throw) but not validated as MLIR by anything in this repository, exactly
like every other `stablehlo.*` fragment this file already emits. Per `backend-coverage.md`'s TPU
guidance, this is IR-construction progress only, independent of the separately-tracked PJRT
buffer-binding/execute stubs (`PjrtClientManager`/`TpuGraphBackend`); it is not a claim of end-to-end
TPU execution.

**Declined, not wired, in this pass (mechanism ready, no verified primitive found):** `ORDER/1`'s
`TOP_K`/`IN_TOP_K` for both lanes -- `mx::topk` and any StableHLO top-k lowering return values without
a verified exact index pairing this pass could confirm agrees element-for-element on tied boundary
values, so both kinds keep declining with their existing `IndexedWriteStageHooks.h` `wholeSpaceReason`,
unchanged. `ATTENTION/1`, `LINALG/1`, `DENSE_RECURRENCE/1`, `SPATIAL_TRANSFORM/1`, `CTC/1`, `LAYOUT/1`,
`RESAMPLE/1`, `PREFIX_SCAN/1`/`FILL/1` all gained the central `route` parameter (so a `TRANSLATE` row
can be registered without another signature change) but no MLX/StableHLO registration: in
particular `LINALG/1`'s `linalg_pivot`/`linalg_layout` attributes encode vendor-specific
pivot/uplo/sign conventions (`PivotEncoding`, `vendorUplo`, `swapUV`, `normalizeRSigns`) this pass could
not verify against MLX's `mlx::core::linalg::{lu,qr,svd,cholesky}` or any StableHLO decomposition
without a build/test cycle, and guessing a wrong convention there is silently-wrong output, not an
honest decline -- left for a pass with build access.

Track A (the companion `DELEGATE`-route registration: passing these same nine builders' `DELEGATE`
output into the `DELEGATION`-kind lanes' `KernelLane` construction -- `OpenVinoKernelExprLane`,
`OneDnnGraphKernelExprLane`, `AclKernelExprLane`, `NnapiKernelExprLane`) remains unimplemented for
every one of §3's nine builders, on every one of those four lanes -- confirmed by an exhaustive
repo-wide grep over each builder's function names: the only non-`impl/` call sites outside this pass's
own MLX/StableHLO registrations are the *eager* `PLATFORM_IMPL` eager files (`ops/declarable/platform/
{armcompute,accelerate,mkldnn,miopen,cudnn}/*`), which consume these builders through a different,
per-op `delegate(...)` wrapper, not through a whole lane's `KernelLane` registration.

This does NOT mean the four lanes pass no 4th `apiMappings` argument at all -- each already does
(`openVinoApiMappings()`, `oneDnnApiMappings()`, `aclPrimitiveMappings()`, `nnapiApiMappings()`), and
each already registers rows built from OTHER central mechanisms outside this section's nine builders:
`StaticViewRegion.h`'s `staticViewRegionMapping` (OpenVINO's `RESHAPE`/`PERMUTE`/`BROADCAST`, oneDNN
Graph's `RESHAPE`/`PERMUTE`; the latter hardcodes `route = ProgramRoute::TRANSLATE` unconditionally and
predates this pass -- the first production precedent of a `DELEGATION`-kind lane consuming a
`TRANSLATE` row), `WindowRegion.h`'s `windowRegionMapping` (OpenVINO's and oneDNN Graph's `CONVOLUTION`/
`POOL`), and `RowDispatch.h`'s `denseContractMapping` (all four lanes' `CONTRACT/1`: OpenVINO `MatMul`,
oneDNN Graph via `appendOneDnnContractMappings`, ACL `NEGEMM`, NNAPI `BATCH_MATMUL`), plus one
hand-built `CALIBRATED_CONTRACT/1` row each for ACL and NNAPI (not from a shared builder at all). None
of these three mechanisms is one of this section's nine; Track A's gap is specifically those nine,
not the registration mechanism itself, which three other region families already prove in production.
This is independent of Track B -- closing it is "per-lane registration using an existing central
mechanism," not new central design.

### 3x. ACL NEON transcendental rows: delegated, untested (user ruling 2026-11-25)

**Decision (user, 2026-11-25):** "Just delegate and leave it arm compute untested for now. I would prefer
to call it than not. Just make sure to document it." The ACL rows whose result is a NEON transcendental
evaluation stay DELEGATED to Arm Compute Library. They are not declined, and they are not recomputed
natively. Their accuracy is UNTESTED: this project has no ARM runner, and no NEON evaluator bound is
declared.

**Rows** (aclOps.cpp, every `approximateTranscendental` ACL mapping, AclStorageClass::FLOAT storage):

| Row | ACL call |
|---|---|
| `acl_activation_tanh` (TANH) | NEActivationLayer TANH(1, 1) |
| `acl_exp_layer` (EXP) | NEExpLayer |
| `acl_activation_elu` (ELU) | NEActivationLayer ELU(alpha) |
| `acl_activation_sigmoid` (SIGMOID) | NEActivationLayer LOGISTIC |
| `acl_activation_softplus` (SOFTPLUS) | NEActivationLayer SOFT_RELU |
| `acl_activation_silu` (SILU) | NEActivationLayer SWISH(1) |
| `acl_activation_gelu` (GELU_SIGMOID) | NEActivationLayer SWISH(1.702) |
| `acl_activation_swish` (SWISH) | NEActivationLayer SWISH(beta) |
| `acl_log` (LOG) | NELogLayer |
| ACL NEGEMM epilogue TANH / SIGMOID | NEActivationLayer after the GEMM |
| `acl_pow` (binary POW) | NEElementwisePower |
| `acl_softmax`, `acl_log_softmax` (NORM/1) | NESoftmaxLayer / NELogSoftmaxLayer (their exp / log) |
| `acl_lrn` (NORM/1 LOCAL_RESPONSE) | NENormalizationLayer (its pow) |
| `acl_batchnorm` (NORM/1 BATCHNORM) | NEBatchNormalizationLayer (rsqrt estimate + Newton: `vinvsqrtq_f32` / `svrsqrte`+`svrsqrts`; was mislabelled exact) |

**Reason:** `TranscendentalUlpBounds.h` declares evaluator bounds only for XLA_TPU, MLX_DEVICE,
CUDA_LIBDEVICE, CUDA_FAST_INTRINSIC and ONEDNN_ELTWISE. Nothing is declared for ACL's own NEON exp, log
or tanh, and no ARM host or CI runner here can measure one. The no-numerics-permission rule would
otherwise mean declining the rows or recomputing them natively. The user chose to call the vendor.

**How it is stated:**
- The rows' mappings carry `TranscendentalEvaluator::ACL_NEON`, an evaluator that deliberately declares
  NO bound.
- `kernelSpecCatalogReport` prints `COVERAGE_DELEGATION_UNTESTED <device> <row> ACL_NEON` for each row.
  It does not print a borrowed `COVERAGE_DELEGATION_ULP`. Before this, the rows were evaluator EXACT and
  inherited the shared compositions' bound, which ACL never runs.
- `KernelCatalogComparison.assertDelegationMatchesNative` still holds shape and dtype for such a row. It
  then prints `DELEGATED-UNTESTED ... max |native - vendor|` instead of asserting a bound, so the first ARM
  CI run produces the measurement.
- Each row's code comment carries the same sentence.

**Structural edges stay native on every row above.** The ruling delegates only the interior accuracy. The
following are discrete native semantics and are recomputed by native's own functor or helper, never a
hardcoded value:
- `vexpq_f32` flushes to 0 below -86.64 and returns +inf above 88.37, where native clamps at ±88.
- `vlogq_f32` decodes the exponent bits; native substitutes `SD_EPSILON` at 0.
- `vpowq_f32` = exp(y·log x).
- Softmax rows whose shift would flush.
- LRN and batchnorm tensors with a non-normal base or `var + eps`.
The bands are documented in aclPrimitives.cpp, citing ACL v25.04 NEMath.inl.

**Not covered by this ruling (exact through the native fix-up, VendorNativeFixup.h):** ACL RELU / CLAMP /
LEAKY_RELU (aclActivationFixup), MIN / MAX (aclBinaryMinMaxFixup) and PRELU (aclPreluFixup). Their NaN,
+/-0 tie and non-normal edges are recomputed natively. Also not covered: the NEGEMM bias, which is added at
storage after the contraction because arm_gemm adds a C operand on the first K pass only (ACL v25.04
`arm_gemm/gemm_interleaved.hpp:896-962`).

**Exit:** an exhaustive binary32 sweep of ACL TANH / EXP / LOG against native on an ARM runner. That sweep
either declares an `ACL_NEON` bound (the DELEGATED-UNTESTED lines then become `COVERAGE_DELEGATION_ULP`) or
shows the rows need the native fix-up. The decision belongs to the transcendental ADR.

## Consequences

- Adding an op that maps onto an existing region gives every backend coverage with no new file.
- A backend is three or four declarative tables plus one executor per family; its graph lane resolves the
  same tables.
- Fixes for known defects come free when the files are deleted: oneDNN log_softmax and MIOpen softmax read
  a dead input; the softmax row policy was missing on four backends (every NORM row now carries `softmax_policy`,
  and `delegationDomainRejection` declines a call holding a row the vendor softmax computes differently, before the
  vendor runs); oneDNN layer_norm is FUSED where native
  is STORED; Accelerate returns KERNEL_FAILURE after admission; MPS conv falls back after admission; ACL
  gather narrows INT64.

## Declared vendor edges replace run-then-overwrite fix-ups (vendor-op ruling 2026-11-28, coordinator 8cdd2974 C)

- **Ruling.** Every vendor op is implemented as the vendor op. A fix-up that ran the vendor and then recomputed some
  elements natively is deleted, and what the vendor computes differently is declared on the mapping instead.
- **Vocabulary** (`graph/kernelspec/VendorEdgeFacts.h`). `ProgramApiMapping::vendorEdges` (copied onto
  `ResolvedProgramCall`, `DelegationNumericsFactEntry` and the sweep's `DelegationResolution`) holds one
  `VendorEdgeFact` per band of the value x it reads (`float(x)`). The fact's operand names x: INPUT0, the call's
  leading operand at the element's index (the default); NATIVE_OUTPUT, native's own result for the element (an
  activation the vendor applies to a value the call holds no operand for, such as a matmul region's unfused
  activation over the matmul output); ROW_MAX, the vendor's maximum over the element's reduction line (an attention
  row's scores); INPUT1, the call's second operand under right-aligned broadcasting (prelu's alpha);
  PRE_ACTIVATION, the value an unfused vendor activation read (a matmul region's own result before it). Each fact has a
  kind, a figure, an optional gradient read (operand 1, INPUT0 facts only), an
  optional output storage it holds for (`storage`, `ANY` by default: a 16-bit store's own behaviour is stated for
  that storage alone, and a family declares one fact list on the mapping of every storage it registers) and a
  one-token source. The kinds:
  - NAN_NOT_PROPAGATED: a NaN x, not carried through.
  - SIGNED_ZERO: the other zero.
  - FLUSH_TO_ZERO: a zero where |native| <= figure.
  - ABSOLUTE: |v - n| <= figure * 2^-23 * max(1, |x|) [* |g|] + one storage ULP, a cancellation band.
  - OVERFLOW_CAP: both at or beyond the figure, one sign.
  - BOUNDARY_PICK: zero or g * figure at a gradient's endpoint.
  - PARAMETER_ROUNDING: a scalar at FLOAT32 where native rounds it to storage.
  - NONFINITE_GRADIENT: a non-finite g times a derivative factor native does not share.
  - NONFINITE_ROW_MAX: a non-finite line maximum (ROW_MAX only), where the vendor's exp(+inf - +inf) = NaN meets
    native's limiting one-hot weight.
  - CLAMP_NAN_PICK: a NaN x where the vendor's clamp returns its bound, the figure (the call's CLAMP_LOW or
    CLAMP_HIGH; oneDNN's clip is min(max(x, lo), hi), and max(NaN, lo) is lo), within one storage ULP.
  - NONFINITE_OPERAND: a non-finite parameter operand (INPUT1 only), which the vendor multiplies by a zero native
    never forms (prelu's alpha * min(0, x) at x >= 0).
  - FLUSHED_FACTOR (C3): the vendor returns m * 0, m the gradient g or x itself, where its exp-built factor flushed
    and native's did not: a zero where |native| <= figure * max(1, |x|) (* |g|), and NaN at an infinite x where
    native's product is that infinity (INPUT0 or PRE_ACTIVATION). The figure bounds native's factor, so one fact
    holds for every swish k, whose flush band in x depends on k.
  `vendorEdgeAccepts` is the one definition of what each kind accepts.
- **Call parameters** (C1 r8). One mapping serves every clamp bound pair and every alpha, so a band endpoint or
  the figure may name a parameter of the call instead of a value (`VendorEdgeParam`: CLAMP_LOW, CLAMP_HIGH,
  ACTIVATION_ALPHA). The parameters resolve per call: the native sweep's `DelegationResolution` carries the facts
  `recordDelegationResolution` resolved from the call itself (`activation_parameters`, `epilogue_parameters`, or a
  value-baked bound through `resolveValueBakedClamp`). Bounds are rounded to the leading operand's storage, the
  value native compares against; the alpha is the FLOAT32 value the vendor multiplies by. A Java parity test states
  the parameters of the call it made (`VendorEdgeContract.CallParams`). A fact the call does not resolve (a
  parameter it does not carry, or an empty band) is not applied, and an unresolved fact accepts nothing, so a
  missing parameter never widens what a comparator accepts. clamp_bp's endpoint tie (BOUNDARY_PICK on
  [CLAMP_LOW, CLAMP_LOW]), lrelu_bp at x = 0 (BOUNDARY_PICK with the call's alpha) and a clamp's NaN pick are the
  facts this makes expressible.
- **Pre-activation** (C2b, coordinator 0a65953d option a). A matmul region's CLAMP under HIGH_BOUND maps a NaN
  pre-activation to native's hi, an output no NATIVE_OUTPUT band tells apart from a finite element clamped there,
  so the region states the vendor's low-bound pick on PRE_ACTIVATION. A NATIVE_OUTPUT pick on the output would also
  accept a real vendor error at x >= hi, and stopping the vendor activation narrows offload. The native helper
  sweep holds native's result past the activation only, and its NativeSlot carries no epilogue to drop: computing
  the un-epilogued contraction there would mean re-running the region's native row without its activation, which
  no row instance can express, and no eager contraction row carries a CLAMP epilogue for the sweep to meet. So the
  sweep skips a PRE_ACTIVATION fact as it skips ROW_MAX, and a comparator that holds the value applies it
  (`KernelCatalogComparison.withDeclaredVendorEdges(..., preActivation)`). The xw_plus_b epilogue probe makes the
  contraction exact (w = [[1]], b = [-0]), so its activation's input is x itself and the activation row's own INPUT0
  facts read it.
- **Readers.** The catalog prints one `COVERAGE_DELEGATION_EDGE` line per fact, and `VENDOR_EDGE_MALFORMED` fails
  the gate on a malformed one (a ROW_MAX operand on any kind but NONFINITE_ROW_MAX, or a gradient read off INPUT0,
  is one). The line prints the operand and the storage after the gradient flag, and a band endpoint or figure that
  names a call parameter prints the parameter's name in that field. The native helper sweep (`compareHelperToNative`)
  sets the accepted elements aside before its measure: a cell whose only differences are declared reads
  `DECLARED_EDGE`, and is reported. The sweep folds no reduction line, so it applies no ROW_MAX fact; the comparator
  that folds the line does. The Java mirror, `VendorEdgeContract`, applies the same rule in parity tests. Outside a
  fact's band, and for an INPUT0 fact on a call whose operands are not one-to-one with its output, nothing changes.
- **What it is not.** A fact describes the vendor; it is not a tolerance on anything else. An element outside every
  band is held to the row's ULP figure and the value-class rule exactly as before.
- **Rollout.** C1 is the vocabulary with no fact declared. C2 deletes the value-class fix-ups (the oneDNN clamp
  family, ACL / Accelerate / cuDNN / MIOpen clamp fix-ups). C2b deleted oneDNN's clampFixup, clampBpFixup,
  leakyReluBpFixup and preluFixup, and declared on the rows, read off oneDNN 3.8.1's x64 kernels:
  - CLAMP forward: CLAMP_NAN_PICK at CLAMP_LOW (clip's maxps(NaN, lo) is lo), SIGNED_ZERO at a zero bound.
  - CLAMP gradient (clip_bwd's (lo, hi] against relu6_bp's open and hardtanh_bp's closed interval): BOUNDARY_PICK
    at each bound, SIGNED_ZERO and NONFINITE_GRADIENT at and outside them, NAN_NOT_PROPAGATED.
  - LEAKY_RELU forward and gradient: the x = +-0 pick (SIGNED_ZERO forward; BOUNDARY_PICK at the call's alpha and
    NONFINITE_GRADIENT backward), NAN_NOT_PROPAGATED backward, and PARAMETER_ROUNDING below zero for BFLOAT16 /
    HALF (the float alpha against native's storage-rounded one). The forward row had run the vendor alone with no
    facts.
  - prelu (one fma(min(0, x), alpha, max(0, x))): NONFINITE_OPERAND on alpha, SIGNED_ZERO on a zero result.
  - Every family: the bf16 store flush.
  The matmul CLAMP / LEAKY_RELU regions carry the NATIVE_OUTPUT forms. No subnormal fact is needed: the eltwise
  and prelu calls run under CpuIslandNativeMathScope (gradual underflow), the pool shares through runShare, the
  calling thread through the primitive's own scope. C2c (same draft) declared HARD_SIGMOID forward:
  NAN_NOT_PROPAGATED (minps(NaN, 1) is 1) and, on HALF / BFLOAT16, ABSOLUTE at 1.25 u / 2^-23 (native's
  storage-rounded 0.2 and its two 16-bit roundings against the vendor's FLOAT32 affine and one store), and deleted
  VendorNativeFixup.h's broadcast drivers, which no fix-up used. C3 (same draft) deleted sigmoidFixup,
  swishFamilyFixup, expFixup, eluBpFixup and softplusBpFixup. exp_compute_vector_fwd builds 2^(n-1) in the exponent
  field, so every exp-built factor is exactly 0 below -86.989, above native's -88 clamp; it clamps x at ln FLT_MAX
  (+inf there), and minps maps a NaN x to ln FLT_MAX, so exp(NaN) is +inf while logistic(NaN) is inf / inf, NaN.
  - SIGMOID: FLUSH_TO_ZERO on x <= -86 at e^-86 (with two 16-bit roundings' room, 1 + 2^-6).
  - EXP: the same flush, NAN_NOT_PROPAGATED, OVERFLOW_CAP from 88 at e^88 (less a bf16 store rounding) and, for
    HALF, from 11 at 65504 (the FLOAT32 result overflows the HALF store where sd_exp<float16> caps).
  - SILU / GELU_SIGMOID / SWISH: FLUSHED_FACTOR over the whole line (native's argument is within 2^-7 of the
    vendor's, so its factor is <= e^-86 wherever the vendor's flushed).
  - elu_bp: BOUNDARY_PICK at +-0 with the call's alpha, NONFINITE_GRADIENT there and under the flush, FLUSH_TO_ZERO
    under the flush at FLT_MAX * e^-86, NAN_NOT_PROPAGATED, PARAMETER_ROUNDING below zero for BFLOAT16 / HALF.
    Native's (dLdz * alphaT) / e^-x overflows where |dLdz * alpha| > FLT_MAX and the vendor's product stays finite;
    that is native's rounding, and no fact excuses it.
  - softplus_bp: FLUSHED_FACTOR (gradient) and NONFINITE_GRADIENT under the flush.
  The matmul SIGMOID regions carry the NATIVE_OUTPUT flush, the SILU / GELU_SIGMOID regions FLUSHED_FACTOR on
  PRE_ACTIVATION. C4 onward deletes the remaining numeric-region fix-ups one family per draft (softplus /
  log_sigmoid, elu, the sigmoid / swish gradients, mish / gelu_tanh, tanh), each fact's figure derived from the
  vendor's formula and witnessed by a measurement.
