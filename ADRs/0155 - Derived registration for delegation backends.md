# ADR 0155: Derived registration for delegation backends

## Status

**Amended (2026-11-25, user ruling): the central numerics permission is removed.** A delegation backend declines only
when the vendor does not implement the op. The approximate-transcendental permission (`approximateTranscendentalsPermitted`,
`approximateTranscendentalRejection`, `ND4J_APPROXIMATE_TRANSCENDENTALS`, `Environment.allowApproximateTranscendentals`),
the subnormal-preservation decline in mapping resolution, and every vendor per-element domain scan (oneDNN eager, ACL incl.
its length floor, Accelerate, the central softmax `delegationDomainRejection`) are gone. `approximateTranscendental` survives
on ProgramApiMapping, ResolvedProgramCall and DelegationResolution as a report fact that selects the parity tolerance
(NumericsPermission.h, TranscendentalUlpBounds.h). Section 9's numerics items below are historical. A second ruling the
same day removes the vendor NaN/tie pick-contract and epilogue-numerics value declines (FusionHazards.h contracts become
report facts).

Proposed. Implemented in large part, verified in code on 2026-11-18:
- the derived delegation path, `graph/kernelspec/DelegationBackend.h`, `impl/DelegationBackend.cpp`,
  `DerivedDelegationHelper.h/.cpp`;
- central-vocabulary region mappings (`*RegionMapping.h`, `ContractRegion.h`, `ElementwiseBinaryRegion.cpp`);
- the `KernelSpecPilots.cpp` pilot.

The earlier status line ("Design only: nothing in this ADR is implemented yet") was stale.

Amended by ADR-0184 (2026-11-18, user ruling):
- A delegation backend is only the list of ops the vendor implements, plus automatic translation of op calls.
- §6's family-declared native completion and §7's `NativeSlotRegion` inside a delegation range are no longer part of
  delegation. A declined op runs outside the delegation lane.
- §8's bit-exact default stands.
- The native edge fix-up named in §6, §6a and Section 9 (`legacyedges::fixupEdges`, `legacy_transform_edges.h`, and
  its activation dispatchers in `ActivationFixup.h`) is removed. A vendor primitive whose kernel differs from native on
  part of the input domain declines, before the vendor call, every call whose operands touch that part, and native
  runs the whole op. The decline is a typed reason from the primitive's own `capability()` admission
  (`platform/VendorDomainAdmission.h`), and a vendor result is never repaired.

Extends ADR-0141 (One Meta Emitter, lowering vs delegation split), ADR-0150 (ops described by shared primitives and contracts) and ADR-0154 (central element types). Generalizes the CPU-MLIR derived eager registration (`registerDerivedMlirHelpers`, `platform/mlir/mlirUtils.cpp:239-266`).

## Context

ADR-0141 splits backends into two lanes:

- **Lowering** backends (Triton, Vulkan, CPU-MLIR, NVRTC, StableHLO, MLX, Hexagon, Level Zero, Metal) generate code from the central KernelSpec body. Op coverage is derived: a row is emitted when its body is expressible on the lane.
- **Delegation** backends (oneDNN, cuDNN, MIOpen, ACL, Accelerate, MPS; OpenVINO, oneDNN Graph and NNAPI as graph-level delegation) call a vendor library that already implements the operation.

Lowering got derived coverage. Delegation did not. There are 310 `PLATFORM_IMPL` registrations across 181 files, and every one is hand-written. Each file repeats the same steps, and the research below shows the steps drift apart even inside one vendor.

### What every delegation helper does today

Every helper in every vendor performs the same eight steps. The research read every oneDNN helper, every cuDNN/MIOpen helper, and the ACL, Accelerate and MPS trees.

| Step | What it is | Where it is centralized today | Where it is still per file |
|---|---|---|---|
| 1. Identity | Which op and row this call is | `EagerIdentity` (`EagerDispatch.h:69`) | `PLATFORM_IMPL(name, ENGINE)` names it by hand |
| 2. Argument decode | iArgs/tArgs/bArgs into geometry, axes, flags | Contract describers: `describeEagerConvolutionContract`, `describeEagerMatmulContract`, `describeEagerNormContract`, `describeEagerReduceContract`, `describeEagerLayoutContract`, `describeEagerLstmLayerContract`/`GruContract`, `describeEagerAttentionContract`, `describeEagerScalars` | cuDNN `reduce.cu` (15 decode sites), `ctcloss.cu` (since removed, together with cuDNN's CTC row; ADR-0184's CTC section records why), all MIOpen convolution/pooling (4 files), all elementwise activations in cuDNN/MIOpen, oneDNN `sdpa.cpp` KV-cache inputs, ACL layout (19 files) |
| 3. Operand admission | dtype, rank, layout, stride limits | `VendorOperandRule` + `vendorOperandRejection` (`VendorAdmission.h:78-109`) | Accelerate `matmul.cpp` (strided BLAS), oneDNN `sum.cpp`, per-op dtype lambdas in deconv/depthwise |
| 4. Capability admission | What the vendor primitive can express for this contract | Nowhere | Every `PLATFORM_CHECK` body |
| 5. Operand binding | Which input/output is which role | `ConvolutionBindings`, `MatmulContract::operandsOf`, `LstmLayerContract` slots | 9 of 10 oneDNN convolution files use literal `INPUT_VARIABLE(n)` / `block.width() > k` (only `deconv3d_bp` uses `contract.bindings`) |
| 6. Build | Descriptors, primitive, algorithm selection | Shared descriptor helpers (`setBlockStrides`, `loadDataToMklStream`, cuDNN RAII descriptors, `getArmTensorInfo`) | Every file builds its own primitive |
| 7. Execute | Engine/stream, workspace, coherence, run | `vendorOpStream` (CUDA vendors), `onednnUtils::getEngine` | oneDNN `sdpa.cpp` and `flash_attention.cpp` create their own engines; streams are created per call |
| 8. Post-pass | Epilogue consume, native edge fix-up (removed by ADR-0184, see Status) | `MatmulEpilogueBinding`, `legacyedges::fixupEdges` | Called by hand in each file |

Steps 2, 3 and 8 are already mostly central. Steps 1, 4, 5, 6 and 7 are what each file still writes. The design makes those derived too.

### API requirements per vendor

These are the requirements a builder must meet. Each is taken from the vendor helper code, not from vendor documentation alone.

| Requirement | oneDNN | cuDNN | MIOpen | ACL | Accelerate | MPS |
|---|---|---|---|---|---|---|
| Storage dtypes | `OneDnnElements` (f32, bf16, f16, s8, u8, s32, f8) | `CudnnElements` | `MiopenElements` | `AclElements` (f32, int32, bool) | none (host C types) | `MpsElements` (f32 only) |
| Compute dtypes | `oneDnnIsaComputes`: f32; bf16 needs AVX512_CORE_BF16; f16 needs AMX_FP16 | HALF/FLOAT/DOUBLE storage; compute is FLOAT except DOUBLE (`cudnnConvComputeType`) | as cuDNN | f32 | f32, f64 | f32 |
| Layout rule | STRIDED (explicit strides) | STRIDED data; DENSE_C filter/bias | none for convolution (packed staging copy) | UNIT_INNER_C, uint32 byte strides | DENSE_C; BLAS needs positive strides | DENSE_C; STRIDED for `batched_gemm` |
| Rank limit | 6 (`getFormat`) | descriptor Nd | 4D bridge | `arm_compute::MAX_DIMS` | none | 2-4 |
| Descriptor style | `memory::desc` with `format_tag::any` for the primitive, user desc with real strides, reorder only if they differ | Nd descriptors from real strides, RAII wrappers | packed device copy (`MIOpenOperand`) | `TensorInfo` with explicit strides; `import_memory` zero-copy unless padded | raw pointer + stride + count | copy into `MTLBuffer` |
| Weight format | `oihw`/`oidhw`/`goihw`; wFormat 0/2 remapped by stride permutation, no copy | wFormat 0 must be repacked dense; 1/2 must match data layout | repack | per op | BNNS CHW only | n/a |
| Padding | asymmetric `padding_l`/`padding_r` | symmetric only; CAUSAL pre-padded into the buffer | symmetric | per op | symmetric only (BNNS) | per op |
| Algorithm choice | inside oneDNN | capture-aware: heuristic under capture, exhaustive Find otherwise, process cache keyed on descriptors (`cudnnUtils.cu:393-525`) | always Find, MIOpen's own find-database | configure-time | n/a | n/a |
| Workspace | library-managed scratchpad | `PointersManager::allocateDevMem` (capture-aware) | `hipMallocAsync`, raw `hipMalloc` on cache miss | allocate or import | n/a | n/a |
| Stream | fresh `dnnl::stream` per call, `wait()` before return | `vendorOpStream`, handle rebound per call | `vendorOpStream` via bridge | synchronous `run()` | synchronous | `commit` + `waitUntilCompleted` |
| Built-artifact cache | none (oneDNN internal primitive cache, capacity 2048); attention files have their own shape caches | algorithm only | MIOpen find-database | graph backend caches by shape; eager configures per call | n/a | none |
| Fused epilogue | post-ops: native bias argument, `binary_add` residual, eltwise activation (`appendOnednnEpiloguePostOps`) | `cudnnConvolutionBiasActivationForward`, else separate adds | epilogue admission present | activation info | n/a | RELU + residual only |
| CUDA graph capture | n/a (CPU) | safe by construction | unsafe (Find, raw `hipMalloc`); unreachable today only because ZLUDA has no CUDA graphs | n/a | n/a | never (host wait) |

NNAPI has no eager leg (no `PLATFORM_IMPL`, no element map). It is graph-only delegation through its lane tables and stays out of eager registration.

### Family coverage per vendor

| Family (KernelCategory) | oneDNN | cuDNN | MIOpen | ACL | Accelerate | MPS |
|---|---|---|---|---|---|---|
| CONVOLUTION (conv, deconv, depthwise, pooling) | 10 files, all on `ConvolutionContract` | on contract | not on contract | on `armConvolutionContract` | BNNS family builder | conv2d |
| MATMUL (matmul, xw_plus_b, batched_gemm) | on `MatmulContract` | none | none | on contract | BLAS, own checks | matmul, batched_gemm |
| NORMALIZATION (batchnorm, layer_norm, softmax, lrn) | on `NormContract` / `NormArguments` | on contract | on contract | decode central, execution hand-built | none | none |
| REDUCTION | on `ReduceContract` (sum, mean, prod) | not on contract (`reduce.cu`) | none | excluded on purpose (accumulation order unproven) | full reduction only | none |
| ELEMENTWISE / COMPARISON / LOGICAL | 4 macro ops, about 12 hand-written | hand-written, no contract | hand-written | 10 on the expression lane, 15 still hand-written duplicates | arithmetic on central rule | none |
| SHAPE_MANIPULATION / DATA_MOVEMENT | `LayoutContract`; `transpose` has no oneDNN call; `reshape`/`expand_dims` always disabled | spatial transformer | none | `armLayoutContract` used by `flatten` only | none | none |
| Recurrent (DenseRecurrenceExpansion) | lstmLayer, gru, gruCell on contract | lstmLayer, gru, rnn on contract | none | none | none | none |
| FUSED_ATTENTION | sdpa (partly on contract), flash_attention (on contract) | none | none | none | none | attention |

### What the research found besides coverage

- **Helpers that are not delegation.** oneDNN `transpose.cpp` makes no oneDNN call: it is native `permute` + `assign`, kept after the oneDNN reorder produced wrong values for permuted views. oneDNN `reshape` and `expand_dims` have `PLATFORM_CHECK` bodies that always fail, so their implementations never run.
- **Documented exclusions with measured reasons.** oneDNN: reduce_max/min (NaN position-dependent), forward sigmoid and tanh (`eltwise_logistic` / `eltwise_tanh` are polynomial approximations, one ulp from native at sigmoid(6.0f) and tanh(-1.375f), inside any fix-up's trusted domain), tanh_bp (up to 9522 ulp), sigmoid_bp (up to 112 ulp), sinh (cancellation), expm1/log1p (no primitive), forward log_softmax (`eltwise_log` about 2^-18 from f64), flash_attention_bp (no fused backward). ACL: reductions, gather/scatter. These must stay excluded, and the reason must survive the migration.
- **Hybrid execution.** oneDNN elementwise runs a native edge fix-up after the primitive (`legacyedges::fixupEdges`; removed by ADR-0184, see Status). oneDNN softmax runs a native row correction. oneDNN batchnorm_bp computes the second term natively. A builder needs a post-pass slot, not a bypass.
- **Engine and stream drift.** `sdpa.cpp` and `flash_attention.cpp` construct their own `dnnl::engine{cpu, 0}` instead of the `LaunchContext` engine; `sdpa.cpp` caches a thread-local stream and `flash_attention.cpp` does not. `flash_attention.cpp` puts `isCausal` in its cache key but never adds a mask (causal calls are declined in `PLATFORM_CHECK`). Fixed ahead of the pilot (syntax-checked, not yet built): both attention caches use the `LaunchContext` engine and are leaked like it, and `flash_attention.cpp` drops the unused flag and fails closed on a masked call.
- **Per-direction coverage gaps inside one op.** Forward `deconv2d`/`deconv3d` admit f32 and int8 but not bf16, while their backward helpers admit bf16 (`deconv2d.cpp:73-96` builds no bf16 forward descriptor; `:586-597` admits it backward). Admission and execution agree in each direction, so this is a coverage gap, not a wrong result. Its forward dtype mapping also has an f16 branch the check never admits. Both directions use the deconvolution primitives (`deconv2d.cpp:311-327`); an earlier reading that `deconv2d_bp` used convolution-backward was wrong.
- **Two translations of the same tensor.** ACL builds `TensorInfo` twice: `getArmTensorInfo` (eager, padding-aware) and `AclGraphBackend::getTensorInfo` (graph, dense-only).
- **Not a bug, checked.** oneDNN `conv3d.cpp:79` hard-codes f32 memory descriptors, but its `PLATFORM_CHECK` admits through `ONEDNNStream::isSupported`, which is f32-only, so the two agree.

## Decision

### 1. Vendor tables are keyed on central vocabulary, never op names

A delegation vendor describes what it can do in terms the KernelSpec core already defines:

- **ELEMENTWISE / COMPARISON / LOGICAL**: patterns over the row's `ExprGraph` body (an `ExprOp` node, or a small fixed composite such as `x * sigmoid(beta * x)`), each mapped to one vendor operation with its parameters bound from the body's literals and scalar parameters.
- **REDUCTION**: the row's reduce monoid and expansion (SUM, MEAN, PROD, NORM1, NORM2, VARIANCE...).
- **NORMALIZATION**: `NormExpansion` (SOFTMAX, LOG_SOFTMAX, LAYER_NORM, BATCH_NORM, LRN).
- **MATMUL**: `MatmulExpansion` plus `MatmulContract` kind.
- **CONVOLUTION**: `ConvolutionExpansion` plus direction (forward, backward-data, backward-weights) and pooling algorithm.
- **SHAPE_MANIPULATION / DATA_MOVEMENT**: `LayoutExpansion`.
- **Recurrent**: `DenseRecurrenceExpansion`.
- **FUSED_ATTENTION**: `AttentionContract` features (causal, window, bias, GQA, cache).

This is the same rule Vulkan follows: Vulkan translates a row because its body is made of ops Vulkan can emit, not because someone wrote a Vulkan file for that op. A delegation vendor covers a row because the row's central description matches a vendor pattern. A new op whose body is `max(x, 0)` gets oneDNN, cuDNN, MIOpen and ACL coverage with no new file, wherever each vendor's mapping for that pattern is exact.

**The table entries are the existing `ProgramApiMapping` (`KernelTemplates.h:1667-1707`), not a new type.** The graph-level delegation lanes already use this mechanism (`OneDnnGraphKernelExprLane.cpp:1982,2325-2352`, `OpenVinoKernelExprLane.cpp:3102-3111`, `AclKernelExprLane.cpp:1407-1427`, `NnapiKernelExprLane.cpp:1479-1556`):

- `dispatchProgramMetadata(dispatch)` (`RowDispatch.h:458-466`) projects a slot into a central **semantic region**: a key such as `CONVOLUTION/1` or `CONTRACT/1`, member-local inputs and outputs, and resolved attributes. A lane never interprets raw iArgs.
- A vendor registers `ProgramApiMapping`s with route `DELEGATE`. Each one names the region key it implements, the API entry, the API operand and result order (as central ordinals), how each API attribute is projected from a central attribute or literal, equality constraints in central vocabulary, and compute/storage dtypes. Omitting a semantic attribute is a rejection, never an API default.
- `resolveProgramMapping(dispatch, mappings, call, rejection)` (`RowDispatch.h:577`) picks the first matching mapping and produces a `ResolvedProgramCall` (`KernelTemplates.h:1723-1735`). That call carries API-ordered operand and result descriptors, attributes, and a `fingerprint` covering the mapping, its values and the device capabilities. It has no row, slot or op identity.
- Shared tuple builders already exist for two families: `windowRegionMapping` (POOL/1, CONVOLUTION/1) and `denseContractMapping` (CONTRACT/1), plus `decodeWindowRegion` / `windowWeights` / `windowMaxSeed` to decode a resolved window call once for every lane. `windowRegionMapping` took a `WindowRegionTuple` with no dtype of its own (every entry was implicitly FLOAT32, hardcoded as `f32` inside the builder); it now takes `storage`/`compute` fields on the tuple (both default FLOAT32, so every existing POOL/CONVOLUTION caller is unchanged) so a vendor can register HALF/DOUBLE/BFLOAT16 pool entries. For a POOL tuple the two MUST agree: `compute` names the operand storage type the vendor primitive is registered for (`PoolingTemplates.h`'s `PoolingProgram::computeType()`, `backward() ? gradientType : contract.inputType`), NOT the accumulation dtype. The accumulation is `kWindowPoolAssociationPolicy`'s "ascending_spatial_taps_accumulator_type_round_once/2" (revised from "storage_round_each_step/1", which had been false for the forward since `PoolingProgram::sumType()` became `accumulatorType`): native folds every window sum, forward and backward, in AccT = `AggregateType<T>` (f32 for HALF/BFLOAT16) in ascending tap/window order and rounds to storage once (`convolutions_pooling2d/3dBP.cpp` dense AccT plane; the CUDA gathers' AccT accumulator; `PoolingTemplates.h`'s part-2 gather in `sumType`). A vendor meets that inside its own lowering, never by registering a second compute type. oneDNN HALF/BFLOAT16 pooling backward stages its operands to and from f32 with the framework's own casts (artifact-owned staging, allocated once per call geometry; operand addresses are still rebound per run, Section 5), runs on f32 descriptors, and chooses its implementation by walking `next_impl()` past `jit:*` (whose backward folds a row's windows in descending ow) to simple_nchw / simple_nhwc (undilated) or ref:any (dilated), which fold each gradient element in native's order: an f32 plane, ascending (od, oh, ow), `f32(d)/n`, one rounding. Perf cost: the jit backward is vectorised over blocked channels, while simple_* vectorise only over channels (nhwc) or not at all (nchw/ref) and add the f32 staging copies; expect several-fold slower pool BP for HALF/BFLOAT16 on this lane, accepted for exactness. Because the backward primitive only ever sees f32, the HALF/BFLOAT16 backward rows are registered on every ISA; the forward rows stay ISA-gated (they run at storage type). FLOAT32 keeps `jit:*` pending the FLOAT32 association probe. cuDNN computes pooling in f32 through `RESAMPLE_COMP_TYPE`. (CONVOLUTION's causal/temporal `accumulatorType` widening in `ConvolutionContract.cpp` is a separate, convolution-only fact; the general spatial POOL/CONVOLUTION path leaves `accumulatorType` at its default `UNKNOWN`, i.e. centrally unconstrained.) A `storage != compute` pool tuple is not asserted against at registration (table construction has no decline channel); it simply never resolves, because `dispatchProgramMetadata`'s window branch always projects `compute_type` as the pool's own storage type -- declining is the safe failure mode.
- `elementwiseRegionMapping` (ELEMENTWISE/1) is keyed on `classifyActivationDispatch` alone, so it could only ever express one MAP body shape: an activation. A plain unary math primitive (abs, neg, sqrt, square, rint/round, reciprocal, and the transcendentals exp/log/expm1/log1p/sin/cos/tan/asin/acos/atan/sinh/cosh/asinh/acosh/atanh) has no activation semantics and was unreachable through ELEMENTWISE/1 at all. `dispatchProgramMetadata`'s MAP case now also tries `classifyUnaryMathDispatch` (structural, keyed on `KernelExpr.h`'s `ExprOp` -- reused, not a parallel enum) when the activation classifier declines a one-stream body, and the region carries a new `elementwise_body` attribute (`ElementwiseMapBody::ACTIVATION` / `UNARY_MATH`) so the two shapes can never cross-match. `elementwiseRegionMapping` now pins `elementwise_body = ACTIVATION` (every entry it builds always was that shape); the new `unaryElementwiseMapping(api, entry, revision, ExprOp, storage, compute, approximateTranscendental)` builder is `UNARY_MATH`'s sibling. The same MAP case also now splits on tensor-stream count onto `ElementwiseBinaryRegion.h`'s `ELEMENTWISE_BINARY/1` (two streams) before falling into the one-stream ACTIVATION/UNARY_MATH path -- all three shapes are mutually exclusive by construction (stream count, then `elementwise_body`).
- `ints`/`text`/`reals` (the `ProgramAttribute` builders every mapping/projection function above uses) were anonymous-namespace, single-TU helpers inside `RowDispatch.cpp`. They are now also exposed with external linkage as `programInts`/`programText`/`programReals` (declared in `RowDispatch.h`, thin forwarders to the original internal-linkage functions so the 120+ existing call sites inside `RowDispatch.cpp` are untouched) so another region-projection file (`ElementwiseBinaryRegion.cpp`, a future `NormRegion.cpp`) shares the one implementation instead of a per-file copy.
- The MATMUL region projection's "does this contraction carry a real epilogue" test used `!p.epilogue.empty()` as a proxy. `matmulGemmProgram` (`MatmulContract.cpp`) always builds at least a one-node identity epilogue graph (`return g.input(0);`, pushed as an `ExprOp::INPUT` node), so that proxy was never true: it could not tell a bare GEMM (alpha=1, beta=0, no bias/activation) apart from a real epilogue, and the bare case fell into the "composite contraction requires central prologue/fold/contract/epilogue regions" decline on every row -- `denseContractMapping` (CONTRACT/1) was consequently unreachable for MATMUL. The projection now reuses the REDUCE/1 projection's own bare-input predicate (`reduceGraphIsBareInput(p.epilogue, 0)`) to classify an identity epilogue as "no epilogue": a plain GEMM projects CONTRACT/1, and an alpha/beta GEMM (or any other recognised epilogue family) still projects CONTRACT_EPILOGUE/1 exactly as before. `classifyMatmulContractEpilogue` / `epilogueFamily` already correctly classified a truly-identity descriptor as `EpilogueFamily::NONE` (`EpilogueDescriptor.cpp:725`); the defect was purely in the outer gate that decided whether to consult them at all.
- `resolveProgramRegionMapping` / `resolveProgramMapping` took an implicit "the approximate-transcendental permission is always real" assumption. The registration-time structural probe (`DerivedDelegationHelper.cpp`'s `sampleResolvesMapping`, Section 9 item 4) used to force the process-global permission on for the probe's duration and restore it after (`ForceApproximateTranscendentalsForProbe`, a deleted RAII guard) so a mapping gated on the permission would still register a census entry; deferred providers register lazily, so this could race with another thread's real admission check and let it observe a permission the user never granted. Both functions now take a trailing `enforceNumericsPermission = true` parameter; every real-call site keeps the default, and the probe passes `false` instead of touching global state, so the permission is never relaxed except for the exact call it is actually evaluating.

This is the "validation and argument ordering centralized" requirement, already built and proven on four graph lanes. Eager delegation reuses it unchanged. The work is:

1. **Missing region projections.** `dispatchProgramMetadata` projects CONTRACT/1, CONTRACT_EPILOGUE/1, PREFIX_SCAN/1, RESAMPLE/1, POOL/1, CONVOLUTION/1, FILL/1, SCALAR_FILL/1 and VIEW/<name>/1 today. REDUCE, NORM, elementwise MAP, attention and recurrent regions return "family still needs a central projection". Each new projection is central work done once, and immediately usable by both graph and eager delegation.
2. **Per-vendor mappings.** The eager vendors (oneDNN primitives, cuDNN, MIOpen, ACL eager, Accelerate, MPS) register `ProgramApiMapping` lists, as the graph lanes do.

Two vendor facts have no field in `ProgramApiMapping` today. Both stay vendor-side, keyed by the same semantic region and constraints, so they never become op-name keys:

- **Trusted domain**: inputs where the vendor result is not proven equal to native; the post-pass reruns the native functor there (Section 6).
- **Exclusion reason**: a semantic and constraint combination the vendor declines, with the measured reason. An exclusion is an entry with a reason, not a missing entry. That keeps the measured reasons in Section "What the research found" in one queryable place, and lets coverage reporting (ADR-0151) show "excluded: tanh_bp, 9522 ulp" instead of "not covered".

### 2. One family builder per vendor per family

```cpp
class DelegationFamilyBuilder {
 public:
  // Step 4: what the vendor primitive can express for this decoded contract and these
  // operand layouts. Pure: no allocation, no vendor call that executes anything.
  virtual std::string capabilityRejection(const DelegationCall& call) const = 0;
  // Step 6: build the vendor artifact (primitive / descriptors / function chain /
  // algorithm choice) for the call's shapes. Never reads live buffer contents.
  virtual DelegationArtifact* build(const DelegationCall& call) const = 0;
  // Step 7: bind the live buffers and run the artifact on the vendor runtime.
  virtual Status execute(DelegationArtifact& artifact, const DelegationCall& call) const = 0;
  // What this builder needs from the runtime (Section 5).
  virtual DelegationRuntimeNeeds needs() const = 0;
};
```

`DelegationCall` is assembled by central code and is the only thing a builder sees:

- the `ResolvedProgramCall` (API entry, attributes, API-ordered operand and result descriptors, fingerprint);
- the live `NDArray*` operands and results in API order, taken from `ResolvedProgramCall::inputs` / `outputs` (step 5), never by `INPUT_VARIABLE(n)`;
- the `VendorTensorLayout` of every operand;
- the `EagerInvocation`, for the epilogue offer and the random generator only.

Builders are where vendor knowledge lives: oneDNN's `format_tag::any` + reorder, cuDNN's CAUSAL pre-pad, ACL's import-or-copy decision, Accelerate's stride arguments. The existing shared helpers (`setBlockStrides`, `loadDataToMklStream`, `appendOnednnEpiloguePostOps`, cuDNN RAII descriptors, `pickConvAlgo`, `getArmTensorInfo`, `bnnsConvolutionForward`, `poolingONEDNN`) become the builders' internals. The research shows two families are already almost in this shape: oneDNN pooling (four thin callers of `poolingONEDNN` sharing `checkPoolingONEDNN`) and oneDNN elementwise (`DEFINE_MKLDNN_ELTWISE_*` stamping a check/run pair from one line).

### 3. The admission stack is fixed and central

`isUsable` for every derived helper runs the same stack, in this order, and returns the first rejection:

1. **Identity.** The row resolved (`EagerIdentity::rejection` empty).
2. **Region.** `dispatchEager` produced a program and `dispatchProgramMetadata` projected a semantic region (its `reason` otherwise).
3. **Mapping.** `resolveProgramMapping` matched a vendor `ProgramApiMapping` (its `rejection` otherwise), and no vendor exclusion covers it.
4. **Operands.** `vendorOperandRejection` with the vendor's rule for this family. A family may declare a second rule for an operand group (an integer index operand, a BOOL output), as `VendorAdmission.h` already allows. Accelerate BLAS gets a `POSITIVE_STRIDED` layout rule added to `VendorLayoutRule` instead of bypassing the central rule.
5. **Capability.** `DelegationFamilyBuilder::capabilityRejection`.
6. **Work floor.** The vendor's amortization threshold for the family (oneDNN none; Accelerate `kAccelerate*MinElementsPerThread`; ACL `kArmLegacyTranscendentalMinLength` for its direct NEON-polynomial helpers; MPS `kMpsMin*Work`), moved from the files into the vendor table. A lane-backed vendor whose lane decides a row can never win excludes it instead (Section 4).

No step may be skipped and no builder may add a step. Admission that is not expressible in this stack is a missing central fact, and gets added to the contract or the operand rule.

### 3a. Steps 1-3 are resolved once per call key (2026-11-13)

An eager call re-ran identity, describe, dispatch, MaterializedPlan, region mapping and the uncovered-output check on every invocation, even when it was identical to the previous one. On a CPU host this was the largest part of a lone op's dispatch: about 40% of a 1x768 `add` (perf, DWARF call graph). These steps are a function of the call's layout, arguments and declared controls only. They are not a function of its data:

- **The invariant.** `describeBoundSlot` reads the values of a `SOURCE_PLACEHOLDER` operand only when it is a declared shape-value input. That is the same rule `describeSlot` applies to a non-constant plan source. `resolveDelegationCall` binds every operand as `SOURCE_PLACEHOLDER`.
- **Enforced by a test.** `DelegationValueSweepTest#delegationAdmissionReadsOnlyDeclaredControlValues` runs every registered helper over three value classes per layout. It fails if a resolution held a value of a non-control operand, or if one (engine, row, dtype, shape) group resolved two fingerprints for different data. A value-baked operand (Section 6a, ADR-0159) keys its artifact through `valueBakedCacheKeySuffix`, which reads the array, never the description.
- **Proven before it was fixed.** On the build before the rule, 3539 resolutions read data values, and no fingerprint depended on them. With the rule, the sweep's admission is identical cell for cell (156 reported cells, 127 rows, the same verdict totals). `KernelSpecLaneRowParityTest` for gather, gather_nd, where_np, onehot, pad and the twelve scatter rows is unchanged (1234 cases, case set identical).

So `resolveDelegationCall` keeps the result of steps 1-3 per key, whether the call was admitted or declined:

- **The key.** The helper's mappings, executor and device (each helper owns its own for the life of the process), the op identity, the output count and the numerics-enforcement flag. Then:
  - `DispatchEpoch::fingerprint()`, which covers every mutable routing input admission reads live;
  - every input's and output's complete shape information;
  - which operands share storage or a bound pointer (the test `describeSameInputViews` applies);
  - the op's integer, floating, boolean, data-type and string arguments, bit for bit;
  - the host-current values of every input the op's descriptor may declare a shape-value control.
- **What still runs on every call.** Step 5 and the per-call work: the executor's `capabilityRejection`, which can read a value-baked operand's host residency; the materialized scalar operands; the API operand lists; the resolution capture.
- **Bounds.** The map is dropped when it reaches 4096 entries, and when helpers are registered. A lane table registered after a key resolved is not seen by that entry. Lane tables register from their backends' static initializers, before any call.
- **Validated (CPU build 52, nd4j-native).** `DelegationValueSweepTest` is identical to the build before the cache: all 2120 `DELEGATION_VALUE` lines (totals, cells and row summaries) match, with the same 13 pre-existing oneDNN `MISMATCH` cells. `KernelSpecLaneRowParityTest` over the seventeen rows above passes 1234 of 1234 on both builds. Two case labels moved from `SUPPLY` to `CENTRAL_TYPED_ADMISSION` (OpenVINO `pad`, HALF and BFLOAT16). That came from a lane change in the same build; the coverage census does not call `resolveDelegationCall`.
- **Profiled.** A DWARF call-graph profile on build 52 covered a lone `add` of [1, 768] at one thread. `resolveDelegationCall` fell from 23.5% to 9.1% of each call (inclusive). Program and region mapping, dispatch and description no longer appear (each below 0.8%), and the key costs 1.2%. What remains is mostly the executor's per-call `capabilityRejection` (6.2%). Most of that is `decodeElementwiseBinaryRegion` re-decoding the cached call (5.8%), which depends on the call alone.
- **Wall clock.** The wall-clock effect is unknown. A lone-op probe (`SameDiff.output` in a 3 s loop) on the shared build host varied by up to 60% between two runs of one build. It was faster on b52 for compute-bound cases too, which admission cannot explain. Run-to-run noise is larger than the expected gain, so measure the effect with a profile on a quiet host, not wall time. The same probe also showed that `InferenceSession`'s `DSP_ENTRY` line was logged at INFO once per inference call (38749 of about 39k log lines). It is now a debug line.
- **Region decode without a map (CPU build 55).** Each region decoder (`ElementwiseBinaryRegion.cpp`: elementwise binary, binary idiom, activation gradient and ternary select) used to build a `std::map` from attribute name to attribute on every call. That accounted for 84% of `decodeElementwiseBinaryRegion`'s profile samples. The decoders now search the call's short attribute and constraint lists in place. Lookup order is unchanged: an attribute takes precedence over a constraint of the same name, and the first duplicate attribute rejects the call, as the map's `emplace` did. Build 55 is the first build with this change. It also changed the input dtypes (a cross-tree dtype-widening set built in the same build), so `DelegationValueSweepTest` is not line-identical to build 52. There are 21350 cells instead of 20736, from the wider dtype set, and the test is unchanged. The oneDNN `MISMATCH` count fell from 13 to 8. Every changed row comes from that set: `cast`, the attention family, the distillation KL loss gradient and the strict transforms. No elementwise-binary, idiom, activation-gradient or ternary-select row changed. `KernelSpecLaneRowParityTest` over the seventeen rows passes 1234 of 1234, and all 197 coverage lines match build 52.
- **Plan-side per-call costs (CPU builds 55 and 58).** The same lone-`add` profile found three costs in the CPU plan, outside delegation, all paid on every execution. (1) `getGraphBackendCandidates` never cached an empty answer. In SLOT_BY_SLOT no backend's `isResolvable` accepts the mode, since each one depends on the execution mode alone. So every execution rebuilt the backend catalog twice and probed each backend's availability. An empty result is now cached when no catalog backend resolves the mode. The mode and priority setters already reset that cache, and a backend that resolves the mode but is not yet available still causes a retry. (2) The per-step reclaim of CPU intermediates copied the protected-weight set. (3) It also built a new hash set of live buffers. It now reads the protected set in place and keeps the live buffers in a sorted vector reused by the thread. On build 58 (fixes 1 and 2 plus the region decode above), the profile shares fell from 10.9% to 0.2% for `getGraphBackendCandidates`, from 7.6% to 1.2% for the region decode, and from 4.9% to nothing for the set copy. `resolveDelegationCall` is now the largest admission cost at 11.6% of a smaller total. Its biggest part is the copy of the cached call into each call's freshly allocated `AdmittedCall`. On build 60 the live-buffer hash set dropped out of the profile entirely (3.55% to 0).
- **Reused admitted calls (CPU build 62).** Admission now takes its `AdmittedCall` from a small per-thread pool (at most four) and returns it when the call has run or the admission scope drops it. A reused call keeps the capacity of its vectors and strings. Assigning the cached resolution into it therefore copies values in place, where a fresh object had to allocate every attribute, descriptor and string again. Every resolution assigns the whole call before the call is used. Operand lists and scratch are cleared on release. No executor keeps the address of a call. Over the same lone-`add` window, the attribute-vector copy fell from 2.65% to 0.19%, the descriptor copy disappeared, and `resolveDelegationCall` fell from 10.6% to 7.3%. Most of what remains is the executor's per-call `capabilityRejection` (3.8%). `DelegationValueSweepTest` on build 62 differs from build 55 only in rows that peer commits in the same interval explain (LRN native NaN cells, the LSTM and GRU approximate-math permission, and the attention double-precision reference). That is evidence the pool changes no result.
- **Unzeroed guard padding (CPU build 63).** In the same window, a `memset` called directly from `DataBuffer::allocatePrimary` took 5.74% of samples, out of 8.8% for the whole JNI `allocateDataBuffer`. The cause was the allocation macro. `ALLOCATE` (`internal_alloc_host`, `system/op_boilerplate.h`) zero-fills every byte requested, and `allocatePrimary` requested the data plus the 64 KB `HOST_ALLOC_PADDING`. The build 62 binary therefore did `new[](len + 0x11001)` followed by `memset(ptr, 0, len + 0x10000)`. A 3 KB `add` output zeroed about 67 KB, and every page of its padding became resident. That undid the intent stated in `CanaryConstants.h`, which writes only the 4 KB canary prefix so that a buffer does not cost length + 64 KB of RSS. Heap primaries now come from `allocateCanaryPaddedHostBuffer` (`system/CanaryConstants.h`, which only eight translation units include). It uses the same allocator and size as the macro's heap branch, so `RELEASE` frees it unchanged. It zeroes only the data and writes the canary. It is used by `allocatePrimary` and by the CPU, Vulkan and CUDA `expand`. Workspace allocations still go through `ALLOCATE`, and new buffers still start zeroed. A failed allocation now throws, where `aligned_alloc` returning null used to crash in `memset`. The build 63 binary shows `memset(ptr, 0, len)` followed by one 4096-byte canary loop. The same build gates the four per-execution EXECUTE diagnostics in `DynamicShapePlanExecutor.executeNativeLocked` behind one `isEnabled` read. Their messages used to be concatenated on every call and then dropped when EXECUTE was off. On build 63, `DelegationValueSweepTest` is identical to build 62: the same totals, and the same two oneDNN cells, `batched_gemm` F32 with an F64 alpha and `lrn_bp` F32. Both predate build 55 and have open fixes. `KernelSpecLaneRowParityTest` over the seventeen rows passes 1234 of 1234 with unchanged coverage. `GraphBackendAutoSelectionUnchangedTest`, `DspLifecycleValidationTest` and `DspSlotLifecycleAuditTest` run 447 tests with no failures and the one skip build 60 had. The profile share after the fix has not been measured yet.
- **One region decode per call (CPU build 66).** The build 58 profile left `capabilityRejection` as the largest per-call admission cost, and most of it was a vendor primitive decoding its region from the resolved call. About 50 primitives across oneDNN, MIOpen, cuDNN, cusolver, Accelerate, ACL and MPS then decoded the same region again in `run()` (or `runWithEpilogue()`). A region is a function of the call alone, and the call does not change between admission and execution, so the second decode repeated the first:
  - **The state.** Each resolution now carries a `DelegationCallState` (`graph/kernelspec/DelegationCallState.h`): the pooled `AdmittedCall`, each composition step, and a local one for the 3-argument entry points. `VendorPrimitive` gained `capability` and `run` overloads that take it, plus a `runWithEpilogue` overload. The defaults forward to the existing forms, so a primitive that decodes nothing twice is unchanged.
  - **Who resets it.** `resolveDelegationCall`, `releaseAdmittedCall` and `admitComposition` reset the state before a new call is assigned. Nothing decoded for one call can reach another.
  - **The base class.** A converted primitive derives from `StatefulVendorPrimitive`. Its plain forms are `final` and its stateful forms are pure, so a converted class cannot silently inherit an admit-everything 3-argument `capability`. cuDNN and MIOpen each get a stateful twin of their replay base, so they keep the single `replaysWithoutHostRerun` answer.
  - **How a region is read.** A primitive reads its region through `state.region<R>(call, decoder)` from both methods, using one file-local helper. A slot is keyed on the region type and the decoder's type, because `decodeElementwiseBinaryRegion` and `decodeBinaryIdiomRegion` both return an `ElementwiseBinaryRegion` with different meanings.
  - **Activations.** The central `OfferedActivationRegion` / `decodeOfferedActivationRegion` wraps `decodeOfferedActivation`'s out-parameters as one value, so the activation primitives (oneDNN eltwise, MIOpen, cuDNN, Accelerate, ACL) take part. A path that resolves a value-baked CLAMP copies the descriptor, because `resolveValueBakedClamp` writes the bounds into it.
  - **Not converted.** Primitives that decode in only one method are unchanged: ACL Gemm, Accelerate Matmul and Cast, ACL Select and Cast, MPS Matmul and oneDNN squared difference. The oneDNN reduction is also unchanged: its axis decode depends on the operand rank, not on the call alone.
  - **Registration fix in the same build.** CPU build 65 compiled the refactor, but core KernelSpec registration failed on it. Two new `ggml_qmatmul_lora` rows were category rows that declared `.scalar("scaling", ...)`, and `KernelSpec` validation rejects any scalar on a row with no body. Every DSP plan and delegation catalog failed with it. The rows now pass their required tArg through `.sampleTArgs({1.0})`, as other category rows do (`batchnorm`). Build 66 is the first build with both changes.
  - **Validated (CPU build 66, nd4j-native).** `DelegationValueSweepTest` passes, 2 of 2. The cell count is unchanged from build 63 (21164), and all 127 row summaries are line-identical except two, both explained by peer fixes in the same interval. `batched_gemm` now declines its four cells with an F64 alpha or beta that float cannot hold exactly (`batchedGemmScalarExactInFloat`). `lrn_bp`'s native-NaN cell moves from `MISMATCH` to `BOUNDED`. That clears both oneDNN `MISMATCH` cells build 63 carried. Every row a converted primitive serves is unchanged: elementwise binary and idiom, prelu, cast, the activation family including `clipbyvalue`'s value-baked CLAMP path, convolution, pooling, LRN, batch norm, softmax, select, the index-read rows and attention. `KernelSpecLaneRowParityTest` over the seventeen rows above passes 1234 of 1234, with the same 197 coverage lines as build 63. `GraphBackendAutoSelectionUnchangedTest`, `DspLifecycleValidationTest` and `DspSlotLifecycleAuditTest` run 447 tests with no failures, and the same one skip as build 63.
  - **CUDA.** The refactor's CUDA side compiles and links in the plain `cuda` flavor. A peer's CUDA build of the same tree failed only while installing its assembly zip (the disk was full). Its `libnd4jcuda.so` defines `decodeOfferedActivationRegion`, the `StatefulVendorPrimitive` forms, and the stateful `CusolverLinalgPrimitive`. cuDNN is compiled only in the `cuda-cudnn` flavor. That flavor builds (`native_build.sh cuda-cudnn`, BUILD SUCCESS), and its `libnd4jcuda.so` defines the stateful forms of every converted cuDNN primitive: activation, activation gradient, norm, LRN and LRN backward, pooling, op-tensor, convolution (including the 6-argument `runWithEpilogue`), GRU, LSTM, Elman RNN, CTC loss and spatial transformer. MIOpen is compiled only in `zluda-miopen`, which now configures with `HAVE_MIOPEN=ON`. A libnd4j-only `zluda-miopen` build compiles every translation unit. `miopenPrimitives.cpp.o` defines the stateful forms of all eleven converted MIOpen primitives: activation, activation gradient, norm, LRN and LRN backward, pooling, convolution (including the 6-argument `runWithEpilogue`), GRU, LSTM and Elman RNN. Reaching that point needed three build fixes the flavor had not exercised before ROCm was discovered from the dep-cache:
    - The COMGR include for `TritonTargetDispatch.cpp` now exposes only `amd_comgr/`. The whole ROCm include root had shadowed libnd4j's pinned flatbuffers.
    - The AMD Triton TTGIR-to-LLVM pipeline is ported to Triton 3.6.0's `make_llir`. It drops the removed decompose pass and uses the AMD shared-memory allocation. Its `update_async_wait_count` pass is not reachable, because its header needs a TritonAMDGPU dialect header the Triton install does not ship.
    - GCC now links ZLUDA through the exact `ld.lld` that `setup_zluda` resolved, via a private `-B` directory in the link flags only.

    The shared library links. Post-link runtime staging then needed three more fixes:
    - ZLUDA v7-preview.8's NVML shim is not bundled when the selected ROCm has no ROCm SMI. The shim is `libnvml.so`, plus its `libnvidia-ml.so` and `libnvidia-ml.so.1` aliases, which are matched by the file they resolve to. It links `librocm_smi64.so`, which ROCm 10.1 does not ship (it ships `libamd_smi`). Nothing in the CUDA ABI chain libnd4j loads uses NVML.
    - `StageSharedRuntime` takes the ROCm kernel-resource contract from `ZludaConfiguration`. That contract is the format, the GPU architecture and the kernel-pack groups. Release workers still set it through `DL4J_ROCM_*`. With those unset, the SDK that `setup_zluda` selected is the authority. A TheRock SDK has `<root>/.kpack/blas_lib_<gfx>.kpack` and no `TensileLibrary.dat`, so the contract is `kpack` for that architecture. The groups are `blas`, plus `miopen` when the MIOpen helpers are built. Before this, a local build applied the legacy Tensile check to a kpack SDK and failed.
    - `nd4j-zluda` and `nd4j-zluda-platform` were still named `-13.1` while every other zluda coordinate in the tree was already `12.9`, so `native_build.sh zluda-miopen` could not select its reactor. Both are now `-12.9`.

    With these fixes, `native_build.sh zluda-miopen` selects `nd4j-zluda-12.9` and `nd4j-zluda-12.9-platform`. Configure logs `ROCm runtime resources: kpack, arch gfx1150, groups blas,miopen`. In build `6263c9eb-zm2` (2026-11-14) the libnd4j module succeeds. `libnd4jcuda.so` links and the post-link staging completes. The staged `shared-runtime-manifest.txt` lists 41 runtimes and 152 resources, including `.kpack/blas_lib_gfx1150.kpack` and `.kpack/miopen_lib_gfx1150.kpack`, and no NVML shim. `libMIOpen.so` carries a `.rocm_kpack_ref` to `miopen_lib_<gfx>.kpack`, and the HIP runtime resolves it through `librocm_kpack`, so the `miopen` pack is required. Java packaging stopped at `nd4j-cuda-12.9-backend-common`: `~/.m2`'s `nd4j-api` predates the new `Fp8Encoding` class. The remaining modules need a current `nd4j-api` install first.

    zm2 only linked and staged because its `CMakeCache.txt` still held `ld.lld` and `patchelf` paths found by an earlier configure in another environment. Once a fresh configure ran, neither tool was on this host's `PATH`, and configure failed first on the linker, then on `patchelf`. Release workers already provision both tools and attest them as `DL4J_ZLUDA_LINKER` and `DL4J_ZLUDA_PATCHELF` (`build-platform.py`), but nothing in CMake read those variables. CMake ran its own `find_program` instead, so the attested tool and the tool used could differ. The Linux ZLUDA host tools are now one contract, resolved in `setup_zluda` once the ROCm SDK is selected:
    - **Linker:** `DL4J_ZLUDA_LINKER` when set; otherwise the selected ROCm SDK's own LLVM `ld.lld` (`lib/llvm/bin` in TheRock SDKs, `llvm/bin` in legacy ones).
    - **RPATH editor:** `DL4J_ZLUDA_PATCHELF` when set; otherwise a pinned patchelf 0.18.0. That is the upstream statically linked release binary, downloaded at configure time and checked by SHA256, the same way ZLUDA itself is pinned. Upstream publishes no digest, so the hash was taken from the official TLS download.
    - **Proof:** each tool is run with `--version` and must identify itself before configure continues. No tool comes from `PATH` or from a cached `find_program` result.
    - **Linking:** `build_cuda_compiler_flags` only adds the `-fuse-ld=lld -B<build>/dl4j_lld/` flags. `setup_zluda` links the resolved linker there as `ld.lld`.

    Build `6263c9eb-zm6` (2026-11-14) confirmed the tool contract: a fresh configure linked and staged libnd4j (38 min) with no tool on `PATH`. `nd4j-zluda`'s runtime-package verifier then failed on the missing `libhsakmt.so.1`. It had the same flaw as the tools: CMake had already decided from the selected SDK that ROCm 10's consolidated `libhsa-runtime64` makes the separate thunk unnecessary, but the verifier re-derived that decision from `DL4J_ZLUDA_REQUIRE_HSAKMT=0` plus `rocm.version=10.0.0`, which only a release worker sets. `setup_zluda` now records its decision in `<build>/zluda-runtime-contract.properties` (`hsakmt.required`, `rocm.path`). The verifier requires that file. It still accepts the release worker's exact ROCm 10 attestation, unchanged. Without an attestation it accepts only CMake's recorded decision; a set-but-different attestation still fails closed. libnd4j's release cleanup keeps the file for the verifier. The contract also records `rocm.version`, read from the selected SDK's `include/rocm-core/rocm_version.h`, and the jar's `ND4J-ZLUDA-ROCm-Version` stamps that value (the verifier exports it as `zluda.rocm.version`). Before, a local build stamped the pom default 7.2.4 whatever SDK it used. A release attestation (`DL4J_ROCM_VERSION`) that names a different SDK fails the verifier. Only an SDK without that header records no version and stamps the release's `-Drocm.version`. Build `6263c9eb-zm8` (2026-11-15) recorded `rocm.version=10.1.0` and stamped `10.1.0` into the installed `linux-x86_64-miopen` jar.

    Build `6263c9eb-zm7` (2026-11-14) completed `native_build.sh zluda-miopen` for the first time: all five modules succeed (`libnd4j` 7 min incremental, then the preset, `backend-common`, `nd4j-zluda-12.9` and `nd4j-zluda-12.9-platform`). Configure logs:
    - the linker `<rocm>/lib/llvm/bin/ld.lld` (AMD LLD 24.0.0);
    - the RPATH editor, the pinned patchelf 0.18.0;
    - the kpack contract `gfx1150`, `blas,miopen`;
    - the NVML shim not bundled.

    The contract file records `hsakmt.required=false`. The staged manifest lists 41 runtimes and 152 resources, including both kernel packs. The build tree, including `CMakeCache.txt`, survives the build.

    Separately, local `native_build.sh` builds no longer delete the CMake tree. The ZLUDA cleanup steps in `libnd4j/pom.xml` and `nd4j-zluda/pom.xml` keep release runners within disk limits, so they still run in release. They are skipped when `assembly.skipAssembly` is set, which only the dev loop does. Deleting the tree had also deleted `CMakeCache.txt`, which is what exposed the missing tools.

    Accelerate, ACL and MPS cannot be built on this host.
  - **Measured (CPU build 66, DWARF profile of an eager `add` [1,768], one thread, 529
    samples).** The change does not show in the timing: `resolveDelegationCall` 6.3% of cycles
    (build 62: 7.3%), `capabilityRejection` 4.1% (3.8%), `decodeElementwiseBinaryRegion` 1.0%
    (build 58: 1.2%), all within sampling noise. Region decoding was never a significant cost;
    the state's value is that capability and run cannot disagree about the region they read. The
    per-call cost is heap allocation (`_int_malloc` 15% self) spread across small allocations
    on the eager path. Two of them are removed in build 67: the joined `api/entry` key string
    `BoundDelegationExecutor::find` built on every lookup (now an `api -> entry` map read with
    the call's own strings), and the 4 KB `strncpy` zero-fill of every successful
    `ErrorReference::setErrorMessage("")` clear. Build 67's identical profile (718 samples)
    confirms both: no `opKey` frame remains and `setErrorMessage` fell from 1.0% to 0.2%. The
    per-call average did not move (147.6 µs vs 149.4 µs under perf), and the allocator's total
    share swung from 19.5% to 10.6% between the two runs while its slow-path internals
    (`unlink_chunk` 1.4% → 2.9%) moved the other way, so allocator cost depends on heap state
    across runs and is not attributable to either change. Validation on build 67:
    the registration gate passed (2/0/0/0). `DelegationValueSweepTest` ran 21164 cells with
    every row's summary identical to build 66. The one exception, `distillation_kl_loss_grad`,
    moved one cell from OVERFLOW_ORDER to ROUNDING, both within tolerance. The lifecycle batch
    ran 447 tests with 0 failures and 1 skip.

### 4. Derived registration

A vendor registers one deferred provider (`registerDeferredHelperProvider`, `PlatformHelperProviders.h:55`), exactly as CPU-MLIR does. The provider enumerates rows from one of two sources:

- **Lane-backed vendors** (the vendor already has a KernelExpr lane: ACL, CPU-MLIR, Vulkan, TPU): `eagerRowsAdmittedOnLane(engine, device, families)`. For ACL this registers the 15 elementwise files the expression lane already covers, through `emitAclKernelExprSlot`.
- **Pattern-backed vendors** (oneDNN primitives, cuDNN, MIOpen, Accelerate, MPS): every `KernelSpecRegistry` row whose category has a builder and whose central key matches a table entry (including exclusion entries, which register nothing).

For each row the provider registers one `DerivedDelegationHelper(row, vendor)`, a `PlatformHelper` (or `PlatformHelperLegacy` for hooked legacy families) whose `isUsable` runs Section 3 and whose `invokeHelper` runs build-or-reuse, execute and post-pass. This is `MlirEagerHelper` generalized by vendor.

Because the derived helper goes through `dispatchEager`, it gets every contract the central dispatcher decodes (`RowDispatch` already carries the reduce, norm, matmul, convolution, attention, recurrent, scan, rotation, scatter, loss and random-generation contracts). Families with no `describeEager*` wrapper today (einsum, RoPE, random generation, token sampling, optimizer updaters, scatter-update, loss reduction) therefore need a region projection, not a new eager describer. `ctc_loss` is the one family with no central contract at all; it needs a contract before any vendor can derive it.

Engine order among helpers stays the fixed central order (`KernelSelectionEnvironment.cpp:243-245`). A derived helper takes its vendor's existing position; adding a new vendor engine is an edit to that one array.

Four rules the pilot found the hard way:

- **Whole-op coverage.** An eager helper replaces the whole op, so a resolved call must write every one of the op's outputs. A row whose central region covers fewer gets no helper and declines per call (`moments` resolves `REDUCE/1` for its mean but not its variance).
- **Populate the catalog first.** A pattern-backed provider can run before anything else has populated `KernelSpecRegistry`, so the walker calls `registerBuiltinKernelSpecs()` first, as `eagerRowsAdmittedOnLane` does.
- **A region that cannot be expressed declines, it never throws.** The walker probes every declared dtype of every row, so region projection and program validation must report an unsupported combination as a reason. A throw inside a provider fails every helper lookup in the process (the max-pool seed for a dtype with no native `-max<T>()` was the first such case; it now declines in `PoolingProgram::rejection`).
- **A lane-backed vendor reads profitability from its lane, not from a list of ops.** The ACL lane runs a body as one `IFunction` pass per primitive, and runs every primitive it does not translate (EXP, LOG, TANH, ...: `SUPPLY`) as a native region inside that chain. Native runs the same body in one fused pass. So the ACL provider excludes a body that reaches an untranslated primitive (the native region already does the expensive part, and the ACL passes around it only add work), and a body over a single tensor (the one-pass case the measured Abs/Neg/Sqrt/RSqrt/Floor/Rint/Reciprocal note records). Both are decided from the row's body and the registered lane's `exprPrimitive` answers. RSqrt and Reciprocal have no `ExprOp` of their own, which is why a per-op list could not express them. `kArmLegacyTranscendentalMinLength` (step 6) applies only to the hand-written helpers that call a NEON polynomial directly. No derived ACL helper reaches one.

A vendor's `PLATFORM_IMPL` count goes to zero for every family it has a builder for. A hand-written `PLATFORM_IMPL` that remains must name the missing central fact in a comment and is tracked by a new audit lane (Section 8).

### 4a. Pattern-backed rows resolve per op (2026-11-25)

The pattern-backed walker used to probe every row it could serve, at every declared dtype and every probe placement, inside the first helper lookup of the process. On CUDA that was 7281 sample probes, about 3.3 s and 2559 device-to-host reads in whichever op a program ran first (proc-094: `BatchedGemmDeviceScalarsTest`'s first `batched_gemm` recorded 2559 host reads; its second recorded 0).

`registerDerivedDelegationHelpers` now only indexes the table's rows: CANONICAL rows by `descriptorHash`, hooked LEGACY rows by `(LegacyOpFamily, opNum)`. It registers a `DeferredHelperResolver` (`PlatformHelperProviders.h`), and every `OpRegistrator` helper lookup asks the resolvers for exactly the op it names before reading the registry. The probe and the registration of a row are the walker's former per-row body, unchanged, so a process pays for the ops it looks up.

- **Precedence is unchanged.** A lookup takes the op's rows out of every table first, then resolves them table by table in registration order. A same-op lookup from inside a probe (the hand-written-helper `hasHelper` check) finds nothing pending, so a later table can never take an earlier table's `(op, engine)`.
- **Whole-catalog readers resolve everything.** `getAllHelpers`, the delegation census, the numerics facts, the vocabulary report and `delegationRegistrationDefects` resolve every row first, in registry order. A census restricted to named rows resolves only those rows. `DELEGATION_ROW_SAMPLE_UNRESOLVED` and the unserved-sample report need the whole table, so they are recorded when a table's last row resolves.
- **The helper tables are locked.** A resolver registers helpers at run time, on whichever thread looked the op up, so `OpRegistrator`'s helper tables take a shared lock for reads and an exclusive one in `registerHelper`. A helper registered this way advances the op-registration epoch like any other, which only makes an in-memory artifact replay its oracle tape once (`emissionOracleStamp`).

### 5. Runtime needs and DSP segments

Each builder declares `DelegationRuntimeNeeds`:

- **Runtime handle.** oneDNN: the `LaunchContext` engine through `onednnUtils::getEngine` (`sdpa.cpp` and `flash_attention.cpp` move onto it). CUDA vendors: the handle rebound to `vendorOpStream(context)`. ACL, Accelerate, MPS: none.
- **Stream.** oneDNN: one stream per thread per engine, owned centrally (today a fresh `dnnl::stream` per call in most files, a thread-local one in `sdpa.cpp`). CUDA vendors: `vendorOpStream`.
- **Threads.** oneDNN is built with `DNNL_CPU_RUNTIME=THREADPOOL` (`libnd4j/cmake/Dependencies.cmake`; `SEQ` on Windows/MinGW/MSYS, as before) and opens no parallel region of its own. The central stream (`onednnUtils::threadStream`, the one construction site for eager helpers and oneDNN Graph) is made with `dnnl::threadpool_interop::make_stream` over an adapter that runs oneDNN's closures on libnd4j's worker pool (`samediff::ThreadPool`); the calling thread takes one share. The team size is the smaller of `Environment::maxMasterThreads` and the pool's team limit (`ThreadPool::teamLimit`, set by `setOmpNumThreads`), read at each call, so `setMaxMasterThreads` and `setOmpNumThreads` apply to oneDNN without a rebuild or an environment variable; the workers come out of the same pool-wide budget libnd4j's own loops borrow from (ADR-0171). An elementwise idiom primitive (binary arithmetic, prelu, cast) caps its team by element count with the same rule libnd4j's own loops use (`ThreadsHelper::numberOfThreads`), so a small operand runs on the calling thread. The OpenMP runtime it replaces sized the team from `omp_get_max_threads()` for any amount of work and left libgomp's workers spinning after each region: measured on the native plan path, `add` over `[1, 768]` went from about 9.9 ms to about 1.0 ms per call, and `conv2d` over `[8, 16, 32, 32]` from about 54 ms to about 2.8 ms.
- **Host synchronous.** oneDNN (`stream.wait()`), ACL (`run()` blocks), Accelerate, MPS (`waitUntilCompleted`). A host-synchronous helper is a native region inside a DSP segment, never part of a captured island.
- **Capture safety** (CUDA vendors). The builder must use the central capture-aware pieces: algorithm selection through a shared `captureAwareAlgorithm` helper (cuDNN's `convAlgoCapturing` + heuristic/exhaustive split, generalized), and workspace through `PointersManager::allocateDevMem`. MIOpen gets both through the shared helpers instead of its current unconditional Find and raw `hipMalloc` cache misses.
- **Epilogue.** The `EpilogueConsumerProfile` the builder accepts (bias, residual stages, activations, pick rules from `FusionHazards.h`). The epilogue claim/consume protocol (`MatmulEpilogueBinding.h`) is unchanged.

**Built-artifact cache.** Today a oneDNN helper running inside a frozen DSP segment rebuilds its primitive descriptor on every replay. Only oneDNN's internal primitive cache (capacity 2048) and the two attention files' private caches avoid recompilation. The derived helper caches the `DelegationArtifact`:

- Under a DSP plan, the artifact is owned by the plan slot and keyed by the slot's shape key, the same ownership `OneDnnGraphBackend` uses for compiled partitions (`OneDnnGraphBackend.cpp:1319-1382`; `OneDnnGraphBackend.h:325-329`: plans own artifacts, no process-wide key).
- Outside a plan (plain eager), a bounded per-thread cache keyed by `ResolvedProgramCall::fingerprint` and the call's operand descriptors. No second fingerprint is invented.
- Operands are rebound from the live arrays on every execute; the cache never holds buffer addresses, matching `OneDnnGraphBackend.cpp:1433-1441`.

The artifact cache is the one performance change in this ADR. It applies uniformly to every derived helper instead of the per-file caches that exist today (oneDNN `batched_gemm` call-scoped, `sdpa`/`flash_attention` process-wide, cuDNN algorithm-only).

### 6. Post-pass

After `execute`, the derived helper runs, in order:

1. `consumeEpilogue(output, members)` for the epilogue members the artifact applied.
2. Amended by ADR-0184: removed. The pattern's untrusted domain is a pre-call admission instead. The primitive's `capability()` scans the operands once and declines every call that holds an element of that domain, so native runs the whole op and no vendor result is edited.
3. A family-declared native completion (softmax row correction, batchnorm_bp's second term), when the family declares one.

These are declared by the pattern or the family. A builder never calls native code on its own.

### 6a. Shared delegation vocabulary

Several facts recur across vendors. Each has one central owner, and a builder reads it rather than deriving its own:

| Concept | Owner | Used by |
|---|---|---|
| Activation identity and parameters | `classifyActivationDispatch` / `classifyActivationBody` (`EpilogueContracts.h`, `EpilogueDescriptor.h`), `EpilogueActivation` | eager `ELEMENTWISE/1`, every epilogue consumer (oneDNN post-ops, cuDNN, MPS, ACL, NNAPI, CUDA/Vulkan matmul) |
| What a vendor computes exactly | `EpilogueConsumerProfile` (activations, storage, relaxed numerics, NaN/tie pick rules) | fused epilogues, and standalone activations together with the vendor-exact domain admission |
| Vendor-exact domain admission (amended by ADR-0184, replacing the edge fix-up) | `platform/VendorDomainAdmission.h` (`vendordomain::floatStorageRejection`, `vendorOperandsAllFinite`) | oneDNN, ACL, Accelerate and MPS helpers |
| Capture state | `vendorCaptureActive` (`execution/cuda/VendorCapture.h`), forwarding to `DebugHelper::streamIsBeingCaptured` on the vendor op stream | MIOpen; cuDNN's `convAlgoCapturing` asks the same authority |
| Vendor stream and runtime handle | `vendorOpStream` (CUDA vendors); `onednnUtils::getEngine` over the `LaunchContext` engine (oneDNN eager and oneDNN Graph) | every CUDA vendor; both oneDNN paths |
| Accumulator versus storage type | the region's `accumulator` / `compute_type` attributes | REDUCE builders (a HALF reduce accumulates in FLOAT32) |
| Profitability | the vendor's lane answers (lane-backed) or the work floor (Section 3 step 6) | ACL derived helpers; Accelerate, MPS |
| Coverage census | `derivedDelegationCensus()` (`DerivedDelegationHelper.h`), printed by `kernelSpecCatalogReport` as `COVERAGE_DELEGATION_EAGER <device> <engine> <row> DERIVED\|HAND_WRITTEN` plus one `COVERAGE_DELEGATION_EAGER_ROUTES` summary per eager API surface | every derived provider; the graph lanes' `COVERAGE_LANE_ROUTES` is its compiled counterpart |

A new vendor builder that needs one of these facts reads the owner. A fact two vendors need that is not on this list gets an owner here before the second vendor uses it.

The census records only rows a vendor table resolves. A `HAND_WRITTEN` row is mapped but still served by a hand-written helper on the same engine: it is the conversion backlog, and removing that helper turns the row `DERIVED` with no other change. The compiled counterpart's `COVERAGE_LANE_ROUTES` counts are read under the Section 9 amendment (ADR-0184): native supply is not admission and is never part of a delegation lane's translated count.

### 7. Graph-level delegation stays on lane tables

OpenVINO, oneDNN Graph and NNAPI are delegation at segment granularity: the vendor receives a subgraph, not one op. They keep ADR-0141's lane tables (`registerLaneTables`, derived composite outcomes, `hostsNativeRegions`), which already give them derived coverage. This ADR covers per-op (eager) delegation only. The two meet in one place: a slot a graph backend declines runs as a `NativeSlotRegion`, whose `op->execute` reaches the derived eager helper through `MultiPlatformDispatcher::selectHelper`, exactly as it reaches today's hand-written helpers.

### 8. Verification

- **Registration gate.** `KernelSpecCatalogConsistencyTest` gains a check that every derived helper's row resolves, its pattern matches, and every exclusion entry carries a reason.
- **Audit.** `kernelspec_single_source_audit.py` gains a `delegationdecode` lane: `INT_ARG` / `T_ARG` / `B_ARG` / literal `INPUT_VARIABLE(n)` inside a delegation helper whose family has a builder is an offender. The baseline starts at today's count (37 files, 84 decode uses, plus the operand-wiring sites) and may only shrink.
- **Parity.** One parameterized platform test enumerates the derived helpers registered on the running backend and compares each against helpers-off native execution (`allowHelpers(false)`), as `OneDnnGraphPartitionCountGateTest` does. Bit-exact (raw bits, NaN equals NaN) by default; `MatmulContractionBound` only where the vendor computes the K-contraction itself. A helper that cannot pass bit-exact on its admitted domain needs a narrower trusted domain, not a tolerance.
- **Legacy comparison.** During migration the parity test also runs the replaced hand-written helper where it still exists, so derived-vs-old differences are visible before the old file is removed.

### 9. Pilot: oneDNN REDUCE and ELEMENTWISE

The pilot targets oneDNN first because its research is complete and its helpers are already the most contract-driven.

**Amended by ADR-0184: native supply is not admission.** The coverage census that this section's assertions read states one admission, `CENTRAL_TYPED_ADMISSION`. A lane that serves a slot with the slot's own native op reports `SUPPLY` (route `NATIVE_SUPPLY`, cause `NATIVE_SLOT:<row>`), and that cell is never an admission. `COVERAGE_ADMISSION_SUMMARY`, the `compiled=` and `implemented=` fields of `COVERAGE_ROW` and `COVERAGE_ROW_TOTAL`, the admitted flag of every exported cell (a `SUPPLY` cell exports `admitted=false`), the export's `centralTypedAdmissions` and the operand-dtype census all count `CENTRAL_TYPED_ADMISSION` alone. A supply stays a reported verdict and is counted apart: the `supplied` column of `COVERAGE_LANE_TOTALS`, `nativeRegion=` of `COVERAGE_ROW` and `COVERAGE_ROW_TOTAL`, the export's `suppliedIdentities`, and the `supplied` field of the operand-dtype census. Delegation is the vendor operation list plus automatic translation, so a delegation lane's translated count is the `COVERAGE_LANE_ROUTES` `translated` + `mapped_translate` + `delegated` counts; `native` is counted apart and never joins it. The eager rows (`COVERAGE_DELEGATION_EAGER*`) name vendor-table rows and carry no supply: the `DERIVED` and `HAND_WRITTEN` census assertions in this section are vendor-table facts, not admission counts.

1. **Central pieces.** A `REDUCE/1` region projection in `dispatchProgramMetadata`, plus `DelegationCall`, `DelegationFamilyBuilder`, `DelegationRuntimeNeeds`, `DerivedDelegationHelper` and the deferred-provider walker in new files under `graph/kernelspec/`. No other edits to existing hot headers beyond what is required.
2. **oneDNN REDUCE builder.** Replaces `reductions.cpp`'s three helpers (sum, mean, prod) with `DELEGATE` mappings of `REDUCE/1` (`reduction_sum`, `reduction_mean`, `reduction_mul`) and exclusions for MAX/MIN with the existing NaN reason. Capability = today's `reductionAdmission` (keepDims, non-identity, collapsed axis) plus the rank-1/rank-3 mean restriction. Done: `DerivedDelegationHelperParityTest` checks admission through op timing and values against helpers-off native for 28 cases. The `cudnn/reduce.cu` migration onto `ReduceContract` follows with a cuDNN REDUCE builder.
3. **oneDNN ELEMENTWISE builder.** An `ELEMENTWISE/1` region keyed on the central activation vocabulary the epilogue path already uses: `classifyActivationDispatch` (`EpilogueContracts.h`) classifies a single-input MAP body as one `EpilogueActivation` with its alpha, scale, clamp bounds and numerics, and the region carries that classification as attributes. A vendor mapping names an activation and a storage type, never an op or a body shape. oneDNN has one `EpilogueActivation` to eltwise-algorithm table, shared by its post-ops (`appendOnednnActivation`) and the eager eltwise call (`eltwiseFwdMKLDNN`). Admission is the same consumer profile check the epilogue path runs (`onednnProfile`), so a standalone activation and a fused one agree on what oneDNN computes exactly. The trusted domain is a pre-call admission (amended by ADR-0184: `forwardDomainRejection` in `onednnPrimitives.cpp`, not a post-pass); the measured exclusions (tanh_bp, sigmoid_bp, sinh, expm1, log1p) stay excluded because the classifier does not name them or the profile does not admit them. cuDNN activations, MIOpen, MPS and ACL reuse the same region.
4. **Verify.** Syntax check, CPU build, registration gate at 0 issues, the parity test with `-Dbackend.artifactId=nd4j-native`, then the existing oneDNN tests.
5. **The logistic family is excluded (2026-10-30).** oneDNN's `eltwise_logistic` is a polynomial
   approximation, measured one ulp from native at sigmoid(6.0f). Every algorithm built on it carries that ulp
   inside any domain a fix-up could trust:
   - `eltwise_swish` (SILU, alpha 1) measured at swish(6.0f) = 5.985164, against native 5.9851646;
   - `eltwise_swish` (GELU_SIGMOID, alpha 1.702) measured at gelu(-6.0f) = -2.2035356e-4, against native
     -2.2035357e-4.

   - `eltwise_gelu_tanh` (GELU_TANH) measured at gelu_tanh(4.0f) = 3.9999297, against native 3.99993, inside
     the x >= 0 domain its fix-up trusted.

   The same sweep measured the remaining hand-written transform helpers one ulp from native inside their trusted
   domains:

   | Helper | x | Helper result | Native result |
   |---|---|---|---|
   | Exp | 1.0 | 2.718282 | 2.7182817 |
   | Cosh | 1.0 | 1.5430807 | 1.5430806 |
   | Mish | 0.5 | 0.3752452 | 0.37524524 |
   | LogSigmoid | 0.0 | −0.69314724 | −0.6931472 |
   | PreciseGELU | 4.0 | 3.9999297 | 3.99993 |

   `eltwise_exp` itself is not correctly rounded. These helpers were written to an ulp-tolerance contract, not
   the bit-exact one.

   **Decision (2026-10-30): a central numerics permission.** `CoreConfig::approximateTranscendentalsAllowed`
   (Java `Environment.allowApproximateTranscendentals`, `ND4J_APPROXIMATE_TRANSCENDENTALS`,
   `nd4j.approximateTranscendentals`) defaults off. `graph/kernelspec/NumericsPermission.h` reads it at the
   request, as `contractReadingPermitted` reads TF32.

   **Revision (2026-10-30, later the same day): the permission moved onto the mapping, not the CHECK.** The
   first cut above read the permission inside each hand-written helper's own `PLATFORM_CHECK`
   (`DEFINE_MKLDNN_LEGACY_ELTWISE_FWD_FIXUP`'s `KERNEL` argument, with Cosh and LogSigmoid calling
   `approximateTranscendentalRejection` directly). That is a vendor statement reading the flag -- exactly what
   this ADR's central-resolution design forbids everywhere else (Section 1: "never inside a vendor statement").
   The permission now lives on `ProgramApiMapping::approximateTranscendental`
   (`KernelTemplates.h`), a declarative bit a vendor table entry sets (`elementwiseRegionMapping`'s own
   boolean parameter), and is enforced in exactly one place: `resolveProgramRegionMapping`
   (`RowDispatch.cpp`), which declines a mapping that declares it, with
   `approximateTranscendentalRejection(mapping.entry)` as the reason, unless the permission is on -- the SAME
   read-at-the-request pattern `contractReadingPermitted` uses for TF32, one level up from any vendor file. The
   flag is folded into the resolved call's fingerprint, so a permitted and an unpermitted resolution of the same
   mapping never alias one cached artifact. No vendor statement (oneDNN's executor, its CHECK, or any other
   lane) reads the flag or the Environment.

   Legacy transform calls (`TRANSFORM_STRICT` Exp/Mish/LogSigmoid/PreciseGELU, and now Swish/GELU too) reach a
   helper only through `OpRegistrator::tryInvokeHelperLegacy`, keyed by `(family, opNum, engine)`, never by
   `descriptorHash` -- invisible to `DerivedDelegationHelper` (registered via `registerHelper`). A central
   `DerivedDelegationLegacyHelper` (`DerivedDelegationHelper.cpp`, generalizing ACL's `AclEagerLegacyHelper` and
   CPU-MLIR's `MlirEagerLegacyHelper` for a pattern-backed vendor rather than a lane) runs the SAME identity ->
   `dispatchEager` -> `resolveProgramMapping` -> executor stack as the canonical helper, registered via
   `registerHelperLegacy` for every row carrying a legacy alias. `registerDerivedDelegationHelpers` now attempts
   both registrations per row, independently: a row with no canonical `DeclarableOp` reachable by
   `descriptorHash` (exp/mish/logsigmoid/precise_gelu/swish/gelu are all reached this way) still gets its legacy
   helper. The registration-time sample probe (`sampleResolvesMapping`) forces the permission on for its own
   duration (restored immediately after): registration answers "does some mapping shape-match this row", never
   "is a call admitted right now", so a mapping declaring the permission still gets a helper registered when the
   process starts -- almost always before anything has touched the permission -- and the permission's actual
   state is read again, correctly, at every real call through `resolve()`. The permission therefore never
   affects registration, only admission.

   oneDNN's derived ELEMENTWISE table (`platform/mkldnn/eltwiseDerived.cpp`) now has EXP, MISH, LOG_SIGMOID,
   GELU_TANH, SILU and GELU_SIGMOID entries, each declared `approximateTranscendental = true` and each keeping
   the SAME trusted-domain fix-up (`legacyedges::fixupEdges`) its replaced hand-written file proved: EXP
   (`-87 < x < 88`, from `exp.cpp`), MISH (`x >= 0`, from `mish.cpp`), LOG_SIGMOID (`-87 < x <= 0.34`, from
   `logsigmoid.cpp`), GELU_TANH (`0 <= x < 1e4`, from `eltwise_ext.cpp`), SILU and GELU_SIGMOID (one
   `eltwise_swish` entry each, alpha 1 / 1.702, `legacyedges::sigmoidTailTrusted(x, -87)` /
   `(x, -51)`, recovered from the pre-exclusion revisions of `swish.cpp` / `gelu.cpp`). The hand-written files
   `exp.cpp`, `mish.cpp`, `logsigmoid.cpp`, `eltwise_ext.cpp` (PreciseGELU), `swish.cpp` and `gelu.cpp` are
   deleted; their legacy aliases are served by `DerivedDelegationLegacyHelper` instead. SIGMOID and TANH get no
   entry: unlike the six above, neither ever had a proven trusted domain to fix up outside of -- the pre-removal
   `sigmoid.cpp`/`tanh.cpp` ran their oneDNN kernel completely unconditionally (`tanh_bp` separately measured up
   to 9522 ulp) -- so there is nothing for a permission to bound the disagreement around, and SIGMOID/TANH keep
   declining on every engine. Cosh (`eltwise_trig.cpp`) also gets no entry and is deleted outright: its oneDNN
   implementation composed five separate primitives (two `eltwise_exp` calls, a negate, a binary add, a divide)
   for one algorithm, which ELEMENTWISE/1's one-vendor-primitive-per-entry shape cannot express; Cosh now runs
   natively on every engine, with no replacement.
   Amended by ADR-0184: each domain above is the set the entry's `capability()` admits
   (`forwardDomainRejection`, `onednnPrimitives.cpp`). A call that holds any element outside it is declined before
   the vendor runs, with a typed reason naming oneDNN, the row and the domain, and native computes the whole call.
   `DerivedDelegationHelperParityTest#legacyOneDnnApproximateTransformIsBitExact` holds every one of exp/mish/
   log_sigmoid/precise_gelu/swish/gelu to bit parity with the permission off and proves no helper ran (cosh is
   no longer in this list: it has no helper regardless of the permission).
   `#approximateOneDnnTransformRunsUnderPermission` proves the same six run under the permission on a grid inside
   each one's domain and stay within 8 ulp of native; `#approximateOneDnnTransformDeclinesOutsideItsDomain` proves
   the edge grid (NaN, infinities, subnormals, the clamp and sigmoid tails) is declined with the typed reason and
   equals native bit for bit. A new
   `#canonicalApproximateActivationRunsUnderPermission` proves the same for `silu` reached through the
   canonical (non-legacy) `DerivedDelegationHelper`. `#eagerDelegationCensusStatesDerivedAndHandWrittenRows`
   shows exp/mish/logsigmoid/precise_gelu/swish/gelu as DERIVED (registration is unaffected by the permission's
   current state) and cosh/sigmoid/tanh with no mapping at all. Before the NaN canonicalization change, a NaN
   input stopped the raw-bit comparison at element 0, which hid the finite mismatch; NaN payloads are now
   canonicalized, because IEEE 754 leaves a NaN result's sign and payload unspecified.

7. **cuDNN (2026-10-30).** Full inventory of the 24 files under `platform/cudnn/`. The cuDNN share of the
   310-row figure is `reduce_sum`/`reduce_mean`/`reduce_prod` (already migrated onto `REDUCE/1` before this item,
   `reduce.cu`'s `CudnnReduceExecutor`) plus one new conversion this pass, `relu` (`activations.cu`,
   `ELEMENTWISE/1`, HALF/FLOAT32/DOUBLE, `EpilogueActivation::RELU`, no approximate-transcendental permission
   needed — cuDNN's `CUDNN_ACTIVATION_RELU` is `max(x, 0)`, exact). `CudnnDerivedDelegationParityTest`
   (`platform-tests/.../linalg/mixed/`) covers both: admission through op timing, the eager-delegation census
   state, and bit-exact/within-bound values against helpers-off native.

   **Converted and deleted:** none this pass (relu's `PLATFORM_IMPL`/`PLATFORM_CHECK` were removed from
   `activations.cu`, but the file itself stays — sigmoid, tanh and elu_bp remain in it, unconverted).

   **Converted partially:** `activations.cu` — relu derived; sigmoid and tanh stay hand-written (no proven
   bit-exact or trusted-fix-up domain for cuDNN's forward sigmoid/tanh, unlike relu's exact max; converting them
   under `approximateTranscendental` would gate them behind a permission that defaults off, a coverage
   regression versus their current unconditional admission); elu_bp stays hand-written (backward, out of scope —
   `ELEMENTWISE/1` projects a MAP row's forward body only).

   **Central gap found — `windowRegionMapping` (POOL/1, CONVOLUTION/1) is FLOAT32-only.** Unlike
   `reduceRegionMapping`/`elementwiseRegionMapping`, which take `storage`/`accumulator` `DataType` parameters,
   `windowRegionMapping(const char* api, const WindowRegionTuple& tuple)` and `WindowRegionTuple` itself carry no
   dtype field at all; the implementation hardcodes `mapping.computeTypes = mapping.storageTypes =
   {DataType::FLOAT32}` and every operand-storage constraint to `f32` (`RowDispatch.cpp`). cuDNN's hand-written
   pooling and convolution helpers admit HALF/FLOAT32/DOUBLE (`cudnnUtils.cu`'s `cudnnOperandRejection`). A
   derived helper built from today's `windowRegionMapping` would therefore decline every HALF/DOUBLE pooling or
   convolution call, and `DerivedDelegationHelper.h` makes a derived and a hand-written helper for the same op on
   the same engine mutually exclusive (`OpRegistrator::registerHelper` throws on the second registration) — so
   there is no way to keep HALF/DOUBLE coverage and add a FLOAT32 derived entry side by side for one op.
   Recorded as a gap, not converted: `avgpool2d`/`avgpool3d`/`maxpool2d`/`maxpool3d` (POOL/1) and
   `conv2d`/`conv3d`/`depthwiseConv2d`/`sconv2d`/`deconv2d`/`deconv3d` (CONVOLUTION/1) all stay fully
   hand-written. `CudnnDerivedDelegationParityTest#handWrittenCudnnPoolRowsStillRunAndAgree` exercises
   avgpool2d/maxpool2d at HALF and DOUBLE specifically as the concrete evidence for this gap, and asserts no
   `cudnn_pool_eager` census rows exist. Closing the gap needs a `storage`/`accumulator` parameter added to
   `windowRegionMapping` and `WindowRegionTuple` in `RowDispatch.h`/`.cpp` — out of scope here (another agent
   owns those files during this pass).

   **No central region exists for softmax.** `softmax`/`log_softmax` (`softmax.cu`, `log_softmax.cu`) have no
   `RowDispatch.h` region at all (no `softmaxRegionMapping`, no existing projection this family's body matches).
   Stay fully hand-written; a new central region would need to be designed and is out of scope here.

   **No central region exists for two-input elementwise ops.** `optensor.cu`'s `add`/`multiply`/`subtract` are
   binary elementwise ops; `ELEMENTWISE/1` is a one-input MAP projection (`classifyActivationDispatch` classifies
   a single-input body). A two-input elementwise region is designed separately and is no part of this contract.
   Stay fully hand-written.

   **Documented exclusions, each needing its own new central region or remaining bespoke vendor plumbing by
   design, not touched this pass:** `batchnorm.cu` (a normalization contract, not REDUCE/ELEMENTWISE/WINDOW
   shaped); `gru.cu`, `lstmLayer.cu`, `static_dynamic_rnn.cu` (recurrent-cell composition of several primitives
   per step, the same shape this ADR's Consequences section already calls out for oneDNN `gruCell`/`sdpa`);
   `ctcloss.cu` (`ctc_loss`/`ctc_loss_grad` — Section 4 above already names CTC loss as "the one family with no
   central contract at all," unchanged; the file has since been removed with cuDNN's CTC row, as ADR-0184's CTC section records); `spatial_transformer.cu` (`affine_grid`/`grid_sample`, no window or
   elementwise region fits a sampling-grid op); `lrn.cu` (`lrn`/`lrn_bp`, a local-response-normalization window,
   not WINDOW/POOL shaped); `biasadd.cu` (channel-broadcast add, needs the same two-input region as
   `optensor.cu` plus a broadcast rule); `transform.cu`'s `identity` (a copy, not an activation —
   `classifyActivationDispatch` has no "identity" class) and `silu` (version-gated `#if CUDNN_VERSION >= 8000`
   `CUDNN_ACTIVATION_SWISH`; `EpilogueActivation::SILU` exists centrally and oneDNN's own table only admits it
   under `approximateTranscendental` for the measured reason item 5 above documents — cuDNN's SWISH has not been
   measured against native the same way, so this is deferred pending that measurement, not assumed safe).

6. **oneDNN POOL (2026-10-30).** `maxpool2d`, `maxpool2d_bp`, `maxpool3dnew`, `maxpool3dnew_bp`, `avgpool2d`, `avgpool2d_bp`, `avgpool3dnew` and `avgpool3dnew_bp` are converted ahead of the Section-9 migration order below: unlike CONVOLUTION and MATMUL, POOL/1 had no fused epilogue, no weight-format permutation and an existing raw-geometry primitive helper (`onednnUtils::poolingONEDNN` / `poolingBpONEDNN`) already shared by every hand-written pooling file, so the only new work is wiring `kernelspec::decodeWindowRegion` onto that same unmodified call. `platform/mkldnn/poolDerived.cpp` registers one `DerivedDelegationHelper` per row from `kernelspec::windowRegionMapping`, reusing the exact `WindowRegionTuple` literals `OneDnnGraphKernelExprLane.cpp`'s `appendOneDnnWindowMappings` already proved for oneDNN's own MaxPool/MaxPoolBackward (rank-free, one entry each) and AvgPool/AvgPoolBackward (one entry per spatial rank 2/3 times count-include-pad 0/1, four each). The executor's `capabilityRejection` restates `checkPoolingONEDNN`'s oneDNN-since-1.8 admission rule (`padding_r + stride >= 0`) directly from the decoded region's `padsEnd`/`strides` -- that field is already the same `padAfter` the old rule re-derived from `spatial_input`/`spatial_output`/kernel/dilation, so the formula is read once, not duplicated. `maxpooling2d.cpp`, `maxpooling3d.cpp`, `avgpooling2d.cpp` and `avgpooling3d.cpp` are deleted: every dtype (FLOAT32, the only storage type oneDNN pooling ever admitted), direction (forward/backward), rank (2D/3D) and layout (NCX/NXC) the hand-written files covered has a mapping entry above. One coverage gap is carried, not hidden: a SUM-mode average-pool request (`avgPoolDivides == false`) has no mapping entry (every entry's "pool" constraint pins the forward-divides literal to 1, matching every real avg/max row), so it now declines to the native CPU op instead of the old hand fallback to `pooling_avg_include_padding` -- never a wrong result, only a lost fast path for a corner case with no exercising caller found. `OneDnnDerivedPoolParityTest` (`platform-tests`) checks admission through op timing (FLOAT32 admitted, DOUBLE declined) and values (bit-exact for max, a `windowSize * 2^-23 * sum|x|` summation-order bound for average, the same bound shape `DerivedDelegationHelperParityTest` uses for REDUCE) across 2D/3D, both layouts, both divisor modes and backward through SameDiff autodiff.

   **oneDNN CONTRACT and CONVOLUTION, scoped and not converted.** Both were investigated for this pass and kept hand-written, each for a structural reason rather than lack of time: `matmul.cpp`/`batched_gemm.cpp`/`xw_plus_b.cpp` claim their fused epilogue (bias/activation/residual post-ops) out-of-band, mid-primitive-build, via `kernelspec::claimEpilogue`/`anyEpilogueOffered` (a DSP offer the hand executor pulls itself while constructing `matmulMKLDNN`'s descriptors) -- a different mechanism from the `CONTRACT_EPILOGUE/1` region's own epilogue attributes already projected onto `ResolvedProgramCall` (`RowDispatch.cpp` lines 292-341) for the TRANSLATE lanes. `DelegationMappedExecutor::executeMappedCall(call, apiInputs, apiOutputs)` has no `graph::Context&` to repeat the out-of-band claim, and re-deriving the whole fused-GEMM descriptor/post-op chain from the region's own epilogue attributes instead is new, unproven plumbing this pass could not build-test (native builds and `platform-tests` runs are out of scope for this session). `conv2d.cpp`/`conv3d.cpp`/`depthwiseConv2d.cpp`/`deconv2d.cpp`/`deconv2d_tf.cpp`/`deconv3d.cpp` have the same epilogue problem (`claimOnednnConvolutionEpilogue`) plus two more: weight-format permutation (`kernelspec::windowWeights`, needed but unexercised by any existing derived helper) and, unlike pooling, no shared raw-geometry `convolutionONEDNN(...)` primitive call -- each file builds its own `dnnl::convolution_forward`/`deconvolution_forward` descriptors inline, so converting them is a real rewrite of proven bit-exact code, not a rewire. The central pieces these two families would need already exist (`windowRegionMapping` with `CONV_IM2COL_GEMM`/`DEPTHWISE_IM2COL_GEMM`/`DECONV_GEMM_COL2IM` (+`_BP`) expansions, exactly as `OneDnnGraphKernelExprLane.cpp` lines 2314-2325 enumerate them, plus `windowWeights`/`denseContractMapping`/`onednnEpilogueProfile`); what is missing is the epilogue-claim unification and, for CONVOLUTION, the shared primitive call, both left for the CONVOLUTION/MATMUL step the migration order below already scheduled after NORMALIZATION/LAYOUT/ACL/REDUCE/MIOpen. Both families keep their hand-written `PLATFORM_IMPL`/`PLATFORM_CHECK` files unchanged.

8. **ACL (2026-10-30).** Full inventory of the 84 files under `platform/armcompute/`: 82 hand-written op
   helpers plus `armcomputeUtils.cpp` (shared utilities) and `armDerivedEagerHelpers.cpp`. The latter is a
   SEPARATE, already-existing derived mechanism (ADR-0155 Section 4's "lane-backed vendors"): it registers
   `AclEagerHelper`/`AclEagerLegacyHelper` per canonical row or legacy tuple the ACL `KernelExpr` lane
   (`AclKernelExprLane.cpp`, `AclLaneMetadata.h`'s `SD_ACL_EXPR_TRANSLATIONS`) admits and no hand-written
   `PLATFORM_IMPL`/`PLATFORM_TRANSFORM_STRICT_IMPL` already claims — additive-only, never touching an existing
   hand file. **Decision: ACL gets exactly one eager-delegation mechanism going forward, this ADR's central
   builder** (`DerivedDelegationHelper` + `ProgramApiMapping` + an ACL `DeviceProfile` + a
   `DelegationMappedExecutor` that calls the ACL function), the same shape oneDNN/cuDNN use above —
   `armDerivedEagerHelpers.cpp`'s lane-backed path is not a parallel long-term mechanism for families this
   builder can express; it stays only for rows the builder cannot yet reach. `AclEagerHelper`/
   `AclEagerLegacyHelper` are retired family by family as each is converted, never left double-registered: the
   centrally-converted rows (below) are named explicitly in `armDerivedEagerHelpers.cpp`'s own exclusion list so
   the outcome does not depend on deferred-provider static-init order across translation units.

   **Converted and deleted** (`platform/armcompute/aclElementwiseDerived.cpp`, `ELEMENTWISE/1`, reusing the
   SAME `classifyActivationDispatch`/`EpilogueActivation` vocabulary oneDNN's `eltwiseDerived.cpp` uses):
   `relu.cpp`, `relu6.cpp`, `hardtanh.cpp`, `clip_by_value.cpp` and `lrelu.cpp` (RELU/CLAMP/LEAKY_RELU members,
   exact — ACL's `NEActivationLayer` CLAMP/LEAKY_RELU calls plus each file's own proven `legacyedges::fixupEdges`
   trusted-region fix-up, generalized into one parameterized `clampFixup` covering every (low, high, clampNaN)
   the four CLAMP-family hand files used); and the legacy `TRANSFORM_STRICT` "Exp" tuple's `exp.cpp` (EXP
   member, `approximateTranscendental = true`, the same `-87 < x < 88` fix-up `exp.cpp` already proved, carried
   forward rather than re-derived). `(platform/armcompute/aclReduceDerived.cpp`, `REDUCE/1`, reusing oneDNN's
   `reduceRegionMapping`): `reduce_sum.cpp`, `reduce_mean.cpp` and `reduce_prod.cpp` — `NEReductionOperation`
   (SUM, exactly one axis, matching `reduce_sum.cpp`'s own restriction), `NEReduceMean` (SUM finalized by
   division, any number of axes in one ACL call) and `NEReductionOperation` (PROD, chained sequentially for
   multi-axis exactly as `reduce_prod.cpp` already did). `AclDerivedDelegationParityTest`
   (`platform-tests/.../linalg/mixed/`) covers both tables: admission through op timing, the eager-delegation
   census, bit-exact values for the CLAMP family over an edge-case grid (NaN, signed zeros, subnormals,
   infinities, bound ties), the `-87..88` trusted-domain bound for EXP under the approximate-transcendental
   permission, and the REDUCE summation-order bound `DerivedDelegationHelperParityTest` uses for oneDNN. This
   review has no ARM hardware; the test class says so in its own header and the values it asserts on this x86
   host are tautological (helpers-on IS helpers-off when `HAVE_ARMCOMPUTE` is unset) — it becomes a real parity
   check only on an ARM build.

   **Narrowed versus the hand files they replace:** `reduce_sum`/`reduce_mean`/`reduce_prod`'s derived table
   only admits `keepDims == true` (the reduced axes are read back from the output shape, `x->sizeAt(i) !=
   z->sizeAt(i)`, not from an explicit axes attribute); the removed hand files passed `keepDims` through
   unconditionally including `false`. The CLAMP-family fix-up also requires non-aliased operands
   (`legacyedges::fixupOperandsUsable`) for every member including EXP; `hardtanh.cpp`/`clip_by_value.cpp`/
   `exp.cpp` carried no such check themselves. Both narrowings only decline a call to native CPU execution
   (never a wrong result) and were not exercised on ARM hardware to confirm they are costless in practice.

   **Also fixed, not converted: `pow.cpp`.** `arm_compute::NEElementwisePower` ran completely unconditionally,
   never gated by the approximate-transcendental permission even though it is not proven correctly-rounded
   against native's libm `powf`/`pow`. `ADD`/`SUB`/`MUL`/`DIV`/compare/logical binary rows have the same
   un-permissioned-approximation shape as `pow.cpp` structurally, but were not independently re-measured against
   native here. `pow.cpp`'s `PLATFORM_CHECK` now calls `kernelspec::approximateTranscendentalRejection` directly
   (the one place a hand-written vendor file is expected to read the permission when no central mapping exists
   yet for its family — `ELEMENTWISE_BINARY` below). This is a narrowing, not a conversion: `pow` is still
   hand-written and still runs under `ENGINE_ARM`, just no longer unconditionally.

   **Central gap confirmed: `windowRegionMapping` (POOL/1, CONVOLUTION/1) is FLOAT32-only**, the same gap
   item 7 above records for cuDNN. `avgpooling2d.cpp`/`maxpooling2d.cpp` and `conv1d.cpp`/`conv2d.cpp`/
   `depthwiseConv2d.cpp`/`deconv2d.cpp` all stay fully hand-written; no `windowRegionMapping`-built ACL
   executor exists anywhere in the tree yet (oneDNN's own CONVOLUTION/MATMUL are "scoped, not converted" above
   for a structural epilogue-claim reason, not this dtype gap — ACL's conv2d has the identical fused-epilogue
   problem via `claimArmConvolutionEpilogue`/`armEpilogueActivationInfo`, on top of the FLOAT32-only gap).
   `matmul.cpp`/`xw_plus_b.cpp` (dense `CONTRACT/1`, `denseContractMapping`) are the same: no vendor anywhere
   has a `denseContractMapping`-built executor yet, and ACL's `xw_plus_b.cpp` has its own epilogue claim too.

   **No central region exists for two-input elementwise ops**, the same gap item 7 above records for cuDNN's
   `optensor.cu`. `ELEMENTWISE/1` is a one-input MAP projection; `add.cpp`, `subtract.cpp`, `multiply.cpp`,
   `divide.cpp`, `minimum.cpp`, `maximum.cpp`, `pow.cpp` (fixed above, not converted), `greater.cpp`,
   `greater_equal.cpp`, `less.cpp`, `less_equal.cpp`, `equals.cpp`, `not_equals.cpp`, `logical_and.cpp`,
   `logical_or.cpp` and `logical_not.cpp` all stay fully hand-written pending a two-input
   `ELEMENTWISE_BINARY`-shaped region (being designed separately). Verified directly against
   `AclLaneMetadata.h`'s `SD_ACL_EXPR_TRANSLATIONS`: the lane already `ADMIT`s `ADD`/`SUB`/`MUL`/`DIV` and
   `MAP`s every comparison and `AND`/`OR` ExprOp, so `armDerivedEagerHelpers.cpp`'s lane-backed path would pick
   every one of these 14 up automatically the day its hand file is deleted — but doing that now would route them
   onto the mechanism this item retires, not forward onto the two-input region, so none are deleted. `pow` is
   `SUPPLY`-only on the lane (never vendor-translated inside a composed body) and is not picked up by the lane
   either way.

   **No central region exists for softmax, layer_norm, l2_normalize, batchnorm or lrn**, the same shape item 7
   above records for cuDNN's `softmax.cu`. `softmax.cpp`, `log_softmax.cpp`, `layer_norm.cpp`,
   `l2_normalize.cpp`, `batchnorm.cpp`, `lrn.cpp` and `moments.cpp` (multi-output, the same
   `derivedHelperNeverTakesAMultiOutputOpItCoversOnlyPartly` shape `DerivedDelegationHelperParityTest` already
   proves for oneDNN) stay fully hand-written.

   **No central region exists for data movement.** `reshape.cpp`, `transpose.cpp`, `concat.cpp`, `split.cpp`,
   `gather.cpp`, `slice.cpp`, `strided_slice.cpp`, `pad.cpp`, `tile.cpp`, `stack.cpp`, `unstack.cpp`,
   `squeeze.cpp`, `expand_dims.cpp`, `flatten.cpp`, `reverse.cpp`, `broadcast_to.cpp`, `depth_to_space.cpp`,
   `space_to_depth.cpp`, `space_to_batch.cpp`, `batch_to_space.cpp`, `one_hot.cpp`, `embedding_lookup.cpp`,
   `fill.cpp`, `identity.cpp` and `copy.cpp` (registers `assign`) would all need a new central data-movement
   region keyed on index/layout remapping rather than arithmetic (a permutation/gather/scatter vocabulary over
   `LayoutContract`-style axis descriptions, closer to `IndexMovement.h`/`CoordinateCompactionContract` than to
   `ELEMENTWISE/1` or `REDUCE/1`); none exists today. `where.cpp` (registers `select`) is the one exception
   already on the lane-backed path (`armKernelExprUsable`'s compaction-program dispatch), left untouched.

   **Unconverted, already on the lane-backed path, left untouched this pass:** `prelu.cpp`, `elu.cpp`,
   `bias_add.cpp`, `sigmoid.cpp`, `silu.cpp`, `gelu.cpp` (legacy `GELU` tuple), `hardsigmoid.cpp`,
   `softplus.cpp`, `swish.cpp` (legacy `Swish` tuple) and `where.cpp`. All ten call
   `armKernelExprUsable`/`runArmKernelExpr`, which takes a live `graph::Context&`;
   `DelegationMappedExecutor::executeMappedCall(call, apiInputs, apiOutputs)` has no `Context` to call through,
   so reaching them from the central builder means re-deriving each one's ACL primitive call and trusted-region
   fix-up from scratch rather than rewiring an existing call, the same "real rewrite, not a rewire" shape item 6
   above declines for oneDNN CONVOLUTION. `elu`/`sigmoid`/`silu`/`softplus`/`hardsigmoid` also have no exact
   `ArmActivation` kind (`armcomputeUtils.h`'s enum has only `CLAMP`/`LEAKY_RELU`/`TANH`) to call directly, and
   `softplus`/`hardsigmoid` have no matching `EpilogueActivation` member at all regardless (`SOFT_RELU` and the
   plain hard-sigmoid shape are not in the enum; `HARD_SWISH` is `x * hardsigmoid(x)`, a different function).
   `tanh.cpp` is the one activation with an exact `ArmActivation::TANH` kind and no `Context` dependency, and is
   still NOT converted: mirroring oneDNN's own documented exclusion (item 5 above, "SIGMOID and TANH get no
   entry"), it never had a proven trusted domain or edge fix-up, so there is nothing for the
   approximate-transcendental permission to bound — adding a TANH mapping would be an unmeasured approximation
   wearing the same flag as a measured one. `log.cpp` and `thresholded_relu.cpp` have no matching
   `EpilogueActivation` member either (no LOG member; `thresholded_relu.cpp` calls no ACL primitive at all, a
   plain C++ loop already) and `square.cpp` the same (no SQUARE member).

9. **Vendor transcendental activations are approximate-gated, not excluded (2026-10-30).** Items 5, 7 and 8
   above each independently declined an unmeasured vendor sigmoid/tanh ("nothing for the permission to bound"),
   while items 7 and 8's own hand-written cuDNN/MIOpen/Accelerate/ACL sigmoid/tanh files kept running that same
   unmeasured approximation with **no permission check of any kind**. That asymmetry — declining to add a
   *measured* bound while leaving the *unmeasured* vendor kernel unconditionally admitted — is the defect this
   pass closes. Policy: a vendor kernel not proven bit-exact against native libm may run only under the central
   approximate-transcendental permission (`CoreConfig.approximateTranscendentalsAllowed`,
   `ND4J_APPROXIMATE_TRANSCENDENTALS`, `-Dnd4j.approximateTranscendentals`,
   `graph/kernelspec/NumericsPermission.h`), enforced the same single place every other entry in this section
   is (`resolveProgramRegionMapping`, `RowDispatch.cpp` ~673); the builder is the same
   `elementwiseRegionMapping(api, entry, revision, storage, activation, approximateTranscendental)` every other
   item in this section already uses (`RowDispatch.h` ~598). No trusted-domain fix-up is declared for any row
   below — none is proven — so each is bound only by the permission's own measured contract
   (`DerivedDelegationHelperParityTest#approximateOneDnnTransformRunsUnderPermission`, 8 ulp).

   Rows moved, all forward-only, all `approximateTranscendental = true` unless noted:
   - **cuDNN** (`platform/cudnn/activations.cu`): `sigmoid`, `tanh` — HALF/FLOAT32/DOUBLE. Supersedes item 7's
     "converting them... would gate them behind a permission that defaults off, a coverage regression" — that
     coverage was the unmeasured-approximation defect, not a benefit. `elu_bp` stays hand-written (backward,
     out of scope).
   - **MIOpen** (`platform/miopen/activationsDerived.cpp`): `sigmoid` (LOGISTIC), `tanh` (TANH, alpha/beta 1) —
     FLOAT32/HALF/BFLOAT16, the same dtypes `relu`/`relu6` (clipped-relu) already admit there. `activations.cpp`
     is now comment-only (no hand-written row left in it).
   - **ARM Compute** (`platform/armcompute/aclElementwiseDerived.cpp`): `tanh` (`NEActivationLayer` TANH) —
     FLOAT32. Supersedes item 8's "mirrors oneDNN's own exclusion" paragraph for this one row; `tanh.cpp` is
     deleted and its `DECLARE_PLATFORM(tanh, ENGINE_ARM)` removed from `armcomputeUtils.h` (this directory's own
     convention for a converted row, unlike cuDNN/MIOpen/oneDNN which leave the declaration as
     unused-but-harmless). `pow.cpp` is explicitly NOT touched by this item: it gates the permission inside its
     own `PLATFORM_CHECK` rather than on a central mapping, the per-helper-CHECK shape this ADR's Section 1
     forbids everywhere else; it is left for the two-input elementwise region (item 8's own gap note) to absorb.
   - **Accelerate** (`platform/accelerate/activationsDerived.cpp`, new file; first ELEMENTWISE/1 entry for this
     vendor — `reductionsDerived.cpp`'s existing REDUCE/1 table is untouched): `relu` (threshold 0) and `relu6`
     (as a narrow CLAMP(threshold, 6) entry, upper bound pinned to 6) are **exact**, carrying forward the SAME
     NaN/subnormal trusted-domain fix-up (`legacyedges::fixupEdges`) their removed hand files already proved —
     no permission needed, the same shape RELU/CLAMP/LEAKY_RELU take in every other vendor's table. `tanh`,
     `sigmoid`, `elu` and `silu` are approximate (none of vvtanhf/vvtanh, the composed 1/(1+exp(-x)), vvexpm1f/
     vvexpm1, or the composed x/(1+exp(-x)) is proven bit-exact); `sigmoid`/`silu` additionally carry a
     `sigmoidTailTrusted(x, -87)` fix-up (reused from `legacy_transform_edges.h`, the same domain oneDNN's own
     `silu` entry proved) because their composed `exp(-x)` step can provably overflow to `+-inf` once `-x`
     exceeds native's own clamp tail — a structural gap a permission alone does not bound. `lrelu` stays
     hand-written: `max(alpha * x, x)` has no fix-up and vDSP_vmax's NaN/tie/flush-to-zero behavior is
     undocumented in a way this review could not verify without Apple hardware (this pass has none; see
     "Verification" below). `selu`, `softplus`, `softsign` have no matching `EpilogueActivation` member at all;
     `hardsigmoid` the same (`HARD_SWISH` is `x * hardsigmoid(x)`, a different function).

   **Tests.** `CudnnDerivedDelegationParityTest`, `MiopenDerivedDelegationParityTest` and
   `AclDerivedDelegationParityTest` each gained a permission-off-decline / permission-on-within-8-ulp pair plus
   a DERIVED census assertion for their respective rows, mirroring
   `DerivedDelegationHelperParityTest#approximateOneDnnTransformRunsUnderPermission`.
   `AccelerateDerivedDelegationParityTest`'s prior `noAccelerateElementwiseFamilyExists` regression guard
   (added when no Accelerate ELEMENTWISE/1 family existed) is replaced by the real coverage it called for:
   `derivedAccelerateClampFamilyIsBitExact` (relu/relu6) plus the same permission-off/on pair and census check
   for tanh/sigmoid/elu/silu.

   **Verification.** cuDNN and MIOpen pass `tools/agent-workflow/check_syntax.py` directly (cuDNN clean; MIOpen's
   `activationsDerived.cpp` only via donor substitution against its own sibling `activations.cpp`, PROVISIONAL).
   This host has no ARM Compute or Accelerate compile database at all (no `compile_commands.json` under either
   vendor's build directory) — `aclElementwiseDerived.cpp` and `activationsDerived.cpp` (Accelerate) are
   unverified beyond manual review; neither was built or run. `bash tools/agent-workflow/pt_test_compile.sh cpu`
   reports BUILD SUCCESS for every touched Java test file. No native build, no `platform-tests` run, and no
   measurement of any vendor's actual ulp deviation happened in this pass, on any backend — the approximate
   entries above state a declared contract (the permission's 8-ulp bound), not a result reproduced on hardware.

   The migration-order note in Consequences below ("ACL elementwise (lane-backed, 15 files)") predates this
   decision and is corrected there.

Files the pilot replaces are converted in place or left registered until the user approves removing them; nothing is deleted without approval. The same applies to the helpers that make no vendor call (`transpose.cpp`) and the always-disabled ones (`reshape`, `expand_dims`), which derived registration would simply not generate. The approximate-transcendental family above is the one exception the user explicitly approved deleting (exp.cpp, mish.cpp, logsigmoid.cpp, eltwise_ext.cpp, eltwise_trig.cpp, swish.cpp, gelu.cpp, and the now comment-only sigmoid.cpp), once the central mapping and legacy bridge served every row they used to. The oneDNN POOL family above is a second, independent deletion the user authorized for this task: `maxpooling2d.cpp`, `maxpooling3d.cpp`, `avgpooling2d.cpp` and `avgpooling3d.cpp`, once `poolDerived.cpp`'s mappings covered every case they did.

10. **`windowRegionMapping` dtype parameterization, ELEMENTWISE/1's UNARY_MATH body shape, and two registration-path correctness fixes (2026-10-30).** Four changes, all central-only (`RowDispatch.h`/`.cpp`, `DerivedDelegationHelper.cpp`), none touching a vendor file:
   - `windowRegionMapping`'s `WindowRegionTuple` gained `storage`/`compute` fields (both default FLOAT32) in place of the builder's hardcoded `f32` literal, per Section 1 above. Unblocks a cuDNN POOL derived builder (`avgpool2d.cu`/`avgpool3d.cu`/`maxpool2d.cu`/`maxpool3d.cu`'s HALF/FLOAT32/DOUBLE `cudnnOperandRejection`) **unwritten** -- the parity test and builder/executor belong to that builder's own item; this item lands only the central dtype plumbing and parity-test cases they need.
   - `ElementwiseMapBody::{ACTIVATION, UNARY_MATH}` plus `classifyUnaryMathDispatch` and `unaryElementwiseMapping` give ELEMENTWISE/1 a second body shape for plain unary math (abs/neg/sqrt/square/rint/round/reciprocal + 15 transcendentals), per Section 1 above. oneDNN's `eltwiseDerived.cpp` conversion of `abs.cpp`/`negative.cpp`/`sqrt.cpp`/`square.cpp`/`round.cpp` onto `unaryElementwiseMapping` entries, and the bit-exact edge-grid parity test extension (NaN/±0/±inf/subnormals/rint halves), are **not part of this item** -- they land in a dedicated change now that the central classifier/builder exist.
   - The MATMUL region's identity-epilogue misclassification (Section 1 above) is fixed; `denseContractMapping` (CONTRACT/1) is reachable for a plain GEMM for the first time. **Not part of this item**: the `operand-list contractions need a central multi-region projection` decline (`MatmulArgSpec::operandLists`, batched_gemm) stays exactly as it was -- a correct multi-region projection needs a new mechanism (one `CONTRACT/1`-shaped sub-call per `[A,B]→C` pair, each with its own alpha/beta) that `resolveProgramMapping`'s current one-region-per-dispatch contract does not support; this item intentionally does not attempt that redesign blind.
   - The registration-time structural probe's approximate-transcendental permission race (Section 1 above) is fixed.
   - **Explicitly deferred and reported, unimplemented in this pass** (central `EpilogueConsumerProfile`/`DerivedDelegationHelper` changes large enough to need their own build-and-test cycle rather than a blind edit):
     - Centralizing the fused-epilogue claim inside `DerivedDelegationHelper` itself (today `matmulMKLDNN`'s descriptor build calls `kernelspec::claimEpilogue`/`anyEpilogueOffered` out of band; `DelegationMappedExecutor::executeMappedCall` has no claim parameter) via an additive `executeMappedCall(call, inputs, outputs, const EpilogueClaim*, int& applied)` overload (default forwards to the existing 3-argument overload with `applied = 0`) and an optional `virtual const EpilogueConsumerProfile* epilogueProfile(const ResolvedProgramCall&) const` hook (default `nullptr`) -- additive and producer-kind-agnostic (not hardcoding MATMUL/CONVOLUTION) so NORMALIZATION/ATTENTION producers can register later without a second mechanism.
     - `EpilogueConsumerProfile::approximateActivations` (a bitmask of activations a consumer computes only approximately -- oneDNN's `eltwise_gelu_tanh`/`swish`/`logistic`/`tanh` post-ops, cuBLASLt GELU, cuDNN/MIOpen fused activations) and the matching `admitEpilogue` gate (decline unless `approximateTranscendentalsPermitted()`), so a fused approximate activation is gated exactly like a standalone one. Converting oneDNN's and cuDNN's own profiles to set the bit is in scope for whoever lands this; MIOpen/ACL/MPS profiles need the same bit from their owning agents.
     - Converting oneDNN `matmul`/`batched_gemm`/`xw_plus_b` onto `CONTRACT`/`CONTRACT_EPILOGUE` derived entries depends on both items above landing first.
     - A reported, unresolved discrepancy: `KernelSpecFusedMembers.cpp:460` binds `FUSED_SILU` to the canonical row `"silu"` (guarded `NOT_EXCLUDED(OP_silu)`), not `"swish"` -- `FUSED_SWISH` (line 458) is a separate member bound to `"transform_strict/Swish"`. `DerivedDelegationHelperParityTest.java`'s `DynamicCustomOp.builder("silu")` usage was flagged as possibly targeting the wrong row; this reading did not confirm that -- it found two distinct, correctly-named fused members instead. Needs the test owner to confirm whether `EpilogueActivation::SILU`'s classification path (`classifyActivationRow`) actually keys off the `silu` row, the `Swish` row, or both, before changing the test.

## Consequences

- A new op gets delegation coverage on every vendor whose table matches its central description, with no new file. A vendor gains coverage by adding table entries and, for a new family, one builder.
- Admission, argument decode and operand wiring are identical across vendors by construction. The drift the research found (per-direction dtype differences, literal operand indices, private engines, unused cache keys) cannot recur because builders no longer own those steps.
- Measured exclusions become data. Coverage reports show why a vendor declines a row.
- Every derived helper gets an artifact cache owned by the DSP plan slot, removing per-replay primitive rebuilds for oneDNN eager helpers inside frozen segments.
- MIOpen becomes capture-safe through the shared algorithm and workspace helpers, closing a gap that is only unreachable today because ZLUDA has no CUDA graphs.
- Cost: families with genuinely bespoke vendor plumbing (oneDNN `sdpa` KV-cache layout, `gruCell` composed from matmul and binary primitives, MPS attention graph) need builders that are larger than a table entry. They still move behind the same admission stack and artifact cache.
- Migration order after the pilot: oneDNN NORMALIZATION and LAYOUT; ACL ELEMENTWISE/1 and REDUCE/1 through the
  central builder (item 8 above — corrected from an earlier "lane-backed" plan: ACL gets one eager-delegation
  mechanism, not two) and ACL layout onto `armLayoutContract` (19 files); cuDNN REDUCE and LOSS; MIOpen
  CONVOLUTION onto `ConvolutionContract`; oneDNN CONVOLUTION and MATMUL; recurrent and attention last.
