# Delegation backends developer reference: derived registration and capability certificates

This file is detail for [ADR 0159](../../ADRs/0159%20-%20Delegation%20backends.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0155 | Derived registration for delegation backends | Amended (2026-11-25, user ruling): the central numerics permission is removed. |
| ADR-0164 | Backend capability certificates from vendor authority | Proposed (design approved 2026-11-09). |

## Derived registration for delegation backends (ADR-0155)

**Former status:** Proposed; implemented in large part (2026-11-18). Amended 2026-11-25 and by ADR-0184.

The 310 hand-written `PLATFORM_IMPL` registrations repeat the same eight steps. The decision derives delegation
registration from the central KernelSpec vocabulary: keyed vendor tables and one fixed admission stack.

### Rulings on scope (ADR-0155 Status)

- A delegation backend declines only when the vendor does not implement the op. The approximate-transcendental
  permission and the per-element domain scans are removed; `approximateTranscendental` remains only a report fact.
- A declined op runs outside the lane; `legacyedges::fixupEdges` is removed. A primitive that differs from native on
  part of the input domain declines calls touching that part, with a typed `capability()` reason. A vendor result is
  never repaired.
- Family native completion (§6) and `NativeSlotRegion` (§7) are no longer delegation. §8 stands.

### 1. Vendor tables are keyed on central vocabulary (ADR-0155 Section 1)

- A vendor states coverage in central terms, never op names: `ExprGraph` body patterns, reduce monoid,
  `NormExpansion`, `MatmulContract`, `ConvolutionExpansion`, `LayoutExpansion`, `DenseRecurrenceExpansion`,
  `AttentionContract`.
- Entries are the existing `ProgramApiMapping` (`KernelTemplates.h:1667-1707`), route `DELEGATE`, not a new type.
  An omitted semantic attribute is a rejection, never an API default. `resolveProgramMapping` (`RowDispatch.h:577`)
  returns the first match.
- An exclusion is an entry with a measured reason, not a missing entry.
- POOL `storage` and `compute` must agree; a vendor never registers a second compute type. Native accumulates in
  `AggregateType<T>`.
- NNAPI stays out of eager registration.

### 2. One family builder per vendor per family

- `DelegationFamilyBuilder` has `capabilityRejection` (step 4; pure), `build` (step 6; never reads buffer contents),
  `execute` (step 7) and `needs()`.
- A builder sees only a `DelegationCall`: the `ResolvedProgramCall`, live `NDArray*` operands in API order,
  `VendorTensorLayout`s and the `EagerInvocation`. Vendor knowledge lives in builders.

#### Argument decode is already central (ADR-0155 step 2)

Decode goes through the contract describers. cuDNN `reduce.cu` and MIOpen convolution and pooling still decode by hand.

### 3. The admission stack is fixed and central (ADR-0155 Section 3)

`isUsable` runs identity (`EagerIdentity::rejection`), region (`dispatchProgramMetadata`), mapping
(`resolveProgramMapping`), operands (`vendorOperandRejection`), capability
(`DelegationFamilyBuilder::capabilityRejection`) and work floor, in that order, and returns the first rejection. No
step is skipped and no builder adds one. Inexpressible admission is a missing central fact.

**Implementation state:** Implemented in large part: `graph/kernelspec/DelegationBackend.h`,
`DerivedDelegationHelper.h/.cpp`, the `*RegionMapping.h` files and the `KernelSpecPilots.cpp` pilot.

**Open work:** Region projections for REDUCE, NORM, attention and recurrent; eager `ProgramApiMapping` lists; the
trusted-domain and exclusion-reason fields, which stay vendor-side.

**Rejected alternatives:** A new delegation-table type; op-name keys; forcing the numerics permission during the
registration probe (`ForceApproximateTranscendentalsForProbe`).

### 3a. Steps 1-3 are resolved once per call key (ADR-0155 Section 3)

Identity, describe, dispatch, MaterializedPlan, region mapping and the uncovered-output check depend on layout,
arguments and declared controls, not on data, so `resolveDelegationCall` caches them per key, for admitted and
declined calls alike. The key includes `DispatchEpoch::fingerprint()`, shape information, operand storage sharing,
scalar arguments and declared shape-value control values.

- **Invariant.** `describeBoundSlot` reads a `SOURCE_PLACEHOLDER` operand's values only for declared shape-value
  inputs (`DelegationValueSweepTest#delegationAdmissionReadsOnlyDeclaredControlValues`).
- **Per call.** `capabilityRejection` and operand materialization still run each call. The cache is dropped at
  4096 entries and when helpers register.
- **Decode.** Region decoders search attribute lists in place; a duplicate attribute still rejects the call.
- **Stateful primitives.** `DelegationCallState` (`graph/kernelspec/DelegationCallState.h`) resets on each new
  resolution. Converted primitives derive from `StatefulVendorPrimitive`, whose plain forms are `final`.
- **Heap primaries.** `allocateCanaryPaddedHostBuffer` zeroes only the data and writes the canary; a failed
  allocation throws.
- **ZLUDA host tools.** The linker and RPATH editor are resolved once in `setup_zluda`; none comes from `PATH`.
- **Measured.** A lone `add` of [1, 768]: `resolveDelegationCall` fell from 23.5% to 9.1% of each call
  (wall-clock gain not established).

### 4. Derived registration (ADR-0155 Section 4)

Each vendor registers one deferred provider (`registerDeferredHelperProvider`). Lane-backed vendors (ACL,
CPU-MLIR, Vulkan, TPU) enumerate `eagerRowsAdmittedOnLane`; pattern-backed vendors (oneDNN, cuDNN, MIOpen,
Accelerate, MPS) enumerate each builder-backed `KernelSpecRegistry` row whose key matches a table entry.
Each row gets one `DerivedDelegationHelper`.

- **Whole-op coverage.** A resolved call writes every output or declines.
- **Decline, never throw.** A provider that throws fails every helper lookup.
- **Residual `PLATFORM_IMPL`.** Tracked by the Section 8 audit.

### 4a. Pattern-backed rows resolve per op (ADR-0155 Section 4)

Rows are indexed only (CANONICAL by `descriptorHash`, hooked LEGACY by `(LegacyOpFamily, opNum)`). Each
`OpRegistrator` lookup resolves only the op it names, through `DeferredHelperResolver`. Whole-catalog readers
resolve every row first. Helper tables take a shared read lock and an exclusive registration lock.

### 5. Runtime needs and DSP segments (ADR-0155 Section 5)

- **Handle and stream.** oneDNN uses the `LaunchContext` engine (`onednnUtils::getEngine`); CUDA vendors use
  `vendorOpStream`.
- **Host synchronous.** oneDNN, ACL, Accelerate and MPS block the host; such a helper is a native region inside
  a DSP segment, never in a captured island.
- **Capture.** Algorithm choice uses `captureAwareAlgorithm`; workspace uses `PointersManager::allocateDevMem`.
- **Artifact cache.** Under a DSP plan the `DelegationArtifact` is owned by the plan slot and keyed by shape key;
  otherwise a bounded per-thread cache is keyed by `ResolvedProgramCall::fingerprint`. Buffer addresses are
  never cached.

### 6. Post-pass (no anchor)

After `execute`: `consumeEpilogue(output, members)`, then any family-declared native completion; a builder never
calls native code itself.

Supersedes: the former post-pass fix-up for the untrusted domain, now a pre-call admission (ADR-0184) in which
`capability()` declines such calls.

### 6a. Shared delegation vocabulary (ADR-0155 Section 6a)

Each recurring fact has one central owner that builders read rather than derive: `classifyActivationDispatch`,
`EpilogueConsumerProfile`, `platform/VendorDomainAdmission.h`, `vendorCaptureActive`, `vendorOpStream`,
`derivedDelegationCensus()`. A `HAND_WRITTEN` census row is conversion backlog.

### 7. Graph-level delegation stays on lane tables (no anchor)

OpenVINO, oneDNN Graph and NNAPI keep ADR-0141's lane tables; this ADR covers per-op delegation only. A slot a
graph backend declines runs as a `NativeSlotRegion` through `MultiPlatformDispatcher::selectHelper`.

### 8. Verification (ADR-0155 Section 8)

- `KernelSpecCatalogConsistencyTest`: each derived row resolves, matches its pattern, and each exclusion has a reason.
- `kernelspec_single_source_audit.py` `delegationdecode` lane: literal `INPUT_VARIABLE(n)`, `INT_ARG`, `T_ARG` and
  `B_ARG` in builder-backed helpers are offenders; the baseline may only shrink.
- Parity against `allowHelpers(false)`: bit-exact, NaN equal to NaN. A helper that fails needs a narrower trusted
  domain, not a tolerance.

**Implementation state:** Sections 3a and 4a are implemented on the CPU path; CUDA and MIOpen stateful forms
compile and link. Accelerate, ACL and MPS cannot be built on this host. The source does not state whether the
Section 5 artifact cache is implemented.

**Open work:** `ctc_loss` needs a central contract before any vendor can derive it. Not yet converted: ACL Gemm,
Accelerate Matmul and Cast, ACL Select and Cast, MPS Matmul, oneDNN squared difference, oneDNN reduction.

**Rejected alternatives:** probing every row at the first lookup; a provider that throws on unsupported input;
post-call repair of vendor results for the untrusted domain; wall-clock timing as proof of a gain.

### Pilot: oneDNN REDUCE and ELEMENTWISE (ADR-0155 Section 9)

The pilot targets oneDNN first because its research is complete. Amended by ADR-0184: native supply is not
admission. Only `CENTRAL_TYPED_ADMISSION` counts as admission. A lane serving a slot with its native op reports
`SUPPLY` (route `NATIVE_SUPPLY`) and exports `admitted=false`; it is counted apart (`supplied` in
`COVERAGE_LANE_TOTALS`, `nativeRegion=`, `suppliedIdentities`). A delegation's translated count is `translated` +
`mapped_translate` + `delegated`; `native` is never added.

#### 1. Central pieces
A `REDUCE/1` region projection in `dispatchProgramMetadata`. `DelegationCall`, `DelegationFamilyBuilder`,
`DelegationRuntimeNeeds`, `DerivedDelegationHelper` and the deferred-provider walker are new files under
`graph/kernelspec/`.

#### 2. oneDNN REDUCE builder
`reductions.cpp`'s sum, mean and prod helpers become `DELEGATE` mappings of `REDUCE/1` (`reduction_sum`,
`reduction_mean`, `reduction_mul`). MAX and MIN stay excluded for their NaN reason. Capability is
`reductionAdmission` plus a rank-1/rank-3 mean restriction.

#### 3. oneDNN ELEMENTWISE builder
An `ELEMENTWISE/1` region keyed on the central activation vocabulary: `classifyActivationDispatch`
(`EpilogueContracts.h`) maps a single-input MAP body to one `EpilogueActivation`. A vendor mapping names an
activation and a storage type, never an op or body shape. Admission uses the `onednnProfile` check. The trusted
domain is a pre-call check, `forwardDomainRejection` (`onednnPrimitives.cpp`): an out-of-domain call is declined
before the vendor runs, and native computes it (ADR-0184). Measured exclusions (tanh_bp, sigmoid_bp, sinh, expm1,
log1p) stay excluded.

#### 4. Verify
Syntax check, CPU build, registration gate at 0 issues, the parity test with `-Dbackend.artifactId=nd4j-native`,
then the existing oneDNN tests.

#### 5. Logistic family excluded; approximate transcendentals gated (2026-10-30)
oneDNN's `eltwise_logistic` is a polynomial approximation, one ulp from native at sigmoid(6.0f). Algorithms built on
it (`eltwise_swish` SILU and GELU_SIGMOID, `eltwise_gelu_tanh`) inherit that ulp. The hand-written Exp, Cosh, Mish,
LogSigmoid and PreciseGELU helpers were written to an ulp-tolerance contract, not a bit-exact one.

Decision: `CoreConfig::approximateTranscendentalsAllowed` (Java `Environment.allowApproximateTranscendentals`,
`ND4J_APPROXIMATE_TRANSCENDENTALS`, `nd4j.approximateTranscendentals`) defaults off. `graph/kernelspec/NumericsPermission.h`
reads it at the request.

Revision: the permission is the bit `ProgramApiMapping::approximateTranscendental` (`KernelTemplates.h`), enforced only in
`resolveProgramRegionMapping` (`RowDispatch.cpp`), which declines with `approximateTranscendentalRejection(mapping.entry)`.
The bit is folded into the call fingerprint. No vendor statement reads the flag.
Supersedes: a read inside each helper's own `PLATFORM_CHECK`, which this design forbids.

Legacy `TRANSFORM_STRICT` calls reach helpers only through `OpRegistrator::tryInvokeHelperLegacy`, served by the central
`DerivedDelegationLegacyHelper`. The probe `sampleResolvesMapping` enables the permission only for its own duration,
so the permission affects admission, never registration.

`platform/mkldnn/eltwiseDerived.cpp` holds EXP, MISH, LOG_SIGMOID, GELU_TANH, SILU and GELU_SIGMOID entries, each
`approximateTranscendental = true` with its proven fix-up (`legacyedges::fixupEdges`). `exp.cpp`, `mish.cpp`,
`logsigmoid.cpp`, `eltwise_ext.cpp`, `swish.cpp` and `gelu.cpp` are deleted. SIGMOID and TANH get no entry, because no
trusted domain was ever proven; they decline on every engine. Cosh is deleted without replacement: its five-primitive
composition does not fit one primitive per entry.

#### 6. oneDNN POOL; CONTRACT and CONVOLUTION scoped out
The `maxpool2d`, `avgpool2d`, `maxpool3dnew` and `avgpool3dnew` rows, forward and backward, derive from
`windowRegionMapping` in `platform/mkldnn/poolDerived.cpp`. `maxpooling2d.cpp`, `maxpooling3d.cpp`, `avgpooling2d.cpp`
and `avgpooling3d.cpp` are deleted. Known gap: SUM-mode average pool (`avgPoolDivides == false`) declines to native CPU,
a lost fast path only.

`matmul`, `batched_gemm`, `xw_plus_b` and the convolution files stay hand-written. Their fused epilogues are claimed out
of band during primitive build, and `executeMappedCall(call, apiInputs, apiOutputs)` has no `graph::Context&` to repeat
that claim.

#### 7. cuDNN
`relu` (`activations.cu`, HALF/FLOAT32/DOUBLE) is derived without a permission, since `max(x, 0)` is exact.
`reduce_sum`, `reduce_mean` and `reduce_prod` already use `REDUCE/1`. `elu_bp` stays hand-written. Not converted:
`batchnorm`, `gru`, `lstmLayer`, `static_dynamic_rnn`, `ctcloss`, `spatial_transformer`, `lrn`, `biasadd`, `optensor`,
`softmax`, `log_softmax`, and `transform.cu`'s `identity` and `silu`. Pooling and convolution stay hand-written:
`windowRegionMapping` was FLOAT32-only, and a derived and a hand-written helper for one op and engine are mutually
exclusive (`OpRegistrator::registerHelper` throws). Item 10 adds the dtype parameter.

#### 8. ACL
This builder is ACL's one eager-delegation mechanism going forward. `armDerivedEagerHelpers.cpp` keeps its lane path only
for rows the builder cannot reach. `AclEagerHelper` and `AclEagerLegacyHelper` retire family by family, never
double-registered. Converted: `relu`, `relu6`, `hardtanh`, `clip_by_value`, `lrelu` and legacy Exp
(`aclElementwiseDerived.cpp`); `reduce_sum`, `reduce_mean`, `reduce_prod` (`aclReduceDerived.cpp`). The reduce table admits
only `keepDims == true`, and the CLAMP family requires non-aliased operands; both decline to native. `pow.cpp` stays
hand-written and gates the permission in its own `PLATFORM_CHECK`. The ten lane-backed ops (`prelu`, `elu`, `bias_add`,
`sigmoid`, `silu`, `gelu`, `hardsigmoid`, `softplus`, `swish`, `where`) need a live `graph::Context&`. No ARM hardware
was available, so ACL parity is tautological on x86.

#### 9. Vendor transcendental activations are approximate-gated, not excluded (2026-10-30)
A vendor kernel not proven bit-exact against native libm runs only under the central permission, through
`elementwiseRegionMapping(..., approximateTranscendental)`. No fix-up is declared for these rows, so the 8-ulp permission
bound is their only contract. Rows moved, forward only:
- cuDNN `activations.cu`: sigmoid, tanh. Supersedes item 7's coverage argument.
- MIOpen `activationsDerived.cpp`: sigmoid (LOGISTIC), tanh (TANH).
- ARM Compute: tanh (FLOAT32); `tanh.cpp` deleted. Supersedes item 8 for this row.
- Accelerate `activationsDerived.cpp` (new): relu and relu6 exact with the NaN/subnormal fix-up; tanh, sigmoid, elu and silu
  approximate. Sigmoid and silu also carry `sigmoidTailTrusted(x, -87)`, because `exp(-x)` can overflow.
No native build, `platform-tests` run or measured ulp deviation occurred in this pass.

#### 10. windowRegionMapping dtype, UNARY_MATH and registration fixes (2026-10-30)
All central. `WindowRegionTuple` gains `storage` and `compute` fields (default FLOAT32) in place of a hard-coded `f32`.
`ElementwiseMapBody::UNARY_MATH` (`classifyUnaryMathDispatch`, `unaryElementwiseMapping`) is a second body shape for unary
math. The MATMUL identity-epilogue misclassification is fixed, so `denseContractMapping` serves plain GEMM. Operand-list
contractions stay declined. The registration-probe permission race is fixed.

**Implementation state:** Converted: oneDNN REDUCE, ELEMENTWISE and POOL; cuDNN relu, sigmoid and tanh; MIOpen sigmoid and
tanh; ACL ELEMENTWISE and REDUCE; Accelerate relu and relu6. ACL and Accelerate are unverified. Design only: CONTRACT and
CONVOLUTION derived families, and the cuDNN POOL builder.

**Open work:** An additive `executeMappedCall` overload taking `const EpilogueClaim*` and `int& applied`, plus a virtual
`epilogueProfile(const ResolvedProgramCall&)` hook (default `nullptr`), to centralize the epilogue claim.
`EpilogueConsumerProfile::approximateActivations` with an `admitEpilogue` gate; MIOpen, ACL and MPS profiles need the bit.
Conversion of oneDNN `matmul`, `batched_gemm` and `xw_plus_b`, after both. Unresolved: `KernelSpecFusedMembers.cpp:460`
binds `FUSED_SILU` to `"silu"`, while `FUSED_SWISH` (line 458) binds `"transform_strict/Swish"`. The source does not confirm
whether `DerivedDelegationHelperParityTest`'s `builder("silu")` targets the wrong row.

**Rejected alternatives:** reading the permission inside each vendor `PLATFORM_CHECK`; a oneDNN SIGMOID or TANH entry
without a trusted domain; deriving Cosh from its five primitives; leaving unmeasured vendor sigmoid and tanh
unconditionally admitted.

### Derived registration: consequences and migration (ADR-0155 continued)

A new op gets coverage on every vendor whose table matches its central description, with no new file.
Admission, argument decode and operand wiring are identical across vendors by construction. Every derived
helper gets an artifact cache owned by the DSP plan slot. Migration after the pilot: oneDNN NORMALIZATION and
LAYOUT; ACL ELEMENTWISE/1 and REDUCE/1; cuDNN REDUCE and LOSS; MIOpen CONVOLUTION; oneDNN CONVOLUTION and
MATMUL; recurrent and attention last.

## Backend capability certificates from vendor authority (ADR-0164)

**Former status:** Proposed (design approved 2026-11-09). The first two migration steps are implemented (NNAPI
pinned compilation; ACL RESHAPE calls `NEReshapeLayer::validate`).

Backend capability is hand-declared in vendor tables and admission rules, and real rules are found by failure.
Decision: capability is a certificate derived from vendor authority and execution, never a hand table.
KernelSpec rows define the candidate space; a certificate supplies the verdict.

### Certificate (ADR-0164)

Fields: `subject` (the `ProbeKey`, reused verbatim), `device`, `libraryVersion` (linked at runtime, never a
configure-time header), `recipeRevision`, `tier`, `verdict` (ADMIT, DECLINE(reason), UNPROVEN), `evidence`, `provenance`.

- STRUCTURAL: the vendor's own admission or build entry point accepts the subject.
- NUMERIC_SAMPLED: real compile and execute agrees with native within the row's bound, over a sample set
  that includes NaN, +/-Inf, +/-0, subnormals, dtype extremes and index edges.
- NUMERIC_ANALYTIC: reviewed, versioned facts sampling cannot prove; a sampled pass never promotes them.

### Admission consumes certificates fail-closed

- ADMIT with device, library version and recipe revision matching exactly: admit.
- DECLINE, UNPROVEN, a missing certificate or any key mismatch: decline. Never fall back to native or another
  lane, never narrow silently, never execute speculatively. A key mismatch schedules a re-probe.
- ADMIT requires STRUCTURAL where vendor authority exists, plus NUMERIC_SAMPLED for numerics the structural query does not cover.

### Probes, persistence and vendor authority

Entry points: `probeStructural`, `probeSampled` (with `SampleSpec adversarialSet`), `analyticFacts`. Sampled
probes need real devices; until a sampled certificate exists the subject is UNPROVEN and declines. Analytic
facts come from build-time vendor tables, guarded by a version check that fails the build when a table stops
parsing. cuDNN's `check_support()` is structural only. MLX, Accelerate/BNNS and Hexagon have device presence only.

### Reference-lane libm leaves

On CPU and CUDA/NVRTC, `graph/reference/ReferenceLibmAuthority` calls the same `sd::math::sd_*` values native
calls, so those leaves need no certificate. Vulkan's replay proves only f32 and f16. Vulkan f64
transcendentals, TPU/PJRT and backends without eager `DeclarableOp::execute` need a NUMERIC_ANALYTIC certificate
keyed by `(mathLibraryId, leaf, computeType)`. **2026-11-10 addendum:** MLX-GPU `EXP` flushes results below
2^-126 to zero, a NUMERIC_ANALYTIC value-range fact, recorded in prose until the registry exists.

### Migration order

Order: Vulkan; oneDNN; ACL; oneDNN Graph and MLIR; NNAPI; OpenVINO; PJRT; Triton; MIOpen then cuDNN; MLX,
Accelerate/BNNS and Hexagon (sampled certificates only). The `SampleSpec` generator comes first. A hand-declared
rule is deleted only when its replacement certificate is produced and consumed.

**Implementation state:** Status says the first two steps are done; the migration list marks ACL and NNAPI done
(the source does not reconcile them). The certificate registry is still Proposed.
**Open work:** migration items not marked done; the `SampleSpec` generator; the MLX `EXP` fact; runtime-linked
version keys for cuDNN (now from installed headers) and MIOpen (pin in an unreached CMake block).
