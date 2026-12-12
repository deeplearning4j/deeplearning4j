# KernelSpec developer reference: Kernel selection, routing and dispatch

This file is detail for [ADR 0141](../../ADRs/0141%20-%20KernelSpec%20IR%20and%20lowering.md). The ADR states
the model and the main decisions. This file holds the rules, contracts, named types, per-case decisions,
implementation state and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code
cites those ADRs by number and anchor (`ADR-0184 decision 5`); a heading here carries the anchor text
literally, and the [index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git
history: `git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0168 | Central dispatch graph | Accepted (2026-11-10). |
| ADR-0167 | Per-op routing policy | Implemented (pending build/test) (2026-11-10). |
| ADR-0163 | Runtime per-helper-engine selection for eager dispatch | Implemented for the eager `OpRegistrator`/`PlatformHelper` path, which covers every compiled-in vendor through `DerivedDelegationHelper` (ADR-0155). |
| ADR-0189 | Device-profile override | Proposed (2026-11-19). |
| ADR-0142 | CPU-AUTO profitability floor and GEM_AUTO ranking | Proposed (2026-10-19). |
| ADR-0058 | Multi-Backend Kernel Selection and Management | Accepted |
| ADR-0055 | Kernel Selection and Dynamic Plugin Loading System | Accepted |
| ADR-0059 | Multi-Backend Op Execution System | Proposed |

## Central dispatch graph (ADR-0168)

**Former status:** Accepted (2026-11-10); Phase 0 landed, Phase 1 in progress. Builds on ADR-0116 / 0141 / 0151 / 0155 / 0159 / 0163 / 0167; replaces none of them.

An op runs as the native kernel, a lane's translated primitive program, a mapped vendor API (`ProgramApiMapping` `TRANSLATE`), a delegated vendor ABI (`DELEGATE`) or a native-slot supply. Three levels choose among these (eager helper dispatch, DSP graph lane per segment, in-lane realization), each with its own key and cache. Outcomes were prose parsed by text search, and identity and cache keys disagreed. The decision is one centrally owned dispatch graph: nodes are dispatch cells, edges are routes carrying a typed verdict, and every level consults it. Each phase keeps the tree behaving identically until a phase explicitly switches authority.

### 1. `RouteVerdict`: the typed outcome (Phases 0-2)

`graph/kernelspec/RouteVerdict.h` defines `RouteOutcome { ADMIT, SUPPLY, DECLINE }`, `RouteCause` (a closed enumeration; `UNCLASSIFIED` marks prose no producer has typed), `RoutePrimitive { kind, ordinal }` and `RouteVerdict { outcome, cause, primitive, capability, token, text }`. `text` is the rendered explanation, byte-identical to today's wording during migration.

- Each producer fills the cause where it knows the fact. A consumer never searches `text`; `text()` is for logs, exceptions and JSON.
- A plain string converts to `DECLINE / UNCLASSIFIED`; an empty one to `ADMIT`. A vendor constraint is stated by `RouteVerdict::libraryLimit(name, text)`.
- A native supply is not admission (amended by ADR-0184): a lane admits a call only through its own typed translation.

Migration: Phase 1a types the producers up to `RegisteredLaneTables::admit`. Phase 1b reports text-versus-verdict disagreements as `ROUTE_VERDICT_TEXT_FALLBACK`, which are not issues; zero on every artifact is the Phase 1c gate. Phase 1c deletes `suppliedTokenOf`'s text search, `classifyLaneCoverageCause`'s templates and the sentinel prefixes, and makes the `std::string` conversion explicit. Phase 2 gives the eager and graph-lane levels the same type.

### 2. `DispatchCell`: one identity and one dtype derivation (Phase 3)

A dispatch cell is `{op identity, dtype cell, device profile}`. The op identity is the census key (`declarable/<name>`, `legacy/<FAMILY>/<opNum>`); a KernelSpec row is reached from it, never used as a second key. One function derives the dtype cell for all levels. `RoutingPolicy::setText` throws on an unknown op key.

### 3. `DispatchEpoch`: one generation for every mutable routing input (Phase 4) (ADR-0168 section 3)

`system/config/DispatchEpoch.h` holds, per input class (routing policy, numerics permissions, helper configuration, Triton compile scope), a hash of the input's value, a combined fingerprint and a monotonic generation. The owner reports the hash on initialization and on each change.

- Cache keys use the fingerprint, not the generation. It is deterministic across processes (FNV-1a over canonical text, never `std::hash`), so it can join a persisted identity.
- The fingerprint is part of `NativePlanCache::Key` (replacing `routingPolicyGeneration`), `SegmentCacheKey`, the disk `ArtifactIdentity` and the census keys.
- A change affects plans and segments compiled afterwards; nothing is cleared.

### 4. `DispatchGraph::routesFor`: the query (Phase 5)

`routesFor(DispatchCell, epoch)` returns the ordered candidate routes, each with its `RouteVerdict`, and the chosen route with its reason. Execution and the census share it. A `RouteReceipt` stores the answer on the segment at lowering, so an audit reports the decision made, not the current policy's answer.

### 5. `CostPolicy` and `LaneCatalog` (Phase 6)

One declaration per lane or backend holds its engine id, factory, build guard, `LaneKind`, device-profile provider and default priority. Priorities are declared there, ties are rejected at registration, and each profitability floor is a named entry. `rankForAuto` must be implemented from this data or removed. Two in-lane mappings that resolve one region without a declared preference are rejected.

### 6. Region registry and vocabulary table (Phase 7) (ADR-0168 §6)

- A registry of legal region keys and attribute names with kinds. A `ProgramApiMapping` naming an unknown key, attribute or kind fails at seal time.
- One table per primitive enumeration generates the enum, count, names, arity and flags, replacing `kExprOpCount` / `kTensorOpCount`.
- A typed integer constant `CONST_I` makes 64-bit literals exact; constants are `double` only (`ExprNode::f`) today.
- New primitives get their own ADRs with native consumers (computed-index store, data-dependent loop, keyed fold, `LOG2` / `LOG10`, `POPCOUNT`).

### 7. Missing-row campaign (R0 and the adjoint table, started 2026-11-10)

The 385 declarable ops without a row, and the hand-written backprop rows, are closed in this order. The campaign's ADR number is ADR-0169, still to be written.

- R0 (landed; census reporting to come): one row file per batch (`impl/KernelSpecRows<Batch>.cpp`). The no-body categories `CONTROL`, `LIST` and `HOST_EFFECT` keep arity and dtypes and are reported as natively deferred.
- Adjoint table (next): one table maps each primitive op, reduction kind and data-movement op to its backward rule; `_bp` rows are generated from forward rows.
- Then the row batches in parallel: elementwise, layout, recurrence, normalization, convolution, losses.
- Deferred by decision: `SEARCH_SORTED`, sparse primitives and structural-op programs.

**Implementation state:** Phase 0 landed; Phases 1a and 1b are in progress. The 2026-11-11 CPU catalog run listed 69 text-fallback answers from three producers. The strict replay is clean on CPU, Triton/NVRTC/PTX, StableHLO, Vulkan and NNAPI/ACL/armcompute; MLX is unchecked on Linux. Landed on CPU only: the routing-key validator (`RoutingIdentityKeys.h`), `HelperAdmissionScope`, `programApiMappingDefect` (a defect counts as an issue), the operand-dtype census, and `nd4j.helpers.opPriority` for the legacy helper hooks (ADR-0167 item 8). The region vocabulary is recorded and checked, not declared. Sections 3 to 5 are design only.

**Open work:** the Phase 1c gate and Phase 2. Not done: a WIDEN after the rebind in `emitPosition` and `ShapeConstantStageHooks.h` (OpenVINO fails a U32 `range` whose delta is not 1); Triton's carried type for LOOP/WHEN rounds (`tritonAtCarriedType`); declared legal bindings per primitive; two-operand retyping (`DTYPE_PAIR_SWEEP_GAP`); a sealed attribute table (nine oneDNN mappings have no sample, e.g. `MatMulEpilogue`, `BatchNormInference`, `axpy`); removal of unreachable integer `STORAGE_ROUND` branches in NVRTC, PTX, OpenVINO, MLX and SPIR-V at the next build.

### 8. Acceptance and coverage (ADR-0168 section 8)

An op is implemented by a kernel spec program, not by a per-dtype prover; the census is not a list of
expected refusals. A backend takes a call only when the native op's descriptor (`DECLARE_TYPES`) lists
its dtype combination and a kernel spec implementation exists there (for delegation, a mapping
translates the call). Otherwise the native op runs the call, and nothing else is recorded.

**Coverage is row-level:** a backend covers an op when an implementation or delegation mapping exists,
whatever dtypes it takes. **The descriptor is the only dtype list.** A narrower program, row signature
or lane type binding is widened where declared, never kept as a limit. "Exists" is read from
declarations (ADR-0151 section 7), with no artifact loaded. Mapping type lists are not refusals.

Removed: tables of expected declines; tests that require or fail on a decline; dtype sweeps that
enumerate declines; new decline cause codes for one op.

Still a failure: a backend computing something other than native for a call it takes; an admitted call
whose emission fails (`EMISSION_DEFECT`); a second authority vetoing a taken call, such as the plan's
`isCapturable`.

Refused dtypes inside implemented rows run on the native op and are not failures. The source lists
where a declaration would need widening: central programs (`NORM` integer input; `MAP` signatures
floordiv, FloorDiv, atan2, LogPoissonLossFull, Epsilon, adjust_hue, adjust_saturation,
crop_and_resize), lanes (OpenVINO `DOUBLE` compute and held-wide half outputs; MLX without device
64-bit float) and delegation (`FLOAT / FLOAT` mappings where the vendor takes more).

#### Second authorities and over-asks removed

- Plan capturability (not yet built): a slot with `OP_TRAIT_HOST_READBACK` is eligible when a lane its
  range is placed on takes it. `NativeSlot::isCapturable()` is unchanged, so the slot never enters a
  device capture.
- Storage-only bindings: a body-less movement's rest state is exempt from the narrow-compute rule.
- Held-wide outputs: only MATMUL is asked `roundedOutputRejection`.

#### Supplied types are answers

A lane whose `bindTypes` cannot compute a type returns the `SUPPLY` verdict
(`admissionSuppliesComputeType`); the central admission keeps the member as a native region. A lane's
gate reads the verdict, never its text.

#### Tests and report

`KernelSpecLaneRowParityTest` proves each call a lane takes against native; a call not taken is no
case. The hand-kept decline tables of `MiscRowsStrictLaneParityTest`, `GatherCentralLaneParityTest`,
`TritonReductionGapParityTest`, `RandomFamilyRawBitParityTest`, `FusedLlmKernelSpecLaneParityTest` and
`DelegationCatalogParityTest` are deleted. A `DECLINE` finding is raised only for an op no call of the
lane admits.

#### Gates and type migration

Phase 1b: zero `ROUTE_VERDICT_MISMATCH` issues in `KernelSpecCatalogConsistencyTest` on CPU, CUDA and
Vulkan. Phase 1c: no `find(`, `compare(` or equality test on admission text remains in
`RowDispatchTemplates.h`, `RowDispatch.cpp` or `KernelLaneCoverage.cpp`. Until then the text classifier
and typed verdict coexist. Since 2026-11-13, `admissionSuppliesComputeType(laneName, DataType)` is the
only supply helper.
Supersedes: the width-keyed `admissionSuppliesPrecision`, which no longer exists.

**Implementation state:** Partly implemented. Measured: held-wide outputs (CPU builds 8 to 20) and the
`Where` selection (build 27). Saved, not yet built: plan capturability, the derived-helper census, the
composition decline reason, the OpenVINO `NonZero` coordinates.

**Open work:** measure the `PeftMatmulBound` change for `dora_matmul`; build the saved items; remove the
text path at Phase 1c.

**Rejected alternatives:** declined-call tables or dtype sweeps as coverage; per-op decline cause codes;
a second capturability veto; matching verdict text.

## Per-op routing policy (ADR-0167)

**Former status:** Implemented (pending build/test) (2026-11-10). Extends ADR-0163 and the DSP backend priority; replaces neither.

An op with several realizations was routed by three independent decisions (eager helper engine, DSP graph backend per segment, in-lane realization per row and dtype), none configurable per op. Disabling a whole vendor was the only lever, and a registered `ProgramApiMapping` shadowed the lane's own emitter. This ADR adds a `RoutingPolicy` registry owned by `sd::config::CoreConfig`.

### One rule grammar, one registry (ADR-0167 Decision)

Rules are keyed by op (`declarable/<name>`, `legacy/<FAMILY>/<opNumber>` or a row name), dtype (census token or `*`) and device (artifact or profile name, or `*`). The most specific match wins, in the order op+dtype+device, op+dtype, op+device, op. Text form: `op[:dtype[@device]]=choice,choice;...`. The three properties stay separate: `nd4j.helpers.opPriority` (eager), `nd4j.dsp.opBackendPriority` (graph lane) and `nd4j.dsp.opLaneRoute` (in-lane, `mapped` or `translated`). No level may drop a choice at another level. Unknown names throw at set time.

### Semantics (ADR-0167 Decision)

- No matching rule: current behaviour is unchanged.
- A matching rule is exclusive. Only its listed choices are candidates, in order, so native as a last resort must be listed.
- Fail closed: if no choice can realize the op, it fails at admission or compile naming the rule. There is never a silent fallback or a mid-flight switch.
- A change of rule between adjacent slots is a segment boundary.
- In-lane rules do not mutate mapping or token tables, which the KernelSpec registration gate audits.
- `routingPolicyGeneration` is part of the DSP plan cache key. A change affects only later-compiled plans; plans and captured graphs are not cleared.

### Legacy keys (ADR-0167 Decision)

Legacy keys address the families in `loops/legacy_ops.h`, which keeps what the retired `tritonExcludeOps` knob could do. At the eager level only families with a helper hook are accepted: `TRANSFORM_SAME`, `TRANSFORM_FLOAT` and `TRANSFORM_STRICT` on CPU and CUDA, and `REDUCE3` on CPU. Other families are rejected at set time.

Supersedes: the 2026-11-10 text that rejected every legacy key at the eager level.

### Graph-lane pins fail closed (ADR-0167 Decision)

A rule with no `native` is a pin, treated as an explicit segment override. A listed backend that declines is terminal, with no replay absorption and no native fallback. If none admits the slot, the plan fails with `KERNEL_FAILURE`, naming the rule, the op and each backend's reason. The checks live in `graph/RoutingPolicySegmentHelpers.{h,cpp}` and run at segmentation and again after placement. A violation throws `GraphLanePolicyViolation`, and the failure stays until the rule changes.

**Implementation state:** Built in source. The source records that nothing has been built or run, and that the 2026-11-11 key-validation items are compiler-verified only. `system/Environment.h` is deliberately untouched.

**Open work:** Native CPU, CUDA, Vulkan and TPU changes and the Java test are unverified. `KernelLaneCoverage.cpp` repeats the lane-registration sequence at five sites. A `PORTABLE_REPLAY` empty CUDA-graph handoff is unguarded.

**Rejected alternatives:** Flat forwarders in `system/Environment.h` (its doc comment forbids them). Mutating mapping tables from policy (the gate and the tables would disagree). Cost scoring that runs before the policy (`rankForAuto` runs after it).

## Runtime per-helper-engine selection for eager dispatch (ADR-0163)

**Former status:** Implemented for the eager `OpRegistrator`/`PlatformHelper` path, which covers every compiled-in vendor through `DerivedDelegationHelper` (ADR-0155). DSP graph lanes are out of scope.

The only runtime switch, `helpersAllowed()`, was all-or-nothing. This ADR adds an engine-keyed switch at `KernelDispatchHelper::helperEngineEnabled` and `helperEngines`, so one vendor can be disabled without a rebuild.

### C++ (ADR-0163 Decision)

`sd::config::CoreConfig` (`system/config/CoreConfig.h`) owns the disabled-engine mask, the disabled set and the priority override (empty means build-time order). `compiledInHelperEngines()` lists what the artifact was built with, and every name-list setter throws on an unknown or not-compiled-in name. The leaf header `execution/EngineNames.h` provides `samediff::tryParseEngineName` with vendor aliases. cuDNN and cuSOLVER share `ENGINE_CUDA`, so disabling `"cuda"` disables both.

### Java (ADR-0163 Decision)

`CoreEnvironmentConfig` gains six String-based methods, and `ND4JSystemProperties` adds `nd4j.helpers.disabled` and `nd4j.helpers.priority`. The Cpu, Cuda, Vulkan and LevelZero environments apply them at construction without a swallow-all catch, so an unknown name fails backend init. `nd4j.helpers.disabled` does not reach DSP graph lanes, because that would bypass the `ModeContract` strict-mode contracts.

**Implementation state:** Implemented for the eager path. No test run is recorded.

**Open work:** cuDNN and cuSOLVER cannot be disabled separately. Splitting them needs a new `samediff::Engine` value or a second identity axis, and is deferred.

**Rejected alternatives:** Routing DSP graph lanes through `nd4j.helpers.disabled` (bypasses `ModeContract`).

## Device-profile override (ADR-0189)

**Former status:** Proposed (2026-11-19). Builds on ADR-0184, ADR-0178, ADR-0168 §3 and ADR-0115. No
behavior change while no override is set.

Device limits are legalized in the lowering (`VulkanSoftFloat64Pass`, `VulkanWideIntegerPass`, packed 8/16-bit
storage, FP8 widen/narrow, HALF emulation). These paths run only on devices that lack the feature, so a capable
host never exercises them against native. The only lever, `ND4J_VULKAN_DISABLE_SHADER_FLOAT64` / `_INT64`,
recreates the Vulkan device for one engine. Decision: one process-wide override that only removes capabilities,
applied where the live profile is resolved.

### Spec and validation (ADR-0189 Decision)

The value is held in `graph/kernelspec/DeviceProfileOverride.h`. Grammar: `spec := entry (';' entry)*`,
`entry := engine '=' item (',' item)*`, `item := '-' CAP | '+' CAP | NAME`. `CAP` is one of FP16, BF16, FP8, FP64,
INT64, INT8, STORAGE16, SUBGROUP, ATOMICS, MATRIX_UNIT, STORAGE8 or INT8_DOT.

- `-CAP` removes the capability and its element types from every registered device of the engine. Removing an
  absent capability is a no-op and needs no hardware.
- `+CAP` asserts that every registered device has it. `NAME` is a canonical profile (for example `vulkan:mali`);
  only its capability bits apply.
- The override never adds a capability. Unknown names, malformed items, and any `+CAP` or profile that a device
  lacks throw, and `setDeviceProfileOverride` then changes nothing. `+CAP` and profiles for an engine with no
  registered device are rejected, since they cannot be checked.
- `registerDeviceProfile` asks `deviceProfileOverrideRejects` before it stores a device.

### Application (ADR-0189 Decision)

- `registeredDeviceProfiles()` returns `restrictDeviceProfile()` of each live profile. The restricted profile is
  tagged `[override <caps>]`, so `profileKey()` differs.
- Raw-hardware lowerings ask `deviceProfileOverrideRemoves(engine, capability)`. `VulkanPipelineCache` clears the
  removed capabilities from its snapshot.
- A removal that no canonical tier absorbs (`-INT64`, `-SUBGROUP`) fails closed in every tier. Canonical sample
  profiles never stand in for the live device.

### Cache keys and configuration (ADR-0189 Decision)

The normalized spec is the `DEVICE_PROFILE` input of `DispatchEpoch` (`system/config/DispatchEpoch.h`), so every
fingerprinted key changes with it. Nothing is cleared: keys built under an earlier override are not found, and
returning to that override finds them again. `ND4J_DEVICE_PROFILE_OVERRIDE` and
`nd4j.environment.deviceProfileOverride` set the same value; a rejected value fails initialization.

### Verification and limits (ADR-0189 Consequences)

`platform-tests` `DeviceProfileOverrideTest` checks each cell bit-exact against native eager, with helpers off,
under the hardware profile and a reduced one. Limit: the Vulkan logical device keeps the feature, so only
lowering sees less.

**Implementation state:** The source records the ADR as Proposed and states no implementation progress.

**Rejected alternatives:** a per-feature device mask (`vulkanDisable*`), which cannot reach lowerings that create
no device; a per-lane switch, which re-creates the drift this ADR removes; a thread-local override, which would
key a shared plan by whichever thread compiled it.

## CPU-AUTO profitability floor and GEM_AUTO ranking (ADR-0142)

**Former status:** Proposed (2026-10-19). Stage 1 implemented (behavior-identical); stage 2 not yet authorized.
Amends ADR-0061 (CPU AUTO cascade membership).

`GEM_AUTO` picks each segment's `GraphBackend` through two asymmetric gates. `MlirCpuGraphBackend` and
`ArmHybridGraphBackend` enter the catalog only when `backendPriority_` names them, and a profitability floor,
duplicated in `canFuseSegment` and `canResolveSegment`, rejects segments under 2 ops. Stage 1 adds the mechanism
with zero behavior change on CPU and CUDA. Stage 2 flips the CPU catalog gate and enables real ranking.

### Stage 1: one floor and a ranking hook (ADR-0142 stage 1)

- `clearsProfitabilityFloor(segSize, rngSingleton, explicitSegmentOverride)` in the new `GraphBackendCostModel.h`
  returns `explicitSegmentOverride || rngSingleton || segSize >= 2`. Both MLIR call sites use it.
- `rankForAuto(request, candidates)` is the GEM_AUTO hook, called from `segDispatchCompile()`. Stage 1 makes it a
  literal no-op, because a re-sort by `resolutionPriority()` would undo a `backendPriority_` override.

### Stage 2: catalog flip and performance veto (ADR-0142 stage 2)

Stage 2 is not yet authorized. It needs both conditions below.

- **(a) Correctness.** The `MLIR CPU JIT` guard at `NativeDynamicShapePlan_segments.cpp:1055-1057` becomes an
  unconditional push only after `KernelSpecLaneRowParityTest` and every `MlirCpu*ParityTest` pass.
- **(b) Performance.** A lane must not win a ranking it loses on speed. Per segment class and dtype, its compiled
  time is measured against native oneDNN/ACL slot-by-slot execution. A lane that is not as fast loses ranking for
  that class only and stays admitted. The veto is carried by `GraphBackendSegmentScore` (currently empty); speed
  data lives in a measured-performance table, not in a correctness manifest.
- Sign-off: no class may exist where MLIR is admitted, ranked first, and measurably slower. The veto must be
  populated before the flip.

**Implementation state:** Stage 1 is implemented; stage 2 is not authorized.

**Open work:** Wire the same hook into the CUDA precompile `lowerSegment` call (`NativeDynamicShapePlan_cuda.cu`)
and the seal-time call in `NativeDynamicShapePlan.cpp`. The source's required sweep uses `--tokens 20`, which
conflicts with the AGENTS.md norm of `--tokens 250` for performance claims; the source does not resolve this.

**Rejected alternatives:** a `KernelLaneParity` manifest gating AUTO admission. Admission stays with each
backend's `canResolveSegment` and the parity suites; a manifest would be a second, driftable source of truth.

## Multi-Backend Kernel Selection and Management (ADR-0058)

**Former status:** Accepted. Related to ADR-0055 (auto-tuner, performance registry, plugin system) and ADR-0059
(routes between JVM backends; orthogonal).

Operations used the first available platform helper, and enable/disable was global only. The decision adds a C++
dispatch helper, a kernel registry with JNI bindings, and a Java fluent API on `SameDiff`.

### 1. KernelDispatchHelper (C++) (ADR-0058 Decision 1)

`dispatchWithAutoTune` is called from `DeclarableOp::execute()`. In priority order: `SD_KERNEL_FORCE_ENGINE`
restricts dispatch to one engine; engines named in `SD_KERNEL_DISABLE_ENGINES` are skipped; with
`SD_KERNEL_AUTOTUNE=1`, usable helpers are benchmarked and the best is chosen, with cached results reused;
otherwise the first usable helper runs. With no usable helper, native `validateAndExecute` runs.

### 2. KernelManager (C++ with JNI bindings) (ADR-0058 Decision 2)

`libnd4j/include/ops/declarable/KernelManager.h` is the central registry for discovery, per-op and global engine
preference, and enable/disable. Its Java wrapper is `KernelManager.java`.

### 3. KernelConfiguration (Java fluent API) (ADR-0058 Decision 3)

Reached through `SameDiff.kernelConfiguration()`, with presets such as `CPU_OPTIMIZED` and `AUTO_TUNE`. Environment
variables: `SD_KERNEL_AUTOTUNE`, `SD_KERNEL_FORCE_ENGINE`, `SD_KERNEL_DISABLE_ENGINES`, `SD_KERNEL_CACHE_PATH`,
`SD_KERNEL_VERBOSE`, `SD_KERNEL_WARMUP_RUNS`, `SD_KERNEL_BENCHMARK_RUNS`.

### Consequences (ADR-0058)

Auto-tuning is opt-in and disabled by default. It adds startup latency on the first run of each op, and
configurations that differ across environments can cause inconsistent behavior.

**Implementation state:** The source records the ADR as Accepted. Its file table lists the registry, environment,
auto-tuner, performance-registry, `DeclarableOp` and Java files as changed or created; it does not state how
complete they are.

## Kernel Selection and Dynamic Plugin Loading System (ADR-0055)

**Former status:** Accepted. Extended by ADR-0058 (`KernelManager`, Java fluent API).

The first available PlatformHelper was always used, nothing was benchmarked, and custom kernels needed a
library rebuild. The decision adds runtime auto-tuning per op and shape with a persistent cache, plugin
loading from shared libraries, Java APIs and PlatformHelper integration.

### Performance cache and auto-tuner (ADR-0055 sections 1-2)
`KernelPerformanceRegistry` keys entries by `KernelSignature` (`opHash`, `shapeBucket`, `dataType`). Shapes
are bucketed to powers of 2 (1-16 → 16, 17-32 → 32) to bound the cache. `KernelAutoTuner::benchmark(ctx,
executor, warmupRuns = 2, benchmarkRuns = 5)` benchmarks helpers on a cloned context, guards against
recursive tuning with an RAII `TuningGuard` and computes variance with Welford's algorithm.

### Dispatch modes (ADR-0055 section 3)
`MultiPlatformDispatcher::executeWithBestHelper(op, context, opName)` runs in one of four modes: `AUTO`
(fastest by benchmark, default), `FIXED` (named engine only), `ROUND_ROBIN` (spread across backends) and
`BENCHMARK` (always benchmark, never use the cache).

### Plugins and registration (ADR-0055 sections 4-8)
A `KernelPlugin` implements `getName`, `getVersion`, `initialize`, `shutdown` and `getProvidedKernels`.
`SD_DECLARE_KERNEL_PLUGIN(MyPluginClass)` exports `sd_plugin_create`, `sd_plugin_destroy` and
`sd_plugin_api_version`. Plugins must be compiled against a compatible libnd4j. `OpRegistrator` keys helpers
by (opHash, Engine). Java exposes `KernelSelectionConfig` and `Nd4j.loadKernelPlugin(path)`. The settings
`SD_KERNEL_FORCE_ENGINE` and `SD_KERNEL_DISABLE_ENGINES` select engines.

### Consequences (ADR-0055)
Auto-tuning is opt-in and existing code is unchanged. Costs are first-execution benchmarking, cache memory
and plugin ABI coupling. Benefits are custom kernels without recompiling ND4J, and hot reload.

**Implementation state:** The source records only Accepted status.
**Open work:** None stated.
**Rejected alternatives:** None stated.

## Multi-Backend Op Execution System (ADR-0059)

**Former status:** Proposed. Orthogonal to ADR-0055 and ADR-0058, which select kernels within one backend.

Only one backend (CPU, CUDA, ZLUDA) was active at a time, and CPU and CUDA op helpers were linked separately,
so ops could not route by device. The decision loads several backends at once, routes each op by the
location of its inputs and transfers arrays automatically.

### Native libraries and routing (ADR-0059 sections 1-3)
`MultiBackendNativeOpsHolder` loads `Nd4jCpu` and `Nd4jCuda` at runtime and falls back when one is absent.
The libraries stay separate (`nd4jcpu.so`, `nd4jcuda.so`) to avoid symbol conflicts. `BackendRoutingStrategy`
chooses the target device; its default, `DefaultBackendRoutingStrategy`, weighs the majority input device,
free device memory and user preferences. `DeviceAwareOpExecutioner` maps each `DeviceType` to an
`OpExecutioner`, transfers inputs to the target and executes.

### Reused infrastructure (ADR-0059 section 4)
`DeviceMemoryManager`, `DeviceRoutingConfiguration`, `OpExecutionDelegator` and `HybridDataBuffer` are reused.
Routing is opt-in through `DeviceAwareNd4j.enableDeviceRouting(config)`.

### Consequences (ADR-0059)
Positive: multi-device operation without manual data management, and no core op changes. Negative: per-op
device detection overhead, cross-device transfer latency, dual-buffer memory, and both native libraries on
the classpath.

**Implementation state:** Proposed; the source does not record which components are built.
**Open work:** Expose native P2P transfers (`DataTransferManager`) to Java via JNI; a unified CPU/CUDA helper
registry per op; direct GPU-to-GPU transfer; predictive prefetch.
**Rejected alternatives:** one merged library for both backends (symbol conflicts); modifying core
executioners (a wrapper was chosen); explicit-only transfer.
