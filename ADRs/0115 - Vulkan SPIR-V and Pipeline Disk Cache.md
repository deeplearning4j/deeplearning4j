# ADR 0115 - Vulkan SPIR-V and Pipeline Disk Cache

## Status

Implemented (July 15, 2026) — Tiers 0/1/2 and configuration are present.
"Implemented" here describes the cache source and its focused tests; it does not
claim that every Vulkan kernel, driver, or platform matrix has passed. A skipped
DSP-replay cache case is not validation evidence. Hardware claims require a
retained, non-skipped Vulkan dispatch/replay run on that hardware.

Proposed by: Adam Gibson (July 15, 2026)

Discussed with: Development Team

## Context

The Vulkan backend (ADR-0110/0111/0112) is 100% runtime-JIT. Every unique
(opName, MLIR module text) pair triggers, per process:

1. MLIR parse of the textual module
2. A 4-stage pass pipeline (`createVulkanOpLoweringPass` → GPU outlining +
   SPIR-V entry-point ABI + `createConvertGPUToSPIRVPass` →
   `createSPIRVLowerABIAttributesPass`/`createSPIRVUpdateVCEPass` →
   canonicalize/CSE) in `VulkanPipelineCache::mlirToSpirv()`
   (`libnd4j/include/graph/vulkan/VulkanPipelineCache.cpp:348-538`)
3. `mlir::spirv::serialize()` to SPIR-V words
4. `vkCreateShaderModule` + `vkCreateComputePipelines` — the driver's own
   SPIR-V→ISA backend compile

No `.spv` files are precompiled at build time; nothing is persisted. The only
cache is the in-memory `std::map` in `VulkanPipelineCache` keyed by
`opName + "|push=" + pushConstantBytes + "|" + mlirModuleStr`
(`VulkanPipelineCache.cpp:191-196`, lookup in `getOrCompile()` at `:238-281`).
Two disconnected instances exist per device — one device-lifetime
(`VulkanDeviceContext::shaderPipelineCache_`, `VulkanDeviceContext.cpp:586`)
and one per replay handle (`VulkanReplayHandle.h:288`) — so identical kernels
can be lowered twice in one process and always re-lowered on every process
start.

A driver-level `VkPipelineCache` object is already created per device
(`VulkanDeviceContext.cpp:576-581`) but is dead weight:
`vkCreateComputePipelines` passes `VK_NULL_HANDLE` instead of it
(`VulkanPipelineCache.cpp:655`), it is never seeded via `pInitialData`, never
read back via `vkGetPipelineCacheData`, and
`VkPhysicalDeviceProperties::pipelineCacheUUID` is never queried anywhere in
libnd4j.

This cold-start cost lands exactly where the backend is aimed: Android.
Adreno/Mali driver shader compilation is notoriously slow, and mobile
processes are cold-started (and killed) far more often than desktop JVMs.

The repository already has two proven disk-cache patterns to mirror:

- **Triton kernel disk cache** (`TritonGraphBackend_cache.cpp`, ADR 0071):
  FNV-1a-64 key over an ABI literal + `buildInfo()` (BuildStamp → automatic
  invalidation on rebuild) + compile parameters + full TTIR text + target
  arch; `ttir_<16hex>.ptx` + `.meta` sidecar; atomic `tmp.<pid>.<tid>` +
  rename writes; read-only override directory for pre-seeded deployment; LRU
  module eviction with reload-from-disk; batch preload.
- **DSP plan disk cache** (`DspPlanDiskCache.java`, ADR 0093): backend-neutral
  `DSP1` v5 plan bytes, model identity index, `dspVersion` +
  `nativeBuildFingerprint` validation.

**Tier 0 comes for free.** The serialized DSP plan bytes contain no backend,
device, or execution-mode fields (`DynamicShapePlan.serialize()`;
`graphExecutionMode` is applied at `compileNativePlan()` time and never
persisted), so `DspPlanDiskCache` already serves the Vulkan backend unchanged.
The `nativeBuildFingerprint` check keys entries to `libnd4jvulkan.so`'s
`buildInfo()` automatically — Vulkan-JVM plans get their own entries and
correct invalidation with zero code change.

What Vulkan is missing is the *kernel-artifact* layers: the equivalent of the
Triton PTX disk cache (skip the MLIR pipeline) plus the Vulkan-native driver
blob (skip the driver's SPIR-V→ISA compile).

### 2026-10-30 trace: Tier 0's mode-independence proven, not broken; the real
### defect was GEM_TRITON admission on Vulkan, not the disk-cache key

`StageScheduleGridStrideParityTest`'s Triton case, run with
`-Dbackend.artifactId=nd4j-vulkan`, failed `frozenExecCount() > 0` ("no
post-freeze execution") even though output values matched the native
reference exactly. The initial hypothesis was a Tier-0 model-identity key
collision: a plan compiled under one `GraphExecutionMode` being returned as a
disk-cache hit for a different mode. That hypothesis is **false**, and the
paragraph above already proves it: `DynamicShapePlanCompiler.compile()`
(`nd4j-api`) has zero `GraphExecutionMode` references, so
`DynamicShapePlan.serialize()`'s bytes — and therefore
`DspPlanDiskCache.computeModelIdentityHash()`, which hashes exactly those
compiled slots — are mode-independent by construction. Mode-dependent
behavior starts strictly downstream of Tier 0, in the native plan cache
(`NativePlanCache::Key::graphExecutionMode`,
`libnd4j/include/graph/NativePlanCache.h:73`) and in per-segment backend
*admission*, which is keyed on `graphExecutionMode_` but never touches
`DspPlanDiskCache` or its index files. A commit that threaded `effectiveMode`
into `computeModelIdentityHash()`/`tryLoadByModelIdentity()` was reverted in
full (`DspPlanDiskCache.java`, `DynamicShapePlanExecutor.java`'s two call
sites, and the test that asserted the mode-keying) once this was confirmed —
Tier 0 needed no change.

The real defect: `NativeDynamicShapePlan::placeSegmentBackend()`
(`libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp`) treats
`GEM_TRITON` as a `requiresCompilation` mode serviced *only* by the generic
`GraphBackend` catalog (Triton/NVRTC/PTX/OneDNN/... candidates resolved via
`getGraphBackendCandidates()`). On Vulkan, every catalog slot for that mode
is a deliberate `nullptr` —
`libnd4j/include/execution/vulkan/VulkanDspDispatch.cpp:423,425,434`
(`dspGetNvrtcBackend`/`dspGetPtxBackend`/`dspGetTritonBackend`), commented
"TritonGraphBackend is CUDA-specific. Vulkan replay owns its compiler cache
through the Vulkan recorder/catalog boundary." Yet
`isTritonAvailable()` (`libnd4j/include/legacy/vulkan/NativeOps_dsp_runtime.cpp:314-329`)
reports Triton as available on Vulkan whenever the MLIR/SPIR-V-compiled
Vulkan runtime is up — i.e. the *same* recorder `platformResolveBackend()`
already selects as `SelectedBackend::VULKAN_REPLAY` for `GEM_VULKAN`/`GEM_AUTO`.
With no admission route from `GEM_TRITON` to that recorder, every segment
was placed at `SelectedBackend::GRAPH_BACKEND` with zero resolvable
candidates (`placeSegmentBackend`'s `!graphBackendAdmitted &&
modeContract.requiresCompilation` branch, by design: "dispatch reaches the
graph lane and reports the missing required lowering instead of silently
selecting SBS"). That placement alone would normally fail loud at seal time
(`compileAndSealSegments`'s `unresolvedSegments > 0` → `REQUIRE_TRUE(false, ...)`),
except that the very same function has an earlier escape hatch: when no
catalog candidate admits a `requiresCompilation` range and the mode
`usesGraphCapture` (true for `GEM_TRITON`), it silently relabels the segment
`SelectedBackend::DEVICE_REPLAY` instead of failing —
"a range rejected by every compiler is not a lowering failure: it is a
DEVICE_REPLAY range," true on CUDA (a real `cudaGraph` capture backend) but
**never implemented on Vulkan at all**: Vulkan's own `platformResolveBackend()`
never produces `DEVICE_REPLAY`, and nothing in
`graph/vulkan/NativeDynamicShapePlan.cpp` ever builds a `DEVICE_REPLAY` replay
handle. The segment never sets `seg.resolvedGraphBackend` and never gets a
`DEVICE_REPLAY` artifact built on Vulkan either — it reaches `SHAPES_FROZEN`
with no artifact and no error, so it never emits a JIT event and never counts
a post-freeze execution, while the plan still reports correct values and
`isShapesFrozenOrReplaying()` true. That combination — correct values, no
JIT, frozen-or-replaying true, `frozenExecCount() == 0` — is exactly what the
failing assertion captured: **two** silent fallbacks stacked (admission
mislabeling the segment `GRAPH_BACKEND` with no candidate, then the seal-time
escape hatch mislabeling it `DEVICE_REPLAY` with no Vulkan implementation),
neither of which is a cache-key problem. This was unconditional on
disk-cache state: it reproduces on a plan's very first compile, with or
without a prior Tier-0 entry, so the "second run reuses a cached plan"
framing of the original failure report was a correct observation about *when*
it was noticed, not about *why* it happened.

**Fix** (native-only, no `DspPlanDiskCache`/Tier-0 change), two parts:

1. A new per-platform hook,
   `NativeDynamicShapePlan::platformCompilerReplayBackend(GraphExecutionMode)`,
   declared in `NativeDynamicShapePlan.h` next to `platformResolveBackend()`.
   `placeSegmentBackend()` calls it instead of hardcoding
   `SelectedBackend::GRAPH_BACKEND` in the no-candidates-but-requires-compilation
   branch. CUDA (`NativeDynamicShapePlan_cuda.cu`) and CPU
   (`NativeDynamicShapePlan_cuda_stubs.cpp`) both register real catalog
   candidates for `GEM_TRITON` (CUDA's `TritonGraphBackend`, CPU's
   `TritonCpuGraphBackend` via `DspDeviceDispatch.h`'s host-only branch), so
   their overrides return `GRAPH_BACKEND` unchanged — identical behavior to
   before. Vulkan's override maps `GEM_TRITON` to
   `SelectedBackend::VULKAN_REPLAY`, the same recorder `isTritonAvailable()`
   already promises services the request.
2. `compileAndSealSegments`'s seal-time escape hatch (`libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp`,
   the `admitted.empty() && modeContract.usesGraphCapture` branch) no longer
   hardcodes `SelectedBackend::DEVICE_REPLAY`. It asks
   `platformResolvePortableReplayBackend()` — the same existing per-platform
   query `GEM_PORTABLE_REPLAY` already uses — which guarantees a backend the
   active platform actually implements (CUDA: `DEVICE_REPLAY` when native
   graph capture is available, else `EMULATED_REPLAY`; CPU: `EMULATED_REPLAY`;
   Vulkan: `VULKAN_REPLAY`): every value it can return is already dispatched
   somewhere else in the codebase for a real mode, never a label with nothing
   behind it. If a platform ever overrides this to return `GRAPH_BACKEND`
   (none does today), the seal now fails closed with `REQUIRE_TRUE` instead
   of admitting a segment whose artifact nothing would build.

With fix 1 in place, a Vulkan `GEM_TRITON` segment never reaches
`compileAndSealSegments`'s `GRAPH_BACKEND`-only loop at all (it is already
`VULKAN_REPLAY` by the time `placeSegmentBackend` returns), so fix 2 is
defense in depth for any other mode/platform combination that reaches that
escape hatch — a Triton request on Vulkan now either runs as Triton for real
(when the MLIR/SPIR-V runtime is up) or, if a future Vulkan build lacks that
runtime, `isTritonAvailable()` already gates the Java side
(`DynamicShapePlanExecutor.resolveEffectiveGraphExecutionMode`) before
`GEM_TRITON` ever reaches this native code at all — never a silent,
never-building admission.

## Decision

Introduce a three-tier disk cache for the Vulkan backend. Tier 0 is inherited;
Tier 1 mirrors `TritonGraphBackend_cache.cpp` for SPIR-V; Tier 2 persists the
driver's `VkPipelineCache` blob, which has no CUDA analogue and uses the
mechanism the Vulkan spec provides for exactly this purpose.

### Tier 0 — DSP plan bytes (inherited, no code change)

`DspPlanDiskCache` is used as-is. Required action: a smoke assertion in the
Vulkan test tier that a second plan compile under the Vulkan backend reports a
disk hit (guards against a future backend-specific field silently entering
`serialize()` without a `DSP_VERSION` bump).

### Tier 1 — SPIR-V module disk cache (`VulkanSpirvDiskCache`, C++)

New native component modeled line-for-line on the Triton cache. It sits inside
`VulkanPipelineCache::getOrCompile()` between the in-memory miss and
`mlirToSpirv()`. Because it is a process-wide singleton (like the Triton
cache statics), it also unifies the two in-memory `VulkanPipelineCache`
instances: the replay-handle instance and the device-context instance share
disk entries even though their in-memory maps stay separate.

#### Cache key

FNV-1a 64-bit (`graph/DspHashUtils.h` primitives, same as Triton), mixed in
this order:

1. ABI literal (`"vulkan-spirv-disk-cache-v11"` as of 2026-11-17; bump to
   invalidate incompatible entries). v11 makes the device float-controls masks
   (`denormPreserveMask`, `signedZeroInfNanPreserveMask`) part of the artifact
   identity: `mlirToSpirvFromCaps` reads both, selecting the subnormal
   legalization passes and the declared `DenormPreserve` /
   `SignedZeroInfNanPreserve` execution modes, so v10 keys let two devices that
   differed only in float controls share an entry (INC-35b88cdc0bb9). v10 was
   the subnormal arithmetic pass of the ADR-0177 amendment (2026-11-16). v5 accompanies logical i1 zero-extension:
   true comparison results must store/cast as numeric 1, not signed -1. The
   input MLIR is unchanged, so v4 shaders cannot be reused with this lowering.
   v6 marks the merge of two lines that had each published a v4 for
   different lowerings (wide logical/strided indices on one, IEEE quotients
   and 64-bit integer reductions on the other). The merged lowering matches
   neither line's v4 or v5 output, so both are rejected. v7 replaces the
   interim v6 merge build's scatter shaders: the scatter family and
   `get_rows_bp` lower through GENERAL_STAGES with the ADR 0128 AccT fold,
   and the gather family is grid-stride and zero-fills out-of-range rows. v8
   rejects entries written by interim v7 builds before further lowering
   changes that keep the input MLIR and alter the SPIR-V:
   random-distribution kernels carry `NoContraction` on every float operation;
   float `mergemax` keeps the first of equal signed zeros through a bit-exact
   select; intermediate rounding to 16-bit float storage uses integer
   round-to-nearest-even, because drivers elide an f32→f16→f32 conversion
   pair; scatter quotients are correctly rounded; scatter updates of
   another dtype are converted to the output's; and reduce3 reads Y at its
   own TAD (`nd4j.reduce3_y_axes`, with broadcast and all-pairs ordinals)
   instead of at X's coordinates. v9 rejects v8 shaders that hold 64-bit
   integer divisions: every 64-bit divide and remainder now takes the 32-bit
   instruction whenever its operands fit (`VulkanWideIntegerDivisionPass`),
   because NVIDIA's driver (570.144) miscompiles chained 64-bit divisions whose
   results feed further 64-bit arithmetic -- the coordinate decode of every
   central address graph.
   Both key computation and metadata validation reject the old ABI without
   deleting entries or disabling either cache tier. The SDX compiler admits
   prebuilt Vulkan bundles only at this ABI
   (`SdxModelCompiler.VULKAN_SPIRV_CACHE_ABI`), and
   `SdxVulkanCacheAbiContractTest` keeps the two literals equal.
2. *(Superseded.)* The key once mixed in the `buildInfo()` build stamp, so every
   rebuild invalidated by cache miss. The key is now a deployment-artifact
   identity and excludes the per-build stamp (a CI-produced cache must stay
   usable from an Android build). Consequence: the key does not cover the
   MLIR-to-SPIR-V lowering, so any change to `VulkanOpLowerings` or the pass
   pipeline that can alter the SPIR-V of an unchanged MLIR module must bump the
   ABI literal.
   Separately, every `.meta` records `loweringAbi`
   (`LIBND4J_VULKAN_LOWERING_ABI`), a content hash generated at build time by
   `cmake/GenerateLoweringAbi.cmake` for the "vulkan" row of
   `cmake/LoweringAbiConsumers.cmake` (originally `GenerateVulkanLoweringAbi.cmake`,
   folded into the shared engine 2026-11-22). Every load requires it to equal the
   runtime's value. It hashes the Vulkan lowering sources listed in
   `cmake/VulkanLoweringSources.cmake`, including the whole `include/graph/kernelspec/` directory.
   Lowerings derive their kernels from the shared KernelSpec rows and contracts
   (ADR-0141), so a change to any of those sources is a miss without a literal
   bump.
3. Device-caps tuple that alters codegen: `apiVersion`, `fp16`, `storage16`,
   `fp64`, `int64`, `int8`, `int16` (mixed when set), `flavor` (mixed when not
   SHADER) and both float-controls masks (always, v11) — the fields
   `VulkanPipelineCache` captures at construction and builds its `capsKey` from
   (`VulkanPipelineCache.cpp`, the constructor and the `capsKey` in
   `getOrCompile`); they select the SPIR-V target environment, capability list,
   subnormal legalization and float-controls execution modes, so they are the
   Vulkan analogue of Triton's `targetArch`. Compatible-target matching for
   bundles (`loadCompatibleFromDirectory`) relaxes only the API band and the
   capability bits. Every other field, the float-controls masks and `flavor`
   included, is carried from the runtime caps and must match EXACTLY. An
   artifact lowered for a flushing target computes a weaker contract on a
   preserving device, and one lowered for a preserving target relies on
   hardware the runtime may lack. Consequence: an SDX bundle serves only
   devices with its target's float-controls masks, so a producer emits one
   artifact per float-controls profile it targets (INC-35b88cdc0bb9; the dropped
   `flavor` was INC-19b20cf1e8d7).
4. `pushConstantBytes` (currently always 0; part of pipeline-layout identity)
5. The full MLIR module text (analogue of the TTIR text — shapes, dtypes, and
   op arguments are baked into it; no specialization constants exist)

Excluded, with the same rationale as Triton (`TritonGraphBackend_cache.cpp:122-129`):
`startSlot`, `endSlot`, segment shape keys, and `deviceId`. Device *identity*
is deliberately not in the Tier-1 key: SPIR-V is portable across devices that
share the caps tuple. Driver-specific state lives in Tier 2.

Key formatted as 16 lowercase hex digits.

#### On-disk layout

| File | Contents |
|------|----------|
| `spv_<16hex>.spv` | Raw SPIR-V words exactly as produced by `mlir::spirv::serialize()` |
| `spv_<16hex>.meta` | `key=value` text sidecar (below) |

`.meta` fields: `cacheAbi`, `nativeBuildInfoHash` (informational, as in
Triton), `opName`, `entryPoint` (currently always `main`),
`pushConstantBytes`, `apiVersion`, `capsFp16/capsStorage16/capsFp64/capsInt64/capsInt8`,
`descriptorBindings` (semicolon-separated entries in argument order,
serializing exactly the fields of `SpirvModule::descriptorBindings` that
`createComputePipeline()` consumes), `spirvBytes`, `createdAt`.

`descriptorBindings` is load-bearing: on a disk hit `mlirToSpirv()` is
skipped, and that is where bindings are extracted today
(`VulkanPipelineCache.cpp:490-511`). Reflecting them back out of the `.spv`
was rejected — it duplicates a parser for data we had at write time. If the
`SpirvModule` binding struct ever changes shape, bump the ABI literal.
Implementation audit item: if any dispatch parameter is currently derived
inside `mlirToSpirv()` rather than computed by `VulkanSegmentRecorder` at
record time, it must be added to the sidecar too.

#### Directory resolution (mirrors `configuredOrDefaultTritonDir()`)

| Directory | Purpose | Default |
|-----------|---------|---------|
| Cache | Read/write | `~/.kompile/cache/vulkan/spirv_cache/` |
| Override | Read-only pre-seed, checked first, never written | `~/.kompile/cache/vulkan/spirv_override/` |

Both directories resolve through the four-level chain defined in
**Configuration** below (property/`Environment` setter → environment variable
→ `$HOME` default → relative fallback) — the same contract as
`DspPlanDiskCache.getCacheDir()` and `configuredOrDefaultTritonDir()`. On
Android there is no usable `$HOME`; applications point both directories at
app storage (e.g. `Context.getCacheDir()`) via the system properties or the
`Environment` setters before first graph execution.
The override directory is the APK pre-seed path: ship `.spv`+`.meta` pairs as
assets, unpack once, point the override property at them. Pre-seeded artifacts
are per caps-profile by construction (the caps tuple is in the key), so an APK
ships one set per supported profile (e.g. fp16-on and fp16-off).

#### Read path

In `getOrCompile()` after in-memory miss, before `mlirToSpirv()`:
override dir → cache dir. Validation: files open and non-empty; first word of
`.spv` equals the SPIR-V magic `0x07230203`; `.meta` `cacheAbi` matches;
`entryPoint` and `descriptorBindings` present. Any failure → treat as miss,
fall through to JIT, overwrite. On hit: reconstruct `SpirvModule` from blob +
sidecar and proceed directly to `createComputePipeline()`.

#### Write path

After `vkCreateComputePipelines` succeeds (end-to-end validated artifact —
we never persist SPIR-V no driver has accepted; tradeoff: a device that fails
pipeline creation caches nothing, which is the safe direction). Atomic write
per the Triton sequence: write `<file>.tmp.<pid>.<tid-hash>`, `std::rename`;
`.spv` first, `.meta` only if the `.spv` rename succeeded. Concurrent writers
produce identical bytes (deterministic serialization), so last-writer-wins is
idempotent. IO failure → warn and continue; the cache is a pure optimization.

An `alwaysCompile` knob bypasses reads and skips writes (Triton
`ND4J_TRITON_ALWAYS_COMPILE` semantics).

### Tier 2 — `VkPipelineCache` driver-blob persistence

Tier 1 removes the MLIR pipeline; the driver's SPIR-V→ISA compile — dominant
on mobile — is only removable through the driver's own cache.

1. **Wire the existing handle.** Pass `VulkanDeviceContext::pipelineCache()`
   as the second argument of `vkCreateComputePipelines`
   (`VulkanPipelineCache.cpp:655`, currently `VK_NULL_HANDLE`). Plumb the
   handle into both `VulkanPipelineCache` owners; a default-flags
   `VkPipelineCache` is internally synchronized, so sharing one handle across
   the device-context and replay-handle instances is legal without extra
   locking.
2. **Device identity.** Query `VkPhysicalDeviceProperties` (vendorID,
   deviceID, driverVersion, 16-byte `pipelineCacheUUID`) directly where the
   blob path is computed and validated (`VulkanDeviceContext.cpp` helpers) —
   the context already holds `physicalDevice_`, so widening
   `VulkanDeviceInfo` is unnecessary.
3. **Blob file.** One blob per physical device:
   `vkpc_<16hex>.bin` under `~/.kompile/cache/vulkan/pipeline_cache/` (the
   directory is configurable through the same four-level chain as the Tier-1
   directories — see Configuration), where
   `<16hex>` = FNV-1a over ABI literal `"vulkan-driver-pipeline-cache-v1"` +
   `vendorID` + `deviceID` + `driverVersion` + `pipelineCacheUUID`. Driver
   updates change the filename; old blobs orphan, matching Triton/DSP
   behavior. The blob is never shared across devices — the lesson from
   `JitSegmentCacheKey` initially lacking `deviceId` (cross-device CUmodule
   reuse → CUDA error 700) is enforced here by construction.
4. **Load.** In `VulkanDeviceContext::initialize()`
   (`VulkanDeviceContext.cpp:576`): read the blob, validate the spec-defined
   32-byte `VK_PIPELINE_CACHE_HEADER_VERSION_ONE` header (length ≥ 32, header
   version, `vendorID`/`deviceID` match, UUID `memcmp`) before setting
   `pInitialData`. On mismatch or `vkCreatePipelineCache` failure with data,
   retry once with an empty create info. (The spec obliges drivers to
   tolerate invalid data; Android driver quality makes pre-validation plus
   retry mandatory anyway.)
5. **Save.** `vkGetPipelineCacheData` → atomic tmp+rename write at two
   points: (a) `VulkanDeviceContext::destroy()` before
   `vkDestroyPipelineCache` (`VulkanDeviceContext.cpp:661-663`); (b) a
   kill-safety flush after `VulkanReplayHandle` capture finalization — mobile
   processes rarely exit cleanly, and end-of-capture is exactly when new
   pipelines were just created. Skip the flush when the data size is
   unchanged since the last write.
6. **Growth control.** `VkPipelineCache` has no eviction API. If the blob
   exceeds a budget (default 64 MB, configurable), skip `pInitialData` on the
   next start and let the cache regenerate — stale-entry GC by regeneration.

   *Addendum (2026-11-15): generations.* The budget is enforced at save
   time, and a blob is only written at or under the budget. So the
   load-time "over budget, regenerate" branch alone can never fire. The
   first implementation refused an over-budget save and kept the old blob.
   That froze the disk cache once it neared the budget, and every later
   pipeline recompiled from SPIR-V on every run (observed in the vkgb6 Vulkan batch:
   a 67,106,807-byte blob loaded, and every later save was refused at about
   69 MB).
   Regeneration is therefore by generation:
   - An over-budget save *retires* the context's generation. Its in-memory
     cache is a superset of the blob it was seeded from and cannot be
     trimmed, so it is never written again from that context.
   - The context removes the disk blob only when the file's size still
     equals what that context loaded or last wrote. Another process's newer
     generation survives.
   - The next process starts empty and persists its own working set.
   - A working set that alone exceeds the budget is a real budget limit,
     reported through `DSP_DIAG(BACKEND)`. The fix for that is raising the
     budget. A retained stale blob is not.
   - The cross-JVM test phases are `overbudget` and `newgen` in
     `VulkanDiskCacheTest#testDiskCachePhase`.

   *Superseded 2026-11-22* by the per-entry amendment below: steps 1, 3-6
   and the generations addendum describe the retired monolithic blob.

### Tier 2 amendment (2026-11-22): per-entry pipeline binaries, report and purge

**Why.** One cold polygamma FLOAT sweep spent about 4200 s in the NVIDIA
driver's SPIR-V→ISA compile. The warm rerun took 18.7 s, but only because the
driver's private shader cache (`~/.cache/nvidia/GLCache`) happened to be
warm. Nothing of ours persisted that work. The monolithic blob could not do it
either. It was written only at context destroy or after a replay capture, and
it was capped at 64 MB with delete-everything retirement. A working set of a
few hundred kernels outgrew it, so every generation was retired and the next
process compiled from scratch. Production cannot depend on a driver-private
cache or on a budget that discards the working set.

**Decision.**
1. **One binary per pipeline.** `VulkanPipelineCache::createComputePipeline`
   is the single `vkCreateComputePipelines` site. It creates each pipeline
   through its own `VkPipelineCache`, seeded from
   `<pipelineCacheDir>/<artifactKey>.<deviceTag>.vkpc`.
   - `artifactKey` is the Tier-1 key.
   - `deviceTag` is FNV-1a over `"vulkan-driver-pipeline-binary-v1"`,
     vendorID, deviceID, driverVersion and pipelineCacheUUID
     (`VulkanPipelineCache::deviceTagOf`).
   - The file is either `"SDVKPC01"` (raw: uint64 pipeline-input hash, uint32 op-name
     length, the op name, uint64 driver-data length, then the driver data) or
     `"SDVKPC02"` (shared-base delta for large driver blobs such as NVIDIA's
     ~1.91 MiB `_NVDICT_` embedded in every `VkPipelineCache`: same header
     through full driver-data length, followed by uint64 base-slice FNV-1a64
     hash, uint64 base offset, uint64 base length, uint64 prefix bytes (>= 32,
     starting with `VK_PIPELINE_CACHE_HEADER_VERSION_ONE`), uint64 suffix bytes,
     prefix, and suffix, referencing one shared `<pipelineCacheDir>/base.<deviceTag>.vkpcbase`
     per physical device). If the shared base is missing or its slice digest
     mismatches, the entry misses and recompiles cleanly.
   - The pipeline-input hash covers the SPIR-V words, the device bindings and
     the push-constant size.
   - A binary is never handed to the driver when its input hash differs, or
     when its driver header (VK_PIPELINE_CACHE_HEADER_VERSION_ONE, vendor,
     device, UUID) does not match the device.
2. **Write on compile.** After creation, the entry cache's data size is
   compared with the seeded size. A different size means the driver compiled,
   and the binary is written atomically right away. A warm process therefore
   writes nothing, and a killed process (mobile) has already persisted every
   pipeline it compiled. The replay-capture flush and the destroy-time save
   are gone.
3. **No budget.** The monolithic blob, its 64 MB budget, generation
   retirement and `vulkanPipelineCacheMaxBytes` (property, env var,
   `VulkanConfig` field, `Environment` accessors) are removed. The
   device-lifetime `VkPipelineCache` remains in memory only. It serves
   creation when binaries are off (`vulkanPipelineCacheEnabled=false` or
   `alwaysCompile`).
4. **Growth is managed by report and purge, not by a cap.**
   `graph/DiskCacheInventory.{h,cpp}` (every native artifact) and
   `org.nd4j.linalg.factory.DiskCaches` (Java) report and purge every
   persistent cache. The tiers are:
   - `dsp_plan`
   - `vulkan_spirv`
   - `vulkan_pipeline_binary`
   - `vulkan_failed_modules`
   - `triton_kernel`
   - `triton_diagnostics`
   - `dsp_replay`

   For each tier the report gives its directories, entries, bytes, stale
   bytes by reason, and the largest ops. A `DSP_DIAG(BACKEND)` line per tier
   is also emitted. Purge takes a tier (or `all`) and a scope: `all`, `stale`,
   or `op` (one op's entries). Only files a tier writes are removed. Unknown
   files and override directories are never touched. Temp files younger than
   an hour are treated as live writers.
5. **Stale** means this runtime can never serve the entry:
   - **Tier 1:** another `cacheAbi` or `loweringAbi`. A native rebuild alone
     never makes an entry stale (amended 2026-11-22): the key hashes the
     pre-lowering module text, and `loweringAbi` is the content hash of every
     input that maps that text to SPIR-V (the closure-checked lowering sources,
     the LLVM/MLIR pin and patches, the lowering configuration). The writable
     cache used to also require the exact `LIBND4J_BUILD_STAMP`, which orphaned
     the whole cache on every rebuild, including rebuilds that touched no
     lowering input; that gate is removed and `nativeBuildInfoHash` is
     provenance only, as the field list above always said.
   - **Tier 2:** a device tag no present device has, a stale paired Tier-1
     entry, a malformed file, or the retired `vkpc_*.bin` blob.
   - **Triton:** another `cacheAbi` or `loweringAbi` (`lowering-abi`), or an
     entry in a directory the runtime no longer reads (`inactive-dir`). The
     build stamp was the Triton key's guard against a toolchain change until
     the Triton lowering ABI replaced it (see "Shared lowering-ABI engine"
     below); `nativeBuildInfoHash` is provenance only. Only a runtime built with
     Triton judges `lowering-abi`: every other runtime still reports the tier's
     files but never calls an entry stale for its lowering, so its stale purge
     cannot remove kernels another installed runtime serves. Since 2026-11-22 `TritonConfig` no longer
     defaults the cache and dump dirs to the bare `~/.kompile/cache/triton/`:
     kernels live in `triton/triton_cache`, failure diagnostics in
     `triton/triton_dump`, and success-path dumps (TTGIR, TritonCPU stages,
     the first-kernels IR dump, the captured-graph DOT) are written only when
     a dump dir or the DOT flag is set. Entries left in the bare root are
     reported as `inactive-dir` or diagnostics and are purgeable.
   - **DSP plans:** another `dspVersion` or build fingerprint, or a model
     index with no live plan.
   - **All tiers:** leftover temp files.
   - **Diagnostic dumps** are always stale.

Measured on the development host before this amendment:
- `vulkan/spirv_cache`: 12 GB
- `triton`: 4.5 GB, almost entirely `ttir_*` entries of older builds and IR
  dumps. TritonConfig defaults both `cacheDir` and `dumpDir` to
  `~/.kompile/cache/triton/`.
- `dsp_plan_cache`: 540 MB
- `~/.ndarray/replay_cache`: 112 MB
- `vulkan/pipeline_cache`: 83 MB

### Shared lowering-ABI engine; the Triton kernel key is a portable content key (2026-11-22)

**Why.** The Triton kernel disk cache key mixed `buildInfo()`, the native build
stamp. Every rebuild, including one that touched no compiler input, therefore
moved every key and orphaned the whole cache: the next process recompiled
every kernel, and a kernel compiled on one machine could never be served on
another. The DSP plan cache and the Vulkan Tier-1 key are already keyed by
content (op, shapes, dtypes, the lowering's own content hash). Triton should be
too, and kernels must be shareable across PCs.

**Decision.**
1. **One table-driven engine.** The Vulkan-only scripts become one engine whose
   consumers are rows of `cmake/LoweringAbiConsumers.cmake`
   (`SD_LOWERING_ABI_CONSUMERS vulkan triton`). Each row states LABEL,
   DATA_FILE, FILE_STEM, MACRO, DIGEST_PREAMBLE, TOOLCHAIN_FILES and
   TOOLCHAIN_EXTRA. The engine is:
   - `cmake/LoweringAbiSourceSet.cmake`: `sd_lowering_abi_field`, set
     resolution, the type universe, and `sd_lowering_configure_consumer`, the
     one configure-time wiring of a row (closure check, lowering
     configuration, digest command, include dirs and dependencies).
   - `cmake/CheckLoweringAbiClosure.cmake` and `cmake/GenerateLoweringAbi.cmake`,
     both `-P` scripts taking `-DCONSUMER=<row>`.
   Data files use the neutral `SD_LOWERING_*` schema. The Vulkan row reproduces
   its previous ABI and toolchain string byte for byte.
2. **The Triton row.** `cmake/TritonLoweringSources.cmake` hashes the
   TTIR→binary path (`TritonTargetDispatch.cpp`/`.h`) and its closure-checked
   `#include` closure, the LLVM pins and the patch scripts
   (`patch_external_llvm_coexistence.cmake`, `patch_triton.cmake`,
   `patch_triton_cpu.cmake`). The emitters that build the TTIR are excluded on
   purpose: the key hashes the TTIR text itself, so an emitter change that
   alters the text gets a new key, and one that does not cannot change the
   binary. The lowering configuration records the Vulkan row's values plus:
   - `tritonCompiler` (the Triton source version, which embeds the triton-cpu
     commit) and `tritonConsumer`, published by `setup_triton` as the global
     property `SD_TRITON_TOOLCHAIN_IDENTITY`. It is set before the reuse branch,
     so a reused compiler install and a fresh build publish the same identity.
     It also carries `loweringLlvmPinVariable` (`SD_MANAGED_LLVM_COMMIT_CPU` for
     the triton-cpu compiler, `_GPU` otherwise), which the engine uses to name
     the right pin in the informational `_TOOLCHAIN` string; a config without
     the line (the Vulkan row) keeps the GPU pin.
   - `HAVE_TRITON_CPU`.
   - `cudaToolkit`, the build-time CUDA release whose libdevice Triton links
     into NVPTX kernels (`none` without CUDA).
   - `rocmComgr`, the build-time ROCm release whose `amd_comgr` links AMDGCN
     objects into HSACO on ZLUDA builds that compile that path (`none`
     otherwise). It is read from the SDK's `rocm-core/rocm_version.h`
     (`ZludaConfiguration.cmake` publishes it as `SD_TRITON_AMD_COMGR_ROCM_VERSION`);
     configure fails if the comgr path is compiled in but the release is unknown.
3. **Portable by construction.** Nothing runtime-resolved or machine-local
   enters the key: no libdevice path or file hash, no driver or device
   identity, no build stamp, no absolute path. The target architecture is
   already part of the kernel key. The Triton recipe revisions are left out:
   they track the patch scripts, which are hashed by content, and
   linkage-only changes (MinGW export flags) that cannot change an emitted
   kernel. Recording them would split Windows and Linux kernels for no codegen
   reason.
4. **Key and entries.** `computeDiskCacheHash` mixes
   `LIBND4J_TRITON_LOWERING_ABI` in place of `buildInfo()`. Each `.meta`
   records `loweringAbi=`, and `nativeBuildInfoHash` stays as provenance.
   `TRITON_DISK_CACHE_ABI` moves to `triton-disk-cache-v6`, so v5 entries are
   reported `cache-abi` stale. A compiler-pipeline change like the v3–v5 bumps
   in its history now moves the lowering ABI by itself.
5. **Wiring.** `configure_triton_lowering_abi` runs whenever `HAVE_TRITON` is
   on, outside the partial-linking branch, because the object library compiles
   the cache TU in both modes. The CPU Triton backend never reads or writes
   the kernel disk cache, so its own compile path is not a root.

**Verification.**
- The closure check reports "all covered" for both rows.
- `TritonDiskCacheTest` (CUDA, cross-JVM phases `cold` then `rebuild`): a
  fresh JVM whose entries all record a foreign `nativeBuildInfoHash` compiles
  nothing, loads every kernel from disk, and reproduces the cold output bit for
  bit. The report calls a planted entry of another lowering ABI
  `lowering-abi` stale, and no entry is judged by its native build.

### Configuration

Every directory and knob is configurable through the same surfaces as the DSP
plan disk cache and the Triton cache. The DSP contract
(`DspPlanDiskCache.getCacheDir()`, `DspPlanDiskCache.java:118-139`) is
property → env var → default; Triton's `configuredOrDefaultTritonDir()` adds
a `$HOME`-empty relative fallback. The Vulkan tiers use the union — every
directory resolves:

1. **Explicit configuration** — the native config value, settable two
   equivalent ways: the Java system property, or the `Environment` setter
   (`Nd4j.getEnvironment().setVulkanSpirvCacheDir(...)`). The setter is the
   first-class path on Android, where setting system properties before
   `Nd4j` init is awkward.
2. **Environment variable** — read natively at config-init time (the
   `TritonConfig`/`DspConfig::initFromEnvironment()` pattern), so caches work
   in pure-native/AOT contexts with no JVM.
3. **Default** — `~/.kompile/cache/vulkan/<leaf>`.
4. **Relative fallback** — `.kompile/cache/vulkan/<leaf>` when `$HOME` is
   empty (Triton behavior; load-bearing on Android).

Wiring follows the AGENTS.md configuration rule via the Triton chain, whose
Vulkan legs are already generated and working end-to-end (the existing
`tritonCacheDir()` round-trips through `VulkanEnvironment` today):

- Native fields + accessors on `Environment`/`VulkanConfig`
  (`libnd4j/include/system/`), mirroring `TritonConfig`; env vars read at
  init.
- A new `VulkanEnvironmentConfig` interface in
  `org.nd4j.linalg.factory.config` mirroring `TritonEnvironmentConfig.java`
  (default no-op getters/setters so non-Vulkan backends need no changes),
  surfaced on `Environment.java` the same way `tritonCacheDir()` is
  (`Environment.java:1072`).
- `VulkanEnvironment.java` overrides delegating to the generated `Nd4jVulkan`
  bindings — the exact pattern of its existing
  `tritonCacheDir()`/`setTritonCacheDir()` overrides
  (`VulkanEnvironment.java:805-806`). Regenerate the preset to expose the new
  native accessors; never edit generated files.
- Property constants in `ND4JSystemProperties.java` using the
  `nd4j.environment.*` convention for native-backed config (matching
  `ENV_TRITON_CACHE_DIR = "nd4j.environment.tritonCacheDir"`,
  `ND4JSystemProperties.java:1692`); env-var constants in
  `ND4JEnvironmentVars.java` (matching `ND4J_TRITON_CACHE_DIR`,
  `ND4JEnvironmentVars.java:302`). Constants always — never raw strings.
- `platform-tests/pom.xml` surefire `<environmentVariables>` entries for the
  env vars (Surefire forks a new JVM; `export` does not propagate).

| Java property (`ND4JSystemProperties`) | Env var (`ND4JEnvironmentVars`) | `Environment` accessor | Default | Purpose |
|----------------------------------------|--------------------------------|------------------------|---------|---------|
| `nd4j.environment.vulkanSpirvCacheEnabled` | `ND4J_VULKAN_SPIRV_CACHE_ENABLE` | `vulkanSpirvCacheEnabled()` | `true` | Tier 1 on/off |
| `nd4j.environment.vulkanSpirvCacheDir` | `ND4J_VULKAN_SPIRV_CACHE_DIR` | `vulkanSpirvCacheDir()` | `~/.kompile/cache/vulkan/spirv_cache/` | Tier 1 directory |
| `nd4j.environment.vulkanSpirvOverrideDir` | `ND4J_VULKAN_SPIRV_OVERRIDE_DIR` | `vulkanSpirvOverrideDir()` | `~/.kompile/cache/vulkan/spirv_override/` | Pre-seed directory |
| `nd4j.environment.vulkanAlwaysCompile` | `ND4J_VULKAN_ALWAYS_COMPILE` | `vulkanAlwaysCompile()` | `false` | Bypass Tier 1 read+write |
| `nd4j.environment.vulkanPipelineCacheEnabled` | `ND4J_VULKAN_PIPELINE_CACHE_ENABLE` | `vulkanPipelineCacheEnabled()` | `true` | Tier 2 per-entry binaries on/off |
| `nd4j.environment.vulkanPipelineCacheDir` | `ND4J_VULKAN_PIPELINE_CACHE_DIR` | `vulkanPipelineCacheDir()` | `~/.kompile/cache/vulkan/pipeline_cache/` | Tier 2 directory |
| `nd4j.environment.vulkanKernelDump` | `ND4J_VULKAN_KERNEL_DUMP` | `vulkanKernelDump()` | `false` | Dump MLIR/.spv artifacts (Triton `KERNEL_DUMP` parity) |

Each accessor has a matching setter (`setVulkanSpirvCacheDir(...)`, etc.).

### Diagnostics

DSP_DIAG `COMPILE`/`JIT` events for Tier-1 disk hit/miss/store and Tier-2
blob load/save (byte counts), extending the existing hit/miss logging in
`getOrCompile()`. Counters live on the native `VulkanConfig`
(`spirvDiskHits/Misses/Stores`, `pipelineBlobLoads/Saves`,
`clearCacheCounters()`) and are surfaced on the Java `Environment`
(`vulkanSpirvDiskHits()` etc.) — the TritonConfig
`moduleResidencyWarnFireCount` precedent: native `sd_printf` output cannot be
intercepted from Java, so tests observe cache behavior through counters.

### Invalidation

| Trigger | Tier 1 | Tier 2 |
|---------|--------|--------|
| Lowering/pass-pipeline semantics change | Bump Tier-1 ABI literal → miss, new compatible entries; ordinary rebuilds alone do not invalidate deployment artifacts | Unaffected (driver-keyed); superseded shader entries sit unused |
| GPU driver update | Unaffected (SPIR-V is driver-independent) | `driverVersion`/UUID → new device tag; old binaries reported stale (`foreign-device-or-driver`) and purgeable |
| Tier-1 ABI literal bump | New keys reject artifacts from older lowering semantics; old files remain unused | Unaffected (driver-keyed); new SPIR-V is compiled as needed |
| Corrupt/truncated file | Validation fail → recompile + overwrite | Header check fail → start with empty cache |
| Caps profile change (e.g. fp16 toggled) | Different key → separate entries | Same blob (driver keys internally) |
| Delete cache directory | Recreated on next write | Recreated on next save |

#### 2026-11-13 compute-type migration: no cache here hashes `ExprGraph` content

`ExprNode::computeBits` (a width) became `ExprNode::computeType` (a `DataType`,
`KernelExpr.h:632`) in the round-2 compute-type migration (ADR 0141). That field is node
content of the shared `ExprGraph`, so the question for this ADR is whether either tier's key
reads it. Neither does:

- **Tier 1** keys the ABI literal, the device-caps tuple (plus the SPIR-V flavor when it is not
  `SHADER`), `pushConstantBytes` and the *pre-lowering MLIR module text*
  (`VulkanSpirvDiskCache.cpp:157-196`, `computeKey` at `:318-325`). It takes a string, never an
  `ExprGraph`; `VulkanSpirvDiskCache.{h,cpp}` contain no `ExprGraph`/`ExprNode` reference. A
  `computeType` scope reaches the key only as whatever the lane emitted into that MLIR text.
- **What invalidates on a kernelspec change.** `loweringAbi` (`LIBND4J_VULKAN_LOWERING_ABI`,
  `VulkanSpirvDiskCache.cpp:30-32`, `:354`) is a SHA-256 over the lowering sources and every
  `include/graph/kernelspec/*.h` / `*.cpp` file (`cmake/VulkanLoweringSources.cmake`,
  `cmake/GenerateLoweringAbi.cmake`; at the time of this note the Vulkan-only
  `GenerateVulkanLoweringAbi.cmake`), and every load requires it to equal the
  runtime's. The migration edits `KernelExpr.h` and the lane sources, so existing entries miss by
  that hash with no ABI-literal bump; the literal stays at `v9`.
- **Tier 2** (`VkPipelineCache` driver blob) is keyed by the driver, not by any graph.
- **Tier 0** is ADR 0093's plan bytes (no `ExprGraph`; see its 2026-11-13 note).

The only `ExprGraph`-content key found (a search of `graph/kernelspec` for `graphKey` and of the
cache sources above for `ExprGraph`) is `RowDispatch`'s file-local `graphKey` (`kernelspec/impl/RowDispatch.cpp:137-158`), which hashes `computeType` per
node (`:143-144`); it keys vendor-call fingerprints and constraint attributes, not these caches.

### Phasing

- **Phase 1 — Tier 2 wiring.** Smallest diff (pass the handle, add identity
  fields, load/save the blob) and an immediate mobile win. All changes in
  `.cpp` files; no header cascade beyond `VulkanDeviceInfo`/plumbing.
- **Phase 2 — Tier 1.** New `VulkanSpirvDiskCache.{h,cpp}` (new header, low
  blast radius) + `getOrCompile()` integration + config + tests. The big
  cold-start win: warm start becomes file read + pipeline creation from a
  warm driver cache.
- **Phase 3 — Triton LRU/preload parity (deferred).** Pipeline residency
  budget with destroy-and-reload-from-Tier-1 eviction and a batch preload
  pass after capture, mirroring `TritonGraphBackend_lru.cpp`/`_preload.cpp`.
  Only if mobile memory data shows resident `VkPipeline` pressure; unlike
  512 MB CUmodules, pipeline host/driver memory is unlikely to dominate.

### Testing

All in `platform-tests/` (lavapipe-compatible; lavapipe implements pipeline
cache data, and Mesa's `pipelineCacheUUID` changes per Mesa build — which
exercises the invalidation contract rather than breaking it). Directories
pointed at temp paths via `-D` properties wired through the surefire
`<environmentVariables>` block — never `export`.

`VulkanDiskCacheTest` (as implemented):
1. `testConfigRoundTrip` — setters/getters round-trip Java `Environment` →
   generated bindings → native `VulkanConfig`.
2. `testDiskCachePhase` — cross-JVM phase harness (one phase per surefire
   fork, fixed dir wired through the pom env-var mapping, which it also
   validates): **cold** = misses then stores, valid `.spv`/`.meta` pairs;
   **warm** = fresh JVM Tier-1 disk hits with zero re-stores (key stability
   across processes) plus every pipeline created from its Tier-2 binary with
   zero binary writes (the driver compiled nothing); **corrupt** = flipped
   magic → miss → JIT fallback → entries re-stored and healed; **bypass** =
   `alwaysCompile` via the property→env-var chain → zero reads and writes;
   **binarymismatch** = altered pipeline-input hashes → no binary seeds a
   pipeline, and the binaries are rewritten with their true hash.
   `testReportAndPurgeVulkanTiers` covers the report and the stale/op/all
   purge scopes on temp dirs. `DiskCachesTest` covers the `dsp_plan` tier and
   the native tiers every backend reports.
   Runs on the eager kernel path, which is independent of the in-flight DSP
   input-staging frontier.
3. `testDspReplayPathPopulatesCache` — per-plan pipeline caches give true
   in-JVM fresh-instance disk hits through the VULKAN_REPLAY path;
   self-skips on the known in-flight staging error and arms automatically
   when that lands.

Still open (follow-ups): override-dir pre-seed test, tampered-UUID
empty-start test, and the Tier-0 `DspPlanDiskCache` smoke under the Vulkan
backend — all blocked on or naturally paired with the DSP replay path
becoming executable.

### Key identity of eager operands

The in-memory key and the Tier-1 key are the carrier text, and the carrier
encodes the whole slot descriptor, including every value a `SOURCE_CONSTANT`
eager operand was described with (`vulkanEncodeSlotDescriptor` →
`putOperand`). That is correct for an operand whose value parameterizes the
program (an axis, a fill value): a different value is a different program. It
is wrong for data. The reference lane's libm authority
(`ReferenceLibmAuthorityVulkan.cpp`) replays one transient elementwise row per
evaluated element through `VulkanEagerExecutor::executeResolvedRow`, which
bound every operand as `SOURCE_CONSTANT`. Each call's small input was
described into the key, so every call missed both tiers, lowered a new MLIR
module to byte-identical SPIR-V and wrote a new Tier-1 entry: about 30 entries
a second and over 100,000 an hour while the Vulkan KernelSpec gate's
reference-lane report ran. That report never finished. It had been attributed
to an MLIR canonicalizer hang; native samples of the stuck thread placed it in
`PassManager::run` under `VulkanPipelineCache::acquire`, and pairs of new
entries for the same row had equal SPIR-V words and different content digests.

`executeResolvedRow` now takes the caller's input source explicitly, under
`kernelspec::bindEagerWiring`'s contract: `SOURCE_PLACEHOLDER` for data, whose
values are never described, so the key is the row and its operand shapes;
`SOURCE_CONSTANT` for operands that parameterize the program. The libm
authority passes `SOURCE_PLACEHOLDER`; the primitive lane probe
(`KernelPrimitiveLaneProbe.cpp`), whose sample operands include axes and fill
values, passes `SOURCE_CONSTANT`. The descriptor-hash and legacy `execute`
entries keep `SOURCE_CONSTANT`, since an eager op's operands may parameterize
its program as a plan's constants do.

### OpenVINO compiled-model cache identity carries the compile configuration (2026-11-17)

The OpenVINO lane persists compiled islands through OpenVINO's own
`cache_dir` (`~/.nd4j/openvino_cache/<SD_OPENVINO_COMPILER_PATCH_ID>`), so the
same rule applies: a cached artifact is reused only under the exact
configuration it was built with.

The defect, read from OpenVINO 2026.0.0's source:

- `ModelCache::compute_hash` hashes the model and every op's rt_info
  (`compilation_context.cpp:87-98`), and a compile's options only after
  `create_compile_config` (`core_impl.cpp:1612-1645`) filters them to the
  plugin's caching properties. For the CPU plugin that is
  `{device::full_name}` alone (`intel_cpu/plugin.cpp:651-653`).
- Thread count, precision and scheduling hints therefore never reached the
  key, whether set on the core or passed per compile.
- An import keeps the writer's tokenization (`plugin.cpp:786-807`). So a blob
  written under one thread count or inference precision was imported, and
  re-generated, under another, and a pass/fail verdict could depend on which
  configuration wrote the blob first.
- The in-process shares had the same gap: the island topology key and the
  catalog probe's verdict memo (`probeCompileKeyOf`).

Decision:

- One source, `openVinoCompileConfig` / `openVinoCompileOptions`
  (`graph/cpu/OpenVinoGraphBackend.cpp`), feeds every compile's options, the
  core's initial properties and one fingerprint text
  (`OpenVinoGraphBackend::compileConfigFingerprint`).
- `compileIslandModel` stamps that fingerprint into the model's rt_info
  (`dl4j_ov_compile_config` on the first Result), where `compute_hash` reads
  it. No reader of the key exists in the plugin or the lane; it only separates
  cache entries.
- The island topology key and the probe verdict memo mix the same
  fingerprint, so key and compile agree by construction.
- The thread count is read at each compile, not once at the first OpenVINO
  initialization. A JVM that lowers `maxMasterThreads` compiles later islands
  under the new count, keyed accordingly.
- Folding the configuration into the `cache_dir` path was rejected: it
  multiplies namespaces without keying the in-process shares.
- Evidence lines: `OPENVINO_MODEL_CACHE … config=<fingerprint>` for islands,
  and one `OPENVINO_PROBE_CACHE <op> operands=… precision=… verdict=…
  source=memo|compile [loaded_from_cache=…] config=…` line per probe compile
  decision.
- Pinned by `OpenVinoCompileConfigCacheKeyTest` (nd4j-native).

Entries written before this change carry no stamp. They simply never match a
stamped key again: a one-time cold compile per model, not a stale hit. The
directory is not moved or cleared.

### OpenVINO compiled models are KernelArtifactStore artifacts (2026-11-24)

OpenVINO's private `cache_dir` is gone. A compiled island is an ADR-0191
kernel artifact like a Triton kernel or a Vulkan SPIR-V module, so it gets
the same machinery:

- the `cacheAbi` / `loweringAbi` gates and the `payloadFnv64` digest;
- fsync'd atomic writes and the per-tier size budget
  (`ND4J_KERNEL_ARTIFACT_CACHE_MAX_BYTES`);
- the disk-cache inventory and purge;
- the plan's artifact directories.

The old cache had none of these. It also ignored the request's
`deviceCompilationCacheDirectory`, kept nothing when `HOME` was unset, and
had no export or import, so a bundle could not ship OpenVINO blobs.

Decision (`OpenVinoGraphBackend::compileIslandModel`):

- **Tier.** `openvino_model` (`openVinoModelArtifactLayout`) stores
  `ovm_<sha256>.blob` (the `ov::CompiledModel::export_model` bytes) plus
  `.meta` in `<replay cache root>/openvino`.
- **Cache root.** The request's `deviceCompilationCacheDirectory`
  configures that root, as NNAPI's driver cache does. If another plan
  already sealed the root to a different directory, this plan's models are
  not persisted.
- **Key** (`modelArtifactKey`). The SHA-256 of:
  - the model's deterministic serialization
    (`forEachModelIdentityPart`: the IR with ops named by position, plus
    every op's deterministic rt_info, including the compile-config stamp
    above);
  - the compile-configuration fingerprint;
  - the device profile key;
  - the CPU's `ov::device::full_name`.

  The pre-compile model is the key, as TTIR text is Triton's. Emitter
  changes that alter the model therefore get new keys, and no lowering-ABI
  CMake row is needed.
- **Lowering ABI.** Only the compiler identity:
  `openvino=<build>;patch=<SD_OPENVINO_COMPILER_PATCH_ID>`. The probe
  verdict memo reads the same identity function, so the two cannot drift.
- **Lookup order.**
  1. The bundle (`runtimeArtifactDirectory`).
  2. The cache tier.
  3. `compile_model`, then store.
- **Failed imports.** A cached blob that `import_model` refuses is evicted
  and recompiled once. A bundle blob is never touched.
- **Offline export.** With an `artifactOutputDirectory`, the exact blob is
  exported on every path, including in-process topology shares and
  whole-segment hits. An export failure declines the island.
- **Bundle-only.** OpenVINO is a delegation lane, so bundle-only
  (`runtimeCompilationAllowed=false`) does not forbid its compile. A bundle
  miss compiles.
- **Retired directory.** `~/.nd4j/openvino_cache` is reported as the
  `openvino_retired_cache` tier, every file stale
  (`retired-openvino-cache-dir`), so `purge stale` reclaims it.
- **Evidence.** `OPENVINO_MODEL_CACHE … loaded_from_cache=<0|1>` keeps its
  format: `1` now means served by the store. A new line,
  `OPENVINO_MODEL_ARTIFACT source=compile|cache|bundle key=<sha256>`, names
  the source.
- **Tests.** `OpenVinoCompileConfigCacheKeyTest` T1 pins that the third
  compile imports from the tier with the first compile's key.

## Consequences

### Advantages

- Warm process start skips the entire MLIR parse/lower/serialize pipeline
  (Tier 1) and the driver's SPIR-V→ISA compile (Tier 2) — the two dominant
  cold-start costs, addressed independently and composably.
- Android APKs can ship pre-seeded SPIR-V via the override directory; first
  launch on a device still warms Tier 2 once and is fast thereafter.
- Reuses the proven Triton mechanics verbatim (keying, atomic writes,
  override, invalidation-by-build-stamp) and the Vulkan-spec-native blob
  mechanism — no novel cache machinery.
- Tier 0 already works; this ADR closes the gap without touching the DSP
  plan layer.

### Tradeoffs

- Orphan files accumulate on rebuilds/driver updates. There is no automatic
  GC; since 2026-11-22 they are reported as stale and removed with
  `DiskCaches.purge(..., "stale", ...)` (Tier-2 amendment).
- `descriptorBindings` metadata is duplicated into the sidecar; struct
  changes require ABI-literal discipline.
- Tier-2 binaries are opaque driver data, one file per pipeline; their
  growth is managed by report and purge, not by a budget.
- Writing Tier 1 only after full pipeline success means a driver that
  rejects a pipeline never populates the cache for that kernel (safe but
  conservative).

## Relationship to Other ADRs

- **ADR 0093** (DSP Plan Disk Persistence): Tier 0 inherited unchanged;
  directory/property naming and atomic-write conventions copied.
- **ADR 0071** (Triton Graph Backend): Tier 1 is the direct analogue of
  `TritonGraphBackend_cache.cpp`; Phase 3 mirrors `_lru`/`_preload`.
- **ADR-0110/0111/0112** (Vulkan Backend / Device Management / Java Layer):
  this ADR fills the "no disk persistence" gap those ADRs left out of scope;
  Tier 2 completes the per-device `VkPipelineCache` component ADR-0111
  declared but left disconnected.
- **ADR 0085** (MLIR JIT Compilation Backend): Tier 1 caches the output of
  the MLIR→SPIR-V leg only; NVRTC/PTX in-memory JIT caches remain
  process-local and out of scope.

## Key Files

| File | Role |
|------|------|
| `libnd4j/include/graph/vulkan/VulkanSpirvDiskCache.{h,cpp}` | **New** — Tier 1 (key, read/write, dirs, validation) |
| `libnd4j/include/graph/vulkan/VulkanPipelineCache.cpp:238` (`getOrCompile`) | Tier-1 read/write insertion point |
| `libnd4j/include/graph/vulkan/VulkanPipelineCache.cpp:655` | Pass device `VkPipelineCache` instead of `VK_NULL_HANDLE` |
| `libnd4j/include/graph/vulkan/VulkanDeviceContext.cpp:576-581` | Tier-2 blob load (`pInitialData`) |
| `libnd4j/include/graph/vulkan/VulkanDeviceContext.cpp:661-663` | Tier-2 blob save before destroy |
| `libnd4j/include/graph/vulkan/VulkanDeviceManager.cpp:333-337` | Store `deviceID`, `driverVersion`, `pipelineCacheUUID` |
| `libnd4j/include/graph/vulkan/VulkanReplayHandle.cpp` | Post-capture Tier-2 flush hook |
| `nd4j/.../common/config/ND4JSystemProperties.java` | 8 new `nd4j.environment.vulkan*` property constants |
| `nd4j/.../common/config/ND4JEnvironmentVars.java` | 8 new `ND4J_VULKAN_*` env-var constants |
| `nd4j/.../linalg/factory/config/VulkanEnvironmentConfig.java` | **New** — config interface, mirror of `TritonEnvironmentConfig.java` |
| `nd4j/.../linalg/factory/Environment.java` | Surface the Vulkan cache accessors/setters |
| `nd4j/.../linalg/vulkan/VulkanEnvironment.java` | Delegating overrides via generated `Nd4jVulkan` bindings (preset regen, never hand-edited) |
| `libnd4j/include/system/` (`Environment`/`VulkanConfig`) | Native config fields, env-var init, JNI-exposed accessors |
| `platform-tests/pom.xml` | Surefire environment-variable wiring |
| `platform-tests/.../VulkanDiskCacheTest.java` | **New** — test matrix above |
