# Vulkan backend developer reference: sPIR-V and pipeline disk caches and the lowering ABI hash

This file is detail for [ADR 0110](../../ADRs/0110%20-%20Vulkan%20backend.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0115 | Vulkan SPIR-V and Pipeline Disk Cache | Implemented (July 15, 2026) — Tiers 0/1/2 and configuration are present. |
| ADR-0192 | Vulkan lowering ABI hashes the emitter only | Accepted (2026-11-24). |

## Vulkan SPIR-V and Pipeline Disk Cache (ADR-0115)

**Former status:** Implemented (July 15, 2026): Tiers 0, 1 and 2 and the configuration are present. This means the
cache source and focused tests exist, not that every Vulkan kernel, driver or platform passed. A skipped DSP-replay
cache case is not validation evidence. Hardware claims need a retained, non-skipped Vulkan dispatch/replay run.

Vulkan kernels are compiled at runtime (JIT). Per process, each unique (opName, MLIR module text) pair runs an MLIR
parse, a four-stage pass pipeline in `VulkanPipelineCache::mlirToSpirv()`, SPIR-V serialization, and
`vkCreateComputePipelines`. The only cache is in-memory, and it is rebuilt on every start. The driver-level
`VkPipelineCache` is created but unused: `VK_NULL_HANDLE` is passed. The cold start costs most on Android. The
decision is a three-tier disk cache. Tier 0 is the DSP (DynamicShapePlan) plan cache. Tier 1 is a SPIR-V module cache
modeled on the Triton PTX cache (ADR 0071). Tier 2 persists the driver's pipeline cache blob.

### Tier 0: DSP plan bytes (inherited)

`DspPlanDiskCache` serves Vulkan unchanged, because plan bytes hold no backend, device or execution-mode field.
Required: a smoke assertion in the Vulkan test tier that a second plan compile reports a disk hit, guarding against a
backend field entering `serialize()` without a `DSP_VERSION` bump.

### Vulkan GEM_TRITON admission (ADR-0115, 2026-10-30 trace)

The `frozenExecCount() > 0` failure was not a cache-key defect. Tier 0 is mode-independent, so threading `effectiveMode`
into `computeModelIdentityHash()` was reverted and is rejected. The defect was two silent fallbacks:

- `placeSegmentBackend()` resolves `GEM_TRITON` only through the `GraphBackend` catalog. On Vulkan those slots are
  `nullptr`, yet `isTritonAvailable()` reports Triton as available. The segment lands at `GRAPH_BACKEND` with no candidate.
- The seal-time escape hatch in `compileAndSealSegments()` relabels it `DEVICE_REPLAY`, which Vulkan never implements.

Rules after the fix:

- New hook `NativeDynamicShapePlan::platformCompilerReplayBackend(GraphExecutionMode)`. Vulkan maps `GEM_TRITON` to
  `SelectedBackend::VULKAN_REPLAY`. CUDA and CPU return `GRAPH_BACKEND` unchanged.
- The seal-time hatch asks `platformResolvePortableReplayBackend()`. A platform returning `GRAPH_BACKEND` fails closed
  with `REQUIRE_TRUE`.

### Tier 1: SPIR-V module disk cache (`VulkanSpirvDiskCache`, C++)

Sits in `VulkanPipelineCache::getOrCompile()` between the in-memory miss and `mlirToSpirv()`. It is a process-wide
singleton, so both in-memory instances share entries.

#### Cache key (16 lowercase hex digits)

FNV-1a 64-bit over, in order:

1. ABI literal `vulkan-spirv-disk-cache-v11` (as of 2026-11-17). Bump it whenever a lowering change alters the SPIR-V of
   unchanged MLIR. v11 adds the float-controls masks; v9 rejects 64-bit divisions because NVIDIA driver 570.144
   miscompiles chained 64-bit divides. `SdxVulkanCacheAbiContractTest` keeps `SdxModelCompiler.VULKAN_SPIRV_CACHE_ABI`
   equal to this literal.
2. Superseded: the `buildInfo()` build stamp. Lowering changes are caught by the literal and `loweringAbi` instead.
3. Device-caps tuple: `apiVersion`, `fp16`, `storage16`, `fp64`, `int64`, `int8`, `int16`, `flavor`, and both
   float-controls masks. This is the analogue of Triton's `targetArch`.
4. `pushConstantBytes` (always 0 today).
5. The full pre-lowering MLIR module text.

Excluded: `startSlot`, `endSlot`, segment shape keys and `deviceId`. SPIR-V is portable across devices with equal caps.

#### Files and paths

- `spv_<16hex>.spv` holds the raw words. `spv_<16hex>.meta` holds `cacheAbi`, `loweringAbi`, `nativeBuildInfoHash`
  (provenance only), `entryPoint`, caps fields, `descriptorBindings`, and similar fields.
- `descriptorBindings` must be stored, because a hit skips `mlirToSpirv()`, where bindings are otherwise extracted.
  Reflecting them out of the `.spv` was rejected. Any dispatch parameter derived inside `mlirToSpirv()` must also go in the sidecar.
- Cache `~/.kompile/cache/vulkan/spirv_cache/` is read and written. Override `~/.kompile/cache/vulkan/spirv_override/`
  is read-only, checked first, and is the APK pre-seed.

#### Read and write

- Read: a miss unless the file is non-empty, the first word is `0x07230203`, `cacheAbi` and `loweringAbi` match, and the
  bindings are present. A miss means JIT, then overwrite.
- Write: only after `vkCreateComputePipelines` succeeds, so SPIR-V no driver accepted is never stored. Writes are atomic
  (`tmp.<pid>.<tid-hash>`, then `std::rename`; `.spv` before `.meta`). An IO failure warns and continues.
- `ND4J_VULKAN_ALWAYS_COMPILE` bypasses reads and writes.

### Tier 2: driver pipeline binaries (`VkPipelineCache`)

The 2026-11-22 amendment supersedes the monolithic `vkpc_<16hex>.bin` blob, its 64 MB budget and generation retirement.

- `VulkanPipelineCache::createComputePipeline` is the only `vkCreateComputePipelines` site. Each pipeline has its own
  `VkPipelineCache`, seeded from `<artifactKey>.<deviceTag>.vkpc`. `deviceTag` is FNV-1a over the vendor, device,
  driver version and `pipelineCacheUUID`.
- Formats `SDVKPC01` (raw) and `SDVKPC02` (delta against a shared per-device base). A binary is never given to the driver
  when its pipeline-input hash or driver header does not match.
- Write on compile, atomically, whenever the cache data size changes. A killed process keeps every pipeline it compiled.
- No budget. `vulkanPipelineCacheMaxBytes` is removed.
- Growth is managed by report and purge through `graph/DiskCacheInventory` and `DiskCaches`, across the tiers
  `dsp_plan`, `vulkan_spirv`, `vulkan_pipeline_binary`, `vulkan_failed_modules`, `triton_kernel`, `triton_diagnostics`
  and `dsp_replay`. Purge scope is `all`, `stale` or `op`.

Reason: one cold FLOAT sweep spent about 4200 s in the NVIDIA SPIR-V-to-ISA compile. A budgeted blob discarded the
working set on every generation.

### Shared lowering-ABI engine and portable Triton key (2026-11-22)

- The Triton key mixes `LIBND4J_TRITON_LOWERING_ABI` in place of `buildInfo()`, so kernels are shareable across machines.
  `TRITON_DISK_CACHE_ABI` is `triton-disk-cache-v6`.
- Rows of `cmake/LoweringAbiConsumers.cmake` drive one engine. Nothing machine-local (driver, device, build stamp, absolute
  path) enters a key.

Stale rules: Tier 1 is another `cacheAbi` or `loweringAbi`. A native rebuild alone never makes an entry stale. Tier 2 is a
device tag no present device has, or a malformed file. Triton is `lowering-abi` (judged only by a Triton-built runtime) or
`inactive-dir`.

### Configuration

Resolution order: explicit `Environment` setter or system property, then environment variable, then
`~/.kompile/cache/vulkan/<leaf>`, then `.kompile/cache/vulkan/<leaf>` when `$HOME` is empty.

- `vulkanSpirvCacheEnabled` (`ND4J_VULKAN_SPIRV_CACHE_ENABLE`, `true`), `vulkanSpirvCacheDir`, `vulkanSpirvOverrideDir`
- `vulkanAlwaysCompile` (`ND4J_VULKAN_ALWAYS_COMPILE`, `false`)
- `vulkanPipelineCacheEnabled` (`ND4J_VULKAN_PIPELINE_CACHE_ENABLE`, `true`), `vulkanPipelineCacheDir`

Constants are `nd4j.environment.<name>` in `ND4JSystemProperties.java` and in `ND4JEnvironmentVars.java`. Raw strings are
not allowed. `platform-tests/pom.xml` surefire `<environmentVariables>` must carry the env vars.

### 2026-11-13 compute-type note

No cache key reads `ExprNode::computeType`. Tier 1 keys the pre-lowering MLIR text. A kernelspec change invalidates through
`loweringAbi` without an ABI literal bump; the literal stayed at `v9` at that date. Tier 2 is driver-keyed.

**Implementation state:** Tiers 0, 1 and 2 are present, and the per-pipeline binary amendment replaces the monolithic
blob. The source does not establish hardware validation.

**Open work:** the Tier-0 smoke assertion; an audit of dispatch parameters derived inside `mlirToSpirv()`; Phase 3,
Triton-style LRU and preload parity for Vulkan pipelines, deferred until mobile memory data shows pressure.

**Rejected alternatives:** threading `effectiveMode` into the DSP identity hash (reverted); reflecting bindings out of the
`.spv`; a 64 MB monolithic blob with generation retirement; refusing over-budget saves (this froze the cache); keying
Tier 1 on `buildInfo()`; caching SPIR-V no driver has accepted.

### Testing

`VulkanDiskCacheTest` (lavapipe) runs one phase per surefire fork: cold stores; warm gets fresh-JVM Tier-1 hits
with no re-stores; corrupt heals a flipped magic through JIT fallback; bypass (`alwaysCompile`) does zero reads
and writes; binarymismatch seeds no pipeline from altered hashes. Tier 1 is written only after full pipeline
success. Directories come from `-D` properties wired through surefire `<environmentVariables>`, never `export`.

### Key identity of eager operands

Vulkan keys encode every value of a `SOURCE_CONSTANT` operand. That is right for a program parameter (an axis, a
fill value) and wrong for data. `executeResolvedRow` takes the input source explicitly: `SOURCE_PLACEHOLDER` for
data (keyed by row and operand shapes), `SOURCE_CONSTANT` for program parameters.

### OpenVINO compiled-model cache identity carries the compile configuration

A cached artifact is reused only under the configuration that built it. For CPU, OpenVINO filters compile options
to `{device::full_name}` before keying, so thread count, precision and scheduling hints were never keyed.
`openVinoCompileConfig` and `openVinoCompileOptions` (`graph/cpu/OpenVinoGraphBackend.cpp`) produce one
fingerprint, which `compileIslandModel` stamps into rt_info as `dl4j_ov_compile_config`. The island topology key
and probe memo mix it in. Unstamped older entries never match again.

### OpenVINO compiled models are KernelArtifactStore artifacts

A compiled island is an ADR-0191 kernel artifact with the store's gates, digest, atomic writes, size budget and
purge. Tier `openvino_model` stores `ovm_<sha256>.blob` and `.meta` under `<replay cache root>/openvino`. The key
(`modelArtifactKey`) is the SHA-256 of the stamped model, the fingerprint, the device profile key and
`ov::device::full_name`. A blob that `import_model` refuses is evicted and recompiled once; bundle blobs are
never touched.

**Implementation state:** the test matrix, the OpenVINO key and the OpenVINO store are described as in place; the
last two are pinned by `OpenVinoCompileConfigCacheKeyTest`.

**Open work:** override-dir pre-seed, tampered-UUID and Tier-0 `DspPlanDiskCache` Vulkan tests, blocked on the DSP
replay path. Orphan and Tier-2 files have no automatic GC.

**Rejected alternatives:** describing data operands into the Vulkan key; folding the OpenVINO configuration into
the `cache_dir` path.

## Vulkan lowering ABI hashes the emitter only (ADR-0192)

**Former status:** Accepted (2026-11-24). Amends ADR-0115 and ADR-0191 section 3.

The Vulkan artifact is keyed on carrier text, not emitted MLIR, so `LIBND4J_VULKAN_LOWERING_ABI` must hash the
emitter. The old set globbed whole runtime directories (about 724 files), so unrelated edits made every stored
shader cold.

### 1. What is hashed

Emitter directories (`graph/kernelspec`, `math`, `mlir/passes`) are globbed recursively. Everything else is an
explicit include closure of the roots. Check 4 fails configure when an explicit source is no longer reached.

### 2. Emitter and dispatch are separate directories (ADR-0192 section 2)

`graph/kernelspec` holds only what lowering executes, from value inputs. `graph/dispatch` holds bindings that take
`NDArray`, `Context`, `SlotArgs` or a declarable op. A binding that shares an emitter file's name is `<Base>Slot.h`.
Shared op semantics go to `ops/declarable/helpers/<helper>_semantics.h`. The Vulkan row forbids
`include/graph/dispatch/`.

### 3. Waves

Each wave ends with green Vulkan, CPU and CUDA builds and disk-cache tests. A wave that edits a hashed file moves
the ABI once, costing one cold compile per shader.

### 4. Crossings: observation sinks and runtime oracles (ADR-0192 section 4)

`graph/kernelspec/EmissionEvidence.h` is the observation sink; nothing emitted depends on its answer. A fact that
emission reads from outside the carrier is a runtime oracle, a value query behind
`graph/kernelspec/RuntimeOracles.h`. An oracle answer can change emitted code without moving key or ABI, so each
artifact stores an emission oracle tape and replays it on load. A second, different answer to one
`(oracle, query)` THROWs (`EmissionOracleTape::record`). The `KernelArtifactStore` CACHED gate re-evaluates every
recorded query; a mismatch or missing `emissionOracles` field is stale (`emission-oracles`). Emitter directories
must not name the registry, op objects, `Environment`, `getenv`, `getLaunchDims` or `BlasHelper`; check 7 enforces
this. Supersedes: a `native.dtypeMask` query naming only the asked row, whose address-keyed memo served a dead
copy's mask.

**Implementation state:** waves 1 and 2 landed; checks 6 and 7 are on and green. Oracle tape v1b is verified on
Vulkan, CPU and CUDA builds and all eight `VulkanDiskCacheTest` phases; the eot3 and eot4 amendments state no
verification.

**Open work:** waves 3 and 4; the in-process oracle epoch, which makes a pipeline hit replay its tape only after an
answer-changing setter moves the epoch.

**Rejected alternatives:** folding oracle answers into the carrier at record time; globbing whole runtime
directories.
