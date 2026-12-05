# ADR 0191: One artifact layer for every compiled engine

## Status

Accepted (2026-11-24; user ruling). Implementation in progress, phase 1 first.

It amends ADR-0141 §5 ("The shared plan layer", the **Caching** bullet). It implements ADR-0138 P6.1 (the
ArtifactStore), which that ADR proposed and never built. It supersedes the engine-private cache sections of ADR-0115
(Vulkan SPIR-V and pipeline disk cache) and ADR-0175 (the JIT artifact disk cache): their file layouts and identities
stay, and their machinery moves into this layer.

The user's ruling, 2026-11-24: no emitter-based framework keeps its own abstractions or machinery. At most it
implements one common interface. Vulkan works exactly like Triton. Compilation is only ever cached, with at most a
configurable compile-thread count. Tests evict only the kernel under test and keep every other cache warm.

## Context

The emission layer is already shared. All thirteen engines admit and emit through `ExprLaneTable`,
`TensorLaneTable`, `KernelLane` and `RowDispatch`, and every one registers through `registerLaneTables`.

Everything below emission is implemented once per engine (survey of 2026-11-24, progress report #419):

| Concept | Per-engine copies today |
|---|---|
| Disk artifact cache | Triton `ttir_<16hex>.ptx/.meta` (`TritonGraphBackend_cache.cpp`); Vulkan `spv_<16hex>.spv/.meta` plus `<key>.<deviceTag>.vkpc` (`VulkanSpirvDiskCache`); NVRTC `<sha256>.jitc` (`JitArtifactDiskCache`); OpenVINO `ov::cache_dir`; NNAPI `ReplayCacheManager` + `setCaching`. None for Level Zero, CPU-MLIR, MLX, TPU, oneDNN or ACL. |
| Atomic write, recursive mkdir, `.meta` parse | Three copies (Triton, Vulkan, JIT). The Triton and Vulkan schemes are the same: FNV-1a64 key, prefixed 16-hex payload plus a `key=value` sidecar, tmp + rename, override directory. |
| Inventory and purge | `DiskCacheInventory.cpp` hard-codes each engine's file names. Purge works per tier or per op name. No engine can evict one key, on disk or in memory. |
| Residency budget (LRU) | Triton's `_lru.cpp` and Vulkan's `enforceBudgetLocked`, which borrows `TritonConfig::moduleResidencyBudgetBytes` and `ModuleResidencyWarnLatch`. No other engine has one. |
| Compile thread pool | Triton only (`runOnCompileStacks`, `maxParallelCompilations_`). Every other engine compiles on the calling thread. |
| Segment cache key | `SegmentCacheKey` and `JitSegmentCacheKey`. |
| Compiled-segment cache | About ten copies of an artifact struct plus a weak registry and a mutex. |
| DSP boundary | About 16 `dynamic_cast<TritonGraphBackend*>` sites, about 24 `#if SD_VULKAN` blocks, and a hard-coded Level Zero branch: Level Zero has no `GraphBackend`. |

A second survey on 2026-11-24 (progress report #5) re-counted these and found more copies of the same concepts:

| Concept | Further copies |
|---|---|
| Artifact identity | Two `.meta` identity systems: `KernelArtifactStore` for JIT caches and `kernelspec/ArtifactIdentity.h` for precompiled/AOT artifacts (Hexagon, Level Zero, Vulkan precompiled-only, Metal), each with its own record reader and gate. |
| Bundles | `TritonCacheBundle.cpp` has its own zip/CRC writer, `ensureDir` and `.meta` parser and hard-codes `ttir_`; Vulkan exports bundles through `VerifiedBundleArtifact` / `artifactOutputDirectory`. |
| Persistence identity | NNAPI keys on its own digest plus a hand-bumped `kDirectNnapiLoweringAbi`. |
| In-memory caches | 12 compiled-segment caches; the six CPU backends repeat the same weak registry, `cacheMtx_` and `invalidateCache` loop. Four segment keys: `GraphBackendCommon.h`, Triton, TritonCpu, `JitSegmentCacheKey`. A third LRU: `DelegationArtifactCache` (`DelegationBackend.h`, per-thread, entry-count bound). 14 copies of `getLastCompilationAudit()`. |
| Module runtime | CUDA module load/launch twice (`GpuKernelLauncher.cu`, `TritonCudaDriverDispatch.cu`) plus raw `cuModuleUnload` in three more places; Level Zero modules twice (`TritonTargetDispatch.cpp`, `LevelZeroKernelProducer.cpp`); three argument-binding schemas (`ArgMapping`, `JitCompiledKernel::ArgMapping`, `TritonKernelArg`). |
| DSP boundary (re-count) | 17 `dynamic_cast<TritonGraphBackend*>`, about 30 `SD_VULKAN` directives in plan-executor files, 7 `HAVE_LEVELZERO` guards and 5 `LevelZeroReplayHandle` downcasts in `NativeDynamicShapePlan.cpp`. |
| SPIR-V pipeline | The MLIR → SPIR-V pass order is restated in `VulkanSpirvLowering.cpp` and `LevelZeroKernelProducer.cpp`, and the copies differ (wide-integer, subnormal-arithmetic and subnormal-widen passes are Vulkan-only). `vulkanBf16BitMover` and `levelZeroBf16BitMover` are identical. `MLIREngine` still holds an older SPIR-V pipeline and `buildGPUPipeline`. |
| Engine description | Five engine-name sets (`kEngine*`, catalog display names, `samediff::Engine`, `ReplayBackend`, a runtime-learned map); admission twins plus a second registry (`registerCheckableLaneTables`); `VulkanDeviceCaps` overlaps `DeviceProfile`, and the ADR-0189 override is applied in three places; cache directory, residency budget, compile threads and verify switches are per-engine knobs. |

One more defect makes Vulkan's caches cold more often than they need to be. `VulkanPipelineCache.cpp` holds both the
MLIR → SPIR-V lowering and the pipeline cache, and the whole file is a root of the Vulkan lowering-ABI closure
(`cmake/VulkanLoweringSources.cmake`). So any edit to the cache code moves `LIBND4J_VULKAN_LOWERING_ABI` and
invalidates every cached shader, even though cache code cannot change emitted SPIR-V. Triton keeps its cache code
(`TritonGraphBackend_cache.cpp`, `_lru.cpp`, `_binary.cpp`) out of its closure on purpose.

## Decision

### 1. What an engine supplies

An engine implements only:
- the bytes of its artifact for a module (`compile`);
- `load` and `unload` of a device module, and `launch`;
- optionally `recordReplay`, for engines with native graph capture;
- its key: the engine's existing identity function, unchanged;
- its layout: file prefix, payload extension, cache ABI, lowering ABI and directories;
- its persistence: bytes the layer stores, a vendor cache directory the layer names (OpenVINO, NNAPI), or none.

### 2. What exists once

- **`KernelArtifactStore`** (`graph/KernelArtifactStore.h`): the disk tier for every engine. It provides:
  - load: the override directory first, then the cache directory;
  - the shared gates: the `cacheAbi` and `loweringAbi` recorded in `.meta` equal the layout's;
  - an atomic store: payload first, then `.meta`;
  - `evict(key)` and `evict(op)`;
  - inventory collection.
  Engine-specific validation (Vulkan's content digest and descriptor ABI, Triton's kernel name and shared-memory
  record) stays a check on the fields the store returns.
- **One residency LRU.** It tracks per-device resident bytes, pins, the budget, the over-budget warning and per-key
  eviction for loaded modules. The engine supplies only the unload and what an evicted entry keeps.
- **One compile pool.** Its thread count comes from available cores and memory, or from user configuration.
- **One segment cache key, one compiled-segment cache, one compile audit.**
- **One generic `GraphBackend`** over the engine interface. The plan executor reaches every engine only through
  `GraphBackend` virtuals, and Level Zero gets a backend.

### 3. Caches stay warm

- The move changes no key and no file name. Each engine's existing identity function and on-disk layout become its
  layout record, so every entry written before the move is still a hit afterwards. One exception: the NVRTC/PTX
  tier (ADR-0175). Its v1 entry was a single self-describing `.jitc` file under a per-device-index directory, which
  no payload + `.meta` layout can serve and which kept same-arch devices from sharing kernels. Its identity function
  is unchanged; its entries move once to `<replay root>/jit/<engine>/jit_<sha256>.<payload>` + `.meta` + `.src`,
  costing one NVRTC compile per kernel. The inventory reports the old files as stale `retired-jit-format`.
- Cache machinery is never part of a lowering-ABI closure. Vulkan's lowering moves out of `VulkanPipelineCache.cpp`
  into its own translation unit, which becomes the closure root. This moves the Vulkan lowering ABI exactly once.
  After that, no edit to cache, residency or pipeline code can invalidate a shader.
- A test that needs a cold kernel evicts that kernel's key (memory and disk) and nothing else. No test disables a
  cache.
- A store costs nothing in the tier's size (2026-11-26). The size budget's trim used to list and stat the whole cache
  directory on every store, which made a cold run over a large tier O(N^2): the first Vulkan catalog report after a
  lowering-ABI change spent its stores re-listing 43k files. The store now keeps a per-directory running byte tally.
  The directory is listed only on the process's first store there, when the budget changed, when the tally exceeds
  the budget, or after the process stored a sixteenth of the budget since the last listing (which bounds how late
  other processes' entries are counted). The trim itself, its least-recently-used order and the kept new entry are
  unchanged.

### 4. Phases

Each phase deletes the engine's private copy once its gate passes.

1. Triton and Vulkan: the store, the residency LRU and the compile pool. Triton's emitted TTIR stays byte-identical
   (ADR-0136 D.5). Vulkan's lowering moves out of the cache translation unit.
2. NVRTC/PTX, then Level Zero (which gains a disk tier and a `GraphBackend`). Then precompiled artifacts:
   `kernelspec/ArtifactIdentity` becomes a gate of the store, and one bundle exporter/importer replaces
   `TritonCacheBundle` and Vulkan's bundle directory.
3. The generic `GraphBackend`, one segment key, one `CompiledSegmentCache<Artifact>` (folding the CPU backends'
   copies and `DelegationArtifactCache` into the residency LRU), one module runtime per driver
   (load/function/launch/unload, with one argument-binding schema), and removal of the plan executor's casts,
   `#if SD_VULKAN` blocks and Level Zero branches.
4. The delegation engines: OpenVINO, oneDNN, NNAPI (its digest and hand-bumped lowering constant become a layout
   row), ACL, MLX, TPU, Hexagon.
5. The admission-only twin tables (CPU-MLIR, Vulkan, Level Zero, NNAPI, ACL) collapse into the emitting lanes.
6. One engine descriptor row per engine: lane name, display name, `samediff::Engine`, `ReplayBackend`, artifact
   layout and per-engine artifact configuration (cache directory, override directory, budget, compile threads,
   verify), with each engine's existing environment variables kept as aliases. `DeviceProfile` is the only
   capability record; Vulkan fills it instead of `VulkanDeviceCaps`, and the device-profile override is applied once.
7. One SPIR-V pass pipeline: `SpirvPassPipeline` builds the order from `SpirvTargetProfile` (filled from
   `DeviceProfile`) and the legalization set, and a flavor hook adds only the SHADER interface passes. Vulkan and
   Level Zero call it, and the dead `MLIREngine` SPIR-V/GPU pipelines are deleted.

### Progress

- Phase 1: Triton disk tier verified on the store; Vulkan SPIR-V tier on the store with its lowering split out
  (`VulkanSpirvLowering.cpp`).
- Phase 2, NVRTC/PTX (2026-11-24): `JitArtifactDiskCache` loads and stores through the store
  (`jitArtifactLayout`), and the inventory reports `jit_nvrtc` and `jit_nvrtc-ptx-libm`. Verification:
  `NvrtcArtifactDiskCacheTest` cold, warm, corrupt, warm, plus `DiskCachesTest`.
- Phase 2, Level Zero (design, 2026-11-24). Level Zero keeps compiled kernels only in memory
  (`LevelZeroReplayHandle::programKernelCache_`). Its program identity mixes the `programSpec` address and the slot
  index, so it is a per-process key and cannot name a disk entry. The disk tier is a `levelzero_spirv` layout on the
  store:
  - Key: SHA-256 over the stage's MLIR module text after `createLevelZeroOpLoweringPass`, the `SpirvTargetProfile`
    fields `levelZeroCompiledProgramIdentity` already hashes, and the flavor. The key is taken after emission, as
    Triton keys TTIR, so every answer `dispatchSlot` and emission read is in it. The layout therefore records no
    emission-oracle tape and leaves `oracleStaleReason` unset (ADR-0192 §4, "Scope"). The passes after the key read
    no runtime state (no `Environment`, `getenv` or runtime oracle), only the target profile and build constants.
    The lowering ABI covers them. A bundle without the compiler does not apply: the Level Zero chip requires MLIR.
  - Payload: the SPIR-V words. `.meta` records the entry point.
  - `loweringAbi`: a new `levelzero` row of `cmake/LoweringAbiConsumers.cmake`. Level Zero's lowering
    (`LevelZeroOpLowerings`, the `LevelZeroKernelProducer` pass list, and the shared soft-float64 and subnormal
    passes) is not the Vulkan closure, so it cannot record Vulkan's ABI. The row gains a `BASE` field
    (`BASE vulkan`): it inherits the Vulkan data file's lists and adds the Level Zero roots, with the gates swapped
    (`HAVE_LEVELZERO` and `HAVE_MLIR` constant, `HAVE_VULKAN` the variable gate). A copied list would drift from
    every ADR-0192 wave.
  - Split: `compileAndLoad` becomes `lowerToSpirv` (pure, cacheable) and `loadSpirv` (`zeModuleCreate`). A hit
    skips the MLIR pipeline; the driver still JITs the IL.
  - A per-device native-binary tier (`zeModuleGetNativeBinary`, `ZE_MODULE_FORMAT_NATIVE`) is Tier 2, like Vulkan's
    pipeline binaries.
  - Order: after ADR-0192's oracle tape and hashed-set shape land, since the `levelzero` row follows the same schema.
- Phase 2, Level Zero (implemented, 2026-11-24; configure-checked, not run: no Intel device on the build host).
  - `LevelZeroSpirvLowering.{h,cpp}` holds `levelZeroLowerEmittedToSpirv`, the post-key pass list moved out of
    `compileAndLoad`.
  - `LevelZeroSpirvDiskCache.{h,cpp}` is the `levelzero_spirv` layout: prefix `lzspv_`, payload `.spv`, `.meta` with
    `entryPoint`, `spirvWords`, `artifactSha256` and `targetProfile`. It has no oracle gate.
  - `compileAndLoad` hashes the emitted text plus the target-profile text, loads on a hit, and lowers then stores on a
    miss. `zeModuleCreate` is unchanged.
  - `DiskCacheInventory` reports the tier on the Level Zero chip.
  - Lowering ABI, refining the design above:
    - The Level Zero chip compiles only `VulkanF64Math.cpp` and `VulkanSoftFloat64.cpp` from `graph/vulkan`. Its roots
      are therefore its own: the Level Zero lowering, those two TUs, `VulkanOpLowerings.h`, the BF16 and half passes,
      and `SpirvPassPipeline.cpp`. They are not Vulkan's roots.
    - The closure check forbids an explicit file list larger than the closure. So the row cannot inherit Vulkan's
      FILES. `cmake/LevelZeroLoweringSources.cmake` `include()`s the Vulkan data file instead, and sets only ROOTS, a
      closure-exact FILES (generated by the table-driven `lowering_files_audit`), its generated header and its gates.
      No engine `BASE` field was needed.
    - The row has no variable gate. `HAVE_VULKAN` and `HAVE_LEVELZERO` are compile definitions, not `config.h.in`
      names, and the chips are exclusive, so both are constant on a Level Zero build.
    - Naming `HAVE_VULKAN` the variable gate would also be wrong: KernelSpec files test it outside the admitted
      disjunct form.
    - `CheckLoweringAbiClosure -P` passes: Level Zero closure 636, Vulkan 640, Triton 15.
- Phase 2, bundles (2026-11-25). `KernelArtifactStore::exportBundle` / `importBundle` / `inspectBundle` are the one
  bundle exporter and importer, generic over a layout. The format is a STORED zip, `kernels/<file>` plus
  `manifest.json` (format 2: tier, ABIs, and per entry its key, op and recorded device).
  - Export takes only live cache-directory entries, with every file of each.
  - Import requires each entry's `.meta` and gates it with `staleReason`. With validation on and an `archField`, the
    entry must record the host's device. Files are written atomically, the `.meta` last.
  - The writer refuses archives beyond a zip without ZIP64. The reader bounds-checks every record and checks CRCs.
  - `TritonCacheBundle` now only names the Triton tier (`archField` `targetArch`, published into `triton_override`).
    Its arch rule was wrong: the Triton key mixes the architecture, so the old "PTX forward compatibility" imported
    kernels that were never looked up. Every AMD and Intel arch was also refused.
  - The Vulkan entry points, previously not implemented, bundle `vulkan_spirv` into its override directory.
  - Remaining: Vulkan's AOT `VerifiedBundleArtifact` directory, and `ArtifactIdentity` as a store gate.
- Phase 7, legalization half (implemented, 2026-11-24). The float and integer legalization between the op lowering
  and GPU outlining is one sequence, `addSpirvLegalizationPasses` (`VulkanOpLowerings.h`, defined in
  `VulkanSoftFloat64.cpp`, the translation unit both chips compile). The target profile alone decides it, in this
  order:
  - the f64 math expansion: always on SHADER, and on KERNEL only without Float64;
  - soft binary64 without Float64; wide integers without Int64;
  - the producer's own step (Vulkan's 32-bit fast path for 64-bit division), then a cleanup;
  - the bf16 lowering, then the half lowering where HALF is not native (`spirvNativeHalfStorage`);
  - uniform subnormals for the hardware widths that flush (`spirvFlushingFloatWidths`);
  - the f32 <-> f64 and f16 <-> f32 conversion legalizations.

  The producer supplies only its name, its cleanup (Vulkan's bounded canonicalizer) and that extra step.
  `SpirvPassPipeline.h` also holds the bit mover both lowerings pass, the NoContraction decoration, and the
  DenormPreserve / SignedZeroInfNanPreserve execution modes. It also declares the two conversion-legalization passes,
  which Vulkan had forward-declared locally.
  - Vulkan: the passes, their order and the serialized module are unchanged. The profile carries `caps.fp16`,
    `fp64`, `int64` and the raw float-controls masks. With fp16 set, `vulkanUsable16BitStorage` reduces to
    `storage16`, so `spirvNativeHalfStorage` equals `vulkanNativeHalfStorage`. Evidence: the `vulkan` lowering ABI
    re-keys (new closure members), so `VulkanDiskCacheTest` cold and warm and the Vulkan conformance rows must pass on
    the rebuilt chip.
  - Level Zero gains three things. First, NoContraction on every float FAdd / FSub / FMul / FDiv / Fma, as Vulkan
    has. Second, float-controls masks: `targetProfileOf` fills them from the admitted tier's FloatEnvironment, which
    `DeviceClassFacts` builds from the reported per-width DENORM / INF_NAN module flags alone. That differs from
    Vulkan's environment, which already counts the subnormal passes. The environment folds the widths into one fact,
    so a width is called preserved only when every hardware width is. Third, the subnormal and conversion passes
    wherever a width flushes. On a native tier no new pass runs, and each width the kernel uses declares its
    execution modes. Both masks were already in the disk key and the replay identity.
  - Flushing Level Zero devices are admitted (user-approved, 2026-11-24). Before this, a device whose fp*flags lacked
    DENORM on some width met no tier and was refused.
    - Each class gains a flushing tier (`LevelZeroFloatTier`): `levelzero:xe-lp-ftz`, `xe-hpg-ftz` and `xe-hpc-ftz`.
      It is the native tier of its class minus DENORM, listed just below it, so native devices keep their tier,
      profile key and artifacts.
    - A flushing tier's kernels compile with masks of 0, so every subnormal-arithmetic and conversion legalization
      runs. Its FloatEnvironment keeps the raw arithmetic and comparison facts (false), which is conservative:
      declared numeric properties, comparisons decided on bit patterns.
    - The FLOAT32 <-> DOUBLE and HALF <-> FLOAT32 conversion facts are now legalized facts, true on every Level Zero
      device, as `VulkanDeviceContext` states them for the same passes. Unless the environment is native, the masks
      are 0 and both widen passes run.
    - The lane now has six canonical tiers, so there are six export profiles.
    - Tests: `KernelLaneCoverageTest` covers all six, including the new
      `levelZeroFlushingTiersConvertThroughTheSharedLegalizations`. `DeviceTypeLegalizationTest` lists the
      flushing tiers.
  - Level Zero is unverified on hardware: there is no Intel device on the build host. The lowering is checked with
    `-fsyntax-only` under MLIR + Level Zero flags. The producer and the chip are checked by the `levelzero` native
    build. Whether IGC accepts the float-controls execution modes is unknown until a device run.
  - Not done in this half: `SpirvTargetProfile` is not yet filled from `DeviceProfile` on Vulkan (Phase 6 owns
    `VulkanDeviceCaps`).
- Phase 7, `MLIREngine` (implemented, 2026-11-24). The dead GPU and SPIR-V pipelines are deleted: `buildGPUPipeline`,
  `buildVulkanPipeline`, `moduleHasInexactSpirvMath`, `MobileGPUTarget`, and the options `enableGPU`, `enableVulkan`,
  `mobileGPU` and `vulkanWorkgroupSize`. They had no callers: `compileModule` never reached them, and both SPIR-V
  chips lower through `SpirvPassPipeline`. The two host pipelines were the same 19 passes in the same order, so they
  are one, `buildHostCPUPipeline(pm, options, armTarget)`. `armTarget` (an ARM host, or an AArch64 AOT target) turns
  on the NEON/SME lowerings and the vector → LLVM lowering; x86 keeps that lowering behind `enableX86Vector`.
- Phase 3, first part (implemented, 2026-11-24; syntax-checked on cpu, cuda and vulkan, native builds pending):
  - `GraphBackend::invalidateCacheForSegments(segments)` is a virtual that does nothing by default. Triton, NVRTC and
    PTX override it. The CUDA plan fans it out over `graphBackendCatalogEntries()` at its four eviction points
    (segment rebuild, plan free, GPU resource release, weight migration), not over three singletons named in
    `NativeDynamicShapePlan_cuda.cu`. On CUDA the catalog is exactly those three engines.
  - `graph/CompiledSegmentRegistry.h` holds the one weak registry of segment-owned artifacts
    (`CompiledSegmentRegistry<Artifact>`: publish, generation-checked `publishIfCurrent`, `invalidateAll`) and the
    one locked audit (`CompilationAuditStore`). MLIR-CPU, oneDNN, OpenVINO, ACL, MLX and NNAPI use them instead of
    six copies. This fixes a data race: MLX and NNAPI read `lastCompilationAudit_` without the lock their writers
    held. Each backend keeps its behavior when an invalidation runs during a build. NNAPI discards the build
    (`publishIfCurrent`, with the segment hand-off under the registry lock). ACL serializes the build with the
    invalidation (`buildMtx_`). The other four publish as before. Nothing at runtime invalidates these six caches:
    MLIR-CPU, oneDNN, OpenVINO and MLX `invalidateCache()` have no caller, and ACL and NNAPI call it only from
    their singleton destructors. So no build can overlap an invalidation, and the four never need a generation
    check.
  - One CUDA driver module runtime (drafted 2026-11-24, lands in the next build window). `GpuKernelLauncher` makes
    every `cuModuleLoadDataEx`, `cuModuleGetFunction`, `cuLaunchKernel`, `cuLaunchCooperativeKernel` and
    `cuModuleUnload` call, plus the primary-context ensure. Triton's NVIDIA branches call it. So do NVRTC, PTX and
    the three capture-teardown unloads (`releaseCapturedModule`). `TritonCudaDriverDispatch` loses its module,
    context and launch wrappers. The merge removes three drifts:
    - Triton retained the primary context without releasing it, and pushed it even when the retain had failed.
    - Triton used 4 KiB JIT logs where NVRTC/PTX used 8 KiB.
    - Failures were reported through `sd_printf` and `fprintf`; both now use `DSP_DIAG`.

    Triton keeps its load mutex, which also spans its HIP and Level Zero branches, and its failure dump files.
    NVRTC/PTX keep the >48 KiB dynamic-shared-memory opt-in at launch; Triton opts in at load.
  - Not done: folding the registry into the residency LRU.

Gates: KernelSpec conformance for the engines a phase touches, the engine's disk-cache tests, and the DSP regression
gate for every CUDA phase.

## Consequences

- An engine is a set of interface implementations plus a layout record. No engine owns a cache, LRU, pool, inventory
  code or DSP branch.
- Per-key eviction exists for every engine, on disk and in memory.
- The single Vulkan lowering-ABI move costs one cold compile per Vulkan shader. It is the last one a cache-code edit
  can cause.
