# ADR 0160 - Level Zero SPIR-V Kernel-Flavor Producer

## Status

**November 19, 2026 (no-build/no-test worker `lz-lane-reachable`): the replay
lane is reachable on a host with an admitted device.** Nothing here was built
or run: every claim below is a source fact checked by clangd syntax checks and
read-throughs, and this host has no Level Zero device. It supersedes open item
(1) of the paragraph below.

- *One registration point, one availability query.*
  `graph/levelzero/LevelZeroLaneAdmission.{h,cpp}` owns the lane's device
  enumeration, which no other class owns (Vulkan has `VulkanDeviceContext`,
  Hexagon its backend singleton, Level Zero no `GraphBackend`).
  `levelZeroLaneAdmission()` measures every device of the first driver:
  `LevelZeroKernelProducer::measureTargetProfile` (the canonical tier and the
  SPIR-V target, the measurement a replay handle binds as its receipt) and
  `levelZeroComputeQueueGroup` (the group `initDevice` creates its command queue
  on). It registers the tier of each device that passes, at the device's index
  in the driver's list (`registerDeviceProfile(kEngineLevelZero, ..)`; the DSP
  device id indexes the same list), so the registry holds the tier the receipt
  names and `spirvTargetReceiptCovers` compares equal ids. The query is
  `GraphReplayFactory::capabilities()`, the lane's own availability point, where
  Triton, NVRTC and PTX register theirs from `isAvailable()`:
  `levelZero.recorderAvailable = levelZeroLaneAvailable()`, true when the device
  the calling thread addresses (`AffinityManager::currentDeviceId()`, the ordinal
  the recorder reads the registry with) is admitted. A build without MLIR, a
  host without a Level Zero GPU, a device below the lowest tier, one that accepts
  no SPIR-V or a version MLIR cannot target, and one without a compute queue
  group are each unavailable, with the reason in `levelZeroDeviceProfileReport()`
  (`replayLane=`, `laneAdmitted=`, `laneReason=`).
- *The device-profile override.* The verdict is resolved once per override spec
  (`kernelspec::deviceProfileOverrideSpec()`, `DeviceProfileOverride.h`). An override that removes
  a capability moves the tier a device is classified into
  (`levelZeroDeviceProfile` restricts the measurement before the
  classification), and the registry entry and the receipt a handle binds must
  name the same tier, so a changed spec re-measures and registers again (a
  registration replaces the one at its ordinal). The admission adds nothing to
  `DeviceProfile` or to the override: it registers through
  `registerDeviceProfile` like every engine, and a registration the override
  refuses makes that device unavailable with the refusal named.
- *One enumeration.* `enumerateLevelZeroDevices` and `levelZeroComputeQueueGroup`
  are the one definition of "the first driver's device list" and "the compute
  queue group". The replay handle's `initDevice`, the admission and the
  device-profile report call them, so the three list the same devices in the
  same order.
- *One display name.* The recorder stamps the segments it compiles with
  `"Level Zero"` (`LevelZeroReplayHandle::backendName()`), and
  `ensureLevelZeroKernelLaneMetadata` pairs that name with `kEngineLevelZero`, so
  `resolveLedgerLane` credits their executions to the lane instead of filing them
  under an unpaired name.
- *Limits.* The admission reads facts and compiles no probe module, so a driver
  that reports SPIR-V acceptance but cannot build a module (a missing vendor
  graphics compiler) is admitted and fails at the first stage compile with
  `compileAndLoad`'s named reason. Registration happens at the first availability
  query (the capability matrix or the report), so a `+CAP` or canonical-profile
  item of the override for `levelzero` can be set only after that query has run;
  `-CAP` items need no device. The CPU-family chip's `AffinityManager` has one
  device, so the recorder addresses ordinal 0 whatever the driver lists; every
  admitted ordinal is registered.

**November 18, 2026 (no-build/no-test worker `h-levelzero`): the lane has
canonical Intel device profiles, FP64 is a hardware fact the lowering
legalizes, and the attention rows plan the device-block fold by the lane's own
fold order.** Nothing here was built or run: every claim below is a source fact
checked by clangd syntax checks and read-throughs, not an execution, and this
host has no Level Zero device.

- *Canonical tiers (Decision 5, implemented).* `canonicalProfiles(kEngineLevelZero)`
  lists one sample per Intel GPU capability class, `DeviceClassFacts.h`'s
  `LevelZeroGpuClass`: `levelzero:xe-lp` (integrated Xe-LP, no FP64),
  `levelzero:xe-hpg` (Arc / Flex, no FP64) and `levelzero:xe-hpc` (Ponte Vecchio,
  FP64). A tier is built by the ONE fact function a measured device is
  (`applyLevelZeroDeviceFacts`) over the facts its class guarantees
  (`levelZeroClassFacts`), so a sample and a live device cannot drift apart:
  a 32-wide subgroup, 64 KiB (Xe-LP, Xe-HPG) or 128 KiB (Xe-HPC) of workgroup
  memory, 256 / 1024 / 1024 invocations per workgroup, FP16, DP4A and 64-bit
  integer atomics on every tier. Neither bfloat16, FP8, a matrix unit nor a
  quantized format is claimed, because no module flag reports one.
  - *Flushing tiers (ADR-0191 phase 7, November 24, 2026).* Each class also has a flushing tier,
    `levelzero:xe-lp-ftz`, `xe-hpg-ftz` and `xe-hpc-ftz` (`LevelZeroFloatTier`). It claims INF_NAN but
    not DENORM, and is listed just below its class's native tier. A device that flushes subnormals on
    any width is classified there instead of being refused. Its kernels are compiled with float-controls
    masks of 0, so the shared SPIR-V subnormal and conversion legalizations return native's results. A
    device that may assume no infinity or NaN still meets no tier.
- *Classification by claims, not by identity (supersedes Decision 5's "find the
  matching canonical entry by `deviceId`").* A measured device's PCI id is never
  a canonical id. `levelZeroCanonicalProfile` classifies it into the highest
  tier whose claims `DeviceProfile::unmetClaim` finds met, and `unmetClaim` now
  also reads a positive numeric limit (`subgroupSize`, `maxWorkgroupSize`,
  `sharedMemoryBytes`, `maxGroupCountX`) as a lower bound the device must meet: a
  profile that claims 64 KiB of workgroup memory is unmet by a device that
  reports 48 KiB. A device below the lowest tier fails closed with the unmet
  claim named; a later generation that reports at least a tier's facts lands in
  it (Hexagon's profiles claim no numeric limit and are unaffected).
- *FP64 (user ruling: legalize in the lowering, never decline, never narrow;
  amended November 19, 2026 by `h-device-legalize`, ADR-0184).* `fp64` is the
  HARDWARE fact of each tier, and only Xe-HPC has it. The engine declares
  `TypeLegalization::FP64_SOFT_EXACT` (`registerEngineTypeLegalizations`,
  `LevelZeroKernelProducer.cpp`), so a tier without FP64 admits DOUBLE cells and
  computes every one of them EXACTLY. The first version of this decision rounded
  each DOUBLE to binary32 (`FP64_WIDEST_FLOAT`, `LevelZeroFloat64Narrowing.cpp`,
  a declared one-binary32-ulp bound); that narrowing rounded every DOUBLE, which the exactness ruling forbids,
  and the file, the pass (`createLevelZeroFloat64NarrowingPass`) and the bound
  (`fp64WidestFloatBound`) are gone. `LevelZeroKernelProducer::compileAndLoad`
  now runs, on a target environment without Float64 and after the op lowering,
  the SPIR-V pipeline's shared f64 math expansion
  (`createVulkanF64MathExpansionPass`) and the shared soft binary64 pass
  (`createVulkanSoftFloat64Pass`), both before the passes that lower memref types
  to SPIR-V. The soft pass rewrites each f64 value of the module to the i64 that
  holds its IEEE pattern (`memref<..xf64>` becomes `memref<..xi64>`, the same
  bytes) and each f64 operation to the integer sequence of
  `kernelspec/SoftFloat64.h`, the ONE definition Vulkan's own pipeline runs at
  that position and that the MLX and StableHLO lowerings bind their primitives
  to. Addition, subtraction, multiplication, division, fused multiply-add, square
  root, comparisons, conversions, rounding and bit-level reinterpretation return
  native's bits for every operand (round to nearest even, subnormals, infinities,
  NaNs, signed zeros); the transcendental functions run the expansion's fdlibm
  algorithms over those exact operations and carry its declared ulp bound (the
  one a Vulkan device with hardware binary64 carries), never a binary32
  rounding. The pattern words are 64-bit integers, a base capability of the
  Kernel environment on every tier, so `INT64_WORD_PAIR` is not claimed.
  `targetProfileOf` states Float64 only for a profile that has it (the module
  never declares a capability the device lacks), a tier with hardware binary64
  runs neither pass, and a module with no f64 value is left untouched, so
  admission and build agree (ADR-0141).
- *Attention (Decision 6).* `attentionDeviceRowRejection` no longer tells a
  device lane from a host lane by the build kind (`dspIsHostBuild()`): the
  planner branches on `LaneTableTraits::foldOrder`, and every `DEVICE_BLOCK` lane
  that is not whole-space (Vulkan's SHADER flavor and this lane's KERNEL
  flavor, the SPIR-V SIMT lane) is admitted by its device's own profile: a
  subgroup at least as wide as the fold's warp width and workgroup memory that
  holds the fold state (`GraphBackendCostModel::clearsAttentionVulkanSharedMemFloor`).
  A library built for the host CPU that drives a device, which is this chip,
  therefore admits exactly what a device build does from the same floor. The
  Vulkan, CUDA and CPU lanes are unchanged: their fold order is what the planner
  already read.
- *Tests* (`KernelLaneCoverageTest`; none needs a Level Zero driver, but the
  lane registers only on this chip): the tiers exist and are evaluated over
  every cell; DOUBLE is legalized on the tiers without FP64 (`FP64_SOFT_EXACT`)
  and never declined (`DEVICE_LIMIT:FP64`), and a DOUBLE cell the FP64 hardware
  admits is admitted by the exact soft binary64 on the tiers without it, with no
  error bound to declare (`levelZeroDoubleIsExactOnTiersWithoutFp64AndNeverDeclined`);
  attention rows are admitted on every tier under the floor; every
  floor decline states a fold that really misses it (the Vulkan chip's 16-wide
  `vulkan:mali` sample is the canonical one below it); host-chunks lanes never
  plan the device fold; a live device, when present, is classified into a tier.
- *SPIR-V target receipt (bound by the replay handle).* `recordSlotProgram`
  admits a kernel program only against a bound KERNEL-flavor target receipt: the
  canonical profile the device is classified into plus the SPIR-V version its
  compiler accepts. `LevelZeroReplayHandle::initDevice` measures and binds it,
  once, from the device it just resolved and before it creates any
  context-owned object. `LevelZeroKernelProducer::measureTargetProfile`
  classifies the device (`levelZeroDeviceProfile`), reads
  `ze_device_module_properties_t::spirvVersionSupported` (Level Zero's MAXIMUM
  accepted SPIR-V version, `ZE_MAJOR_VERSION << 16 | ZE_MINOR_VERSION`, zero when
  the device accepts no SPIR-V) and resolves it through MLIR's own spelling
  (`spirvVersionOf`: "v1.0" .. "v1.6") into the `targetProfileOf` target. A
  failed property query, a device below the lowest tier, a device that accepts
  no SPIR-V, or one that names a version MLIR has no target for fails the init
  with `levelzero_spirv_target_profile_unmeasurable: <named cause>`; nothing is
  rounded to a neighbouring version and no default exists. The binding is in
  `initDevice` rather than at the factory hand-out because the factory returns a
  handle whose device is not resolved yet (init is lazy) and the constructor is
  public, while `initDevice` is the only writer of the device and the path every
  recording handle takes. `setSpirvTargetProfile` is private, so the receipt has
  exactly one writer. `levelZeroDeviceProfileReport()` appends a real handle's
  receipt beside the device's own SPIR-V version, and
  `LevelZeroSpirvTargetReceiptTest` asserts the two agree.
- *Open, stated and not fixed here.* (1) The Level Zero runtime has never run
  against a live device: the receipt binding, the pass and the tiers are
  source-verified only, and every tier number comes from Intel driver
  documentation, not a measured run. The lane's capability is measured
  (paragraph above), so a plan on an admitted host reaches `recordSlotProgram`;
  that path has not run on a device either. (2) A device below the lowest tier is
  refused at classification, not by a per-row floor, so a canonical tier is never
  below the attention floor and "declined below the floor" is exercised through
  the Vulkan chip's sample and the decline-text consistency check. (3) bfloat16
  has no Level Zero legalization, and a HALF element needs the device's own
  16-bit storage (both shared with Vulkan's policy, not Level Zero's alone). (4)
  `GraphBackendCostModel.h`'s comment on `clearsAttentionVulkanSharedMemFloor`
  still says it has no live caller; it has one now, left unedited to avoid a
  header rebuild. (5) `libnd4j/blasbuild/levelzero/compile_commands.json` is
  stale (no `-DHAVE_MLIR`), so the MLIR-bearing translation units were
  syntax-checked with the CPU chip's MLIR flags plus `-DHAVE_LEVELZERO=1`. The
  database is a product of the CMake configure inside a `levelzero` native build
  (`bash tools/agent-workflow/native_build.sh levelzero <tag>`), written once
  per configure: the one on disk was configured before the chip required MLIR
  (its `CMakeCache.txt` records `HAVE_MLIR=OFF`), while the generator already
  requires it (`libnd4j.mlir=ON` in the `levelzero` Maven profile, and
  `BuildLevelZero.cmake` aborts the configure without `HAVE_MLIR`). The next
  `native_build.sh levelzero` regenerates it with the flag. (6)
  A tier states `fp64` as an all-or-nothing claim, so a device that reports
  hardware binary64 but less workgroup memory or workgroup size than Xe-HPC's
  claims classifies into Xe-HPG and computes DOUBLE through the legalization
  although it could hold binary64. None of the three families above is in that
  position (the Xe-HPC tier claims the 128 KiB its driver family documents); a
  device that is would need its own tier, never a per-device exception.

**November 7, 2026 (no-build/no-test/no-git-write worker, this session): Level
Zero is a chip, not a helper.** Before this session, Level Zero was wired as a
*helper* (`HELPERS_levelzero` in `Options.cmake`, `setup_levelzero()` gated on
`HELPERS_levelzero STREQUAL "ON"` in `Dependencies.cmake`, `HAVE_LEVELZERO=1`
defined by `MainBuildFlow.cmake`), requestable on the `cpu` or `cuda` chip via
`--helpers onednn,levelzero` / `-Dlibnd4j.helpers=...,levelzero`. That
contradicted the project's own taxonomy: a **chip** (`-Dlibnd4j.chip=...`) is
"something with replay" — the Triton/DSP execution engine paired with a device
backend (`cpu`, `cuda`, `vulkan`, `tpu`, `hexagon`, and now `levelzero`) —
while a **helper** (`onednn` on `cpu`, `cudnn` on `cuda`) is a compiled-in,
runtime-selectable dispatch backend for ops *within* an already-chosen chip.
Level Zero is not a dispatch helper for an existing chip; it is its own
device target with its own replay primitives (`graph/levelzero/`:
`LevelZeroDeviceProfile`, `LevelZeroReplayHandle`, `LevelZeroKernelProducer`,
`LevelZeroOpLowerings`'s KERNEL-flavor SPIR-V lowering), so it is now wired
exactly parallel to `vulkan`, with one architectural difference documented
below.

*What changed.* `SD_LEVEL_ZERO` (the flag name two pre-existing references —
`Dependencies.cmake`'s Triton `GPU_EMITTER` consumer-kind dispatch and
`TritonTargetDispatch.cpp` — already used) is now a real `option()` in
`Options.cmake`, set by a new `levelzero` profile in `libnd4j/pom.xml`
(property-activated by `-Dlibnd4j.levelzero`, same mechanism as the existing
`vulkan`/`cuda`/`tpu`/`hexagon` profiles) and `nd4j-backend-impls/pom.xml`
(Maven profile id `levelzero`, `-P`-activated, module list `nd4j-levelzero-
preset`, `nd4j-levelzero`, `nd4j-levelzero-platform`, `nd4j-cpu-backend-
common`). `HELPERS_levelzero` is gone: `Options.cmake` now raises
`FATAL_ERROR` if anyone still passes it, naming `-Dlibnd4j.chip=levelzero`
as the replacement. `setup_levelzero()` (`Dependencies.cmake`) now early-
returns unless `SD_LEVEL_ZERO` is set (previously gated on
`HELPERS_levelzero`); it still sets `HAVE_LEVELZERO=1` and auto-fetches the
Level Zero loader headers the same fail-closed way.

*The one architectural difference from Vulkan: Level Zero is a CPU-family
specialization, not a device-only chip.* Vulkan is fully device-only — no
host array/execution/legacy tree of its own, `SD_VULKAN` is mutually
exclusive with every other primary backend in
`sd_validate_primary_backend_selection()` (`Options.cmake`), and its CMake
profile disables host BLAS/oneDNN/MKL-VML/ARMCompute/MPS/MLX entirely. Level
Zero has no `array/levelzero`, `execution/levelzero`, or `legacy/levelzero`
device tree at all — only the four `graph/levelzero/` replay/kernel files
above — so modeling it as fully device-only would leave it with no host
control plane to run on. Instead it follows the pre-existing `SD_AURORA`
precedent (`buildnativeoperations.sh`'s `-DSD_CPU=ON -DSD_AURORA=ON`): it
builds as `-DSD_CPU=ON -DSD_LEVEL_ZERO=ON`, reusing the entire CPU chip's
host control plane (NativeOps ABI, DataBuffer, OpenBLAS, oneDNN, the x86
dispatch tree) and the CUDA chip's GPU_EMITTER Triton consumer kind (not
Vulkan's MLIR/SPIR-V path — Level Zero's own KERNEL-flavor SPIR-V lowering in
`LevelZeroOpLowerings.cpp` is unrelated to that MLIR path and unaffected).
Consequently `SD_LEVEL_ZERO` was deliberately left OUT of
`sd_validate_primary_backend_selection()`'s mutual-exclusivity list (it would
otherwise reject the `SD_CPU=ON, SD_LEVEL_ZERO=ON` combination this build
depends on) — the same treatment `SD_AURORA` already gets. `MainBuildFlow.cmake`
now excludes `graph/levelzero/*.cpp` from `GRAPH_SOURCES` on every chip except
`SD_LEVEL_ZERO` (previously these files had no CMake-level exclusion at all,
relying solely on this file's own `#if defined(SD_CUDA) || defined(SD_VULKAN)`
/ `#if HAVE_LEVELZERO` preprocessor guards to compile to empty translation
units on backends that don't want them); the preprocessor guards are
unchanged and still provide the same protection as a second line of defense.

*Host op implementations: same answer as CPU, by construction.* Because
Level Zero reuses the CPU chip's entire host/eager op tree rather than
authoring its own, its host-side op implementations are the CPU backend's —
there was nothing new to decide here, in contrast to Vulkan which has its own
hermetic device tree and had to answer this question for itself. The
`nd4j-levelzero` Java module mirrors this: `LevelZeroEnvironment`,
`LevelZeroBackend`, `LevelZeroStatisticsProvider`, and `nd4j-levelzero.
properties` are adapted from `nd4j-native`'s `CpuEnvironment`/`CpuBackend`/
`CpuStatisticsProvider`/`nd4j-native.properties` (not from `nd4j-vulkan`'s),
reusing every bindings-agnostic class in `nd4j-cpu-backend-common` (confirmed
by grep: zero `Nd4jCpu` references anywhere in that module) and swapping only
the generated JavaCPP binding (`Nd4jLevelZero` in place of `Nd4jCpu`) and the
stats provider.

*New build command* (mirrors the CPU/CUDA commands in `AGENTS.md`, since
Level Zero reuses the CPU chip's build path rather than Vulkan's):

```bash
/home/agibsonccc/dev-apps/mvn/bin/mvn -Pnative,levelzero -Dlibnd4j.levelzero \
  -Dlibnd4j.triton=ON -Dlibnd4j.buildthreads=12 -Dlibnd4j.log=libnd4j-build.log \
  -pl libnd4j,:nd4j-levelzero-preset,:nd4j-cpu-backend-common,:nd4j-levelzero \
  install -DskipTests 2>&1 | tee levelzero-build-output.log
```

*Verification under this session's no-build constraint.* Every touched
`.cpp`/`.h` file (`LevelZeroOpLowerings.h`, `LevelZeroOpLowerings.cpp` —
comment-only changes) passed `tools/agent-workflow/check_syntax.py --backend
levelzero` (exit 0, no `FAIL` in either run). `bash -n` passed on
`buildnativeoperations.sh` and `tools/agent-workflow/native_build.sh`. No
other `.cpp`/`.h` file was touched this session — the rest of the work
(`.cmake`, `.sh`, `.xml`, `.java`, `.properties` files) is build-system and
Java-module wiring with no native compile step to verify beyond those two
files.

Proposed (October 30, 2026) — the declining-admission truthfulness fix
(`reRegisterLaneTablesAsDeclining`, `kEngineMetal`/`kEngineLevelZero`-symmetric
`registerArtifactExportLane`) is implemented. Section 5
(`LevelZeroDeviceProfile.{h,cpp}`: `measureLevelZeroDevice`/
`levelZeroDeviceProfile`) is implemented. Section 4's disk-cache
coordination landed one real fix this session (below).

**November 6, 2026 (no-build/no-device worker, this session): two bugs fixed
under a strict no-build, no-test, no-Level-Zero-device constraint — verified
only by re-reading the actual code and by
`tools/agent-workflow/check_syntax.py` (every touched TU: PASS on every
backend database that compiles it; `NOT_APPLICABLE`/`NOT_CHECKED` reported
honestly below where no compile-database entry exists for a brand-new file).**

*Double planner-visible registration of `kEngineLevelZero`, fixed.* Section
2's own implementation (above) left `LevelZeroOpLowerings.cpp`'s
`ensureLevelZeroKernelLaneMetadata()` registering the real KERNEL-flavor
admission table (`levelZeroMetadataTables()`) into the SAME planner-visible
registry (`kernelspec::registerLaneTables` -> `RowDispatch.cpp`'s
`laneTableRegistry()`) that `LevelZeroLaneTables.cpp`'s
`ensureLevelZeroLaneTables()` ALSO registers `kEngineLevelZero` into, declining,
borrowed from `kEngineCpuMlir` (Section 1). Both are compiled into every
`HAVE_LEVELZERO` build; `LevelZeroOpLowerings.cpp`'s registration ran eagerly
at static init (`kLevelZeroLaneMetadataRegistered`), `LevelZeroLaneTables.cpp`'s
lazily, the first time anything calls `ensureArtifactExportLanesRegistered()`
(the catalog/export-targets gate). `registerErasedLaneTables`
(`RowDispatch.cpp:2315`) `THROW_EXCEPTION`s the moment a second registration
under an already-registered engine name carries a different `admit`/
`admitRange` function pointer — not a silent "last write wins" as a prior
read-only investigation guessed, a hard crash the first time the gate runs on
a `HAVE_LEVELZERO` build with this TU linked in. This was also, independently,
a premature Section 6 admission flip: `ensureLevelZeroKernelLaneMetadata()`'s
registration was real (non-declining), which Section 6 below says must wait
for a verified producer. Fixed by switching
`ensureLevelZeroKernelLaneMetadata()` (`LevelZeroOpLowerings.cpp`) to
`kernelspec::registerCheckableLaneTables<LevelZeroMetadataLane>` — the
SEPARATE, catalog-gate-only registry (`RowDispatch.h` section 6b) ACL's
`ensureAclLaneMetadata` / NNAPI's `ensureNnapiLaneMetadata`
(`AclLaneMetadata.cpp`/`NnapiLaneMetadata.cpp`) already use for exactly this
"real SDK-free table shape, structurally checkable, but not planner
admission" case. `LevelZeroLaneTables.cpp` is now documented as the SOLE
planner-visible owner of `kEngineLevelZero`, unchanged, still declining,
exactly what Section 6 below says "Today" is. No behavior change for any
other engine or backend.

*Vulkan-only SPIR-V pass-pipeline duplication risk, partially closed.* Of the
four Vulkan-only passes a prior read-only investigation flagged as "missing"
from `LevelZeroKernelProducer::compileAndLoad`
(`createVulkanF64MathExpansionPass`, `createVulkanRankZeroViewOffsetPass`,
`VulkanRuntimeStoragePass`, `createVulkanAttachSPIRVEntryPointABIPass`),
re-reading each pass's own body and doc comment (not assuming the
investigation's framing) found two are genuinely flavor-agnostic and two are
genuinely SHADER-only:
- `createVulkanRankZeroViewOffsetPass` fixes a generic MLIR `MemRefType` ->
  SPIR-V conversion defect (confirmed zero Vulkan API calls in its body) that
  both flavors route through identically via `addGpuToSpirvPasses`. Extracted
  verbatim (same class body, renamed, moved) into the new shared
  `graph/kernelspec/SpirvPassPipeline.{h,cpp}` as
  `kernelspec::createSpirvRankZeroViewOffsetPass()`; both
  `VulkanPipelineCache::mlirToSpirvFromCaps` and
  `LevelZeroKernelProducer::compileAndLoad` now call this one shared function
  at the same relative pipeline position (immediately before
  `addGpuOutliningPasses`) instead of Vulkan owning a private copy.
- `createVulkanAttachSPIRVEntryPointABIPass` genuinely needs one
  flavor-parameterized decision, not a shared body: SHADER derives a real
  compile-time workgroup size and a per-argument `InterfaceVarABIAttr` from
  the outlined `gpu.launch_func`; KERNEL needs neither
  (`SpirvFlavor.h`'s `spirvFlavorNeedsInterfaceVarAbi`/
  `spirvFlavorWorkgroupSizeIsCompileTimeConstant`, both already declared and
  documented in a prior session but never called from anywhere before this
  one) and only stamps an empty-workgroup-size `EntryPointABI` attribute so
  `GPUToSPIRVPass`'s mandatory `GPUFuncOpConversion` lookup succeeds. Moved
  into the same shared file as one dispatcher,
  `kernelspec::addSpirvEntryPointAbiPass(passes, flavor)`: the SHADER branch
  is the unchanged, relocated pass body (`SpirvShaderEntryPointAbiPass`,
  byte-for-byte the same logic as the pre-extraction
  `VulkanAttachSPIRVEntryPointABIPass`); the KERNEL branch is a new, minimal
  `SpirvKernelEntryPointAbiPass`. Both producers now call
  `kernelspec::addSpirvEntryPointAbiPass` immediately after
  `addGpuOutliningPasses`, the same relative position Vulkan already used.
- `createVulkanF64MathExpansionPass` was NOT ported. Its own doc comment
  (`VulkanF64Math.cpp`) states the gap it patches is specific to
  GLSL.std.450 (Vulkan's SHADER extended instruction set): no 64-bit form of
  Exp/Log/Pow/Sin/Cos/Tanh/Cosh/Atan, and no pattern at all for
  `math.erf`/`math.erfc`/`math.trunc` — the same comment names `CLErf`
  (OpenCL's extended-instruction erf) as existing but "rejected for a Shader
  target," i.e. available precisely for the Kernel capability KERNEL
  declares. This is reasoned from the pass's own stated rationale, not
  verified by compiling a KERNEL-flavor module with a math op through
  `MathToSPIRV` on real hardware — flagged as the one pass decision in this
  session most likely to need revisiting once a build+device session can
  check it. **Superseded November 19, 2026 (ADR-0184, `h-device-legalize`) for
  a target environment without Float64:** a tier without hardware binary64 has
  no 64-bit math at all, so `compileAndLoad` runs this pass there, ahead of the
  shared soft binary64 pass that then computes every f64 value exactly
  (`FP64_SOFT_EXACT`, see the FP64 entry in the Status above), and
  `VulkanF64Math.cpp` is compiled by this chip for that reason. A tier with
  hardware binary64 still runs neither.
- `VulkanRuntimeStoragePass` was NOT ported, and is confirmed, not guessed,
  SHADER-only: it is gated on `physicalInterface`
  (`(*moduleOp)->hasAttr("nd4j.buffer_device_address")`), and
  `SpirvTargetProfile.h`'s own `physicalStorageBufferAddresses` field
  comment states plainly: "SHADER only... KERNEL ignores this field --
  Kernel-flavor buffer pointers are always CrossWorkgroup/Physical, chosen by
  GPUToSPIRVPass's own memory-space map, never a profile decision." Every
  occurrence of the `nd4j.buffer_device_address` attribute string is confined
  to `VulkanPipelineCache.cpp`; Level Zero's own MLIR carrier/lowering never
  emits it, so `physicalInterface` is always false for a KERNEL-flavor
  module regardless.

`createVulkanOpLoweringPass` (Stage 1, op-specific) and the Vulkan-only
descriptor-set/push-constant ABI extraction that runs AFTER
`mlirToSpirvFromCaps`'s own `pm.run()` (NoContraction annotation,
`GlobalVariableOp` descriptor-binding walk, push-constant block-size check)
were correctly left untouched: the former already has a KERNEL-flavor
analog (`createLevelZeroOpLoweringPass`), the latter is Vulkan descriptor/
push-constant ABI Level Zero's kernel-argument calling convention has no
analog for at all. `zeModuleCreate`/`zeKernelCreate` wiring (this ADR's own
Section 3 below, and `LevelZeroKernelProducer::compileAndLoad`'s existing
body) and the Section 6 admission flip remain exactly as the recovery
passes below left them — neither was touched, both still require a real
build and a Level Zero device to verify before changing.

**October 30, 2026 (second recovery pass, level-zero-2 worker): Section 2's
lane + tables are now implemented**, not design-only. `graph/kernelspec/
SpirvSimtLane.h` holds `template <SpirvFlavor Flavor> class SpirvSimtLane`
(the former concrete `VulkanSimtLane`, now templated on flavor, Flavor
consulted only through `kernelspec::spirvLaneTableTraits()` and the lane's
own `kContractVectorWidth`/`contractVectorWidth()`, never read inside a
statement body). `graph/vulkan/VulkanOpLowerings.cpp` now reduces to `using
VulkanSimtLane = kernelspec::SpirvSimtLane<SpirvFlavor::SHADER>;` with
byte-identical SPIR-V output for Vulkan (confirmed: no statement body
changed, only the surrounding class/function templates gained a deduced or
explicit `Lane`/`Flavor` parameter). `graph/levelzero/LevelZeroOpLowerings.{h,cpp}`
(new) instantiate the same shared statements over `LevelZeroSimtLane =
kernelspec::SpirvSimtLane<SpirvFlavor::KERNEL>` and expand the SAME
`SD_VULKAN_EXPR_TRANSLATIONS`/`SD_VULKAN_TENSOR_TRANSLATIONS` macros
(`VulkanLaneMetadata.h`) Vulkan expands for SHADER — not a per-backend op
list, per this ADR's own requirement. `VulkanLaneMetadata.h`'s former
concrete `VulkanMetadataLane` is now `template <SpirvFlavor Flavor> class
SpirvMetadataLane`, with `VulkanMetadataLane = SpirvMetadataLane<SHADER>`
kept as the Vulkan alias and `LevelZeroOpLowerings.cpp` instantiating
`SpirvMetadataLane<KERNEL>` directly; its `probeEmission` (under
`HAVE_MLIR`) delegates to `kernelspec::spirvKernelLaneFor<Flavor>()`, which
each flavor's own `.cpp` specializes (`spirvKernelLaneFor<SHADER>` ->
`vulkanKernelLane()`, `spirvKernelLaneFor<KERNEL>` -> `levelZeroKernelLane()`).
`VulkanOpLowerings.h`/`.cpp`'s pure carrier-serialization declarations
(`vulkanCarrierDescriptor`/`vulkanEncodeSlotDescriptor`/
`vulkanRowDispatchCarrier`/`vulkanStorageElementType`, confirmed zero Vulkan
API calls) are now guarded on `HAVE_VULKAN || HAVE_LEVELZERO` instead of
`HAVE_VULKAN` alone, so Level Zero's own producer calls them directly
instead of a parallel copy; the Vulkan-specific admission-table
registration immediately after them (`vulkanMetadataTables`/
`ensureVulkanKernelLaneMetadata`, `kEngineVulkan`) stays strictly
`HAVE_VULKAN`-gated, unchanged.

A `graph/levelzero/LevelZeroRowSchedule.h` mirroring `VulkanRowSchedule.h`'s
thin wrapper was drafted and then deleted: `SpirvSimtLane<Flavor>::beginKernel`
(`SpirvSimtLane.h`) already calls ONE schedule function for both flavors, so a
second, Level-Zero-only wrapper would have been dead weight, not a missing
seam. The real gap it exposed instead: that one call used to read
`vulkanStageSchedule` (`graph/vulkan/VulkanRowSchedule.h`) unqualified —
reachable only because every TU that actually compiled it today (Vulkan's
own `VulkanOpLowerings.cpp`/`VulkanSegmentRecorder.cpp`/
`NativeDynamicShapePlan.cpp`) happens to `#include` that Vulkan header
directly before pulling in `SpirvSimtLane.h` transitively, tolerated as a
`-fpermissive` point-of-instantiation lookup rather than resolved at the
template's own definition point. A Level Zero TU has no reason to include a
`graph/vulkan` header and would have failed to resolve the same call once
`HAVE_LEVELZERO` actually turns the body on. Fixed first by moving the limits onto the lane itself, then superseded the
same session (October 30, 2026, level-zero-2 worker, coordinator's 2nd
review): the per-lane `SpirvSimtLane<Flavor>::scheduleLimits(...)` static
method this paragraph used to describe was removed entirely. One
non-member builder, `kernelspec::spirvDeviceScheduleLimits(const
DeviceProfile&)` (`StageSchedule.h`), now returns the
`kernelspec::ScheduleLimits` every SPIR-V SIMT flavor shares, built from
the same three literals (`kSpirvPortableMaxGroupCount=65535`,
`kSpirvRowPreferredWorkgroupSize=256`,
`kSpirvRowScratchBytesPerInvocation=32`), each now defined exactly once
instead of living on the lane, plus one new device-queried field,
`DeviceProfile::maxGroupCountX` (`DeviceProfile.h`, `LongType`, 0 = not
queried): 0 still falls back to the spec-guaranteed minimum, but a real
queried value now always wins. `beginKernel` (`SpirvSimtLane.h:319`) calls
`kernelspec::stageSchedule(stage.rows, stage.lanes,
spirvDeviceScheduleLimits(device_))` directly — a plain kernelspec call,
resolved at the template's own definition point, no `-fpermissive` lookup
gap, no `graph/vulkan` include needed by a Level Zero TU.
`VulkanRowSchedule.h`'s `vulkanScheduleLimits` (two overloads — one takes a
`DeviceProfile` directly, one synthesizes one from a bare
`maxWorkgroupSize` for `vulkanRowSchedule`/`vulkanOrderedRowSchedule`'s
existing no-device callers) and `vulkanStageSchedule` (now `(rows, lanes,
const DeviceProfile&)` instead of a bare `int64_t maxWorkgroupSize`; both
call sites in `VulkanSegmentRecorder.cpp` updated) delegate to the same
shared builder — no local literal left in either file.
`VulkanDeviceContext.cpp`'s `vulkanDeviceProfile` wires the new field from
the already-queried `caps.maxComputeWorkGroupCount[0]`
(`VkPhysicalDeviceLimits`), matching the fallback
`LevelZeroReplayHandle::recordSlotProgram` already uses when its own
device-queried `maxGroupCountX_`/`maxTotalGroupSize_` (the REPLAY side's
real `kernelspec::ScheduleLimits` construction, `LevelZeroReplayHandle.cpp:
127-131, 439-445` — a separate, already-real `zeDeviceGetComputeProperties`
call the replay handle makes at construction time, untouched by any of
this) are unavailable.

October 31, 2026 (level-zero-3 worker): the "future change" this paragraph
used to defer is now done, on the `DeviceProfile` side of the same
mechanism. `LevelZeroDeviceProfile.cpp`'s
`deviceProfileFromLevelZeroProperties` — the pure half of
`measureLevelZeroDevice`, called with the `ze_device_compute_properties_t`
`zeDeviceGetComputeProperties` already queried for `maxWorkgroupSize`
(`maxTotalGroupSize`, unchanged) — now also wires
`device_profile.maxGroupCountX` from that same already-queried struct's
own `maxGroupCountX` field, mirroring `vulkanDeviceProfile` exactly; no
second Level Zero property query was added.
The identical class of bug recurred one level up: `SpirvSimtLane.h`'s
(non-template) node-precision scope class used a `VulkanNodeTypes` type and
`vulkanNodeTypesOf`/`vulkanApplyNodeTypes`/`vulkanScopedNodeTypes` helpers
that were (at the time) still defined only in `VulkanLaneMetadata.h`, after
the point where that same header `#include`s `SpirvSimtLane.h` — a hard
error for every flavor, not a tolerated warning, since the scope class is
not a template. Fixed the same way: `kernelspec::SpirvNodeTypes` plus
`spirvNodeTypesOf`/`spirvApplyNodeTypes`/`spirvScopedNodeTypes` now live on
`kernelspec::SpirvLaneTypeState` (`SpirvLaneTypeState.h`), the scope class
itself renamed `SpirvNodeScope`, and `VulkanLaneMetadata.h` keeps its
Vulkan-named `vulkanNodeTypesOf`/etc. only as one-line delegating aliases —
no second definition anywhere.

October 30, 2026 (level-zero-2 worker, coordinator's 3rd review): a
separate, pre-existing bug in the same transitive-include-luck family was
found and fixed, then audited across the board. `SpirvSimtLane.h:998`'s
`mlir::verify`/`failed` calls compiled only because Vulkan's own TUs
(`VulkanOpLowerings.cpp`/`VulkanSegmentRecorder.cpp`/
`NativeDynamicShapePlan.cpp`) happen to `#include` a header that
transitively pulls in `mlir/IR/Verifier.h`/`mlir/Support/LogicalResult.h`
before reaching this one — the identical shape as the `vulkanStageSchedule`
bug above, one symbol instead of one function, and equally unresolvable
from a pure Level Zero TU. Fixed by auditing every `mlir::`/`llvm::` symbol
the five kernelspec SPIR-V headers use against each header's own
`#include` list and adding what was missing directly, so each header
resolves its own symbols without relying on another flavor's transitive
includes: `SpirvSimtLane.h` (`mlir/IR/Block.h`, `mlir/IR/BuiltinOps.h`,
`mlir/IR/Location.h`, `mlir/IR/MLIRContext.h`, `mlir/IR/OwningOpRef.h`,
`mlir/IR/SymbolTable.h`, `mlir/IR/Value.h`, `mlir/IR/ValueRange.h`,
`mlir/IR/Verifier.h`, `mlir/Support/LogicalResult.h`, `llvm/ADT/ArrayRef.h`,
`llvm/ADT/SmallVector.h`, `llvm/Support/Casting.h`), `SpirvExprLane.h`
(`mlir/IR/Location.h`, `mlir/IR/Value.h`, `llvm/Support/Casting.h`),
`SpirvSimtPrimitives.h` (`mlir/IR/Block.h`, `mlir/IR/BuiltinAttributes.h`,
`mlir/IR/Location.h`, `mlir/IR/Value.h`, `mlir/IR/ValueRange.h`,
`llvm/Support/Casting.h`), `SpirvNumericPrimitives.h` (`mlir/IR/Value.h`,
`mlir/IR/ValueRange.h`, `llvm/ADT/ArrayRef.h`, `llvm/ADT/SmallVector.h`,
alongside its pre-existing `llvm/Support/Casting.h`/`mlir/IR/Location.h`).
`SpirvLaneTypeState.h` was audited too and confirmed to use zero `mlir::`/
`llvm::` symbols, matching its own doc comment's claim to be pure C++ — no
change needed there. Every added path was verified to exist under the
pinned LLVM install
(`libnd4j/blasbuild/cpu/triton_cpu_llvm_install/include/...`) before being
added, not guessed.

**Superseded in part by the November 6, 2026 status entry above:** a later
worker added `LevelZeroKernelProducer.cpp`/`.h`, which already calls
`zeModuleCreate`/`zeKernelCreate` directly (not through
`LevelZeroReplayHandle::putProgramKernel` as this paragraph and Section 3
below describe) and already runs a KERNEL-flavor pass pipeline through
`addGpuOutliningPasses`/`addGpuToSpirvPasses`/`addSpirvAbiPasses` -- so the
"not yet extracted into a flavor-parameterized shared function" claim below
is no longer accurate for `createVulkanRankZeroViewOffsetPass` and
`createVulkanAttachSPIRVEntryPointABIPass` specifically (now shared, see
above); it remains accurate for `VulkanRuntimeStoragePass` (reasoned
SHADER-only, not ported, see above; `createVulkanF64MathExpansionPass` is now
run for a target environment without Float64, see the FP64 entry in the
Status) and
for the `LevelZeroReplayHandle`-shaped wiring this paragraph originally
described, which this session did not touch. Left verbatim below as the
historical record of that worker's own scope decision.

**What this does NOT yet do, and why (file:line evidence, same scope
boundary the first recovery pass documented below and did not cross):**
Section 3's `zeModuleCreate`/`zeKernelCreate` wiring into
`LevelZeroReplayHandle.cpp`'s `recordSlotProgram` miss branch
(`LevelZeroReplayHandle.cpp:473-479, 693-712`) has not been implemented, because
it depends on Section 2's emission lane actually having somewhere to lower
its MLIR module *to* SPIR-V words first — and that lowering pipeline
(`VulkanPipelineCache::mlirToSpirvFromCaps`, `VulkanPipelineCache.cpp:
1735-2090`) is Vulkan-SHADER-specific pass infrastructure
(`createVulkanOpLoweringPass`, `createVulkanF64MathExpansionPass`,
`createVulkanRankZeroViewOffsetPass`, `VulkanRuntimeStoragePass`,
`createVulkanAttachSPIRVEntryPointABIPass`), not yet extracted into a
flavor-parameterized shared function or given a KERNEL-flavor sibling. That
extraction is new pass-pipeline engineering (not a mechanical template
parameterization like Section 2's lane was), and this worker has no native
build permitted under its task rules and no Level Zero device on this
machine to validate a single generated SPIR-V module against — the exact
blocker the first recovery pass's own Status entry already named for the
whole producer. Writing the `zeModuleCreate` call site without a verified
lowering behind it would ship unverified SPIR-V, the precise truthfulness
bug this ADR's Section 1 exists to fix one layer up. Section 6's admission
flip (`LevelZeroLaneTables.cpp`'s `ensureLevelZeroLaneTables()` ->
`registerLaneTables<LevelZeroSimtLane>`) is correspondingly NOT done either:
flipping it before Section 3 is real would violate ADR-0141's admission ==
build rule and regress `KernelLaneCoverageTest`'s declining-admission
assertion. The rest of Section 4 (disk-cache rename/wiring) also remains
pending Section 3. Budget a build+device-capable session for Sections 3 and
6, same recommendation as before.

A second worker (level-zero, October 30, 2026 recovery pass) assessed
actually writing that emission lane this session: `VulkanSimtLane`
(`graph/vulkan/VulkanOpLowerings.cpp:336-2009`, ~1700 lines),
`VulkanLaneMetadata.h` (416 lines) and the MLIR→SPIR-V pass pipeline in
`VulkanPipelineCache::mlirToSpirvFromCaps`
(`graph/vulkan/VulkanPipelineCache.cpp:1735-2090`, ~350 lines, inside a
2267-line file) contain zero raw Vulkan-API calls — confirmed by grep — so a
`KERNEL`-flavor port is mechanically reachable in principle. But porting
~2500 lines of MLIR/SPIR-V generation with no compiler available to this
session (no build permitted under this task's rules) and no Level Zero
device/driver on this machine to validate a single generated module against
means every line would ship unverified. Because this ADR's own admission ==
build rule (ADR-0141) means a lane admits exactly what it can emit, flipping
admission to real on top of an unverified emission lane would recreate —
one layer deeper — the exact truthfulness bug Section 1 exists to fix:
claiming a working producer that may silently emit wrong SPIR-V. The worker
chose not to do that, left admission declining (Section 1's already-verified
state, unchanged), and instead completed and verified Section 5 end-to-end
and the real Section 4 fix below. This is a deliberate scope decision, not
an oversight: the next implementation pass should budget for either a real
build/compute-sanitizer loop against emitted SPIR-V (spirv-val at minimum)
or a second multi-turn session with room to port and syntax-check the
emission lane in reviewable slices, not a single pass.

Proposed by: levelzero-producer-worker (lane-sharing campaign, ADR-0141/0154)

Discussed with: coordinating lead agent (this session)

## Context

`graph/levelzero/` already carries the consumer half of a Level Zero
backend: `LevelZeroReplayHandle` records central slot programs as Level Zero
Mutable Command List commands (`zeCommandListAppendLaunchKernel`,
`zeCommandListGetNextCommandIdExp`, `zeCommandListUpdateMutableCommandsExp`),
and `LevelZeroLaneTables.cpp` re-registers the CPU-MLIR lane's compiler-
independent admission tables under the `kEngineLevelZero` engine name so
admission answers consistently. What has never existed in this tree is the
**producer** half: anything that turns an admitted central program into a
`ze_kernel_handle_t` and calls `LevelZeroReplayHandle::putProgramKernel()`.
Every commit that reaches a Level Zero stage fails transactionally with
`"levelzero_no_kernel_producer"` (`LevelZeroReplayHandle.cpp:469-479,
691-712`) — by design, not a latent bug.

A September-October 2026 audit (lane-admission worker, cross-referenced in
this session) found a second, more subtle problem: because
`LevelZeroLaneTables.cpp`'s re-registration copied CPU-MLIR's *entire*
`RegisteredLaneTables` entry verbatim — including `admit`/`admitRange`,
which are bound to CPU-MLIR's own concrete (anonymous-namespace-local) Lane
instance — admission under the `"levelzero"` engine name actually answered
with "can CPU-MLIR's own compiled Lane build this row", which is true of
CPU-MLIR and irrelevant to Level Zero. The coverage/catalog gate therefore
reported Level Zero (and, by the same construction, Metal) as *admitting*
rows neither engine has any emitter for. That truthfulness gap is fixed by
this session's `reRegisterLaneTablesAsDeclining()` (see "Declining
admission" below); this ADR's remaining sections are the design for the real
producer that eventually replaces the decline.

Separately, three refactors already landed a shared SPIR-V-producer layer
that Vulkan uses today and this ADR's producer reuses directly, not a
parallel copy:

- `graph/kernelspec/SpirvLaneTypeState.h` — the per-invocation type-state
  struct (`SpirvLaneTypeState`), moved out of Vulkan-only code.
- `graph/kernelspec/SpirvNumericPrimitives.h` — every numeric/transcendental
  MLIR-emission primitive (`convertFloat`, `selectIeeeBits`, `emitLogAccurate`,
  `emitPow`, `emitFmodExact`, `kernelExprStorageType`, `VulkanNarrowConversionLane`,
  `spirvSeparatelyRoundedLoc`, ...), none of which calls a Vulkan API or any
  SPIR-V-target-specific op.
- `graph/kernelspec/SpirvExprLane.h` — `SpirvExprLane`/`SpirvExprArgs` and
  every lane-taking `kexpr*` ExprOp statement (`kexprSum`, `kexprCompare`,
  `kexprArithmetic`, `kexprStorageRound`, ...), likewise flavor-neutral MLIR
  arith/math ops over `SpirvLaneTypeState`.

`graph/kernelspec/SpirvTargetProfile.h` and `SpirvFlavor.h` were already
written with a second, Kernel-flavor consumer in mind before this session
started: `SpirvFlavor::KERNEL` (Level Zero) vs `SpirvFlavor::SHADER`
(Vulkan) is documented as selecting Kernel execution model, Physical32/64
addressing, `CrossWorkgroup` storage class and `ClientAPI::OpenCL` —
"exactly what `zeModuleCreate(ZE_MODULE_FORMAT_IL_SPIRV)` consumes," per that
header's own doc comment — and `buildSpirvTargetEnv()` is already
flavor-generic. `DeviceProfile.h:366-371`'s `unmetClaim()` doc comment
likewise already names Level Zero's device measurement as the second
intended caller of the mechanism Hexagon's `unmetCanonicalClaim` originated.
This ADR connects those three already-shared pieces into one producer; it
introduces no new shared-layer design.

## Decision

### 1. Declining admission (implemented this session)

`graph/kernelspec/LaneReRegistration.h`/`.cpp` gained
`reRegisterLaneTablesAsDeclining(source, target, traitOverride)`: identical
to the existing `reRegisterLaneTablesAs`, except the copied entry's `admit`
and `admitRange` are overridden to a shared, stateless pair
(`decliningAdmit`/`decliningAdmitRange`, `LaneReRegistration.cpp`) that reads
`entry.engine` at call time and returns `"no <engine> kernel producer exists
yet (admission borrows its source lane's compiler-independent tables, but
emission is not wired until a real producer registers)"`. `probeRowEmission`
(`EmissionProbe.h`) is never reached, since `admit` declines first.

`graph/levelzero/LevelZeroLaneTables.cpp`'s `ensureLevelZeroLaneTables()` now
calls this instead of the hand-rolled `findLaneTables`/
`registerErasedLaneTables` pair, with a `levelZeroLaneTraits` override
(CPU-MLIR's base traits with `foldOrder = LaneFoldOrder::DEVICE_BLOCK`, since
a future Level Zero GPU lane must fold REDUCE in device-block order, not
CPU's host thread-range chunking — inert today, since `decliningAdmit` short-
circuits before any trait-dependent predicate runs). It also now calls
`registerArtifactExportLane(kEngineLevelZero, &ensureLevelZeroLaneTables)`,
the same shape as Hexagon's and Metal's, so the coverage/catalog gate and
`getPlanSegmentsSummaryJson`'s `exportTargets` enumerate Level Zero as
"registered, declining" rather than either a false admit or an unknown
engine. `kEngineLevelZero` already existed in `KernelExprEmitter.h`; the
Metal half of this same fix added the previously-missing `kEngineMetal`.

### 2. MLIR -> SPIR-V KERNEL flavor, via the shared lane (IMPLEMENTED October 30, 2026)

Implemented as designed below, with one refinement: rather than a second,
hand-written `LevelZeroSimtLane` class structurally parallel to
`VulkanSimtLane`, `VulkanSimtLane` itself became
`kernelspec::SpirvSimtLane<SpirvFlavor>` (moved to `graph/kernelspec/
SpirvSimtLane.h`, templated on flavor) and `LevelZeroSimtLane` is simply
`SpirvSimtLane<SpirvFlavor::KERNEL>` — the same class template Vulkan
instantiates with `SHADER`, not a parallel copy of it. This is a stricter
reading of "reusing, unmodified" below: not just the free statement
functions, but the lane class itself, is one definition shared by both
flavors. `graph/levelzero/LevelZeroOpLowerings.cpp` (new) builds
`LevelZeroSimtLane`'s `ExprLaneTable`/`TensorLaneTable` from the identical
`SD_VULKAN_EXPR_TRANSLATIONS`/`SD_VULKAN_TENSOR_TRANSLATIONS` macro
expansion `VulkanOpLowerings.cpp` uses for `VulkanSimtLane`, and registers
the admission-only half (`SpirvMetadataLane<KERNEL>`,
`ensureLevelZeroKernelLaneMetadata()`) the same way Vulkan's
`ensureVulkanKernelLaneMetadata()` does for `SHADER` — pure C++, available
with or without `HAVE_MLIR`. The original design text (reuse list,
unchanged) follows for the record:

The producer needs exactly one new concrete Lane type,
`LevelZeroSimtLane`, living in a new `graph/levelzero/LevelZeroOpLowerings.cpp`
— structurally parallel to `graph/vulkan/VulkanOpLowerings.cpp`'s
`VulkanSimtLane`, and reusing, unmodified:

- `kernelspec::SpirvExprLane` + every `kexpr*` ExprOp statement
  (`SpirvExprLane.h`);
- `kernelspec::SpirvNumericPrimitives.h`'s transcendental/conversion/rounding
  primitives;
- `kernelspec::SpirvSimtPrimitives.h`'s `RowKernelContext`,
  `spirvCreateGpuLaunch`, `spirvIdxConst`, `spirvRowScratch` (already shared
  since the B1/C1 lane-sharing passes, used by Vulkan's `VulkanSimtLane`
  today).

The only Level-Zero-specific code `LevelZeroSimtLane` and its surrounding
admission/dispatch half need to add:

- Building `SpirvTargetProfile{.flavor = SpirvFlavor::KERNEL, ...}` instead
  of Vulkan's `SHADER` profile, with `use64BitKernelAddress = true` for every
  real Level Zero device this codebase targets (per `SpirvTargetProfile.h`'s
  own doc comment).
- Its own `LaneTableTraits`/admission predicates (what dtype/op combinations
  it admits) — likely closely mirroring Vulkan's, since both consume the
  same emission primitives, but a real (non-borrowed) admission nonetheless.
- The MLIR module -> SPIR-V binary serialize step. `mlir::spirv::serialize()`
  is flavor-generic (confirmed by this session's CPU/CUDA `libMLIR.so` link
  audit: every backend already links the MLIR SPIR-V symbols it needs); no
  new serialization code should be required, only a new call site.

This is a substantial lowering lane — comparable in scope to the
admission/dispatch half of `VulkanOpLowerings.cpp` — not a thin wrapper. Its
size is why it is scoped as a separate ADR section and a separate
implementation pass rather than folded into the C1-C3 lane-sharing cleanup
that produced the shared headers it depends on.

(October 30, 2026: the lane/table half above landed as described, see this
section's new heading. The MLIR module -> SPIR-V binary serialize step
below -- correctly identified as flavor-generic -- still has no KERNEL-
flavor caller: that caller is the pass pipeline Section 3 depends on, still
design-only.)

### 3. zeModuleCreate(IL_SPIRV) -> LevelZeroReplayHandle (design)

The consumption seam already exists, fully documented, unchanged by this
ADR: `LevelZeroReplayHandle::putProgramKernel(programId, stageIndex,
ze_kernel_handle_t)` (`LevelZeroReplayHandle.h:229`) is the producer surface
— "the L0 analog of Hexagon's `FusedKernelAbi` lowering, owning kernel
creation (`zeKernelCreate`) and its lifetime," per its own doc comment. The
producer's obligation, per admitted `(programId, stageIndex)`:

1. Serialize the stage's MLIR module to SPIR-V words
   (`mlir::spirv::serialize`).
2. `zeModuleCreate(context, device, &ze_module_desc_t{.format =
   ZE_MODULE_FORMAT_IL_SPIRV, .pInputModule = spirv.data(), .inputSize =
   spirv.size()}, &module, nullptr)`.
3. `zeKernelCreate(module, &ze_kernel_desc_t{.pKernelName = ...}, &kernel)`.
4. `handle->putProgramKernel(programId, stageIndex, kernel)`.

Workgroup size needs no new wiring: `SpirvFlavor.h` already documents that
KERNEL-flavor modules leave workgroup size dynamic for the runtime
(`zeKernelSetGroupSize`), "already called at commit time in
`LevelZeroReplayHandle::commitPendingCommands`" — confirmed, that call site
already exists. The producer supplies only the kernel handle.

`ze_module_handle_t`/`ze_kernel_handle_t` lifetime: `programKernelCache_`
(`LevelZeroReplayHandle.h:396`) only *borrows* the kernel for command-list
appends and never destroys it (per its own doc comment) — the producer that
creates a module/kernel owns destroying it, symmetric with
`MetalPipelineLowering.cpp`'s `__bridge_retained`/`__bridge_released`
ownership of its own `id<MTLComputePipelineState>` cache.

### 4. ArtifactIdentity / disk-cache keying (design, coordination required)

`graph/kernelspec/ArtifactIdentity.h` is already engine-agnostic: no header
change is needed to key a Level Zero artifact. The producer supplies its own
`ArtifactAbi{cacheAbi, adapterAbi}` constants (naming its SPIR-V binary
format version and `ze_kernel_handle_t` adapter ABI), and
`admittedArtifactIdentity()`/`kArtifactIdentityKeys` do the rest
(`cacheAbi`, `adapterAbi`, `engine`, `profileKey`, `startSlot`, `endSlot`,
`shapeKey`, `rows`) unchanged.

**Before writing any `.bin`/`.meta` read/write path**, this producer must
coordinate with the lane-admission worker's shared disk-cache resolver
(parallel work in this same multi-agent session) and extend ADR-0115's
Vulkan SPIR-V/pipeline disk-cache precedent rather than build a second cache
layer. This ADR intentionally stops short of designing the on-disk format;
that is a joint decision, not a Level-Zero-only one.

**Implemented this session (October 30, 2026 recovery pass), confirmed with
lane-admission (not their file, not their region — they confirmed by message
that `VulkanSpirvDiskCache`/`DeviceCapsKey` is unowned and cleared adding the
fix directly)**: `VulkanSpirvDiskCache::DeviceCapsKey` gained a
`kernelspec::SpirvFlavor flavor = SpirvFlavor::SHADER` field
(`VulkanSpirvDiskCache.h`), folded into `feedKeyedContent()`
(`VulkanSpirvDiskCache.cpp`) the same way the pre-existing `int16` field is:
mixed into the hash only when non-default. This closes a real collision the
original Section 4 text did not call out: `computeKey()`/
`computeContentDigest()` hash the *pre-lowering* MLIR text, which is
flavor-neutral (`SHADER` and `KERNEL` diverge only in the `GPUToSPIRV`/ABI
lowering that runs after that text is parsed), so a Vulkan `SHADER` artifact
and a future Level Zero `KERNEL` artifact for the same op/dtype/caps would
otherwise collide on an identical on-disk key while needing different
bytes. Because `SpirvFlavor::SHADER == 0` is the field's default, every
existing Vulkan caller (which never sets it) computes the exact same key it
always did — zero cache invalidation for Vulkan, no `cacheAbi` bump needed.
A future Level Zero producer must set `caps.flavor = SpirvFlavor::KERNEL`
on every `VulkanSpirvDiskCache` call it makes; this is the one disk-cache
change this ADR commits to today. The rename of `VulkanSpirvDiskCache` to an
engine-neutral name, and wiring the Level Zero producer's own
`zeModuleCreate`/`zeKernelCreate` calls through it, remain for the producer
implementation pass (Sections 2-3).

### 5. DeviceProfile from real L0 property queries (design, unverified)

Mirrors Hexagon's `measureHexagonDevice`/`hexagonDeviceProfile`
(`HexagonGraphBackend.cpp:83-181`) exactly — a pattern `DeviceProfile.h`'s
own doc comment on `unmetClaim()` already names Level Zero as the intended
second caller of:

- `measureLevelZeroDevice(ze_device_handle_t, DeviceProfile*)`:
  `zeDeviceGetProperties` for `deviceId`/`acceleratorName`/vendor;
  `zeDeviceGetComputeProperties` for subgroup size, max workgroup size,
  shared-memory size (`DeviceProfile`'s `subgroup`/`workgroup`/`shared`
  fields); `zeDeviceGetModuleProperties` for fp16/fp64/int64/atomics SPIR-V
  capability flags (the `caps`/`float` capability-ABI fields,
  `kCapabilityAbi = "capab-v5"`).
- `levelZeroDeviceProfile(...)`: measure, find the matching canonical entry
  in `artifactExportProfiles(kEngineLevelZero)` by `deviceId`, call
  `DeviceProfile::unmetClaim(measured)` — reusing the one shared comparator,
  never a second hand-written one — and fail closed (decline with a typed
  reason) on any unmet claim or on a device outside the canonical set. It
  never admits with a guessed or synthesized profile.

**Unverified**: there is no Level Zero device/driver on the machine this ADR
was written on. The `ze_api.h` call shapes above are derived from the
vendored headers (`#include <level_zero/ze_api.h>` already compiles under
`HAVE_LEVELZERO` in `LevelZeroReplayHandle.h`) and the Hexagon precedent, not
from a measured run. The exact property -> `DeviceProfile` field mapping
must be confirmed against real hardware during implementation/bring-up.

**Implemented November 18, 2026 (see the Status entry of that date), with one
change to the design above:** a measured device is not matched to a canonical
entry "by `deviceId`" (its PCI id is never a canonical id), it is classified
into the highest canonical capability tier (`levelzero:xe-lp`, `xe-hpg`,
`xe-hpc`) whose claims `DeviceProfile::unmetClaim` finds met, and it fails closed
only when it meets none. `measureLevelZeroDevice` reduces the three property
structs to `LevelZeroReportedFacts`, and `applyLevelZeroDeviceFacts` turns them,
and a tier's guaranteed facts, into one `DeviceProfile` by one definition.

### 6. The admission flip: decline -> real emission (design)

**Confirmed and enforced November 6, 2026 (no-build worker, see the status
entry above):** a later Section-2 worker's implementation had, in fact,
performed this exact flip prematurely and by a different, incomplete path
(`LevelZeroOpLowerings.cpp`'s `ensureLevelZeroKernelLaneMetadata()`
registering `levelZeroMetadataTables` -- the admission-only metadata lane,
not `LevelZeroSimtLane` as planned below -- into the real planner-visible
registry), which also crashed the catalog gate via a registration conflict
with `LevelZeroLaneTables.cpp`'s still-declining registration of the same
engine name. Fixed by demoting that registration to the checkable-only
registry (`registerCheckableLaneTables`); "Today" below is therefore
accurate again as written, not just aspirational.

Today: `ensureLevelZeroLaneTables()` calls `reRegisterLaneTablesAsDeclining`;
`admit`/`admitRange` always decline (Section 1). The producer's registration
replaces this call entirely: it calls
`kernelspec::registerLaneTables<LevelZeroSimtLane>(kEngineLevelZero,
&levelZeroLaneTablesAccessor)` directly — the same primitive
`VulkanOpLowerings.cpp` uses for Vulkan (`RowDispatchTemplates.h:1930`), not
`reRegisterLaneTablesAs`/`...Declining`. Once there is a real concrete Lane
type with real `admit`/`exprPrimitive`/`resolveMapping`, admission is no
longer borrowed, it is genuine. At that point `LevelZeroLaneTables.cpp`'s
`#include <graph/kernelspec/LaneReRegistration.h>` and
`ensureLevelZeroLaneTables()` disappear; `registerArtifactExportLane` stays,
now backed by a real registrar.

### 7. Native FMA policy (not a guess)

Decided in two parts, the same split Vulkan already makes
(`VulkanLaneMetadata.h`'s `vulkanFmaPolicy`):

- **Driver-level default**: whatever contraction behavior the L0 driver
  applies by default. No direct Level Zero analog of Vulkan's
  `VkPhysicalDeviceFloatControlsProperties` has been found in the vendored
  `ze_api.h` — this needs a real driver/SDK check that cannot be done on
  this host.
- **Emission-level control** (the mechanism Vulkan actually relies on): the
  SPIR-V `NoContraction` decoration `kexprSum` (`SpirvExprLane.h`) already
  emits on every `OpFAdd`/`OpFSub`, via `spirvSeparatelyRoundedLoc`,
  independent of the driver's own default. Because the Level Zero producer
  reuses `kexprSum` verbatim, it gets the identical per-op decoration Vulkan
  does. The open question is only whether Level Zero's SPIR-V consumer (a
  different driver stack, same IR format) *honors* `NoContraction`
  identically to every Vulkan ICD tested so far — a real-hardware
  verification step, not an emission gap.

`levelZeroLaneTraits` therefore defaults to `fmaPolicy = SEPARATE`
(inherited unchanged from CPU-MLIR, matching the decoration-governs
reasoning above). The producer may only declare
`NativeFmaPolicy::VENDOR_DECIDES` if bring-up testing on real hardware finds
an L0 driver that silently re-contracts despite `NoContraction` — a fact
this ADR states only once bring-up has actually measured it, never assumed
ahead of that measurement.

## Consequences

- Level Zero and Metal (the companion truthfulness fix, Metal's own ADR to
  follow) no longer report false admission coverage; both are visible to the
  coverage/export-targets gate as "registered, declining."
- The real producer (Sections 2-6) is additive: every type and primitive it
  needs already exists and is already shared with Vulkan. No further
  lane-sharing refactor is required before implementation starts.
- Disk-cache design is explicitly deferred to a joint decision with the
  lane-admission worker's shared-cache resolver, to avoid a second cache
  layer alongside ADR-0115's.
- Every hardware-dependent claim in Sections 5 and 7 is marked unverified
  and must be confirmed during bring-up on real Level Zero hardware before
  this ADR's status changes from Proposed.

## Alternatives Considered

- **A separate, non-shared Level Zero numeric/expression emitter.** Rejected:
  would duplicate ~20 flavor-neutral MLIR-emission primitives the C1-C3
  lane-sharing passes already moved into `SpirvNumericPrimitives.h`/
  `SpirvExprLane.h` specifically so Level Zero would not need to.
- **Keeping the borrowed (non-declining) re-registration until the producer
  lands.** Rejected: this is the truthfulness bug this ADR's Section 1 fixes
  — borrowing CPU-MLIR's real `admit` under Level Zero's name answers a
  question about CPU-MLIR, not Level Zero, and caused the coverage gate to
  report false admission.
- **Guessing `NativeFmaPolicy::VENDOR_DECIDES` now, to be conservative.**
  Rejected: the shared `kexprSum` already gives Level Zero the same explicit
  `NoContraction` control Vulkan has proven bit-exact; declaring
  `VENDOR_DECIDES` without evidence the driver ignores that decoration would
  be a second, inverted truthfulness bug (claiming less capability than the
  mechanism actually provides).
