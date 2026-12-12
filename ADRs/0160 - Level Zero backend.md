# ADR 0160: Lowering backend: Intel Level Zero

## Status

Consolidated 2026-12-11 from the ADRs listed below, then regrouped so that the KernelSpec model is one ADR
and every lowering backend has its own. Each section states the former status of the ADR it came from. The
pre-consolidation originals are in git history at commit aafc8b26e8
(`git show "aafc8b26e8:ADRs/<original file name>"`).

## Consolidated ADRs

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0160 | Level Zero SPIR-V Kernel-Flavor Producer | Proposed October 30, 2026; partly implemented. |
| ADR-0193 | Intel Triton lane on the Level Zero chip | Accepted (2026-11-24). |

## Reading guide

Everything specific to this backend. The model every backend follows is in ADR 0141 ("Decision: the model"): the
backend lowers KernelSpec primitives and owns no op definitions. The first sections are the former ADRs that were
about this backend. The sections titled "parts specific to this backend" hold sub-sections that were filed inside a
general ADR under a heading that names this backend; they are moved verbatim and keep their anchors.

## 1. Level Zero SPIR-V Kernel-Flavor Producer (ADR-0160)

**Former status:** Proposed October 30, 2026; partly implemented. Amended by ADR-0184 for FP64.

Level Zero had a replay consumer in `graph/levelzero/` but no producer, so every commit reaching a
Level Zero stage failed with `levelzero_no_kernel_producer`. Its admission copied CPU-MLIR's `admit`,
so the gate admitted rows no Level Zero emitter serves. The decision is a KERNEL-flavor SPIR-V producer
on the shared layer. Admission stays declining until the producer is verified (admission equals build,
ADR-0141).

### Build wiring: a chip, not a helper

- `SD_LEVEL_ZERO` (the `levelzero` profile) builds as `-DSD_CPU=ON -DSD_LEVEL_ZERO=ON`, like `SD_AURORA`.
- `HELPERS_levelzero` is rejected: `Options.cmake` raises `FATAL_ERROR`.

### Admission and device profiles (Sections 1 and 5)

- `levelZeroLaneAdmission()` (`graph/levelzero/LevelZeroLaneAdmission.{h,cpp}`) is the one owner of
  device enumeration. It registers each admitted tier at the device's driver-list index with
  `registerDeviceProfile(kEngineLevelZero, ..)`; `GraphReplayFactory::capabilities()` reads
  `levelZeroLaneAvailable()`.
- An unavailable device states its reason in `levelZeroDeviceProfileReport()`. Admission compiles no
  probe module, so a driver that accepts SPIR-V without a vendor compiler fails in `compileAndLoad`.
- `LevelZeroLaneTables.cpp` is the sole planner-visible owner of `kEngineLevelZero` and declines
  (Section 1). `registerErasedLaneTables` throws on a conflicting second entry.
- Tiers: `levelzero:xe-lp` and `xe-hpg` lack FP64; `xe-hpc` has it. Each class has a flushing `-ftz` tier
  (`LevelZeroFloatTier`) claiming INF_NAN, not DENORM. A device that may assume no infinity or NaN meets
  no tier.
- Classification is by claims, not PCI id (supersedes Decision 5's match by `deviceId`):
  `levelZeroCanonicalProfile` picks the highest tier whose claims `DeviceProfile::unmetClaim` finds met.
  A device below the lowest tier fails closed, naming the unmet claim.

### FP64 legalization (user ruling: legalize, never decline, never narrow)

- `FP64_SOFT_EXACT` (`registerEngineTypeLegalizations`) computes DOUBLE exactly on tiers without FP64.
  It supersedes `FP64_WIDEST_FLOAT`; `LevelZeroFloat64Narrowing.cpp`, `createLevelZeroFloat64NarrowingPass`
  and `fp64WidestFloatBound` are removed, since they rounded every DOUBLE.
- Without Float64, `compileAndLoad` runs `createVulkanF64MathExpansionPass` and
  `createVulkanSoftFloat64Pass` after op lowering. The soft pass maps f64 to its i64 bit pattern using
  `kernelspec/SoftFloat64.h`; arithmetic, conversions and bit reinterpretation are exact. A tier with
  hardware binary64 runs neither pass.

### Attention rows (Decision 6)

`attentionDeviceRowRejection` branches on `LaneTableTraits::foldOrder`, not `dspIsHostBuild()`. A
non-whole-space `DEVICE_BLOCK` lane is admitted when its subgroup covers the fold's warp width and
`GraphBackendCostModel::clearsAttentionVulkanSharedMemFloor` is met.

### Shared SPIR-V layer (Sections 2 and 4)

- `SpirvSimtLane<Flavor>` and `SpirvMetadataLane<Flavor>` are templated on `SpirvFlavor`;
  `VulkanSimtLane` and `LevelZeroSimtLane` are the `SHADER` and `KERNEL` instances. Both expand the same
  Vulkan op macros, with no per-backend op list.
- Shared passes: `kernelspec::createSpirvRankZeroViewOffsetPass()` and
  `kernelspec::addSpirvEntryPointAbiPass(passes, flavor)`. Vulkan-only: `VulkanRuntimeStoragePass`
  (gated on `nd4j.buffer_device_address`) and the descriptor and push-constant ABI.
- Headers include what they use; none relies on another flavor's transitive includes.

### SPIR-V target receipt

`initDevice` binds the receipt once, before any context-owned object exists.
`measureTargetProfile` maps `spirvVersionSupported` through `spirvVersionOf` ("v1.0" .. "v1.6") to
`targetProfileOf`. A failure returns `levelzero_spirv_target_profile_unmeasurable: <cause>`; nothing is
rounded and no default exists. `setSpirvTargetProfile` is private, so `initDevice` is the only writer, and
`recordSlotProgram` admits kernels only against a bound KERNEL receipt.

### Producer wiring (ADR-0160 Section 3)

Not implemented: the `zeModuleCreate`/`zeKernelCreate` wiring into the `recordSlotProgram` miss branch of
`LevelZeroReplayHandle.cpp`. The November 6, 2026 entry says the producer calls these APIs directly, not
through `putProgramKernel`. The call site must not ship before its lowering is verified.

**Implementation state:** Source-verified only; never built or run, no Level Zero device available.
Implemented: admission, tiers, claim classification, FP64 passes, declining admission, the Section 2 lane
and tables, shared SPIR-V helpers, receipt. Not done: Section 3 wiring, Section 6 flip, Section 4
disk-cache wiring.

**Open work:** (1) The runtime has never run on a live device; tier numbers come from driver
documentation. (2) Section 6 stays declining until Section 3 is real; flipping earlier violates ADR-0141
and regresses `KernelLaneCoverageTest`. (3) A binary64 device with less workgroup memory than Xe-HPC
claims lands in Xe-HPG; it needs its own tier. (4) bfloat16 has no Level Zero legalization. (5)
`libnd4j/blasbuild/levelzero/compile_commands.json` lacks `-DHAVE_MLIR`; regenerate via
`bash tools/agent-workflow/native_build.sh levelzero <tag>`.

**Rejected alternatives:** Level Zero as a helper on `cpu` or `cuda`; a fully device-only tree like Vulkan
(no host control plane); porting the whole MLIR emission lane unverified; narrowing DOUBLE to binary32;
matching tiers by PCI `deviceId`; per-device tier exceptions.

### 1. Declining admission

Implemented. `reRegisterLaneTablesAsDeclining` (`graph/kernelspec/LaneReRegistration.h`) makes `admit` and
`admitRange` decline, so Level Zero reports "registered, declining" instead of borrowing CPU-MLIR's admission.

### 2. MLIR to SPIR-V KERNEL flavor

Implemented: `LevelZeroSimtLane` is `kernelspec::SpirvSimtLane<SpirvFlavor::KERNEL>`, the template Vulkan
instantiates with `SHADER`. Design only: a KERNEL-flavor caller of `mlir::spirv::serialize()`.

### 3. Module and kernel creation (ADR-0160 Section 3)

Design only. For each admitted `(programId, stageIndex)` the producer serializes the stage's module to SPIR-V,
calls `zeModuleCreate` and `zeKernelCreate`, then `LevelZeroReplayHandle::putProgramKernel`. The producer owns
the module and kernel; `programKernelCache_` only borrows them.

### 4. ArtifactIdentity and disk-cache keying

Implemented: `VulkanSpirvDiskCache::DeviceCapsKey` gained `flavor` (default `SpirvFlavor::SHADER`, hashed only when
non-default), keeping SHADER and KERNEL artifacts apart. Level Zero producers must set
`caps.flavor = SpirvFlavor::KERNEL`.

### 5. DeviceProfile from property queries

Implemented November 18, 2026; unverified on hardware. A device is classified into the highest canonical tier
(`levelzero:xe-lp`, `xe-hpg`, `xe-hpc`) whose claims `DeviceProfile::unmetClaim` meets, and it fails closed on none.

### 6. Admission flip (design)

The producer then calls `kernelspec::registerLaneTables<LevelZeroSimtLane>` directly. An earlier premature
registration crashed the catalog gate.

### 7. Native fused multiply-add (FMA) policy

The default is `fmaPolicy = SEPARATE`; `kexprSum` emits `NoContraction` on `OpFAdd` and `OpFSub`. The driver's own
contraction default is unknown. `NativeFmaPolicy::VENDOR_DECIDES` needs bring-up evidence of a driver that
re-contracts.

**Implementation state:** Implemented: sections 1, 2 (lane and tables) and 4 (flavor field). Design only: sections
3 and 6. Unverified on hardware: sections 5 and 7.

**Open work:** Hardware bring-up for sections 5 and 7; the Level Zero producer; the `VulkanSpirvDiskCache` rename.

**Rejected alternatives:** a separate Level Zero expression emitter; keeping borrowed CPU-MLIR re-registration;
declaring `VENDOR_DECIDES` without evidence.

## 2. Intel Triton lane on the Level Zero chip (ADR-0193)

**Former status:** Accepted (2026-11-24). Amends ADR-0160 and ADR-0191 (one artifact layer).

The chip could not configure (Triton 3.6.0 has no Intel backend) and ran no Triton: no INTEL lowering, a CUDA-only
graph backend, no device memory for arrays, and three Level Zero contexts. Decision: a real Intel Triton lane on one
shared Level Zero device runtime.

### 1. Compiler package

Builds the fork `intel/intel-xpu-backend-for-triton` v3.6.0 on the managed LLVM, with `TRITON_VERSION` `xpu-3.6.0`.

### 2. Lowering, `tritonLowerToBinary` target INTEL (ADR-0193 section 2)

Device facts are annotated first. Facts Level Zero core does not report (2D block IO, DPAS, bf16 conversion, 16-bit
atomics) are false, never guessed. Passes follow the fork's `compiler.py`, ending in `triton::translateLLVMIRToSPIRV`.
Each device fact read is a keyed `TritonLoweringOptions` field. `tt.extern_elementwise` stays rejected on Intel.

### 3. One Level Zero device runtime (ADR-0193 section 3)

One process-wide driver, context, queue and device list per ordinal, used by `LevelZeroReplayHandle`,
`LevelZeroKernelProducer` and `TritonTargetDispatch`. Per lane, host-to-device (H2D) copies of read operands precede
the kernels and device-to-host (D2H) copies of written operands follow, in one command list. A null device address is
never bound; recording fails with a named reason.

### 4. The Triton backend on the chip (ADR-0193 section 4)

The catalog entry "Triton GPU" is registered on `SD_LEVEL_ZERO`. Compile is shared with CUDA behind
`GpuTritonPlanningTarget`. Each window of kernels is one command list, synchronized before the next native gap.
Launch sets the group size to `numWarps * threadsPerWarp`. CUDA is unchanged.

### 5. Kernel cache record

The record stores `binaryBytes` and never infers length from a trailing NUL, which truncated SPIR-V by one byte. It
stores `threadsPerWarp`; an Intel entry without it is a miss.

**Open work:** Intel parity tests in `platform-tests`, gated on device presence.

## Legacy anchor index

Source code cites the former ADRs by number and often by an anchor. Each anchor cited from code is
listed here with the section of this document that holds its content.

| Legacy anchor | Citations | Section |
|---|---|---|
| ADR-0160 Section 3 | 6 | Producer wiring (ADR-0160 Section 3) |
| ADR-0193 section 4 | 6 | 4. The Triton backend on the chip (ADR-0193 section 4) |
| ADR-0193 section 3 | 5 | 3. One Level Zero device runtime (ADR-0193 section 3) |
| ADR-0193 section 2 | 1 | 2. Lowering, `tritonLowerToBinary` target INTEL (ADR-0193 section 2) |
