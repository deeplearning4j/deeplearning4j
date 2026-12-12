# ADR 0110: Lowering backend: Vulkan

## Status

Mixed; each area below states its own. The standalone Vulkan backend, its device-management foundation, the
Java layer, kernel registration and the disk caches (Tiers 0, 1 and 2) are implemented. Kernel coverage and
platform qualification are still open. Hardware evidence is the Linux NVIDIA host only.

This ADR states the idea, how it is implemented and the main decision of each area. The detail is in the
developer reference, [`docs/vulkan/`](../docs/vulkan/README.md). Consolidated 2026-12-11 from 5 former ADRs
(0110, 0111, 0112, 0115, 0192) and the Vulkan-only parts of 3 KernelSpec ADRs (0135, 0141, 0148); the originals
are in git history (`git show "aafc8b26e8:ADRs/<original file name>"`).

## Context

Vulkan kernels are compiled at runtime (JIT, just-in-time compilation). Before the disk caches, the only cache was
in memory and was rebuilt on every start, which costs most on Android. A standalone Vulkan backend must provide
the device capabilities that CUDA provides, but reusing CPU classes or CUDA paths would break backend isolation.
The lowering ABI hashed whole runtime directories, about 724 files, so unrelated edits left every stored shader cold.

## Decision: the idea

The model every backend follows is in ADR 0141: the backend lowers KernelSpec primitives and owns no op definitions.

1. **Vulkan is a standalone chip.** It owns its devices and memory and loads beside CPU and CUDA. It never runs
   unsupported work on another device or on a hidden eager path (ADR-0110).
2. **Vulkan supplies CUDA's device capabilities through Vulkan abstractions.** Each device has its own context,
   memory and state. A plan uses only devices that can exchange data with the caller's device both ways (ADR-0111).
3. **Coverage counts only strict emitted-kernel evidence.** A plan-integration test or an eager result proves
   less. The strict replay test is the coverage authority (ADR-0112).
4. **Compiled kernels persist in three disk tiers.** Tier 0 is the DSP (DynamicShapePlan) plan cache, inherited
   unchanged. Tier 1 caches SPIR-V modules and Tier 2 caches driver pipeline binaries. A module is written only
   after the driver accepts it (ADR-0115).
5. **The lowering ABI hashes the emitter only.** Emitter directories are globbed and everything else is an
   explicit include closure, so unrelated edits keep stored shaders warm (ADR-0192).
6. **Vulkan-only rules stay in Vulkan text.** The general KernelSpec rules stay in ADR 0141 (ADR-0141, ADR-0148,
   ADR-0135).

## How it is implemented

| Piece | What it is | Where |
|---|---|---|
| Standalone backend and devices | `VulkanDeviceManager` and the per-device `VulkanDeviceContext` | `libnd4j/include/graph/vulkan/VulkanDeviceManager.h`, `libnd4j/include/graph/vulkan/VulkanDeviceContext.h` |
| Memory pool and failover | `VulkanMemoryPool` suballocates; out-of-memory follows the shared `DeviceFailoverPolicy` | `libnd4j/include/graph/vulkan/VulkanMemoryPool.h`, `libnd4j/include/memory/DeviceFailoverPolicy.h` |
| SPIR-V and pipeline caches | `VulkanSpirvDiskCache` (Tier 1) and `VulkanPipelineCache` (Tier 2, one binary per pipeline) | `libnd4j/include/graph/vulkan/VulkanSpirvDiskCache.h`, `libnd4j/include/graph/vulkan/VulkanPipelineCache.h` |
| Cache inventory | Report and purge across the disk-cache tiers | `libnd4j/include/graph/DiskCacheInventory.h` |
| Lowering ABI | Rows in the CMake file that drive one ABI engine | `libnd4j/cmake/LoweringAbiConsumers.cmake` |
| Tier 0 and device affinity (Java) | `DspPlanDiskCache`; `AffinityManager.canTransferBetweenDevices` | `nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java/org/nd4j/autodiff/samediff/execution/DspPlanDiskCache.java`, `nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java/org/nd4j/linalg/api/concurrency/AffinityManager.java` |
| Configuration | System properties and environment variables for the caches | `nd4j/nd4j-common/src/main/java/org/nd4j/common/config/ND4JSystemProperties.java`, `nd4j/nd4j-common/src/main/java/org/nd4j/common/config/ND4JEnvironmentVars.java` |
| Test evidence | `VulkanKernelEmitterStrictReplayTest` (coverage authority), `VulkanDiskCacheTest`, `VulkanMemoryPoolTest` | `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/backends/` |

## The areas

### 1. Backend, devices, Java layer and test evidence

Former ADRs: 0110, 0111, 0112. Detail: [01-backend-devices-and-java-layer.md](../docs/vulkan/01-backend-devices-and-java-layer.md).

- ADR-0110 makes Vulkan a standalone chip, selected by `--chip vulkan`, with its own library and Maven profile.
- ADR-0111 sets the device rules: a device manager, per-device contexts, a suballocating memory pool and
  device-keyed constant, shape, TAD and RNG state. Device loss is reported and never redirected to another device.
  A test mask such as the shaderFloat64 switch removes a capability and never adds one.
- ADR-0112 sets the Java backend and the evidence rules. The Vulkan backend has its own backend, affinity, memory
  and environment classes.
- Two other former numbers are not Vulkan decisions. The former ADR-0111 on constrained decoding is in ADR 0096,
  and the former ADR-0112 on LlamaCpp removal is in ADR 0183.

State: ADR-0110 is accepted; the standalone backend and device/replay foundation are implemented, and kernel
coverage and platform qualification are active work. ADR-0111 is accepted; its foundation is implemented, and
platform and driver qualification are ongoing. ADR-0112 is accepted; the Java backend and kernel registration are
implemented, and the strict emitted-kernel coverage gate is active.

### 2. SPIR-V and pipeline disk caches and the lowering ABI hash

Former ADRs: 0115, 0192. Detail: [02-disk-caches-and-abi.md](../docs/vulkan/02-disk-caches-and-abi.md).

- ADR-0115 adds three disk tiers under the in-memory cache. Tier 0 is the DSP plan cache, used unchanged because
  plan bytes hold no backend or device field. Tier 1 is a SPIR-V module cache. Its key is a 64-bit FNV-1a hash over
  an ABI literal, the device capabilities and the pre-lowering MLIR text. Tier 2 keeps driver pipeline binaries. A
  2026-11-22 amendment replaced the monolithic blob and its 64 MB budget with one binary per pipeline.
- A cache miss means JIT compilation followed by an overwrite. Writes happen only after the driver accepts the module.
- ADR-0192 changes what the lowering ABI hashes. The Vulkan artifact is keyed on carrier text, not emitted MLIR, so
  the ABI hashes the emitter directories and nothing else. A value that emission reads from outside the carrier is
  a runtime oracle. Each artifact stores the oracle answers it used and replays them on load, because an answer can
  change the emitted code without moving the key.

State: ADR-0115 is implemented (July 15, 2026). Tiers 0, 1 and 2 and the configuration are present. The source says
this means the cache and focused tests exist, not that every kernel, driver or platform passed. ADR-0192 is
accepted (2026-11-24) and amends ADR-0115 and ADR-0191 section 3. Waves 1 and 2 have landed and waves 3 and 4 are
open. The source does not state verification for the eot3 and eot4 amendments. Open: the Tier-0 smoke assertion,
and a Vulkan LRU that is deferred until mobile memory data shows pressure.

### 3. Vulkan-only rules filed in KernelSpec ADRs

Former ADRs: 0141, 0148, 0135. Detail: [03-kernelspec-parts.md](../docs/vulkan/03-kernelspec-parts.md).

- ADR-0141 (M3): REDUCE rows cover every legacy reduction identity and route to `KernelExprReduceToSpirv`, which
  the reference names and the tree does not contain. The legacy reduction carrier and its recipes are deleted.
- ADR-0148 (Decision 7): the Vulkan dense recurrence lowering is hardcoded to `lstmLayer` and declines other kinds.
  It has no native slot, so the recorder stamps values as MLIR attributes.
- ADR-0135 (section 12): Vulkan stays a recorder outside `GraphBackend`. It fails closed, and rejection reasons come
  from `opIsRecordable`.

State: the source does not state a former status for these parts. Their general text is in the KernelSpec
reference, `docs/kernelspec/`, indexed from ADR 0141. The source describes a spec-driven elementwise replacement of
the `*ToSpirv` families as a step after parity.

## Related ADRs

ADR 0141 gives the KernelSpec model and the one artifact layer that every backend lowers through. ADR 0061 is the
DSP engine that drives plan capture and replay on this backend. ADR 0160 covers Level Zero, which shares the SPIR-V
path. ADR 0096 covers sampled speculative verification on the Vulkan chip. ADR 0179 covers numerics and
device-driven widening.

## Code citations

Source code cites the former ADRs by number and anchor, for example `ADR-0192 section 4`. The headings that carry
those anchors are in the developer reference, and [its index](../docs/vulkan/README.md#legacy-anchor-index) lists
every cited anchor with its file and heading.
