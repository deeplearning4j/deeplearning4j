# Vulkan backend developer reference: the backend, device management, the Java layer, kernels and test evidence

This file is detail for [ADR 0110](../../ADRs/0110%20-%20Vulkan%20backend.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|

## Standalone Vulkan Backend (ADR-0110)

**Former status:** Accepted. The standalone backend and its device/replay foundation are implemented; kernel
coverage and platform qualification remain active work.

Vulkan is a standalone chip, not a CPU mode or a CUDA extension. It owns its devices and memory, loads beside other
backends, and executes only work that has a real Vulkan implementation.

### Standalone chip and runtime stack

- `--chip vulkan` selects `SD_VULKAN`; the library is `blasbuild/vulkan/libnd4jvulkan.so`. Maven's `vulkan` profile
  owns the build and packaging. Vulkan code is not injected into CPU or CUDA presets.
- Vulkan requires MLIR and Triton. Vulkan and CUDA share one managed LLVM/MLIR runtime and coexist without symbol
  hiding, `LD_PRELOAD` or device masking. A host LLVM, such as a Linuxbrew install, must not leak into any stage.

### Execution and verification

Unsupported operations, dtypes, layouts, ranks or arguments are rejected. They never run on CPU, CUDA, an emulated
device or a hidden eager path. DSP capture/replay is available only when every slot has a supported Vulkan
implementation. The authoritative gate is `VulkanKernelEmitterStrictReplayTest`: it builds the op in SameDiff,
requires real Vulkan and Triton-enabled DSP, reaches native replay with no slot fallback, changes inputs, and
matches an independent reference. `VulkanReplayEquivalenceTest` and the device-tier suites are not substitutes.
Android (API 24) wiring is not real-device qualification.

**Implementation state:** Standalone backend and device/replay foundation implemented. Coverage follows strict-test
evidence, not catalog entries or eager results.
**Open work:** Kernel coverage and platform qualification.
**Rejected alternatives:** Vulkan as a CPU mode or a CUDA extension.

## Vulkan Device Management and Multi-Device Semantics (ADR-0111)

**Former status:** Accepted. The device-management foundation is implemented; platform and driver qualification
remain ongoing.

Vulkan must provide CUDA's device capabilities (selection, device-owned memory, buffer synchronization, contexts,
constant and shape metadata, lifetime, explicit multi-device behavior) through Vulkan abstractions. Reusing CPU
classes or entering CUDA paths breaks backend isolation, even when a test passes.

### Device ownership

`VulkanDeviceManager` owns physical-device enumeration. A failed enumeration or device creation is a Vulkan
initialization failure and must not make Vulkan impersonate CPU. Each device has its own `VulkanDeviceContext`,
queues, command pools, synchronization state, descriptors, capability record and pipeline state.

### Memory and buffers (ADR-0111 §2)

`VulkanMemoryPool` suballocates memory and tracks lifetime. Special storage lives on the selected device, and
transfers use Vulkan commands. Host-visible and device-local are memory types, never a way to emulate missing
support. Out-of-memory follows CUDA's shared `DeviceFailoverPolicy`: trim and retry on the device, then other
devices, then pinned host memory. Every placement is recorded; if none is admitted, the allocation fails with its cause.

`VulkanMemoryPoolTest` cites this work as `ADR-0111 Phase 2`. The ADR text never used that label; the test states
the gates it means: more small device allocations than `maxMemoryAllocationCount` allows without suballocation,
host-to-device-to-host round trips that never dereference an allocation handle as a host pointer, odd-sized device
memset, exact-byte partial copy and fill with guard bytes preserved, and free-memory accounting while an
allocation is live.

### Array-aware legacy execution (ADR-0111 §3)

Array-owned legacy calls keep the `DataBuffer`, effective shape, strides and element offset through
`LegacyTensorArg`. Vulkan allocation tokens are not offset device addresses. Decomposing an NDArray into raw pointers
loses view indexing and buffer coherence.

### Constant, shape, TAD and RNG state (ADR-0111 §4)

This state is device-owned and device-keyed. A cached pointer from one Vulkan device is never reused on another.

### Multi-device behavior

Multiple physical devices and mixed ICDs are normal. Vulkan implies no unified virtual addressing or peer access.
Cross-device copies are explicit transfers. Device loss is a reported error and never silently selects another
device or backend.

### DSP integration (ADR-0111 §6)

A plan's slots go only to devices that exchange data with the caller's device both ways
(`AffinityManager.canTransferBetweenDevices`). A device that cannot receive inputs or return outputs (llvmpipe beside
a GPU) takes no part in a plan, whatever its free memory. A plan with no input on any device runs on the caller's device.

### Capability masks for testing (ADR-0111 §7)

`ND4J_VULKAN_DISABLE_SHADER_FLOAT64` (system property `nd4j.environment.vulkanDisableShaderFloat64`,
`VulkanConfig::disableShaderFloat64`) clears shaderFloat64 before the logical device is created, so reduced-capability
paths can be tested. It is off by default and recorded in a DSP_DIAG BACKEND event. A mask only removes a capability.
It never adds one and never fixes a bug on the full-capability path.

**Implementation state:** Foundation implemented. Retained hardware evidence covers the Linux NVIDIA host only.
**Open work:** Qualification on Android, AMD, Intel and other drivers. Successful cross-compilation is not hardware evidence.
**Rejected alternatives:** Environment masking, software-device substitution or cross-backend execution as a
device-management fix.

## Vulkan Java Layer, Kernel Registration, and Test Evidence (ADR-0112)

**Former status:** Accepted. The Java backend and kernel registration infrastructure are implemented; strict
emitted-kernel coverage remains an active gate.

A loadable backend, a catalog entry, an eager numerical result and a replayed Vulkan kernel are four different facts,
and coverage claims must not blur them. Op traits belong to each op's own `addTraits`, not to a central Vulkan table.

### Java backend (ADR-0112 §1)

The Vulkan backend supplies its own backend, affinity, memory, workspace, DataBuffer, constant, shape-info and
environment classes. CPU and CUDA presets contain no Vulkan loading logic. Tests must not set `java.library.path`,
`LD_PRELOAD`, device masking or environment passthrough.

### Traits, eligibility and unsupported combinations

Catalog eligibility is necessary for recording but does not prove that lowering, SPIR-V creation, dispatch and replay
succeeded. An unsupported combination is rejected at recordability with a diagnostic. It must not run on CPU, CUDA,
an emulated device or an eager side path while Vulkan replay is reported.

### Test evidence levels

#### Strict emitted-kernel evidence

`VulkanKernelEmitterStrictReplayTest` is the coverage authority. It requires a SameDiff op, real Vulkan, no slot
fallback, changed inputs and an independent reference.

#### DSP integration evidence (ADR-0112 T2)

Plan-state and replay tests prove capture and replay only for the operations in their graphs.

#### Eager numerical evidence

Validates Java integration and numerics. Repetition alone is not replay evidence.

#### Source or catalog evidence

A lowering, recipe or registration in source is implementation inventory, not executed coverage.
`VulkanReplayEquivalenceTest` must state that it mixes DSP-integration and eager tests, and must not build an op from
Java loops and call it an emitted-kernel test.

### Platform reporting

Build wiring and hardware qualification are reported separately. The Linux NVIDIA host is the only retained hardware gate.

**Implementation state:** Java backend and kernel registration implemented; strict coverage gate active.
**Open work:** Strict-test coverage, and real-device runs for Android, AMD, Intel and other drivers.
**Rejected alternatives:** A centralised Vulkan traits table or operation-name lists; CPU, CUDA or emulated fallback
for unsupported combinations; counting catalog entries or eager results as coverage.
