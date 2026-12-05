# ADR 0189: Device-profile override

## Status

Proposed (2026-11-19; owner device-profile-override). It builds on ADR 0184 ("Device types are legalized exactly, never
narrowed": `DeviceProfile::legalizes` over each engine's `registerEngineTypeLegalizations` declaration), ADR 0178 (exact
wide-type emulation), ADR 0168 §3 (the `DispatchEpoch` fingerprint every plan key carries) and ADR 0115 (the Vulkan SPIR-V
and pipeline disk caches). It changes no behavior while no override is set: every read returns the hardware's own profile
and every key is byte-identical to the one it was before.

## Context

A device limit is legalized exactly in the lowering, and each legalization has a path of its own: `VulkanSoftFloat64Pass`
(FP64 without `shaderFloat64`), `VulkanWideIntegerPass` (INT64 without `shaderInt64`), the packed 8- and 16-bit storage
(`STORAGE8_PACKED`, `STORAGE16_PACKED`), the FP8 widen / narrow, and the HALF storage emulation that follows them. Each of
these runs only on a device that really lacks the feature, so on a capable host (the machine a developer or CI runs on) the
path was never executed against native, and the type-legalization execution parity was bound to the host. The only lever
was `ND4J_VULKAN_DISABLE_SHADER_FLOAT64` / `_INT64`, which recreates the Vulkan logical device without the feature: one
engine, two features, and nothing for the other lanes.

The profile each lane lowers for is resolved in four ways, and the override has to reach all of them:

| Where | What reads it |
|---|---|
| The registry (`registerDeviceProfile`, 12 call sites; read through `registeredDeviceProfiles`, `findDeviceProfile`, `coverageDeviceProfiles`, `GraphBackend::slotDeviceProfile`) | every admission, the coverage census, the legalization report |
| The raw hardware features (`VulkanDeviceCaps`) | the SPIR-V pipeline, which inserts the soft passes from the raw caps and never from the profile |
| The eager executor's own profile | `VulkanEagerExecutor` (`describeEager`) |
| A measurement that is classified to a canonical tier | Level Zero (`levelZeroDeviceProfile`, `unmetClaim`) |

Canonical offline sample profiles (`canonicalProfiles`) describe other devices and are never the live device.

## Decision

### One override, applied where the live profile is resolved, that only removes

`graph/kernelspec/DeviceProfileOverride.h` (`sd::kernelspec`) holds the one process-wide value. Its spec grammar:

```
spec  := '' | entry (';' entry)*
entry := engine '=' item (',' item)*        engine := a lane engine name (kEngine*) | '*'
item  := '-' CAP | '+' CAP | NAME
CAP   := FP16 | BF16 | FP8 | FP64 | INT64 | INT8 | STORAGE16 | SUBGROUP | ATOMICS | MATRIX_UNIT | STORAGE8 | INT8_DOT
```

- `-CAP` removes the capability from every registered device of the engine, and the element types it carries from the
  storage and compute lists (an empty list, "every type", is first expanded). A removal the device already has is a no-op,
  so the profile and every key built from it stay the hardware's.
- `+CAP` is an assertion that every registered device of the engine has the capability.
- `NAME` is a canonical profile of that engine (`vulkan:mali`): the override removes whatever the hardware has and that
  profile lacks. Capability bits only; the numeric limits of the sample are not applied.

The override never adds a capability. It is validated when it is set and again when a device registers: an unknown engine,
capability or profile name, a malformed item, and any `+CAP` or canonical profile that needs a capability a registered device
lacks, throw. `setDeviceProfileOverride` changes nothing when it throws. A `+CAP` or profile name for an engine with no
registered device cannot be checked and is rejected too (`-CAP` needs no hardware, so the JVM-start environment variable can
carry it). `registerDeviceProfile` asks `deviceProfileOverrideRejects` before it stores a device, so a device that appears
later and cannot hold the override fails at registration, never silently.

Application, never per engine:

- `registeredDeviceProfiles()` returns `restrictDeviceProfile()` of every registered (live) profile, which covers
  `findDeviceProfile`, `coverageDeviceProfiles`, `GraphBackend::slotDeviceProfile` and so every lane's admission. A
  restricted profile keeps the device id and gets `[override <caps>]` appended to its accelerator name, so
  `profileKey()` differs.
- A lowering that reads raw hardware features asks `deviceProfileOverrideRemoves(engine, capability)`: Vulkan's
  `VulkanPipelineCache` clears `fp16`, `fp64`, `int64`, `int8` and `storage16` of the caps snapshot the soft passes and the
  disk-cache key read, and `VulkanEagerExecutor` describes the eager call against the restricted profile.
- A lane whose live profile is not in the registry restricts its measurement: `levelZeroDeviceProfile` applies
  `restrictDeviceProfile` before the tier classification, so the tier is the highest canonical one the restricted device still
  meets. A removal no canonical tier can absorb (`-INT64`, `-SUBGROUP`) is refused by every tier and surfaces as the named
  fail-closed refusal.

### Caches

The normalized spec, with what each rule resolved to, is the new `DEVICE_PROFILE` input of the `DispatchEpoch`
(`system/config/DispatchEpoch.h`). Every key that carries the fingerprint changes with it: `NativePlanCache`,
`GraphBackendCommon`, Triton and Triton-CPU, `DerivedDelegationHelper`, the lane-coverage census. Every key built from
`profileKey()` changes because a restricted profile has its own: `RowDispatch`, `EmissionProbe`, `ArtifactIdentity`,
NVRTC / PTX / JIT, NNAPI, OpenVINO. Two keys held no device facts and now do: the Vulkan in-memory `pipelineCacheKey`
(prefixed `override=<removed caps>|`, only when non-empty) and the SPIR-V disk-cache `DeviceCapsKey` (built from the caps
snapshot after the override). Nothing is cleared when the override changes: a key built under an earlier override is simply not
found, and returning to it finds its artifacts again. The DSP plan disk persistence (ADR 0093) stores plan structure, not
compiled artifacts, and is not affected.

### Configuration

`sd::config::DeviceProfileConfig` (`system/config/DeviceProfileConfig.h`, `Environment::deviceProfile()`), listed by the eight
presets, reads `ND4J_DEVICE_PROFILE_OVERRIDE` when the native environment is created. Java: `DeviceProfileEnvironmentConfig`
(`deviceProfileOverride()`, `setDeviceProfileOverride(String)` returning the previous override; the defaults throw, so a
binding without the config can never look as if an override took effect), the `ND4JSystemProperties` constant
`nd4j.environment.deviceProfileOverride` (applied by `Nd4j` after the backend is initialized, so a set property wins over the
environment variable and a rejected value fails initialization), and `platform-tests/pom.xml` forwarding
`-Dnd4j.environment.deviceProfileOverride` as both. A native rejection is cleared from the thread's native error context where
Java handles it.

`org.nd4j.linalg.factory.DeviceProfileOverride.scope(String)` is the test entry: an `AutoCloseable` that sets the override and
restores the previous one on close. The override is one process-wide value, not thread-local (admission and compiled plans are
shared), so scopes hold one JVM-wide fair re-entrant lock until closed, close on the thread that opened them and in reverse
order, and a graph run on another thread while a scope is open sees it.

### Report

`DEVICE_PROFILE_OVERRIDE engine=<e> device=<id> requested=<items> effective=<capabilities> removed=[..]` per registered device of
each engine the override names (`engine=* requested=none effective=hardware removed=[]` when none is set;
`device=none ... reason=no-device-registered` for an engine without a device), and the two
`DEVICE_PARITY_CORPUS kind=specials|values words=0x..,..` lines (the binary64 corpora of the soft-path self-check), are appended to
the device-type-legalization report. The `DEVICE_TYPE_LEGALIZATION engine=... legalizes=[..] admits=[..]` line of a live device is
computed from the restricted profile, so it states which legalizations the override turned on.

## Consequences

- A capable device runs the exact soft path and is compared with native on the same machine: `platform-tests`
  `DeviceProfileOverrideTest` runs DOUBLE add / mul / div / sqrt, INT64 add / mul, FP8 widen / narrow and INT8 / INT16 storage
  per engine under the hardware profile and under a reduced one, bit-exact against native eager with helpers off. Whether a
  cell must execute in the lane or is declined is decided by the report's `legalizes` / `admits` for the effective device,
  never by a hard-coded expectation.
- Fidelity limits, stated so nobody mistakes the override for a different device: the Vulkan logical device still has the
  feature enabled, only the lowering sees less (use `vulkanDisableShaderFloat64` / `Int64` to recreate the device); Vulkan's
  canonical samples carry `fp64=true`, so `vulkan=-FP64` is the spelling that removes it; STORAGE8 on Vulkan changes admission only
  (8-bit storage is always emulated); engines that decline instead of legalizing (CUDA, Triton, StableHLO for most types) show the
  decline as the named verdict.
- Header cost: `Environment.h` and `DispatchEpoch.h` changed, so the native build recompiles widely once. The registry, Vulkan,
  Level Zero and report edits are `.cpp` only.

## Alternatives rejected

- A device-creation mask per feature (the existing `vulkanDisable*`): per engine and per feature, and it cannot reach the
  lowerings that do not create devices.
- A per-lane switch: the profile is resolved in one place for most engines, and a second switch per lane is the drift this
  ADR removes.
- A thread-local override: admission and compiled plans are shared across threads, so a thread-local value would key a shared
  plan by whichever thread compiled it.
