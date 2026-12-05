# ADR 0163: Runtime per-helper-engine selection for eager dispatch

## Status

Implemented for the eager `OpRegistrator`/`PlatformHelper` dispatch path (`DeclarableOp::execute` ->
`KernelDispatchHelper::dispatchWithAutoTune`), which today covers every compiled-in vendor
accelerator (oneDNN, ARM Compute, Accelerate, MPS, cuDNN, cuSOLVER, MIOpen) because each one is
bridged into that same registry by `DerivedDelegationHelper` (ADR-0155). DSP-compiled graph lanes
are out of scope: they are selected per plan by the DSP backend priority, not by this switch -- see
"DSP graph lanes" below.

## Context

Before this change, the only runtime helper switch was the single global
`sd::EnvironmentCore::helpersAllowed()` / `Environment#allowHelpers(boolean)` (`system/Environment.h`),
consulted by `DeclarableOp::execute` before it even attempts helper dispatch. It is all-or-nothing:
there was no way to disable, say, oneDNN while leaving ARM Compute or MPS enabled, and no runtime
override of which engine is tried first when more than one is usable for the same op.

### How a helper is identified and selected today

A `PlatformHelper` (`ops/declarable/PlatformHelper.h`) carries a `samediff::Engine` tag
(`execution/Engine.h`) set at construction -- this is the identity this ADR keys runtime selection
on, not the op name. Two registration paths feed the same `OpRegistrator` registry:

- Hand-written `PLATFORM_IMPL`/`PLATFORM_CHECK(op, ENGINE_X)` -- now rare; only a few
  `PlatformHelperLegacy` rows remain (ARM/Accelerate/MLIR "derived eager helpers" for the legacy
  TRANSFORM_SAME/FLOAT/STRICT/REDUCE3 families, `ops/declarable/PlatformHelperLegacy.h`).
- `registerDelegationBackendProvider(name, engine, deviceProfileFn, opsFn)`
  (`graph/kernelspec/DelegationBackend.h`), used by every current vendor (oneDNN, ACL, Accelerate,
  MPS, cuDNN, cuSOLVER, MIOpen; `ops/declarable/platform/{mkldnn,armcompute,accelerate,mps,cudnn,
  cusolver,miopen}/*.cpp`). `DelegationBackend.cpp::registerDelegationBackend` immediately calls
  `registerDerivedDelegationHelpers(engine, device, mappings, executor)`
  (`graph/kernelspec/impl/DerivedDelegationHelper.cpp:1040`), which builds one `DerivedDelegationHelper
  : public PlatformHelper(row.name, engine)` per row and calls
  `OpRegistrator::registerHelper(helper)` (`DerivedDelegationHelper.cpp:1147`). So every vendor's
  `DelegatedOp` table is *also* a set of ordinary `PlatformHelper`s, reachable the same way a
  hand-written one is.

Selection, for an op with at least one registered helper (`OpRegistrator::hasAnyHelper`), walks
`KernelDispatchHelper::helperEngines()` (`helpers/KernelSelectionEnvironment.{h,cpp}`) in a fixed,
build-time order -- `{CPU, oneDNN, ARM, Accelerate, MLIR, MPS}` on a CPU artifact, or just
`{DEFAULT_ENGINE}` (e.g. `ENGINE_CUDA`) on a device artifact -- and, for each admitted engine, looks
up `OpRegistrator::findPlatformHelper(hash, engine)`. The first usable helper wins unless
`SD_KERNEL_AUTOTUNE` is set, in which case every usable candidate is benchmarked
(`KernelAutoTuner`). This confirms multiple candidate helpers genuinely are iterated for one op, so
a priority override (requirement 2) is meaningful, not speculative.

cuDNN and cuSOLVER both register under `ENGINE_CUDA` (the same tag the CUDA artifact's single
helper-engine slot carries); MIOpen registers under `ENGINE_ZLUDA_AMD`. Disabling `"cuda"` on a
CUDA artifact therefore disables cuDNN *and* cuSOLVER together (nothing else is registered there --
native CUDA execution itself is never a `PlatformHelper`), and there is no finer granularity between
them without a deeper change than this ADR makes.

### DSP graph lanes: selected by backend priority, not by this switch

`kernelspec::delegationBackendMappings(engine)` (`graph/kernelspec/impl/DelegationBackend.cpp`) has
exactly one consumer outside eager registration: `OneDnnGraphKernelExprLane.cpp`. It reads the eager
oneDNN rows only while *building* the oneDNN Graph lane's own mapping tables
(`appendOneDnnWindowMappings` pulls the POOL/1 MaxPool rows, `appendOneDnnContractMappings` the
native CONTRACT/1 rows) and in `oneDnnGraphPartitionRowDivergenceIssues`, the registration-gate
check that every non-divergent row resolves from eager. None of these dispatches an eager helper.

Those tables are therefore not a dispatch path to gate. They are built once and audited by the
KernelSpec registration gate; making them depend on a mutable runtime setting would let the
gate's view and the lane's actual tables disagree. Whether a DSP plan runs on the oneDNN Graph lane
(or any other graph backend) is already a runtime choice per plan:
`NativeDynamicShapePlan::setBackendPriority` (Java `DspHandle#setBackendPriority`) fixes the
plan's graph-backend candidates, and `setSegmentBackendOverride` pins a single segment. Leaving
`"OneDNN Graph"` out of the priority keeps every segment off that lane.

`nd4j.helpers.disabled` deliberately does not reach into DSP backend selection. The two settings
name different things -- an eager `samediff::Engine` versus a graph backend -- and DSP's
strict-mode contracts (`ModeContract`) already decide what a declined lane does, so a second
implicit way to drop a lane would bypass them.

## Decision

Add a generic, engine-keyed runtime switch at the one place both registration paths already funnel
through for eager dispatch -- `KernelDispatchHelper::helperEngineEnabled` /
`KernelDispatchHelper::helperEngines` -- so the change is two functions in one non-kernelspec file,
not a per-vendor change repeated six times.

### C++

- `sd::config::CoreConfig` (`system/config/CoreConfig.h` / `impl/CoreConfig.cpp`) owns the state:
  - `isHelperEngineDisabled(samediff::Engine)` / `setHelperEngineDisabled(samediff::Engine, bool)` --
    a lock-free 32-bit mask, one bit per `samediff::Engine` value.
  - `disabledHelperEngines()` / `setDisabledHelperEngines(string)` -- comma-separated canonical
    names (`execution/EngineNames.h`); replaces the whole disabled set.
  - `helperEnginePriority()` / `setHelperEnginePriority(string)` / `clearHelperEnginePriority()` --
    runtime override of engine try-order, mutex-guarded `vector<Engine>`; empty means "use the
    build-time default order".
  - `compiledInHelperEngines()` -- this artifact's own engine (`DEFAULT_ENGINE`) plus every vendor
    this binary was built with `HAVE_<LIB>=1` for (same macros `build_info.cpp`'s `buildInfo()`
    uses, so the two reports can never disagree).
  - Every setter that takes a name list throws, naming `compiledInHelperEngines()`, on the first
    name that is not a recognized engine/vendor spelling *or* is not actually compiled into this
    artifact -- never silently ignored.
- `execution/EngineNames.h` (new): `samediff::tryParseEngineName(name, outEngine)`, the one
  case-insensitive name table, including vendor aliases that name a delegation backend rather than
  the `Engine` value it shares (`cudnn`/`cusolver` -> `ENGINE_CUDA`, `miopen` -> `ENGINE_ZLUDA_AMD`,
  `mkldnn`/`mkl` -> `ENGINE_ONEDNN`, `armcompute`/`acl` -> `ENGINE_ARM`). Deliberately a new leaf
  header rather than added to `execution/Engine.h` itself, which hundreds of translation units
  include and would otherwise all need to recompile. `KernelSelectionEnvironment::engineFromString`
  (`SD_KERNEL_FORCE_ENGINE`/`SD_KERNEL_DISABLE_ENGINES`) now delegates to it too, so those env vars
  gained the same vendor aliases as a side effect, from one table instead of two hand-synchronized
  copies.
- `helpers/KernelSelectionEnvironment.cpp`:
  - `KernelDispatchHelper::helperEngineEnabled` checks `CoreConfig::isHelperEngineDisabled` first,
    before the existing oneDNN/MPS/Accelerate bools -- so every engine is covered, including ARM,
    MLIR, and the CUDA artifact's cuDNN/cuSOLVER slot, which previously had no per-engine switch at
    all.
  - `KernelDispatchHelper::helperEngines` applies `CoreConfig::helperEnginePriorityOrder()` when
    set: named engines first, in the given order, then every other engine this artifact admits in
    its original relative order. Returns a pointer into a `thread_local` scratch array when
    reordering; every caller already consumes the returned pointer synchronously within the same
    call, so this is safe.
- `sd::Environment` (`system/Environment.h`) gets thin forwarders to the `CoreConfig` methods above
  (same pattern as the pre-existing `isUseONEDNN`/`isUseMPS`/`isUseAccelerate`), which is also the
  JavaCPP exposure path. Every preset skips the three `samediff::Engine`-typed `CoreConfig`
  accessors (`isHelperEngineDisabled`, `setHelperEngineDisabled`, `helperEnginePriorityOrder`):
  most presets parse `CoreConfig.h` before `execution/Engine.h`, so JavaCPP would otherwise emit
  an unresolved `Engine` class into the generated binding, and Java uses only the string forms.

### Java

- `CoreEnvironmentConfig` (`nd4j-api/.../factory/config/`, the sub-interface `Environment` extends
  that already carries `helpersAllowed`/`allowHelpers`) gains the six matching methods, all
  `String`-based (no `samediff::Engine` exposed to Java).
- `ND4JSystemProperties`: `HELPERS_DISABLED` = `nd4j.helpers.disabled`, `HELPERS_PRIORITY` =
  `nd4j.helpers.priority`.
- Applied at backend-`Environment`-construction time (same convention `CudaEnvironment`'s DSP
  plan-cache properties and `VulkanEnvironment`'s SPIR-V cache properties already use) in
  `CpuEnvironment`, `CudaEnvironment`, `VulkanEnvironment`, `LevelZeroEnvironment` -- unlike
  `VulkanEnvironment`'s own cache-property application, this one is **not** wrapped in a
  swallow-everything `catch (Throwable)`: an unknown name must fail backend init loudly, per the
  requirement that unknown names never be silently ignored.
- `CpuEnvironment`, `CudaEnvironment`, `VulkanEnvironment`, `LevelZeroEnvironment`, and
  `MetalEnvironment` forward the six methods directly to the generated
  `Nd4jCpu`/`Nd4jCuda`/`Nd4jVulkan`/`Nd4jLevelZero`/`Nd4jMetal.Environment` binding, which each
  backend's own build regenerates from `sd::Environment`. A `std::string` getter
  arrives as a `BytePointer` and is read as a Java string; a `null` setter argument is passed as
  `""`, which clears the setting. Name validation is the native one (`CoreConfig::
  setDisabledHelperEngines`/`setHelperEnginePriority`): an unknown or not-compiled-in name throws.
  `MetalEnvironment` is still not wired at construction time because its `getInstance()` is
  documented to load no native code, and eager property application would defeat that.
- `HexagonEnvironment` implements the six methods the same way, but throws unconditionally from
  both setters (no `null`/empty short-circuit) -- the pre-existing convention for that file, left
  unchanged.
- `TpuEnvironment` needs no change: it is a reflective `Proxy` over the generated binding that
  forwards any same-named method by reflection, with a clear `UnsupportedOperationException` at
  call time if the binding predates it -- exactly the Hexagon/Metal situation, handled generically
  for TPU already.

### Test

`platform-tests/.../nd4j/linalg/mixed/HelperEngineRuntimeSelectionTest.java`: for every engine
`compiledInHelperEngines()` reports, disables it, runs a representative op sweep (conv2d, matmul,
reduce_mean), and asserts via the existing `HelperEngineTiming` native-op-timing probe
(`DelegationHelperProbe`'s underlying mechanism, already used by the `*DerivedDelegationParityTest`
classes) that the disabled engine never appears in any op's `HelperEngines` timing column, then
re-enables it. A control sweep with nothing disabled runs first and must show at least one
compiled-in engine running a helper, so the absence checks cannot hold vacuously. Also covers: unknown-name rejection names the compiled-in set; priority override
round-trips and clears.

## Consequences

- A user can now disable exactly one vendor accelerator (e.g. "oneDNN is miscomputing op X, keep
  everything else") without losing every other helper, and without rebuilding.
- The CUDA artifact's cuDNN/cuSOLVER coupling (both share `ENGINE_CUDA`) is a real, documented
  limitation, not a bug: splitting them needs a new `samediff::Engine` value or a second identity
  axis on `PlatformHelper`, deferred.
- DSP-compiled graph lanes are unaffected by this switch. They stay selectable per plan through
  the DSP backend priority, and the oneDNN Graph lane's tables still reuse the eager oneDNN rows
  regardless of whether the eager oneDNN helper is disabled.
