# ADR 0192: Vulkan lowering ABI hashes the emitter only

## Status

Accepted (2026-11-24). Amends ADR-0115 (Vulkan SPIR-V and pipeline disk cache) and ADR-0191 section 3.

## Context

A Vulkan SPIR-V artifact is keyed on the recorder's carrier text (an encoded `SlotDescriptor`), not on emitted
MLIR. MLIR-free Android runtimes look bundles up without running the emitter. The key therefore cannot see an emitter
change. `LIBND4J_VULKAN_LOWERING_ABI`, a content hash of the lowering sources, supplies that half of the identity.

Before this ADR the hashed set (`cmake/VulkanLoweringSources.cmake`) had two problems:

- It globbed runtime directories whole (`system`, `exceptions`, `indexing`, `graph/generated`, `types`, `array`,
  `cnpy`). Every edit to an Environment config implementation, an array source or an exception source moved the
  ABI and turned every stored shader cold.
- The KernelSpec emitter (`graph/kernelspec`) mixes emission code with the plan, eager, vendor and delegation
  bindings. Those bindings include `NativeDynamicShapePlan.h`, `NDArray.h`, `Context.h`, `OpRegistrator.h` and
  `DeclarableOp.h`. The hashed set must be include-closed (CheckLoweringAbiClosure.cmake check 3), so those headers
  and everything they include were hashed too. The set held about 724 files, most of them runtime.

## Decision

### 1. What is hashed

- Globbed whole, recursively: the emitter directories only (`graph/kernelspec`, `math`, `mlir/passes`). A new file
  there is part of the lowering the moment it exists.
- Everything else is listed explicitly. It is exactly the include closure of the roots and the globbed sources,
  sorted, plus the toolchain identity inputs. `lowering_files_audit` computes the gap and
  `lowering_files_drop_stale` removes entries that are no longer reached.
- Check 4 gains a ratchet. The closure walk runs in two phases: the roots and the glob-hashed sources first, then
  the explicit sources. An explicit source the first phase does not reach fails configure ("explicit lowering
  input is no longer reached"). This is cycle-proof: when it landed, 29 runtime headers that only included each
  other were dropped (`Graph.h`, `NativeOps.h`, `Node.h`, `loops/broadcasting.h`, ...).

### 2. Emitter and dispatch are separate directories

- `graph/kernelspec` holds what the lowering pass can execute. Its inputs are values: `KernelSpec` rows,
  `SlotDescriptor`, `RowDispatch` and the contracts.
- `graph/dispatch` (new) holds the runtime bindings of the same rows:
  - anything whose signature takes a `NativeSlot`, `SlotArgs`, `NDArray`, `Context`, `LaunchContext`,
    `GraphBackendRequest` or a declarable op;
  - eager dispatch, vendor/delegation admission and completion, dynamic output extents, runtime-state staging and
    the coverage census.
- A binding that shares a name with an emitter file is `<Base>Slot.h` / `<Base>Slot.cpp`. The precedents are
  `IndexReadSlot.h` and `RowDispatchSlot.h`.
- Shared op semantics that both sides need move into `ops/declarable/helpers/<helper>_semantics.h`. A semantics
  header includes no `NDArray.h`. The precedents are `segment_semantics.h`, `image_resize_semantics.h` and
  `einsum_semantics.h`. Trait bits live in `ops/declarable/OpTraits.h`, apart from `OpDescriptor.h`.
- The Vulkan row forbids `include/graph/dispatch/`: the hashed set may not reach it. The emitter cannot call what it
  cannot declare. A header and its `.cpp` move together, so this also keeps every out-of-line definition the
  emitter links inside the hashed set.

### 3. Waves

The split lands in waves. Each wave ends with green Vulkan, CPU and CUDA builds and the disk-cache tests.

1. The rule above, the explicit closure, and the header splits (`ThreadsHelper.h`, `OpTraits.h`,
   `einsum_semantics.h`, `image_resize_semantics.h`, `NativeSlotValues.h`, the `*Slot.h` headers, and the
   `NumericsPermission.cpp` reads).
2. The self-contained binding cluster moves to `graph/dispatch`: delegation, eager, backend, runtime state, coverage
   census and the `*Slot` headers. The emitter edges into it are cut: `KernelSpec.h` → `IndexMovement.h`,
   `RowDispatch.cpp` and the region mappings → `DelegationBackend.h`, and `RowDispatchTemplates.h` →
   `KernelLaneCoverage.h` (the emitted-primitive recorder moves to its own file).
3. The mixed TUs split. Their runtime-signature functions move to `graph/dispatch/*Slot.cpp`: `RowDispatchDescribe`,
   `RowDispatchSelect`, `MatmulContract`, `LayoutContract`, `RecurrentLayerContract`, `AttentionContract` and
   `CoordinateCompactionContract`.
4. The remaining helper includes get semantics splits (activations, matmul, convolutions, random, ggml), and the
   forbidden-prefix check is switched on.

### 4. The two declared crossings: observation sinks and runtime oracles

The emitter reaches the runtime only through two kernelspec headers that include no runtime header. Their
definitions live in `graph/dispatch`:

- `graph/kernelspec/EmissionEvidence.h`: the observation sink. The emitter reports generated, compiled, executed
  and reused programs (`recordCentralLaneEvidence`, `recordCentralEmissionWitness`). Nothing emitted depends on the
  answer. The store resolves census identities through the op registry, so it lives with the coverage census in
  `graph/dispatch/impl/KernelLaneCoverage.cpp`. The per-dispatch primitive record (`noteEmitted*`,
  `rememberEmittedPrimitives`) touches nothing outside the emitter and stays in
  `graph/kernelspec/impl/EmittedPrimitives.cpp`.
- `graph/kernelspec/RuntimeOracles.h`: every fact emission reads from outside the carrier text. Each is a
  function of a value query that returns a value answer, and its definition lives in
  `graph/dispatch/impl/RuntimeOracles.cpp`. The facts fall into three groups.
  - Native op definitions:
    - an op's VALUE-input conversion (`OpDescriptor::isValueInput` / `valueInputComputeType`; RowGraph,
      NormContract);
    - a row call's op facts (traits, structural iArg count, name; `rowCallSlot`);
    - a shape-value input (`usesInputValuesForShape`; `indexReadShapeAxis`);
    - a row call's result shapes from the native shape function (`rowCallOutputs`);
    - the legacy wrapper traits.
  - Native helper admission: `platformHelperRejection`, which asks a helper's `isUsable`.
  - Runtime configuration: launch dims (`getLaunchDims`), the environment variables the block planners read,
    `Environment` numerics permissions, contraction-reading permissions and scoring, and BLAS delegation.

  The build kind (`dspIsCudaBuild`, `SD_CUDA` / `SD_VULKAN`) is not an oracle. It is a constant of the chip build,
  only the Vulkan chip produces SPIR-V, and the ABI already hashes the build's `loweringConfig`.

A runtime oracle's answer comes from outside the hashed set and outside the carrier key: a declarable op's source,
the helper registry, the process configuration. The key is computed from the pre-lowering carrier text, and
`RowDispatchToSpirv` then re-runs `dispatchSlot` on the decoded descriptor (VulkanOpLowerings.cpp). Stage planning
and emission ask more after that. So a changed answer can change emitted code without moving the key or the ABI.
The gap predates this ADR: the old broad hash did not cover `ops/declarable/generic` either.

Decision (2026-11-24): close the gap with an emission oracle tape that is stored with every artifact and replayed
when the artifact is loaded. Folding answers into the carrier at record time cannot be exact, because stage
planning and emission ask questions that only lowering reaches. The tape is shared by every engine and is not
Vulkan mechanics.

- Recording. Every oracle evaluation appends `(oracle, encoded query, encoded answer)` to the tape bound to the
  calling thread, deduplicated by `(oracle, query)`. A second, different answer to one `(oracle, query)` THROWs
  (2026-11-27 amendment below). An engine binds a tape around one artifact's lowering. A
  lowering pass captures the creator's tape when it is constructed and binds it in `runOnOperation`, so MLIR
  threading cannot drop records. A nested scope replaces the binding; lazy catalog initialisation runs under its
  own scope and never leaks into a lowering's tape.
- Storing. The encoded tape is the shared `.meta` field `emissionOracles`.
- Loading. `KernelArtifactStore`'s CACHED gate replays the tape before serving an entry: each query is evaluated
  live and its encoding compared with the recorded answer. A mismatch, or an entry without the field, is stale with
  reason `emission-oracles`, on the load path and in the inventory alike. Replay asks only the recorded questions:
  a registry lookup or a shape function per record, never a lowering.
- Catalog initialisation. `KernelSpecRegistry` resolves rows from op definitions: descriptor hash, traits, placement,
  output count and the native-accepted integral signatures (`nativeRowSampleOutputType`). It does so through the
  same oracles under an init tape. That tape's digest is a process constant, recorded as `catalogOracles` and
  compared on load without replay.
- Memoisation. An oracle answer is memoised only inside its oracle, below the recording point, so a cached answer
  is still recorded. Emitter-side caches hold kernelspec values only.
- Enforcement. The emitter directories must not name the registry, op objects, shape functions, `Environment`,
  `getenv`, `getLaunchDims` or `BlasHelper`. A configure-time token rule in `CheckLoweringAbiClosure.cmake`
  fails the build when a hashed file does. Only `graph/dispatch` code, which is not hashed, evaluates oracles.
- Scope. Only a layout keyed before emission sets the gate. Triton keys the emitted TTIR text
  (`computeDiskCacheHash`), so every oracle answer is already in its key and its layout leaves the gate unset.
  Vulkan keys the pre-lowering carrier, because a bundle runtime without the MLIR compiler must find its artifact
  without emitting.
- In-process hits. `VulkanPipelineCache`'s in-memory map is keyed by the same pre-lowering text. A runtime change
  to an oracle answer inside one process (an `Environment` numerics or TF32 toggle, a newly registered helper) is
  therefore served by the pipeline lowered under the old answer. Each live pipeline keeps its tape. An oracle
  epoch, advanced by every setter and registration that can change an answer, makes a hit replay the tape only
  when the epoch has moved since the pipeline was last validated. The steady eager path then pays one integer
  compare. This lands after the disk gate is verified.
- Cost. Existing entries carry no `emissionOracles` field and go cold once. That is intended: they were produced
  under unrecorded answers.
- Store refusal. Words without a tape (none bound) are not stored: no load could
  tell whether they are still what the runtime emits. Words that came from no lowering (the native test surface
  `vulkanSpirvStoreArtifact`) record the empty tape, which is honest: no emitter read anything.

Implementation (2026-11-24, round oracle-tape-v1):
- Files: `kernelspec/RuntimeOracles.h` with `impl/RuntimeOracleTape.cpp` (the tape, its scope and the catalog tape);
  `kernelspec/ValueText.h` with `impl/ValueText.cpp` (the one text codec, moved byte-identically out of
  `VulkanOpLowerings.cpp`; the carrier and the tape both use it); `dispatch/RuntimeOracleReplay.h`,
  `dispatch/RuntimeOracleLive.h`, `dispatch/SlotBinding.h` and `dispatch/impl/RuntimeOracles.cpp` (the live
  evaluations, the replay table, the store gate). `RowDispatchDescribe.cpp` moved to `dispatch/impl`, and
  `kernelspec/impl/NumericsPermission.cpp` was removed: its two definitions live with the other oracles.
- Oracles: op facts by name and by hash, VALUE-input conversion, shape-value inputs, legacy wrapper traits, row-call
  result shapes, the native sample-call output type, the native helper engine, environment variables, the
  approximate-transcendental and reassociated-fold permissions, the FP16 and TF32 contraction readings, fusion
  scoring, BLAS delegation, and two CUDA launch widths (fused GQA decode, fused causal softmax).
- Engine wiring: `vulkanLowerMlirToSpirv` binds the tape before it creates the pass manager;
  `VulkanSpirvModule::emissionOracles` carries it through the pipeline cache (live, evicted and exported pipelines);
  `VulkanSpirvDiskCache::layout()` sets `KernelArtifactLayout::oracleStaleReason`.
- Reach: the Vulkan explicit list dropped the legacy op wrappers, `LaunchDims.h`, `KernelSelectionEnvironment.h` and
  the dispatch-side headers. The hashed reach went from 669 to 641 files.
- Routed before the token rule: `ContractTemplates.cpp`'s host-build BLAS query is the `blas.hostGemm` oracle;
  `NativeTypePolicy.cpp`'s native dtype mask is the `native.dtypeMask` oracle; `KernelSpecConsistency.cpp`,
  `DerivedDelegationHelper` and `DelegationBackend` moved to `graph/dispatch` (their value accessors stayed as
  `kernelspec/ProgramCallAttributes`).
- What a tape holds: only reads made inside `VulkanOpLoweringPass`. The dispatch is resolved at recording time and
  serialized into the carrier, which the pre-lowering key already covers. In the pass, the main reader is the fold-order
  resolution (`dispatchFoldOrder` → `native*Order` → `resolveReduceBlock`), and it records only when the row's block tier
  names an environment override. A plain reduce (`reduceKernelBlock`, no override) therefore stores `eot1 0`. A row
  softmax (`softmaxRowBlock`) stores one `env.variable BLOCK_SIZE_SOFTMAX` record.
- Verified (2026-11-24, round oracle-tape-v1b):
  - Builds: Vulkan, CPU and CUDA native builds.
  - nd4j-vulkan, `VulkanDiskCacheTest`: all eight cross-JVM phases (cold, warm, rebuild, corrupt, bypass,
    binarymismatch, oraclemismatch, catalogmismatch).
    - Warm hits in 7 s against cold's 58 s, so the catalog digest is stable across processes.
    - oraclemismatch: an altered answer misses, recompiles and stores the true tape.
    - catalogmismatch: a reversed digest gives zero hits, and the true digest is stored back.
  - nd4j-vulkan, other classes: `VulkanLoweringAbiScriptContractTest` 42/42; `DiskCachesTest` and
    `DspLruModuleResidencyTest` 12, with one CUDA-only skip.
  - nd4j-cuda-12.9: `TritonDiskCacheTest` cold and rebuild; `DiskCachesTest` 2/2.

Amendment (2026-11-27, tape eot3):
- A query is complete or the tape refuses it. `native.rowSampleOutputType` named only the row and the dtype, while its
  answer is native's verdict on the call the row's sample makes. That call also depends on:
  - the row's iArg defaults, which a retyped copy changes (KernelLaneCoverage.cpp's output-type probes);
  - its signatures, which move the probe's input types while the row is being registered (KernelSpec.cpp's
    `synthesizeNativeIntegralSignatures`, then `resolveComputedIntegralDescription`);
  - its op and literals.

  The query now carries the iArg defaults and the call itself (`NativeSampleCallIdentity`, `dispatch/RuntimeOracleLive.h`:
  op hash, legacy type and number, every slot argument, each input's type and shape). Replay rebuilds a retyped copy
  from the registered row and the recorded defaults, and answers `call changed` when the rebuilt call differs. No other
  oracle's query changed.
- A second, different answer to one `(oracle, query)` THROWs (`EmissionOracleTape::record`). The conflicted marker
  (`eot1 conflicted`) is gone. It froze the catalog digest at a constant that silently stopped tracking catalog
  changes, and it stored nothing for a lowering without saying why.

  Inside a Vulkan lowering the THROW lands in the emission's `emitOpError`. Under the catalog tape it is
  `registerBuiltinKernelSpecs`' sticky failure, which names the oracle, the query and both answers.
- The tape version is `eot3`. Every entry stored under `eot2` goes cold once, by version and by the changed
  `catalogOracles` digest.

Amendment (2026-11-27, tape eot4):
- `native.dtypeMask` named the asked row, but its answer comes from the op's REGISTERED row (a program or copy of
  that row is answered from it). Its live memo was keyed by row address, the asked row's included, so a row built
  later at a dead copy's address was answered with that copy's mask.
- The query is now what the mask was derived from (`NativeDtypeMaskQuestion`, `dispatch/RuntimeOracleLive.h`):
  - a LEGACY tuple;
  - the registered row by name;
  - for a row the registry does not yet hold, each swept dtype's sample call;
  - or no source.

  Replay re-derives the answer from that same source. The memo is keyed by the op's descriptor hash, holds the
  registered row's name, and is read before the registry, so a known op never touches the registry's
  non-recursive mutex. An unregistered row is not memoized.
- No other oracle's query changed. The tape version is `eot4`.
- The catalog tape records op-definition facts only. Every `KernelSpecRegistry::add` runs inside the
  `registerBuiltinKernelSpecs` initialisation. No registration path reads `env.*`, `blas.*`, `launch.*` or
  `native.helperEngine`.

### 5. Progress

- Wave 1: landed and verified (Vulkan/CPU/CUDA builds; Vulkan and Triton disk-cache tests).
- Wave 2 batch 1 (2026-11-24): the following moved to `graph/dispatch`:
  - the runtime half of `IndexMovement` (`IndexMovementSlot`);
  - `KernelLaneCoverage` (and its `Slot` header);
  - whole: `ConstantSourceInput`, `SegmentEmissionIdentity`, `DynamicOutputExtents`, `DelegationCompletion`,
    `OpCoverageLedger`, `CoverageExemptions`, `RuntimeStateStaging`, `EagerTranslation`, `EagerDispatch` and
    `EagerMovementContracts`;
  - the eager and `SlotArgs` halves of `RecurrentLayerContract` and `NormContract`.

  The block-rearrange and reverse_sequence value describers became `graph/kernelspec/MovementContracts`. Vulkan
  closure: 691 → 669 files.
- Enforcement (`CheckLoweringAbiClosure.cmake`, both rows through the shared Vulkan data file):
  - Check 6, forbidden prefixes: no reached and no hashed file under `SD_LOWERING_FORBIDDEN_PREFIXES`
    (`include/graph/dispatch/`). The failure names the include chain.
  - Check 7, forbidden tokens: no source file in the emitter directories names an `SD_LOWERING_FORBIDDEN_TOKENS`
    identifier (`OpRegistrator`, `DeclarableOp`, `calculateOutputShape`, `Environment`, `getenv`, `getLaunchDims`,
    `LaunchDims`, `BlasHelper`) outside comments and string or character literals. A quoted `#include` counts.
    Identifiers match whole, so `fegetenv` is not `getenv`. Exemptions are ratcheted `<path>|<identifier>|<reason>`
    entries. The one entry is `math/platformmath.h`'s `SD_PRINT_MATH` debug trace, whose `getenv` only decides
    whether a stack trace is printed.
- Wave 2 batch 2 (2026-11-24): the runtime half of `ArtifactIdentity` became `dispatch/ArtifactIdentitySlot`; the
  KDT bit tables became `kernelspec/KernelDTypeBits`; the resolved-call attribute values became
  `kernelspec/ProgramCallAttributes`. `LaneSegmentAdmission.h`, `KernelSpecConsistency.cpp`, `DelegationBackend` and
  `DerivedDelegationHelper` moved to `graph/dispatch`. Checks 6 and 7 are on and green for both rows. The hashed
  reach no longer contains `DeclarableOp.h`, `OpRegistrator.h`, `Environment.h`, `system/config` or any
  `graph/dispatch` file: Vulkan closure 622 → 555 files, Level Zero 618 → 551.

## Consequences

- Editing a runtime source, or a header outside the emitter's closure, no longer moves the Vulkan lowering ABI.
  Stored shaders and bundles stay warm.
- Each wave that edits a hashed file moves the ABI once. That costs one cold compile per shader, and the move is
  intended.
- The explicit list can only shrink by deleting includes. It grows only when a new include reaches a new file, and
  configure then names that file.
