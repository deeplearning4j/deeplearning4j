# KernelSpec developer reference: Compiled artifacts and runtime shape tables

This file is detail for [ADR 0141](../../ADRs/0141%20-%20KernelSpec%20IR%20and%20lowering.md). The ADR states
the model and the main decisions. This file holds the rules, contracts, named types, per-case decisions,
implementation state and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code
cites those ADRs by number and anchor (`ADR-0184 decision 5`); a heading here carries the anchor text
literally, and the [index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git
history: `git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0191 | One artifact layer for every compiled engine | Accepted (2026-11-24, user ruling); implementation in progress. |
| ADR-0194 | Compiled kernels read runtime shape info | Proposed (2026-11-24). |

## One artifact layer for every compiled engine (ADR-0191)

**Former status:** Accepted; implementation in progress. Amends ADR-0141 §5 (Caching) and implements ADR-0138 P6.1. Supersedes the engine-private cache sections of ADR-0115 and ADR-0175.

Each engine kept its own disk cache, LRU (least-recently-used) set, compile pool, segment cache and DynamicShapePlan (DSP) branches. The rule: no emitter framework keeps its own machinery; at most it implements one common interface. Compilation is only cached, and tests evict only the kernel under test.

### 1. What an engine supplies

An engine implements `compile`, `load`, `unload` and `launch`, optionally `recordReplay`, its identity function as key, and its layout (file prefix, payload extension, application binary interface (ABI) values, directories).

### 2. What exists once

- `KernelArtifactStore` (`graph/KernelArtifactStore.h`) is the disk tier for every engine: it gates `cacheAbi` and `loweringAbi` in `.meta` and stores payload first, `.meta` last.
- One residency LRU, compile pool, segment key, compiled-segment cache and compile audit, behind one generic `GraphBackend`.

### 3. Caches stay warm (ADR-0191 §3)

- Keys and file names are unchanged, except NVRTC (NVIDIA runtime compilation) and PTX (ADR-0175), whose v1 `.jitc` entries move once to `<replay root>/jit/<engine>/jit_<sha256>.<payload>` + `.meta` + `.src`.
- Cache code is never part of a lowering-ABI closure; Vulkan's lowering is its own closure root.
- A test evicts only its own cold key, in memory and on disk. No test disables a cache.
- Supersedes: a whole-directory listing on every store. The store keeps a per-directory byte tally and lists only at the first store there, on a budget change, when the tally exceeds the budget, or after a sixteenth of the budget was stored since the last listing.

### 4. Phase order

Each phase deletes the engine's private copy once its gate passes. Phase 1 keeps Triton's TTIR byte-identical (ADR-0136 D.5).

### Layouts and bundles (ADR-0191 phase 2)

- NVRTC/PTX: implemented. `JitArtifactDiskCache` loads and stores through the store (`jitArtifactLayout`).
- Level Zero: implemented, configure-checked only. Layout `levelzero_spirv` (prefix `lzspv_`, payload `.spv`, `.meta` with `entryPoint`, `spirvWords`, `artifactSha256`, `targetProfile`). The key is SHA-256 over the post-emission MLIR text and `SpirvTargetProfile`. `compileAndLoad` splits into `lowerToSpirv` and `loadSpirv`, so a hit skips the MLIR pipeline.
- Bundles: implemented. `KernelArtifactStore::exportBundle`, `importBundle` and `inspectBundle` are the one exporter. Supersedes the Triton PTX-forward-compatibility arch rule, which refused AMD and Intel arches; the Triton key mixes the architecture.

### One module runtime and one registry (ADR-0191 phase 3)

- `GraphBackend::invalidateCacheForSegments(segments)` is a no-op virtual that Triton, NVRTC and PTX override; the CUDA plan calls it at four eviction points.
- `graph/CompiledSegmentRegistry.h`: one weak registry (`CompiledSegmentRegistry<Artifact>`) and one locked `CompilationAuditStore` for six backends. This fixes an unlocked `lastCompilationAudit_` read in MLX and NNAPI.
- `GpuKernelLauncher` owns every CUDA module load, launch and unload call; failures report through `DSP_DIAG`.

### Legalization and one SPIR-V pipeline (ADR-0191 phase 7)

- `addSpirvLegalizationPasses` (declared in `VulkanOpLowerings.h`) orders legalization from the target profile alone, for Vulkan and Level Zero alike.
- Level Zero gains NoContraction on float arithmetic and admits flushing tiers `levelzero:xe-lp-ftz`, `xe-hpg-ftz` and `xe-hpc-ftz` (native tier minus DENORM).
- The dead `MLIREngine` GPU and SPIR-V pipelines are deleted; the host pipelines merge into `buildHostCPUPipeline(pm, options, armTarget)`.

**Implementation state:** Phase 1, the NVRTC/PTX and Level Zero disk tiers, the bundles and the phase 7 changes are implemented. Phase 3 part 1 is syntax-checked on cpu, cuda and vulkan, native builds pending; the CUDA module runtime is drafted. Gates: KernelSpec conformance, the engine's disk-cache tests, and the DSP regression gate for CUDA phases.

**Open work:** phases 4 to 6 (no status recorded; `DeviceProfile` becomes the only capability record); folding the registry into the residency LRU; Vulkan's `VerifiedBundleArtifact` directory; `ArtifactIdentity` as a store gate; the Level Zero native binary tier (`zeModuleGetNativeBinary`, design only); Level Zero hardware verification, including whether the Intel graphics compiler (IGC) accepts the float-controls modes.

**Rejected alternatives:** a `BASE vulkan` field for the Level Zero lowering row (not needed); copying Vulkan's file list into that row (it would drift); `HAVE_VULKAN` as the Level Zero variable gate (KernelSpec files test it outside the admitted form); a per-process program identity as the disk key (it cannot name a disk entry).

## Compiled kernels read runtime shape info (ADR-0194)

**Former status:** Proposed. Amends ADR-0115 (Vulkan SPIR-V and pipeline disk cache), ADR-0191 (one artifact layer
for every compiled engine) and ADR-0192 (Vulkan lowering ABI hashes the emitter only).

Compiled lanes (NVRTC, PTX, Triton, Vulkan, Level Zero) bake extents and row counts into emitted text, so each new size
recompiles, and a baked threshold can return a wrong result when baked and live extents disagree. Decision: no extent,
stride, offset, row count or element count, nor any value derived from them, is a constant of emitted text. Compiled
kernels read them at run time from one shared shape table. Structural values (rank, axes, permutations, dtypes) stay
constants.

### 2. Shape table (ADR-0194 section 2)

- `graph/kernelspec/RuntimeShapeTable.{h,cpp}` define the layout, part of the hashed lowering ABI (ADR-0192). Words are
  little-endian: INT32 for the narrow index class, INT64 for the wide class.
- One record per slot input, then per slot output: `[offset, extent_0..extent_{r-1}, stride_0..stride_{r-1}]`. Word
  positions depend only on ranks.
- The table is a `RUNTIME_STATE` operand (`RuntimeStateContent::SHAPE_TABLE`), refreshed before every replay and kept
  out of graphs and plan-cache keys.

### 3. Templates read the table (ADR-0194 section 3)

- Templates read words as runtime `Value`s; runtime conditions use `Gate::runtime`. No new `ExprOp` is added.
- `exactIndexLiteral`, `indexDigits` and `indexCompose` take table values; the unit-extent elision is dropped.
  `Emitter::loop` and `TypedRegionEmitter::loop` take runtime trip counts.
- Families convert one at a time, each verified on every lane that admits it. A lane without runtime-state binding
  declines the family and never caches it per size.

### 4. Extent-dependent decisions move to launch (ADR-0194 section 4)

- **Algorithm choices** become a runtime branch or variants selected at launch, through one shared function for
  `StageSchedule`.
- **Admission bounds** (`kScatterIndexOwnerWork`) stay admission checks and never enter artifact text or identity.
- **Index width** (`IndexWidth.h`): i32 when every live element position and row count fits 32 bits, else i64. A device
  without 64-bit integers rejects an i64 launch before execution, never truncating or falling back.

### 5. Lane conversion (ADR-0194 section 5)

- Runtime-state sites that classify content as "generator, else scalar" name `SHAPE_TABLE` explicitly (phase 1).
- Lanes stop folding `SlotOperand::shape` and `strides` into text. Vulkan and Level Zero fold the staged offset table
  into the shape table (phase 2). Vendor-runtime lanes (ACL, NNAPI, oneDNN Graph) configure objects from the live shape.
- **Runtime-bounded `LOOP`** takes a runtime trip count; a lane that cannot lower it rejects it by name at admission.
- **Stage row counts.** `KernelStage::rowExtents` names `{argument, axis}` references. Admission requires a SHAPE_TABLE
  and a live product equal to `rows`. A runtime-count stage always takes the loop form.
- **Loop bodies (section 5a, deferred).** Ruled: no loop-body restatement of extent leaves lands until a consumer exists.

### 6. Artifact identity (ADR-0194 section 6)

The identity is the program, operand dtypes and ranks, the index-width class, the schedule class, and the device profile
(ADR-0191). It contains no extent, stride, offset, row-count or element-count value. Disk keys keep hashing extent-free
module text. `VULKAN_SPIRV_DISK_CACHE_ABI` and `SdxModelCompiler.VULKAN_SPIRV_CACHE_ABI` move from 11 to 12.

- **Baked-extent set (section 6a).** Until every program reads extents from the table, identity adds exactly the extent
  values the module bakes. Execution fails closed when a recorded value disagrees with the live call.

### 6b. Segment-key identity is binding identity (ADR-0194 section 6b)

The segment key (`computeSegmentShapeKey`) and the binding check (`matchesLiveBinding`) must state the same identity. A
runtime value in either one recompiles per value.

- `kernelspec::compilationIArgs(dispatch, live)` in `RowDispatch.h` is the only rule for runtime IArgs: sampling seed
  (positive -> 1, context -> 0), generated offset (-> 0), and `SHAPE_TABLE` size arguments (positive -> 1, or the first
  wide value). Segment keys mix that rule, never raw IArgs.

### 6c. One identity projection: `canonicalBindingLayout` (ADR-0194 R4, ADR-0194 section 6c)

- `compilationSlotDescriptor` keeps real extents and strides for emission. Keys and binding checks see them only through
  `graph::canonicalBindingLayout`.
- `BakedExtentDeclaration` (`GraphBackend.h`) holds a `kExtent | kStride` mask per (operand, axis). `every()` is the
  default for a missing record. An axis specialized on anything finer than {0, 1, >1} counts as baked; when unsure, it
  is baked.
- Unbaked extents project to class 0, 1 or many; unbaked strides to a sentinel; the element-wise-stride word always to a
  sentinel, since no emitter reads it.
- The first narrowing, CPU MLIR `CPU_MLIR:MAP`, serves one artifact across extents only when the live arrays keep the
  relations the program reads extents under and the live table fits the compiled width class; otherwise it recompiles.

### 6d. One emission identity before lookup (ADR-0194 section 6d)

- `kernelspec::CompilationIdentity` (`graph/kernelspec/EmissionIdentity.h`) writes canonical bytes: a versioned prefix
  (`nnapi-central-compilation-descriptor-v4`), the slot range, then each compiled descriptor.
- No identity or cache key holds a `KernelSpec` address. Program names come from `programIdentityName` or
  `registerProgramIdentity`; unknown programs and conflicting names THROW with no fallback.
- All three consumers declare `every()`. `bakedBeyondDeclaration` names the first (row, axis) that a record bakes beyond
  its declaration.

### 6e. Alternative sample sets state longer calls (ADR-0194 section 6e)

- `KernelSpec::alternativeSampleInputShapes` states further calls of a row: its own call at other extents, or a longer
  call with optional operands. A set states at least the row's operand count (`KernelSpec::validate`).
- Operands that native reads only under an integer or boolean argument state their call arguments too
  (`alternativeSampleIArgs[i]`, `alternativeSampleBArgs[i]`, `alternativeSampleLiterals[i]`,
  `alternativeSampleSArgs[i]`).
- **Supersedes:** the "same arity" wording in the `KernelSpec.h` comment on `alternativeSampleInputShapes`.

**Implementation state:** Proposed. The source does not state which phases have landed.

**Open work:** family-by-family conversion; dynamic-bound checks for Triton pipelining and SCF-to-SPIR-V; a range fact
for products of extents; a test owed for any declaration narrower than `every()`; the CPU MLIR `MAP` narrowing and its
section 7 amendment (not here).

**Rejected alternatives:** folding every bound extent into an artifact key (one compile per extent); a key with no extent
component (silent wrong results); per-size artifacts for ACL, NNAPI and oneDNN Graph.

### 6g. Slice-gradient windows are runtime values (ADR-0194 section 6g)

A row declaring `KernelSpecBuilder::sliceWindowScatter(form)` is the slice-window MAP. Axis a holds a hit where
`q = (c - begin) / stride` is exact and `0 <= q < count`; a hit reads dL/dz at `q`, otherwise zero. `begin`,
`stride` and `count` are `ARG_PARAM(SLICE_WINDOW_*)` leaves on the SHAPE_TABLE, computed only by `ops::sliceWindow`
or `ops::resolveStridedSliceBpWindow`. A refresh that changes the axis map, broadcast or empty form must throw.
The identity `sliceWindow:r<rank>:m<axisMap|b>:<form>[:empty]` holds no control value.

### 6h. A row-call part reads its extents from the composite's table (ADR-0194 section 6h)

A part's plan-fixed SCALAR_INTEGRAL values are runtime state, not constants. They are hoisted into the composite's
`SHAPE_TABLE` and read through `integralScalarArgumentWord`. A part's identity holds neither M nor N.
`stagedRowCallPart` refuses unsupported sources, each with a typed reason.

A source the node binds to the composite's own iArg, read as it is (`ArgBinding::Kind::PARENT_IARG`, no `boolToInt`,
no window or bArg read), is not refused: it is hoisted as a composite-own source (`IntegralScalarSource::part = -1`,
`ordinal` the parent iArg, the binding's default as its default), so `integralScalarValues` evaluates it against the
composite's live iArgs on every call and the part's identity still holds no value. dilation2d's
`extract_image_patches` part reads its strides and rates this way. Any other execution-bound source (a converted or
negated flag, a tArg, an input scalar) stays refused.

A composite binds the kernel status record itself when one of its parts claims one (`appendKernelStatusRecord` in
`describeRowGraphNodes`): a part's stage records into the composite kernel's record, never into one of its own.

### 6h. Whole-space token programs are extent-independent in structure (ADR-0194 section 6h)

speculative_verify's whole-space program states its K draft rounds as tensor ops over the [K] axis, so no extent
enters a graph.

### 7. Phases (ADR-0194 section 7)

Each phase passes `CheckLoweringAbiClosure -P` (vulkan, levelzero) and lands green before the next.
Runtime divisors put 64-bit divide chains into module text (the NVIDIA 570.144 miscompile class).

1. **ABI:** `RuntimeShapeTable`, `RuntimeStateContent::SHAPE_TABLE`.
2. **Lane addressing:** one lane at a time.
3. **Family conversion:** one family at a time, after every admitting lane finishes phase 2. Every "has runtime
   state" check first reads `dispatchDrawsRuntimeState`. Order: segment_softmax (INC-f0fdb2a808ad), then scatter
   (INC-d3ce26e2c5e4); ORDER is in scope.

#### 4. Identity cut (ADR-0194 phase 4)

Structural segment keys replace `shapeKey`; fingerprints reduce to rank and dtype; disk-cache ABIs bump.

### Per-lane conversion behind a capability (ADR-0194 section 7)

A family every lane shares may convert on one lane first, behind a capability in that lane's `DeviceProfile`.
Other lanes keep byte-identical kernel text. The capability is deleted once every admitting lane reads the table.
First instance: MAP on CPU_MLIR, `DeviceProfile::mapExtentsFromShapeTable`. An eligible MAP has every output at the
index space's shape, none summed, no index, shifted, gathered or value-baked input, and no `OUTPUT_COORD`,
`OUTPUT_EXTENT`, `INPUT_SHIFTED`, `INPUT_GATHER`, `INPUT_LAST_AXIS_AT` or `REDUCE_POSITION` in its body.

**Implementation state:** Held (constant) window controls are covered for both ops. Only phase 1 is recorded as landed.
**Open work:** runtime window controls and dL/dz of another shape decline today with typed reasons; the first needs
in-kernel normalization equal to `_preprocess_strided_slice`, the second an order-aware (C or F) flat pairing that
keeps dL/dz extents out of identity. Phases 2 to 4 are not recorded as complete. MLX and OpenVINO still compile per
extent for speculative_verify K = 1 and K = 4.
**Rejected alternatives:** a LAYOUT SLICE program with baked controls; a LAYOUT scatter mode with the same baked
controls (option B').

### Range SHAPE_TABLE rules cited by code

The ADR text labels only R4 (`canonicalBindingLayout`). Code also cites R1, R2 and R5. The statements below are
reconstructed on 2026-12-11 from `RowDispatch.h`, `RowDispatchRuntimeState.cpp` and `KernelLaneTables.h`.

#### One SHAPE_TABLE per range kernel (ADR-0194 R1)

A fused range binds one table for its kernel when any member carries one. A member's own SHAPE_TABLE is not a range
argument. `appendRangeShapeTable` appends the operand after the plan's other runtime operands, as a
`RuntimeStateSource` named `kRangeShapeTable`, and resolves each member's own table input to it. Its records name the
range kernel's tensor inputs, then its outputs, in kernel numbering; an internal edge is no argument and has no
record. Its width class is WIDE when any member's own table is. `LaneTableTraits::bindsRangeShapeTable` states whether
a lane's binder stages the table. On every other lane `admitDispatchRange` declines a range of several members holding
a table, and each such member runs as its own dispatch. Witness: `RangeShapeTableWitnessTest`
(`rangeScalarIdentityVerdict`).

#### Each member owns its argument words (ADR-0194 R2)

`DispatchKernel::memberArguments` gives, per member in member order, the span `[start, end)` of table argument words:
the member's `shapeTableIArgs` sizes first, then one word per `SCALAR_INTEGRAL` source in ordinal order. Members own
consecutive spans, so the range's one table holds every member's words once. While it emits, a lane reads the words of
the active member (`activeRangeMember()`), set by the `RangeMemberScope` that `emitAdmittedDispatchRangeStage` opens
around each member. With no scope open the answer is 0, a dispatch's one member.

#### The range table's words (ADR-0194 R5)

`rangeShapeTableWords` writes each record from the kernel's described tensor operand (offset 0, because every lane
binds view-shifted pointers), then each member's argument words from that member's own live iArgs. It throws when a
word does not fit a NARROW table, never truncating, and when the spans do not describe the members.
