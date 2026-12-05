# ADR 0194: Compiled kernels read runtime shape info

## Status

Proposed (2026-11-24). Amends ADR-0115 (Vulkan SPIR-V and pipeline disk cache), ADR-0191 (one artifact layer for
every compiled engine) and ADR-0192 (Vulkan lowering ABI hashes the emitter only). Generalizes INC-f0fdb2a808ad
(segment_softmax recompiles per size) and covers INC-d3ce26e2c5e4 (scatter owner-work threshold).

## Context

A libnd4j op does not know its extents when it is written. `DeclarableOp::calculateOutputShape` derives the output
shapeInfo at run time from the input shapeInfos and arguments. A native kernel receives every operand's shapeInfo
(rank, extents, strides, offset, order, flags) as runtime data and indexes through it (`INDEX2COORDS`, `shape::`
helpers). One compiled native kernel serves every size.

The compiled lanes do not follow that model. Their emitters take extents as compile-time constants:

- `SlotOperand::shape` / `strides` (`kernelspec/SlotDescriptor.h:66`) are copied from a live, plan-cached or sample
  shapeInfo by `operandOfShapeInfo` (`RowDispatchDescribe.cpp:83`). Emission reads them as values.
- `exactIndexLiteral` (`OrderTemplates.h:84`) turns extents and strides into `ExprGraph` constants. Loop bounds go
  through `Emitter::loop(LongType rounds, ...)` (`KernelTemplates.h:1702`) and `TypedRegionEmitter::loop`
  (`RowDispatchTemplates.h:2089`) as literal trip counts. Stage row counts, `rowValid` guards and grids are literals.
- `OUTPUT_EXTENT` (`KernelExpr.h:560`) is documented as "a constant of the lane's own IR, folded from the shape the
  lane already holds".
- The index-width choice (`IndexWidth.h:64-117`) is made from baked shape, stride and literal values
  (`TritonKernelExprLane.cpp:3019`, `VulkanSpirvLowering.cpp:142-171`, `ShapeConstantStageHooks.h:168`).
- Algorithm choices compare extents against constants at emission time (`kScatterIndexOwnerWork`,
  `ScatterIndexTemplates.h:67`, checked at `:463`, `:667` and `:858`).

Per lane:

- **NVRTC / PTX.** `JitGraphBackendCommon.h:51-65` states the ABI: strides arrive at run time in `JitDims`, but
  "shapes and the stage's row count are baked into the kernel text". `jitSegmentBindingFingerprint` folds shapes,
  and execution rejects a shape mismatch (`JitGraphBackendCommon.cu:1150`).
- **Triton.** `tt.func` takes an i64 `argTable` of buffer pointers. Extents and strides are TTIR constants
  (`TritonGraphBackend.h:132`).
- **Vulkan.** Memref types carry static element counts. The carrier text (`nd4j-slot-v8`) encodes the shapes.
  `VulkanRuntimeStoragePass` (`SpirvPassPipeline.cpp`) folds dim queries to constants and rejects dynamic strides
  and offsets. `vulkanModuleNeeds64BitIndex` treats any dynamic value as wide. Element offsets are already runtime:
  `VulkanSegmentRecorder.cpp:1238-1259` stages one i64 per tensor argument and refreshes it before every replay.
- **Level Zero.** Lowers through the same SPIR-V legalization (ADR-0191 phase 7), so it inherits all of the above.

Every cache identity carries extents, though not always all the extents the module bakes:

- `JitSegmentCacheKey` and Triton's `SegmentCacheKey` include the DSP `shapeKey` (`computeSegmentShapeKey`,
  `NativeDynamicShapePlan_segments.cpp:680`). The `shapeKey` is not a complete extent identity. Symbolic shapes are on by
  default (`DspConfig.h:71`). After the two-observation warmup, the range-based key skips the value of a dimension it
  saw vary (`SymbolicShapeRanges.cpp:182-189`). The caller mixes strides with a singleton axis's stride normalized to
  0 (`NativeDynamicShapePlan_segments.cpp:911-916`). So within one plan, two calls that differ only in such an extent
  can share a `shapeKey`, for example a batch-1 tensor whose second axis varies.
  - NVRTC and PTX also require `jitSegmentBindingFingerprint` equality. It folds every bound extent
    (`JitGraphBackendCommon.cu:504-514`), so they recompile, or fail closed at execution
    (`JitGraphBackendCommon.cu:1105-1108`).
  - Triton's key has no extent component (`TritonGraphBackend.h:723-760`).
- Every disk key hashes module text that embeds the extents: the CUDA source, TTIR, or the Vulkan MLIR carrier.

The result is one compile per size. Decode-time shapes, ragged batches and segment ops (INC-f0fdb2a808ad) recompile
for each new extent. An extent-dependent algorithm threshold also becomes a correctness hazard when the baked
extent and the live extent disagree (INC-d3ce26e2c5e4).

The precedents for runtime shape data already exist: NVRTC `JitDims` strides, the Vulkan staged offset table and
the Triton `argTable`. Each solves one piece of the problem, separately, in one lane. This ADR replaces them with
one shared contract.

## Decision

### 1. Extents are runtime values

A compiled kernel reads every operand's extents, strides and element offset, and every stage's row count, at run
time from the live shapeInfo. That is the same data a native kernel receives. No extent, stride, offset, row count
or element count is a constant of emitted program text. Neither is any value derived from them.

### 2. One shared shape table, carried as a runtime-state operand

`graph/kernelspec/RuntimeShapeTable.{h,cpp}` define the layout. They are part of the hashed lowering ABI (ADR-0192)
and take no runtime or dispatch includes (closure checks 6 and 7).

- **Table format.** One table of little-endian words per dispatch: INT32 under the narrow width class, INT64 under
  the wide one (section 4).
- **Operand records.** One record per slot input (slot order), then per slot output (slot order). A record is
  `[offset, extent_0..extent_{r-1}, stride_0..stride_{r-1}]`, where `r` is the operand's rank.
- **Derived values.** A stage's row count, a scratch length and a TAD count are not stored. The program computes
  them from table words, as a native kernel derives them from its shapeInfo. This keeps the table independent of
  how a lane stages the program (`dispatchStages` depends on the lane's traits). The host computes the same values
  from the live shapes for grids and scratch allocation.
- **Word positions.** The word index of every field is a function of the operand ranks only
  (`RuntimeShapeTableLayout`). A template therefore names a word with a constant index, and no extent value is
  needed to compute a position.

The table reaches the kernel as a `RUNTIME_STATE` operand with a new `RuntimeStateContent::SHAPE_TABLE`. Every
lane already binds runtime-state operands as kernel arguments. The plan already refreshes them before every replay
and keeps them out of graphs and plan-cache keys (the `POSITION_WORD` contract). `runtimeStateBytes` serializes the
table from the dispatch's operand shapes and strides. A plan's extents are fixed for that
plan, so its table bytes are too. Several plans share one artifact, and each binds its own table.

The record's offset word is the operand's element offset from the pointer the lane binds. It is 0 for a lane that
binds view-shifted pointers. Vulkan currently carries offsets in its own staged offset table
(`VulkanSegmentRecorder.cpp:1238`), and phase 2 folds that table into this one.

### 3. Templates read the table

- **Reading words.** A template reads a word the way it already reads a runtime scalar:
  `io.read(slot.inputs.size() + state, {io.constant(word)})`. This gives a runtime `Value`, and index programs
  combine it through `ix.map`. Runtime conditions go through `Gate::runtime`. No new `ExprOp` is needed, so no lane
  gains a leaf.
- **Literals.** `exactIndexLiteral` / `indexDigits` / `indexCompose` callers take their extents and strides as
  table `Value`s in place of literals. A unit-extent elision (`extent == 1` gives digit 0) is a size
  specialization. The runtime arithmetic is exact without it (`x % 1 == 0`), so it is dropped.
- **Loops and guards.** `Emitter::loop` and `TypedRegionEmitter::loop` take a runtime trip count. `rowValid` guards
  and grid-stride bounds compare against the stage's row count, computed from table words.
- **`OUTPUT_EXTENT`.** It is lowered by each lane from the output's record, and no longer from a folded constant.
- **Opting in.** A dispatch appends the `SHAPE_TABLE` operand when its template family reads it. Families convert
  one at a time, each verified on every lane that admits it.
- **Unchanged.** A quantity that is genuinely structural stays a constant of the program: rank, axis numbers, axis
  sets, permutation orders, tile and block sizes, and the dtype of every operand. These are not extents.
- **Keyed operand values.** `SlotOperand` values that are keyed (`valuesKeyed`) stay in identity only when they are
  structural: axis lists or permutations. A keyed value that only sets a size, such as a reshape target or a tile
  count, flows through the output's runtime extents like any other size.

### 4. Extent-dependent decisions move to launch

- **Algorithm choices.** An emission-time comparison between an extent and a constant becomes one of the
  following:
  - a branch inside the kernel on the runtime value; or
  - a set of program variants, named by algorithm rather than by size, with the variant selected at launch from
    the live shapeInfo.

  The `StageSchedule` lanes-per-row choice follows this rule. The selection is one function in the dispatch layer,
  shared by every lane.
- **Admission bounds.** A bound that declines a call to native is a different case from an algorithm choice. One
  example is `kScatterIndexOwnerWork` (INC-d3ce26e2c5e4): its owner-computes program reads rows times elements.
  Such a bound stays an admission check on the described shapes. DSP plans are per shape, so each plan is admitted
  against its own extents. An artifact is shared only among plans that each passed admission, and the bound never
  enters the artifact's text or identity.
- **Index width.** Two classes, i32 and i64 (`IndexWidth.h`). The class is part of artifact identity, because the
  arithmetic type differs. It is chosen at launch: i32 when every live operand's greatest reachable element
  position and the stage row counts fit in 32 bits, i64 otherwise. A device without 64-bit integer support
  (a Vulkan profile without `Int64`) admits only the i32 class and rejects a launch that needs i64. It rejects it
  before execution with the reason. That launch is never truncated and never falls back.
- **Range facts for the SPIR-V legalization (Vulkan and Level Zero).** One range prover
  (`VulkanIndexRangeProver`: `mlir::dataflow::IntegerRangeAnalysis`, sound at a 32-bit index only along slices whose
  index values fit 32 bits) decides two things. A builtin-derived row widens unsigned when it is provably
  non-negative. A 64-bit division or remainder takes the 32-bit instruction alone, with no guard and no 64-bit
  fallback, when both operands provably fit. A run-time extent is a memory load the analysis cannot bound, so the
  emitter states the class's fact on it (`kSpirvIndexRangeAttribute`): a NARROW table's extent words lie in
  `[0, INT32_MAX]`. A product of extents gets no statement until the classifier checks the stage row counts as this
  section requires (its one caller passes none today; tracked separately). Until then such a product keeps its
  signed widening and its guarded division.
- **Grids.** The host computes grids at launch from the live row counts. Vulkan records them when it records the
  command buffer.

### 5. Lane conversion

The templates need nothing from a lane beyond what it already provides: binding a `RUNTIME_STATE` operand and
reading it. Each lane must still make three changes:

- **Content classification.** Every lane-side runtime-state site that classifies content as "the generator, else
  a scalar" (for example `GpuRuntimeStateBinding.cu`, `JitGraphBackendCommon.cu:776`,
  `RowDispatchRuntimeState.cpp`, `RuntimeStateStaging`, Vulkan, Level Zero) names `SHAPE_TABLE` explicitly. This
  lands in phase 1.
- **Lane-internal addressing.** A lane's own operand addressing (how it turns a position into an operand address)
  stops folding `SlotOperand::shape` / `strides` into its text and reads the table instead:
  - **NVRTC / PTX.** `JitDims` and the baked shapes give way to table reads. The fingerprint
    (`jitSegmentBindingFingerprint`) stops folding extents. The shape-mismatch rejection at
    `JitGraphBackendCommon.cu:1150` becomes a rank-and-dtype check.
  - **Triton.** The baked-stride path (`TritonGraphBackend.h:132`) gives way to table reads. `tl.arange` block
    sizes stay compile-time tile parameters.
  - **Vulkan / Level Zero.**
    - Memref types become flat `memref<?xT>`.
    - `VulkanRuntimeStoragePass` and `SpirvRankZeroViewOffsetPass` accept dynamic sizes.
    - The staged offset table folds into the shape table.
    - The carrier stops encoding extents and strides (`nd4j-slot-v9`).
    - `vulkanModuleNeeds64BitIndex` gives way to the launch-time width class.
  - **CPU MLIR, CPU kernel-expression and reference lanes.** Read the table like any runtime-state operand.
  - **OpenVINO, MLX, StableHLO/PJRT.** These IRs express shapes their own way: OpenVINO dynamic `PartialShape`, MLX
    runtime shapes, StableHLO `dynamic_*` ops and bounded dynamism. Each lane binds the table like any other input.
  - **ACL, NNAPI, oneDNN Graph.** These configure a vendor runtime object rather than emit an artifact of ours.
    They configure it from the live shape at launch, the way a native op passes runtime `m, n, k` to cuBLAS, so no
    per-size artifact of ours exists to cache.
- **Runtime-bounded `LOOP`.** `TensorTokenArgs` gains a runtime trip count: a lane `Value`, held apart from
  `bound` because `bound` also feeds CHUNK/BELOW/OFFSET position arithmetic. `Emitter::loop` gains an overload
  that takes it. Each lane lowers it with the construct it already emits:

  | Lane | Lowering | Runtime trip count |
  |---|---|---|
  | NVRTC | `NvrtcKernelExprLane.h` `repeat` | C `for` against the register |
  | PTX | `PtxKernelExprLane.h` `repeat` | `setp.ge.s64` against a register |
  | Triton | `tokenLoop` | `scf.for` upper bound as an SSA value; pipelining with a dynamic bound to be verified |
  | Vulkan and Level Zero | `SpirvSimtLane.h` `vulkanTensorLoop` | `scf.for` with an `index_cast` upper bound; SCF-to-SPIR-V with a dynamic bound to be verified |
  | CPU MLIR | `CpuKernelExprLane.cpp` `kexprLoop` | `scf.for` with an `index_cast` upper bound |
  | OpenVINO | `tokenLoop` | `ov::op::v5::Loop` trip-count input from an `Output` |
  | StableHLO | `stableHloLoop` | `stablehlo.while` limit as an SSA value |
  | Reference | `tokenLoop` | host loop over the value read back |
  | MLX | `tokenLoop` | Unrolls on the host, so it needs the plan-time value |
  | oneDNN Graph, ACL | — | Already reject or never reach `LOOP` |

  A lane that cannot lower the runtime form rejects it by name at admission.
- **Admitting families.** A lane that does not yet bind runtime-state operands declines a converted family with
  that reason until it does. It never caches the family per size.
- **Shared addressing hooks.** `RowDispatch.h` section 5a gains a pair of hooks, `argumentExtent(argument, axis)`
  and `runtimeExtents(argument)` (detected by `HasArgumentExtent`). A lane that declares them also declares
  `argumentStride`. Each lane reads the kernel's records once, at kernel entry, with `readKernelShapeTable`, through
  its own `loadTensor` and `LaneIndexBridge`. `DispatchKernel::shapeTableInput` and `shapeTableLayout` say where the
  records are. For an argument whose record the table holds:
  - `coordinatesInside` compares against the runtime extents;
  - `stridedElementOffset` keeps unit axes (a unit extent is a value of the call, not a constant of the text);
  - the CPU MLIR lane's `argumentBase` is the runtime `-low`. It uses the same per-axis terms as `stridedSpanOf`, which
    `FusedKernelAbi` uses to shift the pointer on the host.

  The record's offset word is not added: every lane's pointer already points at the view's origin.
- **Stage row counts.** A stage whose row count is derived from extents names them. `KernelStage::rowExtents` lists
  `{argument, axis}` references in section 5a's numbering, and the count is the product of those extents. The
  converting family fills the list (for example z's extents for a row-shaped segment program); an empty list keeps
  the plan-time `rows`. One template helper, `stageRowCount`, multiplies the lane's `argumentExtent` values.
  `dispatchStages` admits a stage that names extents only:
  - on a lane that declares `LaneTableTraits::stageRowsFromShapeTable`;
  - when the dispatch carries a SHAPE_TABLE;
  - when every reference names a slot input or output the table records;
  - when the live product equals `rows`.
  The host keeps computing grids from the live dispatch's `rows`. Every lane emits the row bound before the row body,
  so a lane reads the table, which is uniform across rows, ahead of its row loop. Per lane:
  - **NVRTC.** The table read and the count are hoisted to kernel scope, after the declarations. The
    `__row < bound` header reads the count.
  - **PTX.** The table read moves to the prologue. `setp.ge.s64 kp0, krow, bound` compares against the count's
    register.
  - **CPU MLIR.** The `sd_mlir_kernel_rows_` loop opens in `bindSlot`, after the table is read in the calling
    function, with the count as its `stop`. The outlined body binds its pointers and reads the table again. A
    runtime-count stage always takes the loop form: whether `rows == 1` is a value of the call, so inlining a single
    row would make the text depend on the extent.
  - **Reference.** It runs the live `rows` invocations, which admission proved equal the product.
  - **Triton.** The `stage.rows` splat compares against an SSA value. The grid-stride `scf.for` bound becomes a
    runtime row-group count and its step the program count. The launcher's grid comes from the live `rows`, not from
    the value stored at emission.
  - **Vulkan / Level Zero.** The row guard compares against the value; the recorder computes the dispatch grid.
  Level Zero's replay identity hashes `stage.rows` (`LevelZeroReplayHandle.cpp`); for a runtime-count stage it
  hashes `rowExtents` instead.

  `stageGeometry` (the schedule class) stays a launch-time selection over the live `rows`, and its result is part of
  the identity.

### 5a. Extent leaves inside a loop body (deferred)

A body's `INPUT_EXTENT`, `OUTPUT_EXTENT` and `ARG_PARAM` leaves are restated for each call into `SCALAR_INTEGRAL`
values by `resolveCallScalars` (`RowDispatchSelect.cpp`). Two places decline them inside a loop:
- the restatement declines inside a `BOUNDED_LOOP`;
- `resolveFlatGathers` declines a loop body that reads operands.

Ruled 2026-11-26: no loop-body restatement lands until a consumer exists. The ops that raised it are written in
reduction form, so neither needs a loop:
- `trace` is a RowGraph: `matrix_diag_part`, then a cast to DOUBLE, a `reduce_sum` over the last axis, and a cast to
  the output's type.
- `upsampling2d_bp` and `upsampling3d_bp` view gradO as `[b, (S, f)..., c]` and run `reduce_sum` over the factor axes.
  Each factor is an `EXACT_QUOTIENT` of extents.

When a consumer arrives, the approved design is a carried passthrough slot. The loop node takes each restated scalar
as one more carried value, and the body passes it through unchanged: its carried output is its carried input.
- The scalar is resolved once per call, outside the loop, by the existing restatement.
- The body reads it the way it reads any carried state.
- No leaf is restated inside the body, and nothing is re-resolved on each trip.
- The value is a runtime scalar, not module text, so the artifact identity (section 6) is unchanged.

### 6. Artifact identity

An artifact's identity is:

- the program (ops, expression graphs and algorithm variant);
- every operand's dtype and rank;
- the index-width class (narrow or wide);
- the schedule class (the `StageSchedule` variant, for example threads per row or row-per-block);
- the device capability and profile (ADR-0191).

It contains no extent, stride, offset, row-count or element-count value.

The width class and the schedule class are the only identity parts that depend on the live extents. Each takes one
of a few values, and every lane uses the same selection functions in section 4 to choose it at launch. Without the
two classes every module would be wide and lose its schedule. Without the selection functions the classes would
become extents again.

- **In-memory keys.** `JitSegmentCacheKey` and Triton's `SegmentCacheKey` drop the DSP `shapeKey` and take a
  structural segment key. DSP plans stay per shape: the plan cache, frozen shapes and captured graphs are
  unchanged. Every plan that runs the same structural segment shares one artifact.
- **Disk keys.** They keep hashing the module text. Now that the text is extent-free, one entry serves every size.
- **ABI bumps.** `VULKAN_SPIRV_DISK_CACHE_ABI` and `SdxModelCompiler.VULKAN_SPIRV_CACHE_ABI` move together from 11
  to 12. The NVRTC and Triton disk identity prefixes bump. Entries stored under the old ABI are cold, not wrong.
- **Enforcement.** A test-only check compiles each admitted row at two extent sets of equal rank and requires
  byte-identical module text. A difference is a failure: some emitter is still baking a value.

### 6a. Transitional identity: the baked-extent set

Until every program reads its extents from the table, a compiled artifact's in-memory identity is the section 6
identity plus exactly the extent values its module bakes. The identity takes no more of them and no fewer.

- **Declared by emission.** While emitting, a module records every extent-derived literal it embeds: a literal
  extent, stride, offset, row count, element count, scratch size, or a stage loop's trip count. The record stores
  each literal's value, and the key folds those values. Emission writes the text and the record together, so the
  record cannot drift from the text.
- **Not every bound extent.** Folding every bound extent forces one compile per extent even after a program stops
  baking any of them. NVRTC/PTX's `jitSegmentBindingFingerprint` (`JitGraphBackendCommon.cu:494-584`) does this
  today. It contradicts section 6.
- **Not zero extents.** A key with no extent component serves a module baked for one extent to a call with another,
  whenever the `shapeKey` collides (see Context). Triton's `SegmentCacheKey` does this today. The result is a silent
  wrong result, not a recompile.
- **One helper, every lane.** A single function folds a module's baked-extent record into its key. Triton,
  NVRTC, PTX, Vulkan and Level Zero all call it. NVRTC/PTX's blanket fingerprint narrows to it. Section 6c names
  it: the record is a `BakedExtentDeclaration` and the helper is `canonicalBindingLayout`.
- **Execution check.** Before a launch, the execution path compares the recorded literals against the values the live
  call implies. A mismatch fails closed and never reaches a launch.
- **Self-retiring.** As each emitter converts to table reads (section 5), its record shrinks. When every record is
  empty, the identity is exactly section 6's, with no further change.
- **Stage loops.** A stage loop's trip count is part of the launch schedule, not of the module. Launch-list lanes
  expand a loop at execution time from the per-call trips that `familyStages` derives, so the compiled artifact holds
  only each loop's kernel range `{first, count}`. CPU-MLIR and Hexagon read the trips through `KernelStageLoop`'s
  SHAPE_TABLE extents. A trip count enters the baked-extent record only while some lane still expands it at compile
  time.
- **Witness.** `CtcLatticeLaneParityTest#onePlanServesEveryFrameCount` runs one plan at frame counts 5, 7, 9, 11 and 7
  with batch 1. Every call must be bit-exact against native.

### 6b. Segment-key identity is binding identity

A DSP plan identifies a compiled segment twice: the plan's segment key (`computeSegmentShapeKey`, which a
`DIRECT_COMPILED` lane recomputes every call) selects the artifact, and the lane's binding check
(`matchesLiveBinding` and its ACL, NNAPI and OpenVINO counterparts) admits the live call to it. Both must state the
same identity. A runtime value in either one recompiles the segment for every new value.

- **One projection.** `kernelspec::compilationIArgs(dispatch, live)` (`RowDispatch.h`) is the only rule for which
  IArgs are runtime values and what class each keeps: the sampling seed (positive -> 1, context -> 0), the generated
  offset (-> 0), and the `SHAPE_TABLE` size arguments (positive -> 1, or the first wide value). The rule is a value
  (`CompilationIArgRule`, from `compilationIArgRule(dispatch)`). `compilationSlotDescriptor` and
  `runtimeStateBindingRejection` are written in terms of it.
- **Plan side.** A plan slot holds its rule (`graph::SlotPhase::compilationIArgRule`), derived once from the slot's
  own dispatch by `kernelspec::slotCompilationIArgs` and cleared where the slot's description is invalidated
  (`SlotPhase::unseal`/`reset`). The segment key (both its standard and range forms), the OpenVINO island key and the
  emission identity the Triton and Hexagon artifact caches key on (`kernelspec::segmentEmissionIdentity`) mix
  `slotCompilationIArgs`, never raw IArgs. A slot with no kernelspec dispatch projects as the identity.
- **Backend side.** Every binding check compares `compilationIArgs(member, live)` with the compiled descriptor.
- **Values still flow.** The live values are copied into the plan's slot arguments, the segment's runtime-value
  generation advances, and `RuntimeStateStaging` binds them to the runtime operands on the next call. That is the
  runtime interface; it never enters an identity.
  - **Binding-only operands.** The kernel status record (`OperandRole::STATUS_RECORD`, `RowDispatch::kernelStatus`,
    `DispatchKernel::statusRecordInput`; `execution/KernelStatusRecord.h`) is an INT32 [5] kernel input that a
    DEVICE-memory lane binds to its device's record. It is not a runtime-state operand: it has no IArg, no
    `RuntimeStateStaging` refresh and no value the plan writes, so `compilationIArgs`, the segment key and
    `segmentEmissionIdentity` never see it. Whether a dispatch carries it follows from the slot's own bArgs
    (`checkIndices`, already in every identity) and the admitting lane's memory domain.
- **Witness.** `DspRuntimeIArgSegmentKeyTest`: `token_sample` on every `DIRECT_COMPILED` lane, with seed and offset
  changed between calls, records no binding-cache miss, no `RECOMPILE_TRIGGERED` and no key change, and samples
  exactly what eager execution samples.

### 6c. One identity projection: `canonicalBindingLayout` (R4)

Rulings 62cfec07 (Q1-Q3 and additions), 0156b929 and 0cec4ac6.

- **Emission descriptor, identity projection.** `compilationSlotDescriptor` is the emission descriptor. It holds
  the canonical runtime IArgs and tArgs (section 6b) and the real extents and strides, because emission reads them: a
  Vulkan carrier is `compilationSlotDescriptor(dispatchSlot(slot))`, serialized into the module. Extents and
  strides enter keys and binding checks only through `graph::canonicalBindingLayout`
  (`graph/CanonicalBindingLayout.h`), never by changing the descriptor.
- **The declaration.** `BakedExtentDeclaration` (`GraphBackend.h`) holds a `kExtent | kStride` mask per (operand,
  axis). `every()`, meaning every extent and every stride, is the conservative default and the meaning of a missing
  record. `kExtent` covers anything the emitter specializes from an extent: divisibility, vector width, alignment,
  tile fit, an unrolled trip count. An axis specialized on anything finer than the class {0, 1, >1} is baked. When
  unsure, it is baked.
- **The record.** The emitter records what it actually baked on its compiled entry. Rows follow the lane's own
  argument list:
  - MLIR CPU and Hexagon: `FusedKernelBinding::baked`, in `argMappings` order;
  - NVRTC and PTX: `JitCompiledKernel::baked`, in `argMap` order;
  - Triton: `CompiledKernel::baked`, in `argSlotMapping` order.

  `bakedExtentsOnto` maps a record onto a segment's cross inputs for the plan's range key
  (`GraphBackend::bakedExtents`, section 6a).
- **The projection.** Per (row, axis):
  - a baked extent or stride stays itself;
  - an unbaked extent becomes its class 0, 1 or many;
  - an unbaked stride becomes a sentinel;
  - the element-wise-stride word always becomes a sentinel, under every declaration including `every()`
    (INC-8937b0e9d3c2). No emitter reads it, and it is not a function of the extents and strides: one layout carries
    1 or -1 depending on how its array was built, which split one eager module into two compiles;
  - rank, the dtype and flags word, and the order word always stay.

  Under `every()` the projection is the identity on every other word, so a lane whose record is `every()` keys and
  checks as before except that the ews word no longer splits an artifact. Only the compiled side's record projects
  (`sameFusedKernelBinding(compiled, live)`); a `FusedKernelBinding` has no raw `operator==`.
- **Sites.** The projection applies at:
  - the MLIR CPU and Hexagon binding checks;
  - NVRTC/PTX `jitSegmentBindingFingerprint`, the cache-reuse compare and execute's shape check;
  - Triton's value-dependent-shape staleness check;
  - the plan's range-based segment key.
- **Disk tiers.** An emitted-content key IS the projection. The JIT (`.src`), Triton (TTIR), Vulkan SPIR-V and
  pipeline, OpenVINO model, NNAPI token and Level Zero SPIR-V tiers key on text emitted after the record is made.
  Target architecture or ISA, toolchain and compile flags sit in each key or its load gate. These tiers get no
  projection code. An AOT-imported artifact skips emission, so it carries its record: the Hexagon identity record's
  `baked` field (`encodeBakedExtents`), attached to the imported kernel's binding. An absent field means `every()`; an
  unreadable one fails closed. The plan disk caches (ADR-0093, and ADR-0115's Tier 0) hold plan bytes only.
- **Exact by construction until the pre-lookup declaration unit.** These three keys are computed before any
  artifact or record exists, so they fold every extent; that is not an omission:
  - `levelZeroProgramIdentity` / `levelZeroOperandLayoutKey`;
  - NNAPI `compilationIdentity` / `mixCompilationDescriptor`;
  - the eager MLIR `helperKey` (`mlirUtils.cpp`).

  They narrow in a later unit through a pre-lookup declaration, a pure function of (kind, rows, dtypes, ranks,
  extent classes). Emission then fails closed, by name, when its actual record bakes more than declared. Section 6d
  makes all three key on one emission identity, declared `every()`.
- **`none()`.** A segment with no resolved backend has no artifact and bakes nothing: that is
  `BakedExtentDeclaration::none()` at the plan's range key, asserted at the site. A collapse stub that declares
  `none()` for a compiled artifact lives only in tests.
- **Witness.** R4 is behaviour-neutral under `every()`:
  - `KernelSpecLaneRowParityTest` verdicts are identical before and after, on nd4j-native and nd4j-cuda-12.9;
  - with the ARTIFACT_CACHE event, the identities and the per-lane EXTENT_IN_IDENTITY counts are unchanged.

  The first narrowing flips the `CPU_MLIR:MAP` EXTENT_IN_IDENTITY gate: one artifact across extents, bit-equal to
  native. It has two parts: CPU MLIR's positions MAP reading its index space from the table (section 7 amendment),
  then its binding projection declaring what that program still bakes.
- **A served artifact reads the live table.** A SHAPE_TABLE is written from its dispatch's described slot
  (`shapeTableBytes`). An artifact that serves extents other than the ones it was described with must therefore
  stage the table from the live arrays, or it reads the compiling call's extents. The narrowing alone would serve
  wrong data. CPU MLIR's first narrowing (`MlirCpuGraphBackend.cpp`) does three things:
  - **Record** (`mapShapeTableBakedExtents`). It records less than `every()` only for a one-member positions MAP
    that reads its extents from its own SHAPE_TABLE and whose described operands mirror their bound arrays. Inputs
    bake their unit axes; outputs bake nothing.
  - **Live table** (`liveMapShapeTable`). It restages that variant's table from the live arrays at execute.
  - **Serve gate.** It serves a variant only when the live arrays keep the relations the program reads its extents
    under (every output spans the live index space; every placed input axis has its extent) and the live table fits
    the compiled table's index-width class. A wider need misses and recompiles.
- **One compile when the key narrows.** The plan's range key asks the segment's backend for its record
  (`GraphBackend::bakedExtents`), which is `every()` until an artifact exists. The first compile is therefore keyed
  on every extent (key A). Once the artifact's record narrows, the key drops the unbaked extents (key B), and the
  segment compiles once more under B. Every later extent the record does not bake reuses B's artifact.

### 6d. One emission identity before lookup

Rulings 912b5dc8 and 093fef56 (R-1 to R-5).

- **One walk.** `kernelspec::CompilationIdentity` (`graph/kernelspec/EmissionIdentity.h`) writes canonical bytes:
  a versioned prefix, the slot range, then each compiled descriptor (`compilationSlotDescriptor`, so a runtime IArg
  or tArg enters only as its class, section 6b) with its complete source ABI. The prefix is
  `nnapi-central-compilation-descriptor-v4`. v4 is NNAPI's v3 walk (moved verbatim in k11) plus one extension block
  per descriptor:
  - `priorOutputInputs`;
  - per operand: `flaggedEmpty`, `valuesKeyed`, `valuesPending`, `keyedRangeKnown`, `keyedMin`, `keyedMax`;
  - `optionalOutputs` and `sameInputViews`;
  - the caller-resolved row, by its program identity name.

  The build coverage report's `NNAPI_IDENTITY <row> <dtype> <hex> v3=<hex>` lines give the v4 digest and the digest
  of the same bytes without the extension blocks under the v3 prefix. The v3 digest must equal the k11 line.
- **Consumers.**
  - NNAPI's cache token is `ContentDigest256` (four FNV-1a lanes, not SHA-256) over the bytes. It streams bytes, so
    it equals the old mix sequence for the same fields.
  - The CPU-MLIR eager helper keys on the call's identity bytes plus the binding's storage relations. An entry is
    found by the key's SHA-256 and matched on the exact bytes. The diagnostic `keyHash` is that SHA-256.
  - Level Zero's program identity is bytes:
    - the artifact record and the walk;
    - the dispatch kernel's exact operands;
    - the program contract (kind, program identity name, compute and storage types, scalars, stage plan);
    - the compiled profile and every stage carrier.

    Its cache key is the first 64 bits of their SHA-256. Every stage and scratch key derived from it is claimed by
    the full SHA-256 and the stage or scratch index. A key another identity holds fails the record closed
    (`levelzero_program_identity_collision`). Level Zero keeps the digest, not the bytes, because the bytes hold
    every stage's full SPIR-V carrier.
  - `SegmentEmissionIdentity` (64-bit FNV) stays the Triton/Hexagon identity, combined with the plan shape key.
- **Program identity names.** No identity, cache key or intern key holds a `KernelSpec` address.
  `programIdentityName` returns a registered or transient row's own name. Every other program has the name its
  owner registered (`registerProgramIdentity`):
  - interned restatement: `<parent>|<suffix>` (`internProgramSpec`; `spellKey` is pointer-free);
  - iArg variant: `<base>|iArgVariant:<selector>`;
  - variadic resolution: `<template>|variadic:<arity>:<compute>`;
  - argument-body view: `<row>|argumentBody`;
  - loss element program: `<row>|lossElement:<kind>`;
  - epilogue probe: `epilogueProbe|<key>`;
  - conformance probe: `conformanceProbe|<name>`.

  Each of the following THROWs, with no fallback:
  - an unknown program;
  - a name a root row holds;
  - a name another program holds;
  - a second name for one program;
  - a transient row indexed under a name a registered or transient row holds.

  Owners keep their programs for the process. The argument-body views, formerly `thread_local`, are process-wide:
  a view died with its thread while its address was still an intern key and a `RowDispatch::programSpec`.
- **Declaration and guard.** All three consumers declare `every()`: their keys fold every extent and stride, but
  never the ews word (section 6c). `bakedBeyondDeclaration(record, declared, ranks)` names the first (row, axis,
  extent or stride) a compiled record bakes beyond its key's declaration. The eager helper runs it on the compiled
  segment's record before serving the entry. Against `every()` it is empty by construction. NNAPI and Level Zero
  hold no record: their artifacts are `every()`.
- **Debt.** A test is owed with the first declaration narrower than `every()`: a key HIT whose segment fails
  `matchesLiveBinding` compiles a variant inside that segment and serves nothing stale. Until then such a HIT cannot
  happen, because the key is at least as strict as `matchesLiveBinding`. That narrowing must keep
  `bakedBeyondDeclaration` as its guard.

### 6e. Alternative sample sets may state a longer call (2026-11-27)

A census cell is about one call: the sample the row describes. An op with optional operands (a convolution's bias,
sconv2d's pointwise weights) reaches one row at every arity, but the row's sample is its shortest call. Before this
amendment `CENTRAL_TYPED_ADMISSION` for those rows never covered the call a lane received: MLX admitted sconv2d's
two-operand sample and its plan never gave the four-operand slot a backend.

- **Rule.** `KernelSpec::alternativeSampleInputShapes` states further calls of the row: the row's own call at other
  extents (the original use), or a longer call that passes optional operands, each at native's position for it (a
  `_bp` row's bias sits before `gradO`). A set states at least the row's own operand count, never fewer
  (`KernelSpec::validate`). A longer set is refused on a row whose `alignments`, `operandReads` or variadic fold fix
  its arity.
- **Guard.** `crossCheckAlternativeSamples` runs native's shape function on every set at every dtype, so a set whose
  arity or shapes native refuses is a registration issue, never a census cell.
- **Sweep.** `alternativeSampleRow` wires a longer set's operand count (`numInputs`), so the census probes that call.
  The catalog report states it (`COVERAGE_EXTENT_SAMPLE_ARITY <row>@alt<i> <n>`) and the parity harness issues it.
  The contract report carries every row's `sampleInputShapes`, `alternativeSampleInputShapes` and `rowGraphs`.
- **Reading a cell.** A test never names `<row>@alt<i>` by hand. `KernelSpecContract.censusCellOfCall` is the one
  resolver of the cell of the call a graph makes: the selected RowGraph for a row that declares several, else the
  sample whose operand count is the call's, told apart by shapes (exact, then rank, the row's own first) when two
  share it. A call no sample describes fails loudly; it is never read off the row's own cell.
  `LaneUnderTest.assertCoverageContract` and `callVerdict` / `callCause` / `takesCall(SameDiff, ...)` read through it.
- **Rows.** conv1d, conv2d, conv3dnew, depthwise_conv2d, deconv2d, deconv3d and their `_bp` rows state their bias
  call. sconv2d and sconv2d_bp state the pointwise+bias, pointwise-only and bias-only calls (the two 3-operand calls
  differ in operand 2's rank, as native tells them apart). Operands native gates on the call's width alone:
  layer_norm and layer_norm_bp state their bias call, rms_norm its gamma call (its sample, NORMALIZATION's generic
  operand-0 shape, is now stated), dot_product_attention, multi_head_dot_product_attention and their `_bp` rows
  their `[batch, keys]` key-mask call, gru its recurrent cell bias `bRc`.
- **Argument-gated operands.** An optional operand native reads only under an integer or boolean argument
  (batchnorm's gamma/beta under applyScale/applyOffset, lstmLayer's under its bArgs) is not stated by shapes: a
  longer set at the row's own arguments is a call native or the contract refuses (NormContract: "supplied moments
  parameter count disagrees with gain/offset flags"). Those rows wait on an alternative that states its call
  arguments too.
- **Record.** The comment on `KernelSpec::alternativeSampleInputShapes` (KernelSpec.h) still says "the same arity".
  This section supersedes it; the header is left untouched to avoid its rebuild fan-out.

### 6f. An alternative set states its call arguments (2026-11-27)

An optional operand that native reads only under a call argument is part of a different call than the row's
sample: batchnorm reads gamma/beta only under applyScale/applyOffset, lstmLayer reads every optional input under its
BArgs. A longer shape set at the row's own arguments is a call the contract refuses (NormContract: "supplied moments
parameter count disagrees with gain/offset flags"), so the census would decline a call no caller makes.

- **Rule.** `KernelSpec::alternativeSampleIArgs[i]` overrides, by ordinal, the declared `iArgDefaults` of set `i`'s
  call; `alternativeSampleBArgs[i]` replaces `sampleBArgs`. An empty entry keeps the row's own. `validate` refuses
  an ordinal the row does not declare and more argument entries than sets. `KernelSpecBuilder::alternativeSampleCall`
  appends a set with its arguments.
- **Sweep and guard.** `alternativeSampleRow` applies them, so the census, the reference harness and
  `crossCheckAlternativeSamples` (native's shape function) all see the real call.
- **Rows.** batchnorm and batchnorm_bp state their gamma+beta call (iArgs 1, 1); lstmLayer its biases call and its
  biases + initial-states call.
- **Literal operands and SArgs (2026-11-27).** A set may also move a literal operand or need arguments that name its
  operand count. `KernelSpec::alternativeSampleLiterals[i]` replaces `literalIntInputs` for set `i`, and
  `alternativeSampleSArgs[i]` replaces `sampleStringArgs`; an empty entry keeps the row's own. `validate` checks a
  set's literal counts against its own literals and requires each to name one of the set's operands. Each set keeps
  the call's operand order, because `KernelSpecContract.censusCellOfCall` tells same-arity sets apart by positional
  rank. Rows:
  - causal_conv1d and causal_conv1d_with_prefix: the bias + stateIn, stateIn-only and bias-only calls, with the INT64
    actualLen literal at the set's last operand (native resolves those roles by rank and REQUIREs INT64).
  - einsum: the three-operand chain `ij,jk,kl->il`.

### 6g. Slice-gradient windows are runtime values (2026-11-27)

`slice_bp` and `strided_slice_bp` zero an x-shaped output and place dL/dz into the window the forward selected. The
LAYOUT SLICE program bakes `sliceBegin`/`sliceStride` into its words, so it cannot serve them. The gradient rows were
rejected there (LayoutContract.cpp). A LAYOUT scatter mode carrying the same baked controls (option B') was rejected.

- **Rule.** A row that declares `KernelSpecBuilder::sliceWindowScatter(form)` is described as the slice-window MAP
  (RowDispatchSelect.cpp `restateSliceWindow`).
  - The output is the index space.
  - Axis a holds a hit where `q = (c - begin) / stride` is exact and `0 <= q < count`.
  - A hit reads dL/dz at `q` through the call's axis map; a miss is zero.
  - `begin`, `stride` and `count` are `ARG_PARAM(SLICE_WINDOW_*)` leaves. `resolveCallScalars` turns them into
    SCALAR_INTEGRAL slots, so they ride the dispatch's SHAPE_TABLE.
- **One resolution.** Every value comes from the native op's own function: `ops::sliceWindow` for slice_bp, and
  `ops::resolveStridedSliceBpWindow` (which calls `_preprocess_strided_slice`) for strided_slice_bp. The op itself, the
  description and every table refresh call it, through `resolveSliceWindowCall`. A refresh whose controls change the
  axis map, broadcast or empty form throws rather than run a program described for another structure.
- **Identity.** The interned program is `sliceWindow:r<rank>:m<axisMap|b>:<form>[:empty]`. Neither it nor the
  compilation descriptor holds a control value. `compilationIArgRule` projects the begin/end masks and every
  begin/end/stride (or begin/size) IArg to its width class. The ellipsis, new-axis and shrink masks stay structural,
  because they shape the axis map. Witness: `SLICE_WINDOW_IDENTITY` lines in the build coverage report, checked by
  `KernelSpecLaneRowParityTest#sliceWindowIdentityIgnoresControlValues`.
- **Named gap.** Runtime (non-held) control tensors decline with a typed reason. strided_slice_bp's begin/end/stride
  inputs and slice_bp's begin/size inputs are both covered. The follow-up unit builds the in-kernel normalization
  expression from one shared builder, proven equal to `_preprocess_strided_slice` over an exhaustive small domain.
- **dL/dz of another shape.** native pairs a reshaped dL/dz in that operand's own order (`NDArray::assign`), and this
  program does not state that pairing, so such a call declines with a typed reason. The exceptions are a one-element
  window and slice_bp's rank-0 broadcast.
- **Open items (2026-11-27; do not drop).** Both declines above are typed and named. Neither hides a call that was
  admitted before, because every slice-gradient call was rejected by the LAYOUT SLICE program until this section.
  1. *Runtime window controls.*
     - Scope: strided_slice_bp's begin/end/stride tensors (inputs 2-4) and slice_bp's begin/size tensors.
     - Today: `resolveSliceWindowCall` returns "the window controls arrive as N runtime tensor operand(s)...", and the
       call runs the native op. Evidence: that decline reason on the lane's census cell for such a call.
     - Follow-up unit: build the in-kernel normalization expression of the controls from one shared builder, and read
       the control tensors as runtime operands.
     - Witness artifact: `SliceWindowRuntimeControlConformanceTest` (platform-tests). It compares the builder's
       (begin, stride, count) and axis map against `_preprocess_strided_slice` and `sliceWindow` over an exhaustive
       small domain: ranks 1-3, extents 0-4, begins/ends in [-6, 6], strides +-1..3, every mask combination including
       ellipsis/new-axis/shrink. It then adds `KernelSpecLaneRowParityTest#sliceWindowScatterParity*` cases that
       wire the controls as tensors.
  2. *dL/dz of another shape.*
     - Scope: a dL/dz whose length matches the window but whose shape is not the window's up to unit axes.
     - Native pairs it through `NDArray::assign`'s reshape in dL/dz's own order (C or F).
     - Today: `resolveSliceWindowCall` returns "dL/dz [...] is not the window's [...]", and the call runs the native
       op.
     - Follow-up unit: state the order-aware flat pairing without baking dL/dz's extents into identity. The
       `resolveFlatGathers` restatement cannot do this, because it keys its program on the operand's extents.
     - Witness artifact: `KernelSpecLaneRowParityTest#sliceWindowScatterParity*` cases with a reshaped dL/dz in
       C and F order, bit-exact against native. `#sliceWindowIdentityIgnoresControlValues` must stay green, so
       those calls still share one identity.

### 6h. A row-call part reads its extents from the composite's table (2026-11-27)

A ROW_GRAPH composite can call another row as a part (trace calls matrix_diag_part). Such a part's plan-fixed
SCALAR_INTEGRAL values (INPUT_EXTENT, plus an ARG_PARAM or slice-window source whose node binding is LITERAL, SHAPE or
DTYPE) are runtime state, as §2 requires. They are not baked into constants. Baking was exact only because the
composite's identity held the extents, and this ADR's goal is identity without extents.

- **Staging.** `describeRowGraphNodes` hoists each part's `integralScalarSources` into the composite, tagged with
  `part`. It sets `partArgumentBase` to the index of the part's first word. The composite stages one `SHAPE_TABLE`
  through `appendRuntimeShapeTable`. `integralScalarValues` evaluates a hoisted source against the part's own slot.
  There is no per-part stager.
- **Emission.** The part branch of `emitMemberStage` opens a `PartArgumentScope`. Every lane reads a word through
  `integralScalarArgumentWord(span, index)`, which is span start + the active part base + the index. The five
  SCALAR_INTEGRAL lanes share it: CPU, NVRTC, PTX, Triton and SPIR-V.
- **Identity.** A part's identity holds neither M nor N. `compilationIArgRule` counts only the composite's own
  sources. Witness: `ROWCALL_PART_IDENTITY` lines in the build coverage report, checked by
  `KernelSpecLaneRowParityTest#rowCallPartIdentityIgnoresExtents`.
- **Typed refusals.** `stagedRowCallPart` refuses, each with its own reason, only what a part cannot carry: nested
  parts, a non-SHAPE_TABLE runtime state, more than one table, shapeTableIArgs, a map that reads extents from the
  table, any other source kind, and a source whose binding is not plan-fixed. `BOUND_WORDS` literal baking is
  unchanged.
- **Witness.** `#traceRowCallPartParity*`: F32/F16/BF16/F64 over ranks 2 and 3 with M < N, M > N and M = N, bit-exact
  against native. `#traceResolvesItsSample`: the census no longer reports trace as `SAMPLE_UNRESOLVED`.

### 6h. Whole-space token programs are extent-independent in structure (2026-11-27)

speculative_verify's whole-space program (TokenTensorPrograms.h `writeVerified`) states its K draft rounds as tensor
ops over the [K] draft axis. Nothing is unrolled, so no extent enters a graph:

- the per-round accept is elementwise (`tokenSpeculativeRoundGraph`, the one round rule the streamed loop maps too);
- the prefix-AND of the ok rounds is the first round that is not ok (`firstAt`);
- the rejected round's id and row are read by masks.

- **Witness (structural).** `WHOLE_PROGRAM_STRUCTURE` lines in the build coverage report compare a token row's
  whole-space expression sources against its own sample, at each alternative extent set. The sources are
  `programExprSources`, WHOLE, under every named lane-condition subset. speculative_verify's sample is K = 1 over
  V = 10; its set is K = 4 over V = 4. `KernelSpecLaneRowParityTest#speculativeVerifyWholeStructureIgnoresDraftLength`
  requires SAME.
- **A set's literal operands reach the parity harness.** A set's own `alternativeSampleLiterals` are written as
  `COVERAGE_EXTENT_SAMPLE_LITERAL_INT` lines under its token, so every lane's K = 4 cell issues the set's own call.
- **Open item: artifact identity across extents on MLX and OpenVINO.** Structural identity is not artifact identity.
  - MLX and OpenVINO are outside the baked-extent declaration (6a). Their emission identity walks every operand shape,
    and OpenVINO compiles static-shaped Parameters.
  - So the K = 1 and K = 4 calls compile two artifacts, as token_sample's calls at two vocabularies already do.
  - Closing it brings both into `BakedExtentDeclaration`, with dynamic OpenVINO shapes, so that their artifact
    identity excludes K and V.
  - Witness when closed: the same artifact identity for speculative_verify's K = 1 and K = 4 calls on MLX and
    OpenVINO.

### 7. Phases

1. **ABI.**
   - `RuntimeShapeTable` (layout, serialization, width class).
   - `RuntimeStateContent::SHAPE_TABLE`, its `runtimeStateBytes` serialization, and explicit `SHAPE_TABLE` handling
     at every runtime-state classification site.
   - The template-side word reader.
   - No dispatch appends the operand yet, so behavior is unchanged.
2. **Lane addressing.** Lane-internal addressing reads the table, with the per-lane changes in section 5. This is
   done one lane at a time.
   Phase 1 landed (2026-11-24) in these files:
   - `RuntimeShapeTable.{h,cpp}`;
   - `RuntimeStateContent::SHAPE_TABLE` (`SlotDescriptor.h`);
   - `shapeTableBytes`, `dispatchDrawsRuntimeState` and `appendRuntimeShapeTable` (`RowDispatchRuntimeState.cpp`).

   Every lane's runtime-state binding was read and needs no change, because each one serializes a non-generator
   operand through `runtimeStateBytes` with an `elements * sizeof(type)` check: `GpuRuntimeStateBinding.cu`,
   `RuntimeStateStaging`, `VulkanSegmentRecorder.cpp` (record and replay), `LevelZeroReplayHandle.cpp`,
   `CpuIRBuilder.cpp` and `NnapiGraphBackend.cpp`.
3. **Family conversion, one family at a time.** Before the first family converts, every rule that reads "has
   runtime state" as "is a stateful draw" must read `dispatchDrawsRuntimeState` instead. Otherwise a `SHAPE_TABLE`
   would stop fusion or decline a lane. The rules:
   - `RowDispatchRange.cpp:83`;
   - the part checks in `RowDispatchSelect.cpp` (`describe*` parts at about :1775, :1864, :1886, :2082, :2154,
     :2270, :2319);
   - `RowDispatchStages.cpp:515`;
   - `TritonKernelExprLane.cpp:3521`;
   - `CpuIRBuilder.cpp:624`;
   - `VulkanSegmentRecorder.cpp:1407`;
   - `OpenVinoGraphBackend.cpp:2233`;
   - `StableHloKernelExprEmitter.cpp:3537`;
   - `ReferenceLaneHarness.cpp:2017` (a shape table has a plan-time value).

   A fused range whose members each carry a table needs range-unique runtime-operand ids, because ids are unique
   only within one dispatch today. Before the identity cut, the replay restaging in Vulkan
   (`VulkanSegmentRecorder.cpp:2131`) and Level Zero (`LevelZeroReplayHandle.cpp:709`) must refresh the table from
   the live bound operands. Today it is restaged from the record-time dispatch, which is correct only while
   artifacts are still keyed per shape.

   Then, for each family: For each family, its dispatch appends the operand and its template
   reads extents, strides and row counts from it. Its extent thresholds become launch-time variant selection. A
   family converts only once every lane that admits it has finished phase 2. The two-extent identical-text check
   covers the family. The first family is segment_softmax (INC-f0fdb2a808ad), followed by scatter
   (INC-d3ce26e2c5e4). ORDER is ruled in scope (2026-11-26): its program bakes the line length n, the network width
   P, the trip count T and the padding sentinel into the text, and all four move onto the table together. Whether T
   reaches the launch list as a host-computed `RuntimeShapeTableLayout` record or an in-kernel derivation is decided
   in that conversion. `dispatchDrawsRuntimeState` already exempts `SHAPE_TABLE`, so the loop gate in
   `dispatchStages` admits the converted program.

   SPATIAL_TRANSFORM (grid_sample, affine_grid, deformable_conv2d) bakes its spatial extents as graph literals today,
   so the default `BakedExtentDeclaration::every()` keys every artifact on those values. When the family moves to
   extents read from the `RuntimeShapeTable`, grid_sample's FLOAT/INT64 tap-index domain
   (`gridSampleAxisFitsFloat`, pinned by the `GRID_SAMPLE_INDEX_DOMAIN_DRIFT` registration cross-check) must become a
   declared range class in the segment key, a section 4 variant selected from the live extent. The domain is the one
   structural choice that family derives from an extent.
4. **Identity cut.**
   - Structural segment keys replace `shapeKey` in the artifact caches.
   - Fingerprints and execution-time checks are reduced to rank and dtype.
   - The disk-cache ABIs bump.

Two requirements apply to every phase:

- **Closure.** `RuntimeShapeTable.{h,cpp}` and every new kernelspec file obey the lowering-ABI closure checks 6 and
  7 (ADR-0192). `CheckLoweringAbiClosure -P` runs for vulkan and levelzero after each phase.
- **Runtime divisors.** They put 64-bit divide chains into module text. That is the NVIDIA 570.144 SPIR-V
  miscompile class (`VulkanPipelineCache.cpp:216-231`). The Vulkan leg of phase 2 and every converted family that reaches
  im2col validate the mixed-radix rows on every NVIDIA device in the test pool before they claim parity.

Each phase lands green on the existing parity and lane-coverage tests before the next starts. A lane is never left
half-converted behind a flag.

**Amendment (2026-11-26, ruling 80608be6): per-lane conversion behind a lane-declared capability.** A family whose
emission every lane shares may convert on one lane first. That lane's device profile declares the conversion as a
capability, and the dispatch appends the table only when it is described for a device that declares it. This is not
half-converted behind a flag:
- the capability is a fact of the lane's device, set by its profile builder and part of `profileKey`;
- every other lane's dispatch is described exactly as before;
- the proof is a census diff showing byte-identical kernel text on every lane without the capability, plus the
  converting lane's own witness.

The capability is temporary per family. Once every lane that admits the family reads the table, the family appends
it unconditionally and the capability field is deleted.

The first instance is the MAP family on CPU_MLIR. The capability is `DeviceProfile::mapExtentsFromShapeTable`, set
by `applyHostCpuDeviceFacts` for `HostCpuLane::CPU_MLIR`, with `kCapabilityAbi` bumped to capab-v6.
- **Eligible** (`RowDispatch::mapReadsShapeTableExtents`, set in `describeRuntimeState`). A positions MAP qualifies
  when:
  - every output has the index space's shape and none is summed;
  - it has no index read, no shifted read and no gathered or value-baked input;
  - a per-axis map states every positional read (`kernelExprReadAxes`, the per-axis form of `kernelExprRead`'s
    placement), so no read is a regrouping reshape;
  - its body reads no `OUTPUT_COORD`, `OUTPUT_EXTENT`, `INPUT_SHIFTED`, `INPUT_GATHER`, `INPUT_LAST_AXIS_AT` or
    `REDUCE_POSITION`.

  Every other MAP keeps its extents baked and its text.
- **Table.** `appendRuntimeShapeTable` classifies the positions stage's row product (`elementsOf(map.space)`) as a
  derived count. `stageRowExtentsRejection`'s NARROW guard becomes the check that the product fits the width class.
- **Rows.** The positions stage names output 0's axes as `rowExtents` (`programStages`). A range renames them to the
  kernel argument holding the same extent (`RowDispatchRange.cpp`), and the lane bounds its row loop by
  `stageRowCount`.
- **Reads and writes.** The template reads the index space from the same records (`mapRuntimeSpace`) and
  decomposes the row over it. It reads each input at the coordinates its axis map places, with unit axes at 0,
  through the lane's table-driven strides, and writes each output at the row's run-time coordinates. A positions
  MAP's READ position is its row, the rule its write already used.
- **Identity.** This step changes kernel text only. The segment and artifact keys still mix every extent, so CPU_MLIR
  compiles per shape as before. The baked-extent declarations (R4) and the CPU_MLIR binding projection follow. They
  declare the extents this program still bakes: every input's unit axes, and every extent of an ineligible MAP. They
  then let one artifact serve every other extent.

## Consequences

- One compile per program, dtype, rank, width class and device, whatever the sizes. Decode growth, ragged batches
  and segment ops stop recompiling (INC-f0fdb2a808ad).
- Extent-dependent algorithm choices are made against the live shape, so the baked-versus-live disagreement class
  (INC-d3ce26e2c5e4) cannot occur.
- Kernels do runtime index arithmetic where they folded constants before. Contiguity and power-of-two fast paths
  are no longer implied by a baked shape. They become program variants selected at launch from the live strides,
  named by layout class, never by size.
- Each lane's tests gain a two-extent "compiles once" case (`oneOpClassAtTwoExtentsCompilesOnce` and per-lane
  equivalents) alongside its existing parity cases.
- Disk caches go cold once at each ABI bump.
