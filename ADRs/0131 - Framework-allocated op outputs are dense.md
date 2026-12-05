# ADR 0131: Framework-allocated op outputs are dense

## Status

Accepted (2026-10-04).

## Context

A shape function describes each output of an op with a shape information
(shape, strides, extras, order). Many of them describe an output with the shape
information of an input:

- 156 ops in 109 `generic/` files return an input's shape information as it is
  (`CONSTANT(inShape)`, `bufferForShapeInfo(inShape)->primary()`, `COPY_SHAPE`,
  the raw input pointer: every `*_bp` op, `check_numerics`, `identity_n`,
  `expose`, the `to_*` casts, `lu`, `solve`, `kv_cache_update`, ...), 15 more
  copy it with only the data type changed (`castToDataType`,
  `copyShapeInfoAndType` with `copyStrides`), and so do the legacy transform,
  scalar, pairwise and broadcast op classes, `DIVERGENT_OP_IMPL` and the nine
  boolean broadcastable ops;
- 26 explicit shape functions and the 129 ops of `OP_IMPL` and
  `CONFIGURABLE_OP_IMPL` (every activation, every updater, `layer_norm`,
  `cumsum`, `softmax`, ...) recompute dense strides but copy the input's extras
  word, which holds the view flag, the needs-copy flag and the copy-offset flags.

When the framework allocates an output from such a descriptor it keeps the
strides and allocates `length` elements. For a stepped view (a [4, 70] slice of
every second column of a [4, 141] array has strides [141, 2]) the output
addresses offset 3 * 141 + 69 * 2 = 561 of a 280-element buffer: every write past
element 279 corrupts the heap on CPU or device memory on CUDA. `fused_layer_norm`
was the first op found writing there (it now builds a dense descriptor itself).
Both executioners' output allocation, the SameDiff memory managers and the
dynamic shape plan did the same:

- Java: `Nd4j.createFromDescriptor` (the three `NDArrayFactory` implementations
  and the executioner twins) adopts the descriptor as the array's shape
  information, and allocates `Shape.length` elements. `CustomOp.initializeOutputs`,
  `DynamicCustomOp.computeArrays`, `OpExecutioner.allocateOutputArrays`,
  `SameDiff.executeCustomOpEagerly`, constant folding, every `SessionMemMgr`
  and `MultiBackendWorkspaceSessionMemMgr` (which wraps a workspace buffer of
  `length` elements in the descriptor) call it. SameDiff's `InferenceSession`
  already allocated C-order outputs from shape and type only, but handed
  F-ordered and empty ones to the managers.
- Native: `DeclarableOp::prepareOutputs` (`new NDArray(out, true, ...)`, twice)
  and the dynamic shape plan: the shape pre-pass placeholders (which the first
  execution reuses as the slots' outputs), the fallback allocation of a
  view-capable op whose input cannot be viewed (a stepped or F-ordered input),
  secondary and untracked outputs, the maximum-size and capacity-shift paths.
  The main path of the plan (`new NDArray(order, contigShape, dt)`) was dense
  already for ops that are not view-capable.

The view flag does harm of its own. `~NDArray` frees its buffer only
`if (_ownsBuffer && !isView)`, so an owner carrying the flag leaks it (the plan
had cleared the flag by hand in one place and described the leak in a comment).
The plan skips the pre-zeroing of an output that is a view or carries a
copy-offset flag, so a sparse-output op's fresh buffer was not zeroed. Java's
`closeable()` and `ArrayCacheMemoryMgr` treat a flagged array as one that does
not own its buffer.

A shape function's descriptor is also the description of a view: `permute`,
`transpose`, `reshape_no_copy` (and `kv_scatter`, `paged_kv_append`) return the
input's strides plus `ARRAY_COPY_OFFSET_INPUT_0`, and the Java executors and the
plan create their output over the input's buffer from it. Those strides are the
point of the descriptor and must stay.

## Decision

**An output the framework allocates is a new, dense array in the descriptor's
shape, data type and order.** The empty flag stays; the strides are the dense
ones of the order, and the view, needs-copy, padded-buffer and copy-offset flags
are dropped. An empty descriptor allocates nothing and is returned as it is, and
so is a descriptor that already describes such an array (nothing is interned or
allocated then). An output that is a view of an input is not allocated from its
descriptor and keeps it.

The rule lives where a descriptor becomes an allocation, through one helper per
language:

- Java: `Shape.allocationShapeInfo(DataBuffer)` (and `Shape.isPackedInOrder`).
  `CpuNDArrayFactory`, `JCublasNDArrayFactory` and `VulkanNDArrayFactory`
  `createFromDescriptor`, the three executioner twins and
  `MultiBackendWorkspaceSessionMemMgr` use it, which covers every caller above.
  `NDArrayFactory.createFromDescriptor` documents the contract.
- Native: `denseOutputShapeInfo(const LongType*)` in
  `libnd4j/include/helpers/DenseOutputShape.h` (a header of its own, so that no
  widely included header changes). `DeclarableOp::prepareOutputs` and every
  allocation site of the dynamic shape plan use it (one placeholder keeps a view's
  strides, see below). The plan also interns the
  cached output shapes of every output that is not the primary output of a
  view-capable op in their dense form, so the cached shape, the strides compared
  with an existing wrapper and the allocated array agree (the Triton builder
  already assumed C-contiguous cached shapes).

The shape functions do not change. The rule makes it unnecessary: the descriptor
of an output the framework allocates is only read for its shape, data type, order
and empty flag, and the descriptor of a view output has to keep its strides.
Changing the 156 + 15 + 26 shape functions and the macros to build dense
descriptors would be a far larger change (about 160 files), would not protect a
shape function written later, and would need an exemption for the view-producing
ones. The `NDArray` constructors (`copyStrides = true`) are not changed either:
hundreds of helper call sites use them to give a new array the layout of an
existing one.

### Dense, not packed

A descriptor whose strides are a permutation of packed ones (an array from
`permute`) would fit its buffer, so keeping them would be safe. Dense in the
descriptor's order is simpler to state and what every kernel that indexes an
output linearly assumes (`kv_cache_update` copies at flat offsets), and it is what
the plan's main path and `InferenceSession` already did.

### The one placeholder that keeps a view's strides

While the plan infers the shapes of a graph it publishes a placeholder for every
output, and the shape functions of the ops after it read the strides of those
placeholders (the view descriptor of a `permute`, `transpose`, `expand_dims` or
`squeeze` derives its strides from its input's). The primary output of a
view-capable op is a view at run time, with the strides its shape function
describes, so inference sees the layout the slot will have only if its placeholder
keeps them. It does, exactly as it did before this ADR, while the strides address
only its own buffer, which is what a buffer of `length` elements can hold (a
permutation of dense strides: `permute`, `transpose`, an `expand_dims` or
`reshape` of a dense array). Strides that address more (a slice of a wider array)
cannot be allocated, and that placeholder is dense like every other output. The
view, copy and copy-offset flags go either way, because the placeholder owns its
buffer. This is `viewStandInShapeInfo` in
`libnd4j/include/helpers/DenseOutputShape.h`; every output the plan allocates at
run time, including the fallback of a view-capable op whose input cannot be
viewed, is dense.

### View-producing shape functions must derive their strides from the real input

This ADR assumes a view-producing op's shape function already describes a
genuine view of its own input -- real strides and real offset of the actual
buffer the output will alias -- so that `denseOutputShapeInfo` and
`viewStandInShapeInfo` only have to decide whether that view fits a `length`-
sized buffer (`shapeInfoFitsItsLength`) and otherwise fall back to dense. That
assumption did not hold for six of the ten ops that carry
`OP_TRAIT_VIEW_PRODUCING`: `reshape`, `squeeze`, `expand_dims`,
`strided_slice`, `flatten_2d` and `reshape_as` built a descriptor from the
*target* shape/order alone (a dense shape built with
`ConstantShapeHelper::createShapeInfo(dtype, order, shapeNew)`, or -- for
`reshape_as` -- the shape *template* input's own strides), discarding the
actual input's strides and offset. `create_view` built a dense descriptor from
its computed output dims and the input's `ordering()`, never setting any
copy-offset flag at all. Because the dynamic shape plan's zero-copy view
install path (`tryCreateViewForSlot`,
`graph/impl/NativeDynamicShapePlan_slotexec.cpp`) gates purely on
`ArrayOptions::needsCopy(outShapeInfo)` being false, and `viewFitsBackingBuffer`
is a bounds check rather than a correctness check, a wrong-but-in-bounds
descriptor was aliased onto the input's buffer anyway: the executor silently
computed with the wrong strides/offset instead of crashing or copying. This
surfaced as a ~12% relative-error, non-crashing wrong result in
`DspOpenVinoAttentionBisectionTest.buildPieceC`'s `mmul -> permute -> reshape
-> mmul` chain.

The fix is the same rule this ADR already states for allocation, pushed one
step earlier, into the shape function itself: **a view-producing op's shape
function must prove the view against the op's own input before describing
one.** The authoritative, already-existing primitive for that proof is
`helpers::reshapeNoAlloc` (`libnd4j/include/helpers/reshapeNoCopy.h`), the same
NumPy-style no-copy-reshape test `reshape_no_copy.cpp` has always used. Each
fixed shape function now builds a candidate shape/stride descriptor for the
*op's own* target shape and order, calls `reshapeNoAlloc` (or, for
`create_view`, its own shared `resolveCreateViewLayout()` index-resolution
helper -- see below) against the real input shape info, and only on success
sets `ARRAY_COPY_OFFSET_INPUT_0` plus the real strides and returns that
descriptor. On failure it falls back to a plain dense descriptor through
`ConstantShapeHelper::bufferForShapeInfoWithNeedsCopy`, which this ADR's
`denseOutputShapeInfo`/`viewStandInShapeInfo` machinery and the executor's
`needsCopy` gate already handle correctly -- no change was needed on that
side, nor in any of the op bodies (`x->reshapei(...)`, `x->reshape('c',
...)`, the strided-slice and create_view copy paths), which already compute
the real result from the input's actual layout regardless of which path the
shape function took.

**Op-owned view offset (`OpDescriptor::ViewOffsetFn`).** The shape function
proves a view is *possible*; the executor's install path still needs the
view's *offset*, and that used to be where this bug class' second half lived.
The plan's generic view-install path (`tryCreateViewForSlot` /
`isExactExistingViewForSlot`, `graph/impl/NativeDynamicShapePlan_slotexec.cpp`)
originally computed a nonzero offset only for the one op that carried the
narrower `OP_TRAIT_SLICE` trait (`strided_slice`), via an executor-local
`computeStridedSliceViewOffset()` helper that re-derived the offset from the
op's own begin/end/stride I-args -- a second copy of `strided_slice`'s own
math, living in the executor instead of the op. Every other
`OP_TRAIT_VIEW_PRODUCING` op, including `create_view`, could only ever alias
at `input0`'s own existing offset; `create_view`'s shape function reflected
that by claiming a view solely when its own computed offset happened to equal
`input0`'s offset exactly (an all-`SDIndex.all()` selection, or a point/interval
that does not move the start away from 0), and fell back to a dense copy for
any index that shifted the start -- a real zero-copy view that the op's eager
body already produces (`STORE_RESULT` of a genuine offset view), left on the
table under the plan.

Both halves of that gap close with one generic channel instead of two
per-op special cases: `OpDescriptor::ViewOffsetFn`
(`ops/declarable/OpDescriptor.h`), a function pointer any
`OP_TRAIT_VIEW_PRODUCING` op may register (typically from its own
`DECLARE_TYPES` via `setViewOffsetFn`) that computes its view's element offset
relative to *input0's own offset* -- not an absolute offset, and not gated on
any trait narrower than `OP_TRAIT_VIEW_PRODUCING`. A null function (the
default) means "the view always starts at input0's own offset", true for
`reshape`, `permute`, `transpose`, `squeeze`, `expand_dims`, `flatten_2d`,
`reshape_as` and `reshape_no_copy`, none of which register anything.
`strided_slice` registers `stridedSliceViewOffset`
(`generic/tensor/strided_slice.cpp`), which reuses -- not reimplements -- the
op's own existing shared helpers (`_preprocess_strided_slice` and
`calcStridedSliceSubArrShapeInfoAndOffset`), so `computeStridedSliceViewOffset`
and its `OP_TRAIT_SLICE` special case in the executor are gone entirely.
`create_view` registers `createViewOffset`
(`generic/tensor/create_view.cpp`), which (together with `CUSTOM_OP_IMPL` and
`DECLARE_SHAPE_FN`) calls the single shared `resolveCreateViewLayout()`
helper -- the point/interval/all/new-axis index-resolution loop that used to
be duplicated between the op body and its shape function now exists exactly
once. With the offset expressible for any view-producing op, `create_view`'s
shape function no longer needs the `offsetMatchesInput0` gate: every in-bounds
index list -- including a point or an interval that starts past index 0 --
is a real strided view (a new-axis dimension's stride is never read by any
addressing math, since `viewFitsBackingBuffer` skips bounds-checking any
dimension of size <= 1), so it unconditionally claims one. The same
generalization applies to `strided_slice`: a nonzero `new_axis_mask` or a
non-unit slice stride, both previously rejected by
`computeStridedSliceViewOffset`, are expressible the same way (NumPy's
`outputStride = inputStride * sliceStride` rule, valid for negative strides
too), so both are now accepted rather than forced through the dense fallback.

The ten `OP_TRAIT_VIEW_PRODUCING` ops (`generic/shape/*.cpp`,
`generic/tensor/{strided_slice,create_view}.cpp`):

| Op | Shape fn | Status |
|---|---|---|
| `reshape_no_copy` | `reshape_no_copy.cpp:74` | Already correct -- the reference `reshapeNoAlloc` caller |
| `permute` | `permute.cpp:165` | Already correct -- `ShapeUtils::evalPermShapeInfo` + `ARRAY_COPY_OFFSET_INPUT_0` |
| `transpose` | `transpose.cpp:96` | Already correct -- `ShapeUtils::evalTransposeShapeInfo` + `ARRAY_COPY_OFFSET_INPUT_0` |
| `reshape` | `reshape.cpp:284` | Fixed -- now proves the view via `reshapeNoAlloc` against `x`'s real layout |
| `squeeze` | `squeeze.cpp:108` | Fixed -- same |
| `expand_dims` | `expand_dims.cpp:74` | Fixed -- same |
| `flatten_2d` | `flatten_2d.cpp:67` | Fixed -- tests the view against `'c'` order (the order its body always merges axes in) |
| `strided_slice` | `strided_slice.cpp:667` | Fixed -- derives the real per-axis stride/offset from `x`'s own shape info instead of a dense template; registers `stridedSliceViewOffset` as its `ViewOffsetFn` so new-axis and non-unit-stride views are no longer rejected |
| `reshape_as` | `reshape_as.cpp:53` | Fixed -- reads `y`'s shape/order but proves the view (and derives strides) from `x`'s own layout, not `y`'s |
| `create_view` | `create_view.cpp:191` | Fixed -- unconditionally claims a view for any in-bounds index list via the shared `resolveCreateViewLayout()` helper; registers `createViewOffset` as its `ViewOffsetFn` so a nonzero offset (point index, or an interval starting past 0) is a real view instead of a dense fallback |

Platform test: `DenseOpOutputTest` extends its DSP-sweep `sdCases()` to cover
all ten ops (stepped, permuted and F-ordered inputs, the plan on and off),
and asserts a view-producing op's output stays a view when the op's own body
would also keep it a view. A dedicated
`viewOffsetFnInstallsRealViewsAtNonzeroOffsets` test additionally proves, for
`create_view`'s offset case and `strided_slice`'s nonzero-offset case
specifically, that the plan's output is a zero-copy view aliasing the exact
input buffer at the exact expected offset (not merely value-equal to a copy),
bit-exact against a plain `INDArray` reference.

### Argument-dependent output reads

A dense, framework-allocated output is still only correct if the op actually
writes every element of it. Most ops do; this ADR's "pre-zeroes the outputs
that need it" (below) already covers the ones that accumulate into their
output instead of fully writing it (reductions, scatters). Which category an
op is in is ordinarily a property of the op itself and is declared once, on
the op's descriptor, as `OP_TRAIT_FULLY_WRITING`
(`NativeSlot::isFullyWriting()`, consulted by `needsZeroedOutput()`).

The matmul family breaks that assumption: `z = alpha*(x.y) + beta*z` reads
`z`'s own prior contents whenever its `beta` argument is non-zero, and writes
it fully whenever `beta` is zero. `matmul.cpp`'s descriptor cannot express
this, because the descriptor is registered once, independent of any
particular slot's bound arguments, and declares `OP_TRAIT_FULLY_WRITING`
unconditionally. Eager execution never notices: per this ADR, every
framework-allocated output is a fresh dense buffer, so eager always computes
`alpha*(x.y) + beta*0`. A dynamic shape plan slot is not reallocated on every
execution the way eager is -- across warmup, freeze and replay the same
output buffer is reused -- so a slot whose descriptor says
`OP_TRAIT_FULLY_WRITING` is never zeroed between executions and, for a
non-zero beta, silently accumulates against whatever the buffer held from a
previous replay or from uninitialized memory. This is an argument-dependent
output read: a NativeSlot's op can read its own output's prior contents as
part of computing its new one, decided by the slot's bound arguments, not by
its op name or its descriptor's static trait.

The fix resolves "does this slot read its own output" per slot, from the
slot's actual bound arguments, through the same KernelSpec contract every
lowering lane already consults to decide whether it can admit the slot
(`MatmulContract`'s GEMM row; the slot's beta is the one `kernelspec::matmulGemmFlags`
decodes for that row: `args.tArgs[1]` for the plain matmul argument ABI, a fixed 0
for the fixed-GEMM rows, which read no argument) --
`matmulReadsOutputBuffer(const NativeSlot&)` in
`libnd4j/include/graph/DspAnalysisUtils.h`. Both sites that populate a
slot's trait mask from its op descriptor
(`graph/impl/NativePlanCompiler.cpp`, `graph/impl/NativeDynamicShapePlan.cpp`)
clear `OP_TRAIT_FULLY_WRITING` for a slot this predicate accepts, immediately
after reading the descriptor's traits. From that point on the slot is
indistinguishable, to `needsZeroedOutput()` and to the plan's existing
pre-zero machinery, from any other op that accumulates into its output: no
op-name table, and no change needed for a future GEMM-family op (e.g. a
fused variant) whose KernelSpec row reports `MatmulExpansion::GEMM` and
whose `beta` tArg can be bound non-zero. `batched_gemm` needs no such
correction -- its op body nullifies every output itself, before reading
beta, so it is fully-writing regardless of beta and the descriptor's trait
is already correct for it.

Clearing the trait only moves the slot into the pre-zero path; it must still
be capture-safe. `isGapRangeCaptureSafe`
(`graph/impl/NativeDynamicShapePlan_gpubackend.cu`) used to force a whole gap
range into live (uncaptured) execution whenever any slot in it was not
fully-writing. A slot that `needsZeroedOutput()` covers is, by construction,
one `collectBatchZeroTargets` already schedules a fresh `cudaMemsetAsync` for
immediately before every composite replay (`NativeDynamicShapePlan_batchzero.cu`):
the zero is captured as part of the graph, not a host-side side channel, so
the range stays capture-safe without demotion. `isGapRangeCaptureSafe` now
accepts a slot that is not fully-writing exactly when it `needsPrezero()`.

`detectBatchedGemmGroups` (`NativeDynamicShapePlan_batchgemm_common.cpp`)
groups same-shape matmul slots by the exact bit pattern of `(alpha, beta)`
as well, and the grouped call passes that shared pair, so a beta-reading
slot is a group member like any other. A group runs its members in place of
`executeSlot`, which is where a slot's outputs are zeroed before it runs, so
the group dispatch in `executeSegmentSlotBySlot`
(`graph/impl/NativeDynamicShapePlan_segments.cpp`, the live trigger and the
functional-replay command) zeroes each member that `needsPrezero()` before
the grouped call. Without that, the grouped call's `beta*z` reads the
previous execute's product from the first grouped execute on. Composite
replay and monolithic graph replay already zero those members through
`collectBatchZeroTargets` and the segment prezero.

Eligibility, transposes, alpha and beta of a group member come from that same
decode (`kernelspec::matmulGemmFlags`, declared in
`graph/kernelspec/MatmulGemmFlags.h`), never from raw argument positions. A
fixed-GEMM row (`vlm_vision_projection`, `column_parallel_linear`,
`row_parallel_linear`) is an untransposed alpha-1 beta-0 product whose integer
arguments are tp size, tp rank and gather-or-reduce, so it groups under its
real dimensions; a row with its own argument convention (tensormmul's
contraction axes, batched_gemm's operand lists) is not grouped as a transposed
two-operand GEMM. The pre-zero and the group's beta decode through the one
function, so a slot is pre-zeroed exactly when its group's beta is non-zero.
`DspFixedGemmBatchedGroupingTest` holds the fixed-GEMM rows to this.

Groups are detected over the whole plan, not per segment. A per-segment
search found no group in AUTO or TRITON while capability partitioning gave
each lowering chain its own segment. That partitioning has since been removed
(`TritonGraphBackend::planningPolicy`: the whole capturable chain stays one
segment with compiled islands), so on one device independent matmuls of one
signature now normally share a segment; a group still spans segments wherever
a real split separates its members (device placement, the capture budget, an
uncapturable slot). A group computes every member at its trigger slot (its first member),
so a group that spans segments reads operands and writes outputs that other
segments own, before those segments are entered. Four rules follow from that:

- Dispatch (`batchedGemmGroupDispatchable`). A group that spans segments runs
  only once output pointers are stable, never on a capturing stream, and only
  while every member is placed on the trigger's device. Otherwise the trigger
  and the members run as ordinary slots. A member is skipped
  (`batchedGemmMemberCovered`) only when its group's batched call ran in the
  same plan invocation (`BatchedGemmGroup::dispatchedInvocation` equals
  `invocationGeneration_`).
- Capture. A segment that holds a slot of such a group keeps that slot live
  (ordered gap capture in `NativeDynamicShapePlan_gpubackend.cu`). A batched
  call recorded into one segment's graph would replay with other segments'
  addresses in its pointer arrays.
- Pre-zero. The trigger zeroes each beta-reading member outside its own
  segment before the batched call. Composite replay leaves a member whose
  trigger is in another segment out of its segment's entry zero, because that
  zero would land after the batched call wrote the product; the member is
  zeroed at its own slot when it runs alone.
- Devices. Input migration is a per-segment transaction:
  `platformMigrateSegmentInputs` publishes device-local copies when a segment
  is entered and `platformCleanupMigratedInputs` restores the originals when
  it exits (`NativeDynamicShapePlan_multidevice.cpp`). The trigger's segment
  therefore lists the inputs of its group's members in other segments among
  its own input sources, so the same migration stages them before the batched
  call reads them. The cached per-segment lists (`segmentInputSources_`) are
  dropped whenever the group table is rebuilt.

With the output zeroed, `beta*z` is exactly zero, but on CUDA the grouped
product is not bit-identical to a member's own matmul. The grouped call is
`cublasGemmBatchedEx`; a member on its own runs CUTLASS for
FLOAT32/HALF/BFLOAT16 (`MmulHelper::mmulMxM`, `HAVE_CUTLASS`) and
`cublasGemmEx` for DOUBLE. The first execute of a plan runs each member on
its own and matches eager execution exactly; from the first grouped execute
on the sums differ in the last bits (observed: 1 ULP in FLOAT, 8 ULP in
DOUBLE for K = 16). The two agree to within the rounding of a K-term dot
product. On CPU the grouped path runs each member's own op, so it is
bit-identical.
Platform tests: `DspBatchedMatmulBetaGroupingTest` (requested outputs, FLOAT
and DOUBLE, checked against that rounding bound),
`DspBatchPrezeroCrossDeviceTest` (intermediate outputs, a plan split across
two CUDA devices), `DspCrossSegmentBatchedGemmTest` (three independent
chains in AUTO, FLOAT/DOUBLE/HALF with beta 0 and 1; on CUDA one group of
three dispatches, covering exactly the members the plan placed outside the
trigger's segment),
`DspCpuBatchedGemmParityTest` (grouped against per-slot within the same
bound) and `DspCompositePrezeroPerSegmentTest` (groups that span segments on
the second device of a two-device plan).

## 2026-11-08: VALUE-input dtype conversion

### Context

`DataTypeAdmission.h`'s `pickOutputDataType` (used by `CONFIGURABLE_OP_IMPL`'s
and `OP_IMPL`'s generated shape functions) already widens a framework-allocated
output's dtype correctly: an op whose descriptor admits `ANY`/`INTEGER`/`BOOL`
at some input, against a float-only (or `INHERIT`) output, gets the right
output dtype today. The gap is downstream of that, in the op body: the native
body or helper the op calls to actually compute often dispatches over a
narrower type set than the descriptor admits (one float compute type, a
single-type fast-path kernel, etc.), so a call with a genuinely non-float
input at that position still reaches it unconverted. Depending on the op this
surfaced as a clean dispatch error (`lstmLayer` with an `INT32`/`BOOL` weight
or state tensor: `operator+ ... Cannot multiply different types`,
`Unexpected error with data type BOOL ... usualGemm_THRICE`; the activation
`*_bp` family with an integer `input`) or, worse, silent memory misread
(`maximum`/`minimum`/`reversesubtract`/`squaredsubtract`/`reversemod`'s
`applyPairwiseTransform`/`BroadcastHelper` fast paths, which assume same-type
operands and do not reject a mismatch).

Before this change the fix was applied by hand, per op, wherever someone hit
it: `Log1p`'s body compared `x->dataType()` to `z->dataType()` and cast `x` on
mismatch; `NDArray::applyTransform`'s `StrictOps` overload (`array/NDArray.hXX`)
carries the identical fallback inline, which is why every activation that
routes its *forward* pass through one `applyTransform` call (`sigmoid`, `tanh`,
`softplus`, `hardtanh`, `selu`, `softsign`, `hardsigmoid`) was already safe;
`add`, `divide`/`divide_bp`, `multiply`, `subtract`, `floormod`, `mod`,
`reverse_divide`, `realdiv` and the loss ops (`meanSqErr`,
`absoluteDifference`, `hingeLoss`, `huberLoss`, `logLoss`, `softmaxCrossEntropy`)
each independently wrote their own cast-the-mismatched-operand block. The
audit for this change found the pattern repeated at least a dozen times and,
in the un-audited ops the sweep could not fully verify, not applied at all.

A fully automatic rule ("convert every admitted-but-mismatched input") is not
safe: an op can mix a VALUE operand (computed together with the output) and
an INDEX/SHAPE/AXIS/CONDITION operand at the same broad admission.
`lstmLayer`'s `seqLen` (a per-batch length, read as an index/mask, never
converted) sits in the same blanket `setAllowedInputTypes(ANY)` as its
weight and state tensors; `moments`' optional axis vector (already declared a
shape-value input via `setShapeValueInputs({1})`) sits in the same blanket
admission as its data input. Converting either to float would be silently
wrong, not merely redundant.

### Decision

**One mechanism, in `DeclarableOp::execute`, converts an op-declared VALUE
input to the op's compute dtype (output 0's actual, already-resolved dtype)
immediately before the helper/native body runs, for exactly the inputs the
op lists.** The VALUE/INDEX split is declared once per op, in `DECLARE_TYPES`,
on `OpDescriptor` -- a declaration of what the op is, the same way
`setAllowedInputTypes`/`addTraits`/`setShapeValueInputs` already are, not
code in the op body:

- `OpDescriptor::setValueInputs({indices...})` -- the common case, a fixed
  list of input positions that are VALUE operands.
- `OpDescriptor::setValueInputFn(ValueInputFn)` -- an escape hatch, a function
  pointer an op registers (mirroring the existing `OpDescriptor::ViewOffsetFn`
  pattern) for the rare op whose VALUE/INDEX split cannot be written as a
  fixed list because an earlier optional input shifts a later one's position.
  `lstmLayer`/`lstmLayer_bp` are the only op in this audit that needs it:
  `seqLen`'s position depends on whether `hasBiases` (an earlier optional
  input) is set.
- `OpDescriptor::isValueInput`/`hasValueInputs` -- the two read-side queries;
  `hasValueInputs()` is the single cheap check every op that does not use the
  mechanism pays (a null/empty check, same cost class as every other trait
  query already on the hot path).
- Derived from `OP_TRAIT_ACTIVATION`, with no per-op list: an activation is a
  pointwise function of input 0 (x, in the forward op and in every `*_bp`)
  computed in output 0's dtype, so an activation that declares nothing has
  input 0 as its VALUE input. Later inputs keep their own contract: dropout's
  noise shape is not converted, and neither is `LegacyScalarOp`'s scalar, whose
  compute type that op resolves itself through `scalarOpComputeType`. An
  explicit `setValueInputs`/`setValueInputFn` replaces the derived set.

`DeclarableOp::execute`'s new `ValueInputDtypeGuard` (file-local to
`ops/declarable/impl/DeclarableOp.cpp`) resolves the compute dtype once via
`getZ(*block, 0)` after validation/output-allocation and the empty-input
short-circuit, then for each declared VALUE input whose wired dtype differs,
casts it (`NDArray::cast`, the same primitive `Log1p` and every hand-written
site above already used -- it already allocates through the array's own
`LaunchContext`/workspace and is CPU/CUDA-safe with no added synchronization)
and swaps the temporary in via `Context::setInputArray`, then restores the
original pointer and deletes the temporary in its destructor, so a `Context`
reused across replay/pooled-plan executions is left exactly as it was found.
The guard only ever touches `Context::fastpath_in()` positions: an input that
resolves through the legacy `VariableSpace`/`Variable` path instead (fastpath
not in use for that call) is left untouched, because that path is shared
graph state the guard must not alias -- unchanged from today's behavior for
that path, not newly fixed.

An in-place op needs no special case: its output *is* its input 0, so
`original->dataType() == computeType` is trivially true at that index and the
guard is a no-op there, exactly mirroring `Log1p`'s own same-dtype fast path
generalized to every op.

Ops marked `setValueInputs`/`setValueInputFn` by this change: `Log1p`
(`generic/linalg/log1p.cpp`, hand conversion removed, body now a single
`applyTransform` call like the other activations); every activation `*_bp`
(`generic/nn/activations/*.cpp`) through the `OP_TRAIT_ACTIVATION` derivation
rather than a list -- the first pass listed seven of them and missed `relu_bp`,
`relu6_bp`, `elu_bp`, `lrelu_bp`, `thresholdedrelu_bp`, `cube_bp`,
`rationaltanh_bp`, `rectifiedtanh_bp` and `crelu_bp`, which is why the set is
derived (`cube_bp` gained the `OP_TRAIT_ACTIVATION` its siblings and its
KernelSpec row family already carried); `lstmLayer`, `lstmLayer_bp`
(`generic/nn/recurrent/lstmLayer.cpp`, via `setValueInputFn`, every input
except `seqLen`'s resolved position); `maximum`, `minimum`, `reversesubtract`,
`squaredsubtract`, `reversemod` and `maximum_bp`/`minimum_bp`
(`generic/broadcastable/*.cpp`, the broadcastable ops the audit found with no
existing hand-cast); `matrix_determinant`, `log_matrix_determinant`,
`logdet`, `cholesky`, `sqrtm` (`generic/linalg/*.cpp`, input 0); `moments`
(`generic/linalg/moments.cpp`, input 0 only -- input 1 is the axis vector,
already an `setShapeValueInputs` entry and deliberately not a value input).

Not changed by this pass: the dozen-plus ops listed above that already carry
a correct hand-written cast (`add`, `divide`/`divide_bp`, `multiply`,
`subtract`, `floormod`, `mod`, `reverse_divide`, `realdiv`,
`meanSqErr`/`absoluteDifference`/`hingeLoss`/`huberLoss`/`logLoss`/
`softmaxCrossEntropy`) or route through `applyTransform`'s `StrictOps`
fallback (every activation's forward op). Removing their now-redundant
per-op casts in favor of this mechanism was not part of that pass: each has several
call sites to re-verify (`add`/`divide`'s ~10 fast-path returns per op) and
is lower-value than fixing the previously-unprotected ops above. Also
flagged but not yet body-verified: `softmaxCrossEntropyWithLogits`,
`sigmCrossEntropy`, `cosineDistance`, `adjust_contrast`,
`reversesubtract_bp`/`squaredsubtract_bp`/`reversemod_bp` (mixed shape-only
vs. arithmetic use of `x`/`y` -- only `epsNext` clearly needs conversion, and
whether `transform::Neg`'s dispatch already protects it was not checked),
and any op outside this audit's `ops/declarable/generic` sweep for the
literal `setAllowedInputTypes(ANY|idx, ANY)` pattern.

## 2026-11-16: Caller-provided outputs of another float type (staged T)

### Context

The typed fused kernels (fused_gelu, fused_gelu_bp, fused_bias_dropout_residual,
fused_rope / rope and their backprops, fused_mrope, dual_rope) are instantiated
for the input type T. Their descriptors admit an output of any float type, and a
caller may provide one. Native CPU and CUDA computed in `AggregateType<T>`, wrote
a dense T buffer and assigned it into the caller's array: an output of another
float type Z held `Z(T(acc))`. Three things disagreed with that:

- dual_rope (CPU and CUDA) wrote T elements straight into the Z buffer: wrong
  values, and a write past the buffer when `sizeof(T) > sizeof(Z)`.
- The KernelSpec rows declared only the T -> T diagonal
  (`builtinNativeFloatSignature`), and the rotation contract rejected
  `outputType != dataType`, so every compiled lane (Vulkan, Triton, CPU-MLIR,
  ...) declined these calls ("declares no signature for (F32) -> F64",
  "rotation output dtype differs from its data").
- The staging helper existed as four copy-pasted statics
  (`helpers/{cpu,cuda}/fused_llm_ops`, `helpers/{cpu,cuda}/fused_mrope`).

### Decision

`Z(T(acc))` is the contract, stated once per layer:

- Native: `ops/declarable/helpers/dense_staging.h` is the one staging helper
  (`denseInType`, `denseOutputInType`, `finishStagedOutput`,
  `retireStagingTemporary`, retired through `MmulHelper::deleteTemporary`), and
  every listed kernel, dual_rope included, writes T through it.
- KernelSpec: `StagedFloatOutputSignature.h` declares the (T, ..., T) -> Z
  square over the float types (`independentOutputType`, `ANY_IN_MASK`,
  `NATIVE_FLOAT` of T). It replaces the same-type signature on fused_gelu,
  fused_gelu_bp and fused_bias_dropout_residual. `describeMap` hands every lane the
  body with the T round composed (`stagedFloatOutputGraph`: each `STORAGE_ROUND`
  and each stored output become `CONVERT(CONVERT(x, T), compute)`) when T is
  narrower than compute; the store converts compute -> Z unchanged. The
  validator gives the signature its own branch and counts its T -> T diagonal as
  uniform coverage.
- Rotation: `RotationContract.h` admits any native float output;
  `emitRotation` converts the staged T result (rotated pairs and pass-through
  tail) into Z, and `admitRotation` checks that conversion.
- The bias-sum RANDOM program holds native's T in `drawStorage` (x's type) and
  converts into the output's storage once, at the store.
- VALUE-input conversion: these ops carry the op-local trait
  `OP_TRAIT_STAGED_FLOAT_OUTPUT` (`OpDescriptor.h`). For them
  `OpDescriptor::valueInputComputeType` names T -- the type-promotion join
  (ADR-0166) of the floating VALUE inputs -- instead of output 0's type, and
  `ValueInputDtypeGuard` converts the VALUE inputs to T. Before this, the guard
  converted fused_gelu's x (an `OP_TRAIT_ACTIVATION` VALUE input) and
  fused_gelu_bp's {x, dL/dz} to the caller's Z, so a FLOAT input with a DOUBLE
  output computed in DOUBLE and held `Z(acc)`, not `Z(T(acc))`. The join never
  narrows: a FLOAT x beside a DOUBLE dL/dz stages in DOUBLE. The KernelSpec
  mirror reads the same rule (`RowGraph.cpp`'s `rowGraphConvertedInputs` /
  `rowGraphForCall` cast converted inputs to `valueInputComputeType`). The
  2026-11-08 rule above (an activation computes in output 0's dtype) still
  holds for every op without the trait.
- Open gap (OpenVINO bf16 islands, owner: OV lane + `patch_openvino.cmake`):
  an island compiled with `inference_precision(bf16)` (`OpenVinoGraphBackend.cpp`
  `islandPrecisionsOf`, hosts with native BF16) can execute the lane's f32
  staged-T compute in bf16. `ov::disable_fp16_compression` does not survive
  Snippets tokenization (`DisableFP16Compression::is_copyable()` is false), so
  `EnforceInferencePrecision` re-types the resulting Subgraph's f32 ports. The
  same gap covers every float-accumulated Convert-up chain in such an island; it
  predates the staged-T trait. The fix goes through the OV patch, and the
  invariant is checked on the compiled graph's runtime precisions, not on the
  pre-compile `ov::Model`. This host has no BF16 ISA, so that path is
  unvalidated here.

Platform test: `FusedLlmOpsLayoutTest#outputsOfAnotherTypeHoldTheStagedResult`
(every (T, Z) pair of the four float types, bit-exact against the same-type
result converted to Z, plus dual_rope's reference and a stepped same-type output).

## 2026-11-18: Recurrent cells and loops convert their value inputs in the body

### Context

`lstmCell`, `lstm`, `lstmBlockCell`, `lstmBlock`, `static_rnn`, `dynamic_rnn`,
`static_bidirectional_rnn`, `dynamic_bidirectional_rnn` and `sru` admit any input type
and return floating outputs. Their shape functions typed the outputs from `x`
(`dynamic_rnn` from `Wh`), and their bodies handed the raw operands to helpers that compute
in one floating type, so a call whose operands differed in type, or whose state or weights
were integer, returned the wrong type or failed inside a helper. `dynamic_rnn` also
admitted only floats at inputs 1 to 3. `gruCell`, `gru` and `sruCell` already converted in
their bodies.

### Decision

The contract is the 2026-11-08 one, stated for these ops. Every value input (data, state,
weights, biases, the dropout mask of `sru`) is accepted in any type. The floating outputs
have the type-promotion join (ADR-0166) of the floating value inputs, FLOAT32 when none is
floating. An input of another type is converted to it, an output of another type is
computed in it and converted into the caller's array, and the caller's inputs are never
written. Descriptors only widen. A sequence length (`maxTimeStep`, `lstmBlock`'s maximum
length) is an index: it takes no part in the join and keeps its type.

They convert in the body rather than through `setValueInputs`: `ValueInputDtypeGuard`
converts to output 0's type on the fast path only and stages no output, and these ops need
the join as the compute type and a staged output when the caller's is of another type, as
the three ops above already did. `ops/declarable/helpers/value_input_stage.h` holds the
rule once for the nine: `valueInputJoinType` (used by each shape function and body, so the
two cannot disagree) and `ValueInputStage` (the converted inputs, the staged outputs and
their commit). Its temporaries are retired through `MmulHelper::deleteTemporary`, as
`dense_staging.h`'s are, because the helpers' kernels read them asynchronously.

Platform test: `RecurrentValueInputDataTypeTest#outputHasTheJoinOfTheFloatingValueInputTypes`
(all twelve recurrent ops, every data type beside four state and weight types).

## 2026-11-19: Activation-and-multiply states every (gate, up, out) tuple

### Context

`silu_and_mul` and `gelu_and_mul` admit every float type at the gate X, the up
operand Y and the output Z (`DECLARE_TYPES` is `ALL_FLOATS` for all three). Native
(`helpers/activation_mul.h`, `helpers/cpu/activation_mul.cpp`) runs two stages with two
accumulators: `act = static_cast<X>(f(gate))` evaluated in `AggregateType<X>`, then
`z = static_cast<Z>(AccP(act) * AccP(up))` with `AccP = AggregateType<promote_type3<X, Y, Z>>`
(FLOAT32, or DOUBLE when any of X, Y, Z is DOUBLE). The rows stated 13 of the 16 (X, Y)
pairs and only with Z == X (`PROMOTED` + `SAME_AS_INPUT0`); the three pairs of a narrower
X beside a DOUBLE Y were declined because the activation and the product accumulate in
different types there, and every Z != X was declined because the signature stored input
0's type. The platform test asserted those declines.

### Decision

Nothing new in the expression language: the statement needs no `ExprOp`, signature
field or `KernelComputeType`. The existing pieces already carry each part, and
`PromotedValueOutputSignature.h` admits them together once:

- Signature: one `PROMOTED` signature per row (`builtinPromotedValueOutputSignature`;
  inputs and output over the four float types, `sameInputTypes = false`, `ANY_IN_MASK`
  with `independentOutputType`, `bodyDescribes`). It states all 64 (X, Y, Z) tuples; one
  signature, because `signaturesOverlap` compares only input masks. `validateSignature`
  accepts a `PROMOTED` signature that does not store input 0's type only when
  `isPromotedValueOutputSignature` holds (float operands, float output, no predicate or
  index operand), and gives it a body branch that rejects `BOUNDED_LOOP` and
  `INPUT_GATHER`.
- Compute: `PROMOTED` is the promoted accumulator of every operand, the inputs and the
  output (`promotedCompute`, `KernelExprEmitter.cpp`). That is `AccP`. A
  `SAME_AS_INPUT0` signature (prelu, swish_mul_bp, crop_and_resize) has Z == X, so the
  fold changes nothing for it.
- Operands and store: WIDEN carries each input from its own storage type to the compute
  type, NARROW carries the root to Z once, so the operand tuple needs no further
  statement.
- The round: the body's `STORAGE_ROUND` is native's `static_cast<X>`, a round to the VALUE
  operand's storage, not Z's. `describeMap` composes it with `promotedValueRoundGraph`
  (`KernelExprMath.cpp`) as the `CONVERT(CONVERT(f, X), compute)` pair that
  `stagedFloatOutputGraph` composes for a staged output, and, unlike a staged output,
  leaves the root unstaged: the product rounds once, at the store. The rewrite runs only
  when `promotedValueOutputNeedsRound` (Z != X, or X's accumulator is not the compute
  type), so every tuple the `SAME_AS_INPUT0` form already stated keeps the body, the
  lane programs and the coverage cells it had.
- The second accumulator: when X's accumulator (FLOAT32) is narrower than the compute
  type (X narrower, Y or Z DOUBLE), the nodes under the round carry the node-level scope
  `ExprNode::computeType = AccX` (`ExprGraph::setNodePolicy`), the mechanism every lane
  already implements (`scopedComputeNodePolicy` and each lane's own registration). A node
  both the activation and the product read exists once per scope, so neither sees the
  other's precision. The scope exit is an explicit `CONVERT`, as
  `exprGraphHasUnconvertedScopeBoundary` requires.

Per tuple class: X DOUBLE, compute DOUBLE, the round is the identity; X narrower with no
DOUBLE in Y or Z, compute FLOAT32 = AccX = AccP, the round is a CONVERT pair (the
identity for FLOAT); X narrower with a DOUBLE Y or Z, compute DOUBLE, the activation
scoped to FLOAT32, rounded to X, converted up, the product in DOUBLE narrowed to Z.

The lanes change nothing: each already maps a scoped node policy and `CONVERT`, so the
rewritten body is the whole of what a lane sees. The coverage census still resolves a
uniform (T, T) -> T cell as before; the output oracle for mixed inputs is the ADR-0166
join, while native's own default output type stays input 0's (a caller that wants another Z
names it, which native accepts).

Platform test: `ActivationMulRowParityTest#referenceLaneEqualsNativeOnEveryTuple` (all 64
(X, Y, Z) tuples of silu_and_mul and of gelu_and_mul in both approximations, explicit
outputs, bit-exact against native on the reference lane),
`theRowStatesEveryTupleNativeAdmits` and
`theRowStatesOnePromotedSignatureWithAnIndependentFloatOutput`. The compiled-lane sweep
(`laneEqualsNativeOnEveryPair`) covers all 16 (X, Y) pairs with Z == X, since a SameDiff
graph cannot name Z.

## Consequences

- Outputs of ops over views, F-ordered and permuted inputs are dense in their
  order: CPU, CUDA, Vulkan and the plan. A stepped input no longer makes the op
  write past its output.
- Allocated outputs no longer carry the view flag: they are closed and freed with
  their buffers, and the plan pre-zeroes the outputs that need it.
- A slot's "fully writing" trait is no longer purely a property of its op
  descriptor: `matmulReadsOutputBuffer` can clear it per slot when the slot's
  bound arguments (beta) make the op read its own output. Such a slot is
  pre-zeroed like any other accumulating op and stays capture-safe through
  the existing batch-zero path; see "Argument-dependent output reads" above.
  Platform test: `DspMatmulBetaOutputParityTest` (matmul and batched_gemm,
  raw-bit parity with native eager across warmup/freeze/replay, finite and
  non-finite beta).
- `kv_scatter` and `paged_kv_append` describe an output that aliases input 0 and
  need a view; an output allocated for them is a new array (as it already was
  in the plan and in native-only execution).
- Descriptors returned by `calculateOutputShape` (and the JNI
  `calculateOutputShapes2`) are unchanged, so Java code that reads them sees what
  it saw.
- One shape function did change: `conv2d`. It described its output in `'f'` order
  with the strides of an old DL4J im2col layout ([oC][bS][oH][oW] permuted). This
  rule already dropped those strides. The `'f'` order still made every `conv2d`
  output F-dense, which compiled backends that take dense C boundaries reject
  (OpenVINO), and which the ACL helper's `'c'` output check never admitted.
  `conv2d` now describes a dense output in its input's order, like `conv3d` and
  `depthwise_conv2d`. The CPU and CUDA helpers assign their result into the
  output's layout either way.
- Platform tests: `DenseOpOutputTest` (every allocation route over every input
  layout, the plan on and off, outputs that are views stay views).
- Six of the ten `OP_TRAIT_VIEW_PRODUCING` shape functions (`reshape`,
  `squeeze`, `expand_dims`, `strided_slice`, `flatten_2d`, `reshape_as`) and
  `create_view` no longer describe a view from the target shape/order alone;
  each now proves it against the real input layout via `reshapeNoAlloc` (or,
  for `create_view`, its own offset-equality check) before claiming it, and
  falls back to a plain dense descriptor otherwise. See "View-producing shape
  functions must derive their strides from the real input" above.
- An op whose descriptor admits a wider input dtype than its body computes in
  declares its VALUE inputs (`OpDescriptor::setValueInputs`/`setValueInputFn`)
  and `DeclarableOp::execute`'s `ValueInputDtypeGuard` converts them to output
  0's dtype before the body runs, instead of each op hand-casting. See
  "2026-11-08: VALUE-input dtype conversion" above.
