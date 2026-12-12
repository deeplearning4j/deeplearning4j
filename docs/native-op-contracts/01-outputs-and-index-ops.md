# Native op contracts developer reference: dense outputs, scatter and gather, segment ops, partition and stitch

This file is detail for [ADR 0131](../../ADRs/0131%20-%20Native%20op%20contracts.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0131 | Framework-allocated op outputs are dense | Accepted (2026-10-04). |
| ADR-0128 | Scatter and gather index semantics | Accepted (2026-10-03). |
| ADR-0132 | Segment op semantics | Accepted (2026-10-04). |
| ADR-0133 | Dynamic partition and stitch semantics | Accepted (2026-10-04). |

## Framework-allocated op outputs are dense (ADR-0131)

**Former status:** Accepted (2026-10-04). Its VALUE-input part is amended by ADR-0166.

Framework-allocated outputs kept the strides of a shape descriptor that many ops copy from an input.
A stepped view (a [4, 70] slice with strides [141, 2]) then addressed element 561 of a 280-element buffer,
corrupting the heap on CPU or device memory on CUDA. The decision: an output the framework allocates is a new,
dense array in the descriptor's shape, data type and order.

### Dense allocation rule (ADR-0131 decision)

- The empty flag stays. Strides are the dense strides of the order. The view, needs-copy, padded-buffer and
  copy-offset flags are dropped.
- An empty descriptor allocates nothing. A view of an input is not allocated from its descriptor and keeps
  its strides.
- Java: `Shape.allocationShapeInfo(DataBuffer)` is used by `createFromDescriptor`. Native:
  `denseOutputShapeInfo(const LongType*)` in `libnd4j/include/helpers/DenseOutputShape.h` is used by
  `DeclarableOp::prepareOutputs` and the dynamic shape plan.
- Shape functions and `NDArray` constructors (`copyStrides = true`) do not change.

The plan's placeholder for a view-capable op's primary output keeps its strides only when they
address no more than its `length` buffer (`viewStandInShapeInfo`, `shapeInfoFitsItsLength`). Otherwise it is dense.

### View-producing shape functions prove the view

A view-producing shape function must check the view against its own input before it describes one.
`reshape`, `squeeze`, `expand_dims`, `strided_slice`, `flatten_2d` and `reshape_as` built descriptors from the
target shape alone, and `create_view` built a dense one. The zero-copy install path gated only on `needsCopy`,
so a wrong but in-bounds descriptor aliased the input buffer (a ~12% non-crashing error in
`DspOpenVinoAttentionBisectionTest.buildPieceC`). The candidate is checked with `helpers::reshapeNoAlloc`
(`libnd4j/include/helpers/reshapeNoCopy.h`), or `resolveCreateViewLayout()` for `create_view`. On success it sets
`ARRAY_COPY_OFFSET_INPUT_0` and the real strides; on failure it is dense.

#### Op-owned view offset (`OpDescriptor::ViewOffsetFn`)

A view-producing op may register a `ViewOffsetFn` giving the view offset from input 0. The null
default means input 0's offset. `strided_slice` (`stridedSliceViewOffset`) and `create_view` (`createViewOffset`)
register one. The executor's `computeStridedSliceViewOffset()` is removed.

### Argument-dependent output reads

`OP_TRAIT_FULLY_WRITING` is declared once per op. The matmul family computes `z = alpha*(x.y) + beta*z`, which
reads the prior `z` when `beta` is non-zero. Plan slots reuse output buffers across warmup, freeze and replay, so
a fully-writing slot accumulated into stale data.

- `matmulReadsOutputBuffer(const NativeSlot&)` (`libnd4j/include/graph/DspAnalysisUtils.h`) decides per slot from
  its bound arguments. `NativePlanCompiler.cpp` and `NativeDynamicShapePlan.cpp` clear `OP_TRAIT_FULLY_WRITING`
  for such slots, so they are pre-zeroed.
- `isGapRangeCaptureSafe` accepts a non-fully-writing slot exactly when it `needsPrezero()`.
- Batched groups (`detectBatchedGemmGroups`, keyed by the exact bits of `(alpha, beta)`) compute all members at the
  trigger. A group spanning segments runs only with stable output pointers, never on a capturing stream, and only
  when all members are on the trigger's device.
- On CUDA the grouped product differs in the last bits (1 ULP FLOAT, 8 ULP DOUBLE at K = 16); CPU is bit-identical.

### VALUE-input dtype conversion (addendum of 2026-11-08)

`DeclarableOp::execute` converts each op-declared VALUE input to the op's compute dtype (output 0's resolved dtype)
before the body runs (`ValueInputDtypeGuard`). Ops declare the set with `setValueInputs({...})`, or with
`setValueInputFn(ValueInputFn)` where an optional input shifts positions (`lstmLayer`, `lstmLayer_bp`). Activations
derive input 0 from `OP_TRAIT_ACTIVATION`. Index, shape, axis and condition inputs are never converted: a VALUE and
an INDEX operand can share one broad admission, so converting every admitted-but-mismatched input is unsafe.

Open: `softmaxCrossEntropyWithLogits`, `sigmCrossEntropy`, `cosineDistance`, `adjust_contrast`,
`reversesubtract_bp`, `squaredsubtract_bp` and `reversemod_bp` are flagged but not body-verified.

### Caller-provided outputs of another float type (staged T; addendum of 2026-11-16)

Supersedes: for the ops below, the 2026-11-08 conversion of VALUE inputs to output 0's type. The 2026-11-08 rule
holds for other ops.

Rule: `fused_gelu`, `fused_gelu_bp`, `fused_bias_dropout_residual`, `fused_rope`/`rope` and their backprops,
`fused_mrope` and `dual_rope` compute `Z(T(acc))`, where T is the input type and Z the caller's float type. The
trait `OP_TRAIT_STAGED_FLOAT_OUTPUT` (`OpDescriptor.h`) makes the VALUE-input compute type the join (ADR-0166) of
the floating VALUE inputs, which never narrows. Reason: `dual_rope` wrote T elements into Z buffers (wrong values,
and overruns when `sizeof(T) > sizeof(Z)`).

Open gap: OpenVINO bf16 islands can run staged-T compute in bf16, because `ov::disable_fp16_compression` does not
survive Snippets tokenization. Owner: the OV lane and `patch_openvino.cmake`.

### Recurrent cells and loops convert in the body (addendum of 2026-11-18)

Ops: `lstmCell`, `lstm`, `lstmBlockCell`, `lstmBlock`, `static_rnn`, `dynamic_rnn`, `static_bidirectional_rnn`,
`dynamic_bidirectional_rnn`, `sru`. Every value input type is accepted. Floating outputs take the ADR-0166 join of
the floating value inputs (FLOAT32 if none). Caller inputs are never written, and descriptors only widen. A sequence
length is an index and takes no part in the join. Conversion happens in the body, not through `setValueInputs`,
because the guard stages no output. The helpers are `valueInputJoinType` and `ValueInputStage` in
`ops/declarable/helpers/value_input_stage.h`.

### Activation-and-multiply states every (gate, up, out) tuple (addendum of 2026-11-19)

For `silu_and_mul` and `gelu_and_mul`, native computes `act = static_cast<X>(f(gate))` and then
`z = static_cast<Z>(AccP(act) * AccP(up))`, with `AccP` the promoted accumulator of X, Y and Z.
Supersedes: the earlier rows, which stated 13 of the 16 (X, Y) pairs and only Z == X. One `PROMOTED` signature
(`builtinPromotedValueOutputSignature`, `PromotedValueOutputSignature.h`) now states all 64 (X, Y, Z) tuples. The
product rounds once.

**Implementation state:** the source records the rules above as in place; the open gap is the only partial item.

**Open work:** the OpenVINO bf16 gap (OV lane); body verification of the flagged value-input ops.

**Rejected alternatives:**
- Changing the 156 + 15 + 26 shape functions and their macros (about 160 files; later shape functions stay unprotected).
- Automatic conversion of every admitted-but-mismatched input.
- `setValueInputs` for the recurrent ops (the guard lacks the join and the staging).
- An op-name table for beta-reading GEMM ops.

### Dense allocated outputs (ADR-0131 consequences)

- Outputs of ops over views, F-ordered and permuted inputs are dense in their order on CPU, CUDA,
  Vulkan and the plan. Allocated outputs carry no view flag.
- `matmulReadsOutputBuffer` may clear the "fully writing" trait per slot when beta makes the op read
  its output. Such a slot is pre-zeroed and stays capture-safe.
- `kv_scatter` and `paged_kv_append` alias input 0 and need a view. `calculateOutputShape` descriptors
  are unchanged.

### conv2d and view-producing shape functions (ADR-0131 consequences)

- `conv2d` describes a dense output in its input's order, not `'f'` order, which OpenVINO rejects.
- Six of the ten `OP_TRAIT_VIEW_PRODUCING` shape functions and `create_view` prove a view against the
  real input layout before claiming it. Otherwise they return a plain dense descriptor.

### VALUE-input dtype conversion (ADR-0131 consequences)

Ops declare VALUE inputs (`OpDescriptor::setValueInputs`/`setValueInputFn`). `ValueInputDtypeGuard`
converts them to output 0's dtype before the body runs.

**Implementation state:** in effect. Tests: `DenseOpOutputTest`, `DspMatmulBetaOutputParityTest`.

## Scatter and gather index semantics (ADR-0128)

**Former status:** Accepted (2026-10-03).

The scatter ops and `gather` left repeated, out-of-range and empty indices, types and gradients to each
kernel. CUDA lost updates on repeated destinations. The decision fixes one pairing rule and one
scheduling-independent result per op on every backend.

### Pairing (ADR-0128 Decision)

Index k names slice `indices[k]` of the output's first dimension. Update slice k is the k-th run of
`sliceLen = output.length / output.shape[0]` update elements. For `scatter_nd*`, index row r (a run of
`indexDepth` elements) names the leading output coordinates.

### Repeated indices (ADR-0128 Decision)

- Updates to one destination apply in index order for every op; `lock` has no semantics. Update ops
  keep the last write. Products, quotients, maxima and minima see every update and round at each step.
  Results are bit-identical on CPU and CUDA.
- `scatter_add` and `scatter_sub` sum two or more updates in `AccT = AggregateType<T>` (FLOAT for HALF
  and BFLOAT16) and round once: `out = (T)((AccT)out + acc)`. A HALF destination receiving 2048 + 1 + 1
  gives 2050.
- `scatter_nd`, `scatter_nd_add` and `scatter_nd_sub` fold from +0. `scatter_nd_update` keeps the row
  with the highest linear row id.

### Grouping and helpers (ADR-0128 Decision)

Each valid index k gets key `index * U + k`; out-of-range and padding keys get the int64 maximum. Work
items are (group, slice element) pairs, race-free with no atomics. CUDA sorts keys in stream-ordered
launches, so it records under graph capture. On the CPU, add and sub with repeats use the sorted
grouping. Other ops walk the indices per element position, O(sliceLen x indices) rather than
O(output length x indices).

### Graph backends (ADR-0128 Decision)

- Triton: `scatter_nd` and `scatter_nd_update` take one owner per output element
  (`TritonIRBuilder::emitScatterNdSection`), with no phases and no atomics. Slots with `checkIndices`
  stay native.
- Vulkan: each scatter op is a `VulkanLoweringContract::GENERAL_STAGES` device plan (`planScatter`),
  recorded identically by eager and DSP replay. With `checkIndices` set, a device status word gates every
  write, so a rejected call leaves the output untouched.
- KernelSpec lanes: `INDIRECT` rows with direction `SCATTER` use the central owner-computes program
  (`emitScatterIndexOwnerComputes`). No lane substitutes a vendor scatter primitive. Coordinates are
  INT64 whatever the index type.

### Gather index read (ADR-0128 Decision)

`gather`, `gather_nd`, `embedding_lookup` and `legacy_pull_rows` share one index-read program
(`map_templates::emitIndexRead`, `MapTemplates.h`). It reads ids with `OFFSET` and `TAKE`, forms one
table position, and selects a zero for out-of-range ids. Only `legacy_pull_rows` clamps. A lane admits
the family only with the full token set (`admitIndexReadTokens`); otherwise the slot runs natively.
`IndexCheckGuard` (`IndexMovement.h`) checks frozen ids at compile time, re-checks external ids before
each replay, and declines device-produced ids.

### Out-of-range, empty and typed inputs (ADR-0128 Decision)

- Scatter ops skip out-of-range indices on every backend. Gather-family ops write zeros, and `gather_bp`
  contributes nothing. Ops never wrap negative indices, and clamp-to-nearest-slice is retired.
- `per_layer_embedding`, `csr_edge_gather` and `csr_edge_gather_bp` zero-fill out-of-range ids and accept
  empty tables.
- `checkIndices` raises an error on CPU, CUDA and Vulkan scatter; Vulkan `gather` does not. With no
  indices the output is the input (`scatter_nd`: zeros). Updates of another type are cast to the output
  type.

### Gradients (ADR-0128 Decision)

With `g = dL/dout`: mul gives `g * ref * (the other updates)`; div gives `-g * out / u_k`; update gives
`g` to the last write only; max/min split `g` evenly among ties; `scatter_nd_add/sub` give
`±gatherNd(g)`, and `scatter_nd` gives `gatherNd(g)`. `GradCheckUtil` treats only two zero gradients as
agreeing.

**Implementation state:** stated for CPU, CUDA, Triton, Vulkan and the KernelSpec lanes. Tests:
`ScatterSemanticsTest`, `GatherFamilyOutOfRangeZeroFillTest`, `ScatterGradientTest`.

**Open work:** MLX scatter emission has not been executed; no MLX device is on the Linux hosts.

**Rejected alternatives:** a phased Triton scatter lowering (needs a launch barrier); index coordinates
narrower than INT64 (failed lane verifiers, removed); clamping ids to the nearest slice (retired).

## Segment op semantics (ADR-0132)

**Former status:** Accepted (2026-10-04); renumber on merge if 0132 is taken.

The segment ops disagreed between CPU, CUDA and TensorFlow, and CUDA failed above small sizes. The decision fixes one
arithmetic and one set of id and backprop rules.

### One arithmetic for every backend (ADR-0132)

The policy structs in `helpers/segment_semantics.h` are shared. CPU helpers call the host range functions; CUDA
kernels call the same policy functions per element.

- Empty segment: sum, mean and sqrt_n give 0; prod gives 1; max and min give the lowest or highest value of the type.
- A NaN makes max or min NaN. HALF, BFLOAT16 and FLOAT sum in FLOAT; DOUBLE in DOUBLE; integers wrap modulo 2^32 or 2^64.
- Mean is `sum / count` and sqrt_n is `sum / sqrt(count)`, applied once to the finished accumulator, then rounded once.
- sum, prod, max and min output the input's type. Mean and sqrt_n of integers output the default floating type.

### Ids (ADR-0132)

Sorted ops reject negative and decreasing ids; unsorted ops require every id in `[0, numSegments)`. Violations throw,
naming the id. There is no silent drop. The rules are `sortedIdViolation` and `rangeIdViolation`. Validating ops declare
`OP_TRAIT_HOST_READBACK` and run live under DSP, never inside a captured segment. Backprops do not validate.

### Backprops (ADR-0132)

The max/min gradient goes whole to every element equal to the extremum. The product gradient follows TensorFlow's three
cases: no zero gives `prod / x`; one zero gives a gradient only to that element; two or more give none. It is built from
`SegProdNonZero` and `SegZeroCount`.

### CUDA and sequence_mask (ADR-0132)

Launches cap the grid only; kernels stride with 64-bit indices. Validation copies one 24-byte report with
`cudaMemcpyAsync`, and no launch synchronizes. An explicit `sequence_mask` maximum is the exact width, with longer
lengths truncated. Only an omitted maximum is inferred from the longest length; expanding an explicit maximum is
incorrect.

### segment_softmax (ADR-0132)

Ids are sorted and in `[0, K)`. The max is over finite logits (0 if none). A non-finite logit takes a bounded shift:
+88 for +inf and NaN, -88 for -inf. The sum is floored at 1e-6.

**Implementation state:** Stated as made in the Consequences section; no per-rule state.

**Open work:** Tie handling gives each tied element the whole gradient; TensorFlow divides it. The MLIR and MPS
`segment_*` helpers bypass these rules. OpenVINO composes `sequence_mask` from its first integer argument alone.

**Rejected alternatives:** A silent drop of negative ids. Expanding an explicit `sequence_mask` maximum.

## Dynamic partition and stitch semantics (ADR-0133)

**Former status:** Accepted (2026-10-04); renumber on merge if 0133 is taken.

`dynamic_partition`, `dynamic_partition_bp` and `dynamic_stitch` disagreed between CPU and CUDA, and CUDA left most
work undone. The decision fixes one pairing rule. Every operand is read and written through its own shape and strides.

### Pairing (ADR-0133)

The data has the indices' shape followed by a slice's dimensions. Element e of the indices, in C order, names slice e,
whose length is `data.length / indices.length`.

### dynamic_partition and its gradient (ADR-0133)

Partition p receives the slices whose index is p, in index order; the output is `[count(p), slice dims]`. An index
outside `[0, numPartitions)` drops its slice. The gradient of slice e is the slice at e's position in the gradient of
partition `indices[e]`; a dropped slice gets a zero gradient.

### dynamic_stitch (ADR-0133)

Row r is the slice of the last input, in input order, that names r. A row no index names is zero. An index outside
`[0, rows)` is an error on CPU and a dropped slice on CUDA. The row count comes from the largest index.

### dynamic_stitch_bp and empty arrays (ADR-0133)

The unreachable `dynamicStitchFunctorBP` is removed from both backends and `helpers/dynamic.h`; the gradient stays a
gather in `DynamicStitch.doDiff`. `dynamic_stitch` and `dynamic_partition_bp` declare `emptyHandling() = EMPTY_EXECUTE`.

### CUDA (ADR-0133)

One block per partition ranks the indices with warp votes, so equal partitions keep their order. Grid-stride kernels
then move slices. There is no per-element transfer and no synchronization.

**Implementation state:** Stated as made in the Consequences section; no per-rule state.

**Open work:** None stated.
