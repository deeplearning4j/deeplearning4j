# ADR 0132: Segment op semantics

## Status

Accepted (2026-10-04). Renumber on merge if 0132 is taken (0131 is the dense-outputs ADR of the same batch).

## Context

`segment_{sum,mean,max,min,prod}`, `unsorted_segment_{sum,mean,max,min,prod,sqrt_n}`, their
`_bp` ops, `segment_softmax` and `sequence_mask` disagreed between the CPU and CUDA artifacts
and with TensorFlow, and CUDA failed outright past small sizes:

- **Launches.** The vector kernels of the sorted, unsorted and sqrt_n ops launched a block per
  class with a thread per id (rounded up to a power of two), so they failed from 1025 ids. They
  also requested `numClasses * 32 + 32` bytes of dynamic shared memory (`(numClasses + 1) * 64` for
  sqrt_n), past the 48 KB limit from 1536 classes (768 for sqrt_n), where a tree reduction needs one
  partial per thread. The id validation put one thread per id in a single block (1025 again), and so
  did `sequence_mask` for its lengths. The vector backprop launched 1 + the gradient's length threads
  (1025 for a gradient of 1024); the N-D backprop had its blocks and threads swapped and failed once
  the input had more than 1024 elements.
- **Validation.** CUDA's sorted-id check was `return true`; its unsorted check seeded the maximum it
  looks for with the expected value, so an id equal to the number of classes passed, and no backend
  rejected a negative id, which then indexed out of bounds in the kernels. The check used the legacy
  `cudaMemcpy` and a pool block from the default stream (illegal inside a capture).
- **Values.** An empty segment was 0 on CPU and the "neutral" value of the reduction on CUDA: `-max` of
  the type for a max (which is 1 for an unsigned type and one above the lowest value for a signed one)
  and `infOrMax` for a min (+inf for float and double). The CPU unsorted max of an empty class was -max
  for a vector and +max for rows x columns. The CPU sorted max, min and prod never wrote a first
  segment of one row, nor anything for a single row.
- **Accumulation.** The N-D forward kernels combined into the output through `templatemath.h` atomics:
  the 8 and 16 bit `sd_atomicMin` works on a local copy and stores the old value back (the minimum is
  never stored; the HALF and BFLOAT16 minimum backprop then found no element equal to it and returned
  zeros), and `sd_atomicAdd<bfloat16>` updates the neighbouring half-word. A CUDA mean divided every
  element before its atomic add, so an integer mean was truncated per element.
- **Layouts.** The CPU vector paths read `buffer[i]` and its N-D paths read each TAD's elements
  linearly (wrong for F ordered, permuted and stepped inputs); the CUDA validation and range kernels
  read the ids linearly; `unsorted_segment_sqrt_n` read `dataBuffer()`, which drops a view's offset.
  The ops did not check their output types (a FLOAT output for an INT sum was reinterpreted).
- **Backprop.** Max/min backprops compared with a tolerance (1e-6 / 1e-5, differing by backend); the
  CUDA sqrt_n backprop divided by a FLOAT square root for DOUBLE; the product's gradient, prod / x,
  is 0 / 0 = NaN for every zero element.
- **sequence_mask.** CUDA compared an unsigned 32 bit index with the length (a negative int length was
  true everywhere), indexed with 32 bit values and wrote only the true elements; the execution took
  the width from the position of the longest length (when a `maxlen` input was not larger than it) or
  from an integer argument that the shape function reads as the data type.
- **segment_softmax.** `gridDim.y = features` (at most 65535), ids read as `int*` on both backends
  whatever their type, features indexed with two strides (wrong from rank 3), every block scanned the
  ids from the start for its segment, and the CPU helper never used K.

## Decision

### One definition of the arithmetic

`helpers/segment_semantics.h` holds the policy structs (`SegSum`, `SegProd`, `SegMax`, `SegMin`,
`SegMean`, `SegSqrtN`; `GradSum`, `GradMean`, `GradSqrtN`, `GradCompare`, `GradProd`), the accumulator
traits, the layout descriptor `SegMat` and the host range functions. The CPU helpers call the host
range functions; the CUDA kernels call the same policy functions per element, so the backends
cannot drift apart.

| | sorted (`segment_*`) | unsorted (`unsorted_segment_*`) |
|---|---|---|
| empty segment: sum, mean, sqrt_n | 0 | 0 |
| empty segment: prod | 1 | 1 |
| empty segment: max / min | 0 / 0 | lowest / highest value of the type (-FLT_MAX / FLT_MAX; INT_MIN / INT_MAX; 0 / 255 for UINT8) |
| segment with rows | exactly those rows reduced (max of only -inf is -inf) | same |
| NaN | a NaN makes a max or min NaN, wherever it is | same |

Accumulators: HALF, BFLOAT16 and FLOAT sum and multiply in FLOAT, DOUBLE in DOUBLE; integers sum
and multiply modulo 2^32 (up to 32 bits) or 2^64, which is the narrow type's wrap-around; max and
min compare in a type that keeps the order (FLOAT for the 16 bit floats, 32/64 bit integers for the
integers); mean and sqrt_n of integers sum in DOUBLE. A mean is `sum / count` and a sqrt_n is
`sum / sqrt(count)`, once, on the finished accumulator, in the accumulator type. The finished
value is rounded once to the output type, so a HALF product past 65504 is infinite even though its
FLOAT accumulator holds it. The output of sum/prod/max/min has the input's type (the ops reject
another); a mean's or a sqrt_n's output is floating point (an integer input gives the default
floating type unless the caller supplies another floating output). The default floating type is
the one `Nd4j.setDefaultDataTypes` sets, FLOAT unless changed; that call sets it for Java and
native together, since the native shape function picks it and the Java ops predict it for
SameDiff, so an integer variable gets a floating mean / sqrt_n variable of the same type.

### Ids

Ids are any integer dtype, rank and layout (read through their shape and strides, as one logical
sequence); both backends read them into one dense int64 sequence first. Sorted ops: no negative id and
no id smaller than the one before it (the number of classes is the last id + 1). Unsorted ops: every
id in `[0, numSegments)`. Violations throw, naming the offending id; there is no TensorFlow-style
silent drop of negative ids. The rules are written once (`sortedIdViolation`, `rangeIdViolation` in
`segment_semantics.h`) for the CPU check, the CUDA check kernels and the CUDA host-side check. The
decision is a host decision, so every validating op (`segment_{sum,mean,max,min,prod}`, the
`unsorted_segment_*` forwards, `unsorted_segment_prod_bp`, `segment_softmax`) declares
`OP_TRAIT_HOST_READBACK` and DSP runs it live, never inside a captured segment (a replay would freeze
the decision). Under a CUDA graph capture outside DSP, ids whose host copy is current (constants,
placeholders) are validated on the host with the same rules; ids produced on the device reject the
capture with an exception. The kernels still never index with an id outside the range of classes
(they drop the row). Backprops do not validate (a gradient graph would synchronize on every call); an
out-of-range id gets a zero gradient, an unsorted `prod_bp` keeps its up-front check.

### Backprops

The gradient of a max/min goes, whole, to every element equal to the segment's extremum (an exact
comparison; the extremum is one of the elements); sum broadcasts, mean divides by the count, sqrt_n
by its square root. The gradient of a product is the product of the other elements of the segment
(TensorFlow's three cases): without a zero in the segment's column it is `prod / x`; with exactly one
zero only that element has a gradient, the product of the nonzero ones; with two or more none has. It
is built from two reductions of the input (`SegProdNonZero`, the product of the nonzero elements, and
`SegZeroCount`) instead of dividing the product by the element. The second output of every `_bp` op is
a copy of the ids. The gradient must have the rank of the input and equal trailing dimensions, and the
output's type. The mean and sqrt_n of integer data are floating, so their backprops take integer data
with a floating gradient: the input's gradient has the input's shape and the gradient's type (native
shape functions and the Java `SegmentMeanBp`, `UnsortedSegmentMeanBp` and `UnsortedSegmentSqrtNBp`
inference alike). Their values never read the data (a count or its square root divides the gradient).

### CUDA

- The launch producers of `LaunchDims.cu` for the family return `(blocks, threads, shmem 0)`;
  every kernel strides over its elements with 64 bit indices, so they only cap the grid. Environment
  overrides (`GRID_SIZE_<KEY>`, `BLOCK_SIZE_<KEY>`) are validated.
- Sorted ids: boundaries per class from one kernel (no atomics), then a gather. A vector input is
  reduced by one block per segment with a fixed shared-memory tree (deterministic per launch); rows x
  columns inputs by one thread per output element in row order (bit-identical to the CPU).
- Unsorted ids: a scatter into a `[classes, columns]` accumulator of the accumulator type with
  atomics that do not go through `templatemath.h` (native `atomicAdd` where it exists, a
  compare-and-swap loop on the bit pattern otherwise), then one kernel that finishes every segment.
  Float results depend on the atomic order (to rounding).
- Validation: a check kernel records the first violation; one 24 byte report is copied back with a
  stream-ordered `cudaMemcpyAsync` and `DebugHelper::syncForHostRead` (a wait on that stream only).
  Under a graph capture the host-side check of the Ids section runs instead. Temporaries come from
  `PointersManager` (capture-aware, stream-ordered frees); no launch synchronizes. Besides the
  validation, the sorted shape functions read the last id on the host (the number of classes).
- `sequence_mask` writes every element, one thread per output element.

### Compiled lanes (2026-11-16)

The eleven forward ops (`segment_{sum,prod,max,min,mean}`,
`unsorted_segment_{sum,prod,max,min,mean,sqrt_n}`) have KernelSpec rows (ADR-0169 batch SG,
`kernelspec/impl/KernelSpecRowsSG.cpp`). Before these rows, Vulkan, which has no eager fallback,
rejected every segment op with "no KernelSpec row describes segment_max".

A row is an index-tensor SCATTER along axis 0 into a fresh output. `IndexMovement::segment` names the
reduction, and `sortedSegments` tells the two id contracts apart. The program is the SCATTER_INDEX
owner-computes program in its segment form (`ScatterIndexTemplates.h` `segmentIndexProgramOf` /
`emitSegmentOwnerComputes`), so every lane that runs that family runs it, with no backend code. Output
position (s, e) loops over the rows in ascending order. It folds `data[r, e]` for every row whose id is s,
widened to `AccOf<X, Z>` of this ADR's arithmetic table:

- The floats fold in FLOAT32, or DOUBLE for DOUBLE.
- Mean and sqrt_n fold in DOUBLE when X or Z is DOUBLE or X is an integer.
- Integers fold under integral promotion. A sum or product wraps to the same low bits the unsigned
  accumulator holds, and INT32 orders UINT8 and UINT16 as UINT32 does.

Max and min are seeded by the first row, so no ±inf literal is needed, and keep a NaN wherever it is.
Mean and sqrt_n divide by the row count, or by its square root. A segment no row names stores the
empty value of the table above. A 64-bit integer extreme is the infinity that an integral lane
materializes as the type's min or max (`integralConstantBits`). The result is narrowed once into the
output storage.

The ids are validated on the host before every call. This is the third ADR-0145 runtime guard,
`IndexCheckGuard`'s segment rule, evaluated by `checkSlotRuntimeGuardsOnHost`, so DSP replay, compiled
segments and Vulkan eager all run it. It uses the predicates and messages of the Ids section:

- Sorted: ascending and non-negative.
- Unsorted: `numSegments >= 0`, and every id in `[0, numSegments)`. `numSegments` is input 2 when the
  op has three inputs, iArg 0 otherwise.
- Both: the output's extent must be the one the ids or `numSegments` name. This holds a compiled
  program to the extent its output was sized for.

Ids produced on the device decline on every lane (ADR-0145 case iii). The ops' descriptors now also
state `OP_TRAIT_DATA_MOVEMENT`, the category of an INDIRECT row. The program reads every row for each
output element, so it declines past `kScatterIndexOwnerWork` element-rows. LOOP is a streamed
primitive, so whole-space lanes decline the family as they do every SCATTER_INDEX row.

#### Host-shaped extents

The sorted ops keep `OP_TRAIT_DYNAMIC_OUTPUT_SIZE`: their extent is one past the last id, which no
input shape bounds, so it is not narrowed away on the dispatch. It is the second way a data-dependent
extent is sized (`DynamicOutputExtents.h`). A compaction program counts its result on the device: its
output grows to an upper bound before launch and shrinks to the count read back after. A segment
program is *host-shaped* (`hostShapesDataDependentExtent`): its extent is the op's own shape
function, evaluated on the host over the operands the segment guard already holds there. Those are a
frozen constant or an external input, never a value an op of the same plan produces. The extent is
exact before launch: the grow step sizes the output to it, and the shrink step skips the slot. A lane
without a count reader (MLIR CPU) therefore runs host-shaped slots. The shrink step requires its
readback preconditions only for a slot that reads a count back.

Only the guard's operands (the ids, and `numSegments` when a tensor carries it) need their live
arrays. Every other input lends only its shape: its live array, or the plan's recorded shape before
the first execution. NVRTC and PTX admit a slot before any array of it exists.

#### Program-shaped data-dependent outputs

A data-dependent output (a host-shaped segment extent, or the compaction upper bound of `unique`,
`where_np` and `listdiff`) is described at the one shape its program is built at
(`dataDependentOutputProgramShapeInfo`). `describeSlot` binds it, the grow step sizes the live output
to it, and the NVRTC/PTX module fingerprint (`jitSegmentBindingFingerprint`) folds it. The live array
never names it: before the first launch there is none, and after a shrink it holds the previous
execution's count. Describing from the live array built programs for an extent the next launch did not
have. It also made the compile-time and execution-time fingerprints of every data-dependent slot
disagree ("compiled module's semantic binding fingerprint changed before execution").

A compaction GATHER stage still addresses the upper bound, but it launches over the extent of the
output the slot binds. That is the bound where the output was grown, and the true count where an
eager call bound the exact output its shape function sized. Vulkan's device-eager unique used to store
the clamped tail past the end of that exact buffer.

#### Row-shaped programs: backprops and segment_softmax

The eleven `_bp` ops and `segment_softmax`/`segment_softmax_bp` have rows too
(`IndexMovement::segmentRows`: `GRADIENT`, `SOFTMAX`, `SOFTMAX_GRADIENT`). Their output is shaped like
the data, so they are the SCATTER_INDEX family's row-shaped form (`segmentRowProgramOf` /
`emitSegmentRowOwnerComputes`). Position P lies in data row `r = P / sliceLen`, whose id names its
segment. A row whose id names none of the segments stores 0: for a gradient, an id outside
`[0, gradOut rows)`. The segment's rows are the rows u with `ids[u] == ids[r]`, and each fold visits
them in ascending order in P's column:

- **sum:** `gradOut[id]`.
- **mean / sqrt_n:** `gradOut[id]` divided by the row count, or by its square root.
- **max / min:** `gradOut[id]` where `x[P]` equals the forward fold, seeded from the first row (a NaN
  equals a NaN), and 0 otherwise.
- **prod:** `GradProd` from the product of the nonzero elements (stored to the output type, as
  native stores its forward) and the zero count.
- **softmax:** `RowSoftmaxTemplates.h` over the segment's column.
- **softmax backprop:** `softmaxGradient(out, grad, Σ grad * out)`.

Every operand is read in the output's type first, then widened to the accumulator. A gradient's
second output, the ids copy, is its own stage. Only `unsorted_segment_prod_bp` and `segment_softmax`
validate their ids (`IndexCheckGuard::rowShapedSegments`), each with its own message:

- `unsorted_segment_prod_bp`: ids in `[0, numSegments)`.
- `segment_softmax`: sorted, then in `[0, K)`.

The other backprops validate none.

### sequence_mask

The width is decided by the shape function only and the helpers take it from the output.
An explicit maximum (the second input or first integer argument) is the exact nonnegative width,
including zero; longer lengths are truncated, as in TensorFlow `sequence_mask`. Only an omitted
maximum is inferred from the longest nonnegative length. Expanding an explicit maximum to the
longest length is incorrect and can turn a small mask with wide runtime lengths into an enormous
allocation. `mask[..., j] = j < length` with a signed 64 bit comparison for signed types and an
unsigned one for unsigned types; every element is written.

### segment_softmax

A segment is the set of rows with one id; the ids must be sorted and lie in `[0, K)` (validated with the
sorted check and the range check of the Ids section), the logits are read through their strides for
any rank. One block (CUDA) / one task (CPU) per (segment, feature) pair, grid-stride; arithmetic in
FLOAT (DOUBLE for DOUBLE); the per-segment row ranges come from the ids once, not from a scan per
block.

A segment's softmax is the softmax op's row (`kernelspec/RowSoftmaxTemplates.h`, ADR-0141 #530) over
its logits. The max is over the finite logits, and 0 when there are none. A non-finite logit takes
the bounded shift: +88 for +inf and NaN, -88 for -inf. The sum is floored at 1e-6. A finite segment
is unchanged. A segment of only -inf logits is now uniform where it was 0/0, and one holding +inf now
puts its mass on the +inf logits.

## Consequences

- Sorted max/min of an empty segment is 0 on CUDA (it was -max / inf), unsorted max/min of an empty
  segment is the lowest/highest value of the type on both backends (CPU N-D was +max / max for
  max).
- Invalid ids now throw on CUDA (they used to be accepted, `id == numSegments` included) and on CPU
  for negative ids; `segment_softmax` rejects unsorted ids and ids >= K.
- The sorted segment ops and `segment_softmax` are live gaps between captured DSP segments, as the
  unsorted ops already were (their shape functions read the last id on the host every call anyway).
  `segment_sum` no longer carries `OP_TRAIT_BACKWARD` (it is a forward op).
- An integer `segment_mean` / `unsorted_segment_mean` / `unsorted_segment_sqrt_n` returns FLOAT (the
  means threw: the descriptor allows floating outputs only; sqrt_n's descriptor rejected integer data
  although its helpers dispatch every numeric type). Their Java ops predicted the integer input type
  for SameDiff, which the native floating-output check rejected; they now predict the default
  floating type. Outputs of another type than the op accepts are rejected instead of being written
  through a reinterpreted pointer.
- Max/min backprops no longer give gradient to elements merely close to the extremum; the gradient of
  a product through a zero element is the product of the others (it was NaN).
- Not changed: tie handling gives each tied element the whole gradient (TensorFlow divides it);
  `platform/mlir/embedding/embedding_ops.cpp` (HAVE_MLIR builds) and `platform/mps/mps_embedding.mm`
  (Apple MPS builds) register their own helpers for `segment_{sum,mean,max,min}` (MPS also `segment_prod`)
  and `unsorted_segment_sum` that bypass the generic ops' validation and these semantics, and the
  OpenVINO graph backend composes `sequence_mask` from its first integer argument alone.
- Limits: the CUDA sorted rows x columns gather has one thread per output element, so a few classes
  with very many rows parallelize poorly (correct, and as fast per element as the CPU); the unsorted
  ops' float sums depend on the atomic order; a vector's sorted sum uses a fixed tree whose rounding
  differs from the CPU's sequential sum in the last bits (exact for integers and for the small
  integer-valued floats the tests use).

## Testing

`platform-tests` `SegmentSemanticsTest`: every op, sorted and unsorted, over every numeric type,
vector / matrix / rank 3 shapes, ids of both widths, against a Java reference; 1025+ ids over 767 / 1535
/ 1536 / 2048 classes; backprops (gradient of 1024, data of 1025 elements, ties, products through
zeros, mean/sqrt_n backprops of integer data with every floating gradient type); empty-segment values;
unsigned zeros; HALF/BFLOAT16 accumulation; integer wrap and exact integer
means; NaN and infinities; invalid ids; strided, offset, F ordered and transposed inputs, stepped ids,
`[1, N]`, caller supplied output views; row-order bit-exactness; `sequence_mask` (1025 lengths, wide
masks, negative and unsigned lengths, layouts); `segment_softmax` (70001 features, INT64 ids, rank 3,
views, backprop).
