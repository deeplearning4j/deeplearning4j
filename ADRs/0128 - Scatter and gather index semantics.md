# ADR 0128: Scatter and gather index semantics

## Status

Accepted (2026-10-03).

## Context

The scatter ops (`scatter_add`, `scatter_sub`, `scatter_mul`, `scatter_div`,
`scatter_upd`, `scatter_max`, `scatter_min`, the `scatter_nd*` family) and
`gather` left several questions to whichever kernel ran:

- **Repeated indices.** CUDA's per-update kernel let threads holding updates for
  one destination race: a plain read-modify-write lost all but one of them, for
  every op including addition. The CPU helper split the indices across threads
  the same way unless `lock` was set. `TestMiscOpValidation.testScatterOpGradients`
  ran with its gradient check disabled as "known failures".
- **Ordering.** The ordered ("lock") CUDA kernels ran one thread per output
  element, each scanning every index: O(output length x indices), which made
  `scatter_upd` (lock on by default) and `get_rows_bp` over an embedding table
  billions of iterations.
- **Layouts.** The ops accept updates shaped `indices.shape + output.shape[1:]`,
  `[indices.length] + output.shape[1:]` for vector indices, or `indices.shape`
  for a vector output. CUDA's 1D shortcut read `x[i]` past the end for an output
  of shape `[1, n]`, and its general path read rank-2 vector indices with the
  updates' coordinates.
- **Out-of-range indices.** Unvalidated (`checkIndices` false, and always during
  DSP replay) they wrote out of bounds on CUDA and threw or corrupted on CPU.
  `gather` clamped them to the nearest slice on some paths (another slice's
  data) and skipped them on others (an unwritten output).
- **Empty indices.** Under the default `EMPTY_SKIP` the ops never ran, leaving a
  non-in-place output unwritten instead of equal to the input; `scatter_nd`
  relied on a zeroed allocation.
- **Types.** CUDA read the updates in the updates' type and wrote the output as
  that type, overrunning a narrower output.
- **Gradients.** `ScatterMul`, `ScatterDiv`, `ScatterUpdate`, `ScatterMax` and
  `ScatterMin` differentiated as though no index repeated and no value tied; the
  `ScatterNd*` ops had no gradient at all. `GradCheckUtil` counted a gradient
  check as passing whenever either gradient was exactly zero, so an analytic
  gradient of 0 against a non-zero numerical one passed.

## Decision

### Pairing

Index k (the k-th element of `indices` in logical order) names slice
`indices[k]` along the output's first dimension; update slice k is the k-th run
of `sliceLen = output.length / output.shape[0]` elements of `updates` in logical
order; element p of a slice is its p-th element in logical order. This one rule
serves every accepted layout. For `scatter_nd*`, index row r (the r-th run of
`indexDepth` elements) names the output's leading `indexDepth` coordinates,
flattened to a destination slice.

### Repeated indices

Updates sharing a destination apply one after another in index order, for every
op, whether or not `lock` is set: the last write wins for the update ops, and
products, quotients, maxima and minima see every update, rounding to the storage
type at each step.

Addition and subtraction fold instead, following the libnd4j accumulation rule.
When two or more updates share a destination they are summed in
`AccT = AggregateType<T>` (FLOAT for HALF and BFLOAT16, the storage type
otherwise): `acc = +0`, then `acc = acc + u` (or `acc - u`) in index order, then
`out = (T)((AccT)out + acc)`, rounded to storage once. A HALF destination
receiving 2048 + 1 + 1 gives 2050, where per-step storage rounding gives 2048.

- `scatter_add` / `scatter_sub` apply a destination named only once directly, so
  its result never depends on the other indices.
- `scatter_nd`, `scatter_nd_add` and `scatter_nd_sub` fold every destination from
  +0. `scatter_nd_update` copies the row with the highest linear row id.

Results are bit-identical on CPU and CUDA, independent of scheduling, and `lock`
carries no semantics.

- Both helpers group the updates the same way. Each valid index k gets the key
  `index * U + k`, where U is the number of indices; out-of-range indices and padding
  get the int64 maximum. Sorting the keys puts the updates of one destination
  together, in ascending k. Work items are (group, slice element) pairs: each one
  owns its output element and applies (or folds) its group in order. Items run in
  parallel and race-free, and no atomics touch the data.
- CUDA sorts the keys with a bitonic network, with every launch stream-ordered and
  no host synchronization, so the schedule records under graph capture.
  - When the padded keys fit the device-derived block-local chunk, one launch builds
    the keys, sorts them in shared memory and applies the groups.
  - Larger key arrays take a key pass, then sort steps with every distance below the
    chunk fused into block-local launches, then the apply.
  - `scatter_nd_update` past the chunk keeps a key-free winner table instead: a
    64-bit `atomicMax` of the row id per destination, then only the winning row
    writes.
- The CPU `scatter_*` helper finds repeats in one host pass. Without repeats the
  threads split the updates. With repeats, addition and subtraction take the sorted
  grouping above. The other ops give each thread one element position p of every
  slice and walk the indices in order: O(sliceLen x indices) work instead of
  O(output length x indices).
- The CPU `scatter_nd*` helper always takes the sorted grouping.

### Graph backends

- Triton lowers `scatter_nd` and `scatter_nd_update` with one owner per output
  element (`TritonIRBuilder::emitScatterNdSection`): a program loads its block
  (zeros or the input), walks every index row in order, applies the rows naming
  its lanes, and stores the block once. No phases and no atomics. Each row costs
  K scalar index loads, range-checked as 64-bit values (zero-extended for an
  unsigned index dtype) before they are narrowed, and one lane compare against
  the row's destination slice; walks of up to 16 rows are unrolled. HALF and
  BFLOAT16 sums carry FLOAT and round once at the store. In all this is N x rows
  lane tests, which suits short walks (KV-cache and window updates). An unrolled
  walk adds at most 16 compare-selects per element, the order of the seed copy
  both paths pay, so it always stays fused; for a longer walk section routing
  keeps the Triton section only while the scan costs no more than the native
  grouped path (seed, key sort, ordered fold), and otherwise runs the native
  kernel. A phased lowering would need a launch barrier between a copy phase and
  a row-parallel scatter phase. A slot with `checkIndices` set stays native.
- Vulkan has no host helpers, so every scatter op is a device plan of
  `VulkanLoweringContract::GENERAL_STAGES` stages (`planScatter` in
  `VulkanSegmentRecorder.cpp`). Eager execution and DSP replay record the same stages.
  This covers `scatter_add`, `scatter_sub`, `scatter_mul`, `scatter_div`, `scatter_upd`,
  `scatter_max`, `scatter_min`, `scatter_nd`, `scatter_nd_add`, `scatter_nd_sub`,
  `scatter_nd_update` and `get_rows_bp`. It uses the same grouping as CUDA:
  - Each index row gets a (target, row) key. A row with a coordinate outside the output
    gets the skip sentinel; coordinates are range-tested in the indices' own width, so a
    64-bit index cannot wrap into range.
  - Sorting the keys puts each destination's rows together in ascending row order.
  - The fold stage runs one invocation per (sorted position, slice element). The head of
    each group finds the group's end and folds the whole group onto its element of z.
  - Keys are i32 pairs, or i64 when the target or row count passes `INT32_MAX` (this
    needs shaderInt64).
  - When the U rows fit one workgroup's memory, the whole op is a single `SCATTER_FUSED`
    dispatch: every workgroup sorts the U keys in shared memory, then writes each z
    element exactly once, either the seed or the fold. The seed copy or zero fill is
    fused into that write.
  - Larger U runs as a sequence of stages: seed, `KEY`, `LOCAL` (a bitonic sort per
    chunk in shared memory), `SORT`/merge steps across chunks, then `FOLD`. Every step
    is stream-ordered, with no atomics and no host synchronization, so the plan records
    for replay.
  - The combine follows Repeated indices. The `scatter_nd` adds and subtracts fold from
    +0 in `AccT` and round once onto the seed. A float `scatter_add`/`scatter_sub`
    target named once is applied directly, and two or more fold the same way (an integer
    per-row chain gives the same value modulo 2^width). Update ops keep the group's last
    row. Products, quotients, maxima and minima chain per row in storage, with the
    NaN-propagating max/min pick.
  - Every float quotient, `scatter_div` and the reverse divide alike, is correctly
    rounded (`emitRoundedDivide`): one FMA residual step on top of SPIR-V's `OpFDiv`,
    which may be up to 2.5 ulp off. The result therefore matches the CPU and CUDA bit
    for bit.
  - Updates of another type are converted to the output's type in the shader
    (`generalScatterUpdate`, the `TypeCast::convertElement` conversion that
    `NDArray::cast` performs). Indices may be any integer type.
  - `checkIndices` is honored. A `SCATTER_STATUS` stage, or the fused dispatch's first
    phase, counts the out-of-range index elements into a device status word. Every stage
    that writes z is gated on that word (`nd4j.status_gate`), so a rejected call leaves
    z untouched, as the CPU and CUDA ops do by validating before they write. The recorder
    reads the word back after the eager op and after every replay
    (`VulkanSegmentRecorder::checkReplayStatus`) and fails with the op's own error text,
    as CUDA's host readback of `helpers::checkIndices` does.
  - With no index rows the output is the seed alone: zeros for `scatter_nd` and
    `get_rows_bp`, otherwise a copy of the input, and the indices and updates are not
    bound.
  - If the reference is a different view of z's own buffer, it is copied into z first.
    Indices or updates sharing z's buffer are rejected.
- The KernelSpec lanes share one index-write program (2026-11-12). A row whose
  `IndexMovement` is `INDIRECT` with direction `SCATTER` is the central owner-computes
  program of `ScatterIndexTemplates.h` (`scatterIndexProgramOf`,
  `emitScatterIndexOwnerComputes`): every output element walks the index rows in order,
  tests each row's coordinates against the output's extents, and folds or keeps the rows
  that name it, following Repeated indices above.
  - The program is the same on a per-position lane and on a whole-tensor lane. A
    per-position lane runs it over one output row at a time; a whole-tensor lane
    (OpenVINO, oneDNN Graph, MLX) runs it over the output's full shape, as the update
    form already did. MLX admits every scatter row on this program; its emission has not
    been executed, since no MLX device is available on the Linux hosts. No lane substitutes a vendor scatter primitive.
    OpenVINO's `ScatterElementsUpdate` and `ScatterNDUpdate` were removed for this reason:
    an index at or past the extent throws, a negative index wraps, an unreduced
    `ScatterNDUpdate` is a parallel loop over the tuples with no defined winner, the
    maximum and minimum do not propagate NaN, and a HALF sum rounds at every step.
  - Coordinates are addressed in INT64, whatever integer type the indices are stored
    in. An index is widened before the range test, so a value that does not fit the
    output's extent can never wrap into range, and the round counter of the walk is
    the lane's own 64-bit position type. A lane or device that does not compute in
    INT64 therefore supplies the native slot for these rows rather than a compiled
    program (measured: OpenVINO and oneDNN Graph on the CPU, every scatter row, FLOAT,
    HALF, INT32 and INT64). Narrower addressing needs the round counter's type to be
    stated centrally first; a rule that only narrowed the coordinates failed the lanes'
    verifiers on every index of 32 bits or fewer and was removed.
  - `KernelSpecDataMovementCoverageTest` holds the cells: repeated indices, an index past
    the extent, a negative index, the largest value of the index type, and an index stored
    in INT32, UINT32, INT16 or UINT8, each compared byte for byte with the native op over
    three executions. `KernelSpecLaneRowParityTest` builds the index rows itself for a row
    whose index operand is a pinned literal: the literal states the index type only.
- The gather family is one neutral index-read program, not a per-backend lowering
  (2026-10-23, see "The index read" below). `gather`, `gather_nd`, `embedding_lookup`
  and `legacy_pull_rows` lower on every compiled lane through the same address program;
  no backend keeps a gather kernel, recipe or vendor-op mapping of its own.

### The index read

A row reads by index when its `IndexMovement` is `INDIRECT` with direction `GATHER`
(`kernelExprReadsByIndex`). `planKernelExprMap` decodes such a slot through
`IndexReadProgram.h` into a `KernelExprIndexRead`: the table and id streams, either
the axis form (`table[:axis] + indices + table[axis+1:]`, with the axis from an iArg
or gather's input 2) or the tuple form (`indices[:-1] + table[tupleDepth:]`), and an
address graph of ordinary scalar ExprOps. `map_templates::emitIndexRead`
(`MapTemplates.h`) is the only program:

1. `OFFSET` gives each id position: a bound plus the sum of `c_d * scale_d` over the
   output coordinates.
2. `TAKE` reads the ids there, and `WIDEN` brings them to the invocation's integral
   compute type. Literal ids (the frozen integer-argument form) skip the read: the
   OFFSET is the id.
3. The address graph combines the ids with the base `OFFSET` into one C-order table
   position. It also yields the in-range predicate and, for a stacked table, the
   predicate that picks each stream.
4. `TAKE` reads the table at that position in the table's storage type, which is the
   output's, so the value is stored as it is.
5. A stacked table `SELECT`s across its streams. Unless the row clamps, an
   out-of-range id `SELECT`s a `FILL`ed zero `NARROW`ed to the storage type. Only
   `legacy_pull_rows` clamps (`clampOutOfRange`); every other row reads zeros.

A lane admits the family when its token table holds `OFFSET`, `TAKE`, `BROADCAST`,
`WIDEN`, `SELECT`, `FILL` and `NARROW` (`admitIndexReadTokens`). Otherwise it names
the missing token, and the slot runs as a native gap:

- **Lanes that emit the tokens:** Triton, Vulkan, PTX, NVRTC, CPU-MLIR, StableHLO,
  MLX and OpenVINO. PTX and NVRTC translate OFFSET and TAKE as primitives
  (`ptxOffset`/`nvOffset` and their TAKE loads).
- **NNAPI:** OFFSET is a `TENSOR_INT32` bound plus a per-axis `ADD` of `c * scale`
  constants, `TILE`d to the space. TAKE is `EMBEDDING_LOOKUP` over `[N, 1]` rows,
  because Tensor G3 cannot compile `GATHER`. Integer `ADD`/`MUL` need API 30, so a
  lower API level declines the read. 64-bit ids saturate to `INT32` at the binding
  boundary, so an out-of-range id stays out of range rather than wrapping in. Stacked
  tables decline, because their stream pick needs an integral `DIV`.
- **Lanes that reject OFFSET/TAKE:**
  - ACL has no integer address arithmetic.
  - oneDNN Graph 3.8 has no op kind that reads a tensor at computed positions, and
    no `s32` arithmetic.

A Triton `GATHER`/`GATHER_ND` section is only scheduling. Each slot runs its own
grid-stride MAP loop, so slots with different axes share one section; the old
`gatherAxis` merge key is gone.

`checkIndices` is not part of the program. The shared `IndexCheckGuard`
(`IndexMovement.h`) applies ADR-0145's three cases on every lane before the read:

- **Frozen constant ids:** checked once at compile time.
- **External-input ids:** re-checked on the host before each replay, with no device
  readback.
- **Device-produced ids:** the compiled path declines them.

An id the guard rejects fails with the op's own error text, as the CPU and CUDA ops
do. An id the guard does not check reads zeros (or the clamped slice), as above.

When `gather` names its axis by a tensor (input 2, `indexReadAxisInput`), the guard
checks against `sizeAt` of that tensor's value at check time, exactly as `gather.cpp`
reads `INPUT_VARIABLE(2)` whenever `block.width() > 2`. It never uses `iArg(0)` in
that case. The guard carries the tensor as `axisOperand`/`axisSrc`, and its ADR-0145
case is the stricter of the ids' case and the axis tensor's case:

- A placeholder axis over constant ids is re-checked before every replay.
- A device-produced axis is declined, as device-produced ids are.

Every lane resolves the axis through the one `checkIndexMovementOnHost`. No lane
keeps a resolved-axis override of its own.

### Out-of-range and empty indices

An unvalidated index outside the output is skipped by every scatter op and
backend, and the gather family writes zeros for it (TensorFlow's GPU semantics),
on CPU, CUDA, Triton and Vulkan alike:

- `gather`: an index outside `[0, dim)` of the gathered axis gathers a zero
  slice.
- `gather_nd`: an index tuple with any coordinate `d` outside `[0, shape[d])`
  gathers a zero slice.
- `embedding_lookup`: an id outside the table gathers a zero row.
- `gather_bp` (and the other gather gradients) skip the contribution of an
  out-of-range index; it reaches no slice of the input gradient.

Negative indices are not wrapped by the ops. Importers that accept Python-style
negative indices (ONNX, TensorFlow) wrap them before the op runs. Range tests
compare the index in at least its own width, so a 64-bit index whose low 32 bits
alias an in-range value still gathers zeros. Triton's GATHER and GATHER_ND
sections mask the data load with the range test and store the masked lanes'
zero, so they match the native kernels bit for bit. The clamp-to-nearest-slice
behavior earlier lowerings used is retired everywhere.

Three ops outside the `gather`/`scatter` op names follow the same contract,
on CPU and CUDA (they have no Triton or Vulkan lowering):

- `per_layer_embedding`: `out[b, s, d] = hidden[b, s, d] + ple_weight[id, d] * scale`
  for an in-range token id; an out-of-range id (negative, or >= vocab_size) adds
  nothing, so `out[b, s, d] = hidden[b, s, d]` and `ple_weight` is never read for
  that position. An empty table (`vocab_size == 0`) is valid: every id is then
  out-of-range and the op reduces to a copy of `hidden_states`.
- `csr_edge_gather`: `edgeFeat[e, f] = X[colIdx[e], f]` for an in-range node id;
  an out-of-range id zero-fills that whole edge row, with no read of `X`. An
  empty node table (`n == 0`) is valid: every id is then out-of-range and the
  output is all zeros.
- `csr_edge_gather_bp`: `dX[colIdx[e], f] += gradEdge[e, f]` only for edges whose
  id is in range — the exact derivative of the zero-filled forward read; an
  out-of-range edge contributes no gradient to any row of `dX`. With an empty
  node table (`n == 0`) every edge is out-of-range and `dX` stays all zero.

These three were briefly changed to clamp-to-nearest-row "to match the
cross-backend gather-family contract" before that contract itself moved to
zero-fill; they now follow zero-fill like the rest of the family, and their
`REQUIRE_TRUE` metadata checks no longer demand a non-empty table.

`checkIndices` still turns an out-of-range index into an error on CPU and CUDA, and
for the Vulkan scatter ops through their device status word. Vulkan's `gather` does not
raise it (see Graph backends), and a Triton section never runs a slot that asks for it.

With no indices the output is the input (`scatter_nd`: zeros). The scatter ops
declare `EMPTY_EXECUTE`, and `scatter_nd` clears its own output.

### Types

Updates of another type are cast to the output's type before the kernels run,
and every integer index type is accepted.

- CPU casts with `NDArray::cast`.
- CUDA converts the updates on the op stream into a dense temporary of the output's
  type (`transform::Assign`). It widens indices other than INT32 and INT64 the same
  way, into an INT64 temporary. Both temporaries come from the op's
  `PointersManager`, so they use the capture workspace under graph capture and are
  released stream-ordered after the consuming launch, with no host synchronization.
- CUDA dispatches every numeric output type, as CPU does.

### Gradients

With L the loss and `g = dL/dout`:

- mul: `dL/du_k = g * ref * (the other updates at u_k's index)`, computed from
  the product of the non-zero updates so that no zero is divided by.
- div: `dL/du_k = -g * out / u_k`.
- update: only the update written last at an index receives `g`; the replaced
  slices of ref receive 0.
- max / min: `g` is split evenly among ref and the updates that reach the
  extreme at an element.
- `scatter_nd_add/sub`: `±gatherNd(g)`; `scatter_nd_update` as update;
  `scatter_nd`: `gatherNd(g)`.

`GradCheckUtil.checkGradients` treats only two zero gradients as agreeing; one
zero against a non-zero gradient passes only under the minimum absolute error.

## Consequences

- Scatter results no longer depend on thread scheduling; a race-free result
  needs no `lock`, and `lock` costs O(sliceLen x indices) rather than
  O(output x indices).
- CUDA pays one key sort over the indices per call, with no synchronization.
  CPU pays one host pass to find repeats, plus a key sort when addition or
  subtraction repeats a destination.
- Low-precision sums over repeated indices keep FLOAT precision until the final
  store.
- Gradient checks may now fail where an op's gradient was silently zero.
- `per_layer_embedding`, `csr_edge_gather` and `csr_edge_gather_bp` zero-fill
  out-of-range ids instead of clamping, and now accept an empty table
  (`vocab_size == 0` / `n == 0`) wherever their shape functions otherwise admit it.

Tests: `ScatterSemanticsTest`, `GatherOutOfRangeTest`, `ScatterGradientTest`,
`TritonScatterNdLoweringTest`, `TritonGatherIndexZeroFillTest`,
`GatherFamilyOutOfRangeZeroFillTest` (`gather`, `gather_nd`, `embedding_lookup`,
`per_layer_embedding`, `csr_edge_gather` and `csr_edge_gather_bp` together), and
`TestMiscOpValidation.testScatterOpGradients` (now with repeated indices and the
gradient check on).
