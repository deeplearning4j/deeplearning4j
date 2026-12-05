# ADR 0205: Slice-granular runtime-coordinate STORE_AT in RowGraph loops

## Status

Proposed (design). Owner 5679ff8e. Reserved by the coordinator (decision `dec2943a`,
2026-11-28), full go on option 1. Targets the k13l header round.

Related: ADR-0184 decision 3 (RowGraph composition and the U7 rowgraph-loop unit, whose
U7c sub-unit is this), ADR-0168 (data-dependent trip counts are bounded by a declared
extent, never emulated by masks), ADR-0200 (primitive consolidation and the delegation
boundary), ADR-0201 (compositional admission: a lane lowers or declines with a typed
reason; no silent native supply).

## Context

A `RowGraph` LOOP lowers a sequential op (an RNN cell, a selective scan) to a repeated
stage range (ADR-0184 decision 3). Every op in that family writes one slice of a real
output per round: `y[:, t]` for an LSTM layer, `y[t]` for `selective_scan` and
`ssm_scan`. No graph can express that write today, so each of those ops is registered
as a body-less row that no lane lowers. `selective_scan` and `ssm_scan` are the first
two ops blocked on it (Wave 1E); the recurrent family follows.

The blocker is narrower than "STORE_AT is declined". Verified against the tree:

1. **The node exists and is walked.** `RowGraphNode::storeCoords` (`RowGraph.h:704-712`)
   holds one `ArgBinding` per coordinate, "composed additively when several name one
   axis". The walk resolves them (`RowGraphWalk.h:446-485`): `LITERAL`, `PARENT_IARG`
   and `SHAPE` to a plan-time `LongType`; `INPUT_SCALAR` through the policy's
   `scalarInput`.
2. **The round ordinal already exists as a device value.** A LOOP's plan reserves three
   scratch slots for it (`RowDispatchSelect.cpp:4990-4994`) and the materializer seeds
   it with a `zeros_as` / `ones_as` row call and advances it with an `add` row call
   around the body's steps (`:5246-5247`, `:5284-5299`). The body reads it as its real
   input `ordinalInput`. The runtime step index is not missing; nothing can name it as
   a coordinate.
3. **`scalarInput` declines unconditionally** (`RowDispatchSelect.cpp:4822-4828`), and
   could not serve here anyway: it reads one element on the host, and the ordinal is a
   different value every round.
4. **This is the decline.** `RowDispatchSelect.cpp:5071-5077`: a `STORE_AT` or
   `KEYED_FOLD` node "lowers to no staged part yet (U7c)". The branch is reached for a
   node of any graph the materializer walks, a loop body's included.
5. **A part's sink is whole-tensor.** `MatmulAddressing` names which output a part
   writes (`outputScratch`, `outputIndex`, `RowDispatch.h:252-274`) or which scratch
   ordinal each further result writes (`PartResultSink`, `:694-695`). No field says
   where inside that output the part writes.
6. **A body has two kinds of output and no third.** The planner rebinds every body
   `OUTPUT` result to that node's result and treats it as the carried state
   (`RowDispatchSelect.cpp:4968-4975`); a body `OUTPUT` operand is the previous
   round's state (`:4948-4955`). A body declaring a real output beyond
   `carriedOutputs` is refused: as an operand ("reads a real output no earlier body
   node wrote", `:4950-4952`) and as a result ("writes a real output it does not
   declare", `:4970`; only `realOutputs >= carriedOutputs` is checked, `:4939`).

The two documented statements of a body's outputs disagree, and that disagreement is
the design hole. `RowGraph.h:683-690` says a body is self-contained: its real outputs
`[0, carriedOutputs)` are the next carried state. `RowGraphWalk.h:389-393` says "a LOOP
body legitimately rewrites the real output it owns every round". The first has a
defined lowering. The second names a node whose `result` is a parent `OUTPUT` inside a
body, which the planner's rebinding at `:4968-4974` would turn into carried state.

The consistency check fails any graph that declines its own sample
(`KernelSpecConsistency.cpp:1715-1719`), so wiring a graph that hits item 4 would
break catalog startup for every targeted test. The lowering must land with, or before,
the first graph that uses it.

Two alternatives were considered and are rejected:

- **Masked update.** Keep a full-output scratch, and after each round add the slice
  times a one-hot mask. Rejected: inexact. Adding `0 * NaN` and `0 * inf` produces a
  NaN, so a round's non-finite value would poison the whole output. That is a
  correctness defect, not a performance one.
- **Post-loop copy-back.** Keep every round's slice in a `[trips, ...]` scratch and copy
  into the output after the loop. Rejected: it allocates a trips-sized scratch for a
  stream that needs one round at a time, which is the memory behaviour the ordinal
  machinery's single-round state exists to avoid, and it makes the output write a
  second full pass.

## Decision

### 1. A new `ArgBinding` kind names the round ordinal

`ArgBinding::Kind::ROUND_ORDINAL`: "this node's enclosing LOOP's current round ordinal,
0-based, as an INT64 device value". It is legal only in a `storeCoords` binding of a node
inside a LOOP body that declares `ordinalInput >= 0`. The walk's shape pass treats it
like `SHAPE` for typing (it contributes to a coordinate whose resolved value the pass
does not need), and it is never resolved to a `LongType`. A binding of this kind found
outside a loop body, or in a graph with no `ordinalInput`, is a consistency failure with
that text.

The ordinal is the value the plan already carries. No second counter is introduced.

### 2. A STORE_AT node may name a slice of a parent real output

A body node with `result.kind == OUTPUT`, `result.index` a real output of the PARENT
row, and a non-empty `storeCoords`, is a slice store into that parent output. The
planner records it as such (a new entry in `RowGraphLoopLowering`) and does not rebind
it to carried state. The rules of item 6 stay as they are for every other body output.

The body's `realOutputs` continues to describe only the carried state. A parent-output
slice store is not a body real output and never changes `realOutputs` or
`carriedOutputs`.

### 3. One coordinate per leading axis, a slice along the ordinal's axis

The store writes `output[coords]` where `storeCoords` has one entry per axis of the
output's own declared shape, and the entry for one axis is the `ROUND_ORDINAL`
binding (alone, or `ROUND_ORDINAL` plus `LITERAL` terms, summed). Every other entry
resolves at plan time exactly as today. The written slice is the output's full extent
on every axis other than the ordinal's. One `ROUND_ORDINAL` axis per node.

This is the form the family needs. `lstmLayer` writes `y[:, t]` (ordinal axis 1),
`selective_scan` and `ssm_scan` write `y[t]` (ordinal axis 0, rank 1 with leading
batch axes held), and a bidirectional pass adds a `LITERAL` or `PARENT_IARG` term to
select its half.

A store at a coordinate with no `ROUND_ORDINAL` term is a plan-time store: unchanged
in meaning, and still declined by the staged lowering with today's typed reason until a
consumer needs it (none does today; see Consequences).

### 4. A lowered step may write a slice of a real output

`RowDispatch::MatmulAddressing` gains the slice description a part's write tail needs:

- `int outputSliceAxis = -1;` the axis of the parent real output this part's result is
  a slice of; -1 = the part writes the whole output (every part today).
- `int outputSliceOrdinal = -1;` the scratch ordinal holding the slice's position on
  that axis, as an INT64 device value of one element. Read on the device. It is never
  read on the host, and never resolved at plan time.

Both default to the whole-output write every existing part performs, so no existing
part changes behaviour and no existing reader needs a new case. The fields sit beside
`outputIndex`, whose own comment documents the same "one new index, defaulted to the
old meaning" pattern.

### 5. The STORE_AT lowering, in its own branch

`RowDispatchSelect.cpp`: item 4's branch splits. A `STORE_AT` node whose coordinates
include a `ROUND_ORDINAL` term lowers to a `copy_Into`-class row call whose part carries
decision 4's two fields, the value as its only operand and the target parent output as
its sink, with `outputSliceOrdinal` bound to the plan's `ordinal` scratch. The lowering
lives in one helper, `lowerSliceStoreAt`, called from that branch, so the k13l merge
with the adjacent `KEYED_FOLD` work is a three-way merge of disjoint code. The store
narrows to the output's declared type at the write, exactly as every output write does.

A `STORE_AT` node without a `ROUND_ORDINAL` term keeps today's typed decline. A
`KEYED_FOLD` node is untouched.

### 6. A lane lowers the slice write or declines with a typed reason

A slice store's primitive is an indexed write of one contiguous slice at a device-held
offset. Lanes that already run RowGraph loops get it through the part's write tail;
the lane emits a `store slice at offset` form. A lane that cannot write a slice at a
device offset declines the lane with a typed reason naming the missing primitive, and
the row falls through to whatever other lane lowers it. It never silently supplies the
op from native (ADR-0201), and the row is never narrowed to the lanes that can.

The device offset is the same INT64 tensor the lane already reads as the body's
`ordinalInput`, so a lane that runs loops today has the value in hand and needs only
the write form.

### 7. Landing order, each step green before the next

1. Decisions 1, 2 and 4 (the kind, the planner entry, the two defaulted fields). No
   graph uses them yet; every existing row is byte-for-byte unchanged in behaviour.
2. Decision 5 (the lowering) and decision 6 for the reference lane, whose harness
   already walks graphs element by element and needs only to honour the slice store.
3. `selective_scan` and `ssm_scan` graphs, wired, with their samples. Their exactness is
   the reference lane's: per-step rounding to the op's `selective_scan_impl<T>` order.
4. Decision 6 lane by lane (`cpu_mlir`, `triton`, `nvrtc`/`ptx`, `mlx`, `vulkan`,
   `hexagon`, `openvino`), each with a parity witness on that lane before it is wired.
5. The recurrent family, one op per unit, each with its sample and witness.

A graph that uses the slice store lands only in step 3 or later, never before its
lowering: the consistency check (Context, item 6) makes that a hard failure.

### 8. The body-output documentation is corrected

`RowGraph.h:683-690` gains one sentence: a body node whose `result` names a PARENT real
output and whose `storeCoords` are non-empty is a slice store into that output (this
ADR); it is not carried state and not a body real output. `RowGraphWalk.h:389-393`
gains a reference to the same sentence. The two then agree.

## Consequences

- `selective_scan` and `ssm_scan` become lowerable, exactly, on every lane that
  implements the slice write; the recurrent family (`lstmLayer`, `lstmBlock`, `sru`,
  `dynamic_rnn`, the bidirectional RNNs) follows op by op.
- `RowGraph.h` is edited (`ArgBinding::Kind::ROUND_ORDINAL` and the body-output
  sentence at `:683-690`).
- `RowGraphWalk.h` is edited (the `STORE_AT` / `ROUND_ORDINAL` walk region and the
  reference at `:389-393`). `d2366c0b`'s ADR-0204 work adds `tArgInputs` to
  `RowGraphNodeArgs` in the same header; the hunks are disjoint and merge three ways at
  k13l.
- `RowDispatch.h` is edited (two defaulted fields in one struct). Every part in the
  tree keeps its behaviour; a header round rebuild is the cost, as for any header.
- `KernelSpecConsistency` gains one check (decision 1's placement rule).
- A plan-time `STORE_AT` (no ordinal term) stays declined. No row uses one today; if one
  does, it gets its own lowering under its own unit, and this ADR's slice machinery does
  not pretend to cover it.
- The masked-update and copy-back forms stay out of the tree, and a reviewer who sees
  either should treat it as the defect this ADR records it to be.

## Verification

Each step's gate before the next:

1. Step 1: full KernelSpec consistency check green; the coverage-key baseline shows no
   line moved (no graph uses the new kind; no row's admission changes).
2. Step 2: a new `RowGraphSliceStoreReferenceTest` runs a two-round loop with a
   `ROUND_ORDINAL` store on the reference lane and asserts the two slices land at
   indices 0 and 1 and nothing else in the output changes. Red before step 2, green
   after.
3. Step 3: `selective_scan` and `ssm_scan` row parity against native on the reference
   lane, bit-exact, over the full dtype set each op's `DECLARE_TYPES` admits, with
   trips in {1, 2, 7} and a data-dependent trip count bounded by a declared extent.
4. Step 4: the same parity on each lane as it is wired, on that lane's backend, plus
   the no-row ratchet (the count of non-exempt body-less rows does not rise).
5. Step 5: one parity witness per op, on every lane that lowers it.

The full DSP regression gate runs before any performance claim about the lowered rows
(AGENTS.md, "Benchmarks and the DSP Regression Gate"). No benchmark is part of this ADR.
