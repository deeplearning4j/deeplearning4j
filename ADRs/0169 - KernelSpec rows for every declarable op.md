# ADR 0169: KernelSpec rows for every declarable op

## Status

Accepted (2026-11-10). Phase R0 landed; row batches in progress. Builds on ADR-0141 (one meta
emitter, every op one row), ADR-0156 (derived backward / adjoint table), ADR-0168 (central
dispatch graph — dispatch cells, RouteVerdict, DispatchEpoch). Renumbered from ADR-0168 on
2026-11-10: the original R0 comments cited ADR-0168, which is the central dispatch graph ADR
owned by a parallel session; the row-campaign design lives here.

## Context

385 declarable ops have no KernelSpec row. The coverage census reports them as missing rather
than as a routing decision, so their 4,117 op × dtype cells are invisible to the
remaining-work numbers. Registration lives in one 474 KB `KernelSpecOpTable.cpp`, so parallel
authors collide. Backprop rows are hand-written one at a time although most are a function of
their forward row. Some ops have no kernel at all (control flow, list ops, host effects), and
the census had no honest verdict for them.

## Decision

1. **One registration file per batch.** `impl/KernelSpecRows<Batch>.cpp`, listed once in
   `impl/KernelSpecBatchRows.cpp`, called from `registerOpTableKernelSpecs()` after the
   op-table rows. Adding a batch is one line plus its file; batches never touch
   `KernelSpecOpTable.cpp`.
2. **Three body-less categories:** `CONTROL` (control flow), `LIST` (list/tensor-list ops) and
   `HOST_EFFECT` (host-side side effects). A row in one of these states only the op's identity
   — arity and dtypes — so delegation backends can query it; execution is a DSP plan
   mechanism, not a kernel. The census reports their cells as **natively deferred**, not
   declined or missing. Test fixtures and string ops stay visible under named coverage
   exemptions instead of being dropped.
3. **Backprop rows are derived, not hand-written.** A central adjoint table (ADR-0156 P2,
   keyed by primitive, Reduce monoid and data-movement kind) maps each forward row to its
   backward rule; a `_bp` row is generated through one entry point. Existing hand-written
   backprop (6 elementwise, 3 reductions, per-loss gradients) keeps its registered names,
   inputs and dtypes. Primitives with no backward rule are listed explicitly in the table.
4. **Batch order after the adjoint table:** elementwise, layout, recurrence, normalization,
   convolution, losses — independent files, parallel authors. Deferred by decision:
   `SEARCH_SORTED`/the sparse family and structural-op programs each get their own design
   task (they need a new primitive on every lane).

## Native facts fixed while landing R0

- Scalar-`y` backprop computed the wrong quantity in four ops: `divide_bp`, `realdiv_bp`,
  `reversedivide_bp`, `squaredsubtract_bp` reduced eps and x independently instead of
  computing the per-element gradient then reducing (e.g. `-Σ(eps·x)/y²`, not
  `-(Σeps)(Σx)/y²`). Fixed 2026-11-10.
- `lin_space` honoured the requested output dtype only when it had no tensor inputs; the shape
  function also read the step count differently from the op body. Fixed 2026-11-10.

## Consequences

- The census's remaining-work numbers include the previously invisible 4,117 cells, grouped
  by failure class (`NO_KERNELSPEC_ROW`, `NEEDS_BUILDER`, `LADDER_MISMATCH`, ...), so the gap
  is a worklist, not a blur.
- Two authors can add rows in parallel without a shared-file conflict.
- A `_bp` op is one table entry instead of a hand-written row, and a wrong backward is a
  table bug fixed once, not 92 row bugs.
- The batch-row split costs one extra translation unit per batch, all compiled by the same
  recursive source glob.

## Body-less rows in the census

- **The 26-row inventory.** Batch E (`impl/KernelSpecRowsE.cpp`) holds all 26 rows of the three
  body-less categories, each guarded by its own op's `NOT_EXCLUDED(OP_<name>)` and none of the names
  occurring in `libnd4j/include/graph` outside batch E: 6 CONTROL (`autoregressive_decode`, `Switch`,
  `While`, `OpScope`, `Conditional`, `Return`), 12 LIST (`clone_list`, `create_list`, `delete_list`,
  `gather_list`, `pick_list`, `read_list`, `scatter_list`, `size_list`, `split_list`, `stack_list`,
  `unstack_list`, `write_list`) and 8 HOST_EFFECT (`Assert`, `checkpoint_offload_d2h`,
  `checkpoint_prefetch_h2d`, `get_seed`, `print_affinity`, `print_variable`, `random_crop`,
  `set_seed`).
- **The shared sample-builder exception.** `RowDispatchDescribe.cpp:749-790` builds a body-less
  row's call sample centrally: a `listHandle` skips `calculateOutputShape` (a `DeclarableListOp`
  throws by design), and a CONTROL row whose shape function returns a non-null empty list (e.g.
  `LogicOp`) takes one nominal output, while `Switch`, `autoregressive_decode` and every HOST_EFFECT
  row keep native's shape function; D-arg reselection is skipped for rows with
  `noStaticOutputShapes`. This exception is the one behaviour change this section's verdict rule
  rests on.
- **The decode loop's row.** `autoregressive_decode` is the batch E CONTROL row that carries the
  decode loop. The op is the host-orchestrated decode loop (`OP_TRAIT_NATIVE_HOST_LOOP`): the plan
  runs it live on the host as control flow around the ops of its body, so the row states the op's
  identity only: three inputs, the dtypes the op's own `DECLARE_TYPES` admits, and the
  `maxNewTokens` call argument its shape function reads.
- **Verdict.** `centralLaneCoverage` (`KernelLaneCoverage.cpp`) reports a row of a body-less category
  as `NATIVE_DEFERRED` on every lane, with the cause `NATIVE_DEFERRED:<row>` and a detail stating the
  category's mechanism (`nativeDeferredReason`). It is not the `CENTRAL_NO_PROGRAM` decline of a row
  that lacks a program. The verdict is decided after the call sample is built, so a row whose declared
  arity or dtypes native refuses still reports the invalid sample.
- **Coverage of the body.** The ops of the decoder body are plan slots with rows and lane verdicts of
  their own, so a lane's coverage of a decode is the coverage of those rows. A deferred cell is never
  counted as admitted (ADR-0184 section 6: coverage counts what a lane executes).
