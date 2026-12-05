# ADR 0156: Composite row programs and derived backward

## Status

Proposed (2026-11-04). Amends ADR-0141 ("One Meta Emitter") §2 and §3.

## Context

ADR-0141 §2 ("The op table", `ADRs/0141 - One Meta Emitter.md:112`) states that a
`KernelSpec` row's **Program** is "the op's single emission definition, a small graph
of tensor tokens", interpreted by one meta emitter (§1, line 78). That promise holds for
single-token rows — elementwise/reduce/norm go through `kernelspec::emitExpr` and the
`KernelTemplates.h` token tables exactly as §1-§4 describe.

**It does not hold for composite rows, and the root cause is a bit-exactness
requirement, not a missing describe* function.** Every lane (NVRTC/PTX/Triton) and every
delegation backend must reproduce the hand-written native composite kernel bit-for-bit,
because native *is* the correctness oracle each lane is diffed against. Nothing generic
can discharge that obligation — the native body is the only place the op's actual
arithmetic schedule lives, so each lane and each delegation backend has to read that body
and hand-transcribe it. ADR-0141 already named this problem without identifying its
cause: line 251 ("derivative regions are not implied") and line 4966 ("the backward
helpers `xw_plus_b_bp` (no central row) and `batchnorm_bp` still decode locally.").

**The LoRA example shows the same op transcribed by hand five times:**

1. **Native forward**, `libnd4j/include/ops/declarable/generic/nn/lora_matmul.cpp:37-152`
   — `CUSTOM_OP_IMPL(lora_matmul, ...)` hand-codes three `matmul` calls, a scalar
   multiply, an add, and (for rank 3) a flatten/un-flatten reshape pair. Line 126 even
   hand-codes a data-dependent fast path (`scaling == 1.0` skips the multiply) — a
   micro-optimization only the native author knew was bit-identical, that no lane or
   delegation backend can see or replicate, because it exists only as an `if` in this
   one C++ body.
2. **Native backward**, `lora_matmul.cpp:187` (`CUSTOM_OP_IMPL(lora_matmul_bp, ...)`) —
   the adjoint of every op in (1), hand-derived and hand-coded a second time, with no
   link back to the forward body it is the derivative of.
3. **Lane description**, `RowDispatchSelect.cpp:1962` (`describeLoraMatmul`) and `:2049`
   (`describeLoraMatmulBackward`) — the same schedule transcribed a third and fourth time
   into `stagedGemmPart`/`rebaseStagedGemmPart`/`matmulScratchOperand`/
   `MatmulScratchCombine` calls, by hand, so lanes can see *a* program. The backward
   formula is re-derived again in the comment above `describeLoraMatmulBackward`
   (2028-2048: seven GEMM parts, four combines) — a fifth restatement of the same math,
   this time in prose.
4. **Delegation**, `DelegatedComposition.cpp:1557` (`buildLoraMatmulComposition`) and
   `:1655` (`buildLoraMatmulBackwardComposition`) — the schedule transcribed again, by
   hand, in a different builder API, for vendor backends. `RowDispatchSelect.cpp:2030`
   says so explicitly: "the SAME recipe DelegatedComposition.cpp's
   `buildLoraMatmulBackwardComposition` consumes."
5. **`LoraMatmulRecipe`**, `MatmulContract.h:569` — a struct that exists only to carry
   this one op's hand-derived part layout between (3) and (4), so the transcription has
   somewhere to live between the two hand-written copies.

Five artifacts, one op, one schedule — because bit-exactness to the hand-written native
body forces every consumer to re-derive that body's exact arithmetic, not because any one
of the five is badly written. This is not unique to GEMM composites: **primitive rows
hand-type their derivatives too.** `KernelSpecOpTable.cpp:5302` hand-writes
`sigmoid_bp`'s row as `strictBackpropRow("sigmoid_bp")` — one line per primitive, forever,
because no table derives `sigmoid_bp` from `sigmoid`. Multiply the LoRA pattern by every
PEFT variant (LoHA, LoKR, DoRA, multi-LoRA) and by every `*_bp` row, and the result is the
inventory in Appendix A: 37 hand `describe*` functions, 24 hand `build*Composition`
recipes, and 47 rows that still decline on every lane because a hand-written description
is necessary but not sufficient — a sibling hand-written dispatch stage
(`RowDispatchStages.cpp`'s `dispatchLaneTypes`, which assumes every `MATMUL` row is a
single GEMM or a backward pair) can decline a hand-described row it was never updated to
recognize. See Appendix A for the full inventory, Appendix B for the machinery already
built for staged GEMM parts that this ADR generalizes rather than replaces.

Convolution is the same problem under a different name. **Forward-only coverage**:
`ConvolutionSchedule.cpp:97-112`
   (`convolutionScheduleOf`) accepts only `CONV_IM2COL_GEMM` and
   `DEPTHWISE_IM2COL_GEMM`, and explicitly rejects `SEPARABLE_IM2COL_GEMM` (line 101-103,
   "chains a pointwise GEMM after its depthwise stage; ConvolutionSchedule schedules one
   stage"), `DECONV_GEMM_COL2IM` (line 104-105, "its gather form (backwardTapPosition) is
   not scheduled yet"), and standalone `IM2COL`/`COL2IM` (line 106-108, "not a
   convolution schedule" — pointing at `convolutionColumnProgramOf`). Every `*_bp`,
   `deconv2d(_bp|_tf)`, `deconv3d(_bp)`, `depthwise_conv2d_bp`, `sconv2d(_bp)`, and
   `causal_conv1d` row therefore has no program at all today (see the 0-lane row table
   below). `convolutionColumnProgramOf` (`ConvolutionContract.cpp:618-626`) already
   produces the im2col/col2im column program these expansions need as data (a
   `ConvolutionColumnProgram` with `reverse`/`storage`/`accumulator`/`padding`), and
   `ConvolutionContract.cpp:477-482` already states that "every non-pooling expansion
   here (im2col + GEMM, grouped im2col + GEMM, GEMM + col2im, separable, and their _BP
   forms) contracts through native's `MmulHelper` GEMM" — i.e. the contract layer
   already knows these are column-program-then-GEMM; only the schedule layer that turns
   that knowledge into a `RowDispatch` program does not follow through. ADR-0141 itself
   independently records the forward/backward split at line 5107 ("the convolution GEMM
   families (plain, depthwise, separable, forward and backward) split `max(0, total)/2`
   ... as native `convolutions_conv2d*`/`_depthwiseConv2d*` do").

4. **Rows with `CENTRAL_NO_PROGRAM`** have no program of any kind. Verified this round
   against `.kompile/coverage/latest-rows-nd4j-cuda-12.9.md:169`:
   `distillation_kl_loss_grad` declines on every lane (`nvrtc`/`ptx`/`triton`) with
   `DECLINE CENTRAL_NO_PROGRAM distillation_kl_loss_grad: the row (FUSED_LLM) declares
   no primitive program`.

5. **Even where a hand `describe*` function exists, it can still produce zero lanes.**
   `latest-rows-nd4j-cuda-12.9.md:272`: `lora_matmul` (which has
   `describeLoraMatmul` at `RowDispatchSelect.cpp:1962`) declines on every lane with
   `DECLINE TEMPLATE:MATMUL:NONE ... dispatchLaneTypes: a backward-pair stage names no
   part` — a different dispatch stage (the generic `MATMUL` lane-type binding in
   `RowDispatchStages.cpp`'s `dispatchLaneTypes`) assumes every `MATMUL`-category row is
   either a single GEMM or a `matmulBackwardPartSlot`-style pair, and does not recognize
   a staged multi-part/combine program as a third shape. This is exactly the failure
   mode whack-a-mole hand-written dispatch produces: fixing the per-op `describe*` body
   is not sufficient, because a sibling stage downstream makes an equally hand-written,
   equally incomplete assumption about what a `MATMUL` row's program can look like.

**Full inventory of rows with zero CUDA lanes** in the categories this ADR covers
(`.kompile/coverage/latest-rows-nd4j-cuda-12.9.md`, `lanes` column = `0`; op name is
column 2; every line grep-confirmed this round), 47 rows:

| Category | Rows (0 lanes) |
|---|---|
| CONVOLUTION (13) | `causal_conv1d`, `conv1d_bp`, `conv2d_bp`, `conv2d_input_bp`, `conv3dnew_bp`, `deconv2d`, `deconv2d_bp`, `deconv2d_tf`, `deconv3d`, `deconv3d_bp`, `depthwise_conv2d_bp`, `sconv2d`, `sconv2d_bp` |
| MATMUL (11) | `dora_matmul`, `fused_rms_norm_swiglu`, `loha_matmul`, `loha_matmul_bp`, `lokr_matmul`, `lokr_matmul_bp`, `lora_matmul`, `lora_matmul_bp`, `matmul_bp_bp`, `rms_norm_linear`, `xw_plus_b_bp` |
| FUSED_ATTENTION (10) | `dot_product_attention`, `dot_product_attention_v2`, `flash_attention`, `flash_attention_bp`, `grouped_query_attention`, `grouped_query_attention_bp`, `multi_head_dot_product_attention`, `multi_head_dot_product_attention_bp`, `onnx_multi_head_attention`, `sliding_window_attention` |
| FUSED_LLM (5) | `distillation_kl_loss_grad`, `dora_matmul_bp`, `ggml_qmatmul`, `multi_lora_matmul`, `multi_lora_matmul_bp` |
| NORMALIZATION (3) | `batchnorm`, `lrn`, `lrn_bp` |
| ROPE (5) | `fused_mrope`, `fused_rope`, `fused_rope_bp`, `rope`, `rope_bp` |
| SCAN (0) | none found at lanes=0 in this sweep |

(13+11+10+5+3+5 = 47, matching the grep hit count exactly.)

Note that the ROPE rows being at 0 lanes despite an existing `describeRope`
(`RowDispatchSelect.cpp:3355`) that dispatches to `describeRotationContract`/
`describePositionBiasContract` shows the same pattern as item 5: the `*_bp` direction
and the fused/multi-position forms are not expressed by the existing single-primitive
contract, so the row still declines everywhere.

Net effect: every new composite, PEFT, or `*_bp` op needs new hand C++ in at least two
places (`RowDispatchSelect.cpp` and, for vendor delegation, `DelegatedComposition.cpp`),
each with its own hand-derived backward math, and a third place
(`RowDispatchStages.cpp`'s generic stage dispatch) can still silently decline the result
because it was never told the new program shape exists. This is the whack-a-mole
ADR-0141 §1 already diagnosed for per-backend op tables, now recurring one layer up, in
the row program itself.

## Decision

This ADR keeps ADR-0141 §1 (the op table/meta-emitter/plan-layer split) unchanged. It
also keeps every native op body under `libnd4j/include/ops/declarable/generic/**`
exactly as it is today: no `CUSTOM_OP_IMPL`, no `DECLARE_SHAPE_FN`, and no native
control flow (e.g. `lora_matmul.cpp:126`'s `scaling==1.0` fast path) is rewritten,
deleted, or routed through a new executor. Native stays the one and only reference,
exactly as ADR-0141 already treats it.

What this ADR adds is a second, **emitter-path-only** representation of a composite
row's Program, used solely by the lane emitters (NVRTC/PTX/Triton) and by delegation
backends when they generate or translate a composite kernel: a **`RowGraph`** — a small
graph whose nodes are calls to *other `KernelSpec` rows, by name*. Each referenced row
keeps its own existing per-row Program underneath (a single-token program, or itself a
`RowGraph`), so `RowGraph` sits one level above ADR-0141 §1's existing op-table/emitter
split, not beside it, and it never participates in native's own CPU/CUDA execution.

> A composite row's emitter-path Program may be a `RowGraph`: nodes name existing
> `KernelSpec` rows — specifically the **legacy** scalar/pairwise/transform/reduce rows
> that are the exact row-level counterpart of the NDArray C++ methods a native
> composite actually calls (`operator+`/`operator*`/`operator-`/`operator/`,
> `applyScalar(scalar::Multiply|Add,...)`, `transform(transform::Sqrt)`,
> `reduceAlongDimension(reduce::Sum,...)` — confirmed per-composite in
> `/tmp/gpt_report_adjoint-inventory.md` Q1, e.g. `lora_matmul.cpp:126-135`'s scalar
> multiply + `operator+`, `dora_matmul.cpp:75-79`'s `operator*`+
> `reduceAlongDimension`+`transform(Sqrt)`) — not a same-named declarable-op row chosen
> for convenience; the two can differ in lane behavior (Q2) even when their names look
> interchangeable. Each node's args bind via an `ArgBinding` (`LITERAL`, or
> `PARENT_IARG`/`PARENT_TARG`/`PARENT_BARG` with an index and a default used when the
> parent omits it, or a `SHAPE` binding — a product of a named value's dims, for reshape
> targets only); edges are tensor values produced by one node and consumed by another.
> **A `RowGraph`'s node order is fixed to mirror native's own step order exactly** — read
> directly off the native body, not designed independently — so an emitted lane matches
> the unchanged native reference by construction: there is no separate schedule left for
> a human or a tolerance test to get wrong, because the only schedule encoded is
> native's own. A primitive row's backward direction is one registered adjoint
> `RowGraph` (Decision 3); a composite's backward is the reverse composition of its
> nodes' own adjoints. No `describe*` function may push directly onto `RowDispatch`'s
> staged fields; it must build or look up a `RowGraph` and hand it to the one generic
> materializer in Decision 4 — and every `describe*`/`build*Composition` function a
> `RowGraph` replaces is **net-deleted** in the same phase, not left in place beside it
> (exit criteria, Phased plan).

Because a `RowGraph`'s node order is native's own order and native is never modified,
registering a `RowGraph` is not a numeric change of any kind and needs no tolerance
validation against "old behavior" — there is no old behavior to diverge from, since
native's behavior does not change. The goal, in the user's words, is that kernels
written from now on for the emitter path are composable: a composite emitter row is a
list of existing rows in native's own order, so it stops being a one-off
hand-transcription bug surface (Context) without ever touching the native body it
mirrors.

### 1. `RowGraph`: nodes are row calls, mirroring native's own order

New files `libnd4j/include/graph/kernelspec/RowGraph.h` and `impl/RowGraph.cpp`.
`RowGraph{inputs, outputs, nodes}`; each node carries a row name, operand/result value
ids, and its `iArgs`/`tArgs`/`bArgs`/`dArgs` as `ArgBinding`s (`LITERAL` |
`PARENT_IARG`/`PARENT_TARG`/`PARENT_BARG` with default | `SHAPE` product). This is how
`lora_matmul`'s `transposeWeight` (bArg0, default `true`, `lora_matmul.cpp:49`) and
`scaling` (tArg0, default `1.0`, `lora_matmul.cpp:48`) reach the `matmul` and
legacy-scalar-multiply nodes, and how a bool parent arg binds onto an int child arg
(`transB = transposeWeight ? 1 : 0`) — a binding transform, not a branch.

Optional nodes are not allowed: `lora_matmul.cpp:126`'s `scaling == 1.0` fast path (the
scalar multiply it hand-skips, Context item 1) is not an optional node in the graph —
the legacy-scalar-multiply node always runs, because `x * 1.0 == x` exactly in IEEE, so
the graph is bit-identical to the fast path without encoding the fast path as data; this
changes nothing about what native does, only what the emitter-path graph encodes. A
rank-polymorphic composite (`lora_matmul` accepts rank 2 or 3) is one graph whose
reshape nodes are identity at rank 2 via the `SHAPE` binding, or — only when that is not
expressible — a rank predicate selecting between two registered graphs, declared as
data on the row. Never a C++ branch inside a node.

`KernelSpec` gains a `.composite(RowGraph)` builder field (a `KernelSpec.h` change,
called out explicitly since header edits are otherwise avoided); `lora_matmul`'s graph
is registered in `KernelSpecOpTable.cpp` next to its row, in the same six-node order its
native body already uses: base GEMM, down GEMM, up GEMM, legacy-scalar-multiply,
legacy-pairwise-add, reshape — the scale/add steps name the legacy rows matching
`applyScalar(scalar::Multiply,...)`/`operator+` (inventory Q1), not a same-named
declarable row.

### 2. Plan-time shape inference stays host-side and read-only

The materializer (Decision 4) needs each node's intermediate shape before it can lay
out the emitter-path lane program, but it never executes a node and never touches
native. It resolves each node's row by name and calls that row's own native
`DECLARE_SHAPE_FN` *as a pure, read-only, host-side shape query* — the same shape
functions `lora_matmul.cpp:84-122` already invokes indirectly through `sd::ops::matmul`
— to size each intermediate value in the `RowGraph`. Nothing is allocated on-device by
this step, no node is executed, and `lora_matmul.cpp`'s `CUSTOM_OP_IMPL` body,
`REQUIRE_TRUE` validation, and `DECLARE_SHAPE_FN` are untouched; this step only reads
the shape contract those native functions already publish, at plan/emitter-build time,
for the graph the materializer is about to turn into lane code (Decision 4).

### 3. Derived backward (P2): one adjoint `RowGraph` per primitive, admitted only if it bit-matches native's own `_bp`

Each **primitive** row — whether a legacy scalar/pairwise/transform/reduce row or a
declarable row (`matmul`, `reduce_sum`, `im2col`, …) — registers at most one adjoint
`RowGraph`, itself built from row calls. A derived adjoint is **admitted only when its
node order bit-matches the step order native's own `_bp` op already executes**
(inventory Q2/Q3); where it does not, the adjoint `RowGraph` is instead **written
explicitly** to mirror native's `_bp` step order node-for-node — in either case, it is
never produced by a `describe*` function. This is the shape
`describeMatmulBackward`'s `matmulBackwardPartSlot` (`RowDispatchSelect.cpp:1501-1532`)
and every PEFT backward already hand-instantiates per op — written down once, per
primitive, as a `RowGraph` instead of once per composite as a `describe*` function.

Four primitives have **no native `_bp` op at all** — `reshape`, `permute`, `transpose`,
`pad` (grep confirms no `reshape_bp`/`permute_bp`/`transpose_bp`/`pad_bp` exists
anywhere under `libnd4j/include`, inventory Q2) — and Java's own `doDiff` already
treats them this way: `Reshape.java:238` emits `sameDiff.reshape(grad,
sameDiff.shape(arg()))` and `Permute.java:108/124/127` emits `sameDiff.permute(grad,
reverseDims)` or the runtime-inverted permutation — reusing the **same forward op**
with inverted/original-shape args, not a dedicated backward op (inventory Q4). Their
adjoint `RowGraph` node is therefore the identical row, called a second time with
inverted/original-shape args, never a `_bp` row lookup; `pad`'s adjoint follows the same
rule for the same reason (no `pad_bp` op exists either, inventory Q2).

A composite's backward is the **reverse composition** of its nodes' adjoints: walk the
forward graph in reverse topological order, substitute each node's registered (or
explicitly written) adjoint, and where a value feeds more than one forward node (so its
gradient has more than one contributor), sum the contributions with explicit
legacy-pairwise-add nodes in a deterministic order (forward node order, not insertion
order, so the sum is reproducible). `matmul_bp_bp` is this same rule applied a second
time — to `matmul_bp`'s own adjoint graph, not a separately hand-derived formula. The
adjoint table is therefore **finite and per-primitive** (one entry per primitive row,
not one per composite), and mirrors `SameDiff`'s own `doDiff` composition rather than
introducing a parallel mechanism. Elementwise primitives still each register their own
adjoint by hand — `sigmoid_bp`'s `strictBackpropRow` (`KernelSpecOpTable.cpp:5302`) is
exactly this table's `sigmoid` entry, unaffected by this ADR — but a *composite's*
derivative is never hand-derived again, because it is the reverse composition, not a
new leaf entry.

Recompute-vs-save of forward intermediates (e.g. recomputing `temp1 = input @ loraA^T`
rather than reading a saved forward activation, the pattern
`describeLoraMatmulBackward`'s comment at `RowDispatchSelect.cpp:2041` already follows)
is a materializer policy decided once (prefer recompute when the recompute op is
cheaper than the scratch's liveness cost), not a per-op choice.

### 4. One generic lane materializer

`rowCallSlot(rowName, bound args, ...)` generalizes the existing
`matmulBackwardSyntheticSlot`/`reduceSumAxisKeepDimsSyntheticSlot`
(`MatmulContract.cpp:185-260`) into one function usable for any row name, not only
`matmul`/`reduce`; those two become thin callers of it (or are deleted once the
`RowGraph`-ported ops are their only callers). `describeRowGraph(RowDispatch&,
MaterializedPlan&, const KernelSpec*, const RowGraph&)` walks a `RowGraph`, turns each
node into a `rowCallSlot`, and fills the **existing** staged fields
(`RowDispatch.h:755-787`: `matmulParts`/`matmulScratchElements`/`matmulSequence`) —
no new fields. Each node is dispatched through the **ordinary central dispatch of its
own row**, so a `reshape` node gets `reshape`'s own lane program and a `matmul` node
gets `matmul`'s own lane program; the materializer does not special-case any row kind.
Admission and decline reasons become generic and per-node: `"<row> node <i> (<node
row>): <reason>"`, replacing today's per-op decline text. `MatmulScratchCombine`
(`RowDispatch.h:450`) is retired as GEMM-composite rows port onto `RowGraph`: a combine
(add/scale/multiply) is no longer a hand enum call site, it is just another node — the
legacy pairwise-add or legacy scalar-multiply row — dispatched the same way every other
row-call node is.

### 4a. Staged part IO is row-kind agnostic

Decision 4 requires a node to run through its own row's ordinary central program.
As first implemented, a staged part could bind plan-owned scratch only through
fields specific to two program kinds: `MatmulAddressing` (`leftInput`/`rightInputs`/
`paramInputs`/`outputScratch`) for a GEMM part and `ReduceContract`
(`dataSrcs`/`outputScratch`) for a REDUCE part. A part of any other row kind (an
index-movement `gather`, a `scatter_add`, a MAP `select`) had no way to read or
write scratch, so a composite needing one (`multi_lora_matmul[_bp]`'s per-row
adapter selection) declared no program at all (`CENTRAL_NO_PROGRAM`) instead of
inheriting those rows' existing lanes.

The scratch binding is the part's IO, not its program, so it lives in the one
place every program kind already reads and writes through, `DispatchIO`:

- **Inputs.** A part's operand index at or past the parent's real input count is
  scratch-bound (RowDispatch.h's extended-index encoding,
  `matmulOperandIsScratch`). The member stage binds *every* such index of the
  part's own `slot.inputs` as a scratch `RangeSource`, whatever the part's kind.
  `io.read` already resolves a scratch-bound source for every program kind.
- **Outputs.** One field, `RowDispatch::partOutputScratch`, names the scratch
  ordinal a part's output 0 writes. `DispatchIO::write` stores to it through the
  same dense fold `writeScratchOperand` uses. The GEMM and REDUCE
  `outputScratch` fields are the same binding for their kinds; scratch
  bookkeeping (`matmulPartWritesScratch`, `partTouchesScratch`,
  `scratchOrdinalsOf`) reads all three through one predicate.
- **Views of real inputs.** A part admitted against a reshaped view of a real
  input would be emitted against the parent's own operand (its shape, strides and
  runtime stride arguments), silently mis-addressing it (lokr_matmul's `lokrC`
  read as `[F,1]` read `C[1,0]` in place of `C[0,1]`). `rebaseStagedGemmPart`
  rejects such a part. The view is staged densely into scratch first
  (`stagedRealInputCopy`, a SCALE combine with `leftIsRealInput`) and the part
  reads it from there.
- **Conversions.** Scratch is allocated in the composed row's compute type
  (`KernelScratch{elements, d.compute}`). A combine widens a real-input read into
  that type and narrows its real-output store out of it, through the shared
  WIDEN/NARROW tokens, admitted as conversion pairs. The PTX store fails
  closed when a `.f32`/`.f64` register reaches storage of another class: that
  is a missing central NARROW, which PTX would otherwise store as raw low bits.
  Triton's store still casts to its pointee type. The 2026-11-05 catalog probe
  showed that cast carries two kinds of work. One is storage representation,
  e.g. an `i1` predicate into BOOL's `i8` storage, which is a lane storage
  primitive. The other is value conversion on F16/BF16 MAP rows (`Floor`,
  `Pow`, `Where`, ...), which belongs to the central NARROW. Separating the two
  is open work.
- **A part's own storage.** A row-call part stores its output in its own storage
  type. A `gather` of a HALF table writes HALF, because the index read takes the
  table in the output's own type. Where that differs from the scratch's
  `d.compute`, the value is WIDENed in the member stage, under the parent's lane
  types. Admission requires the WIDEN pair; a part wider than the scratch is
  declined, never narrowed.

No lane gains a scratch path of its own. A lane that runs the row's program
standalone runs it as a staged part.

### 4b. Row-call, reshape and batched GEMM nodes

`describeRowGraph` materializes four kinds of node, all from graph data:

- **`matmul`.** A GEMM part. Operands of equal rank ≥ 2 share their leading batch
  axes; the trans flags apply to the trailing two, as the matmul row's own
  contract states.
- **`reduce_sum`.** A REDUCE part.
- **The combine rows** `mul_scalar`/`sqrt`/`add`/`multiply`/`divide`. Each is a
  `MatmulScratchCombine`.
- **`reshape`.** The reshape row's C-order reinterpretation, with its target
  dims as `LITERAL` or `SHAPE` bindings. A `SHAPE` binding is the product of a
  real input's or an earlier node's dims over an axis range. A reshape of an
  earlier node's scratch aliases that scratch at the new dense shape and runs
  no stage. A reshape of a real input copies it into scratch
  (`stagedRealInputCopy`), as views of real inputs require.

Every other node names a registered row and runs as a **row-call part**:

- `rowCallSlot` builds the called row's synthetic slot.
- `rowCallOutputs` gives the result shape from that row's own native shape
  function; a value-dependent shape is declined.
- `dispatchSlot` admits the row's ordinary program against the node's operands.
- The part keeps its own operand numbering. `RowDispatch::partInputRoles` maps
  each of its operands to the parent role it reads: a real input, or a scratch
  in the extended-index encoding. The member stage, scratch accounting and the
  consistency check read the same map.

`RowGraph::inputRanks` states per-input ranks for a row whose inputs do not
share one rank.

A RowGraph is a property of the row, not of its category. `selectProgram`
routes any row with a `composite` to `describeRowGraph` before the category
describers. `multi_lora_matmul` (FUSED_LLM) is the first non-MATMUL composite.

`kMultiLoraMatmulGraph` is the per-row adapter loop as one batched program:
base GEMM; gather A and B rows by id; X reshaped to `[B,1,in]`; two batched
GEMMs; reshape to `[B,out]`; scale; add. gather's unvalidated read (bArg
false) zero-fills a row whose id is out of range, but a zero LoRA term does not
reproduce native's `continue`: 0·inf is NaN for a non-finite input row, and
`base + 0` turns a −0 base into +0. So an out-of-range row is *selected* as
the base, never computed from it:

- **Row validity** is 1 for an in-range id and 0 otherwise, built from
  registered rows in the output dtype every RowGraph scratch holds. A is
  reduced to `[N]`, `ones_as` turns that into ones, and it is gathered by id
  with the same zero-filling read.
- **`select`** reads the validity as one flag per dim-0 slice: valid rows take
  `base + scaled`, others take `base`.
- **A final `× 1.0`** writes the real output, because a row-call part cannot.
  It is exact for −0, inf and NaN.

The delegated composition (`buildMultiLoraMatmulComposition`) applies the same
mask, so every lane and the delegated path match native bit for bit on such
rows. `PeftMatmulLaneParityTest`'s out-of-range-id cases pin this.

`kMultiLoraMatmulBackwardGraph` follows the same pattern:

- dX is the base `G·Wᵀ` plus α·((G·Bᵀ)·Aᵀ), from batched GEMMs over the gathered slices.
  The same row validity selects `G·Wᵀ` alone for an out-of-range row.
- Each adapter gradient is a `scatter_add` part over a `zeros_as` seed. The seed
  is an exact zero, never `0·weights`.
- Owner-computes sums colliding ids in index order, with no atomics.
- With checkIndices false, an out-of-range row is skipped, as native skips it.

### 5. Considered alternative: inline composites into the DSP plan before segmentation

Inlining a composite's row calls directly into the DSP plan ahead of segmentation was
considered. **Pros**: fusion and segmentation would see primitive ops directly, with no
materializer step between. **Cons**: this is plan surgery on both the Java
(`DynamicShapePlanCompiler`) and native (`NativeDynamicShapePlan`) plan sides, touching
DSP lifecycle code this ADR's P1-P4 scope does not otherwise need to change. The
row-level materializer (Decision 4) was chosen for P1 because it reuses
`RowDispatch`'s existing staged-part machinery unchanged; plan-level inlining remains
an open question for later DSP-side fusion work, not foreclosed by this decision.

### 6. Convolution (P3): backward gains lanes with no new primitive

The 0-lane table in Context already shows the shape of the fix: every `conv*_bp` row
(`conv1d_bp`, `conv2d_bp`, `depthwise_conv2d_bp`, `deconv2d_bp`, `sconv2d_bp`, …) is
`NO_LANE` on both CUDA and Vulkan, while the primitives native's own backward is built
from — `im2col`, `matmul`, `reduce_sum`, and `col2im` — each already have a passing
lane on both backends (inventory Q2: `im2col`/`im2col_bp`/`col2im`/`col2im_bp` all
`3 | ` on CUDA / `1 | ` on Vulkan; `matmul` and `reduce_sum` likewise). Native
`conv2d_bp` (`convolutions_conv2dBP.cpp`) is exactly that sequence, in this order:
`im2col` on the input (line 115), `matmul` for `gradW` (line 135),
`reduceAlongDimension(Sum)` for `gradB` (line 171), a second `matmul` into columns
space for `gradI` (line 206), then `col2im` to gather `gradI` back to image space
(lines 224/231). Writing `conv2d_bp`'s backward `RowGraph` as those five nodes, in
that order (Decision 3's explicit-mirror rule, since `conv2d_bp` is itself native's
reference here and there is no further `_bp` to differentiate), lets `conv2d_bp`
**inherit** its four constituents' already-passing lanes — zero new primitives, zero
new node kinds, zero new lane work, only the mirrored graph.

`col2im` is safe to mirror exactly because it is **already a deterministic gather, not
a scatter-add**: both CPU and CUDA write each output element exactly once, as the sum
over its covering column-window range, in the same ascending-window order on both
backends (`col2im.cpp:32-35`, cross-referenced by `col2im.cu:35-36`) — there is no
atomic and no race introduced by expressing it as a row-call node.

`conv2d` (forward) = `im2col` + `matmul` + bias-`add` row calls, feeding
`ConvolutionSchedule`'s existing fused forward fast path (`ConvolutionSchedule.cpp:83-
230`, unchanged — selected first when it admits, exactly as today). `deconv2d`/`deconv3d`
are `conv`'s input-gradient path (its backward row-call graph used as the forward op,
the same relationship `convolutionColumnProgramOf`'s existing `reverse` flag,
`ConvolutionContract.cpp:618-626`, already encodes as data). `sconv2d` =
`depthwise_conv2d` + pointwise `conv2d` row calls. `causal_conv1d` = `pad` + `conv1d`
row calls. Each of the 13 CONVOLUTION rows in Context's 0-lane table maps onto this
decomposition, mirroring the corresponding native `_bp` helper's own call order in
every case, not a newly designed schedule.

### 6a. The fused input-gradient schedule folds in segments

Native's input gradient has a stored intermediate the fused `ConvolutionSchedule` did
not: the GEMM writes the columns array in the storage type `T`, and `col2im` /
`col2vol` then gathers those stored columns into each image element. One multiply-add
chain over every (window, channel) product rounds once, at the end; native rounds each
window's channel sum to `T` first. In FLOAT and DOUBLE the two agree only when the
association also agrees, and in HALF / BFLOAT16 they differ by whole storage steps.

`ConvolutionSchedule::segment` states that boundary as data. For the input-gradient
view (`ViewForm::DATA`) it is the channel count per group: the fold runs `segment`
products of one window through the multiply-add `fold` in the compute type, narrows the
sum to the output storage and widens it back (the stored column), and adds it to a
second carried value with the schedule's `add` graph (the gather). Windows are visited
in descending tap order, which is the ascending column-window order of native's
gather. The schedule emitter does this with the lane primitives it already uses
(`map`, `select`, `narrow`, `widen`); a lane needs no new primitive, and
`admitScheduledConvolution` admits the `add` graph the same way it does for the
zero-point shift. `segment` and the zero-point shift are not combined.

`col2vol` now gathers the way `col2im` already did, on CPU and CUDA: one pass per
output element over its covering windows, accumulated in
`simdOps::AggregateType<T>` (FLOAT for HALF and BFLOAT16) and stored once. It
accumulated in `T` (as a scatter-add on CPU), which rounded after every window;
`conv3dnew_bp` and
`deconv3d` were up to 30550 BFLOAT16 steps from the exact result. The columns
themselves stay in `T` in every `_bp` helper: holding them in the aggregate type would
be a further precision gain and costs a second columns buffer, and is not done here.

Measured on the CPU reference lane: `conv1d_bp`, `conv2d_bp`, `conv2d_input_bp`,
`conv3dnew_bp`, `deconv2d`, `deconv2d_tf`, `deconv3d`, `depthwise_conv2d_bp` and
`sconv2d_bp` agree with native on every sampled dtype and variant.

## Phased plan

**P1 — infra + `lora_matmul` forward pilot.**
`RowGraph.h`/`RowGraph.cpp` (Decision 1), the plan-time shape-inference walk (Decision
2), `KernelSpec::composite()`. Register `lora_matmul`'s emitter-path graph (mirroring
`lora_matmul.cpp:37-152`'s six calls in order, naming the legacy scalar-multiply/
pairwise-add rows per Decision 1), and **net-delete** `describeLoraMatmul`
(`RowDispatchSelect.cpp:1962`) now that the materializer (Decision 4) consumes the
`RowGraph` instead. `lora_matmul.cpp`'s native body is not touched.
*Exit criteria*: `lora_matmul` moves off the 0-lane list; `describeLoraMatmul` is
net-deleted, not left dead or duplicated; native `lora_matmul`'s body and output are
unchanged (nothing under `libnd4j/include/ops/declarable/generic/**` is edited by P1).
*Tests*: per-op parity test (emitted lane output vs. native `lora_matmul` output, which
remains the permanent oracle, not a transitional one) plus the existing
`.kompile/coverage` regeneration.

**P2 — adjoint table + derived backward.**
Implement the per-primitive adjoint table (Decision 3), including the explicit-mirror
`RowGraph`s for `reshape`/`permute`/`transpose`/`pad` (same op, inverted/original-shape
args — no `_bp` row exists or is created for any of the four). Register the one legacy
row the inventory found missing — `sqrt` (dora's `transform(transform::Sqrt)`,
`dora_matmul.cpp:79`, has no KernelSpec row today, legacy or declarable) — as ordinary
table completion, not a new node kind. Derive backward for
`lora`/`loha`/`lokr`/`dora`/`matmul_bp`/`matmul_bp_bp`, and port the forward graphs of
`loha_matmul`/`lokr_matmul`/`dora_matmul`. **Net-delete** every ported `describe*`/
`describe*Backward` function and the recipe structs that existed only to carry their
hand-derived part layout between `RowDispatchSelect.cpp` and `DelegatedComposition.cpp`
(e.g. `LoraMatmulRecipe`, `MatmulContract.h:569`) in the same phase they are replaced.
None of this touches the native `lora`/`loha`/`lokr`/`dora`(`_bp`) bodies themselves.
*Exit criteria*: zero hand backward `describe*` formulas remain for this op set;
`lora`/`loha`/`lokr`/`dora`(`_bp`), `matmul_bp_bp` move off the 0-lane list; the recipe
structs are net-deleted, not left unused; the new `sqrt` row is registered, not stubbed.
*Tests*: parity against the unchanged native backward bodies, which remain the
permanent oracle (not a transitional, soon-to-be-deleted one), plus finite-difference
gradient-check tests as an independent oracle.

**P3 — convolution.**
Write the `conv2d_bp`/`conv1d_bp`/`depthwise_conv2d_bp`/`deconv2d_bp`/`sconv2d_bp`
backward `RowGraph`s as explicit mirrors of their native `_bp` helper's own call order
(Decision 6: `im2col`→`matmul`→`reduce_sum`→`matmul`→`col2im` for `conv2d_bp`,
analogous sequences for the rest), plus the `causal_conv1d`/`sconv2d`/`deconv` forward
decompositions, for the 13 CONVOLUTION 0-lane rows. Because every constituent primitive
already has a passing lane, this phase adds zero new primitives and zero new node
kinds — only the mirrored graphs. **Net-delete** `describeConvolutionFamily`
(`RowDispatchSelect.cpp:3322`) once its rows port.
*Exit criteria*: all 13 rows move off the 0-lane list; `describeConvolutionFamily` is
net-deleted, not left dead; `ConvolutionSchedule.cpp`'s reject branches (lines 101-108)
become "handled by the row-call materializer" instead of hard declines; the fused
forward fast path and every native convolution helper body are untouched.
*Tests*: parity against the unchanged native `helpers/cpu`/`helpers/cuda` convolution
ops (the permanent oracle) plus the existing convolution gradient-check suite.

**P4 — delegation translates the `RowGraph` as one subgraph per backend.**
Each delegation backend translates a composite's `RowGraph` as **one subgraph handed to
that backend's own graph/primitive machinery**, never as isolated per-node calls: an
OpenVINO backend hands the whole subgraph to OpenVINO's own graph-level fusion passes;
a oneDNN backend builds the subgraph's primitives through oneDNN's own primitive
dispatch, primitive cache, and post-op fusion exactly as it does for any other op today;
cuDNN, MIOpen, ACL, NNAPI, and Accelerate backends likewise hand the subgraph to their
own existing dispatch/fusion/cache layers rather than issuing one call per node and
losing that machinery. This is a translation of the `RowGraph`'s node list into each
backend's native subgraph representation, not a new per-node call convention.
**Net-delete** the matching `build*Composition` functions as each op's delegation path
is ported.
*Exit criteria*: `DelegatedComposition.cpp` shrinks to only the functions whose op has
no P1-P3 `RowGraph` equivalent yet, net of every deletion in this phase; every deleted
function's op keeps its existing delegation test green under the new per-backend
subgraph translation, with that backend's own fusion/cache/post-op machinery still
engaged (verified per backend, not assumed).
*Tests*: existing delegation-backend correctness tests, re-run unchanged, plus a check
per backend that its native fusion/cache path is still exercised (not bypassed by
per-node calls).

*Progress (2026-11-08): the LoRA family's eager-dispatch delegation path is done.*
`buildLoraMatmulComposition`/`buildLoraMatmulBackwardComposition`,
`buildLohaMatmulComposition`/`buildLohaMatmulBackwardComposition`,
`buildLokrMatmulComposition`/`buildLokrMatmulBackwardComposition`,
`buildDoraMatmulComposition`/`buildDoraMatmulBackwardComposition`, and
`buildMultiLoraMatmulComposition`/`buildMultiLoraMatmulBackwardComposition`
(`DelegatedComposition.cpp`, formerly ~1557-2996) are net-deleted, along with the
recipe structs that existed only to carry their hand-derived part layout
(`LoraMatmulRecipe`, `LoraMatmulBackwardRecipe`, `LohaMatmulRecipe`,
`LohaMatmulBackwardRecipe`, `LokrMatmulRecipe`, `LokrMatmulBackwardRecipe`,
`DoraMatmulBackwardRecipe`, `PeftWeightFeatures`, `MatmulContract.h`/`.cpp`). All 10
ops now register one shared generic builder, `buildRowGraphComposition`
(`DelegatedComposition.cpp`), bound per op to its own already-registered `RowGraph`
(`kLoraMatmulGraph`, `kLoraMatmulBackwardGraph`, `kLohaMatmulGraph`,
`kLohaMatmulBackwardGraph`, `kLokrMatmulGraph`, `kLokrMatmulBackwardGraph`,
`kDoraMatmulGraph`, `kDoraMatmulBackwardGraph`, `kMultiLoraMatmulGraph`,
`kMultiLoraMatmulBackwardGraph`, `impl/RowGraph.cpp`) via `walkRowGraph`
(`RowGraphWalk.h`) and a new `RowGraphCompositionPolicy`, the eager-dispatch
counterpart of the lane materializer's `describeRowGraph`
(`RowDispatchSelect.cpp`) over the identical graph data. This is the single-call
eager-dispatch delegation path (`DelegatedCompositionHelper`/`describedStep`), not
yet the per-backend native-subgraph translation (OpenVINO/oneDNN/cuDNN/etc. graph
handoff) this phase's main text describes; that translation remains open for this
op family and for every other P1-P3-ported row.
Remaining in `DelegatedComposition.cpp` for ops with a P1-P3 `RowGraph`: none for
this family (`matmul_bp_bp`, which also has a registered `RowGraph`
(`kMatmulBpBpGraph`), is out of scope for this pass and keeps its own hand
`buildMatmulBpBpComposition`).

**P5 — attention and LSTM (the `LOOP` node).**
Attention's softmax-over-heads and LSTM's time recurrence are not acyclic row-call
graphs without an explicit bounded-iteration construct, so this phase adds one new node
kind, `LOOP` (a `RowGraph` run a bound number of times with carried values), used only
here. Covers the remaining FUSED_ATTENTION/FUSED_LLM 0-lane rows
(`flash_attention(_bp)`, `grouped_query_attention(_bp)`,
`multi_head_dot_product_attention(_bp)`, `onnx_multi_head_attention`,
`distillation_kl_loss_grad`) and the LSTM family. **Net-delete**
`describeAttentionFamily` (`RowDispatchSelect.cpp:3379`) and
`buildDotProductAttentionComposition`/`buildMultiHeadAttentionComposition`/
`buildMultiHeadAttentionBackwardComposition`/`buildOnnxMultiHeadAttentionComposition`/
`buildDistillationKlLossGradComposition` as their rows port.
*Exit criteria*: each named row moves off the 0-lane list; `LOOP` is the only new node
kind introduced after P1; no new hand-written `describe*`/`build*Composition` function
is added for any of them, and every one this phase replaces is net-deleted, not left
dead.
*Tests*: per-op parity and gradient-check tests following the P1-P3 pattern, against
the unchanged native attention/LSTM bodies.

**End state.** A composite's emitter-path and delegation-path description is authored
exactly once, as its `RowGraph` registered next to its `KernelSpec` row — replacing the
`describe*` function, the `DelegatedComposition.cpp` builder, and the recipe struct
that each exist only to re-transcribe it today (three of the five hand transcriptions
the LoRA example in Context counts). Native's forward and backward bodies remain the
other two, exactly where they always were, in their own `CUSTOM_OP_IMPL` functions —
untouched by this ADR, because the `RowGraph` is read off those bodies once, not
generated from or into them.

## Consequences

- **Positive**: a composite op's emitter-path/delegation-path description is authored
  once, as a few-line `RowGraph` of existing row names — not transcribed by hand into a
  `describe*` function, a `build*Composition` recipe, and a recipe struct on top of the
  native body that remains the single source of truth. Lane and delegation parity with
  native hold **by construction**, because the `RowGraph`'s node order is read directly
  off native's own unchanged body, not designed independently and validated against it;
  native is never duplicated, rewritten, or raced against — it is the one thing nothing
  in this ADR touches. Net-deleting the 37 `describe*` functions, 24
  `build*Composition` functions, and their recipe structs over P1-P5 directly shrinks
  the files Appendix A inventories. Primitive derivatives (`sigmoid_bp` and peers) are
  unaffected — only composite derivatives stop being hand-derived, because they become
  reverse compositions of the finite per-primitive adjoint table (Decision 3).
- **Negative**: each `RowGraph`'s node order must be re-derived by hand, once, by
  reading the native body it mirrors (Decision 1) — this one-time transcription step is
  not eliminated, only moved from five places down to one, and it must be re-done (and
  re-reviewed) whenever the native body it mirrors changes. The `LOOP` node (P5) is new
  infrastructure with no present analog in `RowGraph` and needs its own capture/replay
  story under DSP before attention/LSTM port.
- **Risk**: a `RowGraph` that silently drifts out of step-order sync with the native
  body it mirrors (e.g. after an unrelated native bug fix reorders or changes that
  body) produces emitter/delegation output that no longer matches native, with nothing
  in the type system to catch it — a per-op correctness risk, not something a one-time
  check can stand as a permanent guarantee against. The per-op parity/gradient-check
  tests in every phase's exit criteria exist precisely to catch this before a
  `describe*`/`build*Composition` function is net-deleted, not after — deletion is
  gated on the parity test passing against the unchanged native reference, every phase.
- **Non-goal**: this ADR does not change which vendor/compiler backend lowers a
  primitive row's own lane program — a `RowGraph` node still gets *its own* row's
  existing Program and lane dispatch (ADR-0141 §1/§4 unchanged) — and does not change
  `ConvolutionSchedule`'s fused forward fast-path selection order (Decision 6), and does
  not change how or whether any native op executes. It only changes how a composite
  row's emitter-path/delegation-path program is represented and derived.

## Appendix A: `RowDispatchSelect.cpp` `describe*` inventory

File: `libnd4j/include/graph/kernelspec/impl/RowDispatchSelect.cpp`. "Verified" = body
read in full this round; "signature" = function signature and line confirmed by grep
this round, body not expanded (all are single-primitive or data-movement rows already
expressible under ADR-0141's existing per-row contract model, confirmed by name/category
against `KernelSpecOpTable.cpp` categories, and out of P1-P4 scope).

| Function | Line | Op(s) | Depth this round | In scope |
|---|---|---|---|---|
| `describeMap` | 368 | generic MAP rows | signature | out (already `MAP` token) |
| `describeLastAxisHalves` | 463 | last-axis split ops | signature | out (LAYOUT) |
| `describeBlockRearrange` | 611 | block rearrange ops | signature | out (LAYOUT) |
| `describeColorSpace` | 838 | color-space ops | signature | out (MAP) |
| `describeIdentityN` | 995 | `identity_n` | signature | out (LAYOUT) |
| `describeCropAndResize` | 1069 | `crop_and_resize` | signature | out (LAYOUT+MAP) |
| `describeCast` | 1221 | cast | signature | out (MAP) |
| `describeReduceFamily` | 1259 | REDUCTION rows | signature | out (REDUCE) |
| `describeNorm` | 1289 | NORMALIZATION rows | signature | P5 (batchnorm/lrn only) |
| `describeMatmulBackward` | 1501 | `matmul_bp` | **verified** | **P1** |
| `describeXwPlusBBackward` | 1614 | `xw_plus_b_bp` | **verified** | **P1** |
| `describeMatmulOperandList` | 1723 | `batched_gemm` | **verified** | P1 (operand-list node kind) |
| `describeLoraMatmul` | 1962 | `lora_matmul` | **verified** | **P1** |
| `describeLoraMatmulBackward` | 2049 | `lora_matmul_bp` | **verified** (comment+signature) | **P1/P2** |
| `describeLohaMatmul` | 2157 | `loha_matmul` | **verified** | **P1** |
| `describeLohaMatmulBackward` | 2285 | `loha_matmul_bp` | verified (comment) | **P1/P2** |
| `describeLokrMatmul` | 2436 | `lokr_matmul` | signature (same recipe family as Loha, per code comments) | **P1** |
| `describeLokrMatmulBackward` | 2565 | `lokr_matmul_bp` | signature (same recipe family) | **P1/P2** |
| `describeMatmulBpBp` | 2753 | `matmul_bp_bp` | **verified** | **P1** |
| `describeDoraMatmulBackward` | 2878 | `dora_matmul_bp` | **verified** | **P1/P2** |
| `describeMatmul` | 3164 | `matmul` | signature | P1 (trivial 1-node graph) |
| `describeConstantGeneration` | 3216 | CONSTANT_GENERATION rows | signature | out |
| `describeRandomRowLocal` | 3300 | RNG rows | signature | out |
| `describeConvolutionFamily` | 3322 | CONVOLUTION rows | **verified** | **P3** |
| `describeRope` | 3355 | ROPE rows | **verified** | P5 (`*_bp`/fused only) |
| `describeAttentionFamily` | 3379 | FUSED_ATTENTION rows | partial (signature+top) | P5 |
| `describeLayoutFamily` | 3419 | layout rows | signature | out |
| `describeScatterUpdate` | 3426 | scatter rows | signature | out |
| `describeScatterIndex` | 3443 | scatter-index rows | signature | out |
| `describeCompaction` | 3450 | compaction rows | signature | out |
| `describeUpdater` | 3457 | optimizer updaters | signature | out |
| `describeKvCacheUpdate` | 3505 | KV-cache rows | signature | out |
| `describeKvScatter` | 3532 | KV-cache rows | signature | out |
| `describeKvScatterDynamic` | 3571 | KV-cache rows | signature | out |
| `describePagedKvAppend` | 3620 | paged-KV rows | signature | out |
| `describeVisionEmbeddingMerge` | 3646 | VLM embedding merge | signature | out |
| `describeRuntimeState` | 3882 | runtime-state rows | signature | out |

`DelegatedComposition.cpp` `build*Composition` inventory (24 grep hits, 23 distinct
names — one name matched twice, confirmed benign declaration/definition split; all
signature-confirmed by grep this round; the 11 named in Context item 2 overlap the P1
op set 1:1 and carry the "same recipe" cross-reference comments in
`RowDispatchSelect.cpp`): `buildXwPlusBBackwardComposition`:350,
`buildReduceSqueezeComposition`:465, `buildReduceSumSqueezeComposition`:509,
`buildReduceMeanSqueezeComposition`:514, `buildReduceProdSqueezeComposition`:520,
`buildMergeAddComposition`:535, `buildDotProductAttentionComposition`:734,
`buildMultiHeadAttentionComposition`:861,
`buildMultiHeadAttentionBackwardComposition`:1005,
`buildOnnxMultiHeadAttentionComposition`:1235,
`buildDistillationKlLossGradComposition`:1387, `buildLoraMatmulComposition`:1557,
`buildLoraMatmulBackwardComposition`:1655, `buildLohaMatmulComposition`:1783,
`buildLohaMatmulBackwardComposition`:1861, `buildLokrMatmulComposition`:2009,
`buildLokrMatmulBackwardComposition`:2114, `buildDoraMatmulComposition`:2267,
`buildDoraMatmulBackwardComposition`:2363, `buildMultiLoraMatmulComposition`:2522,
`buildMultiLoraMatmulBackwardComposition`:2645, `buildMatmulBpBpComposition`:2859,
`buildGgmlQmatmulComposition`:3010.

## Appendix B: existing machinery to reuse

- `TensorOp` enum (`KernelTemplates.h:207-230`): `WIDEN, NARROW, FILL, BROADCAST,
  RESHAPE, HALVES, BELOW, SELECT, REDUCE, CHUNK, POSITIONS, LOOP, PRECEDES, CONTRACT,
  READ, OFFSET, TAKE, WHEN, PERMUTE, PREFIX, IOTA` — the **low-level** per-emitter-lane
  token vocabulary ADR-0141 §3/§4 already uses for single-row `MAP`/`REDUCE`/`CONTRACT`
  programs. This ADR's `RowGraph` (Decision 1) is a **distinct, higher** layer: its
  nodes *are* calls to other whole `KernelSpec` rows (each of which, individually,
  still lowers through this `TensorOp` tier inside its own emitter lane). The two must
  not be conflated: `RowGraph` composes whole rows; `TensorOp` is what one row's own
  program compiles to inside a kernel lane.
- `RowDispatch` staged-part fields (`RowDispatch.h:755-787`): `matmulParts` (`vector<
  RowDispatch>`), `matmulCombines` (`vector<MatmulScratchCombine>`),
  `matmulScratchElements` (`vector<LongType>`), `matmulSequence` (`vector<int>`). Already
  general enough to hold any part/combine sequence; Decision 4's materializer
  (`describeRowGraph`/`rowCallSlot`) drives these from a `RowGraph` walk instead of
  per-op hand pushes.
- `MatmulScratchCombine` (`RowDispatch.h:450-461`): `Op::{ADD, SCALE, MULTIPLY}` plus
  `left`/`right`/`rightScale`/`output`/count fields — already the complete combine
  vocabulary every inventoried op uses today. Decision 4 retires it as GEMM-composite
  rows port onto `RowGraph`, since a combine becomes an ordinary `add`/`multiply` row
  node rather than a hand enum call site.
- `stagedGemmPart` / `rebaseStagedGemmPart` (`RowDispatchSelect.cpp:1815`, `:1850`) and
  `stagedReducePart` / `rebaseStagedReducePart` (`:1886`, `:1936`): already the exact
  "materialize one sub-dispatch, then rebase its operands onto the parent row" pair
  Decision 4's materializer calls per `GEMM`/`REDUCE` node — no new primitive needed for
  those two node kinds.
- `matmulScratchOperand`, `matmulScratchEncode`, `matmulCombineScratchEncode`
  (`RowDispatch.h:425`, `:403`, `:415`): scratch-shape and scratch-ordinal addressing
  helpers, already generic across every inventoried op.
- `MatmulContract` (`MatmulContract.h:43`) and `ReduceContract` (`ReduceContract.h:484`):
  the existing per-primitive contract structs the `GEMM`/`REDUCE` graph nodes wrap
  unchanged.
- `convolutionColumnProgramOf` (`ConvolutionContract.cpp:618-626`) and its `reverse`
  flag: already the im2col/col2im adjoint pair Decision 3/4 need, as data, today.
- `ConvolutionSchedule::convolutionScheduleOf` (`ConvolutionSchedule.cpp:83-230`):
  unmodified; stays the forward fused fast path per Decision 4.
- **Derivative/adjoint support audit** (searched `graph/kernelspec` this round for
  `derivative|backward|grad`, case-insensitive, 91 files matched almost entirely on the
  substring "backward" inside comments documenting *_bp ops, or "grad" inside op names —
  not a derivative framework). The only derivative-*shaped* code found:
  `ScanStageHooks.h:347-358`'s two hard-coded `ExprGraph`s for `cumprod_bp`'s `MULTIPLY`/
  `DIVIDE` scan steps, and `DerivedDelegationHelper.cpp` (name is about *delegation*
  derivation — reusing another op's delegation eligibility — not gradient derivation;
  confirmed by reading its header comment block, lines 1-80). **No generic `MAP`/`ExprOp`
  derivative rule table exists anywhere in `graph/kernelspec`.** Decision 3's `MAP`
  adjoint rule is new work, not a generalization.
