# ADR 0158: NORM region for delegation backends

## Status

Proposed. Implemented: `NormRegion.h` / `impl/NormRegion.cpp`
(`libnd4j/include/graph/kernelspec/`) — the central `NORM/1` projection,
decoder and five mapping builders. Wired, verified in code on 2026-11-18:
`RowDispatch.cpp:1636` (`if (!projectNormRegion(d, result)) return result;`).
The earlier "not yet wired" line was stale.

Amended by ADR-0184 (2026-11-18, user ruling):
- A row is a composition over primitives, and the op-shaped `norm_kind` values are to be migrated onto primitives.
- On delegation lanes, a vendor softmax / layer_norm / batchnorm is an entry on that vendor's op list, translated
  directly. It does not use 0157 completions.

Extends ADR-0155 (Derived registration for delegation backends), whose
Section 9 ("No central region exists for softmax, layer_norm, l2_normalize,
batchnorm or lrn... stay fully hand-written") names NORM as exactly this
gap, in the same sentence as `ELEMENTWISE_BINARY/1`
(`ElementwiseBinaryRegion.h`, ADR-0156). Uses ADR-0157's completion registry
for the row-softmax, moment-gradient and constant-output fix-ups a vendor
NORM primitive cannot (yet, or ever) supply on its own.

## Context

`RowDispatch.h`'s `dispatchProgramMetadata` already projects `MATMUL`,
`SCAN`, `WINDOW`/`CONVOLUTION`, `REDUCE`, `MAP`, `FILL` and `SCALAR_FILL`
into central, vendor-neutral regions (`CONTRACT/1`, `PREFIX_SCAN/1`,
`POOL/1`/`CONVOLUTION/1`, `REDUCE/1`, `ELEMENTWISE/1`, `FILL/1`,
`SCALAR_FILL/1`). `RowProgramKind::NORM` has no case: every normalization row
falls through to the function's own `default:` and declines with "NORM has
no complete central API projection", even though `d.norm` (`NormContract`)
and `d.normProgram` (`NormProgram`) are already fully resolved by
`dispatchSlot`/`dispatchEager` by the time that happens — the facts a
`NORM/1` projection needs already exist on the `RowDispatch`; nothing new
needs deriving.

Meanwhile every vendor softmax/layer_norm/batchnorm file is hand-written and,
per ADR-0155's own research, disagrees with native in specific, measurable
ways (confirmed again directly for this change, file:line below):

- **cuDNN, MIOpen, ACL and Accelerate's softmax all lack the bounded-exp
  completion** (`RowSoftmaxTemplates.h` / `SoftmaxNumerics.h`'s own policy)
  and diverge from native on a non-finite row today — none of the four calls
  anything resembling `softmaxnumerics::rows`'s exceptional-row walk.
- **oneDNN's `log_softmax_bp` reads the dead third input.**
  `platform/mkldnn/log_softmax.cpp:110` and `:138` both call
  `INPUT_VARIABLE(2)` and pass that value (`softmaxOutput`) into the vendor
  call — but `NormContract.h:309-318`'s own doc states input 2 is wired only
  to match the op's 3-input layout and is "immediately overwritten", never
  actually read, by native's own `log_softmax_bp` (it recomputes
  `s = softmax(x)` itself). oneDNN reads it anyway.
- **MIOpen's `log_softmax_bp` does the same, more directly.**
  `platform/miopen/softmax.cpp:242` reads `INPUT_VARIABLE(2)` into
  `logSoftmaxOut`, which is then passed straight into `softmaxBpMIOpen(...)`
  at `:254` — the dead operand feeds the primitive's own math, not just an
  unused local.
- **oneDNN's `layer_norm.cpp` always computes the FUSED form.**
  `platform/mkldnn/layer_norm.cpp:101-102,127` builds one
  `dnnl::layer_normalization_forward` primitive and executes it
  unconditionally — oneDNN's own fused kernel computes
  `1/sqrt(v/n+eps)` as one internal operation
  (`LayerNormTemplates.h`'s `layerNormInvStd` shape: "sqrt rounds before the
  reciprocal", one rounding). Native's plain `layer_norm` row
  (`NormExpansion::LAYER_NORM`, this ADR's `LAYER_NORM_STORED`) instead
  rounds variance, epsilon-sum, and the root EACH to storage
  (`layerNormStoredStdev`/`layerNormStoredQuotient`, "each a storage value").
  The hand-written oneDNN file has no branch on which `NormExpansion` the row
  actually declares — it always runs the FUSED computation, so it disagrees
  with STORED whenever one is requested with a storage type narrow enough for
  the two to differ.
- **Accelerate returns `KERNEL_FAILURE` after admission has already
  passed**, in both `elementwise.cpp` and `select.cpp` — verified against the
  current tree: `platform/accelerate/elementwise.cpp:144` (softmax's own
  dimension resolution failing) and `:239` ("fall through to the generic
  implementation" path, i.e. a case `PLATFORM_CHECK` admitted but
  `PLATFORM_IMPL` cannot actually execute); `platform/accelerate/select.cpp`
  at `:154`, `:220` and `:296` (three separate `Status::KERNEL_FAILURE`
  returns, matching the task's own citation exactly). The task's own
  citation for `elementwise.cpp:309` does not match the current tree (which
  ends its `KERNEL_FAILURE` returns at `:239`); reported as a discrepancy —
  likely either a stale snapshot or a concurrent edit elsewhere in this same
  session — rather than silently repeated as fact.

None of these five are fixed by this change — they are hand-written vendor
files, explicitly out of this change's `SCOPE` (CREATE-only, no `platform/*`
edits). They are the concrete motivation for the central region: once a
vendor converts onto `NORM/1`, admission for a shape the central projection
declines (log_softmax_bp's dead input never reaches the vendor at all — see
Decision below) or a policy the vendor cannot complete
(`kRowSoftmaxBoundedPolicy` without CPU residency) simply never resolves,
instead of silently running wrong.

## Decision

### `NORM/1` is a pure projection — no parallel descriptor

`projectNormRegion(const RowDispatch&, DispatchProgramMetadata&)` reads ONLY
`d.norm` (`NormContract`), `d.normProgram` (`NormProgram`) and
`d.row->reduceBlock` (`ReduceBlockSpec`) — every fact already resolved by
`dispatchSlot`/`dispatchEager` before `dispatchProgramMetadata` is ever
called. It mirrors `ElementwiseBinaryRegion.cpp`'s
`projectElementwiseBinaryRegion` shape exactly: validate, classify, build
`result.semantic` / `result.inputs` / `result.outputs` /
`result.attributes`, return. The shared `compute_type` / `storage_type` /
`input_*` / `output_*` attribute tail (`RowDispatch.cpp`'s
`dispatchProgramMetadata`, after its `switch`) is appended automatically
after this function returns, exactly as `ElementwiseBinaryRegion.h`'s own doc
comment states for its region — `projectNormRegion` never duplicates it.

### `norm_kind`: derived, append-only, never guessed

`NormRegionKind` (`NormRegion.h`) has thirteen values: `SOFTMAX`,
`LOG_SOFTMAX`, `LAYER_NORM_STORED`, `LAYER_NORM_FUSED`, `RMS_NORM`,
`SKIP_RMS_NORM`, `BATCHNORM`, `SOFTMAX_BP`, `LOG_SOFTMAX_BP`, `LAYER_NORM_BP`,
`FUSED_LAYER_NORM_BP`, `RMS_NORM_BP`, `BATCHNORM_BP`. `classifyNormRegionKind`
derives it two ways, never a third:

- **Closed expansion** (`KernelSpec::normExpansion`): the seven
  `NormExpansion` enumerators map 1:1 (`LAYER_NORM`/`FUSED_LAYER_NORM` rename
  to `LAYER_NORM_STORED`/`LAYER_NORM_FUSED` to make the value_form distinction
  explicit at the kind level; the two `_BP` expansions keep their own names).
- **Authored row** (`KernelSpec::normAuthored.build != nullptr`): compares
  the function pointer against `NormContract.h`'s four named public builders
  — `softmaxBpProgram` (`:301`), `rmsNormBpProgram` (`:307`),
  `logSoftmaxBpProgram` (`:318`), `batchnormBpProgram` (`:330`), confirmed
  against their exact `KernelSpecOpTable.cpp` registration sites
  (`&softmaxBpProgram` / `&rmsNormBpProgram` / `&logSoftmaxBpProgram` /
  `&batchnormBpProgram`, each passed by address). Forward batchnorm's own
  `NormProgram` builder is an inline lambda at its own `KernelSpecOpTable.cpp`
  "batchnorm" row registration — it has no address to compare. It is
  distinguished as the only authored row with
  `normAuthored.suppliedMoments == true` and
  `normAuthored.storesParamGradients == false` (verified directly against
  every `.normAuthored(...)` call site in `KernelSpecOpTable.cpp`:
  batchnorm_bp is the only OTHER `suppliedMoments` row, and it always sets
  `storesParamGradients == true`).

Admission never calls `NormStageTemplates.h`'s `normParameterAxes`, which
`THROW_EXCEPTION`s on a parameter with no central coordinate map.
`normParameterHasCentralCoordinateMap` re-checks the identical condition
(rank-1 on one axis, or elementwise, or exactly input-shaped) and declines
instead — the only place in this change that could otherwise reach that
throw.

### `log_softmax_bp`'s dead input is structurally excluded, not merely unread

`NormContract.h:309-318`: `log_softmax_bp`'s authored program wires 2
parameters (`dataInput` 0 = `x`, actually read; param 0 = `gradO`, read;
param 1 = the dead `softmaxOut`, "ignoring the wired-but-dead third
operand... the op immediately overwrites") to match the native op's 3-input
layout, but only reads parameter 0. `projectNormRegion` reproduces this
exactly: for `kind == LOG_SOFTMAX_BP`, `result.inputs` includes `dataSrc`
and `params[0]` only — `params[1]` (the dead operand) is never referenced,
never wired into the region, and therefore never reachable by any vendor
mapping built from this projection. This is the structural fix for the two
measured defects above (oneDNN `log_softmax.cpp:110,138`; MIOpen
`softmax.cpp:242,254`) — once either vendor converts onto `normSoftmaxBpMapping`
instead of its own hand-written `INPUT_VARIABLE(2)` read, the dead operand
is unreachable by construction, not merely unused.

### Builders: five, matching the task's approved design exactly

`normSoftmaxMapping` / `normSoftmaxBpMapping` / `normRowMapping` /
`batchnormMapping` / `batchnormBpMapping` (signatures in `NormRegion.h`).
Each builds a declarative `ProgramApiMapping` the same way
`binaryElementwiseMapping`/`windowRegionMapping` do: a small `constraints`
set (the pattern match — `norm_kind` plus dtype plus, where relevant,
`softmax_policy`/`value_form`) and a `attributes` pass-through list naming
every other central attribute the executor/lane needs, copied through
unchanged by name.

### Numerics: approximate-transcendental, consistent with ADR-0155 §9 item 5

`normSoftmaxMapping` always sets `approximateTranscendental = true`: every
vendor softmax evaluates `sd_exp` a few ULPs from native's own libm, never
bit-exactly — the same permission oneDNN's `eltwise_exp`/`eltwise_logistic`
read today. `normSoftmaxBpMapping` sets it only for the log form:
`log_softmax_bp` recomputes `s = softmax(x)` itself (an `sd_exp` call);
plain `softmax_bp`'s math is pure multiply/add/sum over already-settled
values, no transcendental of its own. `normRowMapping`'s `approxRsqrt`
extends the same permission to a vendor's fused hardware rsqrt (when it has
one) instead of a separate sqrt-then-reciprocal — declared per call site,
never assumed. This is consistent with ADR-0155 §9 item 5's own framing:
the approximate-transcendental permission is read once, at resolution,
never inside a vendor statement, and a mapping that needs it says so
explicitly rather than the completion registry (ADR-0157) silently
tolerating it.

### Fail-closed softmax completion gate

`normSoftmaxMapping` calls `delegationCompletionMissingForApi(policy, api)`
(ADR-0157) and clears its own `mapping.semantic` when true — an empty
semantic can never match `dispatchProgramMetadata`'s non-empty `"NORM/1"`,
so `resolveProgramRegionMapping` simply never selects this entry, and the row
stays `NATIVE`. This is the mechanism, not a comment: a cuDNN/MIOpen/MPS
softmax mapping (device-resident operands, no completion registered for them
yet) is unreachable by construction until the CUDA completion kernel
(ADR-0157's declared follow-up) exists, rather than resolving and silently
serving a wrong non-finite row.

### Known scoping gap: batchnorm's variable parameter arity

`batchnormMapping`/`batchnormBpMapping`'s fixed signatures (`paramStorage`,
and `fullMomentGradient` for the backward form) have no way to encode that
batchnorm's own parameter count varies 2–4 (mean, variance, optional gamma,
optional beta) depending on the op's own `applyScale`/`applyOffset` iArgs —
a `ProgramApiMapping.operands` list is built once, statically, at
registration, independent of any one call. Both builders set
`operands = {0}` / `results = {0}` (the data operand and output 0 only, the
always-present part). A real vendor conversion needs either a richer
per-combination table (mirroring `WindowRegionTuple`'s own explicit
`inputs`/`outputs` count field for convolution's optional bias) or an
extension to `ProgramApiMapping` this change does not attempt. Reported here
deliberately rather than silently wired to look complete — ADR-0157 records
the matching gap on `completeBatchnormMomentGradient`'s own operand
assumption (gamma-less only).

## Exact hunk for the parent to apply (not applied here — `RowDispatch.cpp`
has other agents' concurrent edits in flight)

`RowDispatch.cpp`, add `#include <graph/kernelspec/NormRegion.h>` next to its
other kernelspec includes (after `#include <graph/kernelspec/NumericsPermission.h>`),
then in `dispatchProgramMetadata`'s `switch (d.kind)`, immediately before the
`default:` case (currently right after the `RowProgramKind::SCALAR_FILL`
case, line ~596):

```cpp
    case RowProgramKind::NORM: {
      if (!projectNormRegion(d, result)) return result;
      break;
    }
```

No other change to that file is needed: the shared `compute_type`/
`storage_type`/`input_*`/`output_*` tail after the `switch` already applies
to whatever `result.inputs`/`result.outputs` `projectNormRegion` filled in.

## Consequences

- A vendor NORM primitive gets derived admission the moment it registers a
  `normSoftmaxMapping`/`normRowMapping`/`batchnormMapping`/
  `batchnormBpMapping` entry — no new file, no re-derivation of axes,
  parameters or epsilon (every one of those already lived on
  `NormContract`/`NormProgram`; this projection only reads them).
- `log_softmax_bp`'s dead third operand becomes unreachable by construction
  for any vendor that converts onto `normSoftmaxBpMapping`, closing the
  oneDNN and MIOpen defects above at the admission layer rather than by
  patching each vendor file individually.
- Cost: `batchnorm`/`batchnorm_bp`'s variable parameter arity is not solved,
  only exposed at the projection layer (`result.inputs` correctly lists every
  parameter the row actually has) and left unsolved at the mapping layer
  (`operands = {0}` only) — a real conversion attempt will need to extend
  `batchnormMapping`/`batchnormBpMapping` or `ProgramApiMapping` itself.
- Migration order, once `RowDispatch.cpp`'s one-line hook lands: oneDNN
  `softmax.cpp`/`log_softmax.cpp` onto `normSoftmaxMapping`/
  `normSoftmaxBpMapping` first (closes two of the five defects above
  directly); oneDNN `layer_norm.cpp` onto `normRowMapping` with an explicit
  `NormRegionKind` per call site (closes the FUSED-vs-STORED defect by
  construction — the mapping's `value_form` constraint would simply decline
  to match a STORED row the hand file currently runs FUSED math for); MIOpen
  softmax next (same shape as oneDNN, once ADR-0157's completion registry
  grows a device-resident entry or MIOpen's own operands are proven
  CPU-staged); ACL and Accelerate softmax last (both are already
  host-resident, so `delegationCompletionMissingForApi` would admit them
  today); `batchnorm`/`batchnorm_bp` only after the variable-arity gap above
  is resolved.
