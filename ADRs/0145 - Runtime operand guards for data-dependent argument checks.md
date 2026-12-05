# ADR 0145: Runtime operand guards for data-dependent argument checks

## Status

Proposed. Implementation complete in the files listed below. This agent does
not build or run tests — see **Tests** for the exact commands the
coordinating build/test agent must run before this ADR can move to Accepted.

**2026-10-24 amendment.** Vulkan's `buildReduceBp` and `buildReduceNorm1Bp` no longer exist.
That retires the reduction-gradient sections below: `lowerGeneralReduceBpCheck`,
`lowerGeneralReduceBp`, and stages 22, 30 and 31. reduce_sum_bp, reduce_mean_bp and
reduce_norm1_bp are KernelSpec MAPs whose gradO alignment is
`KernelOperandAlignment::REDUCED_AXES` (ADR-0141, "reduction gradients place gradO by one
alignment rule").

A tensor-valued axes operand now declines on every compiled lane until the shared contract
can address an operand from loaded data. Native runs it.

## Context

`matrix_band_part`
(`libnd4j/include/ops/declarable/generic/linalg/matrix_band_part.cpp`) keeps
diagonals `[-lower, upper]` of an input's last two dimensions and zeroes the
rest. It has two distinct wirings:

- **Static form** — 1 input + 2 iArgs. Both bounds are plain compile-time
  integers; `REQUIRE_TRUE` validates them once, at graph-construction time,
  against the input's own trailing extents (rows for lower, columns for
  upper).
- **Tensor-bound form** — 3 inputs (`x`, a scalar lower-bound tensor, a
  scalar upper-bound tensor of any integer type, read via `e<LongType>(0)`).
  The same `REQUIRE_TRUE` checks run, but against a **runtime VALUE** that is
  not known until the bound tensor is actually read — a legality check that
  depends on an operand's value, not merely its shape or dtype. The exact
  text (checked lower before upper):

  ```
  matrix_band_part: lower diagonal count %lld should be negative (keep all) or at most %lld.
  matrix_band_part: upper diagonal count %lld should be negative (keep all) or at most %lld.
  ```

  TF parity (2026-11-26): a non-negative bound may equal its extent (num_lower <= rows, num_upper <= cols, TF's
  MatrixBandPart rule) and then keeps that whole side, as a negative bound does. The guards keep their exclusive
  `value < limit` form with limit = extent + 1. Bound tensors of every integer dtype are read through
  `integerScalarAsLong` (helpers/IntegerScalar.h): a UINT64 above the signed range saturates and is refused, never
  wrapped to a negative "keep all". On CUDA the native kernel reads the bound tensors on every launch and records a
  refused one (KERNEL_STATUS_MATRIX_BAND_LOWER / _UPPER) instead of a host readback.

`LayoutExpansion::BAND_MASK` (`kernelspec::LayoutContract`,
`libnd4j/include/graph/kernelspec/LayoutContract.{h,cpp}`) already unified
`triu`/`triu_bp`/`matrix_band_part`'s *static* form behind one shared
predicate, `kernelspec::bandLayoutKeep` /
`kernelspec::triangularLayoutKeep` (`LayoutIndexTemplates.h`), so every lane
that lowers a static-bound band reads the same equation instead of
re-deriving it. Before this ADR:

- `hasSingleSourceLayoutProgram`'s `BAND_MASK` branch
  (`LayoutContract.cpp`) admitted only `triu`/`triu_bp`, rejecting
  `matrix_band_part` outright — even its already-validated static form —
  so Triton's `isTritonMappable` (which gates through this predicate) never
  saw it.
- The tensor-bound form's decode branch in `LayoutContract.cpp` wired the
  two bound operands into `dataSrcs` but had no way to describe *the check
  itself*: there was no backend-neutral representation of "this operand's
  value must satisfy a bound, and here is the exact message if it doesn't."
  Any lane wanting to admit the tensor-bound form would have had to
  re-derive matrix_band_part.cpp's own `REQUIRE_TRUE` text by hand — exactly
  the kind of per-lane duplication `LayoutContract` exists to prevent.
- Vulkan's `VulkanSegmentRecorder::buildMatrixBandPart()` already had a
  working device-side status-word mechanism (`plan.statusChecks`,
  `ReplayStatusCheck{scratchIndex, prefix, suffix, elementBytes}`,
  `checkReplayStatus`) for raising this exact text without a sync read —
  but it built the prefix/suffix strings locally, independent of
  `LayoutContract`.
- `VulkanOpLowerings.cpp`'s `lowerGeneralMatrixBandPart` computed the
  two-sided keep equation with its own inline `inBand` lambda, duplicating
  (correctly, but separately) the same logic `kernelspec::bandLayoutKeep`
  already expresses once.

This generalizes beyond `matrix_band_part`: any op whose static form is
fully validated at decode time, but whose tensor-operand form carries a
legality check on the operand's *value*, needs the same kind of
backend-neutral description and an explicit, documented per-lane surfacing
point — because "read this value and branch on it" is exactly the class of
operation that is unsafe inside CUDA graph capture/replay unless a lane has
already built a non-sync mechanism for it (as Vulkan had).

## Decision

### `LayoutRuntimeGuard`

A new, backend-neutral struct in `LayoutContract.h`:

```cpp
struct LayoutRuntimeGuard {
  int dataInput = -1;      // index into LayoutContract::dataSrcs
  LongType limit = 0;      // the matching extent (rows for lower, columns for upper)
  std::string messagePrefix;
  std::string messageSuffix;
};
std::string layoutRuntimeGuardMessage(const LayoutRuntimeGuard& guard, LongType value);
```

A guard's semantics: the operand at `dataSrcs[dataInput]` must satisfy
`value < 0 || value < limit`; `layoutRuntimeGuardMessage` assembles
`messagePrefix + value + messageSuffix`, reproducing matrix_band_part.cpp's
own text byte-for-byte once the `%lld` placeholders are substituted.
`LayoutContract::runtimeGuards` is a `std::vector<LayoutRuntimeGuard>`,
populated only by `matrix_band_part`'s tensor-bound decode branch in
`LayoutContract.cpp` — two guards, lower pushed before upper, matching the
native check order exactly. Every other invocation (every other op, and
matrix_band_part's own static form, whose bounds are already validated by
the existing `bandLower`/`bandUpper` `reject()` checks at decode time) has
an empty `runtimeGuards`.

A guard never fires until its `dataInput` operand has actually been read.
Lanes that cannot read that operand without an unsafe host readback must
decline the invocation outright (stay unreached via the admission
predicate below) rather than skip the guard — skipping would silently admit
an unvalidated bound.

### Admission: shape-only authority for both forms, source-type authority one layer up

`hasSingleSourceLayoutProgram`'s `BAND_MASK` branch reads:

```cpp
if (expansion == LayoutExpansion::BAND_MASK)
  return name == "triu" || name == "triu_bp" ||
         (name == "matrix_band_part" && (wiredInputs == 1 || wiredInputs == 3));
```

`matrix_band_part`'s static form (`wiredInputs == 1`, bounds baked as iArgs)
is admitted unconditionally, the same way `triu`'s own diagonal iArg is. The
tensor-bound form (`wiredInputs == 3`) is ALSO admitted here unconditionally
— this predicate is shape-only authority (arity in, bool out) and does not
see per-input source types, so it cannot by itself distinguish a
frozen-constant or external-input-sourced bound (host-readable without a
sync) from one produced on-device by an upstream op (not readable sync-free
by any lane). That distinction is made one layer up, in each lane's own
admission path, where the per-input source-type metadata
(`slot.wiring.inputSourceTypes`, populated at plan-compile time independent
of live `execute()` data) is actually available — see **Triton: admitting
the tensor-bound form via source-type-gated host checks** below for the
lane that needs it. CPU-MLIR's own admission path does not route through
this predicate at all (it gates on `metaLayoutExpansion != NONE`
independently and has no capture/replay constraint to protect), so it is
unaffected by this change and reaches the tensor-bound form through its own,
separate mechanism (below).

### CPU-MLIR: a host pre-check, strictly before the compiled call

`checkLayoutRuntimeGuardsOnHost(contract, outputSlots, totalOutputSlots, externalInputs, numExternalInputs)`
(`LayoutContract.cpp`) walks `contract.runtimeGuards`, resolves each
guarded operand via the pre-existing file-local `resolvePlanArray` helper,
reads it with `e<LongType>(0)`, and returns the first failing guard's exact
message (empty string if every guard passes).
`MlirCpuGraphBackend::executeSegment` (`MlirCpuGraphBackend.cpp`) calls this
once per `BAND_MASK` row in the segment, immediately after argument binding
and strictly before invoking the compiled kernel:

```cpp
for (int slotIdx = startSlot; slotIdx <= endSlot; ++slotIdx) {
  const kernelspec::KernelSpec* row = kernelspec::metaOpRow(slots[slotIdx]);
  if (row == nullptr || kernelspec::metaLayoutExpansion(row) != kernelspec::LayoutExpansion::BAND_MASK) continue;
  const auto layout = kernelspec::describeLayoutContract(slots, slotIdx, bindings->totalSlots, outputSlots,
                                                          totalOutputSlots, externalInputs, numExternalInputs);
  if (!layout.supported() || layout.runtimeGuards.empty()) continue;
  const std::string violation = kernelspec::checkLayoutRuntimeGuardsOnHost(
      layout, outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
  if (!violation.empty()) return fail(violation, Status::BAD_PARAMS);
}
```

CPU has no host/device separation and no capture/replay constraint, so a
plain host pre-check is both sufficient and the simplest correct surfacing
point. `fail(violation, Status::BAD_PARAMS)` raises the exact native text
through the same error-context path every other CPU-MLIR segment failure
uses, with the guard-rejection status described under "Plan error path"
below; the compiled kernel is never invoked, so the output slot is never written —
exactly like native matrix_band_part.cpp raising before any write. This
check costs nothing for the other eleven `BAND_MASK`-unrelated expansions
and for matrix_band_part's own static form (`runtimeGuards` empty, loop body
never executes the resolve/read).

### Triton: admitting the static form through the shared equation

`TritonIRBuilder.cpp`'s `isTritonMappable` (both the `NDArray**` and the
`NativeSlot`-only overloads) now admits `matrix_band_part` alongside
`triu`/`triu_bp`. The static form (`wiredInputs == 1`) always reaches the
final `hasSingleSourceLayoutProgram` return below unconditionally. The
tensor-bound form's own admission is a separate, source-type-gated check —
see the next subsection.

`emitLayoutStorageProgram` (`TritonIRBuilder_module.cpp`) previously only
reached `kernelspec::triangularLayoutKeep` for `BAND_MASK` (`c.triangular`
true, `triu`/`triu_bp`'s only shape); the two-sided, non-triangular branch
(`c.triangular` false — matrix_band_part's own shape) was unreachable before
this change, since nothing was ever admitted into it. Reaching it now needs
more primitives than the triangular path's local `IndexLane` had, so
`less`, `lessEqual`, `logicalOr`, and `logicalAnd` were added to that
`IndexLane`, and the branch now reads:

```cpp
keep = c.triangular ? kernelspec::triangularLayoutKeep(row, col, c.bandLower, lane)
    : kernelspec::bandLayoutKeep(row, col, lane.constant(c.bandLower), lane.constant(c.bandUpper), lane);
```

`c.bandLower`/`c.bandUpper` are the already-validated, baked static bounds
(`c.bandLowerInput`/`c.bandUpperInput` are `-1` by construction for every
row reachable here), splatted as constants the same way `REVERSE`'s axes or
`ROLL`'s shifts are for their own static forms. The equation itself is never
re-derived in this file — only index primitives are supplied, matching the
constraint that lane emitters must derive from the shared
`KernelSpec`/`LayoutContract` description.

### Vulkan: status-word text and the keep-equation both come from the shared description

`VulkanSegmentRecorder::buildMatrixBandPart()` (`VulkanSegmentRecorder.cpp`)
now calls `kernelspec::describeBoundLayoutContract(slot_, inputs_, numIn_, outputs_, numOut_)`
for both forms. For the static form, `layout.supported()`/`layout.reason`
replace the method's own hand-written geometry/bound messages (`reject()`
sets `c.reason` with no extra wrapping, so the text is byte-identical to
before). **The sentence that used to follow here described the
tensor-bound form being routed through a `plan.statusChecks.push_back(...)`
device status-word check — that design is superseded by Task #252; see
"Vulkan: closing the tensor-bound status-word gap with source-type-gated
host checks" below.** `buildMatrixBandPart()` no longer registers a
`plan.statusChecks` entry for either bound operand of the tensor-bound
form; `layout.runtimeGuards[0]`/`[1]`'s `messagePrefix`/`messageSuffix` now
feed `kernelspec::layoutRuntimeGuardMessage` directly, on the host, at the
same three source-type-gated points Triton uses for its own tensor-bound
form below.

`VulkanOpLowerings.cpp`'s `lowerGeneralMatrixBandPart` previously computed
`keep` with a local `inBand` lambda duplicating the band equation. It is
replaced by a new file-local helper, `emitBandLayoutKeep`, whose `IndexLane`
supplies only structural primitives (constant, index-space subtract with a
cast to the bound's own integer width, less/lessEqual/or/and) and delegates
the equation itself to `kernelspec::bandLayoutKeep`:

```cpp
mlir::Value keep = emitBandLayoutKeep(q, p, wide, row, column, lower, upper);
```

`VulkanKernelEmitterCatalog.cpp`'s existing registration for
`matrix_band_part` (`eitherArguments(exactArguments(1, 1, 0, 2, 0), exactArguments(3, 1, 0, 0, 0))`)
needed no change: arity and capability requirements are unchanged by this
refactor, only the internal sourcing of the equation and the check text.

## Why this is safe

- **No relaxation of capturability.** The tensor-bound form is admitted into
  Triton only for a frozen-constant or external-input-sourced bound, both
  validated host-side at points structurally guaranteed to sit outside
  active capture/replay (compile time, and arg-table refresh time, which
  runs before the fast-replay path and never during it). A bound produced
  on-device by an upstream op is declined at admission, never reaching a
  compiled segment at all -- see the Triton tensor-bound subsection below.
  CPU-MLIR has no capture/replay concept. **Correction (Task #252):**
  Vulkan's tensor-bound form no longer uses a device status-word readback
  at all; it uses the same source-type-gated host-check split as Triton --
  see "Vulkan: closing the tensor-bound status-word gap with
  source-type-gated host checks" below. The device status-word mechanism
  itself was never sync-free (see the next bullet's correction); Task #252
  has since removed it entirely — `ReplayStatusCheck`, `registerReplayStatus`,
  `hasReplayStatusChecks`, `checkReplayStatus`, and `lastReplayStatusFailure`
  no longer exist, and `plan.statusChecks` is gone. The three ops that used
  to register status checks (scatter's `checkIndices`, `buildReduceBp`'s
  geometry mask, `buildPolygamma`'s domain check) are each converted to
  their own sync-free design — see "Vulkan: closing the tensor-bound
  status-word gap" below for the final state of all three.
- **No sync CUDA APIs introduced** by the host-check design itself. CPU-MLIR's
  guard check is a host-side read of a host-resident `NDArray` already bound
  into the segment's argument table — no device read, no stream
  synchronization. Triton's own two check points (`compileSegment`,
  `refreshArgTablesForReplay`) read the same kind of already-host-current
  buffer the caller already supplied for an unrelated reason (compiling the
  segment; refreshing its arg table) — no new synchronizing CUDA API is
  added anywhere, and no `tl_dsp*` stream is touched by either check.
  **Correction (Task #252):** the sentence that used to close this bullet —
  "Vulkan's status words are the pre-existing non-sync mechanism; nothing
  here adds a blocking readback anywhere" — was false: Vulkan's device
  status-word mechanism (`VulkanSegmentRecorder::checkReplayStatus`) used to
  perform a real D2H copy followed by a blocking `stream->synchronize()` on
  every replay of a segment with a registered status check, which is
  exactly the kind of replay-path sync this ADR exists to avoid. Task #252
  removed `matrix_band_part`'s use of that mechanism in favor of the
  zero-sync host-check split described below, then removed the mechanism
  itself (`registerReplayStatus`/`checkReplayStatus`/
  `hasReplayStatusChecks`/`ReplayStatusCheck`/`lastReplayStatusFailure`/
  `plan.statusChecks`) once scatter, `buildReduceBp`, and `buildPolygamma`
  no longer needed it either (see below). No Vulkan replay path performs a
  blocking synchronize for any of these four ops anymore.
- **No per-lane re-derivation of the band equation.** Triton's and Vulkan's
  keep computations both now call `kernelspec::bandLayoutKeep` directly;
  neither file contains its own copy of the equation after this change.
- **A guard never fires until its operand is read**, and a lane that cannot
  read it safely is never offered the invocation in the first place — the
  admission predicate and the guard are two independent, both-must-pass
  gates, not a single point that could be bypassed.
- **No fallback.** A failing guard raises immediately (`fail(violation,
  Status::BAD_PARAMS)` on CPU-MLIR, the binding-refresh raise on Vulkan); it
  never silently skips the check, never substitutes a default bound, and
  never routes around the compiled lane back to native.
- **Fails closed.** The compiled kernel is invoked only after every guard in
  `contract.runtimeGuards` has passed; a rejected call never writes its
  output slot, exactly like native matrix_band_part.cpp raising before any
  write.
- **Plan error path.** Every per-call host guard (CPU-MLIR, MLX, OpenVINO,
  Triton's `refreshArgTablesForReplay`, Vulkan's
  `refreshExternalInputBindings`) reports its rejection as
  `Status::BAD_PARAMS`, not `KERNEL_FAILURE`, carrying native's message
  through the error context. `NativeDynamicShapePlan::execute()` passivates
  a plan after a failed call to reclaim the intermediates it holds, which
  resets every segment's compiled state and demotes the plan to
  `SLOT_BY_SLOT`. A REPLAY-phase `BAD_PARAMS` is exempt: it rejects the
  call's operand values before the artifact runs, so the segment stays
  compiled and the next valid call replays it. REPLAY bounds the signal,
  because the only other DSP source of `BAD_PARAMS` is
  `DeclarableOp::validateArguments`' slot-structure check, which a plan
  cannot first fail after every segment has executed. Every other failure,
  including a genuine replay fault, is still reclaimed.

## Triton: admitting the tensor-bound form via source-type-gated host checks

The blocker this section originally reported — no non-sync, host-readable
completion signal exists for a Triton-compiled segment's execution, so a
bound's *value* can never be read safely once that segment is replaying —
is real for exactly one of the tensor-bound form's three possible operand
sources, not all three. `NativeDynamicShapePlan.h`'s `NativeSourceType`
(`SOURCE_CONSTANT`, `SOURCE_VARIABLE`, `SOURCE_PLACEHOLDER`,
`SOURCE_OP_OUTPUT`) is already populated per wired input, at plan-compile
time, independent of live `execute()` data (`slot.wiring.inputSourceTypes`,
mirroring Java's `DynamicShapeSlot.java`). That metadata splits the problem
into three cases:

- **(i) Frozen constant** (`SOURCE_CONSTANT`). The value can never change
  for the plan's life, so it is host-readable exactly once, strictly before
  the plan's first capture, with no risk of ever reading a stale or
  in-flight value: `TritonGraphBackend_compile.cu`'s `compileSegment`
  receives the live, host-accessible `outputSlots`/`externalInputs` tables
  for this exact purpose and runs once per `shapeKey`, before capture.
- **(ii) External input** (`SOURCE_PLACEHOLDER`/`SOURCE_VARIABLE`). The
  value can legitimately change between calls, the same way the ext-input
  staleness machinery already treats pointer/object identity changes
  (`DspExtInputStalenessTest`). `TritonGraphBackend_kernel.cu`'s
  `refreshArgTablesForReplay` already runs on every arg-table refresh
  (gated by `seg.exec.needsArgRefresh()`, never on the fast-replay path)
  with this call's own freshly-supplied, host-current `externalInputs`; it
  is the structurally correct point to re-validate the bound every time it
  might have changed, and to never validate it on the fast-replay path
  where no refresh happens at all.
- **(iii) Device-produced** (`SOURCE_OP_OUTPUT`, or an unresolved source
  type). No lane can read this host-side without a sync — native's own
  `REQUIRE_TRUE` reads it with `e<LongType>(0)`, which assumes a host-
  resident, host-current buffer that a device-produced value is neither.
  This case is declined at admission instead: `TritonIRBuilder.cpp`'s
  `isTritonMappable` (both overloads) checks each bound operand's
  `inputSourceTypes` entry and returns `false` before
  `hasSingleSourceLayoutProgram` is ever consulted, so the row never
  reaches `compileSegment` at all. The op executes natively for this one
  row, exactly as native CUDA does today; the rest of the graph may still
  compile under Triton.

Concretely:

- `kernelspec::describeLayoutContract` already decodes the tensor-bound
  form's `runtimeGuards` (lower before upper, matching native's own check
  order) independent of source type — this ADR's CPU-MLIR and Vulkan work
  already relies on it.
- `TritonGraphBackend_compile.cu`'s `compileSegment` walks every
  `matrix_band_part` (`wiredInputs == 3`) row in the segment being
  compiled, splits `describeLayoutContract(...).runtimeGuards` by each
  guard's own operand's source type (constant vs. everything else — case
  (iii) never reaches this function, having already been declined at
  admission), runs `kernelspec::checkLayoutRuntimeGuardsOnHost` once on the
  constant-sourced subset (`THROW_EXCEPTION` on violation, matching this
  file's own existing hard-failure idiom), and caches the external-input-
  sourced subset on the new `CompiledSegment::bandBoundGuardContracts`
  field (`TritonGraphBackend.h`) for case (ii)'s later re-checks — itself
  also checked once right now, for this first value.
- `TritonGraphBackend_kernel.cu`'s `refreshArgTablesForReplay` re-runs
  `kernelspec::checkLayoutRuntimeGuardsOnHost` against every cached
  `bandBoundGuardContracts` entry on every refresh, immediately after the
  function's existing single-resolution invariant check. A violation fails
  that refresh closed (`LaunchContext::defaultContext()->errorReference()`
  + `Status::BAD_PARAMS`, the error-reference idiom this function already
  uses, with the guard-rejection status from "Plan error path" above)
  instead of throwing a C++ exception across this function's
  `Status`-returning boundary.
- All of this is plain host-side state — a `std::vector<kernelspec::
  LayoutContract>` on `CompiledSegment`, no device pointers, no capture-
  ownership flag, placed before `#ifdef SD_CUDA` in the header — so it
  compiles and behaves identically on HIP/Intel Triton, not just CUDA.

This supersedes an earlier, abandoned design sketch that proposed a
Vulkan-style device-resident status word for Triton (`plan.statusChecks`-
equivalent read back post-execution, non-blocking); a stray comment
referencing it (`cachedGuardStatusDevice`) lingered in
`hasSingleSourceLayoutProgram` and has been corrected. No such mechanism
exists anywhere in the final design — every check here is a plain,
zero-sync host read at a point already structurally guaranteed to be
outside capture/replay, which is simpler and needed no new kernel-emission
primitive.

**Residual**: case (iii) is a real, permanent gap, not a temporary one —
a device-produced bound can never be read sync-free by any lane, so Triton
will always decline it and native will always run that one op. This is the
correct trade-off (declining one op's admission, not a whole segment, and
never silently skipping the guard), not a performance regression to chase.

## Vulkan: closing the tensor-bound status-word gap with source-type-gated host checks

Before Task #252, `VulkanSegmentRecorder::buildMatrixBandPart()` routed both
tensor-bound operands through `plan.statusChecks.push_back(...)`, and every
replay of a segment with any registered status check called
`VulkanSegmentRecorder::checkReplayStatus()`, which performs a real D2H copy
followed by a blocking `stream->synchronize()` — a synchronizing API on a
replay path, exactly what this ADR exists to eliminate. (This is also what
the "Vulkan: status-word text and the keep-equation both come from the
shared description" subsection above described, before this section
superseded it for the tensor-bound form.)

Task #252 replaces that, for `matrix_band_part` only, with the identical
three-case `inputSourceTypes` split Triton uses:

- **(i) Frozen constant** (`SOURCE_CONSTANT`). Validated once, host-side,
  inside `buildMatrixBandPart()` itself at record time, reusing
  `layout.runtimeGuards` (already decoded by
  `kernelspec::describeBoundLayoutContract`) and
  `kernelspec::layoutRuntimeGuardMessage` for native's exact error text.
  The value is baked into the plan and never re-checked.
- **(ii) External input** (`SOURCE_VARIABLE`/`SOURCE_PLACEHOLDER`).
  Validated at record time for this call, and the matching
  `kernelspec::LayoutContract` is appended to `plan.hostRuntimeGuards`,
  which `recordGeneralOpStages` copies onto
  `VulkanSegmentRecorder::bandBoundGuardContracts_`.
  `VulkanSegmentRecorder::refreshExternalInputBindings` — the Vulkan analog
  of Triton's `refreshArgTablesForReplay`, and the only production call
  site is `graph/vulkan/NativeDynamicShapePlan.cpp:1081`, immediately
  before `prepareReplayInputs` — re-runs
  `kernelspec::checkLayoutRuntimeGuardsOnHost` against every cached
  contract on every call. A violation fails the refresh by returning
  `false` and setting a new `lastHostGuardFailure_` field, which the
  `NativeDynamicShapePlan.cpp` call site raises via
  `vulkanPlanFailure(handle->getRecorder()->lastHostGuardFailure())` —
  deliberately not routed through `prepareReplayInputs`'s existing
  `lastPrepareReplayInputsFailureReason_`/`"vulkan_replay_inputs_stale: "`
  framing, which would mislabel a bound-rejection as a staleness fault and
  break byte-for-byte parity with native's error text.
- **(iii) Device-produced** (`SOURCE_OP_OUTPUT`, or an unresolved source
  type). Declined inside `buildMatrixBandPart()` itself via its existing
  `fail(...)` helper. Because Vulkan's admission check
  (`vulkanGeneralOpAdmitted`) constructs a fresh `VulkanGeneralPlanner` and
  calls the exact same `build()`/`buildMatrixBandPart()` code path purely
  as a dry run, this `fail()` call achieves per-slot admission decline for
  free — unlike Triton, Vulkan needed no separate admission-time check
  mirroring `isTritonMappable`'s explicit `inputSourceTypes` test.

`refreshExternalInputBindings`'s signature changed from `void` to `bool` to
surface case (ii)'s failure. Besides the `NativeDynamicShapePlan.cpp` site
above, exactly one other caller exists:
`ops/declarable/helpers/vulkan/token_sample.cpp`'s fixed-function
token-sampler replay path, which previously discarded the `void` return and
now checks the `bool` and throws on failure too. That recorder only ever
records token-sampler stages, never a general op, so
`bandBoundGuardContracts_` is always empty there and this call cannot fail
today; the change closes a latent gap rather than leaving a silently-ignored
return value for a future reuse of that code path to trip over.

**Follow-up (Task #252, completed).** The device status-word mechanism
itself (`ReplayStatusCheck`/`registerReplayStatus`/`hasReplayStatusChecks`/
`checkReplayStatus`/`lastReplayStatusFailure`/`plan.statusChecks`) has now
been removed in its entirety. Each of the three other ops that used to
register a status check — `buildScatterNd`'s `checkIndices` validation,
`buildReduceBp`'s axes/gradO geometry check, and `buildPolygamma`'s domain
check — is converted to its own sync-free design, none of which is a
drop-in copy of `buildMatrixBandPart`'s change (`checkLayoutRuntimeGuardsOnHost`
reads exactly one scalar `NDArray` per guard; these three validate array
content or multi-element geometry instead):

- **`buildScatterNd`'s `checkIndices`.** Unlike the bound forms above, what
  makes this one unsafe to compile is not any operand's *source type* — it
  is the `checkIndices` request itself (`B_ARG(1)`), which asks for
  native's hard out-of-range reject (`helpers::checkIndices` followed by a
  blocking host readback, `helpers/cuda/scatter.cu`). That readback is
  eager-only and can never be captured into a replay regardless of where
  the indices tensor's values came from. The admission decline is
  therefore keyed on the boolean bArg, not on `indices`'
  `inputSourceTypes` entry: when `checkIndices` is requested,
  `buildScatterNd()`'s existing `fail(...)` call declines the op from the
  compiled/replayed device-kernel path — the identical decision Triton
  makes for the same bArg (`TritonIRBuilder_internal.h`'s
  `scatterNdOperandsForSlot`) — and the op runs through Vulkan's own eager
  lane instead, every call, still reported as the `"Vulkan"` segment
  backend (`"vulkan-native"` before the 2026-11-14 VulkanGraphBackend
  registration, ADR-0144; the segment's backend label covers the
  whole command buffer a segment records into, not just its compiled
  general-stage rows) rather than a slot-by-slot or CPU/CUDA-native
  fallback. That eager, per-call dispatch runs the real index-bounds check
  synchronously because it is never inside replay capture — the same
  reasoning that makes CPU-MLIR's and Triton's own host-side guard checks
  safe elsewhere in this ADR. When `checkIndices` is not requested, the op
  compiles and replays exactly as before; out-of-range indices then behave
  the same way native does with validation off (gathers zeros rather than
  raising), unchanged by Task #252. The dead device scratch that scatter's
  former on-device status word (ID 20, `kGeneralStageScatterStatus` in
  `VulkanOpLowerings.cpp`) used to allocate is removed along with the
  stage; the ID is left retired rather than reused, so the gap stays a
  visible marker.
- **`buildReduceBp`'s geometry mask (reduction axes).** Unlike the bound
  forms, `buildReduceBp`'s output shape never depends on its axes operand's
  *value* — the gradient's output shape is always `x`'s shape regardless of
  which axes were reduced over — so, unlike `readAxesFromInput1`'s
  forward-reduction precedent (which correctly declines a non-constant axes
  operand because the *forward* op's output shape does depend on it),
  there is no shape-inference reason to decline any source type here.
  Every source type is admitted unconditionally into the pre-existing
  device Check stage (`lowerGeneralReduceBpCheck`) and compute stage
  (`lowerGeneralReduceBp`), both of which were already pure on-device GPU
  compute with no host round trip; the only part of the old design that
  synchronized was the separate, now-removed `registerReplayStatus()`/
  `checkReplayStatus()` readback that ran *after* these stages purely to
  raise a native-matching exception on the host. `buildReduceBp`
  additionally runs a net-new, zero-cost host-side fast-fail for the
  `SOURCE_CONSTANT` case only (the value is host-resident and fixed for the
  plan's life), reusing `sd::ops::helpers::adjustAxis` for the same
  range/count validation native runs. For a genuinely out-of-range
  non-constant axis, the device Check stage's status gate leaves the
  affected gradient elements unwritten instead of raising — an accepted,
  documented residual (identical in kind to `matrix_band_part`'s own
  case-(iii) trade-off), not a silent correctness hazard, since it only
  affects already-invalid input and never corrupts a valid call.
- **`buildPolygamma`'s domain check (`n >= 0`, `x > 0`).** Restored to its
  original unconditional two-stage device dispatch: a Check stage
  (`lowerGeneralPolygamma(..., check=true)`) that scans the whole tensor
  for an out-of-domain element into a `status` scratch word, and a compute
  stage (`lowerGeneralPolygamma(..., check=false)`) that gates each
  element's write on `status == 0`. Every source type is admitted, for the
  same reason as `buildReduceBp` — both stages are pure on-device compute
  with no host round trip. `buildPolygamma` additionally runs a net-new,
  zero-cost host-side fast-fail when both `n` and `x` are `SOURCE_CONSTANT`,
  reading both arrays host-side once and raising native's exact
  `"POLYGAMMA op: all elements of n/x array must be ..."` text immediately.
  For a genuinely out-of-domain non-constant `n`/`x`, the compute stage's
  status-gated write leaves the affected output elements unwritten rather
  than raising — the same accepted trade-off as `buildReduceBp`'s.

No Vulkan replay path performs a blocking synchronize for any of these four
ops (`matrix_band_part`, scatter, reduce_bp, polygamma) anymore; the
status-word mechanism no longer exists anywhere in the tree.

## Files changed

Header edits:

- `libnd4j/include/graph/kernelspec/LayoutContract.h` — `LayoutRuntimeGuard`
  struct, `layoutRuntimeGuardMessage` declaration,
  `LayoutContract::runtimeGuards` field, `checkLayoutRuntimeGuardsOnHost`
  declaration.

Non-header implementation:

- `libnd4j/include/graph/kernelspec/impl/LayoutContract.cpp` —
  `hasSingleSourceLayoutProgram`'s `BAND_MASK` branch widened to admit
  matrix_band_part's static form; the tensor-bound decode branch populates
  `runtimeGuards` (lower before upper); `layoutRuntimeGuardMessage` and
  `checkLayoutRuntimeGuardsOnHost` definitions.
- `libnd4j/include/graph/cpu/MlirCpuGraphBackend.cpp` — `executeSegment`
  calls `checkLayoutRuntimeGuardsOnHost` for every `BAND_MASK` row in the
  segment, before the compiled kernel runs; added
  `#include <graph/kernelspec/LayoutContract.h>`.
- `libnd4j/include/graph/gpu/TritonIRBuilder.cpp` — both `isTritonMappable`
  overloads admit matrix_band_part alongside triu/triu_bp.
- `libnd4j/include/graph/gpu/TritonIRBuilder_module.cpp` — `IndexLane`
  (inside `emitLayoutStorageProgram`) gains `less`/`lessEqual`/`logicalOr`/
  `logicalAnd`; the `BAND_MASK` branch calls `kernelspec::bandLayoutKeep`
  for the non-triangular (matrix_band_part) shape. Also fixes a pre-existing,
  unrelated missing `#include <graph/gpu/TritonStandaloneSlotProgram.h>`
  that left the file failing to compile independent of this change (a
  concurrent in-progress edit elsewhere in the file used
  `isStandaloneSlotProgram`/`standaloneSlotProgramAdmission`/
  `StandaloneSlotTileRequest` without it; the same include is already used
  identically in sibling `TritonIRBuilder.cpp`).
- `libnd4j/include/graph/vulkan/VulkanOpLowerings.cpp` — new
  `emitBandLayoutKeep` helper immediately before `lowerGeneralMatrixBandPart`
  (needs `generalIntConst`, defined later in the file than
  `emitTriangularLayoutKeep`'s existing precedent, hence the placement);
  `lowerGeneralMatrixBandPart`'s inline `inBand` lambda removed in favor of
  calling the new helper, which delegates to `kernelspec::bandLayoutKeep`.
- `libnd4j/include/graph/vulkan/VulkanSegmentRecorder.cpp` —
  `buildMatrixBandPart()` rewritten to source both forms' admission from
  `kernelspec::describeBoundLayoutContract`. **Superseded by Task #252**:
  the tensor-bound form no longer feeds `layout.runtimeGuards` into a device
  status-word check; see "Vulkan: closing the tensor-bound status-word gap
  with source-type-gated host checks" above for the current design
  (source-type-gated host validation, `plan.hostRuntimeGuards`,
  `bandBoundGuardContracts_`). Also: `struct VulkanGeneralPlan` gains a
  `std::vector<kernelspec::LayoutContract> hostRuntimeGuards` field;
  `recordGeneralOpStages` copies `plan.hostRuntimeGuards` onto
  `bandBoundGuardContracts_`; `refreshExternalInputBindings` changed from
  `void` to `bool` and re-checks every cached contract, setting
  `lastHostGuardFailure_` on violation.
- `libnd4j/include/graph/vulkan/VulkanSegmentRecorder.h` — new
  `#include <graph/kernelspec/LayoutContract.h>`; `refreshExternalInputBindings`
  signature changed from `void` to `bool`; new public
  `lastHostGuardFailure()` accessor; new private
  `bandBoundGuardContracts_`/`lastHostGuardFailure_` members.
- `libnd4j/include/graph/vulkan/NativeDynamicShapePlan.cpp` — the one
  production call site of `refreshExternalInputBindings` (line 1081, right
  before `prepareReplayInputs`) now checks the new `bool` return and raises
  via `vulkanPlanFailure(handle->getRecorder()->lastHostGuardFailure())` on
  failure, rather than routing through `prepareReplayInputs`'s
  `"vulkan_replay_inputs_stale: "` framing.
- `libnd4j/include/ops/declarable/helpers/vulkan/token_sample.cpp` — the one
  other caller of `refreshExternalInputBindings` (the fixed-function
  token-sampler replay path) now checks the new `bool` return and throws via
  `THROW_EXCEPTION` on failure instead of discarding it; behaviorally a
  no-op today (this recorder never records `matrix_band_part`, so
  `bandBoundGuardContracts_` is always empty here), kept for defensive
  consistency.

Vulkan sync-free conversion for scatter/reduceBp/polygamma (Task #252,
completed; see "Vulkan: closing the tensor-bound status-word gap" above for
the design):

- `libnd4j/include/graph/vulkan/VulkanSegmentRecorder.cpp` —
  `registerReplayStatus`/`checkReplayStatus`/`hasReplayStatusChecks`/
  `ReplayStatusCheck`/`lastReplayStatusFailure`/`plan.statusChecks` removed
  entirely (no remaining callers). `buildScatterNd`'s `checkIndices`
  (`B_ARG(1)`) now declines the op from the compiled device-kernel path via
  the existing `fail(...)` helper whenever requested — keyed on the bArg
  flag itself, not on the indices tensor's source type, since the unsafe
  part is native's blocking-readback error-count check
  (`helpers::checkIndices`), which cannot be captured into a replay
  regardless of where the indices values came from. The op still runs
  every call through Vulkan's own eager lane (reported as the
  `"Vulkan"` segment backend, not a slot-by-slot or CPU/CUDA-native
  fallback), which performs the real check safely because eager dispatch
  is never inside replay capture. Scatter's former on-device status word
  (ID 20, `kGeneralStageScatterStatus`) and the scratch it allocated are
  already removed along with the stage. The dead `matrix_band_part` device
  scratch left over from its own now-superseded status-word path is
  likewise removed. `buildReduceBp`'s tensor-axes admission no
  longer declines any source type; a `SOURCE_CONSTANT` axes operand gets an
  added host fast-fail via `sd::ops::helpers::adjustAxis(
  static_cast<LongType>(rank), in(2), constAxes)` (fully qualified —
  `helpers::adjustAxis` alone does not resolve from this file's `sd::graph`
  scope); every source type still falls through to the unchanged device
  Check/compute stages. `kVulkanGeneralStagePolygammaCheck` (ID 32)
  un-retired; `buildPolygamma()` restored to its original unconditional
  two-stage dispatch (Check + compute, admitting every source type) with a
  net-new `SOURCE_CONSTANT`-only host fast-fail layered on top. Also fixed
  a pre-existing signature mismatch in `planScatter`'s `addSeed` helper:
  the zero-parameter lambda `auto addSeed = [&]() -> bool` was still being
  called as `addSeed(nullptr)` at one call site; corrected to `addSeed()`.
- `libnd4j/include/graph/vulkan/VulkanOpLowerings.cpp` —
  `kGeneralStagePolygammaCheck` (ID 32) un-retired. `lowerGeneralPolygamma`
  restored to its original two-branch form (a `check` parameter selecting
  the domain-scan Check branch vs. the status-gated compute branch), and
  its switch-case dispatch for both `kGeneralStagePolygammaCheck` and
  `kGeneralStagePolygamma` restored. `lowerGeneralReduceBpCheck`/
  `lowerGeneralReduceBp` unchanged — already handled every source type
  safely on-device; only the recorder's admission policy needed to change.

Both files were verified with `/tmp/vulkan_syntax_check.py` against
`libnd4j/blasbuild/vulkan/linux-x86_64/compile_commands.json`
(`-fsyntax-only`, exit 0 on both); no build or test run was performed as
part of this conversion — see "Tests" below for the commands still pending
execution by the coordinating build/test agent.

Triton tensor-bound form (this ADR's previously-reported, now-closed gap):

- `libnd4j/include/graph/kernelspec/LayoutContract.h` — doc comment above
  `checkLayoutRuntimeGuardsOnHost` widened to name Triton's two new,
  zero-sync call sites (`compileSegment`, `refreshArgTablesForReplay`)
  alongside CPU-MLIR's pre-existing one.
- `libnd4j/include/graph/kernelspec/impl/LayoutContract.cpp` —
  `hasSingleSourceLayoutProgram`'s `BAND_MASK` branch now admits
  `matrix_band_part`'s tensor-bound form (`wiredInputs == 3`)
  unconditionally (source-type gating happens one layer up, in Triton's own
  admission path); corrected a stray comment left over from an abandoned
  device-status-word design sketch (`cachedGuardStatusDevice`, never
  implemented anywhere else in the tree).
- `libnd4j/include/graph/gpu/TritonIRBuilder.cpp` — both `isTritonMappable`
  overloads add a case-(iii) decline: for `matrix_band_part` with
  `wiredInputs == 3`, if either bound's `slot.wiring.inputSourceTypes` entry
  is `SOURCE_OP_OUTPUT` (or unresolved), return `false` before
  `hasSingleSourceLayoutProgram` is consulted.
- `libnd4j/include/graph/gpu/TritonGraphBackend.h` — new
  `#include <graph/kernelspec/LayoutContract.h>` and a new
  `std::vector<kernelspec::LayoutContract> bandBoundGuardContracts` field on
  `CompiledSegment`, placed before `#ifdef SD_CUDA` (plain host-side state,
  target-agnostic).
- `libnd4j/include/graph/gpu/TritonGraphBackend_compile.cu` — `compileSegment`
  walks every `matrix_band_part` (`wiredInputs == 3`) row in the segment,
  splits `describeLayoutContract(...).runtimeGuards` by source type, checks
  the constant-sourced subset once (`THROW_EXCEPTION` on violation), and
  caches the external-input-sourced subset on
  `compiledSeg.bandBoundGuardContracts` after checking it once for this
  first value too.
- `libnd4j/include/graph/gpu/TritonGraphBackend_kernel.cu` —
  `refreshArgTablesForReplay` re-checks every cached
  `bandBoundGuardContracts` entry on every refresh, immediately after the
  function's existing single-resolution invariant block; a violation fails
  the refresh via `LaunchContext::defaultContext()->errorReference()` +
  `Status::BAD_PARAMS` (the guard-rejection status; see "Plan error path").
- `libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp` — `execute()`'s
  error path skips passivation for a REPLAY-phase `BAD_PARAMS`, so a guard
  rejection leaves every segment compiled; every other failure is still
  reclaimed.

Tests:

- `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/linalg/ops/MatrixBandPartDtypeViewTest.java`
  — native-level `rejectsOutOfRangeBoundsAndLeavesTheOutputUntouched`
  (out-of-range lower/upper, every bound form, lower-checked-first, output
  poison preserved) and `acceptsBoundsAtTheExactMaxValidBoundary` (new);
  `assertErrorText` refactored to share an `errorText` helper.
- `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/CpuMlirLayoutContractTest.java`
  — `bandTensorBoundsCompileOnMlirCpuWithRawBitParity` (tensor-bound form,
  FLOAT/DOUBLE/HALF/INT32/BOOL dtypes crossed with INT32/INT64 bound
  tensors, lane-compiled raw-bit parity) and
  `tensorBoundRuntimeGuardRaisesTheNativeMessageOnTheCompiledMlirCpuSegment`
  (new; both guard messages, segment stays attributed to MLIR CPU through a
  rejection, and a later valid execution on the same compiled segment still
  produces the correct, bit-exact result).
- `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/TritonLayoutRowParityTest.java`
  — `testMatrixBandPartStaticBounds` (static-form raw-bit parity across
  `ALL_DTYPES`, every `LayoutVariant`, asserting the segment actually
  compiled under Triton via `assertRanUnderDsp`/`DspPlanAssertions`, not a
  native fallback). New, for the tensor-bound form's three source-type
  cases: `testMatrixBandPartConstantBoundInRangeAdmittedIntoTriton`
  (case i, parameterized over data dtype x bound-tensor integer width,
  every `LayoutVariant`, raw-bit parity, admitted into Triton);
  `testMatrixBandPartConstantBoundOutOfRangeThrows` (case i, out-of-range
  constant bound throws native's exact `"lower diagonal count"` text, never
  computes); `testMatrixBandPartPlaceholderBoundChangesBetweenCalls` (case
  ii, in-range first call is bit-exact against an independent native
  reference, out-of-range second call on the same compiled plan throws and
  does not silently reuse the first call's validated bound);
  `testMatrixBandPartDeviceProducedBoundDeclinedByTriton` (case iii, bound
  sourced from `sd.math().abs()` on an upstream placeholder so its source
  type is `SOURCE_OP_OUTPUT`; asserts no segment in the plan reports a
  Triton backend via `DspHandle.lastExecSegmentsTotal()`/
  `segmentBackendName`, and that the result still equals the independent
  native reference exactly).
- `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/backends/VulkanGeneralOpCoverageTest.java`
  — pre-existing in this effort: `matrixBandsLoadScalarControlsAndPreserveViewParents`
  (static iArg and device-tensor-bound valid-bound parity across layouts and
  admitted dtypes) and `matrixBandTensorBoundsRaiseTheOpErrorAndLeaveTheOutput`
  (invalid tensor bounds of every integer width, narrow-type max-value
  wraparound, static out-of-range iArgs, lower-checked-first, rejected
  output left untouched). These exercise the op's eager-execution contract
  but predate and do not exercise Task #252's source-type-gated host-check
  split (this file has no `SameDiff`/`DspHandle`/`GraphExecutionMode`
  plumbing to distinguish constant/placeholder/device-produced bound
  sources or to assert which lane a segment compiled onto).
  **Correction:** the claim that these "already cover this ADR's
  Vulkan-lane requirements in full; no further Vulkan test changes were
  needed" was false for the tensor-bound form's three source-type cases.
  New: `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/VulkanMatrixBandPartRuntimeGuardTest.java`
  — the Vulkan analog of `TritonLayoutRowParityTest`'s four tensor-bound
  tests, gated on `isVulkanBackend()` instead of `assumeTriton()`:
  `testMatrixBandPartConstantBoundInRangeAdmittedIntoVulkan` (case i,
  parameterized over dtype x bound-tensor integer width, raw-bit parity
  against an independent native reference, confirms the op's compilation
  audit attributes it to a Vulkan-compiled segment);
  `testMatrixBandPartConstantBoundOutOfRangeThrows` (case i, out-of-range
  constant bound throws native's exact `"lower diagonal count"` text, never
  computes); `testMatrixBandPartPlaceholderBoundChangesBetweenCalls` (case
  ii, in-range first call is bit-exact against the native reference,
  out-of-range second call on the same compiled plan throws via
  `refreshExternalInputBindings`'s new host check and does not silently
  reuse the first call's validated bound);
  `testMatrixBandPartDeviceProducedBoundDeclinedByVulkan` (case iii, bound
  sourced from `sd.math().abs()` on an upstream placeholder so its source
  type is `SOURCE_OP_OUTPUT`; asserts no segment in the plan reports a
  Vulkan backend via `DspHandle.lastExecSegmentsTotal()`/
  `segmentBackendName`, and that the result still equals the independent
  native reference exactly).

## Tests

CPU-MLIR (native backend):

```
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
  /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native \
  -Dtest=MatrixBandPartDtypeViewTest,CpuMlirLayoutContractTest \
  2>&1 | tee /tmp/dsp-band-runtime-guard-cpu.log
```

Must be run after rebuilding the CPU native backend via the CPU build
command in `AGENTS.md`'s Build Commands section, since
`LayoutContract.{h,cpp}` and `MlirCpuGraphBackend.cpp` are touched.

CUDA/Triton:

```
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
  /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-cuda-12.9 \
  -Dtest=TritonLayoutRowParityTest \
  2>&1 | tee /tmp/dsp-band-runtime-guard-triton.log
```

Must be run after rebuilding the CUDA backend with Triton enabled via the
CUDA build command (`-Dlibnd4j.triton=ON` always kept) in `AGENTS.md`'s
Build Commands section, since `TritonIRBuilder.cpp`,
`TritonIRBuilder_module.cpp`, `TritonGraphBackend.h`,
`TritonGraphBackend_compile.cu`, `TritonGraphBackend_kernel.cu`, and
`LayoutContract.{h,cpp}` are all touched. `TritonLayoutRowParityTest` skips
itself via `assumeTriton()` when CUDA/Triton are unavailable. The new
tensor-bound-form methods are plain `@Test`/`@ParameterizedTest` methods on
the same class, so the class-level `-Dtest=TritonLayoutRowParityTest`
filter above already runs them; no separate command is needed.

Vulkan:

```
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
  /home/agibsonccc/dev-apps/mvn/bin/mvn test -Ptest-vulkan \
  -Dtest=VulkanGeneralOpCoverageTest,VulkanMatrixBandPartRuntimeGuardTest,VulkanKernelEmitterStrictReplayTest \
  2>&1 | tee /tmp/dsp-band-runtime-guard-vulkan.log
```

**Correction:** earlier revisions of this ADR gave this command as
`mvn test -Dbackend.artifactId=nd4j-cuda-12.9 -Dtest=...`, which runs these
classes against the CUDA backend, not Vulkan — `platform-tests/pom.xml`'s
`test-vulkan` profile (`activeByDefault=false`) is what actually sets
`backend.artifactId=nd4j-vulkan`, `sd.test.backend=vulkan`, and
`nd4j.dsp.graphExecutionMode=VULKAN`; `-Ptest-vulkan` must be passed
explicitly. `VulkanKernelEmitterStrictReplayTest` is added to this command
for Task #252: its `scatterCheckIndicesRaisesOnCaptureAndReplay`,
`reductionBpLiveAxesReplayEqualExtentsWithoutShapeInference`, and
`polygammaReplaysChangedOrdersThroughTwoRealStages` methods are the
regression coverage for the scatter/reduceBp/polygamma sync-free
conversion described above — each feeds a placeholder-sourced
indices/axes/order tensor that changes every replay step, and asserts
`assertAllSegmentsCompiledWith(sd, "Vulkan", ...)` plus
`assertNoFallbacks(...)`, so a regression that reintroduces an admission
decline keyed on source type (rather than, for scatter, the `checkIndices`
bArg) or that fails to restore polygamma's two-stage dispatch would fail
these methods, not silently pass.

Must be run after rebuilding the Vulkan backend, since
`VulkanSegmentRecorder.{h,cpp}`, `graph/vulkan/NativeDynamicShapePlan.cpp`,
and `ops/declarable/helpers/vulkan/token_sample.cpp` are all touched by
Task #252's host-guard split. `VulkanGeneralOpCoverageTest`'s two
pre-existing `matrix_band_part` methods are eager-execution coverage for
the op itself, not for the source-type split; `VulkanMatrixBandPartRuntimeGuardTest`
is the new, `GraphExecutionMode.VULKAN`-based test for that split and skips
itself when the active backend is not Vulkan. All five syntax-checked `.cpp`
translation units affected by this session's edits compiled clean with
`-fsyntax-only`
(`graph/vulkan/VulkanSegmentRecorder.cpp`, `graph/vulkan/NativeDynamicShapePlan.cpp`,
`ops/declarable/helpers/vulkan/token_sample.cpp`,
`graph/vulkan/VulkanEagerExecutor.cpp`, `legacy/vulkan/NativeOps.cpp` — the
latter two are unmodified consumers of the changed
`VulkanSegmentRecorder.h` signature, checked to confirm the header edit
does not break them); the full native build and test run are still pending
and must be run by the coordinating build/test agent, not this one.
`VulkanKernelEmitterStrictReplayTest` is pre-existing (not new) and is the
regression coverage for Task #252's scatter/reduceBp/polygamma conversion
specifically — see the correction above this test block. The two files
Task #252 touched for that conversion,
`graph/vulkan/VulkanSegmentRecorder.cpp` and
`graph/vulkan/VulkanOpLowerings.cpp`, both compiled clean with
`-fsyntax-only` after every edit in that conversion, including the two
reconciliation fixes (`addSeed`'s call-site arity, `adjustAxis`'s
qualified name); the full native build and this test class's actual run
are, likewise, still pending and must be run by the coordinating
build/test agent.

Given the existing DSP regression gate's emphasis on cross-test isolation,
also run the broader CPU-MLIR layout-contract batch in the same JVM to catch
any cross-test state leakage from the new `runtimeGuards` path on rows other
than `band`:

```
cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
  /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native \
  -Dtest=CpuMlirLayoutContractTest,CpuMlirParallelLoweringTest \
  2>&1 | tee /tmp/dsp-band-runtime-guard-cpu-batch.log
```
