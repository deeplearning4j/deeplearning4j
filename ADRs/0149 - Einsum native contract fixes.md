# ADR 0149: Einsum native contract fixes

## Status

Accepted (2026-10-22).

## Context

`helpers/impl/einsum.cpp` is native's own ground-truth implementation of
`einsum` -- every lane's shared template (Triton, NVRTC/PTX) is proven
bit-exact against it, and `KernelSpecConsistency.cpp` treats it as the
reference for the op's `addTraits()` category claim (`OP_TRAIT_MATMUL`,
ADR-0141 Sec 1). Four correctness defects existed in that reference
implementation itself, so every lane downstream inherited them:

1. **Ellipsis batch-label sizing used "whichever operand was scanned last."**
   `einsumTwoInputs`'s batch-label size map was overwritten per operand in
   scan order instead of resolving the numpy/ONNX broadcast rule (max extent,
   size-1 tolerant) across every operand carrying that label. An ellipsis
   batch dimension of size 1 on one operand broadcasting against size N on
   another picked whichever size was seen last, silently misclassifying the
   shape or throwing on operand order that should have been legal.
2. **Repeated-label diagonal extraction only existed for the rank-2 `"ii->i"`
   trace special case.** Any operand whose subscript repeated a label outside
   that one hardcoded shape (e.g. a rank-3 operand with `"iij"`) reached the
   batch/contract/free-label classifier unreduced. That classifier builds
   permutation vectors with `std::string::find(label)`, which only ever
   returns a label's first occurrence -- the permutation vector came out one
   entry short of the operand's actual rank.
3. **Diagonal extraction round-tripped values through `double`.** Reading via
   `operand->e<double>()` and writing via `reduced->p<double>()` silently
   loses precision for `INT64`/`UINT64` values whose magnitude exceeds
   2^53 (9007199254740992) -- a native correctness bug for exactly the
   integer dtypes `einsum.cpp`'s own `DECLARE_TYPES` (`ALL_FLOATS | ALL_INTS`)
   admits, not merely a documentable precision hazard.
4. **The N-input chain driver could let a repeated label reach a pairwise
   step unreduced.** `einsum()`'s N-input branch drives `inputs.size() - 1`
   calls to `einsumTwoInputs` left-to-right. Each call is independent, so a
   fix applied only at the top-level entry point (or only to the first pair)
   would not protect later steps in a 3+ operand chain.

## Decision

All four fixes land in `helpers/impl/einsum.cpp`, in the two shared code
paths every arity (1-input, 2-input, N-input) ultimately funnels through,
rather than as arity-specific patches:

- **Item A -- batch-label broadcast resolution.** `einsumTwoInputs` now
  builds per-operand `labelSizeA`/`labelSizeB` maps and a resolved
  `labelSize` map applying the broadcast rule explicitly: equal sizes keep
  that size; if either operand's size is 1, the other operand's size wins;
  any other mismatch throws. Contracted labels are never allowed to
  broadcast -- they must match exactly, per numpy/ONNX einsum semantics.
  When an operand's own batch extent is smaller than the resolved broadcast
  target, `broadcastViewOverLeadingAxes` builds a stride-0 view over the
  leading (batch) axes before the reshape feeding `MmulHelper::mmul` -- no
  extra copy, and `MmulHelper::mmul` needs no special-casing since the
  view's reported shape already equals the broadcast extent. The N-input
  chain driver (`einsum()`) computes the same `labelSizes` map once and
  reuses it for every pairwise step's intermediate shape, so a label's
  resolved size is invariant for the whole equation rather than recomputed
  (and potentially re-derived wrong) per step.
- **Item B -- general repeated-label diagonal.** A new shared
  `takeIntraOperandDiagonal` helper detects any repeated label in an
  operand's own subscript via a `labelPositions` map, groups axes by label,
  and (if the operand isn't already diagonal-free) allocates a new, reduced
  `NDArray` whose axis order follows first-occurrence label order -- matching
  native's own bookkeeping elsewhere. It supports any operand rank up to 4
  (the native `NDArray` accessor API's explicit per-axis coordinate cap) and
  throws a clear `EINSUM:` error above that, rather than silently
  mis-sizing. `einsumSingleInput` and `einsumTwoInputs` both call this
  helper on every operand they are handed, before any
  sum/permute/batch/contract/free classification runs -- this subsumes the
  old `"ii->"`/`"ii->i"` special cases as ordinary instances of the general
  path (a full reduction to one axis is simply the diagonal's one remaining
  axis already equal to the output).
- **Item C -- typed accumulation.** The actual element copy is a templated
  `takeIntraOperandDiagonalTyped_<T>`, dispatched via
  `BUILD_SINGLE_SELECTOR(operand->dataType(), takeIntraOperandDiagonalTyped_,
  ..., SD_COMMON_TYPES)`. `reduced` is always constructed with
  `operand->dataType()`, so reads (`operand->e<T>(...)`) and writes
  (`reduced->p<T>(...)` via the typed accessor path) go through the same `T`
  on both sides -- no `double` round-trip for any admitted dtype, including
  `INT64`/`UINT64` values beyond 2^53.
- **Item D -- chain safety.** Because item B's diagonal pre-pass is inside
  `einsumTwoInputs` itself (not hoisted to a one-time pre-processing step
  before the chain starts), and the N-input driver's only way to combine
  operands is repeated calls into `einsumTwoInputs`, every pairwise step --
  including steps combining an already-contracted intermediate with a later
  operand that has its own repeated label -- gets the same diagonal
  resolution independently. No separate chain-level fix was needed once B was
  placed at the correct shared choke point; this item exists to make that
  placement decision, and the fact that it protects the whole chain, explicit
  and tested rather than incidental.

## Consequences

- `einsum` equations with ellipsis batch dimensions that broadcast
  (size-1-vs-N across operands) now resolve to the correct extent and
  values instead of misclassifying the shape or throwing on legal input.
- Repeated labels within a single operand's subscript are no longer limited
  to the rank-2 trace case; any operand up to rank 4 with a repeated label
  is handled, including when that operand also carries non-repeated (free or
  contracted) labels.
- `INT64`/`UINT64` diagonal extraction is bit-exact for magnitudes beyond
  2^53; no value native could previously have silently corrupted through a
  `double` round-trip.
- A repeated label on any operand in a 3+ operand chain is resolved at every
  pairwise step the N-input driver takes, not just the first.
- No change to the 2-input, non-repeated-label, non-broadcasting path's
  values or performance -- `takeIntraOperandDiagonal` returns the input
  operand pointer unchanged (and the batch-label broadcast machinery is
  skipped entirely) when there is nothing to resolve.

Tests: `EinsumTrsmLaneParityTest` --
`einsumEllipsisBatchBroadcastMatchesHandComputedProduct` (item A),
`einsumRepeatedLabelInTwoOperandContractionGeneralizesPastRank2` (item B),
`einsumDiagonalExtractionIsExactForInt64AndUint64BeyondDoublePrecision`
(item C), `einsumRepeatedLabelSurvivesThreeOperandChain` (item D), alongside
the pre-existing `einsumTwoOperandContractionMatchesNativeInt32`,
`einsumSingleOperandDiagonalExtraction`,
`einsumThreeOperandChainContractionMatchesHandComputedProduct`, and the
forced-lane parity sweep `einsumSingleOperandDiagonalMatchesNativeOnForcedCudaLane`.
