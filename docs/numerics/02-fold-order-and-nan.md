# Numerics developer reference: fold order and NaN-first max, min and argmax

This file is detail for [ADR 0179](../../ADRs/0179%20-%20Numerics.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0180 | Fold order is a lane property decided at graph build | Superseded in part (2026-11-25, user ruling). |
| ADR-0182 | Max, min and argmax are NaN-first | Accepted 2026-11-18, recording the user rulings "INDEX max follows VALUE max" and "Yes to A" (NaN-first everywhere) plus the 2026-11-18 token_sample exception. |

## Fold order is a lane property decided at graph build (ADR-0180)

**Former status:** Accepted 2026-11-16 with the reassociated-folds permission off by default; superseded in part 2026-11-25 by user ruling. Extends ADR-0155, ADR-0159 B9 and ADR-0167; does not change ADR-0154. Supersedes the ADR-0141 passage of 2026-10-22 on `cpuIslandContractSupplier`.

Floating SUM and PROD round differently depending on the order they add or multiply in. Native fixes one order per call. Before the ruling, a lane whose library folded in its own order could not take floating SUM or PROD, so its segment split at every reduction. The original decision made the library order a permission-gated lane property. The 2026-11-25 ruling removed that permission.

### Current rule: floating SUM and PROD admitted on every lane (ADR-0180, 2026-11-25 ruling)

Supersedes: the reassociated-folds permission, its `reassociatedFoldRejection` gate and the `ReassociatedFoldsScope` pin in the DSP plan build.

- `ReduceContract` admits floating SUM and PROD on every lane. Only integer wrap is checked.
- A lane declines only when no kernel program exists.
- The fold-order deviation is a parity-test tolerance (`NumericsPermission.h`: `kNotSignificantUlp*`).
- `KernelSpecLaneRowParityTest` compares every admitted lane cell with native bit for bit.
- Removed: `CoreConfig::reassociatedFoldsAllowed`, `Environment.allowReassociatedFolds`, the
  `ND4J_REASSOCIATED_FOLDS` variable, the `nd4j.reassociatedFolds` property and the `reassociatedFolds` oracle.
- The source does not state whether the flush-to-zero decline of the original design survives the ruling.

### Whole-space scans follow the lane's fold order (ADR-0180, 2026-11-24)

A whole-space (tensorized) lane plans a floating scan as one stage. That stage follows native's association:

- `HOST_CHUNKS`: one serial pass (`scan_stage::tensorized::owesSerialFold`).
- `DEVICE_BLOCK`: `tiledKoggeStoneScan` (`ScanStageHooks.h`) folds native's association over whole tensors, at
  the `resolveScanBlock` geometry. The line is padded with the identity, reshaped to `[tiles, threads, items]`,
  and each round is one guarded `combineWhereGraph`. The result is bit-exact.
- AFFINE (`cumprod_bp`) is serial on every fold order (`owesSerialAffineFold`).
- Program-primitive token: `SCAN_FLOATING_MONOID_FOLD` (DTYPE) with `LANE_FOLD_ORDER_DEVICE_BLOCK`.

### Original design: permission-gated library order (ADR-0180 decisions 1 to 4, superseded)

- Each lane declared a set of orders per association-sensitive monoid: `NATIVE_ORDER` (exact) and/or
  `LIBRARY_ORDER`.
- With the permission off, the exact native-order path ran. With it on, `LIBRARY_ORDER` was chosen as the cheaper
  form, and a segment no longer split at its reductions.
- The permission was process-wide, read once per build, and never read by a lane itself.
- On a device whose float arithmetic flushes subnormals, `LIBRARY_ORDER` was never chosen, because the relative
  bound does not cover absolute error near zero.
- Bound check for library-order cells: SUM `|lane − native| ≤ 2 · γ_{n−1} · Σ|xᵢ|`; PROD
  `|lane − native| ≤ 2 · γ_{n−1} · |p|`, both computed in DOUBLE on the host. γ uses the accumulator's unit roundoff.
  Outcomes: `REASSOCIATED`, `REASSOCIATED_RANGE` (a zero, subnormal or infinite partial, with its own ledger
  column) and `DEFECT`.
- The default was to stay off. A default could flip per artifact only when bound-checked parity was green in both
  modes and a 250-token DSP benchmark showed the segment-merge win.

**Implementation state:** Outline items 1 and 2 were built before the ruling: one decision point in
`reduceMonoidLegality`, the tagged admission `RouteVerdict::admitReassociated()`, and removal of
`supplyAssociationSensitiveFolds` and `foldsInNativeOrder`. The 2026-11-25 ruling then removed the permission.
The source does not record build state for the whole-space scan rule.

**Open work:** Outline items 3 to 5 (lane migration, bound oracle, `REASSOCIATED` ledger column) and the census
pass were not built. The source does not state whether they remain wanted after 2026-11-25.

**Rejected alternatives:** Permission on by default for inference: every bit-exact consumer (DSP replay parity,
golden tests, row parity) would have to opt out. Fitting reassociated sums into the existing ULP and
transcendental permissions: the source states they do not cover this.

## Max, min and argmax are NaN-first (ADR-0182)

**Former status:** Accepted 2026-11-18, recording the user rulings "INDEX max follows VALUE max" and "Yes to A"
(NaN-first everywhere) plus the 2026-11-18 token_sample exception. Amends ADR-0174 (`:153`, `:176-177`); agrees
with ADR-0128 (`:141-142`, `:176`) and ADR-0132 (`:66`, `:151`, `:217-218`). Does not change ADR-0154 or ADR-0180.

Value and index max/min disagreed on NaN and ties across artifacts and lanes. Value reductions skipped NaN, so
an all-NaN slice returned the identity. Index reductions skipped NaN and took the lowest position. Vendor folds
each had undeclared NaN rules. The decision is one NaN-first contract for every backend, artifact, lane and
vendor delegation. NaN-skip everywhere was rejected after the skip evidence.

### The rule (ADR-0182)

For max over elements in logical C order (min mirrors it with `<`):

1. The first NaN wins. FLOAT32 and FLOAT64 keep its exact bits (payload and sign). The fold never canonicalizes NaN.
2. Otherwise the result is the strict `>` maximum.
3. Ties keep the earlier element, so `-0` versus `+0` follows the earlier element.
4. `{-inf}` gives index 0. An all-NaN slice gives index 0 and the first NaN's bits.
5. Index max follows value max: argmax returns the position that value max returns.
6. The result is independent of chunking, thread count, block count and lane.

Integer and bool results are unchanged.

### HALF, BFLOAT16 and FP8: canonical NaN, Option A (ADR-0182)

HALF, BFLOAT16 and FP8 return the type's canonical NaN, the bits native returns today (ADR-0154): `0x7FFF`
HALF, `0x7FC0` BFLOAT16, `0x7F` FP8. The max/min partial stays in InterType. The first NaN's position still wins
at every dtype, so the gradient routes to it. FP8 encodings: `float8_e4m3` NaN is `(x & 0x7F) == 0x7F`;
`float8_e5m2` NaN is `(x & 0x7C) == 0x7C && (x & 0x03) != 0`.

### Comparators and merge contract (ADR-0182)

In `templatemath.h`: `sd_nanFirstMaxReplaces`, `sd_nanFirstMinReplaces`, `sd_nanFirstMaxCombine`,
`sd_nanFirstMinCombine`, `sd_nanFirstMaxIndexReplaces`, `sd_nanFirstMinIndexReplaces`.

- Unordered sites (atomics, unordered warp shuffles, multi-block and arrival-order merges) merge only through the
  index form, which is commutative and associative.
- Value-only consumers scan ascending with `Replaces`.
- `Combine(left = earlier, right = later)` is allowed only at a site proven ordered.
- A commutative value-only merge is a defect. So is NaN canonicalization.
- Index-reduce loops pass the logical C-order position on CPU and CUDA. A buffer offset is a defect.

### mergemax, segment, scatter and magnitude keys (ADR-0182)

- `sd_mergeMaxWins` is `sd_nanFirstMaxReplaces`. `mergemaxbp` routes to the index-rule winner. KernelSpec row:
  `!ne(acc, acc) && (ne(op, op) || op > acc)`.
- Segment and scatter max/min: the CPU keeps the first NaN row per output. CUDA unordered sites carry the
  first-NaN row index. The gradient routes to the first NaN row only.
- AMax, AMin, IAMax, IAMin, argamax and argamin apply the rule to `|x|`. `sd_abs` clears the sign bit, so `|-0|` is `+0`.
- Quantize scales (user ruling 2026-11-26): one fold, `AbsMaxFold` (`helpers/abs_max_fold.h`), serves fp8_quantize,
  kv_cache_quantize, dot_product_attention_v2 and fused_norm_quantize. A NaN absolute maximum gives a NaN scale,
  not a zero row.

### token_sample exception and all-masked renormalization (ADR-0182)

`token_sample` is the one named exception (user ruling 2026-11-18). A NaN logit is never a candidate, in greedy
and sampling. It reads as the dtype mask sentinel. A row with no candidate raises through `requireCandidate`.

For FLOAT, DOUBLE, HALF and BFLOAT16 in top-k and top-p, a row with no candidate (every column at or below
`tokenSampleIsSentinel`) renormalizes to NaN in every column. A uniform row is rejected because it looks like a
distribution. A NaN logit counts as a candidate and makes its row NaN.

### Library NaN rules and empty input (ADR-0182)

`LibraryNanRule` values: `FIRST_NAN_EXACT` (native), `PROPAGATES` (not native), `SKIPS_TO_IDENTITY` (not native).
`reduceMonoidLegality` admits floating MAX, MIN, ARGMAX and ARGMIN only for `FIRST_NAN_EXACT`. A library that
cannot prove the rule declines to native. Empty input: -inf/+inf for MAX/MIN, 0 for AMax and NormMax, +inf for
AMin, position 0 for the index family.

### Incident record (ADR-0182 INC-513fe7ccf87b)

Accepted under incident INC-513fe7ccf87b. The rulings are the status above. Softmax, log_softmax, logsumexp and attention
row maxima are internal stabilizers: their NaN-to-minus-infinity mapping stays.

**Implementation state:** Accepted. The source does not record how much is built. Ten superseded tests were flipped,
not deleted (`ReduceOpsBugFixesTest`, `NormMaxNanAndMergeTest`, `SampledTokenContractTest` and seven others).

**Open work:** After the build, run the DSP CUDA benchmark sweep (`--tokens 250`) and report lateSteady tok/s before
and after. New raw-bit tests cover first-NaN payloads, `-0`/`+0` ties, chunk independence, views,
`DspOpenVinoAccuracyTest#testMaxPool2dNanFirstEdges`, token_sample and `RenormAllMaskedRowTest`.

**Rejected alternatives:** NaN-skip everywhere. A uniform-row substitute for an all-masked renormalization.
