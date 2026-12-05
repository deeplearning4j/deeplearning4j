# ADR 0180: Fold order is a lane property decided at graph build

## Status

**Superseded in part (2026-11-25, user ruling).** The reassociated-folds permission has been removed. A lane's library-order
fold is no longer an admission input: ReduceContract admits floating SUM/PROD on every lane (only integer wrap is checked),
the DSP plan no longer pins a ReassociatedFoldsScope, and the `reassociatedFolds` oracle, CoreConfig setting,
`ND4J_REASSOCIATED_FOLDS` and `Environment.allowReassociatedFolds` are gone. The fold-order deviation remains a parity-test
tolerance (NumericsPermission.h: `kNotSignificantUlp*`). The rule: a lane declines only when no kernel program exists.
The text below records the original decision.

Accepted (2026-11-16), with the permission OFF by default (see "Default" below). Outline items 1 and 2 are
implemented (see "As built"); items 3 to 5 are open. Extends ADR-0155 (central numerics permission), ADR-0159 B9 (numerics declaration) and ADR-0167 (per-op routing
policy). Does not change ADR-0154's reduction identities or any NaN or tie rule.

## Context

A floating SUM or PROD rounds differently depending on the order it adds or multiplies its elements in. Native
fixes one order per call: sequential below the threading threshold, then `threadRange` chunks merged linearly
on CPU, or the declared tree on device lanes. Today that order is an **admission gate**. Any lane whose library
folds in its own order may not compute a floating SUM or PROD. It hands the fold back to native as a
`NativeSlotRegion` inside its graph, so the segment splits at every reduction.

Where the gate lives:

- **The classification.** `reduceMonoidAssociationSensitive` (`ReduceContract.cpp:1065-1086`) is true for
  SUM and PROD over a floating accumulator only. MAX, MIN, the index monoids and the match monoids are not
  order-sensitive. `reduceAssociationSensitive` (`:1088-1096`) applies it to a whole program.
- **The lane-table API** (`KernelLaneTables.h`):
  - `supplyAssociationSensitiveFolds(reason)` (`:1100-1110`) supplies every association-sensitive fold.
  - `foldsInNativeOrder(monoid)` (`:1142-1156`) exempts a monoid the lane folds in native order (OpenVINO's
    CumSum construction).
  - `supplyMonoid(monoid, reason)` (`:1051-1065`) supplies one monoid unconditionally.
  - `monoidSemantics(LibraryReduceSemantics)` (`:1086-1098`). Its field `nativeFoldOrder`
    (`ReduceContract.h:207-215`) is checked by `reduceMonoidLegality`.
- **The enforcement.**
  - `legality(REDUCE, monoid, accumulator)` (`KernelLaneTables.h:1730-1734`) returns the supply verdict.
  - `foldCarrierRejection` (`:1173-1179`) routes a carrier-inexact fold the same way.
  - `suppliedTokenOf` (`RowDispatchTemplates.h:897-903`) recognises the verdict.
  - `cpuIslandFoldSupplier` (`CpuIslandSupplier.h:55-60`) states the same rule again, but nothing calls it
    (see §2).
- **Declarations today.**

  | Lane | Declaration | Source |
  |---|---|---|
  | oneDNN Graph | `supplyMonoid(SUM)` and `supplyMonoid(PROD)`, reason `reduceSumProdOrder` | `OneDnnGraphKernelExprLane.cpp:3286-3287` |
  | OpenVINO | `supplyAssociationSensitiveFolds`; save A adds `foldsInNativeOrder(SUM)` | `OpenVinoKernelExprLane.cpp:6942` |
  | MLX | none: floating SUM and PROD fold in native order on every device through the ordered region (`MlxKernelRegion.h`, ADR-0185), so the lane declares `NATIVE_ORDER` and supplies no fold | `MlxKernelExprLane.cpp` (`reduceKept`, `foldOrderedWhole`, `sequentialScanAxis`) |
  | ACL, NNAPI, cuDNN, MIOpen, Accelerate | `LibraryReduceSemantics` with `nativeFoldOrder = false` (the default) | `ReduceContract.h:212` |

- **Tests.** `KernelSpecLaneRowParityTest` compares every admitted lane cell with native **bit for bit**
  (`:1845`: "never a tolerance").
- **Placement has no cost model.** ADR-0167 states that `rankForAuto` does not reorder anything today and
  that Stage 2 cost scoring is a separate decision. AUTO picks by `resolutionPriority()` tier, and a routing
  rule overrides it.

The existing permissions do not cover this:

- `approximateTranscendentalsPermitted()` (`NumericsPermission.h:55`) is for unbounded transcendental
  approximations.
- The bounded-deviation rule (`:68-126`) admits ≤2 ULP (wide) or ≤1 ULP (narrow storage) by default.

A reassociated sum fits neither. Its error bound is `|ŝ − s| ≤ γ_{n−1} · Σ|xᵢ|` (with `γ_k = k·u / (1 − k·u)`).
That bound is relative to `Σ|xᵢ|`, not to the result, so under cancellation it is unbounded in result ULPs. The
same file defines catastrophic cancellation as significant.

The user's direction (2026-11-16): **"backends accept everything they can, and we make the applicable
trade-offs when we build a graph for which backend is better for what segments."**

## Decision

### 1. Fold order is a declared lane property, not an admission answer

Every lane declares, per association-sensitive monoid, a **set** of the orders it can emit. The set may hold
either order, both, or neither (then the fold is supplied):

- `NATIVE_ORDER`: it folds in exactly the order the dispatcher resolves (today's `foldsInNativeOrder`). This
  is the exact path.
- `LIBRARY_ORDER`: it folds in its library's own order. This is today's `supplyAssociationSensitiveFolds`,
  `supplyMonoid(SUM/PROD, order reason)` and `nativeFoldOrder = false`.

A lane may hold both. After save A, OpenVINO has `NATIVE_ORDER` through its CumSum emulation (a +0 pad,
CumSum, then a chunked LINEAR merge) and `LIBRARY_ORDER` through its plain ReduceSum or ReduceProd. The plain
reduction is cheaper: one reduction, with no scan and no merge.

`supplyAssociationSensitiveFolds`, and `supplyMonoid` used for an order reason, are replaced by
`foldsInLibraryOrder(monoid, reason)`. `supplyMonoid` stays for real gaps such as MOMENTS, or NaN and tie
rules, which this ADR does not touch. `LibraryReduceSemantics::nativeFoldOrder` keeps its meaning and becomes
the delegation-mapping form of the same property.

### 2. One central decision, read at the request

`legality(REDUCE, monoid, accumulator)` no longer returns a supply verdict for a `LIBRARY_ORDER` fold. It
returns an admission tagged `REASSOCIATED`. One function decides whether a tagged admission may be used:

```
reassociatedFoldRejection(lane, monoid)   // NumericsPermission.h, beside approximateTranscendentalRejection
```

It returns "" when the permission is on. Otherwise it returns a reason. The same central resolution picks the
emission from the lane's declared set:

| Permission | Lane declares | Emission |
|---|---|---|
| off | `NATIVE_ORDER` (alone or with `LIBRARY_ORDER`) | native order |
| off | `LIBRARY_ORDER` only | supplied natively, exactly as today |
| on | `LIBRARY_ORDER` (alone or with `NATIVE_ORDER`) | library order: the permission allows it, and it is the cheaper form |
| on | `NATIVE_ORDER` only | native order |

The lane is told which order to emit through its token arguments, and never reads the permission itself.
The permission is read once per build. Every entry that admits or emits opens a `ReassociatedFoldsScope`
(`NumericsPermission.h`), a thread-local snapshot of `reassociatedFoldsPermitted()`. The entries are the DSP plan
build, each backend's island compile, the lane probes and the census. The three-argument REDUCE legality and
`Emitter::reduce` both resolve through `resolvedFoldOrder`, a pure function of the lane table, the monoid, the
accumulator and that snapshot, so admission and emission can never disagree. Replay never re-emits.
- Reaching the snapshot with no scope open THROWs. The snapshot is reached only for a fold-supply lane's
  association-sensitive fold, so a missing scope fails loudly instead of quietly reading the live setting.
- A build step that admits or emits on another thread re-opens the captured snapshot there.
- A nested scope with a different value THROWs.

The coverage census runs its REDUCE capability check as a separate top-level pass under
`ReassociatedFoldsScope(true)`:
- admitted under it but supplied under the process setting: REASSOCIATED-capable;
- admitted under both: exact.

(`GraphBackendRequest::capabilityOnly` means a pinned segment, not a census, and is not used for this.)

The permission is **process-wide today**. ADR-0167 routing has no per-graph property yet. When it gains one,
the per-graph override sets the value the build entry's `ReassociatedFoldsScope` opens with. That is the one
place to change. Nothing else changes.

On a device whose float arithmetic flushes subnormals (the active `FloatEnvironment`, `DeviceProfile.h`),
`LIBRARY_ORDER` is never chosen. The fold resolves as if the permission were off: native order if the lane
declares it, otherwise supplied. The §4 bound assumes gradual underflow. A flushing device can lose up to the
smallest normal of the accumulator type at every partial, which is an absolute error that the relative bound
does not cover when values cancel near zero. Such a device is declined rather than given a wider tolerance,
the same way `legality` already declines float MAX and MIN comparisons on a flushing device. Vulkan qualifies
once ADR-0177's subnormal arithmetic pass lands. It is enforced in one place, the dispatcher's admission resolution, the same way
`resolveProgramRegionMapping` enforces `approximateTranscendental` (ADR-0155 revision). No lane or vendor
statement reads it. `cpuIslandFoldSupplier` / `cpuIslandSupplier` (`CpuIslandSupplier.h:55-72`) are not a
second decision point: nothing in libnd4j calls them. The central save deletes them, so a later caller cannot
bring back a fold-order decision that differs from `resolvedFoldOrder`.

The permission is new, independent of the transcendental one:

| Layer | Name |
|---|---|
| C++ | `CoreConfig::reassociatedFoldsAllowed` |
| Java | `Environment.allowReassociatedFolds` |
| Environment variable | `ND4J_REASSOCIATED_FOLDS` |
| System property | `nd4j.reassociatedFolds` |

It is folded into the plan shape key and every island or artifact fingerprint, so a permitted and an
unpermitted plan never alias, and plan caches are never cleared to switch it (ADR-0167 plan-caching rule).
The permission is part of the DispatchEpoch fingerprint, so plan and island keys separate on it. OpenVINO's island
key mixes per-dispatch fields rather than the fingerprint, so it also mixes the island build's scope value. A per-graph override, once ADR-0167 routing has per-graph properties, will be a routing property
in that grammar, mixed into the same keys. No per-graph override exists today.

### 3. Placement makes the trade-off

With the permission on, a `LIBRARY_ORDER` lane is a candidate for the range in the normal AUTO order, and the
segment no longer splits at its reductions. With it off, today's behaviour holds exactly. When Stage 2 cost
scoring (ADR-0167) lands, it ranks these candidates like any other. Until then, the tier order and routing
rules decide. A graph that needs determinism (replay parity, golden tests, training-checkpoint reproducibility)
runs with the permission off for that graph.

### 4. Tests check the declared property

`KernelSpecLaneRowParityTest` keeps bit-exact comparison for every `NATIVE_ORDER` cell and for every cell run
with the permission off. A `LIBRARY_ORDER` cell run with the permission on is checked against the
reassociation bound instead of an arbitrary tolerance:

```
SUM:   |lane − native| ≤ 2 · γ_{n−1} · Σ|xᵢ|     (computed in DOUBLE on the host, per output element)
PROD:  |lane − native| ≤ 2 · γ_{n−1} · |p|       (p, the exact product, computed in DOUBLE on the host)
```

The oracle and the ledger branch on the monoid: judging a PROD against the SUM bound would be wrong.

Each library-order cell gets one of these outcomes:

| Outcome | When |
|---|---|
| `REASSOCIATED` | The range conditions hold and the result is within the bound. |
| `REASSOCIATED_RANGE` | The exact result, or any native-order partial, is 0, subnormal or ±Inf in the accumulator's range (f32 for f16/bf16). The bound does not apply there, because reassociation can overflow or underflow an intermediate that native's order does not. Both values are recorded. This is neither CONFIRMED nor DEFECT, and it has its own ledger column. |
| `DEFECT` | Everything else, including NaN against a number, unless one order produces Inf − Inf or 0 · Inf. |

The existing input generators stay unchanged. Shaping inputs so that an outcome cannot occur would hide the
outcomes the oracle exists to classify; it classifies whatever the inputs produce. Explicit range-crossing rows are added:

- an f32 PROD of [1e-30, 1e-30, 1e30, 1e30];
- a SUM that overflows with no cancellation.

`n` is the per-output fold count. γ uses the unit roundoff of the **accumulator** type, not of the storage
type: 2⁻²⁴ for an f32 accumulator, even when the storage is f16 or bf16. For f16 and bf16 storage, the bound
is taken in the compute type (f32, AggregateType), plus one storage rounding of the result: half an ulp of
f16 or bf16. Without that half-ulp term, a correct fold done in f32 and rounded once to storage would be
flagged. So a library-order emission must still widen f16 and bf16 to f32,
fold in f32, and narrow once at the end, holding the storage type against a plugin precision pass, as save A
does for OpenVINO. A library reduction that accumulates in f16 or bf16 exceeds this bound, and that is a
defect. A lane that declares both orders is checked in both modes: bit-exact with the permission off, and
against the bound with it on. Otherwise one of its two emitters would go untested. A signed-zero mismatch, where native's +0-seeded fold gives +0, is a DEFECT, as `NumericsPermission.h`
defines significant. The `APPROXIMATE` outcome class (ADR-0141) gains two siblings, `REASSOCIATED` and
`REASSOCIATED_RANGE`, so the coverage ledger reports these cells as admitted-with-property, never as exact.

### 5. Not in scope

- **NaN and tie rules** (`LibraryNanRule`, `LibraryTieRule`) and **MOMENTS**. They change values, not
  rounding: a NaN that wins, or a different argmax index. Lanes keep `supplyMonoid` for them, or fix them in
  lowering with masks or fix-ups, per the existing no-narrowing rule.
- **Integer SUM or PROD.** They are exact in any order; carrier exactness (`foldsThrough`) is unchanged.
- **Native-order emulation.** Emulation such as save A's OpenVINO CumSum construction stays wanted: it is
  how a lane earns `NATIVE_ORDER`, and therefore runs when the permission is off.

## Default

The user decided this on 2026-11-16: **the permission is OFF by default.** Today's numerics and all goldens
stay unchanged. Lanes gain the capability immediately, and a graph or process opts in. This follows ADR-0155's
precedent: permissions default off, and admitted paths are bit-exact unless permitted.

The default flips per artifact, never globally, and only when both of these hold for that artifact:

1. Bound-checked row parity (§4) is green in both modes for every lane that declares `LIBRARY_ORDER`.
2. A 250-token DSP benchmark with the permission on shows the segment-merge win over the permission-off run.

Making the default ON for inference was considered and rejected: every bit-exact consumer (DSP replay
parity, golden tests, row parity) would have had to opt out.

## Consequences

- oneDNN Graph and OpenVINO accept floating SUM and PROD in library order under the permission. MLX needs no
  permission: its ordered region (ADR-0185) folds in native order on every device, so it declares `NATIVE_ORDER`
  alone and its placement does not depend on the permission.
  Native-order emulation is no longer needed for a lane to *accept* these folds. It is what keeps a lane on
  the exact path when the permission is off:
  - OpenVINO keeps save A's emulation and adds a library-order ReduceSum, so it declares both orders.
  - c6a7a362's oneDNN Graph halving tree becomes optional: it would add `NATIVE_ORDER` for tree-ordered
    norm rows only.
- The supply verdict for order disappears from `legality` and `suppliedTokenOf`, and supplies remain only for
  real gaps. That is one fewer reason for segments to split.
- The coverage ledger gains `REASSOCIATED` cells. Row parity gains the bound check (§4).
- With the permission on, results depend on the lane chosen. That is the stated trade-off, and it is recorded
  per segment in the ADR-0167 `DSP_DIAG(BACKEND)` placement receipt.

## As built (outline items 1 and 2)

The Context above predates ADR-0184. When this was implemented, no lane supplied a fold for its order any more:
`supplyAssociationSensitiveFolds`, `supplyMonoid` for an order reason and `foldsInNativeOrder` had no callers.
A library-order lane declared `LibraryReduceSemantics::nativeFoldOrder = false` (oneDNN Graph, ACL, NNAPI), and
`reduceMonoidLegality` **declined** its floating SUM or PROD, which then ran on another lane. OpenVINO emits SUM in
native order always (its CumSum construction) and declines floating PROD through `coversMonoid`. The delegation
index rows (cuDNN, MIOpen, ACL, Accelerate ARGMAX/ARGMIN) reach the same function directly. The cuDNN value
REDUCE row (`CudnnReducePrimitive`) did not: its capability checked operands and axes only, so it admitted
library-order floating SUM and PROD (add, avg, mul, norm1, norm2) with no permission. It now declares
`kCudnnReduceSemantics` (`nativeFoldOrder = false`, NaN `SKIPS_TO_IDENTITY` for its `CUDNN_NOT_PROPAGATE_NAN`
MAX/MIN/AMAX launch) and calls the clause for every row. Those SUM and PROD rows therefore decline with the
permission off. MAX, MIN and norm_max decline at every floating dtype, because native keeps the first NaN
(ADR-0182). MIOpen registers no value SUM or PROD row. So the implementation differs from the outline:

- **One decision point.** The library-fold-order clause of `reduceMonoidLegality` (`ReduceContract.cpp`) resolves
  the §2 table for lane tables and delegation rows alike: permission off gives the decline it always gave
  (off-mode unchanged); permission on admits, unless `activeDeviceArithmeticFlushes()` (`DeviceProfile.h`).
  `nativeFoldOrder = false` is the `LIBRARY_ORDER` declaration; no `foldsInLibraryOrder` call was added.
- **Tagged admission.** `RouteVerdict::admitReassociated()` / `reassociated()`; the three-argument
  `TensorLaneTable::legality` returns it for an admitted emitted fold of that kind.
- **Removed.** `supplyAssociationSensitiveFolds`, `foldsInNativeOrder`, `associationSupplyReason`,
  `suppliesAssociationSensitiveFolds`, the order branch of `foldCarrierRejection` (an inexact carrier now always
  declines), the `Reduce:ASSOCIATION_SENSITIVE_FOLDS` op-list token, its `suppliedTokenOf` text sentinel, and the
  uncalled `CpuIslandSupplier.h` suppliers. Contraction supply is the MatmulContract admission
  (`matmulArgumentsReason`); this supersedes ADR-0141's passage on `cpuIslandContractSupplier`.
- **Scope.** `ReassociatedFoldsScope` pins one snapshot per DSP plan build (`NativeDynamicShapePlan::buildSegments`).
  `reassociatedFoldsPermitted()` inherits an open scope and, outside a build (one eager helper admission or one
  vendor-row capability check, which is its own build), reads the live setting. It does not throw when no scope
  is open: delegation capability checks are reached from eager dispatch, the DSP delegation backend and the census,
  and a throw there would break exact-path reductions. A nested scope with a different value still throws.
- **Emission.** A library-order lane always emits its library reduction; admission alone decides, so admission and
  emission cannot disagree, and no order is passed in token arguments.
- **Widening audit (item 3).** oneDNN Graph, ACL and NNAPI admit library-order folds over FLOAT32 only (NNAPI casts
  up first), and cuDNN folds HALF in FLOAT. No library-order fold accumulates in f16 or bf16.
- **Bound oracle (item 4).** No new oracle and no per-engine figure (2026-11-22, U49: the hand-written
  engine-keyed fold table was removed). `FoldUlpBounds.h` reads a `FoldOrder` off each registration: a lane is
  VENDOR exactly when its tensor table translates REDUCE with a library fold that is not native's order
  (`LibrarySemantics` with `nativeFoldOrder` false: oneDNN Graph, ACL, NNAPI); every other lane is FRAMEWORK; an
  eager vendor helper is VENDOR; native is FRAMEWORK, or the lane's own order on a descriptor artifact (Vulkan,
  TPU). `KernelCatalogComparison.assertFoldMatchesNative` is bit-exact when both orders are FRAMEWORK (and, for a
  recurrence, both contraction orders are too), else it holds the result to the worst-case envelope
  `foldCeilingUlp(family, dtype, n, aux) × unit × M` at the call's own length. The inventory prints
  `ENGINE_FOLD_ORDER` per lane and `NATIVE_FOLD_ORDER` once. `FoldUlpMeasurementTest` stays as a diagnostic.
  `-Dnd4j.reassociatedFolds` reaches the test JVM as `ND4J_REASSOCIATED_FOLDS` (`platform-tests/pom.xml`).
- **Not built.** The census REASSOCIATED-capable pass and ledger column of the outline: coverage counts what a lane
  implements, read from source, and this permission changes rounding, not what any lane implements.
- **Lane rows.** With the permission on, `KernelCatalogComparison.assertOutputMatches` sends a lane row of the
  SUM, MEAN, PROD, NORM1 or NORM2 family through `assertFoldMatchesNative` under the lane's own engine. M is taken
  over the row's axis arguments, or every dimension when it has none. A lowering lane's fold order is FRAMEWORK,
  so it stays bit-exact. With the permission off, nothing changes.

### Whole-space scans follow the lane's fold order (2026-11-24)

A whole-space (tensorized) lane plans a floating scan as one stage, because it has no thread or block to tile
across. That stage used to fold either one serial pass (a lane with `sequentialScanAxis`) or Hillis-Steele rounds,
whatever the lane's fold order. On a `DEVICE_BLOCK` lane (StableHLO and the reference lanes of a CUDA, Vulkan or
TPU artifact), native is `helpers/cuda/prefix.cu`'s tiled Kogge-Stone scan, so the two diverged from the third
element on (CUDA conformance: TENSOR/WHEN/F32 `MODE_DIVERGENCE`, cumsum of 8). The fold now follows the order:

- `HOST_CHUNKS`: one serial pass, as before (`scan_stage::tensorized::owesSerialFold`).
- `DEVICE_BLOCK`: `tiledKoggeStoneScan` (`ScanStageHooks.h`) folds native's association over whole tensors, at the
  `resolveScanBlock` geometry the streamed plan's SEGMENTS / TOTALS / STORE stages use. The line is padded to whole
  tiles with the identity and RESHAPEd to `[tiles, threads, items]`. Each round is one guarded combine
  (`combineWhereGraph`): the serial item fold, the Kogge-Stone thread rounds, the serial tile-carry fold, and the
  BROADCAST of the incoming values. Operand order and parenthesization are native's, so the result is bit-exact.
- AFFINE (`cumprod_bp`'s recurrence) is serial on both natives, so it is owed serially on every fold order
  (`owesSerialAffineFold`).

The program-primitive table states the new token need as `SCAN_FLOATING_MONOID_FOLD` (DTYPE) with
`LANE_FOLD_ORDER_DEVICE_BLOCK`: the WHOLE scan entry asks RESHAPE and BROADCAST.

## Implementation outline (after approval)

1. Add `NumericsPermission.h` `reassociatedFoldsPermitted` and `reassociatedFoldRejection`, the `CoreConfig`
   flag, the `Environment` and `ND4JSystemProperties` constants, and the preset exposure. Mix the flag into
   the plan key and the island and artifact fingerprints.
2. `KernelLaneTables.h`: add `foldsInLibraryOrder`, so the declared orders form a per-monoid set alongside
   `foldsInNativeOrder`. Make `legality` and `foldCarrierRejection` return the tagged admission. The
   dispatcher resolves it through `reassociatedFoldRejection` and the §2 table, and passes the chosen order
   to the lane in its token arguments. Update `suppliedTokenOf` to match, and delete the uncalled `CpuIslandSupplier.h` suppliers
   (`CpuIslandSupplierContract`, `cpuIslandFoldSupplier`, `cpuIslandSupplier`, `cpuIslandContractSupplier`).
   ADR-0141's 2026-10-22 passage on `cpuIslandContractSupplier` gets a superseded note: contraction supply is
   decided by the MatmulContract admission (`MatmulContract.cpp:838`, `matmulArgumentsReason`).
   OpenVINO's library-order ReduceSum emission is owned by 6263c9eb, the OpenVINO lane owner.
3. Migrate the lane declarations in the Context table, one lane per save, each with check_syntax across every
   configured backend.
4. `KernelSpecLaneRowParityTest`: add the §4 bound oracle and a `-Dnd4j.reassociatedFolds` matrix axis. Add
   `REASSOCIATED` to the ledger.
5. Validate with `--delta` on each backend, with the permission off (must be byte-identical to today) and on
   (bound-checked). Then run the 250-token DSP benchmark sweep for the segment-merge effect.
