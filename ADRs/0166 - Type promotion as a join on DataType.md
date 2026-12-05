# ADR 0166: Type promotion as a join on DataType

## Status

Proposed (2026-11-09). Core join and accumulator policy implemented on native `DataTypeUtils`
and Java `DataType`; `DataTypeUtils::pickPairwiseResultType` and
`Shape.pickPairwiseDataType(DataType, DataType)` delegate to them; both are cross-checked by a
new platform-tests golden gate.

Phase B (the migration of the inventoried decision sites) is **done** (2026-11-09) for the sites
below; the compile-time `promote_type`/`promote_type3` axis was folded in as a fourth decision site
on 2026-11-10 (superseding the original Decision 2 claim that it needed no change), and the items
still open are listed at the end of this section:

- **`ElementTypeTable.cpp`'s `kRows` (inventory #5) -- migrated.** Every dtype-fact column the join
  needs (`elementClass`, `storageBits`, `exponentBits`, `mantissaBits`) and BOOL's `valueBits`
  convention now derive from `DataTypeUtils` through `storageBitsOf`/`elementClassOf`/
  `valueBitsOf`/`exponentBitsOf`/`mantissaBitsOf`. `DataTypeUtils` gained the two unguarded
  type-fact accessors the table was missing, `storageBits` and `isFloatType`/`isUnsignedIntType`
  (same unguarded, type-fact-only contract as the phase-A `exponentBits`/`mantissaBits`).
  `canonicalNanBits` and `heldAs` stay table-local by Decision 3.
- **`Mmul.promoteMatmulOutputDataType` / native `matmulOutputType` (inventory #7/#8) -- migrated**
  to `DataType.resultType` / `DataTypeUtils::resultType`, closing the `HALF x BFLOAT16` and
  `FLOAT8 x FLOAT8_E5M2` non-symmetry and the mixed-signedness integer discard.
- **`FloatAccumulatorPolicy::NATIVE_AGGREGATE` (inventory #11) -- migrated**: `floatAccumulatorOf`
  returns `DataTypeUtils::accumulatorType(storage)` for that one enumerator. `WIDEN_HALF_BF16`,
  `DOUBLE_OR_FLOAT32` and `INTEGER_PROMOTING` stay separate by Decision 2, each with a comment
  naming the concrete disagreement.
- **`FloatAccumulatorPolicy::EXACT_DOUBLE_OR_FLOAT32` (inventory #11) -- added (2026-11-13)**: the
  narrower native float that holds every storage value exactly -- DOUBLE for DOUBLE and for
  INT32/UINT32/INT64/UINT64 (wider than FLOAT32's 24-bit significand), FLOAT32 otherwise. It is
  for computations that convert integer operand values (positions, indices) into float
  arithmetic, where `DOUBLE_OR_FLOAT32` would round those values past 2^24 before the first
  operation. Stated once in `AccumulatorPolicyTypes.h` (`exactDoubleOrFloat32Accumulator`, plus
  its compile-time twin `ExactDoubleOrFloat32AccT`, which `static_assert`s agreement on every
  integer storage). First user: fused_mrope. The native `MRopeAccT<T, P>` (CPU and CUDA) and
  `RotationContract.h`'s sectioned `computationType` now resolve through it. Before this, the
  sectioned contract stayed at FLOAT32 even for DOUBLE data that native computed in double, and
  `ShapeConstantStageHooks.h` mapped the section-assignment program unrestated at FLOAT32. The
  frequency base also stays double end to end now (`fusedMRoPE`'s `float freqBase` parameter
  narrowed the op's double tArg). Kept separate from `DOUBLE_OR_FLOAT32` by Decision 2: that
  policy's users (attention, norm, optimizer, sampler) read float storage, so for them the two
  agree; folding the two would widen their integer-storage cases with no such reader.
- **`simdOps::AggregateType<T>` (inventory #10) -- reconciled, FP8 included**: specializations for
  `float8_e4m3`/`float8_e5m2` and the four narrow integer types were added so the compile-time
  twin now agrees with `accumulatorType` for every arithmetic type (FP8 previously fell through
  the identity primary template).
- **The six `*_bp` gradient-dtype helpers** (`addBpGradientType`, `subtractBpGradientType`,
  `multiplyBpGradientType`, `divideBpGradientType`, `realDivBpGradientType`,
  `reverseDivideBpGradientType`, inventory #16) -- migrated**: their hand-written
  "narrow float -> FLOAT32" clause now reads `DataTypeUtils::accumulatorType` on the joined type.
  Behavior is identical for every input (FLOAT32/DOUBLE were already that function's identity
  cases and narrow integers never entered the float branch).
- **`promote_type`/`promote_type3` (inventory #13) -- migrated (2026-11-10), superseding the
  original Decision 2 claim that it was "already correct" and needed no change.** It had the same
  two defects `resultType` fixes (order-dependent `HALF`/`BFLOAT16` tie, mixed-signedness integer
  narrowing), just expressed as a single linear `type_rank<T>` comparison instead of
  `pickPairwiseResultType`'s old max-of-enum-id. `promote_type<T1,T2>` is now the compile-time
  image of `resultType`: `type_to_datatype<T>`/`datatype_to_type<DataType>` round-trip through the
  new dependency-free `dtypejoin::resultTypeJoin` (`array/DataTypeJoin.h`), which
  `DataTypeUtils::resultType` itself now delegates to -- one join implementation, consumed at both
  compile time and runtime. Unranked/unmapped types keep the original rank-max fallback. Gated by
  an exhaustive `HAS_*`-guarded `static_assert` grid in `type_promote.h`
  (`SD_ADR0166_PROMOTE_AGREES`, all 13x13 numeric pairs, plus a symmetry grid and four worked
  examples). `promote_type3`, the quantization-aware variant, the string-type specializations, and
  `has_type_rank` are unchanged.

Still open:
- `FLOAT8`/`FLOAT8_E5M2` `PairWiseTransform`/`SD_COMMON_TYPES_ALL_L` instantiation coverage
  (Migration order 3) -- investigated (2026-11-10), **not reachable today, left unwidened.** Every
  current FP8 consumer (`assign.cpp`/`assign.cu`'s `assignFp8_`, `modelopt_linear.h`/`.cu`'s
  weight-only-quantized-GEMM templates) already bypasses the generic
  `BUILD_SINGLE_SELECTOR`/`BUILD_DOUBLE_SELECTOR`-over-`SD_COMMON_TYPES_ALL`/`SD_PAIRWISE_TYPES_*`
  dispatch with hand-written, explicit `float8`/`float8_e5m2` dispatch; no declarable op's
  `DECLARE_TYPES` admits `FLOAT8`/`FLOAT8_E5M2` as an input to the generic pairwise/broadcast
  family. Widening `SD_COMMON_TYPES_ALL_L` (consumed by the large majority of declarable ops) for
  an unreachable pair is exactly the "template explosion" the list's own comment warns against;
  widening `SD_PAIRWISE_TYPES_*` alone is narrower in scope but still requires two new numbered
  lists (`_13`, `_14`) plus updating whatever consumer macro iterates the fixed `_0`..`_12` range,
  for the same zero behavioral benefit today. See `/tmp/adr0166-promote-type.md` for the full
  investigation; recommendation is to leave this open until a concrete op needs FP8 in the generic
  pairwise path, at which point the fix is mechanical and build-verifiable in one pass.
- The remaining per-op `DECLARE_SHAPE_FN` dtype picks (Migration order 5) -- partially done
  (2026-11-10): `mod_bp`, `floormod_bp`, `softmaxCrossEntropy`'s loss-division type,
  `swish_mul_bp`, `rms_norm_backward` (CPU and CUDA), `fused_rms_norm_swiglu`(`_bp`), and two
  `MatmulContract.cpp` sites (`RMS_NORM_LINEAR`, `FUSED_GEMM_SWIGLU`) migrated to a
  `pickPairwiseResultType` fold + `accumulatorType`, each verified float-kind-only reachable via
  the owning op's `DECLARE_TYPES` first. Remaining sites not yet audited.
- `integralPromotedComputeType` (`graph/kernelspec/impl/KernelExprMath.cpp`) and
  `integralPromotedCompute` (`graph/kernelspec/impl/KernelExprEmitter.cpp`) -- newly identified
  (2026-11-10) as two independently-maintained, logically-identical copies of raw C++ integral
  promotion (narrow integer types promote to `INT32`, wide integer types pass through unchanged),
  each file-local (anonymous-namespace, internal linkage). Not a `promote_type`/`resultType`
  consumer and not migrated to either -- plain C++ integral promotion is a different rule from
  this ADR's join (it never changes *kind*, only integer width) -- but a straightforward
  consolidation to a single shared header function was identified and left for the owning agent to
  apply, since both files were locked for concurrent editing during this pass. See
  `/tmp/adr0166-promote-type.md` for the exact consolidation.

## Related ADRs

- Extends ADR-0154 (Central element types, conversion compositions and reduction identity):
  `ElementTypeTable`'s per-dtype property table is the closest existing analog to the join's
  property needs, and this ADR resolves the overlap between the two.
- Extends ADR-0165 (Every dtype transition is one ConversionRule node): that ADR centralizes
  *explicit* conversions (`CONVERT`, cast nodes); this one centralizes the *decision* of which
  dtype a pairwise/broadcast/accumulation operation produces, which is a different question
  (`conversionRuleOf(from, to)` already assumes `to` is known; `resultType` is what decides `to`
  in the first place for the pairwise/broadcast family).

## Context

### The problem

Dtype promotion is expressed imperatively as "max of enum ids" in the single most central
promotion function, and the same decision is re-implemented, independently, at every layer of the
stack: native shape functions, Java dtype-inference, and the KernelSpec compiled-backend layer.
The native `sd::DataType` enum's values are declaration order, not precision order
(`libnd4j/include/array/DataType.h:27-53`): `BOOL=1, FLOAT8=2, HALF=3, FLOAT32=5, DOUBLE=6,
INT8=7, ..., UINT8=11, ..., BFLOAT16=17, FLOAT8_E5M2=19`. Any comparison of two of these values as
plain integers ranks precision by accident of declaration order, not by actual width or format:

- `FLOAT32(5)` vs `BFLOAT16(17)`: raw max picks **BFLOAT16**, a narrower, lower-precision type.
- `INT64(10)` vs `UINT8(11)`: raw max picks **UINT8**, an 8-bit type, for a pair that includes a
  64-bit operand.

This "max of raw ids" bug was independently present, until this change, in:

- **Native**: `DataTypeUtils::pickPairwiseResultType` (`libnd4j/include/array/impl/DataTypeUtils.cpp:124-151`,
  pre-change), via `auto sd_max = [](DataType x, DataType y){ return x > y ? x : y; };` applied
  directly to the enum.
- **Java**: `Shape.max` (`nd4j/.../api/shape/Shape.java:3628-3634`, pre-change) was *just* changed
  by a prior pass (uncommitted, same working tree) from comparing the Java enum's own ordinal (a
  third, independently-wrong ordering) to `typeX.toInt() >= typeY.toInt()` -- i.e. to mirror
  native's id ordering exactly. That prior fix made Java agree with native, but on the *same* bug:
  both now compute `FLOAT32 x BFLOAT16 = BFLOAT16` and `INT64 x UINT8 = UINT8` identically. Making
  two drifted implementations agree with each other is not the same as either of them being
  correct, and the project's own `WIDEN, NEVER NARROW` rule is violated by both, unconditionally,
  before this change.

The same shape of duplication recurs at every other layer:

| # | Site | File:line | Policy it implements | Keyed by |
|---|---|---|---|---|
| 1 | `DataTypeUtils::pickPairwiseResultType` | `array/impl/DataTypeUtils.cpp:124` (pre-change) | pairwise/broadcast result type | native `DataType` enum, raw `>` |
| 2 | `Shape.pickPairwiseDataType(DataType,DataType)` / `Shape.max` | `nd4j-api/.../shape/Shape.java:3628,3668` (pre-change) | same, Java side | `DataType.toInt()`, raw `>=` |
| 3 | `Shape.isR`/`Shape.isZ` | `Shape.java:3620-3626` | float/"integer-like" kind test used by #2 and by the weak-scalar overload | hand-written `==` chain, **missing `FLOAT8`/`FLOAT8_E5M2`** (disagrees with `DataType.isFPType()`, which has both) |
| 4 | `Shape.pickPairwiseDataType(DataType,Number)` | `Shape.java:3636-3657` | weak-scalar promotion (NumPy-style: a same-kind Java literal never upgrades the array's dtype) | `Shape.isR`/`isZ` (see #3's gap) before this change |
| 5 | `ElementTypeTable` (`kRows`) | `graph/kernelspec/impl/ElementTypeTable.cpp:37-54` | per-dtype `ElementClass`, `storageBits`, `valueBits`, `exponentBits`, `mantissaBits`, `hasInfinity`, `canonicalNanBits`, `heldAs` | a hand-written literal table, parallel to `DataTypeUtils::isR`/`isZ`/`isU`/`isB`/`sizeOf` |
| 6 | `DataTypeUtils::isR`/`isZ`/`isU`/`isB`/`isS` | `array/DataTypeUtils.h:110-118,235-297` | float / "not float, bool or string" / unsigned / bool / **string** kind tests | hand `#ifdef`-guarded `==` chains; `isS` means "is a string type", not "is signed" -- a naming collision with `ElementTypeInfo::isSigned()` (#5's table), which means the opposite thing |
| 7 | `Mmul.promoteMatmulOutputDataType` | `nd4j-api/.../ops/impl/reduce/Mmul.java:453-458` | matmul contraction-output type ("contraction output" in the task brief) | `DataType.isFPType()` (correct) + `width()`, first-operand tiebreak |
| 8 | native `matmulOutputType` | `libnd4j/include/ops/declarable/helpers/matmul.h:112-120` | same rule, explicitly kept in lockstep with #7 by its own doc comment | `DataTypeUtils::isR` + `sizeOf()`, first-operand tiebreak |
| 9 | native `mixedGemmComputeType` | `matmul.h:122-129` | 3-ary GEMM compute type when no typed BLAS path covers the combination | `DataType==DOUBLE` / `isR` only; INT64 unconditionally for "all integer" (ignores width/signedness) |
| 10 | `simdOps::AggregateType<T>` | `libnd4j/include/ops/op_types.h:213-252` | per-type accumulator (C++ template, keyed by C++ type) | explicit specializations per C++ type |
| 11 | `FloatAccumulatorPolicy` / `floatAccumulatorOf` | `graph/kernelspec/MatmulContract.h:261-300` | **five** distinct named accumulator-widening policies (`WIDEN_HALF_BF16`, `DOUBLE_OR_FLOAT32`, `EXACT_DOUBLE_OR_FLOAT32`, `INTEGER_PROMOTING`, `NATIVE_AGGREGATE`), used across einsum/im2col/recurrent-scan/reduce/attention/norm/optimizer/sampler/scatter contracts | `DataType` + policy enum |
| 12 | `KernelComputeType` | `graph/kernelspec/KernelSpec.h:179-230` (not fully reproduced here) | per-signature compute-type *strategy selector* (`NATIVE_FLOAT`, `DOUBLE`, `INTEGRAL`, `OUTPUT`, `PROMOTED`, `OUTPUT_AGGREGATE`, ...) | enum, not itself a `DataType` function |
| 13 | `sd::math::promote_type` / `promote_type3` | `libnd4j/include/types/type_promote.h` (used by `SD_PROMOTE_FUNC` in `templatemath.h`: `sd_max`, `sd_min`, `sd_add`, `sd_subtract`, `sd_multiply`, `sd_divide`, `sd_eq`) | compile-time C++ *type-trait* promotion for scalar math expressions | C++ type, not a runtime `DataType` value; `type_rank<T>`'s single linear rank gives `HALF`/`BFLOAT16` the *same* rank and breaks the tie order-dependently, and narrows on mixed integer signedness -- the same two defects this ADR fixes at runtime, not an independently-correct implementation. Redefined as the compile-time image of `resultType` (Decision 2); see `array/DataTypeJoin.h` |
| 14 | `BaseTransformStrictOp.calculateOutputDataTypes` | `nd4j-api/.../ops/BaseTransformStrictOp.java:166-177` | defers to native when available, else FP-only passthrough -- not a join, no change needed | `DataType.isFPType()` |
| 15 | `BaseDynamicTransformOp.calculateOutputDataTypes` | `nd4j-api/.../ops/impl/transforms/BaseDynamicTransformOp.java:55-60` | delegates to `Shape.pickPairwiseDataType` already -- fixed transitively by this change | -- |
| 16 | Per-op `DECLARE_SHAPE_FN` dtype picks | scattered across `ops/declarable/generic/**/*.cpp` | op-local, ad hoc | varies per op; not inventoried exhaustively (see Migration order) |

Site #2's cast-to-common-type usage confirms what the join's result is actually used for: it is
**not** a direct `(X, Y) -> Z` compiled-kernel selector. `tensormmul.cpp:114-119` is representative
of the real pattern: `auto higherType = DataTypeUtils::pickPairwiseResultType(a->dataType(),
b->dataType()); if (a->dataType() != higherType) { aCast = a->cast(higherType); a = aCast; }` --
mixed-dtype operands are cast to the resolved common type, then the kernel always runs at a single
dtype `Z == Z == Z`. This matters for the instantiation-coverage question below: the join's answer
must itself have a same-type kernel, not a cross-type one.

### Instantiation coverage

`libnd4j/include/types/types.h` defines the PairWiseTransform family's instantiation lists as
`SD_PAIRWISE_TYPES_0` through `SD_PAIRWISE_TYPES_12` (`types.h:1648-1660`) -- **13 same-type
diagonal entries** (`TTYPE_FLOAT16_FLOAT16_FLOAT16`, `TTYPE_FLOAT_FLOAT_FLOAT`,
`TTYPE_DOUBLE_DOUBLE_DOUBLE`, `TTYPE_INT8_INT8_INT8`, `TTYPE_INT16_INT16_INT16`,
`TTYPE_UINT8_UINT8_UINT8`, `TTYPE_INT32_INT32_INT32`, `TTYPE_BOOL_BOOL_BOOL`,
`TTYPE_LONG_LONG_LONG`, `TTYPE_BFLOAT16_BFLOAT16_BFLOAT16`, `TTYPE_ND4JULONG_ND4JULONG_ND4JULONG`,
`TTYPE_UINT32_UINT32_UINT32`, `TTYPE_UINT16_UINT16_UINT16`) plus one `(X, BOOL, X)` entry per same
list -- **zero cross-type `(X, Y, Z)` entries for X != Y**, confirming the cast-first architecture
above. `SD_COMMON_TYPES_ALL_L` (`types.h:565,638`) enumerates the same 13 types for the general
transform/cast family. **Neither list has an entry for `FLOAT8` or `FLOAT8_E5M2`.** This is a
pre-existing gap, not one this change introduces: a same-type `FLOAT8 + FLOAT8` pairwise op already
has no compiled PairWiseTransform kernel today (the `typeX == typeY` identity branch of the join
returns `FLOAT8` unchanged, and there is nothing downstream to execute it). The new join's
`narrowestFloatCovering` can also legally *answer* `FLOAT8`/`FLOAT8_E5M2` (for same-type pairs or
`FLOAT8 x BOOL`-shaped kind differences), so this gap is worth closing, but closing it is a
selective-rendering/codegen change outside this ADR's scope -- see Migration order. Every other
join answer (`HALF`, `BFLOAT16`, `FLOAT32`, `DOUBLE`, the 8 integer types) already has a diagonal
entry in both lists, so the join introduces no *new* instantiation gap for the pairwise/broadcast
family.

## Decision

### 1. The lattice

Promotion is a join on `DataType`'s own kind lattice: **bool < integer < float**.

- **Different kind:** the higher-kind operand wins, *unchanged*. This is the existing, intentional
  framework rule (a float category outranks an integer one regardless of the integer's width) --
  not something this change alters. `BOOL x INT64 = INT64`; `HALF x INT64 = HALF`. (A
  width-aware integer-vs-float rule was considered and rejected: no float type exactly represents
  every `INT64`/`UINT64` value either, so "widen the float to cover the integer" has no clean
  stopping point, and the task's own literal lattice spec -- `bool < integer < float` with no
  further qualifier -- already matches the current, un-flagged behavior at the kind boundary. Only
  the *within-kind* rules were buggy and are fixed here.)
- **Both float:** the result is the narrowest float type whose exponent bits *and* mantissa bits
  both dominate both operands'. Two floats where neither dominates the other (`HALF`'s (5, 10) vs
  `BFLOAT16`'s (8, 7); `FLOAT8`'s (4, 3) vs `FLOAT8_E5M2`'s (5, 2)) climb to the narrowest type that
  dominates both: `HALF x BFLOAT16 = FLOAT32` (the task's own worked example -- `FLOAT32`'s (8, 23)
  is the first type in ascending storage order that dominates both (5,10) and (8,7); `HALF` itself
  doesn't dominate `BFLOAT16`, nor the reverse). `FLOAT8 x FLOAT8_E5M2` similarly needs a type with
  exponent >= 5 *and* mantissa >= 3; `HALF` (5, 10) and `BFLOAT16` (8, 7) both individually qualify
  but neither dominates the other, so the deterministic "narrowest type in a fixed ascending order"
  walk lands on `FLOAT32`, not either of them -- picking between two incomparable 16-bit candidates
  arbitrarily would make the join depend on which 8-bit pair was being joined, which is not
  deterministic in the sense this ADR requires.
- **Both integer, same signedness:** the wider one wins (by byte width).
- **Both integer, mixed signedness:** the smallest signed type with strictly more value bits than
  the unsigned operand, widened again if that would still narrow the given signed operand (e.g.
  `UINT8 x INT8 = INT16`; `UINT8 x INT64 = INT64`, because `INT64` already covers `UINT8` and the
  nominal "smallest wider signed type" (`INT16`) must never narrow the *other*, already-wider signed
  operand). **`UINT64` vs any signed type has no signed type strictly wider than 64 bits** (no
  `INT128`): this escalates out of the integer kind entirely, to **`DOUBLE`**, matching NumPy's
  `int64`/`uint64` mixed-type answer. This is a deliberate, acknowledged inexactness (`DOUBLE`'s
  53-bit mantissa cannot represent every `INT64`/`UINT64` value exactly either), accepted because
  (a) the task explicitly sanctions it as an alternative to outright rejection, (b) it is strictly
  better than the pre-change behavior, which for `INT64 x UINT8` returned `UINT8` -- an 8-bit type
  for a pair including a 64-bit operand -- and (c) throwing here would be a bigger behavior change
  than returning *some* usable (if inexact at the extreme end) dtype, for a combination
  (`UINT64` paired with a signed integer) that is rare in practice.

### 2. Named policies, on `DataType`/`DataTypeUtils`

No new class. Per the task's explicit direction, the join and its named policies are methods on
the existing `DataType` abstraction, on both sides:

- **`resultType(other)`** (`DataType.resultType`, `DataTypeUtils::resultType`): the join above.
  `pickPairwiseResultType`/`Shape.pickPairwiseDataType(DataType,DataType)` are now a one-line
  delegation to it.
- **Weak scalar** (`Shape.pickPairwiseDataType(DataType,Number)`): unchanged in *behavior*
  (kept exactly, per the task's direction to preserve weak-scalar semantics), but its two
  early-return kind checks now read `typeX.isFPType()` / `typeX.isIntType()` (`DataType`'s own,
  already-correct, pre-existing predicates) instead of this class's local `isR`/`isZ`, which were
  missing `FLOAT8`/`FLOAT8_E5M2` (see inventory #3). `Shape.isR`/`isZ` themselves are untouched --
  `BaseOp.java` calls them directly (2 call sites), so removing or correcting them in place is a
  phase-B migration, not a phase-A rename-in-place.
- **`accumulator()`** (`DataType.accumulator`, `DataTypeUtils::accumulatorType`): narrow floats
  widen to `FLOAT32`, `DOUBLE` stays `DOUBLE`, narrow integers (`INT8/16`, `UINT8/16`) widen to
  their 32-bit same-signedness counterpart, everything else (`INT32/64`, `UINT32/64`, `BOOL`) is its
  own accumulator. This is **exactly** `simdOps::AggregateType<T>::type` (inventory #10) and
  **exactly** `FloatAccumulatorPolicy::NATIVE_AGGREGATE` (inventory #11; that enumerator's own doc
  comment, `MatmulContract.h:289-293`, independently states the identical rule and cites
  `op_types.h`'s `AggregateType`). `accumulator()` is the one new canonical, `DataType`-keyed
  expression of a rule two independent mechanisms already agreed on; it deliberately preserves
  `BOOL -> BOOL` (not C++'s own `bool -> int` integral promotion) because `ReduceContract.h`'s
  SUM/PROD-to-MAX/MIN rewrite depends on `AggregateType<bool>::type == bool`
  (`op_types.h:231-233`'s own comment) -- a documented, intentional disagreement with raw C++
  integral promotion that `accumulator()` preserves rather than "fixes".
- **Contraction output** (`Mmul.promoteMatmulOutputDataType` / native `matmulOutputType`,
  inventory #7/#8): **not unified with `resultType`**, and not changed by this ADR. They are
  close -- same kind rule (float beats integer outright), same "wider wins" idea within a kind --
  but they compare by byte *width* alone for the float-vs-float case, not by `resultType`'s
  exponent/mantissa domination, and they break width ties by *first operand* rather than
  `resultType`'s deterministic climb. Concretely, `matmulOutputType(HALF, BFLOAT16)` returns `HALF`
  today (both 2 bytes, first operand wins the tie) while `matmulOutputType(BFLOAT16, HALF)` returns
  `BFLOAT16` -- **not symmetric**, and narrower than `resultType`'s `FLOAT32` answer for the same
  pair. The same disagreement exists for `FLOAT8 x FLOAT8_E5M2` (1 byte each). This is a real,
  if obscure (HALF-vs-BFLOAT16 or FP8-variant mixed-dtype matmul is an edge case), latent bug in
  both the native and Java contraction-output rule, independently confirmed identical in both
  languages. Fixing it by delegating to `resultType` is listed in Migration order, not done here,
  because it changes `Mmul`'s output dtype for that specific edge case and `Mmul.java`/`matmul.h`
  are not among the integration points the task scoped for phase A.
- **`KernelComputeType`** (inventory #12) and **`mixedGemmComputeType`** (inventory #9) are
  related but stay separate: they are *strategy selectors* (an enum choosing among several
  policies, or a 3-ary rule with its own deliberately coarser "ignore signedness/width, use INT64
  for all-integer" contract), not a `DataType`-keyed join or per-type function. `KernelComputeType`'s
  `NATIVE_FLOAT`/`INTEGRAL` enumerators conceptually mirror `accumulator()`'s float-side and
  integer-side rules respectively (with the same documented `BOOL` exception on the integer side:
  `INTEGRAL` promotes `BOOL` to `INT32` the way raw C++ does, while `accumulator()`/`NATIVE_AGGREGATE`
  deliberately do not), but `KernelComputeType` governs per-signature compiled-body dispatch and is
  out of scope for a `DataType` method.
- **`promote_type`/`promote_type3`** (inventory #13) -- **superseded; this claim was wrong.** A
  different *axis* (compile-time C++ type trait, not a runtime `DataType` function) serving an
  analogous purpose for scalar math expressions, but it is driven by `type_rank<T>`, a single
  linear "precision rank" integer per C++ type. `HALF` and `BFLOAT16` have the *same* rank (both
  16-bit floats), so `promote_type<T1,T2>`'s rank-max comparison breaks that tie by whichever
  operand's rank happens to compare `>=` the other's in `T1`'s position -- the identical
  order-dependent-tie defect this ADR fixes in `pickPairwiseResultType`, not an independent, already
  -correct implementation of the same rule. The same rank-max approach also narrows on mixed
  integer signedness (e.g. a signed/unsigned pair resolves to whichever has the higher raw rank
  value, not "smallest signed type strictly wider than the unsigned operand"), the second defect
  this ADR fixes. `resultType` is not "designed to agree with it" after all; `promote_type<T1,T2>`
  is now redefined as the compile-time image of `resultType`: each operand's C++ type maps to its
  `DataType` (`type_to_datatype<T>`, mirroring `type_rank<T>`'s existing `HAS_*`-guarded
  specialization pattern), the shared join core computes the answer
  (`dtypejoin::resultTypeJoin`, `array/DataTypeJoin.h` -- the same constexpr function
  `DataTypeUtils::resultType` now delegates to at runtime, so there is exactly **one** 
  implementation of the lattice, not two independently-maintained copies), and the answer's
  `DataType` maps back to a C++ type (`datatype_to_type<DataType>`). For the rare unranked type
  that reaches this specialization without a `type_to_datatype`/`datatype_to_type` round trip
  (`has_type_rank<T>::value` is true for any type with *no* `type_rank` specialization at all,
  since the primary template's sentinel rank of `-1` still satisfies the `>= -10` SFINAE guard --
  e.g. an FP8 struct with no explicit rank), `promote_type` falls back to the original rank-max
  comparison unchanged, so no previously-compiling instantiation is removed. `type_promote.h`
  gained an exhaustive, `HAS_*`-guarded `static_assert` grid (`SD_ADR0166_PROMOTE_AGREES`,
  all 13x13 numeric-type pairs) proving every mapped pair's compile-time answer equals
  `resultTypeJoin`'s runtime answer, plus a symmetry grid and four hand-worked examples
  (`HALF x BFLOAT16` both orders, `INT8 x UINT16`, `INT64 x UINT64`) -- this is the new, permanent
  gate for the claim this bullet used to make informally. `promote_type3`,
  `promote_type3_quantization_aware`, the string-type specializations, and `has_type_rank` itself
  are all unchanged.
- **`type_promote.h` cannot include `DataTypeUtils.h`/`types.h` directly**: both transitively
  include `types/float16.h`/`types/bfloat16.h`, which each include `type_promote.h` for their own
  mixed-operand operator templates -- a real `#include` cycle that would leave `float16`/`bfloat16`
  incomplete at the point `DataTypeUtils.h` needs them complete. `array/DataType.h` (the bare enum,
  zero `#include`s) is the one dependency both the runtime join (`DataTypeUtils.cpp`) and the
  compile-time join (`type_promote.h`) can share without reintroducing it; `array/DataTypeJoin.h`
  depends on nothing but `DataType.h` for exactly this reason, restating (with a comment pointing
  at the originals) five small, stable leaf per-dtype-fact functions (`exponentBits`,
  `mantissaBits`, `storageBits`, `isFloatKind`, `isUnsignedIntKind`) that already exist in
  `DataTypeUtils.h` -- an explicit, documented duplication of facts, not of the join logic itself,
  traded for keeping both call sites acyclic.

### 3. One per-dtype property source

`ElementTypeTable.h`/`.cpp` (`graph/kernelspec/`, ADR-0154) is the closest existing analog to the
property table the join needs: it already has exponent/mantissa bits, which `DataTypeUtils` did
not have at all before this change. The two property sources overlap: `ElementTypeTable`'s
`ElementClass`/`storageBits` duplicate `DataTypeUtils::isR`/`isZ`/`isU`/`isB`/`sizeOf`
independently (inventory #5 vs #6).

**Direction, and why:** `array/` (where `DataType`/`DataTypeUtils` live) is a lower layer than
`graph/kernelspec/` (where `ElementTypeTable` lives) -- `ElementTypeTable.h` already
`#include <array/DataType.h>`, and `array/` cannot depend on `graph/kernelspec/` without inverting
that (and creating a cycle, since the reverse `#include` already exists). So the consolidation
can only run one way: **`DataTypeUtils` is the one per-dtype property source; `ElementTypeTable`
reads from it**, not the other way around. This ADR therefore adds the two primitives
`ElementTypeTable` was missing -- `DataTypeUtils::exponentBits`/`mantissaBits` -- plus
`DataTypeUtils::isIntegerType` (a precise integer check; `isZ`'s existing, looser "not float, bool
or string" contract is left exactly as-is for its other callers) to the lower layer, exactly
mirroring the existing `isR`/`isU`/`isB` header-inline style.

What moves down (now exists on `DataTypeUtils`, new): `exponentBits`, `mantissaBits`,
`isIntegerType`. What stays `ElementTypeTable`-local (backend/KernelExpr-specific, not a promotion
property): `canonicalNanBits` (device float-narrowing policy), `heldAs` (the KernelExpr
NATIVE_FLOAT compute-widening contract -- numerically similar to `accumulator()`'s float case but a
distinct, compiled-backend-specific concept, not re-derived from it), `valueBits` for `BOOL`
specifically (the "1-bit truth value" convention is a KernelExpr compute-width concept, not a
`DataType` fact -- `DataTypeUtils::sizeOf(BOOL)` already gives the correct 8-bit *storage* width),
and every spelling adapter (`mlirElementSpelling`, `cudaCElementSpelling`, `ptxMemorySuffix`, ...).

**Not done in this pass:** rewriting `ElementTypeTable.cpp`'s `kRows` literal table to compute its
`elementClass`/`storageBits`/`exponentBits`/`mantissaBits` fields from the new `DataTypeUtils`
accessors instead of repeating the same literals. The literal values already agree exactly (verified
by hand against every row: `HALF` (16, 16, 5, 10), `BFLOAT16` (16, 16, 8, 7), `FLOAT32` (32, 32, 8,
23), `DOUBLE` (64, 64, 11, 52), `FLOAT8` (8, 8, 4, 3), `FLOAT8_E5M2` (8, 8, 5, 2) all match the new
`exponentBits`/`mantissaBits` exactly, and `storageBits` already equals `DataTypeUtils::sizeOf(type)
* 8` for every row), so this is a mechanical, no-behavior-change edit -- but it touches a table that
every compiled backend lane (CPU-MLIR, Triton, Vulkan, StableHLO/PJRT, NVRTC/PTX, oneDNN, ...) reads,
and this change's scope is explicitly "no builds" (syntax-check only). Doing a no-behavior-change
edit to a widely-read backend table without being able to build any of those lanes is a worse
risk/reward trade than doing it in its own pass with the real build + `kernelspec_gate.sh`. It is
the first item in Migration order, with the exact derivation mapping above intended to make it
mechanical.

### 4. The golden gate

`TypePromotionJoinConsistencyTest` (`platform-tests/.../autodiff/samediff/`, next to
`KernelSpecCatalogConsistencyTest`, same package) parses two new line families
`formatKernelSpecCatalogReport` (`KernelSpecConsistency.cpp`) emits -- `promote policy=RESULT_TYPE
a=<ord> b=<ord> result=<ord>` for every ordered pair, and `promoteUnary policy=ACCUMULATOR a=<ord>
result=<ord>` for every one of the 15 arithmetic `DataType`s (`BOOL`, 8 integer types, 6 float
types; native ordinals, which `DataType.fromInt`/`toInt` already round-trip exactly) -- and for
each line:

- asserts Java's `DataType.resultType`/`accumulator` produces the identical answer;
- independently re-derives "never narrower than either operand" from `DataType`'s own primitive
  properties (`isFPType`/`isIntType`/`width`/`exponentBits`/`mantissaBits`), not by re-running the
  join's own algorithm, so a bug shared by both the production code and a test that merely
  restates it cannot pass silently;
- asserts `resultType` is symmetric;
- asserts every one of the 15x15 ordered pairs, and all 15 unary accumulator answers, were actually
  reported (an emitter regression that silently drops rows fails this, not just a wrong value).

## Consequences

- `pickPairwiseResultType`/`Shape.pickPairwiseDataType(DataType,DataType)` now agree with each
  other **and** are each individually correct for `FLOAT32 x BFLOAT16` (-> `FLOAT32`, not
  `BFLOAT16`) and `INT64 x UINT8` (-> `INT64`, not `UINT8`) -- the two concrete regressions in the
  problem statement.
- **Behavior change, called out explicitly:** the pre-change integer branch of
  `pickPairwiseResultType`/`Shape.pickPairwiseDataType` consulted
  `Environment.precisionBoostAllowed()`/`Nd4j.isPrecisionBoostAllowed()`, returning the unwidened
  first operand when disabled (e.g. `INT8 x INT64 = INT8` -- narrower than one operand, a direct
  violation of "widen, never narrow"). `resultType` does not consult this flag and always widens.
  This is intentional, not an oversight: the project rule is unconditional, and the task's own
  required test (no result narrower than either operand) is impossible to satisfy for the
  disabled-boost case under the old rule. `Environment.precisionBoostAllowed()`/
  `Nd4j.isPrecisionBoostAllowed()` themselves are untouched; only the pairwise-result-type call
  sites stop consulting them for this one decision.
- `Shape.max` (native-id-mirroring, added just before this change) and the Java
  `pickPairwiseDataType(DataType,DataType)` body it supported are deleted; nothing else in
  `Shape.java` called `max`.
- `Shape.isR`/`isZ` are unchanged (still missing `FLOAT8`/`FLOAT8_E5M2`, still used by
  `BaseOp.java`); only their use *inside* `pickPairwiseDataType`'s two overloads is replaced.
  (Migration order item 4, below, later migrated and deleted both of them.)
- No change to `DataTypeUtils::isR`/`isZ`/`isU`/`isB`/`isS`, `ElementTypeTable`, `Mmul`/
  `matmulOutputType`/`mixedGemmComputeType`, `AggregateType`, `FloatAccumulatorPolicy`, or
  `KernelComputeType`. All are inventoried above with their exact relationship to the new
  join/accumulator, for the phase-B migration below.
- **`promote_type`/`promote_type3` -- changed, superseding this ADR's original Decision 2 claim
  that no change was needed.** `promote_type<T1,T2>` for any pair of C++ types both mapped to a
  `DataType` (all 13 numeric types plus platform aliases) is now the compile-time image of
  `resultType`/`resultTypeJoin`, closing the same `HALF x BFLOAT16` tie-break and mixed-signedness
  defects at compile time that `resultType` closes at runtime. Unranked/unmapped types fall back to
  the original rank-max comparison unchanged. See Decision 2 and `array/DataTypeJoin.h`.

## Migration order (phase B)

1. **`ElementTypeTable.cpp`'s `kRows`**: source `elementClass`/`storageBits`/`exponentBits`/
   `mantissaBits` from `DataTypeUtils::isR`/`isB`/`isU`/`isIntegerType`/`sizeOf`/`exponentBits`/
   `mantissaBits` instead of the parallel literal table (Decision 3's exact mapping). Requires a
   real native build across every lane and `tools/agent-workflow/kernelspec_gate.sh`.
   **Done** (2026-11-09): via the two new unguarded `DataTypeUtils` type-fact accessors
   (`storageBits`, `isFloatType`/`isUnsignedIntType`) rather than the guarded `isR`/`isU`, since a
   dtype fact must not depend on `HAS_*` selective rendering. Literal values are bit-for-bit
   identical to the table they replace; the lane build + gate still need running.
2. **`Mmul.promoteMatmulOutputDataType` / native `matmulOutputType`**: delegate to `resultType`,
   fixing the `HALF x BFLOAT16` / `FLOAT8 x FLOAT8_E5M2` non-symmetry (Decision 2's "contraction
   output" note). Needs a matmul correctness pass (DSP regression gate), since it changes output
   dtype for that specific edge case. **Done** (2026-11-09) in both languages; the matmul/
   mixed-signedness-integer correctness pass is still owed.
3. **`FLOAT8`/`FLOAT8_E5M2` PairWiseTransform + `SD_COMMON_TYPES_ALL` instantiation gap**: add the
   two missing diagonal entries (`types.h`'s `SD_PAIRWISE_TYPES_*`, `SD_COMMON_TYPES_ALL_L`) so a
   same-type FP8 pairwise op has a kernel to run. Pre-existing gap, not introduced by this change,
   but now precisely located (Context, "Instantiation coverage"). **Investigated, left open**
   (2026-11-10): confirmed unreachable through the generic declarable-op dispatch -- every current
   FP8 consumer already hand-dispatches `float8`/`float8_e5m2` explicitly rather than going through
   `SD_COMMON_TYPES_ALL`/`SD_PAIRWISE_TYPES_*`. Widening either list now would be a real, broad
   (`SD_COMMON_TYPES_ALL_L`) or structurally invasive (`SD_PAIRWISE_TYPES_*`'s fixed `_0`..`_12`
   numbering) header change for zero reachable benefit, with no way to build-verify it under this
   pass's no-build constraint. Left for a future pass triggered by a concrete op that actually needs
   FP8 in the generic pairwise path.
4. **`Shape.isR`/`isZ`**: migrate the two `BaseOp.java` call sites to `DataType.isFPType()`/
   `isIntType()`, then delete the local, FP8-blind duplicates. **Done** (2026-11-09): both
   `BaseOp.extraArgsDataBuff` call sites migrated; `Shape.isR`/`isZ` deleted (no other caller in
   `nd4j/` or `deeplearning4j/`). `BaseOp.getFinalResult`'s `z.isR()`/`z.isZ()` are the unrelated
   `INDArray` instance methods (`BaseNDArray.java`), not this pair, and are out of this item's scope.
5. **Per-op `DECLARE_SHAPE_FN` dtype picks** (inventory #16): audit op-by-op; each site that
   duplicates a pairwise/broadcast decision `resultType` now owns should delegate to it. Not
   enumerated exhaustively here -- this is the "~100 places" the problem statement names, and
   auditing all of them is the actual phase-B mass migration this ADR's phase A explicitly excludes.
   **Partially done** (2026-11-09, extended 2026-11-10): the six `*_bp` gradient helpers
   (`addBpGradientType` and its `subtract`/`multiply`/`divide`/`realdiv`/`reversedivide` siblings)
   now take their float widening from `DataTypeUtils::accumulatorType`. Also migrated
   (2026-11-10), each verified float-kind-only reachable via the owning op's `DECLARE_TYPES` before
   migrating: `mod_bp`/`floormod_bp`'s gradient-type helpers (`broadcastable/mod.cpp`,
   `broadcastable/floormod.cpp`), `softmaxCrossEntropy`'s loss-division type
   (`generic/loss/softmaxCrossEntropy.cpp`), `swish_mul_bp`'s mixed-dtype fallback
   (`generic/nn/llm_ops.cpp`), `rms_norm_backward`'s nullable-gamma fold (CPU
   `helpers/cpu/rms_norm_backward.cpp` and CUDA `helpers/cuda/rms_norm_backward.cu`),
   `fused_rms_norm_swiglu`/`_bp`'s 5-operand fold (`helpers/impl/fused_rms_norm_swiglu.cpp`), and
   two sites in `graph/kernelspec/impl/MatmulContract.cpp` (`RMS_NORM_LINEAR`,
   `FUSED_GEMM_SWIGLU`/`rmsNormContractions`) -- the latter file already used
   `DataTypeUtils::pickPairwiseResultType` elsewhere (line 738), so this made the file internally
   consistent. The remaining sites across `ops/declarable/generic/**` are still audited as
   open -- this item is "~100 places" per the original problem statement and was never meant to
   close in one pass.
7. **`promote_type`/`promote_type3`**: redefine as the compile-time image of `resultType`,
   superseding Decision 2's original "no change proposed" claim. **Done** (2026-11-10): see
   Decision 2 and `array/DataTypeJoin.h`.
8. **`integralPromotedComputeType`/`integralPromotedCompute` duplication**
   (`graph/kernelspec/impl/KernelExprMath.cpp` / `KernelExprEmitter.cpp`): two file-local, logically
   identical copies of raw C++ integral promotion. **Identified (2026-11-10), not applied** -- both
   files were locked for concurrent editing during this pass; see `/tmp/adr0166-promote-type.md`
   for the exact consolidation for the owning agent to apply.
6. **`FloatAccumulatorPolicy`'s `NATIVE_AGGREGATE` enumerator**: route `floatAccumulatorOf(storage,
   NATIVE_AGGREGATE)` through `DataTypeUtils::accumulatorType` (they are already proven identical
   by this ADR's golden gate's sibling reasoning, though the gate itself only checks
   `AggregateType`/`accumulator()`'s C++-template/Java correspondence, not this enumerator's native
   call sites directly -- add that cross-check when migrating). `WIDEN_HALF_BF16`,
   `DOUBLE_OR_FLOAT32` and `INTEGER_PROMOTING` stay separate, distinct policies; do not fold them
   into `accumulator()`. **Done** (2026-11-09), with the FP8 widening that follows from it (FP8
   previously fell through the identity primary template); the `AggregateType<float8>` FP8
   specializations were added so the compile-time twin agrees. `WIDEN_HALF_BF16`,
   `DOUBLE_OR_FLOAT32` and `INTEGER_PROMOTING` are unchanged, per Decision 2.

## FP8 legalization (amendment 2026-11-27)

`FLOAT8`/`FLOAT8_E5M2` stay out of the shared type lists (`types.h`: `SD_FP8_TYPES_L` has no consumer
there; adding it to `SD_COMMON_TYPES_ALL_L` grows every single/double/triple selector over it by
15%/33%/54% and needs float8 arithmetic everywhere). An op that admits FP8 only through `ANY` therefore
has no FP8 kernel of its own, and before this amendment an FP8 call threw inside the first selector it
reached ("Unexpected error with data type FLOAT8"), except for the broadcastable family, which a
class-wide guard widened.

**Decision.** How an FP8 call runs is declared by the op itself, in its own `DECLARE_TYPES`, through
`OpDescriptor::setFp8Legalization` / `setFp8LegalizationFn` (`Fp8Legalization` in `OpDescriptor.h`).
`DeclarableOp::execute`'s `Fp8LegalizationGuard` reads only that declaration:

| Mode | Meaning |
|---|---|
| `NONE` (default) | The call is untouched. Ops with their own FP8 handling (cast, bitcast, assign, concat, the view producers, kv_scatter_dynamic, ...) stay here. |
| `STORAGE_COPY` | The op moves elements without reading values. Every FP8 operand runs as a `UINT8` view of its own bytes (same buffer, offset, shape, strides; `assign.cpp`'s storage copy). |
| `WIDEN_COMPUTE` | FP8 operands that are not VALUE inputs convert exactly to `FLOAT32` (TransformAny's FromFp8 pairs); FP8 outputs are computed in `FLOAT32` temporaries and rounded once through TransformAny's `Assign` (`float8_*::assign(float)`). So is a floating output narrower than the compute type that no non-FP8 input carries: the output rule's pick for the FP8 call (`pickOutputDataType` gives a floating-only output `HALF` for an FP8 input), so the body sees one type and the output keeps its allocated dtype. In-place calls round into the original buffer. |
| `ACCUMULATOR` | The accumulator opt-in: as `WIDEN_COMPUTE`, computing in `max(FLOAT32, resultType of the non-FP8 floating inputs)`; the op admits a caller-supplied FP8 output on its floating outputs, while a framework-allocated output keeps `pickOutputDataType`'s pick. |

The broadcastable family keeps `WIDEN_COMPUTE` as a class default (`declareClassFp8Legalization`), so its
behavior is unchanged.

**Why op-local, not inferred.** No existing trait separates a bit copy from computation:
`OP_TRAIT_DATA_MOVEMENT` is also the KernelSpec `DATA_MOVEMENT` category contract and is carried by
arithmetic scatters (`scatter_update` op codes 0-5 add/sub/mul/div/rsub/rdiv), and
`OP_TRAIT_CONSTANT_GENERATION` covers both fills and dtype-limit ops. Inferring the mode would have
run uint8 arithmetic on FP8 bytes, aliased deleted temporaries (view producers), reinterpreted f32
bytes (bitcast), and sent in-place cache writes into discarded copies (kv_scatter_dynamic).

**Why STORAGE_COPY exists.** `float8.h` canonicalizes NaN: every FP8 NaN decodes to the FP32 NaN
`0x7FFFFFFF`, which encodes back as `0x7F`. A widen/narrow round trip therefore rewrites the e4m3 code
`0xFF` and the e5m2 codes `0x7D`, `0x7E`, `0xFD`, `0xFE`, `0xFF`. For data movement that is data
corruption, so movement ops copy bytes and agree with concat's and assign's storage copies.

**Input roles.** An op reads some inputs as numbers rather than computing on or moving them: ids and gather/scatter
indices, a target shape, begin and size, axes. Each input has one role (`ops/declarable/InputRole.h`): `DATA`, the
default (a payload the op computes on or moves); `INDEX` (integer positions into another operand); `SHAPE` (an input
read for its shape, never its elements as payload: values that size an output, or an input read only for its shape or
rank); `CONTROL` (values that steer the computation without sizing an output). The op is the one authority, as it is
for its traits. An input whose values size an output is never declared twice: it is `SHAPE` through the op's own
shape-value declaration (`setShapeValueInputs` / `addShapeValueInputs` with its B-argument gate), the one DSP already
keys plans on, so `slice`'s begin/size, `broadcast_to`'s and `random_crop`'s shapes are `SHAPE` with no new line. An
input read only for its shape or rank has no values to key and is declared `SHAPE` with `addInputRole` (`reverse_bp`'s
x). The op declares those, `INDEX` and `CONTROL` with `addInputRole(role, {indices}, minWired, maxWired)`, a static
list per wired width (a negative index counts from the end), which `validateInputRoles` checks at registration: never
`DATA` (the default), every index addressable, no VALUE input (`setValueInputs`) named, no two roles at one input of
one width.
`OpDescriptor::inputRole(i, numInputs, numIArgs, bArgs)` is the one query: a declared group, else a shape-value input of
this call is `SHAPE`, else `DATA`.

Every consumer reads `DATA` against the rest. Under FP8 legalization a `DATA` input takes the mode's carrier (a byte view
under `STORAGE_COPY`, `FLOAT32` under `WIDEN_COMPUTE` / `ACCUMULATOR`). A non-`DATA` FP8 input is carried as its exact
`FLOAT32` value (every FP8 code is one), so the op's own integer reads and refusals see what a non-legalized FP8 call
shows them: `embedding_lookup` refuses FP8 ids as it refuses any non-integer ids (ADR-0128), where a byte view passed
its integer check and gathered the codes' rows. A refusal keeps the op's text and appends
` [input i is <original> (carried as FLOAT32 for input role <ROLE>)]` per carried input. An input that looks like an
argument but is written into the output stays `DATA`: `pad`'s input 2 is the fill value. Lowering reads the same
answer: `RowDispatchDescribe` stamps `SlotOperand::inputRole` on a slot's inputs, and delegation (ADR-0184, ADR-0201)
widens only a `DATA` operand to the device's nearest wider type. A non-`DATA` operand takes an exact value carrier (its
integer storage or a wider integer index type, `FLOAT32` for FP8), never the data's compute type and never a byte view.

In the storage-copy ops two inputs admit FP8 at a non-`DATA` position and are declared: `embedding_lookup`'s ids
(`INDEX`, the last input of a call with at least two) and `reverse_bp`'s axes (`CONTROL`, input 1 of its three-input
form). Inputs an op admits only as integers (`tile`'s and `repeat`'s repeats, `pad`'s paddings, `roll`'s shift and axes,
`reverse`'s axes, the batch/space crops and paddings) are refused before the guard; their role still holds for
lowering.

**Inputs read as numbers.** Strings and numbers never convert into each other (`helpers/StringMovement.h`), so a string
an op reads as numbers is refused at admission by its kind, never thrown inside the body. `admitInputDataType`
(`DataTypeAdmission.h`) refuses `STRING_READ_AS_NUMBER` for a string input whose role is `CONTROL` or `INDEX`, or which
is a shape-value input of the call (a `SHAPE` input whose values size an output). A `SHAPE` input read only for its rank
(`reverse_bp`'s x) keeps every type, as does a position whose declared type set names a string type itself
(`OpDescriptor::namesInputType`, never through `ANY` or an empty set): the op reads strings there. `split` is that
case: which of its two inputs is the axis depends on their shapes, so its shape-value declaration covers both, and its
body refuses a string axis with the same reason before any read. This is the only refusal by kind: every numeric type,
`BOOL` and FP8 converts as `asVectorT` / `e<>` read it (an FP8 control is carried as its exact `FLOAT32` value, above).
`validateDataTypes`, `DeclarableListOp::execute` (list ops never reach `validateDataTypes`) and both sample checks of
`RowDispatchDescribe` apply the one call form, before the position's type set. The ops declare the roles it reads:
- `CONTROL`: the axes of every `reduce_*_bp` and of `reduce_dot_bp`, the axes operands of `clipbynorm`,
  `clipbynorm_bp` and `standardize_bp`, `nth_element`'s n, `resize_images`' method, `unsorted_segment_prod_bp`'s class
  count, `Switch`'s condition, and every list op's index, indices, count or sizes;
- shape-value inputs, because their shape functions read them: `norm`'s axes, `histogram_fixed_width`'s bin count, and
  `dilation2d`'s rates and strides.

`Switch` is not same-mode: its outputs carry the signal, never the condition. A same-mode output takes its type from
the input at its position (input 0 past the last input). A call whose input there holds no array is refused, naming
the output ("same-mode output [i] has no input at its position to take its type from"), rather than read through a
null input. An absent output still holds its position, so each later output is checked against its own rule.

**Per-call policy.** An op whose mode depends on its arguments (`pad`: a T-argument pad value is a
number the byte view cannot encode; `scatter_update`: op code 6 copies, 0-5 compute) declares the
possible modes and a policy; `stack`: a call with one dtype across its inputs and output copies bytes, and a
mixed call converts (an FP8 byte view would convert as its integer code), so it widens. The policy is a pure
function of the call's dtypes and I/T/B-arguments
and never reads array values or contents, so eager execution, DSP plan build and capture decide the
same mode; a mode outside the declared set throws, naming the op. `im2col` and `col2im_bp` follow pad's rule: a +0.0
padding fill (code 0x00 in both formats) with one dtype throughout copies bytes, and any other fill or a mixed call
widens. `slice_bp` and `strided_slice_bp` follow stack's rule on dL/dz: a call whose dL/dz and gradient share one
dtype copies bytes (the zeroed gradient is +0, code 0x00), and a converting call widens. Their begin, size, end and
strides tensors are `CONTROL` inputs ("Input roles"), so an FP8 one is read as its value in either mode and does not
decide the mode. `top_k` declares `WIDEN_COMPUTE`: it ranks values, so FP8 converts exactly to `FLOAT32`, and its values
output rounds every finite code and e5m2 infinity back unchanged and a NaN to a quiet NaN (its payload is not part of
the contract, ADR-0154 Rule 1).

**FP8 outputs of a legalized op.** A legalized op never names FP8 in DECLARE_TYPES, so FP8 reaches its outputs by
rule, not by declaration (`LegalizedOutputAdmission.h`, read by `validateDataTypes`' fastpath and by the KernelSpec
sample checks in `RowDispatchDescribe.cpp`). Under `WIDEN_COMPUTE`/`ACCUMULATOR` an FP8 output is admitted when
that output's declared set admits the `FLOAT32` carrier; the guard rounds once at the store. Under `STORAGE_COPY` an
FP8 output is admitted only when an input has the same FP8 format and the `UINT8` carrier is admitted. ANY outputs
are never used for this: they would admit far more than FP8. Both `validateDataTypes` branches apply the rule. A
VariableSpace call (`DeclarableOp::evaluate`, the RandomGenerator `execute`) reaches the guard on the fastpath,
because `prepareOutputs` runs between validation and the guard and moves every NDARRAY variable onto it. A call with
a non-array input variable keeps its fastpath forbidden, is never legalized, and keeps the plain rule.

**FP8 inputs of a legalized op.** The input side of the same rule (`admitLegalizedInputDataType`,
`LegalizedOutputAdmission.h`). An FP8 input at a position whose declared set does not name FP8 is admitted when the
op declares a legalization, the position admits `FLOAT32`, and the position admits the carrier the guard hands the
body there: under `STORAGE_COPY` a `UINT8` byte view for a `DATA` input and an exact `FLOAT32` copy for any other
role ("Input roles"); under `WIDEN_COMPUTE`/`ACCUMULATOR` the call's compute type (`fp8LegalizedComputeType`: `FLOAT32`
joined with the non-FP8 floating VALUE inputs and, under `ACCUMULATOR`, with every non-FP8 floating input -- the
guard reads the same function). The `FLOAT32` clause keeps an integer-only position (an id, a shape value, a count,
a crop) refusing an FP8 value whatever its role, so a missing role declaration stays a refusal and never reads codes
as integers. Both `validateDataTypes` branches apply the rule, the VariableSpace branch only for the calls the guard
legalizes (every input variable holds an array), and so do the KernelSpec sample checks in `RowDispatchDescribe.cpp`;
before the shape function types a sample's outputs, every mode the op may take must admit the input. The coverage
census reads the static form (`mayAdmitLegalizedInputDataType`: compute type `FLOAT32`, every possible mode, either
`STORAGE_COPY` carrier at a position that may be non-`DATA`). The rule admits FP8 at the explicitly floating inputs
of `Pow`, `igamma`, `igammac`, `xdivy`, `xlog1py` and `xlogy` (their FP8 coverage keys), `lin_space`'s start and stop
and `mod_bp`'s gradient; `batch_to_space`'s integer crops still refuse an FP8 crop.

**Registration asserts** (`OpDescriptor::validateFp8Legalization`, run by
`DeclarableOp::initializeDescriptor`, each naming the op): a legalization on a `VIEW_PRODUCING`, `CAST`
or `RETAINED_OUTPUT` op; a legalization on an op whose descriptor names an FP8 type (an FP8 kernel of
its own); `ACCUMULATOR` together with `STORAGE_COPY`. VALUE inputs remain `ValueInputDtypeGuard`'s and
are never widened by the guard, except input 0 of an in-place call without a fastpath output (an in-place Java call
passes no outputs): `getZ` hands the body that input as its output, so the guard widens it and rounds it back once.

**KernelSpec rows mirror the input roles.** A row that names operand positions restates part of the op's roles, so
`KernelSpecRegistry::add` checks every canonical row against the op at the row's arity, through the `opInputRole`
oracle, and a disagreement fails registration naming the op and the operand. An `IndexMovement`'s index operand is
`INDEX`; its data, updates, gradient and forward operands, and every signature's predicate inputs, are `DATA`; its
shape operand is `DATA` or `SHAPE` (`gather_bp` reads input 0's shape, `scatter_nd` input 2's values). A signature's
`indexInputs` is a compute-type relaxation, not a role, and is not mirrored (`fp8_dequantize` sets it on its `DATA`
code operand). A LAYOUT position program's runtime controls (`slice`'s begin, `reverse` / `reverse_bp` axes, `roll`'s
shift and axes, `matrix_band_part`'s bounds) must be non-`DATA`: `positionProgramOf` throws, naming the op, on a
`DATA` one. The gather, scatter, segment and segment-softmax ops declare their ids `INDEX`; `paged_kv_append` its
`INT32` block metadata (inputs 4 and 5); `reverse`, `roll` and `matrix_band_part` their controls `CONTROL`. The
catalog's registration check witnesses each refusal on a drifted copy of a real row or dispatch (`gather`'s index
and data operands swapped onto each other's inputs, `gather_bp`'s shape operand moved onto its ids, a tensor-axes
`reverse` dispatch re-pointed at `add`), since registration itself only ever meets agreeing rows.

**Observability.** `DSP_DIAG(VERIFY)` reports `FP8_LEGALIZATION op=<op> mode=<mode>` once per
(op, mode).

**Open.** The guard's temporaries are per-call allocations; under CUDA graph capture they would be
freed while the graph still references them. That is a separate CUDA unit, red first under
compute-sanitizer, ending in plan-owned temporaries. The `ACCUMULATOR` admission (a caller-supplied FP8
output) lands with the first op that opts in.

## FP8 to integer (amendment 2026-11-27)

**Problem.** An FP8 value converted to an integer had no defined result.
- Natively, both float-to-integer entry points named only float16 and bfloat16. These are `sd_cast` in `types/saturating_cast.h` (strided assign, `simdOps::Assign`, `NDArray`) and `TypeCast::convertElement` in `loops/type_conversions.h` (the dense `convertGeneric`). An FP8 source therefore fell to a raw float-to-int `static_cast`, which is undefined for NaN, for e5m2's +-inf, and for every magnitude past the target (e4m3's 448 into INT8, e5m2's 57344 into INT16).
- In the kernel lanes, `conversionRuleOf` called the pair `UNDEFINED`. CPU-MLIR, Hexagon and MLX failed emission for `cast`, `onehot`, `to_int*` and an FP8 `range` delta.

**Decision.** FP8 to integer is the saturating float rule, the same contract half and bfloat16 already have.
- The FP8 value widens exactly to FLOAT32. Then NaN becomes 0, the value truncates toward zero, and +-inf or any magnitude past the target saturates to the target's bound.
- Natively, the half/bfloat16 branch of both entry points becomes the `IsNarrowFloatStorage` trait (`std::is_class`, convertible to float, at most 16 bits). It is a trait so that `saturating_cast.h` needs no `float8.h` include.
- In the lanes, `conversionRuleOf` returns `SATURATING_FLOAT_TO_INT`. `composeFromFp8Bits` decodes the code and runs `composeSaturatingFloatToInt` over FLOAT32, so every lane that routes an FP8 end through it carries the same arithmetic. `composeSaturatingFloatToInt` refuses an FP8 source, so the code is always decoded first.

**Tests.** `Fp8ToIntegerSaturatingCastTest` runs every code of both formats into INT8/INT16/INT32/INT64/UINT8, through the dense and the strided native paths, against a Java oracle of this contract. `KernelSpecCatalogConsistencyTest#operandDtypeCensusHasNoEmissionDefect` covers the FP8 rows on the lanes.

## Movement into another dtype (amendment 2026-11-28)

**Problem.** `reverse`, `reverse_bp` and `reverse_sequence` admit an `INHERIT` output of any input's dtype, but their kernels (`helpers::reverse`, `helpers::reverseSequence`) dispatch on the source's dtype alone and write that type through the output's buffer.
- An output whose dtype came from another input (`reverse`'s integer axes, `reverse_sequence`'s `seqLengths`) received the source's bytes. A narrower output overran its buffer: a FLOAT64 source into an INT32 output writes twice the output's storage. An equal width reinterpreted the bits, and a wider output was under-written.
- `reverse_bp`'s shape function gives its output x's dtype while the body moves eps, so a framework-allocated output was hit whenever x and eps differ.
- Under FP8 `STORAGE_COPY` a FLOAT32 eps reversed into an FP8 output's byte view wrote four times its storage, and an e4m3 eps was copied code for code into an e5m2 output.

**Decision.** Movement stores with value conversion.
- When the output's dtype differs from the source's, the op reverses into a temporary of the source's dtype and assigns it into the output. That is one conversion at the store, the one the empty-axes copy already made. Equal dtypes keep the direct kernel, and no template instantiation is added.
- Output admission is unchanged: an output may take any input's dtype, because every such call is now a reverse followed by a cast.
- FP8: `reverse` and `reverse_bp` pick their mode per call (`reverseFp8Legalization`, `reverseBpFp8Legalization`). They use `STORAGE_COPY` when every output has the source's dtype, which is a byte move with NaN payloads exact. Otherwise they use `WIDEN_COMPUTE`: FP8 operands widen to FLOAT32 and an FP8 output rounds once. A FLOAT32 eps therefore reaches an FP8 output by value, and so does e4m3 into e5m2.
- Strings: strings and numbers never convert. The call form of `admitOutputDataType`, which `validateDataTypes` and every sample check apply, reads each input's role. It refuses an inheriting output that differs in being a string from an input the op moves, a `DATA` input (`STRING_KIND_MISMATCH`). Before, the call was admitted and its body could only throw. `reverse_bp` reads x only for its rank, so it declares x `SHAPE`: a numeric gradient into a numeric output is admitted whatever x holds, and one into a string output typed like x is refused. A string output of a string source stays admitted, and `reverse_bp` gains the string path `reverse` has.
- `reverse_sequence` declares `seqLengths` `CONTROL`.
- The compiled lanes already store by value. `emitPosition` (RowDispatchTemplates.h) TAKEs every source in its own storage type and NARROWs it to the output's, and admission asks each lane for that conversion. The ACL and Accelerate REVERSE primitives admit one dtype across their operands.

**Tests.** `ReverseConvertAtStoreTest` (nd4j-native) covers:
- reverse into an output typed like its axes;
- reverse_bp of a FLOAT32 eps into an FP8 output, behind a canary tail;
- reverse_bp's framework-allocated output when x is FP8 and eps is FLOAT32;
- e4m3 eps into an e5m2 output;
- reverse_sequence of FLOAT64 into an INT32 output, behind a canary tail;
- the string-to-number refusal at admission, and string reverse and reverse_bp into string outputs;
- reverse_bp with a string x: a FLOAT32 eps into a FLOAT32 output is admitted and exact, and into a string output it is refused at admission.

Each value case is checked against a reference reverse in the source's dtype, cast to the output's dtype.
