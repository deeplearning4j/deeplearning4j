# Type system developer reference: element types, conversions, scalar operands, integer and bool storage

This file is detail for [ADR 0166](../../ADRs/0166%20-%20Type%20system.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0154 | Central element types, conversion compositions and reduction identity | Proposed. |
| ADR-0165 | Every dtype transition is one ConversionRule node | Proposed (2026-11-09) |
| ADR-0140 | Scalar op operand types | Accepted (2026-10-15). |
| ADR-0174 | Integer and bool storage in legacy functors and absolute index reductions | Implemented on CPU (2026-11-12, working tree, not committed). |

## Central element types, conversion compositions and reduction identity (ADR-0154)

**Former status:** Proposed. Central primitives implemented in source; CPU-MLIR, StableHLO/PJRT and MLX lanes
migrated; NNAPI on per-monoid coverage; other lanes pending; verified with syntax checks only. Extends
ADR-0141 (One Meta Emitter) and ADR-0147 (lane arithmetic policy).

Each lane re-derived the same type rules: its own `DataType` spelling table (StableHLO and PJRT disagreed on
FP8), its own saturating float-to-integer cast, storage narrowing, INTEGRAL edge behavior (DIV x/0 = 0,
MIN/-1 = MIN), reduction identities and reduction legality. The decision moves them into shared headers under
`libnd4j/include/graph/kernelspec`. Central code includes no vendor header.

### 1. Element type table (ADR-0154 Decision 1)

- `ElementTypeTable.h` holds one `ElementTypeInfo` per `DataType`: `ElementKind`, `ElementClass`, storage and
  value bits, `canonicalNanBits`, `heldAs`. HALF, BF16 and FP8 compute in FLOAT32; BOOL is held as itself.
- Spelling adapters (`mlirElementSpelling`, `cudaCElementSpelling`, `ptxMemorySuffix`) and
  `VendorElementMap<Vendor>` replace per-lane tables. `kspecElementType` (`ElementTypeMlir.h`) gives BOOL
  as i1, or as i8 for storage.
- FLOAT8 is E4M3FN and FLOAT8_E5M2 is E5M2, per `DataType.h`. PJRT maps them to
  `PJRT_Buffer_Type_F8E4M3FN` and `PJRT_Buffer_Type_F8E5M2`.

### 2. Conversion compositions (ADR-0154 Decision 2)

- `conversionRuleOf(from, to)` returns IDENTITY, TO_BOOL, FROM_BOOL, INTEGER_WRAP, INTEGER_TO_FLOAT,
  FLOAT_WIDEN, FLOAT_NARROW, FP8_NARROW, SATURATING_FLOAT_TO_INT or UNDEFINED (FP8 to integer).
- Compositions are written over a `ConversionLane` with nine primitives: `constant`, `bitsConstant`,
  `convert`, `bitcast`, `unary`, `binary`, `compare`, `select`, `logical`.
- `conversionRejection` declines a conversion the lane cannot express (BITCAST, UINT16/UINT32 bit patterns,
  DOUBLE). A lane never substitutes a plain convert.

### 3. ExprGraph compositions (ADR-0154 Decision 3)

- ROUND is half away from zero, built from integral constants only, so it is safe under INTEGRAL composition.
- ATAN is `composeAtan`. A lane composing it must map what it expands to under `seal()`'s one-pass probe.

### 4. Reduction identity and legality (ADR-0154 Decision 4)

- `reduceMonoidIdentityBits(monoid, dtype)` gives native's starting value as accumulator bits.
  `integralConstantBits(value, dtype)` maps ±inf to min or max, throws on NaN, and masks finite values
  to the width.
- `reduceMonoidLegality` requires, for native: a NaN skip on float MAX, MIN, ARGMAX and ARGMIN; ties to the
  first position; native's fold order for float SUM and PROD; integer wrap.
- `TensorLaneTable` gains `coversMonoid`, `monoidSemantics`, `monoidTypeRejection` and
  `legality(REDUCE, ...)`. A lane declaring either property must report `accumulatorType()`
  (a `static_assert`). An unbound accumulator is declined (fail closed).

### 5. Raw truthiness and node policy (ADR-0154 Decision 5)

- `ExprStatementArgs` gains `rawTruthiness`, `rawValues`, `rawTruthinessOf(child)` and `rawOperand()`.
  Wrappers copy args whole and replace only `a`, `b` or `c`.
- `scopedComputeNodePolicy<Lane, Scope>` is the compute-type node policy, written once. A Scope may override
  `admit`, `passThrough`, `scope`, `scopeAdmission`, `operand` (never called for a raw predicate), `result`
  and `commit`.

### Lane migration (ADR-0154 Consequences)

- Migrated: CPU-MLIR (CAST rejects UNDEFINED and FP8_NARROW); StableHLO/PJRT (integer DIV, SHL and SHR fixed
  for x/0 and MIN/-1); MLX (`static_cast<int64_t>(-inf)` removed); NNAPI (legality as `coversMonoid` data).
- Pending, each with a named replacement: oneDNN, OpenVINO, ACL and NNAPI dtype and saturating tables;
  Triton and Vulkan casts and node policy; NVRTC/PTX spelling and truthiness.

### One compute type per program (addendum)

- `bindTypes` is the only place `RowDispatch::compute` is set, and a program never computes in HALF or
  BFLOAT16. Compute passes through `floatAccumulatorOf(compute, WIDEN_HALF_BF16)`; templates WIDEN on load
  and NARROW on store. Integer, BOOL, FLOAT32 and DOUBLE compute are unchanged; `RowDispatch::storageOnly()`
  keeps its bound type.
- Reason: per-family `bindTypes` calls chose compute themselves, and PTX, NVRTC and Triton have no HALF or
  BFLOAT16 compute, so those families had no GPU lane at F16/BF16.
- `bindLaneTypes` (`RowDispatch.h`) is the single entry. A non-storage-only binding that keeps HALF or
  BFLOAT16 compute is rejected with `kCentralComputeTypePrefix`. The census reports it as
  `CENTRAL_COMPUTE_TYPE:<row>`, and `kernelspec_gate.sh` gates on it.
- Single operations are bit-identical to native half arithmetic (FLOAT32's 24-bit significand is at least
  2p+2 bits). Multi-step folds round once, at the store.

### INTEGRAL compute follows C++ promotion (addendum)

- `integralPromotedCompute` (`KernelExprEmitter.cpp`) is the only place INTEGRAL `compute` is resolved:
  INT8, UINT8, INT16, UINT16 and BOOL compute at INT32; 32- and 64-bit types keep their type.
- `composeIntegralPromotionGraph` rewrites the body once, centrally. Raw operators stay unnarrowed, and the
  output NARROW does native's one narrow. Function-boundary nodes (ABS, MIN, MAX, DIV, FMOD, REMAINDER,
  STORAGE_ROUND) narrow operands to storage first, then their result. ROTL, ROTR and MUL_HI expand at the
  real storage width.
- The float32 family (EXP, LOG, POW, ATAN2 and similar) saturates straight into the storage range
  (`SATURATING_FLOAT_TO_INT`), never through the promoted width. Its floating scope ends at
  `CONVERT(storage)` then `CONVERT(compute)` (`composeIntegralFloatReturn`). Converting after every scoped
  node would truncate a composed POW.
- DIV, FMOD and REMAINDER are valid at BOOL. REDUCE, SCAN and INDEX_REDUCE never read
  `KernelExprInvocation::compute`.
- Native's raw `static_cast<T>` in that family is undefined for NaN and out-of-range values, and CPU and
  nvcc disagreed (`pow(0, -3)` on INT32). Saturation makes every backend agree.

### Node scope and canonical NaN (addenda)

- A node's scope is `DataType computeType`; its width comes from `elementTypeInfo(computeType)`. The
  width-coded `ExprNode::computeBits` is removed.
- Every HALF NaN widens to FLOAT32 `0x7FFFFFFF` and DOUBLE `0x7FFFFFFFE0000000`, because the plain
  conversions disagreed. Only payload bits are lost; BFLOAT16 is unchanged. `halfWidenedNanBits(to)`
  (`ConversionCompositions.h`) supplies the bits, `composeFloatWiden` pins them, and
  `composeFloatConversion` is the one float-to-float dispatch.
- ACL and NNAPI keep the vendor cast for FLOAT_NARROW, because `composePinCanonicalNan` needs `bitcast`,
  which they lack (open). oneDNN Graph cannot observe NaN or the sign of zero, so its HALF and BFLOAT16 to
  FLOAT32 CONVERT runs as a native region.
- `DataTypeUtils::nanOrZero<T>` returns the canonical NaN: HALF `0x7FFF` (not `quiet_NaN()`, which is
  `0x7E00`), BFLOAT16 `0x7FC0`, FLOAT8 `0x7F`. HALF, BFLOAT16 and FP8 previously returned 0; only integer
  and bool types still do.
- Intended changes: non-positive-definite HALF/BFLOAT16 `cholesky` gives `0x7FFF`/`0x7FC0` (was 0); a
  singular `matrix_inverse` gives canonical NaN (was 0); empty HALF `reduce_mean` gives `0x7FFF` (was
  `0x7E00`). CUDA is unchanged.

### NEG is a sign-bit operation (retired)

- Retired. The earlier rule flipped the sign of HALF and BFLOAT16 `neg` over INT16 storage
  (`BIT_XOR -2^15`), because no FLOAT32 body could state the flip. The current rule computes `neg` as
  VALUE_COMPUTE at FLOAT32: a NaN result need only be a NaN, and ±0, ±Inf, subnormals and finite values keep
  native's bits. The replacing rule is in the 2026-11-28 Rule 1 addendum (part 2).
- The sign-flip helpers `signBitView`, `kexprStorageSignFlip`, `exprOpIsSignBitOperation`,
  `exprGraphOfStorageSignFlip` and `exprGraphIsStorageSignFlip` are removed.

**Implementation state:** Central primitives implemented in source. CPU-MLIR, StableHLO/PJRT, MLX and NNAPI
are migrated; other lanes are pending. HALF NaN conversion cells MATCH and `HalfPrecisionSpecialValueTest`
passes on Vulkan, CPU and CUDA. ACL and NNAPI are implemented but not verified (no ARM runner).

**Open work:** the pending lane migrations; the ACL/NNAPI FLOAT_NARROW pin; native CPU, CUDA and TPU builds;
cast parity per backend (every pair, including NaN, ±inf, 2^k edges and int ≥ 32 to BF16); reduction parity;
KernelExpr ROUND and ATAN parity; `tools/agent-workflow/kernelspec_gate.sh`; the DSP core batch.

### Any quiet NaN equals any quiet NaN (ADR-0154 Rule 1, addendum 2026-11-28)

The user ruled that NaN semantics are not worth further effort.

1. For every VALUE_COMPUTE float result (maths, fused chains, Max/Min/AMax/AMin/NormMax reduction values, max pooling), any NaN equals any NaN, at FLOAT8 through DOUBLE. Payload and sign are not compared.
2. Still strict: NaN against a non-NaN; an infinity against anything but the same infinity; a finite value outside its row's declared bound; BITWISE_EXACT results and raw storage copies. The index family keeps first-NaN.
3. Superseded: INC-513fe7ccf87b's value-family exact-bits clause and the 2026-11-27 NEG decision. The sign-bit rewrite retires (`signBitView`, `exprOpIsSignBitOperation`, `exprGraphIsStorageSignFlip`); HALF and BFLOAT16 `neg` lowers as the float program on every lane.
4. Native keeps its NaN bits, but no lane must reproduce them.
5. One oracle, `KernelCatalogComparison.specialValueParity(expected, actual)`, is called by `assertBitExact`, `assertNotSignificantBound`, `TranscendentalUlp.compare` and `MatmulContractionBound.assertWithin`.

**Implementation state:** The oracle applies to every float result until BITWISE_EXACT rows are published.

## Every dtype transition is one ConversionRule node (ADR-0165)

**Former status:** Proposed (2026-11-09). Withdraws the function-boundary carve-out of ADR-0154.

Hand-written implicit transitions drifted and caused the 2026-11-09 CUDA defects. Every dtype transition is one `ExprOp::CONVERT(to)` node with rule `conversionRuleOf(childType, to)`. A lane implements it only via its `ConversionCompositions.h` composition.

### 1. One conversion node: `CONVERT(to)` (ADR-0165 Decision 1)

The walk inserts CONVERT at every scope, storage, function-boundary, accumulator-finalize and literal boundary; `TRUTH` becomes `CONVERT(BOOL)`. An implicit transition without CONVERT is a walk bug, reported by `KernelSpecConsistency`.

### 2. Native baseline and derived admission

Where C++ leaves a conversion undefined, `ConversionRule` defines it and native is fixed to it. A vendor primitive declares only its natively bound dtypes; `denseAs` admits the rest that `conversionRuleOf` defines.

### 3. Native kernels convert through `sd_cast` only (ADR-0165 Decision 3)

A gate script in `tools/agent-workflow/` rejects raw float-to-integer `static_cast` in kernel templates, except allowlisted literal casts.

### 4. One conversion conformance block (ADR-0165 Decision 4)

`KernelPrimitiveConformance` gains a lane-free `CONVERSION_RULE` block over every `conversionRuleOf` pair, on native and each lane's `CONVERT`.

### Migration step 2: CONVERT introduced (ADR-0165 step 2)

Implemented. Each lane maps CONVERT to its existing `ConversionLane` composition; `composeIntegralSaturatingNarrowTo` is deleted.

### Migration step 3: remaining boundaries (ADR-0165 step 3)

Open: scope entry, storage round, literals, accumulator finalize and `TRUTH` still move onto CONVERT.

**Implementation state:** Steps 1 and 2 done; step 3 open; the ADR stays Proposed until the full migration lands.

**Open work:** Migration steps 3 to 5, each keeping the two KernelSpec conformance tests green on CPU and CUDA.

## Scalar op operand types (ADR-0140)

**Former status:** Accepted (2026-10-15).

Scalar kernels read x, the scalar and z through one storage type, so a mismatched operand was reinterpreted. Callers compute in a non-narrowing type.

### Kernels accept one storage type

`execScalar` and `execScalarInt` require one shared type; `execScalarBool` requires z to be BOOL and x and the scalar to share a type. CPU and CUDA fail closed.

### Compute and output types

Categories are bool < integer < floating. A scalar op computes in `commonType(x, z)`, widened only when the scalar's category is higher (`scalarOpComputeType`). A stored scalar never changes the declared output type. `execScalarTad` maps `scalars[r]` to TAD `r` (C order), failing closed through `sd::scalar_operands::validateAlongDimension`.

### Scalar values keep their category (amended 2026-11-15)

A `Number` scalar is stored in x's type when x is floating or holds the value exactly; otherwise as DOUBLE (`scalarStorageType`). Supersedes: a bool x widened only to the boxed type; an out-of-range integer stayed in x's type.

**Implementation state:** Implemented; validated by `ScalarOpDtypeContractTest` and `LegacyOpContextValidationTest`.

**Open work:** `pickPairwiseResultType` changes are a separate decision.

## Integer and bool storage in legacy functors and absolute index reductions (ADR-0174)

**Former status:** Implemented on CPU (build 41; build 52 adds the bool condition-parameter and index decisions). CUDA build pending for the AMax/AMin, argamax/argamin and reference-lane changes.

Legacy functors in `ops/ops.h` are written for floating storage but instantiated for every integer type and BOOL. Native defects there left lanes undescribed or disagreeing with native. Each fix uses the storage type's exact arithmetic, never a narrower type list.

### Exact arithmetic per functor (ADR-0174)
- LogX divides with `sd_quotient` at `BinaryComputeType<X, Y, Z>` (`x / 0 = 0`, `MIN / -1 = MIN`); storage-type division raised SIGFPE.
- Logical functors read integral operands as themselves (`bitwiseOperand`); only non-integral operands saturate to `int32`.
- Integral epsilon uses the unsigned distance `|x - y|` (`make_unsigned<X>`); a negative tolerance holds only for equal values.
- identity_bp takes the gradient's descriptor (or the `DataType` d-argument) and drops `OP_TRAIT_IDENTITY`, so it does not alias input 0.
- `sd::math::sd_magnitude<T>` returns `make_unsigned<T>` magnitudes for signed integers and `sd_abs<T, T>` otherwise; accumulators keep magnitudes as bit patterns. `sd::math::sd_is_signed_integer<T>` guards `std::is_signed`.
- Absolute index reductions and AMax/AMin order by `sd_magnitude` (`magnitudeGreater<Z>`, `storedMagnitude`); floats keep `sd_abs`. The old `sd_abs(MIN) = MIN` ranked `|MIN|` smallest.
- `sd_log1p` tests the pole only for types that hold -1. CompareAndSet at integral non-bool storage uses `integerWithinTolerance` and `integerMagnitudeOrder` for modes 6, 7, 12, 13.

### One condition-mode evaluator (ADR-0174)
`simdOps::conditionHolds<T>(value, compare, eps, mode)` in `ops/ops.h` is the only implementation; `valueClassHolds<T>` serves modes 8, 9, 14, 15. CompareAndSet, CompareAndSetTransform, CompareAndReplace, MatchConditionBool and MatchCondition all call it, since four copies had disagreed at every dtype.

Modes: 0 `abs(v - c) <= eps`; 1 `abs(v - c) > eps`; 2-5 `v <`, `>`, `<=`, `>= c`; 6, 7 `abs(v) < c`, `abs(v) > c`; 8 infinite; 9 NaN; 10 `v == c`; 11 `v != c`; 12, 13 `abs(v) >= c`, `abs(v) <= c`; 14, 15 finite / not finite (IEEE); 16 `abs(v) == c`; any other mode holds nowhere.

- Integral non-bool storage decides modes 0, 1, 6, 7, 12, 13 and 16 exactly. CompareAndSet tests `y`; CompareAndReplace and the one-operand forms test `x`.
- Mode 10 stays exact equality. ABS_EQUALS moves to 16 and Java gains `EQUALS(10)`. A graph that stored the mode by name keeps `|x| == v`.
- Java conditions classify like native (`Double.isFinite`; epsilon and ordered comparisons in double).

### Lane condition modes are integer-exact (ADR-0174)
`toleranceHolds`, `toleranceFails` and `magnitudeHolds` in `KernelSpecOpTable.cpp` back `conditionModeTable` and `conditionModeTail`. Under INTEGRAL compute the old lane narrowed `|MIN|` to MIN and `v - compare` wrapped (40 lane-native mismatches on CPU build 41).
- Signed compute compares magnitudes as `-|v|`; a negative comparand decides the test outright.
- The tolerance is `a - b <= eps` for negative `a`, else `a - eps <= b`; unsigned compute subtracts the smaller value from the larger.
- The class is read from arithmetic, since the graph has no dtype: `(1 / 2) * 2 != 1` is integral, `(0 - 1) < 0` is signed.

### argamax / argamin lane key (ADR-0174)
`magnitudeDescendingKey` (`KernelSpecPilots.cpp`) is `-|x|` for float and signed compute and `MAX - x` for UINT32 and UINT64; argamax folds it as ARGMIN and argamin as ARGMAX. The reference lane's index fold (`ReferenceKernelLane.cpp`, `tokenReduceWhole`) compares exact values.

### Condition parameters over BOOL are FLOAT32 (ADR-0174)
At BOOL storage a condition op's compare / eps / mode group is carried as FLOAT32 (`graph::legacyParamStorage`) and decided by `conditionHoldsAt`; other storages keep their type.
- Condition ops: CompareAndSet (scalar 33, pairwise 12), CompareAndReplace (pairwise 13), CompareAndSetTransform (transform_same 13), MatchConditionBool (transform_bool 5), MatchCondition (scalar_bool, pairwise_bool, broadcast_bool 5, reduce_long 2), FirstIndex / LastIndex (index_reduce 4 / 5). A new condition family must be listed in `legacyOpTakesConditionParams`.
- CompareAndSet, CompareAndReplace and CompareAndSetTransform round the difference and comparand (`STORAGE_ROUND`); MatchCondition does not. Off BOOL, `RowDispatchSelect.cpp` `describeMap` drops those rounds, since rounding to BOOL gave 128 of 256 wrong elements.

### Routing and argument rules (ADR-0174)
- `opNum()` reads the registered inputs: a two-input SameDiff CompareAndSet is TRANSFORM_SAME 13 (`cond(y) ? y : x`), not PAIRWISE 13.
- `LegacyBroadcastBoolOp` passes its T-args. The DSP plan compiler sends condition ops `[scalar, extraArgs...]`. Wrappers fail closed below params 0-3 (`legacyRequiredParamCount`).
- The two-input SameDiff constructors no longer store `y` as `extraArgs[0]`. Pairwise and broadcast MatchCondition read `{eps, mode}`; this supersedes the `{compare, eps, mode}` order.

**Implementation state:** Implemented on CPU. `ConditionModeLaneParityTest`: 240 run, 0 failures on CPU build 44 (16 skips where the lane declines). KernelSpec registration: 0 issues across 359 specs.

**Open work:** Xlogy, Xlog1py and SXELogitsSmoother integer cells; twelve bool widened-scalar cells; Epsilon, LogX and CompareAndSet lane descriptions.

**Rejected alternatives:** narrowing a functor's type list instead of using exact storage arithmetic.
