# Type system developer reference: type promotion and central dtype admission

This file is detail for [ADR 0166](../../ADRs/0166%20-%20Type%20system.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0166 | Type promotion as a join on DataType | Proposed (2026-11-09). |
| ADR-0203 | Central native dtype admission | Proposed (2026-11-28). |

## Type promotion as a join on DataType (ADR-0166)

**Former status:** Proposed. The core join and accumulator policy are implemented on native `DataTypeUtils` and
Java `DataType`, and the phase B migration of the inventoried sites is done, except for the open items listed
below. Extends ADR-0154 and ADR-0165.

Promotion was computed as the maximum of native `DataType` enum ids. Those ids follow declaration order, not
precision, so `FLOAT32` x `BFLOAT16` resolved to `BFLOAT16` and `INT64` x `UINT8` resolved to `UINT8`. The same
decision was re-implemented in native shape functions, Java dtype inference and the KernelSpec layer. The decision
is that promotion is a join on `DataType` over the kind lattice bool < integer < float, implemented once as
`DataType.resultType` and `DataTypeUtils::resultType`. Promotion must widen and never narrow either operand.

### 1. The lattice

- Different kinds: the higher-kind operand wins unchanged. `BOOL` x `INT64` = `INT64`; `HALF` x `INT64` = `HALF`. A
  width-aware integer-versus-float rule was rejected, because no float type represents every `INT64` or `UINT64`
  value exactly.
- Both float: the narrowest float whose exponent and mantissa bits both dominate both operands. `HALF` x `BFLOAT16`
  = `FLOAT32`. Incomparable pairs never resolve to either operand; the fixed ascending walk lands on `FLOAT32`
  (this also holds for `FLOAT8` x `FLOAT8_E5M2`).
- Both integer, same signedness: the wider type wins.
- Both integer, mixed signedness: the smallest signed type with strictly more value bits than the unsigned operand,
  widened if that would narrow the signed operand. `UINT8` x `INT8` = `INT16`; `UINT8` x `INT64` = `INT64`.
- `UINT64` with any signed integer: `DOUBLE`, matching NumPy. This inexactness is acknowledged and accepted.

### 2. Named policies, on `DataType`/`DataTypeUtils` (ADR-0166 Decision 2)

No new class is added. The policies are methods on `DataType` and `DataTypeUtils`.

- `resultType(other)`: the join. `pickPairwiseResultType` and `Shape.pickPairwiseDataType(DataType,DataType)`
  delegate to it. The join does not consult `Environment.precisionBoostAllowed()`, so the pairwise result always
  widens.
- Weak scalar `Shape.pickPairwiseDataType(DataType,Number)`: behavior is unchanged; its kind checks use
  `DataType.isFPType()` and `isIntType()`.
- `accumulator()` / `DataTypeUtils::accumulatorType`: narrow floats widen to `FLOAT32`; `DOUBLE` stays; `INT8/16` and
  `UINT8/16` widen to their 32-bit same-signedness type; all others are their own accumulator. `BOOL` stays `BOOL`
  because the SUM/PROD-to-MAX/MIN rewrite in `ReduceContract.h` depends on it. This rule is `simdOps::AggregateType<T>`
  and `FloatAccumulatorPolicy::NATIVE_AGGREGATE`.
- `FloatAccumulatorPolicy::EXACT_DOUBLE_OR_FLOAT32` (`exactDoubleOrFloat32Accumulator`): `DOUBLE` for `DOUBLE`,
  `INT32`, `UINT32`, `INT64` and `UINT64`; `FLOAT32` otherwise. It is for computations that turn integer operand
  values, such as positions, into float arithmetic. `DOUBLE_OR_FLOAT32` would round such values above 2^24 first, so
  the two stay separate. The first user is fused_mrope.
- Contraction output (`Mmul.promoteMatmulOutputDataType`, native `matmulOutputType`) delegates to `resultType`.
  Supersedes: the earlier Decision 2 text, which said contraction output was not unified with `resultType`.
- `KernelComputeType` and `mixedGemmComputeType` stay separate: they are strategy selectors, not `DataType`-keyed
  functions.
- `promote_type<T1,T2>` (compile-time) is the image of `resultType`. Supersedes: the earlier claim that it was already
  correct. Each C++ type maps to its `DataType` through `type_to_datatype<T>`; the answer comes from
  `dtypejoin::resultTypeJoin` in `array/DataTypeJoin.h`; the result maps back through `datatype_to_type<DataType>`.
  Unranked types keep the old rank-max fallback. `promote_type3` is unchanged.
- `type_promote.h` cannot include `DataTypeUtils.h` or `types.h`, because `float16.h` and `bfloat16.h` include it back.
  `DataTypeJoin.h` depends only on `array/DataType.h` and restates five leaf per-dtype functions. This is a documented
  duplication of facts, not of the join.

### 3. One per-dtype property source (ADR-0166 Decision 3)

`DataTypeUtils` is the per-dtype property source, and `ElementTypeTable` (ADR-0154) reads from it. The direction is
forced: `array/` is a lower layer than `graph/kernelspec/`.

- Added to `DataTypeUtils`: `exponentBits`, `mantissaBits`, `storageBits`, `isFloatType`, `isUnsignedIntType` and
  `isIntegerType`. The type-fact accessors are unguarded, because a dtype fact must not depend on `HAS_*` selective
  rendering.
- `ElementTypeTable` derives `elementClass`, `storageBits`, `exponentBits` and `mantissaBits` from these accessors.
  Supersedes: the earlier "not done in this pass" statement. The literal values are bit-identical.
- Stays table-local in `ElementTypeTable`: `canonicalNanBits`, `heldAs`, the `BOOL` `valueBits` convention and all
  spelling adapters.

### 4. The golden gate

`TypePromotionJoinConsistencyTest` in `platform-tests` (autodiff/samediff) reads the `promote policy=RESULT_TYPE` and
`promoteUnary policy=ACCUMULATOR` lines that `formatKernelSpecCatalogReport` (`KernelSpecConsistency.cpp`) emits. It
checks that Java gives the same answers; that the result is never narrower than either operand, re-derived from
`DataType`'s primitive properties rather than the join's own algorithm; that `resultType` is symmetric; and that all
15x15 pairs and all 15 unary answers are reported.

**Implementation state:** Implemented: the join, `accumulator()`, `resultTypeJoin`, compile-time `promote_type`, the
golden gate, `Mmul`/`matmulOutputType` delegation, the six `*_bp` gradient helpers, `NATIVE_AGGREGATE`, the FP8
`AggregateType` specializations, and the removal of `Shape.isR`/`isZ`. Partially implemented: the per-op
`DECLARE_SHAPE_FN` dtype picks. The lane builds and `kernelspec_gate.sh` have not been run.

**Open work:**
- The per-op `DECLARE_SHAPE_FN` dtype picks under `ops/declarable/generic/**` are unaudited. Each one that duplicates a
  pairwise decision should delegate to `resultType`.
- The matmul correctness pass (DSP regression gate) for the changed contraction-output dtype is still owed.
- `FLOAT8`/`FLOAT8_E5M2` coverage in `SD_PAIRWISE_TYPES_*` and `SD_COMMON_TYPES_ALL_L` is left open until a concrete op
  needs FP8 in the generic pairwise path.
- `integralPromotedComputeType` (`KernelExprMath.cpp`) and `integralPromotedCompute` (`KernelExprEmitter.cpp`) are two
  identical copies of raw C++ integral promotion. The shared-header consolidation is identified and not applied.

**Rejected alternatives:**
- A width-aware integer-versus-float rule for the join.
- Resolving incomparable float pairs to either operand.
- Folding `WIDEN_HALF_BF16`, `DOUBLE_OR_FLOAT32` or `INTEGER_PROMOTING` into `accumulator()`, or folding
  `EXACT_DOUBLE_OR_FLOAT32` into `DOUBLE_OR_FLOAT32`.
- Widening `SD_COMMON_TYPES_ALL_L` now for an FP8 pair that no op reaches.
- Including `DataTypeUtils.h` or `types.h` from `type_promote.h`, which creates an include cycle.
- Throwing on `UINT64` mixed with a signed integer.

### FP8 legalization

`FLOAT8` and `FLOAT8_E5M2` stay out of the shared type lists, because adding them to
`SD_COMMON_TYPES_ALL_L` grows the single, double and triple selectors by 15%, 33% and 54%. Each op
declares its mode in its own `DECLARE_TYPES` (`OpDescriptor::setFp8Legalization`,
`setFp8LegalizationFn`). `DeclarableOp::execute`'s `Fp8LegalizationGuard` reads only that declaration.

- `NONE` (default): the call is untouched.
- `STORAGE_COPY`: movement only; FP8 operands run as `UINT8` byte views.
- `WIDEN_COMPUTE`: FP8 inputs widen exactly to `FLOAT32`; FP8 outputs round once at the store.
- `ACCUMULATOR`: `WIDEN_COMPUTE` computing in `max(FLOAT32, non-FP8 floating inputs)`; admits a
  caller-supplied FP8 output.

The mode is declared, never inferred from traits, because `OP_TRAIT_DATA_MOVEMENT` also covers
arithmetic scatters. `STORAGE_COPY` exists because a widen/narrow round trip rewrites FP8 NaN codes,
which corrupts moved data.

**Input roles.** Each input has one role from `ops/declarable/InputRole.h`: `DATA` (default), `INDEX`,
`SHAPE` or `CONTROL`. The op declares INDEX and CONTROL with `addInputRole`; shape-value inputs are
`SHAPE`. `OpDescriptor::inputRole` is the one query. A non-`DATA` FP8 input carries its exact `FLOAT32`
value, so integer refusals hold. Lowering widens only `DATA` operands. Strings never convert:
`admitInputDataType` refuses `STRING_READ_AS_NUMBER` for a `CONTROL` or `INDEX` string input, or for one
that sizes an output.

**Per-call policy.** An argument-dependent mode is a declared set plus a policy that reads only dtypes
and I/T/B-arguments. A mode outside the set throws, naming the op.

**Registration.** A legalized op never names FP8 in `DECLARE_TYPES`; its FP8 operands are admitted by
rule. `validateFp8Legalization` rejects legalization on `VIEW_PRODUCING`, `CAST` or `RETAINED_OUTPUT`
ops, on ops that name an FP8 type, and `ACCUMULATOR` with `STORAGE_COPY`.

### FP8 to integer

FP8 to integer had no defined result: `sd_cast` (`types/saturating_cast.h`) and `TypeCast::convertElement`
(`loops/type_conversions.h`) covered only half and bfloat16. The rule is now the saturating float rule:
widen exactly to FLOAT32, NaN becomes 0, truncate toward zero, and saturate infinities and out-of-range
values to the target bound. In the lanes, `conversionRuleOf` returns `SATURATING_FLOAT_TO_INT`, and
`composeFromFp8Bits` decodes before `composeSaturatingFloatToInt`, which refuses FP8.

### Movement into another dtype

`reverse`, `reverse_bp` and `reverse_sequence` admit an `INHERIT` output of any input's dtype, but their
kernels dispatch on the source dtype alone. Movement now stores with value conversion: when dtypes differ,
the op reverses into a source-dtype temporary and assigns it to the output. `reverse` and `reverse_bp` pick
their FP8 mode per call: `STORAGE_COPY` when every output has the source dtype, otherwise `WIDEN_COMPUTE`.
An inheriting output that differs in being a string from a `DATA` input is refused (`STRING_KIND_MISMATCH`).
`reverse_bp` declares x `SHAPE`; `reverse_sequence` declares `seqLengths` `CONTROL`.

**Implementation state:** Decided in the source. Named tests: `Fp8ToIntegerSaturatingCastTest`,
`ReverseConvertAtStoreTest`.

**Open work:** The guard's temporaries are per-call allocations and would be freed under CUDA graph capture
while the graph still references them. This is a separate CUDA unit, red first under compute-sanitizer,
ending in plan-owned temporaries. `ACCUMULATOR` admission lands with the first op that opts in.

**Rejected alternatives:** `FLOAT8` in `SD_COMMON_TYPES_ALL_L`; inferring the mode from
`OP_TRAIT_DATA_MOVEMENT`; FP8 outputs admitted through `ANY`.

### One integral promotion definition (ADR-0166 Section 8)

Cited by code; the ADR text has no numbered section 8. Reconstructed on 2026-12-11 from
`graph/kernelspec/IntegralPromotedComputeType.h`. `integralPromotedComputeType(storage)` is the single
definition of raw C++ integral promotion for a stored value: INT32, UINT32, INT64 and UINT64 are
unchanged, and every narrower integral kind and BOOL become INT32. Both `KernelExprMath.cpp`'s
function-boundary composition family (`composeIntegralUnaryFloatBoundary`,
`composeIntegralBinaryFloatBoundary`, `composeIntegralUnaryAggregateBoundary`) and
`KernelExprEmitter.cpp`'s native-width INTEGRAL compute path use it. It replaced two separately
maintained copies. It is deliberately not `DataTypeUtils::accumulatorType`: accumulation keeps BOOL as
BOOL, while promotion makes it INT32.

## Central native dtype admission (ADR-0203)

**Former status:** Proposed (2026-11-28). Amends ADR-0131 (VALUE inputs), ADR-0166 (join; input roles)
and the `Fp8Legalization` contract.

Two native dtype-sweep failure families need one central rule: "failed check for output" (an output type
the descriptor does not list is refused) and single-T "Expected [X]; Actual [X, Y]" (mixed DATA operands
reach one-T kernels). Per-op edits are rejected.

### 1. One implementation: `admitCall`

`AdmittedCall admitCall(const OpDescriptor&, const CallTypes&)` (`ops/declarable/CallAdmission.h`)
returns `refusal`, `computeType`, the stage target of each input, the compute carrier of each output
and `sameTypeCall`. Every consumer calls it and re-derives nothing: validation, staging, the FP8 guard,
the KernelSpec oracles, `RowDispatchSelect`, DSP `admitSlotInputs` and `EagerCallAdmission.h`.
`valueInputComputeType` and `isValueInput` remain thin forms of it.

### 2. Which inputs stage: roles and op classes (ADR-0203 section 2)

- Only DATA inputs stage. INDEX, SHAPE and CONTROL inputs never stage. Roles live only in `InputRole`.
- PACKED is a new role for quantized payloads (scales, zero-points) that the op decodes itself. A PACKED
  input is never staged, converted or widened, and delegation passes it through. It ships with
  DATA-default staging.
- `setValueInputs` and `setValueInputFn` stay as declarations that the named inputs are DATA. Other
  non-DATA inputs need `addInputRole`.
- Declared in this unit: INDEX `fused_rope` 1, `dual_rope` 1, `fused_mrope` 1-3, `fused_qk_norm_rope` 4;
  SHAPE `dropout_bp`, `alpha_dropout_bp` 0; PACKED `quantized_matmul` 1, `ggml_qmatmul` 1,
  `ggml_dequantize` 0, `fp8_dequantize` 0-1. `reduce_max_bp` and `reduce_min_bp` x are DATA, protected
  by exactness (section 3), not by a role.
- Op classes, read through `hasAnyTrait`:
  - VALUE_COMPUTE (default): DATA inputs stage to the join.
  - STRUCTURAL_MOVE (`OP_TRAIT_STRUCTURAL_MOVE`, new): every output copies one input element or a
    constant. Each output keeps its own type and no join forms. A single-type body stages each
    mismatched DATA input first; a narrowing records `NARROWING_STORE`. `OP_TRAIT_DATA_MOVEMENT` is a
    different fact.
  - BITWISE_EXACT (`OP_TRAIT_BITWISE_EXACT`, new): bit ops never convert inputs, because bit width is
    their meaning. Outputs still convert at store.
- The traits are bits 49 and 50 of `OpTraits.h`. There is no `OpTraitTable` entry.

### 3. The exact join (ADR-0203 section 3)

Never stage into a lossy join. Exact targets by source: BOOL: every numeric type. UINT8: INT16, UINT16,
INT32, UINT32, INT64, UINT64, HALF, BFLOAT16, FLOAT32, DOUBLE. INT8: INT16, INT32, INT64, HALF, BFLOAT16,
FLOAT32, DOUBLE. UINT16: INT32, UINT32, INT64, UINT64, FLOAT32, DOUBLE. INT16: INT32, INT64, FLOAT32,
DOUBLE. UINT32: INT64, UINT64, DOUBLE. INT32: INT64, DOUBLE. INT64, UINT64: none. FLOAT8 (e4m3, e5m2):
HALF, BFLOAT16, FLOAT32, DOUBLE. HALF, BFLOAT16: FLOAT32, DOUBLE. FLOAT32: DOUBLE.

The join `J` is the narrowest type that every DATA input converts into exactly, with ties to floating
when any member is floating. Output 0 joins too when it is the same kind (floating or integer) and the
op lacks `OP_TRAIT_STAGED_FLOAT_OUTPUT`. BOOL never joins. A DATA input stages to `J` only when its type
differs from `J` and `checkInputMatch(i, J)` admits it.

When no exact common type exists (INT64 or UINT64 beside a floating member, or UINT64 beside a signed one):
- (a) Comparing, ordering, selecting and exact-bit ops never convert the blocking members. These are ops
  with `OP_TRAIT_COMPARISON`, `OP_TRAIT_LOGICAL`, `OP_TRAIT_BITWISE_EXACT` or `OP_TRAIT_STRUCTURAL_MOVE`,
  the within-operand comparing ops (argmax, argmin, sort, top_k, unique, `reduce_max_bp` / `reduce_min_bp`
  x, max-pool bp argmax) and the selecting ops `mergemaxindex` and `mergemax_bp`. Their `J` is the exact
  join of the rest. A single-T body there is a keep-list fix.
- (b) Combining arithmetic ops (`OP_TRAIT_BINARY_ELEMENTWISE`, `OP_TRAIT_TERNARY_ELEMENTWISE`,
  `OP_TRAIT_VARIADIC_ELEMENTWISE`, `OP_TRAIT_MATMUL`, and none of the (a) traits) convert only the
  blocking members, to DOUBLE, never to a narrower carrier. Each firing records an `INEXACT_JOIN` ledger
  fact and a DSP_DIAG `VERIFY` event.
- Other ops keep their own types (keep-list).

The join governs compute only. Output types do not change.

### 4. Outputs adapt; one refusal (ADR-0203 section 4)

Output `o` computes in `C_o = pickOutputDataType(descriptor, o, J)`; STRUCTURAL_MOVE outputs keep their
own type. Op-allocated and caller-provided outputs both convert once at store. A caller output that cannot
hold `C_o` exactly records `NARROWING_STORE` and is never refused natively. The one refusal is string
against numeric or BOOL, in either direction, with the message "Op: [name] output [o] is UTF8 but the op
computes FLOAT32: string and numeric types do not convert". The legalized-FP8 output rule
(`LegalizedOutputAdmission.h`) is consulted first.

### 5. Staging contract

`CallAdmissionStage` replaces `ValueInputDtypeGuard` in `DeclarableOp::execute` and wraps helper dispatch
and the body alike. Same-type calls allocate nothing and do not mutate the Context. Staging buffers are
owned by the Context (raw-pointer `AdmissionStaging`, deleted in `~Context`), reused across executions and
refreshed by `assign` on `block->launchContext()`. A miss inside a capture region
(`DebugHelper::inCaptureRegion()`) throws, with no fallback, so mixed-type plans stage at build or warmup.
No `syncToHost`, `syncToDevice`, stream sync or `tick*` is used. Each input that the op's write contract
names (`opWrittenInputs`) commits back once after an OK status. Original pointers are restored on scope
exit. `Fp8LegalizationGuard` runs first; its join is `admitCall`'s join over non-FP8 DATA inputs.

### 6. FP8 default (B) (ADR-0203 section 6)

The descriptor applies the default at registration. It covers every op that declares no legalization,
names no FP8 type (`namesFp8Type`) and is not VIEW_PRODUCING, CAST or RETAINED_OUTPUT. STRUCTURAL_MOVE ops
take STORAGE_COPY when all DATA inputs and outputs share one dtype, else WIDEN_COMPUTE. Every other op takes
WIDEN_COMPUTE. A per-op `setFp8Legalization` or `setFp8LegalizationFn` overrides the default, and a
declaration equal to the default retires. The movement policy lands only with or after the per-tuple FP8
carried derivation (`Fp8LegalizedCall` evaluates `fp8LegalizationFor` on the concrete tuple).

### 7. Paths that bypass `DeclarableOp::execute` (ADR-0203 §7)

Every path calls the one implementation.
- DSP slot execution: admission runs once per dtype tuple in `admitSlotInputs`; the stage runs inside
  `execute`.
- Java eager with override (`EagerCallAdmission.h`): `validateDataTypes`, then `execute`.
- `BooleanOp::execute` gains validation and staging around `validateAndExecute`. `DeclarableListOp::execute`
  gains input admission, but its NDArray inputs are not staged. The Vulkan host-loop bypass wraps
  `validateAndExecute` in `CallAdmissionStage`.
- Compiled lanes (Triton, Vulkan catalog, oneDNN Graph, OpenVINO) run no op body. They read `admitCall`
  through the KernelSpec oracles, and delegation converts only DATA operands.
- Java's legacy eager ops (the `exec(TransformOp)` family) previously called the legacy JNI `exec*` family
  with no descriptor, admission, FP8 legalization or staging. Every such call now goes through
  `execLegacyOp(extraPointers, legacyOpType, opNum, context, rng)`. Native resolves (family, opNum) to one
  `Legacy*Op` wrapper (`graph::newLegacySlotOp`) and runs it through `DeclarableOp::execute`. The ledger
  records each call once, there. `ScalarKernelOperands.of` pre-conversion and the `OpCoverageLedgerBridge`
  sites are removed.
- Interim: `TRANSFORM_STRICT` keeps Java's `castTo(z)` of x until `admitCall` stages strict inputs.

### 8. One source per dtype fact (ADR-0203 section 8)

- Admission is the descriptor. For a CANONICAL KernelSpec row, `effectiveKernelSpecDtypes` returns
  `nativeDtypeMask`, the op's `DECLARE_TYPES` probed through its descriptor. The hand-mask fallback is gone
  (NativeTypePolicy.cpp). LEGACY rows keep the union with their family mask; NATIVE_FUSED rows keep their
  hand mask.
- Signatures are body claims. `KernelSpec::validate` requires `.dtypes()` to equal the body-described
  union, so the mask is derived.
- A signature-less row's `.dtypes()` chooses only the sweep and sample dtypes. It is never zeroed.
- FP8 is carried, not signed. A `KDT_F8` or `KDT_F8_E5M2` signature is legitimate only for ops whose own
  type lists name FP8.
- `crossCheckKernelSpecCatalogRegistration` raises `CANONICAL_NO_NATIVE_DESCRIPTOR`,
  `NATIVE_REFUSES_EVERY_SAMPLE` and `FP8_SIGNATURE_WITHOUT_NATIVE_FP8`; `issueCount == 0` is required.
  `DTYPE_NOT_DECLARED` stays retired.

### 9. Ladder precision envelope (ADR-0203 section 9)

NativeDeclarableDtypeSweepTest's ladder runs each cell one dtype wider, rounds the result down and compares
it with native's narrow run. A bit-exact rule is rejected: 1-3 ULP rounding-path differences are not
defects. A floating mismatch is judged by the row's own precision envelope in T, on the `LADDER_REFERENCE`
side only; lane contracts are unchanged. The one native entry, `evaluateOpPrecisionEnvelopeOnReferenceLane`,
returns a centre and radius per element of one output.
- A RowGraph row uses the ADR-0141 composite envelope with the EXACT evaluator. Its centre is native's walk
  (`centreIsNativeWalk = 1`).
- A MAP row walks its body in DOUBLE, with transcendentals within `kTranscendentalUlpWide` ULP
  (`centreIsNativeWalk = 0`).
- A row with neither body nor RowGraph declines with "no program to propagate" and stays red. A decline
  loosens no comparison. Integral, linear-algebra and contraction cells keep `IntegerOverflow`,
  `LinalgErrorBound` and their contraction bounds.
- Each run must lie within its own envelope (`|native - centre| <= R`). The cell passes when
  `|native_T - round_T(wide)| <= R_T + R_wide + 0.5 ulp_T(round_T(wide))`. A RowGraph centre adds
  `|native - c|`. ADR-0141 case-(3) elements admit a non-finite reading; an output whose every element is
  case (3) fails.

### Scope split

Kept as body-specific drafts: legacy_shuffle, kv_scatter_dynamic, matrix_inverse, segment_sum BOOL,
where_np, sequence_mask, broadcast_dynamic_shape, cumprod_bp. Independent-typed DATA (the fused_layer_norm_bp
gain and bias) is not a role.

**Implementation state:** Proposed. The source records the hand-mask fallback as removed and says the two
new traits are added in the header round; it states no other landed parts.

**Open work:** PACKED ships with DATA-default staging; the section 6 movement policy follows the per-tuple FP8
derivation; the `TRANSFORM_STRICT` and `TRANSFORM_BOOL` interim rules await `admitCall` and an audit of which
ops pass y; rows with no exact common type stay keep-list items.

**Rejected alternatives:** per-op `setValueInputs` lists and N-series patching; lossy joins; the ADR-0166 join
result (FLOAT32 for INT64 + FLOAT32) as a combining op's carrier; an `OpTraitTable` entry;
`OP_TRAIT_DATA_MOVEMENT` as the structural-move fact; a bit-exact ladder rule; the r1 centre-distance
acceptance term.
