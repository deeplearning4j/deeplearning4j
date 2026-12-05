# ADR 0154: Central element types, conversion compositions and reduction identity

## Status

Proposed. Central primitives implemented in source. CPU-MLIR, StableHLO/PJRT and MLX lanes are migrated; NNAPI uses per-monoid coverage. Every other lane has pending migration instructions (see Consequences). Verified with syntax checks only: no native build and no platform-tests yet.

Extends ADR-0141 (One Meta Emitter) and ADR-0147 (lane arithmetic policy).

## Context

Every KernelSpec lane re-derived the same type-level facts and conversion rules on its own:

- **dtype tables.** There was one `DataType` → element-type switch per lane: MLIR, CUDA C, PTX, StableHLO text, MLX, oneDNN, OpenVINO, ACL, NNAPI and PJRT. They disagreed with each other:
  - StableHLO spelled `FLOAT8` as `f8E4M3FN`, while `PjrtClientManager::toPjrtType` answered `PJRT_Buffer_Type_INVALID` for both FP8 types.
  - The CPU-MLIR scalar table knew no INT8/16 or unsigned types.
- **The saturating float → integer rule** (`types/saturating_cast.h`) had eight hand-written copies with their own bounds constants. The StableHLO copy built its bounds in the source float type and treated FP8 sources as saturating. Native's FP8 → integer is a raw `static_cast` (undefined out of range), so that is not the native rule.
- **Storage narrowing.** Native rounds once (round to odd through FLOAT32, then to nearest) and pins NaN to canonical bits (HALF 0x7FFF, BFLOAT16 0x7FC0). This had five copies outside `MlirNarrowing.h`. StableHLO did neither: its narrowing was a plain `stablehlo.convert`.
- **The INTEGRAL contract** (DIV x/0 = 0, MIN/-1 = MIN; shift counts read unsigned; ABS wraps) was spelled per lane. StableHLO lowered integer DIV to `stablehlo.divide`, which is implementation-defined at both undefined points.
- **ROUND** (half away from zero) and **ATAN** compositions: `composeAtan` existed but was not registered in `exprComposition`. ROUND had no ExprGraph composition, so lanes without a native half-away round could not compose it.
- **Reduction identities.** Lanes converted `reduceMonoidIdentity`'s double sentinels (±inf) to integer accumulators themselves. MLX's `static_cast<int64_t>(-inf)` was undefined behavior.
- **Per-type reduction legality.** NNAPI (MAX/MIN and SUM/PROD over INT32 only; ARGMAX over FLOAT32/INT32), ACL, OpenVINO, MLX and oneDNN decided these legalities at emission time. `TensorLaneTable` had no declarative way to say "this monoid only over these accumulator types".
- **Raw truthiness.** A MAP input with `rawTruthiness` skips WIDEN, and every lane rediscovered such a "raw predicate" from value identity or type mismatches. Node-policy wrappers that rebuilt `ExprStatementArgs` by brace-initialization dropped the fields the walk adds.

## Decision

New concepts live in new headers under `libnd4j/include/graph/kernelspec`. No vendor header is included by central code.

### 1. `ElementTypeTable.h` / `impl/ElementTypeTable.cpp`

- One `ElementTypeInfo` record per `DataType`:
  - `ElementKind`, `ElementClass` (float / signed / unsigned / bool);
  - storage bits and value bits (BOOL: 8 / 1);
  - exponent and mantissa bits, `hasInfinity`;
  - `canonicalNanBits`;
  - `heldAs`, the storage-vs-compute rule: HALF/BF16/FP8 compute in FLOAT32, and BOOL is held as itself.
- Spelling adapters:
  - `mlirElementSpelling`;
  - `stableHloElementSpelling`;
  - `cudaCElementSpelling` (the NVRTC prelude's `sd_half` / `sd_bf16`);
  - `cudaCStorageSpelling` (BOOL → `uint8_t`);
  - `ptxMemorySuffix`, `ptxIntegerContainerBits`.
- `VendorElementMap<Vendor>`: a lane's vendor-enum table keyed by `ElementKind`, with the reverse lookup. The vendor type need not be default-constructible.
- `ElementTypeMlir.h`, for MLIR-only translation units: `kspecElementType(builder, dtype, asStorage)`. BOOL is i1, or i8 as storage.
- **FLOAT8 resolution:** `FLOAT8` is E4M3FN and `FLOAT8_E5M2` is E5M2, as `DataType.h` documents. StableHLO keeps `f8E4M3FN` / `f8E5M2`, and PJRT now maps them to `PJRT_Buffer_Type_F8E4M3FN` / `PJRT_Buffer_Type_F8E5M2`.

### 2. `ConversionCompositions.h` / `impl/ConversionCompositions.cpp`

- `conversionRuleOf(from, to)` classifies a conversion into one of the native rules:
  - IDENTITY, TO_BOOL, FROM_BOOL;
  - INTEGER_WRAP, INTEGER_TO_FLOAT;
  - FLOAT_WIDEN, FLOAT_NARROW, FP8_NARROW;
  - SATURATING_FLOAT_TO_INT;
  - UNDEFINED: FP8 → integer, or a type with no element kind.
- Plans carry every constant from the single source of truth:
  - `saturatingConversionPlan` uses `SaturatingIntBounds`. For 32/64-bit destinations, `clampHigh` is the largest float below 2^k, plus a `patchMax` select of the exact max(Z).
  - `storageNarrowingOf` holds the round-to-odd need and the canonical NaN bits.
- Primitive-parametric compositions over a **ConversionLane**. A lane supplies nine primitives: `constant`, `bitsConstant`, `convert`, `bitcast`, `unary`, `binary`, `compare`, `select`, `logical`. The compositions are:
  - `composeSaturatingFloatToInt`;
  - `composeRoundToOddDoubleToFloat`, `composeRoundToOddIntegerToFloat`;
  - `composeFloatToBfloat16Bits`, `composePinCanonicalNan`;
  - `composeNarrowFloat`, `composeIntegerToFloat`;
  - `composeIntegerQuotient`, `composeIntegerShift`, `composeIntegerAbs`.
- `conversionRejection(from, to, ConversionPrimitiveSupport, lane)` is the admission answer. A lane that cannot express BITCAST, UINT16/UINT32 bit patterns or DOUBLE declines the conversion. It never substitutes a plain convert.
- `ConversionCompositionsMlir.h`: `MlirConversionLane` implements the nine primitives with arith ops over scalars or shaped values. The bitcast instruction is pluggable (Triton passes `tt.bitcast`).

### 3. ExprGraph compositions (`impl/KernelExprMath.cpp`)

- `exprComposition` now registers **ROUND** as half away from zero. It uses only integral constants (`(|x| - floor|x|) * 2 >= 1`; the sign of zero is preserved via `x * 0`), so it stays safe under INTEGRAL composition.
- **ATAN** is registered as `composeAtan` through an ExprGraph lane. Under `seal()`'s one-pass probe, a lane composing ATAN must map what it expands to.

### 4. Reduction identity and per-type legality

`ReduceContract.h` gains:

- `reduceMonoidIdentityBits(monoid, dtype)`: native's starting value as the accumulator's bit pattern.
  - Floats: 0 / 1 / -inf / +inf in their own format.
  - Integers: 0 / 1 / min(T) / max(T).
  - BOOL: false / true / false / true.
- `integralConstantBits(value, dtype)`: ±inf → min/max; NaN throws; finite values go to two's-complement bits masked to the width.
- `LibraryReduceSemantics` (`LibraryNanRule`, `LibraryTieRule`, `nativeFoldOrder`, `integerWraps`).
- `reduceMonoidLegality(monoid, accumulator, semantics)`: native requires a NaN skip for float MAX/MIN/ARGMAX/ARGMIN, ties to the first position, its own fold order for float SUM/PROD, and integer wrap.

`KernelTemplates.h` `TensorLaneTable` gains:

- `coversMonoid(monoid, {types})`: per-monoid accumulator coverage;
- `monoidSemantics(LibraryReduceSemantics)`: library rules checked through `reduceMonoidLegality`;
- `monoidTypeRejection` and `legality(REDUCE, monoid, accumulator)`.

`admitPasses` and `admitPresentedFold` read these with the lane's bound accumulator (`LaneAccumulator<Lane>`, the lane's `accumulatorType()`). A lane that declares either property must report `accumulatorType()`; this is a `static_assert`. An unbound accumulator is declined (fail closed). An EXPANDed REDUCE is the template's own native fold and is not affected.

### 5. Raw truthiness and the node policy

- `ExprStatementArgs` gains:
  - `rawTruthiness`;
  - `rawValues`, every node's raw type indexed by node;
  - `rawTruthinessOf(child)` and `rawOperand()`.
- `emitExpr` takes `ExprRawInputs` (per INPUT ordinal). `kernelExprRawInputs(plan)` builds it, and the MAP template passes it (`map_templates::mapAllWithRawInputs`).
- Wrappers must copy args whole and replace only `a` / `b` / `c`.
- `NodePolicyTemplates.h`: `scopedComputeNodePolicy<Lane, Scope>` is the compute-type node policy written once (it rescopes a lane copy to a node's `computeType`; `NodePolicyTemplates.h:28-31`). A lane supplies a Scope that overrides any of the static hooks of `DefaultComputeScope`:
  - `admit`, `passThrough`;
  - `scope`, `scopeAdmission`;
  - `operand` (never called for a raw predicate);
  - `result`, `commit`.

## Consequences

### Lanes migrated

- **CPU-MLIR** (`CpuIRBuilder.cpp`, `CpuKernelExprLane.cpp`):
  - The CAST dispatcher classifies with `conversionRuleOf` and rejects UNDEFINED and FP8_NARROW.
  - float → int uses `composeSaturatingFloatToInt` through `MlirConversionLane`, replacing eight hard-coded bound tables.
  - Element types come from `kspecElementType`.
  - Integral constants come from `integralConstantBits`.
  - `emitTypedPrimitive` copies args whole and honors `rawTruthinessOf`.
  - The node policy is `scopedComputeNodePolicy<CpuExprLane, CpuComputeScope>`.
- **StableHLO / PJRT** (`StableHloKernelExprEmitter.cpp`, `PjrtClientManager.cpp`):
  - Element spelling is central.
  - A `StableHloConversionLane` routes saturating, FLOAT_NARROW (round to odd + canonical NaN, previously missing) and INTEGER_TO_FLOAT (round to odd for int ≥ 32 → BF16) through the compositions.
  - FP8 sources are no longer treated as saturating. UNDEFINED and FP8_NARROW are declined at `bindTypes` admission.
  - Integer DIV / SHL / SHR use `composeIntegerQuotient` / `composeIntegerShift`. This fixes x/0 and MIN/-1.
  - The node policy copies args whole.
  - PJRT maps FP8 through `VendorElementMap<PJRT_Buffer_Type>`.
- **MLX** (`MlxKernelExprLane.cpp`):
  - `laneConstant` uses `integralConstantBits`, removing the `static_cast<int64_t>(-inf)` UB.
  - The saturating narrowing uses `saturatingConversionPlan`.
  - The NaN bits come from the element table.
- **NNAPI** (`NnapiKernelExprLane.cpp`): MAX/MIN/SUM/PROD → INT32 and ARGMAX/ARGMIN → FLOAT32/INT32 are now `coversMonoid` admission data, not emission-time failures.

### Lanes pending (owned by other workers)

Each item names the exact replacement for that lane's own copy.

- **oneDNN** (`OneDnnGraphKernelExprLane.cpp`):
  - dtype map → `VendorElementMap<dnnl::...::data_type>`;
  - saturating → `composeSaturatingFloatToInt`;
  - node policy → `scopedComputeNodePolicy`;
  - REDUCE → `coversMonoid` / `monoidSemantics`.
- **OpenVINO**:
  - `mapDataType` → `VendorElementMap<ov::element::Type_t>`;
  - saturating (≈2224-2381) → `composeSaturatingFloatToInt`;
  - `narrowRealDeviceNan` → `composeNarrowFloat` / `composePinCanonicalNan`;
  - ROUND → the registered composition;
  - shift/div (≈934-986) → `composeIntegerShift` / `composeIntegerQuotient`;
  - node policy (≈1234-1255) → `scopedComputeNodePolicy`;
  - `reduceKept` legality → `coversMonoid` / `monoidSemantics`.
- **ACL**:
  - `mapDataType` / `dataTypeToArmCode` / `nativeRegionArmType` → `VendorElementMap<arm_compute::DataType>`;
  - float REDUCE MAX/MIN has no NaN gate → declare `monoidSemantics({UNPROVEN, ...})` or `coversMonoid(MAX/MIN, integer types)`.
- **NNAPI**: `toNnapiOperandType` / `dataTypeToNnapiCode` → `VendorElementMap<int32_t>`; saturating (≈893-935) → composition. ARGMAX/ARGMIN over FLOAT32 keeps an unproven NaN/tie rule. Declaring `monoidSemantics` would decline it, which is a coverage decision for the NNAPI owner.
- **Triton**:
  - type tables → `kspecElementType`;
  - saturating (`TritonIRBuilder_internal.h` ≈319-417) → `MlirConversionLane{..., tt.bitcast}` + `composeSaturatingFloatToInt`;
  - node policy (≈618-675) → `scopedComputeNodePolicy`;
  - raw predicates → `rawTruthinessOf`.
- **Vulkan**:
  - type tables → `kspecElementType`;
  - saturating (≈1509-1551) → composition;
  - ROUND (≈354-367) → the registered composition;
  - node policy (≈2294-2351) → template;
  - `vulkanIsRawPredicateOperand` → `rawTruthinessOf`;
  - `VulkanPipelineCache.cpp`'s BF16 storage pass → `composeFloatToBfloat16Bits`.
- **NVRTC / PTX**:
  - `nvCudaTypeName` → `cudaCElementSpelling`;
  - PTX suffix/container → `ptxMemorySuffix` / `ptxIntegerContainerBits`;
  - truth compares → `rawTruthinessOf`;
  - the NVRTC storage round must not double-round under DOUBLE compute → `composeNarrowFloat`.

### Verification still required

- Native CPU / CUDA / TPU builds.
- Cast parity per backend (every pair, including NaN/±inf/2^k edges and int ≥ 32 → BF16).
- Reduction parity (integer MAX/MIN identities, NNAPI coverage).
- KernelExpr ROUND/ATAN parity.
- `tools/agent-workflow/kernelspec_gate.sh`.
- The DSP core batch.

MLX, ACL and NNAPI bodies compile only with their SDKs. The NNAPI body is checked by the Android cross-syntax probe; MLX is not checked on a Linux host.

## Decision addendum: one compute-type rule (2026-11-06)

### Context

Each program family picked its own compute type at its own `bindTypes(d, compute, storage)` call in `RowDispatchSelect.cpp`, about 80 calls in all. Some widened narrow float storage (`floatAccumulatorOf`, the norm, loss, reduce and matmul accumulators). Many passed the storage type straight through as compute. PTX, NVRTC and Triton do not compute in HALF or BFLOAT16, so every family of the second kind silently had no GPU lane at F16/BF16. These families were then found one test failure at a time (the latest was `multi_lora_matmul_bp` at F16/BF16).

### Decision

- **One rule.** `bindTypes` is the only place `RowDispatch::compute` is set. A program never computes in HALF or BFLOAT16: the bound compute passes through `floatAccumulatorOf(compute, WIDEN_HALF_BF16)`, so arithmetic over narrow float storage runs in FLOAT32. The templates WIDEN on load and NARROW on store, because they key conversions on `d.compute` differing from the storage type. Integer, BOOL, FLOAT32 and DOUBLE compute are unchanged. A storage-only transport (`RowDispatch::storageOnly()`) does no arithmetic and keeps its bound type. RowGraph composite parts are described through the same describers, so they get the rule too.
- **One invariant.** `bindLaneTypes` (`RowDispatch.h`) is the single entry every type binding takes on every lane. A non-storage-only binding that still carries HALF/BFLOAT16 compute is a central defect, never the lane's own limitation. It is rejected with the framework's fixed marker `kCentralComputeTypePrefix`.
- **One gate check.** The coverage census classifies that marker as cause `CENTRAL_COMPUTE_TYPE:<row>` (decline kind `DTYPE_NARROWED`). `crossCheckCentralComputeTypes()` (`KernelLaneCoverage.cpp`) uses the same cached row sweep as `crossCheckEmissionDefects()` and folds every such cell into the catalog issue count `kernelspec_gate.sh` gates on. A family hook that binds narrow-float compute on its own therefore fails the gate in one run, on every lane and dtype it affects.

### Numerics

- **Single-operation programs:** widen, operate, narrow is bit-identical to native half arithmetic. FLOAT32's 24-bit significand is at least 2p+2 bits for HALF (p = 11) and BFLOAT16 (p = 8), so the double rounding is innocuous.
- **Multi-step accumulation:** a fold now rounds once at the store, not at every step. The result is at least as accurate as a native kernel that accumulates in T. A native kernel that accumulates in T for HALF/BFLOAT16 is the narrow one and is widened to match, never the reverse.

## Decision addendum: INTEGRAL compute is native C++ integral promotion, not the storage type (2026-11-08)

### Context

The one compute-type rule above widens narrow *float* storage (HALF/BFLOAT16) to FLOAT32 because no GPU lane computes in HALF/BFLOAT16 directly. `KernelComputeType::INTEGRAL` had the parallel gap on the *integer* side: `admitKernelExpr`/`resolveVariadicComputeType` (`KernelExprEmitter.cpp`) pinned `compute = valueStorage` for every integer/bool storage, so a row authored once as one `ExprGraph` body rendered INT8/UINT8/INT16/UINT16/BOOL arithmetic at that narrow width in every lane. Native C++ never computes at that width: every raw operator (`+ - * unary- comparisons ?: && || ! & | ^ ~ << >>`) promotes all five of those types to signed `int` first, and narrows back only at an explicit cast, a function-call boundary, or the op's own return. Two proof cases showed the DSL's per-node storage-width wrap disagreeing with that: `LstmClip` (`ops.h`, `d1 < -_v` compares the *un-narrowed* negation of `_v` against `d1`, not a storage-width-wrapped one) and `sd_re<T>` (`templatemath.h`, `sd_abs<T,T>(val1 - val2)` narrows the un-narrowed difference to `T` *before* `ABS` runs, at the call boundary). The former is wrong under the DSL's old literal-storage-width contract; the latter shows the opposite failure mode (no interior narrowing at all) is equally wrong once the compute width is promoted away from storage.

### Decision

- **One rule, the integer half of the existing one.** `integralPromotedCompute` (`KernelExprEmitter.cpp`) is the only place an INTEGRAL invocation's `compute` is resolved: INT32/UINT32/INT64/UINT64 are their own storage type unchanged (C++ does not promote them further); INT8/UINT8/INT16/UINT16/BOOL compute at INT32, mirroring native's own promotion exactly. `KernelExprInvocation::valueStorage` (new field) records what `compute` promoted *from*, independently of `KernelExprInvocation::storage` (the output's own type, which a predicate/selection/index-fold row pins independently of the value type the body actually computes on).
- **The body is rewritten once, centrally, never by a lane.** `composeIntegralPromotionGraph` (`KernelExprMath.h`/`.cpp`) rewrites the row's `ExprGraph` for the promoted width, wired at the single place `RowDispatchSelect.cpp`'s `describeMap` used to special-case BOOL arithmetic alone (`exprBoolComposition`/`composeBoolExprGraph`, now removed -- subsumed, since narrowing promoted-int `ADD` through `!= 0` is exactly `BIT_OR`, etc.). Per node:
  - a **raw-operator** node (`ADD`/`SUB`/`MUL`/`NEG`/`CMP_*`/`SELECT`/`AND`/`OR`/`NOT`/`BIT_AND`/`BIT_OR`/`BIT_XOR`/`BIT_NOT`/`SHL`/`SHR`) is untouched: it computes unnarrowed at the promoted width exactly as the matching C++ operator would, and the row's existing output NARROW (`MapTemplates.h`) already performs the one narrow native itself performs, at the root;
  - a **function-boundary** node (`ABS`, `MIN`, `MAX`, `DIV`, `FMOD`, `REMAINDER`, `STORAGE_ROUND`) has its operands narrowed to the real storage type first and its own result narrowed again, reproducing the implicit argument conversion at a native call whose parameters are storage-typed (`sd_abs<T,T>`/`sd_min<T,T,T>`/`sd_max<T,T,T>`/`sd_quotient<T>`);
  - a **width-defined** node (`ROTL`, `ROTR`, `MUL_HI`) is fully expanded at the real storage width (`composeRotl`/`composeRotr`/`composeMulHi`, never left to run at the promoted width, since their meaning depends on the exact bit width);
  - `FLOOR`/`CEIL`/`ROUND`/`RINT`/`TRUNC` are untouched: their `exprIntegralComposition` entry is the identity, width-invariant.
  - the float32-promoted family (`EXP`/`LOG`/`LOG1P`/.../`POW`/`ATAN2`) is a function boundary too: platformmath.h's generic `p_exp<T>`/`p_pow<T>`/... take and return `T`, narrowing the float32 primitive's result through `sd::sd_cast<float, T>` (`SATURATING_FLOAT_TO_INT`), not a raw `static_cast<T>`. Its operands narrow around the float32 primitive `exprIntegralComposition` gives the node exactly as before; its *result* narrows through the same saturating rule, directly into `storage`'s own `[min, max]` -- `sd::sd_cast<float, T>` never saturates to a wider register first and then wraps down, so neither does the composed narrow (see the Numerics note below for why). At `INT32`/`UINT32`/`INT64`/`UINT64` storage, `compute == storage` already (no promotion to rewrite the body for), so this clamp is reached a different way: `exprIntegralWideStorageComposition<Storage>` (`KernelExprMath.cpp`), selected at the one place a live lane's own walk asks for an INTEGRAL node's meaning (`ExprLaneTable::composedBody`, handed the lane's `boundCompute()`) rather than during this central pre-rewrite.
  - The narrow itself is built from existing INT32-computed primitives (no lane needs a new statement): `BIT_AND` with a mask for an unsigned storage, `(x & mask) ^ sign - sign` for a signed one, `SELECT(CMP_NE(x, 0), 1, 0)` for BOOL (narrowing to bool is `!= 0`, never a low-bit truncation).
- **The quotient's BOOL exclusion is lifted.** `nodeHasIntegralMeaningAt` (`KernelSpec.cpp`) no longer excludes `DIV`/`FMOD`/`REMAINDER` at BOOL: under the promoted compute they have the same well-defined meaning any other narrow integral storage gets, through `sd_quotient` (`x / 0 = 0`). The native ops that refused a BOOL divisor (`divide`/`divide_no_nan`/`floordiv`/`floormod`/`reverse_divide`'s `REQUIRE_TRUE(!y->isB())`, and `NDArray::applyTrueBroadcast`/`applyBroadcast`/`divRowVector`'s matching checks) no longer do: native computes the same quotient, so the refusal was a narrowing, not a contract.
- **A floating scope inside an INTEGRAL walk ends where its value leaves it, through an explicit `CONVERT` node (ADR-0165 Decision 1, Migration step 2).** A node's `computeType` (a float `DataType`; formerly the width-coded `computeBits`, see the 2026-11-13 note below) is a floating scope in an INTEGRAL program too (the float32 primitive above). Its integer operands convert in, it and every node of the same scoped region (a lane's own composition of a scoped `POW`, whose nodes inherit the scope) compute floating, and the value converts back to the integral compute only where it leaves the scope: an output root, or a value an unannotated node consumes. For the float32-promoted function-boundary family specifically, `composeIntegralFloatReturn` (`KernelExprMath.cpp`) builds exactly two `CONVERT` nodes at that exit -- `CONVERT(storage)`, clamping the value directly into `storage`'s own `[min, max]` (`ConversionRule::SATURATING_FLOAT_TO_INT`, `composeSaturatingFloatToInt`), then `CONVERT(compute)`, re-widening it into the ambient integral compute type -- never into `integralPromotedCompute`'s target first and then wrapped down to `storage`, which is a different (and wrong) value for an `INT8`/`UINT8`/`INT16`/`UINT16` destination (e.g. `exp(10)` into `INT8`: wrapping a 32-bit-saturated `22026` down to `10`, instead of saturating straight to `127`). Every lane dispatches `CONVERT` to the identical `ConversionLane` composition its own explicit-cast path already uses (never a lane-local scope-exit branch of its own; the former `ExprStatementArgs::scopeExit` flag that fed those branches is deleted), so whatever the boundary resolves to sees an already-finite, already-in-range value and is therefore well-defined, never a raw truncation of a NaN/out-of-range/`+-inf` float. Converting after every scoped node would truncate a composed POW's intermediates. The scoped region's constants and comparisons are floats of its width (`resolveExprLiteral`, `resolveExprCompareOrder`), and an INTEGRAL walk's output narrows from the integral compute (`exprOutputValueType`). A lane that cannot run the scope (OpenVINO: f32 only, below its i32 carrier) supplies the node natively.
  `composeSaturatingFloatToInt`'s own `>= 32`-bit exact-maximum patch (`saturatingConversionPlan`'s `patchMax`) reads that maximum from `g.c(+infinity)`, not `g.c(double(maxBits))`: `INT64_MAX`/`UINT64_MAX` are not exactly representable in a C++ `double` either (63/64 significant bits versus a double's 53-bit mantissa), so a literal double holding the rounded value would resolve to the wrong bit pattern through `resolveExprLiteral`/`integralConstantBits`'s generic numeric path (`INT64_MAX` rounds up to `2^63`, whose bits are `INT64_MIN`). `+infinity` instead takes `integralConstantBits`'s dedicated `isinf` branch, which reads the destination type's exact bit pattern directly (`integralMaxBits`, `ReduceContract.cpp`) -- the same sentinel `REDUCE`'s own `+inf`/`-inf` identity constants already rely on being exact, reused here instead of re-derived.
- **No reduction/scan/accumulator contract changes.** No `REDUCE`/`SCAN`/`INDEX_REDUCE` template reads `KernelExprInvocation::compute` as its accumulator type (that is `reduceProgramOf`'s own resolution); the promotion is scoped to the elementwise value walk the same way the float addendum above scoped its widening to `RowDispatch::compute`, never an accumulator. `KernelComputeType::INTEGRAL_ACCUMULATE` is untouched.

### Numerics

- **Raw operators:** bit-identical to native, by construction -- the DSL's unpromoted node is now the exact same C++ expression native evaluates before its own narrowing cast, including `SHL`/`SHR`'s native-matching behavior for a shift count at or beyond the real storage width (the promoted-width ambient shift and the real-width one agree once the output's final NARROW reduces both modulo the storage width).
- **Function-boundary ops over integer operands (`ABS`/`MIN`/`MAX`/`DIV`/`FMOD`/`REMAINDER`):** bit-identical to native's own call-boundary narrowing, including `DIV`'s `MIN / -1 = MIN` wraparound, which is only reachable once the quotient narrows back down past the promoted width. These operands and results are already integer-typed, so there is no float to saturate and this family is unaffected by the addendum below.
- **The float32-promoted function-boundary family (`EXP`/`LOG`/.../`POW`/`ATAN2`):** narrows its float result through `SATURATING_FLOAT_TO_INT`, not native's own raw `static_cast<T>`. That raw cast is undefined behavior in C++ for a NaN/out-of-range/`+-inf` float; the host compiler and nvcc resolve the same undefined cast differently (x86's integer-indefinite `0x80000000`-style sentinel vs. PTX `cvt.rzi.sat`'s hardware saturation), so replicating it literally made CPU and CUDA builds disagree with each other on these ops (e.g. `pow(0, -3)` on an `INT32` storage: host `INT32_MIN`, CUDA `INT32_MAX`). Saturating is the one narrowing rule already declared and shared by every explicit cast in the framework (`types/saturating_cast.h`); adopting it here instead of replicating the undefined cast makes every backend agree by construction, independent of which compiler resolves the cast. Native itself narrows this family the same way, through `sd::sd_cast<float, T>` in `platformmath.h`'s generic `p_exp<T>`/`p_pow<T>`/... fallbacks -- so native and the symbolic composition still agree with each other, just on a defined value instead of an undefined one.
- **Width-defined ops (`ROTL`/`ROTR`/`MUL_HI`):** bit-identical to native, because they are fully expanded at the real storage width before any lane renders them -- the promoted compute type never appears in their own arithmetic.

## Addendum: a node's compute scope is decoded through the element table (2026-11-13 compute-type migration)

The width-coded `ExprNode::computeBits` field this ADR's earlier sections refer to is gone: a node's
scope is `DataType computeType` (`KernelExpr.h:632`, `UNKNOWN` = inherit the lane's accumulator /
the walk's compute type), and `ExprGraph::setNodePolicy` / `MatmulProgram::enforceEpiloguePolicy`
take that `DataType` (`KernelExpr.h:760`, `ContractTemplates.h:156`). What a scope means --
width, signedness, float versus integer -- is read from this ADR's element table
(`elementTypeInfo(computeType)`; `valueBits` is the computed width, `storageBits` the stored one,
`ElementTypeTable.h:96-99`), not from a width carried on the node:

- Lanes read a node's scope as `elementTypeInfo(node.computeType)`: the reference lane
  (`reference/ReferenceKernelLane.cpp:1316`), CPU-MLIR (`cpu/CpuKernelExprLane.cpp:1230`,
  `cpu/CpuKernelExprMetadata.h:258`) and the SPIR-V lane state, which takes
  `elementTypeInfo(elementTypeInfo(node.computeType).heldAs).valueBits`
  (`kernelspec/SpirvLaneTypeState.h:176`).
- `storageRoundIsIdentity(int computeWidth, int storageBits)` (`kernelspec/FmaSumContraction.h:135`)
  keeps its plain width ints -- they are lane state, the lane's compute width
  (`elementTypeInfo(computeType).valueBits`, per the comment at `:131-134`) over its float storage
  width -- and so do the other lane-local widths: Vulkan `computeFloatBits`
  (`SpirvLaneTypeState.h:54`), Triton `ambientWidth` (`gpu/TritonKernelExprLane.cpp:269`) and
  NVRTC/PTX `integerBits` (`gpu/PtxKernelExprLane.h:350`). None of them is the removed node field.
- Reduction accumulators are untouched by this migration; they were already resolved by
  `reduceProgramOf`, not by a node scope (see "No reduction/scan/accumulator contract changes" in
  the 2026-11-08 addendum above).

## Decision addendum: a HALF NaN widens to one canonical NaN (2026-11-16)

### Context

FLOAT_WIDEN was "exact, the lane's plain conversion". For a HALF NaN, the plain conversion does
not give the same bits everywhere:
- CUDA's `cvt.f32.f16` discards the sign and payload and yields `0x7FFFFFFF`. NVIDIA's host
  emulation `__internal_half2float` (cuda_fp16.hpp) shows this.
- Native `cpu_ihalf2float` (types/float16.h) matched CUDA only on the default `x86-64` build
  (software path). The `avx2`/`avx512` classifiers define `SD_F16C` and used `_cvtsh_ss`, which
  keeps the sign and payload and quiets: `0x7FFF` → `0x7FFFE000`. So two nd4j-native classifiers
  disagreed bit for bit.
- Several lanes' plain widenings keep the payload: SPIR-V `OpFConvert`, LLVM `fpext` on x86,
  OpenVINO `Convert`, MLX `astype`.
- `MlirHalfWiden`'s NaN class produced a third pattern, `sign | 0x7fc00000`. Its sign shift also
  put the sign at bit 15, not 31.
- On Vulkan the conformance cells `CONVERSION_CELL F16 F32` and `F16 F64` reported MISMATCH.

BFLOAT16 has no such split. Its widening is a 16-bit shift, which keeps the payload, in native
(`bfloat16::operator float`), in CUDA's `__bfloat162float` (host and pre-sm_90 device) and in every
lane. It is unchanged.

### Decision

Every HALF NaN widens to FLOAT32 `0x7FFFFFFF`, and to DOUBLE `0x7FFFFFFFE0000000`, that float's
exact widening. The user chose the canonical rule over payload preservation because CUDA, ADR-0122's
FP8 rule and the reference expectation already follow it. Only quiet-NaN payload bits are lost;
NaN-ness and every non-NaN value are unchanged.

- `halfWidenedNanBits(to)` (ConversionCompositions.h) is the one source of the bits.
- `composeFloatWiden(m, x, from, to)` is FLOAT_WIDEN: the plain conversion, with a HALF NaN pinned.
  The NaN test reads the widened value, because no lane computes in a narrow float.
- Native: `cpu_ihalf2float`'s F16C path masks a NaN to `0x7fffffff` after `_cvtsh_ss`. It is
  branch-free, like the software path.
- These lanes' FLOAT_WIDEN arms call `composeFloatWiden`: CPU-MLIR (`cpuCastFloatToFloat`,
  `convertFloat`), SPIR-V/Vulkan/Level Zero (`SpirvNumericPrimitives.h convertFloat`), Triton
  (`castTo`), StableHLO (`convertShaped`), MLX and OpenVINO (`narrowRealDeviceNan`).
- `MlirHalfWiden`'s NaN class yields `halfWidenedNanBits(FLOAT32)`.
- NVRTC/PTX widen through CUDA's own `cvt.f32.f16` and are unchanged. Their DOUBLE leg
  (`cvt.f64.f32` of `0x7FFFFFFF`) must be confirmed by the CUDA conversion cells.

Scope: the conversion's result. Arithmetic on a NaN propagates a hardware-defined payload (x86
keeps the first operand's, NVIDIA returns its canonical NaN), and no lane promises its bits.

### Open (superseded by the central float conversion below)

oneDNN Graph (`TypeCast`), ACL (`NECast`) and NNAPI (`CAST`) widen through a vendor cast. Their
conversion adapters have no `bitcast`, and their `bitsConstant` makes INT32 only. NNAPI has no
reinterpret op at all. None of them can express the pinned bits yet, so their HALF NaN widening is
still the vendor's. A conversion cell over these lanes would report it.

### Decision: one central float conversion (2026-11-16)

The user directed that dtype policy lives in shared primitives, not in lanes (ADR-0178: "lanes keep no
dtype policy of their own").
- Up to this addendum, every lane's float→float arm re-spelled one dispatch: IDENTITY returns the
  value, FLOAT_WIDEN calls `composeFloatWiden`, FLOAT_NARROW calls `composeNarrowFloat`. SPIR-V and
  CPU-MLIR also carried a BF16→DOUBLE step through FLOAT32 (BF16's software lowering only expands
  to f32).
- A lane that did not call the composition kept the vendor's NaN.

The decision:
- **`composeFloatConversion(m, x, from, to)`** (ConversionCompositions.h) is that one dispatch.
  These lanes' float→float conversion calls it: CPU-MLIR (`cpuCastFloatToFloat`, `convertFloat`),
  SPIR-V/Vulkan/Level Zero (`convertFloat`), Triton (`castTo`), StableHLO (`convertShaped`), MLX
  (`convertTo`) and OpenVINO (`narrowRealDeviceNan`).
- **ACL and NNAPI call `composeFloatWiden` directly** (`aclFloatWiden`, `nnapiHalfWiden`) from their
  WIDEN token and CONVERT arms. That is the same widening rule, not a second spelling. They do not
  call the full dispatch because their FLOAT_NARROW cannot be composed: `composePinCanonicalNan`
  needs `bitcast`, which neither adapter has (NNAPI has no reinterpret op). Their narrowing stays the
  vendor cast it was before this addendum. That is unchanged coverage, not a new narrowing, and it
  remains an open item for the ACL/NNAPI owner. NNAPI's widening covers HALF→FLOAT32, the only
  float widening its operand types allow.
- **`composeFloatWiden`** builds the canonical NaN with `bitsConstant(bits, to)`. The ConversionLane
  contract already requires that primitive for every type: an exact constant of the target float
  type from its bit pattern. The composition no longer needs `bitcast`. A BFLOAT16 source wider
  than FLOAT32 goes through FLOAT32 (exact), so no lane keeps that step.
- **Adapters complete the primitive, not the policy.**
  - MLIR (`APFloat` from the bits), StableHLO (hex literal) and MLX (bitcast) already made float
    bit constants.
  - OpenVINO makes one from its own `bitcast` of the unsigned bits constant.
  - ACL and NNAPI fill a FLOAT32 constant tensor from the raw bits (`std::memcpy`, never a value
    conversion). Both already have CMP_NE and SELECT.
- **oneDNN Graph has no NaN test**: its only comparison, `GreaterEqual`, is NOT(Less) and true on NaN.
  It cannot pin the bits, so its HALF/BFLOAT16 widening runs as a native region (the user's option
  (a)).
  - Its tensor WIDEN already does this: `covers(WIDEN)` lists only FLOAT32, and
    `supplyUncomputableConversion()` makes the uncovered sources native.
  - Its CONVERT admission (`admitOneDnnConvert`) had admitted HALF/BFLOAT16→FLOAT32 as "always
    exact", against the lane's own measured probe (TypeCast widens −0.0 to +0.0). It now declines
    with that reason, and `supplyOnAdmissionDecline(CONVERT)` makes it a native region.
  - The −0.0 loss cannot be repaired in the lane either. −0.0 and +0.0 compare equal under every
    comparison, so detecting the sign needs a bit-level view (`bitcast`/`signbit`), and oneDNN
    Graph has neither. A composition cannot restore what no primitive can observe. A native region
    is the only exact form, and this is the case `supplyUncomputableConversion` exists for.

Consequences:
- No lane is narrowed: oneDNN Graph's conversion becomes a delegation, not a rejection.
- ACL and NNAPI validate only on an Android/ARM runner, so on this host they are implemented, not
  verified (ADR-0178 Consequences).
- The rebuild touches `ConversionCompositions.h`, so every lane recompiles: one round each on CPU,
  Vulkan and CUDA.

Validation, to run after that round:
- `CONVERSION_CELL F16 F32` / `F16 F64` and BF16 F32/F64 on CPU (CPU-MLIR, OpenVINO, oneDNN Graph and
  MLX positions), Vulkan and CUDA.
- `HalfPrecisionSpecialValueTest`.

Results so far:
- **Vulkan, vkgb14b (build proc-14936, test JVM proc-14937): PASS.**
  - `CONVERSION_CELL F16 F32`, `F16 F64`, `BF16 F32` and `BF16 F64` all MATCH.
  - CONVERSION_CELL_TOTALS: MATCH 169, no other verdict.
  - REINTERPRET_CELL_TOTALS: MATCH 142.
  - `BitCastEqualWidthTest#bitsSurvive*` n7: 32 run, 0 failures.
  - The same JVM's PRIMITIVE mismatches (igamma/igammac/sqrt/rsqrt/lgamma, 1 ulp) and rowParity
    mismatches (fused_qk_norm_rope, fused_rope, rms_norm, selu) are not conversion cells. They are
    tracked separately.
- Syntax replay of every touched lane TU passed on each backend database that compiles it (cpu, tpu,
  plus cuda/zluda for StableHLO). `SpirvNumericPrimitives.h` and `TritonIRBuilder_internal.h` were
  checked through their dependents.
- **Vulkan, vkgb16 (test JVM proc-14944): PASS.** This build also carries STAGE 1 batch 3, the
  SQRT_SEED sqrt and the nearest-of-three divide.
  - `VulkanBfloatWidenProvenanceTest`: 2/2. It checks exact DOUBLE output bits for BF16
    subnormals (INC-6fdadefad664): BF16→DOUBLE now goes through FLOAT32 in `composeFloatWiden`,
    not inline in the SPIR-V lane.
  - `VulkanCastRoundingParityTest`: 13/13.
  - CONVERSION_CELL_TOTALS MATCH 169; REINTERPRET_CELL_TOTALS MATCH 142. Both are unchanged from
    vkgb14b and vkgb15.
  - The run's other failures are not conversion cells: the rope family's rowParity, and leaf
    primitives owned by the ADR-0177 work.
- **CPU, b16 (BuildStamp 2026-11-16T03:05:59Z, `nd4j-native`): PASS.**
  - `primitiveConformanceReportHasNoMismatch`, `conversionRuleConformanceReportHasNoMismatch` and
    `reinterpretConformanceReportHasOnlyMatches` pass.
  - `HalfPrecisionSpecialValueTest`: 5/5.
  - `BitCastEqualWidthTest` n7: 16/16.
  - `laneRowParity` rows `cast` and `bitcast`, all dtypes: 0 failures. They are part of a
    1975-case run with 0 failures and 0 skips.
  - Scope of the proof: the conversion test fails on any MISMATCH and tolerates DECLINED, and it
    prints no totals on a pass. So the CPU result shows that no lane's conversion disagrees with
    the reference. It does not show that every cell is a compiled MATCH. DECLINED is expected
    for oneDNN Graph's HALF/BFLOAT16→FLOAT32 CONVERT, which now runs as a native region.
- **CUDA, proc-362 (`nd4j-cuda-12.9`, the proc-586 build that also carries ec04a748's staging
  self-copy fix): PASS.**
  - `CONVERSION_CELL F16 F32`, `F16 F64`, `BF16 F32` and `BF16 F64` all MATCH. That confirms the
    NVRTC/PTX DOUBLE leg (`cvt.f64.f32` of `0x7FFFFFFF`) asked for above.
  - CONVERSION_CELL_TOTALS MATCH 169, no other verdict. REINTERPRET_CELL_TOTALS MATCH 142.
  - `HalfPrecisionSpecialValueTest`: 5/5. `BitCastEqualWidthTest`: 192/192.
  - `laneRowParity` rows `cast` and `bitcast` on TRITON/NVRTC/PTX, all dtypes: 0 failures.
  - The same JVM's other failures are not conversion cells and are tracked by their owners:
    - three 1-ulp PRIMITIVE mismatches: `igammac`/`igamma` F64 and `gru` F32 CARRIED_LOOP;
    - rowParity "proved execution on 0/4 calls" for `broadcast_dynamic_shape` and
      `evaluate_reduction_shape` on NVRTC/PTX.
- Pending:
  - ACL/NNAPI on an ARM runner. Until then they are implemented, not verified.

### Validation

- Vulkan, vkgb13 (proc-14929): `CONVERSION_CELL F16 F32` and `F16 F64` both MATCH, and CONVERSION
  is 169 of 169 MATCH. Before the change it was 167 MATCH / 2 MISMATCH: native `0x7fc00000` /
  `0x7ffffc0000000000` against the reference `0x7fffffff` / `0x7fffffffe0000000`. BF16 F32/F64 still
  MATCH.
- CPU (b16) and CUDA (proc-362) later ran the same cells, plus `HalfPrecisionSpecialValueTest`, and
  passed. See "Results so far" above. An `avx2`-classifier CPU run has not been done.

## Decision addendum: a native result NaN is the storage type's canonical NaN (2026-11-26)

### Context

`DataTypeUtils::nanOrZero<T>` is the native "this result is undefined" value. It specialized only
`float` and `double`. For `float16`, `bfloat16` and both FP8 types the generic template returned 0,
although every one of those types has a NaN.

The E4 native census found it through `cholesky` F16/BF16. The lane wrote the NaN lower triangle
that `LinalgContract.h` documents for a matrix that is not positive definite (NOT_POSITIVE_DEFINITE).
CPU native wrote 0. CUDA native already wrote NaN, because it factorizes 16-bit storage in FLOAT32.

Three call sites had worked around the gap locally:

- the empty-Mean starting value in `reduce_float.hpp` and in two places in `reduce_float.chpp`,
  which used `std::numeric_limits<Z>::quiet_NaN()`. For HALF that is the non-canonical `0x7E00`.
- `polyGammaScalar` in `gammaMathFunc.h`, which takes the AccT NaN and narrows it.

### Decision

- `nanOrZero` returns the canonical NaN bits of this ADR (`ElementTypeTable` `canonicalNanBits`):
  - HALF `0x7FFF`, through `float16::fromBits`. Not `float16::quiet_NaN()`, which is `0x7E00`.
  - BFLOAT16 `0x7FC0`.
  - FLOAT8 / FLOAT8_E5M2 `0x7F`.
- Only types without a NaN (integers, bool) get 0.
- The local workarounds are removed. The empty-Mean value is `nanOrZero<Z>()`.
- CPU `cholesky` factorizes in `AggregateType<T>`, which is FLOAT32 for 16-bit and FP8 storage. That
  is `linalgWorkType`, the policy CUDA already applies. The result narrows once at the store. The
  NOT_POSITIVE_DEFINITE fill is written in the storage type.

### Intended changes (a bit-pinned golden that moves here is expected)

- **`cholesky`, CPU:**
  - A HALF/BFLOAT16 matrix that is not positive definite now has a lower triangle of `0x7FFF` /
    `0x7FC0`. It was 0.
  - Positive-definite 16-bit results are now computed in FLOAT32. Their low bits can differ from the
    old storage-precision results, and the positive-definiteness decision is made in FLOAT32.
- **`matrix_inverse`, CPU (`SINGULAR_NAN_INVERSE`):** a singular HALF/BFLOAT16 member now has an
  inverse that is all canonical NaN. It was all 0.
- **`sampleGamma` / `samplePoisson` (`random_samplers.h`) and `gammaSample` (`random_ops.h`):** an
  invalid parameter at a 16-bit or FP8 T now returns that type's NaN, as FLOAT32 already does. It
  was 0.
- **Empty `reduce_mean` with a HALF output:** `0x7FFF`, previously `0x7E00`. BFLOAT16 stays `0x7FC0`.
  FLOAT32/DOUBLE keep the IEEE quiet NaN they already had.
- **CUDA `cholesky`, `matrix_inverse` and `top_k_renorm`:** unchanged. They already took `nanOrZero`
  of a FLOAT32 work or accumulator type.

### Validation

- `LinalgDecompositionTest#choleskyOfANotPositiveDefiniteMemberIsNaNInEveryFloatingType` and
  `#matrixInverseOfASingularMemberIsNaNInEveryFloatingType` cover DOUBLE/FLOAT/HALF/BFLOAT16 with no
  skip, on `nd4j-native` and `nd4j-cuda-12.9`.
- The E4 census `cholesky` F16/BF16 cells must read MATCH.

## Decision addendum: NEG is a sign-bit operation (2026-11-27, retired 2026-11-28)

### Status

Retired by the 2026-11-28 Rule 1 addendum below. HALF/BFLOAT16 `neg` is VALUE_COMPUTE. The `Neg` row computes it
at FLOAT32 under NATIVE_FLOAT on every float storage, widened, negated and narrowed like every other float op
(`KernelSpecFusedMembers.cpp`). A NaN result is held only to being a NaN, of any payload and sign. ±0, ±Inf,
subnormals and every finite value stay native's exact words. Native's own `operator-` (`data ^ 0x8000`) is unchanged.

The sign-flip storage path is removed in two rounds:

- k13i (R1) removed the STORAGE signature on the `Neg` row, the `describeMap` storage-view rewrite (`signBitView`),
  oneDNN Graph's storage-word binding (`kexprStorageSignFlip`) and its BIT_XOR mapping.
- k13j (ed5af5b93c) deletes the three helpers R1 left without a caller: `exprOpIsSignBitOperation`,
  `exprGraphOfStorageSignFlip` and `exprGraphIsStorageSignFlip` (`KernelExprEmitter.h` / `.cpp`).

The context and the retired decision below are kept as the record of what was removed.

### Context

Native `Neg` (`ops.h`, `sd_wrapping_neg`) is `-a`. For `float16` and `bfloat16` that is `operator-`, which is
`data ^ 0x8000` on host and device alike (`float16.h`, `bfloat16.h`): bit 15 flips and nothing else, so a NaN keeps
its payload and changes its sign. That is IEEE 754-2019 §5.5.1's `negate`, a non-arithmetic sign-bit operation.

The KernelSpec body ran under NATIVE_FLOAT for every float storage, so a HALF or BFLOAT16 `neg` widened to
FLOAT32, negated and narrowed. The widen and the narrow each pin a NaN to the positive canonical NaN (the
2026-11-16 addendum above), so every lane wrote `0x7FFF` / `0x7FC0` where native writes `0xFFFF` / `0xFFC0`
(k13e). No FLOAT32 body can state the flip, and the one compute-type rule (2026-11-06) forbids computing in HALF.

### Decision (retired 2026-11-28)

The mechanism this addendum introduced, all of it now removed (see Status):

- `exprOpIsSignBitOperation` (`KernelExprEmitter.h`) was the predicate for an op that native performs as a sign-bit
  operation on every float storage: `NEG` alone. `ABS` was not one: native HALF/BFLOAT16 `sd_abs` is `fabsf` of the
  widened value on CPU, and `v < 0 ? __hneg(v) : v` under `SD_NATIVE_HALFS` (`templatemath.h`).
- The `Neg` row described HALF/BFLOAT16 under STORAGE. `describeMap` ran such a call over the signed INT16 storage
  views of its operand and output (`viewAsSignedStorageInteger`) as the INTEGRAL program `INPUT(0) BIT_XOR -2^15`.
  `exprGraphOfStorageSignFlip` built that program and `exprGraphIsStorageSignFlip` recognized it.
- oneDNN Graph bound that program in storage-word mode: every operand held as its word's bytes, WIDEN / NARROW the
  identity on them, and BIT_XOR with the sign bit as a sign-byte move (`kexprStorageSignFlip` over
  `oneDnnFlipSignByte`).
- A fused elementwise chain was never rewritten.

### Consequences (as of 2026-11-28)

- HALF/BFLOAT16 `neg` matches native on every admitting lane under Rule 1: every non-NaN word exactly, and every NaN
  as a NaN.
- Every lane lowers `neg` as the float program, the same as at FLOAT32. No lane reaches an integer XOR for it, and
  oneDNN Graph declines BIT_XOR outright (`noInteger`).
- oneDNN Graph's own NEG node (`kexprNeg`, at FLOAT32, BFLOAT16 and HALF) still flips the sign byte through the exact
  u8 byte forms, which also keeps a NaN's sign. That is the lane's exact lowering of NEG, not a NaN-sign contract:
  under Rule 1 a lowering that leaves a NaN's sign is not a difference.
- The open item on a fused chain's NaN sign (coordinator 82f9e98e, item 5) is closed. A fused chain that holds `neg`
  at HALF/BFLOAT16 walks it at FLOAT32, and its NaN sign is not a difference under Rule 1.

### Validation

- `NegSignBitLaneParityTest#negFlipsOnlyTheSignBitOnEveryLane*` (the name is kept for its selectors) runs every lane
  at HALF and BFLOAT16 over ±0, ±inf, NaN of both signs (quiet, signalling, canonical, payloads), subnormals and finite
  values. The native oracle is held to `input ^ 0x8000`, and the lane plan to native's words. Both comparisons go
  through `KernelCatalogComparison.storageWordsAgree`: a NaN word matches any NaN word, every other word only itself.
- The six lanes the k13g census admitted (cpu_mlir, mlx, onednn_graph, openvino, triton, hexagon) must still read
  CENTRAL_TYPED_ADMISSION.
- Each of those lanes must record an EXECUTED COVERAGE_OBSERVED line of Neg's own program in the case's HALF or
  BFLOAT16 cell. MLX, Hexagon and CPU Triton publish COMPILED / EXECUTED / CACHE_REUSED like every other graph
  backend (`recordCentralLaneEvidence` with an artifact identity), so no lane is held only to GENERATED.
- Lane evidence files each operand's array dtype (`operandLiveType`), so a HALF or BFLOAT16 run is filed under its
  own cell.
- `DelegationVendorOpListTest`: oneDNN Graph maps NEG onto Quantize (`kexprNeg`) and rejects BIT_XOR.

## Decision addendum: any quiet NaN equals any quiet NaN for a computed float result (2026-11-28)

### Context

The 2026-11-16, 2026-11-26 and 2026-11-27 addenda each made a NaN's bits part of a float result's contract:

- a widened HALF NaN is one word;
- a native undefined result is the storage type's canonical NaN;
- HALF/BFLOAT16 `neg` flips a NaN's sign bit.

Holding every lane to those words cost a great deal:

- an integer storage view for the sign-bit op (`signBitView`);
- a oneDNN Graph storage-word mode: u8 byte assembly for Quantize, a 65536-word TypeCast probe, and a 16-bit limb
  rebuild of ReduceSum payloads;
- a NaN-word mode for fused chains.

It still left an open item: a fused chain's NaN sign. The 2026-11-16 addendum itself says that arithmetic on a NaN
propagates a hardware-defined payload which no lane promises. The user ruled on 2026-11-28: "I don't want to spend
weeks fighting nan semantics."

### Decision

1. For every VALUE_COMPUTE float result, any NaN equals any NaN. Neither payload nor sign is compared, at FLOAT8,
   FLOAT8_E5M2, HALF, BFLOAT16, FLOAT32 and DOUBLE. VALUE_COMPUTE covers:
   - arithmetic;
   - unary, binary and ternary maths, `neg` and `abs` included;
   - fused elementwise chains;
   - the value of a Max/Min/AMax/AMin/NormMax reduction and of max pooling.
2. What stays strict:
   - NaN propagation. A NaN against a value that is not NaN differs, in either direction.
   - The index family keeps INC-513fe7ccf87b's first-NaN index (ArgMax/ArgMin/IndexMax/IndexMin and their lane rows).
   - An infinity equals only the same infinity, sign included.
   - A finite value is held to its row's declared bound, and is bit-exact where none is declared.
   - A BITWISE_EXACT result and a raw storage copy keep their words.
3. What is superseded:
   - INC-513fe7ccf87b's value-family exact-bits clause.
   - The 2026-11-27 NEG decision. HALF/BFLOAT16 `neg` is a VALUE_COMPUTE op widened to FLOAT32, like every other
     float op, so the sign-bit rewrite retires: `signBitView`, oneDNN Graph's storage-word mode for it (k13i), and the
     helpers `exprOpIsSignBitOperation`, `exprGraphOfStorageSignFlip` and `exprGraphIsStorageSignFlip` (k13j). That
     addendum is marked retired in place.
   - Retired with it: oneDNN Graph's 65536-word TypeCast probe, its u8 Quantize byte assembly, its 16-bit limb
     ReduceSum payload rebuild, and the fused-chain NaN-word mode.
   - The 2026-11-27 open item is closed. A fused chain's NaN sign is not a difference.
4. Native itself is not changed. It keeps the bits the 2026-11-16 and 2026-11-26 addenda give it:
   `halfWidenedNanBits`, `nanOrZero`'s canonical NaN, `composeFloatWiden` and `composePinCanonicalNan`. Those bits are
   no longer a parity contract: no lane must reproduce them, and no test of a VALUE_COMPUTE result asserts them.
   Removing them is a separate decision.
5. There is one oracle, `KernelCatalogComparison.specialValueParity(expected, actual)`:
   - AGREE: two NaNs, or the same infinity.
   - DIFFER: a NaN against a value that is not NaN, or an infinity against anything else.
   - FINITE: anything else, which the caller holds to its own measure (native's bits, the declared ULP on the
     dtype's lattice through `notSignificantBound` / `TranscendentalUlp`, or a contraction bound).

   `assertBitExact` (`assertRawBitExact`), `assertNotSignificantBound` (`notSignificantFailure`),
   `TranscendentalUlp.compare` and `MatmulContractionBound.assertWithin` all call it, and none restates it. Signed
   zero stays exact where it was: raw bits, the not-significant bound and the transcendental bound. A contraction
   bound still compares zero by value.

### Consequences

- Until the dtype-legality classes publish which rows are BITWISE_EXACT or a raw storage copy, the central comparison
  applies the oracle to every float result. That is the NaN rule it already had, because `doubleToLongBits` and
  `floatToIntBits` canonicalize every NaN. A word comparison for those rows joins when the class exists.
- `assertRawBitExact` now compares FLOAT8/FLOAT8_E5M2 as floats. Before, they fell to its integral branch, which
  compared `asLong()` integers. An FP8 cell that passed that comparison is checked by value for the first time, so an
  FP8 red there is a defect the old comparison could not see.
- Every witness that asserts the NaN bits of a VALUE_COMPUTE result moves to the oracle, and none is deleted. One
  example is `NegSignBitLaneParityTest`'s NaN elements; its finite values, ±0 and ±inf stay bit-exact.

### Validation

- `SpecialValueParityOracleTest` checks the rule itself. It also checks that each of `assertBitExact` (FLOAT32 and
  every narrower float storage), `assertNotSignificantBound`, `TranscendentalUlp.compare` and
  `MatmulContractionBound.assertWithin`:
  - admits NaNs of different payload and sign;
  - rejects a NaN against a value, and opposite infinities.
- `assertBitExact` rejects two different FP8 values.
