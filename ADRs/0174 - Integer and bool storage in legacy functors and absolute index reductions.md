# ADR 0174: Integer and bool storage in legacy functors and absolute index reductions

## Status

Implemented on CPU (2026-11-12, working tree, not committed). Everything below is in CPU build 41
(`nd4j-native`) and verified there:
- `LegacyIntegerFunctorContractTest` 34/34 and `ConditionModeFunctorContractTest` 24/24 through
  surefire. On build 37 each dtype failed exactly at the defects this ADR names.
- The lane row-parity sweep (`KernelSpecLaneRowParityTest#laneRowParity`) of the affected canonical
  rows (argamax/argamin, elu, lrelu, relu6 and their gradients, identity_bp, tf_atan2, floordiv,
  truncatediv, reversemod): no failures once the argamax/argamin key below landed, and argamax/argamin
  alone are 144/144. That sweep does not run the legacy (family, opNum) rows: CompareAndSet,
  CompareAndReplace, MatchCondition and AMax/AMin are covered by `KernelSpecLegacyIdentityParityTest`.
  It also runs each row only at its declared default scalars, so it never reaches the non-default
  condition modes; `ConditionModeLaneParityTest` covers those.
- KernelSpec registration: 0 issues across 359 specs.
- `spec-contracts.golden` regenerated deliberately: the 17 changed contracts are this ADR's rows.

CPU build 52 (2026-11-13) adds the bool condition-param, FirstIndex / LastIndex, CompareAndSet
family and two-input `extraArgs` decisions below. `KernelSpecLegacyIdentityParityTest` over the 17
legacy rows this ADR touches plus `index_reduce` 4 / 5, on CPU-MLIR, MLX, oneDNN Graph, OpenVINO and
Triton: 1230 run, 0 failures. Build 50 had 18 failures (12 oneDNN Graph / OpenVINO MatchCondition
supply cells, 6 BOOL FirstIndex / LastIndex lane cells), and the build before had about 250.

CUDA build 7 compiled the condition evaluator and lane bodies with 0 errors. The AMax/AMin reduction
change, the argamax/argamin key and the reference-lane index fold have not been through a CUDA build
yet.

## Context

The legacy scalar, pairwise and broadcast functors in `ops/ops.h` were written for floating storage
and are instantiated for every integer type and BOOL. KernelSpec lanes describe a row's integer and
bool cells only when native's own result at that storage is a defined function of the operands, so a
native defect at an integer type either keeps the cell undescribed (the lanes decline, native runs the
wrong answer) or makes every lane disagree with native.

Eager probes against CPU build 35 (`nd4j-native`, no lane) found five such defects:

- **LogX.** `x / base` divided `trunc(ln x)` by `trunc(ln base)` with the storage type's own `/`.
  `trunc(ln 2) = 0`, as are base 1 and every bool, so the JVM died with SIGFPE at every integer type
  and at BOOL.
- **LogicalAnd / LogicalOr / LogicalXor / LogicalNot.** The operands went through `saturatedInt`, an
  `int32` clamp, before the bitwise test, so a 64-bit operand lost its high word:
  `LogicalAnd(2^31, 2^31) = -2147483648`, `LogicalOr(2^32, 1) = 1`, `LogicalNot(2^32) = 1`.
- **Epsilon.** `|x - y| < eps` evaluated `x - y` in the storage type: as INT8, 127 and -1 (and -128
  and 0) were reported equal.
- **identity_bp.** The op was declared `OP_IMPL` with `OP_TRAIT_IDENTITY`: its output took the
  descriptor of input 0 (`x`), and the DSP shape pre-pass aliased the output slot to `x`. With an
  integer or bool `x` and a floating gradient the output was typed like `x`, which its own output
  type list (`ALL_FLOATS`) rejects, so every lane and every DSP plan failed the op.
- **argamax / argamin, IndexAbsoluteMax / IndexAbsoluteMin.** Both the declarable helper
  (`helpers/cpu/indexReductions.hpp`) and the legacy index-reduce functors compared
  `sd_abs<X, X>(x)`. At a signed integer type `|MIN|` does not fit `X` and `sd_abs` returns `MIN`, so
  the largest magnitude ordered below every other one: `argamax([5, -3, MIN, MAX]) = 3` and
  `argamin = 2` at INT8, INT16, INT32 and INT64. `IndexAbsoluteMin` also started from
  `infinityOrMax<X>() = MAX`, one magnitude short of `|MIN|`.
- **CompareAndSet / CompareAndSetTransform** (CPU build 37, both forms, INT8 through INT64). "Equals
  within eps" computed `y - compare` in the storage type: `MAX - (-1)` wraps to `MIN`, so MAX was
  "equal" to -1 (and at INT32/INT64 the subtraction can overflow). The absolute conditions read
  `sd_abs(MIN) = MIN`: `absLessThan(5)` matched MIN and `absGreaterThan(100)` missed it.
- **Xlog1py over bool.** `sd_log1p` tested the pole with `val == static_cast<X>(-1.0f)`. For bool
  that is `val == true`, so `log1p(true)` became `log(SD_EPSILON)` evaluated in bool storage, i.e.
  `false`, and `Xlog1py(x, true)` was all false. For an unsigned `X` the cast is out of range
  (undefined); on the current compiler it was not observable.
- **The condition-mode family** (CPU build 37). CompareAndReplace, MatchConditionTransform
  (MatchConditionBool) and MatchCondition (count; also the scalar/pairwise/broadcast bool rows, and
  FirstIndex/LastIndex, which call MatchConditionBool) carried their own copies of CompareAndSet's mode
  switch and failed the same integer cells at INT8 through INT64: `epsEquals(-1)` matched MAX, the
  absolute modes misordered MIN, so `MatchCondition` counts were off by one or two. The copies also
  disagreed with each other, at every dtype:
  - CompareAndSet pairwise (documented `z = cond(y) ? y : x`) tested `x` at modes 12, 13 and 14
    (FLOAT, DOUBLE, INT: `absGreaterThanOrEqual(5)` over `y = [10, 1, -7, 5]` gave `[0, 0, 0, 0]`).
  - NOT_FINITE (15) was "infinite" in CompareAndSet and CompareAndReplace and missing from
    CompareAndSetTransform (a no-op); IS_FINITE (14) let NaN through in all three, and
    CompareAndSetTransform's 14 returned the comparand (-1 from `IsFinite`) instead of the set value.
    MatchCondition and MatchConditionBool were IEEE (NaN is not finite).
  - Mode 10 is exact equality in every native copy, in the KernelSpec lane and in `listdiff`, but
    Java's only sender of 10 was `Conditions.absEquals`, whose contract is `|x| == v`, so
    `absEquals(5)` never matched -5.
  - Java's own `Condition.apply` disagreed with native: `IsFinite` / `NotFinite` / `IsInfinite` read
    `floatValue()` (a finite double beyond the float range was infinite) and treated NaN as finite,
    `EpsilonNotEquals` returned the equals test, `EpsilonEquals` ignored its own eps, and
    `GreaterThanOrEqual` / `LessThanOrEqual` compared in float.
- **AMax / AMin pairwise** compared `sd_abs<Z, Z>`, so with MIN as an operand they kept the other
  operand (`amax(MIN, 1) = 1`, `amin(MIN, 1) = MIN`) at INT8 through INT64.
- **AMax / AMin reductions** disagreed across widths. INT8 and INT16 accumulate in int32
  (`AggregateType`), so the fold saw `|MIN|` and returned `amin = 1` and `amax = |MIN|` stored as
  MIN's bit pattern. INT32 and INT64 accumulate in their own type, where `sd_abs(MIN) = MIN` ordered
  as the smallest magnitude: over `{5, 1, ..., MIN}`, `amin = MIN` and `amax = 5` (CPU build 37, short
  and threaded lengths). NormMax, Norm1 and AMean were right: they take `abs` after widening to a
  floating output.

## Decision

Each fix is the storage type's own exact arithmetic, never a narrower type list.

- **LogX** divides with `sd_quotient` at `BinaryComputeType<X, Y, Z>`: the defined integer quotient
  (`x / 0 = 0`, `MIN / -1 = MIN`) the other integer division functors already use. Floating types are
  unchanged.
- **Logical functors** read an integral operand as itself (`bitwiseOperand`); only non-integral
  operands still saturate to `int32`. `truncatesNonZero` tests an integral operand with `!= 0`.
- **Epsilon** at integral storage is "within tolerance" when the unsigned distance
  `|x - y|` (computed in `make_unsigned<X>`) is at most the tolerance; with no tolerance, or a
  negative one at a signed type, two integers are within epsilon only when equal.
- **identity_bp** is a custom op with its own shape function: the output has the gradient's
  descriptor, or the `DataType` d-argument when given. `OP_TRAIT_IDENTITY` is dropped (the output
  does not alias input 0); the op keeps `OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
  OP_TRAIT_BACKWARD` and its type lists.
- **Absolute index reductions** order magnitudes with the new `sd::math::sd_magnitude<T>`
  (`math/templatemath.h`): a signed integer's magnitude is returned in `make_unsigned<T>`, every other
  type returns `sd_abs<T, T>`. The fold keeps a magnitude in an `X` accumulator as its bit pattern,
  which `sd_magnitude` reads back unchanged, so block and thread merges stay exact. The "smallest
  magnitude" identity at signed integer storage is `MIN` (magnitude `|MIN|`). The type test is
  `sd::math::sd_is_signed_integer<T>`, a `std::conjunction` that never instantiates
  `std::is_signed` for the half and bfloat16 classes (ill-formed there).

- **CompareAndSet** at integral, non-bool storage measures "within eps" as an unsigned distance
  (`integerWithinTolerance`; a negative tolerance holds nothing) and the absolute conditions
  (modes 6, 7, 12, 13) through `sd_magnitude` (`integerMagnitudeOrder`; a negative threshold decides
  the comparison). Floating and bool storage keep their existing path.
- **One condition-mode evaluator.** `simdOps::conditionHolds<T>(value, compare, eps, mode)` (with
  `valueClassHolds<T>` for 8, 9, 14, 15) in `ops/ops.h` is the only implementation of the table, and
  CompareAndSet, CompareAndSetTransform, CompareAndReplace, MatchConditionBool and MatchCondition all
  call it. The table:

  | mode | holds when | mode | holds when |
  |---|---|---|---|
  | 0 | `abs(v - c) <= eps` | 9 | `v` is NaN |
  | 1 | `abs(v - c) > eps` | 10 | `v == c` |
  | 2-5 | `v <`, `>`, `<=`, `>= c` | 11 | `v != c` |
  | 6, 7 | `abs(v) < c`, `abs(v) > c` | 12, 13 | `abs(v) >= c`, `abs(v) <= c` |
  | 8 | `v` is infinite | 14, 15 | `v` finite / not finite (IEEE) |
  | 16 | `abs(v) == c` | other | never |

  Integral non-bool storage decides 0, 1, 6, 7, 12, 13 and 16 exactly (the CompareAndSet helpers
  above). CompareAndSet tests `y` for every mode, CompareAndReplace and the one-operand forms test
  `x`; the value-class modes read the tested operand in its source type, so an infinity is seen when
  the destination storage is integral. An unknown mode no longer prints or returns `bool(x)`; it
  holds nowhere.
- **Mode 10 stays exact equality; ABS_EQUALS moves to 16.** Java's `ConditionMode` gains
  `EQUALS(10)` (with `Conditions.exactEquals` / `ExactEquals`, the counterpart of `NOT_EQUALS(11)`)
  and `ABS_EQUALS` is renumbered to 16, which native now implements. A graph that serialized the
  mode by name keeps the intended `|x| == v`; one that stored the number 10 keeps the exact equality
  native always ran.
- **Java conditions classify like native**: `IsFinite` / `NotFinite` / `IsInfinite` use
  `Double.isFinite` / `Double.isInfinite`, the epsilon conditions use their own eps in double and
  `EpsilonNotEquals` is the negation, and the ordered conditions compare in double.
- **AMax / AMin pairwise** order with `magnitudeGreater<Z>` (`sd_magnitude` at signed integers).
- **AMax / AMin reductions** keep a running magnitude as its bit pattern (`storedMagnitude`) and fold
  with `largerMagnitude` / `smallerMagnitude`, which compare `sd_magnitude` at signed integers; AMin's
  identity is MIN there (magnitude `|MIN|`, the largest). Every signed width now gives what INT8 and
  INT16 already gave: `|MIN|`, which the storage type cannot hold, is returned as MIN's bit pattern.
  Floating types keep `sd_abs` with `sd_max` / `sd_min` and their NaN rule.
- The KernelSpec lane bodies (`KernelSpecOpTable.cpp`: scalar and pairwise CompareAndSet,
  CompareAndSetTransform, CompareAndReplace, and every MatchCondition row through
  `matchConditionEquation`) share `conditionModeTail` for modes 12-16, so they state the same table.
- **Lane condition modes are integer-exact** (`toleranceHolds` / `toleranceFails` /
  `magnitudeHolds` in `KernelSpecOpTable.cpp`, used by `conditionModeTable` and `conditionModeTail`).
  Under INTEGRAL compute the lane's ABS narrows `|MIN|` back to MIN, and `v - compare` wraps. On
  BYTE, SHORT, INT and LONG the lane therefore reported `|MIN| < 5` and "MAX is within 0 of -1":
  40 lane-vs-native mismatches in `ConditionModeLaneParityTest` on CPU build 41.
  - Signed integer compute (which includes the 8/16-bit types promoted to INT32) compares
    magnitudes as `-|v|` (`v < 0 ? v : -v`). A negative comparand decides the test outright.
  - The tolerance `|a - b| <= eps` is evaluated as `a - b <= eps` for negative `a` and as
    `a - eps <= b` otherwise (with `a >= b`). Neither form can overflow.
  - Unsigned compute subtracts the smaller value from the larger.
  - Float compute keeps the IEEE formulas unchanged.
  - The graph carries no dtype, so the class is read from the compute type's arithmetic:
    `(1 / 2) * 2 != 1` for integral types and `(0 - 1) < 0` for signed ones.
- **argamax / argamin lane key** (`KernelSpecPilots.cpp`'s `magnitudeDescendingKey`). Under INTEGRAL
  compute the lane's ABS is `sd_abs<T, T>`, so the old index map `abs(x)` ranked `|MIN|` below every
  other element. The key is a strictly decreasing, exact function of the magnitude that never leaves
  the compute type: `-|x|` (that is, `x < 0 ? x : -x`) for float and signed compute, and `MAX - x` for
  UINT32 / UINT64. The graph carries no dtype, so it chooses between them with `(0 - 1) < 0` in the
  compute type's own arithmetic. argamax folds the key as ARGMIN and argamin as ARGMAX, and the
  first-extreme tie-break gives native's positions. Float results are unchanged, including NaN (never
  selected) and +-0 (tie).
- **Reference lane integral index fold** (`ReferenceKernelLane.cpp` `tokenReduceWhole`): an integral
  ARGMAX / ARGMIN compares the exact decoded values in their own signedness, as the integral MAX / MIN
  path already did. The double comparison it replaced rounded the UINT64 `MAX - x` keys into ties.
- **sd_log1p** tests the pole only for a type that holds -1 (floating types and signed integers).
  The signed integer pole keeps its existing defined result (`log(0)` saturated to the type's
  minimum by `sd_cast`).

- **Condition parameters over BOOL storage are FLOAT32** (`graph::legacyParamStorage` in
  `LegacyOpTypeCodes.h`, the one rule). A condition op's compare / eps / mode group was carried in
  the op's storage type, and at BOOL that narrowed it on every route: mode 3 read back as 1 and
  compare 0.5 as `true` through `argumentsAsT<bool>`, but as 0 through Java's `longValue()`, so the
  eager and declarable routes disagreed with each other and with every lane. The condition ops are
  CompareAndSet (scalar 33, pairwise 12), CompareAndReplace (pairwise 13), CompareAndSetTransform
  (transform_same 13), MatchConditionBool (transform_bool 5) and MatchCondition (scalar_bool,
  pairwise_bool and broadcast_bool 5, reduce_long 2), plus FirstIndex / LastIndex (index_reduce 4 / 5),
  which test MatchConditionBool per element. Over BOOL storage their group is carried as FLOAT32 and the
  condition is decided there (`ops.h` `conditionParam` / `conditionHoldsAt`); every other op and
  storage keeps its parameters in the storage type. The same rule is read by:
  - every `Legacy*Op` wrapper's `argumentsAsT`;
  - Java's `BaseOp.extraArgsDataBuff`, through `extraArgsAreConditionParams()` on the condition op
    classes;
  - the KernelSpec scalar binding and compute type (`admitKernelExpr`'s value storage, and
    `ReduceContract`'s count accumulator and scalar storage).

  MatchCondition's predicate bodies hold no `STORAGE_ROUND`. CompareAndSet, CompareAndReplace and
  CompareAndSetTransform do: it states the T round of `x - compare` and of the comparand that native
  makes at numeric storage. Over BOOL, native's T there is `ConditionParamT<bool>` (FLOAT32), but a
  lane binds `STORAGE_ROUND` to the output storage. Bound to BOOL it narrowed the difference and the
  comparand to 0 / 1 (128 of 256 BOOL elements wrong on CPU-MLIR, OpenVINO and Triton). The row
  dispatch (`RowDispatchSelect.cpp` `describeMap`) therefore drops those rounds when the condition rule
  moved the value storage off BOOL; FLOAT32 compute rounded into FLOAT32 is the identity, and the
  store still narrows the selected 0 / 1 into BOOL. A legacy family that tests a condition must be in
  `legacyOpTakesConditionParams`: once `MatchConditionBool` read FLOAT32 over BOOL, FirstIndex and
  LastIndex, which still received BOOL bytes, returned -1 on every BOOL input. The lanes need the same
  rule: an index reduction's accumulator, which is the compute the lane binds (`reduceAmbientCompute`),
  was `aggregate(x)`, so it stayed BOOL. That evaluated the FLOAT32 compare / eps / mode at BOOL and
  matched nothing, leaving -1 on CPU-MLIR, MLX and Triton. `ReduceContract.cpp` now routes that
  accumulator through `legacyParamStorage`, as it already did for the REDUCE_LONG count.
- **CompareAndSet's family follows its graph inputs.** `opNum()` chose PAIRWISE 12 over
  TRANSFORM_SAME 13 from the `y` array field, which a graph-mode op never holds. So a two-input
  SameDiff CompareAndSet compiled as PAIRWISE 13, which is CompareAndReplace's kernel: it computed
  `cond(x) ? y : x` instead of `cond(y) ? y : x`. Its plan was also byte-identical to a
  CompareAndReplace plan, so the two shared cached plans under the wrong op name. `opNum()` now reads
  the op's registered inputs. The two-input form's gradient flows to x where the condition fails on
  y, and to y where it holds.
- **Every route hands a legacy functor the parameters it reads.**
  - `LegacyBroadcastBoolOp` passed `nullptr` extraParams, which dropped MatchCondition's eps / mode
    and And / Or / Xor's comparator on the declarable route. It now passes its T-args.
  - The DSP plan compiler sent a legacy scalar op only `[scalar]`. A condition functor's params were
    lost: ScalarCompareAndSet dereferenced null (SIGSEGV) and ScalarMatchCondition ignored eps / mode.
    It now sends `[scalar, extraArgs...]` for the condition ops, the layout `NativePlanCompiler`
    already packs and the lanes already read. Scalar ops that only mirror their scalar into extraArgs
    keep their single T-arg, so fusion admission is unchanged.
  - CompareAndSet, CompareAndReplace and CompareAndSetTransform read params 0-3 with no null arm, so
    their wrappers fail closed when handed fewer (`legacyRequiredParamCount`).
  - The two-input SameDiff constructors of `BaseTransformOp`, `BaseBroadcastOp` and
    `BaseBroadcastBoolOp` stored the `y` SDVariable as `extraArgs[0]`. Eager execution skipped the
    non-number and sent eight zeros, so an equality MatchCondition happened to be right. The DSP
    compiler mirrors `extraArgs` into T-args, so the same op reached native as one T-arg `[0.0]`, and
    `ExtraArguments` allocates exactly that length. Pairwise and broadcast MatchCondition then read
    `mode = params[1]` past the end, which gave nondeterministic counts on the oneDNN Graph and
    OpenVINO supply lanes. An op with no parameters of its own (Axpy aside, which sets alpha) now
    carries `null` extraArgs, the same as its INDArray constructors. `y` is a graph input, not a
    kernel parameter.
- **Pairwise / broadcast MatchCondition argument order.** The functor compares against `d2` with
  `eps = params[0]` and `mode = params[1]`, and the KernelSpec rows state the same order.
  `PairwiseMatchCondition` sent `{compare, eps, mode}`; it now sends `{eps, mode}`, and both Java
  classes document the native order.
- **AMax / AMin lane folds over an exact magnitude key**, as argamax / argamin do. Under INTEGRAL
  compute `|MIN|` narrows to MIN at the ABS boundary, so `select(|x| > |y|, x, y)` was not
  magnitude-exact on BYTE / SHORT / INT. The key's inverse chooses its arm by signedness alone,
  the same test the key makes: BOOL is unsigned, but its arithmetic class probe does not read as
  integral, and choosing by that probe inverted every BOOL AMax / AMin.

KernelSpec rows whose native semantics are now defined at integer or bool storage are described:
`tf_atan2` (integral auto-description), `ELU` / `ELUDerivative` (the dead HALF `+inf` cap on the
`x < 0` arm is dropped so the integral body resolves), and the ADR-0140 widened scalar signature
(bool or integer `x`, double scalar) on scalar `FloorDiv`, `LogicalNot`, `TruncateDiv`,
`TruncateMod`, `ReverseMod`, `LeakyRELU` and `RELU6`.

## Consequences

- Native and every lane now order absolute index reductions by exact magnitude at every integer
  width. The INT32 cells holding `Integer.MIN_VALUE`, which failed on TRITON, CPU_MLIR and MLX when
  only native had the fix, pass on all of them.
- `LegacyIntegerFunctorContractTest` (platform-tests) states each contract above at the type
  extremes, including long vectors that take the blocked and threaded index-reduce paths.
  `ConditionModeFunctorContractTest` runs every mode on all five condition functors and AMax/AMin
  pairwise over DOUBLE, FLOAT, HALF, BFLOAT16 and every integer type against an exact reference
  (BigInteger for integers, IEEE double otherwise).
- `ConditionModeLaneParityTest` (platform-tests) runs every condition mode on every integer type, at
  the type's extremes, through the CPU-MLIR lane and compares it bit-exact with native. On CPU
  build 44 it is 240 run with 0 failures. Its 16 skips are cells the lane declines up front: the
  value-class conditions carry compare -1, which unsigned storage cannot hold. The lane-row sweep
  runs only default scalars and could never reach these modes.
- Still undescribed and tracked separately: Xlogy, Xlog1py and SXELogitsSmoother integer cells (a
  storage-rounded constant must fold to a storage-cast integer), the twelve bool widened-scalar cells
  whose bodies storage-round, and the Epsilon, LogX and CompareAndSet lane descriptions.
