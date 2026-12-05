# ADR 0161: Row type signatures and value-typed template IR

## Status

Proposed (2026-11-05).

Extends ADR-0141 (One Meta Emitter), ADR-0151 (Op and backend coverage reporting) and
ADR-0154 (Central element types, conversion compositions and reduction identity).

## Context

Every KernelSpec lane emits from the same row, so a row should mean the same thing on every
lane. In practice dtype defects keep appearing on one lane at a time. They are almost never
real capability differences. They come from two structural facts.

### 1. One op's dtype contract is restated in several places

For a single op, "which operand dtype tuples are legal and which types flow inside" is written
down independently in:

- the native op descriptor (`OpDescriptor` allowed types);
- the KernelSpec row signatures (`sig.inputs` masks, `outputRule`, `sameInputTypes`);
- hand-written schedule admission, e.g. the input/weight/output ladder in
  `ConvolutionSchedule.cpp`;
- the accumulator policy (`floatAccumulatorOf`, `FloatAccumulatorPolicy`);
- the coverage probe, which sweeps one dtype per cell and guesses every other operand's dtype
  (`kernelCoverageProbeInputTypes`, `KernelLaneCoverage.cpp`);
- each parity test's own `probeDtype`.

Nothing derives these from one another or checks that they agree. Example: the conv schedule
admits the quantized u8 x i8 pair (`isQuantizedConvolutionPair`). The UINT8 coverage cell,
however, probes u8 x u8 -> u8, which has no native semantics, and reports DECLINE.
`ConvGemmLaneParityTest` then reads that cell as the verdict for its u8 x i8 case and fails.

### 2. Template IR values do not carry their own type

A stage binds one ambient `LaneTypes` (compute / storage / accumulator) through
`bindLaneTypes`, and statements take their type and shape from it. Every value that is not the
ambient type needs a special case. Almost every non-elementwise op has such a value: INT64
positions, BOOL predicates, INT32 quantized accumulators, F32 accumulators for HALF/BF16,
integer coordinates. Current special cases include:

- `positionCarrierConst` tagging and `positionCarrierConstantBits` sniffing in every lane;
- `rawTruthinessOf` for TRUTH operands;
- the carrier override in Triton's `kexprCompare` and PTX's `ptxCompare`;
- PTX `ptxConstant`'s typed carrier register;
- `PositionRegion` enter/leave re-binding in `KernelTemplates.h`.

The same pattern holds for shape. Triton's `kexprOutputCoord` and `kexprSelect` built result
types from the lane-global `lane.compute`, not from their operands. `uniformSplatShape`
overrides a FILL's requested shape with the lane index's shape.

Lanes check types with different strictness, so one shared bug surfaces on one lane only:

- **NVRTC:** C++ converts implicitly and compiles.
- **PTX:** ptxas rejects register-width mismatches.
- **Triton:** the MLIR verifier rejects every element-type and shape mismatch.

The defect gets fixed where it shows up. That looks like per-backend capability work and keeps
recurring.

### 3. The CPU oracle has the right model but gaps

`RefWholeLane` / `RefStreamedLane` (`graph/reference/`) already carry `(DataType, RefRole,
shape)` on every value and report `CONTRACT_VIOLATION` separately from numeric `MISMATCH`.
But:

- `refRequireToken` was declared with no call sites;
- `ExprOp::REDUCE_POSITION` had no implementation;
- operands were never checked against the ambient compute type;
- `storeTensor` never checked the stored value's span.

So the whole FIRST_MATCH / LAST_MATCH / index-reduce family was invisible to it.

## Decision

### 1. One typed signature per row

Each KernelSpec row declares one `RowTypeSignature`:

- **Operand roles** — DATA, WEIGHTS, BIAS, INDEX, MASK, SCALE, ZERO_POINT, STATE, ...
- **Type variables with constraints.** Example for conv:

  ```
  conv(x: T, w: W, b: O?) -> O
  tuples: { (T, T, T)  T ∈ {F64, F32, F16, BF16};
            (I, T, T)  I ∈ integers, T ∈ floats;
            (U8|I8, I8, I32|F32) quantized }
  acc = accOf(T, W)
  index operands: INT64
  ```

- **Internal value types**, derived by rule from the type variables: the accumulator, the
  position (always INT64), predicates (BOOL), coordinates (the position width).

Every other layer is derived from this signature or checked against it:

- **Native admission.** At registration, the native descriptor must accept every signature
  tuple. The KernelSpec gate fails on any tuple native rejects, and on any native-accepted
  combination the signature does not cover.
- **Schedule and template admission.** Admission consumes the resolved tuple; there are no
  hand-written dtype ladders. A schedule may still decline a tuple for a stated non-dtype
  reason.
- **Accumulator choice.** `acc` comes from the signature's rule, not per-template policy calls.
- **Coverage.** COVERAGE cells are keyed by concrete signature tuple, not by one swept dtype.
  `kernelCoverageProbeInputTypes`' per-position guessing is removed.
- **Tests.** Parity harnesses enumerate the signature's tuples and read coverage by tuple.

### 2. Value-typed template IR

Every value the shared templates create carries its element type and shape. Each `ExprOp` /
`TensorOp` has a typing rule:

- compare and TRUTH produce BOOL;
- `REDUCE_POSITION` and position arithmetic produce INT64 or the position width;
- WIDEN and NARROW are the only element-type changes and are always explicit;
- elementwise statements require equal operand types and numpy-broadcastable shapes, and
  produce the broadcast shape.

Lanes translate a resolved `(op, operand types, result type)` into an instruction. A lane never
derives a value's type or shape from ambient state. `LaneTypes` survives only as the stage's
default for values the program creates without another rule (constants, fills), and those
values are typed at creation.

When the migration is complete, `positionCarrierConst` tagging, `rawTruthinessOf`,
`PositionRegion`, and the per-lane carrier overrides are deleted, because the value's own type
carries that information.

### 3. The CPU reference lanes are the gate

The reference lanes run every row x every signature tuple on CPU before any device lane. Any
typing-rule violation is a CONTRACT_VIOLATION cell, and the KernelSpec gate fails on it.
Phase 0 closes the reference lanes' known gaps (wired token checks, `REDUCE_POSITION`,
ambient-vs-operand and store-span checks). A device lane's emission defect is then either a
translation bug local to that lane, or it was already reported on CPU.

### 4. Lane capability is declared data

A lane may decline a tuple only through a declared physical fact in its lane table:

- storable/computable dtypes (e.g. Vulkan without `shaderFloat64`);
- missing instructions (PTX's `.approx`-only transcendentals, covered by `PtxLibmModule`);
- execution geometry (`ContractGeometry::TILES` vs `POSITION_VECTORS`);
- resource limits.

COVERAGE reports each DECLINE cause as one of these facts. Any other per-lane DECLINE or
EMISSION_DEFECT is a bug in the shared row or the lane's translation.

## Phases

0. **Reference-lane gaps.** Wire `refRequireToken` into WIDEN / NARROW / SELECT /
   `storeTensor`; implement `REDUCE_POSITION` in both reference lanes; add the
   ambient-vs-operand and store-span checks. Confined to `graph/reference/`.
1. **Signature tuples in coverage.** Add `RowTypeSignature`. Populate it first for the rows
   with heterogeneous operands: convolution, matmul mixed-storage GEMV (ADR-0127),
   gather/scatter (ADR-0128), segment ops (ADR-0132), index reductions, the quantized GEMM
   family (ADR-0123). Key COVERAGE by tuple and move the parity tests to tuples. Add the
   registration gate against native descriptors.
2. **Typed values in `KernelTemplates.h` / `RowDispatchTemplates.h`.** Values carry type and
   shape; typing rules live in one table next to `ExprOp`. Lanes receive resolved types.
3. **Remove ambient special cases.** Delete `positionCarrierConst`, `PositionRegion`,
   `rawTruthinessOf` and the per-lane overrides once every lane consumes resolved types.

### Progress

- **Phase 0 landed.** The reference lanes wire `refRequireToken` into WIDEN / NARROW / SELECT /
  `storeTensor`, implement `REDUCE_POSITION`, and accept a store span of {0, 1, span} elements.
- **Position values are a walk-plan fact (Phase 2/3 step).** `planExprWalk` computes
  `ExprWalkPlan::positionValue` once per node: `REDUCE_POSITION`, the carrier's tagged
  `CONST_F`, a SELECT with a position arm, and any value built from a position operand.
  Statements read it through `ExprStatementArgs::isPosition` / `positionOperand`. Triton
  `kexprCompare` and PTX `ptxCompare` / `ptxSelect` no longer inspect sibling nodes
  (`ptxCarrierLiteralBits` is removed). A lane's CONST_F still reads its own node's tag.
- **Coverage reads one signature (Phase 1 step).** When exactly one of a row's signatures admits
  the swept dtype at operand 0, `kernelCoverageProbeInputTypes` takes every position that
  signature declares from it alone. For example, conv2d's U8 cell probes (U8, I8) -> F32, not
  the U8 x U8 tuple produced by the union of the floating and quantized masks. Zero or several
  matches keep the union. Tuple-keyed `COVERAGE_TUPLE` cells and the undeclared
  integer-input / float-weight convolution signature are still to come.
- **Lanes read element facts, not restatements (§4).** Every lane's width, signedness,
  float/integer class and MLIR / C / PTX spelling now comes from `ElementTypeTable` /
  `ElementTypeMlir`. The per-lane switches and string matches are deleted: Triton's
  `storageElementType` / `floatStorageType`, the SPIR-V `kernelExprStorageType` forwarder and
  the `strcmp` in `bindTypes`, CPU's `cpuLaneIntegerType`, and the hand-written unsigned lists.
  One FMA pairing (`FmaPairing::multiplicand` / `multiplier`) serves the NVRTC, PTX, Triton,
  SPIR-V and CPU lanes.
- **Literals and comparison orders are resolved by the walk, not by lanes.**
  - **Literals.** `emitExpr` (`KernelExprEmitter.h`) resolves every CONST_F and SCALAR_PARAM
    into `ExprStatementArgs::literal` (`ExprLiteral`) through `resolveExprLiteral`. This is the
    one integral constant rule: `integralConstantBits` saturates the ±inf MAX / MIN sentinels.
    A position-carrier constant is held as INT64. The walk reads the value through the lane
    contract's `boundCompute()` / `scalarValue(int)`.
  - **FILL.** FILL takes its literal the same way, in `Emitter::apply` (`KernelTemplates.h`).
    The SIMT lifts carry it through `fillConst(const ExprLiteral&)`. `adoptWalkFacts` copies the
    resolved facts into lift wrappers.
  - **Comparisons.** Every comparison carries `ExprStatementArgs::compare` (`ExprCompareOrder`:
    FLOAT, SIGNED or UNSIGNED, plus the type compared in). A position operand orders as signed
    INT64. An integral row orders by `comparesUnsigned` of its bound compute type.
  - **What a lane still does.** It only materializes: it picks the container from
    `integralHoldingOf(literal.type, oneBitTruth)` and spells it. PTX now always materializes a
    literal as a typed register at the literal's own type. Before, it sniffed immediates and
    re-rendered them at the comparing node's width.
  - **Deleted per-lane copies:** NVRTC's and PTX's direct double casts (undefined for ±inf),
    Triton's and SPIR-V's private saturation rules, `compareSigned`, `laneConstant`,
    `ptxLiteral` / `ptxLiteralAs`.

### Phase 2 plan: the per-node held-type plan

The walk plan still types only BOOL, INT64 positions and `computeType` scopes.
`ExprWalkPlan::nodeType` (`KernelExprEmitter.h`) is UNKNOWN for every other node, which the
code reads as "the lane's bound compute". `ExprStatementArgs` does not carry it at all. Each lane
therefore re-derives an ordinary node's type in its own node policy, and the lanes disagree.

One gate round (Vulkan, CUDA and CPU KernelSpec gates plus the CPU lane-parity classes,
2026-11-15) showed the same defect on four lanes at once:

| Lane | Instance | Divergent rule |
|---|---|---|
| Vulkan / Level Zero | `kv_scatter_dynamic` (every dtype): `arith.cmpi(f32, i32)` | `emitVulkanNodePolicy` converted every non-i1 operand and result of a float walk with `convertScalar`, so a BITCAST's i32 result was turned back into a float by `sitofp` |
| NVRTC | `kv_scatter_dynamic`: "SELECT arms hold different types: INT32, FLOAT" | an unregistered BITCAST result fell to `valueType()`'s guess, the bound compute |
| Triton CPU | `vision_embedding_merge`: `arith.select(i1, tensor<64xf32>, tensor<64xf16>)` | `tokenNarrow` re-promotes a narrowed 16-bit float to f32 while a gathered one stays f16; `tokenSelect` unifies integer widths only |
| OpenVINO | RNG rows at BF16: `BitwiseRightShift(u32, i32)` | the lane presents u32 nodes to the CPU plugin, which re-types some of them and not others |

The lane audit (read-only, same day) found the same split for many more nodes:

- **Integer operand in a float walk.** Vulkan converts every operand; StableHLO converts by a
  side-table type. Triton, CPU-MLIR and MLX convert float operands only.
- **BITCAST target.** The MLIR lanes use the opposite kind of the operand's type. StableHLO and
  NVRTC use the walk's compute.
- **SELECT arms.** No lane unifies float arms. NVRTC throws only when both arms are registered;
  PTX converts both numerically; the MLIR verifier and the reference lane reject.
- **16-bit float held form.** Triton holds a narrowed HALF/BF16 as f32; every other lane holds it
  as f16/bf16.
- **NVRTC and PTX guess paths.** Some value types fall back to whatever compute is bound at query
  time, not the compute that produced the value:
  - single-use nodes, compare / CONVERT / TRUTH results, BROADCAST exits;
  - FILL literals, loop-carried registers and scoped-copy let-bindings.

The reference lanes carry `(DataType, role)` on every value and reject unequal operands. So these
are lane translation bugs (§3), not row bugs. They keep recurring because no lane receives the
type it must realize.

**Decision for Phase 2.**

1. **`typeExprWalk`.** A second walk phase computes, over the lane's composed body
   (`ExprLaneTable::composedBody`), each reachable node's held type (`heldType`) and its operand
   types after promotion (`operandType`).
   - Inputs: the walk's compute and integrality, each INPUT ordinal's held type (the
     generalization of `ExprRawInputs`), the gather sources and the loop slots.
   - `planExprWalk(graph)` stays lane-free.
   - Rules:
     - BITCAST is `kspecBitcastResultType` of its operand's held type.
     - CONVERT is its target.
     - SELECT is its arms' type; INPUT_GATHER is the `gatherWidening` result.
     - An unscoped STORAGE_ROUND of a float walk is the walk's compute type, whatever its operand holds.
     - A position is INT64; a compare or TRUTH is BOOL.
     - Loop slots are the held type of their initial values.
     - Every implicit promotion is an explicit CONVERT (ADR-0165).
2. **Admission-time verifier.** The verifier runs at `checkComposedExprLane` and declines through
   `RouteCause::CENTRAL_COMPUTE_TYPE`, so it reports one central issue per program, not one
   EMISSION_DEFECT per lane. It enforces:
   - SELECT arms are equal and the condition is BOOL;
   - numeric and compare operands are equal;
   - a shift count has the shifted value's type;
   - bitwise operands are equal integers;
   - BITCAST stays the same width and flips kind;
   - loop slot, initial value, body output and result agree;
   - a scope's operands arrive in the scope type or through CONVERT;
   - a position mixed with a non-position operand needs a CONVERT;
   - each output's held type matches its output path.
3. **Lanes realize the plan.** `ExprStatementArgs` carries `heldType` and `operandType`.
   - The shared node policy (`NodePolicyTemplates.h`) converts an operand only where its held
     type differs from the operand type the plan requires, using the lane's convert token.
   - The per-lane coercions are replaced: `emitVulkanNodePolicy`, NVRTC `nvNodePolicy` /
     `valueType` guesses, PTX `ptxNodePolicy`, Triton `emitNodePolicy`, StableHLO `valueInfo`.
   - The BITCAST, position and raw-truthiness exemptions are deleted, as Phase 3 intends.
   - After each `emitNode`, the lane's value type is checked against `heldType` and the emitter
     THROWs naming the lane, node and op.
4. **Tensor tokens get the same contract.** `Emitter::select` (`KernelTemplates.h`) requires its
   arms to share one held form. A narrowed HALF/BF16 value has one held form on every lane.

**Separate work items from the same round**, each fixed at its shared source:

- **Holdable types are declared data (§4).**
  - A whole-tensor lane declares the element types its vendor runtime holds and, for the rest, a
    measured equal-width carrier: BOOL as u8 {0, 1}, u32/u16/i16 on the i32 carrier. This
    generalizes `oneDnnForwardedHolding`.
  - An empty holdable-type declaration on a whole-tensor lane is a gate failure.
- **Admission == build (ADR-0141).** A probe runs the vendor's own type-legalizing build step:
  OpenVINO `compile_model`, and oneDNN Graph `is_supported` plus partition compile. A delegation
  island is probed as one graph, not member by member.

### Phase 2 progress: the plan, its verifier and the lanes that realize it

- **Data.** `ExprWalkPlan` carries `heldType`, `operandType`, `heldDecided` and `errorNode`
  (`KernelExprEmitter.h`). `planExprWalk` is lane-free and leaves them empty.
  `ExprStatementArgs::held`, `heldValues` and `operandTypes` expose them beside the position facts
  (`heldTypeOf(child)`, `operandTypeOf(k)`), and `adoptWalkFacts` copies them.
- **Walk.** `typeExprWalk` and `loopBodyTypeBinding` (`impl/KernelExprTyping.cpp`, declared in
  `KernelExprEmitter.h`) make one ascending pass over the lane's composed body under an
  `ExprTypeBinding`: compute, integer width, the declared input types (`inputHeld`; `inputRaw` marks
  a raw predicate), gather sources and loop slots. A scope converts its numeric operands into the
  scope type (`NodePolicyTemplates.h`), a position promotes its neighbours to INT64, a raw predicate
  keeps its storage type, an unscoped node of an INTEGRAL walk converts nothing, an unscoped
  STORAGE_ROUND of a float walk reads its operand as held and holds the walk's compute, and every
  other node holds the common type of its operands where they agree, else the walk's compute. An
  explicit CONVERT is consumed as its target; the pass inserts none.
- **STORAGE_ROUND.** One contract, stated in `KernelExpr.h`: the op rounds its operand to the
  storage dtype and returns the value in the compute dtype.
  - The plan reads the operand in the type the operand holds and holds the node in the walk's
    compute type, decided, whatever the operand holds. A node with a `computeType` scope holds its
    scope, as every scoped node does. The unscoped node of an INTEGRAL or BOOL walk is the identity
    `ExprLaneTable::integralStorageRound` resolves, so it holds its operand's type. The verifier
    rejects the node only where `conversionRuleOf` leaves the operand's decided type UNDEFINED into
    the compute type.
  - `affine_grid` computes its source coordinates in a DOUBLE scope over FLOAT, HALF or BFLOAT16
    storage, so its STORAGE_ROUND reads a DOUBLE operand and holds FLOAT32: the value rounds once
    from DOUBLE into the storage type (through odd in FLOAT32 for a 16-bit storage) and returns in
    the compute type, which holds a storage value exactly.
  - `composeStorageRoundFrom` (`ConversionCompositions.h`) is the one lowering: `x` held in
    `held` (`ExprStatementArgs::operandTypeOf(0)`), rounded into `storage`, returned in `compute`
    (the node's scope, else the walk's compute). For an operand held in the compute type it is
    `composeStorageRound`; for any other float it rounds in the operand's own type and converts the
    rounded value with the lane's plain conversion. MLX, CPU-MLIR, Triton, NVRTC, PTX, SPIR-V
    (Vulkan and Level Zero share `kexprStorageRound`) and StableHLO lower the statement through it. The reference lane (`ReferenceKernelLane.cpp`), OpenVINO, ARM ACL and
    Android NNAPI narrow into the storage type and widen back into the compute type their admission
    holds the operand in, which is the same value.
  - `crossCheckTypedPlan` (`KernelSpecConsistency.cpp`) pins the rule with the probe cases
    `storage-round-held`, `storage-round-scoped`, `storage-round-integral` and `storage-round-emits`,
    named by `KernelExprTypePlanTest#storageRoundHoldsTheWalkComputeType`.
    `KernelSpecLaneRowParityTest#affineGridStorageRoundAdmitsAndMatchesNative` states that
    `affine_grid` admits at FLOAT, HALF and BFLOAT16 on MLX and Triton and matches native
    (`-Dtest.cases.match='^(MLX|TRITON)/affine_grid/'`).
- **Declared input types.** A caller that binds an `ExprTypeBinding` states what it holds
  (`ExprInputTypes`, `ExprRawInputs`), and the plan marks a declared type decided:
  - a MAP row (`MapTemplates.h`: `admitBody`, `mapAllWithRawInputs`) declares the compute type of
    every input its plan converts (`kernelExprInputTypes`) and the storage type of every raw
    predicate (`kernelExprRawInputs`); a gathered value of a declared ordinal holds the declared
    type, because the body converts it exactly like a positional input;
  - the token key program (`tokenKeyAtLeastInputs`, `TokenPrograms.cpp`) declares the accumulator
    value its BITCAST reads (FLOAT32, DOUBLE for DOUBLE logits) and the threshold in its unsigned key
    type. `TokenProgramCheck::inputTypes` states the same for admission, and `admitGraph`,
    `Emitter::map` and `Emitter::mapAll` (`KernelTemplates.h`) carry a declaration from admission to
    emission, so admission reaches the verdict emission reaches;
  - every other family's gather is typed by its gather sources: the compute type when
    `gatherWidening` widens the stored value, the stored type when it does not;
  - an input no caller declares is held in the walk's compute type and is undecided.
- **Declaration types.** The two declarations a caller makes are two types, so a transposed pair fails
  to compile. `ExprRawInputs` (a raw predicate's storage type) and `ExprInputTypes` (the type a value
  is held in) are `ExprInputDeclaration<ExprRawInputKind>` and `ExprInputDeclaration<ExprHeldInputKind>`
  (`KernelExprEmitter.h`). Each is a `std::vector<DataType>` in construction and access, and a
  declaration of one kind converts into neither the other kind nor a parameter of the other kind, by
  value or through a pointer; a `static_assert` beside the definition states it. `emitExpr`,
  `checkExprLane`, `checkComposedExprLane` and `Emitter::map` take both kinds, and `admitGraph`,
  `Emitter::mapAll`, `TokenDomain::map` and `admitOne` take the held kind alone, so a raw declaration
  where a held one belongs does not compile either. The kinds are not interchangeable because a swap
  changes the verdict: per-input types declared as held inputs are judged by the float-walk rule, and
  the same types declared as raw predicates are not. The catalog probe case
  `declaration-types-distinct` (`crossCheckTypedPlan`) states that verdict for both kinds and emits one
  body under both declarations; `KernelExprTypePlanTest#declarationTypesAreDistinct` names it.
- **Verifier.** `checkComposedExprLane` types a copy of its plan right after `plan.ok()` and
  declines through `RouteCause::CENTRAL_COMPUTE_TYPE` with `kCentralComputeTypePrefix`, so the
  catalog gate counts one central issue per program. It rejects only what no conversion defines,
  and only over decided types (`heldDecided`: a boolean, a position, a scope, a CONVERT target, a
  BITCAST or SELECT over decided values, an unscoped STORAGE_ROUND of a float walk, a loop slot
  with a decided initial value, a declared INPUT, a gathered value):
  - a conversion `conversionRuleOf` leaves UNDEFINED: a CONVERT, a scope entry, a promotion, a
    STORAGE_ROUND's return into the compute type;
  - an unscoped node of an INTEGRAL walk whose decided operands differ (SELECT arms, compare
    operands, a shift count and its value, bitwise and arithmetic operands);
  - an unscoped SELECT of a float walk whose arms, or comparison whose operands, the plan decides in
    two types: only an explicit CONVERT reconciles them, or the promotion a `computeType` scope or a
    position records; an operand a scope produced holds its scope's precision by design and names no
    pair;
  - an integer-only op over a decided operand that is not an integer;
  - a BITCAST whose operand has no same-width pattern of the opposite kind;
  - a BOUNDED_LOOP body whose carried slot, initial value or returned value disagree on type or
    booleanness. The loop recursion types each body under `loopBodyTypeBinding`;
  - a MAP output whose body root the plan holds in a decided type other than the one its storing
    NARROW reads (`admitOutputHeldTypes`, `MapTemplates.h`), declined at admission.
- **Emission.** `emitExpr` types the body once and hands `loopStep` the same loop binding. Every
  statement reads its node's held type and operand types from `ExprStatementArgs`.
  `exprOutputValueType` reads a BITCAST root's held type from the plan, so a BITCAST of a computed
  node holds its opposite-kind type, never the compute type.
- **Lanes realize the plan.**
  - `ScopedComputeNodePolicy` (`NodePolicyTemplates.h`) copies the statement args whole and converts
    operand k through the lane's `Scope::operand` only where `heldTypeOf(child)` differs from
    `operandTypeOf(k)`: never a raw predicate, and a type the plan states none for is left as it is.
    The result goes through `Scope::result` only where the lane's own value does not hold the type
    the plan holds (`resultNeedsScope`); a lane that cannot report a held type sends every result
    through it.
  - The lane concept is `DataType exprValueType(const Value&) const` (`LaneHeldValueTypes`,
    `KernelExprEmitter.h`): the type a value holds as the lane's representation tells it, UNKNOWN
    for a value it cannot type. `exprValueHoldsType` is the one comparison, shared by the
    cross-check and the policy. It is exact for floats; a register that cannot tell two types apart
    answers for both: an integer register holds any integer type of its storage width, and an 8-bit
    integer holds BOOL and an FP8 byte code.
  - `emitExpr` cross-checks the lane against the plan once, after each node's statement
    (`requireHeldValueType`; an INPUT_GATHER after its conversion). A decided held type the value
    does not hold THROWs naming the lane, the node, its op and both types; nothing converts the
    value. A lane without `exprValueType` is neither checked nor asked.
  - Triton (`TritonKernelExprLane.cpp`), CPU-MLIR (`CpuKernelExprLane.cpp`) and the reference lanes
    (`ReferenceKernelLane.h`) provide `exprValueType`. CPU-MLIR and the reference lanes register the
    shared policy over their own `Scope` for a scoped node; CPU-MLIR's statement wrapper
    (`emitTypedPrimitive`) converts an unscoped node's operands by the same rule, and the reference
    arithmetic statements require their operands in the ambient compute type. Triton registers its
    own `emitNodePolicy`, which keeps its shape and width reconciliation (`reconcileOperands`) and
    applies the rule: an operand converts only where `heldTypeOf(child)` differs from
    `operandTypeOf(k)`, and the statement's result is handed back as the statement returned it.
    Triton's `tokenNarrow` holds a narrowed HALF/BF16 in its storage form, as every other lane
    does, and `tokenSelect` widens integer arms only (the one plan type a position and its
    neighbour share) and otherwise requires both arms to hold the form the program states.
  - ARM ACL (`AclKernelExprLane.cpp`) and Android NNAPI (`NnapiKernelExprLane.cpp`) provide
    `exprValueType` and assert it at build time (`static_assert` on `LaneHeldValueTypes`). A value
    records the logical type it holds beside its carrier (`AclValue::type`, `NnapiValue::type`): the
    type the carrier holds in the lane's closed domain (`aclCarrierHolds`: F32, S32, U8 as BOOL, F16,
    BF16; `nnapiCodeHolds`, the reverse of the four-code storage table), the type a kernel argument
    binds, or a CONVERT's target. A position rests on the compute carrier, which holds it exactly (the
    central span rule), so the table macros register every statement through `aclRecordedStatement` /
    `nnapiRecordedStatement`, which records the plan's INT64 over it. Neither lane registers a node
    policy: a node with a `computeType` scope or `noContraction` declines in `ExprLaneTable::legality`,
    and the shared compositions that read an operand in another type than its child holds
    (`composeIntegralFloatReturn`, `composeIntegralAggregateFloatReturn`, `composeFloatBitwiseOperands`)
    all carry such a scope. No walk either lane admits reads an operand in another type than its child
    holds, apart from the INT64 a position promotes its neighbours to, which the compute carrier holds
    exactly. The lanes' own conversions (`aclCastConvert`, `kexprConvert`, `tokenWiden`, `tokenNarrow`)
    realize explicit CONVERT nodes and the storage boundary only. `AclNnapiTypedPlanLaneTest` states it:
    no `EMISSION_DEFECT` cell for `affine_grid` and `grid_sample` on either lane (skipped on a build that
    loads neither), and the build-time and registration lints; `KernelSpecLaneRowParityTest#spatialTransformAclNnapiParity`
    compares both lanes with native.
  - StableHLO (`StableHloKernelExprEmitter.cpp`) and OpenVINO (`OpenVinoKernelExprLane.cpp`) provide
    `exprValueType` and assert it at build time (`static_assert` on `LaneHeldValueTypes`).
    - StableHLO spells every `DataType` as an element type of its own, so a value holds the type its
      statement recorded beside its shape (`StableHloLane::remember`, the one record `valueInfo`;
      UNKNOWN for a value no statement recorded). A kernel operand is recorded with its declared type
      when the kernel begins. Every statement emits and records `resultTypeOf` (the plan's held type,
      BOOL for a truth value, the lane's compute type where the plan states none) and reads operand k
      in `operandTypeOf(k)`. The node policy runs the statement on a copy of the lane rescoped to the
      node's `computeType`, converts operand k through `convertShaped` only where `heldTypeOf(child)`
      differs from `operandTypeOf(k)` (never a raw predicate), and hands the result back as the
      statement recorded it, behind the optimization barrier of a `noContraction` node. An
      INPUT_GATHER converts each coordinate from the type its value holds into the INT64 index
      domain.
    - OpenVINO answers the logical type of an `ov::Output`. The element type says it except where the
      carrier rule rests several types at one element (`HoldableCarriers.h`): an integer of 8, 16 or
      32 bits rests on the i32 carrier and answers the invocation's carried type (`carriedBits`,
      `carriedSigned`); a truth value rests as u8 and answers BOOL (`isHeldTruth`, the `Convert` of a
      boolean that `composeTruthHold` builds); and a CONVERT's result answers its target (`typedNode`,
      `typedAs`, recorded when the target rests at the result's element), because a conversion between
      two integers of one carrier leaves the element type unchanged. The node policy
      (`emitOpenVinoNodePolicy`) runs on the lane itself, since `admitOpenVinoNodePolicy` admits an
      annotated precision only where it is the lane's compute element, and converts operand k through
      the lane's one CONVERT statement (`kexprConvert`) only where `heldTypeOf(child)` differs from
      `operandTypeOf(k)`. Its one remaining statement is the contraction boundary of a float
      MUL / ADD / SUB and of a `noContraction` node. The lane's loop is one `ov::op::v5::Loop`
      (`tensorizedLoop`), so `TensorizedCarriedRegionProvider::kTraceRounds` is
      `kTensorizedUnboundedRounds` and a loop of any number of rounds is one stage.
    - `TensorTypedPlanLaneTest` reads the row-sweep census: no `EMISSION_DEFECT` cell and none carrying
      the cross-check's message for the narrow-float rows on either lane (HALF and BFLOAT16 over
      FLOAT32 compute) and for the 16-bit integer reductions on OpenVINO. Each case needs one central
      admission, so a case that never reached the walk is skipped, not passed; a source lint covers
      both lanes. `OpenVinoIslandPrecisionSourceTest` reads the native island-precision self-check
      (`openVinoIslandPrecisionSelfCheckReport`): for every island built from the dispatches OpenVINO
      admits, the precision the island is compiled under is a member of every dispatch's
      `islandPrecisionsOf` set and the most specialised one the sets share.
- **Tensor tokens and outputs.** `Emitter::select(mask, a, b, held)` takes one held form for both
  arms (`TensorTokenArgs::type`). `vision_embedding_merge` states the stage's storage form for its
  narrowed vision rows and its text rows (`VisionEmbeddingMergeStageHooks.h`), so no lane builds a
  select of an f32 arm and an f16 arm; Triton, CPU-MLIR and the reference lanes reject an arm in
  another form, naming both types.
- **Tests.** `KernelExprTypePlanTest` reads the catalog report: no swept cell carries the plan's
  rejection or the float-walk rule's wording, and the `kv_scatter_dynamic` row (FLOAT32 BITCAST
  decode, INT32 write-once select, INT32 BITCAST encode) is part of the sweep. The catalog probe
  `crossCheckTypedPlan` (`KernelSpecConsistency.cpp`) runs in the registration half of the
  cross-check over the policy probe lane and reports one `TYPED_PLAN_REGRESSION` issue per failed
  case: a declared input decided; the float-walk rule (comparison operands, SELECT arms, the CONVERT
  and scope reconciliations, the verifier's central decline); the cross-check's THROW on a lane value
  that does not hold the plan's type; the policy's conversion points; the `exprValueHoldsType`
  contract; the two declaration types. The test class names each case. `KernelSpecLaneRowParityTest#visionEmbeddingMergeTritonParity`
  proves the row's Triton cells against native (select them with
  `-Dtest.cases.match="^TRITON/vision_embedding_merge/"`).

**Phase 2b is realized by lane family.** The shared contract above and the Triton, CPU-MLIR and
reference lanes realize it. The SIMT family (NVRTC, PTX, Vulkan, Level Zero) adopts it in its own
item: the shared policy converts its operands by the plan's types, each lane provides
`exprValueType`, and its own coercions and value-type guesses (`nvNodePolicy` / `valueType`,
`ptxNodePolicy`, `emitVulkanNodePolicy`) are deleted as it does. The explicit-CONVERT work replaces
the implicit promotions the plan records.

## Consequences

- A dtype defect in a shared row is found once, on CPU, against all lanes at the same time;
  it no longer appears lane by lane as each verifier happens to hit it.
- Coverage numbers change meaning: cells are per tuple, and probed u8 x u8 -> u8-style cells
  that no op supports disappear.
- Phases 1–2 touch shared headers (`KernelTemplates.h`, `RowDispatchTemplates.h`, `KernelSpec.h`).
  Each phase is a full incremental rebuild and must pass the KernelSpec gate and the lane
  parity classes (JitSimtGroupClosureParityTest, PeftMatmulLaneParityTest,
  ConvGemmLaneParityTest, KernelSpecLaneRowParityTest) on CUDA and CPU before the next phase.
- Widening only: deriving admission from signatures must not remove any tuple a lane admits
  today with native-equivalent results. A tuple that turns out to be undeclared is added to the
  signature, not dropped.
