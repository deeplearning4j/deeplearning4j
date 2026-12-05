# ADR 0165: Every dtype transition is one ConversionRule node

## Status

Proposed (2026-11-09)

## Related ADRs

- ADR-0154: central conversion rules (`ConversionRule`, `conversionRuleOf`, `saturatingConversionPlan`)
- ADR-0125: TRT-LLM parity ops on the central type system
- ADR-0141: One meta emitter, with the reference lane as the oracle
- ADR-0164: backend capability certificates from vendor authority

## Context

ADR-0154 gave the stack one conversion authority:
- `ConversionRule` and `conversionRuleOf(from, to)`;
- the lane-templated compositions in `ConversionCompositions.h`, such as `composeSaturatingFloatToInt` and `composeIntegerWrap`;
- native `sd::sd_cast` (`types/saturating_cast.h`).

That authority only governs explicit cast nodes. Every dtype bug found in the 2026-11-09 CUDA qualification came from an implicit transition that bypasses it. Each one was written by hand somewhere different:

| Implicit transition | Where it was implemented | What it did |
|---|---|---|
| Native function-boundary return (`p_exp<T>`, `p_pow<T>`, ... for integer T) | 22 generic templates in `platformmath.h` | raw `static_cast<T>(f(float))`: undefined behaviour for NaN/±inf, x86 INT_MIN vs CUDA saturate |
| `computeType` scope exit (float result back into integral compute; `computeBits` before 2026-11-13) | Separately in Triton, CPU-MLIR, NVRTC, PTX and MLX (raw truncation), and the reference lane (saturating) | six implementations, two semantics |
| Expr-level narrow to storage | `composeIntegralNarrowTo` and `composeIntegralSaturatingNarrowTo` in `KernelExprMath.cpp` | hand-rebuilt copies of `composeIntegerWrap` / `composeSaturatingFloatToInt`, because `Expr` carries no per-node `DataType`. The first rebuild saturated INT8 results to INT32 and then wrapped (exp(10) became 10 instead of 127). |
| Spec for the function-boundary family | ADR-0154's carve-out | "replicate native's raw cast": undefined behaviour copied into the spec |
| Vendor operand admission | Per-primitive dtype lists (oneDNN/ACL select) | BOOL-only condition, widened by hand with `ternarySelectTruthConditionStorages` |

The defects aren't individually hard. They recur because each new boundary is another local conversion, and the local conversions drift apart. Two existing ops show the shape of the fix:
- `TRUTH` is one node every lane implements through `ConversionRule::TO_BOOL`.
- `STORAGE_ROUND` is "convert to the storage dtype, then back to compute".

## Decision

### 1. One conversion node: `CONVERT(to)`

- **The node.** `ExprOp::CONVERT` (appended; ordinals stay stable) converts its child from the child's type to `to`. The child's type is the one the walk already computes (`ExprWalkPlan::nodeType`, or the lane's bound compute for an untyped node). The rule is always `conversionRuleOf(childType, to)`.
- **Lane implementation.** A lane implements `CONVERT` only by dispatching that rule to the `ConversionCompositions.h` composition it already instantiates for explicit casts. A lane owns no other conversion code.
- **Where the walk inserts it:**
  - every `computeType` scope entry and exit;
  - every storage load/store and `STORAGE_ROUND` boundary;
  - every function-boundary argument and return;
  - accumulator finalize;
  - literal / `SCALAR_PARAM` binding;
  - `TRUTH`, which becomes `CONVERT(BOOL)`.

  An implicit transition that is not a `CONVERT` node is a walk bug, reported by `KernelSpecConsistency`.
- **What it replaces.** The function-boundary family's integer return becomes `CONVERT(storage)` of the float result, followed by `CONVERT(compute)`. `composeIntegralSaturatingNarrowTo`, the five lane-local scope-exit truncations and `refConvertFloatResultToIntegral`'s scope-exit special case are all deleted. Correctness is then by construction, not by the convention that an upstream caller clamped first.

### 2. Native is the baseline except where native is undefined behaviour

Where native's behaviour is undefined in C++ (a float→int conversion of NaN/±inf/out-of-range, signed overflow outside the declared wrap rule), `ConversionRule` defines the behaviour. Native is fixed to it, and the spec never replicates the undefined case. ADR-0154's function-boundary carve-out is withdrawn: the float-promoted family narrows to its storage type by `SATURATING_FLOAT_TO_INT`.

### 3. Native kernels convert through `sd_cast` only

A gate script in `tools/agent-workflow/` rejects a raw `static_cast` from a float/double/half/bfloat16 value to an integer type in kernel templates, with an explicit allowlist for literal casts. It runs with the KernelSpec registration gate.

### 4. One conversion conformance block

`KernelPrimitiveConformance` gains a lane-free `CONVERSION_RULE` block:
- every `(from, to)` pair `conversionRuleOf` defines;
- against the edge values NaN, ±inf, ±max, max+1, -0, subnormals and half/bf16 rounding midpoints;
- on native and on every lane's `CONVERT`.

A wrong conversion then fails once, centrally, instead of surfacing as Pow, sigmoid or select mismatches.

### 5. Delegation admission is derived

A vendor primitive declares only the operand dtypes it binds natively. The operand adapter (`denseAs`) admits every other storage type whose `conversionRuleOf(storage, bound)` is defined, and converts through that rule. Hand-written truth/storage lists such as `ternarySelectTruthConditionStorages` become derived.

## Migration order

1. **Native first** (done 2026-11-09): `platformmath.h`'s generic fallbacks narrow through `sd_cast`.
2. **Introduce `CONVERT`.** Each lane maps it to its existing `ConversionLane` composition. The walk inserts it at scope exits first; delete the lane-local scope-exit code and the Expr-level clamp duplicates.
3. **Remaining boundaries.** Move them onto `CONVERT`: scope entry, storage round, literals, accumulator finalize, and `TRUTH` as `CONVERT(BOOL)`.
4. **Add the `CONVERSION_RULE` conformance block and the native gate script.**
5. **Derive delegation admission from the conversion table.**

Each step must keep `KernelSpecCatalogConsistencyTest` and `KernelPrimitiveConformanceTest` green on CPU and CUDA before the next starts.

## Implementation notes (step 2)

`ExprOp::CONVERT` is implemented (2026-11-09; this ADR's Status stays
Proposed until the full migration, including step 3, lands and the required
gate runs). `CONVERT(to)` stores its target `DataType` in `ExprNode::index`
(the same reuse `POSITION_WORD`/`OUTPUT_COORD`/`INPUT_GATHER` already use),
read back by `exprConvertTarget(const ExprNode&)`; `ExprGraph::convert(Expr,
DataType)` builds it, appended to the enum right after `FMA`. `planExprWalk`
special-cases it in the boolean classification the same way `SELECT` already
is (`CONVERT(BOOL)` is boolean-producing; everything else is not).

`composeIntegralFloatReturn` (`KernelExprMath.cpp`) now builds exactly two
`CONVERT` nodes at the function-boundary family's (POW/EXP/LOG/SIN/COS/...)
own exit: `CONVERT(storage)` narrows the float32-computed result into the
op's real storage width (including the wide storages INT32/UINT32/INT64/
UINT64, where storage and the promoted compute type are the same), then
`CONVERT(compute)` re-widens it into the ambient integral compute type
(`INT32` for a narrow storage, `storage` itself for a wide one --
`integralPromotedComputeType`). `composeIntegralSaturatingNarrowTo` -- the
former hand-built Expr-level clamp/select this replaces -- is deleted. The
`BOOL` storage case still bypasses `CONVERT` entirely (`select(truth, 1.0,
0.0)`): a boolean result was never a numeric narrow, and `CONVERT(BOOL)`
itself is step 3's job (`TRUTH` as `CONVERT(BOOL)`), not step 2's.

Every lane maps `CONVERT` to the identical `ConversionLane` composition
(`ConversionCompositions.h`) its own existing explicit-cast path already
uses -- never a second, lane-local conversion: Reference (`refConvert`),
NVRTC/PTX/Triton/CPU-MLIR (a `<lane>ConvertSourceType` helper reads the
operand's real type off the graph -- its own computeType scope, or another
CONVERT's target, the only two shapes this step's CONVERT pairs produce
(`exprConvertScopedSource`, `KernelExprEmitter.h:393-397`) --
then dispatches to `nvCastStorage`/`ptxCastStorage`/`castTo`/
`CpuIRBuilder::castStorage`), MLX (`mx::array` carries its own real dtype,
so `kexprConvert` reads it directly and calls `convertTo`), Vulkan and Level
Zero (share one `kexprConvert` in `SpirvSimtLane.h`, dispatched to
`vulkanNarrowScalar` -- the same saturating/BOOL/FP8-aware composition NARROW
already uses at the storage boundary; `CONVERT` is untagged (`computeType ==
DataType::UNKNOWN`), so `emitVulkanNodePolicy`'s own per-node scope coercion never touches
it on either side -- no double conversion), OpenVINO (mirrors `tokenNarrow`'s
own int/int, real/int-saturating, ->real, and plain-`Convert` dispatch),
ACL (`kexprConvert` generalizes the previously-hardcoded FLOAT32 -> INT32
`aclSaturatingFloatToInt` call into a full `conversionRuleOf` dispatch over
this lane's own `{FLOAT32, INT32, BOOL, HALF, BFLOAT16}` domain), NNAPI
(mirrors `tokenNarrow`'s own dispatch the same way), and StableHLO/TPU
(`StableHloLane::convertShaped`, already fully `conversionRuleOf`-driven, so
`emitConvert` is a direct call with no new logic). No lane rejected a
reachable `(from, to)` pair for this step's two shapes.

The generic lane-local `ExprStatementArgs::scopeExit` flag (and its
population in the central walk, `KernelExprEmitter.h`) is deleted along with
every lane's own `scopeExit`-gated truncation branch: nothing reads it
anymore. The symmetric generic *scope-entry* widening (operands flowing
into a computeType scope) is untouched and stays on each lane's existing
node-policy mechanism -- Migration step 3's job, not step 2's. A
double-precision float scope inside a float-ambient lane (e.g.
`composeLgammaCore`'s 64-bit body inside an F32 row) was never gated by
`scopeExit` in the first place (every lane's guard was `lane.integral &&
node.computeBits != 0` -- the width field, now `computeType != DataType::UNKNOWN` -- never set for a float-ambient lane) and is
unaffected.

`KernelSpecConsistency.cpp` adds `crossCheckConvertScopeBoundaries`: a
synthetic-graph probe confirming `composeIntegralFloatReturn`'s own
CONVERT-wrapped shape raises no false positive, and that the pre-ADR-0165
shape (an untagged node reading a computeType-scoped child with no
`CONVERT`) is still caught.

## Consequences

- One place decides every dtype transition. A new boundary cannot pick its own semantic, because the only way to cross a dtype is `CONVERT`.
- Lane code shrinks: the scope-exit conversions in Triton, CPU-MLIR, NVRTC, PTX, MLX and the reference lane are deleted.
- `KernelExpr.h` gains an enum value. That is a header change, and it costs one full rebuild per backend.
- The interim fix (the explicit Expr-level saturating clamp to storage in `composeIntegralFloatReturn`) is correct, but is removed by step 2.

## 2026-11-13 compute-type migration: the scope the walk resolves is a `DataType`

Every "`computeBits` scope" this ADR names is now a `computeType` scope: `ExprNode::computeType` is
a `DataType` (`DataType::UNKNOWN` = unscoped), not a width (`KernelExpr.h:632`). The scope the
CONVERT / scoped-float walk resolves is therefore a type end to end, with no width intermediate:

- `ExprWalkPlan::nodeType` is `std::vector<DataType>` -- "the node's own type for a node whose
  `ExprNode::computeType` scopes it" (`kernelspec/KernelExprEmitter.h:129-136`).
- `exprConvertScopedSource(operand)` returns `operand.computeType`, else another CONVERT's target,
  else `UNKNOWN` (`KernelExprEmitter.h:393-397`); `exprConvertSource` falls back to INT64 for a
  position or the lane's `boundCompute()` (`:406-411`). Every lane's CONVERT statement and admission
  reads that `DataType` there and derives nothing from the operand node.
- `exprOutputValueType` returns the root's scope only when `plan.nodeType[...] == root.computeType`
  (`KernelExprEmitter.h:2113-2115`).
- A scope's width and float/integer class are read through `elementTypeInfo(computeType)`
  (`KernelExpr.h:629-631`), as in ADR 0154's compute-type addendum. The width ints that remain
  (Vulkan `computeFloatBits`, NVRTC/PTX `integerBits`, ...) are lane state, not part of the scope.
