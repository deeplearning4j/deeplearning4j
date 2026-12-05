# ADR 0143: IEEE remainder and cyclic bit rotation in the KernelSpec DSL

## Status

Accepted (2026-10-20).

## Context

The KernelSpec DSL (`ExprOp`/`ExprNode`/`ExprGraph`, ADR-0116/0141) is a
backend-agnostic scalar expression language authored once per op and
interpreted by eleven per-backend lanes (CPU-MLIR, NVRTC, PTX, Triton,
Vulkan, OpenVINO, MLX, StableHLO/TPU, oneDNN Graph, ACL, NNAPI). Each lane
registers every `ExprOp` it reaches as `.map()` (a native primitive
statement), `.compose()` (an opt-in FLOAT expansion built from other mapped
primitives), `.supply()` (the whole KernelSpec row runs as one
`NativeSlotRegion`, dispatched to the row's own native declarable op by
name — never a DSL statement), or `.reject()` (with a truthful reason).
`ExprLaneTable::legality()` (`KernelExprEmitter.h:307-325`) treats a
rejected, composed, or supplied op as illegal wherever it is *reached* —
including as an expanded sub-node of someone else's composition, not only
as a slot's sole top-level op.

Two gaps existed:

- `ExprOp` had no distinct IEEE-754 `remainder` (ties-to-even quotient
  rounding) separate from the already-existing `ExprOp::FMOD` (C `fmod`,
  dividend's sign). The pre-existing legacy `scalar/FMod` row had no
  `scalar/Remainder`, `pairwise/FMod`, or `pairwise/Remainder` counterpart.
- `ExprOp` had no cyclic bit rotation, so the pre-existing native
  declarable ops `cyclic_shift_bits` / `cyclic_rshift_bits`
  (`libnd4j/include/ops/declarable/generic/bitwise/cyclic_shift.cpp`,
  `cyclic_rshift.cpp`) had no KernelSpec row and therefore no DSP/KernelExpr
  compiled-lane path at all.

Native ground truth, read directly from source rather than assumed:

- **Float remainder**: `platformmath.h:792-818` — `p_remainder<T>` for
  FLOAT16/FLOAT32/DOUBLE calls libm's `remainderf`/`remainder` directly.
  `p_remainder<T>`'s generic fallback (`platformmath.h:820-858`) documents
  and implements the DIV-based, ties-to-even algorithm for integral `T`
  (round-to-nearest quotient, the tie resolved by the truncated quotient's
  parity; magnitudes compared unsigned so `|MIN|` never overflows;
  `x mod 0 = x`, `x mod -1 = 0`, matching `p_fmod`'s own convention),
  falling back to `remainderf` for any other non-integral `T`.
- **Cyclic rotation**: `platformmath.h:1924-1938` —
  `sdRotateBits<T>(T value, T shift, bool left)` runs in `T`'s unsigned
  domain, masks `shift` to `bits(T)-1`, and returns `value` unchanged when
  the masked shift is `0` (the identity case, avoiding an undefined
  shift-by-`bits(T)`). `_rotate_left`/`_rotate_right` specializations
  (`platformmath.h:2120-2160`) call it for every integer width.

## Decision

### `ExprOp::REMAINDER`

A new primitive, distinct from `ExprOp::FMOD`. Its FLOAT meaning is IEEE-754
`remainder` (ties-to-even); its INTEGRAL meaning is DIV-based, also
ties-to-even (`p_remainder`'s own integral branch). Both are
registered as compositions in `KernelExprMath.cpp`:

- `buildMathTable()` (`KernelExprMath.cpp:70`) adds
  `put(ExprOp::REMAINDER, {"remainderf", "remainder", 2})` — the same libm
  symbol pair `p_remainder<float/double>` itself calls, so any lane that
  reaches this table entry through its own generic "every libm-backed
  `ExprOp` maps to a native call" loop gets an identical native call to the
  op it is standing in for, not merely a close approximation.
- `composeRemainderFloat` (`KernelExprMath.cpp:199-227`) builds IEEE
  remainder from two `ExprOp::FMOD` evaluations: `r = fmod(x, y)`, bumped by
  one `y`-step when `2|r| > |y|`, and on the exact tie (`2|r| == |y|`,
  Sterbenz-exact since it subtracts same-sign values within a factor of 2)
  resolved to the even quotient via `fmod(x, 2y)` vs `fmod(x, y)`. Wired as
  the FLOAT composition (`exprComposition()`, `KernelExprMath.cpp:284`).
- `composeRemainderIntegral` (`KernelExprMath.cpp`) builds the DIV-based,
  ties-to-even remainder from `ExprOp::DIV`-truncated `q` and
  `r = x - q*y`, moved by `|y|` toward the far side when `|r| > |y| - |r|`,
  or on the tie when `q` is odd. The magnitudes are compared negated
  (`-|r|` against `-(|y| - |r|)`), which every signed width holds, so
  `|MIN|` is never formed; for unsigned `T` the same graph reduces to
  native's `r > y - r` with the moved value `r - y` (mod `2^W`). A first
  draft tested `2|r| >= |y|` (ties away from zero, and `2|r|` wraps near
  the type's maximum); it disagreed with native on every tie with an even
  quotient (`remainder(4, 8)` is `4`, not `-4`). Wired as the INTEGRAL composition
  (`exprIntegralComposition()`, `KernelExprMath.cpp:292`), which — per
  `composedBody()`/`checkComposedExprLane()` — applies unconditionally to
  any lane threading `integral=true` through, independent of that lane's
  own `.compose()` opt-in for the FLOAT slot.

Per-lane coverage (all eleven lanes):

| Lane | Verdict | Reason |
|---|---|---|
| CPU-MLIR | native map | `CpuKernelExprLane.cpp:765-767`: generic loop maps every `exprMathFunction`-backed op (REMAINDER included) straight to the libm call via `kexprLibm` — the same `remainderf`/`remainder` native CPU itself calls. No edit needed. |
| NVRTC | native map | `NvrtcKernelExprLane.h:776`: identical generic-loop pattern (`nvLibm`). No edit needed. |
| PTX | native map | `PtxKernelExprLane.h:1891`: identical generic-loop pattern. No edit needed. |
| Triton | native map | `TritonKernelExprLane.cpp:619-626`: REMAINDER is libm-backed and not in the lane's `exact`/`integralIdentityMath` exclusion lists, so it falls into the generic loop mapping to `kexprLibdevice` (Triton's libdevice `__nv_remainderf`/`__nv_remainder`). No edit needed. |
| Vulkan | compose (unverified) | `VulkanOpLowerings.cpp:16228`: `lane.compose(ExprOp::REMAINDER)`, added this effort. Vulkan's own `ExprOp::FMOD` is `arith.RemFOp` (`VulkanOpLowerings.cpp:15960`), currently inexact (ticket #178, disk-space-blocked rebuild); REMAINDER composes from two FMOD evaluations and therefore inherits exactly that one already-tracked gap, no more. **Not built or run** — no local Vulkan SDK/compiler target on this machine. |
| OpenVINO | supply | `OpenVinoKernelExprLane.cpp:741`: added `ExprOp::REMAINDER` to the existing transcendental supply loop (alongside `ExprOp::FMOD`, already supplied there). Composing was not an option: FMOD itself is supplied (a native slot, not a reachable DSL statement) on this lane, and `legality()` rejects a supplied op wherever it is reached, composed sub-node included. |
| MLX | compose | `MlxKernelExprLane.cpp:672`: `.compose(ExprOp::REMAINDER)`, built from this lane's own exact `kexprFmod` mapping (`MlxKernelExprLane.cpp:663`). **Naming trap found and avoided**: MLX's native `mx::remainder` is, despite the name, floor/Python-modulo semantics (sign follows the divisor), not IEEE remainder — `kexprFmod`'s own comment documents routing around this to build a correct dividend-sign FMOD. Mapping `ExprOp::REMAINDER` directly to `mx::remainder` would have been a silent correctness bug; composing from the already-correct FMOD mapping avoids it entirely. |
| StableHLO (TPU) | reject | `StableHloKernelExprEmitter.cpp:803`: added to the existing FMOD-adjacent reject loop. `stablehlo.remainder` is not provably bit-exact against native and the lane's compute type is float-only (it also rejects BIT_*/SHL/SHR/MUL_HI/POSITION_WORD at the same line), so composing would expand into an already-rejected FMOD dependency; reject is the only truthful option today. Coordinator dispatch #187 is generalizing this lane to integral compute and will reconsider this bucket as a whole. |
| oneDNN Graph | supply | `OneDnnGraphKernelExprLane.cpp:1098` (after the existing `.supply(ExprOp::FMOD)` at line 1091): same reasoning as OpenVINO — FMOD is itself supplied here, so composing is unreachable. |
| ACL | supply | `AclKernelExprLane.cpp:911` (after `.supply(ExprOp::FMOD)` at line 904): same reasoning. |
| NNAPI | supply | `NnapiKernelExprLane.cpp:698` (after `.supply(ExprOp::FMOD)` at line 691): same reasoning. |

New KernelSpec rows (`KernelSpecOpTable.cpp`), covering `KDT_FLOAT_TYPES`:

- `scalar/Remainder` (`:2489-2491`, next to the pre-existing `scalar/FMod`
  at `:2483-2485`).
- `pairwise/FMod` and `pairwise/Remainder` (`:3142-3147`), registered
  directly through `legacyPairwiseRow` (mirroring `legacyScalarRow`)
  because, unlike every other `PAIRWISE_TRANSFORM` legacy op in that
  function, FMod and Remainder have no modern declarable row to alias onto.

**Broadcast legacy FMod/Remainder families: investigated, not applicable.**
`libnd4j` has no `BROADCAST_FMOD`/`BROADCAST_REMAINDER` (or similarly named)
declarable op, and `KernelSpecOpTable.cpp` registers no broadcast-specific
row for either functor — confirmed by searching both the op table and the
wider `libnd4j/include/ops/declarable` tree. The existing
`PAIRWISE_TRANSFORM` family (`FModOp`/`RemainderOp`, both
`BaseDynamicTransformOp`) is already the broadcastable family for these two
functors, the same way `cyclic_shift_bits`/`cyclic_rshift_bits` below are
themselves `BROADCASTABLE_OP_IMPL`; there is no second, distinct "broadcast"
op/row family to add.

### Cyclic bit rotation: `ExprOp::ROTL` / `ExprOp::ROTR`

Bit-exact against `sdRotateBits<T>` (`platformmath.h:1930-1938`). Both are
`exprOpIsIntegralOnly` (`KernelExpr.cpp:129-130`), so they exist only as the
INTEGRAL composition, never a FLOAT one:

- `composeRotl`/`composeRotr` (`KernelExprMath.cpp:241-266`) build rotation
  from `ExprOp::SHL`/`SHR`/`BIT_AND`/`BIT_OR`/`BIT_NOT`: `eff = n & (width-1)`,
  `comp = width - eff`, left part shifted by `eff` (ROTL) or `comp` (ROTR),
  right part shifted by the complement and masked in, OR'd together. The
  `eff == 0` boundary is correct by construction: `SHL`/`SHR`'s own
  saturating semantics collapse a shift-by-`width` to one well-defined
  saturated value on both sides, and the `lowMask` built from that same
  saturating call is `0` in that case, zeroing out whichever side would
  otherwise be wrong — matching `sdRotateBits`'s explicit `s == 0` early
  return.
- Wired as `exprIntegralComposition(ROTL/ROTR)`
  (`KernelExprMath.cpp:293-294`).

New KernelSpec rows (`KernelSpecOpTable.cpp:2089-2116`), one per declarable:

```cpp
require(integerExpressionRow("cyclic_shift_bits", BINARY, kBinaryTraits, 2)
            .body([](ExprGraph& g) { return g.binary(ExprOp::ROTL, g.input(0), g.input(1)); })
            .registerSpec(&err));
require(integerExpressionRow("cyclic_rshift_bits", BINARY, kBinaryTraits, 2)
            .body([](ExprGraph& g) { return g.binary(ExprOp::ROTR, g.input(0), g.input(1)); })
            .registerSpec(&err));
```

Per-lane coverage (all eleven lanes):

| Lane | Verdict | Reason |
|---|---|---|
| CPU-MLIR | automatic composition | Maps `BIT_AND`/`BIT_OR`/`BIT_XOR`/`BIT_NOT`/`SHL`/`SHR` (`CpuKernelExprLane.cpp:768-769`), so the unconditional INTEGRAL composition reaches those mapped sub-nodes directly. No edit needed. |
| NVRTC | automatic composition | Maps the same primitives. No edit needed. |
| PTX | automatic composition | Maps the same primitives. No edit needed. |
| Triton | automatic composition | Maps the same primitives (`TritonKernelExprLane.cpp:632-634`). No edit needed. |
| Vulkan | automatic composition (unverified) | Maps the same primitives. No DSL edit needed; a separate, pre-existing `VulkanKernelEmitterCatalog.cpp` "recipe" mechanism (`CYCLIC_SHIFT_LEFT`/`CYCLIC_SHIFT_RIGHT`, lines 2007-2018) already registers independent native coverage for both declarables through a different code path — discovered, not created by this effort; it coexists with the DSL-level composition as a second backing path. **Neither path was built or run** on this machine. |
| OpenVINO | automatic composition | Maps the same primitives. No edit needed. |
| MLX | automatic composition | Maps the same primitives. No edit needed. |
| StableHLO (TPU) | reject | `StableHloKernelExprEmitter.cpp:821`: added to the existing integral-only reject loop (`BIT_AND`/`SHL`/`SHR`/`MUL_HI`/`POSITION_WORD`, already rejected because this lane's compute type is float-only). Composing would only fail one level deeper, inside the already-rejected `BIT_AND`/`SHL`/`SHR` sub-nodes; rejecting ROTL/ROTR at the same point as their dependencies is the truthful statement of the same gap. Dispatch #187 generalizes this lane to integral compute and lifts this whole bucket at once. |
| oneDNN Graph | explicit supply (required) | `OneDnnGraphKernelExprLane.cpp:1128-1129`. This lane *supplies* rather than maps `BIT_AND`/`SHL`/`SHR` (`:1091` area), and `ExprLaneTable::legality()` treats a supplied op as illegal wherever reached, composed sub-node included — so the composition's expanded sub-nodes would fail admission. Explicitly supplying ROTL/ROTR runs the whole slot as a `NativeSlotRegion` dispatched to `cyclic_shift_bits`/`cyclic_rshift_bits` by the row's own name (the generic mechanism `NativeSlotRegion.h`/`KernelTemplates.h`'s `suppliedReach()` already provides for every other supplied op on this lane), which is both necessary and sufficient. |
| ACL | explicit supply (required) | `AclKernelExprLane.cpp:941-942`. Same reasoning as oneDNN Graph. |
| NNAPI | explicit supply (required) | `NnapiKernelExprLane.cpp:728-729`. Same reasoning as oneDNN Graph. |

### Why `.supply()`, not `.compose()`, on oneDNN Graph / ACL / NNAPI

This is the one place the otherwise-uniform "integral composition reaches
every lane automatically" story breaks, and it is a property of
`ExprLaneTable::legality()` (`KernelExprEmitter.h:307-325`), not a
per-op special case: legality is checked at the point an op is *reached*,
not only at the top of a slot. A lane that supplies `BIT_AND`/`SHL`/`SHR`
(rather than mapping them) has made those three illegal to reach anywhere,
including as expanded sub-nodes of someone else's composition. The fix is
therefore the same shape every time a lane supplies instead of maps a
composition's dependencies: supply the composite op too, and let the
existing `NativeSlotRegion` name-based dispatch mechanism route the whole
slot to the pre-existing native declarable.

## Tests

`platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/autodiff/samediff/`:

- `KernelExprLaneDtypeParityTest.java` — `IntOp.CYCLIC_SHIFT_LEFT`/
  `CYCLIC_SHIFT_RIGHT` (wrapping `SDBitwise.bitRotl`/`rightShiftCyclic`) and
  a dedicated, deliberately unclamped edge-count operand branch in
  `intOperand()` covering counts `0, 1, bits-1, bits, bits+1, -1` — every
  count is well-defined per `sdRotateBits<T>`'s own masking, unlike
  `SHIFT_LEFT`/`SHIFT_RIGHT`'s existing `[0, bits)` clamp (out-of-range
  ordinary shift is UB in C/CUDA/PTX).
- `LaneOp.java` — `FMOD_PAIRWISE`, `REMAINDER_PAIRWISE`, `SCALAR_REMAINDER`,
  constructing `FModOp`/`RemainderOp`/`ScalarRemainder` directly (these
  legacy ops have no modern `sd.math()` surface). Both of the above run
  against NVRTC/PTX via `LaneUnderTest.legacyHandListLanes()`.
- `TritonUnsignedIntegerRawBitParityTest.java` — a new "Test D2"
  (`RotateCase`/`rotateCases()`/`testRotateRows`) mirroring the existing
  shift-row test, driving `cyclic_shift_bits`/`cyclic_rshift_bits` through
  raw unsigned bit patterns across UBYTE/UINT16/UINT32/UINT64 with the same
  `{0, 1, bits-1, bits, bits+1, -1}` count sweep, against the file's
  existing native-CUDA/helpers-off oracle (`assertTritonMatchesNativeLong`).
  The count operand is built in x's own dtype (not INT32 like the ordinary
  shift test) because `cyclic_shift_bits`/`cyclic_rshift_bits` declare
  `setSameMode(true)`.

`IntegerRemainderExactTest.java` already covers native (non-DSP) integer
Remainder/FMod math exhaustively and was left unmodified; it does not
exercise the KernelExpr-compiled path, which is why the DSP-path coverage
above was added instead of extending it further.
