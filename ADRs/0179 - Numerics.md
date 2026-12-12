# ADR 0179: Numerics - rounding, fold order, NaN policy and device widening

## Status

Mixed; each area below states its own. The 2026-11-25 ruling that admits floating SUM and PROD on every lane is the
current fold-order rule, and the NaN-first contract for max, min and argmax is accepted. Project-owned log2 and log10
are accepted. The correctly rounded leaves for the rest of the transcendental class are proposed, and device-driven
compute widening (ADR-0178) is proposed with nothing implemented.

This ADR states the idea, how it is implemented and the main decision of each area. The detail is in the developer
reference, [`docs/numerics/`](../docs/numerics/README.md). Consolidated 2026-12-11 from 7 former ADRs; the originals
are in git history (`git show "aafc8b26e8:ADRs/<original file name>"`).

## Context

Native and compiled lanes each call their own platform libm, so one transcendental gives different bits on each
backend. Floating SUM and PROD round differently in each fold order, and a lane that folded in its own order could not
take them, so its segment split at every reduction. Value and index max and min disagreed on NaN and on ties across
artifacts. For `a*b + c*d`, a fused multiply-add (FMA) may contract either product, and the two choices give different
bits. A flushing device turns small subnormal results into zero and an infinite input into NaN. Type selection ignores
the device, so rows the device cannot compute are declined even when an exact wider type is held.

## Decision: the idea

1. **Native is the oracle, and libm leaves are correctly rounded.** Each leaf is one Lane-templated composition shared
   by every lane. Parity is bit-exact, except for a vendor transcendental whose bound is declared centrally per lane,
   operation and dtype. (ADR-0179)
2. **log2 and log10 are one project-owned sequence.** Every artifact runs the same operations, with no fused
   multiply-add. The contract is faithful rounding, and correct rounding is not claimed for binary32. (ADR-0196)
3. **Floating SUM and PROD are admitted on every lane, in native's fold order.** A lane declines only when no kernel
   program exists, and a whole-space scan follows native's association. The library-order permission is removed.
   (ADR-0180)
4. **Max, min and argmax are NaN-first on every backend.** The first NaN wins and keeps its bits. Otherwise the strict
   maximum wins, ties keep the earlier element, and argmax follows value max. (ADR-0182)
5. **Ambiguous sums are materialized, and native host code is built without contraction.** `sd_add_materialized` fixes
   the rounding, and each lane declares how it treats FMA. (ADR-0147)
6. **Flushing devices must return IEEE results for determinate subnormals.** Only operations that can produce one are
   widened, and on Vulkan a soft-float pass gives gradual underflow. (ADR-0177)
7. **Device facts, not device identity, select the compute width.** The proposal widens to the narrowest exact held
   type and emulates DOUBLE where none exists. Declining a row is not an outcome. (ADR-0178)

## How it is implemented

| Piece | What it is | Where |
|---|---|---|
| Log2 and log10 sequence | `sd::math::sd_log2` and `sd_log10` over the logarithm composition | `libnd4j/include/math/LogarithmCompositions.h`, `libnd4j/include/math/KernelMathConstants.h` |
| Leaf compositions | Lane-templated libm leaves and the range-walk widening | `libnd4j/include/graph/kernelspec/KernelExprMath.h`, `libnd4j/include/graph/kernelspec/impl/KernelExprMath.cpp` |
| Declared bounds | ULP allowances per lane, operation and dtype, derived rather than authored | `libnd4j/include/graph/kernelspec/TranscendentalUlpBounds.h` |
| NaN-first comparators | `sd_nanFirstMaxReplaces`, `sd_nanFirstMinCombine` and related merge functions | `libnd4j/include/math/templatemath.h` |
| Fold-order tolerance | `kNotSignificantUlp` parity tolerance | `libnd4j/include/graph/kernelspec/NumericsPermission.h` |
| Device widening | `widenForDevice`, run after the MAP chain | `libnd4j/include/graph/kernelspec/impl/RowDispatchSelect.cpp`, `libnd4j/include/graph/kernelspec/DeviceProfile.h` |
| Vulkan soft float | Predicated integer arms for subnormal and FP64 arithmetic | `libnd4j/include/graph/vulkan/VulkanSoftFloat64.cpp` |
| Host contraction off | `-ffp-contract=off` on non-CUDA GNU and Clang builds | `libnd4j/cmake/CompilerOptimizations.cmake` |
| Parity tests | Lane row parity, FMA policy and Vulkan transcendental expansion | `KernelSpecLaneRowParityTest`, `KernelTwoProductFmaPolicyTest`, `VulkanF64MathExpansionTest` in `platform-tests` |

## The areas

### 1. Correctly rounded libm leaves and project-owned log2 and log10

Former ADRs: 0179, 0196. Detail: [01-libm-leaves.md](../docs/numerics/01-libm-leaves.md).

- ADR-0179 makes libm leaves correctly rounded on every backend. The host reference, `ReferenceLibmAuthority`
  (`libnd4j/include/graph/reference/ReferenceLibmAuthority.h`), evaluates the scalar for every artifact. CORE-MATH is
  a test oracle only. A 2026-11-18 ruling lets vendor-evaluated transcendentals differ from native by a declared bound.
- ADR-0196 replaces the host libm calls for log2 and log10 with one project-owned sequence that uses no FMA.
  ADR-0196 A1 proposes the same for tanh.

State: the source records ADR-0179 as design only at proposal; the host reference file is in the tree. Its vendor-ULP
declaration is recorded as implemented on 2026-11-18, checked without a build or test run. Phases P0 to P5 are not
recorded as done. ADR-0196 is accepted for log2 and log10
only, and the source does not state which members are merged. A1 is proposed.

### 2. Fold order and NaN-first max, min and argmax

Former ADRs: 0180, 0182. Detail: [02-fold-order-and-nan.md](../docs/numerics/02-fold-order-and-nan.md).

- ADR-0180 is superseded in part. The 2026-11-25 ruling admits floating SUM and PROD on every lane and removes the
  reassociated-folds permission. The original permission-gated library order is superseded.
- ADR-0182 makes max, min and argmax NaN-first everywhere. HALF, BFLOAT16 and FP8 return the type's canonical NaN.
  `token_sample` is a named exception: a NaN logit is never a candidate. Softmax-family stabilizers keep their mapping.

State: ADR-0180 is superseded in part. The source does not state whether the flush-to-zero decline of the original
design survives the ruling, and its outline items 3 to 5 were not built. ADR-0182 is accepted. The source does not
record how much is built, and the DSP CUDA benchmark sweep is open.

### 3. Two-product materialization, lane arithmetic policy and compute widening

Former ADRs: 0147, 0177, 0178. Detail: [03-lane-arithmetic-and-widening.md](../docs/numerics/03-lane-arithmetic-and-widening.md).

- ADR-0147 adds `sd_add_materialized` for ambiguous sums. Each participating lane declares its FMA policy, and an
  undeclared ambiguous sum in a contracting lane is refused at emission rather than given a tie-break.
- ADR-0177 widens a FLOAT32 node whose range reaches below the smallest normal to DOUBLE, per node, only where
  subnormals are not preserved. On Vulkan a soft-float pass returns native IEEE results.
- ADR-0178 proposes widening to an exact held type and emulating DOUBLE and 64-bit integers where none exists.

State: ADR-0147 is implemented in source and syntax-checked only, and syntax checks do not establish numerical parity.
CPU-MLIR is migrated to the shared FMA policy field, Vulkan is proposed, and CUDA and Triton are not migrated.
ADR-0177 is accepted. Its widening and division and square-root fixes are validated on Vulkan (RTX 4090). Its subnormal
pass is syntax-verified with the Vulkan build pending, and Metal is open. ADR-0178 is proposed, and nothing is
implemented.

## Related ADRs

ADR 0141 (KernelSpec and lowering) states the rule that native is the oracle and each lane matches it bit for bit
apart from centrally declared bounds. ADR 0166 covers the type system. ADR 0131 covers the native op contracts. ADR
0071 (Triton) and ADR 0110 (Vulkan) are the backend ADRs where device limits are legalized.

## Code citations

Source code cites the former ADRs by number and anchor, for example `ADR-0196 decision 5`. The headings that carry
those anchors are in the developer reference, and
[its index](../docs/numerics/README.md#legacy-anchor-index) lists every cited anchor with its file and heading.
