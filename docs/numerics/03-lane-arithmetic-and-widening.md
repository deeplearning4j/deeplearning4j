# Numerics developer reference: two-product materialization, lane arithmetic policy and compute widening

This file is detail for [ADR 0179](../../ADRs/0179%20-%20Numerics.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0147 | Native two-product materialization and lane arithmetic policy | Implemented in source. |
| ADR-0177 | Determinate-underflow widening on flushing devices | Accepted 2026-11-16 (user decision "option 3"; uncommitted). |
| ADR-0178 | Device-driven compute widening and exact wide-type emulation | Proposed (2026-11-16). |

## Native two-product materialization and lane arithmetic policy (ADR-0147)

**Former status:** Implemented in source; backend builds and runtime qualification still required. Extends ADR-0141.

For `a*b + c*d`, a fused multiply-add (FMA) may contract either product, and the two choices give different
bits. Ambiguous sums therefore get an explicit native primitive, and admission and emission share one
two-sided decision.

### Materialized sums (ADR-0147 decision 1)

- `sd_add_materialized` is the primitive: `add.rn` on CUDA, the association barrier on GCC 12+ host code,
  and volatile operand materialization on other host compilers.
- It is not a global compiler flag or a feature-disabling path.

### Marked sites and lane policy (ADR-0147 decisions 2 and 3)

- The ambiguous sums in `SXELogitsSmoother`, `MishDerivative`, `PreciseGELUDerivative`,
  `RationalTanhDerivative` and `rationaltanh_bp` are marked with `materializedSum` or `ExprNode.noContraction`.
  No backend substitutes its own tie-break. Also marked: `igamma_detail::continuedFraction` and eight of the
  ten optimizer-updater kinds (`addMaterialized`/`subMaterialized`).
- Each participating lane declares `NativeFmaPolicy`. CPU-MLIR Strict primitives and Triton's materialized
  matmul epilogue declare `SEPARATE`. CUDA lanes (NVRTC, PTX) and Vulkan's explicit GLFma lowering declare
  `CONTRACT_ONE_PRODUCT`. An omitted declaration declines.
- The shared field is `LaneTableTraits::fmaPolicy`. CPU-MLIR is migrated, Vulkan is proposed, and CUDA and
  Triton are not migrated.

### Admission and emission (ADR-0147 decision 4)

- Materialized sums emit their rounded ADD. Other single-product sums keep their FMA.
- An unannotated ambiguous sum in a contracting lane needs native authority. Emission throws rather than
  choosing a left or right tie.
- Admission recurses into `BOUNDED_LOOP` bodies (`checkComposedExprLane`). Before this, admission and build
  disagreed about loop-body nodes.

### Host contraction off (ADR-0147 update)

- Native host C and C++ compiles with `-ffp-contract=off` on every non-CUDA GNU or Clang build
  (`cmake/CompilerOptimizations.cmake`). Explicit `std::fma` calls and deliberately fused kernels are unaffected.
- CUDA keeps nvcc device contraction.
- Supersedes: the compilers' default contraction for native host code.

**Implementation state:** Implemented in source and syntax-checked only. Syntax checks do not establish
numerical parity.
**Open work:** After the CPU native build, run `KernelTwoProductFmaPolicyTest`, `KernelSpecLaneRowParityTest`,
`UpdaterScatterLaneParityTest` and `referenceLaneAgreesWithNative`, with real EMIT execution. Apply the
Vulkan `withFmaPolicy` change.
**Rejected alternatives:** Keep contraction in native host builds and declare them `CONTRACT_ONE_PRODUCT`.
That would tie native arithmetic to `SD_EXTENSION` and `-march`.

## Determinate-underflow widening on flushing devices (ADR-0177)

**Former status:** Accepted 2026-11-16 (user decision "option 3"; uncommitted). Vulkan implemented, Metal open.
Amended 2026-11-16: subnormals are uniform on every device.

A flushing device turns the `fused_gelu` sigmoid term (about 6.05e-39 for x below about -51.7) into zero, and
an infinite input into NaN where native gives -Inf. Accepting the declared flush admits NaN, and FLOAT64 for
every FLOAT32 operation costs about 1/64 throughput. Only operations that can produce a determinate subnormal
are widened.

### Range-walk widening (ADR-0177 decision)

- `widenDeterminateUnderflowGraph` (`KernelExprMath.cpp`) runs at the end of the MAP body-rewrite chain in
  `RowDispatchSelect.cpp`. It gates on `fp64`, no subnormal preservation and `conversionsPreserveSubnormals`,
  on the device that `row_dispatch::admissionDevice` resolves.
- A FLOAT32 node whose range excludes zero and reaches below the smallest normal is evaluated in DOUBLE and
  converted back to its own type per node. Bodies with `BOUNDED_LOOP`, `INPUT_GATHER` or `BITCAST` are unchanged.
- Supersedes: this as the Vulkan fix. `arithmeticPreservesSubnormals` is true on Vulkan, so the widening is off
  there. It is deleted if `fused_gelu` stays exact with the subnormal pass alone and no other `DeviceProfile`
  needs it.

### Division and square root (ADR-0177 related roots)

- `composeRoundedDivideInRangeIeee`: a divisor outside [2^-126, 2^126] divides by its significand. The result
  is the nearest of the corrected quotient and `q ± RN(φ·|q|)`. `LEAF_DIV` matches at FLOAT32 and DOUBLE on Vulkan.
- `SQRT_SEED` is a leaf with no rounding promise. `composeRoundedSqrt` composes `SQRT` over it (scaling, one
  Newton step, Tuckerman test). Lanes that round correctly map `SQRT` directly. `LEAF_SQRT` matches at FLOAT32.

### Subnormal arithmetic on Vulkan (ADR-0177 amendment)

- Rule: every FLOAT32 and FLOAT64 operation on a device that does not preserve subnormals returns native's
  IEEE result, gradual underflow included.
- `VulkanSubnormalArithmeticPass` (`VulkanSoftFloat64.cpp`) rewrites add, sub, mul, div, fma, sqrt and rsqrt
  into predicated integer soft arms. Arms never use native 64-bit integers, because NVIDIA 570.144 returns
  wrong high words for them.
- Neg, abs, copysign, compares, max, min and subnormal rounding are decided on bits.
  `arithmeticPreservesSubnormals` is true on Vulkan. The SPIR-V disk-cache ABI is v10.
- Known gap, left failing on purpose: GLSL.std.450 `exp2`, `log2` and `sin` still flush. ADR-0179 fixes them.

**Implementation state:** The widening and the division and square-root fixes are validated on Vulkan
(RTX 4090). The subnormal pass is syntax-verified; its Vulkan build is pending.
**Open work:** Build Vulkan; run the subnormal probes in `KernelPrimitiveConformance`, `KernelPrimitiveValueTest`
EDGE rows, `VulkanCastRoundingParityTest`, and `laneRowParity*` on `fused_gelu,fused_gelu_bp`. Decide the
widening's removal. Make GLSL `Fma` fused on every device. Fix the `fused_qk_norm_rope` rotation mismatch.
Metal is open: MLX-Metal flushes FLOAT32 and has no FLOAT64, and needs scaled FLOAT32 evaluation with
round-to-odd, measurable only on Apple hardware.
**Rejected alternatives:** Per-row body rewrites (they do not converge). Inlined soft arms (a FLOAT32 polygamma
kernel grew past 200k SPIR-V values).

## Device-driven compute widening and exact wide-type emulation (ADR-0178)

**Former status:** Proposed (2026-11-16); nothing implemented.

Type selection ignores the device; `dispatchDeviceRejection` declines rows the device cannot compute, even
when an exact wider type is held. Decision: widen to an exact held superset, and emulate DOUBLE and 64-bit
integers where none exists.

### Phase 1: storage carriers (data-only)
Where the device holds `holdableCarrierOf(storage)`, `unheldOperandSupply` keeps the operand on that
carrier. A UINT32 carrier on INT32 is exact only for movement and modular arithmetic.

### Phase 2: one device-driven compute selection (ADR-0178 Phase 2)
After the MAP chain in `RowDispatchSelect.cpp`, a device numeric resolution step runs `widenForDevice`,
then ADR-0177's `widenDeterminateUnderflowGraph`. Spell keys name device facts, never device identity. Use
the narrowest exact superset the device computes. Integer division is `trunc(a / b)`, exact for |a| < 2^24.
Bitwise ops, shifts and nodes outside ±2^24 keep the row unchanged.

### Phase 3: INT64/UINT64 as two 32-bit words (exact)
On a device with INT32 but no INT64, a 64-bit integer is a (hi, lo) INT32 pair. Results are bit-identical
to native INT64.

### Phase 4: DOUBLE without FP64 (ADR-0178 Phase 4)
Lanes accept DOUBLE and compute it exactly; declining is not an outcome. Double-float is not binary64 and
fails K2 (it cannot reproduce native DOUBLE results).

#### Option (a): soft-float binary64 (ADR-0178 Phase 4a)
Exact IEEE arithmetic on 32-bit integer words, round-to-nearest-even, with fdlibm transcendentals. Vulkan
without `shaderFloat64` uses `VulkanSoftFloat64.cpp`. oneDNN Graph supplies DOUBLE scope inside its
accepted segment.

**Implementation state:** Nothing implemented. NNAPI and ACL rows need an Android or ARM device.

**Open work:** Phase 2 touches `RowDispatchSelect.cpp`, `KernelExprMath.{h,cpp}` and `DeviceProfile.{h,cpp}`;
the pure refactor lands before `widenForDevice`.

**Rejected alternatives:** double-float as DOUBLE; a named no-binary64 gap, option (b), since declining is
not an outcome.
