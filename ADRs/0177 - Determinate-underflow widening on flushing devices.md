# ADR 0177: Determinate-underflow widening on flushing devices

## Status

Accepted (2026-11-16, user decision "option 3"; working tree, not committed). Vulkan part implemented and syntax
checked on cpu/cuda/cuda-cudnn/tpu/vulkan/zluda-miopen. The c6a7a362-vkgb10 build left the rows unchanged because
the gate never saw the device (see Gate). With that fixed (vkgb11, proc-14924), `fused_gelu` (3 of 3 cells),
`sigmoid` (6 of 6), `silu` (2 of 2) and the integer `fused_gelu_bp` cells pass on Vulkan. The remaining five
`fused_gelu_bp` cells (FLOAT, HALF, BFLOAT16, LONG, BYTE) were a different root: the shared divide, not underflow
(see Related root below). With that fixed (vkgb13, proc-14929), all five pass, so `fused_gelu_bp` is 7 of 7 on Vulkan.
The Metal part (no FLOAT64) is designed below and open.

## Related root: division by a divisor outside [2^-126, 2^126]

`fused_gelu_bp`'s term `y / ((2 + e^y) + e^-y)` divides by sd_exp's cap e^88 ≈ 1.65e38 once |y| > ~87.3. Vulkan
bounds OpFDiv only for divisors in [2^-126, 2^126]. The RTX 4090 divides as `a * rcp(c)`, and rcp(1.65e38) is an
FLOAT32 subnormal the device flushes, so the quotient came out ±0, or NaN for inf * 0. Every failing element equalled
`dLdz * sig` exactly (proc-14927 operand detail). The DOUBLE-widened cone lost the quotient the same way, which points
to an f64 divide seeded from an f32 reciprocal. `composeRoundedDivideIeee` (`KernelExprIeeeMlir.h`) kept that
quotient, because its residual step skips a zero or non-finite first quotient.

The fix is one shared primitive and no row change. A finite nonzero divisor outside the range divides as its
significand. The divisor and the quotient are scaled by the same exact power-of-two factors, applied as two in-range
factors each, and it is still one division. FLOAT16 is unchanged. A quotient that is subnormal in the compute width
rounds twice. In `fused_gelu_bp` the quotient is at least 5.3e-37, a normal value, so this does not arise there.

A second root sits in the same primitive. The residual step `q0 + RN(r / c)` is not correctly rounded. The
correction rounds before it is added, so a quotient near a midpoint can lose the bit that breaks the tie. Once the
SQRT fix (below) made `LEAF_RSQRT`'s earlier element pass, its next mismatch exposed this. `rsqrt` is
`1 / storageRound(sqrt(x))`, and sqrt(1 - 2^-24) correctly rounds to 1 - 2^-24. Then 1 / (1 - 2^-24) =
1 + 2^-24 + 2^-48, which rounds up to 0x3f800001. A device q0 of 1.0 gives r = 2^-24, the correction rounds to exactly
2^-24, and 1 + 2^-24 ties to even, giving 0x3f800000.

`composeRoundedDivideInRangeIeee` now returns whichever of the corrected quotient and its two neighbours
q ± RN(φ·|q|) has the smallest exact residual |fma(-q, c, a)|. φ = 2^-p(1 + 2^(1-p)), and p is the type's precision.
A binary quotient is never exactly a midpoint, so the nearest of the three is unique and is RN(a / c), whatever the
device's own divide error. `LEAF_DIV` gained the (1, 1 - ulp/2) pairs at FLOAT32 and DOUBLE. Status: validated on
Vulkan (RTX 4090) in c6a7a362-vkgb16. `LEAF_DIV` and `LEAF_RSQRT` match at FLOAT32 and DOUBLE (K3). Every
divide-sensitive regression row passes `laneRowParity` at every dtype (K4): `rms_norm`, `layer_norm`, `softmax`,
`log_softmax`, `reduce_mean`, `fused_gelu`, `fused_gelu_bp`, `sigmoid` and `silu`. `VulkanCastRoundingParityTest`
passes 13 of 13.

## Related root: the square root is not correctly rounded

`rms_norm` and `fused_qk_norm_rope` FLOAT failed on Vulkan (15 of 64 `fused_qk_norm_rope` cells), with every
compiled value 2 ulp from native. The rows emit `expr=[input,scalar,const,sqrt,add,mul,div]`. `LEAF_SQRT` isolates
the cause at K3: GLSL.std.450 `Sqrt` is not correctly rounded. Vulkan's precision table takes it from
`1 / InverseSqrt`, and the RTX 4090 returns sqrt(5) = 0x400f1bbc where native's correctly rounded value is 0x400f1bbd.
The divide that follows doubles that 1 ulp.

The fix is shared and adds no row: a leaf `ExprOp::SQRT_SEED` (the lane's square root, with no rounding promise),
plus a composition of `SQRT` over it (`composeRoundedSqrt`, `KernelExprMath.cpp`). A lane that already rounds
correctly maps `SQRT` and composes `SQRT_SEED` back to `SQRT`. Vulkan (and Level Zero, which shares the SPIR-V
translations) composes `SQRT` and maps `SQRT_SEED` to `math::SqrtOp`. The composition goes through
`exprComposition`, so it reaches every program family (MAP, NORM, REDUCE). It does not go through the MAP-only
`kDeviceNumericRewrites`.

For x in (0, inf) the composition works as follows:
- It scales x by an exact even power of two into [2^-60, 2^60] (FLOAT32) or [2^-500, 2^500] (DOUBLE), so no
  intermediate is subnormal or overflows.
- It takes one Newton step s1 = s0 + fma(-s0, s0, m) / 2s0 from the seed s0. This brings s1 within one ulp of
  the correctly rounded root.
- It builds s1's neighbours as s1 ± RN(φ·s1), with φ = 2^-p(1 + 2^(1-p)) (Rump, Zimmermann, Boldo and Melquiond).
  The step is marked no-contraction.
- It selects between s1 and its neighbours with the Tuckerman test. RN(√m) is the upper neighbour when
  fma(s1, s1⁺, -m) < 0, and the lower one when fma(s1, s1⁻, -m) ≥ 0.

Zero, negative values, NaN and inf take the seed unchanged, which is already exact for those classes. The test
relies on `ExprOp::FMA` being fused on the lane. Whether Vulkan's GLSL `Fma` is fused on every device is a separate
question that affects SERIAL_FMA matmul as well, and it is to be fixed centrally, not here.

Status: validated on Vulkan (RTX 4090) in c6a7a362-vkgb15. `LEAF_SQRT` FLOAT32 matches (K3). `rms_norm` FLOAT
passes `laneRowParity` (K4). `fused_qk_norm_rope` FLOAT went from 15 to 6 mismatched elements, and all 6 are in its
rotation, which `fused_rope` and `rope` share; that is a separate open root. The program-primitive check stayed
clean (MISSING, EXTRA and UNDECLARED all 0).

## Context

`KernelSpecLaneRowParityTest#laneRowParity*` on Vulkan (RTX 4090, batch c6a7a362-vkgb9-delta2) failed 10 cases of
`fused_gelu` and `fused_gelu_bp` (FLOAT, HALF, BFLOAT16, and the bp integer-input rows):

- Native `sd_exp` clamps its argument to [-88, 88] (`math/templatemath.h:1285`), and the row bodies state that
  clamp (`sdExp = exp(clamp(x, -88, 88))`, `KernelExpr.cpp:1081`). For x below about -51.7, `fusedGeluSigmoid`
  (`1 / (1 + sdExp(-1.702 x))`, `KernelSpecOpTable.cpp:1084`) is `1 / (1 + e^88)` ≈ 6.05e-39, a FLOAT32 subnormal.
  Native keeps it; `x * sigmoid` is then a normal value (x = -88.07 gives -5.33e-37).
- The RTX 4090 reports `shaderDenormPreserveFloat32 = false` and `shaderDenormPreserveFloat64 = false`
  (`vulkaninfo`), so `FloatEnvironment::arithmeticPreservesSubnormals` is false (`VulkanDeviceContext.cpp:178`).
  The device flushes the sigmoid to zero, and the output becomes ±0. For an infinite input, `-inf * 0` is NaN
  where native gives -Inf.
- `DeviceProfile.h` admits a flushing device as a declared numeric property with a backward-error bound, but
  `KernelCatalogComparison` holds zero and subnormal results exact. The NaN case is not a magnitude deviation at all.
- `fused_gelu_bp`'s body (`KernelSpecOpTable.cpp:6001`) had already been rewritten locally for one flushed
  subexpression. The forward row and the sigmoid term were not covered. Per-row rewrites do not converge.

Options weighed with the user: (1) the comparator accepts the declared flush (rejected: it admits NaN poisoning),
(2) every FLOAT32 operation runs in FLOAT64 on a flushing device (rejected: about 1/64 throughput on every row),
(3) widen only the operations that can produce a determinate subnormal (chosen).

## Decision

One central rewrite, `widenDeterminateUnderflowGraph` (`kernelspec/impl/KernelExprMath.cpp`, declared in
`KernelExprMath.h`), applied at the end of the MAP body-rewrite chain in `RowDispatchSelect.cpp`, the same place
every other per-invocation body rewrite is resolved, never by a lane.

- **Gate.** The admitting device has `fp64`, does not preserve subnormal arithmetic, and converts FLOAT32 ↔ FLOAT64
  exactly (`conversionsPreserveSubnormals`, the MlirFloatWiden legalization). Today only Vulkan devices like the
  RTX 4090 meet it; CPU, CUDA and MLX-Metal (`fp64 = false`) do not. The admitting device is resolved as
  `row_dispatch::admissionDevice` resolves it (`RowDispatchTemplates.h`): the active `AdmissionDeviceScope`, else the
  slot's own `slot.device`. The thread-local alone does not work. `admitEager` (`EagerDispatch.cpp`) and
  `admittedProbeType` call `dispatchSlot` and so `describeMap` before they open the scope, so in vkgb10 the hook read
  `activeAdmissionDevice()` as null and never fired.
- **Range walk.** A closed interval per node: inputs and parameters span every value, constants are points, and a
  SELECT over an ordered compare against a known point restricts that operand on each arm, so the clamp yields
  exactly [-88, 88]. A step budget bounds the walk; an unfinished walk widens nothing.
- **Flag.** A FLOAT32-scoped arithmetic or transcendental node whose range excludes zero but reaches below
  FLOAT32's smallest normal. Exclusion of zero is what separates a determinate underflow (the clamped exponential,
  the sigmoid) from a product of unbounded inputs, which stays FLOAT32. That keeps this from becoming option (2).
- **Rewrite.** The flagged nodes and their whole downstream cone evaluate in DOUBLE, where these values are normal,
  so a FLOAT64 flush (below 2.2e-308) never touches them. Each widened node is converted back to its own scope type
  right after evaluation, which is native's per-node rounding: the result equals native's, not just a bound on it.
  Truth-valued operands stay as they are; roundings (STORAGE_ROUND, CONVERT) stay at their own scope.
  The round-back can itself produce an FLOAT32 subnormal (the sigmoid, 6.05e-39), and the next consumer extends it
  back to DOUBLE. Both conversions are exact on the gated devices: `conversionsPreserveSubnormals` is set there
  because `MlirFloatWiden.cpp`'s `f32-f64-subnormal-widen` pass rewrites the subnormal ExtF class and, through
  `addSubnormalResultNarrowPattern` (`MlirSubnormalNarrow.h`), the subnormal-result TruncF class from the operand
  bits. The gate's third condition is that dependency.
- **Refusals.** A body with a BOUNDED_LOOP or INPUT_GATHER, or a cone reaching an op with no DOUBLE meaning here
  (BITCAST, bitwise), keeps its program unchanged; the declared flush property then applies as before. Every
  widenable transcendental has a binary64 form on Vulkan: composed at the node's width (`VulkanLaneMetadata.h`),
  expanded by `VulkanF64Math.cpp`, or (TAN) `emitTan`'s tangent composition over those (`SpirvExprLane.h`).

## Consequences

- `fused_gelu` / `fused_gelu_bp` on Vulkan should match native (K4), including -Inf for an infinite input. Any other
  row whose body clamps an exponential into the subnormal range (softplus_bp, selu_bp, log_sigmoid_bp, sigmoid-based
  activations) is covered by the same rewrite without its own change.
- Cost is limited to the cone: for `fused_gelu`, the exponential, the `1 +`, the division and the final multiply.
  The cone starts at the clamped exponential itself (e^-88 = 6.05e-39 is below FLT_MIN), so every row whose body
  applies `sdExp` to an unbounded operand (sigmoid, swish, elu, softplus, selu, gelu variants) runs its exponential
  cone in DOUBLE on such a device, through the fdlibm-based f64 expansion (`VulkanF64Math.cpp`, within 1 ulp for
  exp). That throughput cost on Vulkan is the price of K4 on those rows, and it is not yet measured.
- The rewritten body is interned under its own spell key (`determinateUnderflow:<compute>`), so a non-flushing
  device's program is untouched.

## Metal (open)

MLX-Metal flushes FLOAT32 arithmetic and has no FLOAT64 (`DeviceClassFacts.cpp:185`, `:222`); its comment there
tracks the same `0 * inf = NaN` gap for `softplus_bp` / `selu_bp` / `log_sigmoid_bp`. The range walk finds the same
nodes, but they must be evaluated exactly in FLOAT32 by scaling: the flagged value times a power of two `2^S`
chosen from its range so it is normal, its native rounding onto the subnormal grid reproduced with round-to-odd
(an FMA residual as the sticky bit, then one rounding to the `2^(S-149)` grid), and each consumer carrying the
scale with a range-chosen operand order (or a SELECT between orders) so neither overflow nor a second underflow
occurs. This needs a scaled-arithmetic rule per consumer op and its own proofs, and it can only be measured on Apple
hardware, which this host does not have.

## Amendment 2026-11-16: subnormals are uniform on every device (accepted; arithmetic implemented, transcendentals via ADR-0179)

User decision: "keep them uniform; this is what the backend-specific lowering should handle". Every FLOAT32 and
FLOAT64 operation on a device that does not preserve subnormals must return native's IEEE result, gradual underflow
included, not only the determinate-underflow cones above. On the RTX 4090 (`denormPreserveMask = 1`: f16 only) an
eager `mul_scalar(x, 1.0)` with a subnormal x returns ±0 today, and no range walk can flag it (x is an input).

Design (from a read-only investigation; not implemented):

- **One guarded soft-IEEE pass in the Vulkan lowering** (`VulkanPipelineCache.cpp`, after the f16/f32 legalisation,
  before outlining). It is gated per width from the same device fact `VulkanDeviceContext.cpp` reads: f32 when
  `(denormPreserveMask & 2) == 0`, f64 when `fp64 && (denormPreserveMask & 4) == 0`. A gated device then reports
  `arithmeticPreservesSubnormals = true`, which turns the range-walk widening above off; it becomes redundant rather
  than a second mechanism.
- Each scalar `arith.{addf,subf,mulf,divf}` and `math.{fma,sqrt,rsqrt}` becomes `scf.if(predicate on operand bits)
  {soft arm} else {original op}`, yielding integer bits so no float select can flush. Predicates are integer tests
  on exponents. add/sub take the soft arm only when both operands are below 2^-101 in magnitude, because a larger
  operand makes the exact result zero or normal. mul/div/fma test the exponent sum or difference against the
  subnormal threshold, and sqrt tests for a subnormal operand.
- The soft arm reuses `VulkanSoftFloat64.cpp`'s unpack / mul / div / sqrt / fma with its `roundPack` at the operand
  width: one round-to-nearest-even including gradual underflow, independent of whether GLSL `Fma` is fused.
  Subnormal sums are exact. Scaling plus an error-free product is rejected, because it needs a fused FMA.
- Conversions already have their legs (`MlirFloatWiden`, `MlirHalfWiden`, `MlirSubnormalNarrow.h`). Comparisons stay
  bit-decided. floor/ceil/trunc/round of the tiny class are a constant by sign.
- The SPIR-V disk-cache version string is bumped with the pass (the cache key holds the masks only through the MLIR
  text).

Risks: FMA-bound K-loops (SERIAL_FMA) pay the predicate per step; devices without Int64 need the soft arms in i32
words; the f64 mask may be conservative on some drivers. Metal (no FLOAT64, no MLIR path here) stays open as above.

### Implementation (2026-11-16; syntax-verified, Vulkan build and validation pending)

- `VulkanSubnormalArithmeticPass` (`VulkanSoftFloat64.cpp`, declared in `VulkanOpLowerings.h`), added by
  `VulkanPipelineCache.cpp` after the BF16 software lowering and before the f32/f64 and f16/f32 conversion
  legalizations. Its width mask is `hardwareWidths & ~denormPreserveMask`, where hardwareWidths is f16 (with
  `fp16`), f32, and f64 (with `fp64`). Without `fp64` every f64 operation is already `VulkanSoftFloat64Pass`'s
  integer arithmetic, which never flushes.
- SoftF64's add/sub/mul/div/sqrt/rsqrt/fma take a result `Format`. The operands are extended to binary64 exactly
  and the one rounding (`roundPack`) goes straight to the operand's format. The specials (signed zero, infinity,
  NaN with payload) are encoded in that format, so a binary16/32 result is correctly rounded, never double-rounded.
  Binary64 callers are unchanged: the default format is binary64.
- Predicates, as integer tests on the operand bit patterns, with fraction width f and bias b:
  - add/sub: both magnitudes below exponent field f + 3, not both zero.
  - mul: any subnormal operand, or both normal with Ex + Ey < b + 2.
  - div: any subnormal operand, or both normal with Ex + b < Ey + 2.
  - fma: any subnormal operand, or x, y normal with Ex + Ey < b + 2f + 3.
  - sqrt/rsqrt: a subnormal operand.
  - The else branch is a clone of the original operation. The result crosses the `scf.if` as the integer pattern.
  - **Soft arms are module functions, not inlined (2026-11-22).** The then branch calls a private `func.func` that
    the module defines once per (operation, format) (`SoftArmFunctions`, `VulkanSoftFloat64.cpp`). Its arguments are
    the operands' patterns zero-extended to i64, and its result is the native-width pattern.
    - Why: an arm is about a hundred integer operations, and the guard that selects it is a few. Inlined at every
      operation, a FLOAT32 polygamma kernel (ten composed pow/log) grew past 200k SPIR-V values. That cost about 90 s
      of MLIR passes per module, and 9 modules per row-parity case. Native stack samples put all of the time in
      `mlirToSpirvFromCaps` (`LEFTOVER-TODO.md`, 2026-11-22).
    - How the functions reach the kernel: GPU outlining clones every symbol a kernel references into its
      `gpu.module`. Upstream GPUToSPIRV has no `func.func` pattern (only call and return), so
      `KernelCalleeToSpirvPass` (`SpirvModuleCompiler::addGpuToSpirvPasses`) runs first. It lowers each callee to
      `spirv.func` and each call to `spirv.FunctionCall`. Without Int64, the wide-integer legalization converts their
      signatures, calls and returns.
    - Results are unchanged, so the disk-cache ABI is not bumped.
  - **Arm arithmetic by width, never on a native 64-bit integer (2026-11-25, 2026-11-26).** NVIDIA 570.144 executes
    the arms' valid native-i64 SPIR-V wrongly in kernel context: a narrow-range i64 `OpISub` / `OpSelect` returns a
    garbage high word (INC-5aa1d237ab5e; avgpool2d_bp FLOAT 8/64, BF16 5/64 wrong). One arithmetic serves every
    device, with no device key:
    - binary64 arms run `SoftFloat64.h` on (low, high) 32-bit word pairs (`TypeLegalization::INT64_WORD_PAIR`), built
      in a scratch module and legalized there by `legalizeWideIntegers`.
    - binary32 / binary16 arms run `kernelspec/SoftFloat32.h`, the one definition for formats that fit a 32-bit word,
      on the operands' own patterns: `(i32, ...) -> i32`. The 24-bit significand product is one `arith.mului_extended`
      (SPIR-V `OpUMulExtended`), and no step needs a wider integer. The host self-check group `softFloat32`
      (`DeviceTypeLegalization.cpp`) holds it to native float bit for bit.
    - Why the 32-bit form: built on word pairs as binary64 extensions, the f32 arms grew 2.4x (2,380 to 5,728
      instructions for the five arms), and each call operand gained a 3-instruction word-pair packing. A device
      compiler inlines every call, so pnormpool2d_bp (1,553 calls) took 255-258 s to create its NVIDIA pipeline
      instead of 25 s (same input stem, HALF). The 32-bit arms remove both costs. Targets: the five f32 arms at most
      the pre-word-pair 2,380 instructions, the call sites back to their pre-word-pair size, and every
      pnormpool2d_bp dtype's cold pipeline compile at most 30 s on the RTX 4090.
    - One definition per format: `SoftFloat64.h`'s arithmetic (add, sub, mul, div, sqrt, rsqrt, fma) rounds into
      binary64 only. Its former `out` result format, and the helpers that encoded results in it (`signIn`, `infIn`,
      `nanIn`, `exactIn`, `rebias`), existed only for the binary32 / binary16 arms. They are deleted, together with
      the self-check's binary32-through-binary64 block, and the Vulkan word-pair arm builder rejects any format but
      binary64. A narrower format still reaches `SoftFloat64.h` for data movement and decisions only: `extend`,
      `narrow`, `compare` and `maxMin` at the format.
    - The self-check's binary16 / bfloat16 fma oracle is native: the exact binary64 product plus a TwoSum error
      term, rounded once into the format. It is independent of both soft floats.
    - The catalog-init cost is measured, not assumed. `DEVICE_TYPE_LEGALIZATION_SELF_CHECK_TIMING` reports the wall
      time of each arithmetic group of the once-per-process self-check (`softFloat32=<n>us`, `total=<n>us`).
- Unconditional bit rewrites:
  - neg/abs/copysign are integer operations on the sign bit.
  - Every `cmpf` and max/min of a flushing width is decided on bit patterns (`compare` / `maxMin` at the format).
  - floor/ceil/round/roundeven/trunc of a subnormal select a constant by sign and mode over the hardware result.
- The SPIR-V disk-cache ABI moves to v10, in lockstep with `SdxModelCompiler.VULKAN_SPIRV_CACHE_ABI`.
- **`arithmeticPreservesSubnormals` is true on Vulkan** (`VulkanDeviceContext.cpp`). Every float width is either
  hardware-preserving or covered by this pass, so the fact describes the lowered arithmetic. It no longer describes
  the hardware alone.
  - This turns `widenDeterminateUnderflowGraph` off on Vulkan.
  - The clamped-exponential cones (fused_gelu, sigmoid-based rows) underflow in a `divf` / `mulf`, which this pass
    makes exact, so they stay exact without the widening.
- **Known gap, deliberately left failing rather than masked: GLSL.std.450 transcendentals** (exp2, log2, sin, ...)
  still read and produce flushed subnormals.
  - Their subnormal EDGE rows fail on Vulkan.
  - They are fixed by ADR-0179's correctly-rounded shared compositions, which replace those instructions with the
    arithmetic this pass already makes exact.
  - No flag split or temporary admission hides them, because a temporary mechanism would outlive its reason.
- **Removal:** `determinateUnderflowGate` (`RowDispatchSelect.cpp:395`) is device-generic: it applies to fp64, plus
  flushing f32 arithmetic, plus exact conversions.
  - If the fused_gelu rows stay exact with only this pass, and no other `DeviceProfile` still satisfies the gate, the
    range-walk widening is deleted rather than left as a second mechanism.
  - If another device still reaches it, it stays, and this ADR names that device.

Validation: subnormal LEAF_ADD/MUL/DIV/FMA/SQRT probes in `KernelPrimitiveConformance` (its leaf tables exclude
subnormals today, `KernelPrimitiveConformance.cpp:138-141`); `KernelPrimitiveValueTest` EDGE rows bit-for-bit on
Vulkan; `VulkanCastRoundingParityTest`; and row parity narrowed to rows with subnormal operands.

## Validation

To run after the Vulkan build (nd4j-vulkan, method-level, no gate): `KernelSpecLaneRowParityTest#laneRowParity*`
narrowed to `fused_gelu,fused_gelu_bp`, every case passing with VERIFIED_TEST_COUNT > 0. CPU and CUDA need no new
run for correctness (the gate is false there), but their next builds compile the new code.
