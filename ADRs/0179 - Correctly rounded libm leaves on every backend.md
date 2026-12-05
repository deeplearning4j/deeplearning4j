# ADR 0179: Correctly rounded libm leaves on every backend

## Status

Proposed (2026-11-16). User decisions: libm compositions are correctly rounded (CR) on every backend through shared
compositions, never mirroring glibc ("b"); the reference oracle is CR too; for compositions built over the leaves
(lgamma, igamma, igammac, digamma, ...) the contract is bit-identity across lanes over CR leaves ("Yes, proceed").
Design only; nothing implemented. Evidence below is from a read-only investigation (2026-11-16) and static reading.

Amended 2026-11-18 (user ruling): parity against native is bit-exact EXCEPT the transcendentals a lane evaluates with
its target's own library, which may differ by a small ULP bound declared once per (evaluator, op, dtype). That
supersedes "Vendor lanes ... must compose or decline libm leaves" below. See "Vendor-evaluated transcendentals under a
declared ULP bound" at the end.

## Context

- Native `sd_*` -> `p_*` -> the platform libm: glibc on the host, libdevice on CUDA (`math/platformmath.h`:
  `p_exp` :567/:598, `p_pow` :637/:646, `p_log` :868-910, `p_sin`/`p_cos` :1327-1415). Contraction is off
  everywhere (`CompilerOptimizations.cmake:52-61`, `CudaConfiguration.cmake:1341 --fmad=false`). Policy sits above
  the leaf: `sd_exp` clamps to ±88 (`templatemath.h:1285-1296`); `sd_log` maps 0 to `SD_EPSILON`. CR applies to the
  RAW leaves (`ExprOp::LOG`/`EXP`, `KernelExprMath.cpp:54`); those policies stay as compositions over them.
- Compiled lanes each call their own platform's libm where a primitive exists ("libm choice mirrors the platform",
  ADR-0141:129): CPU-MLIR resolves glibc symbols (`MlirParallelRuntime.cpp:88`), Triton/NVRTC/PTX libdevice,
  OpenVINO/StableHLO/NNAPI/MLX vendor ops. Vulkan composes: F32 log/sin/cos/pow at "<1"/"~1 ulp"
  (`SpirvNumericPrimitives.h:394-444,630-640`), F64 fdlibm-class expansions (`VulkanF64Math.cpp`). F32 EXP replays
  glibc 2.35 `expf`'s RN53->RN24 double rounding (`KernelExprMath.cpp:1177-1188`): the opposite of CR.
- The oracle (`ReferenceLibmAuthority.h:96-153`) switches over native `sd_*`; on Vulkan it replays the lane's own
  primitive on the device (`ReferenceLibmAuthorityVulkan.cpp:72-99`), so the oracle is the lane under test.
  lgamma/digamma/igamma(c) call native scalars directly (`ReferenceKernelLane.cpp:1140-1169`).
- Symptom: Vulkan `KernelPrimitiveConformance` F64 lgamma/igamma/igammac mismatch by 1 ulp (oracle = glibc log,
  Vulkan = fdlibm-class log); CUDA shows the same igamma/igammac 1-ulp mismatches (ADR-0154:398).
- No CR library is in-tree. Error-free transforms exist only in the compiled DSL: twoSum/horner
  (`KernelExprMath.h:469-484`), double-double log (:931), Veltkamp/Dekker (`KernelExprMath.cpp:1138-1175`); CR
  div/sqrt (ADR-0177). Compositions are Lane-templated (`composeSinCos<W,Lane,Value>`, `KernelExprMath.h:646`).

## Decision

1. **One algorithm per leaf, one source.** Each CR leaf is a Lane-templated composition in `KernelExprMath.h`. A new
   `SD_HOST_DEVICE` `ScalarLane` instantiates the same template for native: `p_*` raw leaves call it on CPU and
   CUDA. CPU-MLIR registers the scalar symbols instead of glibc's; NVRTC/PTX include the header; Vulkan/Triton
   instantiate the template through their existing lanes. A lane that cannot express the algorithm composes over
   lower leaves or declines explicitly. It never silently approximates with a vendor op.
2. **Algorithm shape (Ziv).** A fast double-double (F64) or float-float/F64 (F32) evaluation with a proven error
   bound, a rounding test, and a rare slower triple-double path built only from error-free transforms. No int128 and
   no hardware-specific instructions. F32 via F64 plus one rounding is admitted only where the evaluation error bound
   is below the worst-case midpoint distance, with ties broken by the residual's sign (round-to-odd), never by a
   plain RN53->RN24. F16/BF16 leaves return a round-to-odd F32 and round once.
3. **Fused FMA is a precondition.** The fast paths use FMA-based error-free products. A lane whose FMA is not fused
   (GLSL `Fma` on some devices, ADR-0177:69) uses the Dekker split instead, chosen by `DeviceProfile`, not by row.
4. **Oracle.** `ReferenceLibmAuthority` evaluates the CR scalar on the host for every artifact. The Vulkan device
   replay of the lane's own primitive is removed from the oracle. A vendored CORE-MATH (MIT; pinned commit,
   per-file headers checked) is the independent test oracle only, never linked into the product. MPFR golden
   vectors are generated offline (LGPL, never linked).
5. **Compositions.** lgamma/igamma/igammac/digamma/gamma keep their compositions (`templatemath.h:1048-1076,
   1423-1451,1658`) with the operation order pinned (`sd_add_materialized`), so over CR leaves they are bit-identical
   on every lane. That is the contract for them; they are not claimed mathematically CR.
6. **Admission.** Leaf ulp bounds go to 0 (`KernelExprMath.cpp:2232,2255-2259,2302`); the 2-ulp tolerance for
   leaves is removed. `FAST_EXP*` (`KernelExprMath.h:342-358`) stays a separate, explicitly approximate op.

## Phases

- **P0:** `ScalarLane`, the oracle swap, and an opt-in exhaustive F32 harness (2^32 per leaf; GPU lanes in 2^24
  chunks). Land all `platformmath.h`/`templatemath.h` edits in one native rebuild window.
- **P1:** F64 log and exp. This fixes the three lgamma/igamma/igammac mismatches. It needs a fast path with error
  at most 2^-68; today's double-double log is about 2^-58, which is insufficient.
- **P2:** F32 log/exp. Drop the glibc tie replay and make a single RN24 with the tie broken by sign(lo).
- **P3:** sin/cos. Keep the Payne-Hanek/Cody-Waite reductions and replace the fdlibm kernels with double-double
  kernels.
- **P4:** pow: a double-double log x y, then exp with the tail, plus exact-result detection (Annex F cases,
  :1063-1067).
- **P5:** set the bounds to 0 and tighten `VulkanF64MathExpansionTest` from 2 ulp to 0. Derived leaves
  (tan, tanh, sinh, cosh, expm1, log1p, erf, atan) are a later campaign.

## Validation

- `KernelPrimitiveConformanceTest#primitiveConformanceReportHasNoMismatch` per backend, with LEAF_* tables gaining
  F64 worst-case and midpoint-neighbour operands (`KernelPrimitiveConformance.cpp:185-250`).
- Exhaustive F32 against CORE-MATH (opt-in), and F64 worst-case lists.
- `laneRowParity*` narrowed to the libm-bearing rows on every backend.
- Benchmarks (softmax, gelu, silu, LLM decode) before and after. The cost is estimated, unmeasured: F64 CR ~2-4x
  glibc, F32 ~2-3x libdevice.

## Consequences and risks

- Every backend returns the same bits for the leaves and their compositions; disagreement between a lane and the
  oracle is always a bug.
- Throughput of transcendental-heavy rows drops until measured and optimized.
- Vendor lanes (OpenVINO, StableHLO, NNAPI, MLX, oneDNN Graph) must compose or decline libm leaves, or, by the
  2026-11-18 ruling, declare their evaluator and take the centrally declared bound (last section). A vendor mapping is
  never silent: undeclared, the lane is held to the bit-exact rule.
- Flush-to-zero devices: covered by the plan in "Subnormal operands and results on flushing devices" below.

## Subnormal operands and results on flushing devices (owner c6a7a362, 2026-11-16)

ADR-0177's `VulkanSubnormalArithmeticPass` makes every scalar add/sub/mul/div/fma/sqrt/rsqrt exact at a flushing
width, and decides compares, min/max, neg/abs/copysign and rounding on bits. What remains are the GLSL.std.450
instructions (Exp, Exp2, Log, Log2, Pow, Sin, Cos, Frexp, Ldexp, ...). They read and produce flushed subnormals, and
their subnormal EDGE rows (and row-parity cells such as a Vulkan pnorm with a subnormal |x|^p) are ledger DEFECTs
linked here, not exclusions. The plan:

1. **No GLSL.std.450 transcendental in a CR leaf.** Vulkan instantiates each leaf's `KernelExprMath.h` template
   through its own lane (Decision 1). Its float arithmetic is then only the ops the subnormal pass covers. Audit:
   the Vulkan lowering of every `p_*` leaf lists the SPIR-V ops it emits. Any `GLSL.std.450` Exp/Exp2/Log/Log2/Pow/
   Sin/Cos left in a leaf is a P0 defect for that leaf.
2. **Exponent split on bits, not Frexp/Ldexp.** Range reduction reads the exponent from the integer pattern. A
   subnormal operand is normalized with an integer count-leading-zeros on its fraction, so its exponent is
   e_min - lz. Scaling the result by 2^k (k may reach the subnormal range) is assembled on bits: a normal result
   sets the exponent field. A result below the normal range takes one exact rounding of the full-precision
   mantissa to the subnormal grid (the same `roundPack` at the format that `VulkanSoftFloat64` uses). It never
   uses a float multiply by 2^k, because that would double-round.
3. **pow (P4).** x^y = exp(y·log x) in double-double. Point 2 covers a subnormal x on input and a subnormal x^y on
   output. Annex F exact cases (:1063-1067) are decided on bits.
4. **Phasing.** Points 1-2 land with P0's `ScalarLane` (shared template). The exp/log/pow subnormal EDGE rows on
   Vulkan clear at P1/P2/P4 respectively. Each phase's Vulkan validation includes `KernelPrimitiveValueTest` EDGE
   rows with subnormal operands and results, bit-for-bit, on the flushing device (the RTX 4090 reports
   `shaderDenormPreserveFloat32 = false`).
5. **No interim mechanism.** Until a leaf lands, its subnormal cells stay DEFECT. There is no admission carve-out,
   flag split or widening to hide them (ADR-0177 amendment, user decision 2026-11-16).

## Vendor-evaluated transcendentals under a declared ULP bound (user ruling 2026-11-18, owner h-transcendental-ulp)

The ruling: parity against native is bit-exact, EXCEPT the transcendentals (exp, log, expm1, log1p, sqrt where
vendor-rounded, tanh, sin, cos, tan, asin..atanh, atan2, pow, erf/erfc, and the sigmoid family built on them) that a
lane evaluates with its target's own primitive, which may differ by a small ULP bound declared per (lane, op, dtype).
No per-test epsilon; one central declaration consumed by every parity test and by the census. The rows stay
compositions over primitives (ADR-0184): a lane maps EXP (and the rest) to its vendor primitive under the declared
bound. There is no op re-implementation and no op-name dispatch, and admission remains the build.

1. **One declaration.** `graph/kernelspec/TranscendentalUlpBounds.h`. `TranscendentalEvaluator` names who evaluates a
   lane's primitives: `EXACT` (the default: a libm leaf bit-equal to native's, or a shared composition replaying it),
   `XLA_TPU`, `MLX_DEVICE`, `CUDA_LIBDEVICE`, `CUDA_FAST_INTRINSIC`. `declaredTranscendentalUlp(evaluator, op,
   outputType)` is the bound in ULP of the OUTPUT dtype, `transcendentalEvaluates(evaluator, op)` the ops that
   evaluator evaluates with its own primitive, `transcendentalOps()` the one list of the class (21 ops).
2. **A lane declares its evaluator in its table traits** (`LaneTableTraits::transcendentalEvaluator`,
   `withTranscendentalEvaluator`): StableHLO `XLA_TPU`; MLX `MLX_DEVICE` on a non-CPU mlx device and `EXACT` on its
   CPU class. A lane that declares nothing is `EXACT` and stays bit-exact.
3. **The row bound is derived, never authored.** `declaredVendorLeaves` (`ApproximateLeaves.cpp`) walks a row's
   ExprGraph for the primitives the lane evaluates with its own library, whether mapped directly or reached through a
   composition the lane takes. Each leaf's bound is scaled by the output-sensitivity walk the composed-leaf bound
   already uses. The catalog inventory prints `ENGINE_TRANSCENDENTAL_EVALUATOR <engine> <evaluator>`,
   `TRANSCENDENTAL_ULP <evaluator> <op> <dtype> <ulp> <ulpPerAbsInput> <source>` and
   `CONTRACT_ROW_VENDOR_ULP <row> <engine> <dtype> <bound> <LEAF|GLUE>` (`LEAF`: the row is the vendor primitive; `GLUE`:
   arithmetic or a composition surrounds it). A row that depends on no declared transcendental on the lane has no
   line. `LeafEnvelope.cpp` reads the same leaves, so the envelope radius is the same declaration. These lines are
   additive to `CONTRACT_ROW_ULP` (ADR-0141, "Bounded-numerics admission", the composed-leaf share): the two shares sum.
4. **One comparator.** Java `TranscendentalUlp` reads the lines and measures distance on the output dtype's own value
   lattice (HALF, BFLOAT16, FLOAT, DOUBLE; subnormals on their lattice). `KernelCatalogComparison` routes by shape: a
   `LEAF` row is held to its bound on the lattice, a `GLUE` row adds its share to the flat bound and the leaf envelope.
   A NaN, an infinity and a signed zero are never inside any bound, and a flush to zero is a signed-zero mismatch.
   A row without a line is `assertRawBitExact`, unchanged.

Declared bounds (ULP of the output dtype). Every entry is an unmeasured default except the documented vendor figures named in the evidence note.

| evaluator | ops it evaluates with its own primitive | FLOAT / DOUBLE | HALF / BFLOAT16 | source |
|---|---|---|---|---|
| `XLA_TPU` | exp, expm1, log, log1p, sqrt, tanh, sin, cos, tan, atan2, pow | 2 (FLOAT only: no f64 on PJRT) | 1 | numerics-policy-default |
| `MLX_DEVICE` | exp, expm1, log, log1p, sqrt, tanh, tan, asin, acos, atan, atan2, sinh, cosh, asinh, acosh, atanh, pow | 2 | 1 | numerics-policy-default |
| `CUDA_LIBDEVICE` | all 21 | per op, the larger of 2 and the documented maximum: FLOAT tan 4, atan2 3, sinh 3, asinh 3, acosh 4, atanh 3, erfc 4, pow 4, every other op 2; DOUBLE asinh 3, acosh 3, erfc 5, every other op 2 | 1 | `cuda-math-api-doc-<function>` where the documented maximum is at least 2, numerics-policy-default below it |
| `CUDA_FAST_INTRINSIC` | exp (FLOAT) | 2 + floor(1.173 * abs x) | 1 | CUDA C++ Programming Guide, intrinsic functions (`__expf`) |

- **Evidence.** Outside the CUDA figures below, no vendor ULP table is cited in the tree. The 2 and 1 are the thresholds `NumericsPermission.h` already
  states for a deviation that is not significant (`kNotSignificantUlpWide`, `kNotSignificantUlpNarrow`, the latter
  measured after rounding to storage). A narrow output is computed in FLOAT32 and rounded once, so a FLOAT32 deviation
  of a few ULP moves the stored value by at most one narrow ULP; the declared narrow figure is therefore 1, tighter
  than the 4 ULP a widened-compute default would allow. The parity comparators publish the largest observed distance
  beside the declared one, so a default is replaced by a measurement, never by a guess. The `__expf` figure and the
  `CUDA_LIBDEVICE` FLOAT / DOUBLE figures are documented (next bullet); every other entry is an unmeasured default.
- **CUDA_LIBDEVICE is per op.** NVIDIA documents a maximum ULP error for each libdevice function native CUDA calls (CUDA
  C++ Programming Guide 12.9.0, the toolkit libnd4j builds with, appendix "Mathematical Functions", "Standard
  Functions", the single- and double-precision "Maximum ULP Error" tables; the 13.5 guide states the same figures). A
  FLOAT / DOUBLE entry is the larger of the default and that maximum, so the table above lists the exceptions. The figure
  is a distance from the correctly rounded result, the vendor's maximum observed over extensive but not exhaustive
  testing, and it does not include a host libm's own error: the CUDA parity test measures against a correctly rounded
  reference. The narrow entry stays 1. A narrow output is the FLOAT32 result rounded once to storage, and two FLOAT32
  results k + h ULP apart round to storage values at most one narrow ULP apart while k + h < 2^(23 - p), p the
  significand bits (4096 for HALF, 32768 for BFLOAT16); the largest FLOAT figure is 4. `__expf`'s documented
  coefficient is 1.173, where the declaration carried 1.16. `TranscendentalUlpBounds.h` holds the per-function table and
  the argument.
- **Intrinsic class.** `CUDA_FAST_INTRINSIC` is argument-dependent. It has no row-level form: a lane that declares it
  gets no allowance, and the figure is read through `TranscendentalUlp.Declared#at` and `boundsAt` by a cross-artifact
  comparison that holds the argument (the FP8-KV attention softmax, host `expf` against CUDA `__expf`).
- **Cross-artifact.** Native CPU against native CUDA is the `CUDA_LIBDEVICE` row (libdevice against host libm) and the
  `CUDA_FAST_INTRINSIC` row above; both read the same declaration.
- **Relation to the CR decision.** Correctly rounded leaves remain the contract for native and for every lane that
  composes or calls the shared leaf: those lanes are `EXACT`, and P5's "bounds to 0" applies to them. The declared
  bound is not a tolerance on a leaf a lane composes. A lane that wants an allowance maps the primitive to its vendor
  library and declares the evaluator, in the open.
- **MLX GPU class.** Standalone EXP maps `mx::exp` and is IMPLEMENTED on the GPU class (the whole-slot native decline
  is gone). SIN and COS stay the lane's own handler. ERF and ERFC compose over the now vendor EXP, so their share is a
  via-composition vendor share; so is every other composed row whose body holds an EXP node (the lane's own comment
  names the sigmoid and gelu inner exp), which reaches the same mapped primitive instead of the Cody-Waite composition
  it used under the whole-slot declaration. A result below 2^-126 that the device flushes to zero stays a mismatch (ADR-0141, "Bounded-numerics
  admission", item 5, with its 2026-11-18 update): the bound is a small ULP distance on the output lattice, and a
  flush is not one.
- **Not covered.** FLOAT64 on `XLA_TPU` declares no bound. A lane that legalizes a DOUBLE node to a narrower compute
  type deviates by that legalization, which is a numerics fact of its own and not a vendor ULP.
- **Status.** Implemented 2026-11-18 without a build or a test run: the syntax checks, the worker gate and the
  single-source audit are the evidence. Tests: `TranscendentalUlpBoundsTest` (comparator and declaration),
  `TranscendentalLaneUlpParityTest` (MLX and cpu_mlir against native on nd4j-native), the StableHLO cases of
  `TpuStableHloBitExactTest`, and `LeafEnvelopeBoundTest` (decline set follows the declared vendor share).

## lgamma leaf (INC-f0fdb2a808ad, ruling T1, 2026-11-27)

Item 5 pins the compositions' operation order; it does not make the algorithm accurate. `sd_lgamma` was
log|Cody Gamma(x)| on (0, 12), Stirling from 12, and the reflection with lgamma(1 - x). Against mpmath it was up to
~5e15 ulp off next to the zeros 1 and 2 (the log of a Gamma that is 1 up to rounding), and up to 8e15 ulp next to
the negative zeros. The k10 lane parity did not see it, because native and the spec shared the leaf. One algorithm
now serves native (`templatemath.h`) and the composition (`KernelExprMath.cpp`, `composeLgammaCore`), with its data in
`KernelMathConstants.h`.

- **x > 0: fdlibm 5.3 `e_lgamma_r.c` 1.3.** The Sun notice is kept verbatim with the tables. The port has the same
  break points (the high-word tests become the doubles they bound) and the same three bodies below 2, the [2, 8)
  recurrence, the asymptotic series and the same Horner nesting. The one sum of two products is materialized
  (`sd_add_materialized` / `materializedSum`). On the host it is bit-identical to glibc's `lgamma` for x > 0;
  device parity is the CUDA round's claim.
- **x < 0: this project's own data.** glibc's `lgamma_neg.c` is LGPL and was neither ported nor paraphrased.
  - Below 2^-70 in magnitude: -log(-x). Elsewhere: the reflection log(pi / |x sin(pi x)|) - lgamma(-x), over
    `sinPiReduced`.
  - That reflection is within 2 ulp except near the zeros of lgamma and over some stretches of (-4, -2). There, 57
    pieces (39 centred on a zero, 18 between) carry Taylor expansions about their centre, derived from mpmath at
    50+ digits by the script `lgamma_negative_cover` (args `"2:21" 2.0 24 tables 3.0`). The pieces hold 648
    coefficients, degree at most 24.
  - A piece within 0.05 of its pole expands lgamma(x) + log|x - p| and subtracts log|(x - p) / (c - p)|. That term
    is log1p(d / (c - p)) while |d / (c - p)| <= 1/2, else log((x - p) / (c - p)) through the exact x - p:
    log1p(d / s) loses ~1e10 ulp one ulp from the pole.
  - From k = 17 on, the zero is within half an ulp of the integer. Those pieces centre on the integer, and the zero's
    offset is the centre's tail.
  - Native finds the piece by a compile-time binary search. The composition builds a select chain per field.
- **Accuracy**, max (mean) ulp_DOUBLE against mpmath:

  | sweep | before | after | glibc |
  |---|---|---|---|
  | (-5, 0) dyadic | 374.66 (4.35) | 2.29 (0.517) | 2.87 (0.597) |
  | (-5, 0) random | 1830 (4.06) | 3.13 (0.49) | 4.55 (0.565) |
  | (-22, -5) | 34.7 | 2.62 (0.535) | 1.71 |
  | (-30, -22) | 3.49 | 1.87 | 1.64 |
  | piece centres and edges | - | 2.44 | 3.66 |
  | 1 ulp from each pole -2..-21 | 288 | 2.25 (0.383) | 2.13 |
  | x > 0, every fdlibm range | up to 5.2e15 next to 1 and 2 | 1.07 | same bits |

  On the witness points, the worst result rounded to FLOAT is 0.498 ulp_FLOAT.
- **Witness.** `SpecialFunctionAccuracyTest#lgammaLeafDouble*` / `#lgammaLeafFloat*` embed 372 F64 and 143 F32
  mpmath goldens from the script `lgamma_leaf_goldens`. They cover every range, every zero to -22 with its ulp
  neighbours, both sides of each pole, the piece centres and edges, and the near-zero points. The bound was declared
  before any native run: 6 ulp_DOUBLE, plus half an ulp_FLOAT for FLOAT. The lgamma KernelSpec row's sample domain
  holds negative non-integers for k = 2..19, so every lane's cells evaluate the pieces, not only native.
- **Composition cost.** composeLgammaCore grows from 395 ExprGraph nodes to 2500. The F32 and F64 rows build the same
  graph; the count is independent of the lane, before any lane's own lowering.
  - The split: positive core 292, piece memberships 285 and their or-chain 56, field select chains 422, coefficient
    chains 1320, the piece evaluation 66, the reflection 38, poles/tiny/sign 21.
  - The select chains are the cost of the DSL having no constant table: `ExprGraph::c` neither deduplicates nor
    indexes.
  - igamma, igammac and betainc reach LGAMMA through the token and grow by the same amount per LGAMMA.
  - No lane caps nodes per slot. The segment caps (NNAPI `kMaxNnapiSegmentOps`, Triton `MAX_COMPILABLE_OPS` /
    `kMaxRangeOps`, `DeviceProfile.maxFusedOps`, island limits) count slots or graph ops, and one lgamma is one slot.
  - Per-lane compile cost and admission are measured, not assumed. A lane that hits a cap declines the row with a
    typed reason naming that cap.
- **Poisson.** PTRS sampling takes log(k!) through LGAMMA (`RandomGenerationContract.cpp`). A sampled value can change
  only where the new and old leaves straddle an accept boundary exactly.
- **digamma** (INC-19392576be92) is its own composition and does not depend on this leaf.
- **Open follow-up, not built.** A constant-table ExprOp: a per-row literal vector indexed by a computed integer,
  with a per-lane lowering. It would replace the ~1740 chain nodes by one table per field. It is a separate unit,
  needs a ruling, and goes to the coordinator as a design proposal.

## Absolute vendor error and oneDNN POW (coordinator 8cdd2974 rulings A and B, 2026-11-28)

- **The fact.** oneDNN 3.8.1's jit log (`log_compute_vector_fwd`) adds the biased exponent's `E * ln2f` to a table
  entry that stores `-127 ln2 - log(r_i)` as a float near -88, spaced 2^-17. Each entry keeps up to 2^-18 = 32 * 2^-23
  of absolute error through the cancellation, and `E * |ln2f - ln2|` adds up to 4.06 * 2^-23. Near log = 0 this is
  many ULP of the result, so no relative figure holds it. The log_softmax length=2 row of `OneDnnHelperParityTest`
  measured it: -3.160e-6 analytic at entry 9, +3.12e-6 observed.
- **The declaration.** `TranscendentalUlpBound` gains `ulpAbsAtUnit`, an absolute error in units of the dtype's ULP
  at magnitude 1. The relative `ulp` meaning is not overloaded. ONEDNN_ELTWISE LOG at FLOAT32 is 2 relative plus
  37 absolute (`kOneDnnLogTableAbsUlp`). The static bound is 36.07, and the witness
  `OneDnnHelperParityTest#logSoftmaxLogLeafCarriesTheInjectorTableAbsoluteError` prints the measurement
  (`ONEDNN_LOG_LEAF_ABS_MAX`). HALF and BFLOAT16 keep the narrow default, which absorbs it.
- **Who reads it.** Only a comparison on an absolute scale does: `delegationVendorUlpBound` under a LOG_SOFTMAX /
  LOGSUMEXP fold (M = 1 + |result| >= 1), so oneDNN log_softmax's `COVERAGE_DELEGATION_ULP` is 6 + 2 + 37 = 45. Every
  relative consumer reads `ulp` alone, under-counts, and fails loudly. The census prints it on a
  `TRANSCENDENTAL_ULP_ABS` line of its own, and `TranscendentalUlp.Declared#ulpAbsAtUnit` reads it.
- **oneDNN Graph lane.** The lane's LOG leaf (`kexprLogLeaf`) composes native's log at f32 compute. It was built
  because no tolerance covered this absolute error. Under the vendor-op ruling it is the next candidate to map to the
  vendor Log with this declaration. That needs the LEAF and GLUE lane comparisons to read `ulpAbsAtUnit` first.
- **POW.** ONEDNN_ELTWISE now evaluates POW at the policy default (`kTranscendentalSourceOneDnnPow`). `eltwise_pow`'s
  closed forms (beta -1, 0.5, 2) are correctly rounded, where glibc powf is within 0.82 ULP. The runtime-exponent
  oneDNN pow row declares `approximateTranscendental` under ONEDNN_ELTWISE. The beta = 0.5 value-class edges
  (sqrt(-0) = -0, sqrt(-inf) = NaN) are declared vendor edges (ruling C), not a ULP figure.
- **Known over-admission, unchanged.** `COVERAGE_DELEGATION_ULP` is one dtype-free figure computed at FLOAT32, and
  `assertVendorFoldMatchesNative` scales it by the output dtype's unit. A HALF or BFLOAT16 delegation fold is
  therefore held to the FLOAT32 figure in narrow units. This round does not change that, and it is reported.
