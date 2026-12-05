# ADR 0196: Project-owned log2 and log10 in templatemath.h

## Status

- **Accepted (2026-11-25) for log2 and log10 only.** User ruling, verbatim: "log2/log10 belongs under templatemath.h".
  This is the first accepted slice of ADR-0179 (correctly rounded libm leaves, Proposed): the `ScalarLane` instantiation
  of one shared composition, for these two leaves.
- **Proposed:** the wider transcendental class (section "Proposed: the rest of the transcendental class") and the
  native-determinism list (section "Proposed: native-vs-native splits"). The user has not ruled on either.

Related:
- ADR-0179 (the CR-leaf design this implements for two leaves). Its 2026-11-18 amendment, "vendor-evaluated
  transcendentals under a declared ULP bound", no longer applies to LOG2/LOG10.
- ADR-0159 §3x (delegated-untested ACL rows).
- ADR-0184 d5 (ULP only for contractions).
- ADR-0182 (NaN-first).
- The 2026-11-25 ruling that removed every numerics permission.

## Context

Native log2 and log10 are not one function today, so native disagrees with itself:

- **Native log2:** `sd_log2` (`math/templatemath.h:402-406`) calls `p_log2` (`math/platformmath.h:1019-1058`).
  - `float` calls `log2f`. On the CPU that is glibc 2.35's, which is not correctly rounded. On CUDA it is libdevice's,
    a different algorithm.
  - `double` calls `log2`.
  - A generic `T` goes through `log2` in double.
  - Zero maps to `SD_EPSILON`, as `sd_log` does; `bool` maps to false.
  - The only native consumer is `ShannonEntropy`: `-sum(x * sd_log2(x))` (`ops/ops.h:2105-2111`).
- **Native log10:** there is no `sd_log10` and no `p_log10`. Native LOG10 exists only in the audio helpers, as raw libm
  calls in binary64:
  - CPU, `helpers/cpu/audio.cpp`: `std::log10` in `aWeighting_` (:771) and the log-mel step (:987); `std::log2` in
    chroma (:555).
  - CUDA, `helpers/cuda/audio.cu`: libdevice `::log10` in the log-mel kernel (:1214).
  - The mel-edge conversions (`audio.cpp:40`; `audio.cu:122-123, 658-659, 776-777, 1274-1275`) are host-double setup
    constants.
  - So CPU and CUDA native differ wherever glibc and libdevice differ.
- **Lanes each pick their own:**
  - Vulkan and Level Zero compose `composeLogarithmInBase` (`graph/kernelspec/KernelExprMath.h:1168-1227`).
    - f32: a double-float ln without fma.
    - f64: a double-double ln with fma.
    - Either way, times 1/ln b as hi + lo, rounded once.
    - Wired through `SpirvNumericPrimitives.h:461-479` and `VulkanF64Math.cpp`.
  - StableHLO multiplies `stablehlo.log` by the nearest 1/ln b, one rounding more than native
    (`StableHloKernelExprEmitter.cpp:1680-1700`).
  - MLX's GPU class calls `mx::log10` / `mx::log2` (`MlxKernelExprLane.cpp:801-804`).
  - The reference oracle calls raw libm (`ReferenceLibmAuthority.h:97-112`).
  - Each of these texts called the remaining last-bit difference a "reported difference", which no longer exists as a
    category.

No bound can make these agree: "native" is itself two answers. Exactness needs one algorithm that every artifact runs.

## Decision (Accepted: log2 and log10)

1. **One algorithm, owned by the project, in `templatemath.h`.**
   - Add `sd::math::sd_log2` and a new `sd::math::sd_log10` as `SD_HOST_DEVICE` functions. Their bodies are the
     `composeLogarithmInBase` op sequence instantiated over a scalar lane (ADR-0179 decision 1's `ScalarLane`):
     - binary32: `composeLogarithmDoubleFloat` (its tail polynomial a multiply then an add), the 12-bit-split
       product error, and one rounding;
     - binary64: `composeLogarithmReduction<64>` plus `composeLogarithmDoubleDouble`, whose exact residuals and the
       product error are Dekker's TwoProduct over a Veltkamp split (C = 2^27 + 1; exact for |a| ≤ 2^995 and a product of
       0 or of magnitude ≥ 2^-969, which the leaf's operands satisfy), and one rounding.
   - **No fused multiply-add anywhere (amendment P1 + P2, accepted 2026-11-25).** The sequence is IEEE add, subtract,
     multiply and divide plus bit operations only, so a device whose fma is unfused (Vulkan's `F32Ops::fma` is an add
     of a multiply) or absent runs the identical sequence. The cost against the earlier fma form is about 2^-39
     (binary32 tail) and 2^-68 (binary64), inside the error budget of decision 5.
   - The composition lives in `math/LogarithmCompositions.h` (namespace `sd::math::kernel`), included by both
     `platformmath.h` and `KernelExprMath.h`; `ScalarCompositionLane<32|64>` is its scalar lane (one IEEE word, CUDA
     `_rn` intrinsics on the device, plain operators on the host, no fma).
   - No `log2f`, `log10f`, `log2`, `log10` or libdevice call remains on the path.
   - The same source compiles for host and device. `-ffp-contract=off` and `--fmad=false`
     (`CompilerOptimizations.cmake`, `CudaConfiguration.cmake`) keep the operation sequence as written, so every IEEE
     artifact gets the same bits.
   - The constants (1/ln 10 and 1/ln 2 as hi + lo, the log reduction coefficients) live once, in
     `KernelMathConstants.h`, read by both `templatemath.h` and `KernelExprMath.h`.
2. **Policy stays above the leaf, as ADR-0179 keeps it.**
   - The raw leaf follows C99 Annex F, decided on the bits: NaN gives NaN; x < 0 (-inf included) gives NaN; ±0 gives
     -inf; +inf gives +inf; 1 gives +0 exactly.
   - `sd_log2` / `sd_log10` keep `sd_log`'s policy over the raw leaf: zero maps to the per-dtype substitute, and
     `bool` maps to false.
     - The substitute is INC-b676396d13bd's one typed `logZeroSubstitute<T>()`: `static_cast<float>(SD_EPSILON)` for
       `float`; the double `SD_EPSILON` for the binary64 overloads; for 16-bit floating `T`, whatever that incident
       lands.
     - The move changes ONLY the leaf. HALF/BF16/FP8 `log2(0)` keep today's bits, and a test pins them.
     - ShannonEntropy's results change only through the leaf's bits.
   - Callers that take the raw libm value today use OUR raw leaf (no zero policy), not `std::log10` / `::log10`, so
     their zero semantics (-inf) do not change and CPU audio equals CUDA audio. These are the audio data paths
     (`audio.cpp:555, 771, 987`; `audio.cu:1214`) and the reference oracle.
   - The oracle calling the same leaf loses its independence. That is acceptable only because the exhaustive binary32
     sweep against CORE-MATH (Validation) is the independent authority, and that test is mandatory.
   - No contraction may merge a multiply into an add anywhere on the path: `-ffp-contract=off` / `--fmad=false` stay
     in force, and a contraction canary in `logarithmTableSelfCheck` (decision 4, Validation) fails closed if a
     toolchain contracts anyway.
   - The mel-edge setup constants (host doubles that never touch tensor data) may keep `std::log10`. The implementation
     draft routes them through the raw leaf too, so no libm log10 is left in the native tree.
3. **Every dtype at native's own evaluation width; nothing narrows.**
   - `sd_log2<X, Z>` evaluates in `math_eval_t<X, Z>`, and `X == Z` evaluates in `X`. `p_log2` specializes only
     `float` and `double`.
   - So `float` takes the binary32 leaf and `double` the binary64 leaf.
   - Every other type (`float16`, `bfloat16`, the integers, and `FLOAT8` / `FLOAT8_E5M2`, which have no promotion rank
     so `math_eval_t` gives `Z`) takes the generic overload. It widens exactly to binary64, takes the binary64 leaf and
     converts once (`sd_cast`), as it does today.
   - No f16/bf16 specialization that evaluates in binary32 is added; that would narrow the compute
     (INC-b676396d13bd's guardrail).
   - `sd_log10` gets the same overload set.
   - **Live 16-bit evaluation is at FLOAT (ruling 2026-11-25).** The generic overload above has no caller at a 16-bit
     `X == Z`. The one native 16-bit / FP8 logarithm is ShannonEntropy's `sd_log2<X, InterType>` (`ops/ops.h:2106`)
     with `InterType = AggregateType<Z>::type`, which is `float` for `float16`, `bfloat16` and both FP8 types
     (`ops/op_types.h:222-240`): `math_eval_t<half, float>` is `float`, the binary32 leaf. The KernelSpec row computes
     at FLOAT too, so every lane is compared with the native op that computes the SAME row, at that row's compute
     type: FLOAT compute is the binary32 leaf, DOUBLE compute (a_weighting, mel, chroma: `.signature(doubleCompute)`)
     the binary64 leaf narrowed once (`sd_cast<double, T>` narrows through the float rounded to odd, one rounding).
   - FLOAT-then-narrow is not binary64-then-narrow at 16 bits (Validation: five HALF log10 codes). A future 16-bit
     log10 / log2 row whose contract is the binary64 value narrowed once declares DOUBLE compute.
4. **Every lane composes the same algorithm.**
   - `composeLogarithmInBase` stays the lane-generic form of the same sequence (Vulkan, Level Zero, Triton, NVRTC,
     PTX, CPU-MLIR through their lanes).
   - StableHLO drops `log·(1/ln b)` and composes it.
   - MLX's GPU class composes it instead of `mx::log10` / `mx::log2`.
   - `ReferenceLibmAuthority` calls the scalar raw leaf instead of `::log10f` / `::log2f`.
   - **Every lane states, in code, why nothing contracts (coordinator condition, 2026-11-25).**
     - Host (native CPU, the reference lane, the CPU-MLIR / Triton-CPU shims): `-ffp-contract=off` on GCC, Clang,
       AppleClang and the NDK (`CompilerOptimizations.cmake:60-61`), `--fmad=false` and `-Xcompiler=-ffp-contract=off`
       for CUDA host code (`CudaConfiguration.cmake:1349-1354`), MSVC `/fp:precise`, plus the canary.
     - NVRTC / PTX: generated `__device__` definitions (`graph/gpu/CudaLeafSource`) over `__fadd_rn` / `__fmul_rn` /
       `__dadd_rn` / ..., in the prelude, compiled with `--fmad=false`.
     - Vulkan / Level Zero: every float FAdd / FSub / FMul / FDiv decorated `NoContraction`
       (`decorateSpirvNoContraction`).
     - Triton GPU: composed in TTIR over `rnAdd` / `rnMul`, which on NVIDIA are the opaque `__nv_*_rn` externs; the
       lane's SEPARATE policy pins `AllowFPOpFusion=Strict`. AMD and Intel lack separately rounded arithmetic and
       decline; the CPU target calls the host shim. `emitLibdeviceMath` throws for LOG10/LOG2 on any GPU target.
     - MLX GPU: each primitive is its own lazy MLX op and kernel (no `mx::compile`, Metal built `-fno-fast-math`);
       a DOUBLE on a device without f64 throws. The CPU class calls the scalar leaf.
     - StableHLO: an unconditional `stablehlo.optimization_barrier` on every binary32 float result
       (`StableHloLane::separate` barriers only under `noContraction`, so it is not used); DOUBLE composes over the
       exact soft binary64 (ADR-0184), whose primitives are integer arithmetic.
   - `ExprMathFunction` names the project leaf (`sd_log10f` / `sd_log10` / `sd_log2f` / `sd_log2`), bound by
     `mlirHostRuntimeSymbols()` (which proves at first build that every row's names are bound) and by the generated
     device definitions, never by a vendor libm.
   - A lane that cannot express the sequence without contraction declines explicitly (OpenVINO, oneDNN Graph, NNAPI,
     ACL: each has only a natural log). No lane maps LOG2/LOG10 to a vendor function.
   - The `(evaluator, LOG10/LOG2)` entries in `TranscendentalUlpBounds.h` are removed; the bound is 0.
5. **Exactness contract: bit-identity everywhere, faithful rounding.**
   - Every artifact returns the bits of the one sequence. Disagreement between any two backends, native included, is
     a bug.
   - The user's ruling asks for one project-owned definition, not correct rounding. Today's native is not correctly
     rounded either: glibc `log2f` is about 0.75 ulp, and libdevice uses a different algorithm.
   - **binary32:** the claim is FAITHFUL rounding: error < 1 ulp for every input, so the result is one of the two
     binary32 values bracketing the exact logarithm. The exhaustive binary32 sweep (Validation) is the proof, and it
     has NOT run yet: its reference, the vendored CORE-MATH of ADR-0179 decision 4, is not in the tree (80b555f5
     vendors it, pinned, MIT, test-only, as the one reference shared with the tanh sweep). Until it runs, the claim
     rests on the sampled replay below and the 16-bit exhaustion (Validation).
     - It is not correctly rounded, and this was measured before implementation. Project script
       `log-inbase-f32-misround-sample` replays the sequence op for op in binary32 with the pinned tables, against
       the correctly rounded value (binary64 log, mpmath at 200 bits near midpoints), on 2^22 samples per set:
       - uniform positive bit patterns: about 1e-6 non-CR (log2 5, log10 4);
       - within 2^22 ulps of 1: about 1e-5 (41 for each base);
       - the ln hi + lo relative error peaks at 2^-33.4 to 2^-33.9.
     - The extrapolated count is about 2-3 thousand non-CR results per base over the 2^31 positive inputs. When the
       exhaustive sweep runs, it replaces that estimate with the exact count, recorded here, as a number and not a
       failure.
   - **binary64:** the double-double sequence, about 2^-58. It is bit-identical everywhere but not claimed CR, the
     same contract ADR-0179 decision 5 gives compositions.
   - **Ruling (2026-11-25).** The coordinator ruled the faithful single path (option D). The user confirmed it,
     verbatim: "Your choice makes sense. Proceed." Correct rounding for binary32 is declined for now.
   - **The path to correct rounding (a future option under ADR-0179; declined for now because it trades
     throughput).** This is ADR-0179 P1's Ziv shape applied to binary32. The single sequence remains on every
     artifact:
     - Fast path: this sequence. It needs no f64 and no fma.
     - Rounding test: accept when `fl(hi + (lo - eps)) == fl(hi + (lo + eps))`, with `eps` a proven bound on the fast
       path.
     - Slow path: the input widened exactly to binary64, then `composeLogarithmReduction<64>` and
       `composeLogarithmDoubleDouble`, times 1/ln b as a double-double, narrowed once by round-to-odd so nothing
       rounds twice. Devices without f64 run it through the existing soft-binary64 legalization (`SoftFloat64.h`).
     - Cost:
       - CPU and CUDA native branch per element, so the slow path is rare there.
       - Select-only lanes (Triton, MLIR vector) evaluate both paths for every element.
       - Consumer GPUs run FP64 at 1/64 rate.
     - For binary64, ADR-0179 P1's own plan (error at most 2^-68, a rounding test, a triple-double slow path) stays the
       path.

## Validation (Accepted part)

- **Exhaustive binary16, bfloat16, FLOAT8 and FLOAT8_E5M2:**
  - every code through native CPU, native CUDA and each lane;
  - bit-exact against each other;
  - also against the correctly rounded result of the widened value rounded once. Each code that differs is reported
    with its count (decision 5's faithful contract, not a failure); a code more than 1 ulp off fails.
- **binary32, exhaustive (2^32 inputs per base):**
  - **Status: not run.** The CORE-MATH reference is not vendored yet (80b555f5 owns it). None of the three sweeps
    below has a result, and nothing in this ADR or its tests claims one.
  - **CPU native:** multi-threaded host sweep against CORE-MATH's CR `log2f` / `log10f`, the test-only oracle of
    ADR-0179 decision 4 (never linked into the product). Fails on any result 1 ulp or more from the exact value (the faithfulness claim); reports the count of results that
    are not correctly rounded, which decision 5 records.
  - **CUDA native:** a device sweep in 2^24-element chunks, compared bit-for-bit with the CPU sweep's outputs. This
    is the CPU-native == CUDA-native proof.
  - **Lanes:** Vulkan, Level Zero and Triton sweep the same chunks through their lanes, bit-exact against native.
- **16-bit gate at the row's compute type.**
  - Offline exhaustion, project script `log-inbase-16bit-gate` (`.kompile/scripts/log-inbase-16bit-gate/script.py`):
    the binary32 leaf replayed op for op in numpy float32 for every positive finite code, rounded to the type, against
    the exact logarithm rounded once (mpmath resolves values near a midpoint). BF16, FP8 E4M3 and FP8 E5M2: 0 codes
    differ for either base; HALF log2: 0. HALF log10: five codes -- 0.2362060546875, 0.2490234375, 126.0625, 2976,
    11496 -- whose binary32 logarithm is exactly a HALF midpoint, a true double rounding that a correctly rounded
    binary32 leaf would hit as well. This is why the gate is at the row's compute type (decision 3).
  - The gate: platform-tests `ShannonEntropyExhaustiveCodeLaneParityTest`. Every HALF, BFLOAT16, FLOAT8 and
    FLOAT8_E5M2 code through `reduce_float/ShannonEntropy` over a unit axis on every lane, bit-exact against the
    native legacy reduction (the binary32 leaf at FLOAT compute); 0 codes may differ.
- **Contraction canary (fail-closed at catalog init):** `(1 + 2^-27)(1 - 2^-27) - 1` must be `+0` at binary64 and
  `(1 + 2^-13)(1 - 2^-13) - 1` must be `+0` at binary32, through `ScalarCompositionLane` with volatile operands; a
  contracting toolchain returns the nonzero product error instead.
- **binary64:**
  - a corpus of the Annex F specials, subnormals, the reduction boundaries (around 1, powers of two, the k
    transitions), the Lefèvre–Muller worst cases for log2/log10, and 2^24 pseudo-random patterns per binade class;
  - native CPU, native CUDA and every lane must agree bit-for-bit.
- **Tests:**
  - `platform-tests` on `nd4j-native` and `nd4j-cuda-12.9` (and `nd4j-vulkan` once built), with
    `-Dbackend.artifactId=` set per run;
  - `KernelPrimitiveConformanceTest`, `laneRowParity*` on the LOG10/LOG2-bearing rows;
  - a new exhaustive harness (opt-in, like ADR-0179 P0).
- **Performance, before and after:**
  - an `sd_log2` / `sd_log10` microbenchmark on CPU (float, double) and CUDA (a kernel over 2^24 elements);
  - the ShannonEntropy reduction at 1M and 16M elements;
  - the audio log-mel pipeline.
  - The cost is unmeasured until then; ADR-0179 estimates 2-3x libm for F32. Neither ShannonEntropy nor the audio
    helpers is on an LLM decode path.

## Members (Accepted part)

- `math/LogarithmCompositions.h` (new): the composition, `ScalarCompositionLane`, `sd_log2_raw` / `sd_log10_raw`.
- `math/templatemath.h`: `sd_log2`, new `sd_log10`.
- `math/platformmath.h`: `p_log2`, new `p_log10`, whose libm calls are removed.
- `KernelMathConstants.h`: 1/ln 10 and 1/ln 2 as hi + lo, ln 2 hi/lo, the log tables (pinned hex).
- `graph/kernelspec/impl/KernelExprMath.cpp`: `logarithmTableSelfCheck` (tables plus the contraction canaries), and
  the LOG10/LOG2 `ExprMathFunction` rows (`sd_*`); `KernelSpecConsistency.cpp`'s `crossCheckLogarithmTables`.
- `ops/ops.h:2105-2111`: ShannonEntropy (unchanged source, new leaf); `KernelSpecBuiltinRegistration.h`'s
  `log2Equation` and the `KernelSpecOpTable.cpp` ShannonEntropy row.
- `helpers/cpu/audio.cpp:40, 555, 771, 987`.
- `helpers/cuda/audio.cu:41, 122-123, 318, 548, 658-659, 776-777, 1214, 1274-1275`.
- `graph/kernelspec/KernelExprMath.h`: the moved bodies, now using-declarations.
- `graph/cpu/MlirParallelRuntime.cpp`: the `sd_log*` host shims and the fail-closed symbol check.
- `graph/gpu/CudaLeafSource.h/.cpp` (new) and `NvrtcKernelExprLane.h`'s prelude (NVRTC and the PTX libm module).
- `graph/gpu/TritonKernelExprLane.cpp` (`TritonLogarithmLane`) and `TritonIRBuilder_internal.h`
  (`emitLibdeviceMath`'s guard).
- `graph/cpu/MlxKernelExprLane.cpp`: `kexprLogarithmInBase`, the `MlxTrigPrimitives` additions, and
  `literalInDtype`'s float64 fix.
- `graph/tpu/StableHloKernelExprEmitter.cpp`: `StableHloLogarithmLane`, `emitLogBase`,
  `stableHloDoubleLacksEvaluation`.
- `graph/kernelspec/SpirvNumericPrimitives.h:458-481` and `VulkanF64Math.cpp` (texts only).
- `graph/reference/ReferenceLibmAuthority.h:97-112`.
- `TranscendentalUlpBounds.h` (the LOG10/LOG2 rows) and their readers, applied after d2366c0b's 7da2cbda0f.
- Reject reasons: OpenVINO, oneDNN Graph, NNAPI, ACL lanes.
- Header-window change: `templatemath.h`, `platformmath.h` and `KernelExprMath.h` are headers. One native rebuild
  window per backend (ADR-0195).

## Tracked gaps (Accepted part)

- **Triton AMD / Intel.** They never admitted LOG10 / LOG2 (the former libm route required `lane.libdevice`, NVIDIA
  or CPU) and still decline, so no row changes status. Admitting them widens the lane's separately rounded
  arithmetic as a whole (SUM, PRODUCT, serial-K CONTRACT as well): the ocml.bc link step plus `__ocml_*_rte` calls
  for AMD, and a proof that Intel's ISA compiler never contracts a plain multiply and add. Held for AMD / Intel CI.
- **MLX float64 literals.** The `literalInDtype` fix is accepted on reading; its bit-exact test waits for an
  f64-capable GPU-class MLX device (MLX-CUDA) or macOS CI, the CPU class being unable to observe it.
- **MLX GPU** composition is unverified on Apple hardware, held for macOS CI.

## Proposed: the rest of the transcendental class

The user ruled on log2 and log10 only. For the rest of the class (exp, log, log1p, expm1, pow, tanh, sigmoid, softplus,
erf, sin/cos, the activations built on them, ...), ADR-0179's phases P1-P5 stay Proposed with its 2026-11-18 amendment
in force: a lane evaluating with its own library takes the bound declared once per (evaluator, op, dtype). Two items are
recorded as evidence for the decision.

- **ACL transcendentals: delegated, untested on ARM.**
  - User ruling, 2026-11-25: "delegate and leave arm compute untested for now... document it". The rows are recorded
    as DELEGATED-UNTESTED in ADR-0159 §3x (5679ff8e draft 6d340eb9ad).
  - Rows: ACL TANH, EXP, ELU, SIGMOID, SOFTPLUS, SILU, GELU_SIGMOID, SWISH, plus `acl_log`, `acl_pow`,
    `acl_softmax` / `acl_log_softmax` and `acl_lrn`.
  - They are evaluated by `ACL_NEON` with no declared bound. ARM CI prints
    `DELEGATED-UNTESTED ... max |native - vendor|` for each row. That measurement is the evidence this section waits
    on.
  - **Exit path:** an exhaustive binary32 ARM sweep per row. Its result either gives the row a declared bound under
    the 2026-11-18 amendment, or, if the user extends this ADR's rule to the class, a native fix-up / composition that
    makes the row exact.
- **What extending the rule would mean.** Each leaf becomes a `templatemath.h` scalar over the shared composition, as
  log2/log10 do here; every lane composes it; every vendor bound for that leaf goes to 0. The cost is ADR-0179's
  estimate (2-4x for F64, 2-3x for F32) on transcendental-heavy rows (softmax, gelu, silu), which LLM decode does
  exercise. It needs measurement before a decision.

## Proposed: native-vs-native splits

Three places where native itself gives different bits on CPU and CUDA, so no lane can be "bit-exact against native"
until native is one answer.

| Split | CPU native | CUDA native | Status |
|---|---|---|---|
| Single-array sort tie order | `std::stable_sort`: equal keys keep their original order | Plain bitonic / odd-even kernels break ties by current position, which scrambles ±0 and NaN payloads | Fix drafted: 90a44ca3-cuda-native-single-operand-sort (c95121f009) carries the original index through the plain kernels (header window). Test: `SortLengthsTest#sortIsStableForSignedZerosAndNaNPayloads*` on both backends |
| log2 / log10 | glibc `log2f` / `log2` / `std::log10` | libdevice | Accepted above: one `templatemath.h` algorithm |
| GEMM `beta·C` | `round(round(alpha·acc) + round(beta·C))` under `-ffp-contract=off` | `beta` passed into cuBLAS (`MmulHelper.cu:2015-2049, 2054-2106` `cublasGemmEx`; `:872` `cublasLtMatmul`): an epilogue with unspecified rounding that depends on the algorithm (`gemmAlgo`, `:2004`) | adc177f3 is recording it. Ruling (a): CUDA cells where cuBLAS computes `beta·C` are judged by the one shared `MatmulContractionBound` extended with a `beta·\|C\|` term (INC-6a8e precedent); CPU stays bit-exact. Option (b), native-deterministic CUDA (GEMM with beta = 0 into scratch, then a native-op `beta·C`, so CPU and CUDA agree), changes CUDA's defaults and performance: a USER decision |

The proposal is that native determinism (CPU native == CUDA native, bit for bit, wherever the operation is the
project's own rather than a vendor contraction) becomes a stated invariant. Every split found gets a row here, with its
fix or its ruled exception.

## Consequences

- LOG2/LOG10 return the same bits on every backend and artifact; any disagreement is a bug, and no bound covers it.
- The audio helpers and ShannonEntropy change in the last bit wherever the shared sequence and glibc or libdevice
  round differently. None of the three is correctly rounded for every input; the shared sequence is faithful.
- One rebuild window per backend for the header change.
- A first, measured instance of ADR-0179's design, so its cost and proof tooling exist before the user decides on the
  rest of the class.

## Amendment A1 (Proposed, 2026-11-25): tanh joins the project-owned leaves

Status: **Proposed.** The coordinator (30977528) accepted the direction. The native hunk waits for the user, who sees
the blast radius below, with the sweep's numbers, before any native code is applied. Order: this text, then the
binary32 sweep (a coordinator-scheduled cpu slot), then the user note, then the native, OpenVINO and JIT-lane code
drafts together. The rest of the class stays as "Proposed: the rest of the transcendental class" above describes it.

### Why tanh, now

- **Native disagrees with itself.**
  - `sd_tanh` (`math/templatemath.h:1658-1662`) evaluates `p_tanh` in `math_eval_t<X, Z>`.
  - `p_tanh` (`math/platformmath.h:1548-1590`) is the HOST LIBM: `tanhf` for `float`, `tanh` for `double`.
    `float16` and `bfloat16` are `tanhf` of the widened value, rounded once. A generic `T` is `tanh` in double.
  - On the CPU that is whatever glibc the host links. glibc 2.35 here uses the fdlibm `s_tanhf.c` structure. Newer
    glibc imports correctly rounded implementations (which version, for tanhf, is UNVERIFIED and is recorded by the
    sweep below). macOS and MSVC differ again.
  - On CUDA, the same `p_tanh` compiles to libdevice's `tanhf`, a different algorithm. So CPU native and CUDA native
    are already two answers: a fourth row for the native-vs-native table above.
- **A lane cannot be exact against a host-dependent native.**
  - OpenVINO maps TANH to the CPU plugin's JIT emitter, which is 1 ulp off in the interior. The 2026-11-25 census rows
    `tanh/FLOAT` (22/256 elements) and the rnn rows show it.
  - `tanh_bp` FLOAT then shows about 2.4k ulp at x = ±4.25 / ±4.75: `1 - t*t` cancels and amplifies the leaf's ulp.
    No leaf bound covers that, and a propagated bound is not declared (2026-11-25 ruling: no numerics permissions,
    and a row with a kernel spec runs). `1 - t*t` is exact once `t` is the same bits everywhere, so the fix is the
    leaf.

### Decision A1 (Proposed)

1. **The transcription already exists: `composeTanhScalar`** (`graph/kernelspec/impl/KernelExprMath.cpp:1715-1724`).
   It has the fdlibm `s_tanhf` / `s_tanh` structure:
   - NaN gives `x`, and |x| < 2^-55 gives `x`;
   - |x| >= 22 gives ±1;
   - |x| >= 1 gives `1 - 2/(expm1(2|x|) + 2)`, and |x| < 1 gives `-t/(t + 2)` with `t = expm1(-2|x|)`;
   - the sign is restored by a select.
   - Its one EXPM1 token expands to `composeExpm1Fdlibm` (`KernelExprMath.cpp:1471-1509`). That reaches only
     ADD/SUB/MUL/DIV/NEG/SELECT/CMP/FLOOR, with `pow2FromExponent` for 2^k and a `materializedSum` at the k == 0
     return. So it has no EXP, LOG or vendor leaf, and no fused multiply-add.
   - `sd_tanh` / `p_tanh` move onto it, instantiated over this ADR's `ScalarCompositionLane<32|64>` exactly as
     `sd_log2` / `sd_log10` are.
   - `float16` / `bfloat16` keep native's evaluation width (binary32, then one rounding), so nothing narrows.
     `double` takes the binary64 instantiation. The generic `T` keeps its binary64 path. This is decision 3's rule,
     unchanged.
2. **Every lane composes it.** No lane maps TANH to a vendor function or a libm name.
   - **OpenVINO:** composes it from opset Floor / Divide / Multiply / Add / Subtract / Select. The JIT Tanh leaves the
     lane. Its no-contraction proof is the lane's existing per-node NoContraction handling
     (`OpenVinoGraphBackend.cpp:764ff`), cited line by line in the code draft. If that handling cannot be proven for
     a plugin path, the code draft says so before it lands; it does not decline the row.
   - **CPU JIT lanes (CPU-MLIR, the Triton CPU target):** today they call `tanhf` by name (`ExprMathFunction`,
     `KernelExprMath.cpp:61`). They bind the project leaf (`sd_tanhf` / `sd_tanh`) through
     `mlirHostRuntimeSymbols()`, as LOG2/LOG10 do.
   - **Vulkan, Level Zero, Triton GPU, NVRTC / PTX, MLX, StableHLO:** the same no-contraction mechanisms decision 4
     lists for log2/log10 (NoContraction decorations, `rnAdd`/`rnMul` with `AllowFPOpFusion=Strict`, generated
     `__device__` definitions under `--fmad=false`, one MLX op per primitive, an unconditional
     `optimization_barrier`). Each lane's code draft cites its line.
   - **oneDNN Graph, ACL, NNAPI:** today they delegate TANH to the vendor. The code draft either composes it on the
     lane or records, with evidence, that the lane cannot express the sequence. The ACL rows stay governed by the
     DELEGATED-UNTESTED ruling until the user extends this amendment to them.
   - The `(evaluator, TANH)` entries in `TranscendentalUlpBounds.h` (`:206, :225, :253, :309-310`) go to 0 for every
     lane that composes it.
   - `ReferenceLibmAuthority` (`graph/reference/ReferenceLibmAuthority.h:113`) already calls `sd_tanh`, so it follows
     native. Its independence is replaced by the sweep below, as in decision 2.
3. **Exactness contract: decision 5's.** Bit-identity on every artifact, and FAITHFUL rounding (< 1 ulp), proven by the
   sweep. Correct rounding is not claimed.

### Validation A1

- **binary32, exhaustive (2^32 inputs).**
  - The reference is the one this ADR's log sweep uses: the vendored CORE-MATH of ADR-0179 decision 4
    (`ADRs/0179 - Correctly rounded libm leaves on every backend.md:50-53`, MIT, pinned commit, test-only, never
    linked into the product), here its CR `tanhf`.
  - It is vendored at `platform-tests/src/test/resources/core-math/` (pinned commit f83ac5e3, its MIT `LICENSE`, the
    binary32 `logf` / `log2f` / `log10f` / `tanhf` sources and `core_math_oracle.py`; draft
    80b555f5-vendor-core-math-pinned-f83ac5e3, test-only). It is the one shared reference for this ADR's log sweep
    and the A1 sweep. 80b555f5 owns it.
    - The sweep runs against it. glibc 2.35 is not CORE-MATH and is never the reference.
  - The sweep fails on any result >= 1 ulp from CORE-MATH. It reports two counts: the non-CR results, and the inputs
    where the transcription's bits differ from the host libm's `tanhf` (glibc 2.35 on this host). The second count
    is the CPU blast radius.
  - A CUDA chunked device sweep, compared bit for bit with the CPU sweep, gives the CUDA blast radius (libdevice
    `tanhf` against the transcription) and the CPU == CUDA proof.
- **16-bit types, exhaustive:** every HALF and BFLOAT16 code through native CPU, native CUDA and each lane, bit-exact
  with each other.
- **binary64:** the decision-5 corpus (specials, the 2^-55 / 1 / 22 branch boundaries, subnormals, the expm1 k
  transitions) plus pseudo-random patterns per binade. Native CPU, native CUDA and every lane agree bit for bit.
- **Tests:** the rows below on `nd4j-native` and `nd4j-cuda-12.9`, with `-Dbackend.artifactId=` per run, through
  `laneRowParity*` and `OpenVinoTranscendentalUlpMeasurementTest`'s TANH probe, whose maximum must then be 0.

### Blast radius A1: every native consumer of `sd_tanh` / `p_tanh`

Each of these changes bits exactly where the transcription and the host libm (CPU) or libdevice (CUDA) differ. The
sweep supplies the counts.

- **Elementwise ops (`ops/ops.h`):**
  - `Tanh` (:416);
  - `Mish` (:1068);
  - `GELU`, tanh form (:1087);
  - the GELU derivative (:1103);
  - `ScaledTanh` (:1162);
  - `RectifiedTanh` (:1167).
- **Derivatives:** `sd_tanhderivative` (`templatemath.h:443`); `tanh_bp` via `legacy_helper.cpp:167` (CPU) and
  `helpers/cuda/legacy/tanh.cu:38` (CUDA).
- **Recurrent cells:**
  - `sru` (`helpers/cpu/sru.cpp:271, 403`; `helpers/cuda/sru.cu:294, 459`);
  - `lstm` (`helpers/cpu/lstm.cpp:181`);
  - `gru`, `rnn` and `lstmLayer` through `sd_tanh` (`helpers/impl/gru.cpp:205`, `rnn.cpp:52`,
    `lstmLayer.cpp:350`);
  - `dynamic_rnn` / `static_rnn` through their cells.
- **Other helpers:**
  - MoE router soft-capping (`helpers/cpu/moe_routing.cpp:140`; `helpers/cuda/moe_routing.cu:195`);
  - `activation_mul`'s GELU-tanh gate (`helpers/cpu/activation_mul.cpp:212`; `helpers/cuda/activation_mul.cu:257`).
- **Raw libm `tanh` outside `p_tanh`.** These move to the shared leaf in the same code draft, so one source holds
  tanh and no libm or vendor tanh is left on a native tensor path:
  - `execution/megakernel/cuda/MegaKernelInterpreter.cu:76`: `tanhf(float(x))` becomes `sd::math::sd_tanh<float,
    float>` on the device (the `ScalarCompositionLane<32>` CUDA instantiation, `_rn` intrinsics, `--fmad=false`).
  - `helpers/MklVmlHelper.h:151-175` (`sd::vml::tanh`, float and double): **compose, not delegate.** The scalar
    fallback (`std::tanh`, :160 and :173) becomes `sd::math::sd_tanh`, the same pattern the file's `exp` fallback
    already follows (`sd_exp`, :130 and :143). The `vsTanh` / `vdTanh` branch (VML_HA, not bit-identical to the
    leaf) is removed with it rather than kept as a delegation needing a native fix-up. `sd::vml::tanh` has no
    caller in the tree (checked 2026-11-25: the only `sd::vml` consumer is
    `platform/mkldnn/onednnPrimitives.cpp:2302-2304`, which calls `transcendentalErrorFunction`). So no row loses a
    vendor path, and a future caller gets the shared leaf by construction. Should a VML tanh ever be wanted for
    speed, it comes back as a vendor delegation under the vendor-native fix-up precedent, as its own decision.
- **Not native, unchanged by this amendment:** the oneDNN eager `tanh` helper (`platform/mkldnn/tanh.cpp`) and the
  vendor delegations, which are under their own rows. Also `KernelExprMath.cpp:3764`, an interval-range estimate,
  not a tensor value.
- **Performance:** the CPU and CUDA `sd_tanh` microbenchmarks plus the lstmLayer / gru / GELU rows, before and after.
  tanh is hot on LLM paths (GELU-tanh, MoE soft-capping, the rnn cells), so the cost is measured before the user
  decides.
  - Once the code lands, the CUDA change from libdevice `tanhf` to the composition gets `/bench` at `--tokens 250` on
    a GELU-tanh model, with tok/s before and after recorded here.
  - The cost does not change the decision, but it is measured and recorded, not assumed.
