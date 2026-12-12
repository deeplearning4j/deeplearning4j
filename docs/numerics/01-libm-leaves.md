# Numerics developer reference: correctly rounded libm leaves and project-owned log2 and log10

This file is detail for [ADR 0179](../../ADRs/0179%20-%20Numerics.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0179 | Correctly rounded libm leaves on every backend | Proposed (2026-11-16). |
| ADR-0196 | Project-owned log2 and log10 in templatemath.h | Accepted (2026-11-25) for log2 and log10 only. |

## Correctly rounded libm leaves on every backend (ADR-0179)

**Former status:** Proposed (2026-11-16), design only. Amended 2026-11-18 by a user ruling.

Native and compiled lanes each call their own platform libm (glibc, libdevice, vendor ops), so results
differ by backend. The decision: libm leaves are correctly rounded (CR) on every backend, built from one
shared composition. Parity is bit-exact, except for declared vendor transcendentals.

### Leaf construction (Decisions 1-3)

Each CR leaf is a Lane-templated composition in `KernelExprMath.h`, instantiated for native by a new
`SD_HOST_DEVICE` `ScalarLane`. A lane that cannot express it composes over lower leaves or declines; it
never approximates silently with a vendor op. The shape is a double-double (F64) or float-float/F64 (F32)
fast path with a proven error bound and a rounding test, plus a rare error-free-transform path. No int128,
no hardware-specific instructions. F32 via F64 plus one rounding is admitted only where the bound is below
the worst-case midpoint distance, with ties broken by residual sign (round-to-odd). Fast paths need fused
FMA; otherwise the Dekker split is chosen by `DeviceProfile`.

### Oracle (ADR-0179 decision 4)

`ReferenceLibmAuthority` evaluates the CR scalar on the host for every artifact; the Vulkan device replay is
removed. CORE-MATH (MIT, pinned) is a test oracle only; MPFR goldens are generated offline. Neither is linked.

### Compositions and admission (Decisions 5-6)

lgamma, igamma, igammac, digamma and gamma keep their compositions with pinned operation order
(`sd_add_materialized`). They are bit-identical over CR leaves on every lane, but are not claimed CR. Leaf
ulp bounds go to 0; `FAST_EXP*` stays a separate approximate op.

### Vendor-evaluated transcendentals (ruling 2026-11-18)

Supersedes: "Vendor lanes must compose or decline libm leaves."

Transcendentals a lane evaluates with its own primitive may differ from native by a bound declared per
(lane, op, dtype) in `graph/kernelspec/TranscendentalUlpBounds.h`. `TranscendentalEvaluator` is `EXACT`
(default), `XLA_TPU`, `MLX_DEVICE`, `CUDA_LIBDEVICE` or `CUDA_FAST_INTRINSIC`. `declaredVendorLeaves`
derives the bounds; none are authored. `LEAF` rows are held to their bound, `GLUE` rows add a share. NaN,
infinity and signed zero are never inside a bound. Undeclared rows stay bit-exact. `CUDA_FAST_INTRINSIC`
gets no row-level allowance.

### Subnormals on flushing devices

No GLSL.std.450 Exp, Exp2, Log, Log2, Pow, Sin or Cos may remain in a CR leaf. Exponents are split on bits,
not with Frexp/Ldexp. Subnormal cells stay DEFECT until their leaf lands; there is no carve-out or widening.

### lgamma leaf (ruling T1, 2026-11-27)

One algorithm serves native and `composeLgammaCore`: an fdlibm 5.3 port for x > 0, and project data
(`KernelMathConstants.h`) for x < 0, not glibc's LGPL `lgamma_neg.c`. Max error is 1.07 ulp_DOUBLE for
x > 0 (was 5.2e15). The bound is 6 ulp_DOUBLE plus half an ulp_FLOAT.

### Absolute vendor error and oneDNN POW (rulings A and B, 2026-11-28)

oneDNN FLOAT32 LOG has absolute error near log = 0, declared as 2 relative plus 37 absolute
(`kOneDnnLogTableAbsUlp`, `ulpAbsAtUnit`); only absolute-scale folds (LOG_SOFTMAX, LOGSUMEXP) read it.
ONEDNN_ELTWISE POW uses the policy default. HALF and BFLOAT16 folds are held to the FLOAT32 figure, a known
over-admission.

**Implementation state:** Design only at proposal. The vendor-ULP declaration is recorded as implemented
2026-11-18, checked without a build or test run. The P0-P5 leaf phases are not recorded as done.

**Open work:** P0 `ScalarLane`, oracle swap, exhaustive F32 harness; P1 F64 log/exp to error at most 2^-68
(current double-double log is about 2^-58); P2 F32 log/exp; P3 sin/cos; P4 pow; P5 bounds to 0 and
`VulkanF64MathExpansionTest` tightened from 2 ulp to 0. Costs are unmeasured.

**Rejected alternatives:** mirroring glibc; a plain RN53->RN24 tie replay; replaying the lane's own primitive
as the oracle; linking CORE-MATH or MPFR; a subnormal carve-out.

## Project-owned log2 and log10 in templatemath.h (ADR-0196)

**Former status:** Accepted 2026-11-25 for log2 and log10 only, as the first slice of ADR-0179 (Proposed). The
rest of the transcendental class is Proposed.

Native `sd_log2` calls the host libm, and native log10 exists only as raw libm calls in the audio helpers. CPU
(glibc) and CUDA (libdevice) therefore disagree, and each lane composes its own logarithm. No tolerance can make
them agree. The decision is one project-owned algorithm, `sd::math::sd_log2` and `sd::math::sd_log10`, that every
artifact runs.

### Shared algorithm (decision 1)
- Both are `SD_HOST_DEVICE` over the `composeLogarithmInBase` sequence: `composeLogarithmDoubleFloat` for binary32;
  `composeLogarithmReduction<64>` and `composeLogarithmDoubleDouble` for binary64, with Dekker TwoProduct over a
  Veltkamp split (C = 2^27 + 1). Each ends in one rounding.
- Source: `math/LogarithmCompositions.h` (namespace `sd::math::kernel`), scalar lane `ScalarCompositionLane<32|64>`.
  No `log2f`, `log10f`, `log2`, `log10` or libdevice call remains on the path. Constants live in
  `KernelMathConstants.h`.

### No fused multiply-add (ADR-0196 P1)
- No fma anywhere (amendment P1 + P2, accepted 2026-11-25). The sequence uses only IEEE add, subtract, multiply,
  divide and bit operations, so a device with unfused or absent fma produces identical bits. Cost: about 2^-39
  (binary32) and 2^-68 (binary64). `-ffp-contract=off` and `--fmad=false` keep the operation order as written.

### Policy above the leaf (decision 2)
- The raw leaf follows C99 Annex F on the bits: NaN gives NaN; x < 0 (-inf included) gives NaN; ±0 gives -inf;
  +inf gives +inf; 1 gives +0.
- `sd_log2` / `sd_log10` keep `sd_log`'s zero policy: zero maps to `logZeroSubstitute<T>()`, and bool maps to
  false. HALF, BF16 and FP8 `log2(0)` bits are unchanged and pinned by a test.
- Raw-libm callers (`audio.cpp:555, 771, 987`; `audio.cu:1214`) and the reference oracle use the raw leaf. Their
  -inf zero semantics stay, and CPU audio equals CUDA audio.
- The `Log10` declarable op (alias `log10`; `generic/transforms/log10.cpp`, Java `org.nd4j.linalg.api.ops.custom.Log10`,
  `sd.math().log10`) is the raw leaf elementwise: binary64 evaluation narrowed once to the float type input and output
  share, with the raw leaf's zero semantics. Its KernelSpec row declares DOUBLE compute (decision 3). The audio
  composites state their log10 through it (`whisper_mel_spectrogram`'s RowGraph).
- No contraction may merge a multiply into an add. `logarithmTableSelfCheck` fails closed at catalog init if a
  toolchain contracts anyway.

### Evaluation width (decision 3)
- `sd_log2<X, Z>` evaluates in `math_eval_t<X, Z>`. `float` takes the binary32 leaf and `double` the binary64
  leaf. Every other type widens exactly to binary64, takes the binary64 leaf and converts once.
- No binary32 specialization for 16-bit types is added, because it would narrow compute.
- Live 16-bit evaluation is at FLOAT (ruling 2026-11-25). A future row whose contract is the binary64 value
  narrowed once declares DOUBLE compute.

### Lanes compose the same algorithm (decision 4)
- Vulkan, Level Zero, Triton, NVRTC/PTX, CPU-MLIR, StableHLO, MLX GPU and `ReferenceLibmAuthority` compose the
  sequence or call the scalar raw leaf. No lane maps LOG2/LOG10 to a vendor function.
- Each lane states its no-contraction mechanism in code. `ExprMathFunction` names `sd_log10f`, `sd_log10`,
  `sd_log2f` and `sd_log2`.
- OpenVINO, oneDNN Graph, NNAPI and ACL decline. The LOG10/LOG2 rows of `TranscendentalUlpBounds.h` go to 0.

### Exactness contract (ADR-0196 decision 5)
- Every artifact returns the bits of the one sequence. Any disagreement between backends, native included, is a
  bug.
- The contract is faithful rounding: binary32 error below 1 ulp, binary64 about 2^-58. Correct rounding is not
  claimed. The binary32 claim rests on the exhaustive sweep, which has not run.
- Sampled replay (2^22 samples per set) finds about 1e-6 non-correctly-rounded binary32 results for uniform
  positive inputs. The extrapolated count of 2-3 thousand per base is replaced by the exact count when the sweep
  runs.
- Ruling 2026-11-25 (option D, confirmed by the user): the faithful single path. Correct rounding for binary32 is
  declined because it trades throughput. A Ziv-style rounding test with a binary64 slow path is the future option.

### Validation (accepted part)
- Exhaustive HALF, BFLOAT16, FLOAT8 and FLOAT8_E5M2 codes are bit-exact across native CPU, native CUDA and every
  lane. `ShannonEntropyExhaustiveCodeLaneParityTest` allows 0 differing codes.
- Contraction canary: `(1 + 2^-27)(1 - 2^-27) - 1` must be +0 at binary64, and `(1 + 2^-13)(1 - 2^-13) - 1` must be
  +0 at binary32.
- The binary32 exhaustive sweep (2^32 inputs per base) against CORE-MATH has NOT run.

### Gaps and remaining class
- Triton AMD and Intel still decline LOG2/LOG10 and are held for AMD/Intel CI. MLX float64 literals await an
  f64-capable device or macOS CI.
- The rest of the transcendental class stays Proposed under ADR-0179 P1-P5. ACL transcendentals are
  DELEGATED-UNTESTED on ARM (ADR-0159 §3x).

### Amendment A1: tanh joins the project-owned leaves (ADR-0196 A1)
**Status:** Proposed. The user rules on the native hunk after seeing the sweep's numbers.
- `sd_tanh` and `p_tanh` call the host libm, which differs by platform. OpenVINO's JIT Tanh is 1 ulp off in the
  interior. `tanh_bp` reaches about 2.4k ulp at x = ±4.25 / ±4.75, because `1 - t*t` amplifies the leaf's error.
- Decision: both move onto `composeTanhScalar` (`graph/kernelspec/impl/KernelExprMath.cpp:1715-1724`, the fdlibm
  structure) over `ScalarCompositionLane<32|64>`. Every lane composes it. No lane maps TANH to a vendor function.
  The TANH rows of `TranscendentalUlpBounds.h` go to 0.
- Validation: exhaustive binary32 against CORE-MATH `tanhf`, reporting non-CR results and the CPU blast radius
  (inputs where the transcription differs from glibc). Performance is measured with `/bench` at `--tokens 250`
  on a GELU-tanh model.

**Implementation state:** The log2/log10 leaves are Accepted. The source does not state which members are merged.
A1 is Proposed.
**Open work:** binary32 sweeps (log and tanh); MLX float64 bit-exact test; Apple MLX verification; Triton
AMD/Intel; before and after performance.
**Rejected alternatives:** correct rounding for binary32 (throughput); fma-based composition (replaced); VML tanh
delegation (removed).
