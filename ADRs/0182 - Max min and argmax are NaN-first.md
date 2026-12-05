# ADR 0182: Max, min and argmax are NaN-first

## Status

Accepted (2026-11-18; owner c6a7; incident INC-513fe7ccf87b). It records two user rulings of 2026-11-17, relayed
by the orchestrator:
- "INDEX max follows VALUE max: NaN propagates, framework-wide."
- Ruling fb2c4f44, "Yes to A": NaN-FIRST EVERYWHERE, chosen over NaN-skip everywhere after the user saw the skip
  evidence.

and one user ruling of 2026-11-18 (the token_sampler exception below).

It amends ADR-0174 (`:153`, `:176-177`) and the in-code contract text listed under "Amended text". It agrees with the
NaN rules ADR-0128 (`:141-142`, `:176`) and ADR-0132 (`:66`, `:151`, `:217-218`) already state. It does not change
ADR-0154's reduction identities or ADR-0180's fold-order policy: MAX, MIN and the index monoids stay not
association-sensitive. The rule below makes them exactly chunk-independent.

## Context

Value max/min and index max/min (argmax, argmin, IMax, IMin, ismax, mergemaxindex) disagreed about NaN and ties,
between each other and across artifacts and lanes:

- Value reductions Max / Min / AMax / AMin / NormMax were NaN-SKIPPING: the fold used `UPDATE_OP` =
  `sd_max(opOutput, old)` = `element > acc ? element : acc` (`op_macros_reduce.h`), so a NaN element never displaced
  the accumulator, and an all-NaN slice returned the identity (-inf / +inf / 0). The only chunk dependence was the
  `-0`/`+0` tie on CUDA (strided assignment, non-adjacent tree).
- HALF / BFLOAT16 reductions widen each element to `AggregateType<X>` = float. The widening canonicalizes NaN
  (`float16.h`, `bfloat16.h`, ADR-0154). Ruling 2026-11-18 (Option A): the max/min partial STAYS in InterType and
  native is unchanged, so a HALF/BFLOAT16 NaN result is the type's canonical NaN (see "HALF, BFLOAT16 and FP8").
- `sd_abs` was not a sign-bit clear on half and bfloat16 and had no FP8 specialization.
- `sd_mergeMaxWins` (`templatemath.h`) was fmax-style NaN SKIPPING. It is the single oracle of mergemax /
  mergemaxindex / mergemaxbp (`helpers/cpu/merge.cpp`, `helpers/cuda/merge.cu`) and of the `KernelSpecOpTable.cpp`
  rows.
- Index reductions skipped NaN and took ties to the lowest position, with the position passed in different spaces
  (logical C order versus buffer offset) by different loops.
- Vendor and lane folds (oneDNN, OpenVINO, ACL, NNAPI, MLX, cuDNN, MIOpen, vDSP) each had their own, mostly
  undeclared, NaN rule.
- Tests that assert NaN through `maxNumber()` / `minNumber()` were vacuous under skip and become live.

## Decision

### The rule

For max (min mirrors it with `<`) over the elements in logical C order:

1. The **first NaN wins** and keeps its exact bits (payload and sign) for FLOAT32 and FLOAT64. NaN is never
   canonicalized by the fold itself; HALF, BFLOAT16 and FP8 return the type's canonical NaN, the bits native returns
   today (ADR-0154).
2. Otherwise the result is the strict `>` maximum.
3. **Ties keep the earlier element** (lowest index). So `-0` vs `+0` follows the earlier element.
4. `{-inf}` gives index 0; all-NaN gives index 0 and the first NaN's bits.
5. Index max follows value max: argmax returns the position of the element value max returns.
6. The result is independent of chunking, thread count, block count and lane.

Integer and bool types are bit-identical to before: every integral and bool `sd_isnan` is `false`, so the
comparators reduce to strict `>` with the earlier element kept.

### HALF, BFLOAT16 and FP8: the canonical NaN (Option A)

The first NaN's exact bits are the result for FLOAT32 and FLOAT64. For HALF, BFLOAT16 and the FP8 types the result is
the type's canonical NaN, the same bits native returns today (ADR-0154), for reduce and segment max/min alike;
position and tie rules unchanged. Native accumulates HALF and BFLOAT16 in FLOAT, and the central conversions pin
every NaN, so native and every compiled lane agree and there is no divergence cell for this dtype class. The first
NaN's POSITION still wins at every dtype (the gradient routes to it). For HALF/BF16 the two NaNs of a row cannot be
told apart by bits, so value rows for those dtypes expect the canonical NaN (0x7FFF HALF, 0x7FC0 BFLOAT16, 0x7F FP8).

### One comparator

It is in `templatemath.h`, directly after the `sd_isnan` specializations. `sd_mergeMaxWins` keeps its signature and is
re-expressed on it. The NaN arms sit under `if constexpr (!std::is_integral<T>::value)`.

```cpp
template <typename T> bool sd_nanFirstMaxReplaces(T cur, T cand);   // !isnan(cur) && (isnan(cand) || cand > cur)
template <typename T> bool sd_nanFirstMinReplaces(T cur, T cand);   // same with <
template <typename T> T sd_nanFirstMaxCombine(T left, T right);     // ORDERED merge only, left = earlier range
template <typename T> T sd_nanFirstMinCombine(T left, T right);
template <typename T, typename I>
bool sd_nanFirstMaxIndexReplaces(T curV, I curI, T candV, I candI); // commutative and associative, carries position
template <typename T, typename I>
bool sd_nanFirstMinIndexReplaces(T curV, I curI, T candV, I candI);
```

### Merge contract

- **Partials of an UNORDERED site merge only through the index form** (`sd_nanFirstMax/MinIndexReplaces`), which is
  commutative and associative, so it is exact on CUDA multi-block, last-block-done and tree paths and on any arrival
  order. Atomics, unordered warp shuffles, multi-block and arrival-order merges carry the element index or chunk
  ordinal.
- **Value-only consumers** (reduce_max/min, window max, pooling forward, dilation2d) scan ascending with
  `sd_nanFirstMax/MinReplaces(cur, cand)`, `cand` later than `cur`.
- **`sd_nanFirstMax/MinCombine(left = earlier, right = later)`** is allowed only at a site proven ORDERED. It is
  associative but not commutative and carries no position.
- **A commutative value-only merge is a defect.** So is NaN canonicalization.
- The position every index-reduce loop passes is the **logical C-order position**, on CPU and CUDA, TAD and
  whole-array alike. Passing a buffer offset is a defect.

### mergemax family

`sd_mergeMaxWins` is `sd_nanFirstMaxReplaces(acc, operand)`. mergemax and mergemaxindex flip to the rule; mergemaxbp
routes the gradient to the index-rule winner (NaN first, then the lowest operand index). The KernelSpec rows are
`!ne(acc, acc) && (ne(op, op) || op > acc)`; every emitter keeps deriving from the spec. The all-NaN mergemaxindex
result is the FIRST operand's index (it was the last).

### Segment and scatter

segment_max/min and scatter_max/min follow the rule (ADR-0128:141-142 and ADR-0132:66/:151 already state it; the code
was the defect). The CPU keeps the first NaN row per output, the CUDA unordered sites carry the first-NaN ROW index
(64-bit atomicMin), and the KernelSpec owner-computes program folds the first NaN row. The gradient routes to the
first NaN row only (`selected`), never to every tie.

### Magnitude keys

AMax / AMin / IAMax / IAMin / argamax / argamin apply the same rule to the key `|x|`; `|NaN|` is NaN, so the first NaN
position wins and ties keep the lowest index. `sd_abs` is a bit operation: it clears the sign bit and keeps the
payload, so `|-0|` is `+0`. ADR-0154's canonicalization governs only the widening conversion itself.

### Quantize scales (user ruling, 2026-11-26)

The absolute maximum behind a quantize scale is NaN-first too, with no named exception: fp8_quantize (per token and
per group), kv_cache_quantize (INT8, FP8 E4M3/E5M2, INT4), dot_product_attention_v2's in-place quantised KV write and
fused_norm_quantize. There is one fold, `AbsMaxFold` (`helpers/abs_max_fold.h`), built on reduce::AMax's own order
(`storedMagnitude` + `positionalMagnitudeMaxReplaces`, an index-form merge), on the CPU scans and the CUDA thread
merges (`cuda/positional_reduce.cuh`); fused_norm_quantize calls reduce::AMax itself. A row holding a NaN therefore
has a NaN scale wherever the NaN sits, and its codes follow from it: the FP8 NaN code, 0 for INT8 (`sd_cast` converts
the scaled NaN saturating), the code-0 nibble for INT4. A NaN absolute maximum is not a zero row: the scale helpers
map only 0 to 1. The scale is derived by a division, so its NaN bits are the backend's arithmetic NaN (the CUDA
division returns the canonical NaN); the rule fixes WHICH rows are NaN, not the payload of a derived scale.

### FP8

`float8` is `float8_e4m3`: no infinity, NaN is `(x & 0x7F) == 0x7F`. `float8_e5m2`: infinity `(x & 0x7F) == 0x7C`, NaN
`(x & 0x7C) == 0x7C && (x & 0x03) != 0`. `sd_isnan` and `sd_isinf` have FP8 specializations that test the raw `data.x`
bits, since the float conversion canonicalizes NaN.

### Scope of the rule

There is one contract on every backend, artifact, lane and vendor delegation:
- VALUE max / min / amax / amin / norm_max: the first NaN wins, with its exact bits.
- INDEX argmax / argmin / IMax / IMin / IAMax / IAMin / argamax / argamin / IndexMax / IndexMin /
  `NDArray::argMax` / ismax / mergemaxindex: the first NaN's index wins.
- Otherwise strict compare; a tie keeps the lower index. Chunk-independent.
- The softmax / log_softmax / logsumexp / attention row max is an internal STABILIZER, not a max output: its
  NaN-to-minus-infinity candidate mapping stays, and a NaN element already makes its row NaN through its weight.

### Named exception: token_sample (user ruling, 2026-11-18)

`token_sample` is NOT NaN-first. For the token sampler a NaN logit is **never a candidate**:
- GREEDY already skipped NaN on every lane and keeps doing so.
- The SAMPLING path (temperature, top-k, top-p, multinomial) also treats a NaN logit as masked, so a partially-NaN row
  samples identically wherever its NaN sits and on every lane and chunking. A NaN reads as the dtype mask sentinel,
  byte-identical to a column the stage or the allow-mask clears (`tokenSampleMaskedRead`,
  `tokenSampleIsMasked`, the program's `tokenNanSentinelGraph` stage read).
- A row whose every column is NaN or masked keeps today's behaviour: the no-candidate id V, raised through
  `requireCandidate` (Vulkan throws).
- No signature change, no status output; HALF, BFLOAT16, FP8, FLOAT and DOUBLE stay admitted with the same NaN test.
- The pre-stage filters (penalties, min-p, typical-p, XTC) test the raw logit through `tokenSampleIsMasked`, so they
  leave a NaN column untouched and never qualify it; the filter programs read the staged logit as is.

The standalone greedy `tokenSampleDrawRow` and the other sampler contracts keep their own no-candidate terminals.

### Renormalization of an all-masked row (top_k_renorm, top_p_renorm)

`top_k_renorm` and `top_p_renorm` return probabilities, not a token id, so they take no `requireCandidate` terminal and
no NaN exception from the token_sample ruling: their softmax propagates NaN, as for every softmax (a NaN logit is no
sentinel; it counts as a candidate and makes its row NaN). This ADR was silent on the row with NO CANDIDATE: every column
at or below the storage dtype's mask sentinel (`tokenSampleIsSentinel`: -inf for FLOAT and DOUBLE, the finite -65504 for
HALF, -max for BFLOAT16). The softmax of such a row has no maximum to subtract, and each dtype fell out of its own
arithmetic: FLOAT and DOUBLE formed `(-inf) - (-inf)` = NaN, while HALF and BFLOAT16, whose sentinel is finite, formed
`exp(0)` = 1 per column - a uniform row of probabilities handed to tokens that were all masked. A HALF row of true -inf
logits gave NaN where one of -65504 gave the uniform row.

One rule, for FLOAT, DOUBLE, HALF and BFLOAT16, on CPU and CUDA, for top-k and top-p, any `k` and `p`, rank 1 and rank 2
and any output dtype: **a row with no candidate renormalizes to NaN in every column.** It is the value FLOAT and DOUBLE
already returned and the one the NaN statement above prescribes (a result that cannot be ordered or chosen is NaN, never
a quiet substitute). A uniform row is the wrong substitute: it looks like a distribution and can be sampled from, which
hides the caller's bug that masked every token; an all-zero row sums to 0, not 1.

A row with at least one column above the sentinel is unchanged: the masked columns weigh exactly 0 under a live maximum,
the live ones are the softmax of the live logits. The decision is made on the RAW logit against the storage type's own
sentinel, as for every sampler stage, never on a scaled value. CPU: `renormRowMax` and `renormWriteNoCandidateRow`
(`helpers/cpu/top_k_renorm.cpp`); CUDA: `rowProbabilities` returns false for the block and the kernel stores the NaN row
(`helpers/cuda/top_k_renorm.cu`, `storeNoCandidateRow`); the decision is a block-wide sum, so the early return is uniform.

### Empty input

The empty-reduce identity is unchanged: -inf / +inf for MAX / MIN, 0 for AMax / NormMax, +inf for AMin, and position 0
for the index family. The empty pooling window is ruled in the pooling ADR.

### Library and delegation lanes

How a delegation library's reduction handles NaN is a declared fact (`LibraryNanRule`), now with a third value:
- `FIRST_NAN_EXACT` (native, this ADR): the first NaN wins and keeps its bits (and, for ARGMAX / ARGMIN, its position).
- `PROPAGATES`: some NaN wins, but which one, or its bits, is not proven: not native.
- `SKIPS_TO_IDENTITY`: a NaN never wins: the rule native had before this ADR; not native.

`reduceMonoidLegality` admits a floating MAX / MIN / ARGMAX / ARGMIN only for `FIRST_NAN_EXACT` with the first-extreme
tie rule. The vendor `nanFree` carve-outs (ACL, Accelerate) are retargeted to `FIRST_NAN_EXACT` and hold only where the
operand is NaN-free by construction (`vendorOperandNeverNaN`); on such an operand every NaN rule agrees, so admission
is not narrowed. `LibrarySemanticsProbe` measures `FIRST_NAN_EXACT` at execution level (first NaN's position for the
index family) and keeps the skip oracle (`skipNanIndexPosition`) to recognize a library that matches only the old rule.

The REDUCE policy text (`kReduceNanFirstExactPolicy`) is projected for MAX / MIN / ARGMAX / ARGMIN by the region and
by the vendor mappings alike, so a vendor row still matches and the per-library declaration decides legality; a library
that cannot prove the rule declines honestly to native. The keyed delegation caches are invalidated once, by the text
change.

EXPAND lanes derive the one central fold; its W-lane partials hold INTERLEAVED positions, so MAX/MIN carry positions
there. EMIT lanes with a position primitive (OpenVINO TopK, MLX argmax) take the NaN-first position and gather the
element, so `x[argmax(x)] == max(x)` holds bit for bit.

Window max (POOL/1) states its own policy text, `kWindowMaxNanFirstPolicy` (`RowDispatch.h`), projected for every
floating max pool and for an integer max pool whose windows can be empty. A vendor tuple keeps the old seed
composition text (`kWindowMaxPolicy`, the default of `WindowRegionTuple::maxPolicy`) and so never matches a floating
max pool; a tuple states the new text only when its translator folds native's rule. OpenVINO does, at every storage
its lane holds (`kHoldableCarriers`; `openVinoWindowMaxFold`): it folds axis by axis over the central `windowTapPlan`,
never the opset's MaxPool, whose NaN and signed-zero choices are not native's. Each tap plane is a Gather at the
plan's clamped source indices, masked by the tap's validity, in the operand's own layout. Values only move: a float as
its integer bits, BOOL as its held truth, an integer as itself, picked by the lane's selection. Decisions order
integer keys: a float's sign-magnitude bits (NaN when the magnitude exceeds the exponent mask; -0 and +0 tie), an
integer's value, and an 8-byte value as its two 32-bit words (`StorageWordsOp`), because the plugin computes INT64 in
32 bits. The separable fold is native's fold because an output's in-range taps are a per-axis product, native's tap
order is row-major over it, and `sd_nanFirstMaxCombine` is associative; a window with no in-range tap is 0 (+0 for a
float). An integer or BOOL tuple also states `kWindowMaxPolicy`, which a region whose windows all hold a tap projects.

### Amended text

- ADR-0174 `:153`: "Floating types order the bit-cleared magnitude `sd_abs` (ADR-0182 Magnitude keys) under
  ADR-0182's NaN-first rule."
- ADR-0174 `:176-177`: "Float results follow ADR-0182: the first NaN position is selected; +-0 is a tie on `|x|` and
  keeps the lowest position."
- `ReduceContract.h` MAX/MIN, ARGMAX/ARGMIN, `IndexPick` and `LibraryNanRule` comments, `RowDispatch.h` policy text,
  `ops.h` AMax combine comment, `LibrarySemanticsProbe.h` oracle comment.

## Consequences

- Integer and bool results do not change.
- Float results change only where a NaN or a signed-zero tie is present, or where a lane skipped NaN.
- Every position-carrying merge site is one of two forms (ordered value combine, unordered index form); a site of a
  third kind is a defect.
- The position-carrying value fold touches every reduce_max: after the build, run the DSP CUDA benchmark sweep
  (`--tokens 250`) and report lateSteady tok/s before and after.
- The token_sample exception is the one place a NaN is not first; it is deliberate and named.

## Tests

In `platform-tests`, per backend (`-Dbackend.artifactId=`), raw-bit assertions (`data.x` for FP8,
`Float.floatToRawIntBits` / `Double.doubleToRawLongBits` otherwise):

- first NaN wins: two NaNs with different payloads and signs, the first one's bits returned, from any chunk split;
- a NaN displacing a finite value, and a finite value never displacing a NaN;
- `-0`/`+0` ties in both orders; value ties give the lowest index;
- `{-inf}` gives 0; all-NaN gives 0;
- chunk independence at thread counts 1..N, multi-block CUDA, and every lane on which the row is admitted;
- views: offset, stepped, F-order and TAD inputs give logical positions;
- mergemax / mergemaxindex / mergemaxbp, segment and scatter NaN and tie rows;
- `DspOpenVinoAccuracyTest#testMaxPool2dNanFirstEdges`: an OpenVINO-owned max pool at FLOAT, HALF, BFLOAT16, DOUBLE,
  every 8- to 64-bit signed and unsigned integer and BOOL, padding 0 and 2: NaN payloads (signalling and quiet, both
  signs), signed-zero ties in both orders, an all -inf window, integer MIN/MAX and unsigned values above the signed
  range, and empty windows, raw bits equal to native's;
- token_sample: a NaN column is never chosen, in greedy and sampling, at any column position; an all-NaN row raises;
- top_k_renorm / top_p_renorm (`RenormAllMaskedRowTest`): a row of only masked columns is NaN in every column at FLOAT,
  DOUBLE, HALF and BFLOAT16 (the dtype sentinel and true -inf), rank 1 and rank 2, any `k` and `p`, any output dtype; a
  row with a live column beside masked ones is unchanged; a row holding a NaN is NaN;
- integer and bool regression: identical to before.

Superseded tests flipped, not deleted: `ReduceOpsBugFixesTest`, `TritonReduceRawBitParityTest`, `NormMaxNanAndMergeTest`,
`TritonOrderedReductionCorrectnessTest`, `VulkanKernelEmitterStrictReplayTest`, `AccelerateDerivedDelegationParityTest`,
`CudnnDerivedDelegationParityTest`, `AclDerivedDelegationParityTest`, `SampledTokenContractTest`,
`CompositeSamplerNoCandidateTest`.
