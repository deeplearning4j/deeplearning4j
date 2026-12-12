# LLM and VLM inference developer reference: attention, RoPE, packed and quantized inference kernels

This file is detail for [ADR 0096](../../ADRs/0096%20-%20LLM%20and%20VLM%20inference.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0067 | Scaled Dot-Product Attention Optimization | Implemented |
| ADR-0176 | M-RoPE follows HF semantics and rope math has one source | Accepted (2026-11-14, working tree, not committed; results updated 2026-11-16). |
| ADR-0122 | ModelOpt Qwen packed inference | Implementation in progress; native, full-model and MTP validation pending. |
| ADR-0123 | Weight-only quantized GEMM on tensor cores | Accepted, step 1 in progress. |
| ADR-0127 | Mixed-storage GEMV | Accepted (2026-10-03). |
| ADR-0125 | TRT-LLM parity ops on the central type system | Accepted (2026-10-01). |
| ADR-0186 | MoE expert capacity | Accepted (2026-11-19). |

## Scaled Dot-Product Attention Optimization (ADR-0067)

**Former status:** Implemented.

SDPA, `softmax(Q @ K^T / sqrt(d_k)) @ V`, takes 60-80% of compute on a 32-layer, 32-head model. The unfused ops
materialise the score matrix and recompile on every call. The decision is fused SDPA and Flash Attention on OneDNN
(CPU), cuDNN (GPU) and llama.cpp (CPU reference), with compiled-partition caching.

### Fused SDPA, layouts and Flash Attention (ADR-0067)
- Q@K^T, scale, mask, softmax and attn@V fuse into one compiled partition, cached by a shape-keyed `SDPACache` on
  batch, seqQ, seqKV, numHeads, headDim, dtype and `is4D`.
- 3D `[batch, seq, dim]` and 4D `[batch, heads, seq, head_dim]` are supported. Backends bind pre-allocated buffers
  directly.
- Flash Attention uses 256-token blocks for O(n) memory, with causal masking built into the kernel. FP32, FP16 and
  BF16 are supported.
- Masking uses `-FLT_MAX`-equivalent suppression, not `-1e9`, on CPU and CUDA.

### Attention bias dtype (2026-11 amendment) (ADR-0067)
- The bias keeps its own dtype and is never rounded through the query dtype.
- A native-float bias (HALF, BFLOAT16, FLOAT32, DOUBLE; `kernelspec::isNativeFloatStorage`) is read in its own
  storage and converted to the accumulator.
- Other bias types are cast once to the accumulator (DOUBLE for a DOUBLE query, else FLOAT32), for
  `dot_product_attention_v2` and the ONNX MHA op.
- Workspace and cuBLAS fallbacks copy the bias into the query-dtype logits, since `execBroadcast` needs one dtype.
- Triton reads the bias in its storage dtype (`readBias`) and widens to FLOAT32 for HALF and BF16.

**Implementation state:** Implemented. Sources: `libnd4j/include/ops/declarable/platform/` (`mkldnn/sdpa.cpp`,
`mkldnn/flash_attention.cpp`, `cudnn/flash_attention.cu`, `llamacpp/flash_attention.cpp`). CPU SDPA requires OneDNN;
other CPUs fall back to unfused. A new shape costs about 10-50 ms of compilation.
**Open work:** none stated.
**Rejected alternatives:** none stated.

## M-RoPE follows HF semantics and rope math has one source (ADR-0176)

**Former status:** Accepted (2026-11-14, working tree, not committed; results updated 2026-11-16). Built and
measured on CPU and CUDA; the Vulkan FLOAT cell of `fused_qk_norm_rope` fails.

`fused_mrope` did not match HF transformers: sections counted elements, frequencies were taken per section,
and the interleaved kernels ignored `freqBase` and the sections. Rope math was copied by hand at about ten
native sites.

### M-RoPE semantics are HF's (ADR-0176)

- Element `p < head_dim / 2` pairs with `p + head_dim / 2`; pair `p` rotates by `position * 1/freqBase^(2p/head_dim)`.
- Sections count pairs, are nonnegative and sum to `head_dim / 2`; `head_dim` is even. Element-unit sections
  fail validation.
- Contiguous: `p < T` temporal, `p < T + H` height, else width. Interleaved: height if `p % 3 == 1` and
  `p < 3H`, width if `p % 3 == 2` and `p < 3W`, else temporal.
- `freqBase` (HF `rope_theta`) applies to both layouts; positions may be any numeric type.

### One source for rope math (ADR-0176)

`ops/declarable/helpers/rotary_embedding_math.h` (header-only) holds `ropeInverseFrequency`,
`ropeSelectedFrequency`, `ropeRotatePair`, `ropeRotatePairBackward` and `mropeStreamOfPair`. Every native rope
kernel, CPU and CUDA, calls them. Each function matches a `RotationContract.h` program, and the two change together.

### `fused_qk_norm_rope` op (ADR-0176)

The op is `rms_norm` then `fused_rope`. Each output equals `fused_rope(rms_norm(x, gamma, epsilon))` bit for bit.
Exposed via op-codegen and `FusedQkNormRope.java`. The rotary width must be even.

**Implementation state:** Implemented on CPU and CUDA. CUDA `fused_qk_norm_rope` is bit-exact on Triton, NVRTC
and PTX. Vulkan FLOAT: 15 of 64 elements are not bit-exact (`OpFDiv` / `OpSqrt` not correctly rounded).

**Open work:** Ulp bounds (`CONTRACT_ROW_ULP`, `fmaSum`) exist only for expression-body rows, so composite rows
need bit-exactness on every lane. The source calls the Vulkan failure a generic gap.

## ModelOpt Qwen packed inference (ADR-0122)

**Former status:** Implementation in progress; native, full-model and MTP validation pending.

The NVIDIA Qwen3.6-27B-NVFP4 checkpoint is mixed precision (W4A16 NVFP4 MLP and output projections,
statically scaled FP8 attention projections, BF16 auxiliary weights, dense MTP predictor). It is neither
GGUF nor uniform W4A4. GB10 is compute capability 12.1, so an SM86/PTX build is not evidence of native FP4
execution. The decision is to add packed-weight ops that implement the checkpoint's own contracts, with no
GGUF requantization and no dense weight intermediate, and to reuse the Qwen hybrid SameDiff graph through
explicit HF configuration.

### Packed NVFP4 and FP8 ops (ADR-0122)

- Packed U8 E2M1 weights, E4M3 block scales and FP32 global scales stay distinct. Even K elements decode from
  low nibbles, odd K elements from high nibbles.
- `modelopt_nvfp4_linear(X,W,blockScale,globalScale)` is W4A16, not W4A4.
- `modelopt_fp8_linear(X,W,weightScale,inputScale)` quantizes activations with static saturated E4M3. FP8 and
  NVFP4 policies must not be conflated.
- Both ops take one integer argument: 1 gives FLOAT output, 0 gives the activation dtype.
- CPU and CUDA implementations are stride-aware and non-aliasing. Dense matmul fusion requires the dense operand
  ABI, not only a MATMUL trait.
- `generation_config.json` EOS and stop IDs are read separately; they are not interchangeable with
  `text_config` training EOS. Vision is outside this API's scope.

### Element types and accumulation (ADR-0122)

- X admits every numeric type (`ALL_FLOATS`, `ALL_INTS`, `FLOAT8`, `FLOAT8_E5M2`); BOOL and strings do not.
  Z is X's dtype, or FLOAT when the integer argument is 1. Any other Z is rejected.
- Routes accumulate in `ModelOptAcc<X>`: `simdOps::AggregateType<X>` for floats (FP64 for DOUBLE), FP32 for an
  integer X.
- The output store is `sd::sd_cast<AccT, Z>`: an integer Z truncates toward zero, clamps and maps NaN to 0.
- FP8 conversions are canonical: every FP32 NaN gives 0x7F and every FP8 NaN gives 0x7FFFFFFF. Software
  conversions must match the hardware bits on `SD_NATIVE_FP8` (sm_89+).

### Dense projection arithmetic: SERIAL_FMA (ADR-0122)

A W=1 and W=5 probe gave different FLOAT GEMM results for identical operands, so cuBLAS replay is not
shape-invariant. Correct rounding is not required; an identical recurrence is.

- `matmul` `iArgs[3]`: 0 or absent is the legacy implementation; 1 is `SERIAL_FMA`. It is op semantics, not an
  environment flag.
- Each output starts at +0 and applies `fma(x[k], y[k], sum)` in ascending K. The alpha product is rounded
  separately. Beta zero never reads the old output.
- CPU requires round-to-nearest with IEEE gradual underflow; CUDA uses explicit round-to-nearest FMA.
- Vectors, empty tensors, mixed storage, output aliasing and other layouts are rejected. A failed serial leaf
  compilation reports failure, never native substitution.
- Triton emits a source-level FMA recipe, not `tt.dot`. oneDNN, ACL, MLIR, OpenVINO, NNAPI, MLX, Hexagon, HIP,
  StableHLO, cuBLAS batching and Vulkan reject the flag.

### FP8 linears on tensor cores (ADR-0122)

- Up to 16 rows, the ADR 0123 weight-only GEMM runs. Above 16 rows, one scaled cuBLASLt GEMM
  (`MmulHelper::ltMatmulScaled`) runs. Admission depends on shape, types and layout, not on row count.
- Each path is bit-reproducible under capture and replay, and a row's result does not depend on the call's
  width up to 16 rows.

### Multi-row commit (ADR-0122)

- Row invariance (row r of a W-row forward equals the r-th of W chained width-1 forwards) and lifecycle parity
  (warmup and compiled replay agree) must hold bit for bit.
- Decode windows of at most 8 rows emit the native grouped-query attention order per row. Other attention
  contracts are not yet exact.
- Multi-row commit is the default; `SD_MTP_MULTI_ROW_COMMIT=0` selects single-row commit.

### Accepted-prefix commit by checkpoint selection (ADR-0122)

- The GDN and conv ops export per-row state checkpoints. The commit copies checkpoint `consumed - 1` into live
  state instead of rerunning the target over the accepted prefix.
- `nd4j.mtp.prefixSelect` defaults to `auto`; `select` requires selection; `off` keeps the rerun.

### In-place recurrent state commit (ADR-0122)

- `gated_delta_rule` and `gated_delta_rule_with_prefix` take an optional INT32 commit flag as their last input
  (iArg 0 = 1). Nonzero stores the final state into `stateIn`; zero is the flagless op.
- Builders (`ArchitectureConfig.inPlaceRecurrentStateCommit`, disabled by
  `-Dnd4j.decode.inPlaceRecurrentCommit=false`) share one placeholder `recurrent_state_commit`. Every caller
  must feed 0.
- The native decode loop sets the flag to 1 only around a scalar step that is guaranteed a single replay.

### Optional NVFP4 MTP predictor (ADR-0122)

- `quantizeMtpNvfp4` converts the predictor projections with `ModelOptNvfp4Quantizer`. It is off by default:
  the speed gain cancels the acceptance loss.

**Implementation state:** Implementation in progress. The SERIAL_FMA batch is source-only; no build, test, device
parity, capture/replay or performance validation has run.

**Open work:** The Java rewrite guards (`HorizontalFusionOptimizations`, `LinearFusionOptimizations`,
`NormalizationFusionOptimizations`, `AttentionFusionOptimizations`, `AlgebraicOptimizations.ScalarIntoWeightFolding`)
must reject SERIAL_FMA before mutation; until then the implementation is not optimizer-proof. Device PTX must
show RN, non-FTZ FMA. AMD and Intel are not admitted. Single rounding for narrow float types and full FP8
KV-cache export are not implemented. The DSP regression gate and model validation must pass before acceptance.

**Rejected alternatives:** changing the activation quantizer for W4A4 speed; differentiating the rounded
recurrence through `matmul_bp`; disabling optimizer rewrites as a workaround; 12-stage rings for 32-lane programs.

### Steady-state plan ABI (ADR-0122 part 2)

`executeSteadyStatePlan(Pointer, OpaqueContext, Pointer)` is a native instance method, not a Java
delegate. Presets objectify it and emit `@Override`; `NativeOps` keeps its throwing default for absent
implementations. The native wrapper selects `NativeDynamicShapePlan::executeSteadyState` and shares the
ordinary entry's input order, output mapping, stream handling and error propagation. Lifecycle admission
stays in the plan; an early call is not replay evidence.

- CPU, Minimal, CUDA (ZLUDA reuses this source), TPU, Vulkan (under `VulkanExecutionStreamGuard`), Metal and
  Hexagon expose it. Metal and Hexagon still need binding and device validation.
- `SdxRuntimePresets` gets additive `sdxRunSteadyState` and `sdxRunSteadyStateAllocating`. NativeOps pointers
  never cross this C ABI; `sdxRun`, `sdxRunAllocating` and ABI v1 are unchanged.
- `LiteRtLmPresets` and `TokenizersPresets` have no plan runtime; no foreign ABI is injected.
- Coverage is not support for any op, dtype or accelerator.
- `SteadyStatePlanApiCoverageTest` checks the seven NativeOps presets from source and each installed binding:
  the method must be public, native, nonstatic and declared on the binding itself.

**Implementation state:** Source rows exist for every preset and SDX; no build or test was run.
**Open work:** Regenerate bindings; run the coverage class and targeted lifecycle tests with
`-Dbackend.artifactId`. Native linking, parity and performance are unvalidated.

## Weight-only quantized GEMM on tensor cores (ADR-0123)

**Former status:** Accepted, step 1 in progress. ModelOpt NVFP4 with BF16/FP16 activations is implemented
(`helpers/cuda/WeightOnlyGemm.cu`). ModelOpt FP8 (W8A8) is admitted for BF16, FP16 and FLOAT up to 16 rows.
The FP32-activation policy and the GGML, AWQ and GPTQ formats are not implemented.

Block-quantized weight operators run on CUDA cores or dequantize first. The decision adds one primitive,
`z[rows, N] = x[rows, K] . dequant(W)[N, K]^T`, with a format-independent tensor-core mainloop and
per-format and per-activation policies, called through a helper that keeps operator signatures and native
fallbacks.

### Mainloop (ADR-0123)

- `cutlass::arch::Mma` with `mma.m16n8k16`: a 16-row by 16-K activation tile and a 16-K by 8-column
  dequantized weight tile. Decode (<= 16 rows) is one M tile.
- Weights are read in the operator's storage layout: no repacked copy, no dense intermediate.
- Accumulation is `WeightOnlyAccumulator<X>` (FP32 for BF16 and FP16). Tile shape, K ranges and reduction
  order are compile-time constants, so results are bit-reproducible under capture and replay, and a row never
  depends on the call's row count.
- Few-wave split (`kSplitWaveLimit`, `kSplitBlocks` at most 4) applies only when each split warp keeps two
  chunks and the split fills waves strictly better. The last arriving block adds partials in ascending order
  behind a release/acquire ticket. Per-thread `__threadfence()` is not used: on sm_121 it adds an L1
  invalidation that hurt resident blocks. `SD_WEIGHT_ONLY_SPLIT_BLOCKS` (1, 2 or 4) overrides the split.

### Bulk-copy staging, sm_90+ (ADR-0123)

- The bulk kernel stages each unit's weights in shared memory with `cp.async.bulk` under an mbarrier. It needs
  16-byte-aligned block scales and a PTX 9.0+ image; otherwise the direct kernel runs. Results are bit-identical.
- `bulkStagingPays` stages only when the tile is at least 18 KB (`kBulkMinTileBytes`), there are at least 4
  waves of units, at most 8 rows, the tile fits two blocks per SM, and, for activation-quantizing formats
  (`kQuantizesActivations`), the activation slice fits L1 beside resident blocks (`bulkL1`).
- `SD_WEIGHT_ONLY_STAGING` (`direct`, `bulk`, or empty for the rule) changes timing only.

### Format and activation policy (ADR-0123)

- NVFP4: FP32 block x global scale x E2M1, rounded to the activation dtype. ModelOpt FP8 (W8A8) sets
  `kQuantizesActivations`, quantizes activations in registers to E4M3 and is routed by
  `ModelOptTensorCores<ModelOptFp8>` for up to 16 rows; 16 is the decode-class contract, not a crossover.
  GGML Q8_0, Q4_K and Q6_K use the `ggml_qmatmul` formulas; AWQ/GPTQ INT4 use (q - zero) * scale per group.
  Each dequantization is bit-identical to its existing kernel.
- A type without `TensorCoreElement<X>` is not admitted. BF16 and FP16 enter the MMA unchanged; DOUBLE takes
  the native kernels.
- FP32 activations are planned with 3xTF32 split precision (FP32-accurate, not bit-exact). Not implemented.
  Operators stating exact FP32 products must be amended to "FP32-accurate products, FP32 accumulation".
- Admission depends only on shapes, dtypes and layout, never runtime state, so a linear never alternates paths.

**Implementation state:** NVFP4 and FP8 (up to 16 rows) run on the mainloop with split and bulk staging.
**Open work:** Rollout step 2 (GGML) and step 3 (AWQ/GPTQ INT4), each with its tests, the DSP regression gate
and a CPU build. At K = 32 (mod 64) packed rows straddle 32-byte sectors; aligning direct loads is a possible
follow-up.
**Rejected alternatives:** W4A4 through cuBLASLt or CUTLASS FP4; BF16 dequantization at load plus cuBLAS (about
4x weight memory and bytes per token); one hand-written kernel per format; CUTLASS SM90 mixed-input collectives.

## Mixed-storage GEMV (ADR-0127)

**Former status:** Accepted (2026-10-03). Builds on ADR 0100.

Weights are stored in low precision while activations stay FLOAT, and no BLAS takes that pair. Widening the
weights per call and narrowing the activation both fail, so a matrix-vector product over mixed float storage
reads every operand in place: `y[r] = alpha * sum_k W[r, k] * x[k] + beta * y[r]`.

### The mixed GEMV (ADR-0127)

- W, x and y may each be HALF, BFLOAT16, FLOAT32 or DOUBLE, read through their own strides. Products accumulate
  in `ProductAccumulator<W, X, Y>`: DOUBLE if any operand is DOUBLE, else FLOAT. `MixedGemvLayout`
  (`helpers/matmul.h`) describes the product.
- Applies to `mmulMxV` and one-row or one-column `mmulMxM`. On CUDA, when matrix and vector types differ
  (`mixedGemvApplies`) and no cuBLASLt epilogue is pending.
- CUDA kernels, chosen by `MixedGemvLayout::depthMajor`: a warp per row for depth-major W; 32-row tiles with
  fixed-order partial sums for row-major W.
- `mixed_gemv_rows` and `mixed_gemv_columns` are in `LaunchDims`. Neither allocates, synchronizes or reads
  launch state, so both are capturable.
- Other mixes compute in `mixedGemmComputeType`; no operand is narrowed.
- `matmulOutputType` is the wider input type, the first on a tie, and a float over an integer, matching Java's
  `Mmul.promoteMatmulOutputDataType`.

**Implementation state:** Present tense; the source names `helpers/cuda/MmulHelper.cu`,
`helpers/cpu/MmulHelper.cpp` and `matmul.cpp`. Results differ in the last bits from the widened cuBLAS path.
**Open work:** None stated.
**Rejected alternatives:** None stated.

## TRT-LLM parity ops on the central type system (ADR-0125)

**Former status:** Accepted (2026-10-01). Extends ADR 0122 and ADR 0123.

Seven TensorRT-LLM parity ops had drifted from native: wrappers named nonexistent ops, formats were integer
codes, and `fusedNormQuantize` dropped per-row scales. The decision: the data type carries the format, and no
op takes a format code.

### The data type carries the format (ADR-0125)

- FP8 is `FLOAT8` (E4M3) or `FLOAT8_E5M2`. Quantized outputs take their type from the graph. The grid bound is
  `DataTypeUtils::max(Q)`; no op hardcodes it.
- Admission uses `ALL_FLOATS`, `ALL_INTS` or `DataType::ANY`. Compute dispatches over `SD_FLOAT_TYPES` and
  accumulates in `simdOps::AggregateType<T>`. FP8 converts only through `NDArray::assign` and
  `TransformAnyFp8<F8>`.
- `helpers::scaledGemm` (`helpers/int8_gemm.h`) computes C = (op(A) @ op(B)) · scaleA · scaleB + bias.
  `helpers::symmetricQuantize` (`helpers/symmetric_quant.h`) rounds integer grids to nearest even. The bound
  must be exact in the accumulator, or the helper throws.
- Every op returns `EMPTY_EXECUTE`; empty extents never leave outputs unwritten.
- Traits via `addTraits()`: GEMMs `MATMUL | EXTERNAL_WORKSPACE | FULLY_WRITING`; samplers
  `FULLY_WRITING | STATEFUL`. Sampler draws come from the context generator (ADR 0126).
- Java: `FusedNormQuantize` takes a `DataType`; `QUANT_INT8` and `QUANT_FP8` are removed; `Fp8Matmul` takes no
  format arguments.

**Implementation state:** Present tense. `fp8_matmul` widens FP8 into the aggregate type and does not use FP8
tensor cores.
**Open work:** `fp8_quantize` (`headers/nn.h`) still takes an integer format code and should move to a data type.
**Rejected alternatives:** None stated.

## MoE expert capacity (ADR-0186)

**Former status:** Accepted (2026-11-19), for `mixture_of_experts` and `moe_shared_experts`. The first ignored
the capacity factor (tArg 0) that the second applied.

### Capacity rule (ADR-0186)

- `capacity = ceil(capacityFactor * tokens * topK / numExperts)` per expert, `tokens = batch * seq_len`. A
  capacity of `tokens` or more never binds.
- An absent argument or a factor `<= 0` is unlimited. NaN must be rejected.
- Assignments are visited in ascending flat token order; an expert keeps its first `capacity`, whatever the
  thread schedule.
- A dropped assignment contributes nothing: no redistribution, no renormalization, no bias. The shared expert
  of `moe_shared_experts` is never limited.
- `routerProbs`, `expertIndices` and `routerLogits` report the router's choice before any drop.
- A graph serialized with the old `1.0` is now bounded (deliberate).

### Helpers, kernels and API (ADR-0186)

- `ops/declarable/helpers/moe_expert_capacity.h` holds `moeExpertCapacity` and `moeAdmitAssignments`, shared by
  CPU and CUDA helpers.
- `helpers/cuda/moe_expert_capacity.cuh` holds the atomic-free CUDA scan, whose kept set equals the CPU scan.
- `MixtureOfExperts.capacityFactor` defaults to `0.0`. `codegen/op-codegen && ./generate.sh all` must leave
  `SDNN.java` and `NDNN.java` unchanged.
- Speculation verifies drafts only with a per-position logits output. Otherwise it fails on the first draft.

**Implementation state:** The CPU, CUDA, Java and generated-API changes are described as made.

**Rejected alternatives:** keep ignoring the argument; remove it; redistribute or renormalize dropped scores;
CUDA atomic counters (order would depend on thread arrival).
