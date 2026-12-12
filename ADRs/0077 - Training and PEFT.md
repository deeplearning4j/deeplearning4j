# ADR 0077: Training and parameter-efficient fine-tuning

## Status

Consolidated 2026-12-11 from the ADRs listed below. Each section states the former status of the ADR
it came from. The pre-consolidation originals are in git history at commit aafc8b26e8
(`git show "aafc8b26e8:ADRs/<original file name>"`).

## Consolidated ADRs

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0057 | Mixed Precision Training Support for SameDiff | Accepted |
| ADR-0068 | LoRA Fused MatMul | Implemented |
| ADR-0077 | PEFT and Knowledge Distillation Extensions | Accepted |
| ADR-0108 | QLoRA on Runtime-Quantized (ggml_qmatmul) Base Weights | Accepted (implementation in progress) |

## Reading guide

Mixed-precision training, the fused LoRA matmul, PEFT variants with distillation, and QLoRA over runtime-
quantized GGML base weights.

## 1. Mixed Precision Training Support for SameDiff (ADR-0057)

**Former status:** Accepted.

Mixed precision (FP16 or BFLOAT16 compute, FP32 master weights) is needed to train faster in less memory. Pure FP16
training suffers gradient underflow, overflow and accumulation error. The decision adds loss scaling, FP32 gradient
accumulation and `TrainingConfig` integration.

### Component 1: Loss scaling (LossScaleConfig, LossScaler)

`LossScaleConfig.Mode` is NONE, STATIC or DYNAMIC. Defaults: `initialScale` 65536.0, `growthInterval` 2000,
`backoffFactor` 0.5. DYNAMIC multiplies the scale by `growthFactor` after `growthInterval` finite steps and by
`backoffFactor` on inf or NaN gradients, and the scale must stay within `minScale` and `maxScale`. On overflow,
`unscaleAndCheck` returns false and the optimizer update is skipped.

### Component 2: Gradient accumulation (GradientAccumulator)

Micro-batch gradients are summed and averaged in `getAndReset`. Accumulation is always FP32, whatever the compute
type, because summing many small gradients loses precision otherwise.

### Component 3: TrainingConfig integration

`TrainingConfig` gains `computeDataType`, `masterWeightDataType`, `lossScaling` and `gradientAccumulationSteps`. The
feature is opt-in. `TrainingSession` scales the loss, unscales and checks after backward, skips invalid updates,
accumulates before the optimizer, and syncs FP32 master weights to compute weights after the optimizer. Memory: FP32
training costs 3W + A and mixed precision costs 3.5W + A/2 (W weight bytes, A activation bytes). The source claims a
2-3x training speedup on FP16 hardware.

**Implementation state:** Described as implemented, with tests in `MixedPrecisionTrainingTest.java`. Overflow
detection is not yet fused in libnd4j.
**Open work:** fused `check_numerics` in libnd4j; fused FP16 optimizer updates (master weights are stored separately
today); automatic per-operation precision selection; distributed training integration.

## 2. LoRA Fused MatMul (ADR-0068)

**Former status:** Implemented.

LoRA computes `output = input @ W^T + scaling * (input @ A^T @ B^T)`. Done naively this costs four kernel launches and
three intermediate allocations per layer. The decision is one custom op, `lora_matmul`.

### Op contract

`CUSTOM_OP_IMPL(lora_matmul, 4, 1, false, -2, -2)`. Inputs: `input` `[batch, in_features]`, `weight`
`[out_features, in_features]`, `loraA` `[r, in_features]`, `loraB` `[out_features, r]`. Output `[batch, out_features]`.
`T_ARG(0)` is `scaling` (default 1.0, typically alpha/r). `B_ARG(0)` is `transposeWeight` (default true). Exposed as
`sd.nn.loraMatmul(...)`. Autodiff is supported because it is a registered custom op.

Supersedes: the 2D-only limitation of the original text. Rank-3 `[B,S,·]` activations are accepted (see ADR-0108).

**Implementation state:** Implemented in `libnd4j/include/ops/declarable/generic/nn/lora_matmul.cpp`.
**Open work:** none recorded. Stated limitation: one fixed rank per op instance (multi-rank LoRA needs separate instances).
**Rejected alternatives:** pre-merging `W' = W + scaling * B @ A` into the base weight; the op does not support it.

## 3. PEFT and Knowledge Distillation Extensions (ADR-0077)

**Former status:** Accepted.

The PEFT framework has LoRA, DoRA, LoHa, LoKr, rsLoRA and Multi-LoRA, plus some distillation building blocks. PiSSA,
LoRA+, BitFit, VeRA and DyLoRA had no runtime implementation, and there was no distillation loss or trainer API.
The decision adds them in three phases.

### Phase 1: LoRA enhancements (Java-only)

- PiSSA and OLoRA are `LoraConfig.initLoraWeights` options ("pissa", "olora"). PiSSA initializes A and B from the top-r
  singular values; OLoRA uses QR. Both set `W_residual = W - B@A`.
- LoRA+: `loraLrRatioB` on `LoraConfig` and `learningRateMultipliers` on `TrainingConfig`; B matrices receive the
  multiplier at injection.
- BitFit: `applyBitFit()` in `PeftModel` keeps bias variables trainable and freezes the rest.
- VeRA: `VeraConfig` and `applyVera()` use one shared frozen random A and B from a seed, with per-layer learned `d`
  and `b`.
- DyLoRA: `DyLoraConfig` extends `LoraConfig` with `minRank`; ranks are sampled during training.

### Phase 2: Distillation loss ops (C++ and Java)

Three ops follow the `contrastive_loss` pattern (header, CPU and CUDA implementations, registration), each with
forward and backward variants:

- `distillation_kl_loss`: `alpha * T^2 * KL(softmax(s/T) || softmax(t/T)) + (1-alpha) * CE(s, labels)`.
- `feature_distillation_loss`: `MSE(projection(student_hidden), teacher_hidden)`, projection optional.
- `attention_distillation_loss`: `MSE(student_attn, teacher_attn)`, with head-count alignment.

### Phase 3: DistillationTrainer API (Java-only)

`DistillationConfig` selects LOGIT_KD, FEATURE_KD, ATTENTION_KD or COMBINED, with temperature, alpha, layer mappings,
loss weights and temperature annealing. `DistillationTrainer` runs teacher forward without gradients, then student
forward, combined loss and backward. Self-distillation refreshes an EMA teacher.

**Implementation state:** The source lists the new and modified files and says the C++ distillation ops need a native
build to test. It records no test results.
**Open work:** the source states none.

## 4. QLoRA on Runtime-Quantized (ggml_qmatmul) Base Weights (ADR-0108)

**Former status:** Accepted (implementation in progress).

`ConversionOptions.forTraining()` dequantizes GGUF models to FP32, so a 13 GB Q4_K_M model grows to about 50 GB before
any adapter exists. The packed inference path (`ggml_qmatmul`) could not take PEFT: `PeftModel.applyLora` skips
non-rank-2 weights, `injectLoraIntoGraph` needs a dense `W`, and `GgmlQMatMul` has no `doDiff` and no
`ggml_qmatmul_bp`. The decision keeps the base packed and frozen, trains only low-rank adapters, uses a graph-level
residual for correctness, and adds a fused op for speed.

### Op contract (native, libnd4j)

`ggml_qmatmul` is unchanged: inputs `(A, W_packed)`; iArgs `(quantType {4=Q8_0, 8=Q4_K, 10=Q6_K}, N, K, outputDtype
{0=FP32, 1=HALF})`. Three ops follow the `lora_matmul.cpp` fwd+bp pattern:

- `ggml_qmatmul_bp`: `dA = gradOut @ dequant(W)`; no weight gradient.
- `ggml_qmatmul_lora`: `ggml_qmatmul(A,W) + scaling·((A@loraAᵀ)@loraBᵀ)`; `loraA` `[rank,K]`, `loraB` `[N,rank]`.
- `ggml_qmatmul_lora_bp`: outputs `dA`, `dLoraA`, `dLoraB`; no weight gradient.

Rank-2 `[M,K]` and rank-3 `[B,S,K]` activations are accepted. The ops are registered in
`libnd4j/include/ops/declarable/headers/llm.h` and `OpTraitTable.cpp`. `loraB` is zero-initialized, so the adapter starts as identity.

Packed-weight rule: the forward ops must pass `helpers::ggmlQMatMulWeightsMismatch`
(`libnd4j/include/ops/declarable/helpers/ggml_qmatmul.h`) before
any byte is read. It requires format 4, 8 or 10, whole K blocks, and exactly `N·(K/elementsPerBlock)·bytesPerBlock`
bytes, judged on the int64 iArgs before narrowing. The lane extent rules in `graph/kernelspec/impl/RowGraph.cpp`
(`ggmlQmatmulExtent`, `ggmlQmatmulLoraExtent`) call the same function, so native code and lanes cannot drift. The
backward ops dequantize through `ggmlDequantize`, which throws on a short buffer.

### Injection (nd4j-api, PeftModel.applyLora)

A quantized pass runs beside the dense pass, so hybrid graphs work:

1. Scan for ops with `opName() == "ggml_qmatmul"`; read `packedWeight = input(1)` and the iArgs.
2. Match the packed weight's GGUF tensor name against `LoraConfig.targetModules`.
3. On a match, create the adapters, compute `newOut = qmatmulOut + delta` with plain SameDiff ops, and rewire
   consumers with `replaceVariableUsages`.
4. Mark `packedWeight` `CONSTANT`; only adapters train.

`GgmlQMatMul.doDiff` returns the activation gradient through `ggml_qmatmul_bp` and a no-op gradient for the frozen
weight. The fused `ggml_qmatmul_lora` is opt-in; the graph residual is the default correctness path.

### Conversion and adapter persistence

- `ConversionOptions.forTrainingQuantized()` = `RUNTIME_QUANTIZED_MATMUL` + `forTraining(true)` + `HALF`.
  `forTraining()` must warn that it dequantizes to FP32 and is for full-parameter fine-tuning only.
- `PeftModel.saveAdapter`, `loadAdapterWeights` and `loadConfig` are an adapter-only, name-keyed round trip
  (`adapter_config.json` plus one `.npy` per adapter variable). The base GGUF is never re-saved.
- `mergeAndUnload` on a quantized base throws, because a float delta cannot be folded into packed bytes without
  requantization.

Consequences: DoRA no longer routes silently to plain LoRA; `multi_lora_matmul` gains `multi_lora_matmul_bp`;
`lora_matmul` accepts rank-3 activations. Cost: a one-time large native recompile for `headers/llm.h`, and CPU and
CUDA kernels to maintain for the fused op.

**Implementation state:** Accepted, implementation in progress. The source lists the planned tests (op-validation
gradient checks, forward-equivalence check, `PeftModel` QLoRA end-to-end test, `saveAdapter` round trip) and records
no results.
**Open work:** fused-op SameDiff fluent API via op-codegen (`NeuralNetwork.kt` plus regeneration), gated as a
separate step.
**Rejected alternatives:** dequantizing to FP32 for LoRA (about 50 GB for a 13 GB model); folding a float delta into
packed bytes in `mergeAndUnload`.

## Legacy anchor index

Source code cites the ADRs consolidated here by number only; no anchored citations exist.
