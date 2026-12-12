# ADR 0096: LLM and VLM inference

## Status

Mixed; each area below states its own. The generation pipeline, the decode-path optimizations, fused attention
and the VLM pipeline are implemented. Session continuation, the multi-position decode substrate, the growable and
INT8 KV caches and the KV manager facade are proposed.

This ADR states the idea, how it is implemented and the main decision of each area. The detail is in the developer
reference, [`docs/llm-inference/`](../docs/llm-inference/README.md). Consolidated 2026-12-11 from 18 former ADRs
and one repair plan; the originals are in git history (`git show "aafc8b26e8:ADRs/<original file name>"`).

## Context

Autoregressive decode runs one graph per token with a growing key-value (KV) cache. It is bound by kernel-launch
overhead and memory bandwidth, not by arithmetic. Scaled dot-product attention takes 60 to 80 percent of compute
on a 32-layer model. Quantized checkpoints store weights in formats that no BLAS takes together with float
activations.

## Decision: the idea

1. **Generation is model-independent and lives in one module.** Prefill, speculation, KV strategies and serving
   apply to every autoregressive model and live in `samediff-llm` (ADR-0096).
2. **Decode speed comes from fewer, larger launches.** Fused transformer ops, fused attention and composite
   replay of captured graphs, on top of the DSP engine of ADR 0061 (ADR-0097, ADR-0067).
3. **One decode substrate, thin policies.** Beam, contrastive and speculative decoding share one shape: a masked
   forward over a fixed grid followed by a per-step policy. One frozen, masked, multi-position substrate is
   built, and no parallel decode loops are added (ADR-0106).
4. **Speculation never degrades the target's output.** Losslessness first, acceptance second, speed third (MTP
   repair plan). Sampled verification follows one contract on every backend and is verified on the device, never
   on the host (ADR-0188).
5. **Constraints act on sampling, not on the graph.** JSON and tool-call constraints mask tokens in the Java
   sampling layer, with no change to the native decode op or to DSP shapes (ADR-0111).
6. **KV storage must not move under a captured graph.** A growable cache reserves virtual address space and
   commits pages, so captured pointers stay valid (ADR-0118). Quantized KV keeps INT8 data and scales as the
   only persistent copy (ADR-0107).
7. **A quantized format is a data type.** The data type carries the format and no op takes a format code. Packed
   and mixed-storage kernels read every operand in place, with no requantization and no dense intermediate
   (ADR-0122, 0123, 0125, 0127).

## How it is implemented

| Piece | What it is | Where |
|---|---|---|
| Generation pipeline | Prefill, decode loop, sampling, constraints | `GenerationPipeline` in `nd4j/samediff-llm` (`org.eclipse.deeplearning4j.llm.generation`) |
| KV state | The in-graph KV and recurrent state buffers that production decode runs on | `InGraphKvState`; `kvcache/KvCacheStrategy`, `kvcache/KvCacheManager` |
| Speculation | The speculative decode loop on the masked substrate | `speculative/SpeculativeDecodeLoop` (constructed only in tests today) |
| Native decode op | `autoregressive_decode` | `libnd4j/include/ops/declarable/generic/nn/autoregressive_decode.cpp` and its helpers |
| Fused attention | Platform helpers for scaled dot-product and flash attention | `libnd4j/include/ops/declarable/platform/` (for example `mkldnn/sdpa.cpp`) |
| Quantized GEMM | Weight-only quantized GEMM on tensor cores | `libnd4j/include/helpers/cuda/WeightOnlyGemm.cu` |
| Gates | Session continuation and DSP validation; throughput claims need 250-token runs | `TestGenerationSessionContinuation`, `TestDspValidation`; `platform-tests/run-benchmark.sh` |

## The areas

### 1. Generation, decode and speculation

Former ADRs: 0096, 0097, 0105, 0106, 0188, 0111 (constrained decoding) and the MTP reference-contract repair
plan. Detail: [01-generation-and-decode.md](../docs/llm-inference/01-generation-and-decode.md).

ADR-0096 sets out chunked prefill, speculative decoding, KV strategies and serving. ADR-0097 records the decode
optimizations; VLM decode rose from about 12 to about 70 tokens per second on an RTX 4090. ADR-0105 adds session
continuation over the populated in-graph KV cache, because re-prefilling the prior context costs O(n^2) across
turns. ADR-0106 is the single decode substrate. The MTP repair plan lists the contract defects found by an audit
of multi-token prediction and forbids threshold tuning until they are fixed and gated. ADR-0188 extends sampled
speculative verification to the Vulkan chip under the same contract CPU and CUDA already run.

State: ADR-0096 and ADR-0097 are implemented. ADR-0105 is proposed and validated by its test on CUDA. ADR-0106 is
proposed; the speculative loop is not wired into production. ADR-0188 is design only for Vulkan. ADR-0111 is
accepted, with its classes listed as made.

### 2. KV cache

Former ADRs: 0119, 0118, 0107. Detail: [02-kv-cache.md](../docs/llm-inference/02-kv-cache.md).

Static decode claims its KV buffers at initialisation and never returns them. ADR-0118 adds a strategy that backs
a growable cache with reserve-then-commit virtual memory. ADR-0107 (INT8 KV, version 2) quantizes on write,
dequantizes inline on read and frees the float buffers after prefill, because version 1 kept the float copy live
and saved no memory. ADR-0119 puts one manager facade in front of the in-graph KV state so that Android selects
KV behaviour through one path.

State: all three are proposed and design only. The static strategy and version 1 of quantized KV have landed.

### 3. Attention, RoPE and quantized kernels

Former ADRs: 0067, 0176, 0122, 0123, 0127, 0125, 0186.
Detail: [03-attention-and-quantized-kernels.md](../docs/llm-inference/03-attention-and-quantized-kernels.md).

- **Fused attention (0067).** Fused scaled dot-product and flash attention through vendor helpers, with
  compiled-partition caching. The llama.cpp reference platform it names is the subject of the removal recorded in
  ADR 0183 (former ADR-0112).
- **RoPE (0176).** Multimodal RoPE follows the Hugging Face semantics, and rope math has one source instead of
  about ten hand copies.
- **ModelOpt packed inference (0122).** Packed-weight ops implement the checkpoint's own mixed-precision
  contracts.
- **Weight-only quantized GEMM (0123).** One primitive with a format-independent tensor-core main loop and
  per-format, per-activation policies.
- **Mixed-storage GEMV (0127).** A matrix-vector product over low-precision weights and float activations that
  neither widens the weights per call nor narrows the activation.
- **TensorRT-LLM parity ops (0125)** and **MoE expert capacity (0186).**

State: ADR-0067 is implemented. ADR-0176 is implemented on CPU and CUDA; one Vulkan cell is not bit-exact.
ADR-0122 is in progress and source-only for its latest batch. ADR-0123 is accepted with the NVFP4 and FP8 formats
running and the GGML, AWQ and GPTQ formats open. ADR-0127, 0125 and 0186 are accepted.

### 4. VLM pipeline and OCR

Former ADRs: 0064, 0069. Detail: [04-vlm-and-ocr.md](../docs/llm-inference/04-vlm-and-ocr.md).

A vision-language model needs three coordinated models and a growing KV cache. ADR-0064 is a pipelined,
multi-GPU system with deferred encoder release, running decode on DSP. ADR-0069 is an OCR engine abstraction with
one implementation on SameDiff that reuses the VLM preprocessing.

State: implemented. SmolDocling decodes at about 87 to 92 tokens per second in steady state on an RTX 4090.

## Related ADRs

ADR 0061 (the DSP engine decode runs on), ADR 0065 (memory), ADR 0166 (the type system the quantized formats
live in), ADR 0077 (training and PEFT), ADR 0109 (serving and the SDX runtime).

## Code citations

Source code cites the former ADRs by number and anchor, for example `ADR-0188 decision 3`. The headings that
carry those anchors are in the developer reference, and
[its index](../docs/llm-inference/README.md#legacy-anchor-index) lists every cited anchor with its file and
heading. A citation of `ADR-0111` that concerns Vulkan device management belongs to ADR 0110.
