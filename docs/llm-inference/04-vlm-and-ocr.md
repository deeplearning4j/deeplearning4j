# LLM and VLM inference developer reference: vLM pipeline and OCR ops

This file is detail for [ADR 0096](../../ADRs/0096%20-%20LLM%20and%20VLM%20inference.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0064 | VLM Inference Pipeline | Implemented |
| ADR-0069 | OCR Operations | Implemented |

## VLM Inference Pipeline (ADR-0064)

**Former status:** Implemented.

VLMs need three coordinated models and a growing KV cache. The decision is a pipelined, multi-GPU VLM system
with deferred encoder release and DynamicShapePlan integration.

### Loading and placement (ADR-0064)

- `MultiPartModelLoader.load` loads `vision_encoder.sdz`, `embed_tokens.sdz` and `decoder.sdz` as separate SameDiff
  graphs.
- The decoder goes on the largest GPU (`selectBestGpu()`), the encoder on the next-best.

### Deferred encoder release (ADR-0064)

The encoder graph and constants are closed after all pages are encoded.

### Decode loop and memory (ADR-0064)

- The decoder runs under DynamicShapePlan each token. A selected `GraphExecutionMode` is a complete path; failure is
  a hard error, never a fallback.
- One persistent array per slot is reused. All intermediate arrays are explicitly closed, because GC-based cleanup
  is broken (PhantomRef strong reference cycle).

**Implementation state:** Implemented. SmolDocling on an RTX 4090 decodes at about 87-92 tok/s steady state.

**Open work:** the source states no open items. Recorded costs: single-GPU serialisation and dependence on
pre-exported `.sdz` models.

## OCR Operations (ADR-0069)

**Former status:** Implemented.

The decision is an OCR engine abstraction with a DeepSeek implementation on SameDiff, reusing the VLM preprocessing.

### Engine contract (ADR-0069)

- `AbstractOCREngine` declares `initialize()`, `recognize(File)`, `recognize(BufferedImage)`,
  `getSupportedLanguages()` and `close()`. `OCRResult` holds `regions`, `fullText` and `confidence`.
- `DeepSeekOCREngine` imports `vision_encoder.onnx` and `text_decoder.onnx` through `OnnxFrameworkImporter`.
  Images are resized to `imageSize` (default 1024) and ImageNet-normalized. Languages are model-dependent.

**Implementation state:** Implemented.

**Open work:** the source states no open items. Recorded costs: 2-5GB models, unsupported ONNX ops blocking
loading, and accuracy variability by document type.
