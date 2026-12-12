# LLM and VLM inference developer reference

Detail for [ADR 0096](../../ADRs/0096%20-%20LLM%20and%20VLM%20inference.md). Read the ADR first: it states the idea, the main decisions and how they are
implemented. These files hold what a developer needs when working inside the area: the rules and invariants,
the contracts, the named types and files, the per-case decisions, the implementation state and the open work.

## Files

| File | Area | Former ADRs |
|---|---|---|
| [01-generation-and-decode.md](01-generation-and-decode.md) | Generation pipeline, decode path, session continuation, multi-position decode | 0096, 0097, 0105, 0106, MTP, 0188, 0111 |
| [02-kv-cache.md](02-kv-cache.md) | KV cache: manager facade, growable cache, INT8 KV decode | 0119, 0118, 0107 |
| [03-attention-and-quantized-kernels.md](03-attention-and-quantized-kernels.md) | Attention, RoPE, packed and quantized inference kernels | 0067, 0176, 0122, 0123, 0127, 0125, 0186 |
| [04-vlm-and-ocr.md](04-vlm-and-ocr.md) | VLM pipeline and OCR ops | 0064, 0069 |

## Keeping this current

A change to a rule goes in the section that states it. State the current rule, not the history. A change to
the idea or to a main decision also goes in the ADR. When a code comment cites a decision, cite a heading
that exists here or in the ADR.

## Legacy anchor index

Source code cites the former ADRs by number and often by an anchor. Each anchor cited from code is listed
here with the file and the heading that hold its content. A row without a file is a redirect to another
ADR.

| Legacy anchor | Citations | File | Heading |
|---|---|---|---|
| ADR-0106 Phase 2 | 26 | [01-generation-and-decode.md](01-generation-and-decode.md) | Phase 2: speculative on the substrate (ADR-0106 Phase 2) |
| ADR-0106 Phase 1 | 12 | [01-generation-and-decode.md](01-generation-and-decode.md) | Phase 1: masked substrate at B=1 x W_max (ADR-0106 Phase 1) |
| ADR-0106 Phase 2b | 8 | [01-generation-and-decode.md](01-generation-and-decode.md) | Phase 2b: single-token speculative commit (ADR-0106 Phase 2b) |
| ADR-0188 decision 3 | 22 | [01-generation-and-decode.md](01-generation-and-decode.md) | Three declarable ops (ADR-0188 decision 3) |
| ADR-0107 §prefill | 4 | [02-kv-cache.md](02-kv-cache.md) | 3. Prefill: reuse V1 whole-buffer quantise; free float buffers immediately after (ADR-0107 §prefill) |
| ADR-0111 §2 | 11 |  | Vulkan device management, not this document: see ADR 0110 |
| ADR-0111 §6 | 4 |  | Vulkan device management, not this document: see ADR 0110 |
| ADR-0111 §3 | 4 |  | Vulkan device management, not this document: see ADR 0110 |
| ADR-0111 §4 | 3 |  | Vulkan device management, not this document: see ADR 0110 |
| ADR-0111 §7 | 1 |  | Vulkan device management, not this document: see ADR 0110 |
| ADR-0111 Phase 2 | 1 |  | Vulkan device management, not this document: see ADR 0110 |
