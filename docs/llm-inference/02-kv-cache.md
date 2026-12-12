# LLM and VLM inference developer reference: kV cache: manager facade, growable cache, INT8 KV decode

This file is detail for [ADR 0096](../../ADRs/0096%20-%20LLM%20and%20VLM%20inference.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0119 | Unified KvCacheManager Facade over InGraphKvState (Hybrid-Recurrent Android Decode) | Proposed |
| ADR-0118 | Virtual-Memory-Reserved Growable KV Cache (CUDA VMM) | Proposed |
| ADR-0107 | INT8 Quantized KV Decode Path (V2) | Proposed |

## Unified KvCacheManager Facade over InGraphKvState (Hybrid-Recurrent Android Decode) (ADR-0119)

**Former status:** Proposed. Relocation-capable strategies depend on ADR-0118.

Production decode runs on `InGraphKvState`, which owns the KV and hybrid recurrent state buffers. The
`KvCacheManager` family is not reachable from Android, and Android's KV vocabulary (dtype only) is copied in five
places. Decision: `HybridRecurrentKvManagerAdapter` fronts `InGraphKvState` and is the only path by which Android
selects KV behavior.

### 1. Adapter (producer side, `samediff-llm`)
- Attention pairs use `kvNames`. Recurrent pairs (`gdnStateExtIndices`, `convStateExtIndices`) are reported through
  `stateSegments()`, a new default method on `KvCacheManager`.
- STATIC, QUANTIZED and TURBOQUANT map to existing fields with no new storage. PAGED is rejected at construction
  under frozen plans.

### 2. Plan-safety boundary (hard rule)
Under a frozen DSP plan the adapter fails closed: PAGED eviction, disk offload and host swap throw
`IllegalStateException` at `scatterNewEntries`. Relocation is safe only at `prefillWarmupAndFreeze` or `close()`.
`canRelocateNow()` derives from the state's own flags.

### 3. Android collapse
`ModelPreparationOptions.kt` becomes the single source of truth, adding `kvCacheStrategy`. Wire values 0 to 3 of
`kvQuantFormat` are unchanged.

**Implementation state:** Design only.

**Open work:** Track `InGraphKvState` lifecycle phases; add a "Cache strategy" dropdown with unsafe entries
disabled. `TieredKVCacheManager`, `BeamKVCacheManager`, `KVCacheDiskOffloader` and `KVCacheHostOffloader` stay
unwired until ADR-0118 needs them.

**Rejected alternatives:**
- An adapter over `kvNames` alone: it covers about a third of the state and drops the recurrent pairs.
- Reviving `StaticKvCacheDecodeLoop`.

## Virtual-Memory-Reserved Growable KV Cache (CUDA VMM) (ADR-0118)

**Former status:** Proposed.

STATIC decode claims KV buffers at init and never returns them; `GROWABLE` throws. Virtual address and physical
residency are coupled, and cudaMalloc-and-copy growth invalidates captured pointers. Decision: a new
`KvCacheStrategy.VMM_PAGED`, beside STATIC and PAGED, backs `GROWABLE` with reserve-then-commit CUDA VMM. Virtual
addresses never move, so captured graphs stay valid.

### Decision rules
1. `cuMemAddressReserve` the full context span per K/V per layer, mapped to a zero page. 2MB physical pages are
   committed on first append and released when the last referencing sequence frees them.
2. `PagedKVCache` page tables, refcounts and slack band are unchanged; only the block pool backing becomes VMM.
3. Admission uses `min(free_virtual_blocks, free_physical_blocks)`.
4. Unmapped slots read as zeros, so a stale kernel cannot read another request's data.
5. Fail-closed: without `cuMemCreate` (driver 11.2 or later), `VMM_PAGED` is refused. Silent fallback to eager
   allocation is not allowed.
6. `cuMemMap` and `cuMemUnmap` run only on the host between graph replays.
7. Feature flag `nd4j.kv.vmm.enabled`, default off; default on only after the DSP regression gate passes.

**Implementation state:** Design only. STATIC has landed and PAGED exists; libnd4j has no `cuMem*` calls yet.

**Open work:** Build the strategy. VMM is CUDA-first, and Windows and ROCm are out of scope for v1. Validate with
VMM arena tests, the DSP regression gate, `run-benchmark.sh --tokens 250` against STATIC, and a two-session smoke test.

**Rejected alternatives:**
- Realloc-and-copy of dense buffers: breaks captured pointers.
- Host or disk tiers as the growth mechanism: they handle overflow beyond VRAM and complement VMM.

## INT8 Quantized KV Decode Path (V2) (ADR-0107)

**Former status:** Proposed. Depends on ADR-0106.

V1 (`KvCacheStrategy.QUANTIZED`) keeps float `staticKvBuffers` as the live decode copy, so live memory does not
fall. V2 makes INT8 data and scale buffers the only persistent KV storage: quantise on write, dequantise inline on
read, free float buffers after prefill. KV is the key-value cache, GQA is grouped-query attention, and BSHD is the
`[batch, seq, heads, dim]` layout.

### 1. Write path: quantise on write (ADR-0107 §1)
- New `kvInPlaceWriteQuantisedBSHD` helper inside the attention op. An in-graph quantise node per step was rejected:
  it doubles the attention node count.
- Scale is one float32 per `(token, kv_head)`, the only granularity that supports one-token append. Per-channel and
  block-of-N scales are rejected.
- Data is `int8[B, maxKvLen, H_kv, D]`, scales `float32[B, maxKvLen, H_kv]`. The step's float K/V is never stored.

### 2. Read path: inline dequant in the GQA decode kernel (ADR-0107 §2)
- `fusedGQADecodeCuda` is extended to take int8 K and V with scales; the inner loop computes `(float)K * scaleK`.
- Dequantising to float scratch is rejected as a workaround: it restores the float footprint.
- `turbo_quant_attention` is not the read path: it needs MSE-reconstructed keys, QJL sign bits, residual norms and a
  `[D, D]` matrix that GGUF BSHD decode lacks.
- `KV_QUANT_MODE`: `INT8_KV` (default), `FP16K_INT8V` (K stays fp16, about 25% saving), `INT8K_INT4V`.

### 3. Prefill: reuse V1 whole-buffer quantise; free float buffers immediately after (ADR-0107 §prefill)
- After the V1 STEP 2 quantise, V2 closes and nulls `staticKvBuffers`. The frozen decode plan takes only
  `quantisedKvBuffers` and `kvScaleBuffers`. The free step is Java-only.
- The one surviving float buffer is the transient `[1,1,H_kv,D]` view inside each attention op.

### 4. CUDA-graph capture (ADR-0107 §4)
- Fixed allocations, stable device pointers and a device-scalar `cachePosition` keep the path CUDA-graph safe. The
  source finds no capture hazard.

### 5. ADR-0106 substrate contract (ADR-0107 §5)
- INT8 is first-class in the multi-position substrate: `fusedGQADecodeQuantisedCuda` takes int8 `keyQ` and `valQ`,
  float scales `[B, seqK, H_kv]` and the `[B, 1, W, seqK]` mask, applied before softmax. The float kernel stays for
  CPU and non-quantised use.

### 6. Accuracy and acceptance gates (ADR-0107 §6)
- `skipLastLayersQuantised` (default 1) keeps the last N layers in float16. Expected greedy mismatch is about 10% at
  INT8 and about 5% with `FP16K_INT8V`.
- Gates for "done": DSP regression batch (1590 tests, 0 failures, 0 errors); Qwen 0.8B, 250 tokens, at least 90%
  greedy match with fp16 (95% for `FP16K_INT8V`); `lateSteady tok/s` within ±3%; `staticKvBuffers == null` after
  freeze; `DspPlanAssertions.assertPointerStable(executor)` passes; `TestQuantisedKvDecodeV2` on CPU (within 1e-2)
  and CUDA.

### 7. Rotating KV (ADR-0107 §7)
- The V1 guard rejecting `QUANTIZED` with rotating KV (`GenerationPipeline.java:1207`) stays. Lifting it needs
  `RotatingKvSlotMap.physicalSlotFor(globalPos)` as the write position; this is a follow-up ADR.

### 8. Migration from V1 (ADR-0107 §8)
- Survives: `isQuantizedKv`, `KvCacheStrategy.QUANTIZED`, `quantizedKvBuffers`, `kvScaleBuffers`, float
  `fusedGQADecodeCuda` and `kvInPlaceWriteBSHD`. Superseded: V1's float-buffer retention and float decode loop.
  The migration is one-way.

### 9. Implementation plan (ADR-0107 §9)
- Six phases: write helper; CUDA-only read kernel in `FlashAttentionHelper`; Java wiring in `GenerationPipeline.java`
  and `InGraphKvState.java`; substrate grid mask (after ADR-0106 Phase 1); `KV_QUANT_MODE`; skip-last-layer guard.

### Amendment: INT4 caches through `dot_product_attention_v2` (ADR-0107 amendment)
- `setKvQuantFormat` accepts `KVCacheQuantize.FORMAT_INT4` (3); `kvResolveFp8Format` resolves it to
  `KV_RESOLVED_INT4`. A format no reader decodes still throws.
- Layout: byte `j` packs elements `(2j, 2j+1)`; the low nibble is the even element as code + 8, codes clamped to
  [-7, 7], scale = absmax / 7. An odd row's missing element is code 0. A row is `ceil(headDim / 2)` bytes, plus a
  FLOAT32 scale when row-inline. This supersedes the earlier zero-padded layout; at headDim 64 a row is 36 bytes
  against INT8's 68.
- Widths come from `kvRowCodeBytes` and `kvQuantizedRowWidth` (`kv_cache_quantize.h`), mirrored in Java as
  `KVCacheQuantize`. `kvPackInt4`, `kvUnpackInt4`, `kvInt4Code` and `kvDequantizeInt4` serve every INT4 path;
  `kv_cache_dequantize` requires `rowLen` for INT4.

### Amendment: multi-row windows (W >= 1) over quantised caches (ADR-0107 amendment)
- Windows `[batch, W, kvHeads, headDim]` are accepted on INT8, FP8 and INT4 caches in the fused and masked routes.
  Decode is W = 1; a verify window is W = K + 1 (ADR-0106).
- Write: window row `w` goes to cache row `cachePosition + w`, bit-exact with `kv_cache_quantize`; positions outside
  `[0, maxKvLen)` are skipped.
- Read: a query row attends its prefix, capped at `cachePosition + qi + 1` when causal; its own row comes from the
  float window and the rest from the quantised cache. A causal W-row call equals W chained single-token calls, so
  verify windows are lossless.
- Compiled lanes (`AttentionContract`, `AttentionStageHooks`, `AttentionRegionMapping`) decline every INT8-stored KV
  form at any W. The MTP predictor's cache stays float (decision G3).
- Tests: `Fp8KvAttentionReaderTest`, `TestQuantizedKvCacheManager`, `TestQuantizedKVCache`,
  `TestSpeculativeQuantizedKvOracle`.

**Implementation state:** Proposed; V1 has landed. V2 paths, Java wiring and phases 1 to 6 are design only. The
amendments carry no separate status.
**Open work:** phases 1 to 6, the section 6 gates, and the rotating-KV follow-up.
**Rejected alternatives:** `turbo_quant_attention` as read path; in-graph quantise node per step; block-of-N scales;
dequantise-to-scratch.
