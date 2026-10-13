/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Paul Dubs
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_dot_product_attention_v2)

#include <math/templatemath.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/reverse.h>
#include <graph/DspDeviceDispatch.h>
#include <ops/declarable/helpers/kv_scatter.h>
#include <ops/declarable/helpers/kv_cache_quantize.h>
#include <graph/DspDiagnostics.h>
#include <helpers/AttentionHelper.h>
#include <helpers/FlashAttentionHelper.h>
#include <helpers/AttentionWorkspace.h>
#include <cmath>
#include <memory>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(dot_product_attention_v2, -2, -1, false, -2, -2) {
  auto queriesOrig = INPUT_VARIABLE(0);
  auto valuesOrig = INPUT_VARIABLE(1);

  REQUIRE_TRUE(queriesOrig->rankOf() >= 2 && queriesOrig->rankOf() <= 4, 0,
               "dot_product_attention_v2: Input rank must be 2, 3, or 4, got %i", queriesOrig->rankOf());
  REQUIRE_TRUE(queriesOrig->isR(), 0,
               "dot_product_attention_v2: queries must be floating-point/real type, got %i",
               static_cast<int>(queriesOrig->dataType()));
  REQUIRE_TRUE(valuesOrig->isR(), 0,
               "dot_product_attention_v2: values must be floating-point/real type, got %i",
               static_cast<int>(valuesOrig->dataType()));

  // Track reshaped arrays for cleanup
  NDArray* queries = nullptr;
  NDArray* values = nullptr;
  NDArray* keys = nullptr;
  NDArray* qMask = nullptr;
  NDArray* vMask = nullptr;
  bool reshapedQ = false;
  bool promotedV = false;
  // promotedKPtr captures the allocated reshape result so cleanup can free it
  // even after `keys` is overwritten by `keys = keyCache` in the KV-cache path.
  NDArray* promotedKPtr = nullptr;
  // Sliced attention bias (allocated when prefill bias is wider than K seq dim)
  NDArray* slicedBiasOwner = nullptr;

  // Auto-promote V from 3D to 4D when Q is 4D (GGUF models may pass flat V before head split)
  if (queriesOrig->rankOf() == 4 && valuesOrig->rankOf() == 3) {
    auto headDim = queriesOrig->sizeAt(3);
    auto vDim = valuesOrig->sizeAt(2);
    REQUIRE_TRUE(vDim % headDim == 0, 0,
                 "dot_product_attention_v2: V dim %lld must be divisible by Q headDim %lld for auto-reshape",
                 (long long)vDim, (long long)headDim);
    auto numKvHeads = vDim / headDim;
    std::vector<sd::LongType> vShape4d = {valuesOrig->sizeAt(0), valuesOrig->sizeAt(1), numKvHeads, headDim};
    valuesOrig = valuesOrig->reshape('c', vShape4d);
    promotedV = true;
  }

  REQUIRE_TRUE(queriesOrig->rankOf() == valuesOrig->rankOf(), 0,
               "dot_product_attention_v2: Queries and values must have same rank, got %i vs %i",
               queriesOrig->rankOf(), valuesOrig->rankOf());

  bool isRank4 = (queriesOrig->rankOf() == 4);

  // Handle rank 2 inputs by adding batch dimension
  if(queriesOrig->rankOf() == 2) {
    reshapedQ = true;
    std::vector<sd::LongType> qShape = {1, queriesOrig->sizeAt(0), queriesOrig->sizeAt(1)};
    std::vector<sd::LongType> vShape = {1, valuesOrig->sizeAt(0), valuesOrig->sizeAt(1)};
    queries = queriesOrig->reshape('c', qShape);
    values = valuesOrig->reshape('c', vShape);
  } else {
    queries = queriesOrig;
    values = valuesOrig;
  }

  // Handle keys - defaults to values if not provided
  auto keysOrig = block.width() > 2 ? INPUT_VARIABLE(2) : valuesOrig;
  if(reshapedQ && block.width() > 2) {
    std::vector<sd::LongType> kShape = {1, keysOrig->sizeAt(0), keysOrig->sizeAt(1)};
    keys = keysOrig->reshape('c', kShape);
  } else if(reshapedQ) {
    keys = values;  // keys defaults to values
  } else {
    keys = keysOrig;
  }

  // Auto-promote K from 3D to 4D when Q is 4D (symmetric with V promotion)
  bool promotedK = false;
  if (isRank4 && keys->rankOf() == 3) {
    auto headDim = queriesOrig->sizeAt(3);
    auto kDim = keys->sizeAt(2);
    if (kDim % headDim == 0) {
      auto numKvHeads = kDim / headDim;
      std::vector<sd::LongType> kShape4d = {keys->sizeAt(0), keys->sizeAt(1), numKvHeads, headDim};
      keys = keys->reshape('c', kShape4d);
      promotedK = true;
      // Save the reshape allocation immediately. `keys` may be overwritten later
      // (e.g. by `keys = keyCache` in the in-place KV-cache path). Cleanup MUST
      // free this pointer, not whatever `keys` holds at cleanup time.
      promotedKPtr = keys;
    }
  }

  REQUIRE_TRUE(keys->isR(), 0,
               "dot_product_attention_v2: keys must be floating-point/real type, got %i",
               static_cast<int>(keys->dataType()));

  // Handle masks - check for empty arrays as well as nullptr
  auto qMaskOrig = block.width() > 3 ? INPUT_VARIABLE(3) : nullptr;
  auto vMaskOrig = block.width() > 4 ? INPUT_VARIABLE(4) : nullptr;

  // Treat empty arrays as no mask
  if(qMaskOrig != nullptr && qMaskOrig->isEmpty()) {
    qMaskOrig = nullptr;
  }
  if(vMaskOrig != nullptr && vMaskOrig->isEmpty()) {
    vMaskOrig = nullptr;
  }

  // Reshape masks if needed: a rank-2 mask of a rank-2 (batchless) call gains the unit batch
  // axis; a rank-1 mask ([seqQ] / [seqKV]) already broadcasts and is used as is.
  // The reshape results are owned here (freed at cleanup whatever qMask/vMask point to then).
  NDArray* qMaskReshaped = nullptr;
  NDArray* vMaskReshaped = nullptr;
  if(qMaskOrig != nullptr && reshapedQ && qMaskOrig->rankOf() == 2) {
    std::vector<sd::LongType> qmShape = {1, qMaskOrig->sizeAt(0), qMaskOrig->sizeAt(1)};
    qMaskReshaped = qMaskOrig->reshape('c', qmShape);
    qMask = qMaskReshaped;
  } else {
    qMask = qMaskOrig;
  }

  if(vMaskOrig != nullptr && reshapedQ && vMaskOrig->rankOf() == 2) {
    std::vector<sd::LongType> vmShape = {1, vMaskOrig->sizeAt(0), vMaskOrig->sizeAt(1)};
    vMaskReshaped = vMaskOrig->reshape('c', vmShape);
    vMask = vMaskReshaped;
  } else {
    vMask = vMaskOrig;
  }

  // Optional additive attention bias (input 5) for ONNX-style relative position bias / attn mask.
  // We intentionally infer this at runtime from tensor shape only; importer-time .arr/.shape is unreliable.
  // If input 6 is present, input 5 is treated as KV cache input instead.
  NDArray* attentionBias = nullptr;
  auto extraInput = block.width() > 5 ? INPUT_VARIABLE(5) : nullptr;
  auto extraInput2 = block.width() > 6 ? INPUT_VARIABLE(6) : nullptr;
  // Rank guard: empty/rank-0 arrays may lose the EMPTY flag through DSP wiring
  if (extraInput != nullptr && extraInput->rankOf() < 2) extraInput = nullptr;
  if (extraInput2 != nullptr && extraInput2->rankOf() < 2) extraInput2 = nullptr;
  if (extraInput != nullptr && !extraInput->isEmpty() &&
      (extraInput2 == nullptr || extraInput2->isEmpty())) {
    // Every shape the helpers read (and the backward reduces dL/dBias over) is a bias: broadcast
    // batch/head/query axes, a cache-sized key axis and the ONNX [..., Tv, Tq] ordering. Matching
    // only an exact [..., Tq, Tv] / [..., Tv, Tq] tail silently dropped a per-head [1, h, 1, Tv]
    // or a query-broadcast bias from the forward while the backward still differentiated it.
    // queries/values are rank 3 [b, seq, f] (a batchless call already lifted) or rank 4 BSHD.
    const sd::LongType biasHeads = isRank4 ? queries->sizeAt(2) : 1;
    if (FlashAttentionHelper::isAttentionBiasShape(extraInput, queries->sizeAt(0), biasHeads,
                                                   queries->sizeAt(1), values->sizeAt(1))) {
      attentionBias = extraInput;
    }
  }

  // In-place KV cache write: when cache_position (input 7) is present along with
  // keyCache (input 5) and valueCache (input 6), write current K/V at that position
  // in the cache buffers and use the full buffers for attention.
  auto cachePosInput = block.width() > 7 ? INPUT_VARIABLE(7) : nullptr;
  if (cachePosInput != nullptr && (cachePosInput->isEmpty() || cachePosInput->lengthOf() == 0)) cachePosInput = nullptr;

  bool useInPlaceKv = false;
  NDArray* keyCache = nullptr;
  NDArray* valueCache = nullptr;
  NDArray* currentKeyWindow = nullptr;
  NDArray* currentValueWindow = nullptr;
  const void* currentKvPosition = nullptr;

  if (extraInput != nullptr && !extraInput->isEmpty() && extraInput->rankOf() >= 2 &&
      extraInput2 != nullptr && !extraInput2->isEmpty() && extraInput2->rankOf() >= 2) {
    keyCache = extraInput;
    valueCache = extraInput2;
    useInPlaceKv = (cachePosInput != nullptr);
  }

  // V2 QUANTIZED path: detect INT8 key cache → quantised-on-write + quantised attention read.
  // The quantised scale caches are threaded through input[9] (keyScale) and input[10] (valScale).
  // When keyCache is INT8, the float K/V tensors (keys, values) are quantised into the INT8
  // caches at cachePosition, then the quantised GQA decode kernel is used for attention.
  NDArray* keyScaleCache = block.width() > 9 ? INPUT_VARIABLE(9) : nullptr;
  NDArray* valScaleCache = block.width() > 10 ? INPUT_VARIABLE(10) : nullptr;
  if (keyScaleCache != nullptr && keyScaleCache->isEmpty()) keyScaleCache = nullptr;
  if (valScaleCache != nullptr && valScaleCache->isEmpty()) valScaleCache = nullptr;

  // Determine if this is a V2 quantised call: keyCache is INT8.
  // ADR 0107 V2 ROW-INLINE SCALE: with inputs 9/10 absent, every INT8 cache row is
  // [headDim values | FLOAT32 scale] (last dim headDim + 4), so the scale travels with its row.
  // Non-empty inputs 9/10 are separate FLOAT32 [batch, maxKvLen, kvHeads] scale caches over an
  // INT8 [batch, maxKvLen, kvHeads, headDim] cache.
  bool useQuantisedKv = (keyCache != nullptr && keyCache->dataType() == DataType::INT8);

  // ADR 0107 V2 diagnosis: record whether the quantised-KV path is taken at each call.
  // At CUDA-graph capture the taken branch is baked into the replayed graph, so a capture-time
  // useQuant=0 on an INT8 cache means the frozen plan will forever run the float-on-INT8 path.
  if (DSP_DIAG_ENABLED(KV_CACHE)) {
    int kcDt = keyCache != nullptr ? (int)keyCache->dataType() : -1;
    int in9 = block.width() > 9 ? (INPUT_VARIABLE(9)->isEmpty() ? 0 : 1) : -1;
    int in10 = block.width() > 10 ? (INPUT_VARIABLE(10)->isEmpty() ? 0 : 1) : -1;
    DSP_DIAG(KV_CACHE,
             "dpa_v2 width=%d keyCacheDt=%d in9=%d in10=%d keyScale=%s valScale=%s useQuant=%d",
             (int)block.width(), kcDt, in9, in10,
             keyScaleCache ? "set" : "null", valScaleCache ? "set" : "null",
             useQuantisedKv ? 1 : 0);
  }

  if (useInPlaceKv) {
    // CUDA graph compatible: kvInPlaceWriteBSHD / kvInPlaceWriteQuantisedBSHD reads
    // cache_position from a device-side pointer. The pointer ADDRESS is baked into the
    // graph at capture time; only the VALUE changes between replays (updated via D2D staging).
    currentKvPosition = sd::graph::dspBufferConst(cachePosInput);
    const void* cachePosPtr = currentKvPosition;

    // Keep the producer tensors available to the direct GQA attention kernel.
    // The cache scatter remains the write-back for future invocations, while this
    // invocation reads its own current window without a read-after-write dependency.
    // The window also bounds attention to the written cache prefix, so rank-3 [batch, seq,
    // features] calls carry it too (FlashAttentionHelper runs them as single-head rank 4).
    const int kvRank = isRank4 ? 4 : 3;
    if (!useQuantisedKv && queries->rankOf() == kvRank && keys->rankOf() == kvRank
        && values->rankOf() == kvRank && keyCache->rankOf() == kvRank && valueCache->rankOf() == kvRank) {
      currentKeyWindow = keys;
      currentValueWindow = values;
    }
    if (DSP_DIAG_ENABLED(KV_CACHE)) {
      DSP_DIAG(KV_CACHE,
               "dpa_current_window inPlace=%d rank4=%d quant=%d pos=%d "
               "qSeq=%lld currentKRank=%d currentKSeq=%lld currentKHeads=%lld currentKDim=%lld "
               "cacheSeq=%lld cacheHeads=%lld cacheDim=%lld",
               useInPlaceKv ? 1 : 0, isRank4 ? 1 : 0, useQuantisedKv ? 1 : 0,
               currentKvPosition != nullptr ? 1 : 0,
               (long long)queries->sizeAt(1),
               currentKeyWindow != nullptr ? currentKeyWindow->rankOf() : -1,
               currentKeyWindow != nullptr && currentKeyWindow->rankOf() > 1
                   ? (long long)currentKeyWindow->sizeAt(1) : -1LL,
               currentKeyWindow != nullptr && currentKeyWindow->rankOf() > 2
                   ? (long long)currentKeyWindow->sizeAt(2) : -1LL,
               currentKeyWindow != nullptr && currentKeyWindow->rankOf() > 3
                   ? (long long)currentKeyWindow->sizeAt(3) : -1LL,
               (long long)keyCache->sizeAt(1),
               keyCache->rankOf() > 2 ? (long long)keyCache->sizeAt(2) : -1LL,
               keyCache->rankOf() > 3 ? (long long)keyCache->sizeAt(3) : -1LL);
    }

    if (useQuantisedKv) {
      // V2 QUANTIZED: quantise the current-step K/V rows (model dtype, any float type) into the
      // INT8 caches at cachePosition. keys/values keep pointing at those rows: the quantised read
      // below takes them as its current window instead of reading back the row just scattered.
      REQUIRE_TRUE(isRank4 && keys->rankOf() == 4 && values->rankOf() == 4 && queries->sizeAt(1) == 1 &&
                       keys->sizeAt(1) == 1 && values->sizeAt(1) == 1,
                   0,
                   "dot_product_attention_v2: the INT8 KV cache supports rank-4 single-token decode only "
                   "([batch, 1, heads, headDim] queries/keys/values); got query rank %i seq %lld, key rank %i "
                   "seq %lld, value rank %i seq %lld",
                   queries->rankOf(), (long long)queries->sizeAt(1), keys->rankOf(), (long long)keys->sizeAt(1),
                   values->rankOf(), (long long)values->sizeAt(1));
      helpers::kvInPlaceWriteQuantisedBSHD(keyCache, keyScaleCache, keys, cachePosPtr, block.launchContext());
      helpers::kvInPlaceWriteQuantisedBSHD(valueCache, valScaleCache, values, cachePosPtr, block.launchContext());
    } else {
      // Float path (unchanged)
      // Write current K/V at cache_position in the buffers (in-place).
      // kvInPlaceWriteBSHD handles both rank-4 BSHD and rank-3 BSF layouts.
      helpers::kvInPlaceWriteBSHD(keyCache, keys, cachePosPtr, block.launchContext());
      helpers::kvInPlaceWriteBSHD(valueCache, values, cachePosPtr, block.launchContext());
    }

    // Use full cache buffers as K/V for attention (float path only; quantised handled below)
    if (!useQuantisedKv) {
      keys = keyCache;
      values = valueCache;
    }

    // Check for attention bias at input[8] when KV cache is active.
    // This is separate from the input[5] bias path (which is skipped when input[5] is keyCache).
    auto kvCacheBias = block.width() > 8 ? INPUT_VARIABLE(8) : nullptr;
    if (kvCacheBias != nullptr && kvCacheBias->isEmpty()) kvCacheBias = nullptr;
    if (kvCacheBias != nullptr) {
      attentionBias = kvCacheBias;
    }
  }

  // Fallback: when KV caches are empty (prefill) but attention bias is at input[8],
  // it was never read above because the useInPlaceKv block was skipped.
  // This happens during GGUF prefill: empty KV cache placeholders at input[5,6],
  // cache_position at input[7], and causal mask at input[8].
  if (attentionBias == nullptr && block.width() > 8) {
    auto prefillBias = INPUT_VARIABLE(8);
    if (prefillBias != nullptr && !prefillBias->isEmpty() && prefillBias->rankOf() >= 2) {
      // The bias at input[8] is sized for the full KV cache (maxKvLen), but during
      // prefill the raw K has only seqLen positions (no cache). Check if the bias
      // last dim matches K's seq dim — if not, slice it or fall back to built-in causal.
      auto biasLastDim = prefillBias->sizeAt(prefillBias->rankOf() - 1);
      auto kSeqDim = keys->sizeAt(isRank4 ? 1 : 1);
      if (biasLastDim == kSeqDim) {
        attentionBias = prefillBias;
      } else if (biasLastDim > kSeqDim) {
        // Bias is wider than K (designed for full cache) — slice to [.., Tq, kSeqDim]
        // Use subarray to take only the first kSeqDim columns
        std::vector<LongType> sliceIdx;
        for (int d = 0; d < prefillBias->rankOf() - 1; d++) {
          sliceIdx.push_back(0);
          sliceIdx.push_back(prefillBias->sizeAt(d));
        }
        sliceIdx.push_back(0);
        sliceIdx.push_back(kSeqDim);
        // Preserve batch/head/query axes, including the single-token [1,1,1,1] case.
        auto* slicedBias = (*prefillBias)(sliceIdx, true);
        if (slicedBias->dataType() != queries->dataType()) {
          // Keep only the view here: the stride-aware assign below converts directly
          // into the persistent, C-contiguous dpa_v2_biasCast workspace buffer.
          // Duplicating first would allocate a redundant full-size source-dtype bias.
          // Retain the view until op cleanup; its storage belongs to prefillBias.
          slicedBiasOwner = slicedBias;
        } else {
          // Preserve the existing contiguous preparation for same-dtype bias.
          // dup() already returns an owned, populated NDArray*; take it directly.
          // Wrapping it in `new NDArray(...)` would allocate independent uninitialized
          // storage instead of the contiguous copy, feeding attention zeros.
          slicedBiasOwner = slicedBias->dup();
          delete slicedBias;
        }
        attentionBias = slicedBiasOwner;
      }
      // else biasLastDim < kSeqDim: unexpected, skip bias
    }
  }

  // Get arguments - T_ARG order: scale, dropout
  const double scaleArg = block.numT() > 0 ? T_ARG(0) : 1.0;
  double scale = scaleArg;
  const double dropout = block.numT() > 1 ? T_ARG(1) : 0.0;

  // Auto scale when scale <= 0: 1/sqrt(headDim or dim)
  if (scale <= 0.0) {
    auto dim = isRank4 ? queries->sizeAt(3) : queries->sizeAt(2);
    scale = 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(dim));
  }

  // B_ARG order: useCausalMask, training, useFlashAttention
  auto useCausalMask = block.numB() > 0 ? B_ARG(0) : false;
  auto training = block.numB() > 1 ? B_ARG(1) : false;
  auto useFlashAttention = block.numB() > 2 ? B_ARG(2) : true;

  // T_ARG(1) is the DROP probability p (Java "dropoutProbability"): a weight is kept with
  // probability 1 - p and a kept weight is scaled by 1 / (1 - p). Dropout applies only in
  // training; at inference (or p == 0) the weights are used as-is and the dropout mask output,
  // when present, is all ones. The keep mask is seeded from this context's RandomGenerator (the
  // framework RNG state the executioner copies in from Nd4j.getRandom()), which then advances by
  // one step per draw - see FlashAttentionHelper::forwardMasked.
  REQUIRE_TRUE(dropout >= 0.0 && dropout <= 1.0, 0,
               "dot_product_attention_v2: the dropout (drop) probability must be in [0, 1], got %f", dropout);
  const bool applyDropout = training && dropout > 0.0;

  // Get output variables. The DSP executor may leave inference-only auxiliary
  // outputs null when their logical values are not consumed; preserve output
  // numbering while allowing the fused path to avoid quadratic allocations.
  // The output count is the fastpath output count, or the shape function's (3, or 4 with the
  // dropout mask when p > 0) when the outputs live in the variable space.
  const int numOutputs = block.outputWidth() > 0 ? static_cast<int>(block.outputWidth()) : (dropout > 0.0 ? 4 : 3);
  auto applyScoresOut = OUTPUT_VARIABLE(0);
  NDArray* attentionScores = numOutputs > 1 ? OUTPUT_VARIABLE(1) : nullptr;
  NDArray* attentionLogits = numOutputs > 2 ? OUTPUT_VARIABLE(2) : nullptr;
  NDArray* dropoutMask = numOutputs > 3 ? OUTPUT_VARIABLE(3) : nullptr;
  if (attentionScores != nullptr && attentionScores->isEmpty()) attentionScores = nullptr;
  if (attentionLogits != nullptr && attentionLogits->isEmpty()) attentionLogits = nullptr;
  if (dropoutMask != nullptr && dropoutMask->isEmpty()) dropoutMask = nullptr;

  // Reshape outputs for rank 2 case
  if(reshapedQ) {
    applyScoresOut->reshapei('c', {1, applyScoresOut->sizeAt(0), applyScoresOut->sizeAt(1)});
    if (attentionLogits != nullptr) {
      attentionLogits->reshapei('c', {1, attentionLogits->sizeAt(0), attentionLogits->sizeAt(1)});
    }
    if (attentionScores != nullptr) {
      attentionScores->reshapei('c', {1, attentionScores->sizeAt(0), attentionScores->sizeAt(1)});
    }
    if (dropoutMask != nullptr) {
      dropoutMask->reshapei('c', {1, dropoutMask->sizeAt(0), dropoutMask->sizeAt(1)});
    }
  }

  // Setup FlashAttentionHelper config. An auto scale (<= 0) is left to the helpers, which
  // compute 1/sqrt(dim) in double; the backward does the same, so both use the identical scale.
  FlashAttentionHelper::Config config;
  config.scale = scaleArg > 0.0 ? static_cast<float>(scaleArg) : 0.0f;
  config.isCausal = useCausalMask;
  config.dropout = 0.0;
  if (isRank4) {
    // Rank 4: [batch, seq, numHeads, headDim] (BSHD format)
    config.numHeads = queries->sizeAt(2);
    config.numKvHeads = keys->sizeAt(2);
  } else {
    config.numHeads = 1;
    config.numKvHeads = 1;
  }
  config.currentKeyWindow = currentKeyWindow;
  config.currentValueWindow = currentValueWindow;
  config.currentKvPosition = currentKvPosition;

  // Treat empty or scalar arrays as no mask
  // SameDiff may create empty placeholders or rank-0 scalar arrays for null inputs
  if(qMask != nullptr && (qMask->isEmpty() || qMask->rankOf() == 0)) {
    qMask = nullptr;
  }
  if(vMask != nullptr && (vMask->isEmpty() || vMask->rankOf() == 0)) {
    vMask = nullptr;
  }

  bool hasInputMasks = (qMask != nullptr) || (vMask != nullptr);
  bool hasAttentionBias = (attentionBias != nullptr && !attentionBias->isEmpty());

  // CAPTURE SAFETY: Additive bias/mask can arrive as BOOL/INT from importer graphs and must
  // be cast to query dtype for arithmetic in the helper path. A call-local unique_ptr would
  // be freed after this block, but CUDA graph capture records the device address. On every
  // replay that address would be stale (freed memory). Use a persistent AttentionWorkspace
  // buffer instead — its device address is stable across capture/replay cycles. The buffer is
  // only reallocated when the shape or dtype changes (workspace internally checks shape-key).
  if (hasAttentionBias && attentionBias->dataType() != queries->dataType()) {
    auto* workspace = AttentionWorkspace::getInstance();
    std::vector<sd::LongType> biasShapeVec(
        attentionBias->shapeOf(), attentionBias->shapeOf() + attentionBias->rankOf());
    NDArray* biasCastBuf = workspace->getBuffer(
        "dpa_v2_biasCast", biasShapeVec, queries->dataType(), block.launchContext());
    biasCastBuf->assign(attentionBias);
    attentionBias = biasCastBuf;
  }

  // V2 QUANTIZED decode read: the INT8 caches were written above. Q, the current K/V window, the
  // bias and the output stay in the query dtype; only the cache rows are INT8, dequantized with
  // their FLOAT32 scales inside the kernel. This runs before the K/V auto-cast below so a window
  // cast can use persistent workspace buffers (same capture-safety rule as the bias cast above).
  // qMask, vMask and training dropout follow the float route's forwardMasked contract exactly
  // (FlashAttentionHelper::forwardMaskedQuantised); without them the fused kernel runs alone.
  if (useQuantisedKv && useInPlaceKv) {
    REQUIRE_TRUE(applyScoresOut->dataType() == queries->dataType(), 0,
                 "dot_product_attention_v2: the INT8 KV cache path writes the query dtype %i, got output dtype %i",
                 static_cast<int>(queries->dataType()), static_cast<int>(applyScoresOut->dataType()));
    auto* workspace = AttentionWorkspace::getInstance();
    auto windowInQueryType = [&](NDArray* window, const char* bufferKey) -> NDArray* {
      if (window->dataType() == queries->dataType()) return window;
      std::vector<sd::LongType> windowShape(window->shapeOf(), window->shapeOf() + window->rankOf());
      NDArray* castBuf = workspace->getBuffer(bufferKey, windowShape, queries->dataType(), block.launchContext());
      castBuf->assign(window);
      return castBuf;
    };
    NDArray* keyWindow = windowInQueryType(keys, "dpa_v2_quantKeyWindowCast");
    NDArray* valueWindow = windowInQueryType(values, "dpa_v2_quantValueWindowCast");
    NDArray* quantBias = hasAttentionBias ? attentionBias : nullptr;

    if (!hasInputMasks && !applyDropout) {
      // No masks and no training dropout: the single fused quantised decode kernel, nothing else.
#if defined(__CUDACC__) || defined(SD_CUDA)
      fusedGQADecodeQuantisedCuda(queries, keyCache, keyScaleCache, valueCache, valScaleCache, applyScoresOut, scale,
                                  block.launchContext(), quantBias, keyWindow, valueWindow, currentKvPosition,
                                  attentionScores, attentionLogits);
#else
      helpers::fusedGQADecodeQuantisedCpu(queries, keyCache, keyScaleCache, valueCache, valScaleCache, applyScoresOut,
                                          scale, quantBias, block.launchContext(), keyWindow, valueWindow,
                                          currentKvPosition, attentionScores, attentionLogits);
#endif
      if (dropoutMask != nullptr) {
        // No dropout was applied (inference or p == 0): every weight is kept.
        double one = 1.0;
        dropoutMask->assign(one);
      }
    } else {
      // Masks and/or training dropout: the float in-place forwardMasked contract over the INT8
      // caches (key mask -> exclusion bias added to the bias, dropout keep mask + 1 / (1 - p),
      // query mask on the returned weights), through the same shared helpers.
      config.currentKeyWindow = keyWindow;
      config.currentValueWindow = valueWindow;
      FlashAttentionHelper::QuantisedKv quantisedKv;
      quantisedKv.keyCache = keyCache;
      quantisedKv.keyScaleCache = keyScaleCache;
      quantisedKv.valueCache = valueCache;
      quantisedKv.valueScaleCache = valScaleCache;
      FlashAttentionHelper::forwardMaskedQuantised(queries, quantisedKv, applyScoresOut, config, qMask, vMask, dropout,
                                                   training, block.randomGenerator(), attentionScores, attentionLogits,
                                                   dropoutMask, block.launchContext(), quantBias);
    }

    // The rank-4 single-token requirement above rules out the rank-2 reshape and K/V casts, so
    // only the auto-promotion and sliced-bias allocations can be live here.
    if (promotedV) delete valuesOrig;
    if (promotedK) delete promotedKPtr;
    if (slicedBiasOwner != nullptr) delete slicedBiasOwner;
    return sd::Status::OK;
  }

  // Auto-cast K/V to match Q dtype when they differ (e.g. FusedRoPE promotes
  // Q/K to FLOAT while V stays HALF, or GraphOptimizer strips type casts).
  // This mirrors how MmulHelper handles mixed dtypes via pickPairwiseResultType.
  // Without this, CUDA kernels would reinterpret_cast the wrong dtype → silent corruption.
  NDArray* keysCastOwner = nullptr;
  NDArray* valuesCastOwner = nullptr;
  // Save pre-cast pointers for reshape cleanup (reshapedQ path).
  // After cast, `keys`/`values` will point to new allocations, but the
  // reshapedQ cleanup must still delete the original reshape results.
  NDArray* keysPreCast = keys;
  NDArray* valuesPreCast = values;
  if (keys->dataType() != queries->dataType()) {
    keysCastOwner = keys->cast(queries->dataType());
    keys = keysCastOwner;
  }
  if (values->dataType() != queries->dataType()) {
    valuesCastOwner = values->cast(queries->dataType());
    values = valuesCastOwner;
  }

  // One contract on every route (CPU, CUDA; the oneDNN sdpa helper matches it):
  //  - no masks and no training dropout: the flash helper (additive bias supported);
  //  - otherwise forwardMasked, with or without an in-place KV cache: logits = scale * Q K^T +
  //    bias + exclusion(vMask) (-inf for a masked key, added before the causal exclusion and the
  //    softmax), a fully masked row gives zero weights and a zero output, training dropout
  //    keeps a weight with probability 1 - p and scales it by 1 / (1 - p), and qMask multiplies
  //    the returned weights. The INT8 cache returned above, so the caches here are float.
  // useFlashAttention (B_ARG(2)) selected between two identical helper calls; it stays accepted
  // for graph compatibility and no longer changes the result.
  (void)useFlashAttention;
  if (!hasInputMasks && !applyDropout) {
    // Materialize auxiliary arrays when demanded by the graph. The DSP executor supplies
    // shape-preserving empty placeholders for dead inference-only outputs; the fused helper
    // treats those placeholders as not requested and avoids quadratic storage.
    FlashAttentionHelper::forward(queries, keys, values, applyScoresOut, config,
                                  nullptr, attentionScores, attentionLogits,
                                  block.launchContext(), attentionBias);
    if (dropoutMask != nullptr) {
      // No dropout was applied (inference or p == 0): every weight is kept.
      double one = 1.0;
      dropoutMask->assign(one);
    }
  } else {
    FlashAttentionHelper::forwardMasked(queries, keys, values, applyScoresOut, config, qMask, vMask,
                                        dropout, training, block.randomGenerator(), attentionScores,
                                        attentionLogits, dropoutMask, block.launchContext(),
                                        hasAttentionBias ? attentionBias : nullptr);
  }

  // Cleanup reshaped arrays and restore output shapes.
  // Use pre-cast pointers: if K/V were auto-cast, `keys`/`values` now point to
  // the cast copies (freed below as keysCastOwner/valuesCastOwner), while
  // keysPreCast/valuesPreCast still hold the reshape results that must be freed here.
  if(reshapedQ) {
    delete queries;
    delete valuesPreCast;
    if(block.width() > 2) {
      delete keysPreCast;
    }
    if (qMaskReshaped != nullptr) delete qMaskReshaped;
    if (vMaskReshaped != nullptr) delete vMaskReshaped;

    // Restore original shapes for outputs
    applyScoresOut->reshapei('c', {applyScoresOut->sizeAt(1), applyScoresOut->sizeAt(2)});
    if (attentionLogits != nullptr) {
      attentionLogits->reshapei('c', {attentionLogits->sizeAt(1), attentionLogits->sizeAt(2)});
    }
    if (attentionScores != nullptr) {
      attentionScores->reshapei('c', {attentionScores->sizeAt(1), attentionScores->sizeAt(2)});
    }
    if (dropoutMask != nullptr) {
      dropoutMask->reshapei('c', {dropoutMask->sizeAt(1), dropoutMask->sizeAt(2)});
    }
  }

  // Cleanup auto-promoted V/K arrays.
  // IMPORTANT: Use promotedKPtr, NOT `keys`. The `keys` pointer may have been
  // overwritten by `keys = keyCache` in the in-place KV-cache path, which would
  // cause us to delete a live INPUT_VARIABLE and corrupt subsequent executions.
  if (promotedV) delete valuesOrig;
  if (promotedK) delete promotedKPtr;
  if (slicedBiasOwner != nullptr) delete slicedBiasOwner;
  delete keysCastOwner;
  delete valuesCastOwner;

  return sd::Status::OK;
}

DECLARE_TYPES(dot_product_attention_v2) {
  // Training-mode dropout (T_ARG(1) = p > 0 and B_ARG(1) = training) draws the keep mask from
  // block.randomGenerator() and advances it by rewindH(batch * heads * seqQ * seqKV): the op is
  // STATEFUL exactly for those arguments. The gate lets plan compilers clear the trait per call,
  // so inference attention stays device-capturable and constant-foldable.
  getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_STATEFUL);
  getOpDescriptor()->setRandomStateArgumentGate(1, 1);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})                  // queries
      ->setAllowedInputTypes(1, {ALL_FLOATS})                  // values
      ->setAllowedInputTypes(2, {ALL_FLOATS})                  // keys
      ->setAllowedInputTypes(3, {ALL_FLOATS, ALL_INTS, BOOL})  // queryMask (optional)
      ->setAllowedInputTypes(4, {ALL_FLOATS, ALL_INTS, BOOL})  // valueMask (optional)
      ->setAllowedInputTypes(5, {ALL_FLOATS, ALL_INTS, BOOL, INT8})  // attentionBias/keyCache (V2: INT8)
      ->setAllowedInputTypes(6, {ALL_FLOATS, ALL_INTS, BOOL, INT8})  // valueCache (V2: INT8)
      ->setAllowedInputTypes(7, {DataType::INT64})             // cache_position (optional); kernels read int64
      ->setAllowedInputTypes(8, {ALL_FLOATS, ALL_INTS, BOOL})  // attention bias with KV cache (optional)
      ->setAllowedInputTypes(9, {DataType::FLOAT32})           // V2: separate key scale cache (optional)
      ->setAllowedInputTypes(10, {DataType::FLOAT32})          // V2: separate value scale cache (optional)
      ->setAllowedOutputTypes({ALL_FLOATS})
      // KV cache mode (cache_position input 7 wired): key/value caches (5/6) and
      // the V2 scale caches (9/10) are written in place at cache_position.
      // Below width 8, input 5 is a plain attention bias and nothing is mutated.
      ->setInPlaceWrittenInputs({5, 6, 9, 10}, 8)
      ;
}

DECLARE_SHAPE_FN(dot_product_attention_v2) {
  auto queriesType = ArrayOptions::dataType(inputShape->at(0));
  // Output/scores dtype MUST equal the QUERIES dtype. The runtime (CUSTOM_OP_IMPL) auto-casts
  // K and V to the queries dtype — NOT to the widest of Q/K/V — so the fused CUDA kernels and
  // the cuBLAS/matmul fallback both compute in and write queries-typed results. Allocating the
  // output as the widest type (e.g. DOUBLE when Q=FLOAT but K/V default to DOUBLE) made a FLOAT
  // kernel write into a DOUBLE buffer: the 4-byte writes land in the first half of each 8-byte
  // slot, so the result reads back as reinterpreted garbage/denormals for the first half of the
  // elements and untouched zeros for the rest (manifested as an all-near-zero attention output).
  // Keep this in lockstep with the K/V auto-cast in CUSTOM_OP_IMPL.
  auto firstInputType = queriesType;
  auto queriesShape = inputShape->at(0);
  auto valuesShape = inputShape->at(1);
  auto keysShape = block.width() > 2 ? inputShape->at(2) : valuesShape;

  auto dropout = block.numT() > 1 ? block.getTArguments()->at(1) : 0.0;

  // Check for in-place KV cache mode: when cache_position (input 7) is present
  // with keyCache (input 5) and valueCache (input 6), Tv = cache seq dim.
  // Guard with rankOf() >= 2: empty/rank-0 arrays may lose the EMPTY flag through
  // DSP slot wiring, so isEmpty() alone is insufficient.
  auto input5Shape = block.width() > 5 ? inputShape->at(5) : nullptr;
  bool input5Valid = (input5Shape != nullptr && !shape::isEmpty(input5Shape) && shape::rank(input5Shape) >= 2);
  bool hasInPlaceKv = (block.width() > 7 && input5Valid);
  auto keyCacheShapePtr = input5Valid ? input5Shape : nullptr;

  // For rank 4: [batch, seq_len, numHeads, headDim] (BSHD)
  // For rank 3: [batch, seq_len, features]
  // For rank 2: [seq_len, features] - treated as batch=1
  std::vector<sd::LongType> outShape;
  std::vector<sd::LongType> scoresShape;

  if(shape::rank(queriesShape) == 4) {
    // Rank 4: [batch, Tq, numHeads, headDim] (BSHD format)
    sd::LongType batchSize = shape::sizeAt(queriesShape, static_cast<sd::LongType>(0));
    sd::LongType tq = shape::sizeAt(queriesShape, static_cast<sd::LongType>(1));
    sd::LongType numHeads = shape::sizeAt(queriesShape, static_cast<sd::LongType>(2));
    sd::LongType headDim = shape::sizeAt(queriesShape, static_cast<sd::LongType>(3));
    sd::LongType tv = (hasInPlaceKv && keyCacheShapePtr != nullptr)
                       ? shape::sizeAt(keyCacheShapePtr, static_cast<sd::LongType>(1))
                       : shape::sizeAt(valuesShape, static_cast<sd::LongType>(1));

    // Output shape: [batch, Tq, numHeads, headDim] (same as query)
    outShape = {batchSize, tq, numHeads, headDim};
    // Attention scores shape: [batch, numHeads, Tq, Tv] (per-head scores)
    scoresShape = {batchSize, numHeads, tq, tv};
  } else if(shape::rank(queriesShape) == 3) {
    sd::LongType batchSize = shape::sizeAt(queriesShape, static_cast<sd::LongType>(0));
    sd::LongType tq = shape::sizeAt(queriesShape, static_cast<sd::LongType>(1));
    sd::LongType tv = (hasInPlaceKv && keyCacheShapePtr != nullptr)
                       ? shape::sizeAt(keyCacheShapePtr, static_cast<sd::LongType>(1))
                       : shape::sizeAt(valuesShape, static_cast<sd::LongType>(1));
    sd::LongType dim = shape::sizeAt(valuesShape, static_cast<sd::LongType>(2));

    outShape = {batchSize, tq, dim};
    scoresShape = {batchSize, tq, tv};
  } else {
    sd::LongType tq = shape::sizeAt(queriesShape, static_cast<sd::LongType>(0));
    sd::LongType tv = (hasInPlaceKv && keyCacheShapePtr != nullptr)
                       ? shape::sizeAt(keyCacheShapePtr, static_cast<sd::LongType>(0))
                       : shape::sizeAt(valuesShape, static_cast<sd::LongType>(0));
    sd::LongType dim = shape::sizeAt(valuesShape, static_cast<sd::LongType>(1));

    outShape = {tq, dim};
    scoresShape = {tq, tv};
  }

  auto outputShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(firstInputType, 'c', outShape);
  auto attentionScoresShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(firstInputType, 'c', scoresShape);
  auto attentionLogitsShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(firstInputType, 'c', scoresShape);

  if(dropout > 0) {
    auto dropoutMaskShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(firstInputType, 'c', scoresShape);
    return SHAPELIST(outputShapeInfo, attentionScoresShapeInfo, attentionLogitsShapeInfo, dropoutMaskShapeInfo);
  } else {
    return SHAPELIST(outputShapeInfo, attentionScoresShapeInfo, attentionLogitsShapeInfo);
  }
}

CUSTOM_OP_IMPL(dot_product_attention_v2_bp, -2, -1, false, 0, -2) {
  // Inputs (DotProductAttentionV2Bp): 0 queries, 1 values, 2 keys, 3 forward output, 4 forward
  // weights, 5 forward logits, 6 eps = dL/d(output), 7 dropout keep mask, 8 query mask,
  // 9 value mask, 10 the forward's additive attention bias (optional); absent optional inputs
  // arrive as empty arrays. Outputs: dL/dq, dL/dv, dL/dk, plus dL/dBias (output 3, the bias's
  // shape) when input 10 is a bias.
  //
  // One gradient definition for every rank, CPU and CUDA (FlashAttentionHelper::backward):
  //  - P = softmax(forward logits): the logits carry the scale, the additive bias, the value-mask
  //    exclusion and the causal exclusion as -inf, so P is exactly the forward's. Without logits
  //    they are recomputed as scale * Q K^T + bias + exclusion(vMask) with the right-aligned
  //    causal mask, the bias read exactly as the forward reads it (ONNX [..., Tv, Tq] flipped).
  //  - dL/dBias = dL/dlogits = P * (dP - rowsum(dP * P)), summed over the bias's broadcast dims.
  //  - training dropout p: Pd = P * M / (1 - p) with the forward's keep mask M (input 7), so
  //    dV = Pd^T eps and dP = (eps V^T) * M / (1 - p);
  //  - dS = P * (dP - rowsum(dP * P)) * scale, dQ = dS K, dK = dS^T Q. A fully masked row has
  //    P = 0: zero gradient, never NaN.
  //  - the query mask only scaled the returned weights, never the output, so it has no output
  //    gradient (eps is the output's gradient).
  auto queriesIn = INPUT_VARIABLE(0);
  auto valuesIn = INPUT_VARIABLE(1);
  auto keysIn = INPUT_VARIABLE(2);
  auto epsIn = INPUT_VARIABLE(6);
  NDArray* logitsIn = block.width() > 5 ? INPUT_VARIABLE(5) : nullptr;
  NDArray* keepMaskIn = block.width() > 7 ? INPUT_VARIABLE(7) : nullptr;
  NDArray* vMaskIn = block.width() > 9 ? INPUT_VARIABLE(9) : nullptr;
  if (logitsIn != nullptr && (logitsIn->isEmpty() || logitsIn->lengthOf() == 0)) logitsIn = nullptr;
  if (keepMaskIn != nullptr && (keepMaskIn->isEmpty() || keepMaskIn->lengthOf() == 0)) keepMaskIn = nullptr;
  // SameDiff may hand a rank-0 scalar placeholder for a null mask (as in the forward).
  if (vMaskIn != nullptr && (vMaskIn->isEmpty() || vMaskIn->rankOf() == 0)) vMaskIn = nullptr;
  NDArray* biasIn = block.width() > 10 ? INPUT_VARIABLE(10) : nullptr;
  if (biasIn != nullptr && (biasIn->isEmpty() || biasIn->lengthOf() == 0)) biasIn = nullptr;

  auto dLdq = OUTPUT_VARIABLE(0);
  auto dLdv = OUTPUT_VARIABLE(1);
  auto dLdk = OUTPUT_VARIABLE(2);
  // dL/dBias is output 3 whenever input 10 is passed (the shape function's fourth output, empty
  // for an empty bias); a fast-path caller may hand only 3 outputs and then requests no bias
  // gradient.
  const int numOutputs = block.outputWidth() > 0 ? static_cast<int>(block.outputWidth())
                                                 : (block.width() > 10 ? 4 : 3);
  NDArray* dLdBias = biasIn != nullptr && numOutputs > 3 ? OUTPUT_VARIABLE(3) : nullptr;
  if (dLdBias != nullptr && dLdBias->isEmpty()) dLdBias = nullptr;

  const int qRank = queriesIn->rankOf();
  REQUIRE_TRUE(qRank >= 2 && qRank <= 4, 0, "dot_product_attention_v2_bp: input rank must be 2, 3 or 4, got %i",
               qRank);
  REQUIRE_TRUE(queriesIn->isR() && keysIn->isR() && valuesIn->isR() && epsIn->isR(), 0,
               "dot_product_attention_v2_bp: queries, keys, values and eps must be floating point");

  // T_ARG order: scale, dropout (the forward's); B_ARG order: useCausalMask, training.
  const double scaleArg = block.numT() > 0 ? T_ARG(0) : 1.0;
  const double dropout = block.numT() > 1 ? T_ARG(1) : 0.0;
  REQUIRE_TRUE(dropout >= 0.0 && dropout <= 1.0, 0,
               "dot_product_attention_v2_bp: the dropout (drop) probability must be in [0, 1], got %f", dropout);
  const bool useCausalMask = block.numB() > 0 ? B_ARG(0) : false;
  const bool training = block.numB() > 1 ? B_ARG(1) : false;

  // Views (never in-place reshapes of the caller's arrays). An input that cannot be viewed in
  // the new shape is read from a contiguous copy; a gradient that cannot be viewed is computed
  // into a contiguous temporary and assigned back afterwards.
  std::vector<std::unique_ptr<NDArray>> owned;
  std::vector<std::pair<NDArray*, NDArray*>> writeBack;  // (temporary, caller gradient)
  auto inputAs = [&](NDArray* arr, std::vector<sd::LongType> shape) -> NDArray* {
    NDArray* view = arr->reshape(arr->ordering(), shape, false);
    if (view->getDataBuffer() == arr->getDataBuffer()) {
      owned.emplace_back(view);
      return view;
    }
    delete view;
    // dup() already returns an owned, populated NDArray*; take it directly. Wrapping it
    // in `new NDArray(...)` would allocate independent uninitialized storage instead of
    // the contiguous copy.
    owned.emplace_back(arr->dup('c'));
    NDArray* contiguous = owned.back().get();
    owned.emplace_back(contiguous->reshape('c', shape, false));
    return owned.back().get();
  };
  auto gradientAs = [&](NDArray* arr, std::vector<sd::LongType> shape) -> NDArray* {
    NDArray* view = arr->reshape(arr->ordering(), shape, false);
    if (view->getDataBuffer() == arr->getDataBuffer()) {
      owned.emplace_back(view);
      return view;
    }
    delete view;
    owned.emplace_back(new NDArray('c', shape, arr->dataType(), block.launchContext()));
    writeBack.emplace_back(owned.back().get(), arr);
    return owned.back().get();
  };

  NDArray* q = queriesIn;
  NDArray* k = keysIn;
  NDArray* v = valuesIn;
  NDArray* eps = epsIn;
  NDArray* gq = dLdq;
  NDArray* gk = dLdk;
  NDArray* gv = dLdv;
  NDArray* logits = logitsIn;
  NDArray* keepMask = keepMaskIn;
  NDArray* vMask = vMaskIn;
  if (qRank == 2) {
    // Batchless [seq, features]: the unit batch axis, as in the forward.
    auto lift = [](NDArray* a) { return std::vector<sd::LongType>{1, a->sizeAt(0), a->sizeAt(1)}; };
    q = inputAs(queriesIn, lift(queriesIn));
    k = inputAs(keysIn, lift(keysIn));
    v = inputAs(valuesIn, lift(valuesIn));
    eps = inputAs(epsIn, lift(epsIn));
    gq = gradientAs(dLdq, lift(dLdq));
    gk = gradientAs(dLdk, lift(dLdk));
    gv = gradientAs(dLdv, lift(dLdv));
    if (logits != nullptr && logits->rankOf() == 2) logits = inputAs(logitsIn, lift(logitsIn));
    if (keepMask != nullptr && keepMask->rankOf() == 2) keepMask = inputAs(keepMaskIn, lift(keepMaskIn));
    if (vMask != nullptr && vMask->rankOf() == 2) vMask = inputAs(vMaskIn, lift(vMaskIn));
  } else if (qRank == 4) {
    // The forward auto-promotes flat rank-3 K/V [batch, seq, kvHeads * headDim] to BSHD.
    const sd::LongType headDim = queriesIn->sizeAt(3);
    auto promote = [&](NDArray* in, NDArray* grad, NDArray*& viewIn, NDArray*& viewGrad, const char* what) {
      if (in->rankOf() != 3) return;
      REQUIRE_TRUE(in->sizeAt(2) % headDim == 0, 0,
                   "dot_product_attention_v2_bp: %s dim %lld must be divisible by the query headDim %lld",
                   what, (long long)in->sizeAt(2), (long long)headDim);
      std::vector<sd::LongType> shape4 = {in->sizeAt(0), in->sizeAt(1), in->sizeAt(2) / headDim, headDim};
      viewIn = inputAs(in, shape4);
      viewGrad = gradientAs(grad, shape4);
    };
    promote(keysIn, dLdk, k, gk, "key");
    promote(valuesIn, dLdv, v, gv, "value");
  }

  FlashAttentionHelper::Config config;
  // An auto scale (<= 0) is resolved by the helper as 1/sqrt(dim) in double, exactly as the
  // forward does.
  config.scale = scaleArg > 0.0 ? static_cast<float>(scaleArg) : 0.0f;
  config.isCausal = useCausalMask;
  config.dropout = training && dropout > 0.0 ? dropout : 0.0;
  config.numHeads = q->rankOf() == 4 ? static_cast<int>(q->sizeAt(2)) : 1;
  config.numKvHeads = k->rankOf() == 4 ? static_cast<int>(k->sizeAt(2)) : 1;
  // The bias and its gradient keep their own (unlifted) shapes: a batchless rank-2 call's
  // [Tq, Tv] bias is already the single-batch, single-head broadcast shape.
  FlashAttentionHelper::backward(eps, q, k, v, nullptr, nullptr, gq, gk, gv, config, block.launchContext(),
                                 logits, keepMask, vMask, biasIn, dLdBias);

  for (auto& pending : writeBack) {
    std::vector<sd::LongType> callerShape(pending.second->shapeOf(),
                                          pending.second->shapeOf() + pending.second->rankOf());
    std::unique_ptr<NDArray> asCaller(pending.first->reshape('c', callerShape, false));
    pending.second->assign(asCaller.get());
  }

  return sd::Status::OK;
}

DECLARE_TYPES(dot_product_attention_v2_bp) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})                  // queries
      ->setAllowedInputTypes(1, {ALL_FLOATS})                  // values
      ->setAllowedInputTypes(2, {ALL_FLOATS})                  // keys
      ->setAllowedInputTypes(3, {ALL_FLOATS})                  // forward output
      ->setAllowedInputTypes(4, {ALL_FLOATS})                  // forward weights
      ->setAllowedInputTypes(5, {ALL_FLOATS})                  // forward logits
      ->setAllowedInputTypes(6, {ALL_FLOATS})                  // eps
      ->setAllowedInputTypes(7, {ALL_FLOATS, ALL_INTS, BOOL})  // dropout keep mask (optional)
      ->setAllowedInputTypes(8, {ALL_FLOATS, ALL_INTS, BOOL})  // query mask (optional)
      ->setAllowedInputTypes(9, {ALL_FLOATS, ALL_INTS, BOOL})  // value mask (optional)
      ->setAllowedInputTypes(10, {ALL_FLOATS, ALL_INTS, BOOL}) // forward attention bias (optional)
      ->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

DECLARE_SHAPE_FN(dot_product_attention_v2_bp) {
  // dL/dq, dL/dv, dL/dk, plus output 3 = dL/dBias whenever input 10 is passed: the bias's shape
  // in the queries' dtype, or an empty array for an empty (absent) bias, so the output count
  // depends only on the input count (DotProductAttentionV2Bp declares 4 outputs with a bias input).
  if (block.width() > 10) {
    auto biasShape = inputShape->at(10);
    const auto queriesType = ArrayOptions::dataType(inputShape->at(0));
    sd::LongType* gradBiasShape = nullptr;
    if (shape::isEmpty(biasShape) || shape::length(biasShape) == 0) {
      gradBiasShape = ConstantShapeHelper::getInstance().emptyShapeInfo(queriesType);
    } else {
      std::vector<sd::LongType> biasDims(shape::shapeOf(biasShape), shape::shapeOf(biasShape) + shape::rank(biasShape));
      gradBiasShape = ConstantShapeHelper::getInstance().createShapeInfo(queriesType, 'c', biasDims);
    }
    return SHAPELIST(CONSTANT(inputShape->at(0)), CONSTANT(inputShape->at(1)), CONSTANT(inputShape->at(2)),
                     gradBiasShape);
  }
  return SHAPELIST(CONSTANT(inputShape->at(0)), CONSTANT(inputShape->at(1)), CONSTANT(inputShape->at(2)));
}

}  // namespace ops
}  // namespace sd

#endif
