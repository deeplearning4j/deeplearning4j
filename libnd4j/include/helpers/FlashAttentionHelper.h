/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// @author Adam Gibson
//
// Flash Attention and KV Cache Helper
// Implements memory-efficient attention computation using tiling and online softmax
//

#ifndef LIBND4J_FLASHATTENTIONHELPER_H
#define LIBND4J_FLASHATTENTIONHELPER_H

#include "array/NDArray.h"
#include <graph/RandomGenerator.h>
#include <vector>
#include <memory>

namespace sd {

/**
 * KVCache - Key-Value Cache for efficient autoregressive generation
 *
 * Stores past key and value tensors to avoid recomputation during inference.
 * Supports:
 * - Standard MHA (Multi-Head Attention)
 * - GQA (Grouped Query Attention) - multiple query heads share KV heads
 * - MQA (Multi-Query Attention) - all query heads share single KV head
 */
class SD_LIB_EXPORT KVCache {
 public:
  /**
   * Create a new KV cache
   *
   * @param maxSeqLen Maximum sequence length the cache can hold
   * @param numKvHeads Number of key-value heads
   * @param headDim Dimension of each attention head
   * @param batchSize Batch size
   * @param dtype Data type for cache tensors
   */
  KVCache(LongType maxSeqLen, LongType numKvHeads, LongType headDim,
          LongType batchSize, DataType dtype = FLOAT32);

  ~KVCache();

  /**
   * Update the cache with new key-value pairs
   *
   * @param newKeys New keys to add [batch, newSeqLen, numKvHeads, headDim]
   * @param newValues New values to add [batch, newSeqLen, numKvHeads, headDim]
   * @param position Starting position in the cache (for incremental decoding)
   */
  void update(NDArray* newKeys, NDArray* newValues, LongType position);

  /**
   * Get keys up to a certain sequence length
   *
   * @param seqLen Number of positions to retrieve (0 = all valid positions)
   * @return View of cached keys [batch, seqLen, numKvHeads, headDim]
   */
  NDArray* getKeys(LongType seqLen = 0);

  /**
   * Get values up to a certain sequence length
   *
   * @param seqLen Number of positions to retrieve (0 = all valid positions)
   * @return View of cached values [batch, seqLen, numKvHeads, headDim]
   */
  NDArray* getValues(LongType seqLen = 0);

  /**
   * Get the current valid sequence length in the cache
   */
  LongType getCurrentLength() const { return currentLength_; }

  /**
   * Get the maximum sequence length the cache can hold
   */
  LongType getMaxLength() const { return maxSeqLen_; }

  /**
   * Reset the cache (clear all stored values)
   */
  void reset();

  /**
   * Clear the cache (alias for reset)
   */
  void clear();

  /**
   * Get the underlying key cache tensor
   */
  NDArray* getKeyCache() { return keyCache_; }

  /**
   * Get the underlying value cache tensor
   */
  NDArray* getValueCache() { return valueCache_; }

 private:
  NDArray* keyCache_;      // [batch, maxSeqLen, numKvHeads, headDim]
  NDArray* valueCache_;    // [batch, maxSeqLen, numKvHeads, headDim]
  LongType maxSeqLen_;
  LongType numKvHeads_;
  LongType headDim_;
  LongType batchSize_;
  LongType currentLength_;
  DataType dtype_;
};

/**
 * FlashAttentionHelper - Memory-efficient attention computation
 *
 * Implements Flash Attention v4 inspired algorithm which:
 * 1. Processes attention in tiles to reduce memory from O(N^2) to O(N)
 * 2. Uses online softmax to maintain numerical stability
 * 3. Supports selective rescaling for efficiency
 * 4. Leverages platform-specific optimizations (OneDNN, cuDNN)
 *
 * Supports both 3D and 4D input tensors:
 * - 3D: [batch, seqLen, dim] - single head attention
 * - 4D: [batch, seqLen, numHeads, headDim] - multi-head attention
 *
 * Reference: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"
 * https://arxiv.org/abs/2205.14135
 *
 * FlashAttention v4 optimizations inspired by:
 * - 5-stage pipeline architecture with warp specialization
 * - Selective rescaling for reduced correction operations
 * - Cubic polynomial exponential approximation
 */
class SD_LIB_EXPORT FlashAttentionHelper {
 public:
  /**
   * Configuration for flash attention computation
   */
  struct Config {
    double scale = 0.0;         // Attention scale (0 = auto: 1/sqrt(head_dim or dim)); double preserves DOUBLE precision
    bool isCausal = true;       // Apply causal mask
    // DROP probability p of the attention weights (the op's T_ARG(1), Java "dropoutProbability"):
    // a weight is kept with probability 1 - p and a kept weight is scaled by 1 / (1 - p). Only
    // backward() reads it (0 = the forward ran without dropout); forwardMasked takes p directly.
    // double, so the backward's 1 / (1 - p) is the forward's exactly (a float p is off by ~1e-8).
    double dropout = 0.0;
    int blockSizeQ = 64;        // Tile size for queries
    int blockSizeKV = 64;       // Tile size for keys/values
    int numHeads = 8;           // Number of query heads (used for 4D, ignored for 3D)
    int numKvHeads = 0;         // Number of KV heads (0 = same as numHeads)
    int windowSize = 0;         // Sliding window size (0 = no window)
    bool returnSoftmax = false; // Return softmax weights (for debugging)

    // Cache-form attention writes the current invocation's K/V into a persistent
    // cache for future calls. Direct GQA kernels may read this window from its
    // producer tensors instead of depending on that same invocation's write-back.
    NDArray* currentKeyWindow = nullptr;       // [batch, currentSeq, kvHeads, headDim]
    NDArray* currentValueWindow = nullptr;     // [batch, currentSeq, kvHeads, headDim]
    const void* currentKvPosition = nullptr;   // Device/host LongType scalar or [batch]; capture-stable address
    LongType currentKvPositionBatchStride = 0; // 1 for per-batch [batch] positions, 0 for scalar broadcast
    // Non-zero KernelStatusCode (KERNEL_STATUS_KV_IN_PLACE_WRITE or KERNEL_STATUS_KV_IN_PLACE_WRITE_BSHD):
    // CUDA direct decode/verify kernels fuse writing currentKeyWindow/currentValueWindow into key/value
    // at currentKvPosition into block 0 per (batch, kvHead), eliminating the separate kvInPlaceWrite launch.
    int32_t writeCurrentToCacheCode = 0;

    // Optional fused cached RoPE applied in-register to query and currentKeyWindow on CUDA direct
    // GQA split decode (seqQ == 1, half-split ropeType 0/2). Eliminates a separate fused_rope launch
    // and Q/K global-memory round-trip per attention layer.
    NDArray* ropeCos = nullptr;
    NDArray* ropeSin = nullptr;
    int ropeType = 0;

    // Optional fused output gate (e.g. Qwen3.5 full-attention output = attn_out * sigmoid(gate)).
    // Accepts 4D [batch, seqQ, numHeads, valueDim] (including non-contiguous strided views) or
    // 3D [batch, seqQ, numHeads * valueDim]; applied in the CUDA kernel output epilogue with zero
    // extra kernel launches, copies, or register pressure inside the KV loop.
    NDArray* outputGate = nullptr;

    // Round 185: Optional compact QSA selected-block indices (INT32 [batch, seqQ, topKBlocks],
    // sorted ascending per query; sentinel -2 at index 0 means dense causal [0..qPos]).
    // When non-null with sparseBlockSize > 0, replaces dense [B, 1, Tq, Tk] attentionBias.
    NDArray* sparseBlockIndices = nullptr;
    int sparseBlockSize = 0;
  };

  /**
   * Returns true iff CUDA FlashAttentionHelper::forward will apply config.ropeCos/ropeSin
   * in-register during direct decode (zero extra kernel launches or temporary allocations).
   */
  static bool supportsCudaFusedRopeDecode(NDArray* query4d, NDArray* pastKeyBhsd,
                                          NDArray* pastValueBhsd, NDArray* ropeCos,
                                          NDArray* ropeSin, int ropeType);

  /**
   * Apply output = output * sigmoid(outputGate) in-place (fallback when not fused into CUDA kernel).
   */
  static void applyOutputGate(NDArray* output, NDArray* outputGate, LaunchContext* context);

  /**
   * Compute flash attention forward pass
   *
   * Supports both 3D and 4D input tensors:
   * - 3D: query [batch, seqLen, dim], key/value [batch, kvLen, dim]
   *       output [batch, seqLen, dim]
   * - 4D: query [batch, seqLen, numHeads, headDim]
   *       key/value [batch, kvLen, numKvHeads, headDim]
   *       output [batch, seqLen, numHeads, headDim]
   *
   * For 3D inputs, computation is equivalent to single-head attention.
   * Platform-specific optimizations (OneDNN, cuDNN) are used when available.
   *
   * @param query Query tensor (3D or 4D)
   * @param key Key tensor (same rank as query)
   * @param value Value tensor (same rank as query)
   * @param output Output tensor (same rank as query)
   * @param config Attention configuration
   * @param softmaxLse Optional output for log-sum-exp values (needed for backward)
   * @param attentionScores Optional output for attention weights after softmax
   * @param attentionLogits Optional output for pre-softmax scores
   * @param context Launch context
   */
  static void forward(NDArray* query, NDArray* key, NDArray* value,
                      NDArray* output, const Config& config,
                      NDArray* softmaxLse = nullptr,
                      NDArray* attentionScores = nullptr,
                      NDArray* attentionLogits = nullptr,
                      LaunchContext* context = LaunchContext::defaultContext(),
                      NDArray* attentionBias = nullptr);

  /**
   * Whether a non-empty tensor is an additive attention bias the helpers read for an attention of
   * batch x numHeads x seqQ x seqKV - the one detection rule of dot_product_attention_v2's bias
   * input, shared by the generic op and the oneDNN platform helper so that every bias the
   * forward/backward helpers accept is detected as one. The read contract: a [..., seqKV, seqQ]
   * bias (seqQ != seqKV) is the ONNX transposed form and is read flipped; then rank 4
   * [b|1, h|1, seqQ|1, key], rank 3 [b|1, seqQ|1, key], rank 2 [seqQ|1, key], where key is 1 or
   * at least seqKV (a cache-sized bias; only its leading seqKV entries are read). Rank 0/1 and
   * rank > 4 tensors are never detected (a rank < 2 input is a placeholder).
   */
  static bool isAttentionBiasShape(NDArray* bias, LongType batch, LongType numHeads,
                                   LongType seqQ, LongType seqKV);

  /**
   * Attention with a key (value) mask, a query mask, an additive bias and/or dropout - the one
   * route dot_product_attention_v2 takes whenever masks or training dropout are present, with
   * or without an in-place KV cache (config.currentKeyWindow/currentValueWindow/
   * currentKvPosition). Contract, identical on CPU and CUDA:
   *  - logits = scale * Q K^T + attentionBias + exclusion(valueMask); the value mask becomes an
   *    additive bias that is 0 for a kept key (non-zero mask) and -inf for a masked key, added
   *    to the user bias BEFORE the causal exclusion and the softmax (the same order as the
   *    in-place route and the CUDA flash-with-bias kernels). Causal is right-aligned (query row
   *    qi sees keys < qi + max(seqKV - seqQ, 0) + 1); an in-place call further bounds every row
   *    to the written cache prefix.
   *  - attentionLogits receive those masked logits (-inf where excluded); P = softmax(logits)
   *    with an excluded key weighing exactly 0 and a fully excluded row giving P = 0 (zero
   *    scores and zero output, never NaN).
   *  - dropout is the DROP probability p. When training && p > 0, a binary keep mask M
   *    (1 = kept, probability 1 - p) is drawn, the weights become
   *    Pd = P * M / (1 - p) (all zero for p >= 1), attentionScores receive Pd, dropoutMask
   *    receives M and output = Pd @ V. Otherwise attentionScores = P, output = P @ V and a
   *    present dropoutMask is written all ones (every weight kept, the identity mask).
   *    Seed contract (CPU, CUDA and Vulkan alike): M(n) for n = ((b * H + h) * seqQ + q) *
   *    seqKV + k is helpers/dropout.h's keep draw with seed = dropoutRng.nodeState(), i.e.
   *    RandomGenerator(DROPOUT_ROOT_SEED, nodeState).relativeT<float>(n) < 1 - p, where
   *    dropoutRng is the op context's generator - the framework RNG state the executioner
   *    copies in from Nd4j.getRandom() and copies back after the op. After the draw the
   *    generator advances by rewindH(batch * heads * seqQ * seqKV) (one step per draw, as
   *    every framework random op does), so the same RNG state gives the same mask and the
   *    next call draws a fresh one. Without dropout the generator is left untouched.
   *  - queryMask ([batch, seqQ], [seqQ] or a scalar) multiplies the output afterwards, as Keras
   *    does: output = (Pd @ V) * queryMask[..., None]. attentionScores, attentionLogits and
   *    dropoutMask are not query-masked; dot_product_attention_v2_bp masks eps the same way.
   * Rank 3 [batch, seq, features] or rank 4 BSHD; for an in-place call key/value are the caches.
   */
  static void forwardMasked(NDArray* query, NDArray* key, NDArray* value,
                            NDArray* output, const Config& config,
                            NDArray* queryMask, NDArray* valueMask,
                            double dropout, bool training, graph::RandomGenerator& dropoutRng,
                            NDArray* attentionScores, NDArray* attentionLogits,
                            NDArray* dropoutMask, LaunchContext* context,
                            NDArray* attentionBias = nullptr);

  /**
   * INT8-stored KV caches of dot_product_attention_v2's in-place quantised route. A null scale cache
   * means the row-inline layout (ADR 0107 V2: INT8 [b, seqKV, kvH, codeBytes + 4], each row's
   * float32 scale in its trailing 4 bytes, right after the code bytes); otherwise the caches are INT8
   * [b, seqKV, kvH, codeBytes] with FLOAT32 [b, seqKV, kvH] scales. Both scale caches are set or both are null.
   * quantFormat (a KVQuantFormat value, ops/declarable/helpers/kv_cache_quantize.h) names the codes
   * of those bytes: 0 = symmetric INT8 (the default), 1 = FP8_E4M3, 2 = FP8_E5M2 (real FP8 bytes of
   * kv_cache_quantize; codeBytes = headDim), 3 = INT4 (the compact packed nibbles kv_cache_quantize writes:
   * codeBytes = ceil(headDim / 2), half an INT8 row). Any other value is rejected by the readers, never decoded as
   * INT8.
   */
  struct QuantisedKv {
    NDArray* keyCache = nullptr;
    NDArray* keyScaleCache = nullptr;
    NDArray* valueCache = nullptr;
    NDArray* valueScaleCache = nullptr;
    int quantFormat = 0;
  };

  /**
   * forwardMasked over INT8 KV caches: the same contract (key/query mask, additive bias,
   * dropout, attentionScores/attentionLogits/dropoutMask outputs) for a rank-4 decode window query
   * [b, W, qH, headDim], W >= 1 (W = 1 a plain decode step, K + 1 a speculative verify window).
   * config.currentKeyWindow/currentValueWindow/currentKvPosition carry the current window's
   * pre-quantization K/V rows (in the query dtype) and the cache position of its first row, exactly
   * as for the float in-place route. Query row qi reads its own window row from the float window and every
   * other row from the quantised cache, and with config.isCausal attends only up to its own position. Masked
   * logits come from the fused quantised decode kernel; without dropout the output does too (one kernel),
   * with dropout the output is Pd @ dequant(V) over the same bound.
   */
  static void forwardMaskedQuantised(NDArray* query, const QuantisedKv& kv,
                                     NDArray* output, const Config& config,
                                     NDArray* queryMask, NDArray* valueMask,
                                     double dropout, bool training, graph::RandomGenerator& dropoutRng,
                                     NDArray* attentionScores, NDArray* attentionLogits,
                                     NDArray* dropoutMask, LaunchContext* context,
                                     NDArray* attentionBias = nullptr);

  /**
   * Compute flash attention backward pass
   *
   * Supports both 3D and 4D tensors (same as forward).
   *
   * @param gradOutput Gradient of loss w.r.t. output (3D or 4D)
   * @param query Query tensor (3D or 4D)
   * @param key Key tensor (same rank as query)
   * @param value Value tensor (same rank as query)
   * @param output Forward pass output (same rank as query)
   * @param softmaxLse Log-sum-exp from forward pass
   * @param gradQuery Gradient w.r.t. query (output)
   * @param gradKey Gradient w.r.t. key (output)
   * @param gradValue Gradient w.r.t. value (output)
   * @param config Attention configuration; config.dropout is the forward's drop probability p
   *               (0 when the forward applied no dropout)
   * @param context Launch context
   * @param forwardLogits Optional masked logits from the forward ([batch, heads, seqQ, seqKV] for
   *               rank 4, [batch, seqQ, seqKV] for rank 3). They already carry the scale, the
   *               bias, the key-mask exclusion and the causal exclusion as -inf, so P is
   *               softmax(forwardLogits) exactly as the forward computed it. Without them the
   *               logits are recomputed as scale * Q K^T + exclusion(valueMask) with the causal
   *               exclusion.
   * @param dropoutKeepMask The forward's binary keep mask M, required when config.dropout > 0.
   *               The forward used Pd = P * M / (1 - p), so dV = Pd^T dO and the weight gradient
   *               dP = (dO V^T) * M / (1 - p) - the same mask, the same scale.
   * @param valueMask Optional key mask (zero = masked key) for the recompute path; ignored when
   *               forwardLogits are supplied.
   * @param attentionBias Optional additive bias in the query dtype, the forward's bias with the
   *               forward's shapes and broadcasting (rank 4 [b|1, h|1, seqQ|1, seqKV|1], rank 3
   *               [b, seqQ, seqKV], rank 2 [seqQ, seqKV]; [..., seqKV, seqQ] when seqQ != seqKV is
   *               the ONNX transposed form). The recompute path adds it to the logits; with
   *               forwardLogits it is already inside them.
   * @param gradBias Optional dL/dBias, the bias's shape and dtype: dL/dlogits = P * (dP -
   *               rowsum(dP * P)) summed over the bias's broadcast dimensions. Requires
   *               attentionBias (its shape gives the reduction).
   * A fully excluded row has P = 0, so it contributes no gradient anywhere (dS = 0), never NaN.
   */
  static void backward(NDArray* gradOutput, NDArray* query, NDArray* key, NDArray* value,
                       NDArray* output, NDArray* softmaxLse,
                       NDArray* gradQuery, NDArray* gradKey, NDArray* gradValue,
                       const Config& config,
                       LaunchContext* context = LaunchContext::defaultContext(),
                       NDArray* forwardLogits = nullptr,
                       NDArray* dropoutKeepMask = nullptr,
                       NDArray* valueMask = nullptr,
                       NDArray* attentionBias = nullptr,
                       NDArray* gradBias = nullptr);

  /**
   * Compute attention with KV cache for autoregressive generation
   *
   * @param query Query for current step [batch, 1, numHeads, headDim] or [batch, seqLen, numHeads, headDim]
   * @param kvCache KV cache containing past keys/values
   * @param newKey New key for current step [batch, 1, numKvHeads, headDim]
   * @param newValue New value for current step [batch, 1, numKvHeads, headDim]
   * @param output Output tensor [batch, querySeqLen, numHeads, headDim]
   * @param position Current position in sequence
   * @param config Attention configuration
   * @param context Launch context
   */
  static void forwardWithKVCache(NDArray* query, KVCache* kvCache,
                                 NDArray* newKey, NDArray* newValue,
                                 NDArray* output, LongType position,
                                 const Config& config,
                                 LaunchContext* context = LaunchContext::defaultContext());

  /**
   * Compute standard attention (non-flash, for comparison/debugging)
   *
   * @param query Query tensor [batch, seqLen, numHeads, headDim]
   * @param key Key tensor [batch, kvLen, numKvHeads, headDim]
   * @param value Value tensor [batch, kvLen, numKvHeads, headDim]
   * @param output Output tensor [batch, seqLen, numHeads, headDim]
   * @param config Attention configuration
   * @param attentionWeights Optional output for attention weights
   * @param context Launch context
   */
  static void standardAttention(NDArray* query, NDArray* key, NDArray* value,
                                NDArray* output, const Config& config,
                                NDArray* attentionWeights = nullptr,
                                LaunchContext* context = LaunchContext::defaultContext());

  /**
   * Repeat KV heads for GQA (Grouped Query Attention)
   *
   * When numHeads > numKvHeads, this expands the KV heads to match query heads.
   *
   * @param kv Input tensor [batch, seqLen, numKvHeads, headDim]
   * @param numHeads Target number of heads
   * @param output Output tensor [batch, seqLen, numHeads, headDim]
   */
  static void repeatKVHeads(NDArray* kv, int numHeads, NDArray* output);

 private:
  /**
   * Forward implementation for 3D tensors [batch, seq, dim]
   * Uses OneDNN Graph API for fused SDPA when available
   */
  static void forward3D(NDArray* query, NDArray* key, NDArray* value,
                        NDArray* output, const Config& config,
                        NDArray* softmaxLse, NDArray* attentionScores,
                        NDArray* attentionLogits, LaunchContext* context,
                        NDArray* attentionBias);

  /**
   * Forward implementation for 4D tensors [batch, seq, heads, dim]
   * Uses batched matmul with GQA support
   */
  static void forward4D(NDArray* query, NDArray* key, NDArray* value,
                        NDArray* output, const Config& config,
                        NDArray* softmaxLse, NDArray* attentionScores,
                        NDArray* attentionLogits, LaunchContext* context,
                        NDArray* attentionBias);

  /**
   * Decode-optimized forward path for seqQ=1 (autoregressive generation).
   * Uses cuBLAS batched GEMV for Q@K^T and attn@V with FP16 TensorCore.
   * For M=1 decode, this achieves ~2x throughput vs the fused kernel.
   */
  static void forward4DDecode(NDArray* query, NDArray* key, NDArray* value,
                              NDArray* output, float scale, bool isCausal,
                              LaunchContext* context, NDArray* attentionBias,
                              NDArray* softmaxLse);

  /**
   * Backward implementation for 3D tensors
   */
  static void backward3D(NDArray* gradOutput, NDArray* query, NDArray* key, NDArray* value,
                         NDArray* output, NDArray* softmaxLse,
                         NDArray* gradQuery, NDArray* gradKey, NDArray* gradValue,
                         const Config& config, LaunchContext* context,
                         NDArray* forwardLogits, NDArray* dropoutKeepMask, NDArray* valueMask,
                         NDArray* attentionBias, NDArray* gradBias);

  /**
   * Backward implementation for 4D tensors
   */
  static void backward4D(NDArray* gradOutput, NDArray* query, NDArray* key, NDArray* value,
                         NDArray* output, NDArray* softmaxLse,
                         NDArray* gradQuery, NDArray* gradKey, NDArray* gradValue,
                         const Config& config, LaunchContext* context,
                         NDArray* forwardLogits, NDArray* dropoutKeepMask, NDArray* valueMask,
                         NDArray* attentionBias, NDArray* gradBias);

  /**
   * Shared body of forwardMasked (quantised == nullptr: float key/value) and
   * forwardMaskedQuantised (key/value are the INT8 caches described by *quantised).
   */
  static void forwardMaskedImpl(NDArray* query, NDArray* key, NDArray* value,
                                NDArray* output, const Config& config,
                                NDArray* queryMask, NDArray* valueMask,
                                double dropout, bool training, graph::RandomGenerator& dropoutRng,
                                NDArray* attentionScores, NDArray* attentionLogits,
                                NDArray* dropoutMask, LaunchContext* context,
                                NDArray* attentionBias, const QuantisedKv* quantised);

  /**
   * Batched attention implementation using MmulHelper (for short sequences)
   * Uses OneDNN/MKL acceleration through MmulHelper
   */
  static void forwardBatched(NDArray* query, NDArray* key, NDArray* value,
                             NDArray* output, const Config& config,
                             NDArray* softmaxLse,
                             LaunchContext* context);

  /**
   * Tiled entry point: dispatches to forward3D / forward4D by rank. The online softmax those
   * paths use lives in graph/kernelspec/OnlineSoftmaxTemplates.h.
   */
  static void forwardTiled(NDArray* query, NDArray* key, NDArray* value,
                           NDArray* output, const Config& config,
                           NDArray* softmaxLse,
                           LaunchContext* context);
};

// Shared sliding-window key-exclusion test used by every CPU and CUDA sliding_window_attention
// path (FlashAttentionHelper.cpp's cpuMaskedRowSoftmax_/cpuAttentionFromLogits_/cpuDecode4D_ and
// FlashAttentionHelper.cu's fused kernels). windowSize <= 0 means "no window": causal callers get
// plain causal masking and non-causal callers get no masking, exactly reproducing pre-window
// behavior for flash_attention/grouped_query_attention/dot_product_attention_v2/ONNX MHA (all of
// which leave Config::windowSize at its default 0).
//
// Causal + windowSize > 0: the query row at queryPos keeps keys j with
// queryPos - windowSize < j <= queryPos (windowSize keys including itself); j > queryPos stays
// excluded by the existing causal rule.
//
// Non-causal + windowSize > 0 is not reachable by any current caller (sliding_window_attention
// always forces isCausal = true); it is defined defensively as the symmetric band
// |queryPos - j| < windowSize so CPU and CUDA agree should it ever be reached.
SD_HOST_DEVICE SD_INLINE bool flashWindowKeyExcluded(LongType queryPos, LongType keyPos,
                                                     bool isCausal, int windowSize) {
  if (isCausal) {
    if (keyPos > queryPos) return true;
    return windowSize > 0 && keyPos <= queryPos - windowSize;
  }
  if (windowSize <= 0) return false;
  const LongType diff = queryPos >= keyPos ? (queryPos - keyPos) : (keyPos - queryPos);
  return diff >= windowSize;
}

// Forward declarations for CUDA fused attention (implemented in cuda/FlashAttentionHelper.cu).
// CPU builds get inline no-op stubs so callers need no #ifdef SD_CUDA guards.
// scale is passed as double so that 1/sqrt(dim) is not truncated to float32 precision.
#if defined(__CUDACC__) || defined(SD_CUDA)
extern void fusedAttentionCuda(NDArray* query, NDArray* key, NDArray* value,
                               NDArray* output, double scale, bool isCausal,
                               LaunchContext* context,
                               NDArray* attentionBias = nullptr,
                               int windowSize = 0);

// Direct rank-4 BSHD GQA attention that materializes the required logits and
// softmax scores without permuting or expanding K/V heads.
extern void fusedGQAAttentionCudaWithScores(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, NDArray* attentionLogits, NDArray* attentionScores,
    double scale, bool isCausal, LaunchContext* context,
    NDArray* attentionBias = nullptr,
    NDArray* currentKeyWindow = nullptr,
    NDArray* currentValueWindow = nullptr,
    const void* currentKvPosition = nullptr,
    int windowSize = 0,
    LongType currentKvPositionBatchStride = 0);

// Fused causal mask + softmax - replaces mask kernel + softmax kernel with single kernel
extern void fusedCausalMaskSoftmaxCuda(NDArray* input, NDArray* output, NDArray* logitsOut,
                                        bool isCausal, LaunchContext* context,
                                        int windowSize = 0);

// Direct GQA attention - one online-softmax kernel for Q@K^T + softmax + attn@V.
// Takes 4D BSHD inputs directly, maps qHead -> kvHead, and supports one or more
// query rows without permuting or materializing repeated K/V heads.
// Q: [batch, seqQ, numQHeads, headDim], K/V: [batch, seqKV, numKvHeads, headDim]
// Output: [batch, seqQ, numQHeads, headDim]
extern void fusedGQADecodeCuda(NDArray* query, NDArray* key, NDArray* value,
                                NDArray* output, double scale, bool isCausal,
                                LaunchContext* context,
                                NDArray* attentionBias = nullptr,
                                NDArray* currentKeyWindow = nullptr,
                                NDArray* currentValueWindow = nullptr,
                                const void* currentKvPosition = nullptr,
                                int windowSize = 0,
                                int32_t writeCurrentToCacheCode = 0,
                                NDArray* ropeCos = nullptr,
                                NDArray* ropeSin = nullptr,
                                int ropeType = 0,
                                NDArray* outputGate = nullptr,
                                NDArray* sparseBlockIndices = nullptr,
                                int sparseBlockSize = 0,
                                LongType currentKvPositionBatchStride = 0);

// V2 quantised variant: GQA decode over INT8 / FP8 / INT4 K/V caches for seqQ >= 1 query rows (a plain decode step is
// seqQ = 1, a speculative verify window seqQ = K + 1), dequantized inline.
// quantFormat (a KVQuantFormat) names the cache codes: 0 INT8 (the row scale folds into the dot
// product and the softmax weight), 1 FP8_E4M3 / 2 FP8_E5M2 (every element is decode(code) * rowScale,
// per_token_quant.h's dequantizeFp8, and the float attention math runs on those values), 3 INT4 (the compact packed
// nibbles, element 2j in the low and 2j + 1 in the high nibble of byte j, ceil(headDim / 2) bytes per row; every
// element is code * rowScale, kv_cache_quantize.h's kvDequantizeInt4, consumed like the FP8 values); any other value
// throws.
// The query, bias, current windows and output share the model dtype T (any float type);
// scores and softmax accumulate in FlashAccType<T>. Each cache row has one FLOAT32 scale, held
// in separate [batch, seqKV, kvHeads] caches or, when both scale caches are null, inline in
// the 4 bytes right after the row's code bytes: bytes [codeBytes, codeBytes + 4) of a
// [batch, seqKV, kvHeads, codeBytes + 4] row (ADR 0107 V2), codeBytes = headDim (ceil(headDim / 2) for INT4).
// attentionBias: [batch, 1_or_qH, 1_or_seqQ, seqKV] substrate mask (rank 1-4 broadcast) or nullptr.
// currentKeyWindow/currentValueWindow/currentKvPosition: same "current window" contract as
// fusedGQADecodeCuda above — the pre-quantization current-window K/V rows and the device-resident cache
// position of their first row. When supplied, the kernel (a) attends only over the written
// prefix [0, currentKvPosition + currentSeq), independent of attentionBias content, and (b) reads
// each query row's OWN window row currentKvPosition + qi directly from the float window instead of round-tripping
// it through the INT8 cache it was just quantized into; every other row (the history and the other window rows)
// is read from the quantised cache, exactly what the single-token decode at that position reads, so row qi of a
// verify window computes what chained single-token decodes compute. nullptr attends over the full seqKV and relies
// on the bias alone to mask.
// isCausal: query row qi (absolute position currentKvPosition + qi, or qi + max(seqKV - seqQ, 0) without a window)
// attends only the rows up to and including that position, so a verify window never sees its later rows; false
// attends over the whole written prefix. With seqQ = 1 at the end of the written prefix both give the same rows.
// attentionScores/attentionLogits: optional outputs; null or empty means not requested. Logits are
// the pre-softmax scores, scores the softmax weights applied to V; rows past a query row's attended prefix
// get the masked logit and a zero score.
extern void fusedGQADecodeQuantisedCuda(
    NDArray* query,         // T      [batch, seqQ, qHeads, headDim]
    NDArray* quantKeyCache, // INT8   [batch, seqKV, kvHeads, codeBytes] or [.., codeBytes + 4]
    NDArray* keyScaleCache, // FLOAT32 [batch, seqKV, kvHeads] or nullptr (row-inline)
    NDArray* quantValCache, // INT8   [batch, seqKV, kvHeads, codeBytes] or [.., codeBytes + 4]
    NDArray* valScaleCache, // FLOAT32 [batch, seqKV, kvHeads] or nullptr (row-inline)
    NDArray* output,        // T      [batch, seqQ, qHeads, headDim]
    double scale,
    LaunchContext* context,
    NDArray* attentionBias = nullptr,   // T [batch, 1_or_qH, 1_or_seqQ, seqKV] or nullptr
    NDArray* currentKeyWindow = nullptr,     // T [batch, currentSeq, kvHeads, headDim] or nullptr
    NDArray* currentValueWindow = nullptr,   // T [batch, currentSeq, kvHeads, headDim] or nullptr
    const void* currentKvPosition = nullptr,   // device LongType scalar or nullptr
    NDArray* attentionScores = nullptr,        // T [batch, qHeads, seqQ, seqKV] or nullptr
    NDArray* attentionLogits = nullptr,        // T [batch, qHeads, seqQ, seqKV] or nullptr
    int quantFormat = 0,                       // KVQuantFormat of the cache bytes: 0 INT8, 1/2 FP8_E4M3/E5M2, 3 INT4
    bool isCausal = false,                     // cap each query row at its own position
    int windowSize = 0,                        // sliding window size (0 = full attention)
    NDArray* sparseBlockIndices = nullptr,     // Round 185: INT32 [batch, seqQ, topKBlocks] sorted ascending (-2 = dense)
    int sparseBlockSize = 0,                   // Round 185: QSA block size C (0 = disabled)
    LongType currentKvPositionBatchStride = 0); // 1 for per-batch [batch] positions, 0 for scalar broadcast

// In place on a floating-point (query-dtype) array holding a key mask, any layout (read and
// written through its shape/strides): non-zero (kept) -> 0, zero (masked) -> -inf, the additive
// exclusion bias the attention kernels weigh as exactly 0.
extern void attentionMaskExclusionBiasCuda(NDArray* maskInQueryType, LaunchContext* context);

// output [batch, seqQ, qHeads, headDim] = weights [batch, qHeads, seqQ, seqKV] @ V under the
// in-place KV bound of fusedGQAAttentionCudaWithScores (rows past the written prefix / causal
// cap are never read; current-window rows come from currentValueWindow).
// ownRowOnly (the quantised caches' route, where `value` is the dequantized cache): query row qi reads only ITS OWN
// window row currentKvPosition + qi from currentValueWindow; every other row of `value` is read as it is, exactly as
// fusedGQADecodeQuantisedCuda reads the rows of the same bound. false: every window row comes from the window.
extern void boundedWeightedValueSumCuda(NDArray* weights, NDArray* value, NDArray* output, bool isCausal,
                                        LaunchContext* context, NDArray* currentValueWindow,
                                        const void* currentKvPosition, bool ownRowOnly = false,
                                        LongType currentKvPositionBatchStride = 0);

// Copy `count` LongType values from a CUDA device pointer to host memory on the context stream.
extern void copyDeviceLongsToHostCuda(const void* devPtr, LongType* hostDst, LongType count,
                                      LaunchContext* context);
#else  // CPU build — provide no-op stubs so impl/*.cpp files need no #ifdef SD_CUDA
static inline void fusedAttentionCuda(NDArray*, NDArray*, NDArray*, NDArray*,
                                      double, bool, LaunchContext*, NDArray* = nullptr,
                                      int = 0) {}
static inline void fusedGQAAttentionCudaWithScores(
    NDArray*, NDArray*, NDArray*, NDArray*, NDArray*, NDArray*,
    double, bool, LaunchContext*, NDArray* = nullptr,
    NDArray* = nullptr, NDArray* = nullptr, const void* = nullptr,
    int = 0, LongType = 0) {}
static inline void fusedCausalMaskSoftmaxCuda(NDArray*, NDArray*, NDArray*,
                                               bool, LaunchContext*, int = 0) {}
static inline void fusedGQADecodeCuda(NDArray*, NDArray*, NDArray*, NDArray*,
                                       double, bool, LaunchContext*, NDArray* = nullptr,
                                       NDArray* = nullptr, NDArray* = nullptr,
                                       const void* = nullptr, int = 0, int32_t = 0,
                                       NDArray* = nullptr, NDArray* = nullptr, int = 0,
                                       NDArray* = nullptr, NDArray* = nullptr, int = 0,
                                       LongType = 0) {}
static inline void fusedGQADecodeQuantisedCuda(NDArray*, NDArray*, NDArray*,
                                                NDArray*, NDArray*, NDArray*,
                                                double, LaunchContext*, NDArray* = nullptr,
                                                NDArray* = nullptr, NDArray* = nullptr,
                                                const void* = nullptr, NDArray* = nullptr,
                                                NDArray* = nullptr, int = 0, bool = false,
                                                int = 0, NDArray* = nullptr, int = 0,
                                                LongType = 0) {}
static inline void attentionMaskExclusionBiasCuda(NDArray*, LaunchContext*) {}
static inline void boundedWeightedValueSumCuda(NDArray*, NDArray*, NDArray*, bool, LaunchContext*,
                                               NDArray*, const void*, bool = false, LongType = 0) {}
static inline void copyDeviceLongsToHostCuda(const void*, LongType*, LongType, LaunchContext*) {}
#endif

}  // namespace sd

#endif  // LIBND4J_FLASHATTENTIONHELPER_H
