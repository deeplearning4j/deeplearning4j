/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#ifndef LIBND4J_HELPERS_SHARED_KV_ATTENTION_H
#define LIBND4J_HELPERS_SHARED_KV_ATTENTION_H

#include <system/op_boilerplate.h>
#include <array/NDArray.h>

namespace sd {
namespace ops {
namespace helpers {

/**
 * Shared KV Attention (Gemma 4 pattern).
 *
 * Grouped-query attention where K/V come from a donor layer rather than
 * being projected from the current hidden state.  Supports causal masking
 * and optional sliding window.
 *
 * @param context     Launch context (CPU or CUDA stream)
 * @param query       [batch, numHeads, qSeqLen, headDim]
 * @param sharedKey   [batch, numKvHeads, kvSeqLen, headDim]  — from donor layer
 * @param sharedValue [batch, numKvHeads, kvSeqLen, headDim]  — from donor layer
 * @param mask        Optional [batch, 1, qSeqLen, kvSeqLen] broadcastable mask. Ordinary
 *                    finite values (e.g. the common -1e9 bias convention) are added
 *                    directly to the scaled Q@K^T score. A value isAttentionMaskMasked()
 *                    (attention_mask_semantics.h) calls "masked" -- below -1e30, or at/below
 *                    this dtype's own attentionMaskedScore<T>() -- instead REPLACES the
 *                    score with that finite sentinel rather than adding it, so a mask that
 *                    overflowed to -inf when cast down to HALF/BFLOAT16 can never turn a
 *                    fully-masked row's softmax into NaN. May be nullptr.
 * @param output      [batch, numHeads, qSeqLen, headDim]
 * @param numHeads    Total number of query heads
 * @param numKvHeads  Number of KV heads (numHeads must be divisible by numKvHeads)
 * @param causal      If true, positions q < k are masked out via
 *                    attentionMaskedScore<T>() (attention_mask_semantics.h) — the dtype's
 *                    own finite negative-max sentinel, not -inf. A finite sentinel is what
 *                    keeps an all-masked row's softmax defined: every masked score becomes
 *                    this same finite value, so max == that value, every (score - max) == 0,
 *                    and exp(0) == 1 gives a uniform row instead of (-inf) - (-inf) == NaN
 *                    (this matters for HALF/BFLOAT16, where a hardcoded float32 -3.4e38
 *                    literal overflows to -inf).
 * @param slidingWindowSize  If > 0, positions where (q - k) > slidingWindowSize
 *                           are masked out the same way (attentionMaskedScore<T>()).
 *                           0 means no sliding window.
 * @param scale       Scaling factor applied to Q@K^T.  Typically 1/sqrt(headDim).
 */
SD_LIB_HIDDEN void sharedKvAttention(LaunchContext* context,
                                      NDArray* query,
                                      NDArray* sharedKey,
                                      NDArray* sharedValue,
                                      NDArray* mask,
                                      NDArray* output,
                                      int numHeads,
                                      int numKvHeads,
                                      bool causal,
                                      int slidingWindowSize,
                                      double scale);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
