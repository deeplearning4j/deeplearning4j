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

#include <ops/declarable/helpers/cascade_attention.h>
#include <execution/Threads.h>
#include <math/templatemath.h>
#include <ops/ops.h>
#include <system/op_boilerplate.h>
#include <cmath>
#include <vector>
#include <limits>
#include <algorithm>

namespace sd {
namespace ops {
namespace helpers {

template <typename T>
static void cascadeAttentionCpu_(LaunchContext* context,
                                  NDArray* query, NDArray* key, NDArray* value,
                                  NDArray* output, int chunkSize, double scale) {
    // Dot products, chunk exponentials, the log-sum-exp merge and the P.V sums run in AccT (FLOAT for
    // HALF/BFLOAT16, T otherwise): the accumulator the CUDA kernel uses (AccType<T>) and the sibling
    // attention helpers use. T-typed running sums lose the tail of a long KV cache in HALF/BFLOAT16.
    using AccT = typename simdOps::AggregateType<T>::type;

    auto batch = query->sizeAt(0);
    auto heads = query->sizeAt(1);
    auto queryLen = query->sizeAt(2);
    auto headDim = query->sizeAt(3);
    auto kvLen = key->sizeAt(2);

    const AccT scaleF = static_cast<AccT>(scale);
    // Scratch holds one chunk of scores: never more than the KV length itself.
    const LongType scoreCapacity = std::min<LongType>(static_cast<LongType>(chunkSize), kvLen);

    auto headRows = PRAGMA_THREADS_FOR_2D {
    for (LongType b = start_x; b < stop_x; b++) {
        for (LongType h = start_y; h < stop_y; h++) {
            // Per-thread scratch, reused across the q/chunk loops below:
            // allocating these per-(q,chunk) put 4 heap allocs inside the hot
            // loop. Sizes are loop-invariant (headDim / chunk length), so allocate
            // once per (b,h) body; per-chunk code uses scores[0..chunkLen).
            std::vector<AccT> qVec(headDim);
            std::vector<AccT> outAccum(headDim);
            std::vector<AccT> chunkOut(headDim);
            std::vector<AccT> scores(scoreCapacity);

            for (LongType q = 0; q < queryLen; q++) {
                // Read Q vector
                for (LongType d = 0; d < headDim; d++) {
                    qVec[d] = static_cast<AccT>(query->e<T>(b, h, q, d));
                }

                // Per-query accumulation across chunks
                // Using log-sum-exp merge for numerical stability
                // (outAccum needs no reset: the first-chunk branch overwrites it)
                AccT globalMax = -std::numeric_limits<AccT>::infinity();
                AccT globalSumExp = static_cast<AccT>(0);

                // Process KV cache in chunks
                for (LongType chunkStart = 0; chunkStart < kvLen; chunkStart += chunkSize) {
                    LongType chunkEnd = std::min(chunkStart + (LongType)chunkSize, kvLen);
                    LongType chunkLen = chunkEnd - chunkStart;

                    // Compute attention scores for this chunk: Q @ K_chunk^T * scale
                    AccT chunkMax = -std::numeric_limits<AccT>::infinity();

                    for (LongType k2 = 0; k2 < chunkLen; k2++) {
                        AccT dot = static_cast<AccT>(0);
                        for (LongType d = 0; d < headDim; d++) {
                            dot += qVec[d] * static_cast<AccT>(key->e<T>(b, h, chunkStart + k2, d));
                        }
                        scores[k2] = dot * scaleF;
                        if (scores[k2] > chunkMax) chunkMax = scores[k2];
                    }

                    // Compute chunk softmax numerators and sum
                    AccT chunkSumExp = static_cast<AccT>(0);
                    for (LongType k2 = 0; k2 < chunkLen; k2++) {
                        scores[k2] = sd::math::sd_exp<AccT, AccT>(scores[k2] - chunkMax);
                        chunkSumExp += scores[k2];
                    }

                    // Compute chunk output: softmax_weights @ V_chunk
                    std::fill(chunkOut.begin(), chunkOut.end(), static_cast<AccT>(0));
                    for (LongType k2 = 0; k2 < chunkLen; k2++) {
                        const AccT w = scores[k2]; // unnormalized softmax weight
                        for (LongType d = 0; d < headDim; d++) {
                            chunkOut[d] += w * static_cast<AccT>(value->e<T>(b, h, chunkStart + k2, d));
                        }
                    }

                    // Merge with global accumulator using log-sum-exp
                    if (chunkStart == 0) {
                        // First chunk — initialize
                        globalMax = chunkMax;
                        globalSumExp = chunkSumExp;
                        outAccum = chunkOut;
                    } else {
                        // Merge: rescale both accumulators to common max
                        const AccT newMax = std::max(globalMax, chunkMax);
                        const AccT globalRescale = sd::math::sd_exp<AccT, AccT>(globalMax - newMax);
                        const AccT chunkRescale = sd::math::sd_exp<AccT, AccT>(chunkMax - newMax);

                        const AccT newSumExp = globalSumExp * globalRescale + chunkSumExp * chunkRescale;

                        for (LongType d = 0; d < headDim; d++) {
                            outAccum[d] = outAccum[d] * globalRescale + chunkOut[d] * chunkRescale;
                        }

                        globalMax = newMax;
                        globalSumExp = newSumExp;
                    }
                }

                // Normalize by total sum of exponentials. The op declares FULLY_WRITING, so every row is
                // written: an empty KV cache (kvLen == 0) attends to nothing and its output row is zero
                // (the paged_attention convention) rather than whatever the allocator left in the buffer.
                // A NaN score propagates as NaN through the division instead of skipping the write.
                for (LongType d = 0; d < headDim; d++) {
                    output->p<T>(b, h, q, d,
                                 kvLen > 0 ? static_cast<T>(outAccum[d] / globalSumExp) : static_cast<T>(0.0f));
                }
            }
        }
    }
    };
    samediff::Threads::parallel_for(headRows, 0, batch, 1, 0, heads, 1);
}

void cascadeAttention(LaunchContext* context,
                          NDArray* query, NDArray* key, NDArray* value,
                          NDArray* output, int chunkSize, double scale) {
    BUILD_SINGLE_SELECTOR(query->dataType(), cascadeAttentionCpu_,
                          (context, query, key, value, output, chunkSize, scale),
                          SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
