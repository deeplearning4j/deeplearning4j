/* ******************************************************************************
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
// Fused Decoder Masked Multi-Head Attention CPU implementation
// Single-token decode: QKV projection + RoPE + KV cache write + masked attention + output projection
//
// Every array shares the hidden-state storage T. The projections, RoPE, scores, softmax and weighted sum
// run in the DOUBLE_OR_FLOAT32 accumulator over T (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator
// cuda/decoder_masked_mha.cu takes. K and V are rounded to T once, when they are written to the cache; the
// query stays in the accumulator and the output row is rounded to T once.
//

#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/decoder_masked_mha.h>
#include <system/type_boilerplate.h>

#include <vector>
#if NOT_EXCLUDED(OP_decoder_masked_mha)
namespace sd {
namespace ops {
namespace helpers {

template <typename T>
static void decoderMaskedMhaCpu_(
    NDArray* hiddenStates,
    NDArray* qkvWeight,
    NDArray* oWeight,
    NDArray* keyCache,
    NDArray* valueCache,
    NDArray* mask,
    NDArray* cosCache,
    NDArray* sinCache,
    NDArray* output,
    NDArray* updatedKeyCache,
    NDArray* updatedValueCache,
    const DecoderMhaConfig& config) {

    using AccT = kernelspec::DoubleOrFloat32AccT<T>;

    const int numHeads = config.numHeads;
    const int numKvHeads = config.numKvHeads;
    const int headDim = config.headDim;
    const int cachePosition = config.cachePosition;
    const int ropeType = config.ropeType;

    const LongType batch = hiddenStates->sizeAt(0);
    const LongType hiddenDim = hiddenStates->sizeAt(2);
    const LongType seqLen = cachePosition + 1;

    const T* hiddenBuf = hiddenStates->bufferAsT<T>();
    const T* qkvW = qkvWeight->bufferAsT<T>();
    const T* oW = oWeight->bufferAsT<T>();
    const T* keyCacheBuf = keyCache->bufferAsT<T>();
    const T* valueCacheBuf = valueCache->bufferAsT<T>();
    const T* maskBuf = mask != nullptr ? mask->bufferAsT<T>() : nullptr;
    const T* cosBuf = cosCache != nullptr ? cosCache->bufferAsT<T>() : nullptr;
    const T* sinBuf = sinCache != nullptr ? sinCache->bufferAsT<T>() : nullptr;

    T* outputBuf = output->bufferAsT<T>();
    T* updatedKBuf = updatedKeyCache->bufferAsT<T>();
    T* updatedVBuf = updatedValueCache->bufferAsT<T>();

    // Copy existing cache to output cache
    const LongType kvCacheMaxSeq = keyCache->sizeAt(2);
    const LongType kvCacheSize = batch * numKvHeads * kvCacheMaxSeq * headDim;
    auto copyCache = PRAGMA_THREADS_FOR {
        PRAGMA_OMP_SIMD
        for (auto i = start; i < stop; ++i) {
            updatedKBuf[i] = keyCacheBuf[i];
            updatedVBuf[i] = valueCacheBuf[i];
        }
    };
    samediff::Threads::parallel_for(copyCache, 0, kvCacheSize);

    // Compute attention scale in the accumulator; a configured scale (a float) is widened, never narrowed.
    const AccT attScale = config.attScale != 0.0f
                              ? static_cast<AccT>(config.attScale)
                              : static_cast<AccT>(1) / sd::math::sd_sqrt<AccT, AccT>(static_cast<AccT>(headDim));

    const LongType totalQkvDim = 3 * hiddenDim;

    auto func = PRAGMA_THREADS_FOR {
        for (auto b = start; b < stop; ++b) {
            // Temporary storage for QKV projection result: [3 * hiddenDim]
            std::vector<AccT> qkv(totalQkvDim, static_cast<AccT>(0));

            // Step 1: QKV projection: hidden [1, H] @ qkvWeight [H, 3H] -> qkv [3H]
            const T* hRow = hiddenBuf + b * hiddenDim;
            auto projectQkv = PRAGMA_THREADS_FOR {
                for (auto j = start; j < stop; ++j) {
                    AccT sum = static_cast<AccT>(0);
                    for (LongType k = 0; k < hiddenDim; ++k) {
                        sum += static_cast<AccT>(hRow[k]) * static_cast<AccT>(qkvW[k * totalQkvDim + j]);
                    }
                    qkv[j] = sum;
                }
            };
            samediff::Threads::parallel_tad(projectQkv, 0, totalQkvDim);

            // Step 2: Split into Q, K, V
            // Q: [numHeads, headDim], K: [numKvHeads, headDim], V: [numKvHeads, headDim]
            const LongType qSize = numHeads * headDim;
            const LongType kvSize = numKvHeads * headDim;
            AccT* qPtr = qkv.data();
            AccT* kPtr = qkv.data() + qSize;
            AccT* vPtr = qkv.data() + qSize + kvSize;

            // Step 3: Apply RoPE if enabled
            if (ropeType > 0 && cosBuf != nullptr && sinBuf != nullptr) {
                const int halfDim = headDim / 2;
                const T* cosRow = cosBuf + cachePosition * halfDim;
                const T* sinRow = sinBuf + cachePosition * halfDim;

                // Apply RoPE to Q heads
                for (int h = 0; h < numHeads; ++h) {
                    AccT* qHead = qPtr + h * headDim;
                    PRAGMA_OMP_SIMD
                    for (int i = 0; i < halfDim; ++i) {
                        const AccT c = static_cast<AccT>(cosRow[i]);
                        const AccT s = static_cast<AccT>(sinRow[i]);
                        if (ropeType == 1) {
                            // Standard RoPE: pair (i, i + halfDim)
                            const AccT x0 = qHead[i];
                            const AccT x1 = qHead[i + halfDim];
                            qHead[i] = x0 * c - x1 * s;
                            qHead[i + halfDim] = x0 * s + x1 * c;
                        } else {
                            // NeoX RoPE: pair (2i, 2i+1)
                            const AccT x0 = qHead[2 * i];
                            const AccT x1 = qHead[2 * i + 1];
                            qHead[2 * i] = x0 * c - x1 * s;
                            qHead[2 * i + 1] = x0 * s + x1 * c;
                        }
                    }
                }

                // Apply RoPE to K heads
                for (int h = 0; h < numKvHeads; ++h) {
                    AccT* kHead = kPtr + h * headDim;
                    PRAGMA_OMP_SIMD
                    for (int i = 0; i < halfDim; ++i) {
                        const AccT c = static_cast<AccT>(cosRow[i]);
                        const AccT s = static_cast<AccT>(sinRow[i]);
                        if (ropeType == 1) {
                            const AccT x0 = kHead[i];
                            const AccT x1 = kHead[i + halfDim];
                            kHead[i] = x0 * c - x1 * s;
                            kHead[i + halfDim] = x0 * s + x1 * c;
                        } else {
                            const AccT x0 = kHead[2 * i];
                            const AccT x1 = kHead[2 * i + 1];
                            kHead[2 * i] = x0 * c - x1 * s;
                            kHead[2 * i + 1] = x0 * s + x1 * c;
                        }
                    }
                }
            }

            // Step 4: Write K, V to cache at cachePosition
            // Cache layout: [B, numKvHeads, maxSeq, headDim]
            for (int h = 0; h < numKvHeads; ++h) {
                LongType cacheOffset = ((b * numKvHeads + h) * kvCacheMaxSeq + cachePosition) * headDim;
                const AccT* kHead = kPtr + h * headDim;
                const AccT* vHead = vPtr + h * headDim;
                PRAGMA_OMP_SIMD
                for (int d = 0; d < headDim; ++d) {
                    updatedKBuf[cacheOffset + d] = static_cast<T>(kHead[d]);
                    updatedVBuf[cacheOffset + d] = static_cast<T>(vHead[d]);
                }
            }

            // Step 5: Compute attention for each query head
            // attnOut: [numHeads, headDim]
            std::vector<AccT> attnOut(numHeads * headDim, static_cast<AccT>(0));

            auto attend = PRAGMA_THREADS_FOR {
            for (auto qh = start; qh < stop; ++qh) {
                // GQA mapping: which KV head does this query head use
                int kvh = qh * numKvHeads / numHeads;

                const AccT* qHead = qPtr + qh * headDim;

                // Compute attention scores: Q @ K^T for all positions up to seqLen
                std::vector<AccT> scores(seqLen);
                AccT maxScore = static_cast<AccT>(-1e30);

                for (LongType pos = 0; pos < seqLen; ++pos) {
                    LongType kOffset = ((b * numKvHeads + kvh) * kvCacheMaxSeq + pos) * headDim;
                    AccT dot = static_cast<AccT>(0);
                    PRAGMA_OMP_SIMD_ARGS(reduction(+ : dot))
                    for (int d = 0; d < headDim; ++d) {
                        dot += qHead[d] * static_cast<AccT>(updatedKBuf[kOffset + d]);
                    }
                    dot *= attScale;

                    // Apply mask if present
                    if (maskBuf != nullptr) {
                        // mask layout: [B, 1, 1, seqLen]
                        dot += static_cast<AccT>(maskBuf[b * seqLen + pos]);
                    }

                    scores[pos] = dot;
                    if (dot > maxScore) maxScore = dot;
                }

                // Softmax
                AccT sumExp = static_cast<AccT>(0);
                for (LongType pos = 0; pos < seqLen; ++pos) {
                    scores[pos] = sd::math::sd_exp<AccT, AccT>(scores[pos] - maxScore);
                    sumExp += scores[pos];
                }
                const AccT invSumExp = static_cast<AccT>(1) / sumExp;
                PRAGMA_OMP_SIMD
                for (LongType pos = 0; pos < seqLen; ++pos) {
                    scores[pos] *= invSumExp;
                }

                // Weighted sum of values: attn_scores @ V
                AccT* attnHead = attnOut.data() + qh * headDim;
                for (LongType pos = 0; pos < seqLen; ++pos) {
                    LongType vOffset = ((b * numKvHeads + kvh) * kvCacheMaxSeq + pos) * headDim;
                    const AccT weight = scores[pos];
                    PRAGMA_OMP_SIMD
                    for (int d = 0; d < headDim; ++d) {
                        attnHead[d] += weight * static_cast<AccT>(updatedVBuf[vOffset + d]);
                    }
                }
            }
            };
            samediff::Threads::parallel_tad(attend, 0, numHeads);

            // Step 6: Concatenate heads and output projection
            // attnOut is [numHeads * headDim] = [hiddenDim]
            // output = attnOut @ oWeight [H, H]
            T* outRow = outputBuf + b * hiddenDim;
            auto projectOut = PRAGMA_THREADS_FOR {
                for (auto j = start; j < stop; ++j) {
                    AccT sum = static_cast<AccT>(0);
                    for (LongType k = 0; k < hiddenDim; ++k) {
                        sum += attnOut[k] * static_cast<AccT>(oW[k * hiddenDim + j]);
                    }
                    outRow[j] = static_cast<T>(sum);
                }
            };
            samediff::Threads::parallel_tad(projectOut, 0, hiddenDim);
        }
    };

    samediff::Threads::parallel_tad(func, 0, batch);
}

void decoderMaskedMha(
    NDArray* hiddenStates,
    NDArray* qkvWeight,
    NDArray* oWeight,
    NDArray* keyCache,
    NDArray* valueCache,
    NDArray* mask,
    NDArray* cosCache,
    NDArray* sinCache,
    NDArray* output,
    NDArray* updatedKeyCache,
    NDArray* updatedValueCache,
    const DecoderMhaConfig& config,
    LaunchContext* /*context*/) {

    const DataType dtype = hiddenStates->dataType();
    if (qkvWeight->dataType() != dtype || oWeight->dataType() != dtype || keyCache->dataType() != dtype ||
        valueCache->dataType() != dtype || output->dataType() != dtype || updatedKeyCache->dataType() != dtype ||
        updatedValueCache->dataType() != dtype || (mask != nullptr && mask->dataType() != dtype) ||
        (cosCache != nullptr && cosCache->dataType() != dtype) ||
        (sinCache != nullptr && sinCache->dataType() != dtype)) {
        THROW_EXCEPTION("decoderMaskedMha (CPU): every array must share the hidden-state data type");
    }

    NDArray::preparePrimaryUse({output, updatedKeyCache, updatedValueCache},
                               {hiddenStates, qkvWeight, oWeight, keyCache, valueCache, mask, cosCache, sinCache});

    BUILD_SINGLE_SELECTOR(dtype, decoderMaskedMhaCpu_,
                          (hiddenStates, qkvWeight, oWeight, keyCache, valueCache,
                           mask, cosCache, sinCache, output, updatedKeyCache, updatedValueCache, config),
                          SD_FLOAT_TYPES);

    NDArray::registerPrimaryUse({output, updatedKeyCache, updatedValueCache},
                                {hiddenStates, qkvWeight, oWeight, keyCache, valueCache, mask, cosCache, sinCache});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
