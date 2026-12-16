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
#include <system/Environment.h>
#include <system/type_boilerplate.h>

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>
#if NOT_EXCLUDED(OP_decoder_masked_mha)
namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void dmhaRunSpinOrParallel_(LongType numItems, LongType workOps, Fn&& fn) {
    if (numItems <= 1 || workOps <= 4096) {
        if (numItems > 0) fn(0, numItems);
        return;
    }
    const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
    const LongType physMax = std::min<LongType>(16, envMax);
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
        FnT* fn;
        LongType numItems;
        int numTasks;
    };
    auto spinFn = +[](int taskId, void* raw) {
        const auto* c = static_cast<const SpinCtx*>(raw);
        const LongType base = c->numItems / c->numTasks;
        const LongType rem = c->numItems % c->numTasks;
        const LongType st = taskId * base + (taskId < rem ? taskId : rem);
        const LongType en = st + base + (taskId < rem ? 1 : 0);
        if (st < en) (*c->fn)(st, en);
    };
    if (workOps <= 262144) {
        const int numTasks = static_cast<int>(std::min<LongType>({numItems, physMax, 8}));
        if (numTasks > 1) {
            SpinCtx ctx{&fn, numItems, numTasks};
            if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
        }
    } else {
        const int numTasks = static_cast<int>(std::min<LongType>(numItems, physMax));
        if (numTasks > 1) {
            SpinCtx ctx{&fn, numItems, numTasks};
            if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
        }
    }
    auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
    samediff::Threads::parallel_tad(work, 0, numItems, 1, std::min<LongType>(numItems, physMax));
}
}  // namespace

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

    // Copy existing cache to output cache (skip when updated cache aliases input cache)
    const LongType kvCacheMaxSeq = keyCache->sizeAt(2);
    const LongType kvCacheSize = batch * numKvHeads * kvCacheMaxSeq * headDim;
    const bool copyK = (updatedKBuf != keyCacheBuf);
    const bool copyV = (updatedVBuf != valueCacheBuf);
    if (copyK || copyV) {
        dmhaRunSpinOrParallel_(kvCacheSize, kvCacheSize, [&](LongType start, LongType stop) {
            const size_t bytes = static_cast<size_t>(stop - start) * sizeof(T);
            if (copyK) std::memcpy(updatedKBuf + start, keyCacheBuf + start, bytes);
            if (copyV) std::memcpy(updatedVBuf + start, valueCacheBuf + start, bytes);
        });
    }

    // Compute attention scale in the accumulator; a configured scale (a float) is widened, never narrowed.
    const AccT attScale = config.attScale != 0.0f
                              ? static_cast<AccT>(config.attScale)
                              : static_cast<AccT>(1) / sd::math::sd_sqrt<AccT, AccT>(static_cast<AccT>(headDim));

    const LongType totalQkvDim = 3 * hiddenDim;

    auto runBatchRange = [&](LongType bStart, LongType bStop, bool allowInnerParallel) {
        static thread_local std::vector<AccT> tlQkv;
        static thread_local std::vector<AccT> tlAttnOut;
        if (static_cast<LongType>(tlQkv.size()) < totalQkvDim) {
            tlQkv.resize(static_cast<size_t>(totalQkvDim));
        }
        if (static_cast<LongType>(tlAttnOut.size()) < static_cast<LongType>(numHeads) * headDim) {
            tlAttnOut.resize(static_cast<size_t>(numHeads) * static_cast<size_t>(headDim));
        }
        AccT* qkvBuf = tlQkv.data();
        AccT* attnOutBuf = tlAttnOut.data();

        for (LongType b = bStart; b < bStop; ++b) {
            // Step 1: QKV projection: hidden [1, H] @ qkvWeight [H, 3H] -> qkv [3H]
            // L1-tiled k-outer, j-inner loop: unit-stride sequential reads of qkvW with exact k-ascending order (0-ULP).
            const T* hRow = hiddenBuf + b * hiddenDim;
            auto projectQkvRange = [&](LongType start, LongType stop) {
                constexpr LongType J_TILE = 256;
                for (LongType j0 = start; j0 < stop; j0 += J_TILE) {
                    const LongType tileLen = std::min(J_TILE, stop - j0);
                    AccT* qTile = qkvBuf + j0;
                    std::fill_n(qTile, tileLen, static_cast<AccT>(0));
                    for (LongType k = 0; k < hiddenDim; ++k) {
                        const AccT hk = static_cast<AccT>(hRow[k]);
                        const T* wRow = qkvW + k * totalQkvDim + j0;
                        PRAGMA_OMP_SIMD
                        for (LongType t = 0; t < tileLen; ++t) {
                            qTile[t] += hk * static_cast<AccT>(wRow[t]);
                        }
                    }
                }
            };
            if (allowInnerParallel) {
                dmhaRunSpinOrParallel_(totalQkvDim, totalQkvDim * hiddenDim, projectQkvRange);
            } else {
                projectQkvRange(0, totalQkvDim);
            }

            // Step 2: Split into Q, K, V
            // Q: [numHeads, headDim], K: [numKvHeads, headDim], V: [numKvHeads, headDim]
            const LongType qSize = numHeads * headDim;
            const LongType kvSize = numKvHeads * headDim;
            AccT* qPtr = qkvBuf;
            AccT* kPtr = qkvBuf + qSize;
            AccT* vPtr = qkvBuf + qSize + kvSize;

            // Step 3: Apply RoPE if enabled (hoist ropeType branch outside SIMD loops)
            if (ropeType > 0 && cosBuf != nullptr && sinBuf != nullptr) {
                const int halfDim = headDim / 2;
                const T* cosRow = cosBuf + cachePosition * halfDim;
                const T* sinRow = sinBuf + cachePosition * halfDim;

                if (ropeType == 1) {
                    for (int h = 0; h < numHeads; ++h) {
                        AccT* qHead = qPtr + h * headDim;
                        PRAGMA_OMP_SIMD
                        for (int i = 0; i < halfDim; ++i) {
                            const AccT c = static_cast<AccT>(cosRow[i]);
                            const AccT s = static_cast<AccT>(sinRow[i]);
                            const AccT x0 = qHead[i];
                            const AccT x1 = qHead[i + halfDim];
                            qHead[i] = x0 * c - x1 * s;
                            qHead[i + halfDim] = x0 * s + x1 * c;
                        }
                    }
                    for (int h = 0; h < numKvHeads; ++h) {
                        AccT* kHead = kPtr + h * headDim;
                        PRAGMA_OMP_SIMD
                        for (int i = 0; i < halfDim; ++i) {
                            const AccT c = static_cast<AccT>(cosRow[i]);
                            const AccT s = static_cast<AccT>(sinRow[i]);
                            const AccT x0 = kHead[i];
                            const AccT x1 = kHead[i + halfDim];
                            kHead[i] = x0 * c - x1 * s;
                            kHead[i + halfDim] = x0 * s + x1 * c;
                        }
                    }
                } else {
                    for (int h = 0; h < numHeads; ++h) {
                        AccT* qHead = qPtr + h * headDim;
                        PRAGMA_OMP_SIMD
                        for (int i = 0; i < halfDim; ++i) {
                            const AccT c = static_cast<AccT>(cosRow[i]);
                            const AccT s = static_cast<AccT>(sinRow[i]);
                            const AccT x0 = qHead[2 * i];
                            const AccT x1 = qHead[2 * i + 1];
                            qHead[2 * i] = x0 * c - x1 * s;
                            qHead[2 * i + 1] = x0 * s + x1 * c;
                        }
                    }
                    for (int h = 0; h < numKvHeads; ++h) {
                        AccT* kHead = kPtr + h * headDim;
                        PRAGMA_OMP_SIMD
                        for (int i = 0; i < halfDim; ++i) {
                            const AccT c = static_cast<AccT>(cosRow[i]);
                            const AccT s = static_cast<AccT>(sinRow[i]);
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
            auto attendRange = [&](LongType start, LongType stop) {
                static thread_local std::vector<AccT> tlScores;
                if (static_cast<LongType>(tlScores.size()) < seqLen) {
                    tlScores.resize(static_cast<size_t>(seqLen));
                }
                AccT* scores = tlScores.data();

                for (LongType qh = start; qh < stop; ++qh) {
                    // GQA mapping: which KV head does this query head use
                    const int kvh = static_cast<int>(qh) * numKvHeads / numHeads;

                    const AccT* qHead = qPtr + qh * headDim;
                    const T* kBase = updatedKBuf + (b * numKvHeads + kvh) * kvCacheMaxSeq * headDim;
                    const T* vBase = updatedVBuf + (b * numKvHeads + kvh) * kvCacheMaxSeq * headDim;

                    // Compute attention scores: Q @ K^T for all positions up to seqLen
                    AccT maxScore = static_cast<AccT>(-1e30);

                    for (LongType pos = 0; pos < seqLen; ++pos) {
                        const T* kPos = kBase + pos * headDim;
                        AccT dot = static_cast<AccT>(0);
                        PRAGMA_OMP_SIMD_ARGS(reduction(+ : dot))
                        for (int d = 0; d < headDim; ++d) {
                            dot += qHead[d] * static_cast<AccT>(kPos[d]);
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
                    AccT* attnHead = attnOutBuf + qh * headDim;
                    std::fill_n(attnHead, headDim, static_cast<AccT>(0));
                    for (LongType pos = 0; pos < seqLen; ++pos) {
                        const T* vPos = vBase + pos * headDim;
                        const AccT weight = scores[pos];
                        PRAGMA_OMP_SIMD
                        for (int d = 0; d < headDim; ++d) {
                            attnHead[d] += weight * static_cast<AccT>(vPos[d]);
                        }
                    }
                }
            };
            if (allowInnerParallel) {
                dmhaRunSpinOrParallel_(static_cast<LongType>(numHeads),
                                       static_cast<LongType>(numHeads) * seqLen * static_cast<LongType>(headDim),
                                       attendRange);
            } else {
                attendRange(0, static_cast<LongType>(numHeads));
            }

            // Step 6: Concatenate heads and output projection
            // attnOut is [numHeads * headDim] = [hiddenDim]
            // output = attnOut @ oWeight [H, H]
            // L1-tiled k-outer, j-inner loop: unit-stride sequential reads of oW with exact k-ascending order (0-ULP).
            T* outRow = outputBuf + b * hiddenDim;
            auto projectOutRange = [&](LongType start, LongType stop) {
                constexpr LongType J_TILE = 256;
                AccT accTile[J_TILE];
                for (LongType j0 = start; j0 < stop; j0 += J_TILE) {
                    const LongType tileLen = std::min(J_TILE, stop - j0);
                    std::fill_n(accTile, tileLen, static_cast<AccT>(0));
                    for (LongType k = 0; k < hiddenDim; ++k) {
                        const AccT ak = attnOutBuf[k];
                        const T* wRow = oW + k * hiddenDim + j0;
                        PRAGMA_OMP_SIMD
                        for (LongType t = 0; t < tileLen; ++t) {
                            accTile[t] += ak * static_cast<AccT>(wRow[t]);
                        }
                    }
                    PRAGMA_OMP_SIMD
                    for (LongType t = 0; t < tileLen; ++t) {
                        outRow[j0 + t] = static_cast<T>(accTile[t]);
                    }
                }
            };
            if (allowInnerParallel) {
                dmhaRunSpinOrParallel_(hiddenDim, hiddenDim * hiddenDim, projectOutRange);
            } else {
                projectOutRange(0, hiddenDim);
            }
        }
    };

    if (batch <= 1) {
        if (batch == 1) runBatchRange(0, 1, true);
    } else {
        const LongType batchWorkOps = batch * (4 * hiddenDim * hiddenDim + static_cast<LongType>(numHeads) * seqLen * headDim);
        dmhaRunSpinOrParallel_(batch, batchWorkOps, [&](LongType start, LongType stop) {
            runBatchRange(start, stop, false);
        });
    }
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
