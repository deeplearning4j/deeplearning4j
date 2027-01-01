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
// MoE routing — CPU implementation.
// Sigmoid and softmax top-K routing, align block size, sum reduce.
//

#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/GgmlBlockDecodeTemplates.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/ggml_qmatmul.h>
#include <ops/declarable/helpers/moe_routing.h>
#include <ops/declarable/helpers/rotary_embedding_math.h>
#include <system/Environment.h>
#include <system/type_boilerplate.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

namespace sd {
namespace ops {
namespace helpers {

template <typename Fn>
static void moeRunSpinOrParallel_(LongType numItems, LongType workOps, Fn&& runRange) {
    if (numItems <= 0) return;
    if (numItems == 1 || workOps < 4096) {
        runRange(0, numItems);
        return;
    }
    const LongType physMax = std::min<LongType>(
        16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
    const bool useWide = workOps > 65536;
    const int nW = static_cast<int>(std::min<LongType>(
        numItems, useWide ? std::min<LongType>(physMax, sd::detail::cpuWideSpinPoolMaxThreads())
                          : std::min<LongType>(8, physMax)));
    if (nW >= 2) {
        using FnT = typename std::remove_reference<Fn>::type;
        struct SpinCtx {
            FnT* fn;
            LongType total;
            int workers;
        } ctx{&runRange, numItems, nW};
        auto spinFn = +[](int taskId, void* raw) {
            auto* c = static_cast<SpinCtx*>(raw);
            const LongType s0 = (static_cast<LongType>(taskId) * c->total) / c->workers;
            const LongType s1 = (static_cast<LongType>(taskId + 1) * c->total) / c->workers;
            if (s0 < s1) (*c->fn)(s0, s1);
        };
        const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                                 : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
        if (ran) return;
    }
    auto func = PRAGMA_THREADS_FOR { runRange(static_cast<LongType>(start), static_cast<LongType>(stop)); };
    samediff::Threads::parallel_tad(func, 0, numItems, 1, std::min<LongType>(numItems, physMax));
}

// Every score, softmax term and routing weight is held in AccT, the DOUBLE_OR_FLOAT32 accumulator over the
// logit storage T (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cuda/moe_routing.cu takes -- and
// converts into T once, at the store.
template <typename T>
using MoeAccT = kernelspec::DoubleOrFloat32AccT<T>;

//////////////////////////////////////////////////////////////////////////////
// MoE top-K sigmoid routing (CPU)
// score_e = sigmoid(logit_e + bias_e), then select top-K.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void moeTopkSigmoidCpu_(NDArray* gatingLogits, NDArray* expertBias,
                                 NDArray* expertScores, NDArray* expertIndices,
                                 int topK, bool renormalize, float routingScale,
                                 int biasMode, float normEps) {
    using AccT = MoeAccT<T>;
    const LongType numExperts = gatingLogits->sizeAt(-1);
    const LongType numTokens = numExperts > 0 ? (gatingLogits->lengthOf() / numExperts) : 0;
    if (numTokens <= 0) return;

    const T* logits = gatingLogits->bufferAsT<T>();
    T* scores = expertScores->bufferAsT<T>();
    int32_t* indices = reinterpret_cast<int32_t*>(expertIndices->buffer());
    const AccT scale = static_cast<AccT>(routingScale);
    const AccT eps = static_cast<AccT>(normEps);

    std::vector<AccT> biasBuf;
    const AccT* bias = nullptr;
    if (expertBias != nullptr) {
        biasBuf.resize(static_cast<size_t>(numExperts));
        for (LongType e = 0; e < numExperts; ++e) {
            biasBuf[static_cast<size_t>(e)] = static_cast<AccT>(expertBias->e<double>(e));
        }
        bias = biasBuf.data();
    }

    moeRunSpinOrParallel_(numTokens, numTokens * numExperts * 4, [&](LongType start, LongType stop) {
        std::vector<AccT> probs(static_cast<size_t>(numExperts));
        std::vector<std::pair<AccT, int32_t>> expertVals(static_cast<size_t>(numExperts));

        for (LongType t = start; t < stop; ++t) {
            const T* tokenLogits = logits + t * numExperts;

            for (LongType e = 0; e < numExperts; ++e) {
                AccT logit = static_cast<AccT>(tokenLogits[e]);
                AccT b = (bias != nullptr) ? bias[e] : static_cast<AccT>(0);
                AccT prob;
                AccT selScore;
                if (biasMode == 1) {
                    prob = static_cast<AccT>(1) / (static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-logit));
                    selScore = prob + b;
                } else if (biasMode == 2) {
                    prob = static_cast<AccT>(1) / (static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-logit));
                    selScore = logit + b;
                } else {
                    AccT z = logit + b;
                    prob = static_cast<AccT>(1) / (static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-z));
                    selScore = prob;
                }
                probs[static_cast<size_t>(e)] = prob;
                expertVals[static_cast<size_t>(e)] = {selScore, static_cast<int32_t>(e)};
            }

            std::partial_sort(expertVals.begin(), expertVals.begin() + topK,
                             expertVals.end(),
                             [](const auto& a, const auto& b) {
                                 return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                             });

            AccT sumScores = static_cast<AccT>(0);
            if (renormalize) {
                for (int k = 0; k < topK; ++k) {
                    sumScores += probs[static_cast<size_t>(expertVals[k].second)];
                }
                if (eps > static_cast<AccT>(0)) {
                    sumScores += eps;
                } else if (sumScores == static_cast<AccT>(0)) {
                    sumScores = static_cast<AccT>(1);
                }
            }

            T* tokenScores = scores + t * topK;
            int32_t* tokenIndices = indices + t * topK;
            for (int k = 0; k < topK; ++k) {
                int32_t idx = expertVals[k].second;
                AccT s = probs[static_cast<size_t>(idx)];
                if (renormalize) {
                    s /= sumScores;
                }
                s *= scale;
                tokenScores[k] = static_cast<T>(s);
                tokenIndices[k] = idx;
            }
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// MoE top-K softmax routing (CPU)
// softmax(logits) with optional tanh softcapping, then select top-K.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void moeTopkSoftmaxCpu_(NDArray* gatingLogits, NDArray* expertScores,
                                 NDArray* expertIndices, int topK,
                                 bool renormalize, float softcapScale) {
    using AccT = MoeAccT<T>;
    const LongType numTokens = gatingLogits->sizeAt(0);
    const LongType numExperts = gatingLogits->sizeAt(1);

    const T* logits = gatingLogits->bufferAsT<T>();
    T* scores = expertScores->bufferAsT<T>();
    int32_t* indices = reinterpret_cast<int32_t*>(expertIndices->buffer());
    const AccT softcap = static_cast<AccT>(softcapScale);

    moeRunSpinOrParallel_(numTokens, numTokens * numExperts * 4, [&](LongType start, LongType stop) {
        std::vector<AccT> softmaxVals(numExperts);
        std::vector<std::pair<AccT, int32_t>> expertVals(numExperts);

        for (LongType t = start; t < stop; ++t) {
            const T* tokenLogits = logits + t * numExperts;

            // Optional softcapping: logits = tanh(logits / scale) * scale
            AccT maxLogit = -std::numeric_limits<AccT>::max();
            for (LongType e = 0; e < numExperts; ++e) {
                AccT val = static_cast<AccT>(tokenLogits[e]);
                if (softcapScale > 0.0f) {
                    val = sd::math::sd_tanh<AccT, AccT>(val / softcap) * softcap;
                }
                softmaxVals[e] = val;
                if (val > maxLogit) maxLogit = val;
            }

            // Softmax: exp(x - max) / sum
            AccT sumExp = static_cast<AccT>(0);
            for (LongType e = 0; e < numExperts; ++e) {
                softmaxVals[e] = sd::math::sd_exp<AccT, AccT>(softmaxVals[e] - maxLogit);
                sumExp += softmaxVals[e];
            }
            AccT invSum = static_cast<AccT>(1) / sumExp;
            for (LongType e = 0; e < numExperts; ++e) {
                softmaxVals[e] *= invSum;
                expertVals[e] = {softmaxVals[e], static_cast<int32_t>(e)};
            }

            // Partial sort for top-K
            std::partial_sort(expertVals.begin(), expertVals.begin() + topK,
                             expertVals.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });

            // Optional renormalization of top-K
            AccT sumTopK = static_cast<AccT>(0);
            if (renormalize) {
                for (int k = 0; k < topK; ++k) {
                    sumTopK += expertVals[k].first;
                }
                if (sumTopK == static_cast<AccT>(0)) sumTopK = static_cast<AccT>(1);
            }

            T* tokenScores = scores + t * topK;
            int32_t* tokenIndices = indices + t * topK;
            for (int k = 0; k < topK; ++k) {
                AccT s = expertVals[k].first;
                if (renormalize) {
                    s /= sumTopK;
                }
                tokenScores[k] = static_cast<T>(s);
                tokenIndices[k] = expertVals[k].second;
            }
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// MoE align block size (CPU)
// Sort tokens by expert, pad to blockSize multiples.
//////////////////////////////////////////////////////////////////////////////
void moeAlignBlockSize(LaunchContext* context,
                        NDArray* expertIndices,
                        int numExperts,
                        int blockSize,
                        NDArray* sortedTokenIds,
                        NDArray* expertIds,
                        NDArray* numTokensPerExpert) {
    const LongType numTokens = expertIndices->sizeAt(0);
    const int topK = static_cast<int>(expertIndices->sizeAt(1));
    NDArray::preparePrimaryUse({sortedTokenIds, expertIds, numTokensPerExpert}, {expertIndices});
    const int32_t* idxPtr = reinterpret_cast<const int32_t*>(expertIndices->buffer());

    // Count tokens per expert
    std::vector<int32_t> counts(numExperts, 0);
    for (LongType t = 0; t < numTokens; ++t) {
        for (int k = 0; k < topK; ++k) {
            int32_t expert = idxPtr[t * topK + k];
            if (expert >= 0 && expert < numExperts) {
                counts[expert]++;
            }
        }
    }

    // Write numTokensPerExpert
    int32_t* ntpe = reinterpret_cast<int32_t*>(numTokensPerExpert->buffer());
    for (int e = 0; e < numExperts; ++e) {
        ntpe[e] = counts[e];
    }

    // Compute padded counts and offsets
    std::vector<int32_t> paddedCounts(numExperts);
    std::vector<int32_t> offsets(numExperts);
    int32_t totalPadded = 0;
    for (int e = 0; e < numExperts; ++e) {
        paddedCounts[e] = ((counts[e] + blockSize - 1) / blockSize) * blockSize;
        offsets[e] = totalPadded;
        totalPadded += paddedCounts[e];
    }

    // Collect token IDs per expert
    std::vector<std::vector<int32_t>> perExpertTokens(numExperts);
    for (int e = 0; e < numExperts; ++e) {
        perExpertTokens[e].reserve(counts[e]);
    }

    for (LongType t = 0; t < numTokens; ++t) {
        for (int k = 0; k < topK; ++k) {
            int32_t expert = idxPtr[t * topK + k];
            if (expert >= 0 && expert < numExperts) {
                perExpertTokens[expert].push_back(static_cast<int32_t>(t));
            }
        }
    }

    // Fill sorted output arrays
    int32_t* sortedPtr = reinterpret_cast<int32_t*>(sortedTokenIds->buffer());
    int32_t* expertIdsPtr = reinterpret_cast<int32_t*>(expertIds->buffer());

    // Initialize to padding values
    LongType totalLen = sortedTokenIds->lengthOf();
    for (LongType i = 0; i < totalLen; ++i) {
        sortedPtr[i] = static_cast<int32_t>(numTokens);  // padding token ID
        expertIdsPtr[i] = numExperts;  // invalid expert
    }

    for (int e = 0; e < numExperts; ++e) {
        int32_t off = offsets[e];
        for (size_t i = 0; i < perExpertTokens[e].size(); ++i) {
            sortedPtr[off + i] = perExpertTokens[e][i];
            expertIdsPtr[off + i] = e;
        }
        // Padding positions keep default values
        for (int32_t i = static_cast<int32_t>(perExpertTokens[e].size()); i < paddedCounts[e]; ++i) {
            expertIdsPtr[off + i] = e;
        }
    }

    NDArray::registerPrimaryUse({sortedTokenIds, expertIds, numTokensPerExpert}, {expertIndices});
}

//////////////////////////////////////////////////////////////////////////////
// MoE sum reduce (CPU)
// output[t, d] = sum_k(expertOutputs[t, k, d] * routingWeights[t, k])
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void moeSumReduceCpu_(NDArray* expertOutputs, NDArray* routingWeights, NDArray* output, int topK) {
    using AccT = MoeAccT<T>;
    const LongType numTokens = output->sizeAt(0);
    const LongType hiddenDim = output->sizeAt(1);

    const T* expOut = expertOutputs->bufferAsT<T>();
    const T* weights = routingWeights->bufferAsT<T>();
    T* out = output->bufferAsT<T>();

    moeRunSpinOrParallel_(numTokens, numTokens * hiddenDim * std::max<int>(1, topK), [&](LongType start, LongType stop) {
        // The row accumulates in AccT and converts into T once, after the last expert.
        std::vector<AccT> accRow(hiddenDim);
        for (LongType t = start; t < stop; ++t) {
            T* outRow = out + t * hiddenDim;
            const T* wRow = weights + t * topK;

            // Zero the accumulator
            for (LongType d = 0; d < hiddenDim; ++d) {
                accRow[d] = static_cast<AccT>(0);
            }

            // Accumulate weighted expert outputs
            for (int k = 0; k < topK; ++k) {
                AccT w = static_cast<AccT>(wRow[k]);
                const T* expRow = expOut + (t * topK + k) * hiddenDim;
                for (LongType d = 0; d < hiddenDim; ++d) {
                    accRow[d] += static_cast<AccT>(expRow[d]) * w;
                }
            }

            for (LongType d = 0; d < hiddenDim; ++d) {
                outRow[d] = static_cast<T>(accRow[d]);
            }
        }
    });
}

void moeSumReduce(LaunchContext* context,
                   NDArray* expertOutputs,
                   NDArray* routingWeights,
                   NDArray* output,
                   int topK) {
    NDArray::preparePrimaryUse({output}, {expertOutputs, routingWeights});
    BUILD_SINGLE_SELECTOR(expertOutputs->dataType(), moeSumReduceCpu_,
                          (expertOutputs, routingWeights, output, topK), SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({output}, {expertOutputs, routingWeights});
}

//////////////////////////////////////////////////////////////////////////////
// Public: moeTopkSigmoid
//////////////////////////////////////////////////////////////////////////////
void moeTopkSigmoid(LaunchContext* context,
                      NDArray* gatingLogits,
                      NDArray* expertBias,
                      NDArray* expertScores,
                      NDArray* expertIndices,
                      int topK,
                      bool renormalize,
                      float routingScale,
                      int biasMode,
                      float normEps) {
    NDArray::preparePrimaryUse({expertScores, expertIndices}, {gatingLogits, expertBias});
    BUILD_SINGLE_SELECTOR(gatingLogits->dataType(), moeTopkSigmoidCpu_,
                          (gatingLogits, expertBias, expertScores, expertIndices,
                           topK, renormalize, routingScale, biasMode, normEps), SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({expertScores, expertIndices}, {gatingLogits, expertBias});
}

void moeTopkSigmoid(LaunchContext* context,
                      NDArray* gatingLogits,
                      NDArray* expertBias,
                      NDArray* expertScores,
                      NDArray* expertIndices,
                      int topK,
                      bool renormalize,
                      float routingScale) {
    moeTopkSigmoid(context, gatingLogits, expertBias, expertScores, expertIndices,
                   topK, renormalize, routingScale, 0, 0.0f);
}

//////////////////////////////////////////////////////////////////////////////
// Public: moeIndexedFfn (CPU reference — packed MXFP4 U8+UE8M0 and dense)
//////////////////////////////////////////////////////////////////////////////
static inline float moeCpuUe8m0Scale(uint8_t expByte) {
    uint32_t bits = (expByte == 0u) ? 0x00400000u : (static_cast<uint32_t>(expByte) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static inline float moeCpuApplyAct(float v, int actKind, float clampScale) {
    if (actKind == 0) {
        if (v <= 0.0f) return (v != v) ? v : 0.0f;
        float c = (clampScale > 0.0f) ? (clampScale * std::tanh(v / clampScale)) : v;
        return c * c;
    }
    if (actKind == 1) {
        return (v > 0.0f) ? (v * v) : ((v != v) ? v : 0.0f);
    }
    return v / (1.0f + std::exp(-v));
}

static inline float moeCpuDotMxfp4(const float* x, const uint8_t* wRow, const uint8_t* sRow, LongType K) {
    static constexpr float kE2m1[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const LongType nBlocks = K / 32;
    float acc = 0.0f;
    for (LongType b = 0; b < nBlocks; ++b) {
        const float sc = moeCpuUe8m0Scale(sRow[b]);
        const uint8_t* p = wRow + b * 16;
        const float* xb = x + b * 32;
        float blockSum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = p[j];
            blockSum += xb[2 * j] * kE2m1[byte & 0x0Fu] + xb[2 * j + 1] * kE2m1[(byte >> 4) & 0x0Fu];
        }
        acc += blockSum * sc;
    }
    return acc;
}

template <typename W>
static inline float moeCpuDotDenseT(const float* x, const W* wRow, LongType K) {
    float acc = 0.0f;
    for (LongType k = 0; k < K; ++k) {
        acc += x[k] * static_cast<float>(wRow[k]);
    }
    return acc;
}

static inline float moeCpuDotDense(const float* x, const void* wBase, DataType wType, LongType rowOffset, LongType K) {
    switch (wType) {
        case DataType::FLOAT32:
            return moeCpuDotDenseT<float>(x, static_cast<const float*>(wBase) + rowOffset, K);
        case DataType::HALF:
            return moeCpuDotDenseT<float16>(x, static_cast<const float16*>(wBase) + rowOffset, K);
        case DataType::BFLOAT16:
            return moeCpuDotDenseT<bfloat16>(x, static_cast<const bfloat16*>(wBase) + rowOffset, K);
        case DataType::DOUBLE:
            return moeCpuDotDenseT<double>(x, static_cast<const double*>(wBase) + rowOffset, K);
        default:
            THROW_EXCEPTION("moeIndexedFfn CPU: unsupported dense weight dtype");
    }
}

void moeIndexedFfn(LaunchContext* context,
                     NDArray* x,
                     NDArray* wUp,
                     NDArray* wDown,
                     NDArray* topkIdx,
                     NDArray* topkWeights,
                     NDArray* wUpScale,
                     NDArray* wDownScale,
                     NDArray* output,
                     int actKind,
                     float clampScale) {
    (void)context;
    const LongType dIn = x->sizeAt(-1);
    const LongType numTokens = dIn > 0 ? (x->lengthOf() / dIn) : 0;
    const LongType numExperts = wUp->sizeAt(0);
    const LongType hExp = wUp->sizeAt(1);
    const int topK = static_cast<int>(topkIdx->sizeAt(-1));
    if (numTokens <= 0 || dIn <= 0 || hExp <= 0 || topK <= 0) return;

    const bool isMxfp4 = (wUp->dataType() == DataType::UINT8);
    if (isMxfp4) {
        NDArray::preparePrimaryUse({output}, {x, wUp, wDown, topkIdx, topkWeights, wUpScale, wDownScale});
    } else {
        NDArray::preparePrimaryUse({output}, {x, wUp, wDown, topkIdx, topkWeights});
    }

    const DataType xType = x->dataType();
    const DataType wUpType = wUp->dataType();
    const DataType wDownType = wDown->dataType();
    const DataType idxType = topkIdx->dataType();
    const DataType wgtType = topkWeights->dataType();
    const DataType outType = output->dataType();

    const void* xBuf = x->buffer();
    const void* wUpBuf = wUp->buffer();
    const void* wDownBuf = wDown->buffer();
    const void* idxBuf = topkIdx->buffer();
    const void* wgtBuf = topkWeights->buffer();
    const uint8_t* wUpScaleBuf = isMxfp4 ? static_cast<const uint8_t*>(wUpScale->buffer()) : nullptr;
    const uint8_t* wDownScaleBuf = isMxfp4 ? static_cast<const uint8_t*>(wDownScale->buffer()) : nullptr;
    void* outBuf = output->buffer();

    const LongType upRowStride = wUp->sizeAt(2);
    const LongType downRowStride = wDown->sizeAt(2);
    const LongType upScaleStride = isMxfp4 ? wUpScale->sizeAt(2) : 0;
    const LongType downScaleStride = isMxfp4 ? wDownScale->sizeAt(2) : 0;

    auto readFloat = [](const void* buf, DataType dt, LongType idx) -> float {
        switch (dt) {
            case DataType::FLOAT32: return static_cast<const float*>(buf)[idx];
            case DataType::HALF: return static_cast<float>(static_cast<const float16*>(buf)[idx]);
            case DataType::BFLOAT16: return static_cast<float>(static_cast<const bfloat16*>(buf)[idx]);
            case DataType::DOUBLE: return static_cast<float>(static_cast<const double*>(buf)[idx]);
            default: return 0.0f;
        }
    };
    auto writeFloat = [](void* buf, DataType dt, LongType idx, float val) {
        switch (dt) {
            case DataType::FLOAT32: static_cast<float*>(buf)[idx] = val; break;
            case DataType::HALF: static_cast<float16*>(buf)[idx] = static_cast<float16>(val); break;
            case DataType::BFLOAT16: static_cast<bfloat16*>(buf)[idx] = static_cast<bfloat16>(val); break;
            case DataType::DOUBLE: static_cast<double*>(buf)[idx] = static_cast<double>(val); break;
            default: break;
        }
    };
    auto readIdx = [](const void* buf, DataType dt, LongType idx) -> LongType {
        return (dt == DataType::INT64) ? static_cast<const LongType*>(buf)[idx]
                                       : static_cast<LongType>(static_cast<const int32_t*>(buf)[idx]);
    };

    const LongType workOps = numTokens * static_cast<LongType>(topK) * hExp * dIn * 2;
    moeRunSpinOrParallel_(numTokens, workOps, [&](LongType start, LongType stop) {
        std::vector<float> xRow(static_cast<size_t>(dIn));
        std::vector<float> inter(static_cast<size_t>(hExp));
        std::vector<float> accOut(static_cast<size_t>(dIn));

        for (LongType t = start; t < stop; ++t) {
            for (LongType d = 0; d < dIn; ++d) {
                xRow[static_cast<size_t>(d)] = readFloat(xBuf, xType, t * dIn + d);
                accOut[static_cast<size_t>(d)] = 0.0f;
            }
            for (int k = 0; k < topK; ++k) {
                const LongType slot = t * topK + k;
                const LongType e = readIdx(idxBuf, idxType, slot);
                if (e < 0 || e >= numExperts) continue;
                const float rw = readFloat(wgtBuf, wgtType, slot);

                if (isMxfp4) {
                    const uint8_t* uBase = static_cast<const uint8_t*>(wUpBuf) + e * hExp * upRowStride;
                    const uint8_t* usBase = wUpScaleBuf + e * hExp * upScaleStride;
                    for (LongType h = 0; h < hExp; ++h) {
                        float v = moeCpuDotMxfp4(xRow.data(), uBase + h * upRowStride, usBase + h * upScaleStride, dIn);
                        inter[static_cast<size_t>(h)] = moeCpuApplyAct(v, actKind, clampScale);
                    }
                    const uint8_t* dBase = static_cast<const uint8_t*>(wDownBuf) + e * dIn * downRowStride;
                    const uint8_t* dsBase = wDownScaleBuf + e * dIn * downScaleStride;
                    for (LongType d = 0; d < dIn; ++d) {
                        float v = moeCpuDotMxfp4(inter.data(), dBase + d * downRowStride, dsBase + d * downScaleStride, hExp);
                        accOut[static_cast<size_t>(d)] += rw * v;
                    }
                } else {
                    const LongType uExpOff = e * hExp * upRowStride;
                    for (LongType h = 0; h < hExp; ++h) {
                        float v = moeCpuDotDense(xRow.data(), wUpBuf, wUpType, uExpOff + h * upRowStride, dIn);
                        inter[static_cast<size_t>(h)] = moeCpuApplyAct(v, actKind, clampScale);
                    }
                    const LongType dExpOff = e * dIn * downRowStride;
                    for (LongType d = 0; d < dIn; ++d) {
                        float v = moeCpuDotDense(inter.data(), wDownBuf, wDownType, dExpOff + d * downRowStride, hExp);
                        accOut[static_cast<size_t>(d)] += rw * v;
                    }
                }
            }
            for (LongType d = 0; d < dIn; ++d) {
                writeFloat(outBuf, outType, t * dIn + d, accOut[static_cast<size_t>(d)]);
            }
        }
    });

    if (isMxfp4) {
        NDArray::registerPrimaryUse({output}, {x, wUp, wDown, topkIdx, topkWeights, wUpScale, wDownScale});
    } else {
        NDArray::registerPrimaryUse({output}, {x, wUp, wDown, topkIdx, topkWeights});
    }
}

static inline float moeCpuE4M3FnToFloat_(uint8_t b) {
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0u) {
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return (b & 0x80u) ? -mag : mag;
    }
    if (exp == 15u && mant == 7u) {
        return 0.0f;
    }
    const uint32_t bits = (static_cast<uint32_t>(b & 0x80u) << 24) | ((exp + 120u) << 23) | (mant << 20);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static inline float moeCpuDotNvfp4Row_(const float* x, const uint8_t* wRow, const uint8_t* sRow, LongType K) {
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const LongType nBlocks = K / 16;
    float acc = 0.0f;
    for (LongType b = 0; b < nBlocks; ++b) {
        const float bs = moeCpuE4M3FnToFloat_(sRow[b]);
        const uint8_t* wb = wRow + b * 8;
        const float* xb = x + b * 16;
        float sum = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t packed = wb[j];
            sum += xb[2 * j] * kE2M1[packed & 0x0Fu] + xb[2 * j + 1] * kE2M1[(packed >> 4) & 0x0Fu];
        }
        acc += sum * bs;
    }
    return acc;
}

static inline float moeCpuReadF(const void* buf, DataType dt, LongType idx);
static inline void moeCpuWriteF(void* buf, DataType dt, LongType idx, float val);

void moeIndexedFfnNvfp4(LaunchContext* context,
                        NDArray* x,
                        NDArray* wUp,
                        NDArray* wDown,
                        NDArray* topkIdx,
                        NDArray* topkWeights,
                        NDArray* wUpScale,
                        NDArray* wDownScale,
                        NDArray* wUpGlobal,
                        NDArray* wDownGlobal,
                        NDArray* output,
                        int actKind,
                        float clampScale) {
    (void)context;
    const LongType dIn = x->sizeAt(-1);
    const LongType numTokens = dIn > 0 ? (x->lengthOf() / dIn) : 0;
    const LongType numExperts = wUp->sizeAt(0);
    const bool isSwiGlu = (actKind == 3);
    const LongType mUp = wUp->sizeAt(1);
    const LongType hExp = isSwiGlu ? (mUp / 2) : mUp;
    const LongType topK = topkIdx->sizeAt(-1);
    if (numTokens <= 0 || dIn <= 0 || hExp <= 0 || topK <= 0) return;

    NDArray::preparePrimaryUse({output}, {x, wUp, wDown, topkIdx, topkWeights, wUpScale, wDownScale, wUpGlobal, wDownGlobal});

    const void* xBuf = x->buffer();
    const DataType xType = x->dataType();
    const uint8_t* wUpU8 = static_cast<const uint8_t*>(wUp->buffer());
    const uint8_t* wDownU8 = static_cast<const uint8_t*>(wDown->buffer());
    const uint8_t* sUpU8 = static_cast<const uint8_t*>(wUpScale->buffer());
    const uint8_t* sDownU8 = static_cast<const uint8_t*>(wDownScale->buffer());
    const float* gUpF32 = static_cast<const float*>(wUpGlobal->buffer());
    const float* gDownF32 = static_cast<const float*>(wDownGlobal->buffer());
    const void* idxBuf = topkIdx->buffer();
    const DataType idxType = topkIdx->dataType();
    const void* wgtBuf = topkWeights->buffer();
    const DataType wgtType = topkWeights->dataType();
    void* outBuf = output->buffer();
    const DataType outType = output->dataType();

    const LongType upRowBytes = dIn / 2;
    const LongType upScaleCols = dIn / 16;
    const LongType dnRowBytes = hExp / 2;
    const LongType dnScaleCols = hExp / 16;

    samediff::Threads::parallel_for([&](uint64_t threadId, int64_t start, int64_t stop, int64_t inc) {
        (void)threadId;
        std::vector<float> xRow(static_cast<size_t>(dIn));
        std::vector<float> inter(static_cast<size_t>(hExp));
        std::vector<float> accOut(static_cast<size_t>(dIn));

        for (int64_t t = start; t < stop; t += inc) {
            for (LongType d = 0; d < dIn; ++d) {
                xRow[static_cast<size_t>(d)] = moeCpuReadF(xBuf, xType, t * dIn + d);
                accOut[static_cast<size_t>(d)] = 0.0f;
            }
            for (LongType k = 0; k < topK; ++k) {
                const LongType slot = t * topK + k;
                const LongType e = (idxType == DataType::INT64)
                                       ? static_cast<LongType>(static_cast<const int64_t*>(idxBuf)[slot])
                                       : static_cast<LongType>(static_cast<const int32_t*>(idxBuf)[slot]);
                if (e < 0 || e >= numExperts) continue;
                const float rw = moeCpuReadF(wgtBuf, wgtType, slot);
                const float gDn = gDownF32[e];

                const uint8_t* wUpExp = wUpU8 + e * mUp * upRowBytes;
                const uint8_t* sUpExp = sUpU8 + e * mUp * upScaleCols;
                if (isSwiGlu) {
                    const float gGate = gUpF32[e * 2];
                    const float gUp = gUpF32[e * 2 + 1];
                    for (LongType h = 0; h < hExp; ++h) {
                        const float gv = moeCpuDotNvfp4Row_(xRow.data(), wUpExp + h * upRowBytes,
                                                            sUpExp + h * upScaleCols, dIn) * gGate;
                        const float uv = moeCpuDotNvfp4Row_(xRow.data(), wUpExp + (h + hExp) * upRowBytes,
                                                            sUpExp + (h + hExp) * upScaleCols, dIn) * gUp;
                        const float siluG = gv / (1.0f + std::exp(-gv));
                        inter[static_cast<size_t>(h)] = siluG * uv;
                    }
                } else {
                    const float gUp = gUpF32[e];
                    for (LongType h = 0; h < hExp; ++h) {
                        const float v = moeCpuDotNvfp4Row_(xRow.data(), wUpExp + h * upRowBytes,
                                                           sUpExp + h * upScaleCols, dIn) * gUp;
                        inter[static_cast<size_t>(h)] = moeCpuApplyAct(v, actKind, clampScale);
                    }
                }

                const uint8_t* wDnExp = wDownU8 + e * dIn * dnRowBytes;
                const uint8_t* sDnExp = sDownU8 + e * dIn * dnScaleCols;
                const float dnScale = rw * gDn;
                for (LongType d = 0; d < dIn; ++d) {
                    const float v = moeCpuDotNvfp4Row_(inter.data(), wDnExp + d * dnRowBytes,
                                                       sDnExp + d * dnScaleCols, hExp);
                    accOut[static_cast<size_t>(d)] += dnScale * v;
                }
            }
            for (LongType d = 0; d < dIn; ++d) {
                moeCpuWriteF(outBuf, outType, t * dIn + d, accOut[static_cast<size_t>(d)]);
            }
        }
    }, 0, numTokens);

    NDArray::registerPrimaryUse({output}, {x, wUp, wDown, topkIdx, topkWeights, wUpScale, wDownScale, wUpGlobal, wDownGlobal});
}

static inline float moeCpuGgmlMxfp4HalfScale_(uint8_t e) {
    uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static inline float moeCpuDotGgmlRow_(const float* x, const uint8_t* wRow, int quantType, LongType K) {
    if (quantType == 23) {  // GGML_TYPE_MXFP4: 17 bytes per 32 elems (lo=0..15, hi=16..31)
        static constexpr float kMxfp4[16] = {
            0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
            0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
        };
        const LongType nBlocks = K / 32;
        float acc = 0.0f;
        for (LongType b = 0; b < nBlocks; ++b) {
            const uint8_t* blk = wRow + b * 17;
            const float d = moeCpuGgmlMxfp4HalfScale_(blk[0]);
            const float* xb = x + b * 32;
            float bs = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t packed = blk[1 + j];
                bs += xb[j] * kMxfp4[packed & 0x0Fu] + xb[j + 16] * kMxfp4[(packed >> 4) & 0x0Fu];
            }
            acc += bs * d;
        }
        return acc;
    }
    namespace ggml = kernelspec::ggml;
    const int epb = ggml::blockElements(quantType);
    const int bpb = ggml::blockBytes(quantType);
    const LongType nBlocks = K / epb;
    float acc = 0.0f;
    for (LongType b = 0; b < nBlocks; ++b) {
        ggml::ScalarAccess access{wRow + b * bpb};
        const float* xb = x + b * epb;
        for (int j = 0; j < epb; ++j) {
            acc += xb[j] * static_cast<float>(ggml::decode(access, quantType, j));
        }
    }
    return acc;
}

void moeIndexedFfnExtended(LaunchContext* context,
                           NDArray* x,
                           NDArray* wGate,
                           NDArray* wUp,
                           NDArray* wDown,
                           NDArray* topkIdx,
                           NDArray* topkWeights,
                           NDArray* output,
                           int actKind,
                           float clampScale,
                           int gateQuantType,
                           int upQuantType,
                           int downQuantType,
                           LongType hExp) {
    (void)context;
    const LongType dIn = x->sizeAt(-1);
    const LongType numTokens = dIn > 0 ? (x->lengthOf() / dIn) : 0;
    const LongType numExperts = wUp->sizeAt(0);
    const int topK = static_cast<int>(topkIdx->sizeAt(-1));
    if (numTokens <= 0 || dIn <= 0 || hExp <= 0 || topK <= 0) return;

    if (wGate != nullptr) {
        NDArray::preparePrimaryUse({output}, {x, wGate, wUp, wDown, topkIdx, topkWeights});
    } else {
        NDArray::preparePrimaryUse({output}, {x, wUp, wDown, topkIdx, topkWeights});
    }

    const bool isSwiGlu = (actKind == 3);
    const bool fusedGateUp = (isSwiGlu && wGate == nullptr);
    const DataType xType = x->dataType();
    const DataType wGateType = wGate != nullptr ? wGate->dataType() : wUp->dataType();
    const DataType wUpType = wUp->dataType();
    const DataType wDownType = wDown->dataType();
    const DataType idxType = topkIdx->dataType();
    const DataType wgtType = topkWeights->dataType();
    const DataType outType = output->dataType();

    const void* xBuf = x->buffer();
    const void* wGateBuf = wGate != nullptr ? wGate->buffer() : nullptr;
    const void* wUpBuf = wUp->buffer();
    const void* wDownBuf = wDown->buffer();
    const void* idxBuf = topkIdx->buffer();
    const void* wgtBuf = topkWeights->buffer();
    void* outBuf = output->buffer();

    const LongType gateRowStride = wGate != nullptr ? wGate->sizeAt(2) : wUp->sizeAt(2);
    const LongType upRowStride = wUp->sizeAt(2);
    const LongType downRowStride = wDown->sizeAt(2);

    auto readFloat = [](const void* buf, DataType dt, LongType idx) -> float {
        switch (dt) {
            case DataType::FLOAT32: return static_cast<const float*>(buf)[idx];
            case DataType::HALF: return static_cast<float>(static_cast<const float16*>(buf)[idx]);
            case DataType::BFLOAT16: return static_cast<float>(static_cast<const bfloat16*>(buf)[idx]);
            case DataType::DOUBLE: return static_cast<float>(static_cast<const double*>(buf)[idx]);
            default: return 0.0f;
        }
    };
    auto writeFloat = [](void* buf, DataType dt, LongType idx, float val) {
        switch (dt) {
            case DataType::FLOAT32: static_cast<float*>(buf)[idx] = val; break;
            case DataType::HALF: static_cast<float16*>(buf)[idx] = static_cast<float16>(val); break;
            case DataType::BFLOAT16: static_cast<bfloat16*>(buf)[idx] = static_cast<bfloat16>(val); break;
            case DataType::DOUBLE: static_cast<double*>(buf)[idx] = static_cast<double>(val); break;
            default: break;
        }
    };
    auto readIdx = [](const void* buf, DataType dt, LongType idx) -> LongType {
        return (dt == DataType::INT64) ? static_cast<const LongType*>(buf)[idx]
                                       : static_cast<LongType>(static_cast<const int32_t*>(buf)[idx]);
    };
    auto dotRow = [](const float* vec, const void* wBase, DataType wDt, int qType, LongType rowOff, LongType K) -> float {
        if (qType >= 0) {
            return moeCpuDotGgmlRow_(vec, static_cast<const uint8_t*>(wBase) + rowOff, qType, K);
        }
        return moeCpuDotDense(vec, wBase, wDt, rowOff, K);
    };

    const LongType workOps = numTokens * static_cast<LongType>(topK) * hExp * dIn * (isSwiGlu ? 3 : 2);
    moeRunSpinOrParallel_(numTokens, workOps, [&](LongType start, LongType stop) {
        std::vector<float> xRow(static_cast<size_t>(dIn));
        std::vector<float> inter(static_cast<size_t>(hExp));
        std::vector<float> accOut(static_cast<size_t>(dIn));

        for (LongType t = start; t < stop; ++t) {
            for (LongType d = 0; d < dIn; ++d) {
                xRow[static_cast<size_t>(d)] = readFloat(xBuf, xType, t * dIn + d);
                accOut[static_cast<size_t>(d)] = 0.0f;
            }
            for (int k = 0; k < topK; ++k) {
                const LongType slot = t * topK + k;
                const LongType e = readIdx(idxBuf, idxType, slot);
                if (e < 0 || e >= numExperts) continue;
                const float rw = readFloat(wgtBuf, wgtType, slot);

                if (isSwiGlu) {
                    const void* gBase = fusedGateUp ? wUpBuf : wGateBuf;
                    const DataType gDt = fusedGateUp ? wUpType : wGateType;
                    const int gQ = fusedGateUp ? upQuantType : gateQuantType;
                    const LongType gStr = fusedGateUp ? upRowStride : gateRowStride;
                    const LongType gExpBase = fusedGateUp ? (e * (2 * hExp) * upRowStride) : (e * hExp * gStr);
                    const LongType uExpBase = fusedGateUp ? ((e * (2 * hExp) + hExp) * upRowStride) : (e * hExp * upRowStride);
                    for (LongType h = 0; h < hExp; ++h) {
                        const float gv = dotRow(xRow.data(), gBase, gDt, gQ, gExpBase + h * gStr, dIn);
                        const float uv = dotRow(xRow.data(), wUpBuf, wUpType, upQuantType, uExpBase + h * upRowStride, dIn);
                        inter[static_cast<size_t>(h)] = (gv / (1.0f + std::exp(-gv))) * uv;
                    }
                } else {
                    const LongType uExpBase = e * hExp * upRowStride;
                    for (LongType h = 0; h < hExp; ++h) {
                        const float uv = dotRow(xRow.data(), wUpBuf, wUpType, upQuantType, uExpBase + h * upRowStride, dIn);
                        inter[static_cast<size_t>(h)] = moeCpuApplyAct(uv, actKind, clampScale);
                    }
                }

                const LongType dExpBase = e * dIn * downRowStride;
                for (LongType d = 0; d < dIn; ++d) {
                    const float dv = dotRow(inter.data(), wDownBuf, wDownType, downQuantType, dExpBase + d * downRowStride, hExp);
                    accOut[static_cast<size_t>(d)] += rw * dv;
                }
            }
            for (LongType d = 0; d < dIn; ++d) {
                writeFloat(outBuf, outType, t * dIn + d, accOut[static_cast<size_t>(d)]);
            }
        }
    });

    if (wGate != nullptr) {
        NDArray::registerPrimaryUse({output}, {x, wGate, wUp, wDown, topkIdx, topkWeights});
    } else {
        NDArray::registerPrimaryUse({output}, {x, wUp, wDown, topkIdx, topkWeights});
    }
}

//////////////////////////////////////////////////////////////////////////////
// Public: clampedSquaredRelu (CPU)
//////////////////////////////////////////////////////////////////////////////
static inline float moeCpuReadF(const void* buf, DataType dt, LongType idx) {
    switch (dt) {
        case DataType::FLOAT32: return static_cast<const float*>(buf)[idx];
        case DataType::HALF: return static_cast<float>(static_cast<const float16*>(buf)[idx]);
        case DataType::BFLOAT16: return static_cast<float>(static_cast<const bfloat16*>(buf)[idx]);
        case DataType::DOUBLE: return static_cast<float>(static_cast<const double*>(buf)[idx]);
        default: return 0.0f;
    }
}

static inline void moeCpuWriteF(void* buf, DataType dt, LongType idx, float val) {
    switch (dt) {
        case DataType::FLOAT32: static_cast<float*>(buf)[idx] = val; break;
        case DataType::HALF: static_cast<float16*>(buf)[idx] = static_cast<float16>(val); break;
        case DataType::BFLOAT16: static_cast<bfloat16*>(buf)[idx] = static_cast<bfloat16>(val); break;
        case DataType::DOUBLE: static_cast<double*>(buf)[idx] = static_cast<double>(val); break;
        default: break;
    }
}

void clampedSquaredRelu(LaunchContext* context, NDArray* input, NDArray* output, float clampScale) {
    (void)context;
    const LongType n = input->lengthOf();
    if (n <= 0) return;
    NDArray::preparePrimaryUse({output}, {input});
    const void* inBuf = input->buffer();
    void* outBuf = output->buffer();
    const DataType inDt = input->dataType();
    const DataType outDt = output->dataType();
    moeRunSpinOrParallel_(n, n * 4, [&](LongType start, LongType stop) {
        for (LongType i = start; i < stop; ++i) {
            const float v = moeCpuReadF(inBuf, inDt, i);
            moeCpuWriteF(outBuf, outDt, i, moeCpuApplyAct(v, 0, clampScale));
        }
    });
    NDArray::registerPrimaryUse({output}, {input});
}

//////////////////////////////////////////////////////////////////////////////
// Public: wideStreamReadRmsNorm (CPU)
//////////////////////////////////////////////////////////////////////////////
void wideStreamReadRmsNorm(LaunchContext* context, NDArray* streams, NDArray* readW,
                           NDArray* normW, NDArray* output, float eps) {
    (void)context;
    const LongType H = streams->sizeAt(-1);
    const LongType S = streams->sizeAt(-2);
    const LongType numTokens = (S > 0 && H > 0) ? (streams->lengthOf() / (S * H)) : 0;
    if (numTokens <= 0) return;
    NDArray::preparePrimaryUse({output}, {streams, readW, normW});
    const void* sBuf = streams->buffer();
    const void* rwBuf = readW->buffer();
    const void* nwBuf = normW->buffer();
    void* outBuf = output->buffer();
    const DataType sDt = streams->dataType();
    const DataType rwDt = readW->dataType();
    const DataType nwDt = normW->dataType();
    const DataType outDt = output->dataType();

    std::vector<float> rw(static_cast<size_t>(S));
    for (LongType s = 0; s < S; ++s) rw[static_cast<size_t>(s)] = moeCpuReadF(rwBuf, rwDt, s);
    std::vector<float> nw(static_cast<size_t>(H));
    for (LongType h = 0; h < H; ++h) nw[static_cast<size_t>(h)] = moeCpuReadF(nwBuf, nwDt, h);

    moeRunSpinOrParallel_(numTokens, numTokens * S * H * 2, [&](LongType start, LongType stop) {
        std::vector<float> row(static_cast<size_t>(H));
        for (LongType t = start; t < stop; ++t) {
            double sumSq = 0.0;
            const LongType base = t * S * H;
            for (LongType h = 0; h < H; ++h) {
                float acc = 0.0f;
                for (LongType s = 0; s < S; ++s) {
                    acc += moeCpuReadF(sBuf, sDt, base + s * H + h) * rw[static_cast<size_t>(s)];
                }
                row[static_cast<size_t>(h)] = acc;
                sumSq += static_cast<double>(acc) * static_cast<double>(acc);
            }
            const float invRms = 1.0f / std::sqrt(static_cast<float>(sumSq / static_cast<double>(H)) + eps);
            for (LongType h = 0; h < H; ++h) {
                moeCpuWriteF(outBuf, outDt, t * H + h, row[static_cast<size_t>(h)] * invRms * nw[static_cast<size_t>(h)]);
            }
        }
    });
    NDArray::registerPrimaryUse({output}, {streams, readW, normW});
}

//////////////////////////////////////////////////////////////////////////////
// Public: wideStreamMixWrite (CPU)
//////////////////////////////////////////////////////////////////////////////
void wideStreamMixWrite(LaunchContext* context, NDArray* streams, NDArray* mixW,
                        NDArray* writeW, NDArray* update, NDArray* output) {
    (void)context;
    const LongType H = streams->sizeAt(-1);
    const LongType S = streams->sizeAt(-2);
    const LongType numTokens = (S > 0 && H > 0) ? (streams->lengthOf() / (S * H)) : 0;
    if (numTokens <= 0) return;
    NDArray::preparePrimaryUse({output}, {streams, mixW, writeW, update});
    const void* sBuf = streams->buffer();
    const void* mBuf = mixW->buffer();
    const void* wBuf = writeW->buffer();
    const void* uBuf = update->buffer();
    void* outBuf = output->buffer();
    const DataType sDt = streams->dataType();
    const DataType mDt = mixW->dataType();
    const DataType wDt = writeW->dataType();
    const DataType uDt = update->dataType();
    const DataType outDt = output->dataType();

    std::vector<float> mix(static_cast<size_t>(S * S));
    for (LongType i = 0; i < S * S; ++i) mix[static_cast<size_t>(i)] = moeCpuReadF(mBuf, mDt, i);
    std::vector<float> ww(static_cast<size_t>(S));
    for (LongType s = 0; s < S; ++s) ww[static_cast<size_t>(s)] = moeCpuReadF(wBuf, wDt, s);

    moeRunSpinOrParallel_(numTokens, numTokens * S * S * H, [&](LongType start, LongType stop) {
        std::vector<float> sIn(static_cast<size_t>(S));
        for (LongType t = start; t < stop; ++t) {
            const LongType base = t * S * H;
            for (LongType h = 0; h < H; ++h) {
                for (LongType s = 0; s < S; ++s) sIn[static_cast<size_t>(s)] = moeCpuReadF(sBuf, sDt, base + s * H + h);
                const float u = moeCpuReadF(uBuf, uDt, t * H + h);
                for (LongType so = 0; so < S; ++so) {
                    float acc = ww[static_cast<size_t>(so)] * u;
                    for (LongType si = 0; si < S; ++si) {
                        acc += mix[static_cast<size_t>(so * S + si)] * sIn[static_cast<size_t>(si)];
                    }
                    moeCpuWriteF(outBuf, outDt, base + so * H + h, acc);
                }
            }
        }
    });
    NDArray::registerPrimaryUse({output}, {streams, mixW, writeW, update});
}

//////////////////////////////////////////////////////////////////////////////
// SIMD F32 dot helpers for tiled CPU dsaLightningIndexer (llama.cpp PR #35514)
//////////////////////////////////////////////////////////////////////////////
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static inline float dsaHsum256_(const __m256 v) {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

__attribute__((target("avx2,fma")))
static float dsaDotF32Avx2_(const float* q, const float* k, LongType n) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    LongType d = 0;
    for (; d + 16 <= n; d += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), _mm256_loadu_ps(k + d), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8), _mm256_loadu_ps(k + d + 8), a1);
    }
    for (; d + 8 <= n; d += 8) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), _mm256_loadu_ps(k + d), a0);
    }
    float sum = dsaHsum256_(_mm256_add_ps(a0, a1));
    for (; d < n; ++d) sum += q[d] * k[d];
    return sum;
}

__attribute__((target("avx2,fma")))
static void dsaDotF32x4Avx2_(const float* q, const float* k0, const float* k1,
                             const float* k2, const float* k3, LongType n, float out[4]) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    LongType d = 0;
    for (; d + 8 <= n; d += 8) {
        const __m256 qv = _mm256_loadu_ps(q + d);
        a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k0 + d), a0);
        a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k1 + d), a1);
        a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k2 + d), a2);
        a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k3 + d), a3);
    }
    float s0 = dsaHsum256_(a0);
    float s1 = dsaHsum256_(a1);
    float s2 = dsaHsum256_(a2);
    float s3 = dsaHsum256_(a3);
    for (; d < n; ++d) {
        const float qv = q[d];
        s0 += qv * k0[d];
        s1 += qv * k1[d];
        s2 += qv * k2[d];
        s3 += qv * k3[d];
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
}
#endif

static inline float dsaDotF32_(const float* q, const float* k, LongType n) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    LongType d = 0;
    for (; d + 8 <= n; d += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(q + d), vld1q_f32(k + d));
        a1 = vfmaq_f32(a1, vld1q_f32(q + d + 4), vld1q_f32(k + d + 4));
    }
    for (; d + 4 <= n; d += 4) {
        a0 = vfmaq_f32(a0, vld1q_f32(q + d), vld1q_f32(k + d));
    }
    float sum = vaddvq_f32(vaddq_f32(a0, a1));
    for (; d < n; ++d) sum += q[d] * k[d];
    return sum;
#else
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    static const bool hasAvx2Fma = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
    if (hasAvx2Fma) return dsaDotF32Avx2_(q, k, n);
#endif
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    LongType d = 0;
    for (; d + 4 <= n; d += 4) {
        s0 += q[d] * k[d];
        s1 += q[d + 1] * k[d + 1];
        s2 += q[d + 2] * k[d + 2];
        s3 += q[d + 3] * k[d + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; d < n; ++d) sum += q[d] * k[d];
    return sum;
#endif
}

static inline void dsaDotF32x4_(const float* q, const float* k0, const float* k1,
                                const float* k2, const float* k3, LongType n, float out[4]) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    LongType d = 0;
    for (; d + 4 <= n; d += 4) {
        const float32x4_t qv = vld1q_f32(q + d);
        a0 = vfmaq_f32(a0, qv, vld1q_f32(k0 + d));
        a1 = vfmaq_f32(a1, qv, vld1q_f32(k1 + d));
        a2 = vfmaq_f32(a2, qv, vld1q_f32(k2 + d));
        a3 = vfmaq_f32(a3, qv, vld1q_f32(k3 + d));
    }
    float s0 = vaddvq_f32(a0);
    float s1 = vaddvq_f32(a1);
    float s2 = vaddvq_f32(a2);
    float s3 = vaddvq_f32(a3);
    for (; d < n; ++d) {
        const float qv = q[d];
        s0 += qv * k0[d];
        s1 += qv * k1[d];
        s2 += qv * k2[d];
        s3 += qv * k3[d];
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
    return;
#else
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    static const bool hasAvx2Fma = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
    if (hasAvx2Fma) {
        dsaDotF32x4Avx2_(q, k0, k1, k2, k3, n, out);
        return;
    }
#endif
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (LongType d = 0; d < n; ++d) {
        const float qv = q[d];
        s0 += qv * k0[d];
        s1 += qv * k1[d];
        s2 += qv * k2[d];
        s3 += qv * k3[d];
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
#endif
}

//////////////////////////////////////////////////////////////////////////////
// Public: dsaLightningIndexer (CPU)
//////////////////////////////////////////////////////////////////////////////
void dsaLightningIndexer(LaunchContext* context, NDArray* idxQ, NDArray* idxK, NDArray* idxW,
                         NDArray* pastQsaKCache, NDArray* causalMask, NDArray* cachePosition,
                         NDArray* qsaKCacheOut, NDArray* effectiveMask,
                         int topK, float wScale, float maskFill) {
    (void)context;
    const LongType B = idxQ->sizeAt(0);
    const LongType Tq = idxQ->sizeAt(1);
    const LongType Hidx = idxQ->sizeAt(2);
    const LongType Didx = idxQ->sizeAt(3);
    const LongType Tk = pastQsaKCache->sizeAt(1);
    if (B <= 0 || Tq <= 0 || Tk <= 0) return;

    NDArray::preparePrimaryUse({qsaKCacheOut, effectiveMask},
                               {idxQ, idxK, idxW, pastQsaKCache, causalMask, cachePosition});

    const bool posIsInt64 = (cachePosition->dataType() == DataType::INT64);
    const LongType cachePosBatchStride =
        (cachePosition->lengthOf() > 1 && cachePosition->lengthOf() >= B) ? cachePosition->strideAt(0) : 0;
    auto cachePosFor = [&](LongType b) -> LongType {
        const LongType idx = b * cachePosBatchStride;
        return posIsInt64
            ? static_cast<const LongType*>(cachePosition->buffer())[idx]
            : static_cast<LongType>(static_cast<const int32_t*>(cachePosition->buffer())[idx]);
    };

    const void* qBuf = idxQ->buffer();
    const void* kBuf = idxK->buffer();
    const void* wBuf = idxW->buffer();
    const void* pastBuf = pastQsaKCache->buffer();
    const float* maskBuf = static_cast<const float*>(causalMask->buffer());
    void* kOutBuf = qsaKCacheOut->buffer();
    float* effOutBuf = static_cast<float*>(effectiveMask->buffer());

    const DataType qDt = idxQ->dataType();
    const DataType kDt = idxK->dataType();
    const DataType wDt = idxW->dataType();
    const DataType pastDt = pastQsaKCache->dataType();
    const DataType kOutDt = qsaKCacheOut->dataType();
    const bool maskHasBatch = (causalMask->sizeAt(0) == B);
    const bool packedInt8Cache = (pastDt == DataType::INT8 || pastDt == DataType::UINT8);
    const LongType packedRowBytes = Didx + 4;

    // 1. Update qsaKCacheOut (in-place fast path writes only [cachePos, cachePos + Tq))
    if (packedInt8Cache) {
        auto quantizeRowToPackedInt8 = [&](LongType srcElemBase, uint8_t* dstRow) {
            float absMax = 0.0f;
            for (LongType d = 0; d < Didx; ++d) {
                const float v = std::fabs(moeCpuReadF(kBuf, kDt, srcElemBase + d));
                if (v > absMax) absMax = v;
            }
            const float scale = (absMax > 0.0f) ? (absMax / 127.0f) : 0.0f;
            const float invScale = (absMax > 0.0f) ? (127.0f / absMax) : 0.0f;
            int8_t* dstQ = reinterpret_cast<int8_t*>(dstRow);
            for (LongType d = 0; d < Didx; ++d) {
                const float v = moeCpuReadF(kBuf, kDt, srcElemBase + d) * invScale;
                float rounded = std::nearbyint(v);
                if (rounded < -127.0f) rounded = -127.0f;
                if (rounded > 127.0f) rounded = 127.0f;
                dstQ[d] = static_cast<int8_t>(rounded);
            }
            std::memcpy(dstRow + Didx, &scale, sizeof(float));
        };
        const uint8_t* pastBytes = static_cast<const uint8_t*>(pastBuf);
        uint8_t* outBytes = static_cast<uint8_t*>(kOutBuf);
        if (pastBuf == kOutBuf && pastDt == kOutDt) {
            for (LongType b = 0; b < B; ++b) {
                const LongType cachePos = cachePosFor(b);
                const LongType kBegin = cachePos > 0 ? cachePos : 0;
                const LongType kEnd = (cachePos + Tq) < Tk ? (cachePos + Tq) : Tk;
                for (LongType k = kBegin; k < kEnd; ++k) {
                    const LongType srcBase = (b * Tq + (k - cachePos)) * Didx;
                    uint8_t* dstRow = outBytes + (b * Tk + k) * packedRowBytes;
                    quantizeRowToPackedInt8(srcBase, dstRow);
                }
            }
        } else {
            for (LongType b = 0; b < B; ++b) {
                const LongType cachePos = cachePosFor(b);
                for (LongType k = 0; k < Tk; ++k) {
                    uint8_t* dstRow = outBytes + (b * Tk + k) * packedRowBytes;
                    if (k >= cachePos && k < cachePos + Tq) {
                        const LongType srcBase = (b * Tq + (k - cachePos)) * Didx;
                        quantizeRowToPackedInt8(srcBase, dstRow);
                    } else {
                        const uint8_t* srcRow = pastBytes + (b * Tk + k) * packedRowBytes;
                        std::memcpy(dstRow, srcRow, static_cast<size_t>(packedRowBytes));
                    }
                }
            }
        }
    } else if (pastBuf == kOutBuf && pastDt == kOutDt) {
        for (LongType b = 0; b < B; ++b) {
            const LongType cachePos = cachePosFor(b);
            const LongType kBegin = cachePos > 0 ? cachePos : 0;
            const LongType kEnd = (cachePos + Tq) < Tk ? (cachePos + Tq) : Tk;
            for (LongType k = kBegin; k < kEnd; ++k) {
                for (LongType d = 0; d < Didx; ++d) {
                    float val = moeCpuReadF(kBuf, kDt, ((b * Tq + (k - cachePos)) * Didx) + d);
                    moeCpuWriteF(kOutBuf, kOutDt, ((b * Tk + k) * Didx) + d, val);
                }
            }
        }
    } else {
        for (LongType b = 0; b < B; ++b) {
            const LongType cachePos = cachePosFor(b);
            for (LongType k = 0; k < Tk; ++k) {
                const bool isNew = (k >= cachePos && k < cachePos + Tq);
                for (LongType d = 0; d < Didx; ++d) {
                    float val = isNew ? moeCpuReadF(kBuf, kDt, ((b * Tq + (k - cachePos)) * Didx) + d)
                                      : moeCpuReadF(pastBuf, pastDt, ((b * Tk + k) * Didx) + d);
                    moeCpuWriteF(kOutBuf, kOutDt, ((b * Tk + k) * Didx) + d, val);
                }
            }
        }
    }

    // 2. Score + causal top-K selection per (b, q) — tiled 32-key SIMD GEMM with -inf tile skip (PR #35514).
    const LongType totalQ = B * Tq;
    if (topK <= 0) {
        moeRunSpinOrParallel_(totalQ, totalQ * Tk, [&](LongType start, LongType stop) {
            for (LongType bq = start; bq < stop; ++bq) {
                const LongType b = bq / Tq;
                const LongType q = bq % Tq;
                const LongType mBase = ((maskHasBatch ? b : 0) * Tq + q) * Tk;
                float* outRow = effOutBuf + (b * Tq + q) * Tk;
                std::memcpy(outRow, maskBuf + mBase, static_cast<size_t>(Tk) * sizeof(float));
            }
        });
        NDArray::registerPrimaryUse({qsaKCacheOut, effectiveMask},
                                    {idxQ, idxK, idxW, pastQsaKCache, causalMask, cachePosition});
        return;
    }

    // 2a. Packed-INT8 fast path with exact pigeonhole BlockAmax-Skip pruning (arXiv:2612.50314):
    //     Reads directly from packed [B, Tk, Didx + 4] bytes (zero full-cache FP32 dequant allocation),
    //     seeds tau_lower from sink + tail rows, and skips any mid-context row whose exact upper bound
    //     cm_k + kScale_k * C_q < tau_lower (touching only the 4-byte kScale). Parallelizes across
    //     mid-context chunks when totalQ == 1 (decode) and across queries when totalQ > 1 (prefill).
    if (packedInt8Cache) {
        const uint8_t* kOutBytes = static_cast<const uint8_t*>(kOutBuf);
        const bool qIsF32 = (qDt == DataType::FLOAT32);
        const float* qF32All = qIsF32 ? static_cast<const float*>(qBuf) : nullptr;

        auto scoreInt8RowCpu = [](const float* qRowPtr, const float* wRowPtr,
                                  const int8_t* kRowQ, float kScale,
                                  LongType Hidx, LongType Didx, float cm) -> float {
            float kStack[256];
            std::vector<float> kHeap;
            float* kTmp = kStack;
            if (Didx > 256) {
                kHeap.resize(static_cast<size_t>(Didx));
                kTmp = kHeap.data();
            }
            for (LongType d = 0; d < Didx; ++d) {
                kTmp[d] = static_cast<float>(kRowQ[d]);
            }
            float s = cm;
            LongType h = 0;
            for (; h + 4 <= Hidx; h += 4) {
                float dots[4];
                dsaDotF32x4_(kTmp,
                             qRowPtr + (h + 0) * Didx,
                             qRowPtr + (h + 1) * Didx,
                             qRowPtr + (h + 2) * Didx,
                             qRowPtr + (h + 3) * Didx,
                             Didx, dots);
                dots[0] *= kScale;
                dots[1] *= kScale;
                dots[2] *= kScale;
                dots[3] *= kScale;
                if (dots[0] > 0.0f) s += wRowPtr[h + 0] * dots[0];
                if (dots[1] > 0.0f) s += wRowPtr[h + 1] * dots[1];
                if (dots[2] > 0.0f) s += wRowPtr[h + 2] * dots[2];
                if (dots[3] > 0.0f) s += wRowPtr[h + 3] * dots[3];
            }
            for (; h < Hidx; ++h) {
                float dot = dsaDotF32_(kTmp, qRowPtr + h * Didx, Didx) * kScale;
                if (dot > 0.0f) s += wRowPtr[h] * dot;
            }
            return s;
        };

        auto processQueryInt8 = [&](LongType bq, bool allowInnerParallel) {
            const LongType b = bq / Tq;
            const LongType q = bq % Tq;
            const LongType mBase = ((maskHasBatch ? b : 0) * Tq + q) * Tk;
            const float* maskRow = maskBuf + mBase;
            float* outRow = effOutBuf + bq * Tk;

            std::vector<LongType> validKeys;
            validKeys.reserve(static_cast<size_t>(Tk));
            for (LongType k = 0; k < Tk; ++k) {
                if (maskRow[k] > -1.0e4f) {
                    validKeys.push_back(k);
                }
            }
            const LongType nValid = static_cast<LongType>(validKeys.size());
            if (nValid <= static_cast<LongType>(topK)) {
                for (LongType k = 0; k < Tk; ++k) {
                    const float cm = maskRow[k];
                    outRow[k] = (cm > -1.0e4f) ? cm : maskFill;
                }
                return;
            }

            std::vector<float> wRow(static_cast<size_t>(Hidx));
            const LongType wBase = bq * Hidx;
            for (LongType h = 0; h < Hidx; ++h) {
                wRow[static_cast<size_t>(h)] = moeCpuReadF(wBuf, wDt, wBase + h) * wScale;
            }
            std::vector<float> qRowBuf;
            const float* qRowPtr = nullptr;
            if (qIsF32) {
                qRowPtr = qF32All + bq * Hidx * Didx;
            } else {
                qRowBuf.resize(static_cast<size_t>(Hidx * Didx));
                const LongType qBase = bq * Hidx * Didx;
                for (LongType i = 0; i < Hidx * Didx; ++i) {
                    qRowBuf[static_cast<size_t>(i)] = moeCpuReadF(qBuf, qDt, qBase + i);
                }
                qRowPtr = qRowBuf.data();
            }

            // Precompute exact query upper-bound multiplier C_q in double precision.
            double cQuerySum = 0.0;
            for (LongType h = 0; h < Hidx; ++h) {
                const float wh = wRow[static_cast<size_t>(h)];
                if (wh > 0.0f) {
                    const float* qh = qRowPtr + h * Didx;
                    double l1 = 0.0;
                    for (LongType d = 0; d < Didx; ++d) {
                        l1 += static_cast<double>(std::fabs(qh[d]));
                    }
                    cQuerySum += static_cast<double>(wh) * l1;
                }
            }
            const float cQuery = static_cast<float>(cQuerySum * 128.0 * 1.0001);
            const bool cQueryValid = std::isfinite(cQuery) && cQuery >= 0.0f;

            const uint8_t* kBatchBytes = kOutBytes + b * Tk * packedRowBytes;
            const float negInf = -std::numeric_limits<float>::infinity();
            std::vector<float> scores(static_cast<size_t>(Tk), negInf);

            // Seed min-heap from sink + recent tail keys (guaranteed >= topK valid keys).
            const LongType tailTarget = std::max<LongType>(2LL * static_cast<LongType>(topK), 256LL);
            const LongType tailCount = std::min<LongType>(nValid, tailTarget);
            const LongType tailBegin = nValid - tailCount;
            const LongType sinkCount = std::min<LongType>(32LL, tailBegin);

            std::vector<float> topHeap;
            topHeap.reserve(static_cast<size_t>(topK));
            auto heapGreater = [](float a, float bVal) { return a > bVal; };

            auto evalAndInsertSeed = [&](LongType idxInValid) {
                const LongType k = validKeys[static_cast<size_t>(idxInValid)];
                const uint8_t* kRowBytes = kBatchBytes + k * packedRowBytes;
                float kScale = 0.0f;
                std::memcpy(&kScale, kRowBytes + Didx, sizeof(float));
                const float s = scoreInt8RowCpu(
                    qRowPtr, wRow.data(), reinterpret_cast<const int8_t*>(kRowBytes),
                    kScale, Hidx, Didx, maskRow[k]);
                scores[static_cast<size_t>(k)] = s;
                if (static_cast<int>(topHeap.size()) < topK) {
                    topHeap.push_back(s);
                    if (static_cast<int>(topHeap.size()) == topK) {
                        std::make_heap(topHeap.begin(), topHeap.end(), heapGreater);
                    }
                } else if (s > topHeap.front()) {
                    std::pop_heap(topHeap.begin(), topHeap.end(), heapGreater);
                    topHeap.back() = s;
                    std::push_heap(topHeap.begin(), topHeap.end(), heapGreater);
                }
            };

            for (LongType i = 0; i < sinkCount; ++i) evalAndInsertSeed(i);
            for (LongType i = tailBegin; i < nValid; ++i) evalAndInsertSeed(i);

            const LongType midCount = tailBegin - sinkCount;
            if (midCount > 0) {
                const float seedTau = (static_cast<int>(topHeap.size()) == topK) ? topHeap.front() : negInf;
                const bool seedCanPrune = cQueryValid && std::isfinite(seedTau) && seedTau > -1.0e30f;

                if (allowInnerParallel && midCount >= 1024) {
                    constexpr LongType kChunk = 256;
                    const LongType numChunks = (midCount + kChunk - 1) / kChunk;
                    moeRunSpinOrParallel_(numChunks, midCount * Hidx * Didx, [&](LongType cStart, LongType cStop) {
                        for (LongType ci = cStart; ci < cStop; ++ci) {
                            const LongType i0 = sinkCount + ci * kChunk;
                            const LongType i1 = std::min<LongType>(tailBegin, i0 + kChunk);
                            for (LongType i = i0; i < i1; ++i) {
                                const LongType k = validKeys[static_cast<size_t>(i)];
                                const float cm = maskRow[k];
                                const uint8_t* kRowBytes = kBatchBytes + k * packedRowBytes;
                                float kScale = 0.0f;
                                std::memcpy(&kScale, kRowBytes + Didx, sizeof(float));
                                if (seedCanPrune && kScale >= 0.0f && std::isfinite(kScale) &&
                                    std::isfinite(cm) && (cm + kScale * cQuery) < seedTau) {
                                    continue;
                                }
                                scores[static_cast<size_t>(k)] = scoreInt8RowCpu(
                                    qRowPtr, wRow.data(), reinterpret_cast<const int8_t*>(kRowBytes),
                                    kScale, Hidx, Didx, cm);
                            }
                        }
                    });
                } else {
                    float curTau = seedTau;
                    bool curCanPrune = seedCanPrune;
                    for (LongType i = sinkCount; i < tailBegin; ++i) {
                        const LongType k = validKeys[static_cast<size_t>(i)];
                        const float cm = maskRow[k];
                        const uint8_t* kRowBytes = kBatchBytes + k * packedRowBytes;
                        float kScale = 0.0f;
                        std::memcpy(&kScale, kRowBytes + Didx, sizeof(float));
                        if (curCanPrune && kScale >= 0.0f && std::isfinite(kScale) &&
                            std::isfinite(cm) && (cm + kScale * cQuery) < curTau) {
                            continue;
                        }
                        const float s = scoreInt8RowCpu(
                            qRowPtr, wRow.data(), reinterpret_cast<const int8_t*>(kRowBytes),
                            kScale, Hidx, Didx, cm);
                        scores[static_cast<size_t>(k)] = s;
                        if (s > curTau && static_cast<int>(topHeap.size()) == topK) {
                            std::pop_heap(topHeap.begin(), topHeap.end(), heapGreater);
                            topHeap.back() = s;
                            std::push_heap(topHeap.begin(), topHeap.end(), heapGreater);
                            curTau = topHeap.front();
                            curCanPrune = cQueryValid && std::isfinite(curTau) && curTau > -1.0e30f;
                        }
                    }
                }
            }

            // Collect all unpruned valid scores (guaranteed to contain every true top-K key and all ties).
            std::vector<float> survivingScores;
            survivingScores.reserve(static_cast<size_t>(nValid));
            for (LongType i = 0; i < nValid; ++i) {
                const float s = scores[static_cast<size_t>(validKeys[static_cast<size_t>(i)])];
                if (s != negInf) {
                    survivingScores.push_back(s);
                }
            }
            if (static_cast<int>(survivingScores.size()) <= topK) {
                for (LongType k = 0; k < Tk; ++k) {
                    const float cm = maskRow[k];
                    outRow[k] = (cm > -1.0e4f && scores[static_cast<size_t>(k)] != negInf) ? cm : maskFill;
                }
            } else {
                std::nth_element(survivingScores.begin(), survivingScores.begin() + (topK - 1),
                                 survivingScores.end(), std::greater<float>());
                const float kthVal = survivingScores[static_cast<size_t>(topK - 1)];
                for (LongType k = 0; k < Tk; ++k) {
                    const float cm = maskRow[k];
                    outRow[k] = (cm > -1.0e4f && scores[static_cast<size_t>(k)] >= kthVal) ? cm : maskFill;
                }
            }
        };

        if (totalQ == 1) {
            processQueryInt8(0, true);
        } else {
            moeRunSpinOrParallel_(totalQ, totalQ * Tk * Hidx * Didx, [&](LongType start, LongType stop) {
                for (LongType bq = start; bq < stop; ++bq) {
                    processQueryInt8(bq, false);
                }
            });
        }

        NDArray::registerPrimaryUse({qsaKCacheOut, effectiveMask},
                                    {idxQ, idxK, idxW, pastQsaKCache, causalMask, cachePosition});
        return;
    }

    // Pack K cache once per batch into contiguous FP32 [B, Tk, Didx] (zero-copy when already F32).
    std::vector<float> kPackedBuf;
    std::vector<float> kScalesBuf;
    const float* kPackedPtr = nullptr;
    if (kOutDt == DataType::FLOAT32) {
        kPackedPtr = static_cast<const float*>(kOutBuf);
    } else {
        kPackedBuf.resize(static_cast<size_t>(B * Tk * Didx));
        moeRunSpinOrParallel_(B * Tk, B * Tk * Didx, [&](LongType start, LongType stop) {
            for (LongType bk = start; bk < stop; ++bk) {
                float* dst = kPackedBuf.data() + bk * Didx;
                const LongType srcBase = bk * Didx;
                for (LongType d = 0; d < Didx; ++d) {
                    dst[d] = moeCpuReadF(kOutBuf, kOutDt, srcBase + d);
                }
            }
        });
        kPackedPtr = kPackedBuf.data();
    }

    const bool qIsF32 = (qDt == DataType::FLOAT32);
    const float* qF32All = qIsF32 ? static_cast<const float*>(qBuf) : nullptr;
    const float* kScalesAll = packedInt8Cache ? kScalesBuf.data() : nullptr;

    moeRunSpinOrParallel_(totalQ, totalQ * Tk * Hidx * Didx, [&](LongType start, LongType stop) {
        constexpr LongType kTileSize = 32;
        std::vector<float> scores(static_cast<size_t>(Tk));
        std::vector<float> validScores;
        validScores.reserve(static_cast<size_t>(Tk));
        std::vector<float> wRow(static_cast<size_t>(Hidx));
        std::vector<float> qRowBuf;
        if (!qIsF32) qRowBuf.resize(static_cast<size_t>(Hidx * Didx));
        LongType validIdx[kTileSize];
        float tileScores[kTileSize];

        for (LongType bq = start; bq < stop; ++bq) {
            const LongType b = bq / Tq;
            const LongType q = bq % Tq;
            const LongType mBase = ((maskHasBatch ? b : 0) * Tq + q) * Tk;
            float* outRow = effOutBuf + (b * Tq + q) * Tk;

            const LongType wBase = (b * Tq + q) * Hidx;
            for (LongType h = 0; h < Hidx; ++h) {
                wRow[static_cast<size_t>(h)] = moeCpuReadF(wBuf, wDt, wBase + h) * wScale;
            }
            const float* qRowPtr = nullptr;
            if (qIsF32) {
                qRowPtr = qF32All + (b * Tq + q) * Hidx * Didx;
            } else {
                const LongType qBase = (b * Tq + q) * Hidx * Didx;
                for (LongType i = 0; i < Hidx * Didx; ++i) {
                    qRowBuf[static_cast<size_t>(i)] = moeCpuReadF(qBuf, qDt, qBase + i);
                }
                qRowPtr = qRowBuf.data();
            }

            const float* kBatch = kPackedPtr + b * Tk * Didx;
            const float* kBatchScales = packedInt8Cache ? (kScalesAll + b * Tk) : nullptr;

            validScores.clear();
            for (LongType kTile = 0; kTile < Tk; kTile += kTileSize) {
                const LongType kEnd = (kTile + kTileSize < Tk) ? (kTile + kTileSize) : Tk;
                int nValid = 0;
                for (LongType k = kTile; k < kEnd; ++k) {
                    const float cm = maskBuf[mBase + k];
                    if (cm <= -1.0e4f) {
                        scores[static_cast<size_t>(k)] = maskFill;
                    } else {
                        validIdx[nValid] = k;
                        tileScores[nValid] = cm;
                        ++nValid;
                    }
                }
                if (nValid == 0) continue;

                for (LongType h = 0; h < Hidx; ++h) {
                    const float wh = wRow[static_cast<size_t>(h)];
                    const float* qh = qRowPtr + h * Didx;
                    int v = 0;
                    for (; v + 4 <= nValid; v += 4) {
                        const LongType k0 = validIdx[v];
                        const LongType k1 = validIdx[v + 1];
                        const LongType k2 = validIdx[v + 2];
                        const LongType k3 = validIdx[v + 3];
                        float dots[4];
                        dsaDotF32x4_(qh, kBatch + k0 * Didx, kBatch + k1 * Didx,
                                     kBatch + k2 * Didx, kBatch + k3 * Didx, Didx, dots);
                        if (packedInt8Cache) {
                            dots[0] *= kBatchScales[k0];
                            dots[1] *= kBatchScales[k1];
                            dots[2] *= kBatchScales[k2];
                            dots[3] *= kBatchScales[k3];
                        }
                        if (dots[0] > 0.0f) tileScores[v] += wh * dots[0];
                        if (dots[1] > 0.0f) tileScores[v + 1] += wh * dots[1];
                        if (dots[2] > 0.0f) tileScores[v + 2] += wh * dots[2];
                        if (dots[3] > 0.0f) tileScores[v + 3] += wh * dots[3];
                    }
                    for (; v < nValid; ++v) {
                        const LongType kv = validIdx[v];
                        float dot = dsaDotF32_(qh, kBatch + kv * Didx, Didx);
                        if (packedInt8Cache) dot *= kBatchScales[kv];
                        if (dot > 0.0f) tileScores[v] += wh * dot;
                    }
                }

                for (int v = 0; v < nValid; ++v) {
                    const float s = tileScores[v];
                    scores[static_cast<size_t>(validIdx[v])] = s;
                    validScores.push_back(s);
                }
            }

            if (static_cast<int>(validScores.size()) <= topK) {
                for (LongType k = 0; k < Tk; ++k) {
                    const float cm = maskBuf[mBase + k];
                    outRow[k] = (cm > -1.0e4f) ? cm : maskFill;
                }
            } else {
                std::nth_element(validScores.begin(), validScores.begin() + (topK - 1), validScores.end(),
                                 std::greater<float>());
                const float kthVal = validScores[static_cast<size_t>(topK - 1)];
                for (LongType k = 0; k < Tk; ++k) {
                    const float cm = maskBuf[mBase + k];
                    outRow[k] = (cm > -1.0e4f && scores[static_cast<size_t>(k)] >= kthVal) ? cm : maskFill;
                }
            }
        }
    });

    NDArray::registerPrimaryUse({qsaKCacheOut, effectiveMask},
                                {idxQ, idxK, idxW, pastQsaKCache, causalMask, cachePosition});
}

//////////////////////////////////////////////////////////////////////////////
// Templated AccT helper for compact QSA scoring & ascending block emission (CPU)
//////////////////////////////////////////////////////////////////////////////
template <typename Q>
static void qsaCompactScoreEmitCpu_(
    const void* qBuf, const float* kPooled, int32_t* compactOutBuf,
    LongType B, LongType Tq, LongType Hidx, LongType Didx,
    LongType nBlocks, LongType maxVis, LongType compactTopK,
    int topKBlocks, int kEff, int C, const LongType* posOffs, double scale, bool needScore) {
    using AccT = MoeAccT<Q>;
    const Q* qTyped = static_cast<const Q*>(qBuf);
    const AccT zeroAcc = static_cast<AccT>(0);
    const AccT scaleAcc = static_cast<AccT>(scale);
    const LongType totalQ = B * Tq;

    moeRunSpinOrParallel_(totalQ, totalQ * (needScore ? maxVis * Hidx * Didx : compactTopK), [&](LongType start, LongType stop) {
        std::vector<AccT> scores;
        std::vector<AccT> scratch;
        if (needScore) {
            scores.resize(static_cast<size_t>(maxVis));
            scratch.resize(static_cast<size_t>(maxVis));
        }
        for (LongType bq = start; bq < stop; ++bq) {
            const LongType bi = bq / Tq;
            const LongType q = bq % Tq;
            int32_t* cRow = compactOutBuf + bq * compactTopK;
            if (topKBlocks <= 0) {
                if (compactTopK > 0) cRow[0] = -2;
                for (LongType j = 1; j < compactTopK; ++j) cRow[j] = -1;
                continue;
            }
            const LongType qPos = posOffs[bi] + q;
            const LongType nVis = (qPos >= 0) ? std::min<LongType>(nBlocks, (qPos + 1) / C) : 0;
            if (nVis <= static_cast<LongType>(kEff)) {
                if (compactTopK > 0) cRow[0] = -2;
                for (LongType j = 1; j < compactTopK; ++j) cRow[j] = -1;
                continue;
            }
            const float* kPoolBatch = kPooled + (bi * maxVis) * Didx;
            for (LongType blk = 0; blk < nVis; ++blk) {
                AccT s = zeroAcc;
                const float* kPtr = kPoolBatch + blk * Didx;
                for (LongType h = 0; h < Hidx; ++h) {
                    const LongType qOff = (bq * Hidx + h) * Didx;
                    AccT dot = zeroAcc;
                    for (LongType d = 0; d < Didx; ++d) {
                        dot += static_cast<AccT>(qTyped[qOff + d]) * static_cast<AccT>(kPtr[d]);
                    }
                    if (dot > zeroAcc) s += dot;
                }
                const AccT val = s * scaleAcc;
                scores[static_cast<size_t>(blk)] = val;
                scratch[static_cast<size_t>(blk)] = val;
            }
            std::nth_element(scratch.begin(), scratch.begin() + (kEff - 1), scratch.begin() + nVis,
                             std::greater<AccT>());
            const AccT kthVal = scratch[static_cast<size_t>(kEff - 1)];
            LongType gtCount = 0;
            for (LongType blk = 0; blk < nVis; ++blk) {
                if (scores[static_cast<size_t>(blk)] > kthVal) ++gtCount;
            }
            LongType eqQuota = static_cast<LongType>(kEff) - gtCount;
            LongType outIdx = 0;
            for (LongType blk = 0; blk < nVis && outIdx < compactTopK && outIdx < kEff; ++blk) {
                const AccT v = scores[static_cast<size_t>(blk)];
                if (v > kthVal) {
                    cRow[outIdx++] = static_cast<int32_t>(blk);
                } else if (v == kthVal && eqQuota > 0) {
                    cRow[outIdx++] = static_cast<int32_t>(blk);
                    --eqQuota;
                }
            }
            while (outIdx < compactTopK) cRow[outIdx++] = -1;
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// Public: qsaBlockIndexer (CPU)
//////////////////////////////////////////////////////////////////////////////
void qsaBlockIndexer(LaunchContext* context, NDArray* idxQ, NDArray* kRaw, NDArray* kNormWeight,
                     NDArray* pastQsaKCache, NDArray* causalMask, NDArray* cachePosition,
                     NDArray* positionOffset, NDArray* qsaKCacheOut, NDArray* effectiveMask,
                     int topKBlocks, int compressRatio, int ropeType, int rotaryDim,
                     bool hasKNorm, float scale, float maskFill, float ropeFreqBase, float normEps) {
    (void)context;
    const LongType B = idxQ->sizeAt(0);
    const LongType Tq = idxQ->sizeAt(1);
    const LongType Hidx = idxQ->sizeAt(2);
    const LongType Didx = idxQ->sizeAt(3);
    const LongType Tk = pastQsaKCache->sizeAt(1);
    if (B <= 0 || Tq <= 0 || Tk <= 0) return;

    const int C = compressRatio > 0 ? compressRatio : 1;
    const LongType nBlocks = (Tk + C - 1) / C;
    const int kEff = static_cast<int>(std::min<LongType>(nBlocks, static_cast<LongType>(topKBlocks)));
    const bool compactBlocks = (effectiveMask->dataType() == DataType::INT32);
    const LongType compactTopK = compactBlocks ? effectiveMask->sizeAt(2) : 0;

    std::vector<NDArray*> readInputs = {idxQ, kRaw, kNormWeight, pastQsaKCache, cachePosition, positionOffset};
    if (!compactBlocks) readInputs.push_back(causalMask);
    NDArray::preparePrimaryUse({qsaKCacheOut, effectiveMask}, readInputs);

    const bool cachePosIsInt64 = (cachePosition->dataType() == DataType::INT64);
    const LongType cachePosBatchStride =
        (cachePosition->lengthOf() > 1 && cachePosition->lengthOf() >= B) ? cachePosition->strideAt(0) : 0;
    const bool posOffIsInt64 = (positionOffset->dataType() == DataType::INT64);
    const LongType posOffBatchStride =
        (positionOffset->lengthOf() > 1 && positionOffset->lengthOf() >= B) ? positionOffset->strideAt(0) : 0;
    std::vector<LongType> cachePosVec(static_cast<size_t>(B));
    std::vector<LongType> posOffVec(static_cast<size_t>(B));
    std::vector<LongType> maxVisVec(static_cast<size_t>(B));
    LongType maxVis = 0;
    for (LongType bi = 0; bi < B; ++bi) {
        const LongType cpIdx = bi * cachePosBatchStride;
        cachePosVec[static_cast<size_t>(bi)] = cachePosIsInt64
            ? static_cast<const LongType*>(cachePosition->buffer())[cpIdx]
            : static_cast<LongType>(static_cast<const int32_t*>(cachePosition->buffer())[cpIdx]);
        const LongType poIdx = bi * posOffBatchStride;
        const LongType po = posOffIsInt64
            ? static_cast<const LongType*>(positionOffset->buffer())[poIdx]
            : static_cast<LongType>(static_cast<const int32_t*>(positionOffset->buffer())[poIdx]);
        posOffVec[static_cast<size_t>(bi)] = po;
        const LongType mq = po + Tq - 1;
        const LongType mv = (mq >= 0) ? std::min<LongType>(nBlocks, (mq + 1) / C) : 0;
        maxVisVec[static_cast<size_t>(bi)] = mv;
        if (mv > maxVis) maxVis = mv;
    }

    const void* qBuf = idxQ->buffer();
    const void* kRawBuf = kRaw->buffer();
    const void* kNormBuf = kNormWeight->buffer();
    const void* pastBuf = pastQsaKCache->buffer();
    const float* maskBuf = compactBlocks ? nullptr : static_cast<const float*>(causalMask->buffer());
    void* kOutBuf = qsaKCacheOut->buffer();
    float* effOutBuf = compactBlocks ? nullptr : static_cast<float*>(effectiveMask->buffer());
    int32_t* compactOutBuf = compactBlocks ? static_cast<int32_t*>(effectiveMask->buffer()) : nullptr;

    const DataType qDt = idxQ->dataType();
    const DataType kRawDt = kRaw->dataType();
    const DataType kNormDt = kNormWeight->dataType();
    const DataType pastDt = pastQsaKCache->dataType();
    const DataType kOutDt = qsaKCacheOut->dataType();
    const bool maskHasBatch = (!compactBlocks && causalMask->sizeAt(0) == B);

    // 1. Update raw QSA K-cache (in-place fast path writes only [cachePos, cachePos + Tq))
    if (pastBuf == kOutBuf && pastDt == kOutDt) {
        for (LongType bi = 0; bi < B; ++bi) {
            const LongType cachePos = cachePosVec[static_cast<size_t>(bi)];
            const LongType kBegin = cachePos > 0 ? cachePos : 0;
            const LongType kEnd = (cachePos + Tq) < Tk ? (cachePos + Tq) : Tk;
            for (LongType k = kBegin; k < kEnd; ++k) {
                for (LongType d = 0; d < Didx; ++d) {
                    const float val = moeCpuReadF(kRawBuf, kRawDt, ((bi * Tq + (k - cachePos)) * Didx) + d);
                    moeCpuWriteF(kOutBuf, kOutDt, ((bi * Tk + k) * Didx) + d, val);
                }
            }
        }
    } else {
        for (LongType bi = 0; bi < B; ++bi) {
            const LongType cachePos = cachePosVec[static_cast<size_t>(bi)];
            for (LongType k = 0; k < Tk; ++k) {
                const bool isNew = (k >= cachePos && k < cachePos + Tq);
                for (LongType d = 0; d < Didx; ++d) {
                    const float val = isNew
                        ? moeCpuReadF(kRawBuf, kRawDt, ((bi * Tq + (k - cachePos)) * Didx) + d)
                        : moeCpuReadF(pastBuf, pastDt, ((bi * Tk + k) * Didx) + d);
                    moeCpuWriteF(kOutBuf, kOutDt, ((bi * Tk + k) * Didx) + d, val);
                }
            }
        }
    }

    const bool needScore = (topKBlocks > 0) && (maxVis > static_cast<LongType>(kEff));

    // 2. Pool + optional k_norm + optional RoPE ONLY over active visible blocks [0 .. maxVis)
    std::vector<float> kPooled;
    if (needScore) {
        kPooled.resize(static_cast<size_t>(B * maxVis * Didx));
        const LongType effRot = (ropeType >= 0 && rotaryDim > 0) ? std::min<LongType>(rotaryDim, Didx) : 0;
        const LongType halfRot = effRot / 2;
        const float invC = 1.0f / static_cast<float>(C);
        const float scaleF = static_cast<float>(C);
        const float widthF = static_cast<float>(rotaryDim);
        std::vector<float> gamma(static_cast<size_t>(Didx), 1.0f);
        if (hasKNorm) {
            for (LongType d = 0; d < Didx; ++d) gamma[static_cast<size_t>(d)] = moeCpuReadF(kNormBuf, kNormDt, d);
        }
        const LongType totalBlk = B * maxVis;
        moeRunSpinOrParallel_(totalBlk, totalBlk * C * Didx, [&](LongType start, LongType stop) {
            std::vector<float> tmp(static_cast<size_t>(Didx));
            for (LongType bb = start; bb < stop; ++bb) {
                const LongType bi = bb / maxVis;
                const LongType blk = bb % maxVis;
                if (blk >= maxVisVec[static_cast<size_t>(bi)]) continue;
                float sumSq = 0.0f;
                for (LongType d = 0; d < Didx; ++d) {
                    float acc = 0.0f;
                    for (int c = 0; c < C; ++c) {
                        const LongType kIdx = blk * C + c;
                        if (kIdx < Tk) {
                            acc += moeCpuReadF(kOutBuf, kOutDt, (bi * Tk + kIdx) * Didx + d);
                        }
                    }
                    const float m = acc * invC;
                    tmp[static_cast<size_t>(d)] = m;
                    sumSq += m * m;
                }
                if (hasKNorm) {
                    const float invRms = 1.0f / std::sqrt(sumSq / static_cast<float>(Didx) + normEps);
                    for (LongType d = 0; d < Didx; ++d) {
                        tmp[static_cast<size_t>(d)] = tmp[static_cast<size_t>(d)] * invRms * gamma[static_cast<size_t>(d)];
                    }
                }
                float* dst = kPooled.data() + bb * Didx;
                if (halfRot > 0) {
                    const float pos = static_cast<float>(blk);
                    for (LongType p = 0; p < halfRot; ++p) {
                        const LongType first = (ropeType == 1) ? (2 * p) : p;
                        const LongType second = (ropeType == 1) ? (2 * p + 1) : (p + halfRot);
                        const float theta = pos * ropeInverseFrequency<float>(ropeFreqBase, scaleF, static_cast<float>(p), widthF);
                        float outFirst = 0.0f, outSecond = 0.0f;
                        ropeRotatePair<float>(tmp[static_cast<size_t>(first)], tmp[static_cast<size_t>(second)],
                                              std::cos(theta), std::sin(theta), outFirst, outSecond);
                        dst[first] = outFirst;
                        dst[second] = outSecond;
                    }
                }
                for (LongType d = 2 * halfRot; d < Didx; ++d) {
                    dst[d] = tmp[static_cast<size_t>(d)];
                }
            }
        });
    }

    // 3. Score visible blocks, select exact top-kEff threshold, emit dense mask or compact INT32 block list
    if (compactBlocks) {
        BUILD_SINGLE_SELECTOR(
            qDt, qsaCompactScoreEmitCpu_,
            (qBuf, kPooled.data(), compactOutBuf,
             B, Tq, Hidx, Didx, nBlocks, maxVis, compactTopK,
             topKBlocks, kEff, C, posOffVec.data(), static_cast<double>(scale), needScore),
            SD_FLOAT_TYPES);
        NDArray::registerPrimaryUse({qsaKCacheOut, effectiveMask}, readInputs);
        return;
    }
    const LongType totalQ = B * Tq;
    moeRunSpinOrParallel_(totalQ, totalQ * (needScore ? maxVis * Hidx * Didx : Tk), [&](LongType start, LongType stop) {
        std::vector<float> scores;
        std::vector<float> scratch;
        if (needScore) {
            scores.resize(static_cast<size_t>(maxVis));
            scratch.resize(static_cast<size_t>(maxVis));
        }
        for (LongType bq = start; bq < stop; ++bq) {
            const LongType bi = bq / Tq;
            const LongType q = bq % Tq;
            const LongType mBase = ((maskHasBatch ? bi : 0) * Tq + q) * Tk;
            float* outRow = effOutBuf + bq * Tk;
            if (topKBlocks <= 0) {
                std::memcpy(outRow, maskBuf + mBase, static_cast<size_t>(Tk) * sizeof(float));
                continue;
            }
            const LongType qPos = posOffVec[static_cast<size_t>(bi)] + q;
            const LongType nVis = (qPos >= 0) ? std::min<LongType>(nBlocks, (qPos + 1) / C) : 0;
            if (nVis <= static_cast<LongType>(kEff)) {
                for (LongType kv = 0; kv < Tk; ++kv) {
                    outRow[kv] = (kv <= qPos) ? maskBuf[mBase + kv] : maskFill;
                }
                continue;
            }
            const float* kPoolBatch = kPooled.data() + (bi * maxVis) * Didx;
            for (LongType blk = 0; blk < nVis; ++blk) {
                float s = 0.0f;
                const float* kPtr = kPoolBatch + blk * Didx;
                for (LongType h = 0; h < Hidx; ++h) {
                    const LongType qOff = (bq * Hidx + h) * Didx;
                    float dot = 0.0f;
                    for (LongType d = 0; d < Didx; ++d) {
                        dot += moeCpuReadF(qBuf, qDt, qOff + d) * kPtr[d];
                    }
                    if (dot > 0.0f) s += dot;
                }
                const float val = s * scale;
                scores[static_cast<size_t>(blk)] = val;
                scratch[static_cast<size_t>(blk)] = val;
            }
            std::nth_element(scratch.begin(), scratch.begin() + (kEff - 1), scratch.begin() + nVis,
                             std::greater<float>());
            const float kthVal = scratch[static_cast<size_t>(kEff - 1)];
            for (LongType kv = 0; kv < Tk; ++kv) {
                if (kv > qPos) {
                    outRow[kv] = maskFill;
                } else {
                    const LongType blk = kv / C;
                    const bool keep = (blk >= nVis) || (scores[static_cast<size_t>(blk)] >= kthVal);
                    outRow[kv] = keep ? maskBuf[mBase + kv] : maskFill;
                }
            }
        }
    });

    NDArray::registerPrimaryUse({qsaKCacheOut, effectiveMask}, readInputs);
}

//////////////////////////////////////////////////////////////////////////////
// Public: gdpPrepareInputs (CPU)
//////////////////////////////////////////////////////////////////////////////
void gdpPrepareInputs(LaunchContext* context, NDArray* convOut, NDArray* betaLin,
                      NDArray* alphaLin, NDArray* dtBias, NDArray* ssmA,
                      NDArray* qFlat, NDArray* kFlat, NDArray* vFlat,
                      NDArray* betaFlat, NDArray* gFlat,
                      int H, int Dk, int Dv, int r, float l2Eps, float ssmDecayMin) {
    (void)context;
    const LongType B = convOut->sizeAt(0);
    const LongType L = convOut->sizeAt(1);
    const LongType C = convOut->sizeAt(2);
    if (B <= 0 || L <= 0 || H <= 0) return;

    NDArray::preparePrimaryUse({qFlat, kFlat, vFlat, betaFlat, gFlat},
                               {convOut, betaLin, alphaLin, dtBias, ssmA});

    const void* convBuf = convOut->buffer();
    const void* betaBuf = betaLin->buffer();
    const void* alphaBuf = alphaLin->buffer();
    const void* dtBuf = dtBias->buffer();
    const void* aBuf = ssmA->buffer();
    const DataType convDt = convOut->dataType();
    const DataType betaDt = betaLin->dataType();
    const DataType alphaDt = alphaLin->dataType();
    const DataType dtDt = dtBias->dataType();
    const DataType aDt = ssmA->dataType();

    float* qOut = static_cast<float*>(qFlat->buffer());
    float* kOut = static_cast<float*>(kFlat->buffer());
    float* vOut = static_cast<float*>(vFlat->buffer());
    float* bOut = static_cast<float*>(betaFlat->buffer());
    float* gOut = static_cast<float*>(gFlat->buffer());

    const LongType qDim = static_cast<LongType>(H) * Dk;
    const LongType kDim = static_cast<LongType>(r) * H * Dk;
    const LongType LR = L * r;
    const LongType totalBLH = B * L * H;

    moeRunSpinOrParallel_(totalBLH, totalBLH * r * (Dk + Dv), [&](LongType start, LongType stop) {
        for (LongType idx = start; idx < stop; ++idx) {
            const LongType b = idx / (L * H);
            const LongType rem = idx % (L * H);
            const LongType l = rem / H;
            const LongType h = rem % H;
            const LongType convBase = (b * L + l) * C;

            // Q: L2 norm * (1 / sqrt(Dk)) into step r-1, zeros for steps 0..r-2
            // Matches upstream llama.cpp ggml_gated_delta_net's 1/sqrt(Dk) query scaling.
            float qSumSq = 0.0f;
            const LongType qSrcBase = convBase + h * Dk;
            for (int d = 0; d < Dk; ++d) {
                const float v = moeCpuReadF(convBuf, convDt, qSrcBase + d);
                qSumSq += v * v;
            }
            const float qInv = 1.0f / (std::sqrt(qSumSq + l2Eps) * std::sqrt(static_cast<float>(Dk)));
            for (int s = 0; s < r; ++s) {
                const LongType t = l * r + s;
                float* qDst = qOut + ((b * LR + t) * H + h) * Dk;
                if (s == r - 1) {
                    for (int d = 0; d < Dk; ++d) {
                        qDst[d] = moeCpuReadF(convBuf, convDt, qSrcBase + d) * qInv;
                    }
                } else {
                    std::memset(qDst, 0, static_cast<size_t>(Dk) * sizeof(float));
                }
            }

            // K (L2 norm per step), V (copy), beta (sigmoid), g (step 0 only)
            const float aVal = moeCpuReadF(alphaBuf, alphaDt, (b * L + l) * H + h)
                             + moeCpuReadF(dtBuf, dtDt, h);
            const float sp = (aVal > 20.0f) ? aVal : std::log1p(std::exp(aVal));
            float g0 = sp * moeCpuReadF(aBuf, aDt, h);
            if (ssmDecayMin < 0.0f) {
                if (g0 < ssmDecayMin) g0 = ssmDecayMin;
                if (g0 > 0.0f) g0 = 0.0f;
            }

            for (int s = 0; s < r; ++s) {
                const LongType t = l * r + s;
                const LongType kSrcBase = convBase + qDim + (static_cast<LongType>(s) * H + h) * Dk;
                float kSumSq = 0.0f;
                for (int d = 0; d < Dk; ++d) {
                    const float kv = moeCpuReadF(convBuf, convDt, kSrcBase + d);
                    kSumSq += kv * kv;
                }
                const float kInv = 1.0f / std::sqrt(kSumSq + l2Eps);
                float* kDst = kOut + ((b * LR + t) * H + h) * Dk;
                for (int d = 0; d < Dk; ++d) {
                    kDst[d] = moeCpuReadF(convBuf, convDt, kSrcBase + d) * kInv;
                }

                const LongType vSrcBase = convBase + qDim + kDim + (static_cast<LongType>(s) * H + h) * Dv;
                float* vDst = vOut + ((b * LR + t) * H + h) * Dv;
                for (int d = 0; d < Dv; ++d) {
                    vDst[d] = moeCpuReadF(convBuf, convDt, vSrcBase + d);
                }

                const float bv = moeCpuReadF(betaBuf, betaDt, (b * L + l) * (static_cast<LongType>(r) * H) + static_cast<LongType>(s) * H + h);
                bOut[(b * LR + t) * H + h] = 1.0f / (1.0f + std::exp(-bv));
                gOut[(b * LR + t) * H + h] = (s == 0) ? g0 : 0.0f;
            }
        }
    });

    NDArray::registerPrimaryUse({qFlat, kFlat, vFlat, betaFlat, gFlat},
                                {convOut, betaLin, alphaLin, dtBias, ssmA});
}

//////////////////////////////////////////////////////////////////////////////
// Public: gdpGatedRmsNorm (CPU)
//////////////////////////////////////////////////////////////////////////////
void gdpGatedRmsNorm(LaunchContext* context, NDArray* gdrOut, NDArray* gateLin,
                     NDArray* ssmNormW, NDArray* output, int r, float eps) {
    (void)context;
    const LongType B = gateLin->sizeAt(0);
    const LongType L = gateLin->sizeAt(1);
    const LongType H = gdrOut->sizeAt(2);
    const LongType Dv = gdrOut->sizeAt(3);
    const LongType LR = L * r;
    const LongType HDv = H * Dv;
    if (B <= 0 || L <= 0 || H <= 0 || Dv <= 0) return;

    NDArray::preparePrimaryUse({output}, {gdrOut, gateLin, ssmNormW});

    const void* gdrBuf = gdrOut->buffer();
    const void* gateBuf = gateLin->buffer();
    const void* normBuf = ssmNormW->buffer();
    void* outBuf = output->buffer();
    const DataType gdrDt = gdrOut->dataType();
    const DataType gateDt = gateLin->dataType();
    const DataType normDt = ssmNormW->dataType();
    const DataType outDt = output->dataType();

    const LongType totalBLH = B * L * H;
    moeRunSpinOrParallel_(totalBLH, totalBLH * Dv, [&](LongType start, LongType stop) {
        std::vector<float> u(static_cast<size_t>(Dv));
        for (LongType idx = start; idx < stop; ++idx) {
            const LongType b = idx / (L * H);
            const LongType rem = idx % (L * H);
            const LongType l = rem / H;
            const LongType h = rem % H;
            const LongType t = l * r + (r - 1);
            const LongType gdrBase = ((b * LR + t) * H + h) * Dv;
            const LongType flatBase = (b * L + l) * HDv + h * Dv;

            float sumSq = 0.0f;
            for (LongType d = 0; d < Dv; ++d) {
                const float x = moeCpuReadF(gdrBuf, gdrDt, gdrBase + d);
                const float g = moeCpuReadF(gateBuf, gateDt, flatBase + d);
                const float sg = g / (1.0f + std::exp(-g));
                const float uv = x * sg;
                u[static_cast<size_t>(d)] = uv;
                sumSq += uv * uv;
            }
            const float invRms = 1.0f / std::sqrt(sumSq / static_cast<float>(Dv) + eps);
            for (LongType d = 0; d < Dv; ++d) {
                const float w = moeCpuReadF(normBuf, normDt, h * Dv + d);
                moeCpuWriteF(outBuf, outDt, flatBase + d, u[static_cast<size_t>(d)] * invRms * w);
            }
        }
    });

    NDArray::registerPrimaryUse({output}, {gdrOut, gateLin, ssmNormW});
}

//////////////////////////////////////////////////////////////////////////////
// Public: groupedRmsNorm (CPU)
//////////////////////////////////////////////////////////////////////////////
void groupedRmsNorm(LaunchContext* context, NDArray* x, NDArray* weight,
                    NDArray* output, int hc, float eps) {
    (void)context;
    const LongType hcD = x->sizeAt(-1);
    if (hc <= 0 || hcD <= 0 || (hcD % hc) != 0) return;
    const LongType D = hcD / hc;
    const LongType numTokens = x->lengthOf() / hcD;
    const LongType totalRows = numTokens * hc;
    if (totalRows <= 0) return;

    NDArray::preparePrimaryUse({output}, {x, weight});
    const void* xBuf = x->buffer();
    const void* wBuf = weight->buffer();
    void* outBuf = output->buffer();
    const DataType xDt = x->dataType();
    const DataType wDt = weight->dataType();
    const DataType outDt = output->dataType();

    moeRunSpinOrParallel_(totalRows, totalRows * D * 2, [&](LongType start, LongType stop) {
        std::vector<float> row(static_cast<size_t>(D));
        for (LongType r = start; r < stop; ++r) {
            const LongType s = r % hc;
            const LongType xBase = r * D;
            const LongType wBase = s * D;
            double sumSq = 0.0;
            for (LongType d = 0; d < D; ++d) {
                const float v = moeCpuReadF(xBuf, xDt, xBase + d);
                row[static_cast<size_t>(d)] = v;
                sumSq += static_cast<double>(v) * static_cast<double>(v);
            }
            const float invRms = 1.0f / std::sqrt(static_cast<float>(sumSq / static_cast<double>(D)) + eps);
            for (LongType d = 0; d < D; ++d) {
                const float wv = moeCpuReadF(wBuf, wDt, wBase + d);
                moeCpuWriteF(outBuf, outDt, xBase + d, row[static_cast<size_t>(d)] * invRms * wv);
            }
        }
    });
    NDArray::registerPrimaryUse({output}, {x, weight});
}

//////////////////////////////////////////////////////////////////////////////
// Public: hcGatedMean (CPU)
//////////////////////////////////////////////////////////////////////////////
void hcGatedMean(LaunchContext* context, NDArray* xn, NDArray* gate,
                 NDArray* output, int hc) {
    (void)context;
    const LongType hcD = xn->sizeAt(-1);
    if (hc <= 0 || hcD <= 0 || (hcD % hc) != 0) return;
    const LongType D = hcD / hc;
    const LongType numTokens = xn->lengthOf() / hcD;
    if (numTokens <= 0) return;

    NDArray::preparePrimaryUse({output}, {xn, gate});
    const void* xnBuf = xn->buffer();
    const void* gBuf = gate->buffer();
    void* outBuf = output->buffer();
    const DataType xnDt = xn->dataType();
    const DataType gDt = gate->dataType();
    const DataType outDt = output->dataType();
    const float invHc = 1.0f / static_cast<float>(hc);

    moeRunSpinOrParallel_(numTokens, numTokens * hcD, [&](LongType start, LongType stop) {
        for (LongType t = start; t < stop; ++t) {
            const LongType inBase = t * hcD;
            const LongType outBase = t * D;
            for (LongType d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int s = 0; s < hc; ++s) {
                    const LongType idx = inBase + static_cast<LongType>(s) * D + d;
                    const float xv = moeCpuReadF(xnBuf, xnDt, idx);
                    const float gv = moeCpuReadF(gBuf, gDt, idx);
                    const float sig = 1.0f / (1.0f + std::exp(-gv));
                    acc += xv * sig;
                }
                moeCpuWriteF(outBuf, outDt, outBase + d, acc * invHc);
            }
        }
    });
    NDArray::registerPrimaryUse({output}, {xn, gate});
}

//////////////////////////////////////////////////////////////////////////////
// Public: hcCombine (CPU)
//////////////////////////////////////////////////////////////////////////////
void hcCombine(LaunchContext* context, NDArray* residual, NDArray* blockOut,
               NDArray* inject, NDArray* output, int hc) {
    (void)context;
    const LongType hcD = residual->sizeAt(-1);
    if (hc <= 0 || hcD <= 0 || (hcD % hc) != 0) return;
    const LongType D = hcD / hc;
    const LongType numTokens = residual->lengthOf() / hcD;
    if (numTokens <= 0) return;

    if (inject != nullptr) {
        NDArray::preparePrimaryUse({output}, {residual, blockOut, inject});
    } else {
        NDArray::preparePrimaryUse({output}, {residual, blockOut});
    }
    const void* resBuf = residual->buffer();
    const void* blkBuf = blockOut->buffer();
    const void* injBuf = (inject != nullptr) ? inject->buffer() : nullptr;
    void* outBuf = output->buffer();
    const DataType resDt = residual->dataType();
    const DataType blkDt = blockOut->dataType();
    const DataType injDt = (inject != nullptr) ? inject->dataType() : DataType::FLOAT32;
    const DataType outDt = output->dataType();

    moeRunSpinOrParallel_(numTokens, numTokens * hcD, [&](LongType start, LongType stop) {
        std::vector<float> injW(static_cast<size_t>(hc), 1.0f);
        for (LongType t = start; t < stop; ++t) {
            if (injBuf != nullptr) {
                const LongType injBase = t * hc;
                for (int s = 0; s < hc; ++s) {
                    const float iv = moeCpuReadF(injBuf, injDt, injBase + s);
                    injW[static_cast<size_t>(s)] = 2.0f / (1.0f + std::exp(-iv));
                }
            }
            const LongType resBase = t * hcD;
            const LongType blkBase = t * D;
            for (LongType d = 0; d < D; ++d) {
                const float bv = moeCpuReadF(blkBuf, blkDt, blkBase + d);
                for (int s = 0; s < hc; ++s) {
                    const LongType idx = resBase + static_cast<LongType>(s) * D + d;
                    const float rv = moeCpuReadF(resBuf, resDt, idx);
                    moeCpuWriteF(outBuf, outDt, idx, rv + injW[static_cast<size_t>(s)] * bv);
                }
            }
        }
    });
    if (inject != nullptr) {
        NDArray::registerPrimaryUse({output}, {residual, blockOut, inject});
    } else {
        NDArray::registerPrimaryUse({output}, {residual, blockOut});
    }
}

//////////////////////////////////////////////////////////////////////////////
// Public: moeTopkSoftmax
//////////////////////////////////////////////////////////////////////////////
void moeTopkSoftmax(LaunchContext* context,
                      NDArray* gatingLogits,
                      NDArray* expertScores,
                      NDArray* expertIndices,
                      int topK,
                      bool renormalize,
                      float softcapScale) {
    NDArray::preparePrimaryUse({expertScores, expertIndices}, {gatingLogits});
    BUILD_SINGLE_SELECTOR(gatingLogits->dataType(), moeTopkSoftmaxCpu_,
                          (gatingLogits, expertScores, expertIndices,
                           topK, renormalize, softcapScale), SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({expertScores, expertIndices}, {gatingLogits});
}

//////////////////////////////////////////////////////////////////////////////
// Public: dflashGroupedConv (CPU)
//////////////////////////////////////////////////////////////////////////////
void dflashGroupedConv(LaunchContext* context,
                       NDArray* x,
                       NDArray* delta,
                       NDArray* base,
                       NDArray* output,
                       int blockSize,
                       int groupSize,
                       int taps) {
    (void)context;
    const LongType B = x->sizeAt(0);
    const LongType S = x->sizeAt(1);
    const LongType D = x->sizeAt(2);
    if (B <= 0 || S <= 0 || D <= 0 || blockSize <= 0 || groupSize <= 0 || taps <= 0) return;
    const LongType numGroups = D / groupSize;

    NDArray::preparePrimaryUse({output}, {x, delta, base});
    const void* xBuf = x->buffer();
    const void* dBuf = delta->buffer();
    const void* bBuf = base->buffer();
    void* oBuf = output->buffer();
    const DataType xDt = x->dataType();
    const DataType dDt = delta->dataType();
    const DataType bDt = base->dataType();
    const DataType oDt = output->dataType();

    for (LongType b = 0; b < B; ++b) {
        for (LongType s = 0; s < S; ++s) {
            const LongType posInBlock = s % blockSize;
            const LongType outRow = (b * S + s) * D;
            const LongType deltaRow = (b * S + s) * taps * numGroups;
            for (LongType d = 0; d < D; ++d) {
                const LongType g = d / groupSize;
                float acc = 0.0f;
                for (int t = 0; t < taps; ++t) {
                    if (t > posInBlock) break;
                    const float bv = moeCpuReadF(bBuf, bDt, static_cast<LongType>(t) * D + d);
                    const float dv = moeCpuReadF(dBuf, dDt, deltaRow + static_cast<LongType>(t) * numGroups + g);
                    const float xv = moeCpuReadF(xBuf, xDt, (b * S + (s - t)) * D + d);
                    acc += (bv + dv) * xv;
                }
                moeCpuWriteF(oBuf, oDt, outRow + d, acc);
            }
        }
    }
    NDArray::registerPrimaryUse({output}, {x, delta, base});
}

//////////////////////////////////////////////////////////////////////////////
// Public: dflashCandidateSelect (CPU) — with optional MoHP token-1 fusion & shortlist
//////////////////////////////////////////////////////////////////////////////
void dflashCandidateSelect(LaunchContext* context,
                           NDArray* logits,
                           NDArray* projHidden,
                           NDArray* predCodebook,
                           NDArray* succCodebook,
                           NDArray* anchorIds,
                           NDArray* selectedIds,
                           int topK,
                           float outputMultiplier,
                           float softcap,
                           NDArray* mtpLogits,
                           NDArray* vocabShortlist,
                           float mtpWeight,
                           float mohpSharpness,
                           int mtpExtraCandidates) {
    (void)context;
    const LongType B = logits->sizeAt(0);
    const LongType E = logits->sizeAt(1);
    const LongType VLogits = logits->sizeAt(2);
    const LongType VFull = predCodebook->sizeAt(0);
    const LongType R = projHidden->sizeAt(2);
    if (B <= 0 || E <= 0 || VLogits <= 0 || VFull <= 0 || R <= 0 || topK <= 0) return;
    const int K = static_cast<int>(std::min<LongType>(topK, std::min<LongType>(VLogits, 64)));
    const bool hasShortlist = (vocabShortlist != nullptr);
    const bool useMohp = (mtpLogits != nullptr && mtpWeight > 0.0f);
    const int extraMax = useMohp ? std::max(0, std::min(mtpExtraCandidates, 64 - K)) : 0;

    std::vector<NDArray*> inputs = {logits, projHidden, predCodebook, succCodebook, anchorIds};
    if (mtpLogits != nullptr) inputs.push_back(mtpLogits);
    if (vocabShortlist != nullptr) inputs.push_back(vocabShortlist);
    NDArray::preparePrimaryUse({selectedIds}, inputs);

    const void* logBuf = logits->buffer();
    const void* hidBuf = projHidden->buffer();
    const void* predBuf = predCodebook->buffer();
    const void* succBuf = succCodebook->buffer();
    const DataType logDt = logits->dataType();
    const DataType hidDt = projHidden->dataType();
    const DataType predDt = predCodebook->dataType();
    const DataType succDt = succCodebook->dataType();
    const DataType ancDt = anchorIds->dataType();
    auto* outPtr = selectedIds->bufferAsT<LongType>();

    const void* mtpBuf = useMohp ? mtpLogits->buffer() : nullptr;
    const DataType mtpDt = useMohp ? mtpLogits->dataType() : DataType::FLOAT32;
    const LongType VMtp = useMohp ? mtpLogits->sizeAt(mtpLogits->rankOf() - 1) : 0;

    const auto readShortlist = [&](LongType col) -> LongType {
        if (!hasShortlist) return col;
        LongType tok = (vocabShortlist->dataType() == DataType::INT64)
            ? vocabShortlist->bufferAsT<LongType>()[col]
            : static_cast<LongType>(vocabShortlist->bufferAsT<int>()[col]);
        if (tok < 0 || tok >= VFull) tok = 0;
        return tok;
    };
    const auto transformUnary = [&](float u) -> float {
        if (outputMultiplier != 1.0f) u *= outputMultiplier;
        if (softcap > 0.0f) u = std::tanh(u / softcap) * softcap;
        return u;
    };

    std::vector<float> topVals(static_cast<size_t>(K + extraMax));
    std::vector<LongType> topIds(static_cast<size_t>(K + extraMax));
    std::vector<float> scaledPred(static_cast<size_t>(R));

    for (LongType b = 0; b < B; ++b) {
        LongType predTok = (ancDt == DataType::INT64)
            ? anchorIds->bufferAsT<LongType>()[b]
            : static_cast<LongType>(anchorIds->bufferAsT<int>()[b]);
        if (predTok < 0 || predTok >= VFull) predTok = 0;

        for (LongType e = 0; e < E; ++e) {
            const LongType logBase = (b * E + e) * VLogits;
            for (int k = 0; k < K; ++k) {
                topVals[static_cast<size_t>(k)] = -std::numeric_limits<float>::infinity();
                topIds[static_cast<size_t>(k)] = 0;
            }
            for (LongType v = 0; v < VLogits; ++v) {
                const float val = moeCpuReadF(logBuf, logDt, logBase + v);
                const LongType realTok = readShortlist(v);
                if (val > topVals[static_cast<size_t>(K - 1)]
                    || (val == topVals[static_cast<size_t>(K - 1)] && realTok < topIds[static_cast<size_t>(K - 1)])) {
                    int pos = K - 1;
                    while (pos > 0 && (val > topVals[static_cast<size_t>(pos - 1)]
                                       || (val == topVals[static_cast<size_t>(pos - 1)] && realTok < topIds[static_cast<size_t>(pos - 1)]))) {
                        topVals[static_cast<size_t>(pos)] = topVals[static_cast<size_t>(pos - 1)];
                        topIds[static_cast<size_t>(pos)] = topIds[static_cast<size_t>(pos - 1)];
                        --pos;
                    }
                    topVals[static_cast<size_t>(pos)] = val;
                    topIds[static_cast<size_t>(pos)] = realTok;
                }
            }
            for (int k = 0; k < K; ++k) {
                topVals[static_cast<size_t>(k)] = transformUnary(topVals[static_cast<size_t>(k)]);
            }

            int effK = K;
            if (useMohp && e == 0 && VMtp > 0) {
                const int KMtp = static_cast<int>(std::min<LongType>(K, VMtp));
                const LongType mtpBase = b * VMtp;
                std::vector<float> mtpTopV(static_cast<size_t>(KMtp), -std::numeric_limits<float>::infinity());
                std::vector<LongType> mtpTopId(static_cast<size_t>(KMtp), 0);
                for (LongType v = 0; v < VMtp; ++v) {
                    const float mv = moeCpuReadF(mtpBuf, mtpDt, mtpBase + v);
                    if (mv > mtpTopV[static_cast<size_t>(KMtp - 1)]
                        || (mv == mtpTopV[static_cast<size_t>(KMtp - 1)] && v < mtpTopId[static_cast<size_t>(KMtp - 1)])) {
                        int pos = KMtp - 1;
                        while (pos > 0 && (mv > mtpTopV[static_cast<size_t>(pos - 1)]
                                           || (mv == mtpTopV[static_cast<size_t>(pos - 1)] && v < mtpTopId[static_cast<size_t>(pos - 1)]))) {
                            mtpTopV[static_cast<size_t>(pos)] = mtpTopV[static_cast<size_t>(pos - 1)];
                            mtpTopId[static_cast<size_t>(pos)] = mtpTopId[static_cast<size_t>(pos - 1)];
                            --pos;
                        }
                        mtpTopV[static_cast<size_t>(pos)] = mv;
                        mtpTopId[static_cast<size_t>(pos)] = v;
                    }
                }
                const float minDVal = topVals[static_cast<size_t>(K - 1)];
                const float minMVal = mtpTopV[static_cast<size_t>(KMtp - 1)];
                int added = 0;
                for (int m = 0; m < KMtp && added < extraMax; ++m) {
                    const LongType cand = mtpTopId[static_cast<size_t>(m)];
                    if (cand < 0 || cand >= VFull) continue;
                    bool dup = false;
                    for (int k = 0; k < effK; ++k) {
                        if (topIds[static_cast<size_t>(k)] == cand) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    float dVal = minDVal - 2.0f;
                    if (!hasShortlist) {
                        if (cand < VLogits) dVal = transformUnary(moeCpuReadF(logBuf, logDt, logBase + cand));
                    } else {
                        for (LongType s = 0; s < VLogits; ++s) {
                            if (readShortlist(s) == cand) {
                                dVal = transformUnary(moeCpuReadF(logBuf, logDt, logBase + s));
                                break;
                            }
                        }
                    }
                    topIds[static_cast<size_t>(effK)] = cand;
                    topVals[static_cast<size_t>(effK)] = dVal;
                    ++effK;
                    ++added;
                }
                std::vector<float> poolM(static_cast<size_t>(effK));
                float maxD = -std::numeric_limits<float>::infinity();
                float maxM = -std::numeric_limits<float>::infinity();
                for (int c = 0; c < effK; ++c) {
                    const LongType tok = topIds[static_cast<size_t>(c)];
                    const float mv = (tok >= 0 && tok < VMtp) ? moeCpuReadF(mtpBuf, mtpDt, mtpBase + tok) : (minMVal - 2.0f);
                    poolM[static_cast<size_t>(c)] = mv;
                    if (topVals[static_cast<size_t>(c)] > maxD) maxD = topVals[static_cast<size_t>(c)];
                    if (mv > maxM) maxM = mv;
                }
                double sumD = 0.0, sumM = 0.0;
                for (int c = 0; c < effK; ++c) {
                    sumD += std::exp(static_cast<double>(topVals[static_cast<size_t>(c)] - maxD));
                    sumM += std::exp(static_cast<double>(poolM[static_cast<size_t>(c)] - maxM));
                }
                const float lseD = maxD + static_cast<float>(std::log(sumD > 0.0 ? sumD : 1.0));
                const float lseM = maxM + static_cast<float>(std::log(sumM > 0.0 ? sumM : 1.0));
                const float dWeight = 1.0f - mtpWeight;
                for (int c = 0; c < effK; ++c) {
                    const float logPd = topVals[static_cast<size_t>(c)] - lseD;
                    const float logPm = poolM[static_cast<size_t>(c)] - lseM;
                    topVals[static_cast<size_t>(c)] = mohpSharpness * (dWeight * logPd + mtpWeight * logPm);
                }
            }

            const LongType hidBase = (b * E + e) * R;
            const LongType predBase = predTok * R;
            for (LongType r = 0; r < R; ++r) {
                scaledPred[static_cast<size_t>(r)] =
                    moeCpuReadF(predBuf, predDt, predBase + r) * moeCpuReadF(hidBuf, hidDt, hidBase + r);
            }

            float bestScore = -std::numeric_limits<float>::infinity();
            LongType bestTok = topIds[0];
            for (int k = 0; k < effK; ++k) {
                const float u = topVals[static_cast<size_t>(k)];
                const LongType cand = topIds[static_cast<size_t>(k)];
                const LongType succBase = cand * R;
                float dot = 0.0f;
                for (LongType r = 0; r < R; ++r) {
                    dot += scaledPred[static_cast<size_t>(r)] * moeCpuReadF(succBuf, succDt, succBase + r);
                }
                const float score = u + dot;
                if (score > bestScore) {
                    bestScore = score;
                    bestTok = cand;
                }
            }
            outPtr[b * E + e] = bestTok;
            predTok = bestTok;
        }
    }
    NDArray::registerPrimaryUse({selectedIds}, inputs);
}

//////////////////////////////////////////////////////////////////////////////
// Public: casperLmHead (CPU) — 2-bit calibrated screening + exact sparse rescore
//////////////////////////////////////////////////////////////////////////////
static float casperExactRowDotCpu(const float* actRow,
                                  const void* exactBuf,
                                  DataType exactDt,
                                  int exactQuantType,
                                  LongType row,
                                  LongType K) {
    if (exactQuantType < 0) {
        const LongType wBase = row * K;
        double acc = 0.0;
        for (LongType k = 0; k < K; ++k) {
            acc += static_cast<double>(actRow[k]) * static_cast<double>(moeCpuReadF(exactBuf, exactDt, wBase + k));
        }
        return static_cast<float>(acc);
    }
    namespace ggml = sd::kernelspec::ggml;
    const int epb = ggml::blockElements(exactQuantType);
    const int bpb = ggml::blockBytes(exactQuantType);
    const LongType blocksPerRow = K / epb;
    const auto* bytes = reinterpret_cast<const uint8_t*>(exactBuf) + row * blocksPerRow * bpb;
    double acc = 0.0;
    for (LongType blk = 0; blk < blocksPerRow; ++blk) {
        ggml::ScalarAccess access{bytes + blk * bpb};
        const float* aBlk = actRow + blk * epb;
        for (int j = 0; j < epb; ++j) {
            acc += static_cast<double>(aBlk[j]) * static_cast<double>(ggml::decode(access, exactQuantType, j));
        }
    }
    return static_cast<float>(acc);
}

void casperLmHead(LaunchContext* context,
                  NDArray* activations,
                  NDArray* exactWeights,
                  NDArray* packed2Bit,
                  NDArray* groupMeta,
                  NDArray* rowBounds,
                  NDArray* output,
                  int exactQuantType,
                  LongType V,
                  LongType K,
                  int groupSize,
                  int capacity,
                  int maxScreenRows,
                  float margin) {
    const LongType M = (activations->rankOf() == 2)
        ? activations->sizeAt(0)
        : (activations->sizeAt(0) * activations->sizeAt(1));
    if (M <= 0 || V <= 0 || K <= 0) return;

    // Exact full fallback when M exceeds screening row budget or capacity covers full vocab.
    if (M > maxScreenRows || capacity >= V) {
        if (exactQuantType >= 0) {
            ggmlQMatMul(context, activations, exactWeights, output, exactQuantType, V, K);
            return;
        }
        NDArray::preparePrimaryUse({output}, {activations, exactWeights});
        const void* actBuf = activations->buffer();
        const void* exactBuf = exactWeights->buffer();
        void* outBuf = output->buffer();
        const DataType actDt = activations->dataType();
        const DataType exactDt = exactWeights->dataType();
        const DataType outDt = output->dataType();
        std::vector<float> actRow(static_cast<size_t>(K));
        for (LongType m = 0; m < M; ++m) {
            for (LongType k = 0; k < K; ++k) actRow[static_cast<size_t>(k)] = moeCpuReadF(actBuf, actDt, m * K + k);
            auto func = PRAGMA_THREADS_FOR {
                for (auto v = start; v < stop; ++v) {
                    const float val = casperExactRowDotCpu(actRow.data(), exactBuf, exactDt, -1, v, K);
                    moeCpuWriteF(outBuf, outDt, m * V + v, val);
                }
            };
            samediff::Threads::parallel_for(func, 0, V);
        }
        NDArray::registerPrimaryUse({output}, {activations, exactWeights});
        return;
    }

    std::vector<NDArray*> inputs = {activations, exactWeights, packed2Bit, groupMeta};
    if (rowBounds != nullptr) inputs.push_back(rowBounds);
    NDArray::preparePrimaryUse({output}, inputs);

    const void* actBuf = activations->buffer();
    const void* exactBuf = exactWeights->buffer();
    const auto* p2Buf = reinterpret_cast<const uint8_t*>(packed2Bit->buffer());
    const void* metaBuf = groupMeta->buffer();
    const void* boundsBuf = rowBounds != nullptr ? rowBounds->buffer() : nullptr;
    void* outBuf = output->buffer();

    const DataType actDt = activations->dataType();
    const DataType exactDt = exactWeights->dataType();
    const DataType metaDt = groupMeta->dataType();
    const DataType boundsDt = rowBounds != nullptr ? rowBounds->dataType() : DataType::FLOAT32;
    const DataType outDt = output->dataType();
    const float negFloor = (outDt == DataType::HALF) ? -60000.0f : -1e30f;

    const LongType numGroups = K / groupSize;
    const LongType rowPackedBytes = K / 4;
    const int bytesPerGroup = groupSize / 4;

    std::vector<float> actRow(static_cast<size_t>(K));
    std::vector<float> coarseScores(static_cast<size_t>(V));
    std::vector<LongType> indices(static_cast<size_t>(V));

    for (LongType m = 0; m < M; ++m) {
        for (LongType k = 0; k < K; ++k) {
            actRow[static_cast<size_t>(k)] = moeCpuReadF(actBuf, actDt, m * K + k);
        }

        // Stage 1: Coarse 2-bit projection across all V rows.
        auto screenFunc = PRAGMA_THREADS_FOR {
            for (auto v = start; v < stop; ++v) {
                const uint8_t* pRow = p2Buf + v * rowPackedBytes;
                const LongType metaRowBase = v * numGroups * 2;
                float acc = 0.0f;
                for (LongType g = 0; g < numGroups; ++g) {
                    const float s = moeCpuReadF(metaBuf, metaDt, metaRowBase + g * 2);
                    const float z = moeCpuReadF(metaBuf, metaDt, metaRowBase + g * 2 + 1);
                    const uint8_t* pGrp = pRow + g * bytesPerGroup;
                    const float* aGrp = actRow.data() + g * groupSize;
                    float sumA = 0.0f;
                    float dotQA = 0.0f;
                    for (int bi = 0; bi < bytesPerGroup; ++bi) {
                        const uint8_t packed = pGrp[bi];
                        const int base = bi * 4;
                        const float a0 = aGrp[base];
                        const float a1 = aGrp[base + 1];
                        const float a2 = aGrp[base + 2];
                        const float a3 = aGrp[base + 3];
                        sumA += a0 + a1 + a2 + a3;
                        dotQA += a0 * static_cast<float>(packed & 3u)
                               + a1 * static_cast<float>((packed >> 2) & 3u)
                               + a2 * static_cast<float>((packed >> 4) & 3u)
                               + a3 * static_cast<float>((packed >> 6) & 3u);
                    }
                    acc += z * sumA + s * dotQA;
                }
                const float shift = boundsBuf != nullptr ? moeCpuReadF(boundsBuf, boundsDt, v) : margin;
                coarseScores[static_cast<size_t>(v)] = acc + shift;
                moeCpuWriteF(outBuf, outDt, m * V + v, negFloor);
            }
        };
        samediff::Threads::parallel_for(screenFunc, 0, V);

        // Stage 2: Select top-capacity candidates.
        for (LongType v = 0; v < V; ++v) indices[static_cast<size_t>(v)] = v;
        std::nth_element(indices.begin(), indices.begin() + capacity, indices.end(),
                         [&](LongType a, LongType b) {
                             const float sa = coarseScores[static_cast<size_t>(a)];
                             const float sb = coarseScores[static_cast<size_t>(b)];
                             return sa > sb || (sa == sb && a < b);
                         });

        // Stage 3: Sparse exact rescore for top-capacity candidates only.
        auto rescoreFunc = PRAGMA_THREADS_FOR {
            for (auto c = start; c < stop; ++c) {
                const LongType v = indices[static_cast<size_t>(c)];
                const float exactVal = casperExactRowDotCpu(actRow.data(), exactBuf, exactDt, exactQuantType, v, K);
                moeCpuWriteF(outBuf, outDt, m * V + v, exactVal);
            }
        };
        samediff::Threads::parallel_for(rescoreFunc, 0, capacity);
    }

    NDArray::registerPrimaryUse({output}, inputs);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
