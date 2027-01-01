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
// Speculative decoding — CPU implementation.
// Tree-based rejection sampling and greedy verification.
//

#include <execution/Threads.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/sampling_penalties.h>
#include <ops/declarable/helpers/speculative_decoding.h>
#include <ops/declarable/helpers/token_sample_semantics.h>
#include <system/Environment.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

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
static void specRunSpinOrParallel_(LongType numItems, LongType workElems, Fn&& runRange) {
    if (numItems <= 0) return;
    if (numItems == 1 || workElems < 16384) {
        runRange(0, numItems);
        return;
    }
    const LongType physMax = std::min<LongType>(
        16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
    const bool useWide = workElems > 131072;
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

//////////////////////////////////////////////////////////////////////////////
// Sampled speculative verification (CPU) - see speculative_decoding.h for the contract.
//////////////////////////////////////////////////////////////////////////////

// Index-order inverse-CDF draw over non-negative weights (the draw tokenSample_ makes): the first
// index whose running mass reaches uniform * totalMass, over strictly positive weights only; the
// last positive weight when rounding leaves none; -1 when no weight is positive.
template <typename AccT, typename WeightFn>
static LongType indexOrderDrawCpu(WeightFn weight, LongType vocabSize, AccT uniform) {
    const AccT zero = static_cast<AccT>(0);
    AccT total = zero;
    LongType last = -1;
    for (LongType v = 0; v < vocabSize; ++v) {
        const AccT w = weight(v);
        if (w > zero) {
            total += w;
            last = v;
        }
    }
    if (last < 0) return -1;
    const AccT target = uniform * total;
    AccT running = zero;
    for (LongType v = 0; v < vocabSize; ++v) {
        const AccT w = weight(v);
        if (!(w > zero)) continue;
        running += w;
        if (running >= target) return v;
    }
    return last;
}

template <typename T, typename I>
static void treeSpeculativeSamplingCpu_(NDArray* targetProbs, NDArray* draftProbs,
                                         NDArray* draftTokenIds, NDArray* randVals,
                                         LongType rootSeed, LongType rowBase,
                                         NDArray* outputTokenIds, NDArray* numAccepted) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    const LongType batchSize = targetProbs->sizeAt(0);
    const LongType maxSpecLen = targetProbs->sizeAt(1) - 1;
    const LongType vocabSize = targetProbs->sizeAt(2);

    // Every operand is addressed through its OWN shape and strides (C or F order, offset, stepped or permuted
    // views): the target / draft rows through their three strides, the ids, uniforms, tokens and counts through
    // speculativeElementOffset over their logical C-order index. Each typed buffer is already shifted to its
    // view's base, so every offset is relative to it. The ids are read in their own storage type.
    const T* tProbs = targetProbs->bufferAsT<T>();
    const LongType* tStrides = targetProbs->stridesOf();
    const T* dProbs = draftProbs != nullptr ? draftProbs->bufferAsT<T>() : nullptr;
    const LongType* dStrides = draftProbs != nullptr ? draftProbs->stridesOf() : nullptr;
    const I* draftTokens = draftTokenIds->bufferAsT<I>();
    const LongType* idsInfo = draftTokenIds->shapeInfo();
    // The caller's uniforms, or none: then uniform i of the flat [B, K+1] block is drawn in place as
    // tokenSampleUniform(rootSeed, rowBase + i, draw target), the value tokenSampleUniforms would have stored.
    const float* rands = randVals != nullptr ? randVals->bufferAsT<float>() : nullptr;
    const LongType* randInfo = randVals != nullptr ? randVals->shapeInfo() : nullptr;
    LongType* outTokens = outputTokenIds->bufferAsT<LongType>();
    const LongType* outInfo = outputTokenIds->shapeInfo();
    LongType* accepted = numAccepted->bufferAsT<LongType>();
    const LongType* acceptedInfo = numAccepted->shapeInfo();

    specRunSpinOrParallel_(batchSize, batchSize * std::max<LongType>(1, maxSpecLen) * vocabSize,
                           [&](LongType start, LongType stop) {
        for (LongType b = start; b < stop; ++b) {
            const T* batchTarget = tProbs + b * tStrides[0];
            const T* batchDraft = dProbs != nullptr ? dProbs + b * dStrides[0] : nullptr;
            auto targetAt = [&](LongType r, LongType v) {
                return static_cast<AccT>(batchTarget[r * tStrides[1] + v * tStrides[2]]);
            };
            auto draftAt = [&](LongType r, LongType v) {
                return static_cast<AccT>(batchDraft[r * dStrides[1] + v * dStrides[2]]);
            };
            auto draftIdAt = [&](LongType r) {
                return speculativeDraftIdValue<I>(draftTokens[speculativeElementOffset(idsInfo, b * maxSpecLen + r)]);
            };
            auto uniformAt = [&](LongType r) {
                const LongType i = b * (maxSpecLen + 1) + r;
                return rands != nullptr
                           ? static_cast<AccT>(rands[speculativeElementOffset(randInfo, i)])
                           : static_cast<AccT>(tokenSampleUniform(rootSeed, rowBase + i, kTokenSampleDrawTarget));
            };
            auto storeToken = [&](LongType i, LongType value) {
                outTokens[speculativeElementOffset(outInfo, b * (maxSpecLen + 1) + i)] = value;
            };

            for (LongType i = 0; i <= maxSpecLen; ++i) storeToken(i, -1);

            // The drafts this element proposed: the leading non-negative ids.
            LongType proposed = 0;
            while (proposed < maxSpecLen && draftIdAt(proposed) >= 0) ++proposed;

            // Sequential accept tests: d_r is accepted iff u_r < min(1, p_r(d_r) / q_r(d_r)); the
            // first rejection ends the window.
            LongType numAcc = 0;
            bool rejected = false;
            for (LongType r = 0; r < proposed; ++r) {
                const LongType draftToken = draftIdAt(r);
                const AccT p = draftToken < vocabSize ? targetAt(r, draftToken) : static_cast<AccT>(0);
                const AccT q = batchDraft != nullptr
                                   ? (draftToken < vocabSize ? draftAt(r, draftToken) : static_cast<AccT>(0))
                                   : static_cast<AccT>(1);
                // q(d) = 0 cannot happen for a token drawn from q; when it does (a deterministic
                // proposal outside the draft's support) the target's own mass decides.
                const AccT ratio = q > static_cast<AccT>(0)
                                       ? sd::math::sd_min<AccT>(static_cast<AccT>(1), p / q)
                                       : (p > static_cast<AccT>(0) ? static_cast<AccT>(1) : static_cast<AccT>(0));
                if (uniformAt(r) < ratio) {
                    storeToken(numAcc++, draftToken);
                } else {
                    rejected = true;
                    break;
                }
            }

            // The emitted token: the residual max(0, p - q) of the rejected row, else the bonus row.
            // A residual without mass is numerically impossible after a genuine rejection; the
            // target row is then the distribution to draw from.
            const AccT u = uniformAt(maxSpecLen);
            const LongType emitRow = numAcc;
            const T* targetEmitRow = batchTarget + emitRow * tStrides[1];
            const T* draftEmitRow = batchDraft != nullptr ? (batchDraft + emitRow * dStrides[1]) : nullptr;
            const bool unitTarget = (tStrides[2] == 1);
            const bool unitDraft = (draftEmitRow == nullptr || dStrides[2] == 1);
            LongType token = -1;
            if (rejected) {
                const LongType rejectedToken = draftIdAt(numAcc);
                if (unitTarget && unitDraft) {
                    if (draftEmitRow != nullptr) {
                        token = indexOrderDrawCpu<AccT>(
                            [targetEmitRow, draftEmitRow](LongType v) {
                                const AccT residual =
                                    static_cast<AccT>(targetEmitRow[v]) - static_cast<AccT>(draftEmitRow[v]);
                                return residual > static_cast<AccT>(0) ? residual : static_cast<AccT>(0);
                            },
                            vocabSize, u);
                    } else {
                        token = indexOrderDrawCpu<AccT>(
                            [targetEmitRow, rejectedToken](LongType v) {
                                const AccT p = static_cast<AccT>(targetEmitRow[v]);
                                const AccT q = (v == rejectedToken ? static_cast<AccT>(1) : static_cast<AccT>(0));
                                const AccT residual = p - q;
                                return residual > static_cast<AccT>(0) ? residual : static_cast<AccT>(0);
                            },
                            vocabSize, u);
                    }
                } else {
                    token = indexOrderDrawCpu<AccT>(
                        [&](LongType v) {
                            const AccT p = targetAt(emitRow, v);
                            const AccT q = batchDraft != nullptr
                                               ? draftAt(emitRow, v)
                                               : (v == rejectedToken ? static_cast<AccT>(1) : static_cast<AccT>(0));
                            const AccT residual = p - q;
                            return residual > static_cast<AccT>(0) ? residual : static_cast<AccT>(0);
                        },
                        vocabSize, u);
                }
            }
            if (token < 0) {
                if (unitTarget) {
                    token = indexOrderDrawCpu<AccT>(
                        [targetEmitRow](LongType v) { return static_cast<AccT>(targetEmitRow[v]); }, vocabSize, u);
                } else {
                    token = indexOrderDrawCpu<AccT>(
                        [&](LongType v) { return targetAt(emitRow, v); }, vocabSize, u);
                }
            }
            storeToken(numAcc, token < 0 ? 0 : token);
            accepted[speculativeElementOffset(acceptedInfo, b)] = numAcc;
        }
    });
}

template <typename T>
static void probabilityRowSampleCpu_(NDArray* probabilities, NDArray* uniforms, LongType rows, LongType rootSeed,
                                     LongType firstRow, NDArray* tokens) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    const LongType vocabSize = probabilities->lengthOf() / rows;
    // Row r's element v is logical C-order element r * V + v of the probabilities, whatever their layout; the
    // uniforms and tokens are read and written at their own logical index r (speculativeElementOffset).
    const T* probs = probabilities->bufferAsT<T>();
    const LongType* probsInfo = probabilities->shapeInfo();
    // The caller's uniforms, or none: then row r draws tokenSampleUniform(rootSeed, firstRow + r, draw target) in place.
    const float* draws = uniforms != nullptr ? uniforms->bufferAsT<float>() : nullptr;
    const LongType* drawsInfo = uniforms != nullptr ? uniforms->shapeInfo() : nullptr;
    LongType* out = tokens->bufferAsT<LongType>();
    const LongType* outInfo = tokens->shapeInfo();
    const bool probsDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(probsInfo).isDenseC();
    const bool drawsDenseC = draws != nullptr && kernelspec::VendorTensorLayout::fromShapeInfo(drawsInfo).isDenseC();
    const bool outDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(outInfo).isDenseC();
    specRunSpinOrParallel_(rows, rows * vocabSize, [&](LongType start, LongType stop) {
        for (LongType r = start; r < stop; ++r) {
            const AccT u = draws != nullptr
                               ? static_cast<AccT>(draws[drawsDenseC ? r : speculativeElementOffset(drawsInfo, r)])
                               : static_cast<AccT>(tokenSampleUniform(rootSeed, firstRow + r, kTokenSampleDrawTarget));
            LongType token;
            if (probsDenseC) {
                const T* rowPtr = probs + r * vocabSize;
                token = indexOrderDrawCpu<AccT>(
                    [rowPtr](LongType v) { return static_cast<AccT>(rowPtr[v]); }, vocabSize, u);
            } else {
                token = indexOrderDrawCpu<AccT>(
                    [&](LongType v) {
                        return static_cast<AccT>(probs[speculativeElementOffset(probsInfo, r * vocabSize + v)]);
                    },
                    vocabSize, u);
            }
            out[outDenseC ? r : speculativeElementOffset(outInfo, r)] = token < 0 ? 0 : token;
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// Greedy tree verification (CPU)
// Compares draft tokens against target argmax.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void treeVerifyGreedyCpu_(NDArray* targetLogits, NDArray* draftTokenIds,
                                  NDArray* outputTokenIds, NDArray* numAccepted) {
    const LongType batchSize = targetLogits->sizeAt(0);
    const LongType maxSpecLen = targetLogits->sizeAt(1);
    const LongType vocabSize = targetLogits->sizeAt(2);

    const T* logits = targetLogits->bufferAsT<T>();
    const int32_t* draftTokens = reinterpret_cast<const int32_t*>(draftTokenIds->buffer());
    int32_t* outTokens = reinterpret_cast<int32_t*>(outputTokenIds->buffer());
    int32_t* accepted = reinterpret_cast<int32_t*>(numAccepted->buffer());

    specRunSpinOrParallel_(batchSize, batchSize * std::max<LongType>(1, maxSpecLen) * vocabSize,
                           [&](LongType start, LongType stop) {
        for (LongType b = start; b < stop; ++b) {
            const T* batchLogits = logits + b * maxSpecLen * vocabSize;
            const int32_t* batchDraft = draftTokens + b * maxSpecLen;
            int32_t* batchOut = outTokens + b * (maxSpecLen + 1);

            // Initialize output to -1
            for (LongType i = 0; i <= maxSpecLen; ++i) {
                batchOut[i] = -1;
            }

            int numAcc = 0;
            int32_t lastBestToken = 0;

            for (LongType pos = 0; pos < maxSpecLen; ++pos) {
                int32_t draftToken = batchDraft[pos];
                if (draftToken < 0) break;

                // Find argmax of target logits at this position
                float bestVal = -std::numeric_limits<float>::max();
                int32_t bestToken = 0;
                const T* posLogits = batchLogits + pos * vocabSize;

                for (LongType v = 0; v < vocabSize; ++v) {
                    float val = static_cast<float>(posLogits[v]);
                    if (val > bestVal) {
                        bestVal = val;
                        bestToken = static_cast<int32_t>(v);
                    }
                }

                lastBestToken = bestToken;
                if (bestToken == draftToken) {
                    batchOut[numAcc] = draftToken;
                    numAcc++;
                } else {
                    batchOut[numAcc] = bestToken;
                    numAcc++;
                    break;
                }
            }

            // If all accepted, add one more from last position (already computed at pos == maxSpecLen - 1)
            if (numAcc == maxSpecLen && maxSpecLen > 0) {
                batchOut[numAcc] = lastBestToken;
            }

            accepted[b] = numAcc;
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// Public interface
//////////////////////////////////////////////////////////////////////////////
// The verification over checked operands: randVals when the caller supplies them; with randVals == nullptr the
// kernel draws each uniform in place from (rootSeed, rowBase), so the seeded entry point allocates nothing.
static void treeSpeculativeSamplingRun(NDArray* targetProbs, NDArray* draftProbs, NDArray* draftTokenIds,
                                       NDArray* randVals, LongType rootSeed, LongType rowBase,
                                       NDArray* outputTokenIds, NDArray* numAccepted) {
    // The kernel reads every operand in place through its own strides and the ids in their own storage type
    // (speculativeDraftIdValue: exact widening, a 64-bit unsigned id >= 2^63 saturates): no layout copy, no cast.
    // Exceptions cannot cross the parallel region: every operand is host-current before it opens.
    std::vector<NDArray*> reads = {targetProbs, draftTokenIds};
    if (randVals != nullptr) reads.push_back(randVals);
    if (draftProbs != nullptr) reads.push_back(draftProbs);
    NDArray::preparePrimaryUse({outputTokenIds, numAccepted}, reads);
    BUILD_DOUBLE_SELECTOR(targetProbs->dataType(), draftTokenIds->dataType(), treeSpeculativeSamplingCpu_,
                          (targetProbs, draftProbs, draftTokenIds, randVals, rootSeed, rowBase,
                           outputTokenIds, numAccepted), SD_FLOAT_TYPES, SD_INTEGER_TYPES);

    outputTokenIds->tickWriteHost();
    numAccepted->tickWriteHost();
    NDArray::registerPrimaryUse({outputTokenIds, numAccepted}, reads);
    outputTokenIds->syncToDevice();
    numAccepted->syncToDevice();
}

void treeSpeculativeSampling(LaunchContext* context,
                              NDArray* targetProbs,
                              NDArray* draftProbs,
                              NDArray* draftTokenIds,
                              NDArray* randVals,
                              NDArray* outputTokenIds,
                              NDArray* numAccepted) {
    treeSpeculativeSamplingCheck(targetProbs, draftProbs, draftTokenIds, randVals, outputTokenIds, numAccepted);
    if (randVals == nullptr)
        THROW_EXCEPTION("treeSpeculativeSampling: randVals are required (treeSpeculativeSamplingFromSeed draws them)");
    treeSpeculativeSamplingRun(targetProbs, draftProbs, draftTokenIds, randVals, 0, 0, outputTokenIds, numAccepted);
}

void tokenSampleUniforms(NDArray* uniforms, LongType rootSeed, LongType firstRow, LaunchContext* context) {
    if (uniforms == nullptr || uniforms->dataType() != DataType::FLOAT32) {
        THROW_EXCEPTION("tokenSampleUniforms: uniforms must be a FLOAT32 array");
    }
    NDArray::preparePrimaryUse({uniforms}, {});
    float* out = uniforms->bufferAsT<float>();
    const LongType count = uniforms->lengthOf();
    for (LongType i = 0; i < count; ++i) {
        out[i] = tokenSampleUniform(rootSeed, firstRow + i, kTokenSampleDrawTarget);
    }
    uniforms->tickWriteHost();
    NDArray::registerPrimaryUse({uniforms}, {});
    uniforms->syncToDevice();
}

// The rows * vocab geometry of probabilityRowSample's operands for `rows` tokens (both entry points).
static void probabilityRowSampleCheck(NDArray* probabilities, LongType rows, NDArray* tokens) {
    if (probabilities == nullptr || tokens == nullptr || !DataTypeUtils::isR(probabilities->dataType()) || rows < 1 ||
        probabilities->lengthOf() % rows != 0 || probabilities->lengthOf() < rows ||
        tokens->dataType() != DataType::INT64 || tokens->lengthOf() != rows) {
        THROW_EXCEPTION("probabilityRowSample: probabilities must be floating rows * vocab elements (any layout), "
                        "uniforms FLOAT32 [rows] and tokens INT64 [rows]");
    }
}

// The draw over checked operands: the caller's uniforms, or none (row r draws tokenSampleUniform(rootSeed,
// firstRow + r, draw target) in place, so the seeded entry point allocates nothing).
static void probabilityRowSampleRun(NDArray* probabilities, NDArray* uniforms, LongType rows, LongType rootSeed,
                                    LongType firstRow, NDArray* tokens) {
    std::vector<NDArray*> reads = {probabilities};
    if (uniforms != nullptr) reads.push_back(uniforms);
    NDArray::preparePrimaryUse({tokens}, reads);
    BUILD_SINGLE_SELECTOR(probabilities->dataType(), probabilityRowSampleCpu_,
                          (probabilities, uniforms, rows, rootSeed, firstRow, tokens), SD_FLOAT_TYPES);
    tokens->tickWriteHost();
    NDArray::registerPrimaryUse({tokens}, reads);
    tokens->syncToDevice();
}

void probabilityRowSample(NDArray* probabilities, NDArray* uniforms, NDArray* tokens, LaunchContext* context) {
    if (uniforms == nullptr || uniforms->dataType() != DataType::FLOAT32)
        THROW_EXCEPTION("probabilityRowSample: uniforms must be FLOAT32 [rows]");
    probabilityRowSampleCheck(probabilities, uniforms->lengthOf(), tokens);
    probabilityRowSampleRun(probabilities, uniforms, uniforms->lengthOf(), 0, 0, tokens);
}

void probabilityRowSampleFromSeed(NDArray* probabilities, LongType rootSeed, LongType firstRow,
                                  NDArray* tokens, LaunchContext* context) {
    // One token per row, each row's uniform drawn in place: no uniforms array.
    const LongType rows = tokens != nullptr ? tokens->lengthOf() : 0;
    probabilityRowSampleCheck(probabilities, rows, tokens);
    probabilityRowSampleRun(probabilities, nullptr, rows, rootSeed, firstRow, tokens);
}

void treeSpeculativeSamplingFromSeed(LaunchContext* context, NDArray* targetProbs, NDArray* draftProbs,
                                     NDArray* draftTokenIds, LongType rootSeed, LongType rowBase,
                                     NDArray* outputTokenIds, NDArray* numAccepted) {
    // The structural check (speculative_verify's body contract), then the verification drawing its Philox
    // uniforms in place from (rootSeed, rowBase): nothing is allocated.
    treeSpeculativeSamplingCheck(targetProbs, draftProbs, draftTokenIds, nullptr, outputTokenIds, numAccepted);
    treeSpeculativeSamplingRun(targetProbs, draftProbs, draftTokenIds, nullptr, rootSeed, rowBase, outputTokenIds,
                               numAccepted);
}

void speculativeRowProbabilities(NDArray* logits, LongType logitsRow, NDArray* scratch, NDArray* history,
                                 NDArray* probabilities, LongType probabilitiesRow,
                                 const TokenSampleConfig& config, LaunchContext* context) {
    if (config.xtcProbability > 0.0) {
        THROW_EXCEPTION("speculativeRowProbabilities: XTC sampling is not a deterministic transform of the "
                        "distribution, so a sampled speculative window cannot verify it; disable XTC "
                        "(xtcProbability = 0) or speculation");
    }
    const int logitsRank = logits->rankOf();
    if ((logitsRank != 2 && logitsRank != 3) || (logitsRank == 3 && logits->sizeAt(0) != 1)) {
        THROW_EXCEPTION("speculativeRowProbabilities: window logits must be [1, W, vocab] or [W, vocab]");
    }
    const LongType vocab = logits->sizeAt(logitsRank - 1);
    const int probabilityRank = probabilities->rankOf();
    if (logitsRow < 0 || logitsRow >= logits->sizeAt(logitsRank - 2) || scratch->rankOf() != logitsRank ||
        scratch->lengthOf() != vocab ||
        scratch->dataType() != logits->dataType() || (probabilityRank != 2 && probabilityRank != 3) ||
        (probabilityRank == 3 && probabilities->sizeAt(0) != 1) || probabilities->sizeAt(probabilityRank - 1) != vocab ||
        probabilitiesRow < 0 || probabilitiesRow >= probabilities->sizeAt(probabilityRank - 2)) {
        THROW_EXCEPTION("speculativeRowProbabilities: row or scratch / probabilities geometry is outside the "
                        "window logits");
    }

    // The window row, copied: every stage below rewrites its input in place.
    const std::vector<LongType> rowIndices = logitsRank == 3
        ? std::vector<LongType>{0, 1, logitsRow, logitsRow + 1, 0, vocab}
        : std::vector<LongType>{logitsRow, logitsRow + 1, 0, vocab};
    NDArray* rowView = (*logits)(rowIndices, true);
    scratch->assign(rowView);
    delete rowView;

    // The stages tokenSamplePolicy runs for a SAMPLE step, in its order.
    suppressStopTokens(scratch, config, context);
    if (history != nullptr && (config.repPenalty != 1.0 || config.freqPenalty != 0.0 || config.presPenalty != 0.0)) {
        applyLogitPenalties(scratch, history, config.repPenalty, config.freqPenalty, config.presPenalty, context);
    }
    if (config.minP > 0.0) applyMinPFilter(scratch, config.minP, context);
    if (config.typicalP > 0.0 && config.typicalP < 1.0) applyTypicalPFilter(scratch, config.typicalP, context);

    const std::vector<LongType> probabilityIndices = probabilityRank == 3
        ? std::vector<LongType>{0, 1, probabilitiesRow, probabilitiesRow + 1, 0, vocab}
        : std::vector<LongType>{probabilitiesRow, probabilitiesRow + 1, 0, vocab};
    NDArray* probabilitiesView = (*probabilities)(probabilityIndices, true);
    tokenSampleProbabilities(scratch, probabilitiesView, config.temperature, config.topK, config.topP, context);
    delete probabilitiesView;
}

void sampledSpeculationEnsure(SampledSpeculation& state, LongType vocab, int specK, bool stochasticDrafts,
                              LongType historyCapacity, LaunchContext* context) {
    if (specK < 1 || specK > 32 || vocab < 1 || historyCapacity < 1) {
        THROW_EXCEPTION("sampledSpeculationEnsure: specK must be in [1, 32] and vocab / historyCapacity positive");
    }
    if (state.targetProbs != nullptr) {
        if (state.capacityK != specK || state.vocab != vocab || (stochasticDrafts && state.draftProbs == nullptr)) {
            THROW_EXCEPTION("sampledSpeculationEnsure: the speculation geometry changed within one decode call");
        }
        return;
    }
    state.capacityK = specK;
    state.vocab = vocab;
    std::vector<LongType> targetShape{1, specK + 1, vocab};
    std::vector<LongType> draftShape{1, specK, vocab};
    std::vector<LongType> idsShape{specK};
    std::vector<LongType> uniformsShape{specK + 1};
    std::vector<LongType> oneShape{1};
    std::vector<LongType> tokensShape{1, specK + 1};
    std::vector<LongType> historyShape{historyCapacity};
    state.targetProbs = new NDArray('c', targetShape, DataType::FLOAT32, context);
    if (stochasticDrafts) state.draftProbs = new NDArray('c', draftShape, DataType::FLOAT32, context);
    state.draftIds = new NDArray('c', idsShape, DataType::INT64, context);
    state.uniforms = new NDArray('c', uniformsShape, DataType::FLOAT32, context);
    state.draftUniform = new NDArray('c', oneShape, DataType::FLOAT32, context);
    state.outTokens = new NDArray('c', tokensShape, DataType::INT64, context);
    state.numAccepted = new NDArray('c', oneShape, DataType::INT64, context);
    state.history = new NDArray('c', historyShape, DataType::INT64, context);
}

void enqueueSampledVerification(SampledSpeculation& state, NDArray* windowLogits, int proposed,
                                NDArray* generatedTokenIds, int tokensGenerated, NDArray* fallbackHistory,
                                const TokenSampleConfig& windowConfig, LongType stepRootSeed,
                                LaunchContext* context) {
    if (state.targetProbs == nullptr || proposed < 1 || proposed > state.capacityK || windowLogits == nullptr ||
        windowLogits->rankOf() != 3 || windowLogits->sizeAt(2) != state.vocab ||
        windowLogits->sizeAt(1) < proposed + 1 || tokensGenerated < 0) {
        THROW_EXCEPTION("enqueueSampledVerification: the window does not match the sampled speculation state");
    }
    NDArray* scratch = speculativeScratchFor(state.targetScratch, windowLogits, context);

    // Penalty history of row r = the output ids so far ++ drafts [0, r): exactly what the scalar sampler
    // would read at the step that consumes the r accepted drafts (token_sample.h tokenSamplePolicyReadsHistory).
    const bool readsHistory = tokenSamplePolicyReadsHistory(windowConfig);
    if (readsHistory) {
        if (tokensGenerated + state.capacityK > state.history->lengthOf()) {
            THROW_EXCEPTION("enqueueSampledVerification: generated tokens + window exceed the history capacity");
        }
        if (tokensGenerated > 0) {
            NDArray* generated = (*generatedTokenIds)({0, tokensGenerated}, true);
            NDArray* generatedDst = (*state.history)({0, tokensGenerated}, true);
            generatedDst->assign(generated);
            delete generatedDst;
            delete generated;
        }
        NDArray* draftsSrc = (*state.draftIds)({0, static_cast<LongType>(proposed)}, true);
        NDArray* draftsDst = (*state.history)({static_cast<LongType>(tokensGenerated),
                                               static_cast<LongType>(tokensGenerated + proposed)}, true);
        draftsDst->assign(draftsSrc);
        delete draftsDst;
        delete draftsSrc;
    }

    for (int row = 0; row <= proposed; ++row) {
        TokenSampleConfig rowConfig = windowConfig;
        rowConfig.generatedTokenOffset = windowConfig.generatedTokenOffset + row;
        NDArray* history = nullptr;
        if (readsHistory) {
            const LongType length = static_cast<LongType>(tokensGenerated) + row;
            history = length > 0 ? (*state.history)({0, length}, true) : fallbackHistory;
        }
        speculativeRowProbabilities(windowLogits, row, scratch, history, state.targetProbs, row, rowConfig, context);
        if (history != nullptr && history != fallbackHistory) delete history;
    }

    tokenSampleUniforms(state.uniforms, stepRootSeed, kSpeculativeVerifyRowBase, context);
    treeSpeculativeSampling(context, state.targetProbs, state.draftProbs, state.draftIds, state.uniforms,
                            state.outTokens, state.numAccepted);
}

void enqueueSampledDraft(SampledSpeculation& state, NDArray* draftLogits, int slot,
                         const TokenSampleConfig& stepConfig, LongType stepRootSeed, NDArray* tokenOut,
                         LaunchContext* context) {
    if (state.draftProbs == nullptr || slot < 0 || slot >= state.capacityK || draftLogits == nullptr ||
        (draftLogits->rankOf() != 2 && draftLogits->rankOf() != 3) || draftLogits->sizeAt(-1) != state.vocab ||
        tokenOut == nullptr || tokenOut->dataType() != DataType::INT64 || tokenOut->lengthOf() != 1) {
        THROW_EXCEPTION("enqueueSampledDraft: the draft logits / slot / token slot do not match the sampled "
                        "speculation state (a drafter must share the target vocabulary)");
    }
    // Any distribution is a valid draft distribution, so no history, stop floor or filter stage runs on it.
    TokenSampleConfig draftConfig = stepConfig;
    draftConfig.minNewTokens = 0;
    draftConfig.stopTokenIds = nullptr;
    draftConfig.stopTokenCount = 0;
    draftConfig.repPenalty = 1.0;
    draftConfig.freqPenalty = 0.0;
    draftConfig.presPenalty = 0.0;
    draftConfig.minP = 0.0;
    draftConfig.typicalP = 1.0;
    draftConfig.xtcProbability = 0.0;
    NDArray* scratch = speculativeScratchFor(state.draftScratch, draftLogits, context);
    speculativeRowProbabilities(draftLogits, 0, scratch, nullptr, state.draftProbs, slot, draftConfig, context);
    tokenSampleUniforms(state.draftUniform, stepRootSeed, kSpeculativeDraftRowBase + slot, context);
    NDArray* row = (*state.draftProbs)({0, 1, static_cast<LongType>(slot), static_cast<LongType>(slot + 1), 0, state.vocab}, true);
    probabilityRowSample(row, state.draftUniform, tokenOut, context);
    delete row;
}

void treeVerifyGreedy(LaunchContext* context,
                       NDArray* targetLogits,
                       NDArray* draftTokenIds,
                       NDArray* outputTokenIds,
                       NDArray* numAccepted) {
    BUILD_SINGLE_SELECTOR(targetLogits->dataType(), treeVerifyGreedyCpu_,
                          (targetLogits, draftTokenIds, outputTokenIds, numAccepted),
                          SD_FLOAT_TYPES);

    outputTokenIds->tickWriteHost();
    numAccepted->tickWriteHost();
}

template <typename T>
static void treeVerifyTwoBranchGreedyCpu_(NDArray* targetLogits,
                                          NDArray* primaryDraftIds,
                                          NDArray* altForkPos,
                                          NDArray* altTokenId,
                                          NDArray* altRowIdx,
                                          NDArray* outputTokenIds,
                                          NDArray* numAccepted,
                                          NDArray* usedAltBranch,
                                          NDArray* acceptedRowIndices) {
    const LongType batchSize = targetLogits->sizeAt(0);
    const LongType windowRows = targetLogits->sizeAt(1);
    const LongType vocabSize = targetLogits->sizeAt(2);
    const LongType primaryLen = primaryDraftIds->sizeAt(1);
    const LongType outCols = primaryLen + 1;

    const T* logits = targetLogits->bufferAsT<T>();
    const int32_t* drafts = primaryDraftIds->bufferAsT<int32_t>();
    const int32_t* forkPosArr = altForkPos->bufferAsT<int32_t>();
    const int32_t* altTokArr = altTokenId->bufferAsT<int32_t>();
    const int32_t* altRowArr = altRowIdx->bufferAsT<int32_t>();
    int32_t* outToks = outputTokenIds->bufferAsT<int32_t>();
    int32_t* numAcc = numAccepted->bufferAsT<int32_t>();
    int32_t* usedAlt = usedAltBranch->bufferAsT<int32_t>();
    int32_t* accRows = acceptedRowIndices->bufferAsT<int32_t>();

    auto argmaxRow = [&](LongType b, LongType row) -> int32_t {
        const T* rowPtr = logits + (b * windowRows + row) * vocabSize;
        int32_t bestIdx = 0;
        double bestVal = static_cast<double>(rowPtr[0]);
        for (LongType v = 1; v < vocabSize; ++v) {
            const double val = static_cast<double>(rowPtr[v]);
            if (val > bestVal) {
                bestVal = val;
                bestIdx = static_cast<int32_t>(v);
            }
        }
        return bestIdx;
    };

    for (LongType b = 0; b < batchSize; ++b) {
        int32_t* bOut = outToks + b * outCols;
        int32_t* bRows = accRows + b * outCols;
        for (LongType i = 0; i < outCols; ++i) {
            bOut[i] = -1;
            bRows[i] = -1;
        }
        const int32_t* bDrafts = drafts + b * primaryLen;
        const int32_t fPos = forkPosArr[b];
        const int32_t aTok = altTokArr[b];
        const int32_t aRow = altRowArr[b];
        const bool hasAlt = (fPos >= 0 && fPos < primaryLen && aRow > primaryLen && aRow < windowRows && aTok >= 0);

        int32_t accepted = 0;
        int32_t tookAlt = 0;
        bool mismatched = false;

        for (LongType pos = 0; pos < primaryLen; ++pos) {
            const int32_t bestTok = argmaxRow(b, pos);
            bRows[pos] = static_cast<int32_t>(pos);
            if (bestTok == bDrafts[pos]) {
                bOut[accepted++] = bestTok;
            } else if (hasAlt && pos == fPos && bestTok == aTok) {
                // Spare-row 2nd-choice hit (Basalt PR #5325): accept alt token and emit bonus from altRow.
                bOut[accepted++] = aTok;
                bRows[accepted] = aRow;
                bOut[accepted] = argmaxRow(b, aRow);
                tookAlt = 1;
                mismatched = true;
                break;
            } else {
                bOut[accepted] = bestTok;
                mismatched = true;
                break;
            }
        }
        if (!mismatched) {
            bRows[accepted] = static_cast<int32_t>(primaryLen);
            bOut[accepted] = argmaxRow(b, primaryLen);
        }
        numAcc[b] = accepted;
        usedAlt[b] = tookAlt;
    }
}

void treeVerifyTwoBranchGreedy(LaunchContext* context,
                                NDArray* targetLogits,
                                NDArray* primaryDraftIds,
                                NDArray* altForkPos,
                                NDArray* altTokenId,
                                NDArray* altRowIdx,
                                NDArray* outputTokenIds,
                                NDArray* numAccepted,
                                NDArray* usedAltBranch,
                                NDArray* acceptedRowIndices) {
    if (!DataTypeUtils::isR(targetLogits->dataType()) || targetLogits->rankOf() != 3) {
        THROW_EXCEPTION("treeVerifyTwoBranchGreedy: targetLogits must be floating [B, W, V]");
    }
    NDArray::preparePrimaryUse(
        {outputTokenIds, numAccepted, usedAltBranch, acceptedRowIndices},
        {targetLogits, primaryDraftIds, altForkPos, altTokenId, altRowIdx});
    BUILD_SINGLE_SELECTOR(targetLogits->dataType(), treeVerifyTwoBranchGreedyCpu_,
                          (targetLogits, primaryDraftIds, altForkPos, altTokenId, altRowIdx,
                           outputTokenIds, numAccepted, usedAltBranch, acceptedRowIndices),
                          SD_FLOAT_TYPES);
    outputTokenIds->tickWriteHost();
    numAccepted->tickWriteHost();
    usedAltBranch->tickWriteHost();
    acceptedRowIndices->tickWriteHost();
    NDArray::registerPrimaryUse(
        {outputTokenIds, numAccepted, usedAltBranch, acceptedRowIndices},
        {targetLogits, primaryDraftIds, altForkPos, altTokenId, altRowIdx});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
