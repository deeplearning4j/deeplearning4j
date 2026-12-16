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
// @author Adam Gibson
//
// CPU fallback implementations of paged attention ops.
// Primary target is CUDA; these provide correctness on CPU for testing.
//

#include <ops/declarable/helpers/paged_attention.h>
#include <ops/declarable/helpers/attention_mask_semantics.h>
#include <execution/Threads.h>
#include <array/NDArrayFactory.h>
#include <math/templatemath.h>
#include <ops/ops.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>
#include <algorithm>
#include <cfloat>
#include <cstring>
#include <type_traits>
#include <vector>

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void paRunSpinOrParallel_(LongType workItems, LongType totalOps, Fn&& fn) {
    if (workItems <= 0) return;
    if (workItems <= 1 || totalOps <= 4096) {
        fn(0, workItems);
        return;
    }
    const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
    const int physMax = std::min(16, envMax);
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
        FnT* fn;
        LongType total;
        int workers;
    };
    auto spinFn = +[](int taskId, void* raw) {
        const auto* c = static_cast<const SpinCtx*>(raw);
        const LongType base = c->total / c->workers;
        const LongType rem = c->total % c->workers;
        const LongType st = taskId * base + (taskId < rem ? taskId : rem);
        const LongType en = st + base + (taskId < rem ? 1 : 0);
        if (st < en) (*c->fn)(st, en);
    };
    if (totalOps <= 131072) {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<LongType>(
            {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 4096)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, workItems, workers};
            if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
        }
    } else {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<LongType>(
            {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 16384)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, workItems, workers};
            if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
        }
    }
    auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
    samediff::Threads::parallel_for(work, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}
}  // namespace

template <typename T>
static void pagedAttentionForward_(
    NDArray* query,
    NDArray* keyBlockPool,
    NDArray* valueBlockPool,
    NDArray* pageTables,
    NDArray* contextLens,
    NDArray* output,
    const PagedAttentionConfig& config,
    LaunchContext* context) {

    using AccT = typename simdOps::AggregateType<T>::type;

    const int batch = static_cast<int>(query->sizeAt(0));
    const int numHeads = config.numHeads > 0 ? config.numHeads : static_cast<int>(query->sizeAt(2));
    const int headDim = config.headDim > 0 ? config.headDim : static_cast<int>(query->sizeAt(3));
    const int numKvHeads = config.numKvHeads > 0 ? config.numKvHeads : numHeads;
    const int blockSize = config.blockSize;
    const int maxBlocksPerSeq = static_cast<int>(pageTables->sizeAt(1));
    const LongType numBlocks = keyBlockPool->sizeAt(0);
    if (batch <= 0 || numHeads <= 0 || headDim <= 0) return;

    AccT scale = static_cast<AccT>(config.scale);
    if (config.scale <= 0.0) {
        scale = static_cast<AccT>(1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(headDim)));
    }

    const AccT maskedScore = attentionMaskedScore<AccT>();

    // Cache raw buffers and strides once outside parallel loop (zero per-element e<T>/p<T>).
    const T* qBuf = query->bufferAsT<T>();
    const T* kBuf = keyBlockPool->bufferAsT<T>();
    const T* vBuf = valueBlockPool->bufferAsT<T>();
    T* oBuf = output->bufferAsT<T>();

    const LongType qS0 = query->strideAt(0);
    const LongType qS2 = query->strideAt(2);
    const LongType qS3 = query->strideAt(3);
    const LongType kS0 = keyBlockPool->strideAt(0);
    const LongType kS1 = keyBlockPool->strideAt(1);
    const LongType kS2 = keyBlockPool->strideAt(2);
    const LongType kS3 = keyBlockPool->strideAt(3);
    const LongType vS0 = valueBlockPool->strideAt(0);
    const LongType vS1 = valueBlockPool->strideAt(1);
    const LongType vS2 = valueBlockPool->strideAt(2);
    const LongType vS3 = valueBlockPool->strideAt(3);
    const LongType oS0 = output->strideAt(0);
    const LongType oS2 = output->strideAt(2);
    const LongType oS3 = output->strideAt(3);

    // Pre-read context lengths and page table entries once (eliminates O(headDim * ctxLen) pageTables->e<int> calls).
    std::vector<int> ctxLensVec(static_cast<size_t>(batch));
    std::vector<int> pageTabVec(static_cast<size_t>(batch) * static_cast<size_t>(maxBlocksPerSeq));
    LongType totalCtx = 0;
    for (int b = 0; b < batch; ++b) {
        int cLen = contextLens->e<int>(b);
        if (cLen > maxBlocksPerSeq * blockSize) cLen = maxBlocksPerSeq * blockSize;
        ctxLensVec[static_cast<size_t>(b)] = cLen;
        if (cLen > 0) totalCtx += cLen;
        for (int blk = 0; blk < maxBlocksPerSeq; ++blk) {
            pageTabVec[static_cast<size_t>(b) * static_cast<size_t>(maxBlocksPerSeq) + static_cast<size_t>(blk)] =
                pageTables->e<int>(b, blk);
        }
    }
    const int* ctxLensPtr = ctxLensVec.data();
    const int* pageTabPtr = pageTabVec.data();

    const LongType totalHeads = static_cast<LongType>(batch) * numHeads;
    const LongType totalOps = std::max<LongType>(1, totalCtx) * numHeads * headDim * 2;

    paRunSpinOrParallel_(totalHeads, totalOps, [=](LongType start, LongType stop) {
        std::vector<AccT> qVec(static_cast<size_t>(headDim));
        std::vector<AccT> outAcc(static_cast<size_t>(headDim));
        std::vector<AccT> scores;

        for (LongType bh = start; bh < stop; ++bh) {
            const int b = static_cast<int>(bh / numHeads);
            const int h = static_cast<int>(bh % numHeads);
            const int ctxLen = ctxLensPtr[b];
            T* oRow = oBuf + b * oS0 + h * oS2;

            if (ctxLen <= 0) {
                if (oS3 == 1) {
                    std::fill_n(oRow, headDim, static_cast<T>(0));
                } else {
                    for (int d = 0; d < headDim; ++d) oRow[d * oS3] = static_cast<T>(0);
                }
                continue;
            }

            const int kvHead = (numKvHeads > 0 && numKvHeads < numHeads) ? (h * numKvHeads / numHeads) : h;
            const T* qRow = qBuf + b * qS0 + h * qS2;
            if (qS3 == 1) {
                for (int d = 0; d < headDim; ++d) qVec[static_cast<size_t>(d)] = static_cast<AccT>(qRow[d]);
            } else {
                for (int d = 0; d < headDim; ++d) qVec[static_cast<size_t>(d)] = static_cast<AccT>(qRow[d * qS3]);
            }
            const AccT* qPtr = qVec.data();
            const int* bPageTab = pageTabPtr + static_cast<size_t>(b) * static_cast<size_t>(maxBlocksPerSeq);

            if (static_cast<int>(scores.size()) < ctxLen) scores.resize(static_cast<size_t>(ctxLen));
            AccT* scoresPtr = scores.data();
            AccT maxScore = maskedScore;

            const T* kHeadBase = kBuf + kvHead * kS2;
            const int numLogicalBlocks = (ctxLen + blockSize - 1) / blockSize;
            for (int logicalBlock = 0; logicalBlock < numLogicalBlocks; ++logicalBlock) {
                const int blockStartPos = logicalBlock * blockSize;
                const int tokensInBlock = std::min(blockSize, ctxLen - blockStartPos);
                const int physicalBlock = bPageTab[logicalBlock];

                if (physicalBlock < 0 || physicalBlock >= numBlocks) {
                    for (int off = 0; off < tokensInBlock; ++off) {
                        scoresPtr[blockStartPos + off] = maskedScore;
                    }
                    continue;
                }

                const T* kBlockBase = kHeadBase + static_cast<LongType>(physicalBlock) * kS0;
                for (int off = 0; off < tokensInBlock; ++off) {
                    const T* kRow = kBlockBase + static_cast<LongType>(off) * kS1;
                    AccT score = static_cast<AccT>(0);
                    if (kS3 == 1) {
                        PRAGMA_OMP_SIMD
                        for (int d = 0; d < headDim; ++d) {
                            score += qPtr[d] * static_cast<AccT>(kRow[d]);
                        }
                    } else {
                        for (int d = 0; d < headDim; ++d) {
                            score += qPtr[d] * static_cast<AccT>(kRow[d * kS3]);
                        }
                    }
                    const AccT sVal = score * scale;
                    scoresPtr[blockStartPos + off] = sVal;
                    if (sVal > maxScore) maxScore = sVal;
                }
            }

            // Softmax, in AccT.
            AccT sumExp = static_cast<AccT>(0);
            for (int pos = 0; pos < ctxLen; ++pos) {
                const AccT e = sd::math::sd_exp<AccT, AccT>(scoresPtr[pos] - maxScore);
                scoresPtr[pos] = e;
                sumExp += e;
            }
            const AccT invSum = static_cast<AccT>(1) / (sumExp + static_cast<AccT>(1e-8));
            PRAGMA_OMP_SIMD
            for (int pos = 0; pos < ctxLen; ++pos) {
                scoresPtr[pos] *= invSum;
            }

            // Weighted sum of values: outer logicalBlock/off (exact ascending pos order per d), inner contiguous d.
            std::fill_n(outAcc.data(), headDim, static_cast<AccT>(0));
            AccT* accPtr = outAcc.data();
            const T* vHeadBase = vBuf + kvHead * vS2;
            for (int logicalBlock = 0; logicalBlock < numLogicalBlocks; ++logicalBlock) {
                const int physicalBlock = bPageTab[logicalBlock];
                if (physicalBlock < 0 || physicalBlock >= numBlocks) continue;
                const int blockStartPos = logicalBlock * blockSize;
                const int tokensInBlock = std::min(blockSize, ctxLen - blockStartPos);
                const T* vBlockBase = vHeadBase + static_cast<LongType>(physicalBlock) * vS0;
                for (int off = 0; off < tokensInBlock; ++off) {
                    const AccT weight = scoresPtr[blockStartPos + off];
                    const T* vRow = vBlockBase + static_cast<LongType>(off) * vS1;
                    if (vS3 == 1) {
                        PRAGMA_OMP_SIMD
                        for (int d = 0; d < headDim; ++d) {
                            accPtr[d] += weight * static_cast<AccT>(vRow[d]);
                        }
                    } else {
                        for (int d = 0; d < headDim; ++d) {
                            accPtr[d] += weight * static_cast<AccT>(vRow[d * vS3]);
                        }
                    }
                }
            }

            if (oS3 == 1) {
                for (int d = 0; d < headDim; ++d) oRow[d] = static_cast<T>(accPtr[d]);
            } else {
                for (int d = 0; d < headDim; ++d) oRow[d * oS3] = static_cast<T>(accPtr[d]);
            }
        }
    });
}

void pagedAttentionForward(
    NDArray* query,
    NDArray* keyBlockPool,
    NDArray* valueBlockPool,
    NDArray* pageTables,
    NDArray* contextLens,
    NDArray* output,
    const PagedAttentionConfig& config,
    LaunchContext* context) {

    BUILD_SINGLE_SELECTOR(query->dataType(), pagedAttentionForward_,
                          (query, keyBlockPool, valueBlockPool, pageTables, contextLens, output, config, context),
                          SD_FLOAT_TYPES);
}

static void assignPagedToken(NDArray* pool, NDArray* entries, LongType batch, LongType token,
                             LongType physicalBlock, LongType offsetInBlock) {
    const std::vector<LongType> sourceRanges{batch, batch + 1, token, token + 1,
                                             0, entries->sizeAt(2), 0, entries->sizeAt(3)};
    const std::vector<LongType> poolRanges{physicalBlock, physicalBlock + 1, offsetInBlock, offsetInBlock + 1,
                                           0, pool->sizeAt(2), 0, pool->sizeAt(3)};
    NDArray* source = (*entries)(sourceRanges, true);
    NDArray* destination = (*pool)(poolRanges, true);
    destination->assign(source, false);
    delete destination;
    delete source;
}

template <typename T>
static void copyPagedTokenSameType_(T* poolBuf, LongType pS0, LongType pS1, LongType pS2, LongType pS3,
                                    const T* srcBuf, LongType eS0, LongType eS1, LongType eS2, LongType eS3,
                                    LongType numKvHeads, LongType headDim,
                                    LongType batch, LongType token, LongType physicalBlock, LongType offsetInBlock) {
    const T* srcTok = srcBuf + batch * eS0 + token * eS1;
    T* dstTok = poolBuf + physicalBlock * pS0 + offsetInBlock * pS1;
    if (pS3 == 1 && eS3 == 1) {
        if (pS2 == headDim && eS2 == headDim) {
            std::memcpy(dstTok, srcTok, static_cast<size_t>(numKvHeads * headDim) * sizeof(T));
        } else {
            for (LongType h = 0; h < numKvHeads; ++h) {
                std::memcpy(dstTok + h * pS2, srcTok + h * eS2, static_cast<size_t>(headDim) * sizeof(T));
            }
        }
    } else {
        for (LongType h = 0; h < numKvHeads; ++h) {
            const T* sH = srcTok + h * eS2;
            T* dH = dstTok + h * pS2;
            for (LongType d = 0; d < headDim; ++d) {
                dH[d * pS3] = sH[d * eS3];
            }
        }
    }
}

template <typename T>
static void pagedKvCacheAppendSameType_(
    NDArray* keyBlockPool,
    NDArray* valueBlockPool,
    NDArray* newKeys,
    NDArray* newValues,
    const int* pageTabPtr,
    const int* ctxLensPtr,
    LongType batch,
    LongType newLen,
    LongType maxBlocksPerSeq,
    int blockSize) {

    const LongType numBlocks = keyBlockPool->sizeAt(0);
    const LongType numKvHeads = newKeys->sizeAt(2);
    const LongType headDim = newKeys->sizeAt(3);
    T* kPoolBuf = keyBlockPool->bufferAsT<T>();
    T* vPoolBuf = valueBlockPool->bufferAsT<T>();
    const T* nkBuf = newKeys->bufferAsT<T>();
    const T* nvBuf = newValues->bufferAsT<T>();

    const LongType kpS0 = keyBlockPool->strideAt(0), kpS1 = keyBlockPool->strideAt(1),
                   kpS2 = keyBlockPool->strideAt(2), kpS3 = keyBlockPool->strideAt(3);
    const LongType vpS0 = valueBlockPool->strideAt(0), vpS1 = valueBlockPool->strideAt(1),
                   vpS2 = valueBlockPool->strideAt(2), vpS3 = valueBlockPool->strideAt(3);
    const LongType nkS0 = newKeys->strideAt(0), nkS1 = newKeys->strideAt(1),
                   nkS2 = newKeys->strideAt(2), nkS3 = newKeys->strideAt(3);
    const LongType nvS0 = newValues->strideAt(0), nvS1 = newValues->strideAt(1),
                   nvS2 = newValues->strideAt(2), nvS3 = newValues->strideAt(3);

    const LongType totalTokens = batch * newLen;
    const LongType totalElems = totalTokens * numKvHeads * headDim * 2;
    paRunSpinOrParallel_(totalTokens, totalElems, [=](LongType start, LongType stop) {
        for (LongType bt = start; bt < stop; ++bt) {
            const LongType b = bt / newLen;
            const LongType t = bt % newLen;
            const LongType pos = static_cast<LongType>(ctxLensPtr[b]) + t;
            if (pos < 0) continue;
            const LongType logicalBlock = pos / blockSize;
            const LongType offsetInBlock = pos % blockSize;
            if (logicalBlock >= maxBlocksPerSeq) continue;

            const LongType physicalBlock = static_cast<LongType>(
                pageTabPtr[static_cast<size_t>(b) * static_cast<size_t>(maxBlocksPerSeq) +
                           static_cast<size_t>(logicalBlock)]);
            if (physicalBlock < 0 || physicalBlock >= numBlocks) continue;

            copyPagedTokenSameType_<T>(kPoolBuf, kpS0, kpS1, kpS2, kpS3, nkBuf, nkS0, nkS1, nkS2, nkS3,
                                       numKvHeads, headDim, b, t, physicalBlock, offsetInBlock);
            copyPagedTokenSameType_<T>(vPoolBuf, vpS0, vpS1, vpS2, vpS3, nvBuf, nvS0, nvS1, nvS2, nvS3,
                                       numKvHeads, headDim, b, t, physicalBlock, offsetInBlock);
        }
    });
}

void pagedKvCacheAppend(
    NDArray* keyBlockPool,
    NDArray* valueBlockPool,
    NDArray* newKeys,
    NDArray* newValues,
    NDArray* pageTables,
    NDArray* contextLens,
    int blockSize,
    LaunchContext* context) {

    const LongType batch = newKeys->sizeAt(0);
    const LongType newLen = newKeys->sizeAt(1);
    const LongType maxBlocksPerSeq = pageTables->sizeAt(1);
    if (batch <= 0 || newLen <= 0) return;

    if (keyBlockPool->dataType() == newKeys->dataType() &&
        valueBlockPool->dataType() == newValues->dataType() &&
        keyBlockPool->dataType() == valueBlockPool->dataType()) {
        std::vector<int> ctxLensVec(static_cast<size_t>(batch));
        std::vector<int> pageTabVec(static_cast<size_t>(batch) * static_cast<size_t>(maxBlocksPerSeq));
        for (LongType b = 0; b < batch; ++b) {
            ctxLensVec[static_cast<size_t>(b)] = contextLens->e<int>(b);
            for (LongType blk = 0; blk < maxBlocksPerSeq; ++blk) {
                pageTabVec[static_cast<size_t>(b) * static_cast<size_t>(maxBlocksPerSeq) + static_cast<size_t>(blk)] =
                    pageTables->e<int>(b, blk);
            }
        }
        BUILD_SINGLE_SELECTOR(keyBlockPool->dataType(), pagedKvCacheAppendSameType_,
                              (keyBlockPool, valueBlockPool, newKeys, newValues, pageTabVec.data(), ctxLensVec.data(),
                               batch, newLen, maxBlocksPerSeq, blockSize),
                              SD_COMMON_TYPES);
        return;
    }

    auto appendRows = PRAGMA_THREADS_FOR {
    for (auto b = start; b < stop; b++) {
        const LongType startPos = contextLens->e<int>(b);

        for (LongType t = 0; t < newLen; t++) {
            const LongType pos = startPos + t;
            if (pos < 0) continue;
            const LongType logicalBlock = pos / blockSize;
            const LongType offsetInBlock = pos % blockSize;
            if (logicalBlock >= maxBlocksPerSeq) continue;

            const LongType physicalBlock = pageTables->e<int>(b, logicalBlock);
            if (physicalBlock < 0 || physicalBlock >= keyBlockPool->sizeAt(0)) continue;

            assignPagedToken(keyBlockPool, newKeys, b, t, physicalBlock, offsetInBlock);
            assignPagedToken(valueBlockPool, newValues, b, t, physicalBlock, offsetInBlock);
        }
    }
    };
    samediff::Threads::parallel_tad(appendRows, 0, batch);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
