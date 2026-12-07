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
#include <system/Environment.h>
#include <system/op_boilerplate.h>
#include <cmath>
#include <vector>
#include <limits>
#include <algorithm>
#include <type_traits>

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
static void caRunSpinOrParallel_(LongType workItems, LongType totalOps, Fn&& fn) {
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
static void cascadeAttentionCpu_(LaunchContext* context,
                                  NDArray* query, NDArray* key, NDArray* value,
                                  NDArray* output, int chunkSize, double scale) {
    using AccT = typename simdOps::AggregateType<T>::type;

    const LongType batch = query->sizeAt(0);
    const LongType heads = query->sizeAt(1);
    const LongType queryLen = query->sizeAt(2);
    const LongType headDim = query->sizeAt(3);
    const LongType kvLen = key->sizeAt(2);
    if (batch <= 0 || heads <= 0 || queryLen <= 0 || headDim <= 0) return;

    const AccT scaleF = static_cast<AccT>(scale);
    const LongType scoreCapacity = std::max<LongType>(1, std::min<LongType>(static_cast<LongType>(chunkSize), kvLen));

    const T* qBuf = query->bufferAsT<T>();
    const T* kBuf = key->bufferAsT<T>();
    const T* vBuf = value->bufferAsT<T>();
    T* oBuf = output->bufferAsT<T>();

    const LongType qS0 = query->strideAt(0), qS1 = query->strideAt(1), qS2 = query->strideAt(2), qS3 = query->strideAt(3);
    const LongType kS0 = key->strideAt(0), kS1 = key->strideAt(1), kS2 = key->strideAt(2), kS3 = key->strideAt(3);
    const LongType vS0 = value->strideAt(0), vS1 = value->strideAt(1), vS2 = value->strideAt(2), vS3 = value->strideAt(3);
    const LongType oS0 = output->strideAt(0), oS1 = output->strideAt(1), oS2 = output->strideAt(2), oS3 = output->strideAt(3);

    const LongType hq = heads * queryLen;
    const LongType totalRows = batch * hq;
    const LongType totalOps = totalRows * std::max<LongType>(1, kvLen) * headDim * 2;

    caRunSpinOrParallel_(totalRows, totalOps, [=](LongType start, LongType stop) {
        std::vector<AccT> qVec(static_cast<size_t>(headDim));
        std::vector<AccT> outAccum(static_cast<size_t>(headDim));
        std::vector<AccT> chunkOut(static_cast<size_t>(headDim));
        std::vector<AccT> scores(static_cast<size_t>(scoreCapacity));

        AccT* qPtr = qVec.data();
        AccT* outAccPtr = outAccum.data();
        AccT* chunkOutPtr = chunkOut.data();
        AccT* scoresPtr = scores.data();

        for (LongType idx = start; idx < stop; ++idx) {
            const LongType b = idx / hq;
            const LongType rem = idx % hq;
            const LongType h = rem / queryLen;
            const LongType q = rem % queryLen;

            T* oRow = oBuf + b * oS0 + h * oS1 + q * oS2;
            if (kvLen <= 0) {
                if (oS3 == 1) {
                    std::fill_n(oRow, headDim, static_cast<T>(0.0f));
                } else {
                    for (LongType d = 0; d < headDim; ++d) oRow[d * oS3] = static_cast<T>(0.0f);
                }
                continue;
            }

            const T* qRow = qBuf + b * qS0 + h * qS1 + q * qS2;
            if (qS3 == 1) {
                for (LongType d = 0; d < headDim; ++d) qPtr[d] = static_cast<AccT>(qRow[d]);
            } else {
                for (LongType d = 0; d < headDim; ++d) qPtr[d] = static_cast<AccT>(qRow[d * qS3]);
            }

            const T* kHead = kBuf + b * kS0 + h * kS1;
            const T* vHead = vBuf + b * vS0 + h * vS1;

            AccT globalMax = -std::numeric_limits<AccT>::infinity();
            AccT globalSumExp = static_cast<AccT>(0);

            for (LongType chunkStart = 0; chunkStart < kvLen; chunkStart += chunkSize) {
                const LongType chunkEnd = std::min(chunkStart + static_cast<LongType>(chunkSize), kvLen);
                const LongType chunkLen = chunkEnd - chunkStart;

                AccT chunkMax = -std::numeric_limits<AccT>::infinity();
                for (LongType k2 = 0; k2 < chunkLen; ++k2) {
                    const T* kRow = kHead + (chunkStart + k2) * kS2;
                    AccT dot = static_cast<AccT>(0);
                    if (kS3 == 1) {
                        for (LongType d = 0; d < headDim; ++d) dot += qPtr[d] * static_cast<AccT>(kRow[d]);
                    } else {
                        for (LongType d = 0; d < headDim; ++d) dot += qPtr[d] * static_cast<AccT>(kRow[d * kS3]);
                    }
                    const AccT s = dot * scaleF;
                    scoresPtr[k2] = s;
                    if (s > chunkMax) chunkMax = s;
                }

                AccT chunkSumExp = static_cast<AccT>(0);
                for (LongType k2 = 0; k2 < chunkLen; ++k2) {
                    const AccT e = sd::math::sd_exp<AccT, AccT>(scoresPtr[k2] - chunkMax);
                    scoresPtr[k2] = e;
                    chunkSumExp += e;
                }

                std::fill_n(chunkOutPtr, headDim, static_cast<AccT>(0));
                for (LongType k2 = 0; k2 < chunkLen; ++k2) {
                    const AccT w = scoresPtr[k2];
                    const T* vRow = vHead + (chunkStart + k2) * vS2;
                    if (vS3 == 1) {
                        PRAGMA_OMP_SIMD
                        for (LongType d = 0; d < headDim; ++d) chunkOutPtr[d] += w * static_cast<AccT>(vRow[d]);
                    } else {
                        for (LongType d = 0; d < headDim; ++d) chunkOutPtr[d] += w * static_cast<AccT>(vRow[d * vS3]);
                    }
                }

                if (chunkStart == 0) {
                    globalMax = chunkMax;
                    globalSumExp = chunkSumExp;
                    std::copy_n(chunkOutPtr, headDim, outAccPtr);
                } else {
                    const AccT newMax = std::max(globalMax, chunkMax);
                    const AccT globalRescale = sd::math::sd_exp<AccT, AccT>(globalMax - newMax);
                    const AccT chunkRescale = sd::math::sd_exp<AccT, AccT>(chunkMax - newMax);
                    const AccT newSumExp = globalSumExp * globalRescale + chunkSumExp * chunkRescale;

                    PRAGMA_OMP_SIMD
                    for (LongType d = 0; d < headDim; ++d) {
                        outAccPtr[d] = outAccPtr[d] * globalRescale + chunkOutPtr[d] * chunkRescale;
                    }

                    globalMax = newMax;
                    globalSumExp = newSumExp;
                }
            }

            if (oS3 == 1) {
                for (LongType d = 0; d < headDim; ++d) oRow[d] = static_cast<T>(outAccPtr[d] / globalSumExp);
            } else {
                for (LongType d = 0; d < headDim; ++d) oRow[d * oS3] = static_cast<T>(outAccPtr[d] / globalSumExp);
            }
        }
    });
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
