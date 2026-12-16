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

//
// linear_attention_decode.cpp — Optimized CPU decode for linear attention.
//
// Single-token recurrence:
//   state_new = exp(-decay[h]) * state_old + k (x) v
//   output    = q @ state_new
//
// Query, key, value and output share one float storage T. The recurrent state S and the decay rates D
// are read and written in their own storage. The arithmetic runs in the DOUBLE_OR_FLOAT32 accumulator
// over T, S and D (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cuda/linear_attention_decode.cu
// takes. A state element is rounded to S once, when it is stored; the dot product with the query reads
// the accumulator value and the output is rounded to T once.
//
// Input:  [batch, 1, numHeads, headDimK/V]
// State:  [batch, numHeads, headDimV, headDimK] (in-place)
// Output: [batch, 1, numHeads, headDimV]
//

#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/linear_attention_decode.h>
#include <system/Environment.h>
#include <system/type_boilerplate.h>

#include <algorithm>
#include <cmath>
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

template <typename T, typename S, typename D>
static void linearAttentionDecodeCpuImpl_(NDArray* query,
                                          NDArray* key,
                                          NDArray* value,
                                          NDArray* decayRates,
                                          NDArray* state,
                                          NDArray* output) {
    using AccT = kernelspec::DoubleOrFloat32AccT<T, S, D>;

    const auto batch    = query->sizeAt(0);
    const auto numHeads = query->sizeAt(2);
    const auto headDimK = query->sizeAt(3);
    const auto headDimV = value->sizeAt(3);
    const LongType totalHeads = batch * numHeads;
    if (totalHeads <= 0) return;

    // Input strides: [batch, 1, numHeads, headDim]; the seqLen axis has length 1 and is never offset.
    const auto qS0 = query->strideAt(0), qS2 = query->strideAt(2), qS3 = query->strideAt(3);
    const auto kS0 = key->strideAt(0),   kS2 = key->strideAt(2),   kS3 = key->strideAt(3);
    const auto vS0 = value->strideAt(0), vS2 = value->strideAt(2), vS3 = value->strideAt(3);
    const auto oS0 = output->strideAt(0), oS2 = output->strideAt(2), oS3 = output->strideAt(3);

    // State strides: [batch, numHeads, headDimV, headDimK]
    const auto sS0 = state->strideAt(0), sS1 = state->strideAt(1), sS2 = state->strideAt(2), sS3 = state->strideAt(3);

    // Decay rates: [numHeads]
    const auto dS0 = decayRates->strideAt(0);

    const T* qBuf = query->bufferAsT<T>();
    const T* kBuf = key->bufferAsT<T>();
    const T* vBuf = value->bufferAsT<T>();
    T* oBuf = output->bufferAsT<T>();
    S* sBuf = state->bufferAsT<S>();
    const D* dBuf = decayRates->bufferAsT<D>();

    // Parallelize over batch * numHeads — each (b,h) pair is independent
    auto runRange = [&](LongType start, LongType stop) {
        thread_local std::vector<AccT> tlK;
        thread_local std::vector<AccT> tlQ;
        thread_local std::vector<AccT> tlV;
        if (tlK.size() < static_cast<size_t>(headDimK)) tlK.resize(static_cast<size_t>(headDimK));
        if (tlQ.size() < static_cast<size_t>(headDimK)) tlQ.resize(static_cast<size_t>(headDimK));
        if (tlV.size() < static_cast<size_t>(headDimV)) tlV.resize(static_cast<size_t>(headDimV));
        AccT* kPtr = tlK.data();
        AccT* qPtr = tlQ.data();
        AccT* vPtr = tlV.data();

        for (LongType idx = start; idx < stop; idx++) {
            const auto b = idx / numHeads;
            const auto h = idx % numHeads;
            const AccT decayScale = sd::math::sd_exp<AccT, AccT>(-static_cast<AccT>(dBuf[h * dS0]));

            const T* kHead = kBuf + b * kS0 + h * kS2;
            const T* qHead = qBuf + b * qS0 + h * qS2;
            const T* vHead = vBuf + b * vS0 + h * vS2;
            if (kS3 == 1 && qS3 == 1) {
                for (LongType dk = 0; dk < headDimK; dk++) {
                    kPtr[dk] = static_cast<AccT>(kHead[dk]);
                    qPtr[dk] = static_cast<AccT>(qHead[dk]);
                }
            } else {
                for (LongType dk = 0; dk < headDimK; dk++) {
                    kPtr[dk] = static_cast<AccT>(kHead[dk * kS3]);
                    qPtr[dk] = static_cast<AccT>(qHead[dk * qS3]);
                }
            }
            if (vS3 == 1) {
                for (LongType dv = 0; dv < headDimV; dv++) vPtr[dv] = static_cast<AccT>(vHead[dv]);
            } else {
                for (LongType dv = 0; dv < headDimV; dv++) vPtr[dv] = static_cast<AccT>(vHead[dv * vS3]);
            }

            S* sHead = sBuf + b * sS0 + h * sS1;
            T* oHead = oBuf + b * oS0 + h * oS2;
            if (sS3 == 1) {
                for (LongType dv = 0; dv < headDimV; dv++) {
                    const AccT vVal = vPtr[dv];
                    S* sRow = sHead + dv * sS2;
                    AccT sum = static_cast<AccT>(0);
                    PRAGMA_OMP_SIMD_ARGS(reduction(+ : sum))
                    for (LongType dk = 0; dk < headDimK; dk++) {
                        const AccT sNew = decayScale * static_cast<AccT>(sRow[dk]) + vVal * kPtr[dk];
                        sRow[dk] = static_cast<S>(sNew);
                        sum += qPtr[dk] * sNew;
                    }
                    oHead[dv * oS3] = static_cast<T>(sum);
                }
            } else {
                for (LongType dv = 0; dv < headDimV; dv++) {
                    const AccT vVal = vPtr[dv];
                    S* sRow = sHead + dv * sS2;
                    AccT sum = static_cast<AccT>(0);
                    PRAGMA_OMP_SIMD_ARGS(reduction(+ : sum))
                    for (LongType dk = 0; dk < headDimK; dk++) {
                        const AccT sNew = decayScale * static_cast<AccT>(sRow[dk * sS3]) + vVal * kPtr[dk];
                        sRow[dk * sS3] = static_cast<S>(sNew);
                        sum += qPtr[dk] * sNew;
                    }
                    oHead[dv * oS3] = static_cast<T>(sum);
                }
            }
        }
    };

    const LongType workOps = totalHeads * headDimK * headDimV;
    if (totalHeads == 1 || workOps < 4096) {
        runRange(0, totalHeads);
        return;
    }
    const LongType physMax = std::min<LongType>(
        16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
    const int nW = static_cast<int>(std::min<LongType>(totalHeads, std::min<LongType>(8, physMax)));
    if (nW >= 2) {
        struct SpinCtx {
            decltype(runRange)* fn;
            LongType total;
            int workers;
        } ctx{&runRange, totalHeads, nW};
        auto spinFn = +[](int taskId, void* raw) {
            auto* c = static_cast<SpinCtx*>(raw);
            const LongType s0 = (static_cast<LongType>(taskId) * c->total) / c->workers;
            const LongType s1 = (static_cast<LongType>(taskId + 1) * c->total) / c->workers;
            if (s0 < s1) (*c->fn)(s0, s1);
        };
        if (sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx)) return;
    }
    auto func = PRAGMA_THREADS_FOR { runRange(static_cast<LongType>(start), static_cast<LongType>(stop)); };
    samediff::Threads::parallel_tad(func, 0, totalHeads, 1, std::min<LongType>(totalHeads, physMax));
}

void linearAttentionDecode(LaunchContext* context,
                              NDArray* query,
                              NDArray* key,
                              NDArray* value,
                              NDArray* decayRates,
                              NDArray* state,
                              NDArray* output) {
    if (key->dataType() != query->dataType() || value->dataType() != query->dataType() ||
        output->dataType() != query->dataType()) {
        THROW_EXCEPTION("linearAttentionDecode (CPU): query, key, value and output must share one data type");
    }

    // the state is read-modify-write: it is in both lists (as in the CUDA helper)
    NDArray::preparePrimaryUse({output, state}, {query, key, value, decayRates, state});

    BUILD_TRIPLE_SELECTOR(query->dataType(), state->dataType(), decayRates->dataType(),
                          linearAttentionDecodeCpuImpl_,
                          (query, key, value, decayRates, state, output),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);

    NDArray::registerPrimaryUse({output, state}, {query, key, value, decayRates, state});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
