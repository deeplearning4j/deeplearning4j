/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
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
// @author Eclipse Deeplearning4j
//

#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <ops/declarable/helpers/rwkv_wkv.h>
#include <system/Environment.h>
#include <system/type_boilerplate.h>

#include <algorithm>
#include <type_traits>
#include <vector>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void rwkvRunSpinOrParallel_(LongType totalHeads, LongType workOps, Fn&& fn) {
    if (totalHeads <= 1 || workOps <= 4096) {
        if (totalHeads > 0) fn(0, totalHeads);
        return;
    }
    const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
    const LongType physMax = std::min<LongType>(16, envMax);
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
        FnT* fn;
        LongType totalHeads;
        int numTasks;
    };
    auto spinFn = +[](int taskId, void* raw) {
        const auto* c = static_cast<const SpinCtx*>(raw);
        const LongType base = c->totalHeads / c->numTasks;
        const LongType rem = c->totalHeads % c->numTasks;
        const LongType st = taskId * base + (taskId < rem ? taskId : rem);
        const LongType en = st + base + (taskId < rem ? 1 : 0);
        if (st < en) (*c->fn)(st, en);
    };
    if (workOps <= 262144) {
        const int numTasks = static_cast<int>(std::min<LongType>({totalHeads, physMax, 8}));
        if (numTasks > 1) {
            SpinCtx ctx{&fn, totalHeads, numTasks};
            if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
        }
    } else {
        const int numTasks = static_cast<int>(std::min<LongType>(totalHeads, physMax));
        if (numTasks > 1) {
            SpinCtx ctx{&fn, totalHeads, numTasks};
            if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
        }
    }
    auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
    samediff::Threads::parallel_tad(work, 0, totalHeads, 1, std::min<LongType>(totalHeads, physMax));
}
}  // namespace

// Layout: sequence tensors [B, T, H, S] flat 'c'; tf [H, S]; state [B, H, S, S].
//
// The recurrence runs in the DOUBLE_OR_FLOAT32 accumulator over the storage T
// (kernelspec/AccumulatorPolicyTypes.h): the working state is carried across the timesteps in the
// accumulator (float for HALF and BFLOAT16), and every output element is rounded to T once, the
// final state when it is written to stateOut.
template <typename T>
static void rwkvWkv6_(NDArray* kA, NDArray* vA, NDArray* rA, NDArray* tfA, NDArray* tdA,
                      NDArray* stateA, NDArray* outA, NDArray* stateOutA) {
    using AccT = kernelspec::DoubleOrFloat32AccT<T>;
    const LongType B = kA->sizeAt(0), Tn = kA->sizeAt(1), H = kA->sizeAt(2), S = kA->sizeAt(3);
    const T* k = kA->bufferAsT<T>();
    const T* v = vA->bufferAsT<T>();
    const T* r = rA->bufferAsT<T>();
    const T* tf = tfA->bufferAsT<T>();
    const T* td = tdA->bufferAsT<T>();
    const T* state0 = stateA->bufferAsT<T>();
    T* out = outA->bufferAsT<T>();
    T* stateOut = stateOutA->bufferAsT<T>();

    const LongType totalHeads = B * H;
    rwkvRunSpinOrParallel_(totalHeads, totalHeads * Tn * S * S, [&](LongType start, LongType stop) {
        thread_local std::vector<AccT> tlSs;
        thread_local std::vector<AccT> tlVv;
        thread_local std::vector<AccT> tlY;
        const size_t ssLen = static_cast<size_t>(S * S);
        if (tlSs.size() < ssLen) tlSs.resize(ssLen);
        if (tlVv.size() < static_cast<size_t>(S)) tlVv.resize(static_cast<size_t>(S));
        if (tlY.size() < static_cast<size_t>(S)) tlY.resize(static_cast<size_t>(S));
        AccT* ssPtr = tlSs.data();
        AccT* vvPtr = tlVv.data();
        AccT* yPtr = tlY.data();

        for (LongType bh = start; bh < stop; bh++) {
            const LongType b = bh / H, h = bh % H;
            const T* s0Head = state0 + (b * H + h) * S * S;
            for (LongType i = 0; i < S * S; i++) ssPtr[i] = static_cast<AccT>(s0Head[i]);

            const T* tfHead = tf + h * S;
            for (LongType t = 0; t < Tn; t++) {
                const LongType base = ((b * Tn + t) * H + h) * S;
                for (LongType j = 0; j < S; j++) {
                    vvPtr[j] = static_cast<AccT>(v[base + j]);
                    yPtr[j] = static_cast<AccT>(0);
                }
                for (LongType i = 0; i < S; i++) {
                    const AccT ki = static_cast<AccT>(k[base + i]), ri = static_cast<AccT>(r[base + i]);
                    const AccT tfi = static_cast<AccT>(tfHead[i]), tdi = static_cast<AccT>(td[base + i]);
                    AccT* ssRow = ssPtr + i * S;
                    PRAGMA_OMP_SIMD
                    for (LongType j = 0; j < S; j++) {
                        const AccT kv = ki * vvPtr[j];
                        const AccT sPrev = ssRow[j];
                        yPtr[j] += ri * (tfi * kv + sPrev);
                        ssRow[j] = tdi * sPrev + kv;
                    }
                }
                for (LongType j = 0; j < S; j++) out[base + j] = static_cast<T>(yPtr[j]);
            }

            // Final state, after the whole sequence, into stateOut.
            T* sOutHead = stateOut + (b * H + h) * S * S;
            for (LongType i = 0; i < S * S; i++) sOutHead[i] = static_cast<T>(ssPtr[i]);
        }
    });
}

template <typename T>
static void rwkvWkv7_(NDArray* rA, NDArray* wA, NDArray* kA, NDArray* vA, NDArray* aA,
                      NDArray* bA, NDArray* stateA, NDArray* outA, NDArray* stateOutA) {
    using AccT = kernelspec::DoubleOrFloat32AccT<T>;
    const LongType B = kA->sizeAt(0), Tn = kA->sizeAt(1), H = kA->sizeAt(2), S = kA->sizeAt(3);
    const T* r = rA->bufferAsT<T>();
    const T* w = wA->bufferAsT<T>();
    const T* k = kA->bufferAsT<T>();
    const T* v = vA->bufferAsT<T>();
    const T* a = aA->bufferAsT<T>();
    const T* bb = bA->bufferAsT<T>();
    const T* state0 = stateA->bufferAsT<T>();
    T* out = outA->bufferAsT<T>();
    T* stateOut = stateOutA->bufferAsT<T>();

    const LongType totalHeads = B * H;
    rwkvRunSpinOrParallel_(totalHeads, totalHeads * Tn * S * S, [&](LongType start, LongType stop) {
        thread_local std::vector<AccT> tlSs;
        thread_local std::vector<AccT> tlVv;
        thread_local std::vector<AccT> tlSa;
        thread_local std::vector<AccT> tlY;
        const size_t ssLen = static_cast<size_t>(S * S);
        if (tlSs.size() < ssLen) tlSs.resize(ssLen);
        if (tlVv.size() < static_cast<size_t>(S)) tlVv.resize(static_cast<size_t>(S));
        if (tlSa.size() < static_cast<size_t>(S)) tlSa.resize(static_cast<size_t>(S));
        if (tlY.size() < static_cast<size_t>(S)) tlY.resize(static_cast<size_t>(S));
        AccT* ssPtr = tlSs.data();
        AccT* vvPtr = tlVv.data();
        AccT* saPtr = tlSa.data();
        AccT* yPtr = tlY.data();

        for (LongType bh = start; bh < stop; bh++) {
            const LongType b = bh / H, h = bh % H;
            const T* s0Head = state0 + (b * H + h) * S * S;
            for (LongType i = 0; i < S * S; i++) ssPtr[i] = static_cast<AccT>(s0Head[i]);

            for (LongType t = 0; t < Tn; t++) {
                const LongType base = ((b * Tn + t) * H + h) * S;
                for (LongType j = 0; j < S; j++) {
                    vvPtr[j] = static_cast<AccT>(v[base + j]);
                    saPtr[j] = static_cast<AccT>(0);
                    yPtr[j] = static_cast<AccT>(0);
                }
                // sa[j] = sum_i a[i]*state[i,j]
                for (LongType i = 0; i < S; i++) {
                    const AccT ai = static_cast<AccT>(a[base + i]);
                    const AccT* ssRow = ssPtr + i * S;
                    PRAGMA_OMP_SIMD
                    for (LongType j = 0; j < S; j++) saPtr[j] += ai * ssRow[j];
                }
                // state update + output from the updated state
                for (LongType i = 0; i < S; i++) {
                    const AccT ki = static_cast<AccT>(k[base + i]), wi = static_cast<AccT>(w[base + i]);
                    const AccT bi = static_cast<AccT>(bb[base + i]), ri = static_cast<AccT>(r[base + i]);
                    AccT* ssRow = ssPtr + i * S;
                    PRAGMA_OMP_SIMD
                    for (LongType j = 0; j < S; j++) {
                        const AccT sNext = wi * ssRow[j] + ki * vvPtr[j] + bi * saPtr[j];
                        ssRow[j] = sNext;
                        yPtr[j] += ri * sNext;
                    }
                }
                for (LongType j = 0; j < S; j++) out[base + j] = static_cast<T>(yPtr[j]);
            }

            // Final state, after the whole sequence, into stateOut.
            T* sOutHead = stateOut + (b * H + h) * S * S;
            for (LongType i = 0; i < S * S; i++) sOutHead[i] = static_cast<T>(ssPtr[i]);
        }
    });
}

void rwkvWkv6(LaunchContext* context, NDArray* k, NDArray* v, NDArray* r, NDArray* tf, NDArray* td,
              NDArray* state, NDArray* output, NDArray* stateOut) {
    BUILD_SINGLE_SELECTOR(k->dataType(), rwkvWkv6_, (k, v, r, tf, td, state, output, stateOut), SD_FLOAT_TYPES);
}

void rwkvWkv7(LaunchContext* context, NDArray* r, NDArray* w, NDArray* k, NDArray* v, NDArray* a,
              NDArray* b, NDArray* state, NDArray* output, NDArray* stateOut) {
    BUILD_SINGLE_SELECTOR(k->dataType(), rwkvWkv7_, (r, w, k, v, a, b, state, output, stateOut), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
