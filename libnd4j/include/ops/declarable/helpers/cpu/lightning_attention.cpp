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
// lightning_attention.cpp — Optimized CPU implementation of Lightning Attention.
//
// O(n) linear attention with per-head exponential decay via intra/inter-chunk
// decomposition. Every array is read and written at its own data type. The
// arithmetic runs on contiguous working copies in the accumulation type:
// double when query, key, value, state or output is double, float otherwise.
// Thread-local buffers, SIMD inner loops.
//

#include <ops/declarable/helpers/lightning_attention.h>
#include <execution/Threads.h>
#include <math/templatemath.h>
#include <ops/ops.h>
#include <system/Environment.h>
#include <algorithm>
#include <cmath>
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
static void lightningRunSpinOrParallel_(LongType totalTasks, LongType totalWork, Fn&& fn) {
    if (totalTasks <= 0) return;
    const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
    const int physMax = std::min(16, envMax);
    if (totalTasks <= 1 || physMax <= 1 || totalWork < 8192) {
        fn(0, totalTasks);
        return;
    }
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
        FnT* fn;
        LongType total;
        int workers;
    };
    auto spinFn = +[](int tid, void* raw) {
        const auto* c = static_cast<const SpinCtx*>(raw);
        const LongType base = c->total / c->workers;
        const LongType rem = c->total % c->workers;
        const LongType s = tid * base + (tid < rem ? tid : rem);
        const LongType e = s + base + (tid < rem ? 1 : 0);
        if (s < e) (*c->fn)(s, e);
    };
    if (totalWork < 262144) {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<LongType>(
            {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 8192)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, totalTasks, workers};
            if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
        }
    } else {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<LongType>(
            {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 32768)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, totalTasks, workers};
            if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
        }
    }
    auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
    samediff::Threads::parallel_tad(work, 0, totalTasks, 1, std::min<LongType>(totalTasks, physMax));
}
}  // namespace

static constexpr LongType CHUNK_SIZE = 64;

// A [rows, cols] matrix inside `array`, starting `base` elements into its buffer with the given
// strides, copied to a contiguous AccT buffer. X is the array's own data type.
template <typename X, typename AccT>
static void loadMatrix_(NDArray* array, const LongType base, const LongType rows, const LongType cols,
                        const LongType rowStride, const LongType colStride, AccT* dst) {
    const X* buf = array->bufferAsT<X>() + base;
    if constexpr (std::is_same<X, AccT>::value) {
        if (colStride == 1) {
            for (LongType i = 0; i < rows; ++i)
                std::memcpy(dst + i * cols, buf + i * rowStride, static_cast<size_t>(cols) * sizeof(AccT));
            return;
        }
    }
    using WideX = typename simdOps::AggregateType<X>::type;
    if (colStride == 1) {
        for (LongType i = 0; i < rows; ++i) {
            const X* srcRow = buf + i * rowStride;
            AccT* dstRow = dst + i * cols;
            for (LongType j = 0; j < cols; ++j)
                dstRow[j] = static_cast<AccT>(static_cast<WideX>(srcRow[j]));
        }
    } else {
        for (LongType i = 0; i < rows; ++i)
            for (LongType j = 0; j < cols; ++j)
                dst[i * cols + j] = static_cast<AccT>(static_cast<WideX>(buf[i * rowStride + j * colStride]));
    }
}

// The reverse of loadMatrix_: a contiguous AccT buffer stored into `array` at its own data type.
template <typename X, typename AccT>
static void storeMatrix_(NDArray* array, const LongType base, const LongType rows, const LongType cols,
                         const LongType rowStride, const LongType colStride, const AccT* src) {
    X* buf = array->bufferAsT<X>() + base;
    if constexpr (std::is_same<X, AccT>::value) {
        if (colStride == 1) {
            for (LongType i = 0; i < rows; ++i)
                std::memcpy(buf + i * rowStride, src + i * cols, static_cast<size_t>(cols) * sizeof(AccT));
            return;
        }
    }
    using WideX = typename simdOps::AggregateType<X>::type;
    if (colStride == 1) {
        for (LongType i = 0; i < rows; ++i) {
            X* dstRow = buf + i * rowStride;
            const AccT* srcRow = src + i * cols;
            for (LongType j = 0; j < cols; ++j)
                dstRow[j] = static_cast<X>(static_cast<WideX>(srcRow[j]));
        }
    } else {
        for (LongType i = 0; i < rows; ++i)
            for (LongType j = 0; j < cols; ++j)
                buf[i * rowStride + j * colStride] = static_cast<X>(static_cast<WideX>(src[i * cols + j]));
    }
}

template <typename AccT>
static void loadMatrix(NDArray* array, const LongType base, const LongType rows, const LongType cols,
                       const LongType rowStride, const LongType colStride, AccT* dst) {
    BUILD_SINGLE_SELECTOR(array->dataType(), loadMatrix_, (array, base, rows, cols, rowStride, colStride, dst),
                          SD_FLOAT_TYPES);
}

template <typename AccT>
static void storeMatrix(NDArray* array, const LongType base, const LongType rows, const LongType cols,
                        const LongType rowStride, const LongType colStride, const AccT* src) {
    BUILD_SINGLE_SELECTOR(array->dataType(), storeMatrix_, (array, base, rows, cols, rowStride, colStride, src),
                          SD_FLOAT_TYPES);
}

template <typename AccT>
static void lightningAttentionCpuImpl_(NDArray* query,
                                       NDArray* key,
                                       NDArray* value,
                                       NDArray* decayRates,
                                       NDArray* state,
                                       NDArray* output,
                                       const bool isCausal) {
    const auto B = query->sizeAt(0);
    const auto L = query->sizeAt(1);
    const auto H = query->sizeAt(2);
    const auto D = query->sizeAt(3);

    const auto numChunks = (L + CHUNK_SIZE - 1) / CHUNK_SIZE;

    const LongType qS0 = query->strideAt(0), qS1 = query->strideAt(1), qS2 = query->strideAt(2), qS3 = query->strideAt(3);
    const LongType kS0 = key->strideAt(0), kS1 = key->strideAt(1), kS2 = key->strideAt(2), kS3 = key->strideAt(3);
    const LongType vS0 = value->strideAt(0), vS1 = value->strideAt(1), vS2 = value->strideAt(2), vS3 = value->strideAt(3);
    const LongType oS0 = output->strideAt(0), oS1 = output->strideAt(1), oS2 = output->strideAt(2), oS3 = output->strideAt(3);
    const LongType sS0 = state->strideAt(0), sS1 = state->strideAt(1), sS2 = state->strideAt(2), sS3 = state->strideAt(3);

    std::vector<AccT> decayPerHead(H);
    loadMatrix(decayRates, 0, 1, H, 0, decayRates->strideAt(0), decayPerHead.data());
    const AccT* decayPtr = decayPerHead.data();

    const LongType totalBH = B * H;
    const LongType totalWork = totalBH * std::max<LongType>(1, L) * D * (D + CHUNK_SIZE);

    lightningRunSpinOrParallel_(totalBH, totalWork, [=](LongType start, LongType stop) {
        // Worker-local contiguous scratch buffers in AccT.
        static thread_local std::vector<AccT> tl_state;
        static thread_local std::vector<AccT> tl_qc;
        static thread_local std::vector<AccT> tl_kc;
        static thread_local std::vector<AccT> tl_vc;
        static thread_local std::vector<AccT> tl_oc;
        static thread_local std::vector<AccT> tl_attn;
        static thread_local std::vector<AccT> tl_inter;
        static thread_local std::vector<AccT> tl_intra;

        if (static_cast<LongType>(tl_state.size()) < D * D)        tl_state.resize(static_cast<size_t>(D * D));
        if (static_cast<LongType>(tl_qc.size()) < CHUNK_SIZE * D)  tl_qc.resize(static_cast<size_t>(CHUNK_SIZE * D));
        if (static_cast<LongType>(tl_kc.size()) < CHUNK_SIZE * D)  tl_kc.resize(static_cast<size_t>(CHUNK_SIZE * D));
        if (static_cast<LongType>(tl_vc.size()) < CHUNK_SIZE * D)  tl_vc.resize(static_cast<size_t>(CHUNK_SIZE * D));
        if (static_cast<LongType>(tl_oc.size()) < CHUNK_SIZE * D)  tl_oc.resize(static_cast<size_t>(CHUNK_SIZE * D));
        if (static_cast<LongType>(tl_attn.size()) < CHUNK_SIZE)    tl_attn.resize(static_cast<size_t>(CHUNK_SIZE));
        if (static_cast<LongType>(tl_inter.size()) < D)            tl_inter.resize(static_cast<size_t>(D));
        if (static_cast<LongType>(tl_intra.size()) < D)            tl_intra.resize(static_cast<size_t>(D));

        AccT* S        = tl_state.data();
        AccT* qc       = tl_qc.data();
        AccT* kc       = tl_kc.data();
        AccT* vc       = tl_vc.data();
        AccT* oc       = tl_oc.data();
        AccT* A        = tl_attn.data();
        AccT* interBuf = tl_inter.data();
        AccT* intraBuf = tl_intra.data();

        AccT decayPos[CHUNK_SIZE + 1];
        AccT decayNeg[CHUNK_SIZE];

        for (LongType bh = start; bh < stop; ++bh) {
            const LongType b = bh / H;
            const LongType h = bh % H;
            const AccT decay = decayPtr[h];
            const LongType stateBase = b * sS0 + h * sS1;
            const LongType qBH = b * qS0 + h * qS2;
            const LongType kBH = b * kS0 + h * kS2;
            const LongType vBH = b * vS0 + h * vS2;
            const LongType oBH = b * oS0 + h * oS2;

            // Precompute exact per-head chunk decay exponentials once (0-ULP identical to per-pair sd_exp).
            for (LongType k = 0; k <= CHUNK_SIZE; ++k) {
                decayPos[k] = sd::math::sd_exp<AccT, AccT>(-decay * static_cast<AccT>(k));
            }
            if (!isCausal) {
                decayNeg[0] = decayPos[0];
                for (LongType k = 1; k < CHUNK_SIZE; ++k) {
                    decayNeg[k] = sd::math::sd_exp<AccT, AccT>(-decay * static_cast<AccT>(-k));
                }
            }

            // Load initial state [D, D] into the working copy
            loadMatrix(state, stateBase, D, D, sS2, sS3, S);

            for (LongType chunk = 0; chunk < numChunks; ++chunk) {
                const LongType cs = chunk * CHUNK_SIZE;
                const LongType C = std::min(CHUNK_SIZE, L - cs);

                // Pre-load Q, K, V into contiguous working copies
                loadMatrix(query, qBH + cs * qS1, C, D, qS1, qS3, qc);
                loadMatrix(key, kBH + cs * kS1, C, D, kS1, kS3, kc);
                loadMatrix(value, vBH + cs * vS1, C, D, vS1, vS3, vc);

                // === Per-position output: O = O_inter + O_intra ===
                for (LongType s = 0; s < C; ++s) {
                    const AccT* qRow = qc + s * D;
                    AccT* oRow = oc + s * D;
                    const AccT interDecay = decayPos[s + 1];

                    // Intra-chunk scores: A[s2] = (Q[s,:] . K[s2,:]) * decay^(s-s2)
                    const LongType upper = isCausal ? (s + 1) : C;
                    for (LongType s2 = 0; s2 < upper; ++s2) {
                        const AccT* kRow = kc + s2 * D;
                        AccT dot = static_cast<AccT>(0);
                        PRAGMA_OMP_SIMD
                        for (LongType d = 0; d < D; ++d)
                            dot += qRow[d] * kRow[d];
                        const AccT dExp = (s >= s2) ? decayPos[s - s2] : decayNeg[s2 - s];
                        A[s2] = dot * dExp;
                    }

                    // Inter: interBuf[dv] = sum_dk qRow[dk] * S[dk, dv] (unit-stride SIMD over dv, exact dk order)
                    std::fill_n(interBuf, D, static_cast<AccT>(0));
                    for (LongType dk = 0; dk < D; ++dk) {
                        const AccT qVal = qRow[dk];
                        const AccT* sRow = S + dk * D;
                        PRAGMA_OMP_SIMD
                        for (LongType dv = 0; dv < D; ++dv)
                            interBuf[dv] += qVal * sRow[dv];
                    }

                    // Intra: intraBuf[dv] = sum_s2 A[s2] * V[s2, dv] (unit-stride SIMD over dv, exact s2 order)
                    std::fill_n(intraBuf, D, static_cast<AccT>(0));
                    for (LongType s2 = 0; s2 < upper; ++s2) {
                        const AccT aVal = A[s2];
                        const AccT* vRow = vc + s2 * D;
                        PRAGMA_OMP_SIMD
                        for (LongType dv = 0; dv < D; ++dv)
                            intraBuf[dv] += aVal * vRow[dv];
                    }

                    PRAGMA_OMP_SIMD
                    for (LongType dv = 0; dv < D; ++dv) {
                        oRow[dv] = interBuf[dv] * interDecay + intraBuf[dv];
                    }
                }

                storeMatrix(output, oBH + cs * oS1, C, D, oS1, oS3, oc);

                // === State update: S = decay^C * S + sum_s decay^(C-1-s) * k_s (x) v_s ===
                const AccT chunkDecay = decayPos[C];

                PRAGMA_OMP_SIMD
                for (LongType i = 0; i < D * D; ++i)
                    S[i] *= chunkDecay;

                for (LongType s = 0; s < C; ++s) {
                    const AccT posDecay = decayPos[C - 1 - s];
                    const AccT* kRow = kc + s * D;
                    const AccT* vRow = vc + s * D;
                    for (LongType dk = 0; dk < D; ++dk) {
                        const AccT kVal = kRow[dk] * posDecay;
                        AccT* sRow = S + dk * D;
                        PRAGMA_OMP_SIMD
                        for (LongType dv = 0; dv < D; ++dv)
                            sRow[dv] += kVal * vRow[dv];
                    }
                }
            }

            // Write the working state back at the state's own data type
            storeMatrix(state, stateBase, D, D, sS2, sS3, S);
        }
    });
}

void lightningAttention(LaunchContext* context,
                           NDArray* query,
                           NDArray* key,
                           NDArray* value,
                           NDArray* decayRates,
                           NDArray* state,
                           NDArray* output,
                           bool isCausal) {
    NDArray::preparePrimaryUse({output, state}, {query, key, value, decayRates});

    const bool wide = query->dataType() == DataType::DOUBLE || key->dataType() == DataType::DOUBLE ||
                      value->dataType() == DataType::DOUBLE || state->dataType() == DataType::DOUBLE ||
                      output->dataType() == DataType::DOUBLE;
    if (wide)
        lightningAttentionCpuImpl_<double>(query, key, value, decayRates, state, output, isCausal);
    else
        lightningAttentionCpuImpl_<float>(query, key, value, decayRates, state, output, isCausal);

    NDArray::registerPrimaryUse({output, state}, {query, key, value, decayRates});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
