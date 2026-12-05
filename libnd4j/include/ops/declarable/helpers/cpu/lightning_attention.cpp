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
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

static constexpr LongType CHUNK_SIZE = 64;

// A [rows, cols] matrix inside `array`, starting `base` elements into its buffer with the given
// strides, copied to a contiguous AccT buffer. X is the array's own data type.
template <typename X, typename AccT>
static void loadMatrix_(NDArray* array, const LongType base, const LongType rows, const LongType cols,
                        const LongType rowStride, const LongType colStride, AccT* dst) {
    using WideX = typename simdOps::AggregateType<X>::type;
    const X* buf = array->bufferAsT<X>() + base;
    for (LongType i = 0; i < rows; ++i)
        for (LongType j = 0; j < cols; ++j)
            dst[i * cols + j] = static_cast<AccT>(static_cast<WideX>(buf[i * rowStride + j * colStride]));
}

// The reverse of loadMatrix_: a contiguous AccT buffer stored into `array` at its own data type.
template <typename X, typename AccT>
static void storeMatrix_(NDArray* array, const LongType base, const LongType rows, const LongType cols,
                         const LongType rowStride, const LongType colStride, const AccT* src) {
    using WideX = typename simdOps::AggregateType<X>::type;
    X* buf = array->bufferAsT<X>() + base;
    for (LongType i = 0; i < rows; ++i)
        for (LongType j = 0; j < cols; ++j)
            buf[i * rowStride + j * colStride] = static_cast<X>(static_cast<WideX>(src[i * cols + j]));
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

    // Offset of position `first` of one (batch, head) in a [B, L, H, D] array.
    const auto positionBase = [](NDArray* array, const LongType b, const LongType h, const LongType first) {
        return b * array->strideAt(0) + first * array->strideAt(1) + h * array->strideAt(2);
    };

    std::vector<AccT> decayPerHead(H);
    loadMatrix(decayRates, 0, 1, H, 0, decayRates->strideAt(0), decayPerHead.data());

    // Thread-local working buffers in AccT.
    // State working copy is [D, D] contiguous — separate from the NDArray.
    // Chunk buffers for Q, K, V and the output are [CHUNK_SIZE, D] contiguous.
    static thread_local std::vector<AccT> tl_state;
    static thread_local std::vector<AccT> tl_qc;
    static thread_local std::vector<AccT> tl_kc;
    static thread_local std::vector<AccT> tl_vc;
    static thread_local std::vector<AccT> tl_oc;
    static thread_local std::vector<AccT> tl_attn;

    auto func = PRAGMA_THREADS_FOR {
        if (static_cast<LongType>(tl_state.size()) < D * D)        tl_state.resize(D * D);
        if (static_cast<LongType>(tl_qc.size()) < CHUNK_SIZE * D)  tl_qc.resize(CHUNK_SIZE * D);
        if (static_cast<LongType>(tl_kc.size()) < CHUNK_SIZE * D)  tl_kc.resize(CHUNK_SIZE * D);
        if (static_cast<LongType>(tl_vc.size()) < CHUNK_SIZE * D)  tl_vc.resize(CHUNK_SIZE * D);
        if (static_cast<LongType>(tl_oc.size()) < CHUNK_SIZE * D)  tl_oc.resize(CHUNK_SIZE * D);
        if (static_cast<LongType>(tl_attn.size()) < CHUNK_SIZE * CHUNK_SIZE) tl_attn.resize(CHUNK_SIZE * CHUNK_SIZE);

        AccT* S  = tl_state.data();
        AccT* qc = tl_qc.data();
        AccT* kc = tl_kc.data();
        AccT* vc = tl_vc.data();
        AccT* oc = tl_oc.data();
        AccT* A  = tl_attn.data();

        for (auto bh = start; bh < stop; ++bh) {
            const LongType b = bh / H;
            const LongType h = bh % H;
            const AccT decay = decayPerHead[h];
            const LongType stateBase = b * state->strideAt(0) + h * state->strideAt(1);

            // Load initial state [D, D] into the working copy
            loadMatrix(state, stateBase, D, D, state->strideAt(2), state->strideAt(3), S);

            for (LongType chunk = 0; chunk < numChunks; ++chunk) {
                const auto cs = chunk * CHUNK_SIZE;
                const auto C = std::min(CHUNK_SIZE, L - cs);

                // Pre-load Q, K, V into contiguous working copies
                loadMatrix(query, positionBase(query, b, h, cs), C, D, query->strideAt(1), query->strideAt(3), qc);
                loadMatrix(key, positionBase(key, b, h, cs), C, D, key->strideAt(1), key->strideAt(3), kc);
                loadMatrix(value, positionBase(value, b, h, cs), C, D, value->strideAt(1), value->strideAt(3), vc);

                // === Per-position output: O = O_inter + O_intra ===
                for (LongType s = 0; s < C; ++s) {
                    const AccT* qRow = qc + s * D;
                    AccT* oRow = oc + s * D;
                    const AccT interDecay = sd::math::sd_exp<AccT, AccT>(-decay * static_cast<AccT>(s + 1));

                    // Intra-chunk scores: A[s2] = (Q[s,:] . K[s2,:]) * decay^(s-s2)
                    const LongType upper = isCausal ? (s + 1) : C;
                    for (LongType s2 = 0; s2 < upper; ++s2) {
                        const AccT* kRow = kc + s2 * D;
                        AccT dot = static_cast<AccT>(0);
                        PRAGMA_OMP_SIMD
                        for (LongType d = 0; d < D; ++d)
                            dot += qRow[d] * kRow[d];
                        A[s2] = dot * sd::math::sd_exp<AccT, AccT>(-decay * static_cast<AccT>(s - s2));
                    }

                    // Output[s, dv] = inter + intra
                    for (LongType dv = 0; dv < D; ++dv) {
                        // Inter: Q[s,:] @ S[:,dv] * decay^(s+1)
                        AccT inter = static_cast<AccT>(0);
                        PRAGMA_OMP_SIMD
                        for (LongType dk = 0; dk < D; ++dk)
                            inter += qRow[dk] * S[dk * D + dv];
                        inter *= interDecay;

                        // Intra: sum_s2 A[s2] * V[s2, dv]
                        AccT intra = static_cast<AccT>(0);
                        for (LongType s2 = 0; s2 < upper; ++s2)
                            intra += A[s2] * vc[s2 * D + dv];

                        oRow[dv] = inter + intra;
                    }
                }

                storeMatrix(output, positionBase(output, b, h, cs), C, D, output->strideAt(1), output->strideAt(3), oc);

                // === State update: S = decay^C * S + sum_s decay^(C-1-s) * k_s (x) v_s ===
                const AccT chunkDecay = sd::math::sd_exp<AccT, AccT>(-decay * static_cast<AccT>(C));

                PRAGMA_OMP_SIMD
                for (LongType i = 0; i < D * D; ++i)
                    S[i] *= chunkDecay;

                for (LongType s = 0; s < C; ++s) {
                    const AccT posDecay = sd::math::sd_exp<AccT, AccT>(-decay * static_cast<AccT>(C - 1 - s));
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
            storeMatrix(state, stateBase, D, D, state->strideAt(2), state->strideAt(3), S);
        }
    };

    samediff::Threads::parallel_tad(func, 0, B * H);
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
