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
// CPU implementation of moe_weighted_sum helpers.
//
// T is the data type of expertOutputs and of the output. The weights are read at
// their own data type. Products and sums run in AccT = AggregateType<T> (double
// for double, float for the half-width types) and are cast to T once, at the store.
//
// Flat layout: a row whose {token, k} entry lies outside [0, numTokens) x [0, topK) -- negative padding,
// or a corrupt route table -- selects no weight and no accumulator row, so it contributes nothing. This is
// the accumulate-by-index contract of ADR 0128 (gather_bp, csr_edge_gather_bp) and matches the CUDA kernel,
// which cannot raise an error from the device.
//

#include <execution/Threads.h>
#include <ops/declarable/helpers/moe_weighted_sum.h>
#include <ops/ops.h>
#include <system/op_boilerplate.h>
#include <system/selective_rendering.h>
#include <algorithm>
#include <type_traits>
#include <vector>

#if NOT_EXCLUDED(OP_moe_weighted_sum)

namespace sd {
namespace ops {
namespace helpers {

// weights [T, topK], of data type W, as a contiguous AccT buffer.
template <typename W, typename AccT>
static void moeLoadWeights_(NDArray* weights, std::vector<AccT>& dst) {
    using WideW = typename simdOps::AggregateType<W>::type;

    const sd::LongType numTokens = weights->sizeAt(0);
    const sd::LongType topK      = weights->sizeAt(1);
    const sd::LongType wStrideT  = weights->strideAt(0);
    const sd::LongType wStrideK  = weights->strideAt(1);
    const W* wPtr = weights->bufferAsT<W>();

    for (sd::LongType t = 0; t < numTokens; t++) {
        for (sd::LongType k = 0; k < topK; k++) {
            dst[t * topK + k] = static_cast<AccT>(static_cast<WideW>(wPtr[t * wStrideT + k * wStrideK]));
        }
    }
}

template <typename AccT>
static void moeLoadWeights(NDArray* weights, std::vector<AccT>& dst) {
    dst.resize(weights->sizeAt(0) * weights->sizeAt(1));
    BUILD_SINGLE_SELECTOR(weights->dataType(), moeLoadWeights_, (weights, dst), SD_FLOAT_TYPES);
}

// ─────────────────────────────────────────────────────────────────────────────
// Dense layout  [T, topK, D]
// ─────────────────────────────────────────────────────────────────────────────

template <typename T>
static void moeWeightedSumDense_(sd::LaunchContext* context,
                                  NDArray* expertOutputs,
                                  NDArray* weights,
                                  NDArray*       output) {
    // expertOutputs: [T, topK, D]
    // weights:       [T, topK]
    // output:        [T, D]
    using AccT = typename simdOps::AggregateType<T>::type;

    const sd::LongType numTokens = expertOutputs->sizeAt(0);
    const sd::LongType topK      = expertOutputs->sizeAt(1);
    const sd::LongType D         = expertOutputs->sizeAt(2);

    // Strides
    const sd::LongType eoStrideT    = expertOutputs->strideAt(0);
    const sd::LongType eoStrideK    = expertOutputs->strideAt(1);
    const sd::LongType eoStrideD    = expertOutputs->strideAt(2);

    const sd::LongType outStrideT   = output->strideAt(0);
    const sd::LongType outStrideD   = output->strideAt(1);

    const T* eoPtr  = expertOutputs->bufferAsT<T>();
    T*       outPtr = output->bufferAsT<T>();

    std::vector<AccT> w;
    moeLoadWeights(weights, w);

    // Parallel over T tokens; each token's row accumulates its topK experts in AccT
    auto func = [&](uint64_t thread_id, int64_t start, int64_t stop, int64_t inc) {
        std::vector<AccT> row(D);

        for (sd::LongType t = start; t < stop; t += inc) {
            std::fill(row.begin(), row.end(), static_cast<AccT>(0));

            for (sd::LongType k = 0; k < topK; k++) {
                const AccT wk = w[t * topK + k];
                const T* eo   = eoPtr + t * eoStrideT + k * eoStrideK;

                for (sd::LongType d = 0; d < D; d++) {
                    row[d] += wk * static_cast<AccT>(eo[d * eoStrideD]);
                }
            }

            T* out_t = outPtr + t * outStrideT;
            for (sd::LongType d = 0; d < D; d++) {
                out_t[d * outStrideD] = static_cast<T>(row[d]);
            }
        }
    };

    samediff::Threads::parallel_for(func, 0, numTokens, 1);
}

void moeWeightedSumDense(sd::LaunchContext* context,
                          NDArray* expertOutputs,
                          NDArray* weights,
                          NDArray*       output) {
    BUILD_SINGLE_SELECTOR(expertOutputs->dataType(), moeWeightedSumDense_,
                          (context, expertOutputs, weights, output),
                          SD_FLOAT_TYPES);
}

// ─────────────────────────────────────────────────────────────────────────────
// Sorted-flat layout  [totalRows, D]
// ─────────────────────────────────────────────────────────────────────────────

// INT index type dispatch helper — the row-index can be INT32 or INT64.
template <typename T, typename IdxT>
static void moeWeightedSumFlat_(sd::LaunchContext* context,
                                 NDArray* expertOutputs,
                                 NDArray* weights,
                                 NDArray* rowIndex,
                                 NDArray*       output) {
    // expertOutputs: [totalRows, D]
    // weights:       [T, topK]
    // rowIndex:      [totalRows, 2]  — {token_idx, k_idx} per row
    // output:        [T, D]
    using AccT = typename simdOps::AggregateType<T>::type;

    const sd::LongType totalRows = expertOutputs->sizeAt(0);
    const sd::LongType D         = expertOutputs->sizeAt(1);
    const sd::LongType numTokens = output->sizeAt(0);
    const sd::LongType topK      = weights->sizeAt(1);

    const sd::LongType eoStrideRow = expertOutputs->strideAt(0);
    const sd::LongType eoStrideD   = expertOutputs->strideAt(1);

    const sd::LongType riStrideRow = rowIndex->strideAt(0);
    const sd::LongType riStrideCol = rowIndex->strideAt(1);

    const sd::LongType outStrideT  = output->strideAt(0);
    const sd::LongType outStrideD  = output->strideAt(1);

    const T*    eoPtr  = expertOutputs->bufferAsT<T>();
    const IdxT* riPtr  = rowIndex->bufferAsT<IdxT>();
    T*          outPtr = output->bufferAsT<T>();

    std::vector<AccT> w;
    moeLoadWeights(weights, w);

    // The rows of one token are not adjacent, so every token needs its accumulator for the
    // whole scan. Where T is its own accumulation type the output rows are the accumulators;
    // otherwise the sums are kept in a [T, D] AccT buffer and stored once at the end.
    const bool inPlace = std::is_same<T, AccT>::value;
    std::vector<AccT> widened;
    AccT*        acc;
    sd::LongType accStrideT;
    sd::LongType accStrideD;
    if (inPlace) {
        output->nullify();
        acc        = reinterpret_cast<AccT*>(outPtr);
        accStrideT = outStrideT;
        accStrideD = outStrideD;
    } else {
        widened.assign(numTokens * D, static_cast<AccT>(0));
        acc        = widened.data();
        accStrideT = D;
        accStrideD = 1;
    }

    // Sequential scatter-add over rows.  For the typical MoE sizes (T=1024,
    // topK=8, D=4096) the working set fits in L3 and the sequential scan is
    // competitive with a sorted approach.
    for (sd::LongType r = 0; r < totalRows; r++) {
        const sd::LongType token_idx = static_cast<sd::LongType>(riPtr[r * riStrideRow]);
        const sd::LongType k_idx     = static_cast<sd::LongType>(riPtr[r * riStrideRow + riStrideCol]);

        // An entry outside the weights addresses neither a weight nor an accumulator row: skip the row.
        if (token_idx < 0 || token_idx >= numTokens || k_idx < 0 || k_idx >= topK) continue;

        const AccT wk   = w[token_idx * topK + k_idx];
        const T*   eo_r = eoPtr + r * eoStrideRow;
        AccT*      row  = acc + token_idx * accStrideT;

        for (sd::LongType d = 0; d < D; d++) {
            row[d * accStrideD] += wk * static_cast<AccT>(eo_r[d * eoStrideD]);
        }
    }

    if (!inPlace) {
        auto store = [&](uint64_t thread_id, int64_t start, int64_t stop, int64_t inc) {
            for (sd::LongType t = start; t < stop; t += inc) {
                const AccT* row = acc + t * accStrideT;
                T* out_t = outPtr + t * outStrideT;
                for (sd::LongType d = 0; d < D; d++) {
                    out_t[d * outStrideD] = static_cast<T>(row[d]);
                }
            }
        };

        samediff::Threads::parallel_for(store, 0, numTokens, 1);
    }
}

// Outer dispatch: choose index type then element type
template <typename T>
static void moeWeightedSumFlatDispatchIdx_(sd::LaunchContext* context,
                                            NDArray* expertOutputs,
                                            NDArray* weights,
                                            NDArray* rowIndex,
                                            NDArray*       output) {
    if (rowIndex->dataType() == sd::DataType::INT64) {
        moeWeightedSumFlat_<T, sd::LongType>(context, expertOutputs, weights, rowIndex, output);
    } else {
        // INT32
        moeWeightedSumFlat_<T, int>(context, expertOutputs, weights, rowIndex, output);
    }
}

void moeWeightedSumFlat(sd::LaunchContext* context,
                         NDArray* expertOutputs,
                         NDArray* weights,
                         NDArray* rowIndex,
                         NDArray*       output) {
    BUILD_SINGLE_SELECTOR(expertOutputs->dataType(), moeWeightedSumFlatDispatchIdx_,
                          (context, expertOutputs, weights, rowIndex, output),
                          SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_moe_weighted_sum)
