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
#include <system/Environment.h>
#include <system/op_boilerplate.h>
#include <system/selective_rendering.h>
#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

#if NOT_EXCLUDED(OP_moe_weighted_sum)

namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail

namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void moeWsRunSpinOrParallel_(sd::LongType numItems, sd::LongType workElems, Fn&& runRange) {
    if (numItems <= 0) return;
    const int maxMaster = std::max(1, static_cast<int>(sd::Environment::getInstance().maxMasterThreads()));
    if (numItems == 1 || workElems < 8192 || maxMaster <= 1) {
        runRange(0, numItems);
        return;
    }
    const bool useWide = workElems >= 65536;
    const int poolMax = useWide ? sd::detail::cpuWideSpinPoolMaxThreads() : 8;
    const int nW = static_cast<int>(std::min<sd::LongType>(
        numItems, std::min<sd::LongType>(maxMaster, std::min<int>(useWide ? 16 : 8, std::max(1, poolMax)))));
    if (nW >= 2) {
        using FnT = typename std::remove_reference<Fn>::type;
        struct SpinCtx {
            FnT* fn;
            sd::LongType total;
            int workers;
        } ctx{&runRange, numItems, nW};
        auto spinFn = +[](int taskId, void* raw) {
            auto* c = static_cast<SpinCtx*>(raw);
            const sd::LongType s0 = (static_cast<sd::LongType>(taskId) * c->total) / c->workers;
            const sd::LongType s1 = (static_cast<sd::LongType>(taskId + 1) * c->total) / c->workers;
            if (s0 < s1) (*c->fn)(s0, s1);
        };
        const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                                 : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
        if (ran) return;
    }
    auto func = PRAGMA_THREADS_FOR { runRange(static_cast<sd::LongType>(start), static_cast<sd::LongType>(stop)); };
    samediff::Threads::parallel_tad(func, 0, numItems, 1, std::min<sd::LongType>(numItems, maxMaster));
}
}  // namespace

// weights [T, topK], of data type W, as a contiguous AccT buffer.
template <typename W, typename AccT>
static void moeLoadWeights_(NDArray* weights, AccT* dst) {
    using WideW = typename simdOps::AggregateType<W>::type;

    const sd::LongType numTokens = weights->sizeAt(0);
    const sd::LongType topK      = weights->sizeAt(1);
    const sd::LongType wStrideT  = weights->strideAt(0);
    const sd::LongType wStrideK  = weights->strideAt(1);
    const W* wPtr = weights->bufferAsT<W>();

    if (wStrideK == 1 && wStrideT == topK) {
        const sd::LongType n = numTokens * topK;
        PRAGMA_OMP_SIMD
        for (sd::LongType i = 0; i < n; ++i) {
            dst[i] = static_cast<AccT>(static_cast<WideW>(wPtr[i]));
        }
        return;
    }
    for (sd::LongType t = 0; t < numTokens; t++) {
        const W* wRow = wPtr + t * wStrideT;
        AccT* dRow = dst + t * topK;
        for (sd::LongType k = 0; k < topK; k++) {
            dRow[k] = static_cast<AccT>(static_cast<WideW>(wRow[k * wStrideK]));
        }
    }
}

template <typename AccT>
static void moeLoadWeights(NDArray* weights, AccT* dst) {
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
    if (numTokens <= 0 || D <= 0) return;

    // Strides
    const sd::LongType eoStrideT    = expertOutputs->strideAt(0);
    const sd::LongType eoStrideK    = expertOutputs->strideAt(1);
    const sd::LongType eoStrideD    = expertOutputs->strideAt(2);

    const sd::LongType outStrideT   = output->strideAt(0);
    const sd::LongType outStrideD   = output->strideAt(1);

    const T* eoPtr  = expertOutputs->bufferAsT<T>();
    T*       outPtr = output->bufferAsT<T>();

    const sd::LongType wCount = numTokens * topK;
    AccT wStack[256];
    std::vector<AccT> wHeap;
    AccT* wPtr = wStack;
    if (wCount > 256) {
        wHeap.resize(static_cast<size_t>(wCount));
        wPtr = wHeap.data();
    }
    moeLoadWeights(weights, wPtr);

    const bool eoContigD = (eoStrideD == 1);
    const bool outContigD = (outStrideD == 1);
    const bool disjoint = (expertOutputs->dataBuffer() != output->dataBuffer());
    const bool directOut = std::is_same<T, AccT>::value && outContigD && disjoint;

    moeWsRunSpinOrParallel_(numTokens, numTokens * std::max<sd::LongType>(1, topK) * D, [&](sd::LongType start, sd::LongType stop) {
        std::vector<AccT> row;
        if (!directOut) row.resize(static_cast<size_t>(D));

        for (sd::LongType t = start; t < stop; ++t) {
            T* out_t = outPtr + t * outStrideT;
            AccT* accRow = directOut ? reinterpret_cast<AccT*>(out_t) : row.data();

            if (topK == 0) {
                std::memset(accRow, 0, static_cast<size_t>(D) * sizeof(AccT));
            } else {
                const AccT w0 = wPtr[t * topK];
                const T* eo0 = eoPtr + t * eoStrideT;
                if (eoContigD) {
                    PRAGMA_OMP_SIMD
                    for (sd::LongType d = 0; d < D; ++d) {
                        accRow[d] = w0 * static_cast<AccT>(eo0[d]);
                    }
                    for (sd::LongType k = 1; k < topK; ++k) {
                        const AccT wk = wPtr[t * topK + k];
                        const T* eo = eoPtr + t * eoStrideT + k * eoStrideK;
                        PRAGMA_OMP_SIMD
                        for (sd::LongType d = 0; d < D; ++d) {
                            accRow[d] += wk * static_cast<AccT>(eo[d]);
                        }
                    }
                } else {
                    for (sd::LongType d = 0; d < D; ++d) {
                        accRow[d] = w0 * static_cast<AccT>(eo0[d * eoStrideD]);
                    }
                    for (sd::LongType k = 1; k < topK; ++k) {
                        const AccT wk = wPtr[t * topK + k];
                        const T* eo = eoPtr + t * eoStrideT + k * eoStrideK;
                        for (sd::LongType d = 0; d < D; ++d) {
                            accRow[d] += wk * static_cast<AccT>(eo[d * eoStrideD]);
                        }
                    }
                }
            }

            if (!directOut) {
                if (outContigD) {
                    PRAGMA_OMP_SIMD
                    for (sd::LongType d = 0; d < D; ++d) {
                        out_t[d] = static_cast<T>(accRow[d]);
                    }
                } else {
                    for (sd::LongType d = 0; d < D; ++d) {
                        out_t[d * outStrideD] = static_cast<T>(accRow[d]);
                    }
                }
            }
        }
    });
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
    if (numTokens <= 0 || D <= 0) return;

    const sd::LongType eoStrideRow = expertOutputs->strideAt(0);
    const sd::LongType eoStrideD   = expertOutputs->strideAt(1);

    const sd::LongType riStrideRow = rowIndex->strideAt(0);
    const sd::LongType riStrideCol = rowIndex->strideAt(1);

    const sd::LongType outStrideT  = output->strideAt(0);
    const sd::LongType outStrideD  = output->strideAt(1);

    const T*    eoPtr  = expertOutputs->bufferAsT<T>();
    const IdxT* riPtr  = rowIndex->bufferAsT<IdxT>();
    T*          outPtr = output->bufferAsT<T>();

    const sd::LongType wCount = numTokens * topK;
    AccT wStack[256];
    std::vector<AccT> wHeap;
    AccT* wPtr = wStack;
    if (wCount > 256) {
        wHeap.resize(static_cast<size_t>(wCount));
        wPtr = wHeap.data();
    }
    moeLoadWeights(weights, wPtr);

    const bool eoContigD = (eoStrideD == 1);
    const bool outContigD = (outStrideD == 1);
    const bool disjoint = (expertOutputs->dataBuffer() != output->dataBuffer());
    const bool inPlaceAcc = std::is_same<T, AccT>::value && outContigD && disjoint;

    // Build per-token CSR buckets preserving exact ascending row order r = 0..totalRows-1.
    // This makes token accumulation 100% bit-exact with sequential scatter-add while running
    // in parallel across tokens without any [numTokens, D] widened staging buffer.
    if (numTokens >= 2 && totalRows * D >= 8192) {
        std::vector<sd::LongType> counts(static_cast<size_t>(numTokens) + 1, 0);
        for (sd::LongType r = 0; r < totalRows; ++r) {
            const sd::LongType token_idx = static_cast<sd::LongType>(riPtr[r * riStrideRow]);
            const sd::LongType k_idx     = static_cast<sd::LongType>(riPtr[r * riStrideRow + riStrideCol]);
            if (token_idx < 0 || token_idx >= numTokens || k_idx < 0 || k_idx >= topK) continue;
            ++counts[static_cast<size_t>(token_idx) + 1];
        }
        for (sd::LongType t = 1; t <= numTokens; ++t) {
            counts[static_cast<size_t>(t)] += counts[static_cast<size_t>(t - 1)];
        }
        const sd::LongType validTotal = counts[static_cast<size_t>(numTokens)];
        struct FlatEntry {
            sd::LongType row;
            AccT weight;
        };
        std::vector<FlatEntry> entries(static_cast<size_t>(validTotal));
        std::vector<sd::LongType> cursor(counts.begin(), counts.begin() + static_cast<size_t>(numTokens));
        for (sd::LongType r = 0; r < totalRows; ++r) {
            const sd::LongType token_idx = static_cast<sd::LongType>(riPtr[r * riStrideRow]);
            const sd::LongType k_idx     = static_cast<sd::LongType>(riPtr[r * riStrideRow + riStrideCol]);
            if (token_idx < 0 || token_idx >= numTokens || k_idx < 0 || k_idx >= topK) continue;
            const sd::LongType pos = cursor[static_cast<size_t>(token_idx)]++;
            entries[static_cast<size_t>(pos)] = FlatEntry{r, wPtr[token_idx * topK + k_idx]};
        }

        moeWsRunSpinOrParallel_(numTokens, std::max<sd::LongType>(validTotal, numTokens) * D,
                                [&](sd::LongType start, sd::LongType stop) {
            std::vector<AccT> rowBuf;
            if (!inPlaceAcc) rowBuf.resize(static_cast<size_t>(D));

            for (sd::LongType t = start; t < stop; ++t) {
                T* out_t = outPtr + t * outStrideT;
                AccT* accRow = inPlaceAcc ? reinterpret_cast<AccT*>(out_t) : rowBuf.data();
                const sd::LongType beg = counts[static_cast<size_t>(t)];
                const sd::LongType end = counts[static_cast<size_t>(t) + 1];
                if (beg == end) {
                    std::memset(accRow, 0, static_cast<size_t>(D) * sizeof(AccT));
                } else {
                    const FlatEntry& e0 = entries[static_cast<size_t>(beg)];
                    const T* eo0 = eoPtr + e0.row * eoStrideRow;
                    if (eoContigD) {
                        PRAGMA_OMP_SIMD
                        for (sd::LongType d = 0; d < D; ++d) {
                            accRow[d] = e0.weight * static_cast<AccT>(eo0[d]);
                        }
                        for (sd::LongType p = beg + 1; p < end; ++p) {
                            const FlatEntry& ep = entries[static_cast<size_t>(p)];
                            const T* eo_r = eoPtr + ep.row * eoStrideRow;
                            PRAGMA_OMP_SIMD
                            for (sd::LongType d = 0; d < D; ++d) {
                                accRow[d] += ep.weight * static_cast<AccT>(eo_r[d]);
                            }
                        }
                    } else {
                        for (sd::LongType d = 0; d < D; ++d) {
                            accRow[d] = e0.weight * static_cast<AccT>(eo0[d * eoStrideD]);
                        }
                        for (sd::LongType p = beg + 1; p < end; ++p) {
                            const FlatEntry& ep = entries[static_cast<size_t>(p)];
                            const T* eo_r = eoPtr + ep.row * eoStrideRow;
                            for (sd::LongType d = 0; d < D; ++d) {
                                accRow[d] += ep.weight * static_cast<AccT>(eo_r[d * eoStrideD]);
                            }
                        }
                    }
                }
                if (!inPlaceAcc) {
                    if (outContigD) {
                        PRAGMA_OMP_SIMD
                        for (sd::LongType d = 0; d < D; ++d) {
                            out_t[d] = static_cast<T>(accRow[d]);
                        }
                    } else {
                        for (sd::LongType d = 0; d < D; ++d) {
                            out_t[d * outStrideD] = static_cast<T>(accRow[d]);
                        }
                    }
                }
            }
        });
        return;
    }

    // Small-problem direct scan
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
        widened.assign(static_cast<size_t>(numTokens * D), static_cast<AccT>(0));
        acc        = widened.data();
        accStrideT = D;
        accStrideD = 1;
    }

    const bool accContigD = (accStrideD == 1);
    for (sd::LongType r = 0; r < totalRows; r++) {
        const sd::LongType token_idx = static_cast<sd::LongType>(riPtr[r * riStrideRow]);
        const sd::LongType k_idx     = static_cast<sd::LongType>(riPtr[r * riStrideRow + riStrideCol]);
        if (token_idx < 0 || token_idx >= numTokens || k_idx < 0 || k_idx >= topK) continue;

        const AccT wk   = wPtr[token_idx * topK + k_idx];
        const T*   eo_r = eoPtr + r * eoStrideRow;
        AccT*      row  = acc + token_idx * accStrideT;

        if (eoContigD && accContigD) {
            PRAGMA_OMP_SIMD
            for (sd::LongType d = 0; d < D; d++) {
                row[d] += wk * static_cast<AccT>(eo_r[d]);
            }
        } else {
            for (sd::LongType d = 0; d < D; d++) {
                row[d * accStrideD] += wk * static_cast<AccT>(eo_r[d * eoStrideD]);
            }
        }
    }

    if (!inPlace) {
        for (sd::LongType t = 0; t < numTokens; ++t) {
            const AccT* row = acc + t * accStrideT;
            T* out_t = outPtr + t * outStrideT;
            if (outContigD) {
                PRAGMA_OMP_SIMD
                for (sd::LongType d = 0; d < D; ++d) out_t[d] = static_cast<T>(row[d]);
            } else {
                for (sd::LongType d = 0; d < D; ++d) out_t[d * outStrideD] = static_cast<T>(row[d]);
            }
        }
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
