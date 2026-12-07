/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// CPU implementation of graph_disjoint_union helpers.
//
// Forward:
//   - Concatenate K node-feature matrices along axis 0 → X_combined [sumN, F]
//   - Concatenate K edge-weight arrays              → vals_combined  [sumNnz]
//   - Concatenate K colIdx arrays with offset       → colIdx_combined [sumNnz]
//       colIdx_combined[cumNnz[k] + e] = colIdxs[k][e] + cumN[k]
//   - Stitch K rowPtr arrays with offset            → rowPtr_combined [sumN+1]
//       rowPtr_combined[0] = 0
//       for each graph k, each row i in [0, N_k):
//         rowPtr_combined[cumN[k] + i] = rowPtrs[k][i] + cumNnz[k]
//       rowPtr_combined[sumN] = sumNnz
//   - Fill batchVec: batchVec[cumN[k] .. cumN[k+1]) = k
//
// Backward:
//   - Slice dX_combined rows [cumN[k], cumN[k+1]) → dXs[k]
//   - Slice dVals_combined [cumNnz[k], cumNnz[k+1]) → dVals[k]
//

#include <ops/declarable/helpers/sparse_graph_batch.h>
#include <execution/Threads.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>
#include <algorithm>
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
static void sgbRunSpinOrParallel_(sd::LongType workItems, sd::LongType totalElems, Fn&& fn) {
    if (workItems <= 0) return;
    if (workItems <= 1 || totalElems <= 8192) {
        fn(0, workItems);
        return;
    }
    const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
    const int physMax = std::min(16, envMax);
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
        FnT* fn;
        sd::LongType total;
        int workers;
    };
    auto spinFn = +[](int taskId, void* raw) {
        const auto* c = static_cast<const SpinCtx*>(raw);
        const sd::LongType base = c->total / c->workers;
        const sd::LongType rem = c->total % c->workers;
        const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
        const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
        if (st < en) (*c->fn)(st, en);
    };
    if (totalElems <= 131072) {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<sd::LongType>(
            {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalElems / 8192)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, workItems, workers};
            if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
        }
    } else {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<sd::LongType>(
            {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalElems / 32768)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, workItems, workers};
            if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
        }
    }
    auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
    samediff::Threads::parallel_for(work, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}
}  // namespace

// ────────────────────────────────────────────────────────────────────────────
// Forward helpers (typed)
// ────────────────────────────────────────────────────────────────────────────

template <typename X, typename I>
static void graphDisjointUnionFwd_(
    const std::vector<NDArray*>& Xs,
    const std::vector<NDArray*>& vals,
    const std::vector<NDArray*>& colIdxs,
    const std::vector<NDArray*>& rowPtrs,
    NDArray& Xout,
    NDArray& valsOut,
    NDArray& colIdxOut,
    NDArray& rowPtrOut,
    NDArray& batchVec)
{
    const sd::LongType K = static_cast<sd::LongType>(Xs.size());
    const sd::LongType F = Xout.sizeAt(1);

    X*  xoBuf  = Xout.bufferAsT<X>();
    X*  voBuf  = valsOut.bufferAsT<X>();
    I*  ciBuf  = colIdxOut.bufferAsT<I>();
    I*  rpBuf  = rowPtrOut.bufferAsT<I>();
    int* bvBuf = batchVec.bufferAsT<int>();

    const sd::LongType xos0 = Xout.strideAt(0);
    const sd::LongType xos1 = Xout.strideAt(1);
    const sd::LongType vos0 = valsOut.strideAt(0);
    const sd::LongType cios0 = colIdxOut.strideAt(0);
    const sd::LongType rpos0 = rowPtrOut.strideAt(0);

    std::vector<sd::LongType> cumN(static_cast<size_t>(K + 1), 0);
    std::vector<sd::LongType> cumNnz(static_cast<size_t>(K + 1), 0);
    for (sd::LongType k = 0; k < K; ++k) {
        cumN[static_cast<size_t>(k + 1)] = cumN[static_cast<size_t>(k)] + Xs[k]->sizeAt(0);
        cumNnz[static_cast<size_t>(k + 1)] = cumNnz[static_cast<size_t>(k)] + vals[k]->lengthOf();
    }

    rpBuf[0] = static_cast<I>(0);
    const sd::LongType totalWork = cumN[static_cast<size_t>(K)] * (F + 2) + cumNnz[static_cast<size_t>(K)] * 2;

    auto processGraph = [&](sd::LongType k) {
        const sd::LongType cN = cumN[static_cast<size_t>(k)];
        const sd::LongType cNnz = cumNnz[static_cast<size_t>(k)];
        const sd::LongType Nk = Xs[k]->sizeAt(0);
        const sd::LongType nnzk = vals[k]->lengthOf();

        const X* xkBuf = Xs[k]->bufferAsT<X>();
        const sd::LongType xks0 = Xs[k]->strideAt(0);
        const sd::LongType xks1 = Xs[k]->strideAt(1);
        if (Nk > 0) {
            std::fill_n(bvBuf + cN, Nk, static_cast<int>(k));
            if (xks1 == 1 && xos1 == 1) {
                if (xks0 == F && xos0 == F) {
                    std::memcpy(xoBuf + cN * xos0, xkBuf, static_cast<size_t>(Nk * F) * sizeof(X));
                } else {
                    const size_t rowBytes = static_cast<size_t>(F) * sizeof(X);
                    for (sd::LongType i = 0; i < Nk; ++i) {
                        std::memcpy(xoBuf + (cN + i) * xos0, xkBuf + i * xks0, rowBytes);
                    }
                }
            } else {
                for (sd::LongType i = 0; i < Nk; ++i) {
                    for (sd::LongType f = 0; f < F; ++f) {
                        xoBuf[(cN + i) * xos0 + f * xos1] = xkBuf[i * xks0 + f * xks1];
                    }
                }
            }
        }

        const X* vkBuf = vals[k]->bufferAsT<X>();
        const sd::LongType vks0 = vals[k]->strideAt(0);
        if (nnzk > 0) {
            if (vks0 == 1 && vos0 == 1) {
                std::memcpy(voBuf + cNnz, vkBuf, static_cast<size_t>(nnzk) * sizeof(X));
            } else {
                for (sd::LongType e = 0; e < nnzk; ++e) {
                    voBuf[(cNnz + e) * vos0] = vkBuf[e * vks0];
                }
            }
        }

        const I* cikBuf = colIdxs[k]->bufferAsT<I>();
        const sd::LongType ciks0 = colIdxs[k]->strideAt(0);
        const I colOffset = static_cast<I>(cN);
        if (ciks0 == 1 && cios0 == 1) {
            I* ciDst = ciBuf + cNnz;
            PRAGMA_OMP_SIMD
            for (sd::LongType e = 0; e < nnzk; ++e) ciDst[e] = cikBuf[e] + colOffset;
        } else {
            for (sd::LongType e = 0; e < nnzk; ++e) ciBuf[(cNnz + e) * cios0] = cikBuf[e * ciks0] + colOffset;
        }

        const I* rpkBuf = rowPtrs[k]->bufferAsT<I>();
        const sd::LongType rpks0 = rowPtrs[k]->strideAt(0);
        const I nnzOffset = static_cast<I>(cNnz);
        if (rpks0 == 1 && rpos0 == 1) {
            I* rpDst = rpBuf + cN + 1;
            const I* rpSrc = rpkBuf + 1;
            PRAGMA_OMP_SIMD
            for (sd::LongType i = 0; i < Nk; ++i) rpDst[i] = rpSrc[i] + nnzOffset;
        } else {
            for (sd::LongType i = 0; i < Nk; ++i) rpBuf[(cN + i + 1) * rpos0] = rpkBuf[(i + 1) * rpks0] + nnzOffset;
        }
    };

    if (K > 1) {
        sgbRunSpinOrParallel_(K, totalWork, [&](sd::LongType start, sd::LongType stop) {
            for (sd::LongType k = start; k < stop; ++k) processGraph(k);
        });
    } else if (K == 1) {
        processGraph(0);
    }

    rpBuf[cumN[static_cast<size_t>(K)]] = static_cast<I>(cumNnz[static_cast<size_t>(K)]);
}

// ────────────────────────────────────────────────────────────────────────────
// Backward helpers (typed)
// ────────────────────────────────────────────────────────────────────────────

template <typename X>
static void graphDisjointUnionBp_(
    const std::vector<sd::LongType>& cumN,
    const std::vector<sd::LongType>& cumNnz,
    NDArray& dXout,
    NDArray& dValsOut,
    std::vector<NDArray*>& dXs,
    std::vector<NDArray*>& dVals)
{
    const sd::LongType K = static_cast<sd::LongType>(dXs.size());
    const sd::LongType F = dXout.sizeAt(1);

    const X* dxoBuf  = dXout.bufferAsT<X>();
    const X* dvoeBuf = dValsOut.bufferAsT<X>();
    const sd::LongType dxos0 = dXout.strideAt(0);
    const sd::LongType dxos1 = dXout.strideAt(1);
    const sd::LongType dvos0 = dValsOut.strideAt(0);
    const sd::LongType totalWork =
        K > 0 ? (cumN[static_cast<size_t>(K)] * F + cumNnz[static_cast<size_t>(K)]) : 0;

    auto processGraphBp = [&](sd::LongType k) {
        const sd::LongType cN = cumN[static_cast<size_t>(k)];
        const sd::LongType cNnz = cumNnz[static_cast<size_t>(k)];
        const sd::LongType Nk = cumN[static_cast<size_t>(k + 1)] - cN;
        const sd::LongType nnzk = cumNnz[static_cast<size_t>(k + 1)] - cNnz;

        X* dxkBuf = dXs[k]->bufferAsT<X>();
        const sd::LongType dxks0 = dXs[k]->strideAt(0);
        const sd::LongType dxks1 = dXs[k]->strideAt(1);
        if (Nk > 0) {
            if (dxks1 == 1 && dxos1 == 1) {
                if (dxks0 == F && dxos0 == F) {
                    std::memcpy(dxkBuf, dxoBuf + cN * dxos0, static_cast<size_t>(Nk * F) * sizeof(X));
                } else {
                    const size_t rowBytes = static_cast<size_t>(F) * sizeof(X);
                    for (sd::LongType i = 0; i < Nk; ++i) {
                        std::memcpy(dxkBuf + i * dxks0, dxoBuf + (cN + i) * dxos0, rowBytes);
                    }
                }
            } else {
                for (sd::LongType i = 0; i < Nk; ++i) {
                    for (sd::LongType f = 0; f < F; ++f) {
                        dxkBuf[i * dxks0 + f * dxks1] = dxoBuf[(cN + i) * dxos0 + f * dxos1];
                    }
                }
            }
        }

        X* dvkBuf = dVals[k]->bufferAsT<X>();
        const sd::LongType dvks0 = dVals[k]->strideAt(0);
        if (nnzk > 0) {
            if (dvks0 == 1 && dvos0 == 1) {
                std::memcpy(dvkBuf, dvoeBuf + cNnz, static_cast<size_t>(nnzk) * sizeof(X));
            } else {
                for (sd::LongType e = 0; e < nnzk; ++e) {
                    dvkBuf[e * dvks0] = dvoeBuf[(cNnz + e) * dvos0];
                }
            }
        }
    };

    if (K > 1) {
        sgbRunSpinOrParallel_(K, totalWork, [&](sd::LongType start, sd::LongType stop) {
            for (sd::LongType k = start; k < stop; ++k) processGraphBp(k);
        });
    } else if (K == 1) {
        processGraphBp(0);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Public interface
// ────────────────────────────────────────────────────────────────────────────

void graph_disjoint_union_fwd(
    const std::vector<NDArray*>& Xs,
    const std::vector<NDArray*>& vals,
    const std::vector<NDArray*>& colIdxs,
    const std::vector<NDArray*>& rowPtrs,
    NDArray& Xout,
    NDArray& valsOut,
    NDArray& colIdxOut,
    NDArray& rowPtrOut,
    NDArray& batchVec)
{
    // Collect all inputs and outputs for synchronization
    std::vector<NDArray*> inputs;
    for (auto* p : Xs)      inputs.push_back(p);
    for (auto* p : vals)    inputs.push_back(p);
    for (auto* p : colIdxs) inputs.push_back(p);
    for (auto* p : rowPtrs) inputs.push_back(p);

    NDArray::preparePrimaryUse({&Xout, &valsOut, &colIdxOut, &rowPtrOut, &batchVec}, inputs);

    BUILD_DOUBLE_SELECTOR(Xout.dataType(), colIdxOut.dataType(),
                          graphDisjointUnionFwd_,
                          (Xs, vals, colIdxs, rowPtrs, Xout, valsOut, colIdxOut, rowPtrOut, batchVec),
                          SD_FLOAT_TYPES, SD_INDEXING_TYPES);

    NDArray::registerPrimaryUse({&Xout, &valsOut, &colIdxOut, &rowPtrOut, &batchVec}, inputs);
}

void graph_disjoint_union_bp(
    const std::vector<sd::LongType>& cumN,
    const std::vector<sd::LongType>& cumNnz,
    NDArray& dXout,
    NDArray& dValsOut,
    std::vector<NDArray*>& dXs,
    std::vector<NDArray*>& dVals)
{
    std::vector<NDArray*> inputs = {&dXout, &dValsOut};
    std::vector<NDArray*> outputs;
    for (auto* p : dXs)   outputs.push_back(p);
    for (auto* p : dVals) outputs.push_back(p);

    NDArray::preparePrimaryUse(outputs, inputs);

    BUILD_SINGLE_SELECTOR(dXout.dataType(), graphDisjointUnionBp_,
                          (cumN, cumNnz, dXout, dValsOut, dXs, dVals),
                          SD_FLOAT_TYPES);

    NDArray::registerPrimaryUse(outputs, inputs);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
