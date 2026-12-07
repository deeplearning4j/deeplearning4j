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

#include <ops/declarable/helpers/two_way_cross_attention.h>
#include <execution/Threads.h>
#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <graph/kernelspec/RowSoftmaxTemplates.h>
#include <helpers/MmulHelper.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <ops/op_types.h>
#include <system/Environment.h>
#include <system/openmp_pragmas.h>

#include <algorithm>
#include <cmath>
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

inline bool twcaDenseC_(NDArray& arr) {
    return shape::strideDescendingCAscendingF(arr.shapeInfo()) &&
           (arr.rankOf() <= 1 || arr.ordering() == 'c');
}

template <typename Fn>
void twcaRunSpinOrParallel_(sd::LongType workItems, sd::LongType totalElems, Fn&& fn) {
    if (workItems <= 0) return;
    if (workItems <= 1 || totalElems <= 2048) {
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
    if (totalElems <= 65536) {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<sd::LongType>(
            {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalElems / 2048)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, workItems, workers};
            if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
        }
    } else {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<sd::LongType>(
            {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalElems / 8192)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, workItems, workers};
            if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
        }
    }
    auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
    samediff::Threads::parallel_tad(func, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}

template <typename T>
static void scaleMatrixDense_(NDArray& matrix, double scale) {
    const sd::LongType len = matrix.lengthOf();
    T* buf = matrix.bufferAsT<T>();
    twcaRunSpinOrParallel_(len, len, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType i = start; i < stop; ++i) {
            buf[i] = static_cast<T>(static_cast<double>(buf[i]) * scale);
        }
    });
}

template <typename T>
static void softmaxBackwardDense_(NDArray& attnWeights, NDArray& dLdAttnWeights, NDArray& dLdLogits) {
    const sd::LongType rows = attnWeights.sizeAt(0);
    const sd::LongType cols = attnWeights.sizeAt(1);
    const T* wBuf = attnWeights.bufferAsT<T>();
    const T* dwBuf = dLdAttnWeights.bufferAsT<T>();
    T* zBuf = dLdLogits.bufferAsT<T>();

    twcaRunSpinOrParallel_(rows, rows * cols, [=](sd::LongType start, sd::LongType stop) {
        const kernelspec::ScalarSoftmaxLane<double> lane{};
        for (sd::LongType r = start; r < stop; ++r) {
            const T* wRow = wBuf + r * cols;
            const T* dwRow = dwBuf + r * cols;
            T* zRow = zBuf + r * cols;
            double dot = 0.0;
            for (sd::LongType c = 0; c < cols; ++c) {
                dot += static_cast<double>(dwRow[c]) * static_cast<double>(wRow[c]);
            }
            for (sd::LongType c = 0; c < cols; ++c) {
                zRow[c] = static_cast<T>(kernelspec::softmaxGradient(
                    lane, static_cast<double>(wRow[c]), static_cast<double>(dwRow[c]), dot));
            }
        }
    });
}

}  // namespace

// The softmax op's row (kernelspec/RowSoftmaxTemplates.h, the CUDA helper's too) over every row of a 2D matrix, in
// place, in AggregateType<T>.
template <typename T>
static void applySoftmax2D_(NDArray& matrix) {
    using AccT = typename simdOps::AggregateType<T>::type;
    T* m = matrix.bufferAsT<T>();
    const sd::LongType rows = matrix.sizeAt(0);
    const sd::LongType cols = matrix.sizeAt(1);
    if (rows <= 0 || cols <= 0) return;
    const sd::LongType rowStride = shape::stride(matrix.shapeInfo())[0];
    const sd::LongType colStride = shape::stride(matrix.shapeInfo())[1];

    twcaRunSpinOrParallel_(rows, rows * cols, [=](sd::LongType start, sd::LongType stop) {
        const kernelspec::ScalarRowSoftmaxLane<AccT> lane{};
        std::vector<AccT> expBuf(static_cast<size_t>(cols));
        AccT* exps = expBuf.data();
        for (sd::LongType r = start; r < stop; ++r) {
            T* row = m + r * rowStride;
            AccT folded = lane.negativeInfinity();
            if (colStride == 1) {
                for (sd::LongType c = 0; c < cols; ++c)
                    folded = kernelspec::rowSoftmaxMaxCombine(
                        lane, folded, kernelspec::rowSoftmaxMaxCandidate(lane, static_cast<AccT>(row[c])));
                const AccT rowMax = kernelspec::rowSoftmaxMax(lane, folded);
                AccT sum = static_cast<AccT>(0);
                for (sd::LongType c = 0; c < cols; ++c) {
                    const AccT e = kernelspec::rowSoftmaxExponential(lane, static_cast<AccT>(row[c]), rowMax);
                    exps[c] = e;
                    sum += e;
                }
                sum = kernelspec::rowSoftmaxSumFloor(lane, sum);
                for (sd::LongType c = 0; c < cols; ++c) {
                    row[c] = static_cast<T>(kernelspec::rowSoftmaxProbability(lane, exps[c], sum));
                }
            } else {
                for (sd::LongType c = 0; c < cols; ++c)
                    folded = kernelspec::rowSoftmaxMaxCombine(
                        lane, folded, kernelspec::rowSoftmaxMaxCandidate(lane, static_cast<AccT>(row[c * colStride])));
                const AccT rowMax = kernelspec::rowSoftmaxMax(lane, folded);
                AccT sum = static_cast<AccT>(0);
                for (sd::LongType c = 0; c < cols; ++c) {
                    const AccT e = kernelspec::rowSoftmaxExponential(lane, static_cast<AccT>(row[c * colStride]), rowMax);
                    exps[c] = e;
                    sum += e;
                }
                sum = kernelspec::rowSoftmaxSumFloor(lane, sum);
                for (sd::LongType c = 0; c < cols; ++c) {
                    row[c * colStride] = static_cast<T>(kernelspec::rowSoftmaxProbability(lane, exps[c], sum));
                }
            }
        }
    });
}

static void applySoftmax2D(NDArray& matrix) {
    BUILD_SINGLE_SELECTOR(matrix.dataType(), applySoftmax2D_, (matrix), SD_FLOAT_TYPES);
}

// Helper: scale all elements of matrix by a scalar value
static void scaleMatrix(NDArray& matrix, double scale) {
    const auto len = matrix.lengthOf();
    if (len == 0) return;
    if (twcaDenseC_(matrix) && DataTypeUtils::isR(matrix.dataType())) {
        BUILD_SINGLE_SELECTOR(matrix.dataType(), scaleMatrixDense_, (matrix, scale), SD_FLOAT_TYPES);
        return;
    }
    twcaRunSpinOrParallel_(len, len, [&](sd::LongType start, sd::LongType stop) {
        for (sd::LongType i = start; i < stop; ++i) {
            matrix.p(i, matrix.e<double>(i) * scale);
        }
    });
}

// Helper: compute dL/dLogits given dL/dOutput, values, and attention weights (softmax output)
static void softmaxBackward(NDArray& attnWeights, NDArray& dLdAttnWeights, NDArray& dLdLogits) {
    const auto rows = attnWeights.sizeAt(0);
    const auto cols = attnWeights.sizeAt(1);
    if (rows <= 0 || cols <= 0) return;
    if (attnWeights.dataType() == dLdAttnWeights.dataType() &&
        attnWeights.dataType() == dLdLogits.dataType() &&
        DataTypeUtils::isR(attnWeights.dataType()) &&
        twcaDenseC_(attnWeights) && twcaDenseC_(dLdAttnWeights) && twcaDenseC_(dLdLogits)) {
        BUILD_SINGLE_SELECTOR(attnWeights.dataType(), softmaxBackwardDense_,
                              (attnWeights, dLdAttnWeights, dLdLogits), SD_FLOAT_TYPES);
        return;
    }

    twcaRunSpinOrParallel_(rows, rows * cols, [&](sd::LongType start, sd::LongType stop) {
        const kernelspec::ScalarSoftmaxLane<double> lane{};
        for (sd::LongType r = start; r < stop; ++r) {
            double dot = 0.0;
            for (sd::LongType c = 0; c < cols; ++c) {
                dot += dLdAttnWeights.e<double>(r, c) * attnWeights.e<double>(r, c);
            }
            for (sd::LongType c = 0; c < cols; ++c) {
                double w = attnWeights.e<double>(r, c);
                double dw = dLdAttnWeights.e<double>(r, c);
                dLdLogits.p(r, c, kernelspec::softmaxGradient(lane, w, dw, dot));
            }
        }
    });
}

// Process one batch slice for forward pass:
//   tokenOut = softmax(tokenQ @ imageK^T * scale) @ imageV
//   imageOut = softmax(imageQ @ tokenK^T * scale) @ tokenV
static void twoWayCrossAttentionSingle(
    NDArray* tokenQuery, NDArray* tokenKey, NDArray* tokenValue,
    NDArray* imageQuery, NDArray* imageKey, NDArray* imageValue,
    NDArray* tokenOutput, NDArray* imageOutput,
    double scale) {

    // Direction 1: token attends to image
    {
        NDArray* imageKT = imageKey->transpose();
        sd::LongType tqLen = tokenQuery->sizeAt(0);
        sd::LongType ikLen = imageKey->sizeAt(0);
        std::vector<sd::LongType> logitsShape = {tqLen, ikLen};
        NDArray logits('c', logitsShape, tokenQuery->dataType());
        MmulHelper::mmul(tokenQuery, imageKT, &logits);
        delete imageKT;
        scaleMatrix(logits, scale);
        applySoftmax2D(logits);
        MmulHelper::mmul(&logits, imageValue, tokenOutput);
    }

    // Direction 2: image attends to token
    {
        NDArray* tokenKT = tokenKey->transpose();
        sd::LongType iqLen = imageQuery->sizeAt(0);
        sd::LongType tkLen = tokenKey->sizeAt(0);
        std::vector<sd::LongType> logitsShape = {iqLen, tkLen};
        NDArray logits('c', logitsShape, imageQuery->dataType());
        MmulHelper::mmul(imageQuery, tokenKT, &logits);
        delete tokenKT;
        scaleMatrix(logits, scale);
        applySoftmax2D(logits);
        MmulHelper::mmul(&logits, tokenValue, imageOutput);
    }
}

void twoWayCrossAttention(NDArray* tokenQuery, NDArray* tokenKey,
                              NDArray* tokenValue, NDArray* imageQuery,
                              NDArray* imageKey, NDArray* imageValue,
                              NDArray* tokenOutput, NDArray* imageOutput,
                              double scale, LaunchContext* context) {
    int rank = tokenQuery->rankOf();

    if (rank == 2) {
        // 2D: [seqLen, dim]
        twoWayCrossAttentionSingle(tokenQuery, tokenKey, tokenValue,
                                   imageQuery, imageKey, imageValue,
                                   tokenOutput, imageOutput, scale);
    } else {
        // 3D: [batch, seqLen, dim] — iterate over batch
        sd::LongType batchSize = tokenQuery->sizeAt(0);
        std::vector<sd::LongType> dimsToExclude = {0};
        auto slices = PRAGMA_THREADS_FOR {
        for (auto b = start; b < stop; b++) {
            NDArray tqSlice = *(*tokenQuery)(b, dimsToExclude);
            NDArray tkSlice = *(*tokenKey)(b, dimsToExclude);
            NDArray tvSlice = *(*tokenValue)(b, dimsToExclude);
            NDArray iqSlice = *(*imageQuery)(b, dimsToExclude);
            NDArray ikSlice = *(*imageKey)(b, dimsToExclude);
            NDArray ivSlice = *(*imageValue)(b, dimsToExclude);
            NDArray toSlice = *(*tokenOutput)(b, dimsToExclude);
            NDArray ioSlice = *(*imageOutput)(b, dimsToExclude);

            twoWayCrossAttentionSingle(&tqSlice, &tkSlice, &tvSlice,
                                       &iqSlice, &ikSlice, &ivSlice,
                                       &toSlice, &ioSlice, scale);
        }
        };
        samediff::Threads::parallel_tad(slices, 0, batchSize);
    }
}

// Process one batch slice for backward pass
static void twoWayCrossAttentionBpSingle(
    NDArray* tokenQuery, NDArray* tokenKey, NDArray* tokenValue,
    NDArray* imageQuery, NDArray* imageKey, NDArray* imageValue,
    NDArray* gradTokenOut, NDArray* gradImageOut,
    NDArray* dLdTokenQuery, NDArray* dLdTokenKey, NDArray* dLdTokenValue,
    NDArray* dLdImageQuery, NDArray* dLdImageKey, NDArray* dLdImageValue,
    double scale, LaunchContext* context) {

    // ---- Direction 1 backward: tokenOut = softmax(tokenQ @ imageK^T * scale) @ imageV ----
    {
        NDArray* imageKT = imageKey->transpose();
        sd::LongType tqLen = tokenQuery->sizeAt(0);
        sd::LongType ikLen = imageKey->sizeAt(0);
        std::vector<sd::LongType> logitsShape = {tqLen, ikLen};
        NDArray attnWeights1('c', logitsShape, tokenQuery->dataType());
        MmulHelper::mmul(tokenQuery, imageKT, &attnWeights1);
        delete imageKT;
        scaleMatrix(attnWeights1, scale);
        applySoftmax2D(attnWeights1);

        // dL/dAttnWeights1 = gradTokenOut @ imageV^T
        NDArray* imageVT = imageValue->transpose();
        std::vector<sd::LongType> attnShape = {tqLen, ikLen};
        NDArray dLdAttn1('c', attnShape, tokenQuery->dataType());
        MmulHelper::mmul(gradTokenOut, imageVT, &dLdAttn1);
        delete imageVT;

        // dL/dImageValue += attnWeights1^T @ gradTokenOut
        NDArray* attnWeights1T = attnWeights1.transpose();
        MmulHelper::mmul(attnWeights1T, gradTokenOut, dLdImageValue);
        delete attnWeights1T;

        // dL/dLogits1 through softmax backward
        NDArray dLdLogits1(dLdAttn1.shapeInfo(), false, context, true);
        softmaxBackward(attnWeights1, dLdAttn1, dLdLogits1);
        scaleMatrix(dLdLogits1, scale);

        // dL/dTokenQuery += dLdLogits1 @ imageKey
        MmulHelper::mmul(&dLdLogits1, imageKey, dLdTokenQuery);

        // dL/dImageKey += dLdLogits1^T @ tokenQuery
        NDArray* dLdLogits1T = dLdLogits1.transpose();
        MmulHelper::mmul(dLdLogits1T, tokenQuery, dLdImageKey);
        delete dLdLogits1T;
    }

    // ---- Direction 2 backward: imageOut = softmax(imageQ @ tokenK^T * scale) @ tokenV ----
    {
        NDArray* tokenKT = tokenKey->transpose();
        sd::LongType iqLen = imageQuery->sizeAt(0);
        sd::LongType tkLen = tokenKey->sizeAt(0);
        std::vector<sd::LongType> logitsShape = {iqLen, tkLen};
        NDArray attnWeights2('c', logitsShape, imageQuery->dataType());
        MmulHelper::mmul(imageQuery, tokenKT, &attnWeights2);
        delete tokenKT;
        scaleMatrix(attnWeights2, scale);
        applySoftmax2D(attnWeights2);

        // dL/dAttnWeights2 = gradImageOut @ tokenV^T
        NDArray* tokenVT = tokenValue->transpose();
        std::vector<sd::LongType> attnShape = {iqLen, tkLen};
        NDArray dLdAttn2('c', attnShape, imageQuery->dataType());
        MmulHelper::mmul(gradImageOut, tokenVT, &dLdAttn2);
        delete tokenVT;

        // dL/dTokenValue += attnWeights2^T @ gradImageOut
        NDArray* attnWeights2T = attnWeights2.transpose();
        MmulHelper::mmul(attnWeights2T, gradImageOut, dLdTokenValue);
        delete attnWeights2T;

        // dL/dLogits2 through softmax backward
        NDArray dLdLogits2(dLdAttn2.shapeInfo(), false, context, true);
        softmaxBackward(attnWeights2, dLdAttn2, dLdLogits2);
        scaleMatrix(dLdLogits2, scale);

        // dL/dImageQuery += dLdLogits2 @ tokenKey
        MmulHelper::mmul(&dLdLogits2, tokenKey, dLdImageQuery);

        // dL/dTokenKey += dLdLogits2^T @ imageQuery
        NDArray* dLdLogits2T = dLdLogits2.transpose();
        MmulHelper::mmul(dLdLogits2T, imageQuery, dLdTokenKey);
        delete dLdLogits2T;
    }
}

void twoWayCrossAttentionBp(
    NDArray* tokenQuery, NDArray* tokenKey, NDArray* tokenValue,
    NDArray* imageQuery, NDArray* imageKey, NDArray* imageValue,
    NDArray* gradTokenOut, NDArray* gradImageOut,
    NDArray* dLdTokenQuery, NDArray* dLdTokenKey, NDArray* dLdTokenValue,
    NDArray* dLdImageQuery, NDArray* dLdImageKey, NDArray* dLdImageValue,
    double scale, LaunchContext* context) {

    int rank = tokenQuery->rankOf();

    if (rank == 2) {
        // 2D: [seqLen, dim]
        twoWayCrossAttentionBpSingle(
            tokenQuery, tokenKey, tokenValue,
            imageQuery, imageKey, imageValue,
            gradTokenOut, gradImageOut,
            dLdTokenQuery, dLdTokenKey, dLdTokenValue,
            dLdImageQuery, dLdImageKey, dLdImageValue,
            scale, context);
    } else {
        // 3D: [batch, seqLen, dim] — iterate over batch
        sd::LongType batchSize = tokenQuery->sizeAt(0);

        // Zero-initialize all gradient outputs before accumulation
        dLdTokenQuery->nullify();
        dLdTokenKey->nullify();
        dLdTokenValue->nullify();
        dLdImageQuery->nullify();
        dLdImageKey->nullify();
        dLdImageValue->nullify();

        std::vector<sd::LongType> dimsToExclude = {0};
        for (sd::LongType b = 0; b < batchSize; b++) {
            NDArray tqSlice  = *(*tokenQuery)(b, dimsToExclude);
            NDArray tkSlice  = *(*tokenKey)(b, dimsToExclude);
            NDArray tvSlice  = *(*tokenValue)(b, dimsToExclude);
            NDArray iqSlice  = *(*imageQuery)(b, dimsToExclude);
            NDArray ikSlice  = *(*imageKey)(b, dimsToExclude);
            NDArray ivSlice  = *(*imageValue)(b, dimsToExclude);
            NDArray gtSlice  = *(*gradTokenOut)(b, dimsToExclude);
            NDArray giSlice  = *(*gradImageOut)(b, dimsToExclude);

            // Allocate per-batch gradient slices
            NDArray dTQ(tqSlice.shapeInfo(), false, context, true);
            NDArray dTK(tkSlice.shapeInfo(), false, context, true);
            NDArray dTV(tvSlice.shapeInfo(), false, context, true);
            NDArray dIQ(iqSlice.shapeInfo(), false, context, true);
            NDArray dIK(ikSlice.shapeInfo(), false, context, true);
            NDArray dIV(ivSlice.shapeInfo(), false, context, true);

            twoWayCrossAttentionBpSingle(
                &tqSlice, &tkSlice, &tvSlice,
                &iqSlice, &ikSlice, &ivSlice,
                &gtSlice, &giSlice,
                &dTQ, &dTK, &dTV, &dIQ, &dIK, &dIV,
                scale, context);

            // Write per-batch results into output slices
            NDArray dLdTQSlice = *(*dLdTokenQuery)(b, dimsToExclude);
            NDArray dLdTKSlice = *(*dLdTokenKey)(b, dimsToExclude);
            NDArray dLdTVSlice = *(*dLdTokenValue)(b, dimsToExclude);
            NDArray dLdIQSlice = *(*dLdImageQuery)(b, dimsToExclude);
            NDArray dLdIKSlice = *(*dLdImageKey)(b, dimsToExclude);
            NDArray dLdIVSlice = *(*dLdImageValue)(b, dimsToExclude);

            dLdTQSlice.assign(&dTQ);
            dLdTKSlice.assign(&dTK);
            dLdTVSlice.assign(&dTV);
            dLdIQSlice.assign(&dIQ);
            dLdIKSlice.assign(&dIK);
            dLdIVSlice.assign(&dIV);
        }
    }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
