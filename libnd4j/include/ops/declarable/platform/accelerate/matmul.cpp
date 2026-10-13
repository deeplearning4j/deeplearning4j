/* ******************************************************************************
 *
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
// Apple Accelerate framework - Matrix multiplication via vecLib BLAS
//

#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>
#include "accelerateUtils.h"

#include <limits>
#include <type_traits>

#ifdef HAVE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace sd {
namespace ops {
namespace platforms {

#ifdef HAVE_ACCELERATE

// Native matmul semantics served here (generic/blas/matmul.cpp + MmulHelper::matmul):
//   iargs: transX, transY, transZ, arithmetic   targs: alpha (default 1), beta (default 0)
//   rank1 x rank1 -> dot, z (length 1) = alpha * <x, y> + beta * z
//   rank2 x rank1 -> z[M] = alpha * op(x) * y + beta * z            (transY ignored for a vector)
//   rank1 x rank2 -> z[N] = alpha * x * op(y) + beta * z            (transX ignored for a vector)
//   rank r x rank r (r >= 2, equal batch dims) -> per batch z = alpha * op(x) * op(y) + beta * z
// This single helper also serves the vector cases the former Accelerate `dot` / `gemv` phantoms
// claimed (neither is a native op name).  transZ, arithmetic mode 1 and the ONNX mixed-rank
// broadcast stay on the native path (rejected by the CHECK).  No allocation: every operand is
// addressed in place (rank >= 2 operands are c-contiguous, vectors are addressed by stride).

template <typename T>
static void matmulAccelerateT(const NDArray* a, const NDArray* b, NDArray* c, bool transA, bool transB,
                              double alphaD, double betaD) {
    const T alpha = static_cast<T>(alphaD);
    const T beta = static_cast<T>(betaD);
    const T* aBuf = a->bufferAsT<T>();
    const T* bBuf = b->bufferAsT<T>();
    T* cBuf = c->bufferAsT<T>();
    const int aRank = a->rankOf();
    const int bRank = b->rankOf();

    if (aRank == 1 && bRank == 1) {
        const int n = static_cast<int>(a->lengthOf());
        const int incA = static_cast<int>(a->strideAt(0));
        const int incB = static_cast<int>(b->strideAt(0));
        T dot;
        if constexpr (std::is_same_v<T, float>)
            dot = cblas_sdot(n, aBuf, incA, bBuf, incB);
        else
            dot = cblas_ddot(n, aBuf, incA, bBuf, incB);
        cBuf[0] = beta != static_cast<T>(0) ? alpha * dot + beta * cBuf[0] : alpha * dot;
        return;
    }

    if (aRank == 2 && bRank == 1) {
        const int rows = static_cast<int>(a->sizeAt(0));
        const int cols = static_cast<int>(a->sizeAt(1));
        const int incB = static_cast<int>(b->strideAt(0));
        const int incC = static_cast<int>(c->strideAt(c->rankOf() - 1));
        const CBLAS_TRANSPOSE op = transA ? CblasTrans : CblasNoTrans;
        if constexpr (std::is_same_v<T, float>)
            cblas_sgemv(CblasRowMajor, op, rows, cols, alpha, aBuf, cols, bBuf, incB, beta, cBuf, incC);
        else
            cblas_dgemv(CblasRowMajor, op, rows, cols, alpha, aBuf, cols, bBuf, incB, beta, cBuf, incC);
        return;
    }

    if (aRank == 1 && bRank == 2) {
        // x * op(y) == op(y)^T * x
        const int rows = static_cast<int>(b->sizeAt(0));
        const int cols = static_cast<int>(b->sizeAt(1));
        const int incA = static_cast<int>(a->strideAt(0));
        const int incC = static_cast<int>(c->strideAt(c->rankOf() - 1));
        const CBLAS_TRANSPOSE op = transB ? CblasNoTrans : CblasTrans;
        if constexpr (std::is_same_v<T, float>)
            cblas_sgemv(CblasRowMajor, op, rows, cols, alpha, bBuf, cols, aBuf, incA, beta, cBuf, incC);
        else
            cblas_dgemv(CblasRowMajor, op, rows, cols, alpha, bBuf, cols, aBuf, incA, beta, cBuf, incC);
        return;
    }

    // Same rank >= 2, c-contiguous: stored row lengths are the leading dimensions.
    const int M = static_cast<int>(c->sizeAt(-2));
    const int N = static_cast<int>(c->sizeAt(-1));
    const int K = static_cast<int>(transA ? a->sizeAt(-2) : a->sizeAt(-1));
    const int lda = static_cast<int>(a->sizeAt(-1));
    const int ldb = static_cast<int>(b->sizeAt(-1));
    const int ldc = N;
    const LongType aStep = a->sizeAt(-2) * a->sizeAt(-1);
    const LongType bStep = b->sizeAt(-2) * b->sizeAt(-1);
    const LongType cStep = static_cast<LongType>(M) * N;
    const LongType batch = c->lengthOf() / cStep;
    const CBLAS_TRANSPOSE opA = transA ? CblasTrans : CblasNoTrans;
    const CBLAS_TRANSPOSE opB = transB ? CblasTrans : CblasNoTrans;
    for (LongType i = 0; i < batch; i++) {
        if constexpr (std::is_same_v<T, float>)
            cblas_sgemm(CblasRowMajor, opA, opB, M, N, K, alpha, aBuf + i * aStep, lda, bBuf + i * bStep, ldb,
                        beta, cBuf + i * cStep, ldc);
        else
            cblas_dgemm(CblasRowMajor, opA, opB, M, N, K, alpha, aBuf + i * aStep, lda, bBuf + i * bStep, ldb,
                        beta, cBuf + i * cStep, ldc);
    }
}

PLATFORM_IMPL(matmul, ENGINE_ACCELERATE) {
    auto a = INPUT_VARIABLE(0);
    auto b = INPUT_VARIABLE(1);
    auto c = OUTPUT_VARIABLE(0);

    // Native flags are "!= 0" (generic matmul passes the ints as bools); transZ/arithmetic are
    // rejected by the CHECK.
    const auto iSize = block.getIArguments()->size();
    const bool transA = iSize > 0 && INT_ARG(0) != 0;
    const bool transB = iSize > 1 && INT_ARG(1) != 0;

    const auto tSize = block.getTArguments()->size();
    const double alpha = tSize > 0 ? T_ARG(0) : 1.0;
    const double beta = tSize > 1 ? T_ARG(1) : 0.0;

    if (a->dataType() == DataType::FLOAT32)
        matmulAccelerateT<float>(a, b, c, transA, transB, alpha, beta);
    else
        matmulAccelerateT<double>(a, b, c, transA, transB, alpha, beta);

    return sd::Status::OK;
}

// Byte span [lo, hi) touched by an operand whose strides are all positive (packed c-order
// matrices and positive-stride vectors, the only layouts the CHECK admits).
static bool accelerateSpansOverlap(const NDArray* p, const NDArray* q) {
    const auto span = [](const NDArray* a, const uint8_t*& lo, const uint8_t*& hi) {
        LongType last = 0;
        for (int d = 0; d < a->rankOf(); d++) last += (a->sizeAt(d) - 1) * a->strideAt(d);
        const auto element = static_cast<LongType>(DataTypeUtils::sizeOf(a->dataType()));
        lo = static_cast<const uint8_t*>(a->buffer());
        hi = lo + (last + 1) * element;
    };
    const uint8_t *pLo, *pHi, *qLo, *qHi;
    span(p, pLo, pHi);
    span(q, qLo, qHi);
    return pLo < qHi && qLo < pHi;
}

PLATFORM_CHECK(matmul, ENGINE_ACCELERATE) {
    const auto iSize = block.getIArguments()->size();
    if (iSize > 2 && INT_ARG(2) != 0) return false;  // transZ: native operand swap
    if (iSize > 3 && INT_ARG(3) != 0) return false;  // SERIAL_FMA arithmetic
    auto a = INPUT_VARIABLE(0);
    auto b = INPUT_VARIABLE(1);
    auto c = OUTPUT_VARIABLE(0);
    const bool transA = iSize > 0 && INT_ARG(0) != 0;
    const bool transB = iSize > 1 && INT_ARG(1) != 0;

    Requirements req("ACCELERATE MATMUL OP");
    req.expectTrue(block.isUseAccelerate(), IS_USE_ACCELERATE_MSG);
    req.expectTrue(a->dataType() == DataType::FLOAT32 || a->dataType() == DataType::DOUBLE,
                   "Only float32 and float64 are supported by Accelerate BLAS");
    req.expectTrue(a->dataType() == b->dataType() && a->dataType() == c->dataType(),
                   "Inputs and output must share one data type");
    req.expectFalse(a->isEmpty() || b->isEmpty() || c->isEmpty(), "Operands must not be empty");
    constexpr LongType kIntMax = std::numeric_limits<int>::max();
    req.expectTrue(a->lengthOf() <= kIntMax && b->lengthOf() <= kIntMax && c->lengthOf() <= kIntMax,
                   "CBLAS sizes are int");
    if (!req) return req;

    const int aRank = a->rankOf();
    const int bRank = b->rankOf();
    const int cRank = c->rankOf();
    bool shapeOk = false;
    if (aRank == 1 && bRank == 1) {
        shapeOk = a->lengthOf() == b->lengthOf() && c->lengthOf() == 1 && a->strideAt(0) > 0 && b->strideAt(0) > 0;
    } else if (aRank == 2 && bRank == 1) {
        const LongType outLen = transA ? a->sizeAt(1) : a->sizeAt(0);
        const LongType inner = transA ? a->sizeAt(0) : a->sizeAt(1);
        shapeOk = accelerateUtils::isContiguous(*a) && b->lengthOf() == inner && b->strideAt(0) > 0 && cRank == 1 &&
                  c->lengthOf() == outLen && c->strideAt(0) > 0;
    } else if (aRank == 1 && bRank == 2) {
        const LongType outLen = transB ? b->sizeAt(0) : b->sizeAt(1);
        const LongType inner = transB ? b->sizeAt(1) : b->sizeAt(0);
        shapeOk = accelerateUtils::isContiguous(*b) && a->lengthOf() == inner && a->strideAt(0) > 0 && cRank == 1 &&
                  c->lengthOf() == outLen && c->strideAt(0) > 0;
    } else if (aRank >= 2 && aRank == bRank && aRank == cRank) {
        const LongType M = transA ? a->sizeAt(-1) : a->sizeAt(-2);
        const LongType K = transA ? a->sizeAt(-2) : a->sizeAt(-1);
        const LongType kB = transB ? b->sizeAt(-1) : b->sizeAt(-2);
        const LongType N = transB ? b->sizeAt(-2) : b->sizeAt(-1);
        shapeOk = K == kB && c->sizeAt(-2) == M && c->sizeAt(-1) == N;
        for (int i = 0; shapeOk && i < aRank - 2; i++)
            shapeOk = a->sizeAt(i) == c->sizeAt(i) && b->sizeAt(i) == c->sizeAt(i);
        shapeOk = shapeOk && accelerateUtils::isContiguous(*a) && accelerateUtils::isContiguous(*b) &&
                  accelerateUtils::isContiguous(*c);
    }
    req.expectTrue(shapeOk,
                   "Admits vec.vec, mat.vec, vec.mat and same-rank batched products with c-contiguous matrices");
    if (!req) return req;
    // CBLAS increments are int; vector strides that do not fit stay native.
    const auto vectorStrideFits = [&](const NDArray* v) { return v->rankOf() != 1 || v->strideAt(0) <= kIntMax; };
    req.expectTrue(vectorStrideFits(a) && vectorStrideFits(b) && vectorStrideFits(c), "Vector increments must fit int");
    // gemv/gemm write C while still reading A/B; the dot path reads both inputs before its single store.
    if (!(aRank == 1 && bRank == 1))
        req.expectFalse(accelerateSpansOverlap(c, a) || accelerateSpansOverlap(c, b),
                        "Output must not overlap an input");

    req.logTheSuccess();
    return req;
}

#endif  // HAVE_ACCELERATE

}  // namespace platforms
}  // namespace ops
}  // namespace sd
