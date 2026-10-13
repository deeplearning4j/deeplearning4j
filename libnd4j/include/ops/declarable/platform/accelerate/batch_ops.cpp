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
// Apple Accelerate framework - batched_gemm via vecLib CBLAS
//

#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/platform_boilerplate.h>

#include "accelerateUtils.h"

#include <limits>
#include <type_traits>
#include <vector>

#ifdef HAVE_ACCELERATE

namespace sd {
namespace ops {
namespace platforms {

//==============================================================================
// BATCHED_GEMM (generic/blas/batched_gemm.cpp + helpers/cpu/batched_gemm.cpp)
//   inputs : alpha, beta (empty, one value, or one value per entry), A_0..A_{b-1}, B_0..B_{b-1}
//   outputs: C_0..C_{b-1}, C_e = alpha_e * op(A_e) op(B_e) + beta_e * C_e, each [M, N]
//   iargs  : transA, transB (0/1)
// Every operand is its logical [rows, cols] matrix and, as in reference BLAS, C is not read when
// beta == 0. The CHECK admits only 'f'-packed operands, which CBLAS reads column-major with
// lda = A.sizeAt(0), ldb = B.sizeAt(0), ldc = M, and hands beta to CBLAS unchanged.
//==============================================================================

template <typename T>
static void batchedGemmAccelerateT(graph::Context& block, const std::vector<NDArray*>& outputs, bool transA,
                                   bool transB) {
    const int batchSize = static_cast<int>(outputs.size());
    auto alphas = INPUT_VARIABLE(0);
    auto betas = INPUT_VARIABLE(1);
    auto firstA = INPUT_VARIABLE(2);
    auto firstB = INPUT_VARIABLE(2 + batchSize);
    const int M = static_cast<int>(transA ? firstA->sizeAt(1) : firstA->sizeAt(0));
    const int K = static_cast<int>(transA ? firstA->sizeAt(0) : firstA->sizeAt(1));
    const int N = static_cast<int>(transB ? firstB->sizeAt(0) : firstB->sizeAt(1));
    const int lda = static_cast<int>(firstA->sizeAt(0));
    const int ldb = static_cast<int>(firstB->sizeAt(0));
    const int ldc = M;
    const CBLAS_TRANSPOSE opA = transA ? CblasTrans : CblasNoTrans;
    const CBLAS_TRANSPOSE opB = transB ? CblasTrans : CblasNoTrans;

    for (int p = 0; p < batchSize; p++) {
        const T alpha = alphas->lengthOf() == 1 ? alphas->e<T>(0) : alphas->e<T>(p);
        const T beta = betas->lengthOf() == 1 ? betas->e<T>(0) : betas->e<T>(p);
        const T* a = INPUT_VARIABLE(2 + p)->bufferAsT<T>();
        const T* b = INPUT_VARIABLE(2 + batchSize + p)->bufferAsT<T>();
        T* c = outputs[p]->bufferAsT<T>();
        if constexpr (std::is_same_v<T, float>)
            cblas_sgemm(CblasColMajor, opA, opB, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
        else
            cblas_dgemm(CblasColMajor, opA, opB, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
    }
}

PLATFORM_IMPL(batched_gemm, ENGINE_ACCELERATE) {
    const int batchSize = (block.width() - 2) / 2;
    const bool transA = INT_ARG(0) != 0;
    const bool transB = INT_ARG(1) != 0;
    std::vector<NDArray*> outputs(batchSize);
    for (int p = 0; p < batchSize; p++) outputs[p] = OUTPUT_VARIABLE(p);
    if (INPUT_VARIABLE(2)->dataType() == DataType::FLOAT32)
        batchedGemmAccelerateT<float>(block, outputs, transA, transB);
    else
        batchedGemmAccelerateT<double>(block, outputs, transA, transB);
    return Status::OK;
}

PLATFORM_CHECK(batched_gemm, ENGINE_ACCELERATE) {
    if (!block.isUseAccelerate()) return false;
    if (block.width() < 4 || (block.width() - 2) % 2 != 0) return false;
    if (block.getIArguments()->size() < 2) return false;
    const auto transAArg = INT_ARG(0), transBArg = INT_ARG(1);
    if ((transAArg != 0 && transAArg != 1) || (transBArg != 0 && transBArg != 1)) return false;
    const bool transA = transAArg == 1, transB = transBArg == 1;
    const int batchSize = (block.width() - 2) / 2;

    auto alphas = INPUT_VARIABLE(0);
    auto betas = INPUT_VARIABLE(1);
    if (alphas->isEmpty() || betas->isEmpty() || alphas->isS() || betas->isS()) return false;
    if ((alphas->lengthOf() != 1 && alphas->lengthOf() != batchSize) ||
        (betas->lengthOf() != 1 && betas->lengthOf() != batchSize)) return false;
    // alpha == 0: native does not form the product (reference BLAS); Accelerate does not document
    // that it skips it, so those entries stay with native.
    for (LongType p = 0; p < alphas->lengthOf(); p++)
        if (alphas->e<double>(p) == 0.0) return false;

    auto firstA = INPUT_VARIABLE(2);
    auto firstB = INPUT_VARIABLE(2 + batchSize);
    const auto type = firstA->dataType();
    if (!accelerateUtils::isAccelerateSupported(type)) return false;
    if (firstA->rankOf() != 2 || firstB->rankOf() != 2) return false;
    const LongType M = transA ? firstA->sizeAt(1) : firstA->sizeAt(0);
    const LongType K = transA ? firstA->sizeAt(0) : firstA->sizeAt(1);
    const LongType kB = transB ? firstB->sizeAt(1) : firstB->sizeAt(0);
    const LongType N = transB ? firstB->sizeAt(0) : firstB->sizeAt(1);
    constexpr LongType kIntMax = std::numeric_limits<int>::max();
    if (M <= 0 || N <= 0 || K <= 0 || K != kB || M * N > kIntMax || firstA->lengthOf() > kIntMax ||
        firstB->lengthOf() > kIntMax) return false;

    const auto packedF = [](const NDArray* x) {
        return x->ordering() == 'f' && isPackedLegacyShape(x->shapeInfo());
    };
    const auto overlaps = [](const NDArray* x, const NDArray* y) {
        const auto lo1 = reinterpret_cast<uintptr_t>(x->buffer());
        const auto lo2 = reinterpret_cast<uintptr_t>(y->buffer());
        const auto hi1 = lo1 + static_cast<uintptr_t>(x->lengthOf() * x->sizeOfT());
        const auto hi2 = lo2 + static_cast<uintptr_t>(y->lengthOf() * y->sizeOfT());
        return lo1 < hi2 && lo2 < hi1;
    };
    for (int p = 0; p < batchSize; p++) {
        auto a = INPUT_VARIABLE(2 + p);
        auto b = INPUT_VARIABLE(2 + batchSize + p);
        auto c = OUTPUT_VARIABLE(p);
        if (a->dataType() != type || b->dataType() != type || c->dataType() != type) return false;
        if (!a->isSameShape(firstA) || !b->isSameShape(firstB) || c->rankOf() != 2 || c->sizeAt(0) != M ||
            c->sizeAt(1) != N) return false;
        if (!packedF(a) || !packedF(b) || !packedF(c)) return false;
        if (overlaps(c, a) || overlaps(c, b)) return false;
    }
    return true;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_ACCELERATE
