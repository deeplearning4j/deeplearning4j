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
// @author Adam Gibson
//
// Metal Performance Shaders - BLAS operations (matmul, batched_gemm) via MPSMatrixMultiplication
//

#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>
#include <ConstMessages.h>
#include "mpsUtils.h"

#include <cstring>
#include <vector>

#ifdef HAVE_MPS
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#endif

namespace sd {
namespace ops {
namespace platforms {

#ifdef HAVE_MPS

// Every operand is staged through a shared MTLBuffer (copy in, copy out, synchronous wait), so the
// GPU only beats the native CPU BLAS path once the product is compute-bound. Below this many
// multiply-adds (~1024^3) the native path stays in charge.
static constexpr LongType kMpsMinGemmWork = 1LL << 30;

// Dense row-major view of `matrices` packed matrices (rowBytes = cols * 4, no padding: the host
// buffers are packed, and padding would both overrun them and shift every row).
static MPSMatrix* packedMatrices(id<MTLBuffer> buffer, NSUInteger rows, NSUInteger cols, NSUInteger matrices) {
    const NSUInteger rowBytes = cols * sizeof(float);
    MPSMatrixDescriptor* descriptor = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                            columns:cols
                                                                           matrices:matrices
                                                                           rowBytes:rowBytes
                                                                        matrixBytes:rows * rowBytes
                                                                           dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:buffer descriptor:descriptor];
}

static id<MTLBuffer> sharedBuffer(id<MTLDevice> device, NSUInteger bytes) {
    id<MTLBuffer> buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (buffer == nil) THROW_EXCEPTION("MPS gemm: device buffer allocation failed");
    return buffer;
}

static void encodeGemm(id<MTLDevice> device, id<MTLCommandBuffer> commandBuffer, MPSMatrix* left, bool transLeft,
                       MPSMatrix* right, bool transRight, MPSMatrix* result, NSUInteger rows, NSUInteger cols,
                       NSUInteger interior, double alpha, double beta, NSUInteger batchStart, NSUInteger batchCount) {
    MPSMatrixMultiplication* kernel = [[MPSMatrixMultiplication alloc] initWithDevice:device
                                                                        transposeLeft:transLeft
                                                                       transposeRight:transRight
                                                                           resultRows:rows
                                                                        resultColumns:cols
                                                                      interiorColumns:interior
                                                                                alpha:alpha
                                                                                 beta:beta];
    kernel.batchStart = batchStart;
    kernel.batchSize = batchCount;
    [kernel encodeToCommandBuffer:commandBuffer leftMatrix:left rightMatrix:right resultMatrix:result];
}

static void commitAndWait(id<MTLCommandBuffer> commandBuffer) {
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    if (commandBuffer.status != MTLCommandBufferStatusCompleted) {
        NSString* reason = commandBuffer.error != nil ? [commandBuffer.error localizedDescription] : nil;
        THROW_EXCEPTION(reason != nil ? [reason UTF8String] : "MPS gemm: command buffer did not complete");
    }
}

// ===========================================================================
// matmul (generic/blas/matmul.cpp + MmulHelper::matmul)
//   iargs transX, transY, transZ, arithmetic; targs alpha (1), beta (0)
// Served: same-rank (r >= 2) products with equal batch dims and packed c-order operands, for every
// batch z = alpha * op(x) op(y) + beta * z. As with the native CPU BLAS path, z is only read when
// beta != 0. transZ, arithmetic mode 1, vectors and ONNX broadcast stay native (CHECK).
// ===========================================================================

PLATFORM_IMPL(matmul, ENGINE_MPS) {
    auto a = INPUT_VARIABLE(0);
    auto b = INPUT_VARIABLE(1);
    auto c = OUTPUT_VARIABLE(0);
    const auto iSize = block.getIArguments()->size();
    const bool transA = iSize > 0 && INT_ARG(0) != 0;
    const bool transB = iSize > 1 && INT_ARG(1) != 0;
    const auto tSize = block.getTArguments()->size();
    const double alpha = tSize > 0 ? T_ARG(0) : 1.0;
    const double beta = tSize > 1 ? T_ARG(1) : 0.0;

    @autoreleasepool {
        auto& manager = mpsUtils::MPSDeviceManager::getInstance();
        id<MTLDevice> device = manager.getDevice();
        const NSUInteger M = static_cast<NSUInteger>(c->sizeAt(-2));
        const NSUInteger N = static_cast<NSUInteger>(c->sizeAt(-1));
        const NSUInteger K = static_cast<NSUInteger>(transA ? a->sizeAt(-2) : a->sizeAt(-1));
        const NSUInteger batch = static_cast<NSUInteger>(c->lengthOf() / static_cast<LongType>(M * N));

        const NSUInteger aBytes = static_cast<NSUInteger>(a->lengthOf()) * sizeof(float);
        const NSUInteger bBytes = static_cast<NSUInteger>(b->lengthOf()) * sizeof(float);
        const NSUInteger cBytes = static_cast<NSUInteger>(c->lengthOf()) * sizeof(float);
        id<MTLBuffer> aBuffer = sharedBuffer(device, aBytes);
        id<MTLBuffer> bBuffer = sharedBuffer(device, bBytes);
        id<MTLBuffer> cBuffer = sharedBuffer(device, cBytes);
        std::memcpy([aBuffer contents], a->buffer(), aBytes);
        std::memcpy([bBuffer contents], b->buffer(), bBytes);
        if (beta != 0.0)
            std::memcpy([cBuffer contents], c->buffer(), cBytes);
        else
            std::memset([cBuffer contents], 0, cBytes);

        // Stored shapes: op() is applied by the kernel's transpose flags.
        MPSMatrix* left = packedMatrices(aBuffer, static_cast<NSUInteger>(a->sizeAt(-2)),
                                        static_cast<NSUInteger>(a->sizeAt(-1)), batch);
        MPSMatrix* right = packedMatrices(bBuffer, static_cast<NSUInteger>(b->sizeAt(-2)),
                                         static_cast<NSUInteger>(b->sizeAt(-1)), batch);
        MPSMatrix* result = packedMatrices(cBuffer, M, N, batch);

        id<MTLCommandBuffer> commandBuffer = manager.createCommandBuffer();
        if (commandBuffer == nil) THROW_EXCEPTION("MPS matmul: no command buffer");
        encodeGemm(device, commandBuffer, left, transA, right, transB, result, M, N, K, alpha, beta, 0, batch);
        commitAndWait(commandBuffer);
        std::memcpy(c->buffer(), [cBuffer contents], cBytes);
    }
    return Status::OK;
}

PLATFORM_CHECK(matmul, ENGINE_MPS) {
    if (!block.isUseMPS() || !mpsUtils::MPSDeviceManager::getInstance().isAvailable()) return false;
    const auto iSize = block.getIArguments()->size();
    if (iSize > 2 && INT_ARG(2) != 0) return false;  // transZ: native operand swap
    if (iSize > 3 && INT_ARG(3) != 0) return false;  // SERIAL_FMA arithmetic
    const auto tSize = block.getTArguments()->size();
    // alpha == 0: a GEMM may skip the product, while 0 * op(x) op(y) is NaN for non-finite inputs.
    if (tSize > 0 && T_ARG(0) == 0.0) return false;
    auto a = INPUT_VARIABLE(0);
    auto b = INPUT_VARIABLE(1);
    auto c = OUTPUT_VARIABLE(0);
    if (a->dataType() != DataType::FLOAT32 || b->dataType() != DataType::FLOAT32 ||
        c->dataType() != DataType::FLOAT32) return false;
    if (a->isEmpty() || b->isEmpty() || c->isEmpty()) return false;
    const int rank = a->rankOf();
    if (rank < 2 || b->rankOf() != rank || c->rankOf() != rank) return false;
    const bool transA = iSize > 0 && INT_ARG(0) != 0;
    const bool transB = iSize > 1 && INT_ARG(1) != 0;
    const LongType M = transA ? a->sizeAt(-1) : a->sizeAt(-2);
    const LongType K = transA ? a->sizeAt(-2) : a->sizeAt(-1);
    const LongType kB = transB ? b->sizeAt(-1) : b->sizeAt(-2);
    const LongType N = transB ? b->sizeAt(-2) : b->sizeAt(-1);
    if (K != kB || c->sizeAt(-2) != M || c->sizeAt(-1) != N) return false;
    LongType batch = 1;
    for (int d = 0; d < rank - 2; d++) {
        if (a->sizeAt(d) != c->sizeAt(d) || b->sizeAt(d) != c->sizeAt(d)) return false;
        batch *= c->sizeAt(d);
    }
    if (!mpsUtils::isContiguous(*a) || !mpsUtils::isContiguous(*b) || !mpsUtils::isContiguous(*c)) return false;
    return batch * M * N * K >= kMpsMinGemmWork;
}

// ===========================================================================
// batched_gemm (generic/blas/batched_gemm.cpp + helpers/cpu/batched_gemm.cpp)
//   inputs : alpha, beta (empty, one value, or one value per entry), A_0..A_{b-1}, B_0..B_{b-1}
//   outputs: C_0..C_{b-1} [M, N], C_e = alpha_e * op(A_e) op(B_e) + beta_e * C_e; iargs transA, transB (0/1)
// Every operand is its logical [rows, cols] matrix and, as in reference BLAS, C is not read when
// beta == 0. Only 'f'-packed operands are admitted (raw column-major reading == logical shape).
// A column-major M x N block is the row-major N x M block of C^T, and
//   C^T = alpha * op(B)^T op(A)^T + beta * C^T,
// so the kernel runs row-major with left = B's buffer (rows B.sizeAt(1), cols B.sizeAt(0),
// transposeLeft = transB) and right = A's buffer (rows A.sizeAt(1), cols A.sizeAt(0),
// transposeRight = transA), result N x M, interior K. beta * C is formed on the host while staging
// C (zero, without reading C, when beta == 0), and the kernel adds the product with beta = 1, so
// the beta-term is the native one exactly.
// ===========================================================================

PLATFORM_IMPL(batched_gemm, ENGINE_MPS) {
    const int batchSize = (block.width() - 2) / 2;
    const bool transA = INT_ARG(0) != 0;
    const bool transB = INT_ARG(1) != 0;
    auto alphas = INPUT_VARIABLE(0);
    auto betas = INPUT_VARIABLE(1);
    auto firstA = INPUT_VARIABLE(2);
    auto firstB = INPUT_VARIABLE(2 + batchSize);
    const NSUInteger M = static_cast<NSUInteger>(transA ? firstA->sizeAt(1) : firstA->sizeAt(0));
    const NSUInteger K = static_cast<NSUInteger>(transA ? firstA->sizeAt(0) : firstA->sizeAt(1));
    const NSUInteger N = static_cast<NSUInteger>(transB ? firstB->sizeAt(0) : firstB->sizeAt(1));
    const NSUInteger aLength = static_cast<NSUInteger>(firstA->lengthOf());
    const NSUInteger bLength = static_cast<NSUInteger>(firstB->lengthOf());
    const NSUInteger cLength = M * N;

    std::vector<NDArray*> outputs(batchSize);
    for (int p = 0; p < batchSize; p++) outputs[p] = OUTPUT_VARIABLE(p);

    @autoreleasepool {
        auto& manager = mpsUtils::MPSDeviceManager::getInstance();
        id<MTLDevice> device = manager.getDevice();
        const NSUInteger batch = static_cast<NSUInteger>(batchSize);
        id<MTLBuffer> aBuffer = sharedBuffer(device, batch * aLength * sizeof(float));
        id<MTLBuffer> bBuffer = sharedBuffer(device, batch * bLength * sizeof(float));
        id<MTLBuffer> cBuffer = sharedBuffer(device, batch * cLength * sizeof(float));
        auto* aDevice = static_cast<float*>([aBuffer contents]);
        auto* bDevice = static_cast<float*>([bBuffer contents]);
        auto* cDevice = static_cast<float*>([cBuffer contents]);
        std::vector<float> alpha(batchSize);
        for (int p = 0; p < batchSize; p++) {
            std::memcpy(aDevice + p * aLength, INPUT_VARIABLE(2 + p)->buffer(), aLength * sizeof(float));
            std::memcpy(bDevice + p * bLength, INPUT_VARIABLE(2 + batchSize + p)->buffer(), bLength * sizeof(float));
            alpha[p] = alphas->lengthOf() == 1 ? alphas->e<float>(0) : alphas->e<float>(p);
            const float beta = betas->lengthOf() == 1 ? betas->e<float>(0) : betas->e<float>(p);
            float* staged = cDevice + p * cLength;
            if (beta == 0.0f) {
                std::memset(staged, 0, cLength * sizeof(float));
            } else {
                const float* c = outputs[p]->bufferAsT<float>();
                for (NSUInteger i = 0; i < cLength; i++) staged[i] = beta * c[i];
            }
        }

        MPSMatrix* left = packedMatrices(bBuffer, static_cast<NSUInteger>(firstB->sizeAt(1)),
                                        static_cast<NSUInteger>(firstB->sizeAt(0)), batch);
        MPSMatrix* right = packedMatrices(aBuffer, static_cast<NSUInteger>(firstA->sizeAt(1)),
                                         static_cast<NSUInteger>(firstA->sizeAt(0)), batch);
        MPSMatrix* result = packedMatrices(cBuffer, N, M, batch);

        id<MTLCommandBuffer> commandBuffer = manager.createCommandBuffer();
        if (commandBuffer == nil) THROW_EXCEPTION("MPS batched_gemm: no command buffer");
        // One kernel per run of equal alphas (a single run for the usual scalar alpha).
        for (int start = 0; start < batchSize;) {
            int end = start + 1;
            while (end < batchSize && alpha[end] == alpha[start]) end++;
            encodeGemm(device, commandBuffer, left, transB, right, transA, result, N, M, K, alpha[start], 1.0,
                       static_cast<NSUInteger>(start), static_cast<NSUInteger>(end - start));
            start = end;
        }
        commitAndWait(commandBuffer);
        for (int p = 0; p < batchSize; p++)
            std::memcpy(outputs[p]->buffer(), cDevice + p * cLength, cLength * sizeof(float));
    }
    return Status::OK;
}

PLATFORM_CHECK(batched_gemm, ENGINE_MPS) {
    if (!block.isUseMPS() || !mpsUtils::MPSDeviceManager::getInstance().isAvailable()) return false;
    if (block.width() < 4 || (block.width() - 2) % 2 != 0) return false;
    if (block.getIArguments()->size() < 2) return false;
    const auto transAArg = INT_ARG(0), transBArg = INT_ARG(1);
    if ((transAArg != 0 && transAArg != 1) || (transBArg != 0 && transBArg != 1)) return false;
    const bool transA = transAArg == 1, transB = transBArg == 1;
    const int batchSize = (block.width() - 2) / 2;

    auto alphas = INPUT_VARIABLE(0);
    auto betas = INPUT_VARIABLE(1);
    if (alphas->isEmpty() || betas->isEmpty() || !alphas->isR() || !betas->isR()) return false;
    if ((alphas->lengthOf() != 1 && alphas->lengthOf() != batchSize) ||
        (betas->lengthOf() != 1 && betas->lengthOf() != batchSize)) return false;
    // alpha == 0: native does not form the product (reference BLAS), while this kernel would form
    // 0 * (A.B) (NaN for non-finite A/B), so those entries stay with native.
    for (LongType p = 0; p < alphas->lengthOf(); p++)
        if (alphas->e<float>(p) == 0.0f) return false;

    auto firstA = INPUT_VARIABLE(2);
    auto firstB = INPUT_VARIABLE(2 + batchSize);
    if (firstA->rankOf() != 2 || firstB->rankOf() != 2) return false;
    const LongType M = transA ? firstA->sizeAt(1) : firstA->sizeAt(0);
    const LongType K = transA ? firstA->sizeAt(0) : firstA->sizeAt(1);
    const LongType kB = transB ? firstB->sizeAt(1) : firstB->sizeAt(0);
    const LongType N = transB ? firstB->sizeAt(0) : firstB->sizeAt(1);
    if (M <= 0 || N <= 0 || K <= 0 || K != kB) return false;

    const auto packedF = [](NDArray* x) { return x->ordering() == 'f' && isPackedLegacyShape(x->shapeInfo()); };
    for (int p = 0; p < batchSize; p++) {
        auto a = INPUT_VARIABLE(2 + p);
        auto b = INPUT_VARIABLE(2 + batchSize + p);
        auto c = OUTPUT_VARIABLE(p);
        if (a->dataType() != DataType::FLOAT32 || b->dataType() != DataType::FLOAT32 ||
            c->dataType() != DataType::FLOAT32) return false;
        if (!a->isSameShape(firstA) || !b->isSameShape(firstB) || c->rankOf() != 2 || c->sizeAt(0) != M ||
            c->sizeAt(1) != N) return false;
        if (!packedF(a) || !packedF(b) || !packedF(c)) return false;
    }
    return static_cast<LongType>(batchSize) * M * N * K >= kMpsMinGemmWork;
}

#endif  // HAVE_MPS

}  // namespace platforms
}  // namespace ops
}  // namespace sd
