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

#include <ops/declarable/helpers/two_way_cross_attention.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <math/templatemath.h>
#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <cfloat>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <ops/declarable/helpers/cuda/two_way_cross_attention_rows.cuh>

namespace sd {
namespace ops {
namespace helpers {

static constexpr int TWA_WARP_SIZE = 32;

// Named geometry for a one-block-per-item kernel: x = grid cap, y = block, z = shared-memory floor (LaunchDims.h).
// The kernel does not stride over blocks and block-reduces, so an environment-overridden axis it cannot honour is
// rejected here (fail closed, never clamped) -- before any prepareSpecialUse bracket opens.
static dim3 namedBlockDims(const char* key, LongType blocks, int minBlock, int maxBlock, int quantum) {
  const dim3 named = getLaunchDims(key);
  const int block = static_cast<int>(named.y);
  if (block < minBlock || block > maxBlock || block % quantum != 0)
    THROW_EXCEPTION((std::string(key) + ": block " + std::to_string(block) + " must be a multiple of " +
                     std::to_string(quantum) + " in [" + std::to_string(minBlock) + ", " + std::to_string(maxBlock) +
                     "]").c_str());
  if (static_cast<int>(named.z) < 0 || named.z > 48u * 1024u)
    THROW_EXCEPTION((std::string(key) + ": shared-memory floor " + std::to_string(static_cast<int>(named.z)) +
                     " must be in [0, 49152]").c_str());
  if (blocks > static_cast<LongType>(named.x))
    THROW_EXCEPTION((std::string(key) + ": grid cap " + std::to_string(named.x) + " does not cover " +
                     std::to_string(blocks) + " blocks; the kernel maps one block per item and does not stride")
                        .c_str());
  return dim3(static_cast<unsigned int>(blocks), named.y, named.z);
}

// A block of a whole number of warps for a reduction over n elements, at most `cap` threads (the .cuh helper
// twoWayCrossAttentionThreads(n) is this with cap == 256).
static int twoWayCrossAttentionThreadsCapped(LongType n, int cap) {
  if (n >= cap) return cap;
  const int threads = static_cast<int>((n + TWA_WARP_SIZE - 1) / TWA_WARP_SIZE) * TWA_WARP_SIZE;
  return threads < TWA_WARP_SIZE ? TWA_WARP_SIZE : threads;
}

// Accumulator/scratch type: double when T=double for precision, float otherwise.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

// The logits and their row softmax: twoWayCrossAttentionLogitsKernel / twoWayCrossAttentionSoftmaxKernel
// (two_way_cross_attention_rows.cuh), shared with the backward's recompute.

// Kernel: Output = attnWeights @ V
// output[i][d] = sum_j(attnWeights[i][j] * V[j][d])
// Uses a 16x16 shared-memory tiled GEMM when blockDim.x == 256 (exact ascending j order = 0-ULP identical,
// 16x fewer global HBM loads of attnWeights and V), with grid-stride scalar fallback for custom block sizes.
template <typename T>
SD_KERNEL void crossAttnOutputKernel(
    const typename AccType<T>::type* __restrict__ attnWeights,
    const T* __restrict__ V,
    T* __restrict__ output,
    const LongType qLen,
    const LongType kLen,
    const LongType dim) {

    using AccT = typename AccType<T>::type;

    if (blockDim.x == 256) {
        constexpr int TILE = 16;
        __shared__ AccT sA[TILE][TILE + 1];
        __shared__ AccT sB[TILE][TILE + 1];

        const int ty = static_cast<int>(threadIdx.x) >> 4;
        const int tx = static_cast<int>(threadIdx.x) & 15;
        const LongType tilesM = (qLen + TILE - 1) / TILE;
        const LongType tilesN = (dim + TILE - 1) / TILE;
        const LongType numTiles = tilesM * tilesN;

        for (LongType tileIdx = blockIdx.x; tileIdx < numTiles; tileIdx += gridDim.x) {
            const LongType tileRow = tileIdx / tilesN;
            const LongType tileCol = tileIdx % tilesN;
            const LongType i = tileRow * TILE + ty;
            const LongType d = tileCol * TILE + tx;

            AccT acc = static_cast<AccT>(0);
            for (LongType jBase = 0; jBase < kLen; jBase += TILE) {
                const LongType jA = jBase + tx;
                sA[ty][tx] = (i < qLen && jA < kLen) ? attnWeights[i * kLen + jA] : static_cast<AccT>(0);
                const LongType jB = jBase + ty;
                sB[ty][tx] = (jB < kLen && d < dim) ? static_cast<AccT>(V[jB * dim + d]) : static_cast<AccT>(0);
                __syncthreads();

                const int tileK = (kLen - jBase < TILE) ? static_cast<int>(kLen - jBase) : TILE;
                for (int k = 0; k < tileK; ++k) {
                    acc += sA[ty][k] * sB[k][tx];
                }
                __syncthreads();
            }

            if (i < qLen && d < dim) {
                output[i * dim + d] = static_cast<T>(acc);
            }
        }
        return;
    }

    const LongType total = qLen * dim;
    for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<LongType>(blockDim.x) * gridDim.x) {
        const LongType i = idx / dim;
        const LongType d = idx % dim;

        AccT acc = static_cast<AccT>(0);
        for (LongType j = 0; j < kLen; j++) {
            acc += attnWeights[i * kLen + j] * static_cast<AccT>(V[j * dim + d]);
        }
        output[i * dim + d] = static_cast<T>(acc);
    }
}

template <typename T>
void twoWayCrossAttentionCudaLauncher(const cudaStream_t* stream,
                                       const void* vTokenQ, const void* vTokenK, const void* vTokenV,
                                       const void* vImageQ, const void* vImageK, const void* vImageV,
                                       void* vTokenOut, void* vImageOut,
                                       void* vLogits1, void* vLogits2,
                                       LongType tokenLen, LongType imageLen, LongType dim,
                                       double scale, dim3 dotDims, dim3 rowDims, dim3 tokDims, dim3 imgDims) {
    auto tokenQ = reinterpret_cast<const T*>(vTokenQ);
    auto tokenK = reinterpret_cast<const T*>(vTokenK);
    auto tokenV = reinterpret_cast<const T*>(vTokenV);
    auto imageQ = reinterpret_cast<const T*>(vImageQ);
    auto imageK = reinterpret_cast<const T*>(vImageK);
    auto imageV = reinterpret_cast<const T*>(vImageV);
    auto tokenOut = reinterpret_cast<T*>(vTokenOut);
    auto imageOut = reinterpret_cast<T*>(vImageOut);
    using AccT = typename AccType<T>::type;
    auto logits1 = reinterpret_cast<AccT*>(vLogits1);
    auto logits2 = reinterpret_cast<AccT*>(vLogits2);

    // dotDims / rowDims / tokDims / imgDims were validated by the public entry before the bracket opened. The dot block cap is the
    // named y; a short embedding keeps its warp-rounded block.
    int dotThreads = static_cast<int>(dotDims.y);
    if (dim < dotThreads) {
        dotThreads = ((dim + TWA_WARP_SIZE - 1) / TWA_WARP_SIZE) * TWA_WARP_SIZE;
        if (dotThreads < TWA_WARP_SIZE) dotThreads = TWA_WARP_SIZE;
    }
    int numWarps = (dotThreads + TWA_WARP_SIZE - 1) / TWA_WARP_SIZE;
    size_t sharedSize = std::max<size_t>(numWarps * sizeof(AccT), dotDims.z);

    // Direction 1: token attends to image
    // logits1 = tokenQ @ imageK^T * scale
    {
        dim3 grid1(imageLen, tokenLen);
        twoWayCrossAttentionLogitsKernel<T><<<grid1, dotThreads, sharedSize, *stream>>>(
            tokenQ, imageK, logits1, tokenLen, imageLen, dim, scale);
        DebugHelper::checkGlobalErrorCode("crossAttnLogits1 failed");

        const int smThreads = twoWayCrossAttentionThreadsCapped(imageLen, static_cast<int>(rowDims.y));
        const int smWarps = (smThreads + TWA_WARP_SIZE - 1) / TWA_WARP_SIZE;
        twoWayCrossAttentionSoftmaxKernel<AccT><<<tokenLen, smThreads,
            std::max<size_t>(smWarps * sizeof(AccT), rowDims.z), *stream>>>(
            logits1, tokenLen, imageLen);
        DebugHelper::checkGlobalErrorCode("crossAttnSoftmax1 failed");

        crossAttnOutputKernel<T><<<tokDims.x, tokDims.y, tokDims.z, *stream>>>(
            logits1, imageV, tokenOut, tokenLen, imageLen, dim);
        DebugHelper::checkGlobalErrorCode("crossAttnOutput1 failed");
    }

    // Direction 2: image attends to token
    // logits2 = imageQ @ tokenK^T * scale
    {
        dim3 grid2(tokenLen, imageLen);
        twoWayCrossAttentionLogitsKernel<T><<<grid2, dotThreads, sharedSize, *stream>>>(
            imageQ, tokenK, logits2, imageLen, tokenLen, dim, scale);
        DebugHelper::checkGlobalErrorCode("crossAttnLogits2 failed");

        const int smThreads = twoWayCrossAttentionThreadsCapped(tokenLen, static_cast<int>(rowDims.y));
        const int smWarps = (smThreads + TWA_WARP_SIZE - 1) / TWA_WARP_SIZE;
        twoWayCrossAttentionSoftmaxKernel<AccT><<<imageLen, smThreads,
            std::max<size_t>(smWarps * sizeof(AccT), rowDims.z), *stream>>>(
            logits2, imageLen, tokenLen);
        DebugHelper::checkGlobalErrorCode("crossAttnSoftmax2 failed");

        crossAttnOutputKernel<T><<<imgDims.x, imgDims.y, imgDims.z, *stream>>>(
            logits2, tokenV, imageOut, imageLen, tokenLen, dim);
        DebugHelper::checkGlobalErrorCode("crossAttnOutput2 failed");
    }
}

BUILD_SINGLE_TEMPLATE(void twoWayCrossAttentionCudaLauncher,
                      (const cudaStream_t* stream,
                       const void* vTokenQ, const void* vTokenK, const void* vTokenV,
                       const void* vImageQ, const void* vImageK, const void* vImageV,
                       void* vTokenOut, void* vImageOut,
                       void* vLogits1, void* vLogits2,
                       LongType tokenLen, LongType imageLen, LongType dim, double scale,
                       dim3 dotDims, dim3 rowDims, dim3 tokDims, dim3 imgDims),
                      SD_FLOAT_TYPES);

static bool isContiguousC(NDArray* a) {
    if (a == nullptr || a->lengthOf() == 0) return true;
    if (a->offset() != 0) return false;
    const int r = a->rankOf();
    if (r == 0) return true;
    LongType expected = 1;
    for (int d = r - 1; d >= 0; --d) {
        const LongType s = a->sizeAt(d);
        if (s > 1 && a->strideAt(d) != expected) return false;
        expected *= s;
    }
    return true;
}

static NDArray* allocDenseC(NDArray* out, LaunchContext* context) {
    std::vector<LongType> dims(static_cast<size_t>(out->rankOf()));
    for (int d = 0; d < out->rankOf(); ++d) dims[static_cast<size_t>(d)] = out->sizeAt(d);
    return NDArrayFactory::create('c', dims, out->dataType(), context);
}

void twoWayCrossAttention(NDArray* tokenQuery, NDArray* tokenKey,
                           NDArray* tokenValue, NDArray* imageQuery,
                           NDArray* imageKey, NDArray* imageValue,
                           NDArray* tokenOutput, NDArray* imageOutput,
                           double scale, LaunchContext* context) {
    auto rank = tokenQuery->rankOf();
    auto stream = context->getCudaStream();

    // rank 2: [seq, dim]; rank 3: [batch, seq, dim] (each batch is processed via pointer arithmetic).
    const LongType batchSize = rank == 2 ? 1 : tokenQuery->sizeAt(0);
    const LongType tokenLen = tokenQuery->sizeAt(rank == 2 ? 0 : 1);
    const LongType imageLen = imageQuery->sizeAt(rank == 2 ? 0 : 1);
    const LongType dim = tokenQuery->sizeAt(rank == 2 ? 1 : 2);

    // Every named geometry is validated before the temps are allocated and before the bracket opens.
    const LongType longerSide = tokenLen > imageLen ? tokenLen : imageLen;
    const dim3 dotDims = namedBlockDims("two_way_cross_attention_rows", longerSide, 32, 1024, 32);
    const dim3 rowDims = namedBlockDims("two_way_cross_attention_rows", longerSide, 32, 1024, 32);
    const dim3 tokDims = getGridStrideLaunchDims("two_way_cross_attention_map", tokenLen * dim);
    const dim3 imgDims = getGridStrideLaunchDims("two_way_cross_attention_map", imageLen * dim);

    auto accDtype = tokenQuery->dataType() == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;

    NDArray* tqC = isContiguousC(tokenQuery) ? tokenQuery : tokenQuery->dup('c');
    NDArray* tkC = isContiguousC(tokenKey) ? tokenKey : tokenKey->dup('c');
    NDArray* tvC = isContiguousC(tokenValue) ? tokenValue : tokenValue->dup('c');
    NDArray* iqC = isContiguousC(imageQuery) ? imageQuery : imageQuery->dup('c');
    NDArray* ikC = isContiguousC(imageKey) ? imageKey : imageKey->dup('c');
    NDArray* ivC = isContiguousC(imageValue) ? imageValue : imageValue->dup('c');
    const bool tokOutCopy = !isContiguousC(tokenOutput);
    const bool imgOutCopy = !isContiguousC(imageOutput);
    NDArray* tokOutC = tokOutCopy ? allocDenseC(tokenOutput, context) : tokenOutput;
    NDArray* imgOutC = imgOutCopy ? allocDenseC(imageOutput, context) : imageOutput;

    // The logits temps are written and read by the kernels: they are created BEFORE the bracket and listed in it. One pair
    // serves every batch (a single stream orders batch b+1's logits kernel after batch b's output kernel).
    auto logits1 = NDArrayFactory::create('c', {tokenLen, imageLen}, accDtype, context);
    auto logits2 = NDArrayFactory::create('c', {imageLen, tokenLen}, accDtype, context);

    NDArray::prepareSpecialUse({tokOutC, imgOutC, logits1, logits2},
                               {tqC, tkC, tvC, iqC, ikC, ivC});

    if (rank == 2) {
        BUILD_SINGLE_SELECTOR(tqC->dataType(), twoWayCrossAttentionCudaLauncher,
                              (stream,
                               tqC->specialBuffer(), tkC->specialBuffer(),
                               tvC->specialBuffer(),
                               iqC->specialBuffer(), ikC->specialBuffer(),
                               ivC->specialBuffer(),
                               tokOutC->specialBuffer(), imgOutC->specialBuffer(),
                               logits1->specialBuffer(), logits2->specialBuffer(),
                               tokenLen, imageLen, dim, scale, dotDims, rowDims, tokDims, imgDims),
                              SD_FLOAT_TYPES);
    } else {
        auto elemSize = tqC->sizeOfT();
        LongType tokenSliceSize = tokenLen * dim;
        LongType imageSliceSize = imageLen * dim;

        auto dt = tqC->dataType();

        for (LongType b = 0; b < batchSize; b++) {
            LongType tokOff = b * tokenSliceSize * elemSize;
            LongType imgOff = b * imageSliceSize * elemSize;

            const void* tQBuf = static_cast<const int8_t*>(tqC->specialBuffer()) + tokOff;
            const void* tKBuf = static_cast<const int8_t*>(tkC->specialBuffer()) + tokOff;
            const void* tVBuf = static_cast<const int8_t*>(tvC->specialBuffer()) + tokOff;
            const void* iQBuf = static_cast<const int8_t*>(iqC->specialBuffer()) + imgOff;
            const void* iKBuf = static_cast<const int8_t*>(ikC->specialBuffer()) + imgOff;
            const void* iVBuf = static_cast<const int8_t*>(ivC->specialBuffer()) + imgOff;
            void* tOutBuf = static_cast<int8_t*>(tokOutC->specialBuffer()) + tokOff;
            void* iOutBuf = static_cast<int8_t*>(imgOutC->specialBuffer()) + imgOff;

            BUILD_SINGLE_SELECTOR(dt, twoWayCrossAttentionCudaLauncher,
                                  (stream,
                                   tQBuf, tKBuf, tVBuf,
                                   iQBuf, iKBuf, iVBuf,
                                   tOutBuf, iOutBuf,
                                   logits1->specialBuffer(), logits2->specialBuffer(),
                                   tokenLen, imageLen, dim, scale, dotDims, rowDims, tokDims, imgDims),
                                  SD_FLOAT_TYPES);
        }
    }

    NDArray::registerSpecialUse({tokOutC, imgOutC, logits1, logits2},
                                {tqC, tkC, tvC, iqC, ikC, ivC});

    if (tokOutCopy) {
        tokenOutput->assign(tokOutC);
        MmulHelper::deleteTemporary(tokOutC);
    }
    if (imgOutCopy) {
        imageOutput->assign(imgOutC);
        MmulHelper::deleteTemporary(imgOutC);
    }
    if (tqC != tokenQuery) MmulHelper::deleteTemporary(tqC);
    if (tkC != tokenKey) MmulHelper::deleteTemporary(tkC);
    if (tvC != tokenValue) MmulHelper::deleteTemporary(tvC);
    if (iqC != imageQuery) MmulHelper::deleteTemporary(iqC);
    if (ikC != imageKey) MmulHelper::deleteTemporary(ikC);
    if (ivC != imageValue) MmulHelper::deleteTemporary(ivC);

    // the kernels enqueued above read and write the logits: retire them on the stream, not by a plain delete
    MmulHelper::deleteTemporary(logits1);
    MmulHelper::deleteTemporary(logits2);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
