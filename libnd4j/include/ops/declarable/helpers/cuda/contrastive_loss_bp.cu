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

#include <ops/declarable/helpers/contrastive_loss.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <helpers/DebugHelper.h>
#include <math/templatemath.h>
#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <cfloat>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

namespace sd {
namespace ops {
namespace helpers {

static constexpr int CL_BP_WARP_SIZE = 32;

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

// Accumulator/scratch type: double when T=double for precision, float otherwise.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

// Kernel 1: Similarity matrix
template <typename T>
SD_KERNEL void contrastiveBpSimKernel(
    const T* __restrict__ imageEmb,
    const T* __restrict__ textEmb,
    typename AccType<T>::type* __restrict__ sim,
    const LongType batch,
    const LongType embedDim,
    const typename AccType<T>::type temperature) {

    using AccT = typename AccType<T>::type;

    const int i = blockIdx.y;
    const int j = blockIdx.x;
    if (i >= batch || j >= batch) return;

    extern __shared__ char sharedMem[];
    AccT* warpBuf = reinterpret_cast<AccT*>(sharedMem);

    const int lane = threadIdx.x % CL_BP_WARP_SIZE;
    const int wid = threadIdx.x / CL_BP_WARP_SIZE;
    const int numWarps = (blockDim.x + CL_BP_WARP_SIZE - 1) / CL_BP_WARP_SIZE;

    AccT threadDot = static_cast<AccT>(0);
    for (LongType k = threadIdx.x; k < embedDim; k += blockDim.x)
        threadDot += static_cast<AccT>(imageEmb[i * embedDim + k]) *
                     static_cast<AccT>(textEmb[j * embedDim + k]);

    AccT dot = sd::device::blockReduceSum(threadDot, warpBuf);

    if (threadIdx.x == 0)
        sim[i * batch + j] = dot * static_cast<AccT>(temperature);
}

// Kernel 2: Row-wise softmax
template <typename AccT>
SD_KERNEL void softmaxRowKernel(
    const AccT* __restrict__ sim,
    AccT* __restrict__ prob,
    const LongType batch) {

    const int i = blockIdx.x;
    if (i >= batch) return;

    extern __shared__ char sharedMem[];
    AccT* warpBuf = reinterpret_cast<AccT*>(sharedMem);

    const int lane = threadIdx.x % CL_BP_WARP_SIZE;
    const int wid = threadIdx.x / CL_BP_WARP_SIZE;
    const int numWarps = (blockDim.x + CL_BP_WARP_SIZE - 1) / CL_BP_WARP_SIZE;

    AccT threadMax = -sd::DataTypeUtils::max<AccT>();
    for (LongType j = threadIdx.x; j < batch; j += blockDim.x)
        threadMax = sd::math::sd_max<AccT>(threadMax, sim[i * batch + j]);

    AccT rowMax = sd::device::blockAllReduceMax(threadMax, warpBuf);

    AccT threadSum = static_cast<AccT>(0);
    for (LongType j = threadIdx.x; j < batch; j += blockDim.x) {
        AccT val = sd::math::sd_exp<AccT, AccT>(sim[i * batch + j] -rowMax);
        prob[i * batch + j] = val;
        threadSum += val;
    }

    AccT rowSum = sd::device::blockAllReduceSum(threadSum, warpBuf);
    AccT sharedInvSum = static_cast<AccT>(1) / rowSum;

    for (LongType j = threadIdx.x; j < batch; j += blockDim.x)
        prob[i * batch + j] *= sharedInvSum;
}

// Kernel 3: Column-wise softmax
template <typename AccT>
SD_KERNEL void softmaxColKernel(
    const AccT* __restrict__ sim,
    AccT* __restrict__ prob,
    const LongType batch) {

    const int j = blockIdx.x;
    if (j >= batch) return;

    extern __shared__ char sharedMem[];
    AccT* warpBuf = reinterpret_cast<AccT*>(sharedMem);

    const int lane = threadIdx.x % CL_BP_WARP_SIZE;
    const int wid = threadIdx.x / CL_BP_WARP_SIZE;
    const int numWarps = (blockDim.x + CL_BP_WARP_SIZE - 1) / CL_BP_WARP_SIZE;

    AccT threadMax = -sd::DataTypeUtils::max<AccT>();
    for (LongType i = threadIdx.x; i < batch; i += blockDim.x)
        threadMax = sd::math::sd_max<AccT>(threadMax, sim[i * batch + j]);

    AccT colMax = sd::device::blockAllReduceMax(threadMax, warpBuf);

    AccT threadSum = static_cast<AccT>(0);
    for (LongType i = threadIdx.x; i < batch; i += blockDim.x) {
        AccT val = sd::math::sd_exp<AccT, AccT>(sim[i * batch + j] -colMax);
        prob[j * batch + i] = val;
        threadSum += val;
    }

    AccT colSum = sd::device::blockAllReduceSum(threadSum, warpBuf);
    AccT sharedInvSum = static_cast<AccT>(1) / colSum;

    for (LongType i = threadIdx.x; i < batch; i += blockDim.x)
        prob[j * batch + i] *= sharedInvSum;
}

// Kernel 4: Compute embedding gradients
template <typename T>
SD_KERNEL void contrastiveGradKernel(
    const typename AccType<T>::type* __restrict__ probRow,
    const typename AccType<T>::type* __restrict__ probCol,
    const T* __restrict__ otherEmb,
    T* __restrict__ dLdEmb,
    const LongType batch,
    const LongType embedDim,
    const typename AccType<T>::type temperature,
    const typename AccType<T>::type invTwoBatch,
    const bool isImageGrad) {

    using AccT = typename AccType<T>::type;

    const LongType total = batch * embedDim;
    for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<LongType>(blockDim.x) * gridDim.x) {

        const int i = idx / embedDim;
        const int k = idx % embedDim;

        AccT grad = static_cast<AccT>(0);
        for (LongType j = 0; j < batch; j++) {
            AccT rowG, colG;
            if (isImageGrad) {
                rowG = probRow[i * batch + j] - (i == j ? static_cast<AccT>(1) : static_cast<AccT>(0));
                colG = probCol[j * batch + i] - (i == j ? static_cast<AccT>(1) : static_cast<AccT>(0));
            } else {
                rowG = probRow[j * batch + i] - (i == j ? static_cast<AccT>(1) : static_cast<AccT>(0));
                colG = probCol[i * batch + j] - (i == j ? static_cast<AccT>(1) : static_cast<AccT>(0));
            }
            AccT gradSim = (rowG + colG) * static_cast<AccT>(invTwoBatch);
            grad += gradSim * static_cast<AccT>(otherEmb[j * embedDim + k]);
        }
        dLdEmb[idx] = static_cast<T>(grad * static_cast<AccT>(temperature));
    }
}

template <typename T>
void contrastiveLossBpCudaLauncher(const cudaStream_t* stream,
                                    const void* vImageEmb, const void* vTextEmb,
                                    void* vDLdImage, void* vDLdText,
                                    void* vSim, void* vProbRow, void* vProbCol,
                                    LongType batch, LongType embedDim,
                                    double temperature, dim3 simDims, dim3 smDims, dim3 gradDims) {
    auto imageEmb = reinterpret_cast<const T*>(vImageEmb);
    auto textEmb = reinterpret_cast<const T*>(vTextEmb);
    auto dLdImage = reinterpret_cast<T*>(vDLdImage);
    auto dLdText = reinterpret_cast<T*>(vDLdText);
    using AccT = typename AccType<T>::type;
    auto sim = reinterpret_cast<AccT*>(vSim);
    auto probRow = reinterpret_cast<AccT*>(vProbRow);
    auto probCol = reinterpret_cast<AccT*>(vProbCol);

    double invTwoBatch = 1.0 / (2.0 * batch);

    // Similarity matrix: the block cap is the named y; the warp-rounded block for a short embedding is kept.
    {
        int simThreads = static_cast<int>(simDims.y);
        if (embedDim < simThreads) {
            simThreads = ((embedDim + CL_BP_WARP_SIZE - 1) / CL_BP_WARP_SIZE) * CL_BP_WARP_SIZE;
            if (simThreads < CL_BP_WARP_SIZE) simThreads = CL_BP_WARP_SIZE;
        }
        int numWarps = (simThreads + CL_BP_WARP_SIZE - 1) / CL_BP_WARP_SIZE;
        const size_t simShared = std::max<size_t>(numWarps * sizeof(AccT), simDims.z);
        dim3 grid(simDims.x, simDims.x);
        contrastiveBpSimKernel<T><<<grid, simThreads, simShared, *stream>>>(
            imageEmb, textEmb, sim, batch, embedDim, temperature);
        DebugHelper::checkGlobalErrorCode("contrastiveBpSim failed");
    }

    // Softmax row and column
    {
        int smThreads = static_cast<int>(smDims.y);
        if (batch < smThreads) {
            smThreads = ((batch + CL_BP_WARP_SIZE - 1) / CL_BP_WARP_SIZE) * CL_BP_WARP_SIZE;
            if (smThreads < CL_BP_WARP_SIZE) smThreads = CL_BP_WARP_SIZE;
        }
        int numWarps = (smThreads + CL_BP_WARP_SIZE - 1) / CL_BP_WARP_SIZE;
        size_t sharedSize = std::max<size_t>(numWarps * sizeof(AccT), smDims.z);

        softmaxRowKernel<AccT><<<smDims.x, smThreads, sharedSize, *stream>>>(sim, probRow, batch);
        DebugHelper::checkGlobalErrorCode("softmaxRow failed");

        softmaxColKernel<AccT><<<smDims.x, smThreads, sharedSize, *stream>>>(sim, probCol, batch);
        DebugHelper::checkGlobalErrorCode("softmaxCol failed");
    }

    // Gradients (grid-strided kernel: gradDims comes from getGridStrideLaunchDims over batch*embedDim)
    {
        contrastiveGradKernel<T><<<gradDims.x, gradDims.y, gradDims.z, *stream>>>(
            probRow, probCol, textEmb, dLdImage,
            batch, embedDim, temperature, invTwoBatch, true);
        DebugHelper::checkGlobalErrorCode("contrastiveGradImage failed");

        contrastiveGradKernel<T><<<gradDims.x, gradDims.y, gradDims.z, *stream>>>(
            probRow, probCol, imageEmb, dLdText,
            batch, embedDim, temperature, invTwoBatch, false);
        DebugHelper::checkGlobalErrorCode("contrastiveGradText failed");
    }
}

BUILD_SINGLE_TEMPLATE(void contrastiveLossBpCudaLauncher,
                     (const cudaStream_t* stream,
                      const void* vImageEmb, const void* vTextEmb,
                      void* vDLdImage, void* vDLdText,
                      void* vSim, void* vProbRow, void* vProbCol,
                      LongType batch, LongType embedDim, double temperature, dim3 simDims, dim3 smDims, dim3 gradDims),
                     SD_FLOAT_TYPES);

void contrastiveLossBp(NDArray* imageEmbeddings, NDArray* textEmbeddings,
                        NDArray* dLdImage, NDArray* dLdText,
                        double temperature, LaunchContext* context) {
    auto batch = imageEmbeddings->sizeAt(0);
    auto embedDim = imageEmbeddings->sizeAt(1);
    auto stream = context->getCudaStream();

    // Named geometry is validated before the temps are allocated and before any bracket opens.
    const dim3 simDims = namedBlockDims("contrastive_loss_rows", batch, CL_BP_WARP_SIZE, 1024, CL_BP_WARP_SIZE);
    const dim3 smDims = namedBlockDims("contrastive_loss_rows", batch, CL_BP_WARP_SIZE, 1024, CL_BP_WARP_SIZE);
    const dim3 gradDims = getGridStrideLaunchDims("contrastive_loss_grad", batch * embedDim);

    auto accDtype = imageEmbeddings->dataType() == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
    auto sim = NDArrayFactory::create('c', {batch, batch}, accDtype, context);
    auto probRow = NDArrayFactory::create('c', {batch, batch}, accDtype, context);
    auto probCol = NDArrayFactory::create('c', {batch, batch}, accDtype, context);

    // sim / probRow / probCol are written by one kernel and read by the next: they belong in the lists.
    NDArray::prepareSpecialUse({dLdImage, dLdText, sim, probRow, probCol}, {imageEmbeddings, textEmbeddings});

    BUILD_SINGLE_SELECTOR(imageEmbeddings->dataType(), contrastiveLossBpCudaLauncher,
                         (stream,
                          imageEmbeddings->specialBuffer(), textEmbeddings->specialBuffer(),
                          dLdImage->specialBuffer(), dLdText->specialBuffer(),
                          sim->specialBuffer(), probRow->specialBuffer(), probCol->specialBuffer(),
                          batch, embedDim, temperature, simDims, smDims, gradDims),
                         SD_FLOAT_TYPES);

    NDArray::registerSpecialUse({dLdImage, dLdText, sim, probRow, probCol}, {imageEmbeddings, textEmbeddings});

    delete sim;
    delete probRow;
    delete probCol;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
