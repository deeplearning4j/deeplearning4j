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
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <helpers/DebugHelper.h>
#include <math/templatemath.h>
#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <cfloat>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

namespace sd {
namespace ops {
namespace helpers {

static constexpr int CL_WARP_SIZE = 32;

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

// Accumulator/scratch type: the DOUBLE_OR_FLOAT32 accumulator over T
// (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cpu/contrastive_loss.cpp takes. The
// similarity/probability scratch buffers follow this type so double inputs are not narrowed to float.
template <typename T>
struct AccType { using type = kernelspec::DoubleOrFloat32AccT<T>; };

// Kernel 1: Compute similarity matrix: sim[i][j] = dot(image[i], text[j]) * temperature
template <typename T>
SD_KERNEL void contrastiveSimKernel(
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

    const int lane = threadIdx.x % CL_WARP_SIZE;
    const int wid = threadIdx.x / CL_WARP_SIZE;
    const int numWarps = (blockDim.x + CL_WARP_SIZE - 1) / CL_WARP_SIZE;

    AccT threadDot = static_cast<AccT>(0);
    for (LongType k = threadIdx.x; k < embedDim; k += blockDim.x)
        threadDot += static_cast<AccT>(imageEmb[i * embedDim + k]) *
                     static_cast<AccT>(textEmb[j * embedDim + k]);

    AccT dot = sd::device::blockReduceSum(threadDot, warpBuf);

    if (threadIdx.x == 0)
        sim[i * batch + j] = dot * static_cast<AccT>(temperature);
}

// Kernel 2: Row-wise softmax + cross-entropy loss for one row
// Returns -log(softmax[target]) where target = row index (diagonal)
template <typename AccT>
SD_KERNEL void contrastiveRowCEKernel(
    const AccT* __restrict__ sim,
    AccT* __restrict__ rowLosses,
    const LongType batch) {

    const int i = blockIdx.x;
    if (i >= batch) return;

    extern __shared__ char sharedMem[];
    AccT* warpBuf = reinterpret_cast<AccT*>(sharedMem);

    // Find max
    AccT threadMax = -sd::DataTypeUtils::max<AccT>();
    for (LongType j = threadIdx.x; j < batch; j += blockDim.x)
        threadMax = sd::math::sd_max<AccT>(threadMax, sim[i * batch + j]);

    AccT rowMax = sd::device::blockAllReduceMax(threadMax, warpBuf);

    // Compute sum of exp
    AccT threadSum = static_cast<AccT>(0);
    for (LongType j = threadIdx.x; j < batch; j += blockDim.x)
        threadSum += sd::math::sd_exp<AccT, AccT>(sim[i * batch + j] - rowMax);

    AccT rowSum = sd::device::blockReduceSum(threadSum, warpBuf);

    // CE = -log(exp(sim[i,i] - max) / sum) = -(sim[i,i] - max) + log(sum)
    if (threadIdx.x == 0) {
        AccT logSum = sd::math::sd_log<AccT, AccT>(rowSum);
        rowLosses[i] = -(sim[i * batch + i] - rowMax) + logSum;
    }
}

// Kernel 3: Column-wise CE loss
template <typename AccT>
SD_KERNEL void contrastiveColCEKernel(
    const AccT* __restrict__ sim,
    AccT* __restrict__ colLosses,
    const LongType batch) {

    const int j = blockIdx.x;
    if (j >= batch) return;

    extern __shared__ char sharedMem[];
    AccT* warpBuf = reinterpret_cast<AccT*>(sharedMem);

    AccT threadMax = -sd::DataTypeUtils::max<AccT>();
    for (LongType i = threadIdx.x; i < batch; i += blockDim.x)
        threadMax = sd::math::sd_max<AccT>(threadMax, sim[i * batch + j]);

    AccT colMax = sd::device::blockAllReduceMax(threadMax, warpBuf);

    AccT threadSum = static_cast<AccT>(0);
    for (LongType i = threadIdx.x; i < batch; i += blockDim.x)
        threadSum += sd::math::sd_exp<AccT, AccT>(sim[i * batch + j] - colMax);

    AccT colSum = sd::device::blockReduceSum(threadSum, warpBuf);

    if (threadIdx.x == 0) {
        AccT logSum = sd::math::sd_log<AccT, AccT>(colSum);
        colLosses[j] = -(sim[j * batch + j] - colMax) + logSum;
    }
}

// Kernel 4: Sum losses and average
template <typename T>
SD_KERNEL void contrastiveSumLossKernel(
    const typename AccType<T>::type* __restrict__ rowLosses,
    const typename AccType<T>::type* __restrict__ colLosses,
    T* __restrict__ output,
    const LongType batch) {

    using AccT = typename AccType<T>::type;
    AccT total = static_cast<AccT>(0);
    for (LongType i = threadIdx.x; i < batch; i += blockDim.x) {
        total += rowLosses[i] + colLosses[i];
    }

    // Simple warp reduction
    total = sd::device::warpReduceSum(total);

    if (threadIdx.x == 0)
        output[0] = static_cast<T>(total / static_cast<AccT>(2 * batch));
}

template <typename T>
void contrastiveLossCudaLauncher(const cudaStream_t* stream,
                                  const void* vImageEmb, const void* vTextEmb,
                                  void* vOutput, void* vSim,
                                  void* vRowLosses, void* vColLosses,
                                  LongType batch, LongType embedDim,
                                  double temperature, dim3 simDims, dim3 rowDims, dim3 sumDims) {
    auto imageEmb = reinterpret_cast<const T*>(vImageEmb);
    auto textEmb = reinterpret_cast<const T*>(vTextEmb);
    using AccT = typename AccType<T>::type;
    auto sim = reinterpret_cast<AccT*>(vSim);
    auto rowLosses = reinterpret_cast<AccT*>(vRowLosses);
    auto colLosses = reinterpret_cast<AccT*>(vColLosses);
    auto output = reinterpret_cast<T*>(vOutput);

    // Similarity matrix: the block cap is the named y; the warp-rounded block for a short embedding is kept.
    {
        int simThreads = static_cast<int>(simDims.y);
        if (embedDim < simThreads) {
            simThreads = ((embedDim + CL_WARP_SIZE - 1) / CL_WARP_SIZE) * CL_WARP_SIZE;
            if (simThreads < CL_WARP_SIZE) simThreads = CL_WARP_SIZE;
        }
        int numWarps = (simThreads + CL_WARP_SIZE - 1) / CL_WARP_SIZE;
        const size_t simShared = std::max<size_t>(numWarps * sizeof(AccT), simDims.z);
        dim3 grid(simDims.x, simDims.x);
        contrastiveSimKernel<T><<<grid, simThreads, simShared, *stream>>>(
            imageEmb, textEmb, sim, batch, embedDim, temperature);
        DebugHelper::checkGlobalErrorCode("contrastiveSim failed");
    }

    // Row-wise and column-wise CE
    {
        int smThreads = static_cast<int>(rowDims.y);
        if (batch < smThreads) {
            smThreads = ((batch + CL_WARP_SIZE - 1) / CL_WARP_SIZE) * CL_WARP_SIZE;
            if (smThreads < CL_WARP_SIZE) smThreads = CL_WARP_SIZE;
        }
        int numWarps = (smThreads + CL_WARP_SIZE - 1) / CL_WARP_SIZE;
        size_t sharedSize = std::max<size_t>(numWarps * sizeof(AccT), rowDims.z);

        contrastiveRowCEKernel<AccT><<<rowDims.x, smThreads, sharedSize, *stream>>>(
            sim, rowLosses, batch);
        DebugHelper::checkGlobalErrorCode("contrastiveRowCE failed");

        contrastiveColCEKernel<AccT><<<rowDims.x, smThreads, sharedSize, *stream>>>(
            sim, colLosses, batch);
        DebugHelper::checkGlobalErrorCode("contrastiveColCE failed");
    }

    // Sum and average: one warp (warpReduceSum is a full-mask shuffle), validated to be exactly 32 wide.
    contrastiveSumLossKernel<T><<<sumDims.x, sumDims.y, sumDims.z, *stream>>>(
        rowLosses, colLosses, output, batch);
    DebugHelper::checkGlobalErrorCode("contrastiveSumLoss failed");
}

BUILD_SINGLE_TEMPLATE(void contrastiveLossCudaLauncher,
                      (const cudaStream_t* stream,
                       const void* vImageEmb, const void* vTextEmb,
                       void* vOutput, void* vSim,
                       void* vRowLosses, void* vColLosses,
                       LongType batch, LongType embedDim, double temperature, dim3 simDims, dim3 rowDims, dim3 sumDims),
                      SD_FLOAT_TYPES);

void contrastiveLoss(NDArray* imageEmbeddings, NDArray* textEmbeddings,
                      NDArray* output, double temperature,
                      LaunchContext* context) {
    auto batch = imageEmbeddings->sizeAt(0);
    auto embedDim = imageEmbeddings->sizeAt(1);
    auto stream = context->getCudaStream();

    // Named geometry is validated before the temps are allocated and before any bracket opens (a THROW here leaks
    // nothing and leaves no registered-but-unlaunched state).
    const dim3 simDims = namedBlockDims("contrastive_loss_rows", batch, CL_WARP_SIZE, 1024, CL_WARP_SIZE);
    const dim3 rowDims = namedBlockDims("contrastive_loss_rows", batch, CL_WARP_SIZE, 1024, CL_WARP_SIZE);
    const dim3 sumDims = namedBlockDims("single_warp_fold", 1, CL_WARP_SIZE, CL_WARP_SIZE, CL_WARP_SIZE);

    auto accDtype = imageEmbeddings->dataType() == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
    auto sim = NDArrayFactory::create('c', {batch, batch}, accDtype, context);
    auto rowLosses = NDArrayFactory::create('c', {batch}, accDtype, context);
    auto colLosses = NDArrayFactory::create('c', {batch}, accDtype, context);

    // sim / rowLosses / colLosses are written by the kernels and read by later kernels: they belong in the lists.
    NDArray::prepareSpecialUse({output, sim, rowLosses, colLosses}, {imageEmbeddings, textEmbeddings});

    BUILD_SINGLE_SELECTOR(imageEmbeddings->dataType(), contrastiveLossCudaLauncher,
                          (stream,
                           imageEmbeddings->specialBuffer(), textEmbeddings->specialBuffer(),
                           output->specialBuffer(), sim->specialBuffer(),
                           rowLosses->specialBuffer(), colLosses->specialBuffer(),
                           batch, embedDim, temperature, simDims, rowDims, sumDims),
                          SD_FLOAT_TYPES);

    NDArray::registerSpecialUse({output, sim, rowLosses, colLosses}, {imageEmbeddings, textEmbeddings});

    delete sim;
    delete rowLosses;
    delete colLosses;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
