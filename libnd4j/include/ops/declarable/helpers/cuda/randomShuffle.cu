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
// @author Yurii Shyrma (iuriish@yahoo.com)
// implemented algorithm is GPU adaptation of algorithm described in following article:
// "MergeShuffle: A Very Fast, Parallel Random Permutation Algorithm", https://arxiv.org/abs/1508.03167
//
#include <array/ResultSet.h>
#include <execution/Threads.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/transforms.h>

#include <numeric>

#include "execution/cuda/LaunchDims.h"


namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////
template <typename T>
static SD_KERNEL void fisherYatesCuda(graph::RandomGenerator* rng, void* vx, const LongType ews,
                                      const LongType len, const int power) {
  T* x = reinterpret_cast<T*>(vx);

  __shared__ T *shmem, temp;
  __shared__ LongType ind, blockOffset, lenPerBlock;

  if (threadIdx.x == 0) {
    extern __shared__ unsigned char sharedMemory[];
    shmem = reinterpret_cast<T*>(sharedMemory);

    blockOffset = (len * blockIdx.x) >> power;
    lenPerBlock = ((len * (blockIdx.x + 1)) >> power) - blockOffset;
    ind = blockOffset;
  }
  __syncthreads();

  // copy from global memory to shared memory
  if (threadIdx.x < lenPerBlock) shmem[threadIdx.x] = x[(blockOffset + threadIdx.x) * ews];
  __syncthreads();

  // *** apply Fisher-Yates shuffle to lenPerBlock number of elements
  if (threadIdx.x == 0) {
    for (LongType i = lenPerBlock - 1; i > 0; --i) {
      const LongType j = rng->relativeLong(ind++) % (i + 1);
      if (i != j) {
        temp = shmem[i];
        shmem[i] = shmem[j];
        shmem[j] = temp;
      }
    }
  }
  __syncthreads();

  // copy from shared memory to global memory
  if (threadIdx.x < lenPerBlock) x[(blockOffset + threadIdx.x) * ews] = shmem[threadIdx.x];
}

template <typename T>
static SD_KERNEL void mergeShuffleCuda(graph::RandomGenerator* rng, void* vx, const LongType ews,
                                       const LongType len, const int power, const LongType iterNum) {
  T* x = reinterpret_cast<T*>(vx);

  __shared__ LongType ind, blockOffset, factor, beg, mid, totLen, iterExp;

  // *** apply mergeShuffle algorithm
  if (threadIdx.x == 0) {
    factor = blockIdx.x << iterNum;
    iterExp = 1 << (iterNum - 1);
    blockOffset = (len * factor) >> power;
    mid = ((len * (factor + iterExp)) >> power) - blockOffset;  // middle
    totLen = ((len * (factor + 2 * iterExp)) >> power) - blockOffset;
    ind = iterNum * len + blockOffset;
    beg = 0;  // beginning

    while (true) {
      if (rng->relativeLong(ind++) % 2) {
        if (mid == totLen) break;
        if (blockOffset + beg >= len || blockOffset + mid >= len) break;
        math::sd_swap<T>(x[(blockOffset + beg) * ews], x[(blockOffset + mid++) * ews]);
      } else {
        if (beg == mid) break;
      }
      ++beg;
    }

    // Fisher-Yates
    while (beg < totLen) {
      const LongType e = rng->relativeLong(ind++) % (beg + 1);
      if (blockOffset + beg >= len) break;
      if (beg != e) math::sd_swap<T>(x[(blockOffset + beg) * ews], x[(blockOffset + e) * ews]);
      ++beg;
    }
  }
}

//////////////////////////////////////////////////////////////////////////
// Fisher-Yates shuffle
template <typename T>
static void fisherYates(graph::RandomGenerator& rng, T* buff, const LongType& len, const LongType& ews, LongType ind) {
  for (LongType i = len - 1; i > 0; --i) {
    const LongType j = rng.relativeLong(ind++) % (i + 1);
    if (i != j) math::sd_swap<T>(buff[i * ews], buff[j * ews]);
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void randomShuffle_(LaunchContext* context, NDArray& input, NDArray& output, graph::RandomGenerator& rng,
                           const bool isInplace) {
  const int firstDim = input.sizeAt(0);
  LongType temp;

  if (input.lengthOf() == 1 || firstDim == 1) {
    if (!isInplace) output.assign(&input);
  } else if (shape::isCommonVector(input.shapeInfo(), temp)) {
    NDArray* arr = &input;

    if (!isInplace) {
      output.assign(&input);
      arr = &output;
    }

    const LongType len = arr->lengthOf();
    // Element stride of the vector along its single non-unit dimension (the kernels index
    // x[element * stride]; arr is either the input or the freshly assigned output).
    const LongType elementStride = arr->strideAt(temp);

    const int threadsPerBlock = SD_MAX_NUM_THREADS;

    int power = 0;
    while ((len >> power) > threadsPerBlock) ++power;

    dim3 fisherDims = randomShuffleFisherDims(power,input.sizeOfT());
    const int blocksPerGrid = fisherDims.y;
    const int sharedMem = fisherDims.z;

    auto stream = context->getCudaStream();
    // Every kernel below reads the generator state as it was when the op started; the state then
    // advances by (len + 1) * power once per merge pass. The lease is either the generator's
    // device-resident state (advanced on the stream, so CUDA graph replays draw fresh permutations)
    // or a stream-ordered scratch copy when the generator was never captured.
    auto lease = graph::randomStateAcquire(&rng, *stream);

    NDArray::prepareSpecialUse({arr}, {arr});

    fisherYatesCuda<T><<<fisherDims.y, fisherDims.x, fisherDims.z, *stream>>>(
        lease.device, arr->specialBuffer(), elementStride, len, power);
    sd::DebugHelper::checkErrorCode(stream, "fisherYatesCuda failed");

    uint64_t mergePasses = 0;
    for (LongType j = 1, i = 1; j < blocksPerGrid; j += j, ++i) {
      dim3 mergeShuffleDims = randomShuffleMergeDims(j, power);
      mergeShuffleCuda<T><<<mergeShuffleDims.x, mergeShuffleDims.y, mergeShuffleDims.z, *stream>>>(
          lease.device, arr->specialBuffer(), elementStride, len, power, i);
      sd::DebugHelper::checkErrorCode(stream, "mergeShuffleCuda failed");
      ++mergePasses;
    }

    // power is loop-invariant, so the per-pass rewinds are mergePasses repeats of one step count
    // (rewindH is applied sequentially, exactly as the per-pass host rewinds did). Zero passes
    // leaves the state untouched and only releases a scratch lease.
    graph::randomStateAdvance(&rng, lease, *stream, static_cast<uint64_t>((len + 1) * power), mergePasses);

    // Register the device write once, after the Fisher-Yates kernel and every merge pass (also covers
    // the single-block case where the merge loop does not run).
    NDArray::registerSpecialUse({arr}, {arr});
  } else {
    LongType dim = 0;
    auto dimsToExclude = ShapeUtils::evalDimsToExclude(input.rankOf(),1 ,&dim);

    // This rank-dependent path draws the permutation on the host, not in the graph.
    // Admission is resolved after shape propagation; fail closed if a caller missed it.
    auto stream = context->getCudaStream();
    if (DebugHelper::inGraphCapture(stream)) {
      THROW_EXCEPTION("random_shuffle: non-vector row permutation requires live host execution, not CUDA capture");
    }
    // Catch up only this live host consumer (a no-op for generators never captured).
    graph::randomStateSyncToHost(&rng);

    if (isInplace) {
      auto subArrsList = input.allTensorsAlongDimension(*dimsToExclude);

      // Fisher-Yates shuffle
      for (int i = firstDim - 1; i > 0; --i) {
        const int j = rng.relativeInt(i) % (i + 1);
        if (i != j) subArrsList.at(i)->swapUnsafe(*subArrsList.at(j));
      }
    } else {
      auto subArrsListIn = input.allTensorsAlongDimension(*dimsToExclude);
      auto subArrsListOut = output.allTensorsAlongDimension(*dimsToExclude);

      std::vector<int> indices(firstDim);
      std::iota(indices.begin(), indices.end(), 0);  // 0,1,2,3, ... firstDim-1

      // shuffle indices
      fisherYates<int>(rng, indices.data(), firstDim, 1, 0);

      auto func = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; ++i) subArrsListOut.at(i)->assign(subArrsListIn.at(indices[i]));
      };

      samediff::Threads::parallel_for(func, 0, firstDim);
    }

    rng.rewindH(firstDim - 1);
    // Host write: the next device consumer re-uploads this state in stream order.
    graph::randomStateHostWritten(&rng);

    delete dimsToExclude;
  }
}

/////////////////////////////////////////////////////////////////////////
void randomShuffle(LaunchContext* context, NDArray& input, NDArray& output, graph::RandomGenerator& rng,
                   const bool isInplace) {
  BUILD_SINGLE_SELECTOR(input.dataType(), randomShuffle_, (context, input, output, rng, isInplace), SD_COMMON_TYPES);
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
