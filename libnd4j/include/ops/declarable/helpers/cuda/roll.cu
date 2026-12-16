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
//  @author raver119@gmail.com
//
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/roll.h>

#include "execution/cuda/LaunchDims.h"

namespace sd {
namespace ops {
namespace helpers {

static LongType normalizedShift(LongType shift, LongType dimension) {
  if (dimension <= 1) return 0;
  shift %= dimension;
  return shift < 0 ? shift + dimension : shift;
}

template <typename T>
static SD_KERNEL void rollLinearKernel(const void* inputBuffer, const LongType* inputShapeInfo, void* outputBuffer,
                                       const LongType* outputShapeInfo, LongType length, LongType shift) {
  const auto input = reinterpret_cast<const T*>(inputBuffer);
  auto output = reinterpret_cast<T*>(outputBuffer);

  __shared__ int inputRank, outputRank;
  __shared__ LongType shInShape[SD_MAX_RANK], shInStride[SD_MAX_RANK];
  __shared__ LongType shOutShape[SD_MAX_RANK], shOutStride[SD_MAX_RANK];
  __shared__ bool inDenseC, outDenseC;

  if (threadIdx.x == 0) {
    inputRank = shape::rank(inputShapeInfo);
    outputRank = shape::rank(outputShapeInfo);
    const LongType* inShape = shape::shapeOf(inputShapeInfo);
    const LongType* inStride = shape::stride(inputShapeInfo);
    const LongType* outShape = shape::shapeOf(outputShapeInfo);
    const LongType* outStride = shape::stride(outputShapeInfo);

    LongType expected = 1;
    bool id = true;
    for (int d = inputRank - 1; d >= 0; --d) {
      shInShape[d] = inShape[d];
      shInStride[d] = inStride[d];
      if (inShape[d] > 1 && inStride[d] != expected) id = false;
      expected *= inShape[d];
    }
    inDenseC = id;

    expected = 1;
    bool od = true;
    for (int d = outputRank - 1; d >= 0; --d) {
      shOutShape[d] = outShape[d];
      shOutStride[d] = outStride[d];
      if (outShape[d] > 1 && outStride[d] != expected) od = false;
      expected *= outShape[d];
    }
    outDenseC = od;
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;

  if (inDenseC && outDenseC) {
    for (LongType outputIndex = tid; outputIndex < length; outputIndex += step) {
      const LongType inputIndex = (outputIndex >= shift) ? (outputIndex - shift) : (outputIndex + length - shift);
      output[outputIndex] = input[inputIndex];
    }
    return;
  }

  for (LongType outputIndex = tid; outputIndex < length; outputIndex += step) {
    const LongType inputIndex = (outputIndex >= shift) ? (outputIndex - shift) : (outputIndex + length - shift);
    LongType inputOffset = inDenseC ? inputIndex : 0;
    if (!inDenseC) {
      LongType q = inputIndex;
      for (int d = inputRank - 1; d >= 0; --d) {
        const LongType dim = shInShape[d];
        const LongType next = q / dim;
        inputOffset += (q - next * dim) * shInStride[d];
        q = next;
      }
    }
    LongType outputOffset = outDenseC ? outputIndex : 0;
    if (!outDenseC) {
      LongType q = outputIndex;
      for (int d = outputRank - 1; d >= 0; --d) {
        const LongType dim = shOutShape[d];
        const LongType next = q / dim;
        outputOffset += (q - next * dim) * shOutStride[d];
        q = next;
      }
    }
    output[outputOffset] = input[inputOffset];
  }
}

template <typename T>
static SD_KERNEL void rollAxesKernel(const void* inputBuffer, const LongType* inputShapeInfo, void* outputBuffer,
                                     const LongType* outputShapeInfo, LongType length, const LongType* shifts,
                                     const LongType* axes, LongType numAxes) {
  const auto input = reinterpret_cast<const T*>(inputBuffer);
  auto output = reinterpret_cast<T*>(outputBuffer);

  __shared__ int rank;
  __shared__ LongType shShape[SD_MAX_RANK], shInStride[SD_MAX_RANK], shOutStride[SD_MAX_RANK];
  __shared__ LongType shNormShift[SD_MAX_RANK];
  __shared__ bool outDenseC;

  if (threadIdx.x == 0) {
    rank = shape::rank(outputShapeInfo);
    const LongType* outShape = shape::shapeOf(outputShapeInfo);
    const LongType* inStride = shape::stride(inputShapeInfo);
    const LongType* outStride = shape::stride(outputShapeInfo);

    LongType expected = 1;
    bool od = true;
    for (int d = rank - 1; d >= 0; --d) {
      shShape[d] = outShape[d];
      shInStride[d] = inStride[d];
      shOutStride[d] = outStride[d];
      shNormShift[d] = 0;
      if (outShape[d] > 1 && outStride[d] != expected) od = false;
      expected *= outShape[d];
    }
    outDenseC = od;

    for (LongType a = 0; a < numAxes; ++a) {
      const LongType ax = axes[a];
      const LongType dim = shShape[ax];
      if (dim > 1) {
        LongType s = shifts[a] % dim;
        if (s < 0) s += dim;
        shNormShift[ax] = (shNormShift[ax] + s) % dim;
      }
    }
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;
  const bool useU32 = (length <= 0xFFFFFFFFLL);

  for (LongType outputIndex = tid; outputIndex < length; outputIndex += step) {
    LongType inputOffset = 0;
    LongType outputOffset = outDenseC ? outputIndex : 0;

    if (useU32) {
      uint32_t q = static_cast<uint32_t>(outputIndex);
      for (int d = rank - 1; d >= 0; --d) {
        const uint32_t dim = static_cast<uint32_t>(shShape[d]);
        const uint32_t next = q / dim;
        const LongType c = static_cast<LongType>(q - next * dim);
        q = next;
        if (!outDenseC) outputOffset += c * shOutStride[d];
        const LongType s = shNormShift[d];
        const LongType sc = (s == 0) ? c : ((c >= s) ? (c - s) : (c + shShape[d] - s));
        inputOffset += sc * shInStride[d];
      }
    } else {
      LongType q = outputIndex;
      for (int d = rank - 1; d >= 0; --d) {
        const LongType dim = shShape[d];
        const LongType next = q / dim;
        const LongType c = q - next * dim;
        q = next;
        if (!outDenseC) outputOffset += c * shOutStride[d];
        const LongType s = shNormShift[d];
        const LongType sc = (s == 0) ? c : ((c >= s) ? (c - s) : (c + dim - s));
        inputOffset += sc * shInStride[d];
      }
    }

    output[outputOffset] = input[inputOffset];
  }
}

template <typename T>
static void launchRollLinear(LaunchContext* context, NDArray* input, NDArray* output, LongType shift) {
  const auto launchDims = getLaunchDims("roll");
  rollLinearKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
      input->specialBuffer(), input->specialShapeInfo(), output->specialBuffer(), output->specialShapeInfo(),
      input->lengthOf(), shift);
  DebugHelper::checkErrorCode(context->getCudaStream(), "rollLinearKernel failed");
}

template <typename T>
static void launchRollAxes(LaunchContext* context, NDArray* input, NDArray* output, const LongType* shifts,
                           const LongType* axes, LongType numAxes) {
  const auto launchDims = getLaunchDims("roll");
  rollAxesKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *context->getCudaStream()>>>(
      input->specialBuffer(), input->specialShapeInfo(), output->specialBuffer(), output->specialShapeInfo(),
      input->lengthOf(), shifts, axes, numAxes);
  DebugHelper::checkErrorCode(context->getCudaStream(), "rollAxesKernel failed");
}

void rollFunctorLinear(LaunchContext* context, NDArray* input, NDArray* output, LongType shift, bool inplace) {
  const auto length = input->lengthOf();
  if (length <= 1) {
    if (!inplace) output->assign(input);
    return;
  }

  const auto actualShift = normalizedShift(shift, length);
  if (actualShift == 0) {
    if (!inplace) output->assign(input);
    return;
  }

  NDArray* snapshot = inplace ? input->dup() : nullptr;
  NDArray* source = snapshot == nullptr ? input : snapshot;
  NDArray::prepareSpecialUse({output}, {source});

  BUILD_SINGLE_SELECTOR(input->dataType(), launchRollLinear, (context, source, output, actualShift), SD_COMMON_TYPES);

  NDArray::registerSpecialUse({output}, {source});
  // The snapshot's device free is ordered after the kernel that reads it (DataBuffer free ordering).
  delete snapshot;
}

void rollFunctorFull(LaunchContext* context, NDArray* input, NDArray* output, const std::vector<LongType>& shifts,
                     const std::vector<LongType>& axes, bool inplace) {
  const auto length = input->lengthOf();
  if (length <= 1 || axes.empty()) {
    if (!inplace) output->assign(input);
    return;
  }

  bool noOp = true;
  for (size_t i = 0; i < axes.size(); ++i) {
    if (normalizedShift(shifts[i], input->sizeAt(axes[i])) != 0) {
      noOp = false;
      break;
    }
  }
  if (noOp) {
    if (!inplace) output->assign(input);
    return;
  }

  NDArray* snapshot = inplace ? input->dup() : nullptr;
  NDArray* source = snapshot == nullptr ? input : snapshot;
  PointersManager manager(context, "roll");
  auto deviceShifts = reinterpret_cast<LongType*>(
      manager.replicatePointer(shifts.data(), static_cast<LongType>(shifts.size() * sizeof(LongType))));
  auto deviceAxes = reinterpret_cast<LongType*>(
      manager.replicatePointer(axes.data(), static_cast<LongType>(axes.size() * sizeof(LongType))));

  NDArray::prepareSpecialUse({output}, {source});
  BUILD_SINGLE_SELECTOR(input->dataType(), launchRollAxes,
                        (context, source, output, deviceShifts, deviceAxes, static_cast<LongType>(axes.size())),
                        SD_COMMON_TYPES);
  NDArray::registerSpecialUse({output}, {source});

  // The replicated tables are freed stream-ordered by the manager; the snapshot's device free is
  // ordered after the kernel that reads it (DataBuffer free ordering).
  delete snapshot;
}

BUILD_SINGLE_TEMPLATE(void launchRollLinear, (LaunchContext* context, NDArray* input, NDArray* output, LongType shift),
                      SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE(void launchRollAxes,
                      (LaunchContext* context, NDArray* input, NDArray* output, const LongType* shifts,
                       const LongType* axes, LongType numAxes),
                      SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
