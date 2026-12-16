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
// @author Yurii Shyrma, created on 16.04.2018
//
#include <array/ResultSet.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <memory/cuda/CudaMemoryPool.h>

#include <ops/declarable/helpers/reverse.h>

#include "execution/cuda/LaunchDims.h"
#include <helpers/DebugHelper.h>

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

namespace sd {
namespace ops {
namespace helpers {

template <typename T>
static SD_KERNEL void reverseTadKernel(const void* vinput, const LongType* inputShape, void* voutput,
                                       const LongType* outputShape, const LongType* inputTadShape,
                                       const LongType* inputTadOffsets, const LongType* outputTadShape,
                                       const LongType* outputTadOffsets, uint64_t limit,
                                       uint64_t numOfElemsToReverse, uint64_t numTads) {
  auto input = reinterpret_cast<const T*>(vinput);
  auto output = reinterpret_cast<T*>(voutput);

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t step = static_cast<uint64_t>(gridDim.x) * blockDim.x;

  __shared__ int tadRankInput, tadRankOutput;
  __shared__ bool inDenseC, outDenseC, sameShape, rank1Both;
  __shared__ LongType shInShape[SD_MAX_RANK], shInStride[SD_MAX_RANK];
  __shared__ LongType shOutShape[SD_MAX_RANK], shOutStride[SD_MAX_RANK];

  if (threadIdx.x == 0) {
    tadRankInput = static_cast<int>(shape::rank(inputTadShape));
    tadRankOutput = static_cast<int>(shape::rank(outputTadShape));
    const LongType* tadShapeInput = shape::shapeOf(inputTadShape);
    const LongType* strideInput = shape::stride(inputTadShape);
    const LongType* tadShapeOutput = shape::shapeOf(outputTadShape);
    const LongType* strideOutput = shape::stride(outputTadShape);
    for (int d = 0; d < tadRankInput; ++d) {
      shInShape[d] = tadShapeInput[d];
      shInStride[d] = strideInput[d];
    }
    for (int d = 0; d < tadRankOutput; ++d) {
      shOutShape[d] = tadShapeOutput[d];
      shOutStride[d] = strideOutput[d];
    }
    inDenseC = shape::isDenseRowMajor(inputTadShape);
    outDenseC = shape::isDenseRowMajor(outputTadShape);
    sameShape = (tadRankInput == tadRankOutput);
    if (sameShape) {
      for (int d = 0; d < tadRankInput; ++d) {
        if (shInShape[d] != shOutShape[d]) {
          sameShape = false;
          break;
        }
      }
    }
    rank1Both = (tadRankInput == 1 && tadRankOutput == 1);
  }
  __syncthreads();

  const uint64_t div = numOfElemsToReverse / 2;
  const bool odd = (numOfElemsToReverse & 1ULL) != 0;
  const uint64_t rlimit = numTads * div;

  if (inDenseC && outDenseC) {
    if (div > 0) {
      for (uint64_t e = tid; e < rlimit; e += step) {
        const uint64_t tadId = e / div;
        const uint64_t elemIdx = e % div;
        const uint64_t revIdx = numOfElemsToReverse - elemIdx - 1;

        const T* tadInput = input + inputTadOffsets[tadId];
        T* tadOutput = output + outputTadOffsets[tadId];

        const T v1 = tadInput[elemIdx];
        const T v2 = tadInput[revIdx];
        tadOutput[elemIdx] = v2;
        tadOutput[revIdx] = v1;
      }
    }
    if (odd) {
      for (uint64_t t = tid; t < numTads; t += step) {
        output[outputTadOffsets[t] + div] = input[inputTadOffsets[t] + div];
      }
    }
    return;
  }

  if (rank1Both) {
    const LongType inSt = shInStride[0];
    const LongType outSt = shOutStride[0];
    if (div > 0) {
      for (uint64_t e = tid; e < rlimit; e += step) {
        const uint64_t tadId = e / div;
        const LongType elemIdx = static_cast<LongType>(e % div);
        const LongType revIdx = static_cast<LongType>(numOfElemsToReverse - 1) - elemIdx;

        const T* tadInput = input + inputTadOffsets[tadId];
        T* tadOutput = output + outputTadOffsets[tadId];

        const T v1 = tadInput[elemIdx * inSt];
        const T v2 = tadInput[revIdx * inSt];
        tadOutput[elemIdx * outSt] = v2;
        tadOutput[revIdx * outSt] = v1;
      }
    }
    if (odd) {
      const LongType midIn = static_cast<LongType>(div) * inSt;
      const LongType midOut = static_cast<LongType>(div) * outSt;
      for (uint64_t t = tid; t < numTads; t += step) {
        output[outputTadOffsets[t] + midOut] = input[inputTadOffsets[t] + midIn];
      }
    }
    return;
  }

  auto computeOffset = [](uint64_t idx, int rank, const LongType* sh, const LongType* st) -> LongType {
    LongType off = 0;
    if (idx <= 0xFFFFFFFFULL) {
      uint32_t rem = static_cast<uint32_t>(idx);
      for (int d = rank - 1; d >= 0; --d) {
        const uint32_t dim = static_cast<uint32_t>(sh[d]);
        const uint32_t c = rem % dim;
        rem /= dim;
        off += static_cast<LongType>(c) * st[d];
      }
    } else {
      uint64_t rem = idx;
      for (int d = rank - 1; d >= 0; --d) {
        const uint64_t dim = static_cast<uint64_t>(sh[d]);
        const uint64_t c = rem % dim;
        rem /= dim;
        off += static_cast<LongType>(c) * st[d];
      }
    }
    return off;
  };

  if (div > 0) {
    for (uint64_t e = tid; e < rlimit; e += step) {
      const uint64_t tadId = e / div;
      const uint64_t elemIdx = e % div;
      const uint64_t revIdx = numOfElemsToReverse - elemIdx - 1;

      const T* tadInput = input + inputTadOffsets[tadId];
      T* tadOutput = output + outputTadOffsets[tadId];

      LongType fOffset = 0, lOffset = 0, zfOffset = 0, zlOffset = 0;
      if (sameShape) {
        uint64_t rf = elemIdx;
        uint64_t rl = revIdx;
        for (int d = tadRankInput - 1; d >= 0; --d) {
          const uint64_t dim = static_cast<uint64_t>(shInShape[d]);
          const LongType cf = static_cast<LongType>(rf % dim);
          rf /= dim;
          const LongType cl = static_cast<LongType>(rl % dim);
          rl /= dim;
          fOffset += cf * shInStride[d];
          lOffset += cl * shInStride[d];
          zfOffset += cf * shOutStride[d];
          zlOffset += cl * shOutStride[d];
        }
      } else {
        fOffset = computeOffset(elemIdx, tadRankInput, shInShape, shInStride);
        lOffset = computeOffset(revIdx, tadRankInput, shInShape, shInStride);
        zfOffset = computeOffset(elemIdx, tadRankOutput, shOutShape, shOutStride);
        zlOffset = computeOffset(revIdx, tadRankOutput, shOutShape, shOutStride);
      }

      const T v1 = tadInput[fOffset];
      const T v2 = tadInput[lOffset];
      tadOutput[zfOffset] = v2;
      tadOutput[zlOffset] = v1;
    }
  }

  if (odd) {
    const LongType midIn = computeOffset(div, tadRankInput, shInShape, shInStride);
    const LongType midOut = computeOffset(div, tadRankOutput, shOutShape, shOutStride);
    for (uint64_t t = tid; t < numTads; t += step) {
      output[outputTadOffsets[t] + midOut] = input[inputTadOffsets[t] + midIn];
    }
  }
}

template <typename T>
static SD_KERNEL void reverseArrayKernel(const void* input, const LongType* inputShape, void* output,
                                         const LongType* outputShape, LongType numOfElemsToReverse) {
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  const T* inputArr = reinterpret_cast<const T*>(input);
  T* outputArr = reinterpret_cast<T*>(output);

  __shared__ int rankInput, rankOutput;
  __shared__ bool inDenseC, outDenseC, sameShape, rank1Both;
  __shared__ LongType shInShape[SD_MAX_RANK], shInStride[SD_MAX_RANK];
  __shared__ LongType shOutShape[SD_MAX_RANK], shOutStride[SD_MAX_RANK];

  if (threadIdx.x == 0) {
    rankInput = static_cast<int>(shape::rank(inputShape));
    rankOutput = static_cast<int>(shape::rank(outputShape));

    const LongType* inputShapeArr = shape::shapeOf(inputShape);
    const LongType* inputStride = shape::stride(inputShape);
    const LongType* outputShapeArr = shape::shapeOf(outputShape);
    const LongType* outputStride = shape::stride(outputShape);

    for (int d = 0; d < rankInput; ++d) {
      shInShape[d] = inputShapeArr[d];
      shInStride[d] = inputStride[d];
    }
    for (int d = 0; d < rankOutput; ++d) {
      shOutShape[d] = outputShapeArr[d];
      shOutStride[d] = outputStride[d];
    }
    inDenseC = shape::isDenseRowMajor(inputShape);
    outDenseC = shape::isDenseRowMajor(outputShape);
    sameShape = (rankInput == rankOutput);
    if (sameShape) {
      for (int d = 0; d < rankInput; ++d) {
        if (shInShape[d] != shOutShape[d]) {
          sameShape = false;
          break;
        }
      }
    }
    rank1Both = (rankInput == 1 && rankOutput == 1);
  }
  __syncthreads();

  const bool odd = (numOfElemsToReverse & 1LL) != 0;
  const LongType limit = numOfElemsToReverse / 2;

  if (inDenseC && outDenseC) {
    for (LongType e = tid; e < limit; e += step) {
      const LongType rev = numOfElemsToReverse - e - 1;
      const T v1 = inputArr[e];
      const T v2 = inputArr[rev];
      outputArr[e] = v2;
      outputArr[rev] = v1;
    }
    if (odd && tid == 0) {
      outputArr[limit] = inputArr[limit];
    }
    return;
  }

  if (rank1Both) {
    const LongType inSt = shInStride[0];
    const LongType outSt = shOutStride[0];
    for (LongType e = tid; e < limit; e += step) {
      const LongType rev = numOfElemsToReverse - e - 1;
      const T v1 = inputArr[e * inSt];
      const T v2 = inputArr[rev * inSt];
      outputArr[e * outSt] = v2;
      outputArr[rev * outSt] = v1;
    }
    if (odd && tid == 0) {
      outputArr[limit * outSt] = inputArr[limit * inSt];
    }
    return;
  }

  auto computeOffset = [](LongType idx, int rank, const LongType* sh, const LongType* st) -> LongType {
    LongType off = 0;
    if (idx <= 0xFFFFFFFFLL) {
      uint32_t rem = static_cast<uint32_t>(idx);
      for (int d = rank - 1; d >= 0; --d) {
        const uint32_t dim = static_cast<uint32_t>(sh[d]);
        const uint32_t c = rem % dim;
        rem /= dim;
        off += static_cast<LongType>(c) * st[d];
      }
    } else {
      LongType rem = idx;
      for (int d = rank - 1; d >= 0; --d) {
        const LongType dim = sh[d];
        const LongType c = rem % dim;
        rem /= dim;
        off += c * st[d];
      }
    }
    return off;
  };

  if (sameShape) {
    if (numOfElemsToReverse <= 0xFFFFFFFFLL) {
      for (LongType e = tid; e < limit; e += step) {
        uint32_t rf = static_cast<uint32_t>(e);
        uint32_t rl = static_cast<uint32_t>(numOfElemsToReverse - e - 1);
        LongType fOffset = 0, lOffset = 0, zfOffset = 0, zlOffset = 0;
        for (int d = rankInput - 1; d >= 0; --d) {
          const uint32_t dim = static_cast<uint32_t>(shInShape[d]);
          const LongType cf = static_cast<LongType>(rf % dim);
          rf /= dim;
          const LongType cl = static_cast<LongType>(rl % dim);
          rl /= dim;
          fOffset += cf * shInStride[d];
          lOffset += cl * shInStride[d];
          zfOffset += cf * shOutStride[d];
          zlOffset += cl * shOutStride[d];
        }
        const T v1 = inputArr[fOffset];
        const T v2 = inputArr[lOffset];
        outputArr[zfOffset] = v2;
        outputArr[zlOffset] = v1;
      }
    } else {
      for (LongType e = tid; e < limit; e += step) {
        LongType rf = e;
        LongType rl = numOfElemsToReverse - e - 1;
        LongType fOffset = 0, lOffset = 0, zfOffset = 0, zlOffset = 0;
        for (int d = rankInput - 1; d >= 0; --d) {
          const LongType dim = shInShape[d];
          const LongType cf = rf % dim;
          rf /= dim;
          const LongType cl = rl % dim;
          rl /= dim;
          fOffset += cf * shInStride[d];
          lOffset += cl * shInStride[d];
          zfOffset += cf * shOutStride[d];
          zlOffset += cl * shOutStride[d];
        }
        const T v1 = inputArr[fOffset];
        const T v2 = inputArr[lOffset];
        outputArr[zfOffset] = v2;
        outputArr[zlOffset] = v1;
      }
    }
  } else {
    for (LongType e = tid; e < limit; e += step) {
      const LongType rev = numOfElemsToReverse - e - 1;
      const LongType fOffset = computeOffset(e, rankInput, shInShape, shInStride);
      const LongType lOffset = computeOffset(rev, rankInput, shInShape, shInStride);
      const T v1 = inputArr[fOffset];
      const T v2 = inputArr[lOffset];
      const LongType zfOffset = computeOffset(e, rankOutput, shOutShape, shOutStride);
      const LongType zlOffset = computeOffset(rev, rankOutput, shOutShape, shOutStride);
      outputArr[zfOffset] = v2;
      outputArr[zlOffset] = v1;
    }
  }

  if (odd && tid == 0) {
    const LongType xOffset = computeOffset(limit, rankInput, shInShape, shInStride);
    const LongType zOffset = computeOffset(limit, rankOutput, shOutShape, shOutStride);
    outputArr[zOffset] = inputArr[xOffset];
  }
}

template <typename T>
static void reverseTad(LaunchContext* context, NDArray* input, NDArray* output,
                       const LongType* inputTadShape, const LongType* inputTadOffsets,
                       const LongType* outputTadShape, const LongType* outputTadOffsets,
                       uint64_t numOfElemsToReverse, uint64_t numTads) {
  auto stream = context->getCudaStream();
  dim3 launchDims = getLaunchDims("reverse");

  reverseTadKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      input->specialBuffer(), input->specialShapeInfo(), output->specialBuffer(), output->specialShapeInfo(),
      inputTadShape, inputTadOffsets, outputTadShape, outputTadOffsets,
      static_cast<uint64_t>(input->lengthOf()), numOfElemsToReverse, numTads);
  sd::DebugHelper::checkErrorCode(stream, "reverseTadKernel failed");
}

template <typename T>
static void reverseArray(LaunchContext* context, NDArray* input, NDArray* output, LongType numOfElemsToReverse) {
  auto stream = context->getCudaStream();
  LongType numOfReverse = numOfElemsToReverse;
  if (numOfElemsToReverse == 0) numOfReverse = input->lengthOf();
  dim3 launchDims = getLaunchDims("reverse");

  reverseArrayKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(input->specialBuffer(), input->specialShapeInfo(),
                                                     output->specialBuffer(), output->specialShapeInfo(), numOfReverse);
  sd::DebugHelper::checkErrorCode(stream, "reverseArrayKernel failed");

}

///////////////////////////////////////////////////////////////////
template <typename T>
static void reverseSequence_(LaunchContext* context, NDArray* input, NDArray* seqLengths,
                             NDArray* output, int seqDim, const int batchDim) {
  int posOfNonUnityDim = -1;
  // seqLengths->e<>() below reads through preparePrimaryUse (DataBuffer::syncToPrimary), which
  // performs the stream-scoped D2H itself; no separate syncToHost is needed.
  auto stream = context->getCudaStream();
  dim3 launchDims = getLaunchDims("reverse");
  if (input->isVector() || shape::isLikeVector(input->shapeInfo(), posOfNonUnityDim) || seqLengths->lengthOf() == 1) {
    LongType numOfElemsToReverse = seqLengths->e<LongType>(0);
    if ((seqDim == 0 && input->sizeAt(0) == 1) || (batchDim == posOfNonUnityDim))
      output->assign(input);
    else
      reverseArrayKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
          input->specialBuffer(), input->specialShapeInfo(), output->specialBuffer(), output->specialShapeInfo(),
          numOfElemsToReverse);
    sd::DebugHelper::checkErrorCode(stream, "reverseArrayKernel failed");

  } else {
    if (seqDim > batchDim) --seqDim;

    std::vector<LongType> dim = {batchDim};
    std::vector<LongType> *dimensions = ShapeUtils::evalDimsToExclude(input->rankOf(), 1,dim.data());

    auto inSubArrsSet = input->allTensorsAlongDimension(*dimensions);
    auto outSubArrsSet = output->allTensorsAlongDimension(*dimensions);

    for (int i = 0; i < inSubArrsSet.size(); ++i) {
      LongType numOfElemsToReverse = seqLengths->e<LongType>(i);

      if (numOfElemsToReverse == 0 || numOfElemsToReverse == 1) {
        outSubArrsSet.at(i)->assign(inSubArrsSet.at(i));
      } else {
        auto inSub = inSubArrsSet.at(i);
        auto outSub = outSubArrsSet.at(i);
        if (inSub->rankOf() <= 1) {
          // 1D sub-array: reverse directly, no inner TAD decomposition needed
          // (allTensorsAlongDimension on a 1D array produces scalar TADs which breaks reversal)
          LongType numOfReverse = numOfElemsToReverse;
          if (numOfReverse == 0) numOfReverse = inSub->lengthOf();
          reverseArrayKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
              inSub->specialBuffer(), inSub->specialShapeInfo(),
              outSub->specialBuffer(), outSub->specialShapeInfo(), numOfReverse);
        } else {
          auto packIn = ConstantTadHelper::getInstance().tadForDimensions(inSub->shapeInfo(), seqDim);
          auto packOut = ConstantTadHelper::getInstance().tadForDimensions(outSub->shapeInfo(), seqDim);
          const uint64_t numTads = static_cast<uint64_t>(packIn->numberOfTads());
          const uint64_t tadLen = static_cast<uint64_t>(shape::length(packIn->primaryShapeInfo()));
          const uint64_t numOfReverse =
              (numOfElemsToReverse == 0) ? tadLen : static_cast<uint64_t>(numOfElemsToReverse);
          reverseTadKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
              inSub->specialBuffer(), inSub->specialShapeInfo(), outSub->specialBuffer(), outSub->specialShapeInfo(),
              packIn->specialShapeInfo(), packIn->specialOffsets(), packOut->specialShapeInfo(),
              packOut->specialOffsets(), static_cast<uint64_t>(inSub->lengthOf()), numOfReverse, numTads);
          sd::DebugHelper::checkErrorCode(stream, "reverseTadKernel failed");
        }
      }
    }

    // No sync: the sub-array views share the parent DataBuffers, whose frees are ordered after
    // every use stream, and the TAD shape infos are cached constants.
    delete dimensions;
  }
}

void reverseSequence(LaunchContext* context, NDArray* input, NDArray* seqLengths, NDArray* output,
                     int seqDim, const int batchDim) {
  NDArray::prepareSpecialUse({output}, {input, seqLengths});

  // Pre-populate output with input's logical values before the per-batch/per-TAD reversal
  // kernels run below: reverseArrayKernel/reverseTadKernel only overwrite the reversed prefix
  // of each sequence (indices [0, numOfElemsToReverse)) and rely on this copy to have already
  // placed the correct passthrough tail. A flat device-to-device memcpy of
  // input->lengthOf()*sizeOfT() bytes assumes input and output are contiguous with IDENTICAL
  // physical layout, which is false whenever either operand is a strided/offset view (stepped
  // intervals, permuted axes, or differing C/F order between input and output): it reads and
  // writes raw contiguous byte ranges instead of mapping each logical element through its own
  // operand's shape/strides, corrupting elements outside the logical view (including bytes that
  // must remain untouched). Use the shape/stride-aware assign() instead, matching the same
  // mechanism already used for the vector fast path above.
  if (output->specialBuffer() != input->specialBuffer())
    output->assign(input);

  BUILD_SINGLE_SELECTOR(input->dataType(), reverseSequence_, (context, input, seqLengths, output, seqDim, batchDim),
                        SD_COMMON_TYPES);
  NDArray::registerSpecialUse({output}, {input, seqLengths});
}

//////////////////////////////////////////////////////////////////////////
void reverse(LaunchContext* context, NDArray* input, NDArray* output, const std::vector<LongType>* intArgs) {
  if (input->isEmpty() || input->lengthOf() == 0) return;

  if (intArgs == nullptr || intArgs->empty()) {
    if (output->specialBuffer() != input->specialBuffer()) {
      output->assign(input);
    }
    return;
  }

  NDArray::prepareSpecialUse({output}, {input});

  if (input->rankOf() == 0) {
    BUILD_SINGLE_SELECTOR(input->dataType(), reverseArray, (context, input, output, 0), SD_COMMON_TYPES);
  } else {
    std::vector<LongType> dims(*intArgs);
    auto packIn = ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), &dims);
    auto packOut = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), &dims);
    if (packIn->numberOfTads() <= 1) {
      BUILD_SINGLE_SELECTOR(input->dataType(), reverseArray, (context, input, output, 0), SD_COMMON_TYPES);
    } else {
      const uint64_t tadLen = static_cast<uint64_t>(shape::length(packIn->primaryShapeInfo()));
      const uint64_t numTads = static_cast<uint64_t>(packIn->numberOfTads());
      BUILD_SINGLE_SELECTOR(input->dataType(), reverseTad,
                            (context, input, output, packIn->specialShapeInfo(), packIn->specialOffsets(),
                             packOut->specialShapeInfo(), packOut->specialOffsets(), tadLen, numTads),
                            SD_COMMON_TYPES);
    }
  }

  NDArray::registerSpecialUse({output}, {input});
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
