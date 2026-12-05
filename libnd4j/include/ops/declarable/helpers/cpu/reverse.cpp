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
#include <execution/Threads.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/reverse.h>
#if NOT_EXCLUDED(OP_reverse)
namespace sd {
namespace ops {
namespace helpers {

template <typename T>
inline void swap(T* arr, sd::LongType from, sd::LongType to) {
  T tmp = arr[from];
  arr[from] = arr[to];
  arr[to] = tmp;
}

/////////////////////////////////////////////////////////////////////////////////////
// this legacy op is written by raver119@gmail.com

template <typename T>
static void reverseArray(sd::LaunchContext* context, void const* vinArr, sd::LongType const* inShapeBuffer,
                         void* voutArr, sd::LongType const* outShapeBuffer, int numOfElemsToReverse = 0) {
  auto inArr = reinterpret_cast<T const*>(vinArr);
  auto outArr = reinterpret_cast<T*>(voutArr);

  // Cache shape information
  const auto inRank = shape::rank(inShapeBuffer);
  const auto outRank = shape::rank(outShapeBuffer);
  const auto* inShape = shape::shapeOf(inShapeBuffer);
  const auto* outShape = shape::shapeOf(outShapeBuffer);
  const auto* inStride = shape::stride(inShapeBuffer);
  const auto* outStride = shape::stride(outShapeBuffer);

  sd::LongType inLength = shape::length(inShapeBuffer);
  sd::LongType outLength = shape::length(outShapeBuffer);
  if (numOfElemsToReverse == 0) numOfElemsToReverse = inLength;
  sd::LongType sLength = numOfElemsToReverse - 1;

  // two step phase here
  if (inArr == outArr) {
    auto func = PRAGMA_THREADS_FOR {
      for (sd::LongType e = start; e < stop; e++) {
        LongType inCoords[SD_MAX_RANK];
        LongType outCoords[SD_MAX_RANK];
        LongType inOffset;
        LongType outOffset;
        INDEX2COORDS(e, inRank, inShape, inCoords);
        COORDS2INDEX(inRank, inStride, inCoords, inOffset);
        INDEX2COORDS(sLength - e, inRank, inShape, outCoords);
        COORDS2INDEX(inRank, inStride, outCoords, outOffset);
        swap(const_cast<T*>(inArr), inOffset, outOffset);
      }
    };
    samediff::Threads::parallel_for(func, 0, numOfElemsToReverse / 2);
  } else {
    // single step phase here
    auto func = PRAGMA_THREADS_FOR {
      for (sd::LongType e = start; e < stop; e++) {
        LongType inCoords[SD_MAX_RANK];
        LongType outCoords[SD_MAX_RANK];
        LongType inOffset;
        LongType outOffset;
        INDEX2COORDS(e, inRank, inShape, inCoords);
        COORDS2INDEX(inRank, inStride, inCoords, inOffset);
        INDEX2COORDS(sLength - e, outRank, outShape, outCoords);
        COORDS2INDEX(outRank, outStride, outCoords, outOffset);
        outArr[outOffset] = inArr[inOffset];
      }
    };
    samediff::Threads::parallel_for(func, 0, numOfElemsToReverse);

    if (inLength != numOfElemsToReverse) {
      auto f2 = PRAGMA_THREADS_FOR {
        for (sd::LongType e = start; e < stop; e++) {
          LongType inCoords[SD_MAX_RANK];
          LongType outCoords[SD_MAX_RANK];
          LongType inOffset;
          LongType outOffset;
          INDEX2COORDS(e, inRank, inShape, inCoords);
          COORDS2INDEX(inRank, inStride, inCoords, inOffset);
          INDEX2COORDS(e, outRank, outShape, outCoords);
          COORDS2INDEX(outRank, outStride, outCoords, outOffset);
          outArr[outOffset] = inArr[inOffset];
        }
      };
      samediff::Threads::parallel_for(f2, numOfElemsToReverse, inLength);
    }
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
static void reverseSequence_(sd::LaunchContext* context, NDArray* input, NDArray* seqLengths,
                             NDArray* output, int seqDim, const int batchDim) {
  NDArray::preparePrimaryUse({output}, {input, seqLengths});
  auto inBuf = input->bufferAsT<T>();
  auto outBuf = output->bufferAsT<T>();
  const auto rank = input->rankOf();
  const auto inShape = input->shapeOf();
  const auto inStride = input->stridesOf();
  const auto outStride = output->stridesOf();
  // Read integer metadata once per batch, outside the elementwise loop; e() handles
  // both integer dtypes and offset/stepped length vectors.
  std::vector<sd::LongType> lengths(input->sizeAt(batchDim));
  for (sd::LongType batch = 0; batch < input->sizeAt(batchDim); ++batch)
    lengths[batch] = seqLengths->e<sd::LongType>(batch);

  // In-place reversal must exchange each (seqIdx, mirror) pair exactly once: a plain
  // coordinate-remapped copy over every index races between the two halves of the sequence
  // (the mirror's source can already have been overwritten) and silently drops the exchange.
  const bool inPlace = (inBuf == outBuf);

  auto loop = PRAGMA_THREADS_FOR {
    for (sd::LongType linearIndex = start; linearIndex < stop; linearIndex += increment) {
      sd::LongType coords[SD_MAX_RANK], inOffset, outOffset;
      // Logical coordinates are common to both operands, regardless of C/F order.
      INDEX2COORDS(linearIndex, rank, inShape, coords);
      const auto length = lengths[coords[batchDim]];
      const auto seqIdx = coords[seqDim];
      if (inPlace) {
        // Only the front half drives the swap; the back half is reached as its mirror.
        if (seqIdx >= length / 2) continue;
        COORDS2INDEX(rank, inStride, coords, inOffset);
        coords[seqDim] = length - 1 - seqIdx;
        COORDS2INDEX(rank, inStride, coords, outOffset);
        swap(outBuf, inOffset, outOffset);
      } else {
        COORDS2INDEX(rank, inStride, coords, inOffset);
        if (seqIdx < length) coords[seqDim] = length - 1 - seqIdx;
        // Zero-length batches and the padded tail are copied without reversal.
        COORDS2INDEX(rank, outStride, coords, outOffset);
        outBuf[outOffset] = inBuf[inOffset];
      }
    }
  };
  samediff::Threads::parallel_for(loop, 0, input->lengthOf());
  NDArray::registerPrimaryUse({output}, {input, seqLengths});
}

void reverseSequence(sd::LaunchContext* context, NDArray* input, NDArray* seqLengths, NDArray* output,
                     int seqDim, const int batchDim) {
  BUILD_SINGLE_SELECTOR(input->dataType(), reverseSequence_, (context, input, seqLengths, output, seqDim, batchDim),
                        SD_COMMON_TYPES);
}

//////////////////////////////////////////////////////////////////////////
void reverse(sd::LaunchContext* context, NDArray* input, NDArray* output, const std::vector<LongType>* intArgs) {
  auto listOut = output->allTensorsAlongDimension(*intArgs);
  auto listIn = input->allTensorsAlongDimension(*intArgs);

  NDArray *subArrIn, *subArrOut;

  for (int i = 0; i < listIn.size(); ++i) {  // listIn.size() = listOut.size()
    subArrIn = listIn.at(i);
    subArrOut = listOut.at(i);
    BUILD_SINGLE_SELECTOR(
        input->dataType(), helpers::reverseArray,
        (context, subArrIn->buffer(), subArrIn->shapeInfo(), subArrOut->buffer(), subArrOut->shapeInfo()),
        SD_COMMON_TYPES);
  }
}

BUILD_SINGLE_TEMPLATE( void reverseSequence_,
                      (sd::LaunchContext * context, NDArray* input, NDArray* seqLengths, NDArray* output,
                          int seqDim, const int batchDim),
                      SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE( void reverseArray,
                      (sd::LaunchContext * context, void const* inArr, sd::LongType const* inShapeBuffer, void* outArr,
                          sd::LongType const* outShapeBuffer, int numOfElemsToReverse),
                      SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif