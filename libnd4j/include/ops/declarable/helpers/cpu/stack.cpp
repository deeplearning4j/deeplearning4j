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
//
#include <array/DataTypeUtils.h>
#include <array/ResultSet.h>
#include <execution/Threads.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/fp8_storage_views.h>
#include <ops/declarable/helpers/stack.h>
#include <ops/declarable/helpers/string_stack.h>
#include <cstring>

#include <legacy/NativeOpExecutioner.h>

// Helper to check if array has contiguous (packed) memory layout
static bool isContiguousLayout(const sd::LongType* shapeInfo) {
  const int rank = shape::rank(shapeInfo);
  if (rank == 0) return true;  // Scalar is contiguous

  const sd::LongType* shapePtr = shape::shapeOf(shapeInfo);
  const sd::LongType* stridePtr = shape::stride(shapeInfo);
  const char order = shape::order(shapeInfo);

  if (order == 'c') {
    sd::LongType expectedStride = 1;
    for (int i = rank - 1; i >= 0; --i) {
      if (shapePtr[i] == 1) continue;
      if (stridePtr[i] != expectedStride) return false;
      expectedStride *= shapePtr[i];
    }
  } else {
    sd::LongType expectedStride = 1;
    for (int i = 0; i < rank; ++i) {
      if (shapePtr[i] == 1) continue;
      if (stridePtr[i] != expectedStride) return false;
      expectedStride *= shapePtr[i];
    }
  }
  return true;
}

// Whether a dense `a` and a dense `b` hold their elements in the same memory order, so a memcpy between them copies
// each logical element onto itself: both contiguous, the same non-unit extents in the same sequence, and the same
// order unless at most one extent is non-unit. A dense C-order array and a dense F-order one (a transposed view)
// hold their elements in different orders, so a memcpy between them scrambles every element.
static bool sameDenseLayout(const sd::LongType* a, const sd::LongType* b) {
  if (!isContiguousLayout(a) || !isContiguousLayout(b)) return false;
  const int rankA = shape::rank(a);
  const int rankB = shape::rank(b);
  const sd::LongType* shapeA = shape::shapeOf(a);
  const sd::LongType* shapeB = shape::shapeOf(b);
  int i = 0;
  int j = 0;
  int nonUnit = 0;
  while (true) {
    while (i < rankA && shapeA[i] == 1) ++i;
    while (j < rankB && shapeB[j] == 1) ++j;
    if (i == rankA || j == rankB) break;
    if (shapeA[i] != shapeB[j]) return false;
    ++nonUnit;
    ++i;
    ++j;
  }
  if (i != rankA || j != rankB) return false;
  return nonUnit <= 1 || shape::order(a) == shape::order(b);
}

#if NOT_EXCLUDED(OP_stack)
namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
// T is the output's storage type. `stack` is ANY -> ANY (generic/transforms/stack.cpp): an input of the output's
// dtype is a storage copy, read through storageIn[i] into storageOut (the originals, or for an FP8 output the UINT8
// views of fp8_storage_views.h); an input of any other dtype converts numerically, by a TransformAny Assign from its
// own shapeInfo into the output-dtype TAD, never by reading its bytes as T. Decided per input.
template <typename T>
static void stack_(LaunchContext* context, const std::vector<NDArray*>& inArrs, const std::vector<NDArray*>& storageIn,
                   NDArray& output, NDArray& storageOut, const int dim) {
  const int numOfSubArrs = inArrs.size();
  const DataType outputType = output.dataType();

  // Check if ALL inputs are effectively single-element tensors (scalar or [1])
  // This handles the case where some inputs are scalar and others are [1]
  bool allSingleElement = true;
  for (int i = 0; i < numOfSubArrs && allSingleElement; ++i) {
    if (!inArrs[i]->isEmpty() && inArrs[i]->lengthOf() != 1) {
      allSingleElement = false;
    }
  }

  // no op on empty - use scalar path for all single-element tensors
  if (allSingleElement && !inArrs[0]->isEmpty()) {
    T* outBuff = storageOut.bufferAsT<T>();
    if (numOfSubArrs <= 16 && isContiguousLayout(output.shapeInfo())) {
      bool allSameTypeAndNonEmpty = true;
      for (int i = 0; i < numOfSubArrs; ++i) {
        if (inArrs[i]->isEmpty() || inArrs[i]->dataType() != outputType) {
          allSameTypeAndNonEmpty = false;
          break;
        }
      }
      if (allSameTypeAndNonEmpty) {
        for (int i = 0; i < numOfSubArrs; ++i) {
          outBuff[i] = storageIn[i]->bufferAsT<T>()[0];
        }
        return;
      }
    }
    // Element i of the output, at its own strides. A converting input is written by an Assign of its one element
    // into a length-1 shape of the output dtype (its own shape, retyped), built before the parallel loop.
    std::vector<const LongType*> elementShapes(numOfSubArrs, nullptr);
    for (int i = 0; i < numOfSubArrs; ++i) {
      if (!inArrs[i]->isEmpty() && inArrs[i]->dataType() != outputType)
        elementShapes[i] = ConstantShapeHelper::getInstance().castToDataType(inArrs[i]->shapeInfo(), outputType);
    }
    const int zRank = output.rankOf();
    const LongType* zShape = shape::shapeOf(output.shapeInfo());
    const LongType* zStride = shape::stride(output.shapeInfo());
    auto func = PRAGMA_THREADS_FOR {
      LongType zCoords[SD_MAX_RANK];
      LongType zOffset;
      for (auto i = start; i < stop; i++) {
        if (inArrs[i]->isEmpty()) continue;
        INDEX2COORDS(i, zRank, zShape, zCoords);
        COORDS2INDEX(zRank, zStride, zCoords, zOffset);
        if (elementShapes[i] == nullptr) {
          outBuff[zOffset] = storageIn[i]->bufferAsT<T>()[0];
          continue;
        }
        NativeOpExecutioner::execTransformAny(
            inArrs[i]->getContext(), transform::Assign, inArrs[i]->buffer(), inArrs[i]->shapeInfo(),
            nullptr /*input specialBuffer*/, nullptr /*input special*/, outBuff + zOffset, elementShapes[i],
            nullptr /*output specialBuffer*/, nullptr /*output special*/, nullptr, false /*allowParallelism*/);
      }
    };
    samediff::Threads::parallel_for(func, 0, numOfSubArrs);
  } else if (!output.isEmpty()) {
    std::vector<sd::LongType> dimVec = {dim};
    auto vec = ShapeUtils::evalDimsToExclude(output.rankOf(), 1, dimVec.data());
    auto zTadPack = ConstantTadHelper::getInstance().tadForDimensions(output.shapeInfo(), vec);
    auto storageTadPack =
        &storageOut == &output ? zTadPack : ConstantTadHelper::getInstance().tadForDimensions(storageOut.shapeInfo(), vec);
    auto zTadShapeInfo = zTadPack->primaryShapeInfo();
    auto storageTadShapeInfo = storageTadPack->primaryShapeInfo();
    delete vec;

    const sd::LongType tadLength = shape::length(zTadShapeInfo);
    const size_t bytesToCopy = tadLength * sizeof(T);

    // Cache pointers and offsets for faster access in loop
    auto outBuffer = reinterpret_cast<int8_t*>(storageOut.buffer());
    auto tadOffsets = zTadPack->primaryOffsets();

    // A storage copy memcpys only an input that holds its elements in the TAD's own memory order (sameDenseLayout);
    // every other one (a transposed view, an F-order input into a C-order TAD, a strided slice) is copied by
    // TransformAny Assign over the storage TAD, which maps logical coordinates through each side's own strides. A
    // converting input is always that Assign, into the output-dtype TAD. Decided per input: inputs may differ in
    // layout and dtype.
    auto func = PRAGMA_THREADS_FOR {
      for (auto i = start; i < stop; i++) {
        void* zBuff = outBuffer + tadOffsets[i] * sizeof(T);
        if (inArrs[i]->dataType() != outputType) {
          NativeOpExecutioner::execTransformAny(
              inArrs[i]->getContext(), transform::Assign, inArrs[i]->buffer(), inArrs[i]->shapeInfo(),
              nullptr /*input specialBuffer*/, nullptr /*input special*/, zBuff, zTadShapeInfo,
              nullptr /*output specialBuffer*/, nullptr /*output special*/, nullptr, false /*allowParallelism*/);
          continue;
        }
        NDArray* source = storageIn[i];
        if (sameDenseLayout(storageTadShapeInfo, source->shapeInfo())) {
          std::memcpy(zBuff, source->buffer(), bytesToCopy);
          continue;
        }
        NativeOpExecutioner::execTransformAny(
            source->getContext(), transform::Assign, source->buffer(), source->shapeInfo(),
            nullptr /*input specialBuffer*/, nullptr /*input special*/, zBuff, storageTadShapeInfo,
            nullptr /*output specialBuffer*/, nullptr /*output special*/, nullptr, false /*allowParallelism*/);
      }
    };
    samediff::Threads::parallel_tad(func, 0, numOfSubArrs);
  }
}

////////////////////////////////////////////////////////////////////////
void stack(LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output, const int dim) {
  // Strings have their own byte lengths and SD_COMMON_TYPES holds no string type: string_stack.h.
  if (output.isS()) {
    stackStrings(inArrs, output, dim);
    return;
  }
  // A numeric stack converts each input numerically (stack_), and no string <-> number conversion exists (cast
  // requires isS(input) == isS(target); stackStrings refuses a numeric input into a string output).
  for (size_t i = 0; i < inArrs.size(); ++i) {
    if (inArrs[i]->isEmpty() || !inArrs[i]->isS()) continue;
    const std::string message = "helpers::stack: input " + std::to_string(i) + " is a string (" +
                                DataTypeUtils::asString(inArrs[i]->dataType()) + ") and the output is " +
                                DataTypeUtils::asString(output.dataType()) + "; a numeric stack moves numbers only";
    THROW_EXCEPTION(message.c_str());
  }
#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
  if (isFp8Storage(output.dataType())) {
    // An input in the output's FP8 format moves as bytes through its UINT8 view; any other input (the other FP8
    // format, or any common type, UINT8 included) converts numerically into the FP8 output.
    std::vector<NDArray*> sameFormat(inArrs.size(), nullptr);
    for (size_t i = 0; i < inArrs.size(); ++i) {
      if (inArrs[i]->dataType() == output.dataType()) sameFormat[i] = inArrs[i];
    }
    Fp8StorageViews inputs(sameFormat);
    Fp8StorageViews outputs({&output});
    stack_<uint8_t>(context, inArrs, inputs.arrays, output, *outputs.arrays[0], dim);
    return;
  }
#endif
  BUILD_SINGLE_SELECTOR(output.dataType(), stack_, (context, inArrs, inArrs, output, output, dim), SD_COMMON_TYPES);
}
BUILD_SINGLE_TEMPLATE( void stack_,
                      (LaunchContext* context, const std::vector<NDArray*>& inArrs,
                       const std::vector<NDArray*>& storageIn, NDArray& output, NDArray& storageOut, const int dim),
                      SD_COMMON_TYPES);

///////////////////////////////////////////////////////////////////
template <typename T>
static void unstack_(LaunchContext* context, NDArray& input, const std::vector<NDArray*>& outArrs, const int dim) {
  const int numOfSubArrs = outArrs.size();

  if (outArrs[0]->rankOf() == 0) {
    auto func = PRAGMA_THREADS_FOR {
      for (auto i = start; i < stop; i++) outArrs[i]->p<T>(0, input.t<T>(i));
    };

    samediff::Threads::parallel_for(func, 0, numOfSubArrs);
  } else {
    std::vector<sd::LongType> dimVec = {dim};
    auto vec = ShapeUtils::evalDimsToExclude(input.rankOf(), 1,dimVec.data());
    auto xTadPack = ConstantTadHelper::getInstance().tadForDimensions(
        input.shapeInfo(), vec);
    auto xTadShapeInfo = xTadPack->primaryShapeInfo();
    delete vec;

    const sd::LongType tadLength = shape::length(xTadShapeInfo);
    const size_t bytesToCopy = tadLength * sizeof(T);

    // memcpy only into an output that holds its elements in the TAD's own memory order (sameDenseLayout); every other
    // one is written by TransformAny Assign, which maps logical coordinates through each side's own strides. Decided
    // per output: outputs may differ in layout.
    auto func = PRAGMA_THREADS_FOR {
      for (auto i = start; i < stop; i++) {
        auto xBuff = input.bufferWithOffset(xTadPack->primaryOffsets()[i]);
        if (sameDenseLayout(xTadShapeInfo, outArrs[i]->shapeInfo())) {
          std::memcpy(outArrs[i]->buffer(), xBuff, bytesToCopy);
          continue;
        }
        NativeOpExecutioner::execTransformAny(
            input.getContext(), transform::Assign, xBuff, xTadShapeInfo, nullptr /*input specialBuffer*/,
            nullptr /*input special*/, outArrs[i]->buffer(), outArrs[i]->shapeInfo(), nullptr /*output specialBuffer*/,
            nullptr /*output special*/, nullptr, false /*allowParallelism*/);
      }
    };
    samediff::Threads::parallel_tad(func, 0, numOfSubArrs);
  }
}

////////////////////////////////////////////////////////////////////////
void unstack(LaunchContext* context, NDArray& input, const std::vector<NDArray*>& outArrs, const int dim) {
  // Strings have their own byte lengths and SD_COMMON_TYPES holds no string type: string_stack.h.
  if (input.isS()) {
    unstackStrings(input, outArrs, dim);
    return;
  }
#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
  if (isFp8Storage(input.dataType())) {
    requireFp8Storage("helpers::unstack", outArrs, input.dataType());
    Fp8StorageViews inputs({&input});
    Fp8StorageViews outputs(outArrs);
    unstack_<uint8_t>(context, *inputs.arrays[0], outputs.arrays, dim);
    return;
  }
#endif
  BUILD_SINGLE_SELECTOR(input.dataType(), unstack_, (context, input, outArrs, dim), SD_COMMON_TYPES);
}
BUILD_SINGLE_TEMPLATE( void unstack_,
                      (LaunchContext* context, NDArray& input, const std::vector<NDArray*>& outArrs, const int dim), 
                      SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif