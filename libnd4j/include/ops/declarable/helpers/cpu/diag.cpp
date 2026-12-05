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
// Created by GS <sgazeos@gmail.com> on 4/6/2018.
//
#include <array/ResultSet.h>
#include <execution/Threads.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/diag.h>

#include <string>
#include <vector>
#if NOT_EXCLUDED(OP_diag) || NOT_EXCLUDED(OP_diag_part)
namespace sd {
namespace ops {
namespace helpers {

#if NOT_EXCLUDED(OP_diag)
//////////////////////////////////////////////////////////////////////////
// Returns a batched matrix tensor with new batched diagonal values.
// for detailed explanations please take a look on web page:
// https://www.tensorflow.org/api_docs/python/tf/matrix_set_diag
template <typename T>
static void _diagFunctor(NDArray* input, NDArray* output) {
  const int inLength = input->isScalar() ? 1 : input->lengthOf();

  for (int i = 0; i < inLength; ++i) output->p<T>(i * (inLength + 1), (*input).e<T>(i));
}

void diagFunctor(sd::LaunchContext* context, NDArray* input, NDArray* output) {
  if (input->isS()) {
    const LongType inLen = input->isScalar() ? 1 : input->lengthOf();
    const LongType outLen = output->lengthOf();
    std::vector<sd::strings::SourceElement> map(static_cast<size_t>(outLen));
    for (LongType i = 0; i < inLen; ++i) {
      const LongType outIdx = i * (inLen + 1);
      if (outIdx < outLen) map[static_cast<size_t>(outIdx)] = {0, i};
    }
    sd::strings::writeMapped("diag", {input}, *output, map);
    return;
  }
  auto xType = input->dataType();

  BUILD_SINGLE_SELECTOR(xType, _diagFunctor, (input, output), SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE( void _diagFunctor, (NDArray* input, NDArray* output);, SD_COMMON_TYPES);
#endif

#if NOT_EXCLUDED(OP_diag_part)
//////////////////////////////////////////////////////////////////////////
// diag_part: output element j is the input's diagonal element j. The input (rank 2k, every extent n) read as the
// square [n^k, n^k] matrix in logical C order holds that element at linear index j * (outLen + 1).
// Each operand maps its logical index through its own shape and strides, so views and F-order arrays read and write
// the right elements. The element is moved in its own type: an FP8 STORAGE_COPY call (ADR-0203 section 6) hands
// both operands as UINT8 views of their own bytes, and moves them bit for bit.
template <typename T>
static void diagPart_(NDArray* input, NDArray* output) {
  const LongType outLen = output->lengthOf();
  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();
  const LongType* xShapeInfo = input->shapeInfo();
  const LongType* zShapeInfo = output->shapeInfo();
  const int xRank = shape::rank(xShapeInfo);
  const int zRank = shape::rank(zShapeInfo);
  const LongType* xShape = shape::shapeOf(xShapeInfo);
  const LongType* xStride = shape::stride(xShapeInfo);
  const LongType* zShape = shape::shapeOf(zShapeInfo);
  const LongType* zStride = shape::stride(zShapeInfo);

  auto func = PRAGMA_THREADS_FOR {
    LongType xCoords[SD_MAX_RANK];
    LongType zCoords[SD_MAX_RANK];
    LongType xOffset;
    LongType zOffset;
    for (auto outIndex = start; outIndex < stop; outIndex++) {
      const LongType inIndex = outIndex * (outLen + 1);
      INDEX2COORDS(outIndex, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);
      INDEX2COORDS(inIndex, xRank, xShape, xCoords);
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      z[zOffset] = x[xOffset];
    }
  };
  samediff::Threads::parallel_for(func, 0, outLen);
}

// A string element is variable-length storage (helpers/StringStorage.h), not a fixed-width element:
// route through sd::strings::writeMapped (StringMovement.h) rather than NDArray::p(i, &scalar).
static void diagPartStrings(NDArray* input, NDArray* output) {
  const LongType outLen = output->lengthOf();
  std::vector<LongType> map(static_cast<size_t>(outLen));
  for (LongType outIndex = 0; outIndex < outLen; ++outIndex)
    map[static_cast<size_t>(outIndex)] = outIndex * (outLen + 1);
  sd::strings::writeMapped("diag_part", *input, *output, map);
}

void diagPartFunctor(sd::LaunchContext* context, NDArray * input, NDArray* output) {
  if (input->dataType() != output->dataType()) {
    const std::string message = std::string("diag_part: output type ") + DataTypeUtils::asString(output->dataType()) +
                                " differs from input type " + DataTypeUtils::asString(input->dataType());
    THROW_EXCEPTION(message.c_str());
  }
  if (output->lengthOf() == 0) return;
  if (input->isS()) {
    diagPartStrings(input, output);
    return;
  }
  NDArray::preparePrimaryUse({output}, {input});
  BUILD_SINGLE_SELECTOR(output->dataType(), diagPart_, (input, output), SD_COMMON_TYPES);
  NDArray::registerPrimaryUse({output}, {input});
}

BUILD_SINGLE_TEMPLATE( void diagPart_, (NDArray* input, NDArray* output);, SD_COMMON_TYPES);
#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
