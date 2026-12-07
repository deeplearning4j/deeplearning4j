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
//  @author GS <sgazeos@gmail.com>
//
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <math/WrappingArithmetic.h>
#include <ops/declarable/helpers/confusion.h>
#include <ops/op_types.h>

#include <type_traits>
#if NOT_EXCLUDED(OP_confusion_matrix)
namespace sd {
namespace ops {
namespace helpers {

namespace {
inline bool confusionDenseC_(NDArray* arr) {
  return arr != nullptr && shape::strideDescendingCAscendingF(arr->shapeInfo()) &&
         (arr->rankOf() <= 1 || arr->ordering() == 'c');
}
}  // namespace

template <typename T>
static void _confusionFunctor(NDArray* labels, NDArray* predictions, NDArray* weights, NDArray* output) {
  // Initialize output to zero
  output->nullify();

  const sd::LongType lLen = labels->lengthOf();
  if (lLen <= 0) {
    output->tickWriteHost();
    output->syncToDevice();
    return;
  }

  auto outputBuf = output->bufferAsT<T>();
  const sd::LongType stride0 = output->strideAt(0);
  const sd::LongType stride1 = output->strideAt(1);

  const bool lDense = confusionDenseC_(labels);
  const bool pDense = confusionDenseC_(predictions);
  const bool wDenseSame = (weights == nullptr) ||
                          (confusionDenseC_(weights) && weights->dataType() == output->dataType());
  const DataType lType = labels->dataType();
  const DataType pType = predictions->dataType();

  // Zero-allocation direct-pointer fast path for dense C-order INT32/INT64 labels & predictions.
  if (lDense && pDense && wDenseSame &&
      (lType == DataType::INT64 || lType == DataType::INT32) &&
      (pType == DataType::INT64 || pType == DataType::INT32)) {
    const void* lBuf = labels->buffer();
    const void* pBuf = predictions->buffer();
    const T* wBuf = weights != nullptr ? weights->bufferAsT<T>() : nullptr;
    const T one = static_cast<T>(1);
    for (sd::LongType j = 0; j < lLen; ++j) {
      const sd::LongType label =
          (lType == DataType::INT64) ? static_cast<const sd::LongType*>(lBuf)[j]
                                     : static_cast<sd::LongType>(static_cast<const int*>(lBuf)[j]);
      const sd::LongType pred =
          (pType == DataType::INT64) ? static_cast<const sd::LongType*>(pBuf)[j]
                                     : static_cast<sd::LongType>(static_cast<const int*>(pBuf)[j]);
      const T value = wBuf != nullptr ? wBuf[j] : one;
      const sd::LongType offset = label * stride0 + pred * stride1;
      if constexpr (std::is_integral<T>::value) {
        using Wrapping = sd::WrappingArithmeticOf<typename simdOps::AggregateType<T>::type>;
        outputBuf[offset] = static_cast<T>(static_cast<Wrapping>(outputBuf[offset]) + static_cast<Wrapping>(value));
      } else {
        outputBuf[offset] += value;
      }
    }
    output->tickWriteHost();
    output->syncToDevice();
    return;
  }

  // Fallback for strided or other index/weight dtypes.
  for (sd::LongType j = 0; j < lLen; ++j) {
    const sd::LongType label = labels->e<sd::LongType>(j);
    const sd::LongType pred = predictions->e<sd::LongType>(j);
    const T value = (weights == nullptr ? static_cast<T>(1) : weights->e<T>(j));
    const sd::LongType offset = label * stride0 + pred * stride1;
    if constexpr (std::is_integral<T>::value) {
      using Wrapping = sd::WrappingArithmeticOf<typename simdOps::AggregateType<T>::type>;
      outputBuf[offset] = static_cast<T>(static_cast<Wrapping>(outputBuf[offset]) + static_cast<Wrapping>(value));
    } else {
      outputBuf[offset] += value;
    }
  }
  output->tickWriteHost();
  output->syncToDevice();
}

void confusionFunctor(sd::LaunchContext* context, NDArray* labels, NDArray* predictions, NDArray* weights,
                      NDArray* output) {
  auto xType = output->dataType();  // weights can be null

  BUILD_SINGLE_SELECTOR(xType, _confusionFunctor, (labels, predictions, weights, output), SD_NUMERIC_TYPES);
}

BUILD_SINGLE_TEMPLATE( void _confusionFunctor,
                      (NDArray * labels, NDArray* predictions, NDArray* weights, NDArray* output);
                      , SD_NUMERIC_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif