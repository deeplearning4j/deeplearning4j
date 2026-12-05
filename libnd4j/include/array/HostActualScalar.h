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

#ifndef LIBND4J_ARRAY_HOSTACTUALSCALAR_H
#define LIBND4J_ARRAY_HOSTACTUALSCALAR_H

#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <types/bfloat16.h>
#include <types/float16.h>

#include <cstdint>

namespace sd {

/**
 * Element 0 of a numeric operand whose host copy is current, read without any coherence call: no
 * preparePrimaryUse, no sync, no tick (NDArray::e<LongType>(0) calls preparePrimaryUse). The runtime guards
 * (graph/dispatch/HostGuardVerdict.h) read their scalar operands through it: a host read is legal only when
 * NDArray::isActualOnHostSide() holds, and a device-resident operand is the consuming kernel's device record
 * (execution/KernelStatusRecord.h).
 *
 * The value converts as e<LongType>(0) converts it, with one widening: an integer of any width sign- or
 * zero-extends, and a UINT64 above the signed range becomes the largest signed value (never a wrapped negative,
 * which a guard would read as "keep all", "the last axis" or an admissible position; saturated, every range
 * refuses it, as segment_sem::idToLong and integerScalarAsLong (helpers/IntegerScalar.h) read it). A floating value truncates, BOOL is
 * 0 or 1. Returns false, leaving `out` untouched, for a null or empty array, one whose
 * host copy is not current or that has no host buffer, and a dtype outside these (FP8 storage, strings).
 */
inline bool readHostActualScalarAsLong(NDArray* array, LongType* out) {
  if (array == nullptr || array->isEmpty() || array->lengthOf() < 1 || !array->isActualOnHostSide()) return false;
  if (array->dataBuffer() == nullptr || array->dataBuffer()->primary() == nullptr) return false;
  // buffer() is already shifted to the array's own first element: logical element 0 sits there whatever the
  // strides.
  const void* first = array->buffer();
  switch (array->dataType()) {
    case DataType::BOOL:
      *out = *static_cast<const bool*>(first) ? 1 : 0;
      return true;
    case DataType::INT8:
      *out = static_cast<LongType>(*static_cast<const int8_t*>(first));
      return true;
    case DataType::UINT8:
      *out = static_cast<LongType>(*static_cast<const uint8_t*>(first));
      return true;
    case DataType::INT16:
      *out = static_cast<LongType>(*static_cast<const int16_t*>(first));
      return true;
    case DataType::UINT16:
      *out = static_cast<LongType>(*static_cast<const uint16_t*>(first));
      return true;
    case DataType::INT32:
      *out = static_cast<LongType>(*static_cast<const int32_t*>(first));
      return true;
    case DataType::UINT32:
      *out = static_cast<LongType>(*static_cast<const uint32_t*>(first));
      return true;
    case DataType::INT64:
      *out = static_cast<LongType>(*static_cast<const int64_t*>(first));
      return true;
    case DataType::UINT64: {
      const uint64_t value = *static_cast<const uint64_t*>(first);
      const auto largest = static_cast<uint64_t>(DataTypeUtils::max<LongType>());
      *out = value > largest ? DataTypeUtils::max<LongType>() : static_cast<LongType>(value);
      return true;
    }
    case DataType::HALF:
      *out = static_cast<LongType>(static_cast<float>(*static_cast<const float16*>(first)));
      return true;
    case DataType::BFLOAT16:
      *out = static_cast<LongType>(static_cast<float>(*static_cast<const bfloat16*>(first)));
      return true;
    case DataType::FLOAT32:
      *out = static_cast<LongType>(*static_cast<const float*>(first));
      return true;
    case DataType::DOUBLE:
      *out = static_cast<LongType>(*static_cast<const double*>(first));
      return true;
    default:
      return false;
  }
}

}  // namespace sd

#endif  // LIBND4J_ARRAY_HOSTACTUALSCALAR_H
