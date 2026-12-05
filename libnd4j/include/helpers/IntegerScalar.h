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

// One integer element of any integer storage dtype, read as a signed 64 bit value where it lives: a host pointer
// on the host, a device pointer inside a kernel. The operands that carry a count, a bound or a position in an
// integer tensor whose dtype the op does not fix (matrix_band_part's band bounds, the KV in-place attention ops'
// cache position) read it through this one switch, so every width and signedness converts the same way on every
// backend and inside every kernel:
//   - every signed integer sign-extends and every unsigned one zero-extends;
//   - a UINT64 above the signed range becomes the largest signed value, which every range refuses (never a wrapped
//     negative, which a bound would read as "keep all" and a position as a refused-but-misreported start).
// A caller admits the dtype first (isIntegerScalarType); integerScalarAsLong returns 0 for any other dtype.

#ifndef LIBND4J_HELPERS_INTEGER_SCALAR_H
#define LIBND4J_HELPERS_INTEGER_SCALAR_H

#include <array/DataType.h>
#include <array/DataTypeUtils.h>
#include <system/common.h>

#include <cstdint>

namespace sd {

/** Whether `type` is an integer storage dtype integerScalarAsLong reads: every ALL_INTS type. */
SD_HOST_DEVICE SD_INLINE bool isIntegerScalarType(DataType type) {
  switch (type) {
    case DataType::INT8:
    case DataType::UINT8:
    case DataType::INT16:
    case DataType::UINT16:
    case DataType::INT32:
    case DataType::UINT32:
    case DataType::INT64:
    case DataType::UINT64:
      return true;
    default:
      return false;
  }
}

/** The integer at `element` (of dtype `type`, isIntegerScalarType) as a signed 64 bit value; see the header. */
SD_HOST_DEVICE SD_INLINE LongType integerScalarAsLong(const void* element, DataType type) {
  switch (type) {
    case DataType::INT8:
      return static_cast<LongType>(*static_cast<const int8_t*>(element));
    case DataType::UINT8:
      return static_cast<LongType>(*static_cast<const uint8_t*>(element));
    case DataType::INT16:
      return static_cast<LongType>(*static_cast<const int16_t*>(element));
    case DataType::UINT16:
      return static_cast<LongType>(*static_cast<const uint16_t*>(element));
    case DataType::INT32:
      return static_cast<LongType>(*static_cast<const int32_t*>(element));
    case DataType::UINT32:
      return static_cast<LongType>(*static_cast<const uint32_t*>(element));
    case DataType::INT64:
      return static_cast<LongType>(*static_cast<const int64_t*>(element));
    case DataType::UINT64: {
      const uint64_t value = *static_cast<const uint64_t*>(element);
      const auto largest = static_cast<uint64_t>(DataTypeUtils::max<LongType>());
      return value > largest ? DataTypeUtils::max<LongType>() : static_cast<LongType>(value);
    }
    default:
      return 0;
  }
}

}  // namespace sd

#endif  // LIBND4J_HELPERS_INTEGER_SCALAR_H
