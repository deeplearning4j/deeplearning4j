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

// The KV cache position as one INT64 on host builds (helpers/kv_position.h): every CPU buffer is the host's.

#include <array/DataTypeUtils.h>
#include <ops/declarable/helpers/kv_position.h>
#include <system/op_boilerplate.h>

#include <string>

namespace sd {
namespace ops {
namespace helpers {

const void* kvPositionAsInt64(LaunchContext* context, NDArray* position, PointersManager& scratch,
                              LongType& hostValue, std::vector<LongType>& hostValues) {
  (void)context;
  (void)scratch;
  const DataType type = position->dataType();
  const LongType count = position->lengthOf();
  if (type == DataType::INT64 && (count <= 1 || position->ews() == 1)) {
    if (position->buffer() != nullptr && count >= 1) {
      hostValue = *reinterpret_cast<const LongType*>(position->buffer());
    }
    return position->buffer();
  }
  if (!isIntegerScalarType(type)) {
    const std::string message = "KV cache position: dtype " + DataTypeUtils::asString(type) +
                                " is not an integer type; the position is the window start";
    THROW_EXCEPTION(message.c_str());
  }
  if (count <= 1) {
    hostValue = integerScalarAsLong(position->buffer(), type);
    return &hostValue;
  }
  hostValues.resize(static_cast<size_t>(count));
  const LongType elemStride = position->rankOf() >= 1 ? position->strideAt(0) : 1;
  const size_t elemSize = DataTypeUtils::sizeOfElement(type);
  const auto* bytes = reinterpret_cast<const uint8_t*>(position->buffer());
  for (LongType i = 0; i < count; ++i) {
    hostValues[static_cast<size_t>(i)] =
        integerScalarAsLong(bytes + static_cast<size_t>(i * elemStride) * elemSize, type);
  }
  hostValue = hostValues[0];
  return hostValues.data();
}

const void* kvPositionAsInt64(LaunchContext* context, NDArray* position, PointersManager& scratch,
                              LongType& hostValue) {
  const DataType type = position->dataType();
  if (type == DataType::INT64 && (position->lengthOf() <= 1 || position->ews() == 1)) {
    if (position->buffer() != nullptr) {
      hostValue = *reinterpret_cast<const LongType*>(position->buffer());
    }
    return position->buffer();
  }
  if (!isIntegerScalarType(type)) {
    const std::string message = "KV cache position: dtype " + DataTypeUtils::asString(type) +
                                " is not an integer type; the position is the window start";
    THROW_EXCEPTION(message.c_str());
  }
  hostValue = integerScalarAsLong(position->buffer(), type);
  return &hostValue;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
