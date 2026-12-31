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

// The KV cache position as one INT64 on the device (helpers/kv_position.h): an INT64 position is its own device
// buffer; any other integer dtype is converted on the context's stream by one thread, never read back.

#include <array/DataTypeUtils.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <ops/declarable/helpers/kv_position.h>
#include <system/op_boilerplate.h>

#include <string>

namespace sd {
namespace ops {
namespace helpers {

// Converts `count` integer elements of dtype `type` (strided by `elemStride` elements) at `position` into
// contiguous INT64 elements at `converted`.
static SD_KERNEL void kvPositionAsInt64Kernel(const void* position, DataType type, LongType count, LongType elemStride,
                                              size_t elemSize, LongType* converted) {
  const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const auto* bytes = reinterpret_cast<const uint8_t*>(position);
  for (LongType i = idx; i < count; i += step) {
    converted[i] = integerScalarAsLong(bytes + static_cast<size_t>(i * elemStride) * elemSize, type);
  }
}

const void* kvPositionAsInt64(LaunchContext* context, NDArray* position, PointersManager& scratch,
                              LongType& hostValue, std::vector<LongType>& hostValues) {
  (void)hostValue;
  (void)hostValues;
  const DataType type = position->dataType();
  const LongType count = position->lengthOf();
  if (type == DataType::INT64 && (count <= 1 || position->ews() == 1)) return position->specialBuffer();
  if (!isIntegerScalarType(type)) {
    const std::string message = "KV cache position: dtype " + DataTypeUtils::asString(type) +
                                " is not an integer type; the position is the window start";
    THROW_EXCEPTION(message.c_str());
  }
  const LongType elemStride = (count > 1 && position->rankOf() >= 1) ? position->strideAt(0) : 1;
  const size_t elemSize = DataTypeUtils::sizeOfElement(type);
  const dim3 dims = getGridStrideLaunchDims("kv_position_int64", count);
  auto* converted = reinterpret_cast<LongType*>(scratch.allocateDevMem(static_cast<size_t>(count) * sizeof(LongType)));
  auto stream = context->getCudaStream();
  NDArray::prepareSpecialUse({}, {position});
  kvPositionAsInt64Kernel<<<dims.x, dims.y, dims.z, *stream>>>(
      position->specialBuffer(), type, count, elemStride, elemSize, converted);
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("kvPositionAsInt64Kernel failed");
  NDArray::registerSpecialUse({}, {position});
  return converted;
}

const void* kvPositionAsInt64(LaunchContext* context, NDArray* position, PointersManager& scratch,
                              LongType& hostValue) {
  std::vector<LongType> unused;
  return kvPositionAsInt64(context, position, scratch, hostValue, unused);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
