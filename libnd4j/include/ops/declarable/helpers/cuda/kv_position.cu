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

// The position of dtype `type` at `position` as one INT64 at `converted`. One thread; the body runs on thread 0 of
// block 0.
static SD_KERNEL void kvPositionAsInt64Kernel(const void* position, DataType type, LongType* converted) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  *converted = integerScalarAsLong(position, type);
}

const void* kvPositionAsInt64(LaunchContext* context, NDArray* position, PointersManager& scratch,
                              LongType& hostValue) {
  const DataType type = position->dataType();
  if (type == DataType::INT64) return position->specialBuffer();
  if (!isIntegerScalarType(type)) {
    const std::string message = "KV cache position: dtype " + DataTypeUtils::asString(type) +
                                " is not an integer type; the position is the window start";
    THROW_EXCEPTION(message.c_str());
  }
  // Launch geometry is validated before anything is allocated or prepared. Registry key "kv_position_int64": one
  // block, the body on thread 0 of block 0, no shared memory.
  const dim3 dims = getGridStrideLaunchDims("kv_position_int64", 1);
  // Under a graph capture this is the capture workspace, so the conversion is captured with a stable target.
  auto* converted = reinterpret_cast<LongType*>(scratch.allocateDevMem(sizeof(LongType)));
  auto stream = context->getCudaStream();
  NDArray::prepareSpecialUse({}, {position});
  kvPositionAsInt64Kernel<<<dims.x, dims.y, dims.z, *stream>>>(position->specialBuffer(), type, converted);
  // Launch errors are reported after the enqueue (no synchronization); inside a graph capture there is nothing to
  // query.
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("kvPositionAsInt64Kernel failed");
  NDArray::registerSpecialUse({}, {position});
  return converted;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
