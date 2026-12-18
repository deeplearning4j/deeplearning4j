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
// Gather-family index widening (CUDA), shared by helpers/cuda/gather.cu, gather_bp.cu, gather_nd.cu,
// scatter.cu (scatterND) and top_k.cu (in_top_k targets).
//
// gather / gather_bp declare their indices as every integer dtype (ALL_INTS). The gather kernels
// are templated on the index type only for INT32/INT64 (SD_INDEXING_TYPES); instantiating every
// gather kernel for all eight integer dtypes would multiply the SD_COMMON_TYPES x index matrix
// four-fold. Instead, indices stored as INT8/UINT8/INT16/UINT16/UINT32/UINT64 are widened once,
// on device and on the op stream, into a dense C-order INT64 temporary of the indices' shape, and
// the INT64 kernel instantiation runs on that.
//
// Value semantics are exactly the CPU helpers' (NDArray::e<LongType> -> static_cast<LongType>):
// every int8/uint8/int16/uint16/uint32 value is exact; a uint64 value above INT64_MAX wraps to a
// negative LongType (two's complement, as on the host) and then clamps to 0 in the gather kernels.
//
// No synchronization and no host round trip: the temporary comes from PointersManager (the
// capture bump workspace under CUDA-graph capture, otherwise the stream-ordered pool, released
// stream-ordered when the manager goes out of scope after the consuming launch), the device shape
// info is a constant shape buffer, and the error check is the capture-aware sticky check.
//
#ifndef LIBND4J_HELPERS_CUDA_GATHER_INDEX_CAST_CUH
#define LIBND4J_HELPERS_CUDA_GATHER_INDEX_CAST_CUH

#include <array/NDArray.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/shape.h>
#include <system/op_boilerplate.h>
#include <types/types.h>

#include <string>

namespace sd {
namespace ops {
namespace helpers {

// Logical (C-order) element i of the indices view -> dense INT64 slot i. The source may be any
// offset/stepped/F-order view: specialBuffer() is already shifted, offsets are stride-derived.
template <typename Y>
SD_KERNEL static void gatherIndicesToInt64Kernel(const void* vy, const LongType* yShapeInfo, LongType* z,
                                                 const LongType length) {
  const Y* y = reinterpret_cast<const Y*>(vy);
  const LongType rank = shape::rank(yShapeInfo);
  const LongType* yShape = shape::shapeOf(yShapeInfo);
  const LongType* yStride = shape::stride(yShapeInfo);

  for (LongType linearIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linearIndex < length;
       linearIndex += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType rem = linearIndex;
    LongType yOffset = 0;
    for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
      const LongType dim = yShape[d];
      if (dim > 1) {
        const LongType coord = rem % dim;
        rem /= dim;
        yOffset += coord * yStride[d];
      }
    }
    z[linearIndex] = static_cast<LongType>(y[yOffset]);
  }
}

template <typename Y>
static void gatherIndicesToInt64Launch_(cudaStream_t* stream, const dim3& launchDims, const void* vy,
                                        const LongType* yShapeInfo, LongType* z, const LongType length) {
  gatherIndicesToInt64Kernel<Y><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(vy, yShapeInfo, z, length);
}

// Resolves the device index operand for a gather-family kernel. INT32/INT64 indices are used in
// place; any other integer dtype is widened to a dense INT64 temporary owned by `manager` (which
// must outlive the consuming launch). Requires NDArray::prepareSpecialUse on `indices` first.
// `caller` names the consuming op/helper (e.g. "gather", "gather_nd", "scatterND") and prefixes
// every error raised here, so a failure points at the op that actually supplied the indices.
static void gatherResolveDeviceIndices(LaunchContext* context, PointersManager& manager, NDArray* indices,
                                       const void*& yBuffer, const LongType*& yShapeInfo, DataType& yType,
                                       const char* caller) {
  const DataType type = indices->dataType();
  const LongType length = indices->lengthOf();
  if (type == INT32 || type == INT64 || length <= 0) {
    yBuffer = indices->specialBuffer();
    yShapeInfo = indices->specialShapeInfo();
    yType = type;
    return;
  }
  if (!DataTypeUtils::isZ(type)) {
    std::string error = caller != nullptr ? caller : "indices";
    error += ": indices must have an integer data type, but got ";
    error += DataTypeUtils::asString(type);
    THROW_EXCEPTION(error.c_str());
  }

  auto* widened = reinterpret_cast<LongType*>(manager.allocateDevMem(static_cast<size_t>(length) * sizeof(LongType)));
  const LongType* widenedShapeInfo =
      ConstantShapeHelper::getInstance()
          .bufferForShapeInfo(INT64, 'c', static_cast<int>(indices->rankOf()),
                              const_cast<LongType*>(shape::shapeOf(indices->shapeInfo())))
          ->special();

  const dim3 launchDims = getGridStrideLaunchDims("gather_index_cast", length);
  cudaStream_t* stream = context->getCudaStream();
  const void* source = indices->specialBuffer();
  const LongType* sourceShapeInfo = indices->specialShapeInfo();
  BUILD_SINGLE_SELECTOR(type, gatherIndicesToInt64Launch_,
                        (stream, launchDims, source, sourceShapeInfo, widened, length), SD_INTEGER_TYPES);
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    std::string where = caller != nullptr ? caller : "indices";
    where += ": gatherIndicesToInt64Kernel failed";
    DebugHelper::checkGlobalErrorCode(where.c_str());
  }

  yBuffer = widened;
  yShapeInfo = widenedShapeInfo;
  yType = INT64;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_CUDA_GATHER_INDEX_CAST_CUH
