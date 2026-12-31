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

// The cache position of the KV in-place attention ops (dot_product_attention_v2 input 7, onnx_multi_head_attention
// input 6): one element of any integer dtype (isIntegerScalarType, helpers/IntegerScalar.h) whose logical value is
// the window start. Every reader -- the KV in-place writers (kv_scatter.h kvInPlaceWrite / kvInPlaceWriteBSHD,
// kv_cache_quantize.h kvInPlaceWriteQuantisedBSHD) and the attention kernels' current-window bound
// (helpers/AttentionCacheWindow.h) -- takes it as one INT64 where it reads it: a host pointer on host builds, a device
// pointer inside a CUDA kernel, so a captured graph replays whatever value it holds. kvPositionAsInt64 hands them
// that INT64, so no reader ever dereferences a narrower position as INT64:
//   - an INT64 position is its own buffer: no work, the capture-stable address a replay's staging updates;
//   - any other integer dtype is converted by integerScalarAsLong (every width and signedness, a UINT64 above the
//     signed range saturating): on the host into `hostValue`; on CUDA by one kernel on the context's stream into an
//     INT64 from `scratch`. Under a graph capture the scratch is the capture workspace and the conversion is
//     captured, so a replay re-reads the position buffer. Nothing is read back and nothing waits.
// The returned pointer lives as long as `scratch` and `hostValue`, which the op keeps for its whole call. A position
// of a non-integer dtype throws.

#ifndef LIBND4J_HELPERS_KV_POSITION_H
#define LIBND4J_HELPERS_KV_POSITION_H

#include <array/NDArray.h>
#include <helpers/IntegerScalar.h>
#include <helpers/PointersManager.h>
#include <system/common.h>

#include <vector>

namespace sd {
namespace ops {
namespace helpers {

/**
 * Stride along the batch axis when indexing the INT64 buffer returned by kvPositionAsInt64:
 * 1 for a per-batch rank-1 [batch] position vector (batch > 1), 0 for a broadcast scalar.
 */
inline LongType kvPositionBatchStride(NDArray* position, LongType batch) {
  if (position == nullptr || batch <= 1 || position->lengthOf() <= 1) return 0;
  return position->lengthOf() >= batch ? static_cast<LongType>(1) : static_cast<LongType>(0);
}

SD_LIB_HIDDEN const void* kvPositionAsInt64(LaunchContext* context, NDArray* position, PointersManager& scratch,
                                            LongType& hostValue);

SD_LIB_HIDDEN const void* kvPositionAsInt64(LaunchContext* context, NDArray* position, PointersManager& scratch,
                                            LongType& hostValue, std::vector<LongType>& hostValues);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_KV_POSITION_H
