/* ******************************************************************************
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
// The launch contract every RMS-normalized row kernel shares (rms_norm.cu's
// rmsNormKernel family, fused_qk_norm_rope.cu): one block per row on a
// grid-stride loop, the block width the RMS row block resolves to
// (kernelspec/ReduceBlock.h rmsNormRowBlock), so device::blockReduceSum folds
// a row's sum of squares in the one tree native CPU (cpu/RowBlockFold.h) and
// every compiled lane reproduce.
//

#ifndef LIBND4J_HELPERS_CUDA_RMS_NORM_LAUNCH_CUH
#define LIBND4J_HELPERS_CUDA_RMS_NORM_LAUNCH_CUH

#include <cuda_runtime.h>
#include <execution/LaunchContext.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <helpers/shape.h>

#include <stdexcept>

namespace sd {
namespace ops {
namespace helpers {

constexpr int RMS_WARP_SIZE = 32;

static SD_INLINE size_t rmsSharedMemoryPerBlock(LaunchContext* context) {
  int maxShared = 0;
  if (cudaDeviceGetAttribute(&maxShared, cudaDevAttrMaxSharedMemoryPerBlock, context->getDeviceID()) != cudaSuccess)
    throw std::runtime_error("RMS normalization: cannot query shared memory limit");
  return static_cast<size_t>(maxShared);
}

// All normalization kernels share the registered normalization/linear launch
// family for the grid and shared memory; a block reduces a `rowLength` row in
// the RMS row block every lowering lane reproduces (kernelspec/ReduceBlock.h).
// Validate overrides before any launch; full warps are required by
// device::blockReduceSum's shuffle mask.
static SD_INLINE dim3 rmsLaunchDims(LaunchContext* context, LongType rowLength) {
  dim3 dims = getLaunchDims("rms_norm_linear");
  dims.y = static_cast<unsigned int>(kernelspec::resolveReduceBlock(kernelspec::rmsNormRowBlock(), rowLength).threads);
  // Per-attribute queries: cudaGetDeviceProperties fills the whole struct and is far
  // slower, and every normalization launch passes through here.
  const int device = context->getDeviceID();
  int maxGridX = 0;
  int maxThreads = 0;
  int maxBlockX = 0;
  if (cudaDeviceGetAttribute(&maxGridX, cudaDevAttrMaxGridDimX, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxThreads, cudaDevAttrMaxThreadsPerBlock, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxBlockX, cudaDevAttrMaxBlockDimX, device) != cudaSuccess)
    throw std::runtime_error("RMS normalization: cannot query device launch limits");
  if (dims.x == 0 || dims.x > static_cast<unsigned int>(maxGridX) ||
      dims.y == 0 || dims.y > static_cast<unsigned int>(maxThreads) ||
      dims.y > static_cast<unsigned int>(maxBlockX) || dims.y % RMS_WARP_SIZE != 0)
    throw std::invalid_argument("RMS normalization: invalid launch dimensions (full warps required)");
  const size_t sharedPerBlock = rmsSharedMemoryPerBlock(context);
  const size_t requiredShared = size_t(dims.y / RMS_WARP_SIZE) * sizeof(double);
  if (requiredShared > sharedPerBlock || dims.z > sharedPerBlock)
    throw std::invalid_argument("RMS normalization: insufficient shared memory");
  return dims;
}

// Rows are logical C-order coordinates over the leading rank - 1 dimensions,
// placed through the array's own strides; buffer pointers already include the
// view base offset.
SD_DEVICE SD_INLINE LongType rmsRowOffset(LongType row, const LongType* info) {
  const int leadingRank = shape::rank(info) - 1;
  LongType coords[SD_MAX_RANK];
  LongType offset;
  INDEX2COORDS(row, leadingRank, shape::shapeOf(info), coords);
  COORDS2INDEX(leadingRank, shape::stride(info), coords, offset);
  return offset;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_CUDA_RMS_NORM_LAUNCH_CUH
