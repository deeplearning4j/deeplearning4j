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
 *  SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// Workgroup-per-attention-row schedule shared by the Vulkan segment recorder
// (dispatch geometry, admission) and the attention lowerings in
// VulkanOpLowerings.cpp (flash_attention, grouped_query_attention,
// sliding_window_attention, dot_product_attention(_v2 decode),
// onnx_multi_head_attention and the attention backward passes).
//
// It is the Vulkan form of the CUDA fusedGQADecodeKernel launch
// (FlashAttentionHelper.cu): one block of blockSize threads per
// (batch, query row, query head), the threads cooperating over KV positions
// in tiles of blockSize keys held in shared memory, scores computed once per
// key with an online softmax (running max/sum with rescaling) and AccT
// accumulators. The CUDA kernel uses GQA_DECODE_TILE_SIZE_KV == 256 threads ==
// 256 keys per tile; Vulkan asks vulkanWorkgroupSize for the same 256 and
// takes what the device admits.
//
// Workgroup memory per workgroup (all AccT):
//   query row [queryDim] + output accumulator [valueDim] +
//   tile weights [blockSize] + reduction scratch [blockSize]
// The CUDA kernel's layout is tile scores + headDim accumulator; the query
// row is staged once so each score reads Q from shared memory instead of
// global memory, and the reduction scratch is the CUDA reduceScratch.
//
// The grid is the number of attention units clamped to the Vulkan 1.0
// guaranteed maxComputeWorkGroupCount[0] (65535, a spec minimum, not a device
// constant); kernels walk units with a workgroup-uniform grid-stride loop
// when there are more, exactly like VulkanRowSchedule. Both sides compute the
// identical plan from this header, so the gpu.launch grid always equals the
// vkCmdDispatch group count.
//
// Pure C++: no Vulkan or MLIR dependency.
//
#ifndef LIBND4J_VULKAN_ATTENTION_SCHEDULE_H
#define LIBND4J_VULKAN_ATTENTION_SCHEDULE_H

#include <cstdint>

#include "VulkanRowSchedule.h"

namespace sd {
namespace graph {

/** CUDA GQA_DECODE_TILE_SIZE_KV: threads per block and keys per tile. */
constexpr int64_t kVulkanAttentionPreferredWorkgroupSize = 256;
/**
 * Accumulator bytes the recorder budgets per workgroup-memory element. The
 * widest accumulator any attention lowering uses is f64 (DOUBLE inputs), so
 * the recorder plans with 8 bytes and the plan always fits whatever
 * accumulator the lowering picks.
 */
constexpr int64_t kVulkanAttentionAccumulatorBytes = 8;

/** Workgroup-memory elements (AccT) one attention workgroup allocates. */
inline int64_t vulkanAttentionScratchElements(int64_t queryDim,
                                              int64_t valueDim,
                                              int64_t blockSize) {
  return queryDim + valueDim + 2 * blockSize;
}

/**
 * Largest power-of-two block <= the device-admitted size `deviceBlockSize`
 * whose workgroup memory fits maxSharedBytes (0 = unknown, no cap). Returns
 * 0 when even a one-invocation workgroup cannot hold the query and output
 * rows: the recorder must then not admit the op.
 */
inline int64_t vulkanAttentionBlockSize(int64_t deviceBlockSize,
                                        int64_t queryDim, int64_t valueDim,
                                        int64_t maxSharedBytes) {
  int64_t block = deviceBlockSize < 1 ? 1 : deviceBlockSize;
  if (maxSharedBytes <= 0) return block;
  while (block > 1 &&
         vulkanAttentionScratchElements(queryDim, valueDim, block) *
                 kVulkanAttentionAccumulatorBytes >
             maxSharedBytes) {
    block /= 2;
  }
  if (vulkanAttentionScratchElements(queryDim, valueDim, block) *
          kVulkanAttentionAccumulatorBytes >
      maxSharedBytes) {
    return 0;
  }
  return block;
}

struct VulkanAttentionSchedule {
  int64_t blockSize = 1;  // invocations per workgroup == keys per tile
  int64_t units = 1;      // attention rows: batch * queryRows * heads
  int64_t gridX = 1;      // min(units, kVulkanPortableMaxGroupCount)

  bool gridStrides() const { return units > gridX; }
};

inline VulkanAttentionSchedule vulkanAttentionSchedule(int64_t units,
                                                       int64_t blockSize) {
  VulkanAttentionSchedule s;
  s.blockSize = blockSize < 1 ? 1 : blockSize;
  s.units = units < 1 ? 1 : units;
  s.gridX = s.units < kVulkanPortableMaxGroupCount
                ? s.units
                : kVulkanPortableMaxGroupCount;
  return s;
}

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_VULKAN_ATTENTION_SCHEDULE_H
