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
// Block-per-row schedule shared by the Vulkan segment recorder (dispatch
// geometry) and the row-wise lowerings in VulkanOpLowerings.cpp (rms_norm,
// layer_norm, softmax/log_softmax/softmax_bp, the structured row recipes,
// prefix scan, the reduction family and index reductions). It is the Vulkan
// form of the CUDA launch these ops use: one block of `blockSize` threads per
// row, threads striding over the row with coalesced reads, a shared-memory
// tree reduction and AccT accumulators.
//
// Short rows pack several rows into one workgroup ("row block"): the
// workgroup is split into rowsPerGroup segments of lanesPerRow invocations,
// each segment owns one row and reduces it with a segmented tree reduction.
// lanesPerRow is the next power of two >= the row length, capped at the
// workgroup size, so no invocation idles on a long row and a 7-element row
// does not waste 249 of 256 invocations.
//
// The grid is the number of row groups clamped to the Vulkan 1.0 guaranteed
// maxComputeWorkGroupCount[0] (65535, a spec minimum every device meets, not a
// device constant); the kernels walk row groups with a workgroup-uniform
// grid-stride loop when there are more. Both sides compute the identical
// plan from this header, so the MLIR gpu.launch grid (which kernel outlining
// folds into gpu.grid_dim) always equals the vkCmdDispatch group count.
//
// Pure C++: no Vulkan or MLIR dependency.
//
#ifndef LIBND4J_VULKAN_ROW_SCHEDULE_H
#define LIBND4J_VULKAN_ROW_SCHEDULE_H

#include <cstdint>

namespace sd {
namespace graph {

/** Vulkan 1.0 minimum for maxComputeWorkGroupCount[0..2]. */
constexpr int64_t kVulkanPortableMaxGroupCount = 65535;
/** CUDA block size the row kernels use (TritonIRBuilder / softmax.cu). */
constexpr int64_t kVulkanRowPreferredWorkgroupSize = 256;
/**
 * Workgroup scratch bytes per invocation the row kernels may allocate: up to
 * four AccT slots of 8 bytes (variance/logsumexp/reduce3 state tuples in f64).
 * Passed to vulkanWorkgroupSize so the workgroup never exceeds
 * maxComputeSharedMemorySize.
 */
constexpr int64_t kVulkanRowScratchBytesPerInvocation = 32;
/**
 * Full-tensor (single output) reductions longer than this many elements per
 * invocation are split into a partial-reduction dispatch over chunks plus a
 * finalize dispatch, the CUDA two-stage reduce (reduce_*_cuda partial blocks
 * + the last-block finalize).
 */
constexpr int64_t kVulkanRowSplitElementsPerInvocation = 16;
/** Upper bound on stage-1 chunks; the finalize workgroup strides over them. */
constexpr int64_t kVulkanRowMaxChunks = 4096;
/**
 * Split partials buffer layout (recorder allocation and ReduceNDToSpirv
 * addressing): up to three state-tuple members per chunk (Welford
 * (count, mean, M2), cosine reduce3 sums), each held in two i32 words so f64
 * AccT and i64 positions keep their exact bits.
 */
constexpr int64_t kVulkanRowSplitMaxTupleMembers = 3;
constexpr int64_t kVulkanRowSplitWordsPerMember = 2;

/** i32 words of the partials buffer for `chunks` stage-1 chunks. */
inline int64_t vulkanRowSplitPartialWords(int64_t chunks) {
  return chunks * kVulkanRowSplitMaxTupleMembers *
         kVulkanRowSplitWordsPerMember;
}

inline int64_t vulkanRowNextPowerOfTwo(int64_t value) {
  int64_t p = 1;
  while (p < value && p < (int64_t{1} << 40)) p <<= 1;
  return p;
}

inline int64_t vulkanRowCeilDiv(int64_t a, int64_t b) {
  return b <= 0 ? 0 : (a + b - 1) / b;
}

struct VulkanRowSchedule {
  int64_t blockSize = 1;     // invocations per workgroup (power of two)
  int64_t lanesPerRow = 1;   // invocations reducing one row (power of two)
  int64_t rowsPerGroup = 1;  // blockSize / lanesPerRow
  int64_t rowGroups = 1;     // ceil(rows / rowsPerGroup)
  int64_t gridX = 1;         // min(rowGroups, kVulkanPortableMaxGroupCount)
  // Two-stage split (only for a single row; chunks == 1 means no split).
  int64_t chunks = 1;
  int64_t chunkLength = 0;

  bool split() const { return chunks > 1; }
  bool gridStrides() const { return rowGroups > gridX; }
};

/**
 * Plan rows x rowLength. blockSize must be a power of two (the value the
 * recorder obtained from vulkanWorkgroupSize and stamped as
 * nd4j.workgroup_size). rows == 0 still yields a valid one-group plan whose
 * kernels skip every row; recorders never dispatch empty ops.
 */
inline VulkanRowSchedule vulkanRowSchedule(int64_t rows, int64_t rowLength,
                                           int64_t blockSize,
                                           bool allowSplit = false) {
  VulkanRowSchedule s;
  if (blockSize < 1) blockSize = 1;
  s.blockSize = blockSize;
  const int64_t length = rowLength < 1 ? 1 : rowLength;
  const int64_t lanes = vulkanRowNextPowerOfTwo(length);
  s.lanesPerRow = lanes < blockSize ? lanes : blockSize;
  s.rowsPerGroup = blockSize / s.lanesPerRow;
  const int64_t rowCount = rows < 1 ? 1 : rows;
  s.rowGroups = vulkanRowCeilDiv(rowCount, s.rowsPerGroup);
  s.gridX = s.rowGroups < kVulkanPortableMaxGroupCount
                ? s.rowGroups
                : kVulkanPortableMaxGroupCount;
  if (allowSplit && rows == 1 &&
      rowLength > blockSize * kVulkanRowSplitElementsPerInvocation * 2) {
    const int64_t target = blockSize * kVulkanRowSplitElementsPerInvocation;
    int64_t chunks = vulkanRowCeilDiv(rowLength, target);
    if (chunks > kVulkanRowMaxChunks) chunks = kVulkanRowMaxChunks;
    int64_t chunkLength = vulkanRowCeilDiv(rowLength, chunks);
    chunkLength = vulkanRowCeilDiv(chunkLength, blockSize) * blockSize;
    s.chunkLength = chunkLength;
    s.chunks = vulkanRowCeilDiv(rowLength, chunkLength);
  }
  return s;
}

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_VULKAN_ROW_SCHEDULE_H
