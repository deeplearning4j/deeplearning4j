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

#ifndef LIBND4J_GRAPH_VULKAN_VULKANINDEXRANGEPROVER_H
#define LIBND4J_GRAPH_VULKAN_VULKANINDEXRANGEPROVER_H

#include <config.h>

// The Level Zero chip compiles VulkanSoftFloat64.cpp, which defines this class, too (its KERNEL-flavor producer runs
// the same legalization passes).
#if ((defined(HAVE_VULKAN) && HAVE_VULKAN) || (defined(HAVE_LEVELZERO) && HAVE_LEVELZERO)) && defined(HAVE_MLIR) && \
    HAVE_MLIR

#include <mlir/Analysis/DataFlowFramework.h>
#include <mlir/IR/OpDefinition.h>
#include <mlir/IR/Operation.h>
#include <mlir/IR/Value.h>

#include <llvm/ADT/DenseMap.h>

#include <cstdint>
#include <optional>
#include <utility>

namespace sd {
namespace graph {

// What the SPIR-V legalization may assume about an integer or `index` value on the TARGET, whose index is 32 or 64 bits
// wide (vulkanModuleNeeds64BitIndex), from mlir::dataflow::IntegerRangeAnalysis (ADR-0194 Vulkan leg). The analysis
// computes on 64-bit storage and presumes no index wrap (the TODO in upstream UnsignedWhenEquivalent.cpp), so a range
// alone proves nothing at a 32-bit index. A range is taken only when every index value it is computed from provably fits
// a signed 32-bit integer: then each operation of that computation yields the same value at either width. Along the
// operand slice:
//   - every index value's range lies in [INT32_MIN, INT32_MAX];
//   - an index operand an unsigned reader reads (divui, ceildivui, remui, minui, maxui, shrui, an unsigned cmpi) lies
//     in [0, UINT32_MAX], where the unsigned reading agrees at both widths. Past INT32_MAX it is accepted only as the
//     addi / subi / muli (no overflow flags) of operands that each fit: their 64-bit result is exact and its low 32
//     bits are the 32-bit result, which the reader reads unsigned. This is the row-group count
//     ceil(rows / rowsPerGroup) of SpirvSimtLane.h's workgroup walk;
//   - a single induction variable's increment never passes INT32_MAX: a positive step and upper bound + step - 1 <=
//     INT32_MAX (the analysis's range [lower, upper - 1] presumes the increment does not wrap). Its bounds' slices are
//     checked too;
//   - a gpu.launch id or size argument takes its range from the launch's size operand (gpu LaunchOp::inferResultRanges):
//     the dispatched size. VulkanSegmentRecorder dispatches vulkanStageSchedule(stage.rows) of the stage the module was
//     built from, and the constant is in the module text the cache keys. gpu.launch's own FoldLaunchArguments makes the
//     same assumption when it folds the id of a size-1 dimension to 0;
//   - any other block argument, and the result of an operation holding regions, is not accepted;
//   - a value of a non-integer type ends the slice. Its arithmetic does not depend on the index width, and an integer
//     produced from it is bounded by its own inferred range.
// An emitter may state a range that an operation's results provably hold (kernelspec::kSpirvIndexRangeAttribute,
// SpirvIndexRange.h: a NARROW SHAPE_TABLE extent lies in [0, kNarrowIndexLimit]). The analysis intersects what it
// infers with that range. Anything unproven is answered "no", and the caller keeps its exact general form.
class VulkanIndexRangeProver {
 public:
  explicit VulkanIndexRangeProver(mlir::Operation* root);

  VulkanIndexRangeProver(const VulkanIndexRangeProver&) = delete;
  VulkanIndexRangeProver& operator=(const VulkanIndexRangeProver&) = delete;

  // `value` is an index that is non-negative at the target's index width, so its widening may be the unsigned one.
  bool nonNegative(mlir::Value value);

  // The signed [min, max] of an integer or index `value`, holding at either index width. Empty when unproven.
  std::optional<std::pair<int64_t, int64_t>> provenRange(mlir::Value value);

  // Whether the 64-bit (or wide-index) divsi / divui / remsi / remui `op` equals its 32-bit instruction on the truncated
  // operands, extended back. Signed: both operands in [INT32_MIN, INT32_MAX] and never INT32_MIN / -1 (the one 32-bit
  // overflow). Unsigned: both in [0, UINT32_MAX]. When it does, the 64-bit form is never taken and need not be emitted.
  bool divisionFits32(mlir::Operation* op);

 private:
  std::optional<std::pair<int64_t, int64_t>> signedRange(mlir::Value value);
  std::optional<std::pair<int64_t, int64_t>> rangeRead(mlir::Value value, bool unsignedRead);
  bool sliceFits(mlir::Value value, bool unsignedRead, int depth);
  bool producerFits(mlir::Value value, bool unsignedRead, int depth);
  bool blockArgumentFits(mlir::BlockArgument argument, int depth);
  std::optional<std::pair<int64_t, int64_t>> boundRange(mlir::OpFoldResult bound, int depth);

  mlir::DataFlowSolver solver_;
  bool ready_ = false;
  // Per value, whether its slice fits. One table holds a value read signed (or by an operation exact at either width),
  // the other an index that an unsigned reader reads. A value reads false while its own slice is being decided.
  llvm::DenseMap<mlir::Value, bool> fitsSigned_;
  llvm::DenseMap<mlir::Value, bool> fitsUnsigned_;
};

}  // namespace graph
}  // namespace sd

#endif

#endif  // LIBND4J_GRAPH_VULKAN_VULKANINDEXRANGEPROVER_H
