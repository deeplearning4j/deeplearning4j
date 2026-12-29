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
// The value types one emitted Triton stage module carries from the lane's
// module driver (TritonKernelExprLane.h, emitTritonStages) to the compile
// and launch paths (TritonGraphBackend_*.cpp / .cu). Nothing here names an
// op, a category or a program: a stage is a module, its launch shape and the
// arguments of its indirect argument table.
//

#ifndef LIBND4J_TRITON_IR_BUILDER_TYPES_H
#define LIBND4J_TRITON_IR_BUILDER_TYPES_H

#include <config.h>

#if HAVE_TRITON

#include <array/DataType.h>
#include <system/common.h>

#include <limits>
#include <string>
#include <vector>

namespace sd {
namespace graph {

/**
 * One argument of a stage kernel's indirect argument table, in section 5's
 * order (kernelspec/RowDispatch.h): the kernel's inputs, its outputs, then
 * the stage's scratch.
 */
struct TritonKernelArg {
  enum class Kind : uint8_t {
    // A plan array: slotIndex >= 0 the flat output slot, < 0 external input
    // -(slotIndex + 1) (kernelspec::SlotOperand::id's encoding).
    TENSOR = 0,
    // A RUNTIME_STATE operand of range member runtimeMember, whose plan slot is
    // randomSlotIndex: operand runtimeStateIndex of that member's
    // RowDispatch::runtimeState (DispatchKernel::runtimeStateSources). A
    // generator operand reads the slot's RandomGenerator device state,
    // acquired per launch and advanced after it.
    RUNTIME_STATE = 1,
    // Segment-owned scratch the dispatch's stages exchange through:
    // TritonStagedDispatch::scratch[scratchIndex].
    SCRATCH = 2,
    // The device's kernel status record (execution/KernelStatusRecord.h; a
    // STATUS_RECORD operand at kernelspec::DispatchKernel::statusRecordInput):
    // the INT32 [KERNEL_STATUS_WORDS] words a checked index read claims when it
    // refuses an index. Bound at launch to kernelStatusDeviceWords of the
    // launching device's default LaunchContext, an address fixed for the
    // device's life. It names no plan array (slotIndex is kNoPlanArray).
    STATUS_RECORD = 3,
  };
  // The slotIndex of an argument that names no plan array: no external input
  // and past every output slot, so planSourceArray resolves it to nothing.
  static constexpr int kNoPlanArray = std::numeric_limits<int>::max();

  Kind kind = Kind::TENSOR;
  int slotIndex = 0;
  bool isOutput = false;
  int randomSlotIndex = -1;
  int runtimeMember = -1;      // RUNTIME_STATE: the range member that declares it
  int runtimeStateIndex = -1;  // central operand ordinal in that member, not a generator alias
  bool rangeShapeTable = false;  // RUNTIME_STATE: unified range SHAPE_TABLE (ADR-0194 R1)
  int scratchIndex = -1;
  DataType dtype = FLOAT32;
  // The dtype of the array bound to a TENSOR argument when the kernel reads it
  // as a storage view (kernelspec::SlotOperand::liveType): dtype is then the
  // equal-width integer view type and liveType the real array dtype. UNKNOWN
  // when the argument is not a view. Check a live array with
  // kernelspec::operandBindsLive and allocate with the live type, never `dtype`.
  DataType liveType = DataType::UNKNOWN;

  // The logical shape / element strides the kernel addresses the argument
  // with; recorded so an output array can be pre-allocated before the launch.
  bool shapeKnown = false;
  std::vector<LongType> shape;
  std::vector<LongType> strides;

  // Byte alignment the compiled kernel assumes for this argument's pointer.
  int requiredAlignment = 1;

  bool isTensor() const { return kind == Kind::TENSOR; }
  bool isRuntimeState() const { return kind == Kind::RUNTIME_STATE; }
  bool isScratch() const { return kind == Kind::SCRATCH; }
  bool isStatusRecord() const { return kind == Kind::STATUS_RECORD; }

  LongType elementCount() const {
    if (!shapeKnown) return -1;
    LongType count = 1;
    for (auto dim : shape) count *= dim;
    return count;
  }

  bool isNonContiguous() const {
    if (strides.empty() || shape.empty()) return false;
    int rank = static_cast<int>(shape.size());
    LongType expected = 1;
    for (int d = rank - 1; d >= 0; d--) {
      if (strides[d] != expected) return true;
      expected *= shape[d];
    }
    return false;
  }

  // Whether the argument is produced inside [segStartSlot, segEndSlot] (its
  // array may change between executions of the segment).
  bool isDynamicInSegment(int segStartSlot, int segEndSlot) const {
    if (slotIndex < 0) return true;
    if (slotIndex >= segStartSlot && slotIndex <= segEndSlot) return true;
    return false;
  }
};

/**
 * One emitted stage: its TTIR module (mlir::ModuleOp*, owned through the
 * MLIRContext mlirContext until compiled and released), the kernel symbol,
 * the launch shape, and the indirect table's arguments.
 */
struct TritonIRModule {
  void* mlirModule = nullptr;
  void* mlirContext = nullptr;
  std::string kernelName;
  std::vector<TritonKernelArg> args;
  std::string failureReason;
  int numWarps = 4;
  int numStages = 1;
  unsigned int gridX = 1;
  unsigned int gridY = 1;
  unsigned int gridZ = 1;
  unsigned int blockX = 1;
  unsigned int blockY = 1;
  unsigned int blockZ = 1;
  bool valid = false;
  // Every stage kernel takes (argTable : !tt.ptr<i64>, n_elements).
  bool useIndirectArgs = true;
  // The grid is the stage's (gridX), not derived from n_elements at launch.
  bool useDynamicGrid = false;
  // Positions and n_elements are i64 (some argument or the stage's work
  // exceeds the i32 range).
  bool useWideIndex = false;
  // Optional pre-lowered PTX assembly (CUDA-NVIDIA only, e.g. coalesced
  // shared-memory K-slab SERIAL_FMA matmul). Uses the exact same indirect
  // argTable ABI, cache hash, shared module cache, and cuModuleLoadDataEx path.
  std::string directPtx;
  unsigned int sharedMemBytes = 0;
  // CPU direct kernel runtime shape polymorphism (ADR-0194):
  // 0 = baked extents/gridX (default),
  // 1 = dense contiguous same-shape (reads runtime elementCount & gridX),
  // 2 = dense contiguous row-broadcast [staticOuterRows, runtimeInnerCols]
  //     (staticOuterRows baked; runtimeInnerCols = elementCount / staticOuterRows; reads runtime gridX).
  uint8_t cpuDynamicShapeMode = 0;
  int64_t cpuDynamicStaticOuterRows = 0;
  // Live gridX policy for dynamic CPU direct kernels:
  // 0 = standard (<=8192:1, min(8,(n+4095)/4096)), 1 = transcendental, 2 = chain-large (max16 >=65536).
  uint8_t cpuDynamicGridPolicy = 0;
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON

#endif  // LIBND4J_TRITON_IR_BUILDER_TYPES_H
