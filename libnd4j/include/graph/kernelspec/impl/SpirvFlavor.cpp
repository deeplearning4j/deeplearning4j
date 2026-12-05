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

// Pure C++: no MLIR dependency, no HAVE_MLIR gate -- this compiles in every
// build that compiles graph/kernelspec/*.cpp (every backend), with or
// without the MLIR compiler, the same admission surface
// VulkanLaneMetadata.h's registration needs.

#include <graph/kernelspec/SpirvFlavor.h>

namespace sd {
namespace kernelspec {

LaneTableTraits spirvLaneTableTraits(SpirvFlavor flavor, int64_t maxVectorComponents,
                                     bool dataDependentExtents, bool bindsRangeShapeTable) {
  (void)flavor;  // Both flavors fold DEVICE_BLOCK today; kept for a future
                 // flavor whose launch geometry differs.
  LaneTableTraits traits{/*wholeSpace=*/false, LaneFoldOrder::DEVICE_BLOCK};
  traits.contractTile = maxVectorComponents;
  if (flavor == SpirvFlavor::SHADER && maxVectorComponents >= 4) {
    traits.cooperativeContractLanes = 32;
  }
  // Every artifact's native arithmetic rounds a product and a sum separately
  // (-ffp-contract=off host code, nvcc --fmad=false kernels), so every SPIR-V
  // SIMT lane (Vulkan, and Level Zero once it registers through this same
  // function) emits NoContraction-decorated separate ops and fuses only an
  // explicit ExprOp::FMA (KernelTemplates.h's LaneTableTraits::fmaPolicy doc).
  traits.fmaPolicy = NativeFmaPolicy::SEPARATE;
  LaneTableTraits result = traits.declared(LaneKind::LOWERING);
  // G1: see the doc comment on the declaration (SpirvFlavor.h). Default
  // false; a caller opts in explicitly once its own grow/launch/shrink +
  // count-readback wiring is real.
  if (dataDependentExtents) result = result.sizingDataDependentExtents();
  // ADR-0194 section 5: SpirvSimtLane::beginKernel bounds a stage that names
  // rowExtents by stageRowCount over its SHAPE_TABLE, for both flavors.
  result = result.readingStageRowsFromShapeTable();
  // ADR-0194 R1: a caller whose range recorder stages the unified range
  // SHAPE_TABLE (kRangeShapeTable, rangeShapeTableBytes) opts in here;
  // SpirvSimtLane::beginKernel already reads memberArguments per range member.
  if (bindsRangeShapeTable) result = result.bindingRangeShapeTable();
  // KernelStages::loops: both executors (VulkanSegmentRecorder::recordOp /
  // recordRange and LevelZeroReplayHandle::recordSlotProgram) record one
  // dispatch per kernelspec::stageLaunchOrder entry, each ordered behind the
  // previous one, against one compiled module per stage.
  result = result.runningStageLoops();
  return result;
}

}  // namespace kernelspec
}  // namespace sd
