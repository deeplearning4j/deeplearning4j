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

#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/SpatialTransformStageHooks.h>

namespace sd {
namespace kernelspec {

// One, unstaged, position-indexed generator over the row's one output -- exactly FILL/SCALAR_FILL's
// own plan (RowDispatchStages.cpp's dispatchStages CAST/FILL/SCALAR_FILL case) and ShapeConstantStageHooks.cpp's
// singleElementwiseStage for the same reason: affine_grid / grid_sample write every output element
// independently, with no reduction and no multi-stage dependency.
KernelStages familyStages(FamilyTag<RowProgramKind::SPATIAL_TRANSFORM>, const RowDispatch& dispatch,
                          const LaneTableTraits&) {
  KernelStages result;
  if (dispatch.slot.outputs.empty()) {
    result.rejection = "the dispatch has no output";
    return result;
  }
  result.stages.push_back(KernelStage{-1, -1, dispatch.slot.outputs.front().elements(), 0, {}});
  return result;
}

// Reads d.spatialTransformer directly (admitSpatialTransform / emitSpatialTransform), never
// LaneTypes.row, matching every other shape/constant-style family's own override.
void familyLaneTypes(FamilyTag<RowProgramKind::SPATIAL_TRANSFORM>, const RowDispatch& d, const KernelStage&,
                     LaneTypes& types) {
  types.row = nullptr;
  if (d.spatialTransformer.kind == SpatialTransformerKind::AFFINE_GRID)
    types.compute = floatAccumulatorOf(d.spatialTransformer.storage, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
  // deformable_conv2d folds in native's AccT (the contract's accumulator); its positions are DOUBLE-scoped nodes.
  else if (d.spatialTransformer.kind == SpatialTransformerKind::DEFORMABLE_CONV2D)
    types.compute = d.spatialTransformer.accumulator;
}

}  // namespace kernelspec
}  // namespace sd
