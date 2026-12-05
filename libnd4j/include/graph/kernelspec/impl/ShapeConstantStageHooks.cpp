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

// familyStages / familyLaneTypes for ROTATION, POSITION_BIAS, ONE_HOT,
// SEQUENCE_MASK, BROADCAST_SHAPE, REDUCTION_SHAPE (see ShapeConstantStageHooks.h
// for admitFamilyStage / emitFamilyStage, the templates that read these).

#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/ShapeConstantStageHooks.h>

namespace sd {
namespace kernelspec {

namespace {

// Every one of these six kinds is a single, unstaged, position-indexed
// generator over its one output -- exactly FILL/SCALAR_FILL's own plan
// (RowDispatchStages.cpp's dispatchStages CAST/FILL/SCALAR_FILL case).
KernelStages singleElementwiseStage(const RowDispatch& d) {
  KernelStages result;
  if (d.slot.outputs.empty()) {
    result.rejection = "the dispatch has no output";
    return result;
  }
  result.stages.push_back(KernelStage{-1, -1, d.slot.outputs.front().elements(), 0, {}});
  return result;
}

}  // namespace

KernelStages familyStages(FamilyTag<RowProgramKind::ROTATION>, const RowDispatch& dispatch, const LaneTableTraits&) {
  return singleElementwiseStage(dispatch);
}
KernelStages familyStages(FamilyTag<RowProgramKind::POSITION_BIAS>, const RowDispatch& dispatch,
                          const LaneTableTraits&) {
  return singleElementwiseStage(dispatch);
}
KernelStages familyStages(FamilyTag<RowProgramKind::ONE_HOT>, const RowDispatch& dispatch, const LaneTableTraits&) {
  return singleElementwiseStage(dispatch);
}
KernelStages familyStages(FamilyTag<RowProgramKind::SEQUENCE_MASK>, const RowDispatch& dispatch,
                          const LaneTableTraits&) {
  return singleElementwiseStage(dispatch);
}
KernelStages familyStages(FamilyTag<RowProgramKind::BROADCAST_SHAPE>, const RowDispatch& dispatch,
                          const LaneTableTraits&) {
  return singleElementwiseStage(dispatch);
}
KernelStages familyStages(FamilyTag<RowProgramKind::REDUCTION_SHAPE>, const RowDispatch& dispatch,
                          const LaneTableTraits&) {
  return singleElementwiseStage(dispatch);
}

// None of these six read LaneTypes.row through the generic chain (every one
// reads its own ExprGraph(s) directly off the RowDispatch / KernelSpec), so
// every override nulls it, matching hasPositionProgram's own
// dispatchLaneTypes override. ROTATION additionally restores its
// rotationAngle SCALAR_PARAMs (base, scale[, rotaryDims]) as the resting
// state, mirroring describeRope's own d.scalars = positionBias.scalars for
// POSITION_BIAS (already set centrally in RowDispatchSelect.cpp, so no
// override needed here).
void familyLaneTypes(FamilyTag<RowProgramKind::ROTATION>, const RowDispatch& dispatch, const KernelStage&,
                     LaneTypes& types) {
  types.row = nullptr;
  types.scalars = dispatch.rotation.scalars;
}
void familyLaneTypes(FamilyTag<RowProgramKind::POSITION_BIAS>, const RowDispatch&, const KernelStage&,
                     LaneTypes& types) {
  types.row = nullptr;
}
void familyLaneTypes(FamilyTag<RowProgramKind::ONE_HOT>, const RowDispatch&, const KernelStage&, LaneTypes& types) {
  types.row = nullptr;
}
// SEQUENCE_MASK computes only in its address type and its comparison type:
// admitSequenceMask / emitSequenceMask (ShapeConstantStageHooks.h) rebind each
// before its step, and the 0/1 result is NARROWed into the output's storage
// under the comparison binding. This resting binding runs no arithmetic, so it
// binds storage-only -- dispatchLaneTypes' rule for a body-less position
// program -- instead of computing in the output type. Binding the output type as
// compute made a lane that holds a type without computing in it (OpenVINO at
// DOUBLE: the CPU plugin computes f64 as f32) supply every DOUBLE-output
// sequence_mask as a native region ("supplies PRECISION"), though no f64
// arithmetic ever runs (OpenVinoSequenceMaskOutputTypeParityTest).
void familyLaneTypes(FamilyTag<RowProgramKind::SEQUENCE_MASK>, const RowDispatch& dispatch, const KernelStage&,
                     LaneTypes& types) {
  types.row = nullptr;
  types.storage = dispatch.slot.outputs.at(0).type;
  types.compute = types.storage;
  types.storageOnly = true;
  types.scalars.clear();
}
void familyLaneTypes(FamilyTag<RowProgramKind::BROADCAST_SHAPE>, const RowDispatch&, const KernelStage&,
                     LaneTypes& types) {
  types.row = nullptr;
}
void familyLaneTypes(FamilyTag<RowProgramKind::REDUCTION_SHAPE>, const RowDispatch&, const KernelStage&,
                     LaneTypes& types) {
  types.row = nullptr;
}

}  // namespace kernelspec
}  // namespace sd
