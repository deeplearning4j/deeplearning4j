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

// familyStages and the geometry / decline queries of the CTC family (CtcStageHooks.h; the lattice program itself is
// CtcLatticeTemplates.h). One invocation per batch element: the lattice's frames are the region's own carried LOOP, so
// the stage's `rows` is the batch and `lanes` stays 0. A streamed lane's alpha / beta rows and per-class gradient fold
// are the stage's own plan scratch, in the stage's compute type; a whole-space lane carries them in its loop tuple.

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>

#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// The operand ordinals ctc_loss / ctc_loss_grad fix (ctcLoss.cpp: INPUT_VARIABLE(0..3), OUTPUT_VARIABLE(0)) and
// describeCtcContract reads in the same order.
constexpr int kLabelsInput = 0;
constexpr int kLogitsInput = 1;
constexpr int kLabelLengthsInput = 2;
constexpr int kInputLengthsInput = 3;
constexpr int kOutput = 0;

KernelStages rejectedStages(std::string reason) {
  KernelStages plan;
  plan.rejection = std::move(reason);
  return plan;
}

// Validate geometry before multiplying it or converting it to allocation bytes: a wrapped extent is never a smaller,
// admissible allocation.
bool checkedProduct(const std::vector<LongType>& extents, LongType& result) {
  result = 1;
  for (LongType extent : extents) {
    if (extent < 0 || (extent != 0 && result > std::numeric_limits<LongType>::max() / extent)) return false;
    result *= extent;
  }
  return true;
}

bool checkedSum(const std::vector<LongType>& terms, LongType& result) {
  result = 0;
  for (LongType term : terms) {
    if (term < 0 || result > std::numeric_limits<LongType>::max() - term) return false;
    result += term;
  }
  return true;
}

bool scratchFits(LongType elements, DataType type) {
  if (elements < 0 || type == DataType::UNKNOWN || type == DataType::INHERIT) return false;
  const auto bytes = DataTypeUtils::sizeOfElement(type);
  return bytes > 0 &&
         static_cast<uint64_t>(elements) <= static_cast<uint64_t>(std::numeric_limits<LongType>::max()) / bytes;
}

bool isIntegral(DataType type) { return DataTypeUtils::isZ(type) || DataTypeUtils::isU(type); }

}  // namespace

namespace ctc_stage {

CtcLatticeGeometry geometryOf(const RowDispatch& d) {
  const CtcContract& c = d.ctc;
  CtcLatticeGeometry geometry;
  geometry.op = c.op;
  geometry.batch = c.batch;
  geometry.frames = c.maxFrames;
  geometry.classes = c.classes;
  geometry.maxLabels = c.maxLabels;
  geometry.blank = c.blank;
  // native's p_log1p<T> evaluates a 16-bit T in DOUBLE and rounds once (platformmath.h:1105-1110, CtcContract.h:88-91)
  geometry.log1pInDouble = c.logitType == DataType::HALF || c.logitType == DataType::BFLOAT16;
  geometry.labels = kLabelsInput;
  geometry.logits = kLogitsInput;
  geometry.labelLengths = kLabelLengthsInput;
  geometry.inputLengths = kInputLengthsInput;
  geometry.output = kOutput;
  return geometry;
}

std::string reasonOf(const RowDispatch& d) {
  const CtcContract& c = d.ctc;
  if (!c.supported()) return c.reason;
  const std::string name = ctcOpKindName(c.op);
  if (c.op != CtcOpKind::LOSS && c.op != CtcOpKind::LOSS_GRAD)
    return name + " has no forward-backward lattice program";
  if (d.slot.inputs.size() != 4 || d.slot.outputs.size() != 1)
    return name + ": the lattice program reads labels, logits, label lengths and input lengths and writes one output";
  // Labels with no columns keep native's own empty-input rule (the contract's rule for empty logits): every sample is
  // empty, so native answers -infinity / zero gradients without a lattice.
  if (c.maxLabels <= 0) return name + ": labels with no columns keep native's own empty-input rules";
  if (!DataTypeUtils::isR(c.logitType) || !DataTypeUtils::isR(d.slot.outputs[kOutput].type))
    return name + ": logits and the result must be floating point";
  if (!isIntegral(c.labelType) || !isIntegral(c.labelLengthType) || !isIntegral(c.inputLengthType))
    return name + ": labels and both length arrays must be integers";
  if (!DataTypeUtils::isR(d.compute)) return name + ": the lattice computes in a floating type";

  // Operand shapes native's own checks accept: a batch the lengths and labels share with the logits (an out-of-range
  // read of a mismatched operand is never the program's to make; native reports the error).
  const LongType B = c.batch, T = c.maxFrames, K = c.classes, S = c.maxLabels;
  if (d.slot.inputs[kLabelsInput].shape != std::vector<LongType>{B, S} ||
      d.slot.inputs[kLogitsInput].shape != std::vector<LongType>{B, T, K} ||
      d.slot.inputs[kLabelLengthsInput].shape != std::vector<LongType>{B} ||
      d.slot.inputs[kInputLengthsInput].shape != std::vector<LongType>{B})
    return name + ": the operand shapes do not share one batch with the logits";
  const std::vector<LongType> expectedOutput =
      c.op == CtcOpKind::LOSS ? std::vector<LongType>{B} : std::vector<LongType>{B, T, K};
  if (d.slot.outputs[kOutput].shape != expectedOutput) return name + ": the result's shape is not the lattice's";

  // The lattice geometry, validated before any extent is multiplied: the blank-extended row (2 * labels + 1), the
  // streamed lane's scratch (alpha [T, rows], and for the gradient one beta row and one class row) for every
  // invocation, and the whole-space lane's loop-carried tensors (alpha history [B, T, rows], the folded table
  // [B, T, K]).
  if (S > (std::numeric_limits<LongType>::max() - 1) / 2) return name + ": the label extent exceeds INT64";
  const CtcLatticeGeometry geometry = geometryOf(d);
  const LongType rows = geometry.rows();
  LongType alpha = 0, perInvocation = 0, scratch = 0, history = 0, table = 0, row = 0;
  if (!checkedProduct({T, rows}, alpha) ||
      !checkedSum(c.op == CtcOpKind::LOSS_GRAD ? std::vector<LongType>{alpha, rows, K} : std::vector<LongType>{alpha},
                  perInvocation) ||
      !checkedProduct({B, perInvocation}, scratch) || !checkedProduct({B, T, rows}, history) ||
      !checkedProduct({B, T, K}, table) || !checkedProduct({B, rows}, row) || !scratchFits(scratch, d.compute) ||
      !scratchFits(history, d.compute) || !scratchFits(table, d.compute))
    return name + ": the lattice geometry or its byte size exceeds INT64";
  return "";
}

}  // namespace ctc_stage

KernelStages familyStages(FamilyTag<RowProgramKind::CTC>, const RowDispatch& d, const LaneTableTraits& traits) {
  const std::string why = ctc_stage::reasonOf(d);
  if (!why.empty()) return rejectedStages(why);
  const CtcLatticeGeometry geometry = ctc_stage::geometryOf(d);
  KernelStages plan;
  std::vector<int> bindings;
  if (!traits.wholeSpace) {
    // One invocation's lattice is its slice of one plan scratch slot, in the stage's compute type.
    LongType elements = 0;
    if (!checkedProduct({geometry.batch, geometry.scratchPerInvocation()}, elements))
      return rejectedStages("ctc lattice scratch geometry exceeds INT64");
    plan.scratch.push_back(KernelScratch{elements, d.compute});
    bindings.push_back(0);
  }
  plan.stages.push_back(KernelStage{-1, -1, geometry.batch, 0, bindings});
  return plan;
}

}  // namespace kernelspec
}  // namespace sd
