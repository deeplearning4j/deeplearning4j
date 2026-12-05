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

// The live-plan side of ArithmeticSequenceContract
// (graph/dispatch/ArithmeticSequenceContractSlot.h): the source check over a
// plan's NativeSlot wiring. It reads plan state, so it is a runtime binding,
// not part of the emitter (ADR-0192).

#include <graph/DspAnalysisUtils.h>
#include <graph/dispatch/ArithmeticSequenceContractSlot.h>

#include <string>

namespace sd {
namespace kernelspec {

std::string constantSourceAdmissionReason(const graph::NativeSlot* slots, int slotIdx, int inputIdx) {
  const graph::NativeSlot& slot = slots[slotIdx];
  const int src = slot.wiring.inputSourceIndices[inputIdx];
  if (src < 0) {
    const bool isConstant =
        slot.wiring.inputSourceTypes != nullptr && slot.wiring.inputSourceTypes[inputIdx] == graph::SOURCE_CONSTANT;
    if (isConstant || graph::dsp::isExternalShapeControlInput(slot, inputIdx)) return "";
    return "input " + std::to_string(inputIdx) +
            " is a placeholder or variable whose values can change between executions";
  }
  bool frozen = false;
  for (int s = 0; s < slotIdx && !frozen; s++) {
    if (slots[s].wiring.outputSlotIndices == nullptr) continue;
    for (int o = 0; o < slots[s].wiring.numOutputs; o++)
      if (slots[s].wiring.outputSlotIndices[o] == src) {
        if (slots[s].frozenConstantSlot()) {
          frozen = true;
        } else if (slots[s].isValueIndependentShapeOutput() && !slots[s].flags.outputShapeDependsOnInputValues) {
          // A value-independent shape reader (shape_of / rank / size / size_at)
          // whose input shapes do not depend on dynamic output sizes or external
          // shape controls produces the same values on every execution of this
          // shape key — identical to freezeConstantSlots (NativeDynamicShapePlan_slotexec.cpp)
          // and analyzeLiveShapeControls (NativeDynamicShapePlan.cpp). Recognize it
          // before freezeConstantSlots runs (e.g. during phaseShapeInferenceOnly and
          // slot-by-slot warmup) so host-table consumers such as evaluate_reduction_shape
          // can read its materialized host values.
          int totalOutputSlots = 0;
          for (int k = 0; k <= slotIdx; ++k) {
            if (slots[k].wiring.outputSlotIndices == nullptr) continue;
            for (int ko = 0; ko < slots[k].wiring.numOutputs; ++ko) {
              const int outIdx = slots[k].wiring.outputSlotIndices[ko];
              if (outIdx >= totalOutputSlots) totalOutputSlots = outIdx + 1;
            }
          }
          const auto dynTainted =
              graph::dsp::computeDynamicOutputSizeTaintedSlots(slots, slotIdx + 1, totalOutputSlots);
          const auto extTainted =
              graph::dsp::computeExternalShapeControlTaintedSlots(slots, slotIdx + 1, totalOutputSlots);
          frozen = !dynTainted[static_cast<size_t>(s)] && !extTainted[static_cast<size_t>(s)];
        }
        break;
      }
  }
  if (!frozen) return "input " + std::to_string(inputIdx) + " is not a frozen-constant slot's output";
  return "";
}

}  // namespace kernelspec
}  // namespace sd
