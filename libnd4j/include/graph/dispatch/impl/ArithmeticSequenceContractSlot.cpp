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

#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

struct BuildSegmentsConstSourceMemo {
  const graph::NativeSlot* slots = nullptr;
  int numSlots = 0;
  int depth = 0;
  bool indexBuilt = false;
  bool taintBuilt = false;
  bool hasBackEdge = false;
  std::vector<int> producerByOutSlot;
  std::unordered_map<int, int> producerByOutSlotOverflow;
  std::vector<bool> dynTainted;
  std::vector<bool> extTainted;

  void clearAll() {
    slots = nullptr;
    numSlots = 0;
    indexBuilt = false;
    taintBuilt = false;
    hasBackEdge = false;
    producerByOutSlot.clear();
    producerByOutSlotOverflow.clear();
    dynTainted.clear();
    extTainted.clear();
  }

  void ensureProducerIndex() {
    if (indexBuilt || slots == nullptr || numSlots <= 0) return;
    int maxDense = 0;
    const int denseCap = std::max(numSlots * 4, 65536);
    for (int s = 0; s < numSlots; ++s) {
      const auto& w = slots[s].wiring;
      if (w.outputSlotIndices == nullptr) continue;
      for (int o = 0; o < w.numOutputs; ++o) {
        const int outIdx = w.outputSlotIndices[o];
        if (outIdx >= 0 && outIdx < denseCap && outIdx >= maxDense) maxDense = outIdx + 1;
      }
    }
    producerByOutSlot.assign(static_cast<size_t>(maxDense), -1);
    for (int s = 0; s < numSlots; ++s) {
      const auto& w = slots[s].wiring;
      if (w.outputSlotIndices == nullptr) continue;
      for (int o = 0; o < w.numOutputs; ++o) {
        const int outIdx = w.outputSlotIndices[o];
        if (outIdx < 0) continue;
        if (outIdx < maxDense) {
          if (producerByOutSlot[static_cast<size_t>(outIdx)] < 0)
            producerByOutSlot[static_cast<size_t>(outIdx)] = s;
        } else {
          producerByOutSlotOverflow.emplace(outIdx, s);
        }
      }
    }
    indexBuilt = true;
  }

  int findProducer(int src) const {
    if (src < 0) return -1;
    if (static_cast<size_t>(src) < producerByOutSlot.size())
      return producerByOutSlot[static_cast<size_t>(src)];
    auto it = producerByOutSlotOverflow.find(src);
    return it != producerByOutSlotOverflow.end() ? it->second : -1;
  }

  void ensureTaint() {
    if (taintBuilt || slots == nullptr || numSlots <= 0) return;
    ensureProducerIndex();
    int totalOutputSlots = 0;
    hasBackEdge = false;
    for (int k = 0; k < numSlots; ++k) {
      const auto& w = slots[k].wiring;
      if (w.outputSlotIndices != nullptr) {
        for (int ko = 0; ko < w.numOutputs; ++ko) {
          const int outIdx = w.outputSlotIndices[ko];
          if (outIdx >= totalOutputSlots) totalOutputSlots = outIdx + 1;
        }
      }
      if (!hasBackEdge && w.inputSourceIndices != nullptr) {
        for (int ki = 0; ki < w.numInputs; ++ki) {
          const int src = w.inputSourceIndices[ki];
          if (src >= 0 && findProducer(src) >= k) {
            hasBackEdge = true;
            break;
          }
        }
      }
    }
    if (!hasBackEdge) {
      dynTainted = graph::dsp::computeDynamicOutputSizeTaintedSlots(slots, numSlots, totalOutputSlots);
      extTainted = graph::dsp::computeExternalShapeControlTaintedSlots(slots, numSlots, totalOutputSlots);
    }
    taintBuilt = true;
  }
};

thread_local BuildSegmentsConstSourceMemo gBuildSegmentsConstMemo;

}  // namespace

void beginBuildSegmentsConstSourceMemo(const graph::NativeSlot* slots, int numSlots) {
  if (gBuildSegmentsConstMemo.depth == 0 || gBuildSegmentsConstMemo.slots != slots ||
      gBuildSegmentsConstMemo.numSlots != numSlots) {
    gBuildSegmentsConstMemo.clearAll();
    gBuildSegmentsConstMemo.slots = slots;
    gBuildSegmentsConstMemo.numSlots = numSlots;
  }
  ++gBuildSegmentsConstMemo.depth;
}

void endBuildSegmentsConstSourceMemo() {
  if (gBuildSegmentsConstMemo.depth > 0) {
    --gBuildSegmentsConstMemo.depth;
    if (gBuildSegmentsConstMemo.depth == 0) {
      gBuildSegmentsConstMemo.clearAll();
    }
  }
}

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

  const bool useMemo =
      gBuildSegmentsConstMemo.depth > 0 && gBuildSegmentsConstMemo.slots == slots && slotIdx < gBuildSegmentsConstMemo.numSlots;
  int producer = -1;
  if (useMemo) {
    gBuildSegmentsConstMemo.ensureProducerIndex();
    const int p = gBuildSegmentsConstMemo.findProducer(src);
    if (p >= 0 && p < slotIdx) producer = p;
  } else {
    // O(1) direct hint before linear scan.
    if (src < slotIdx && slots[src].wiring.outputSlotIndices != nullptr) {
      for (int o = 0; o < slots[src].wiring.numOutputs; ++o) {
        if (slots[src].wiring.outputSlotIndices[o] == src) {
          producer = src;
          break;
        }
      }
    }
    if (producer < 0) {
      for (int s = 0; s < slotIdx; ++s) {
        if (s == src || slots[s].wiring.outputSlotIndices == nullptr) continue;
        for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
          if (slots[s].wiring.outputSlotIndices[o] == src) {
            producer = s;
            break;
          }
        }
        if (producer >= 0) break;
      }
    }
  }

  bool frozen = false;
  if (producer >= 0) {
    if (slots[producer].frozenConstantSlot()) {
      frozen = true;
    } else if (slots[producer].isValueIndependentShapeOutput() &&
               !slots[producer].flags.outputShapeDependsOnInputValues) {
      // A value-independent shape reader (shape_of / rank / size / size_at)
      // whose input shapes do not depend on dynamic output sizes or external
      // shape controls produces the same values on every execution of this
      // shape key — identical to freezeConstantSlots (NativeDynamicShapePlan_slotexec.cpp)
      // and analyzeLiveShapeControls (NativeDynamicShapePlan.cpp). Recognize it
      // before freezeConstantSlots runs (e.g. during phaseShapeInferenceOnly and
      // slot-by-slot warmup) so host-table consumers such as evaluate_reduction_shape
      // can read its materialized host values.
      if (useMemo) {
        gBuildSegmentsConstMemo.ensureTaint();
      }
      if (useMemo && !gBuildSegmentsConstMemo.hasBackEdge) {
        frozen = !gBuildSegmentsConstMemo.dynTainted[static_cast<size_t>(producer)] &&
                 !gBuildSegmentsConstMemo.extTainted[static_cast<size_t>(producer)];
      } else {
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
        frozen = !dynTainted[static_cast<size_t>(producer)] && !extTainted[static_cast<size_t>(producer)];
      }
    }
  }
  if (!frozen) return "input " + std::to_string(inputIdx) + " is not a frozen-constant slot's output";
  return "";
}

bool isConstantSourceAdmitted(const graph::NativeSlot* slots, int slotIdx, int inputIdx) {
  const graph::NativeSlot& slot = slots[slotIdx];
  const int src = slot.wiring.inputSourceIndices[inputIdx];
  if (src < 0) {
    const bool isConstant =
        slot.wiring.inputSourceTypes != nullptr && slot.wiring.inputSourceTypes[inputIdx] == graph::SOURCE_CONSTANT;
    return isConstant || graph::dsp::isExternalShapeControlInput(slot, inputIdx);
  }

  const bool useMemo =
      gBuildSegmentsConstMemo.depth > 0 && gBuildSegmentsConstMemo.slots == slots && slotIdx < gBuildSegmentsConstMemo.numSlots;
  int producer = -1;
  if (useMemo) {
    gBuildSegmentsConstMemo.ensureProducerIndex();
    const int p = gBuildSegmentsConstMemo.findProducer(src);
    if (p >= 0 && p < slotIdx) producer = p;
  } else {
    if (src < slotIdx && slots[src].wiring.outputSlotIndices != nullptr) {
      for (int o = 0; o < slots[src].wiring.numOutputs; ++o) {
        if (slots[src].wiring.outputSlotIndices[o] == src) {
          producer = src;
          break;
        }
      }
    }
    if (producer < 0) {
      for (int s = 0; s < slotIdx; ++s) {
        if (s == src || slots[s].wiring.outputSlotIndices == nullptr) continue;
        for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
          if (slots[s].wiring.outputSlotIndices[o] == src) {
            producer = s;
            break;
          }
        }
        if (producer >= 0) break;
      }
    }
  }

  if (producer < 0) return false;
  if (slots[producer].frozenConstantSlot()) return true;
  if (!slots[producer].isValueIndependentShapeOutput() ||
      slots[producer].flags.outputShapeDependsOnInputValues) {
    return false;
  }
  if (useMemo) {
    gBuildSegmentsConstMemo.ensureTaint();
    if (!gBuildSegmentsConstMemo.hasBackEdge) {
      return !gBuildSegmentsConstMemo.dynTainted[static_cast<size_t>(producer)] &&
             !gBuildSegmentsConstMemo.extTainted[static_cast<size_t>(producer)];
    }
  }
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
  return !dynTainted[static_cast<size_t>(producer)] && !extTainted[static_cast<size_t>(producer)];
}

}  // namespace kernelspec
}  // namespace sd
