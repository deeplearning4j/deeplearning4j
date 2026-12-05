/* ****************************************************************************
 *
 * Copyright (c) 2026 Contributors
 *
 * SPDX-License-Identifier: Apache-2.0
 * ****************************************************************************/

#ifndef LIBND4J_GRAPH_WRITTEN_INPUT_OVERLAP_H
#define LIBND4J_GRAPH_WRITTEN_INPUT_OVERLAP_H

// ADR-0141 "A written input and an output": an input an op writes in place (OpDescriptor::addInputWrites /
// setInPlaceWrittenInputs, the one contract dsp::forEachOpWrittenInput reads) may be the SAME view as an output
// (gated_delta_rule's stateIn == stateOut, kv_scatter's cache == output 0) -- native admits it, and a whole-space lane
// lands the written input before the output (kernelspec::wholeSpacePublishOrder), so the output is the last writer as
// native leaves it -- or share no byte with it. Any other sharing (array/ArrayByteOverlap.h MAY_OVERLAP) has no order a
// compiled lane can reproduce, so every compiled lane refuses the binding before any device work:
//   - an eager helper call (KernelDispatchHelper::dispatchWithAutoTune: every platform helper, the CPU-MLIR eager
//     lane included) declines and native decides the call (gated_delta_rule's native helper THROWs its own
//     "partially overlaps" error);
//   - a descriptor-execution artifact (Vulkan, TPU: DeclarableOp.cpp executeOnDescriptorArtifact), which has no
//     native kernel to decide it, THROWs the refusal;
//   - a DSP segment never binds one (colouring reuses a buffer only for a strictly earlier last consumer, requested
//     outputs are published by copy), and sealing a compiled segment THROWs if one is bound
//     (requireSegmentWrittenInputsDisjoint).
// The legacy helper path (OpRegistrator::invokeLegacyHelpers) runs legacy ops only, and no legacy op declares a written
// input (every addInputWrites / setInPlaceWrittenInputs declaration is a custom op's), so it has nothing to refuse.

#include <array/ArrayByteOverlap.h>
#include <array/NDArray.h>
#include <graph/Context.h>
#include <graph/DspSegmentOutputUtils.h>
#include <ops/declarable/DeclarableOp.h>
#include <system/common.h>

#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

// The text every refusal starts with (the eager decline, the descriptor-artifact THROW, the DSP seal THROW).
inline constexpr const char* kWrittenInputOverlapRefusal = "WRITTEN_INPUT_OVERLAP";

// dsp::forEachOpWrittenInput's slot for one eager op call: the call's inputs are the external sources -1, -2, ...
struct EagerWrittenInputSlot {
  struct Ident {
    ops::DeclarableOp* op = nullptr;
  } ident;
  struct Wiring {
    const int* inputSourceIndices = nullptr;
    int numInputs = 0;
  } wiring;
  struct Args {
    const LongType* iArgs = nullptr;
    int numIArgs = 0;
  } args;
};

// The refusal of `op`'s call in `block`, or "" when the call binds no written input that MAY_OVERLAP an output or
// another written input. An op that declares no written input costs two descriptor reads.
inline std::string writtenInputOverlapRefusal(ops::DeclarableOp* op, Context& block) {
  if (op == nullptr) return std::string();
  ops::OpDescriptor* descriptor = op->getOpDescriptor();
  if (descriptor == nullptr) return std::string();
  if (descriptor->getInputWriteGroups().empty() && !descriptor->hasInPlaceWrittenInputs()) return std::string();
  const int numInputs = static_cast<int>(block.width());
  std::vector<NDArray*> inputs(static_cast<size_t>(numInputs), nullptr);
  std::vector<int> sources(static_cast<size_t>(numInputs), 0);
  for (int i = 0; i < numInputs; ++i) {
    inputs[static_cast<size_t>(i)] = block.array(i);
    sources[static_cast<size_t>(i)] = -(i + 1);
  }
  const int numOutputs = static_cast<int>(block.outputWidth());
  std::vector<NDArray*> outputs(static_cast<size_t>(numOutputs), nullptr);
  for (int o = 0; o < numOutputs; ++o) outputs[static_cast<size_t>(o)] = block.outputArray(o);
  EagerWrittenInputSlot slot;
  slot.ident.op = op;
  slot.wiring.inputSourceIndices = sources.data();
  slot.wiring.numInputs = numInputs;
  const std::vector<LongType>* iArgs = block.getIArguments();
  slot.args.iArgs = iArgs == nullptr || iArgs->empty() ? nullptr : iArgs->data();
  slot.args.numIArgs = iArgs == nullptr ? 0 : static_cast<int>(iArgs->size());
  std::vector<std::pair<int, NDArray*>> written;
  dsp::forEachOpWrittenInput(slot, inputs.data(), numInputs, static_cast<NDArray**>(nullptr), 0,
                             [&written](int ordinal, int, NDArray* array) { written.emplace_back(ordinal, array); });
  const std::string name = op->getOpName() == nullptr ? std::string("op") : *op->getOpName();
  for (size_t w = 0; w < written.size(); ++w) {
    for (int o = 0; o < numOutputs; ++o) {
      NDArray* output = outputs[static_cast<size_t>(o)];
      if (classifyArrayByteOverlap(written[w].second, output) != ArrayByteOverlap::MAY_OVERLAP) continue;
      return std::string(kWrittenInputOverlapRefusal) + ": " + name + "'s written input " +
             std::to_string(written[w].first) + " (" + describeOverlapOperand(written[w].second) +
             ") shares bytes with output " + std::to_string(o) + " (" + describeOverlapOperand(output) +
             ") without being the same view; no compiled lane binds a partially overlapping written input (ADR-0141)";
    }
    for (size_t other = w + 1; other < written.size(); ++other) {
      if (classifyArrayByteOverlap(written[w].second, written[other].second) != ArrayByteOverlap::MAY_OVERLAP) continue;
      return std::string(kWrittenInputOverlapRefusal) + ": " + name + "'s written inputs " +
             std::to_string(written[w].first) + " (" + describeOverlapOperand(written[w].second) + ") and " +
             std::to_string(written[other].first) + " (" + describeOverlapOperand(written[other].second) +
             ") share bytes without being the same view; no compiled lane binds a partially overlapping written "
             "input (ADR-0141)";
    }
  }
  return std::string();
}

// The DSP seal assertion: no slot of [startSlot, endSlot] binds a written input that MAY_OVERLAP one of its own outputs.
// DSP never produces one (see the banner), so one bound here is a plan defect: THROW, naming the slot and both buffers,
// before the segment's compiled artifact is sealed and replayed. Every read is a field read (no sync).
template <typename SlotT>
inline void requireSegmentWrittenInputsDisjoint(const SlotT* slots, int startSlot, int endSlot, NDArray** externalInputs,
                                                int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                                                const char* where) {
  if (slots == nullptr) return;
  for (int s = startSlot; s <= endSlot; ++s) {
    const SlotT& slot = slots[s];
    dsp::forEachOpWrittenInput(
        slot, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
        [&](int ordinal, int source, NDArray* input) {
          for (int o = 0; o < slot.wiring.numOutputs; ++o) {
            const int outIdx = slot.wiring.outputSlotIndices[o];
            NDArray* output =
                outputSlots != nullptr && outIdx >= 0 && outIdx < totalOutputSlots ? outputSlots[outIdx] : nullptr;
            if (classifyArrayByteOverlap(input, output) != ArrayByteOverlap::MAY_OVERLAP) continue;
            const std::string message =
                std::string(kWrittenInputOverlapRefusal) + " at " + (where == nullptr ? "seal" : where) + ": slot " +
                std::to_string(s) + " (" + slot.ident.opName + ") written input " + std::to_string(ordinal) +
                " (source " + std::to_string(source) + ", " + describeOverlapOperand(input) +
                ") shares bytes with its output " + std::to_string(o) + " (slot " + std::to_string(outIdx) + ", " +
                describeOverlapOperand(output) + ") without being the same view (ADR-0141)";
            THROW_EXCEPTION(message.c_str());
          }
        });
  }
}

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_WRITTEN_INPUT_OVERLAP_H
