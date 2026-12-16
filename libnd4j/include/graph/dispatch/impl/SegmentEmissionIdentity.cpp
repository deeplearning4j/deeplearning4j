/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <graph/DspHashUtils.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/dispatch/SegmentEmissionIdentity.h>

#include <cstring>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

NDArray* emissionOperand(int source, NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                         int totalOutputSlots) {
  NDArray* array = nullptr;
  if (source < 0) {
    const int external = -(source + 1);
    if (externalInputs != nullptr && external < numExternalInputs) array = externalInputs[external];
  } else if (outputSlots != nullptr && source < totalOutputSlots) {
    array = outputSlots[source];
  }
  return array != nullptr && array->hasValidShapeInfo() ? array : nullptr;
}

}  // namespace

uint64_t segmentEmissionIdentity(graph::NativeSlot* slots, int startSlot, int endSlot,
                                 NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                 int totalOutputSlots) {
  uint64_t hash = graph::dsp::FNV1A64_OFFSET_BASIS;
  if (slots == nullptr || startSlot < 0 || endSlot < startSlot) return hash;
  auto mix = [&hash](uint64_t value) { graph::dsp::fnv1aMixValue(hash, value); };
  auto mixOperand = [&](int source) {
    mix(static_cast<uint64_t>(static_cast<int64_t>(source)));
    NDArray* array = emissionOperand(source, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
    mix(array != nullptr ? 1 : 0);
    if (array == nullptr) return;
    mix(static_cast<uint64_t>(array->dataType()));
    const int rank = array->rankOf();
    mix(static_cast<uint64_t>(rank));
    for (int d = 0; d < rank; ++d) {
      const LongType extent = array->sizeAt(d);
      mix(static_cast<uint64_t>(extent));
      mix(extent <= 1 ? uint64_t{0} : static_cast<uint64_t>(array->strideAt(d)));
    }
  };
  for (int s = startSlot; s <= endSlot; ++s) {
    const graph::NativeSlot& slot = slots[s];
    mix(static_cast<uint64_t>(slot.ident.opHash));
    mix(static_cast<uint64_t>(static_cast<int64_t>(slot.legacy.legacyOpType)));
    mix(static_cast<uint64_t>(static_cast<int64_t>(slot.legacy.legacyOpNum)));
    const graph::SlotArgs& args = slot.args;
    // ADR-0194 section 6b: the iArgs' compilation classes, never a runtime value -- the projection the plan's
    // segment key, the OpenVINO island key and every binding check apply. A runtime-state IArg (seed, generated
    // offset, SHAPE_TABLE sizes) is bound through RuntimeStateStaging at execution, so its value is no part of
    // what the module bakes.
    if (args.numIArgs == 0) {
      mix(uint64_t{0});
    } else if (slot.slotPhase.compilationIArgRuleValid && slot.slotPhase.compilationIArgRule.identity()) {
      if (args.numIArgs < 0 || args.iArgs == nullptr)
        THROW_EXCEPTION("current native slot has invalid runtime IArgs");
      mix(static_cast<uint64_t>(args.numIArgs));
      for (int i = 0; i < args.numIArgs; ++i) mix(static_cast<uint64_t>(args.iArgs[i]));
    } else {
      const std::vector<LongType> compilationIArgs = slotCompilationIArgs(
          slots, s, endSlot + 1, outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
      mix(static_cast<uint64_t>(compilationIArgs.size()));
      for (const LongType value : compilationIArgs) mix(static_cast<uint64_t>(value));
    }
    // ADR-0194 BOUND_WORDS & TOKEN_PARAMS: the tArgs through the same held rule (slotCompilationTArgs).
    // A bound or runtime token-sampler parameter the module reads as a runtime word enters as its class
    // (boundTArgs > 0 or tokenTArgClass != 0); every other tArg, which the module bakes, enters verbatim.
    // Checking boundTArgs == 0 alone skipped tokenTArgClass projection once compilationIArgRuleValid was true,
    // making segmentEmissionIdentity non-idempotent across slotPhase.reset() and fragmenting Triton cache keys.
    if (args.numTArgs == 0) {
      mix(uint64_t{0});
    } else if (slot.slotPhase.compilationIArgRuleValid &&
               slot.slotPhase.compilationIArgRule.boundTArgs == 0 &&
               slot.slotPhase.compilationIArgRule.tokenTArgClass == 0) {
      if (args.numTArgs < 0 || args.tArgs == nullptr)
        THROW_EXCEPTION("current native slot has invalid runtime tArgs");
      mix(static_cast<uint64_t>(args.numTArgs));
      for (int i = 0; i < args.numTArgs; ++i) {
        uint64_t bits = 0;
        static_assert(sizeof(bits) == sizeof(double), "a tArg's bit pattern is 64 bits");
        std::memcpy(&bits, &args.tArgs[i], sizeof(bits));
        mix(bits);
      }
    } else {
      const std::vector<double> compilationTArgs = slotCompilationTArgs(
          slots, s, endSlot + 1, outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
      mix(static_cast<uint64_t>(compilationTArgs.size()));
      for (const double value : compilationTArgs) {
        uint64_t bits = 0;
        static_assert(sizeof(bits) == sizeof(double), "a tArg's bit pattern is 64 bits");
        std::memcpy(&bits, &value, sizeof(bits));
        mix(bits);
      }
    }
    mix(static_cast<uint64_t>(args.numBArgs));
    for (int i = 0; i < args.numBArgs; ++i) mix(args.bArgs[i] ? 1 : 0);
    mix(static_cast<uint64_t>(args.numDArgs));
    for (int i = 0; i < args.numDArgs; ++i) mix(static_cast<uint64_t>(args.dArgs[i]));
    mix(static_cast<uint64_t>(args.numSArgs));
    for (int i = 0; i < args.numSArgs; ++i) {
      for (char character : args.sArgs[i]) mix(static_cast<unsigned char>(character));
      mix(0x100);
    }
    mix(static_cast<uint64_t>(slot.wiring.numInputs));
    for (int i = 0; i < slot.wiring.numInputs; ++i) mixOperand(slot.wiring.inputSourceIndices[i]);
    mix(static_cast<uint64_t>(slot.wiring.numOutputs));
    for (int o = 0; o < slot.wiring.numOutputs; ++o) mixOperand(slot.wiring.outputSlotIndices[o]);
  }
  return hash;
}

}  // namespace kernelspec
}  // namespace sd
