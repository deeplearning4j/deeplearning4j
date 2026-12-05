/* ****************************************************************************
 *
 * Copyright (c) 2026 Contributors
 *
 * SPDX-License-Identifier: Apache-2.0
 * ****************************************************************************/

#ifndef LIBND4J_KERNELSPEC_WRITTEN_INPUT_PUBLISH_ORDER_H
#define LIBND4J_KERNELSPEC_WRITTEN_INPUT_PUBLISH_ORDER_H

// ADR-0141 "Written inputs land before outputs": the ONE order in which a whole-space lane's executor lands a
// segment's results in their caller arrays. Results land in program order of their LAST WRITER (the range slot that
// last wrote the value a result lands): on every buffer two results share -- an output that is a view of a written
// input, or the same view as one -- the later writer lands later, so the buffer ends as sequential native execution
// leaves it. The order comes from the writes, never from the result kinds: a kind-global order is wrong for one case
// or the other (written inputs first lands a view slot's stale copy over a LATER slot's write of the input it views;
// outputs first lands an earlier slot's write of an input over a later slot's output on that buffer). Only the results
// of ONE slot are ordered by kind, by the lane's LaneTableTraits::writtenInputsBeforeOutputs: written inputs first, so
// an output that is the same view as a written input of its own slot (gated_delta_rule's stateOut on its stateIn) is
// the last writer, as W requires (ScanTemplates.h); a lane without the trait lands outputs first and declines the
// whole-space commit form. The executors of the lanes that declare it take their order from this function and
// nothing else:
//   MLX       MlxGraphBackend::executeSegment's copy-back (the lane has no eager executor)
//   StableHLO StableHloGraphLowering's module results and StableHloLoweringResult::moduleResultSources, which
//             TpuGraphBackend (replay) and TpuEagerExecutor (eager) bind in order; TpuReplayHandle downloads the
//             results in that order, each awaited before the next (PjrtClientManager::bufferToArray)
// Both compute the last writers through rangeLastWriters (the one written-input contract, dsp::forEachOpWrittenInput).
// The catalog's "publish_order" section (formatWrittenInputPublishOrderReport) renders the order this function gives
// every registered whole-space lane for an aliased stateIn / stateOut pair at commit flag 0 and 1, and for a view of
// an input followed by a later in-place write of that input, so the ordering is witnessed on any artifact without the
// lane's hardware.

#include <graph/DspSegmentOutputUtils.h>
#include <graph/kernelspec/RowDispatch.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace kernelspec {

enum class PublishedResultKind : uint8_t { WRITTEN_INPUT = 0, OUTPUT };

// One result to land: the `ordinal`-th of its kind, in the caller's own order of that kind (outputs in slot / result
// order, written inputs in ascending source order).
struct PublishedResult {
  PublishedResultKind kind = PublishedResultKind::OUTPUT;
  size_t ordinal = 0;
};

// The order to land a range's results in: `outputWriters[i]` / `writtenWriters[j]` is the program position (range
// slot index) of the last slot that wrote the value output i / written input j lands. Ascending last writer; within
// one writer, written inputs first under `writtenInputsBeforeOutputs`, else outputs first; ties within a kind keep the
// caller's order.
inline std::vector<PublishedResult> wholeSpacePublishOrder(bool writtenInputsBeforeOutputs,
                                                           const std::vector<int>& outputWriters,
                                                           const std::vector<int>& writtenWriters) {
  struct Keyed {
    int writer;
    int phase;
    PublishedResult result;
  };
  const int writtenPhase = writtenInputsBeforeOutputs ? 0 : 1;
  std::vector<Keyed> keyed;
  keyed.reserve(outputWriters.size() + writtenWriters.size());
  for (size_t i = 0; i < writtenWriters.size(); ++i)
    keyed.push_back(Keyed{writtenWriters[i], writtenPhase, PublishedResult{PublishedResultKind::WRITTEN_INPUT, i}});
  for (size_t i = 0; i < outputWriters.size(); ++i)
    keyed.push_back(Keyed{outputWriters[i], 1 - writtenPhase, PublishedResult{PublishedResultKind::OUTPUT, i}});
  std::stable_sort(keyed.begin(), keyed.end(), [](const Keyed& a, const Keyed& b) {
    return a.writer != b.writer ? a.writer < b.writer : a.phase < b.phase;
  });
  std::vector<PublishedResult> order;
  order.reserve(keyed.size());
  for (const Keyed& entry : keyed) order.push_back(entry.result);
  return order;
}

// The results of ONE slot (an eager call): every writer the same, so the trait alone orders them.
inline std::vector<PublishedResult> wholeSpacePublishOrder(bool writtenInputsBeforeOutputs, size_t outputs,
                                                           size_t writtenInputs) {
  return wholeSpacePublishOrder(writtenInputsBeforeOutputs, std::vector<int>(outputs, 0),
                                std::vector<int>(writtenInputs, 0));
}

// The last writer of every plan source [start, end] writes: each slot, in program order, writes its outputs and the
// inputs it writes in place (graph::dsp::forEachOpWrittenInput, the one written-input contract DSP replay and the
// overlap refusal read), so the map holds, per source, the last slot that wrote it.
template <typename SlotT, typename ArrayT>
std::unordered_map<int, int> rangeLastWriters(const SlotT* slots, int start, int end, ArrayT** externalInputs,
                                             int numExternalInputs, ArrayT** outputSlots, int totalOutputSlots) {
  std::unordered_map<int, int> writers;
  if (slots == nullptr) return writers;
  for (int s = start; s <= end; ++s) {
    const SlotT& slot = slots[s];
    for (int o = 0; o < slot.wiring.numOutputs; ++o) writers[slot.wiring.outputSlotIndices[o]] = s;
    graph::dsp::forEachOpWrittenInput(slot, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                                      [&writers, s](int, int source, ArrayT*) { writers[source] = s; });
  }
  return writers;
}

// The last writer of `source` (`what` names it). THROWs when no slot of the range wrote it: a result the range never
// wrote, or an input the program wrote that the op's written-input contract does not declare.
inline int lastWriterOf(const std::unordered_map<int, int>& writers, int source, const char* what) {
  const auto found = writers.find(source);
  if (found == writers.end()) {
    const std::string message = std::string("wholeSpacePublishOrder: ") + what + " source " + std::to_string(source) +
                                " has no writer in the range (the op's written-input contract does not declare it)";
    THROW_EXCEPTION(message.c_str());
  }
  return found->second;
}

// LaneTableTraits::writtenInputsBeforeOutputs of `engine`'s registered tables (their live traits, a re-registration
// included). THROWs when the engine registered none: an executor that lands results has registered its lane.
inline bool laneLandsWrittenInputsFirst(const std::string& engine) {
  RegisteredLaneTables entry;
  if (!findLaneTables(engine, entry) || entry.traits == nullptr) {
    const std::string message = "wholeSpacePublishOrder: engine '" + engine + "' registered no lane tables";
    THROW_EXCEPTION(message.c_str());
  }
  return entry.traits(entry.accessor).writtenInputsBeforeOutputs;
}

inline std::vector<PublishedResult> wholeSpacePublishOrder(const std::string& engine,
                                                           const std::vector<int>& outputWriters,
                                                           const std::vector<int>& writtenWriters) {
  return wholeSpacePublishOrder(laneLandsWrittenInputsFirst(engine), outputWriters, writtenWriters);
}

// One witness line: a segment holding gated_delta_rule's whole-space commit with stateIn and stateOut the same view B,
// one output (stateOut <- F) and one written input (stateIn <- select(flag, F, L)), landed in the order above. The last
// writer decides B:
//   PUBLISH_ORDER <lane> flag=<0|1> order=<first>,<second> final=<F|L> native=F verdict=<MATCH|MISMATCH>
// Native leaves F in B at both flags (stateOut holds the final state; the commit writes it to stateIn too, or leaves
// stateIn alone, and an aliased stateIn IS stateOut). Outputs first renders MISMATCH at flag 0: the counterexample
// that keeps a lane without the trait declining the whole-space commit form (LANE_WRITTEN_INPUTS_FIRST).
inline std::string formatWrittenInputPublishOrderLine(const std::string& lane, bool writtenInputsFirst, int flag) {
  const std::vector<PublishedResult> order = wholeSpacePublishOrder(writtenInputsFirst, 1, 1);
  char finalValue = '?';
  std::ostringstream kinds;
  for (size_t i = 0; i < order.size(); ++i) {
    const bool output = order[i].kind == PublishedResultKind::OUTPUT;
    kinds << (i == 0 ? "" : ",") << (output ? "OUTPUT" : "WRITTEN_INPUT");
    finalValue = output ? 'F' : (flag != 0 ? 'F' : 'L');
  }
  std::ostringstream line;
  line << "PUBLISH_ORDER " << lane << " flag=" << flag << " order=" << kinds.str() << " final=" << finalValue
       << " native=F verdict=" << (finalValue == 'F' ? "MATCH" : "MISMATCH") << "\n";
  return line.str();
}

// The cross-slot witness: slot 0 is a view of the external input X (its output, aliasing X's buffer, lands L -- X's
// value before the write) and slot 1 writes X in place (F). Sequential native leaves F in X. `byWriter` lands them by
// last writer (this function's order); without it every writer is the same, the kind-global order of the trait:
//   PUBLISH_ORDER_CROSS_SLOT <lane> order=<first>,<second> final=<F|L> native=F verdict=<MATCH|MISMATCH>
inline std::string formatCrossSlotPublishOrderLine(const std::string& lane, bool writtenInputsFirst, bool byWriter) {
  const std::vector<PublishedResult> order =
      byWriter ? wholeSpacePublishOrder(writtenInputsFirst, std::vector<int>{0}, std::vector<int>{1})
               : wholeSpacePublishOrder(writtenInputsFirst, 1, 1);
  char finalValue = '?';
  std::ostringstream kinds;
  for (size_t i = 0; i < order.size(); ++i) {
    const bool output = order[i].kind == PublishedResultKind::OUTPUT;
    kinds << (i == 0 ? "" : ",") << (output ? "OUTPUT" : "WRITTEN_INPUT");
    finalValue = output ? 'L' : 'F';
  }
  std::ostringstream line;
  line << "PUBLISH_ORDER_CROSS_SLOT " << lane << " order=" << kinds.str() << " final=" << finalValue
       << " native=F verdict=" << (finalValue == 'F' ? "MATCH" : "MISMATCH") << "\n";
  return line.str();
}

// The "publish_order" catalog section: the function under each value of the trait ("function:first",
// "function:last"), then every registered whole-space lane under its own registered traits, at flag 0 and 1; then the
// cross-slot witness by last writer under each trait value ("function:writer:first" / "function:writer:last"), the
// kind-global order it replaced ("function:kind:first", the counterexample), and every registered whole-space lane.
inline std::string formatWrittenInputPublishOrderReport() {
  std::string report;
  for (const bool first : {true, false})
    for (const int flag : {0, 1})
      report += formatWrittenInputPublishOrderLine(first ? "function:first" : "function:last", first, flag);
  std::vector<std::pair<std::string, bool>> lanes;
  for (const RegisteredLaneTables& entry : registeredLaneTables()) {
    if (entry.traits == nullptr) continue;
    const LaneTableTraits traits = entry.traits(entry.accessor);
    if (!traits.wholeSpace) continue;
    lanes.emplace_back(entry.engine, traits.writtenInputsBeforeOutputs);
    for (const int flag : {0, 1})
      report += formatWrittenInputPublishOrderLine(entry.engine, traits.writtenInputsBeforeOutputs, flag);
  }
  report += formatCrossSlotPublishOrderLine("function:writer:first", true, true);
  report += formatCrossSlotPublishOrderLine("function:writer:last", false, true);
  report += formatCrossSlotPublishOrderLine("function:kind:first", true, false);
  for (const auto& lane : lanes) report += formatCrossSlotPublishOrderLine(lane.first, lane.second, true);
  return report;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_WRITTEN_INPUT_PUBLISH_ORDER_H
