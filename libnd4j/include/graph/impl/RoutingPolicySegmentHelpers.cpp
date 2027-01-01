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

#include <graph/RoutingPolicySegmentHelpers.h>

#include <array/ArrayOptions.h>
#include <array/NDArray.h>
#include <execution/OpIdentityKey.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphBackend.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/KernelTuningRegistry.h>
#include <graph/kernelspec/RoutingIdentityKeys.h>
#include <ops/declarable/DeclarableOp.h>
#include <system/config/RoutingPolicy.h>

#include <algorithm>
#include <cctype>
#include <sstream>

namespace sd {
namespace graph {

namespace {

// The keys a rule addresses `slot` by (ADR-0167 "Op" key), in the one order every routing level uses
// (kernelspec::routingIdentityKeys, so this file formats no key): the legacy native entry point's
// "legacy/<FAMILY>/<opNumber>" for a legacy-family slot -- the same (family, opNumber) -> key lookup the
// execution ledger uses (NativeDynamicShapePlan.cpp recordSegmentLedgerCells) -- then "declarable/<name>"
// of the slot's op (a legacy slot's wrapper op included, so no rule that matched before legacy keys
// existed stops matching), then the KernelSpec row the slot lowers to. Most specific first; empty when
// the slot has no identifiable op (control-flow routers).
std::vector<std::string> slotIdentityKeys(const NativeSlot& slot) {
  const bool named = slot.ident.op != nullptr && slot.ident.op->getOpName() != nullptr;
  const long long hash =
      slot.ident.op != nullptr && slot.ident.op->getOpDescriptor() != nullptr
          ? static_cast<long long>(slot.ident.op->getOpDescriptor()->getHash())
          : 0;
  return kernelspec::routingIdentityKeys(
      slot.legacy.legacyOpType, slot.legacy.legacyOpNum, named ? *slot.ident.op->getOpName() : std::string(),
      kernelspec::routingRowNameFor(slot.legacy.legacyOpType, slot.legacy.legacyOpNum, hash));
}

// Empty when the slot has no identifiable op, or when routing policy has no rules at all for this level
// (lock-free fast path -- buildSegments() calls these functions once per slot per build, so an
// unconfigured registry must stay cheap and must not derive a key).
sd::config::RoutingDecision resolveDecision(const NativeSlot& slot, DataType representativeDtype) {
  const bool hasEnvRules = sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::DSP_GRAPH_LANE);
  const bool hasTunings = kernelspec::hasActiveKernelTunings();
  if (!hasEnvRules && !hasTunings) return sd::config::RoutingDecision{};

  const std::string dtype = sd::execution::dtypeToken(representativeDtype);
  const std::string deviceProfileName = sd::execution::currentArtifactDeviceProfileName();
  if (hasEnvRules) {
    for (const std::string& key : slotIdentityKeys(slot)) {
      sd::config::RoutingDecision decision = sd::config::RoutingPolicy::getInstance().resolve(
          sd::config::RoutingLevel::DSP_GRAPH_LANE, key, dtype, deviceProfileName);
      if (decision.hasRule) return decision;
    }
  }
  if (hasTunings) {
    kernelspec::KernelTuningQuery q;
#if defined(SD_CUDA)
    q.backend = "cuda";
#elif defined(SD_VULKAN)
    q.backend = "vulkan";
#else
    q.backend = "cpu";
#endif
    q.deviceName = deviceProfileName;
    if (slot.ident.op != nullptr && slot.ident.op->getOpName() != nullptr) {
      q.opName = *slot.ident.op->getOpName();
    } else {
      q.opName = slot.ident.opName;
    }
    q.dtype = dtype;
    if (!slot.shapeCache.cachedOutputShapes.empty() && slot.shapeCache.cachedOutputShapes[0] != nullptr) {
      const LongType* si = slot.shapeCache.cachedOutputShapes[0];
      const int rank = shape::rank(si);
      q.numel = shape::length(si);
      if (rank >= 1) {
        q.cols = shape::sizeAt(si, rank - 1);
        q.rows = q.cols > 0 ? (q.numel / q.cols) : 0;
      }
    }
    const kernelspec::ResolvedKernelTuning tuned = kernelspec::resolveKernelTuning(q);
    if (tuned.matched && !tuned.config.lanes.empty()) {
      sd::config::RoutingDecision decision;
      decision.hasRule = true;
      decision.choices = tuned.config.lanes;
      std::string ids;
      for (size_t i = 0; i < tuned.matchedRuleIds.size(); ++i) {
        if (i > 0) ids += ',';
        ids += tuned.matchedRuleIds[i];
      }
      decision.ruleText = "tuning:" + ids;
      return decision;
    }
  }
  return sd::config::RoutingDecision{};
}

std::string toLowerLocal(const std::string& s) {
  std::string out = s;
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

}  // namespace

DataType representativeOutputDtype(const NativeSlot& slot, NDArray* const* outputSlots, int totalOutputSlots) {
  // The shape pre-pass's cached output shape infos come first: they exist before any output array
  // does (CPU allocates payloads lazily) and do not change between segmentation and lowering, so
  // a ':dtype' rule resolves identically at every consultation point.
  for (const LongType* shapeInfo : slot.shapeCache.cachedOutputShapes) {
    if (shapeInfo != nullptr) return ArrayOptions::dataType(shapeInfo);
  }
  for (int o = 0; o < slot.wiring.numOutputs; o++) {
    const int outIdx = slot.wiring.outputSlotIndices[o];
    if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots[outIdx] != nullptr) {
      return outputSlots[outIdx]->dataType();
    }
  }
  return DataType::UNKNOWN;
}

std::string graphLaneRoutingPolicyKey(const NativeSlot& slot, DataType representativeDtype) {
  const sd::config::RoutingDecision decision = resolveDecision(slot, representativeDtype);
  if (!decision.hasRule) return "";
  // Key a segment boundary by the rule's effective backend choice sequence
  // (choices through the first `native`, matching applyGraphLaneRoutingPolicy /
  // graphLaneRoutingPin), rather than ruleText (which embeds the op key on the LHS).
  // Adjacent slots pinned to the identical backend (e.g. declarable/add=OpenVINO beside
  // legacy/TRANSFORM_SAME/21=OpenVINO) stay in one segment while differing choice lists
  // or unruled neighbors still split.
  std::string key = "choices:";
  bool first = true;
  for (const std::string& choice : decision.choices) {
    if (!first) key += ',';
    first = false;
    if (sd::config::isNativeRoutingChoice(choice)) {
      key += "native";
      break;
    }
    key += toLowerLocal(choice);
  }
  return key;
}

std::vector<GraphBackend*> applyGraphLaneRoutingPolicy(const NativeSlot& slot, DataType representativeDtype,
                                                        const std::vector<GraphBackend*>& candidates) {
  const sd::config::RoutingDecision decision = resolveDecision(slot, representativeDtype);
  if (!decision.hasRule) return candidates;

  std::vector<GraphBackend*> filtered;
  for (const std::string& choice : decision.choices) {
    // `native` always realizes an op, so no later choice is reachable, and a rule that lists it first
    // (or alone) deliberately keeps the slot out of every graph lane (see header).
    if (sd::config::isNativeRoutingChoice(choice)) break;
    const std::string lowerChoice = toLowerLocal(choice);
    for (GraphBackend* backend : candidates) {
      if (backend != nullptr && toLowerLocal(backend->name()) == lowerChoice) {
        filtered.push_back(backend);
        break;
      }
    }
  }
  return filtered;
}

std::string graphLaneRoutingPolicyRuleOrDefault(const NativeSlot& slot, DataType representativeDtype) {
  const sd::config::RoutingDecision decision = resolveDecision(slot, representativeDtype);
  return decision.hasRule ? decision.ruleText : "DEFAULT";
}

namespace {

std::string joinChoices(const std::vector<std::string>& choices) {
  std::string joined;
  for (const std::string& choice : choices) {
    if (!joined.empty()) joined += ", ";
    joined += choice;
  }
  return joined;
}

std::string describeOpRange(const NativeSlot* slots, int start, int end) {
  constexpr int kMaxNamed = 8;
  std::string ops;
  for (int s = start; s <= end && s < start + kMaxNamed; ++s) {
    if (!ops.empty()) ops += ",";
    ops += slots[s].ident.opName.empty() ? "?" : slots[s].ident.opName;
  }
  if (end - start + 1 > kMaxNamed) ops += ",...";
  return ops;
}

}  // namespace

GraphLanePolicyPin graphLaneRoutingPin(const NativeSlot& slot, DataType representativeDtype) {
  GraphLanePolicyPin pin;
  const sd::config::RoutingDecision decision = resolveDecision(slot, representativeDtype);
  if (!decision.hasRule) return pin;
  // The backends the rule offers ahead of `native` (all of them when it lists no native): the order is
  // the authored preference, and choices after the first native are unreachable.
  bool nativeListed = false;
  for (const std::string& choice : decision.choices) {
    if (sd::config::isNativeRoutingChoice(choice)) {
      nativeListed = true;
      break;
    }
    pin.preferred.push_back(choice);
  }
  pin.ruleText = decision.ruleText;
  pin.prefers = !pin.preferred.empty();
  if (nativeListed) return pin;  // native is listed: an explicit, legitimate choice, so nothing is forbidden
  pin.pinned = true;
  pin.choices = decision.choices;
  return pin;
}

bool graphLaneRoutingPinLists(const GraphLanePolicyPin& pin, const std::string& backendName) {
  const std::string lowerName = toLowerLocal(backendName);
  for (const std::string& choice : pin.choices) {
    if (toLowerLocal(choice) == lowerName) return true;
  }
  return false;
}

std::string graphLaneRoutingSegmentPinRule(const NativeSlot& firstSlot, DataType representativeDtype) {
  const GraphLanePolicyPin pin = graphLaneRoutingPin(firstSlot, representativeDtype);
  return pin.pinned ? pin.ruleText : std::string();
}

std::string graphLaneRoutingSlotFailure(NativeSlot* slots, int numSlots, NDArray* const* outputSlots,
                                         int totalOutputSlots, const GraphBackendRequest& request,
                                         const std::vector<GraphBackend*>& chain) {
  if (!sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::DSP_GRAPH_LANE)) return std::string();

  // A pinned slot is admitted on capability alone, exactly like a segment pinned by
  // setSegmentBackendOverride (makeSegmentGraphBackendRequest derives both flags from the pin).
  GraphBackendRequest pinnedRequest = request;
  pinnedRequest.capabilityOnly = true;
  pinnedRequest.explicitSegmentOverride = true;

  for (int slotIndex = 0; slotIndex < numSlots; ++slotIndex) {
    const DataType dtype = representativeOutputDtype(slots[slotIndex], outputSlots, totalOutputSlots);
    const GraphLanePolicyPin pin = graphLaneRoutingPin(slots[slotIndex], dtype);
    if (!pin.pinned) continue;

    bool admitted = false;
    std::string reasons;
    for (const std::string& choice : pin.choices) {
      const std::string lowerChoice = toLowerLocal(choice);
      GraphBackend* match = nullptr;
      for (GraphBackend* backend : chain) {
        if (backend != nullptr && toLowerLocal(backend->name()) == lowerChoice) {
          match = backend;
          break;
        }
      }
      std::string reason;
      if (match == nullptr) {
        std::string candidates;
        for (GraphBackend* backend : chain) {
          if (backend == nullptr) continue;
          if (!candidates.empty()) candidates += ", ";
          candidates += backend->name();
        }
        reason = "is not a graph backend candidate of this plan (execution mode " +
                 std::to_string(static_cast<int>(request.executionMode)) + ", candidates: [" + candidates +
                 "]); it is not compiled in, not available, or does not resolve this execution mode";
      } else {
        reason = match->slotRejection(pinnedRequest, slots, slotIndex);
        if (reason.empty()) {
          admitted = true;
          break;
        }
      }
      if (!reasons.empty()) reasons += "; ";
      reasons += choice + ": " + reason;
    }
    if (admitted) continue;

    return "nd4j.dsp.opBackendPriority rule '" + pin.ruleText + "' pins op '" +
           (slots[slotIndex].ident.opName.empty() ? std::string("?") : slots[slotIndex].ident.opName) + "' (slot " +
           std::to_string(slotIndex) + ", dtype " + sd::execution::dtypeToken(dtype) + ") to graph backend(s) [" +
           joinChoices(pin.choices) + "] and excludes 'native', but no listed backend can realize it; failing closed " +
           "instead of running the op on native slots or another backend: " + reasons;
  }
  return std::string();
}

std::string graphLaneRoutingSegmentFailure(const NativeSlot* slots, int startSlot, int endSlot,
                                            const GraphLanePolicyPin& pin, bool placedOnGraphBackend,
                                            bool admittedByPinnedBackends, const std::string& rangeRejection,
                                            int selectedBackendOrdinal, int executionModeOrdinal) {
  if (!pin.pinned || (placedOnGraphBackend && admittedByPinnedBackends)) return std::string();
  std::string why;
  if (!placedOnGraphBackend) {
    why = "the segment was placed on selectedBackend=" + std::to_string(selectedBackendOrdinal) +
          " (execution mode " + std::to_string(executionModeOrdinal) + "), not on a graph backend";
  } else {
    why = "no listed backend admits the range";
  }
  if (!rangeRejection.empty()) why += ": " + rangeRejection;
  return "nd4j.dsp.opBackendPriority rule '" + pin.ruleText + "' pins segment [" + std::to_string(startSlot) + "-" +
         std::to_string(endSlot) + "] ops=[" + describeOpRange(slots, startSlot, endSlot) + "] to graph backend(s) [" +
         joinChoices(pin.choices) + "] and excludes 'native', but " + why +
         "; failing closed instead of running the range on native slots, explicit replay or another backend";
}

bool slotRecordsDeviceWork(const NativeSlot& slot) {
  const bool resolvedIdentityAlias = slot.isIdentityOp() && !slot.hasOpTrait(sd::ops::OP_TRAIT_BACKWARD);
  return !slot.slotPhase.isViewProducer && !resolvedIdentityAlias;
}

SegmentCompilationCoverage segmentCompilationCoverage(const std::vector<CompilationAuditEntry>& audit,
                                                      const GraphBackend& backend, const GraphBackendRequest& request,
                                                      NativeSlot* slots, int start, int end) {
  SegmentCompilationCoverage coverage;
  const char* backendName = backend.name();
  const auto fail = [&](int slotIndex, const std::string& why) {
    ++coverage.failed;
    if (!coverage.failure.empty()) coverage.failure += "; ";
    coverage.failure += "slot " + std::to_string(slotIndex);
    if (slotIndex >= start && slotIndex <= end) coverage.failure += " (" + slots[slotIndex].ident.opName + ")";
    coverage.failure += ": " + why;
    DSP_DIAG(COMPILE, "%s VALIDATION: seg[%d-%d] slot %d not covered: %s", backendName, start, end, slotIndex,
             why.c_str());
  };
  const int expected = end - start + 1;
  std::vector<bool> audited(static_cast<size_t>(expected > 0 ? expected : 0), false);
  for (const auto& entry : audit) {
    if (entry.slotIndex < start || entry.slotIndex > end) {
      fail(entry.slotIndex, "audit entry outside the segment");
      continue;
    }
    const size_t at = static_cast<size_t>(entry.slotIndex - start);
    if (audited[at]) {
      fail(entry.slotIndex, "duplicate audit entry");
      continue;
    }
    audited[at] = true;
    if (entry.isNativeHandled) {
      if (request.explicitSegmentOverride && slotRecordsDeviceWork(slots[entry.slotIndex]) &&
          backend.laneSlotRejection(request, slots, entry.slotIndex).empty()) {
        fail(entry.slotIndex, std::string("pinned to ") + backendName +
                                  ", whose KernelSpec lane admits it, but the build runs it natively: " +
                                  entry.reason);
        continue;
      }
      ++coverage.nativeHandled;
      DSP_DIAG_SLOT(COMPILE, entry.slotIndex, "%s VALIDATION: slot %d (%s) native-handled: %s", backendName,
                    entry.slotIndex, entry.opName.c_str(), entry.reason.c_str());
    } else if (entry.wasCompiled) {
      ++coverage.compiled;
    } else {
      fail(entry.slotIndex, "was NOT compiled: " + entry.reason);
    }
  }
  for (int offset = 0; offset < expected; ++offset) {
    if (!audited[static_cast<size_t>(offset)]) fail(start + offset, "missing audit entry");
  }
  return coverage;
}

}  // namespace graph
}  // namespace sd
