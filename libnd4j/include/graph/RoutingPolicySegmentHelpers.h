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

#ifndef LIBND4J_GRAPH_ROUTING_POLICY_SEGMENT_HELPERS_H
#define LIBND4J_GRAPH_ROUTING_POLICY_SEGMENT_HELPERS_H

// ADR-0167 "Per-op routing policy", Level 2 (DSP graph lane). Isolated here,
// rather than added inline to NativeDynamicShapePlan_segments.cpp/
// NativeDynamicShapePlan.cpp, so the (fairly mechanical) policy
// lookup/filter/key logic is reviewable as one small unit, separate from
// those two already very large files' own buildSegments()/
// segmentGraphBackendCandidates() bodies, which only need to call these three
// functions.

#include <array/DataType.h>
#include <graph/GraphBackend.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace sd {

class NDArray;

namespace graph {

struct NativeSlot;
struct GraphBackendRequest;
class GraphBackend;

// Thrown (after NativeDynamicShapePlan::recordPlanFailureIfMissing(KERNEL_FAILURE, what()) has
// recorded the same detail) when a nd4j.dsp.opBackendPriority rule that excludes `native` cannot be
// honored by the plan being admitted. A rule is exclusive (ADR-0167 "Semantics"), so a rule whose
// listed graph backends cannot realize the op is a compile/admission failure, never a switch to
// native slots, explicit replay, or a different backend. execute() and precompilePlan() catch this
// type around the admission catch-up and return Status::KERNEL_FAILURE; every other caller lets it
// propagate as the fail-closed error it is.
class GraphLanePolicyViolation : public std::runtime_error {
 public:
  explicit GraphLanePolicyViolation(const std::string& detail) : std::runtime_error(detail) {}
};

// The representative dtype for a slot's routing-policy lookup: the dtype of its
// first cached output shape info (slot.shapeCache.cachedOutputShapes, filled by
// the shape pre-pass that precedes final admission, so segmentation, placement,
// lowering and the audit all read the SAME dtype), else its first populated
// output array's dtype, or DataType::UNKNOWN when neither exists yet (maps to
// the policy's "no concrete dtype" token and still matches a rule written
// without a ':dtype' clause).
// A free function, not a NativeDynamicShapePlan method, so neither call site
// (buildSegments() in NativeDynamicShapePlan.cpp, segmentGraphBackendCandidates()
// in NativeDynamicShapePlan_segments.cpp) requires a new declaration in
// NativeDynamicShapePlan.h -- one of the most widely-included headers in the
// DSP tree.
DataType representativeOutputDtype(const NativeSlot& slot, NDArray* const* outputSlots, int totalOutputSlots);

// The nd4j.dsp.opBackendPriority rule (if any) matching `slot`'s op at
// `representativeDtype`, as a stable opaque key for segmentation-boundary
// comparison: equal strings mean "the same rule, or no rule, applies to
// both slots"; different strings (including "" meaning no rule) mean a
// boundary must be forced between them (ADR-0167 "Graph-lane rules split
// segments"). A rule addresses a slot by its census identity: legacy/<FAMILY>/<opNumber>
// for a legacy-family slot (kernelspec::nativeCoverageLegacyKeyFor), declarable/<name>
// for a declarable-op slot; a slot with neither reads as "no rule".
std::string graphLaneRoutingPolicyKey(const NativeSlot& slot, DataType representativeDtype);

// Filters/reorders `candidates` (already capability-admitted, in resolver
// order) to the subset named by the matching nd4j.dsp.opBackendPriority
// rule, in the rule's listed order. Returns `candidates` completely
// unmodified when no rule matches `slot` -- "no rule matches: today's
// behaviour, unchanged". The rule's listed order is honored through its
// first `native`: choices after `native` are unreachable (native always
// realizes an op), and a rule that lists `native` first, or only `native`,
// returns an empty vector -- the slot is an explicit native slot (ADR-0167
// "native (slot region)"), which is a legitimate choice the rule made, not a
// capability absence. A rule that lists NO `native` is a pin: see
// graphLaneRoutingPin().
std::vector<GraphBackend*> applyGraphLaneRoutingPolicy(const NativeSlot& slot, DataType representativeDtype,
                                                        const std::vector<GraphBackend*>& candidates);

// The nd4j.dsp.opBackendPriority rule matching a slot, classified for
// fail-closed enforcement.
struct GraphLanePolicyPin {
  // A rule matched `slot` AND none of its choices is `native`: the rule
  // forbids native execution, so the slot must be realized by one of
  // `choices` (graph backend display names, in the rule's order) or the plan
  // fails closed (ADR-0167 "Fail-closed"). False when no rule matches and
  // when the rule lists `native` (native is then an explicit, legitimate
  // choice and nothing is forbidden).
  bool pinned = false;
  // A rule matched `slot` AND at least one non-`native` choice is listed ahead of the first `native`
  // (or no `native` is listed at all, in which case `pinned` is also true): the author prefers a graph
  // backend for this slot. Unlike `pinned` this is not exclusive -- `triton,native` prefers Triton yet
  // keeps native a legitimate later choice, so a Triton decline is not an error. Consumers that apply a
  // default policy floor (TritonCompileScope's default scope) lift it for a preferring slot exactly as
  // they do for an explicit include; fail-closed enforcement keys on `pinned` only.
  bool prefers = false;
  std::string ruleText;
  std::vector<std::string> choices;
  // The non-`native` choices ahead of the first `native` in the rule's order (graph backend display
  // names); equals `choices` when pinned, empty when !prefers.
  std::vector<std::string> preferred;
};
GraphLanePolicyPin graphLaneRoutingPin(const NativeSlot& slot, DataType representativeDtype);

// Whether `pin`'s rule lists the graph backend named `backendName` (GraphBackend::name(),
// case-insensitive, the same comparison applyGraphLaneRoutingPolicy uses).
bool graphLaneRoutingPinLists(const GraphLanePolicyPin& pin, const std::string& backendName);

// Admission-time proof for every policy-pinned slot of a plan: the first pinned
// slot in [0, numSlots) that NO listed graph backend can realize, as a fail-closed
// detail naming the rule, the op (slot index, dtype) and every listed backend's own
// rejection reason ("<name>: <reason>"; a listed name missing from `chain` is
// reported as not a candidate of this plan's execution mode). Empty when every pinned
// slot is admitted by at least one listed backend, and always empty (one atomic load)
// when no nd4j.dsp.opBackendPriority rule is set. `chain` is the plan's resolved
// graph-backend candidate chain (getGraphBackendCandidates()); `request` is the plan's
// admission request. Slot-level only: whether a pinned RANGE is admitted and placed on
// a graph backend is proven per segment by graphLaneRoutingSegmentFailure().
std::string graphLaneRoutingSlotFailure(NativeSlot* slots, int numSlots, NDArray* const* outputSlots,
                                         int totalOutputSlots, const GraphBackendRequest& request,
                                         const std::vector<GraphBackend*>& chain);

// `ruleText` of the pin applying to `seg`'s first slot ("" when none) -- used to name the rule in the
// terminal lowering-rejection messages of a policy-pinned segment, which is held to the same
// no-absorption contract as a caller-pinned segment backend override.
std::string graphLaneRoutingSegmentPinRule(const NativeSlot& firstSlot, DataType representativeDtype);

// Segment-level proof, run after placement: a policy-pinned segment must be placed on a graph
// backend (`placedOnGraphBackend`) AND be admitted by a backend its rule lists
// (`admittedByPinnedBackends`, the result of the shared range admission over the policy-filtered
// candidates, with `rangeRejection` its per-backend reasons). Returns the fail-closed detail naming
// the rule, the segment range and ops, and every reason; empty when the segment is not pinned or
// honors its pin.
std::string graphLaneRoutingSegmentFailure(const NativeSlot* slots, int startSlot, int endSlot,
                                            const GraphLanePolicyPin& pin, bool placedOnGraphBackend,
                                            bool admittedByPinnedBackends, const std::string& rangeRejection,
                                            int selectedBackendOrdinal, int executionModeOrdinal);

// The exact rule text applyGraphLaneRoutingPolicy() used for `slot` (for
// DSP_DIAG/receipt messages), or "DEFAULT" when no rule matched -- the same
// "DEFAULT" sentinel the Level-3 census routePolicy field uses, so a reader
// correlating Level 2 and Level 3 reports sees one convention.
std::string graphLaneRoutingPolicyRuleOrDefault(const NativeSlot& slot, DataType representativeDtype);

// Whether `slot` emits device work in a compiled or recorded segment. Resolved views and forward identity slots
// are zero-compute metadata aliases (as in CUDA graph capture): no lane runs anything for them, so every lane
// audits them native-handled. VIEW_PRODUCING only expresses capability: warmup may resolve a concrete
// invocation to an owned output (a non-unit-stride slice, for example), which then records device work. BACKWARD
// identity descriptors carry real copy semantics (their op-local trait selects the trailing gradient payload).
// The one definition the Vulkan recorder, the portable replay lane and the coverage audit below share.
bool slotRecordsDeviceWork(const NativeSlot& slot);

// The coverage verdict over one segment's compilation audit, shared by both graph-lane dispatch paths
// (segDispatchCompile in NativeDynamicShapePlan_gpubackend.cpp and executeSegmentWithSpecificBackend in
// NativeDynamicShapePlan_segments.cpp) so they cannot disagree about what "covered" means.
struct SegmentCompilationCoverage {
  int compiled = 0;       // wasCompiled and not native-handled
  int nativeHandled = 0;  // native-handled and legitimately so
  int failed = 0;         // missing, duplicate, out-of-range, neither compiled nor native-handled, or a pinned EMIT run natively
  // Empty iff every slot of [start, end] is covered; otherwise names each failing slot, its op and the reason.
  std::string failure;
};

// Every slot of [start, end] must carry exactly one audit entry, compiled or native-handled. A native-handled slot
// of a pinned segment (request.explicitSegmentOverride: a setSegmentBackendOverride pin or an ADR-0167 rule
// excluding native) is NOT covered when it records device work and `backend`'s own KernelSpec admission admits it
// (backend.laneSlotRejection(...) is empty): the lane claimed the slot (EMIT) and the build ran it natively anyway,
// so what was admitted is not what runs. A pinned slot the lane does not admit (SUPPLY: native owns it) and a
// metadata alias stay legitimately native-handled; so does every native-handled slot of an unpinned segment, whose
// native sections are the backend's cost-policy choice.
SegmentCompilationCoverage segmentCompilationCoverage(const std::vector<CompilationAuditEntry>& audit,
                                                      const GraphBackend& backend, const GraphBackendRequest& request,
                                                      NativeSlot* slots, int start, int end);

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_ROUTING_POLICY_SEGMENT_HELPERS_H
