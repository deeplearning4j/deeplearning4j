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

#ifndef LIBND4J_CORE_ROUTING_POLICY_H
#define LIBND4J_CORE_ROUTING_POLICY_H

// ADR-0167 "Per-op routing policy". A leaf header, deliberately independent
// of execution/EngineNames.h, graph/GraphBackendNames.h and
// graph/kernelspec/RowDispatch.h: those are included only by
// impl/RoutingPolicy.cpp (name validation) and by the three call sites that
// already depend on them for other reasons (helpers/impl/
// KernelSelectionEnvironment.cpp, graph/impl/NativeDynamicShapePlan*.cpp,
// graph/kernelspec/impl/RowDispatch.cpp). Nothing here forces any of those
// headers on a translation unit that does not already include them.

#include <system/common.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace sd {
namespace config {

// The three independent decisions ADR-0167 covers. Each has its own
// ND4JSystemProperties-backed text property and its own set of valid choice
// names -- never merged, per the ADR's "the three properties stay separate"
// decision.
enum class RoutingLevel : uint8_t {
  EAGER_HELPER = 0,   // nd4j.helpers.opPriority: helper engine names, plus "native"
  DSP_GRAPH_LANE = 1, // nd4j.dsp.opBackendPriority: graph backend names, plus "native"
  DSP_LANE_ROUTE = 2  // nd4j.dsp.opLaneRoute: "mapped" / "translated", optionally "<lane>/mapped"
};

// True when `choice` is the `native` choice (this artifact's own body),
// written in any case. The one spelling test for it: the parser and every
// level's choice walk call this, so "native" is spelled in one place.
inline bool isNativeRoutingChoice(const std::string& choice) {
  static const char kNative[] = "native";
  if (choice.size() != sizeof(kNative) - 1) return false;
  for (size_t i = 0; i < choice.size(); ++i) {
    char c = choice[i];
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    if (c != kNative[i]) return false;
  }
  return true;
}

// The result of resolving one (op, dtype, device) key against the active
// rule set for one level. `hasRule == false` means "no rule matched -- today's
// unmodified default behavior applies", which is the only contract every
// call site needs when the registry is empty (ADR-0167: "No rule matches:
// today's behaviour, unchanged").
struct RoutingDecision {
  bool hasRule = false;
  // Ordered exactly as authored; the first choice realizable at the call
  // site wins (ADR-0167: "A matching rule is exclusive. Only the listed
  // choices are candidates, in the listed order.").
  std::vector<std::string> choices;
  // The literal matched rule text (e.g. "declarable/matmul:F32=onednn,cpu"),
  // for fail-closed messages that must name the rule (ADR-0167 "Fail-closed"
  // and the completion-gate test requirement). Empty when hasRule is false.
  std::string ruleText;

  bool allows(const std::string& choice) const {
    if (!hasRule) return true;
    for (const std::string& c : choices) if (c == choice) return true;
    return false;
  }

  // True when a rule matched and does not list `native`: the op may only run
  // on a listed choice, and a call none of them takes fails closed (ADR-0167
  // "Fail-closed") instead of running the native body.
  bool excludesNative() const {
    if (!hasRule) return false;
    for (const std::string& c : choices) if (isNativeRoutingChoice(c)) return false;
    return true;
  }
};

// One process-wide registry per level, owned by sd::config::CoreConfig
// (CoreConfig.h/.cpp forward every call here; see that header's "Per-op
// routing policy" section). A singleton rather than a CoreConfig member so
// CoreConfig.h itself only needs method declarations, never this class's
// definition -- CoreConfig.cpp is the only system/config/ translation unit
// that includes this header.
class SD_LIB_EXPORT RoutingPolicy {
 public:
  static RoutingPolicy& getInstance();

  // Lock-free fast path for the hot dispatch call sites (eager helper
  // selection runs on every op execution): true once at least one rule is
  // set for `level`, false once cleared. A benign race with a concurrent
  // setText()/clear() can make one in-flight call see the previous answer;
  // that call falls through to resolve()'s own mutex-guarded, authoritative
  // lookup regardless; this flag only ever SKIPS resolve() when it reads
  // false, never substitutes a different answer for it.
  bool hasRules(RoutingLevel level) const { return _hasRules[static_cast<int>(level)].load(); }

  // Current rule text for `level`, in the same grammar setText() accepts.
  // Empty when no rule has been set.
  std::string text(RoutingLevel level) const;

  // Replaces every rule for `level` from
  // `op[:dtype[@device]]=choice,choice;op2[:dtype2[@device2]]=choice3;...`.
  // Grammar:
  //   - rules are ';'-separated; each is "<key>=<choices>".
  //   - <key> is "<op>[:<dtype>][@<device>]"; <op> is a census identity key
  //     (declarable/<name>, legacy/<FAMILY>/<opNumber>) or a KernelSpec row
  //     name, at every level (kernelspec::routingIdentityKeys is the one key
  //     order all three levels resolve; kernelspec::routingKeyRejection
  //     refuses a key that names nothing or that the level could honor only
  //     in part). Omitted <dtype>/<device> default to "*" (match any).
  //   - <choices> is a ','-separated ordered list, validated against the
  //     names `level` accepts (see the three RoutingLevel values above).
  // An empty or whitespace-only string clears every rule for this level
  // (equivalent to clear(level)). Throws, naming the offending token and the
  // accepted name set, on a malformed rule or an unrecognized/not-compiled-in
  // choice name -- never silently ignored or partially applied: on throw, the
  // previous rule set for `level` is left exactly as it was.
  void setText(RoutingLevel level, const std::string& rules);

  // Clears every rule for `level`. Equivalent to setText(level, "").
  void clear(RoutingLevel level);

  // Most-specific-match lookup: op+dtype+device, then op+dtype, then
  // op+device, then op (ADR-0167 "the most specific matching rule wins").
  // `dtypeToken` and `device` may be "*" (never matches a rule that named a
  // concrete value for that axis, but is itself matched by a rule that left
  // the axis as "*"). Returns a default-constructed (hasRule == false)
  // decision when nothing matches.
  RoutingDecision resolve(RoutingLevel level, const std::string& opKey, const std::string& dtypeToken,
                          const std::string& device) const;

  // Bumped exactly once per successful setText()/clear() call across every
  // level (one counter, not one per level: a caller folding this into a DSP
  // plan's shape key only needs "did ANY routing policy change since this
  // plan was compiled", never which level changed). ADR-0167 "Plan caching":
  // DynamicShapePlanCompiler folds this into the shape key so a policy change
  // affects only plans compiled afterwards, never an existing captured graph.
  uint64_t generation() const { return _generation.load(); }

 private:
  RoutingPolicy() = default;
  RoutingPolicy(const RoutingPolicy&) = delete;
  RoutingPolicy& operator=(const RoutingPolicy&) = delete;

  struct Rule {
    std::string op;
    std::string dtype;    // "*" or a concrete token
    std::string device;   // "*" or a concrete profile name
    std::vector<std::string> choices;
    std::string text;     // the full "<key>=<choices>" fragment, for messages
  };

  mutable std::mutex _mutex;
  std::vector<Rule> _rules[3];  // indexed by RoutingLevel
  std::string _text[3];
  std::atomic<bool> _hasRules[3] = {false, false, false};
  std::atomic<uint64_t> _generation{0};
};

}  // namespace config
}  // namespace sd

#endif  // LIBND4J_CORE_ROUTING_POLICY_H
