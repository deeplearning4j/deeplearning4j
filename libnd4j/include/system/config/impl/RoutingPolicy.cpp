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

#include <system/config/RoutingPolicy.h>
#include <system/config/DispatchEpoch.h>

// Name validation tables. Each is included here ONLY -- never from
// RoutingPolicy.h -- so a translation unit that merely wants to resolve an
// already-set policy (the three hot-path call sites) never pays for them.
#include <execution/EngineNames.h>
#include <graph/GraphBackendNames.h>
#include <graph/kernelspec/LaneEngineNames.h>
#include <graph/kernelspec/RoutingIdentityKeys.h>
#include <system/Environment.h>

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>

namespace sd {
namespace config {

namespace {

std::string trim(const std::string& s) {
  const size_t begin = s.find_first_not_of(" \t\r\n");
  if (begin == std::string::npos) return "";
  const size_t end = s.find_last_not_of(" \t\r\n");
  return s.substr(begin, end - begin + 1);
}

std::string toLower(const std::string& s) {
  std::string out = s;
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

std::vector<std::string> splitTrim(const std::string& s, char delim) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string token;
  while (std::getline(ss, token, delim)) {
    std::string trimmed = trim(token);
    if (!trimmed.empty()) out.push_back(trimmed);
  }
  return out;
}

const char* routingLevelName(RoutingLevel level) {
  switch (level) {
    case RoutingLevel::EAGER_HELPER: return "nd4j.helpers.opPriority";
    case RoutingLevel::DSP_GRAPH_LANE: return "nd4j.dsp.opBackendPriority";
    case RoutingLevel::DSP_LANE_ROUTE: return "nd4j.dsp.opLaneRoute";
  }
  return "?";
}

// ADR-0168 DispatchEpoch owner report for one level: the level's rule text exactly as text() returns it ("" when it
// holds no rule) under the ROUTING_POLICY component DispatchEpoch.cpp declares for the level. Every key that folds the
// dispatch fingerprint (NativePlanCache::Key, segment and disk artifact identities, the coverage sweep's cell cache,
// the delegation resolution cache) moves with it, so a rule change reaches only what is compiled afterwards. Callers
// hold RoutingPolicy::_mutex, so the reports land in the order of the stores they describe. An unknown level names no
// component and throws in reportComponent.
void reportLevelToEpoch(RoutingLevel level, const std::string& text) {
  const char* component = "";
  switch (level) {
    case RoutingLevel::EAGER_HELPER: component = "eagerHelper"; break;
    case RoutingLevel::DSP_GRAPH_LANE: component = "dspGraphLane"; break;
    case RoutingLevel::DSP_LANE_ROUTE: component = "dspLaneRoute"; break;
  }
  DispatchEpoch::getInstance().reportComponent(DispatchInput::ROUTING_POLICY, component, text);
}

// EAGER_HELPER choice validation: a compiled-in helper engine/vendor alias
// name (execution/EngineNames.h), or the literal "native" (this artifact's
// own body -- always valid, distinct from any one samediff::Engine value).
bool isValidEagerChoice(const std::string& choice) {
  if (isNativeRoutingChoice(choice)) return true;
  samediff::Engine parsed;
  if (!samediff::tryParseEngineName(choice, parsed)) return false;
  const std::string compiledIn = sd::Environment::getInstance().core().compiledInHelperEngines();
  for (const std::string& name : splitTrim(compiledIn, ',')) {
    samediff::Engine compiledEngine;
    if (samediff::tryParseEngineName(name, compiledEngine) && compiledEngine == parsed) return true;
  }
  return false;
}

// DSP_GRAPH_LANE choice validation: a compiled-in GraphBackend::name()
// string (case-insensitive -- those names are display strings, e.g. "OneDNN
// Graph", not a canonical lowercase spelling), or the literal "native" (the
// matched op is kept out of graph capture for this slot; ADR-0167 "plus
// native (slot region)").
bool isValidGraphLaneChoice(const std::string& choice) {
  if (isNativeRoutingChoice(choice)) return true;
  const std::string lowerChoice = toLower(choice);
  for (const std::string& name : sd::graph::compiledInGraphBackendNames()) {
    if (toLower(name) == lowerChoice) return true;
  }
  return false;
}

// The lanes a "<lane>/" qualifier may name: the lane engines of the registry the KernelSpec census
// iterates (kernelspec::registeredLaneEngineNames, the strings registerLaneTables() was called
// with -- also the laneName() the row-dispatch route gate compares the qualifier against). There is
// no second list here, so a lane that is added, renamed or not compiled into this artifact changes
// what validates with no edit to this file. Looked up only when a rule actually carries a qualifier,
// because the lookup runs every export lane's registrar once.
std::vector<std::string> qualifiableLanes() { return sd::kernelspec::registeredLaneEngineNames(); }

// DSP_LANE_ROUTE choice validation: "mapped" or "translated", optionally
// prefixed "<lane>/" to scope the choice to one registered row-dispatch lane
// (e.g. "onednn_graph/translated"). An unregistered / not-compiled-in lane
// throws at set time like any other unknown name.
bool isValidLaneRouteChoice(const std::string& choice) {
  std::string route = choice;
  const size_t slash = choice.find('/');
  if (slash != std::string::npos) {
    const std::string lane = toLower(choice.substr(0, slash));
    route = choice.substr(slash + 1);
    bool laneKnown = false;
    for (const std::string& known : qualifiableLanes()) {
      if (toLower(known) == lane) { laneKnown = true; break; }
    }
    if (!laneKnown) return false;
  }
  const std::string lowerRoute = toLower(route);
  return lowerRoute == "mapped" || lowerRoute == "translated";
}

bool isValidChoice(RoutingLevel level, const std::string& choice) {
  switch (level) {
    case RoutingLevel::EAGER_HELPER: return isValidEagerChoice(choice);
    case RoutingLevel::DSP_GRAPH_LANE: return isValidGraphLaneChoice(choice);
    case RoutingLevel::DSP_LANE_ROUTE: return isValidLaneRouteChoice(choice);
  }
  return false;
}

std::string acceptedChoicesDescription(RoutingLevel level) {
  switch (level) {
    case RoutingLevel::EAGER_HELPER:
      return "a compiled-in helper engine name (" + sd::Environment::getInstance().core().compiledInHelperEngines() +
             ") or 'native'";
    case RoutingLevel::DSP_GRAPH_LANE: {
      std::string joined;
      for (const std::string& name : sd::graph::compiledInGraphBackendNames()) {
        if (!joined.empty()) joined += ",";
        joined += name;
      }
      return "a compiled-in graph backend name (" + joined + ") or 'native'";
    }
    case RoutingLevel::DSP_LANE_ROUTE: {
      std::string joined;
      for (const std::string& name : qualifiableLanes()) {
        if (!joined.empty()) joined += ",";
        joined += name;
      }
      return "'mapped' or 'translated', optionally qualified '<lane>/mapped' or '<lane>/translated' for a "
             "registered lane (" + joined + ")";
    }
  }
  return "";
}

}  // namespace

RoutingPolicy& RoutingPolicy::getInstance() {
  static RoutingPolicy instance;
  // ADR-0168: the initial value of every level (no rule) is reported once, at construction, so an unset level reads
  // the same in every process ("?" is DispatchEpoch's not-yet-reported marker, "" is "no rule"). CoreConfig constructs
  // this at initialization, so no process reads the epoch before it.
  static const bool reported = [] {
    for (RoutingLevel level : {RoutingLevel::EAGER_HELPER, RoutingLevel::DSP_GRAPH_LANE, RoutingLevel::DSP_LANE_ROUTE})
      reportLevelToEpoch(level, std::string());
    return true;
  }();
  (void)reported;
  return instance;
}

std::string RoutingPolicy::text(RoutingLevel level) const {
  std::lock_guard<std::mutex> lock(_mutex);
  return _text[static_cast<int>(level)];
}

void RoutingPolicy::clear(RoutingLevel level) {
  std::lock_guard<std::mutex> lock(_mutex);
  _rules[static_cast<int>(level)].clear();
  _text[static_cast<int>(level)].clear();
  _hasRules[static_cast<int>(level)].store(false);
  _generation.fetch_add(1);
  reportLevelToEpoch(level, _text[static_cast<int>(level)]);
}

void RoutingPolicy::setText(RoutingLevel level, const std::string& rulesText) {
  const std::string trimmed = trim(rulesText);
  if (trimmed.empty()) {
    clear(level);
    return;
  }

  std::vector<Rule> parsed;
  for (const std::string& fragment : splitTrim(trimmed, ';')) {
    const size_t eq = fragment.find('=');
    if (eq == std::string::npos || eq == 0 || eq == fragment.size() - 1) {
      THROW_EXCEPTION((routingLevelName(level) + std::string(": malformed rule '") + fragment +
                        "' (expected 'op[:dtype[@device]]=choice,choice;...')")
                           .c_str());
    }
    const std::string key = trim(fragment.substr(0, eq));
    const std::string choicesText = trim(fragment.substr(eq + 1));

    // key = op[:dtype][@device] -- device (if present) is the outermost
    // suffix; dtype (if present) is everything between an optional ':' and
    // the '@'.
    std::string opAndDtype = key;
    std::string device = "*";
    const size_t at = key.find('@');
    if (at != std::string::npos) {
      opAndDtype = trim(key.substr(0, at));
      device = trim(key.substr(at + 1));
      if (device.empty()) {
        THROW_EXCEPTION(
            (routingLevelName(level) + std::string(": malformed rule '") + fragment + "': empty device after '@'")
                .c_str());
      }
    }
    std::string op = opAndDtype;
    std::string dtype = "*";
    const size_t colon = opAndDtype.find(':');
    if (colon != std::string::npos) {
      op = trim(opAndDtype.substr(0, colon));
      dtype = trim(opAndDtype.substr(colon + 1));
      if (dtype.empty()) {
        THROW_EXCEPTION(
            (routingLevelName(level) + std::string(": malformed rule '") + fragment + "': empty dtype after ':'")
                .c_str());
      }
    }
    if (op.empty()) {
      THROW_EXCEPTION(
          (routingLevelName(level) + std::string(": malformed rule '") + fragment + "': empty op key").c_str());
    }

    // The op key (ADR-0167) is validated by the one function every level's lookup is built from
    // (kernelspec::routingIdentityKeys): a census identity -- "declarable/<name>" or
    // "legacy/<FAMILY>/<opNumber>" -- or a KernelSpec row name, at every level. A key that names
    // nothing this build can route, or that this level could only honor in part (at the eager level,
    // a legacy identity whose family has no helper hook on this artifact, or a row such an identity
    // lowers to: ops::platforms::eagerLegacyHelperHookExists), is a parse error like an unknown choice -- a rule
    // that names nothing would otherwise never match and silently do nothing. The rule is stored
    // under the canonical spelling the lookups use (an op's primary name, a row's own name).
    std::string canonicalOp;
    const std::string keyRejection =
        sd::kernelspec::routingKeyRejection(op, level == RoutingLevel::EAGER_HELPER, &canonicalOp);
    if (!keyRejection.empty()) {
      THROW_EXCEPTION(
          (routingLevelName(level) + std::string(": rule '") + fragment + "' " + keyRejection).c_str());
    }
    op = canonicalOp;

    std::vector<std::string> choices = splitTrim(choicesText, ',');
    if (choices.empty()) {
      THROW_EXCEPTION(
          (routingLevelName(level) + std::string(": malformed rule '") + fragment + "': no choices listed").c_str());
    }
    for (const std::string& choice : choices) {
      if (!isValidChoice(level, choice)) {
        THROW_EXCEPTION((routingLevelName(level) + std::string(": rule '") + fragment + "' names unknown choice '" +
                          choice + "'. Accepted: " + acceptedChoicesDescription(level))
                             .c_str());
      }
    }

    Rule rule;
    rule.op = op;
    rule.dtype = dtype;
    rule.device = device;
    rule.choices = std::move(choices);
    rule.text = fragment;
    parsed.push_back(std::move(rule));
  }

  std::lock_guard<std::mutex> lock(_mutex);
  _rules[static_cast<int>(level)] = std::move(parsed);
  _text[static_cast<int>(level)] = trimmed;
  _hasRules[static_cast<int>(level)].store(!_rules[static_cast<int>(level)].empty());
  _generation.fetch_add(1);
  reportLevelToEpoch(level, _text[static_cast<int>(level)]);
}

RoutingDecision RoutingPolicy::resolve(RoutingLevel level, const std::string& opKey, const std::string& dtypeToken,
                                        const std::string& device) const {
  std::lock_guard<std::mutex> lock(_mutex);
  const std::vector<Rule>& rules = _rules[static_cast<int>(level)];
  if (rules.empty()) return RoutingDecision{};

  // Most-specific-match order: op+dtype+device, op+dtype, op+device, op.
  const Rule* best = nullptr;
  int bestSpecificity = -1;
  for (const Rule& rule : rules) {
    if (rule.op != opKey) continue;
    const bool dtypeMatches = rule.dtype == "*" || rule.dtype == dtypeToken;
    const bool deviceMatches = rule.device == "*" || rule.device == device;
    if (!dtypeMatches || !deviceMatches) continue;
    const bool dtypeConcrete = rule.dtype != "*";
    const bool deviceConcrete = rule.device != "*";
    const int specificity = (dtypeConcrete ? 2 : 0) + (deviceConcrete ? 1 : 0);
    if (specificity > bestSpecificity) {
      bestSpecificity = specificity;
      best = &rule;
    }
  }
  if (best == nullptr) return RoutingDecision{};

  RoutingDecision decision;
  decision.hasRule = true;
  decision.choices = best->choices;
  decision.ruleText = best->text;
  return decision;
}

}  // namespace config
}  // namespace sd
