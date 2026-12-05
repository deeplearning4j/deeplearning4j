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

#include <ops/declarable/helpers/einsum_shape.h>
#include <system/op_boilerplate.h>

#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// ==================== Ellipsis resolution (numpy/ONNX einsum semantics) ====================
//
// The single canonical
// ellipsis decode -- see einsum_shape.h's doc on this function for the full
// semantics (right-aligned broadcast dims, fresh synthesized labels, implicit-
// output ordering, '.' validation). Defined out-of-line in its own translation
// unit (rather than SD_INLINE in the header, or beside the native einsum in
// einsum.cpp) because it is equation-text metadata only: native's own
// einsumOutputShape/einsum() and every lane's kernelspec::EinsumContract
// decode (CPU-MLIR, Vulkan, NVRTC/PTX, Triton) call it, so every chip --
// including Vulkan, which links no native einsum math -- links this file.
EinsumEquation resolveEinsumEquation(const std::string& equation, const std::vector<int>& operandRanks) {
  std::string normalized;
  for (char c : equation)
    if (c != ' ') normalized += c;

  const auto arrowPos = normalized.find("->");
  std::string inputPart;
  std::string explicitOutput;
  bool hasExplicitOutput = false;
  if (arrowPos != std::string::npos) {
    inputPart = normalized.substr(0, arrowPos);
    explicitOutput = normalized.substr(arrowPos + 2);
    hasExplicitOutput = true;
  } else {
    inputPart = normalized;
  }

  std::vector<std::string> rawInputSubs;
  {
    std::istringstream stream(inputPart);
    std::string token;
    while (std::getline(stream, token, ',')) rawInputSubs.push_back(token);
  }

  if (rawInputSubs.size() != operandRanks.size()) {
    THROW_EXCEPTION("EINSUM: equation input count does not match number of operand ranks provided");
  }

  // A '.' that is not part of exactly one complete "..." token in its own
  // subscript is always a typo native must reject -- never silently treated
  // as an ordinary one-off label (that would silently compute the WRONG
  // result instead of throwing whenever the dot count happens to match some
  // operand's rank).
  auto validateDots = [](const std::string& sub, const char* what) {
    const size_t firstDot = sub.find('.');
    if (firstDot == std::string::npos) return;
    if (sub.compare(firstDot, 3, "...") != 0) {
      THROW_EXCEPTION((std::string("EINSUM: ") + what + " '" + sub +
                        "' has a '.' that is not part of a complete \"...\" ellipsis")
                           .c_str());
    }
    if (sub.find('.', firstDot + 3) != std::string::npos) {
      THROW_EXCEPTION((std::string("EINSUM: ") + what + " '" + sub + "' has more than one ellipsis").c_str());
    }
  };
  for (const auto& sub : rawInputSubs) validateDots(sub, "input subscript");
  if (hasExplicitOutput) validateDots(explicitOutput, "output subscript");

  std::vector<bool> hasEllipsis(rawInputSubs.size(), false);
  std::vector<size_t> ellipsisPos(rawInputSubs.size(), std::string::npos);
  std::vector<int> ellipsisRank(rawInputSubs.size(), 0);
  int maxEllipsisRank = 0;
  bool anyEllipsis = false;
  for (size_t i = 0; i < rawInputSubs.size(); i++) {
    const size_t pos = rawInputSubs[i].find("...");
    if (pos == std::string::npos) continue;
    hasEllipsis[i] = true;
    anyEllipsis = true;
    ellipsisPos[i] = pos;
    const int explicitLabels = static_cast<int>(rawInputSubs[i].size()) - 3;
    const int thisEllipsisRank = operandRanks[i] - explicitLabels;
    if (thisEllipsisRank < 0) {
      THROW_EXCEPTION("EINSUM: operand rank is smaller than its equation's explicit (non-ellipsis) label count");
    }
    ellipsisRank[i] = thisEllipsisRank;
    if (thisEllipsisRank > maxEllipsisRank) maxEllipsisRank = thisEllipsisRank;
  }

  if (!anyEllipsis) {
    // No operand uses ellipsis: identical to parseEinsumEquation's own
    // behavior (this function is a drop-in superset of it).
    return parseEinsumEquation(equation);
  }

  // Fresh labels standing in for the ellipsis dims: characters that appear
  // NOWHERE in the original equation text, so they can never collide with a
  // real user label. Lowercase, then uppercase, deterministic order -- the
  // RESOLVED equation (with these spliced in) is embedded verbatim into every
  // lane's generated MLIR/Triton/PTX source text, so the choice must be
  // printable and stable.
  std::set<char> used;
  for (char c : normalized) {
    if (c != '.' && c != ',' && c != '-' && c != '>') used.insert(c);
  }
  std::vector<char> freshLabels;
  static const char* kLabelPools[2] = {"abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"};
  for (const char* pool : kLabelPools) {
    for (const char* p = pool; *p != '\0'; ++p) {
      if (static_cast<int>(freshLabels.size()) >= maxEllipsisRank) break;
      if (used.find(*p) == used.end()) freshLabels.push_back(*p);
    }
    if (static_cast<int>(freshLabels.size()) >= maxEllipsisRank) break;
  }
  if (static_cast<int>(freshLabels.size()) < maxEllipsisRank) {
    THROW_EXCEPTION(
        "EINSUM: ran out of unused label characters to expand \"...\" (equation uses too many distinct labels)");
  }

  EinsumEquation resolved;
  resolved.inputSubs.resize(rawInputSubs.size());
  for (size_t i = 0; i < rawInputSubs.size(); i++) {
    if (!hasEllipsis[i]) {
      resolved.inputSubs[i] = rawInputSubs[i];
      continue;
    }
    // Right-align: this operand's ellipsis gets the TRAILING ellipsisRank[i]
    // entries of freshLabels (numpy/ONNX right-alignment -- an operand whose
    // ellipsis stands for fewer dims than the broadcast rank is implicitly
    // padded with leading size-1 dims, so it shares the rightmost fresh
    // labels with wider operands, not the leftmost).
    const std::string ellipsisLabelsForOperand(freshLabels.begin() + (maxEllipsisRank - ellipsisRank[i]),
                                                freshLabels.end());
    const std::string& raw = rawInputSubs[i];
    resolved.inputSubs[i] = raw.substr(0, ellipsisPos[i]) + ellipsisLabelsForOperand + raw.substr(ellipsisPos[i] + 3);
  }
  resolved.ellipsisLabels.insert(freshLabels.begin(), freshLabels.end());

  if (hasExplicitOutput) {
    const size_t outPos = explicitOutput.find("...");
    if (outPos == std::string::npos) {
      resolved.outputSub = explicitOutput;
    } else {
      // The output's own ellipsis always carries the FULL broadcast rank --
      // there is no "operand rank" to shrink it against.
      const std::string allEllipsisLabels(freshLabels.begin(), freshLabels.end());
      resolved.outputSub = explicitOutput.substr(0, outPos) + allEllipsisLabels + explicitOutput.substr(outPos + 3);
    }
    resolved.hasExplicitOutput = true;
  } else {
    // Implicit-output rule (numpy): ellipsis dims first, in their canonical
    // right-aligned broadcast order, then every singleton (appears-exactly-
    // once-overall) EXPLICIT label, sorted -- parseEinsumEquation's own rule,
    // restricted to non-ellipsis labels.
    std::map<char, int> labelCounts;
    for (const auto& sub : resolved.inputSubs)
      for (char c : sub) ++labelCounts[c];
    for (char c : freshLabels) labelCounts.erase(c);
    resolved.outputSub.assign(freshLabels.begin(), freshLabels.end());
    for (const auto& entry : labelCounts) {
      if (entry.second == 1) resolved.outputSub += entry.first;
    }
    resolved.hasExplicitOutput = true;
  }

  return resolved;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
