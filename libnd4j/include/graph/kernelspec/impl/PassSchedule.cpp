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

//
// PassSchedule.h's walk partition and its read rule. See the header.
//

#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/PassSchedule.h>

#include <algorithm>

namespace sd {
namespace kernelspec {

namespace {

void collectResultReads(const ExprGraph& graph, int base, std::vector<int>& out) {
  const std::vector<ExprNode>& nodes = graph.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    if ((node.op == ExprOp::INPUT || node.op == ExprOp::INPUT_SHIFTED) && node.index >= base) {
      out.push_back(node.index - base);
    } else if (node.op == ExprOp::BOUNDED_LOOP) {
      collectResultReads(graph.loopBody(static_cast<int32_t>(i)).body, base, out);
    }
  }
}

std::string passName(int pass) { return "pass " + std::to_string(pass); }

}  // namespace

int PassSchedule::walkCount(int passCount) const {
  return walks.empty() ? passCount : static_cast<int>(walks.size());
}

int PassSchedule::walkOf(int pass) const {
  if (walks.empty()) return pass;
  for (size_t w = 0; w < walks.size(); ++w) {
    if (std::find(walks[w].begin(), walks[w].end(), pass) != walks[w].end()) return static_cast<int>(w);
  }
  return -1;
}

std::vector<int> exprGraphResultReads(const ExprGraph& graph, int base) {
  std::vector<int> reads;
  collectResultReads(graph, base, reads);
  std::sort(reads.begin(), reads.end());
  reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
  return reads;
}

std::string validatePassSchedule(const PassSchedule& schedule, const std::vector<PassResultReads>& reads) {
  const int passCount = static_cast<int>(reads.size());
  if (!schedule.empty()) {
    std::vector<int> seen(static_cast<size_t>(passCount), 0);
    for (size_t w = 0; w < schedule.walks.size(); ++w) {
      const std::vector<int>& walk = schedule.walks[w];
      const std::string walkName = "walk " + std::to_string(w);
      if (walk.empty()) return "pass schedule: " + walkName + " folds no pass";
      for (size_t m = 0; m < walk.size(); ++m) {
        const int pass = walk[m];
        if (pass < 0 || pass >= passCount)
          return "pass schedule: " + walkName + " names " + passName(pass) + " of a " +
                 std::to_string(passCount) + "-pass program";
        if (m > 0 && walk[m - 1] >= pass)
          return "pass schedule: " + walkName + "'s passes are not ascending at " + passName(pass);
        if (seen[static_cast<size_t>(pass)]++ != 0)
          return "pass schedule: " + passName(pass) + " is folded in more than one walk";
      }
    }
    for (int pass = 0; pass < passCount; ++pass) {
      if (seen[static_cast<size_t>(pass)] == 0) return "pass schedule: " + passName(pass) + " is in no walk";
    }
  }
  for (int pass = 0; pass < passCount; ++pass) {
    const int walk = schedule.walkOf(pass);
    const PassResultReads& r = reads[static_cast<size_t>(pass)];
    for (int q : r.map) {
      if (q >= passCount)
        return "pass schedule: " + passName(pass) + "'s fold reads result " + std::to_string(q) + " of a " +
               std::to_string(passCount) + "-pass program";
      if (schedule.walkOf(q) >= walk)
        return "pass schedule: " + passName(pass) + "'s fold reads r_" + std::to_string(q) +
               ", which walk " + std::to_string(walk) + " has not finalized";
    }
    for (int q : r.finalize) {
      if (q >= passCount)
        return "pass schedule: " + passName(pass) + "'s finalize reads result " + std::to_string(q) + " of a " +
               std::to_string(passCount) + "-pass program";
      const int qWalk = schedule.walkOf(q);
      if (qWalk > walk || (qWalk == walk && q >= pass))
        return "pass schedule: " + passName(pass) + "'s finalize reads r_" + std::to_string(q) +
               ", which is not finalized before it";
    }
  }
  return "";
}

void reportPassSchedule(const std::string& member, int passCount, const PassSchedule& schedule) {
  if (!DSP_DIAG_ENABLED(COMPILE)) return;
  std::string groups;
  if (schedule.empty()) {
    groups = "one-per-walk";
  } else {
    for (const std::vector<int>& walk : schedule.walks) {
      groups += "{";
      for (size_t m = 0; m < walk.size(); ++m) groups += (m == 0 ? "" : ",") + std::to_string(walk[m]);
      groups += "}";
    }
  }
  DSP_DIAG(COMPILE, "PASS_SCHEDULE %s passes=%d walks=%d schedule=%s", member.c_str(), passCount,
           schedule.walkCount(passCount), groups.c_str());
}

}  // namespace kernelspec
}  // namespace sd
