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
// One schedule for every multi-pass program (ADR-0141, "One walk, several
// folds"): which of a program's ReducePasses fold the row in the same walk.
//
// A program's passes stay what they are -- each keeps its own monoid, start,
// map, extras, mapMaterialized flag and finalize, and its result keeps its
// pass index, so every epilogue, parameter-gradient term and any subsequent pass reads
// r_q exactly where it reads it today. The schedule only decides how many
// times the row is read: the passes of one walk are folded side by side, each
// slot in exactly the element order it has alone (same ReduceOrder, same
// lane/group/chunk association), so a grouped program is bit-identical to the
// same program run one pass per walk.
//
// Embedded by every carrier that holds a std::vector<ReducePass> (NormProgram,
// LossReductionProgram, ReduceProgram, MatmulProgram), and consumed by the
// shared streamed-pass template, never by a program type. This header knows
// nothing of ReducePass, so the carriers can include it without a cycle: a
// carrier's passes reach the validator through passResultReadsOf, a template
// over any type with ReducePass's map / extras[e].map / finalize members.
//
// The rule validatePassSchedule enforces, with walkOf(p) the walk pass p
// folds in:
//  - the walks partition the passes 0 .. P - 1: every pass in exactly one
//    walk, no empty walk, each walk's members ascending;
//  - a pass's fold maps (its own and its extras') read r_q only when
//    walkOf(q) < walkOf(p): a value is broadcast into a fold only after the
//    walk that finalized it has finished;
//  - a pass's finalize reads r_q only when q finalized before it: an earlier
//    walk, or the same walk and q < p (one walk's finalizes run in ascending
//    pass order).
// An empty schedule is one pass per walk in pass order -- walkOf(p) == p,
// today's emission -- and is checked by the same rule (a read of r_q needs
// q < p). A refusal is a stated reason, never a silent split into more walks.
//
// Result-read conventions (ReduceContract.h, ReducePass): a fold map reads
// INPUT(S + q) = r_q over S streams; a finalize reads INPUT(2 + E + q) = r_q
// with E = that pass's extras.size().
//

#ifndef LIBND4J_KERNELSPEC_PASSSCHEDULE_H
#define LIBND4J_KERNELSPEC_PASSSCHEDULE_H

#include <graph/kernelspec/KernelExpr.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

struct PassSchedule {
  // Pass indices per walk, in walk order. Empty: one pass per walk.
  std::vector<std::vector<int>> walks;

  bool empty() const { return walks.empty(); }
  // The number of times a program of `passCount` passes reads its row.
  int walkCount(int passCount) const;
  // The walk pass `pass` folds in: `pass` itself when empty, -1 when a
  // non-empty schedule does not hold it.
  int walkOf(int pass) const;
};

// The earlier results one pass reads, as pass indices, ascending and distinct.
struct PassResultReads {
  std::vector<int> map;       // read by its fold map or any extra's map
  std::vector<int> finalize;  // read by its finalize
};

// Every INPUT / INPUT_SHIFTED ordinal >= base that `graph` references (its
// BOUNDED_LOOP bodies included), less base, ascending and distinct.
std::vector<int> exprGraphResultReads(const ExprGraph& graph, int base);

// Empty when `schedule` is valid for passes whose result reads are `reads`
// (one entry per pass), otherwise the first violation of the rule above.
std::string validatePassSchedule(const PassSchedule& schedule, const std::vector<PassResultReads>& reads);

// The result reads of a ReducePass-shaped pass list folding `streams` streams.
template <typename Pass>
std::vector<PassResultReads> passResultReadsOf(const std::vector<Pass>& passes, int streams) {
  std::vector<PassResultReads> reads;
  reads.reserve(passes.size());
  for (const Pass& pass : passes) {
    PassResultReads r;
    r.map = exprGraphResultReads(pass.map, streams);
    for (const auto& extra : pass.extras) {
      for (int q : exprGraphResultReads(extra.map, streams)) r.map.push_back(q);
    }
    r.finalize = exprGraphResultReads(pass.finalize, 2 + static_cast<int>(pass.extras.size()));
    reads.push_back(std::move(r));
  }
  return reads;
}

template <typename Pass>
std::string validatePassSchedule(const PassSchedule& schedule, const std::vector<Pass>& passes, int streams) {
  return validatePassSchedule(schedule, passResultReadsOf(passes, streams));
}

// The DSP_DIAG(COMPILE) walk-count line of one emitted multi-pass program:
// "PASS_SCHEDULE <member> passes=P walks=W schedule=<groups>". Tests read it
// to assert the walk count a schedule promises is the one emitted.
void reportPassSchedule(const std::string& member, int passCount, const PassSchedule& schedule);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_PASSSCHEDULE_H
