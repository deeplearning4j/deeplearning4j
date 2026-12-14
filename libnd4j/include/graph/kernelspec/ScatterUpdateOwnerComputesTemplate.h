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
#ifndef LIBND4J_KERNELSPEC_SCATTERUPDATEOWNERCOMPUTESTEMPLATE_H
#define LIBND4J_KERNELSPEC_SCATTERUPDATEOWNERCOMPUTESTEMPLATE_H
#include <graph/kernelspec/ScatterUpdateTemplates.h>

#include <vector>

namespace sd {
namespace kernelspec {

// z at output position `position` (C order), in z's storage: the operand's
// element, or -- when the position's TAD is a group's target -- that seed
// folded with the group's entries in order, narrowed to storage after every
// entry. Groups name distinct TADs, so at most one SELECT mask holds.
//
// `Regions` is OrderTemplates.h's region concept; the program reads only
// TAKE, SELECT, WIDEN, NARROW and the two ExprGraphs scatterUpdateProgramOf
// built. It runs unchanged on a positional lane (one position) and on a
// whole-space lane (every position at once).
template <typename Regions>
typename Regions::Value emitScatterUpdateOwnerComputes(Regions& r, const ScatterUpdateProgram& p,
                                                        const typename Regions::Value& position) {
  using Value = typename Regions::Value;
  if (!p.supported()) THROW_EXCEPTION(p.reason.c_str());
  const auto& shape = r.shape;
  auto index = r.at(p.index, p.storage);
  std::vector<uint8_t> boolean;
  const auto at = index.mapAll(p.address, {position}, shape, boolean);
  Value result = index.take(r.input(p.data), at.at(0), shape, p.storage);
  if (!p.folds()) return result;
  auto value = r.at(p.compute, p.storage);
  if (p.looped) {
    auto table = r.at(p.index, p.shapeTableType);
    const auto chain = index.loop(p.entries, {result}, [&](const std::vector<Value>& carried, const Value& round) {
      const Value u = index.broadcast(round, shape);
      const Value tableAt = index.map(p.tablePos, {u}, shape);
      const Value rawTarget = table.take(r.input(p.shapeTableInput), tableAt, shape, p.shapeTableType);
      const Value targetTad =
          p.shapeTableType == p.index ? rawTarget : table.narrowFrom(rawTarget, p.index, p.shapeTableType);
      const auto step = index.mapAll(p.loopStep, {position, u, targetTad}, shape, boolean);
      const Value update = index.take(r.input(p.updates), step.at(0), shape, p.storage);
      Value next = update;
      if (p.opCode != 6) {
        const Value folded =
            value.map(p.fold, {value.widen(carried[0], p.storage), value.widen(update, p.storage)}, shape);
        next = value.narrow(folded, p.storage);
      }
      return std::vector<Value>{index.select(step.at(1), next, carried[0])};
    });
    return chain[0];
  }
  const size_t groups = p.groupEntries.size();
  size_t entry = 1 + groups;
  for (size_t group = 0; group < groups; ++group) {
    Value chain = result;
    for (int e = 0; e < p.groupEntries[group]; ++e) {
      const Value update = index.take(r.input(p.updates), at.at(entry++), shape, p.storage);
      if (p.opCode == 6) {
        chain = update;
        continue;
      }
      const Value folded =
          value.map(p.fold, {value.widen(chain, p.storage), value.widen(update, p.storage)}, shape);
      chain = value.narrow(folded, p.storage);
    }
    result = index.select(at.at(1 + group), chain, result);
  }
  return result;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SCATTERUPDATEOWNERCOMPUTESTEMPLATE_H
