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

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/EinsumContract.h>

#include <map>
#include <set>
#include <sstream>

namespace sd {
namespace kernelspec {

namespace {

std::string typeName(DataType type) { return DataTypeUtils::asString(type); }

// The STRING-only
// half of helpers/impl/einsum.cpp's takeIntraOperandDiagonal -- collapses a
// subscript's repeated labels (any pattern: "iij"->"ij", "bii"->"bi",
// "iii"->"i", "ijij"->"ij") into one occurrence per distinct label, in
// first-occurrence order, EXACTLY matching the reducedSub native's own
// typed diagonal pass (takeIntraOperandDiagonalTyped_) produces. This file
// never touches NDArray data -- it only classifies LABEL ROLES -- so this
// is a pure label-dedup, not a data-diagonal; every caller below applies it
// to a RAW operand subscript before that operand's labels are classified,
// so classifyPairwise (just below) never has to detect or decline a
// repeated label: the caller removed it at the source first.
std::string diagonalReducedSub(const std::string& sub) {
  std::string reduced;
  std::set<char> seen;
  for (char c : sub) {
    if (seen.count(c)) continue;
    seen.insert(c);
    reduced += c;
  }
  return reduced;
}

// Replicates helpers::einsumTwoInputs' own label classification + permA/permB
// construction (helpers/impl/einsum.cpp) EXACTLY -- same iteration order, same
// `classified`-guarded dedup, same std::string::find-based index lookup --
// so a lane consuming this contract can never diverge from native's own
// permute decision for the identical equation. `subA`/`subB`/`subOut` are
// this pairwise stage's own subscripts (the equation's own operand 0/1 for a
// two-operand equation; a chain stage's running intermediate + next operand
// for an N-operand chain -- see describeEinsumContract's chain loop below).
EinsumPairwiseRoles classifyPairwise(const std::string& subA, const std::string& subB, const std::string& subOut) {
  EinsumPairwiseRoles roles;
  roles.subA = subA;
  roles.subB = subB;
  roles.subOut = subOut;

  const std::set<char> aSet(subA.begin(), subA.end());
  const std::set<char> bSet(subB.begin(), subB.end());
  const std::set<char> outSet(subOut.begin(), subOut.end());

  std::set<char> classified;
  for (char c : subA) {
    if (classified.count(c)) continue;
    classified.insert(c);
    if (bSet.count(c) && outSet.count(c))
      roles.batchLabels.push_back(c);
    else if (bSet.count(c) && !outSet.count(c))
      roles.contractLabels.push_back(c);
    else if (!bSet.count(c) && outSet.count(c))
      roles.freeALabels.push_back(c);
  }
  for (char c : subB) {
    if (classified.count(c)) continue;
    classified.insert(c);
    if (!aSet.count(c) && outSet.count(c)) roles.freeBLabels.push_back(c);
  }

  // subA/subB arrive here already diagonal-reduced by every caller
  // (classifyEinsumEquation diagonal-reduces each raw operand subscript via
  // diagonalReducedSub before calling this function -- see its doc), so
  // every distinct label in subA/subB occurs exactly once by construction:
  // there is no longer a repeated-label hazard here to detect, because the
  // caller eliminated the repeat at its source rather than this function
  // discovering and declining it downstream. permA/permB below are always
  // exactly subA's/subB's own rank.
  for (char c : roles.batchLabels) roles.permA.push_back(static_cast<int>(subA.find(c)));
  for (char c : roles.freeALabels) roles.permA.push_back(static_cast<int>(subA.find(c)));
  for (char c : roles.contractLabels) roles.permA.push_back(static_cast<int>(subA.find(c)));

  for (char c : roles.batchLabels) roles.permB.push_back(static_cast<int>(subB.find(c)));
  for (char c : roles.contractLabels) roles.permB.push_back(static_cast<int>(subB.find(c)));
  for (char c : roles.freeBLabels) roles.permB.push_back(static_cast<int>(subB.find(c)));

  // native's own identity check (einsumTwoInputs): permA[i] == i for every i
  // -- note this also requires permA's length to equal subA's rank, which
  // the repeated-label guard above already established for the non-hazard
  // path (distinctA.size() == subA.size(), and batch+free+contract label
  // sets partition subA's distinct labels exactly once each).
  roles.permAIsIdentity = true;
  for (size_t i = 0; i < roles.permA.size(); ++i)
    if (roles.permA[i] != static_cast<int>(i)) {
      roles.permAIsIdentity = false;
      break;
    }
  roles.permBIsIdentity = true;
  for (size_t i = 0; i < roles.permB.size(); ++i)
    if (roles.permB[i] != static_cast<int>(i)) {
      roles.permBIsIdentity = false;
      break;
    }

  for (char c : roles.batchLabels) roles.resultLabels += c;
  for (char c : roles.freeALabels) roles.resultLabels += c;
  for (char c : roles.freeBLabels) roles.resultLabels += c;

  if (roles.resultLabels != subOut) {
    for (char c : subOut) roles.outputPermute.push_back(static_cast<int>(roles.resultLabels.find(c)));
  }

  return roles;
}

// Native's own N-operand "neededLabels"/intermediateSub pruning
// (helpers::einsum's N-input branch), replicated to compute the exact
// subscript each chain stage's intermediate carries -- required so each
// stage's classifyPairwise call sees the SAME subA/subB native would.
std::string intermediateSubAfter(const std::string& subA, const std::string& subB,
                                  const std::set<char>& neededLabels) {
  std::string result;
  std::set<char> seen;
  for (char c : subA) {
    if (neededLabels.count(c) && !seen.count(c)) {
      result += c;
      seen.insert(c);
    }
  }
  for (char c : subB) {
    if (neededLabels.count(c) && !seen.count(c)) {
      result += c;
      seen.insert(c);
    }
  }
  return result;
}

// Resolves ec.broadcastAxis/ec.ellipsisLabelExtent/
// ec.hasActiveBroadcast from the RESOLVED equation's ellipsis labels and
// (when supplied) each operand's real shape. `inputShapes`, when non-empty,
// must have exactly one entry per `equation.inputSubs` entry (that
// operand's own real per-axis extents, outer-to-inner). See
// EinsumContract.h's doc on `hasActiveBroadcast` for the conservative
// degrade rule this function implements when `inputShapes` is empty/
// mismatched: never claim "no broadcast" without real shapes to prove it.
void classifyEinsumBroadcast(const ops::helpers::EinsumEquation& equation,
                              const std::vector<std::vector<LongType>>& inputShapes, EinsumContract& ec) {
  ec.broadcastAxis.assign(equation.inputSubs.size(), {});
  for (size_t i = 0; i < equation.inputSubs.size(); ++i)
    ec.broadcastAxis[i].assign(equation.inputSubs[i].size(), false);

  if (equation.ellipsisLabels.empty()) return;  // no ellipsis at all: nothing can broadcast, ever.

  if (inputShapes.size() != equation.inputSubs.size()) {
    // Shape-blind (or caller-mismatched) probe: cannot prove broadcast is
    // absent, so conservatively assume it might be present rather than let
    // a lane take an unsafe GEMM fast path. The authoritative call site for
    // the same equation always supplies real shapes and gets a precise
    // answer instead.
    ec.hasActiveBroadcast = true;
    return;
  }

  // Real max extent per label -- also surfaces the per-label extent a
  // CONTRACTED ellipsis label needs (it has no output axis to read its
  // extent from otherwise).
  std::map<char, LongType> labelExtent;
  for (size_t i = 0; i < equation.inputSubs.size(); ++i) {
    const std::string& sub = equation.inputSubs[i];
    const std::vector<LongType>& shape = inputShapes[i];
    if (shape.size() != sub.size()) continue;  // let downstream shape validation report the real mismatch.
    for (size_t d = 0; d < sub.size(); ++d) {
      const char label = sub[d];
      const LongType extent = shape[d];
      auto it = labelExtent.find(label);
      if (it == labelExtent.end())
        labelExtent.emplace(label, extent);
      else if (extent > it->second)
        it->second = extent;
    }
  }
  for (char label : equation.ellipsisLabels) {
    auto it = labelExtent.find(label);
    if (it != labelExtent.end()) ec.ellipsisLabelExtent[label] = it->second;
  }

  // Mark every axis whose own extent is 1 while its label's resolved (max)
  // extent is >1 -- numpy/ONNX size-1-vs-N broadcast.
  for (size_t i = 0; i < equation.inputSubs.size(); ++i) {
    const std::string& sub = equation.inputSubs[i];
    const std::vector<LongType>& shape = inputShapes[i];
    if (shape.size() != sub.size()) continue;
    for (size_t d = 0; d < sub.size(); ++d) {
      const char label = sub[d];
      if (!equation.ellipsisLabels.count(label)) continue;
      const LongType maxExtent = labelExtent.at(label);
      if (shape[d] == 1 && maxExtent > 1) {
        ec.broadcastAxis[i][d] = true;
        ec.hasActiveBroadcast = true;
      }
    }
  }
}

// Equation+dtype-only classification core (ADR-0141: lowering is
// derived from the KernelSpec, never redeclared per backend). EVERY entry point into this Contract --
// whether it has a slot descriptor (the central dispatcher's describeEinsumContract)
// or only a raw, already-RESOLVED equation + operand dtypes (a carrier
// op's attributes) -- goes through this ONE function, so no lane maintains
// its own, independently-diverging copy of the kind/role decision. `opName` is used only for `reason` text. `inputShapes`, when
// non-empty, is this equation's real per-operand shapes (one entry per
// `equation.inputSubs` entry) -- see classifyEinsumBroadcast's doc for how
// an empty/mismatched `inputShapes` degrades conservatively instead of
// incorrectly.
void classifyEinsumEquation(const std::string& opName, const ops::helpers::EinsumEquation& equation,
                            const std::vector<DataType>& inputTypes,
                            const std::vector<std::vector<LongType>>& inputShapes, EinsumContract& ec) {
  ec.equation = equation;
  const int numOperands = static_cast<int>(equation.inputSubs.size());

  // By the time an
  // equation reaches this shared core, any ellipsis MUST already be
  // RESOLVED (helpers::resolveEinsumEquation) into fresh, ordinary labels --
  // both describeEinsumContract overloads below guarantee this (the
  // SlotDescriptor overload resolves it itself using real operand ranks; the
  // EinsumEquation overload requires its own caller to have already
  // resolved it, documented on that overload in EinsumContract.h). A stray
  // '.' here always means a caller skipped resolution -- a programming
  // error this asserts on (THROW_EXCEPTION, not a declined `reason`) rather
  // than silently misclassifying each '.' as an ordinary one-off label,
  // which is the native correctness hazard this contract used to reproduce
  // by declining every ellipsis equation outright instead of resolving it.
  for (const std::string& sub : equation.inputSubs) {
    if (sub.find('.') != std::string::npos) {
      THROW_EXCEPTION(
          (opName + " equation reached classification with an unresolved ellipsis ('" + sub +
           "') -- the caller must resolve it via helpers::resolveEinsumEquation first")
              .c_str());
    }
  }
  if (equation.outputSub.find('.') != std::string::npos) {
    THROW_EXCEPTION(
        (opName + " equation's output subscript ('" + equation.outputSub +
         "') reached classification with an unresolved ellipsis -- the caller must resolve it via "
         "helpers::resolveEinsumEquation first")
            .c_str());
  }

  classifyEinsumBroadcast(equation, inputShapes, ec);

  // Native's own dtype gate (einsum.cpp DECLARE_TYPES): ALL_FLOATS | ALL_INTS
  // on both operands and output. This contract is never asked to admit a
  // dtype native itself rejects.
  for (DataType t : inputTypes) {
    if (!DataTypeUtils::isR(t) && !DataTypeUtils::isZ(t)) {
      ec.reason = opName + " operand dtype " + typeName(t) + " is outside native's ALL_FLOATS|ALL_INTS mask";
      return;
    }
  }

  if (numOperands == 1) {
    const std::string& sub = equation.inputSubs[0];
    const std::string reducedSub = diagonalReducedSub(sub);

    // Standard einsum semantics never define a repeated OUTPUT label (that
    // would require scattering into a diagonal, which no native branch
    // implements) -- a genuine equation-shape mismatch, not a hazard this
    // contract declines.
    std::set<char> seenOut;
    for (char c : equation.outputSub) {
      if (seenOut.count(c)) {
        ec.reason = opName + " output subscript '" + equation.outputSub + "' repeats label '" +
                    std::string(1, c) + "'";
        return;
      }
      seenOut.insert(c);
    }

    // einsumSingleInput now ALWAYS takes the
    // intra-operand diagonal first (helpers/impl/einsum.cpp's
    // takeIntraOperandDiagonal, typed through the operand's own storage
    // dtype via takeIntraOperandDiagonalTyped_ -- never a `double`
    // round-trip, so INT64/UINT64 stay exact above 2^53), for ANY repeat
    // pattern ("ii->", "ii->i", "iij->j", "bii->bi", "iii->", "ijij->ij",
    // or no repeat at all), THEN sums the axes absent from the output and
    // permutes the rest into the output's label order. One native code
    // path, one contract kind -- no rank-2-only gate, no double-accumulator
    // hazard to document.
    ec.kind = EinsumKind::SINGLE_REDUCE_PERMUTE;
    for (char c : equation.outputSub) {
      if (reducedSub.find(c) == std::string::npos) {
        ec.reason = opName + " output label '" + std::string(1, c) + "' does not appear in the sole operand";
        return;
      }
    }
    return;
  }

  if (numOperands == 2) {
    ec.kind = EinsumKind::TWO_OPERAND_CONTRACTION;
    // Diagonal-reduce each raw operand's subscript
    // BEFORE pairwise role classification, so classifyPairwise never has to
    // detect (or decline) a repeated label inside one operand -- it simply
    // never sees one, mirroring native's own einsumTwoInputs, which now
    // takes each operand's intra-operand diagonal first too.
    ec.twoOperand = classifyPairwise(diagonalReducedSub(equation.inputSubs[0]),
                                      diagonalReducedSub(equation.inputSubs[1]), equation.outputSub);
    return;
  }

  // N-operand (>2): native's own exact pairwise left-to-right chain
  // (helpers::einsum's N-input branch), replicated stage-for-stage. Every
  // stage's own diagonal-reduce step applies uniformly to stageA
  // and stageB: a fresh raw operand subscript (operand 0 of stage 0, and
  // operand i+1 of every stage i) gets reduced for the first time here; a
  // running intermediate (stageA for stage > 0) is already distinct-label
  // by construction (intermediateSubAfter only ever adds a label once), so
  // diagonalReducedSub is a harmless no-op on it.
  ec.kind = EinsumKind::N_OPERAND_CHAIN;
  for (size_t stage = 0; stage + 1 < equation.inputSubs.size(); ++stage) {
    std::string stageA =
        diagonalReducedSub(stage == 0 ? equation.inputSubs[0] : ec.chainIntermediateSubs.back());
    std::string stageB = diagonalReducedSub(equation.inputSubs[stage + 1]);
    const bool isLastStage = (stage + 2 == equation.inputSubs.size());
    std::string stageOut;
    if (isLastStage) {
      stageOut = equation.outputSub;
    } else {
      std::set<char> neededLabels(equation.outputSub.begin(), equation.outputSub.end());
      for (size_t k = stage + 2; k < equation.inputSubs.size(); ++k)
        for (char c : equation.inputSubs[k]) neededLabels.insert(c);
      stageOut = intermediateSubAfter(stageA, stageB, neededLabels);
    }
    EinsumPairwiseRoles roles = classifyPairwise(stageA, stageB, stageOut);
    ec.chainStages.push_back(roles);
    if (!isLastStage) ec.chainIntermediateSubs.push_back(stageOut);
  }
}

}  // namespace

EinsumContract describeEinsumContract(const SlotDescriptor& slot, const std::vector<DataType>& inputTypes,
                                      DataType outputType) {
  EinsumContract ec;
  ec.row = slotRow(slot);
  if (ec.row == nullptr || !ec.row->einsumContraction) {
    ec.reason = "the op has no einsum row";
    return ec;
  }
  const KernelSpec& row = *ec.row;

  if (slot.sArgs.empty()) {
    ec.reason = row.name + " carries no equation string argument";
    return ec;
  }
  const std::string equationText = slot.sArgs[0];

  // Each operand's real shape, from the descriptor: the ranks resolve an
  // ellipsis, and the extents decide broadcast.
  std::vector<std::vector<LongType>> inputShapes;
  inputShapes.reserve(slot.inputs.size());
  for (const SlotOperand& operand : slot.inputs) inputShapes.push_back(operand.shape);

  // Resolve ellipsis ("...") instead of declining it. Resolution needs each
  // operand's real RANK. When the equation has no ellipsis at all, an
  // ordinary parse is already the resolved form (resolveEinsumEquation is a
  // strict superset of parseEinsumEquation for that case), so no rank is
  // needed either way.
  ops::helpers::EinsumEquation equation;
  const bool hasEllipsis = equationText.find('.') != std::string::npos;
  if (!hasEllipsis) {
    equation = ops::helpers::parseEinsumEquation(equationText);
  } else {
    std::vector<int> operandRanks(inputShapes.size());
    for (size_t i = 0; i < inputShapes.size(); ++i) operandRanks[i] = static_cast<int>(inputShapes[i].size());
    equation = ops::helpers::resolveEinsumEquation(equationText, operandRanks);
  }

  const int numInputs = static_cast<int>(slot.inputs.size());
  const int numOperands = static_cast<int>(equation.inputSubs.size());
  if (numOperands != numInputs || numOperands != static_cast<int>(inputTypes.size())) {
    ec.reason = row.name + " equation names " + std::to_string(numOperands) + " operand(s), the slot wires " +
                std::to_string(numInputs);
    return ec;
  }
  if (slot.outputs.size() != 1) {
    ec.reason = row.name + " produces exactly one output, the slot wires " + std::to_string(slot.outputs.size());
    return ec;
  }
  if (numOperands == 0) {
    ec.reason = row.name + " needs at least one operand";
    return ec;
  }
  classifyEinsumEquation(row.name, equation, inputTypes, inputShapes, ec);
  return ec;
}

EinsumContract describeEinsumContract(const ops::helpers::EinsumEquation& equation,
                                      const std::vector<DataType>& inputTypes, DataType outputType,
                                      const std::string& opName,
                                      const std::vector<std::vector<LongType>>& inputShapes) {
  EinsumContract ec;
  const int numOperands = static_cast<int>(equation.inputSubs.size());
  if (numOperands == 0) {
    ec.reason = opName + " needs at least one operand";
    return ec;
  }
  if (numOperands != static_cast<int>(inputTypes.size())) {
    ec.reason = opName + " equation names " + std::to_string(numOperands) + " operand(s), " +
                std::to_string(inputTypes.size()) + " dtype(s) were given";
    return ec;
  }
  classifyEinsumEquation(opName, equation, inputTypes, inputShapes, ec);
  return ec;
}

}  // namespace kernelspec
}  // namespace sd
