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

#include <graph/kernelspec/ApproximateLeaves.h>
#include <graph/kernelspec/NumericsPermission.h>

#include <algorithm>
#include <exception>

namespace sd {
namespace kernelspec {

// TranscendentalUlpBounds.h repeats NumericsPermission.h's two not-significant thresholds only to keep
// Environment.h out of every lane table. The declaration and the policy are one number.
static_assert(kTranscendentalUlpWide == kNotSignificantUlpWide,
              "TranscendentalUlpBounds.h's wide ULP is NumericsPermission.h's kNotSignificantUlpWide");
static_assert(kTranscendentalUlpNarrow == kNotSignificantUlpNarrow,
              "TranscendentalUlpBounds.h's narrow ULP is NumericsPermission.h's kNotSignificantUlpNarrow");

namespace {

// `op`'s translation on `lane`; NOT_TRANSLATED when the lane's accessor throws for it, the under-counting
// default (a row can only stay on the strict path, never be admitted a bound it should not have).
PrimitiveTranslation translationOf(const RegisteredLaneTables& lane, ExprOp op) {
  try {
    return lane.exprPrimitive(lane.accessor, op);
  } catch (const std::exception&) {
    return PrimitiveTranslation::NOT_TRANSLATED;
  }
}

// Whether `lane` takes `op` from its target's own library under `evaluator`: the evaluator evaluates it, and, where
// `evaluator` is the lane's registered one, the lane's declared per-function subset includes it
// (LaneTableTraits::evaluatesTranscendental). A lane whose traits cannot be read takes nothing, the under-counting
// default laneTranscendentalEvaluator also keeps.
bool laneEvaluates(const RegisteredLaneTables& lane, TranscendentalEvaluator evaluator, ExprOp op) {
  if (!transcendentalEvaluates(evaluator, op)) return false;
  if (lane.traits == nullptr) return false;
  try {
    const LaneTableTraits traits = lane.traits(lane.accessor);
    return traits.transcendentalEvaluator != evaluator || traits.evaluatesTranscendental(op);
  } catch (const std::exception&) {
    return false;
  }
}

// Adds to `reached` every distinct op that `lane` translates and `evaluator` evaluates with its own primitive and
// that the shared composition of `op` reaches, expanding through the compositions the lane itself composes. The
// probe is the one a lane's own reach computation builds (ExprLaneTable::laneReachOf): the composition applied
// to two input leaves at the compute width.
void collectVendorReach(const RegisteredLaneTables& lane, TranscendentalEvaluator evaluator, ExprOp op, int width,
                        std::vector<ExprOp>& visited, std::vector<ExprOp>& reached) {
  if (std::find(visited.begin(), visited.end(), op) != visited.end()) return;
  visited.push_back(op);
  const ExprComposition composition = exprComposition(op);
  if (composition == nullptr) return;
  ExprGraph probe;
  composition(probe, probe.input(0), probe.input(1), width);
  for (const ExprNode& node : probe.nodes()) {
    const PrimitiveTranslation translation = translationOf(lane, node.op);
    if (translation == PrimitiveTranslation::TRANSLATED) {
      if (laneEvaluates(lane, evaluator, node.op) &&
          std::find(reached.begin(), reached.end(), node.op) == reached.end())
        reached.push_back(node.op);
    } else if (translation == PrimitiveTranslation::COMPOSED) {
      collectVendorReach(lane, evaluator, node.op, width, visited, reached);
    }
  }
}

// The declared bound (exprCompositionApproximateUlpBound) of every distinct composition that the shared
// composition of `op` reaches BELOW `op` itself, expanding through the compositions `lane` composes: the walk and
// the probe collectVendorReach uses. A composed ASINH over a composed LOG1P carries LOG1P's own declared rounding
// whatever evaluates the LOG underneath; `op`'s own bound is the caller's to count. Each distinct composition
// counts once, as each distinct vendor primitive does in collectVendorReach.
double composedBoundBelow(const RegisteredLaneTables& lane, ExprOp op, int width, std::vector<ExprOp>& visited) {
  if (std::find(visited.begin(), visited.end(), op) != visited.end()) return 0.0;
  const bool root = visited.empty();
  visited.push_back(op);
  const ExprComposition composition = exprComposition(op);
  if (composition == nullptr) return 0.0;
  double bound = root ? 0.0 : exprCompositionApproximateUlpBound(op);
  ExprGraph probe;
  composition(probe, probe.input(0), probe.input(1), width);
  for (const ExprNode& node : probe.nodes()) {
    if (translationOf(lane, node.op) == PrimitiveTranslation::COMPOSED)
      bound += composedBoundBelow(lane, node.op, width, visited);
  }
  return bound;
}

}  // namespace

TranscendentalEvaluator laneTranscendentalEvaluator(const RegisteredLaneTables& lane) {
  if (lane.traits == nullptr) return TranscendentalEvaluator::EXACT;
  try {
    return lane.traits(lane.accessor).transcendentalEvaluator;
  } catch (const std::exception&) {
    return TranscendentalEvaluator::EXACT;
  }
}

std::vector<ApproximateLeaf> declaredVendorLeaves(const ExprGraph& graph, const RegisteredLaneTables& lane,
                                                  TranscendentalEvaluator evaluator, DataType outputType) {
  std::vector<ApproximateLeaf> leaves;
  if (graph.empty() || lane.exprPrimitive == nullptr) return leaves;
  if (evaluator == TranscendentalEvaluator::EXACT || !transcendentalEvaluatorHasRowBound(evaluator)) return leaves;
  // A narrow output computes in FLOAT32, so only a FLOAT64 output walks the 64-bit compositions.
  const int width = outputType == DataType::DOUBLE ? 64 : 32;
  const std::vector<ExprNode>& nodes = graph.nodes();
  for (size_t idx = 0; idx < nodes.size(); ++idx) {
    const ExprOp op = nodes[idx].op;
    double bound = 0.0;
    bool viaComposition = false;
    const PrimitiveTranslation translation = translationOf(lane, op);
    if (translation == PrimitiveTranslation::TRANSLATED) {
      if (laneEvaluates(lane, evaluator, op)) bound = declaredTranscendentalUlp(evaluator, op, outputType).ulp;
    } else if (translation == PrimitiveTranslation::COMPOSED) {
      std::vector<ExprOp> visited;
      std::vector<ExprOp> reached;
      collectVendorReach(lane, evaluator, op, width, visited, reached);
      for (const ExprOp primitive : reached) bound += declaredTranscendentalUlp(evaluator, primitive, outputType).ulp;
      viaComposition = bound > 0.0;
    }
    if (bound <= 0.0) continue;
    ApproximateLeaf leaf;
    leaf.node = static_cast<int32_t>(idx);
    leaf.op = op;
    leaf.ulpBound = bound;
    leaf.vendorUlpBound = bound;
    leaf.vendorViaComposition = viaComposition;
    leaves.push_back(leaf);
  }
  return leaves;
}

std::vector<ApproximateLeaf> declaredApproximateLeaves(const ExprGraph& graph, const RegisteredLaneTables* lane,
                                                       DataType outputType) {
  std::vector<ApproximateLeaf> leaves = declaredApproximateLeaves(graph, lane);
  if (lane == nullptr) return leaves;
  for (const ApproximateLeaf& share :
       declaredVendorLeaves(graph, *lane, laneTranscendentalEvaluator(*lane), outputType)) {
    auto same = std::find_if(leaves.begin(), leaves.end(),
                             [&share](const ApproximateLeaf& leaf) { return leaf.node == share.node; });
    if (same == leaves.end()) {
      leaves.push_back(share);
      continue;
    }
    same->ulpBound += share.vendorUlpBound;
    same->vendorUlpBound = share.vendorUlpBound;
    same->vendorViaComposition = share.vendorViaComposition;
  }
  std::sort(leaves.begin(), leaves.end(),
            [](const ApproximateLeaf& a, const ApproximateLeaf& b) { return a.node < b.node; });
  return leaves;
}

std::vector<ApproximateLeaf> declaredApproximateLeaves(const ExprGraph& graph, const RegisteredLaneTables* lane) {
  std::vector<ApproximateLeaf> leaves;
  if (graph.empty()) return leaves;
  if (lane != nullptr && lane->exprPrimitive == nullptr) return leaves;
  const std::vector<ExprNode>& nodes = graph.nodes();
  for (size_t idx = 0; idx < nodes.size(); ++idx) {
    double bound = exprCompositionApproximateUlpBound(nodes[idx].op);
    if (lane != nullptr) {
      if (translationOf(*lane, nodes[idx].op) != PrimitiveTranslation::COMPOSED) continue;
      // A composed node also carries every composition the lane expands below it (composedBoundBelow): ASINH
      // declares 0 of its own and composes over a LOG1P that declares 1. This overload is dtype-free, so it takes
      // the wider of the two compute widths' expansions. The DELEGATE reading (lane == nullptr) composes nothing
      // and keeps the node's own bound.
      std::vector<ExprOp> visited32;
      std::vector<ExprOp> visited64;
      bound += std::max(composedBoundBelow(*lane, nodes[idx].op, 32, visited32),
                        composedBoundBelow(*lane, nodes[idx].op, 64, visited64));
    }
    if (bound == 0.0) continue;
    ApproximateLeaf leaf;
    leaf.node = static_cast<int32_t>(idx);
    leaf.op = nodes[idx].op;
    leaf.ulpBound = bound;
    leaves.push_back(leaf);
  }
  return leaves;
}

}  // namespace kernelspec
}  // namespace sd
