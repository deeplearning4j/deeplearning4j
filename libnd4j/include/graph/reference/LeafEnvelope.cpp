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
#include <array/NDArray.h>
#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/ApproximateLeaves.h>
#include <graph/kernelspec/DenseRecurrenceContract.h>
#include <graph/kernelspec/EmissionIdentity.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/LossReductionContract.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/RecurrentScanContract.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/reference/LeafDisplacement.h>
#include <graph/reference/LeafEnvelope.h>
#include <graph/reference/ReferenceLaneHarness.h>
#include <ops/declarable/OpTraits.h>
#include <system/common.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {
namespace reference {

namespace {

const char* const kDeclinePrefix = "ENVELOPE_DECLINES:";

// The decline result, reported through the DSP diagnostics VERIFY category.
std::string decline(const KernelSpec* row, const char* laneEngine, int outputIndex, const std::string& reason) {
  DSP_DIAG(VERIFY, "LEAF_ENVELOPE declines: row=%s lane=%s output=%d reason=%s",
           row != nullptr ? row->name.c_str() : "<none>", laneEngine != nullptr ? laneEngine : "<delegate>",
           outputIndex, reason.c_str());
  return std::string(kDeclinePrefix) + reason;
}

// Empty when output `outputIndex` of `row` is a pure per-element function of the
// operands: a map over the index space, no read of a neighbouring element, no
// sum over the axes an input broadcasts along. A displacement applied alike to
// every element is then the independent per-element deviation the envelope
// claims to cover; a row where one output element depends on several elements'
// leaves would need those deviations chosen independently.
std::string pointwiseRowDecline(const KernelSpec& row, int outputIndex) {
  switch (row.category) {
    case KernelCategory::UNARY_ELEMENTWISE:
    case KernelCategory::BINARY_ELEMENTWISE:
    case KernelCategory::TERNARY_ELEMENTWISE:
      break;
    default:
      return std::string("the row's category ") + kernelCategoryName(row.category) + " is not a pointwise map";
  }
  if (row.usesOffsetRead) return "the row reads neighbouring elements (INPUT_SHIFTED)";
  if (outputIndex >= row.body.outputCount()) return "the body has no output " + std::to_string(outputIndex);
  if (!row.outputs.empty()) {
    if (static_cast<size_t>(outputIndex) >= row.outputs.size())
      return "the row declares no output " + std::to_string(outputIndex);
    const KernelOutputSpec& spec = row.outputs[static_cast<size_t>(outputIndex)];
    if (spec.sumsBroadcastAxes) return "the output sums over the axes an input broadcasts along";
    if (!spec.epilogue.empty()) return "the output applies an epilogue after the map";
  }
  return "";
}

// Empty when no output aliases an input: a replay overwrites the outputs, and an
// aliased input would change the next replay's operands.
std::string aliasDecline(const EagerInvocation& call) {
  for (NDArray* input : call.inputs) {
    for (NDArray* output : call.outputs) {
      if (input == nullptr || output == nullptr) continue;
      if (input == output || input->dataBuffer() == output->dataBuffer())
        return "an output aliases an input, so a replay would change the next replay's operands";
    }
  }
  return "";
}

// The nodes `graph` node `index` reads: its three operand slots and, for the
// two ops whose operands live in an aux table, those entries.
std::vector<int32_t> childrenOf(const ExprGraph& graph, size_t index) {
  const ExprNode& node = graph.nodes()[index];
  std::vector<int32_t> children;
  for (const int32_t child : {node.a, node.b, node.c})
    if (child >= 0) children.push_back(child);
  if (node.op == ExprOp::INPUT_GATHER) {
    const std::vector<int32_t>& axes = graph.gatherInfo(static_cast<int32_t>(index)).axisValues;
    children.insert(children.end(), axes.begin(), axes.end());
  }
  if (node.op == ExprOp::BOUNDED_LOOP) {
    const std::vector<int32_t>& initial = graph.loopBody(static_cast<int32_t>(index)).initialValues;
    children.insert(children.end(), initial.begin(), initial.end());
  }
  return children;
}

// Whether `node` is continuous in its floating operands over the finite normal
// domain, so a leaf value moved by a few lattice steps moves the node's result
// by a correspondingly small amount and cannot flip a decision. An allowlist: an
// operation not named here is declined until someone classifies it. SELECT is
// continuous in its value operands; a leaf feeding its condition necessarily
// passes through a comparison or logical node, which is not in this list.
// STORAGE_ROUND is the rounding to the row's storage type, which the
// comparison measures in storage ULP. CONVERT is continuous between floating
// types only.
bool continuousInOperands(const ExprNode& node) {
  switch (node.op) {
    case ExprOp::NEG:
    case ExprOp::ABS:
    case ExprOp::ADD:
    case ExprOp::SUB:
    case ExprOp::MUL:
    case ExprOp::DIV:
    case ExprOp::POW:
    case ExprOp::SQRT:
    case ExprOp::SQRT_SEED:
    case ExprOp::EXP:
    case ExprOp::EXP_SCALED:
    case ExprOp::FAST_EXP:
    case ExprOp::FAST_EXP_APPROX:
    case ExprOp::EXPM1:
    case ExprOp::LOG:
    case ExprOp::LOG10:
    case ExprOp::LOG2:
    case ExprOp::LOG1P:
    case ExprOp::TANH:
    case ExprOp::SIN:
    case ExprOp::COS:
    case ExprOp::TAN:
    case ExprOp::ERF:
    case ExprOp::ERFC:
    case ExprOp::ATAN:
    case ExprOp::ASIN:
    case ExprOp::ACOS:
    case ExprOp::ATAN2:
    case ExprOp::SINH:
    case ExprOp::COSH:
    case ExprOp::ASINH:
    case ExprOp::ACOSH:
    case ExprOp::ATANH:
    case ExprOp::MIN:
    case ExprOp::MAX:
    case ExprOp::FMA:
    case ExprOp::STORAGE_ROUND:
    case ExprOp::SELECT:
    case ExprOp::LGAMMA:
    case ExprOp::DIGAMMA:
    case ExprOp::POLYGAMMA:
    case ExprOp::IGAMMA:
    case ExprOp::IGAMMAC:
      return true;
    case ExprOp::CONVERT:
      return DataTypeUtils::isR(exprConvertTarget(node));
    default:
      return false;
  }
}

// Empty when every node that depends on a leaf reaching output node `outputNode`
// is continuous in its operands, with `reaching` set to the leaves that reach
// that output; otherwise why not. A leaf that never reaches the requested
// output cannot change it and is left out of the replays.
std::string continuityDecline(const ExprGraph& graph, int32_t outputNode, const std::vector<ApproximateLeaf>& leaves,
                              std::vector<ApproximateLeaf>& reaching) {
  const std::vector<ExprNode>& nodes = graph.nodes();
  const size_t count = nodes.size();
  if (outputNode < 0 || static_cast<size_t>(outputNode) >= count) return "the body's output node is unset";
  std::vector<std::vector<int32_t>> children(count);
  for (size_t i = 0; i < count; ++i) children[i] = childrenOf(graph, i);
  // Topological order (every child index is below its parent's): one backward pass finds what the output reads.
  std::vector<uint8_t> reads(count, 0);
  reads[static_cast<size_t>(outputNode)] = 1;
  for (size_t i = count; i-- > 0;) {
    if (!reads[i]) continue;
    for (const int32_t child : children[i])
      if (static_cast<size_t>(child) < count) reads[static_cast<size_t>(child)] = 1;
  }
  for (const ApproximateLeaf& leaf : leaves)
    if (reads[static_cast<size_t>(leaf.node)]) reaching.push_back(leaf);
  if (reaching.empty())
    return "no declared-approximate leaf reaches output node " + std::to_string(outputNode);
  // One forward pass finds what depends on a reaching leaf.
  std::vector<uint8_t> depends(count, 0);
  for (const ApproximateLeaf& leaf : reaching) depends[static_cast<size_t>(leaf.node)] = 1;
  for (size_t i = 0; i < count; ++i) {
    if (!depends[i]) {
      for (const int32_t child : children[i]) {
        if (static_cast<size_t>(child) < count && depends[static_cast<size_t>(child)]) {
          depends[i] = 1;
          break;
        }
      }
    }
    if (depends[i] && reads[i] && !continuousInOperands(nodes[i]))
      return std::string("a declared-approximate leaf reaches ") + exprOpName(nodes[i].op) +
             ", which is not continuous in its operands";
  }
  return "";
}

// One two-lane reference evaluation of `call` with the scoped nodes moved by `steps`.
// `hit`, when given, receives which scoped nodes' statements ran.
std::string replay(const EagerInvocation& call, const ExprNode* base, size_t count, std::vector<int> steps,
                   std::vector<uint8_t>* hit) {
  LeafDisplacementScope scope(base, count, std::move(steps));
  const std::string verdict = evaluateEagerCallOnReferenceLane(call);
  if (hit != nullptr) *hit = scope.hit();
  return verdict;
}

void readOutput(NDArray* output, std::vector<double>& values) {
  const LongType length = output->lengthOf();
  values.resize(static_cast<size_t>(length));
  for (LongType i = 0; i < length; ++i) values[static_cast<size_t>(i)] = output->e<double>(i);
}

// Same bits, or both NaN: a NaN's payload is not part of any value contract.
bool sameValues(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) && std::isnan(b[i])) continue;
    if (std::memcmp(&a[i], &b[i], sizeof(double)) != 0) return false;
  }
  return true;
}

// One leaf's axis of the displacement grid: displacements -radius..+radius.
struct GridAxis {
  int32_t node = -1;
  int radius = 0;
};

// One evaluation of the walked graph with its scoped nodes moved by `steps` (LeafDisplacementScope): "" with
// `values` holding the evaluated output's elements in C order, or the reference lane's verdict. `hit`, when given,
// receives which scoped nodes' statements ran.
using DisplacedEvaluation =
    std::function<std::string(std::vector<int> steps, std::vector<uint8_t>* hit, std::vector<double>& values)>;

// THE leaf walk (ADR-0141 "Row-level bound = the envelope the declared leaf tolerance implies"), one for a body row
// and for a loss row's element programs alike: the joint grid of every combination of integer displacements within
// each reaching leaf's declared tolerance over `graph` -- the very object `evaluate` walks --, the undisplaced
// evaluation with its proof that every reaching leaf ran, a second one proving the evaluation repeatable, then each
// grid point's reach. "" with `undisplaced` and `reach` (one entry per evaluated element) filled; otherwise a
// decline or the reference lane's verdict.
std::string displacementReach(const KernelSpec* row, const char* laneEngine, int outputIndex, const ExprGraph& graph,
                              const std::vector<ApproximateLeaf>& reaching, const DisplacedEvaluation& evaluate,
                              std::vector<double>& undisplaced, std::vector<double>& reach) {
  std::vector<GridAxis> axes;
  int64_t gridPoints = 1;
  for (const ApproximateLeaf& leaf : reaching) {
    const double radius = std::floor(leaf.ulpBound);
    if (!(radius >= 1.0)) continue;
    const int64_t width = radius > static_cast<double>(kLeafEnvelopeMaxGridPoints)
                              ? kLeafEnvelopeMaxGridPoints + 1
                              : 2 * static_cast<int64_t>(radius) + 1;
    if (width > kLeafEnvelopeMaxGridPoints / gridPoints)
      return decline(row, laneEngine, outputIndex,
                     "the displacement grid of " + std::to_string(reaching.size()) +
                         " reaching leaves exceeds the budget of " + std::to_string(kLeafEnvelopeMaxGridPoints) +
                         " points");
    gridPoints *= width;
    GridAxis axis;
    axis.node = leaf.node;
    axis.radius = static_cast<int>((width - 1) / 2);
    axes.push_back(axis);
  }
  if (axes.empty())
    return decline(row, laneEngine, outputIndex, "every reaching leaf's declared tolerance is below one lattice step");
  DSP_DIAG(VERIFY,
           "LEAF_ENVELOPE evaluates: row=%s lane=%s output=%d reachingLeaves=%zu gridPoints=%lld budget=%lld "
           "evaluations=%lld",
           row->name.c_str(), laneEngine != nullptr ? laneEngine : "<delegate>", outputIndex, reaching.size(),
           static_cast<long long>(gridPoints), static_cast<long long>(kLeafEnvelopeMaxGridPoints),
           static_cast<long long>(gridPoints + 2));

  const size_t count = graph.nodes().size();

  // Undisplaced evaluation: F_0, and proof that the interpreter walked this graph object.
  std::vector<uint8_t> hit;
  std::string verdict = evaluate(std::vector<int>(count, 0), &hit, undisplaced);
  if (!verdict.empty()) {
    if (verdict.rfind("LANE_THREW:", 0) == 0)
      return decline(row, laneEngine, outputIndex, "the reference interpreter cannot evaluate this row (" + verdict + ")");
    return verdict;
  }
  for (const ApproximateLeaf& leaf : reaching)
    if (static_cast<size_t>(leaf.node) >= hit.size() || hit[static_cast<size_t>(leaf.node)] == 0)
      return decline(row, laneEngine, outputIndex,
                     "a declared-approximate leaf was not observed (the reference lane walked a different graph object)");

  // A second undisplaced evaluation: a stateful row would fold its state advance into the envelope.
  std::vector<double> values;
  verdict = evaluate(std::vector<int>(count, 0), nullptr, values);
  if (!verdict.empty()) return verdict;
  if (!sameValues(undisplaced, values))
    return decline(row, laneEngine, outputIndex, "the reference evaluation is not repeatable");

  reach.assign(undisplaced.size(), 0.0);
  std::vector<int> digit(axes.size());
  for (size_t a = 0; a < axes.size(); ++a) digit[a] = -axes[a].radius;
  for (int64_t point = 0; point < gridPoints; ++point) {
    const bool origin = std::all_of(digit.begin(), digit.end(), [](int d) { return d == 0; });
    if (!origin) {
      std::vector<int> steps(count, 0);
      for (size_t a = 0; a < axes.size(); ++a) steps[static_cast<size_t>(axes[a].node)] = digit[a];
      verdict = evaluate(std::move(steps), nullptr, values);
      if (!verdict.empty()) return verdict;
      if (values.size() != undisplaced.size())
        return "CONTRACT_VIOLATION:a displaced evaluation holds " + std::to_string(values.size()) +
               " element(s), the undisplaced one " + std::to_string(undisplaced.size());
      for (size_t i = 0; i < undisplaced.size(); ++i) {
        // A displaced result that is not finite is a change of value class, not a rounding difference: it is
        // left to the exact special-value rules of the comparison and never widens the envelope.
        if (!std::isfinite(undisplaced[i]) || !std::isfinite(values[i])) continue;
        const double distance = std::fabs(values[i] - undisplaced[i]);
        if (std::isfinite(distance)) reach[i] = std::max(reach[i], distance);
      }
    }
    for (size_t a = 0; a < axes.size(); ++a) {
      if (digit[a] < axes[a].radius) {
        ++digit[a];
        break;
      }
      digit[a] = -axes[a].radius;
    }
  }
  return "";
}

// ── Loss-reduction rows ──────────────────────────────────────────────────────────────────────────────────────────
//
// A loss row has no body: its expressions are its authored element programs (LossReductionContract.h) -- E, and for
// a _grad row dE/dp and dE/dl -- surrounded by the row's weighting and reduction mode (lossReductionProgramOf's
// passes and per-output epilogues). A lane evaluates their transcendental leaves (log_poisson's exp, log_loss's log)
// with its own library exactly as it does a body's (KernelSpecConsistency.cpp's CONTRACT_ROW_VENDOR_ULP), and the
// program then cancels (log_poisson: E = exp(c) - z*c, dE/dc = exp(c) - z), so a leaf's share measured at the
// output's own binade is the wrong shape. The envelope here is the leaf walk above over each element program, carried
// through the passes and the epilogue.
//
// The reference lane builds each loss call's programs afresh (LossStageHooks.h's build(), lossElementGraphFor by
// value), so no displacement scope can name the nodes the call's own evaluation walks. Each element program instead
// runs as the body of one address-stable transient row (lossElementRow), evaluated through foldOnReferenceLane over
// the call's own element values: the scope's addresses are then the graph walked, and the hit-check proves it.

const char* const kLossRejectPrefix = "LOSS_ENVELOPE_REJECTS:";

// A defect of the loss envelope, named: never a decline, so the comparison never quietly keeps the flat bound.
std::string lossRejects(const KernelSpec& row, const char* laneEngine, int outputIndex, const std::string& reason) {
  DSP_DIAG(VERIFY, "LOSS_ENVELOPE rejects: row=%s lane=%s output=%d reason=%s", row.name.c_str(),
           laneEngine != nullptr ? laneEngine : "<delegate>", outputIndex, reason.c_str());
  return std::string(kLossRejectPrefix) + row.name + ": " + reason;
}

// A loss row's envelope declines only where its contract does not cover the call or an output aliases an input
// (ruling ebc472a0). Every other verdict that would read as a decline -- the walk's own, or the reference lane having
// no opinion of an element program -- is a defect of this envelope and is rejected by name.
std::string lossVerdict(const KernelSpec& row, const char* laneEngine, int outputIndex, const std::string& verdict) {
  if (verdict.empty()) return verdict;
  if (verdict.rfind(kDeclinePrefix, 0) == 0 || verdict.rfind("REFERENCE_DECLINES:", 0) == 0 ||
      verdict.rfind("NO_PROGRAM", 0) == 0 || verdict.rfind("REJECTED:", 0) == 0)
    return lossRejects(row, laneEngine, outputIndex, verdict);
  return verdict;
}

const char* lossElementKindLabel(LossElementKind kind) {
  switch (kind) {
    case LossElementKind::E:
      return "E";
    case LossElementKind::D_PRED:
      return "dE_dp";
    case LossElementKind::D_LABELS:
      return "dE_dl";
  }
  return "E";
}

// The transient row whose body is `graph`, loss row `row`'s element program of `kind`: BINARY_ELEMENTWISE over
// INPUT(0) = predictions' element and INPUT(1) = labels' element, with `scalars` required scalar params bound from
// tArgs in order (the contract's own scalars). Never registered (TransientElementwiseRow.h's convention) and kept for
// the process lifetime, one per (row, kind): the dispatch caches key on a row's address, and the leaf walk's scope
// names this body's nodes by theirs.
const KernelSpec* lossElementRow(const KernelSpec& row, LossElementKind kind, const ExprGraph& graph, size_t scalars) {
  static std::mutex mutex;
  static std::map<std::pair<const KernelSpec*, int>, const KernelSpec*> rows;
  std::lock_guard<std::mutex> lock(mutex);
  const std::pair<const KernelSpec*, int> key(&row, static_cast<int>(kind));
  const auto found = rows.find(key);
  if (found != rows.end()) return found->second;
  KernelTypeSignature signature;
  signature.inputs.assign(2, KDT_FLOAT_TYPES);
  signature.output = KDT_FLOAT_TYPES;
  signature.bodyDescribes = true;
  KernelSpecBuilder builder("__leaf_envelope_loss_" + row.name + "_" + lossElementKindLabel(kind));
  builder.category(KernelCategory::BINARY_ELEMENTWISE)
      .traits(ops::OP_TRAIT_BINARY_ELEMENTWISE | ops::OP_TRAIT_FULLY_WRITING)
      .inputs(2)
      .dtypes(KDT_FLOAT_TYPES)
      .signature(signature);
  for (size_t s = 0; s < scalars; ++s)
    builder.scalar("loss_scalar_" + std::to_string(s), static_cast<int>(s), 0.0, true);
  builder.body([&graph](ExprGraph& g) -> Expr {
    g = graph;
    return Expr(&g, g.rootIndex());
  });
  const KernelSpec* owned = new KernelSpec(builder.build());
  // ADR-0194 section 6d (R-1): named by its loss row and kind for every intern key and artifact identity.
  try {
    registerProgramIdentity(owned, programIdentityName(&row) + "|lossElement:" + lossElementKindLabel(kind));
  } catch (...) {
    delete owned;
    throw;
  }
  rows.emplace(key, owned);
  return owned;
}

std::vector<LongType> denseStrides(const std::vector<LongType>& shape) {
  std::vector<LongType> strides(shape.size(), 1);
  for (size_t d = shape.size(); d-- > 1;) strides[d - 1] = strides[d] * std::max<LongType>(shape[d], 1);
  return strides;
}

SlotOperand denseOperand(DataType type, const std::vector<LongType>& shape) {
  SlotOperand operand;
  operand.type = type;
  operand.shape = shape;
  operand.strides = denseStrides(shape);
  return operand;
}

// One element program of a loss call, over its data positions in C order.
struct ElementReach {
  std::vector<double> value;  // the program's undisplaced value
  std::vector<double> reach;  // its leaf reach; 0 where no declared leaf reaches the program
  size_t reachingLeaves = 0;
};

// The leaf walk over loss row `row`'s element program of `kind`, evaluated at the call's own predictions and labels
// in `storage` (an integral input is widened once to it, as native widens it to the gradients' float type).
std::string lossElementReach(const EagerInvocation& call, const KernelSpec& row, const char* laneEngine,
                             int outputIndex, const RegisteredLaneTables* lane, const LossElementProgram& element,
                             LossElementKind kind, const LossReductionContract& contract, DataType storage,
                             ElementReach& result) {
  const KernelSpec* evaluated =
      lossElementRow(row, kind, lossElementGraphFor(element, kind, contract.isGrad), contract.scalars.size());
  const ExprGraph& graph = evaluated->body;
  SlotDescriptor slot;
  slot.resolvedRow = evaluated;
  slot.opName = evaluated->name;
  slot.tArgs = contract.scalars;
  for (const int source : {contract.predictionsSrc, contract.labelsSrc}) {
    if (source < 0 || static_cast<size_t>(source) >= call.inputs.size() ||
        call.inputs[static_cast<size_t>(source)] == nullptr)
      return lossRejects(row, laneEngine, outputIndex,
                         "the contract names input " + std::to_string(source) + ", which the call does not bind");
    NDArray* array = call.inputs[static_cast<size_t>(source)];
    if (array->lengthOf() != contract.count)
      return lossRejects(row, laneEngine, outputIndex,
                         "input " + std::to_string(source) + " holds " + std::to_string(array->lengthOf()) +
                             " element(s), the contract's data shape " + std::to_string(contract.count));
    SlotOperand operand = denseOperand(storage, contract.dataShape);
    operand.valuesKnown = true;
    readOutput(array, operand.values);
    slot.inputs.push_back(std::move(operand));
  }
  slot.outputs.push_back(denseOperand(storage, contract.dataShape));

  const ExprNode* base = graph.nodes().data();
  const size_t count = graph.nodes().size();
  const DisplacedEvaluation fold = [&slot, base, count](std::vector<int> steps, std::vector<uint8_t>* hit,
                                                        std::vector<double>& values) -> std::string {
    LeafDisplacementScope scope(base, count, std::move(steps));
    std::vector<std::vector<double>> outputs;
    const std::string verdict = foldOnReferenceLane(slot, outputs);
    if (hit != nullptr) *hit = scope.hit();
    if (!verdict.empty()) return verdict;
    if (outputs.size() != 1)
      return "CONTRACT_VIOLATION:an element program's evaluation returned " + std::to_string(outputs.size()) +
             " outputs";
    values = std::move(outputs.front());
    return std::string();
  };

  const std::vector<ApproximateLeaf> leaves = declaredApproximateLeaves(graph, lane, storage);
  std::vector<ApproximateLeaf> reaching;
  const std::string discontinuity =
      leaves.empty() ? std::string() : continuityDecline(graph, graph.outputIndex(0), leaves, reaching);
  if (reaching.empty()) {
    // No declared leaf reaches this program: it moves with no leaf, so it has no reach of its own.
    const std::string verdict = fold(std::vector<int>(count, 0), nullptr, result.value);
    if (!verdict.empty()) return verdict;
    result.reach.assign(result.value.size(), 0.0);
    return "";
  }
  if (!discontinuity.empty())
    return lossRejects(row, laneEngine, outputIndex, std::string(lossElementKindLabel(kind)) + ": " + discontinuity);
  result.reachingLeaves = reaching.size();
  return displacementReach(&row, laneEngine, outputIndex, graph, reaching, fold, result.value, result.reach);
}

// The weights operand's flat C-order index each data position reads: TRAILING alignment, an axis of extent 1
// broadcast (LossReductionOutput::epilogue's INPUT(1 + P) read).
std::string weightsIndexOf(const LossReductionContract& contract, std::vector<LongType>& index) {
  const std::vector<LongType>& data = contract.dataShape;
  const std::vector<LongType>& weights = contract.weightsShape;
  if (weights.size() > data.size())
    return "the weights operand has rank " + std::to_string(weights.size()) + ", above the data rank " +
           std::to_string(data.size());
  const size_t lead = data.size() - weights.size();
  const std::vector<LongType> weightStrides = denseStrides(weights);
  index.assign(static_cast<size_t>(std::max<LongType>(contract.count, 0)), 0);
  for (LongType i = 0; i < contract.count; ++i) {
    LongType rest = i;
    LongType flat = 0;
    for (size_t d = data.size(); d-- > 0;) {
      const LongType extent = std::max<LongType>(data[d], 1);
      const LongType coordinate = rest % extent;
      rest /= extent;
      if (d < lead) continue;
      const size_t w = d - lead;
      if (weights[w] == 1) continue;
      if (weights[w] != data[d])
        return "weights axis " + std::to_string(w) + " has extent " + std::to_string(weights[w]) +
               ", neither 1 nor the data extent " + std::to_string(data[d]);
      flat += coordinate * weightStrides[w];
    }
    index[static_cast<size_t>(i)] = flat;
  }
  return "";
}

// A value and the radius around it any lane's value may lie within.
struct RadiusValue {
  double value = 0.0;
  double radius = 0.0;
};

// magnitude * radius, with an exact operand (radius 0) contributing nothing whatever its magnitude: an infinite E
// times an exact weight is a special value the comparison holds exactly, not an infinite radius.
double scaledRadius(double magnitude, double radius) { return radius == 0.0 ? 0.0 : std::fabs(magnitude) * radius; }

// Spacing between adjacent representable numbers of `type` at `value` (0 for non-finite values).
double latticeSpacing(double value, DataType type) {
  if (!std::isfinite(value)) return 0.0;
  switch (type) {
    case DataType::FLOAT32: {
      const float f = static_cast<float>(value);
      return std::fabs(static_cast<double>(std::nextafter(f, std::numeric_limits<float>::infinity())) -
                       static_cast<double>(f));
    }
    case DataType::DOUBLE:
      return std::fabs(std::nextafter(value, std::numeric_limits<double>::infinity()) - value);
    case DataType::HALF: {
      const double a = std::fabs(value);
      const double minNormal = std::ldexp(1.0, -14);
      const double unit = std::ldexp(1.0, -10);
      if (a < minNormal) return std::ldexp(1.0, -24);
      int exp = 0;
      std::frexp(a, &exp);
      return std::ldexp(unit, exp - 1);
    }
    case DataType::BFLOAT16: {
      const double a = std::fabs(value);
      const double minNormal = std::ldexp(1.0, -126);
      const double unit = std::ldexp(1.0, -7);
      if (a < minNormal) return std::ldexp(1.0, -133);
      int exp = 0;
      std::frexp(a, &exp);
      return std::ldexp(unit, exp - 1);
    }
    default:
      return 0.0;
  }
}

// `graph`'s root as an RadiusValue over `inputs` (INPUT(i)) and `scalars` (SCALAR_PARAM(i)): every node the root reads
// carries the first-order-exact bound of how far its value moves when its operands move within their radii. A node
// with no rule, a perturbed value that reaches a decision, or a divisor whose radius reaches zero is rejected by name.
// A node's own rounding is the comparison's flat share, never added here. When `leafUlp` is non-null, a declared-
// approximate transcendental leaf node `i` adds `(*leafUlp)[i] * latticeSpacing(value, storage)` to its own radius.
std::string intervalOf(const ExprGraph& graph, const std::vector<RadiusValue>& inputs, const std::vector<double>& scalars,
                       const char* what, RadiusValue& result, const std::vector<double>* leafUlp = nullptr,
                       DataType storage = DataType::FLOAT32) {
  const std::vector<ExprNode>& nodes = graph.nodes();
  const int32_t root = graph.rootIndex();
  if (root < 0 || static_cast<size_t>(root) >= nodes.size()) return std::string(what) + " has no root";
  std::vector<uint8_t> reads(nodes.size(), 0);
  reads[static_cast<size_t>(root)] = 1;
  for (size_t i = nodes.size(); i-- > 0;) {
    if (!reads[i]) continue;
    for (const int32_t child : childrenOf(graph, i))
      if (static_cast<size_t>(child) < nodes.size()) reads[static_cast<size_t>(child)] = 1;
  }
  std::vector<RadiusValue> at(nodes.size());
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (!reads[i]) continue;
    const ExprNode& node = nodes[i];
    const RadiusValue a = node.a >= 0 ? at[static_cast<size_t>(node.a)] : RadiusValue{};
    const RadiusValue b = node.b >= 0 ? at[static_cast<size_t>(node.b)] : RadiusValue{};
    const RadiusValue c = node.c >= 0 ? at[static_cast<size_t>(node.c)] : RadiusValue{};
    const std::string where = std::string(what) + " node " + std::to_string(i) + " (" + exprOpName(node.op) + ")";
    const double ownUlp = (leafUlp != nullptr && i < leafUlp->size()) ? (*leafUlp)[i] : 0.0;
    RadiusValue& r = at[i];
    switch (node.op) {
      case ExprOp::INPUT:
        if (node.index < 0 || static_cast<size_t>(node.index) >= inputs.size())
          return where + " reads input " + std::to_string(node.index) + ", which is not bound";
        r = inputs[static_cast<size_t>(node.index)];
        break;
      case ExprOp::SCALAR_PARAM:
        if (node.index < 0 || static_cast<size_t>(node.index) >= scalars.size())
          return where + " reads scalar " + std::to_string(node.index) + ", which the contract does not hold";
        r = RadiusValue{scalars[static_cast<size_t>(node.index)], 0.0};
        break;
      case ExprOp::CONST_F:
        r = RadiusValue{node.f, 0.0};
        break;
      case ExprOp::NEG:
        r = RadiusValue{-a.value, std::isfinite(a.value) ? a.radius : 0.0};
        break;
      case ExprOp::ABS:
        r = RadiusValue{std::fabs(a.value), std::isfinite(a.value) ? a.radius : 0.0};
        break;
      case ExprOp::FLOOR:
        if (a.radius != 0.0) return where + ": a perturbed value reaches floor";
        r = RadiusValue{std::floor(a.value), 0.0};
        break;
      case ExprOp::CEIL:
        if (a.radius != 0.0) return where + ": a perturbed value reaches ceil";
        r = RadiusValue{std::ceil(a.value), 0.0};
        break;
      case ExprOp::EXP: {
        const double val = std::exp(a.value);
        if (!std::isfinite(val) || (val == 0.0 && a.radius < 1.0)) {
          r = RadiusValue{val, 0.0};
        } else {
          const double propagated = a.radius > 0.0 ? val * std::expm1(a.radius) : 0.0;
          const double leaf = ownUlp > 0.0 ? ownUlp * latticeSpacing(val, storage) : 0.0;
          r = RadiusValue{val, propagated + leaf};
        }
        break;
      }
      case ExprOp::TANH: {
        const double val = std::tanh(a.value);
        if (!std::isfinite(val)) {
          r = RadiusValue{val, 0.0};
        } else {
          // |tanh'(x)| = sech^2(x) <= 1, so |tanh(x + d) - tanh(x)| <= |d|.
          const double propagated = a.radius;
          const double leaf = ownUlp > 0.0 ? ownUlp * latticeSpacing(val, storage) : 0.0;
          r = RadiusValue{val, propagated + leaf};
        }
        break;
      }
      case ExprOp::LOG: {
        const double val = std::log(a.value);
        if (!std::isfinite(val)) {
          r = RadiusValue{val, 0.0};
        } else {
          if (a.radius != 0.0 && !(a.value > a.radius)) return where + ": log operand radius reaches zero";
          const double propagated = a.radius > 0.0 ? a.radius / (a.value - a.radius) : 0.0;
          const double leaf = ownUlp > 0.0 ? ownUlp * latticeSpacing(val, storage) : 0.0;
          r = RadiusValue{val, propagated + leaf};
        }
        break;
      }
      case ExprOp::STORAGE_ROUND:
        r = a;
        break;
      case ExprOp::CONVERT:
        if (!DataTypeUtils::isR(exprConvertTarget(node)) && a.radius != 0.0)
          return where + ": a perturbed value reaches a conversion to an integral type";
        r = a;
        break;
      case ExprOp::ADD: {
        const double val = a.value + b.value;
        r = RadiusValue{val, std::isfinite(val) ? (a.radius + b.radius) : 0.0};
        break;
      }
      case ExprOp::SUB: {
        const double val = a.value - b.value;
        r = RadiusValue{val, std::isfinite(val) ? (a.radius + b.radius) : 0.0};
        break;
      }
      case ExprOp::MUL: {
        const double val = a.value * b.value;
        r = RadiusValue{val, std::isfinite(val)
                                 ? (scaledRadius(a.value, b.radius) + scaledRadius(b.value, a.radius) +
                                    a.radius * b.radius)
                                 : 0.0};
        break;
      }
      case ExprOp::DIV: {
        const double val = a.value / b.value;
        if (!std::isfinite(val) && b.radius == 0.0) {
          r = RadiusValue{val, 0.0};
          break;
        }
        const double divisor = std::fabs(b.value);
        if (b.radius != 0.0 && !(divisor > b.radius)) return where + ": the divisor's radius reaches zero";
        const double spread = scaledRadius(a.value, b.radius) + divisor * a.radius;
        r = RadiusValue{val, (!std::isfinite(val) || spread == 0.0) ? 0.0 : spread / (divisor * (divisor - b.radius))};
        break;
      }
      case ExprOp::MIN:
        if (std::isnan(a.value) || std::isnan(b.value)) {
          r = RadiusValue{std::numeric_limits<double>::quiet_NaN(), 0.0};
        } else {
          r = RadiusValue{std::min(a.value, b.value), std::max(a.radius, b.radius)};
        }
        break;
      case ExprOp::MAX:
        if (std::isnan(a.value) || std::isnan(b.value)) {
          r = RadiusValue{std::numeric_limits<double>::quiet_NaN(), 0.0};
        } else {
          r = RadiusValue{std::max(a.value, b.value), std::max(a.radius, b.radius)};
        }
        break;
      case ExprOp::CMP_LT:
      case ExprOp::CMP_LE:
      case ExprOp::CMP_GT:
      case ExprOp::CMP_GE:
      case ExprOp::CMP_EQ:
      case ExprOp::CMP_NE:
      case ExprOp::AND:
      case ExprOp::OR:
      case ExprOp::NOT: {
        bool truth = false;
        if (a.radius == 0.0 && b.radius == 0.0) {
          switch (node.op) {
            case ExprOp::CMP_LT: truth = a.value < b.value; break;
            case ExprOp::CMP_LE: truth = a.value <= b.value; break;
            case ExprOp::CMP_GT: truth = a.value > b.value; break;
            case ExprOp::CMP_GE: truth = a.value >= b.value; break;
            case ExprOp::CMP_EQ: truth = a.value == b.value; break;
            case ExprOp::CMP_NE: truth = a.value != b.value; break;
            case ExprOp::AND: truth = a.value != 0.0 && b.value != 0.0; break;
            case ExprOp::OR: truth = a.value != 0.0 || b.value != 0.0; break;
            default: truth = a.value == 0.0; break;
          }
        } else {
          // Interval-determined comparison: safe when every point in [a-ra, a+ra] x [b-rb, b+rb] yields one truth value.
          bool decided = false;
          if (std::isfinite(a.value) && std::isfinite(b.value) && std::isfinite(a.radius) && std::isfinite(b.radius)) {
            const double aLo = a.value - a.radius;
            const double aHi = a.value + a.radius;
            const double bLo = b.value - b.radius;
            const double bHi = b.value + b.radius;
            if (node.op == ExprOp::CMP_GT) {
              if (aLo > bHi) { truth = true; decided = true; }
              else if (aHi <= bLo) { truth = false; decided = true; }
            } else if (node.op == ExprOp::CMP_GE) {
              if (aLo >= bHi) { truth = true; decided = true; }
              else if (aHi < bLo) { truth = false; decided = true; }
            } else if (node.op == ExprOp::CMP_LT) {
              if (aHi < bLo) { truth = true; decided = true; }
              else if (aLo >= bHi) { truth = false; decided = true; }
            } else if (node.op == ExprOp::CMP_LE) {
              if (aHi <= bLo) { truth = true; decided = true; }
              else if (aLo > bHi) { truth = false; decided = true; }
            } else if (node.op == ExprOp::CMP_EQ) {
              if (aHi < bLo || bHi < aLo) { truth = false; decided = true; }
            } else if (node.op == ExprOp::CMP_NE) {
              if (aHi < bLo || bHi < aLo) { truth = true; decided = true; }
            }
          }
          if (!decided) return where + ": a perturbed value reaches a decision";
        }
        r = RadiusValue{truth ? 1.0 : 0.0, 0.0};
        break;
      }
      case ExprOp::SELECT:
        if (a.radius != 0.0) return where + ": a perturbed value reaches a decision";
        r = a.value != 0.0 ? b : c;
        break;
      default:
        return where + " has no radius rule";
    }
  }
  result = at[static_cast<size_t>(root)];
  return "";
}

// The loss envelope of output `outputIndex` of `call`, a call of loss row `row` (ruling 08b7a19a).
std::string lossRowEnvelope(const EagerInvocation& call, const KernelSpec& row, const char* laneEngine,
                            int outputIndex, NDArray* output, double* envelope, LongType length) {
  const std::string alias = aliasDecline(call);
  if (!alias.empty()) return decline(&row, laneEngine, outputIndex, alias);
  // A description reads shapes, types and arguments, never a device fact, so it is made with no capability withheld.
  const SlotDescriptor described = describeEager(DeviceProfile{}, call);
  const LossReductionContract contract = describeLossReductionContract(described);
  if (!contract.supported())
    return decline(&row, laneEngine, outputIndex, "the loss contract does not cover the call (" + contract.reason + ")");
  const LossReductionProgram program = lossReductionProgramOf(contract);
  if (!program.ok()) return lossRejects(row, laneEngine, outputIndex, "the loss program: " + program.error);
  if (static_cast<size_t>(outputIndex) >= program.outputs.size())
    return lossRejects(row, laneEngine, outputIndex, "the loss program has no output " + std::to_string(outputIndex));
  const LossReductionOutput& out = program.outputs[static_cast<size_t>(outputIndex)];
  const DataType storage = output->dataType();
  if (!DataTypeUtils::isR(storage)) return lossRejects(row, laneEngine, outputIndex, "the output is not floating point");

  RegisteredLaneTables tables;
  const RegisteredLaneTables* lane = nullptr;
  if (laneEngine != nullptr) {
    if (!findLaneTables(laneEngine, tables))
      return lossRejects(row, laneEngine, outputIndex, std::string("lane ") + laneEngine + " registers no KernelLane tables");
    lane = &tables;
  }
  const LossElementProgram element = row.lossReductionAuthored.build();
  if (!element.ok()) return lossRejects(row, laneEngine, outputIndex, "the element program: " + element.error);

  // The output's own element program, and E when a pass folds it (every pass reads E as stream 0).
  ElementReach own;
  std::string verdict =
      lossElementReach(call, row, laneEngine, outputIndex, lane, element, out.elementKind, contract, storage, own);
  if (!verdict.empty()) return lossVerdict(row, laneEngine, outputIndex, verdict);
  ElementReach folded;
  const ElementReach* loss = out.elementKind == LossElementKind::E ? &own : nullptr;
  if (loss == nullptr && !program.passes.empty()) {
    verdict = lossElementReach(call, row, laneEngine, outputIndex, lane, element, LossElementKind::E, contract, storage,
                               folded);
    if (!verdict.empty()) return lossVerdict(row, laneEngine, outputIndex, verdict);
    loss = &folded;
  }
  if (own.reachingLeaves == 0 && (loss == nullptr || loss->reachingLeaves == 0))
    return lossRejects(row, laneEngine, outputIndex,
                       "no declared-approximate leaf reaches the output's element programs on this lane");

  const size_t n = static_cast<size_t>(std::max<LongType>(contract.count, 0));
  if (own.value.size() != n || (loss != nullptr && loss->value.size() != n))
    return "CONTRACT_VIOLATION:an element program evaluated a different number of data positions than the contract's " +
           std::to_string(n);
  if (contract.weightsSrc < 0 || static_cast<size_t>(contract.weightsSrc) >= call.inputs.size() ||
      call.inputs[static_cast<size_t>(contract.weightsSrc)] == nullptr)
    return lossRejects(row, laneEngine, outputIndex, "the call binds no weights operand");
  std::vector<double> weights;
  readOutput(call.inputs[static_cast<size_t>(contract.weightsSrc)], weights);
  std::vector<LongType> weightAt;
  const std::string broadcast = weightsIndexOf(contract, weightAt);
  if (!broadcast.empty()) return lossRejects(row, laneEngine, outputIndex, broadcast);
  for (const LongType w : weightAt)
    if (w < 0 || static_cast<size_t>(w) >= weights.size())
      return lossRejects(row, laneEngine, outputIndex, "a data position reads a weight the weights operand does not hold");

  // Each pass's value, with the radius its folded terms carry.
  std::vector<RadiusValue> passValues;
  for (size_t q = 0; q < program.passes.size(); ++q) {
    const ReducePass& pass = program.passes[q];
    if (pass.monoid != ReduceMonoid::SUM)
      return lossRejects(row, laneEngine, outputIndex, "pass " + std::to_string(q) + " folds with a monoid other than SUM");
    if (!pass.extras.empty())
      return lossRejects(row, laneEngine, outputIndex, "pass " + std::to_string(q) + " folds extra accumulators");
    RadiusValue accumulator{pass.start, 0.0};
    std::vector<RadiusValue> terms(2 + q);
    for (size_t p = 0; p < q; ++p) terms[2 + p] = passValues[p];
    for (size_t j = 0; j < n; ++j) {
      terms[0] = RadiusValue{loss->value[j], loss->reach[j]};
      terms[1] = RadiusValue{weights[static_cast<size_t>(weightAt[j])], 0.0};
      RadiusValue term;
      const std::string why = intervalOf(pass.map, terms, contract.scalars, "a pass map", term);
      if (!why.empty()) return lossRejects(row, laneEngine, outputIndex, why);
      accumulator.value += term.value;
      if (std::isfinite(term.value)) accumulator.radius += term.radius;
    }
    std::vector<RadiusValue> finalizeInputs(2 + q);
    finalizeInputs[0] = accumulator;
    finalizeInputs[1] = RadiusValue{static_cast<double>(contract.count), 0.0};
    for (size_t p = 0; p < q; ++p) finalizeInputs[2 + p] = passValues[p];
    RadiusValue value;
    const std::string why = intervalOf(pass.finalize, finalizeInputs, contract.scalars, "a pass finalize", value);
    if (!why.empty()) return lossRejects(row, laneEngine, outputIndex, why);
    passValues.push_back(value);
  }

  // The output's radius: its epilogue at each data position, summed over the group a reduced output folds.
  const size_t passes = program.passes.size();
  std::vector<RadiusValue> inputs(2 + passes);
  for (size_t q = 0; q < passes; ++q) inputs[1 + q] = passValues[q];
  std::string rejected;
  const auto radiusOf = [&](const RadiusValue& r) -> double {
    // A centre that is not finite is a special value the comparison holds exactly.
    if (!std::isfinite(r.value)) return 0.0;
    if (!std::isfinite(r.radius)) rejected = "the output's radius is not finite";
    return r.radius;
  };
  std::vector<double> radius;
  if (lossOutputIsWholeTensorOnly(contract, out)) {
    inputs[0] = RadiusValue{};
    inputs[1 + passes] = RadiusValue{weights.empty() ? 0.0 : weights.front(), 0.0};
    RadiusValue r;
    const std::string why = intervalOf(out.epilogue, inputs, contract.scalars, "the output epilogue", r);
    if (!why.empty()) return lossRejects(row, laneEngine, outputIndex, why);
    radius.assign(1, radiusOf(r));
  } else {
    radius.assign(out.sumsToWeightsShape ? weights.size() : n, 0.0);
    for (size_t j = 0; j < n; ++j) {
      inputs[0] = RadiusValue{own.value[j], own.reach[j]};
      inputs[1 + passes] = RadiusValue{weights[static_cast<size_t>(weightAt[j])], 0.0};
      RadiusValue r;
      const std::string why = intervalOf(out.epilogue, inputs, contract.scalars, "the output epilogue", r);
      if (!why.empty()) return lossRejects(row, laneEngine, outputIndex, why);
      radius[out.sumsToWeightsShape ? static_cast<size_t>(weightAt[j]) : j] += radiusOf(r);
    }
  }
  if (!rejected.empty()) return lossRejects(row, laneEngine, outputIndex, rejected);
  if (static_cast<LongType>(radius.size()) != length)
    return "CONTRACT_VIOLATION:the loss envelope holds " + std::to_string(radius.size()) + " element(s), the output " +
           std::to_string(length);

  // The caller's outputs hold the reference lane's undisplaced result, as the body path's last replay leaves them:
  // the comparison centres the envelope only where that result is the oracle's.
  verdict = evaluateEagerCallOnReferenceLane(call);
  if (!verdict.empty()) return lossVerdict(row, laneEngine, outputIndex, verdict);
  double widest = 0.0;
  for (const double r : radius) widest = std::max(widest, r);
  DSP_DIAG(VERIFY,
           "LOSS_ENVELOPE evaluates: row=%s lane=%s output=%d element=%s passes=%zu elementLeaves=%zu lossLeaves=%zu "
           "maxRadius=%.9g",
           row.name.c_str(), laneEngine != nullptr ? laneEngine : "<delegate>", outputIndex,
           lossElementKindLabel(out.elementKind), passes, own.reachingLeaves,
           loss != nullptr ? loss->reachingLeaves : static_cast<size_t>(0), widest);
  std::copy(radius.begin(), radius.end(), envelope);
  return "";
}

// Build per-node declared-approximate leaf ULP table for `graph` on `lane` at `storage`.
std::vector<double> leafUlpTableFor(const ExprGraph& graph, const RegisteredLaneTables* lane, DataType storage,
                                    size_t& leafCount) {
  std::vector<double> table(graph.nodes().size(), 0.0);
  const std::vector<ApproximateLeaf> leaves = declaredApproximateLeaves(graph, lane, storage);
  for (const ApproximateLeaf& leaf : leaves) {
    if (leaf.node >= 0 && static_cast<size_t>(leaf.node) < table.size() && leaf.ulpBound > 0.0) {
      table[static_cast<size_t>(leaf.node)] = std::max(table[static_cast<size_t>(leaf.node)], leaf.ulpBound);
      ++leafCount;
    }
  }
  return table;
}

void readArrayCOrder(NDArray* array, std::vector<double>& out) {
  if (array->ordering() == 'c' && array->isActualOnHostSide() && array->rankOf() <= 1) {
    readOutput(array, out);
    return;
  }
  NDArray* copy = array->dup('c');
  readOutput(copy, out);
  delete copy;
}

// Per-element leaf envelope for a non-windowed last-axis NormProgram row with declared-approximate leaves
// (e.g. distillation_kl_loss_grad), propagating exact first-order radii through passes and epilogue / direct
// parameter gradient so cancelling terms (ps - pt, (lpt - lps) - rowKl) are bounded at their true term scale.
std::string normRowEnvelope(const EagerInvocation& call, const KernelSpec& row, const char* laneEngine,
                            int outputIndex, NDArray* output, double* envelope, LongType length) {
  const std::string alias = aliasDecline(call);
  if (!alias.empty()) return decline(&row, laneEngine, outputIndex, alias);
  const SlotDescriptor described = describeEager(DeviceProfile{}, call);
  const NormContract contract = describeNormContract(described);
  if (!contract.supported())
    return decline(&row, laneEngine, outputIndex, "the norm contract does not cover the call (" + contract.reason + ")");
  const NormProgram program = normProgramOf(row, static_cast<int>(contract.params.size()));
  if (!program.error.empty())
    return decline(&row, laneEngine, outputIndex, "the norm program: " + program.error);
  if (program.windowed || program.hasRowFolds() || !program.prologue.empty())
    return decline(&row, laneEngine, outputIndex, "normRowEnvelope handles non-windowed per-element row programs");
  if (contract.axes.size() != 1 || contract.axes[0] != static_cast<int>(contract.inputShape.size()) - 1)
    return decline(&row, laneEngine, outputIndex, "normRowEnvelope handles last-axis row programs");

  const ExprGraph* targetGraph = nullptr;
  if (outputIndex == 0) {
    if (program.epilogue.empty())
      return decline(&row, laneEngine, outputIndex, "the norm program has no epilogue");
    targetGraph = &program.epilogue;
  } else {
    const size_t paramIdx = static_cast<size_t>(outputIndex - 1);
    if (paramIdx >= program.paramOutputs.size() || !program.paramOutputs[paramIdx].direct ||
        program.paramOutputs[paramIdx].term.empty())
      return decline(&row, laneEngine, outputIndex, "the norm program has no direct parameter output at this index");
    targetGraph = &program.paramOutputs[paramIdx].term;
  }

  const DataType storage = output->dataType();
  if (!DataTypeUtils::isR(storage))
    return decline(&row, laneEngine, outputIndex, "the output is not floating point");

  RegisteredLaneTables tables;
  const RegisteredLaneTables* lane = nullptr;
  if (laneEngine != nullptr) {
    if (!findLaneTables(laneEngine, tables))
      return decline(&row, laneEngine, outputIndex,
                     std::string("lane ") + laneEngine + " registers no KernelLane tables");
    lane = &tables;
  }

  size_t totalLeaves = 0;
  std::vector<std::vector<double>> mapLeafUlps(program.passes.size());
  std::vector<std::vector<double>> finLeafUlps(program.passes.size());
  for (size_t q = 0; q < program.passes.size(); ++q) {
    mapLeafUlps[q] = leafUlpTableFor(program.passes[q].map, lane, storage, totalLeaves);
    finLeafUlps[q] = leafUlpTableFor(program.passes[q].finalize, lane, storage, totalLeaves);
  }
  const std::vector<double> outLeafUlps = leafUlpTableFor(*targetGraph, lane, storage, totalLeaves);
  if (totalLeaves == 0) return decline(&row, laneEngine, outputIndex, "no declared-approximate leaf");

  const LongType cols = contract.count;
  if (cols <= 0 || length <= 0 || length % cols != 0)
    return decline(&row, laneEngine, outputIndex, "normRowEnvelope output length does not divide by row length");
  const size_t rows = static_cast<size_t>(length / cols);
  const size_t colCount = static_cast<size_t>(cols);
  const size_t total = static_cast<size_t>(length);

  if (contract.dataSrc < 0 || static_cast<size_t>(contract.dataSrc) >= call.inputs.size() ||
      call.inputs[static_cast<size_t>(contract.dataSrc)] == nullptr)
    return decline(&row, laneEngine, outputIndex, "the call binds no data operand");
  std::vector<double> dataVals;
  readArrayCOrder(call.inputs[static_cast<size_t>(contract.dataSrc)], dataVals);
  if (dataVals.size() != total)
    return decline(&row, laneEngine, outputIndex, "data operand length differs from output length");

  std::vector<std::vector<double>> paramVals(contract.params.size());
  for (size_t p = 0; p < contract.params.size(); ++p) {
    const int src = contract.params[p].src;
    if (src < 0 || static_cast<size_t>(src) >= call.inputs.size() || call.inputs[static_cast<size_t>(src)] == nullptr)
      return decline(&row, laneEngine, outputIndex, "a norm parameter operand is unbound");
    readArrayCOrder(call.inputs[static_cast<size_t>(src)], paramVals[p]);
  }
  const auto paramAt = [&](size_t p, size_t r, size_t c, double& outVal) -> bool {
    const std::vector<double>& v = paramVals[p];
    if (v.size() == total) {
      outVal = v[r * colCount + c];
      return true;
    }
    if (v.size() == rows) {
      outVal = v[r];
      return true;
    }
    if (v.size() == colCount) {
      outVal = v[c];
      return true;
    }
    if (v.size() == 1) {
      outVal = v[0];
      return true;
    }
    return false;
  };

  const size_t numPasses = program.passes.size();
  const int streams = std::max(1, program.streams);
  std::vector<double> radius(total, 0.0);
  for (size_t r = 0; r < rows; ++r) {
    std::vector<RadiusValue> passValues(numPasses);
    for (size_t q = 0; q < numPasses; ++q) {
      const ReducePass& pass = program.passes[q];
      if (pass.monoid != ReduceMonoid::SUM && pass.monoid != ReduceMonoid::MAX)
        return decline(&row, laneEngine, outputIndex, "normRowEnvelope supports SUM and MAX passes only");
      RadiusValue acc{pass.start, 0.0};
      std::vector<RadiusValue> mapInputs(static_cast<size_t>(streams) + q);
      for (size_t prev = 0; prev < q; ++prev) mapInputs[static_cast<size_t>(streams) + prev] = passValues[prev];
      for (size_t c = 0; c < colCount; ++c) {
        mapInputs[0] = RadiusValue{dataVals[r * colCount + c], 0.0};
        for (int s = 1; s < streams; ++s) {
          double pv = 0.0;
          if (static_cast<size_t>(s - 1) >= paramVals.size() || !paramAt(static_cast<size_t>(s - 1), r, c, pv))
            return decline(&row, laneEngine, outputIndex, "normRowEnvelope could not index stream parameter");
          mapInputs[static_cast<size_t>(s)] = RadiusValue{pv, 0.0};
        }
        RadiusValue term;
        const std::string why =
            intervalOf(pass.map, mapInputs, contract.scalars, "a norm pass map", term, &mapLeafUlps[q], storage);
        if (!why.empty()) return decline(&row, laneEngine, outputIndex, why);
        if (pass.monoid == ReduceMonoid::SUM) {
          acc.value += term.value;
          if (std::isfinite(term.value) && std::isfinite(acc.value))
            acc.radius += term.radius;
          else if (!std::isfinite(acc.value))
            acc.radius = 0.0;
        } else {
          if (std::isnan(term.value) || std::isnan(acc.value)) {
            acc = RadiusValue{std::numeric_limits<double>::quiet_NaN(), 0.0};
          } else if (term.value > acc.value) {
            acc = term;
          } else if (term.value == acc.value) {
            acc.radius = std::max(acc.radius, term.radius);
          }
        }
      }
      if (pass.finalize.empty()) {
        passValues[q] = acc;
      } else {
        std::vector<RadiusValue> finInputs(1 + q);
        finInputs[0] = acc;
        for (size_t prev = 0; prev < q; ++prev) finInputs[1 + prev] = passValues[prev];
        RadiusValue finalized;
        const std::string why = intervalOf(pass.finalize, finInputs, contract.scalars, "a norm pass finalize",
                                           finalized, &finLeafUlps[q], storage);
        if (!why.empty()) return decline(&row, laneEngine, outputIndex, why);
        passValues[q] = finalized;
      }
    }

    const size_t epilogueInputCount =
        1 + numPasses + contract.params.size() + (program.positionInput ? static_cast<size_t>(1) : 0);
    std::vector<RadiusValue> outInputs(epilogueInputCount);
    for (size_t q = 0; q < numPasses; ++q) outInputs[1 + q] = passValues[q];
    for (size_t c = 0; c < colCount; ++c) {
      outInputs[0] = RadiusValue{dataVals[r * colCount + c], 0.0};
      for (size_t p = 0; p < contract.params.size(); ++p) {
        double pv = 0.0;
        if (!paramAt(p, r, c, pv))
          return decline(&row, laneEngine, outputIndex, "normRowEnvelope could not index epilogue parameter");
        outInputs[1 + numPasses + p] = RadiusValue{pv, 0.0};
      }
      if (program.positionInput) outInputs[1 + numPasses + contract.params.size()] = RadiusValue{static_cast<double>(c), 0.0};
      RadiusValue rv;
      const std::string why =
          intervalOf(*targetGraph, outInputs, contract.scalars, "the norm output epilogue", rv, &outLeafUlps, storage);
      if (!why.empty()) return decline(&row, laneEngine, outputIndex, why);
      radius[r * colCount + c] = std::isfinite(rv.value) && std::isfinite(rv.radius) ? rv.radius : 0.0;
    }
  }

  const std::string verdict = evaluateEagerCallOnReferenceLane(call);
  if (!verdict.empty()) return decline(&row, laneEngine, outputIndex, verdict);
  std::copy(radius.begin(), radius.end(), envelope);
  return "";
}

// Per-element leaf envelope for RECURRENT_SCAN (mamba2_ssm) when the lane's transcendental evaluator
// (e.g. OpenVINO OPENVINO_JIT exp) introduces a declared per-step ULP deviation that propagates through
// the sequential state recurrence and cancels in the output dot product.
std::string recurrentScanRowEnvelope(const EagerInvocation& call, const KernelSpec& row, const char* laneEngine,
                                     int outputIndex, NDArray* output, double* envelope, LongType length) {
  const std::string alias = aliasDecline(call);
  if (!alias.empty()) return decline(&row, laneEngine, outputIndex, alias);
  const DataType storage = output->dataType();
  if (!DataTypeUtils::isR(storage)) return decline(&row, laneEngine, outputIndex, "the output is not floating point");
  if (row.recurrentScanExpansion != RecurrentScanExpansion::MAMBA2_SSM)
    return decline(&row, laneEngine, outputIndex, "recurrentScanRowEnvelope handles mamba2_ssm");
  if (outputIndex < 0 || outputIndex > 1)
    return decline(&row, laneEngine, outputIndex, "mamba2_ssm has outputs 0 (y) and 1 (stateOut)");

  RegisteredLaneTables tables;
  const RegisteredLaneTables* lane = nullptr;
  if (laneEngine != nullptr) {
    if (!findLaneTables(laneEngine, tables))
      return decline(&row, laneEngine, outputIndex, std::string("lane ") + laneEngine + " registers no KernelLane tables");
    lane = &tables;
  }
  const SlotDescriptor described = describeEager(DeviceProfile{}, call);
  const RecurrentScanContract contract = describeRecurrentScanContract(described);
  if (!contract.reason.empty())
    return decline(&row, laneEngine, outputIndex, "the recurrent scan contract: " + contract.reason);
  const DataType accType = recurrentScanComputeType(recurrentScanProgramOf(row), storage);
  const RecurrentScanProgram program = recurrentScanProgramOf(row, accType);
  if (!program.ok()) return decline(&row, laneEngine, outputIndex, "the recurrent scan program: " + program.error);

  size_t leafCount = 0;
  const std::vector<double> decayUlps = leafUlpTableFor(program.decay, lane, storage, leafCount);
  if (leafCount == 0) return decline(&row, laneEngine, outputIndex, "no declared-approximate leaf");

  const LongType B = contract.batch, H = contract.heads, L = contract.seqLen, N = contract.r, P = contract.c;
  const LongType D = H * P;
  auto readOpt = [&](int src, std::vector<double>& dst) -> bool {
    if (src < 0 || static_cast<size_t>(src) >= call.inputs.size() || call.inputs[static_cast<size_t>(src)] == nullptr)
      return false;
    readArrayCOrder(call.inputs[static_cast<size_t>(src)], dst);
    return true;
  };
  std::vector<double> xVals, aVals, bVals, cVals, dtVals, skipVals, stateInVals;
  if (!readOpt(contract.colSrc, xVals) || !readOpt(contract.decaySrc, aVals) ||
      !readOpt(contract.rowSrc, bVals) || !readOpt(contract.outWeightSrc, cVals) ||
      !readOpt(contract.decayScaleSrc, dtVals))
    return decline(&row, laneEngine, outputIndex, "missing mamba2_ssm operand");
  const bool hasSkip = contract.hasSkip && readOpt(contract.skipSrc, skipVals);
  const bool hasStateIn = contract.hasStateIn && readOpt(contract.stateInSrc, stateInVals);

  const std::vector<double> noScalars;
  auto addPerturbed = [&](const RadiusValue& lhs, const RadiusValue& rhs) -> RadiusValue {
    const double val = lhs.value + rhs.value;
    if (!std::isfinite(val)) return RadiusValue{val, 0.0};
    const double rad = lhs.radius + rhs.radius;
    return RadiusValue{val, rad > 0.0 ? rad + 0.5 * latticeSpacing(val, accType) : 0.0};
  };
  auto mulPerturbed = [&](const RadiusValue& lhs, const RadiusValue& rhs) -> RadiusValue {
    const double val = lhs.value * rhs.value;
    if (!std::isfinite(val)) return RadiusValue{val, 0.0};
    const double rad = scaledRadius(lhs.value, rhs.radius) + scaledRadius(rhs.value, lhs.radius) +
                       lhs.radius * rhs.radius;
    return RadiusValue{val, rad > 0.0 ? rad + 0.5 * latticeSpacing(val, accType) : 0.0};
  };

  std::vector<double> yRad(static_cast<size_t>(B * L * D), 0.0);
  std::vector<double> stateRad(static_cast<size_t>(B * H * N * P), 0.0);
  std::vector<RadiusValue> state(static_cast<size_t>(N * P));
  for (LongType b = 0; b < B; ++b) {
    for (LongType h = 0; h < H; ++h) {
      for (LongType n = 0; n < N; ++n) {
        for (LongType p = 0; p < P; ++p) {
          const double init = hasStateIn ? stateInVals[static_cast<size_t>((((b * H + h) * N + n) * P + p))] : 0.0;
          state[static_cast<size_t>(n * P + p)] = RadiusValue{init, 0.0};
        }
      }
      for (LongType t = 0; t < L; ++t) {
        const double aVal = aVals[static_cast<size_t>(h)];
        const double dtVal = dtVals[static_cast<size_t>((b * L + t) * H + h)];
        RadiusValue decay;
        const std::string why = intervalOf(program.decay, {RadiusValue{aVal, 0.0}, RadiusValue{dtVal, 0.0}}, noScalars,
                                           "mamba2_ssm decay", decay, &decayUlps, storage);
        if (!why.empty()) return decline(&row, laneEngine, outputIndex, why);
        for (LongType n = 0; n < N; ++n) {
          const double bVal = bVals[static_cast<size_t>((b * L + t) * N + n)];
          const RadiusValue rowV{bVal * dtVal, 0.0};
          for (LongType p = 0; p < P; ++p) {
            const double xVal = xVals[static_cast<size_t>((b * L + t) * D + h * P + p)];
            RadiusValue& st = state[static_cast<size_t>(n * P + p)];
            st = addPerturbed(mulPerturbed(decay, st), RadiusValue{rowV.value * xVal, 0.0});
          }
        }
        for (LongType p = 0; p < P; ++p) {
          RadiusValue acc{0.0, 0.0};
          for (LongType n = 0; n < N; ++n) {
            const double cVal = cVals[static_cast<size_t>((b * L + t) * N + n)];
            acc = addPerturbed(acc, mulPerturbed(RadiusValue{cVal, 0.0}, state[static_cast<size_t>(n * P + p)]));
          }
          if (hasSkip) {
            const double xVal = xVals[static_cast<size_t>((b * L + t) * D + h * P + p)];
            acc = addPerturbed(acc, RadiusValue{skipVals[static_cast<size_t>(h)] * xVal, 0.0});
          }
          yRad[static_cast<size_t>((b * L + t) * D + h * P + p)] =
              std::isfinite(acc.value) && std::isfinite(acc.radius) ? acc.radius : 0.0;
        }
      }
      for (LongType n = 0; n < N; ++n) {
        for (LongType p = 0; p < P; ++p) {
          const RadiusValue& st = state[static_cast<size_t>(n * P + p)];
          stateRad[static_cast<size_t>((((b * H + h) * N + n) * P + p))] =
              std::isfinite(st.value) && std::isfinite(st.radius) ? st.radius : 0.0;
        }
      }
    }
  }
  const std::vector<double>& chosen = outputIndex == 0 ? yRad : stateRad;
  if (static_cast<LongType>(chosen.size()) != length)
    return decline(&row, laneEngine, outputIndex, "mamba2_ssm envelope length mismatch");
  const std::string verdict = evaluateEagerCallOnReferenceLane(call);
  if (!verdict.empty()) return decline(&row, laneEngine, outputIndex, verdict);
  std::copy(chosen.begin(), chosen.end(), envelope);
  return "";
}

// Per-element leaf envelope for DENSE_RECURRENCE (static_rnn, dynamic_rnn, gru, lstmLayer) when a lane's
// transcendental evaluator (e.g. OpenVINO OPENVINO_JIT exp/tanh) introduces declared per-step activation
// deviations that propagate through the recurrent weight matrix and cancel across timesteps.
std::string denseRecurrenceRowEnvelope(const EagerInvocation& call, const KernelSpec& row, const char* laneEngine,
                                       int outputIndex, NDArray* output, double* envelope, LongType length) {
  const std::string alias = aliasDecline(call);
  if (!alias.empty()) return decline(&row, laneEngine, outputIndex, alias);
  const DataType storage = output->dataType();
  if (!DataTypeUtils::isR(storage)) return decline(&row, laneEngine, outputIndex, "the output is not floating point");

  RegisteredLaneTables tables;
  const RegisteredLaneTables* lane = nullptr;
  if (laneEngine != nullptr) {
    if (!findLaneTables(laneEngine, tables))
      return decline(&row, laneEngine, outputIndex, std::string("lane ") + laneEngine + " registers no KernelLane tables");
    lane = &tables;
  }
  const SlotDescriptor described = describeEager(DeviceProfile{}, call);
  const DenseRecurrenceContract contract = describeDenseRecurrenceContract(described);
  if (!contract.supported())
    return decline(&row, laneEngine, outputIndex, "the dense recurrence contract: " + contract.reason);
  const DenseRecurrenceProgram& program = contract.program;
  if (program.kind != DenseRecurrenceOpKind::ELMAN_RNN && program.kind != DenseRecurrenceOpKind::GRU &&
      program.kind != DenseRecurrenceOpKind::LSTM_LAYER)
    return decline(&row, laneEngine, outputIndex, "denseRecurrenceRowEnvelope handles ELMAN_RNN, GRU and LSTM_LAYER");
  if (program.inputProjectionTransposeB)
    return decline(&row, laneEngine, outputIndex, "denseRecurrenceRowEnvelope expects untransposed Wx");

  size_t leafCount = 0;
  const std::vector<double> gateUlps =
      program.gateActivation.empty() ? std::vector<double>{}
                                     : leafUlpTableFor(program.gateActivation, lane, storage, leafCount);
  const std::vector<double> cellUlps =
      program.cellActivation.empty() ? std::vector<double>{}
                                     : leafUlpTableFor(program.cellActivation, lane, storage, leafCount);
  const std::vector<double> outUlps =
      !program.hasOutActivation || program.outActivation.empty()
          ? std::vector<double>{}
          : leafUlpTableFor(program.outActivation, lane, storage, leafCount);
  if (leafCount == 0) return decline(&row, laneEngine, outputIndex, "no declared-approximate leaf");

  auto getInput = [&](int src) -> NDArray* {
    if (src < 0 || static_cast<size_t>(src) >= call.inputs.size()) return nullptr;
    return call.inputs[static_cast<size_t>(src)];
  };
  NDArray* xArr = getInput(contract.xSrc);
  NDArray* wxArr = getInput(contract.wxSrc);
  NDArray* whArr = getInput(contract.whSrc);
  if (xArr == nullptr || wxArr == nullptr || whArr == nullptr || xArr->rankOf() != 3)
    return decline(&row, laneEngine, outputIndex, "missing dense recurrence operands");

  const bool bidirectional = contract.direction == DenseRecurrenceDirection::BIDIRECTIONAL_SUM ||
                             contract.direction == DenseRecurrenceDirection::BIDIRECTIONAL_CONCAT ||
                             contract.direction == DenseRecurrenceDirection::BIDIRECTIONAL_EXTRA_DIM;
  const bool backward = contract.direction == DenseRecurrenceDirection::BACKWARD;
  const int passCount = bidirectional ? 2 : 1;

  LongType T = 0, B = 0, In = 0;
  if (contract.dataFormat == DenseRecurrenceDataFormat::NTS) {
    B = xArr->sizeAt(0);
    T = xArr->sizeAt(1);
    In = xArr->sizeAt(2);
  } else if (contract.dataFormat == DenseRecurrenceDataFormat::NST) {
    B = xArr->sizeAt(0);
    In = xArr->sizeAt(1);
    T = xArr->sizeAt(2);
  } else {
    T = xArr->sizeAt(0);
    B = xArr->sizeAt(1);
    In = xArr->sizeAt(2);
  }
  const LongType H = whArr->sizeAt(bidirectional ? 1 : 0);
  const int G = program.numGates;
  const DataType accType = program.accumulatorType != DataType::UNKNOWN ? program.accumulatorType : storage;

  std::vector<double> xVals, wxVals, whVals, bVals, bRcVals, wpVals, hInitVals, cInitVals, seqLenVals;
  readArrayCOrder(xArr, xVals);
  readArrayCOrder(wxArr, wxVals);
  readArrayCOrder(whArr, whVals);
  const bool hasBias = getInput(contract.bSrc) != nullptr;
  if (hasBias) readArrayCOrder(getInput(contract.bSrc), bVals);
  const bool hasBRc = getInput(contract.bRcSrc) != nullptr;
  if (hasBRc) readArrayCOrder(getInput(contract.bRcSrc), bRcVals);
  const bool hasWp = program.hasPeephole && getInput(contract.wpSrc) != nullptr;
  if (hasWp) readArrayCOrder(getInput(contract.wpSrc), wpVals);
  const bool hasHInit = getInput(contract.hISrc) != nullptr;
  if (hasHInit) readArrayCOrder(getInput(contract.hISrc), hInitVals);
  const bool hasCInit = getInput(contract.cISrc) != nullptr;
  if (hasCInit) readArrayCOrder(getInput(contract.cISrc), cInitVals);
  const bool hasSeqLen = getInput(contract.seqLenMaskSrc) != nullptr;
  if (hasSeqLen) readArrayCOrder(getInput(contract.seqLenMaskSrc), seqLenVals);

  const bool lstm = program.kind == DenseRecurrenceOpKind::LSTM_LAYER;
  const bool gru = program.kind == DenseRecurrenceOpKind::GRU;
  const std::vector<double> noScalars;

  auto xAt = [&](LongType t, LongType b, LongType k) -> double {
    if (contract.dataFormat == DenseRecurrenceDataFormat::NTS) return xVals[static_cast<size_t>((b * T + t) * In + k)];
    if (contract.dataFormat == DenseRecurrenceDataFormat::NST) return xVals[static_cast<size_t>((b * In + k) * T + t)];
    return xVals[static_cast<size_t>((t * B + b) * In + k)];
  };
  auto wxAt = [&](int pass, LongType k, int gate, LongType u) -> double {
    const LongType col = gate * H + u;
    const LongType stride = In * G * H;
    return wxVals[static_cast<size_t>(pass * stride + k * (G * H) + col)];
  };
  auto whAt = [&](int pass, LongType k, int gate, LongType u) -> double {
    const LongType col = gate * H + u;
    const LongType stride = H * G * H;
    return whVals[static_cast<size_t>(pass * stride + k * (G * H) + col)];
  };
  auto biasAt = [&](int pass, int rowIdx, LongType u) -> double {
    if (!hasBias) return 0.0;
    const LongType width = contract.splitBias ? 2 * H : G * H;
    return bVals[static_cast<size_t>(pass * width + rowIdx * H + u)];
  };
  auto bRcAt = [&](int pass, LongType u) -> double {
    return hasBRc ? bRcVals[static_cast<size_t>(pass * H + u)] : 0.0;
  };
  auto wpAt = [&](int pass, int wpGate, LongType u) -> double {
    return hasWp ? wpVals[static_cast<size_t>(pass * (3 * H) + wpGate * H + u)] : 0.0;
  };
  auto addR = [&](const RadiusValue& lhs, const RadiusValue& rhs) -> RadiusValue {
    const double val = lhs.value + rhs.value;
    if (!std::isfinite(val)) return RadiusValue{val, 0.0};
    const double rad = lhs.radius + rhs.radius;
    return RadiusValue{val, rad > 0.0 ? rad + 0.5 * latticeSpacing(val, accType) : 0.0};
  };
  auto mulR = [&](const RadiusValue& lhs, const RadiusValue& rhs) -> RadiusValue {
    const double val = lhs.value * rhs.value;
    if (!std::isfinite(val)) return RadiusValue{val, 0.0};
    const double rad = scaledRadius(lhs.value, rhs.radius) + scaledRadius(rhs.value, lhs.radius) +
                       lhs.radius * rhs.radius;
    return RadiusValue{val, rad > 0.0 ? rad + 0.5 * latticeSpacing(val, accType) : 0.0};
  };

  // Output buffers: full sequence h, lastH, lastC.
  const LongType hOutWidth =
      (bidirectional && contract.direction == DenseRecurrenceDirection::BIDIRECTIONAL_CONCAT) ? 2 * H : H;
  const LongType hSeqLen =
      (bidirectional && contract.direction == DenseRecurrenceDirection::BIDIRECTIONAL_EXTRA_DIM) ? T * 2 * B * H
                                                                                                : T * B * hOutWidth;
  std::vector<RadiusValue> hSeq(static_cast<size_t>(hSeqLen), RadiusValue{0.0, 0.0});
  std::vector<RadiusValue> hLast(static_cast<size_t>(passCount * B * H), RadiusValue{0.0, 0.0});
  std::vector<RadiusValue> cLast(static_cast<size_t>(passCount * B * H), RadiusValue{0.0, 0.0});

  auto hSeqIndex = [&](LongType t, int pass, LongType b, LongType u) -> size_t {
    if (bidirectional && contract.direction == DenseRecurrenceDirection::BIDIRECTIONAL_EXTRA_DIM)
      return static_cast<size_t>(((t * 2 + pass) * B + b) * H + u);
    const LongType col =
        (bidirectional && contract.direction == DenseRecurrenceDirection::BIDIRECTIONAL_CONCAT && pass == 1) ? H + u : u;
    if (contract.dataFormat == DenseRecurrenceDataFormat::NTS)
      return static_cast<size_t>((b * T + t) * hOutWidth + col);
    if (contract.dataFormat == DenseRecurrenceDataFormat::NST)
      return static_cast<size_t>((b * hOutWidth + col) * T + t);
    return static_cast<size_t>((t * B + b) * hOutWidth + col);
  };

  for (int pass = 0; pass < passCount; ++pass) {
    const bool passBackward = backward || (bidirectional && pass == 1);
    std::vector<RadiusValue> hCur(static_cast<size_t>(B * H), RadiusValue{0.0, 0.0});
    std::vector<RadiusValue> cCur(static_cast<size_t>(B * H), RadiusValue{0.0, 0.0});
    for (LongType b = 0; b < B; ++b) {
      for (LongType u = 0; u < H; ++u) {
        const size_t idx = static_cast<size_t>(b * H + u);
        if (hasHInit) hCur[idx] = RadiusValue{hInitVals[static_cast<size_t>((pass * B + b) * H + u)], 0.0};
        if (lstm && hasCInit) cCur[idx] = RadiusValue{cInitVals[static_cast<size_t>((pass * B + b) * H + u)], 0.0};
      }
    }

    for (LongType t = 0; t < T; ++t) {
      std::vector<RadiusValue> hNext = hCur;
      std::vector<RadiusValue> cNext = cCur;
      for (LongType b = 0; b < B; ++b) {
        const LongType limit = hasSeqLen ? static_cast<LongType>(seqLenVals[static_cast<size_t>(b)]) : T;
        const bool live = !hasSeqLen || t < limit;
        LongType time = t;
        if (passBackward) {
          time = (bidirectional && hasSeqLen) ? (live ? (limit - 1 - t) : t) : (T - 1 - t);
        }
        if (!live) {
          if (bidirectional && contract.direction == DenseRecurrenceDirection::BIDIRECTIONAL_SUM && pass == 1) {
            // pass 1 adds 0, leaving pass 0 untouched
          } else {
            for (LongType u = 0; u < H; ++u) hSeq[hSeqIndex(time, pass, b, u)] = RadiusValue{0.0, 0.0};
          }
          continue;
        }

        // x-side sums per gate
        std::vector<RadiusValue> xSum(static_cast<size_t>(G * H), RadiusValue{0.0, 0.0});
        for (int gIdx = 0; gIdx < G; ++gIdx) {
          for (LongType u = 0; u < H; ++u) {
            double s = 0.0;
            for (LongType k = 0; k < In; ++k) s += xAt(time, b, k) * wxAt(pass, k, gIdx, u);
            if (!lstm && hasBias) s += biasAt(pass, gIdx, u);
            xSum[static_cast<size_t>(gIdx * H + u)] = RadiusValue{s, 0.0};
          }
        }

        auto computeHSum = [&](const std::vector<RadiusValue>& vec, int gIdx, LongType u) -> RadiusValue {
          RadiusValue acc{0.0, 0.0};
          for (LongType k = 0; k < H; ++k) {
            acc = addR(acc, mulR(vec[static_cast<size_t>(k)], RadiusValue{whAt(pass, k, gIdx, u), 0.0}));
          }
          return acc;
        };

        std::vector<RadiusValue> hRow(static_cast<size_t>(H));
        for (LongType k = 0; k < H; ++k) hRow[static_cast<size_t>(k)] = hCur[static_cast<size_t>(b * H + k)];

        if (lstm) {
          for (LongType u = 0; u < H; ++u) {
            const size_t idx = static_cast<size_t>(b * H + u);
            RadiusValue pre[4];
            for (int gIdx = 0; gIdx < 4; ++gIdx) {
              pre[gIdx] = addR(xSum[static_cast<size_t>(gIdx * H + u)], computeHSum(hRow, gIdx, u));
              if (hasBias) pre[gIdx] = addR(pre[gIdx], RadiusValue{biasAt(pass, gIdx, u), 0.0});
            }
            if (hasWp) {
              pre[0] = addR(pre[0], mulR(cCur[idx], RadiusValue{wpAt(pass, 0, u), 0.0}));
              pre[1] = addR(pre[1], mulR(cCur[idx], RadiusValue{wpAt(pass, 1, u), 0.0}));
            }
            RadiusValue ig, fg, cg, cSt, og, actC, outV;
            std::string why = intervalOf(program.gateActivation, {pre[0]}, program.gateScalars, "lstm i", ig, &gateUlps, storage);
            if (why.empty()) why = intervalOf(program.gateActivation, {pre[1]}, program.gateScalars, "lstm f", fg, &gateUlps, storage);
            if (why.empty()) why = intervalOf(program.cellActivation, {pre[2]}, program.cellScalars, "lstm g", cg, &cellUlps, storage);
            if (why.empty()) why = intervalOf(program.stateCombine, {ig, fg, cg, cCur[idx]}, program.stateScalars, "lstm c", cSt, nullptr, storage);
            if (!why.empty()) return decline(&row, laneEngine, outputIndex, why);
            if (hasWp) pre[3] = addR(pre[3], mulR(cSt, RadiusValue{wpAt(pass, 2, u), 0.0}));
            why = intervalOf(program.gateActivation, {pre[3]}, program.gateScalars, "lstm o", og, &gateUlps, storage);
            if (why.empty()) {
              if (program.hasOutActivation)
                why = intervalOf(program.outActivation, {cSt}, program.outScalars, "lstm outAct", actC, &outUlps, storage);
              else
                actC = cSt;
            }
            if (why.empty()) {
              if (program.hasOutputCombine)
                why = intervalOf(program.outputCombine, {og, actC}, noScalars, "lstm h", outV, nullptr, storage);
              else
                outV = actC;
            }
            if (!why.empty()) return decline(&row, laneEngine, outputIndex, why);
            cNext[idx] = cSt;
            hNext[idx] = outV;
            const size_t seqIdx = hSeqIndex(time, pass, b, u);
            hSeq[seqIdx] = (bidirectional && contract.direction == DenseRecurrenceDirection::BIDIRECTIONAL_SUM && pass == 1)
                               ? addR(hSeq[seqIdx], outV)
                               : outV;
          }
        } else if (gru) {
          std::vector<RadiusValue> rGate(static_cast<size_t>(H)), uGate(static_cast<size_t>(H));
          for (LongType u = 0; u < H; ++u) {
            const RadiusValue preR = addR(xSum[static_cast<size_t>(0 * H + u)], computeHSum(hRow, 0, u));
            const RadiusValue preU = addR(xSum[static_cast<size_t>(1 * H + u)], computeHSum(hRow, 1, u));
            std::string why = intervalOf(program.gateActivation, {preR}, program.gateScalars, "gru r", rGate[static_cast<size_t>(u)], &gateUlps, storage);
            if (why.empty()) why = intervalOf(program.gateActivation, {preU}, program.gateScalars, "gru u", uGate[static_cast<size_t>(u)], &gateUlps, storage);
            if (!why.empty()) return decline(&row, laneEngine, outputIndex, why);
          }
          std::vector<RadiusValue> gatedPrev;
          if (program.hasCandidateRecurrentProjection) {
            gatedPrev.resize(static_cast<size_t>(H));
            for (LongType k = 0; k < H; ++k) gatedPrev[static_cast<size_t>(k)] = mulR(hRow[static_cast<size_t>(k)], rGate[static_cast<size_t>(k)]);
          }
          for (LongType u = 0; u < H; ++u) {
            const size_t idx = static_cast<size_t>(b * H + u);
            RadiusValue cand, hSt;
            std::string why;
            if (program.hasCandidateRecurrentProjection) {
              const RadiusValue gh = computeHSum(gatedPrev, 2, u);
              std::vector<RadiusValue> cIn{xSum[static_cast<size_t>(2 * H + u)], gh};
              if (hasBRc) cIn.push_back(RadiusValue{bRcAt(pass, u), 0.0});
              why = intervalOf(program.cellActivation, cIn, program.cellScalars, "gru c", cand, &cellUlps, storage);
            } else {
              RadiusValue rh = computeHSum(hRow, 2, u);
              if (hasBRc) rh = addR(rh, RadiusValue{bRcAt(pass, u), 0.0});
              why = intervalOf(program.cellActivation, {xSum[static_cast<size_t>(2 * H + u)], rh, rGate[static_cast<size_t>(u)]},
                               program.cellScalars, "gru c", cand, &cellUlps, storage);
            }
            if (why.empty()) why = intervalOf(program.stateCombine, {uGate[static_cast<size_t>(u)], cand, hCur[idx]}, program.stateScalars, "gru h", hSt, nullptr, storage);
            if (!why.empty()) return decline(&row, laneEngine, outputIndex, why);
            hNext[idx] = hSt;
            hSeq[hSeqIndex(time, pass, b, u)] = hSt;
          }
        } else {
          // ELMAN_RNN
          for (LongType u = 0; u < H; ++u) {
            const size_t idx = static_cast<size_t>(b * H + u);
            const RadiusValue rh = computeHSum(hRow, 0, u);
            std::vector<RadiusValue> cIn{xSum[static_cast<size_t>(u)], rh};
            if (hasBias) cIn.push_back(RadiusValue{biasAt(pass, 1, u), 0.0});
            RadiusValue ht;
            const std::string why = intervalOf(program.cellActivation, cIn, program.cellScalars, "elman h", ht, &cellUlps, storage);
            if (!why.empty()) return decline(&row, laneEngine, outputIndex, why);
            hNext[idx] = ht;
            hSeq[hSeqIndex(time, pass, b, u)] = ht;
          }
        }
      }
      hCur.swap(hNext);
      if (lstm) cCur.swap(cNext);
    }

    for (LongType b = 0; b < B; ++b) {
      const bool nonEmpty = !hasSeqLen || static_cast<LongType>(seqLenVals[static_cast<size_t>(b)]) > 0;
      for (LongType u = 0; u < H; ++u) {
        const size_t srcIdx = static_cast<size_t>(b * H + u);
        const size_t dstIdx = static_cast<size_t>((pass * B + b) * H + u);
        hLast[dstIdx] = (lstm && !nonEmpty) ? RadiusValue{0.0, 0.0} : hCur[srcIdx];
        if (lstm) cLast[dstIdx] = !nonEmpty ? RadiusValue{0.0, 0.0} : cCur[srcIdx];
      }
    }
  }

  const std::vector<RadiusValue>* target = nullptr;
  const int numInputs = static_cast<int>(described.inputs.size());
  const int outSlotId = numInputs + outputIndex;
  if (outSlotId == contract.outSlot) target = &hSeq;
  else if (contract.hasLastH && outSlotId == contract.lastHSlot) target = &hLast;
  else if (contract.hasLastC && outSlotId == contract.lastCSlot) target = &cLast;
  if (target == nullptr || static_cast<LongType>(target->size()) != length)
    return decline(&row, laneEngine, outputIndex, "denseRecurrenceRowEnvelope output slot mismatch");

  const std::string verdict = evaluateEagerCallOnReferenceLane(call);
  if (!verdict.empty()) return decline(&row, laneEngine, outputIndex, verdict);
  for (LongType i = 0; i < length; ++i) {
    const RadiusValue& rv = (*target)[static_cast<size_t>(i)];
    envelope[i] = (std::isfinite(rv.value) && std::isfinite(rv.radius)) ? rv.radius : 0.0;
  }
  return "";
}

}  // namespace

std::string evaluateLeafEnvelopeOnReferenceLane(const EagerInvocation& call, const char* laneEngine, int outputIndex,
                                                double* envelope, LongType length) {
  if (envelope == nullptr) THROW_EXCEPTION("evaluateLeafEnvelopeOnReferenceLane: no envelope buffer was supplied");
  if (outputIndex < 0 || static_cast<size_t>(outputIndex) >= call.outputs.size() ||
      call.outputs[static_cast<size_t>(outputIndex)] == nullptr)
    THROW_EXCEPTION("evaluateLeafEnvelopeOnReferenceLane: outputIndex names no output of the call");
  NDArray* output = call.outputs[static_cast<size_t>(outputIndex)];
  if (length != output->lengthOf())
    THROW_EXCEPTION((std::string("evaluateLeafEnvelopeOnReferenceLane: the envelope buffer holds ") +
                     std::to_string(length) + " element(s), the output holds " + std::to_string(output->lengthOf()))
                        .c_str());

  const KernelSpec* row = eagerRow(call);
  if (row == nullptr) return decline(row, laneEngine, outputIndex, "the call resolves to no registered KernelSpec row");
  // A RowGraph row that contracts through nodes that are not linear is answered by its composite error envelope
  // (ReferenceLaneHarness.h): the radius its own graph propagates around native's walk of it. It never declines.
  if (rowUsesCompositeEnvelope(*row))
    return compositeEnvelopeOfEagerCall(call, *row, laneEngine, outputIndex, envelope, length);
  // A loss-reduction row's expressions are its authored element programs, walked one by one and carried through the
  // row's own weighting and reduction (lossRowEnvelope).
  if (row->lossReductionAuthored.present())
    return lossRowEnvelope(call, *row, laneEngine, outputIndex, output, envelope, length);
  if (!row->hasBody && (row->normAuthored.present() || row->normExpansion != NormExpansion::NONE))
    return normRowEnvelope(call, *row, laneEngine, outputIndex, output, envelope, length);
  if (!row->hasBody && row->recurrentScanExpansion != RecurrentScanExpansion::NONE)
    return recurrentScanRowEnvelope(call, *row, laneEngine, outputIndex, output, envelope, length);
  if (!row->hasBody && row->denseRecurrenceExpansion != DenseRecurrenceExpansion::NONE)
    return denseRecurrenceRowEnvelope(call, *row, laneEngine, outputIndex, output, envelope, length);
  if (!row->hasBody) return decline(row, laneEngine, outputIndex, "the row has no expression body");

  RegisteredLaneTables tables;
  const RegisteredLaneTables* lane = nullptr;
  if (laneEngine != nullptr) {
    if (!findLaneTables(laneEngine, tables))
      return decline(row, laneEngine, outputIndex, std::string("lane ") + laneEngine + " registers no KernelLane tables");
    lane = &tables;
  }
  // The composed leaves and the lane's vendor-evaluated ones (TranscendentalUlpBounds.h) at the output's own dtype:
  // the vendor bound is declared per output dtype, and a lane without a declared evaluator contributes none.
  const std::vector<ApproximateLeaf> leaves = declaredApproximateLeaves(row->body, lane, output->dataType());
  if (leaves.empty()) return decline(row, laneEngine, outputIndex, "no declared-approximate leaf");

  std::string why = pointwiseRowDecline(*row, outputIndex);
  if (why.empty() && !DataTypeUtils::isR(output->dataType())) why = "the output is not floating point";
  if (why.empty() && output->lengthOf() == 0) why = "the output is empty";
  if (why.empty()) why = aliasDecline(call);
  std::vector<ApproximateLeaf> reaching;
  if (why.empty()) why = continuityDecline(row->body, row->body.outputIndex(outputIndex), leaves, reaching);
  if (!why.empty()) return decline(row, laneEngine, outputIndex, why);

  const ExprGraph& graph = row->body;
  const ExprNode* base = graph.nodes().data();
  const size_t count = graph.nodes().size();
  const DisplacedEvaluation replayCall = [&call, output, base, count](std::vector<int> steps, std::vector<uint8_t>* hit,
                                                                       std::vector<double>& values) -> std::string {
    const std::string verdict = replay(call, base, count, std::move(steps), hit);
    if (verdict.empty()) readOutput(output, values);
    return verdict;
  };
  std::vector<double> undisplaced;
  std::vector<double> reach;
  const std::string walked =
      displacementReach(row, laneEngine, outputIndex, graph, reaching, replayCall, undisplaced, reach);
  if (!walked.empty()) return walked;

  // The last undisplaced evaluation leaves the caller's outputs holding F_0.
  std::vector<double> values;
  const std::string verdict = replayCall(std::vector<int>(count, 0), nullptr, values);
  if (!verdict.empty()) return verdict;
  if (!sameValues(undisplaced, values))
    return decline(row, laneEngine, outputIndex, "the reference evaluation is not repeatable");

  std::copy(reach.begin(), reach.end(), envelope);
  return "";
}

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd
