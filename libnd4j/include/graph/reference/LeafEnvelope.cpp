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
#include <graph/kernelspec/EmissionIdentity.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/LossReductionContract.h>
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

// `graph`'s root as an RadiusValue over `inputs` (INPUT(i)) and `scalars` (SCALAR_PARAM(i)): every node the root reads
// carries the first-order-exact bound of how far its value moves when its operands move within their radii. A node
// with no rule, a perturbed value that reaches a decision, or a divisor whose radius reaches zero is rejected by name.
// A node's own rounding is the comparison's flat share, never added here.
std::string intervalOf(const ExprGraph& graph, const std::vector<RadiusValue>& inputs, const std::vector<double>& scalars,
                       const char* what, RadiusValue& result) {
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
        r = RadiusValue{-a.value, a.radius};
        break;
      case ExprOp::ABS:
        r = RadiusValue{std::fabs(a.value), a.radius};
        break;
      case ExprOp::STORAGE_ROUND:
        r = a;
        break;
      case ExprOp::CONVERT:
        if (!DataTypeUtils::isR(exprConvertTarget(node)) && a.radius != 0.0)
          return where + ": a perturbed value reaches a conversion to an integral type";
        r = a;
        break;
      case ExprOp::ADD:
        r = RadiusValue{a.value + b.value, a.radius + b.radius};
        break;
      case ExprOp::SUB:
        r = RadiusValue{a.value - b.value, a.radius + b.radius};
        break;
      case ExprOp::MUL:
        r = RadiusValue{a.value * b.value,
                     scaledRadius(a.value, b.radius) + scaledRadius(b.value, a.radius) + a.radius * b.radius};
        break;
      case ExprOp::DIV: {
        const double divisor = std::fabs(b.value);
        if (b.radius != 0.0 && !(divisor > b.radius)) return where + ": the divisor's radius reaches zero";
        const double spread = scaledRadius(a.value, b.radius) + divisor * a.radius;
        r = RadiusValue{a.value / b.value, spread == 0.0 ? 0.0 : spread / (divisor * (divisor - b.radius))};
        break;
      }
      case ExprOp::MIN:
        r = RadiusValue{std::min(a.value, b.value), std::max(a.radius, b.radius)};
        break;
      case ExprOp::MAX:
        r = RadiusValue{std::max(a.value, b.value), std::max(a.radius, b.radius)};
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
        if (a.radius != 0.0 || b.radius != 0.0) return where + ": a perturbed value reaches a decision";
        bool truth = false;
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
