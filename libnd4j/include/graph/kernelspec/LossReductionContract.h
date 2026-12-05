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

#ifndef LIBND4J_KERNELSPEC_LOSSREDUCTIONCONTRACT_H
#define LIBND4J_KERNELSPEC_LOSSREDUCTIONCONTRACT_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <string>
#include <vector>

// A loss op (ops/declarable/generic/loss/*.cpp) is the REDUCE token
// (ADR-0141 Sec 3, kernelspec/ReduceContract.h's ReducePass) plus a static
// reductionMode finalize and a weights-broadcast parameter gradient, decoded
// once for every lane:
//  - LossReductionContract: what a loss slot computes -- its predictions/
//    weights/labels operands, the weights operand's shape relationship to
//    predictions/labels, the static reductionMode (iArg0, NEVER a
//    ReduceAxesArg axis value -- every native loss op in this family reduces
//    over the WHOLE tensor, not a subset of axes, so this contract has no
//    axes field at all), and (for the _grad family) the dLdp/dLdw/dLdl
//    output slots;
//  - LossReductionProgram: the value(s) it computes, as a per-element
//    prologue (the raw, unweighted loss term), whole-tensor ReducePass(es)
//    over the weighted term (and, for reductionMode 2/3, the weights
//    themselves or their nonzero count), and one LossReductionOutput per row
//    output.
// A graph lane emits each pass to its reduction primitive exactly as
// kernelspec::NormContract's ReducePass consumer does, and each output's
// epilogue through its KernelExpr statements; an output with
// sumsToWeightsShape additionally reduces over the weights operand's own
// broadcast axes, down to the weights operand's shape, mirroring
// KernelOutputSpec::sumsBroadcastAxes's role in the MAP/body system (there is
// no mechanical way to reuse that system's own type here: a loss row's
// category is REDUCTION, carrying OP_TRAIT_REDUCTION per every native loss
// op's own addTraits(), not the MAP/body system's category). A non-empty
// reason or error puts the slot outside the token, and it runs natively.
//
// Row authors (LossReductionAuthoredSpec::build, KernelSpec.h) supply only
// the op-specific per-element equation and its predictions-derivative
// (LossElementProgram below) -- the reductionMode-driven reduction, finalize
// and weights-broadcast machinery is this contract's, shared by every row.

namespace sd {
namespace kernelspec {

// Native's loss.h family's common iArg0 (every op this contract covers reads
// it the same way). Static (compile-time) mode selector: it is NEVER fed
// into ReduceAxesArg or interpreted as an axis; every native loss op in this
// family reduces over every axis of predictions, never a subset.
enum class LossReductionMode : uint8_t {
  NONE = 0,                      // elementwise; output has predictions' shape
  WEIGHTED_SUM = 1,               // scalar = sum(weighted element)
  WEIGHTED_MEAN_BY_WEIGHTS = 2,   // scalar = sum(weighted) / sum(weightsBroad), DivideNoNan
  WEIGHTED_MEAN_BY_NONZERO = 3    // scalar = sum(weighted) / countNonZero(weightsBroad), DivideNoNan
};

const char* lossReductionModeName(LossReductionMode m);

// The weights operand's shape relationship to predictions/labels (every
// native loss op's own REQUIRE_TRUE: scalar, or broadcastable with the same
// rank). SAME_SHAPE and BROADCAST both read weights->isSameShape(labels) at
// admission time to pick between them, exactly as meanSqErr.cpp's own
// `weights != weightsBroad` branch does.
enum class LossWeightsShape : uint8_t {
  SCALAR = 0,    // weights->isScalar()
  SAME_SHAPE,    // weights->isSameShape(labels): no tile/broadcast needed
  BROADCAST      // same rank, >=1 dim of size 1: native tiles to weightsBroad
};

const char* lossWeightsShapeName(LossWeightsShape s);

struct LossReductionContract {
  std::string reason;
  const KernelSpec* row = nullptr;
  // Operand sources in the dispatch-local encoding: input i is source i, output k
  // is source inputs.size() + k. The three data operands and this slot's primary output.
  int predictionsSrc = 0, weightsSrc = 0, labelsSrc = 0, outSlot = 0;
  // The _grad family only (row->numInputs == 3 with 3 outputs): the three
  // gradient output sources, in the same encoding. -1 for a forward (1-output) row.
  int dLdpSlot = -1, dLdwSlot = -1, dLdlSlot = -1;
  std::vector<LongType> dataShape;     // predictions'/labels' common shape
  std::vector<LongType> weightsShape;  // weights' own (unbroadcast) shape
  LossWeightsShape weightsKind = LossWeightsShape::SCALAR;
  LossReductionMode mode = LossReductionMode::NONE;
  bool isGrad = false;
  // Elements folded by each whole-tensor pass: predictions->lengthOf().
  LongType count = 0;
  // The weights/labels operands' own incoming dtypes, as bound to their input
  // operands (a lane's own concern when it needs to insert a cast before
  // combining either with the accumulator type; this contract itself never
  // requires them equal to inputType or to each other -- native's pairwise/
  // broadcast ops resolve mixed input dtypes on their own, same as every
  // other category).
  DataType weightsType = DataType::UNKNOWN, labelsType = DataType::UNKNOWN;
  DataType inputType = DataType::UNKNOWN, outputType = DataType::UNKNOWN;
  // The types native presents to the body on a legalized call. The slot
  // and the input types above still describe the actual arrays.
  std::vector<DataType> fp8BodyInputs;
  std::vector<DataType> fp8BodyOutputs;
  DataType bodyInputType(int source, DataType storage) const {
    return fp8BodyInputs.empty() ? storage : fp8BodyInputs.at(static_cast<size_t>(source));
  }
  DataType bodyOutputType(size_t index, DataType storage) const {
    return fp8BodyOutputs.empty() ? storage : fp8BodyOutputs.at(index);
  }
  // FLOAT32 for HALF/BFLOAT16/FLOAT32 predictions, DOUBLE for DOUBLE
  // (DataTypeUtils::pickFloatingType), matching every native loss op's own
  // `floatType` local exactly.
  DataType accumulatorType = DataType::UNKNOWN;
  // Resolved values of the row's own static scalar tArgs (delta for
  // huber_loss, epsilon for log_loss, labelSmoothing for sigm_cross_entropy_
  // loss/softmax_cross_entropy_loss), in tArg order, finite-checked at Core.
  // A LossElementProgram reads scalarParam(i) for scalars[i]; ops with no
  // tArgs (mean_sqerr, absolute_difference, hinge) leave this empty, mirroring
  // kernelspec::NormContract::scalars.
  std::vector<double> scalars;
  bool supported() const { return reason.empty(); }
};

// Which of a row's LossElementProgram per-element graphs an output's
// epilogue binds at INPUT(0) (see LossReductionOutput::epilogue below). A
// forward row's one output is always E; a _grad row's three outputs each
// need a different one of the three -- dLdw reuses E itself (native's own
// dLdw branches read E directly: case 1's `dLdw->assign(&E)`, case 2/3's
// numerator/DivideNoNan expressions over E), dLdp needs dE/dp, dLdl needs
// dE/dl (== -dE/dp by LossElementProgram's own default when the row has no
// explicit dLdl graph).
enum class LossElementKind : uint8_t { E = 0, D_PRED = 1, D_LABELS = 2 };

// One row output: its value over the predictions/labels index space
// (epilogue), optionally further reduced over the weights operand's
// broadcast axes down to the weights operand's own shape.
struct LossReductionOutput {
  // Which LossElementProgram graph (E / dE/dp / dE/dl) a lane must evaluate
  // per data position and bind to this epilogue's INPUT(0) -- see
  // LossElementKind's own doc.
  LossElementKind elementKind = LossElementKind::E;
  // INPUT(0) = the element value named by elementKind, evaluated at this data
  // position, INPUT(1 + q) = pass q's finalized whole-tensor scalar, q < P
  // (P = passes.size()), INPUT(1 + P) = the weights operand's own element,
  // broadcast into the data index space the same way NormParam::elementwise()
  // reads a parameter (TRAILING alignment -- scalar/same-shape/broadcast
  // weights all read uniformly here; weightsKind only changes which
  // epilogue/pass formulas lossReductionProgramOf builds, never this read).
  // A LossWeightsShape::SCALAR program never pushes a pass whose only purpose
  // was folding the weights operand itself (native never reduces a
  // single-element array either -- it reads the one element directly and
  // multiplies by the statically known element count, meanSqErr.cpp's own
  // `weights->applyScalar(Multiply, lengthOf(), &sum)` /
  // `nonZeroWeightCount`'s `isScalar()` branch): an epilogue needing that
  // term reads INPUT(1 + P) (the scalar weight, a plain broadcast read, not
  // a fold) and multiplies by LossReductionContract::count itself, bit-exact
  // with native's direct scalar path, never approximated by actually folding
  // P+1 identical broadcast copies.
  ExprGraph epilogue;
  // True: this epilogue's per-element value is further summed over every
  // axis the weights operand broadcasts along (ShapeUtils::
  // evalBroadcastBackwardAxis(weightsShape, dataShape)), and the output has
  // the weights operand's own shape -- mean_sqerr_loss_grad's dLdw under
  // LossWeightsShape::BROADCAST. False: the output has the full data shape
  // (dLdp, dLdl, and dLdw under SCALAR/SAME_SHAPE) or is itself one of
  // `passes`' finalize values directly (dLdw under SCALAR, forward modes 1-3).
  bool sumsToWeightsShape = false;
};

// The prologue, whole-tensor passes and per-output epilogues of a loss row,
// fully resolved from a LossReductionContract and a row's own
// LossElementProgram (lossReductionProgramOf below) -- never authored
// per-row directly.
//   prologue: always the raw per-element loss term E (LossElementProgram::
//             element), forward row or _grad row alike -- every pass's map
//             reads it as stream 0 (ReduceContract.h's S-stream convention:
//             passes here are always S == 2, stream 0 = E, stream 1 = the
//             weights operand's own element, both at the data position the
//             pass folds). dE/dp and dE/dl never feed a pass -- native's own
//             mean_sqerr_loss_grad never reduces either of them, only E and
//             the weights operand -- so an output needing one binds it
//             directly at its own epilogue's INPUT(0) through elementKind,
//             never through `passes`.
//   passes:   ReducePass conventions (ReduceContract.h), always over every
//             axis of the data shape (no per-row/subset-axis case exists in
//             this native family); a LossWeightsShape::SCALAR program never
//             pushes a pass whose only job was folding the weights operand
//             alone (see LossReductionOutput::epilogue's doc) -- it is read
//             directly, post-pass, at INPUT(1 + passes.size())
//   outputs:  output 0 first -- forward rows have exactly one (elementKind
//             E); _grad rows have exactly three, dLdp (D_PRED), dLdw (E),
//             dLdl (D_LABELS), in that order
struct LossReductionProgram {
  std::string error;
  ExprGraph prologue;
  std::vector<ReducePass> passes;
  std::vector<LossReductionOutput> outputs;
  bool ok() const { return error.empty(); }
};

// A row's own per-element equation (LossReductionAuthoredSpec::build,
// KernelSpec.h): the raw loss term and (for a _grad row) its derivative(s).
// element:        INPUT(0) = predictions' element, INPUT(1) = labels'
//                 element -> the per-element loss term E (e.g. mean_sqerr:
//                 (p - l) * (p - l); absolute_difference: |p - l|).
// dElementDPred:  _grad rows only, same two inputs -> dE/dp (e.g.
//                 mean_sqerr: 2 * (p - l)).
// hasExplicitDLabels / dElementDLabels: _grad rows only. False (the default):
//                 dE/dl is taken as -dElementDPred -- true for every
//                 difference-based loss (mean_sqerr, absolute_difference,
//                 huber: E depends on (p - l) alone, so dE/dl == -dE/dp
//                 identically, and the SAME reductionMode weighting/
//                 normalization factor multiplies both before native's final
//                 Neg, so the identity survives every reductionMode). True:
//                 the row supplies dE/dl itself (hinge/log_loss/
//                 sigm_cross_entropy/softmax_cross_entropy/log_poisson,
//                 whose labels enter asymmetrically with predictions).
// A _grad row's dLdw (LossElementKind::E) reads `element` verbatim, same as the
// forward row's E: every loss's forward op and _grad op materialize E through
// the same sequence of T-typed native steps.
struct LossElementProgram {
  std::string error;
  ExprGraph element;
  ExprGraph dElementDPred;
  bool hasExplicitDLabels = false;
  ExprGraph dElementDLabels;
  bool ok() const { return error.empty(); }
};

// The contract of the loss op `slot` describes, identified by its op-table row.
LossReductionContract describeLossReductionContract(const SlotDescriptor& slot);

// The slot-free core of describeLossReductionContract: reductionMode and
// weights-shape decoding given the three data operands' shapes/types, the op's
// own iArgs, and the number of outputs the slot's row declares (1: forward;
// 3: the _grad family -- see NormContract.h's describeNormContractCore doc for
// why this split exists: a caller holding no SlotDescriptor builds the identical
// contract through this function alone).
// tArgs/numTArgs: the row's own static scalar params (delta/epsilon/
// labelSmoothing), copied into the returned contract's scalars verbatim
// (finite-checked) -- nullptr/0 for every tArg-free op in this family.
LossReductionContract describeLossReductionContractCore(const KernelSpec* row, DataType predictionsType,
                                                         const std::vector<LongType>& predictionsShape,
                                                         DataType weightsType,
                                                         const std::vector<LongType>& weightsShape,
                                                         DataType labelsType,
                                                         const std::vector<LongType>& labelsShape,
                                                         const LongType* iArgs, int numIArgs, int numOutputs,
                                                         const double* tArgs = nullptr, int numTArgs = 0);

// LossElementProgram authors, one per native loss op this contract covers
// (ops/declarable/generic/loss/*.cpp; see each op's own source for the exact
// per-element equation this reproduces). Bound as a row's
// LossReductionAuthoredSpec::build in KernelSpecOpTable.cpp.
LossElementProgram meanSqErrLossProgram();
LossElementProgram absoluteDifferenceLossProgram();
LossElementProgram hingeLossProgram();
LossElementProgram huberLossProgram();
LossElementProgram logLossProgram();
LossElementProgram sigmCrossEntropyLossProgram();
LossElementProgram logPoissonLossProgram();

// The program of a loss row, given its already-decoded contract. Calls
// contract.row->lossReductionAuthored.build() once for the row's own
// LossElementProgram and combines it with contract.mode/weightsKind: the
// weights-shape-dependent dLdw epilogue/sumsToWeightsShape choice, and the
// reductionMode-dependent passes/finalize, are built here, never by the row
// author.
LossReductionProgram lossReductionProgramOf(const LossReductionContract& contract);

// True when `out`'s value does not depend on any data position at all: it
// is purely a function of `program.passes`' finalized whole-tensor scalars
// (or, for dLdw under LossWeightsShape::SCALAR's zero-mean-by-weights
// branch, a trivial constant) -- so a lane evaluates its epilogue exactly
// ONCE (not per position) and stores a single element, instead of walking
// contract.count positions the way a full-data-shape output does. Forward
// rows: true iff mode != NONE (the row's one output is the sum/mean
// itself -- lossReductionProgramOf's out0.epilogue reads only pass values
// for WEIGHTED_SUM/_MEAN_* , never INPUT(0)). _grad rows: true iff this is
// dLdw (elementKind == E) under LossWeightsShape::SCALAR
// (lossReductionProgramOf's scalarWeights branches for dLdw read only a
// pass value or a bare constant, matching meanSqErr.cpp's own
// `weights->isScalar()` branches, which never touch a per-position
// quantity for dLdw). dLdp/dLdl are never whole-tensor-only: native always
// writes them over the full data shape. This is contract/program-derived
// (never an ExprGraph introspection, never a lane-local switch) so every
// lane that instantiates the shared loss template decides identically --
// admission is row-derived (ADR-0141).
bool lossOutputIsWholeTensorOnly(const LossReductionContract& contract, const LossReductionOutput& out);

// The ExprGraph a lane must evaluate per data position (INPUT(0) =
// predictions elem, INPUT(1) = labels elem, same as `element.element`
// itself) and bind to an output's epilogue INPUT(0), selected by
// LossElementKind. E -> element.element verbatim (forward's E and a _grad
// row's dLdw alike -- see LossElementProgram's own doc). D_PRED ->
// element.dElementDPred verbatim. D_LABELS -> element.dElementDLabels
// verbatim when element.hasExplicitDLabels, otherwise the negation of
// element.dElementDPred (one appended ExprOp::NEG node over the copied
// graph, never a second hand-written derivative) -- LossElementProgram's
// own doc: "dE/dl is taken as -dElementDPred" for every difference-based
// loss (mean_sqerr, absolute_difference, huber), matching native's final
// `transform::Neg` (meanSqErr.cpp:358) applied through the input instead
// of the output. `isGrad` is always contract.isGrad at the call site (every
// lane shares the same KernelTemplates.h/LossStageHooks.h walk, ADR-0141's
// "One Meta Emitter" -- no lane decides this itself). Row/contract-derived
// (never a per-lane negate or row-kind guess), so every lane reads the
// identical graph.
ExprGraph lossElementGraphFor(const LossElementProgram& element, LossElementKind kind, bool isGrad);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LOSSREDUCTIONCONTRACT_H
