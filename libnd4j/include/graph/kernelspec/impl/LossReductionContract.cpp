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
#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/AttentionContract.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/Fp8LegalizedCall.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/KernelSpecSideLoader.h>
#include <graph/kernelspec/LossReductionContract.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/impl/KernelSpecBuiltinRegistration.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace sd {
namespace kernelspec {

const char* lossReductionModeName(LossReductionMode m) {
  switch (m) {
    case LossReductionMode::NONE: return "NONE";
    case LossReductionMode::WEIGHTED_SUM: return "WEIGHTED_SUM";
    case LossReductionMode::WEIGHTED_MEAN_BY_WEIGHTS: return "WEIGHTED_MEAN_BY_WEIGHTS";
    case LossReductionMode::WEIGHTED_MEAN_BY_NONZERO: return "WEIGHTED_MEAN_BY_NONZERO";
  }
  return "?";
}

const char* lossWeightsShapeName(LossWeightsShape s) {
  switch (s) {
    case LossWeightsShape::SCALAR: return "SCALAR";
    case LossWeightsShape::SAME_SHAPE: return "SAME_SHAPE";
    case LossWeightsShape::BROADCAST: return "BROADCAST";
  }
  return "?";
}

namespace {

LongType shapeLength(const std::vector<LongType>& shape) {
  LongType n = 1;
  for (LongType d : shape) n *= d;
  return n;
}

// Native's own weights-shape classification (meanSqErr.cpp and every other
// loss op in this family reads it identically): isScalar() first, then
// isSameShape(labels), else a same-rank broadcast tile.
LossWeightsShape classifyWeightsShape(const std::vector<LongType>& weightsShape,
                                      const std::vector<LongType>& dataShape) {
  if (weightsShape.empty() || shapeLength(weightsShape) == 1) return LossWeightsShape::SCALAR;
  if (weightsShape == dataShape) return LossWeightsShape::SAME_SHAPE;
  return LossWeightsShape::BROADCAST;
}

}  // namespace

LossReductionContract describeLossReductionContractCore(const KernelSpec* row, DataType predictionsType,
                                                         const std::vector<LongType>& predictionsShape,
                                                         DataType weightsType,
                                                         const std::vector<LongType>& weightsShape,
                                                         DataType labelsType,
                                                         const std::vector<LongType>& labelsShape,
                                                         const LongType* iArgs, int numIArgs, int numOutputs,
                                                         const double* tArgs, int numTArgs) {
  LossReductionContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };
  c.row = row;
  if (!row || !row->lossReductionAuthored.present())
    return reject("the op has no row-authored loss reduction program");
  if (row->category != KernelCategory::REDUCTION)
    return reject(row->name + " must be category REDUCTION for a loss reduction program");
  if (predictionsShape != labelsShape) return reject("predictions and labels shapes differ");
  if (numIArgs < 1) return reject(row->name + " declares no reductionMode iArg");
  const bool isLogPoisson =
      row->name == "log_poisson_loss" || row->name == "log_poisson_loss_grad";
  const double logPoissonFullFlag =
      (isLogPoisson && numIArgs > 1 && iArgs[1] != 0) ? 1.0 : 0.0;
  if (numOutputs != 1 && numOutputs != 3)
    return reject(row->name + " must store 1 (forward) or 3 (dLdp/dLdw/dLdl) outputs");
  // Static scalar tArgs (delta/epsilon/labelSmoothing): copied through
  // verbatim for the row's own LossElementProgram to read via scalarParam(i);
  // mirrors kernelspec::NormContract::scalars. tArg-free ops (mean_sqerr,
  // absolute_difference, hinge) pass tArgs == nullptr / numTArgs == 0 and
  // c.scalars stays empty.
  for (int i = 0; i < numTArgs; ++i) {
    if (!std::isfinite(tArgs[i])) return reject(row->name + " has a non-finite scalar tArg");
    c.scalars.push_back(tArgs[i]);
  }
  if (isLogPoisson && c.scalars.empty()) {
    c.scalars.push_back(logPoissonFullFlag);
  }

  c.dataShape = predictionsShape;
  c.weightsShape = weightsShape;
  c.count = shapeLength(predictionsShape);
  c.inputType = predictionsType;
  c.weightsType = weightsType;
  c.labelsType = labelsType;
  c.outputType = DataTypeUtils::pickFloatingType(predictionsType);
  // The central compute-type rule (ADR-0154 addendum): HALF/BFLOAT16 losses
  // compute and reduce in FLOAT32, narrowing once at the store.
  c.accumulatorType = floatAccumulatorOf(c.outputType, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
  // E is held in outputType on both sides: every forward loss op of this
  // family widens integer or bool predictions/labels to
  // pickFloatingType(predictions) before computing E (meanSqErr.cpp,
  // absoluteDifference.cpp, hingeLoss.cpp, huberLoss.cpp, logLoss.cpp), and
  // every grad row admits floating predictions/labels only. labelsType is
  // read through the same conversion to outputType this program applies.
  c.weightsKind = classifyWeightsShape(weightsShape, c.dataShape);
  c.isGrad = numOutputs == 3;

  // reductionMode: native's iArg(0), a STATIC mode selector -- never fed into
  // ReduceAxesArg, never interpreted as an axis. Every native loss op in this
  // family reduces over every axis of predictions, never a subset of them.
  LongType modeValue = iArgs[0];
  // The _grad family treats "none" as "weighted_sum" when computing gradients
  // (meanSqErr.cpp's own `if (reductionMode == 0) reductionMode = 1;`); the
  // forward row's iArg(0) == 0 genuinely means elementwise/NONE.
  if (c.isGrad && modeValue == 0) modeValue = 1;
  switch (modeValue) {
    case 0: c.mode = LossReductionMode::NONE; break;
    case 1: c.mode = LossReductionMode::WEIGHTED_SUM; break;
    case 2: c.mode = LossReductionMode::WEIGHTED_MEAN_BY_WEIGHTS; break;
    case 3: c.mode = LossReductionMode::WEIGHTED_MEAN_BY_NONZERO; break;
    default: return reject(row->name + " has an unknown reductionMode value");
  }

  // dLdw under partial-dimension (BROADCAST) weights: its output has the
  // weights operand's own (smaller) shape, so the per-element contribution
  // is summed back down to it the same way KernelExprEmitter.cpp's
  // sumsBroadcastAxes handling does for the MAP/body system -- see
  // LossReductionOutput::sumsToWeightsShape, set by lossReductionProgramOf
  // for every mode's non-scalar-weights dLdw branch, and consumed by
  // kernel_templates::Emitter<Lane>::reduce via admitStreamedLossReduction's
  // own admitPresentedFold pre-check below. Forward rows are unaffected --
  // their one output is always shaped like predictions/labels, regardless of
  // weightsKind.
  return c;
}

LossReductionContract describeLossReductionContract(const SlotDescriptor& slot) {
  LossReductionContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };
  const KernelSpec* row = slotRow(slot);
  if (!row || row->category != KernelCategory::REDUCTION || !row->lossReductionAuthored.present())
    return reject("the op has no row-authored loss reduction program");
  if (slot.legacyFamily != graph::LEGACY_NOT_SET && slot.legacyOpNum >= 0)
    return reject("a legacy family invocation is not a loss reduction row");
  const auto& authored = row->lossReductionAuthored;
  const int n = static_cast<int>(slot.inputs.size());
  const int outputs = static_cast<int>(slot.outputs.size());
  const int maxInput =
      std::max(authored.predictionsInput, std::max(authored.weightsInput, authored.labelsInput));
  if (n <= maxInput) return reject(row->name + " does not wire its predictions/weights/labels inputs");
  if (outputs != 1 && outputs != 3) return reject(row->name + " stores neither 1 nor 3 outputs");

  // Operand sources: input i is source i, output k is source n + k.
  c.predictionsSrc = authored.predictionsInput;
  c.weightsSrc = authored.weightsInput;
  c.labelsSrc = authored.labelsInput;
  c.outSlot = n;
  if (outputs == 3) {
    c.dLdpSlot = n;
    c.dLdwSlot = n + 1;
    c.dLdlSlot = n + 2;
  }

  const SlotOperand& predictions = slot.inputs[authored.predictionsInput];
  const SlotOperand& weights = slot.inputs[authored.weightsInput];
  const SlotOperand& labels = slot.inputs[authored.labelsInput];

  LossReductionContract core = describeLossReductionContractCore(
      row, operandLiveType(predictions), predictions.shape, operandLiveType(weights), weights.shape,
      operandLiveType(labels), labels.shape, slot.iArgs.data(), static_cast<int>(slot.iArgs.size()), outputs,
      slot.tArgs.data(), static_cast<int>(slot.tArgs.size()));
  core.predictionsSrc = c.predictionsSrc;
  core.weightsSrc = c.weightsSrc;
  core.labelsSrc = c.labelsSrc;
  core.outSlot = c.outSlot;
  core.dLdpSlot = c.dLdpSlot;
  core.dLdwSlot = c.dLdwSlot;
  core.dLdlSlot = c.dLdlSlot;
  if (!core.supported()) return core;

  const uint8_t mode = slotFp8CallMode(slot);
  if (mode != 0) {
    std::vector<DataType> liveInputs, liveOutputs;
    for (const auto& input : slot.inputs) liveInputs.push_back(operandLiveType(input));
    for (const auto& output : slot.outputs) liveOutputs.push_back(operandLiveType(output));
    std::vector<DataType> bodyInputs, bodyOutputs;
    std::string reason;
    if (fp8CarriedTuple(*row, liveInputs, liveOutputs, mode, slot.bArgs, bodyInputs, bodyOutputs, reason)) {
      // E and EWeighted inherit the floating type of the predictions seen
      // by the loss body, not the dtype of the caller's predictions buffer.
      core.outputType = DataTypeUtils::pickFloatingType(bodyInputs[authored.predictionsInput]);
      core.accumulatorType = floatAccumulatorOf(core.outputType, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
      core.fp8BodyInputs = std::move(bodyInputs);
      core.fp8BodyOutputs = std::move(bodyOutputs);
    }
  }
  return core;
}

// log_poisson_loss.cpp's own E for compute_full_loss == 0: the LogPoissonLoss pairwise,
// E = exp(c) - z*c with c = log_predictions (input 0) and z = labels (input 1)
// (log_poisson_loss.cpp:227; ops.h DECLARE_BINARY_COPY_OP LogPoissonLoss, computed in
// BinaryComputeType and narrowed once). sdExp clamps c to [-88, 88] exactly as the legacy
// LogPoissonLoss pairwise row does (KernelSpecOpTable.cpp:7137-7139).
// dE/dc = exp(c) - z is dLdp (log_poisson_loss.cpp:233-236: expLogPred is stored at the
// labels' storage type, then subtracts labels). dE/dz = -c is dLdl (log_poisson_loss.cpp:229-230,
// dLdl = Neg(log_predictions)); labels enter with a derivative that is not -dE/dc, so
// hasExplicitDLabels is set. compute_full_loss != 0 is NOT expressible here: the element
// program reads no iArg (KernelExpr.h:822-824 exposes scalarParam only), so
// describeLossReductionContractCore rejects it.
LossElementProgram logPoissonLossProgram() {
  LossElementProgram p;
  p.element = exprGraphOf([](ExprGraph& g) {
    Expr logPred = g.input(0);
    Expr lab = g.input(1);
    Expr fullFlag = g.scalarParam(0);
    Expr base = sdExp(logPred) - lab * logPred;
    Expr gt1 = lab > g.c(1.0);
    Expr zc = select(gt1, lab, g.c(1.0));
    Expr twoPi = g.c(2.0 * 3.14159265358979323846);
    Expr stirling = select(
        gt1,
        zc * logEquation(zc) - zc + g.c(0.5) * logEquation(twoPi * zc),
        g.c(0.0));
    return storageRound(select(fullFlag > g.c(0.0), base + stirling, base));
  });
  // expLogPred is its own array (labels' storage type) before the subtract, so it rounds once.
  p.dElementDPred = exprGraphOf([](ExprGraph& g) {
    Expr logPred = g.input(0);
    Expr lab = g.input(1);
    return storageRound(storageRound(sdExp(logPred)) - lab);
  });
  p.hasExplicitDLabels = true;
  p.dElementDLabels = exprGraphOf([](ExprGraph& g) {
    Expr logPred = g.input(0);
    Expr lab = g.input(1);
    Expr fullFlag = g.scalarParam(0);
    Expr gt1 = lab > g.c(1.0);
    Expr zc = select(gt1, lab, g.c(1.0));
    Expr stirlingGrad = select(gt1, g.c(0.5) / zc + logEquation(zc), g.c(0.0));
    return select(fullFlag > g.c(0.0), storageRound(stirlingGrad - logPred), -logPred);
  });
  return p;
}

// meanSqErr.cpp's own E and its predictions-derivative: E = (p - l)^2
// (predictions->applyPairwiseTransform(pairwise::SquaredSubtract, labels,
// &E), meanSqErr.cpp:83); dE/dp = 2 * (p - l) (meanSqErr.cpp's own
// `diff.applyScalar(Multiply, 2., dLdp)` after `diff = predictions -
// labels`, lines 220-224). dE/dl is left at its default (-dE/dp == 2*(l-p)):
// E depends only on the difference (p - l), so the identity holds exactly
// and every reductionMode's weighting/normalization factor multiplies both
// sides identically before native's own final `transform::Neg` (meanSqErr.
// cpp:358), reproduced here through LossReductionOutput::elementKind instead.
LossElementProgram meanSqErrLossProgram() {
  LossElementProgram p;
  // The difference is a T value before it is squared on both native paths. Forward's
  // SquaredSubtract (op_macros_special.h DECLARE_SQUARED_SUBTRACT_OP) holds it in a `Z diff`
  // local and returns sd_multiply<Z, Z, Z>(diff, diff); _grad (meanSqErr.cpp:218-228) stores
  // diff = p - l as its own array and squares that for dLdw. So forward's E and _grad's dLdw
  // share this one graph, like every other program in this file.
  p.element = exprGraphOf([](ExprGraph& g) {
    Expr diff = storageRound(g.input(0) - g.input(1));
    return storageRound(diff * diff);
  });
  // dLdp = diff * 2 stores directly into the dLdp output (meanSqErr.cpp:224); that store is
  // lossElementGraphFor's, so the round on diff itself is the only one stated here.
  p.dElementDPred = exprGraphOf([](ExprGraph& g) {
    Expr diff = storageRound(g.input(0) - g.input(1));
    return diff * g.c(2.0);
  });
  return p;
}

// absoluteDifference.cpp's own E and its predictions-derivative: E = |p - l|
// (predictions->applyPairwiseTransform(pairwise::Subtract, labels, &diff);
// diff.applyTransform(transform::Abs, &E), absoluteDifference.cpp lines
// ~80-84); dE/dp = sign(p - l) (E.applyTransform(transform::Sign, dLdp),
// absoluteDifference.cpp lines ~211-212). Native's Sign is literally
// (d1 > 0) - (d1 < 0) (ops.h:225, DECLARE_UNARY_SIMPLE_OP(Sign, ...)); there
// is no sign() ExprGraph primitive, but comparisons + select reproduce it
// bit-exactly, including at diff == 0 and diff == NaN where both
// comparisons evaluate false and native's own expression likewise yields 0
// -- this is not an approximation of Sign, it is Sign's own equation
// rewritten in terms of operators this DSL already has. dE/dl defaults to
// -dE/dp == sign(l-p), matching the identity meanSqErrLossProgram relies on.
LossElementProgram absoluteDifferenceLossProgram() {
  LossElementProgram p;
  // Forward (absoluteDifference.cpp:81-84) and _grad (:240-247) materialize the IDENTICAL
  // two-step sequence -- diff = storageRound(p - l), then E = storageRound(|diff|) -- so,
  // unlike mean_sqerr's fused-forward-vs-unfused-grad split, one storageRound'd graph
  // correctly serves both forward's E and _grad's dE/dp (sign(diff), read off the SAME
  // pre-abs diff _grad's own E.applyTransform(Sign, dLdp) call uses before E is abs'd in
  // place).
  p.element = exprGraphOf([](ExprGraph& g) {
    Expr diff = storageRound(g.input(0) - g.input(1));
    return storageRound(abs(diff));
  });
  p.dElementDPred = exprGraphOf([](ExprGraph& g) {
    Expr diff = storageRound(g.input(0) - g.input(1));
    return select(diff > g.c(0.0), g.c(1.0), select(diff < g.c(0.0), g.c(-1.0), g.c(0.0)));
  });
  return p;
}

// hingeLoss.cpp's own E and its two independent partial derivatives. Labels
// in {0,1} are first remapped to {-1,+1}: z = 2*l - 1 (hingeLoss.cpp's own
// `labelsScaled = labels*2; labelsTransformed = labelsScaled - 1`, lines
// 71-77). E = relu(1 - z*p) (`logitsScaled = z*p; E = 1 - logitsScaled;
// E = relu(E)`, lines 79-86): scalar::RELU's own reluEquation, which keeps a
// NaN and a -0 where sd_max(E, 0) would return 0. The gradient mask is sign(E), which collapses
// to a 0/1 step since E is a relu output and can never be negative
// (hingeLoss.cpp's own `gradientMask = sign(E)`, line 252-254).
// dE/dp = -z*mask (`dLdp = -z * gradientMask`, lines 256-259).
// dE/dl = -2*p*mask (`dLdl = -(logits*2) * gradientMask`, lines 261-266) --
// this is NOT -dE/dp (hinge loss's E depends on the cross term z*p, not on
// a pure difference p-l), so unlike meanSqErr/absoluteDifference, hinge_loss
// sets hasExplicitDLabels and supplies its own dElementDLabels rather than
// relying on the -dElementDPred default. The outer reduction/weighting
// machinery (lossReductionProgramOf) stays identical either way: it reuses
// dLdp's epilogue structure verbatim for dLdl (hingeLoss.cpp's own
// `dLdl *= weightsBroad`/`dLdl *= weightsDivSum`/... is always the exact
// same factor dLdp is multiplied by, confirmed at lines 271-322) and relies
// purely on LossElementKind to select which of this program's three graphs
// a lane binds at each output's INPUT(0).
LossElementProgram hingeLossProgram() {
  LossElementProgram p;
  // hingeLoss.cpp's own four-op chain, forward (:71-86) and _grad (:235-250) alike:
  // labelsScaled = storageRound(lab*2); z/labelsTransformed = storageRound(labelsScaled - 1);
  // logitsScaled = storageRound(z*pred); raw = storageRound(1 - logitsScaled); E =
  // relu(raw) -- relu's own in-place round (E.applyScalar(RELU, 0.0, &E)) is a true no-op
  // here: a relu output is already storage-representable, so it is not separately replayed.
  // Without the storageRound on `raw`, a large-magnitude logitsScaled that natively overflows
  // a HALF/BFLOAT16 `raw` to +Inf (then relu(Inf) = Inf) stays finite in this program's own
  // float32 compute, which is exactly the hinge_loss NaN-vs-0.0/finite divergence this fixes:
  // native's Inf * weight (weight == 0) is NaN, this program's finite * 0 was 0.0.
  auto hingeMask = [](ExprGraph& g, Expr pred, Expr lab) {
    Expr labelsScaled = storageRound(lab * g.c(2.0));
    Expr z = storageRound(labelsScaled - g.c(1.0));
    Expr logitsScaled = storageRound(z * pred);
    Expr raw = storageRound(g.c(1.0) - logitsScaled);
    Expr e = reluEquation(raw, g.c(0.0));
    return std::make_pair(z, select(e > g.c(0.0), g.c(1.0), g.c(0.0)));
  };
  p.element = exprGraphOf([](ExprGraph& g) {
    Expr pred = g.input(0);
    Expr lab = g.input(1);
    Expr labelsScaled = storageRound(lab * g.c(2.0));
    Expr z = storageRound(labelsScaled - g.c(1.0));
    Expr logitsScaled = storageRound(z * pred);
    Expr raw = storageRound(g.c(1.0) - logitsScaled);
    return reluEquation(raw, g.c(0.0));
  });
  // dLdp = negZ * gradientMask, negZ = -z (hingeLoss.cpp:257-259): negation is exact over an
  // already-rounded z (sign-bit flip only, same magnitude/precision), so no further
  // storageRound is needed before the direct (wide) dLdp store the native multiply itself
  // performs (negZ.applyPairwiseTransform(Multiply, &gradientMask, dLdp)).
  p.dElementDPred = exprGraphOf([&hingeMask](ExprGraph& g) {
    Expr pred = g.input(0);
    Expr lab = g.input(1);
    auto zMask = hingeMask(g, pred, lab);
    return (-zMask.first) * zMask.second;
  });
  p.hasExplicitDLabels = true;
  // dLdl's own native chain (hingeLoss.cpp:261-266) is NOT dLdp's shape: logitsTimes2 =
  // storageRound(logits*2), dLdlTemp = storageRound(logitsTimes2 * gradientMask) -- a real
  // second materialization (dLdlTemp is its own (logits->shapeInfo()) narrow array) dLdp's
  // path never takes -- THEN transform::Neg stores the negation straight into the (wide)
  // dLdl output.
  p.dElementDLabels = exprGraphOf([&hingeMask](ExprGraph& g) {
    Expr pred = g.input(0);
    Expr lab = g.input(1);
    auto zMask = hingeMask(g, pred, lab);
    Expr logitsTimes2 = storageRound(pred * g.c(2.0));
    Expr dLdlTemp = storageRound(logitsTimes2 * zMask.second);
    return -dLdlTemp;
  });
  return p;
}

// huberLoss.cpp's own E and its predictions-derivative, parameterized by the
// row's one tArg (delta, scalarParam(0)): diff = p - l; q = min(|diff|,
// delta); E = 0.5*q*q + (|diff| - q)*delta (huberLoss.cpp lines 71-95).
// dE/dp = q * sign(diff) (huberLoss.cpp's own `dLdp = quadratic * sign(diff)`,
// lines 277-286); dE/dl = -dE/dp (huberLoss.cpp's own `dLdl = -dLdp`, lines
// 288-291) -- E depends on (p - l) alone, same identity as mean_sqerr/
// absolute_difference, so hasExplicitDLabels stays at its default (false).
LossElementProgram huberLossProgram() {
  LossElementProgram p;
  // huberLoss.cpp's own eight-op chain, forward (:71-95, "error") and _grad (:248-275,
  // "absDiff") alike: diff = storageRound(p-l); absDiff = storageRound(|diff|); quadratic =
  // storageRound(min(absDiff, delta)); quadraticSquared = storageRound(quadratic^2);
  // scaledQuadratic = storageRound(quadraticSquared*0.5); diffMinusQuadratic =
  // storageRound(absDiff - quadratic); linearTerm = storageRound(diffMinusQuadratic*delta);
  // E = storageRound(scaledQuadratic + linearTerm) -- the last of these is wrapped too since
  // E itself feeds the (also narrow) EWeighted multiply lossReductionProgramOf builds next.
  // delta reaches both kernels through NDArray::applyScalar(op, T scalar, ...), which builds the
  // scalar as an array of the RECEIVER's storage type (NDArray.hXX applyScalar ->
  // NDArrayFactory::create<T>(dataType(), scalar)): the kernel reads delta rounded to storage.
  p.element = exprGraphOf([](ExprGraph& g) {
    Expr diff = storageRound(g.input(0) - g.input(1));
    Expr delta = storageRound(g.scalarParam(0));
    Expr absDiff = storageRound(abs(diff));
    Expr q = storageRound(min(absDiff, delta));
    Expr qSquared = storageRound(q * q);
    Expr scaledQuadratic = storageRound(qSquared * g.c(0.5));
    Expr diffMinusQuadratic = storageRound(absDiff - q);
    Expr linearTerm = storageRound(diffMinusQuadratic * delta);
    // scaledQuadratic and linearTerm are each their own product, stored as
    // their own native array (huberLoss.cpp's own separate statements) before
    // the add -- the same ambiguous two-product ADD FmaSumContraction
    // declines without a stated boundary. materializedSum states that native
    // never fuses these into one FMA.
    return storageRound(materializedSum(scaledQuadratic, linearTerm));
  });
  // dLdp = quadratic * sign(diff) (huberLoss.cpp:283-286) is stored into its OWN
  // (diff->shapeInfo(), narrow) dLdpTemp array first, THEN dLdp->assign(&dLdpTemp) widens --
  // unlike mean_sqerr/absolute_difference/hinge's dE/dp, which store directly into the wide
  // output, this one needs its own root storageRound to replay that extra narrow boundary.
  p.dElementDPred = exprGraphOf([](ExprGraph& g) {
    Expr diff = storageRound(g.input(0) - g.input(1));
    Expr delta = storageRound(g.scalarParam(0));
    Expr absDiff = storageRound(abs(diff));
    Expr q = storageRound(min(absDiff, delta));
    Expr signDiff = select(diff > g.c(0.0), g.c(1.0), select(diff < g.c(0.0), g.c(-1.0), g.c(0.0)));
    return storageRound(q * signDiff);
  });
  return p;
}

// logLoss.cpp's own E and its two independent partial derivatives,
// parameterized by the row's one tArg (epsilon, scalarParam(0)):
// E = -l*log(p+eps) - (1-l)*log1p(eps-p) (logLoss.cpp lines 70-101).
// dE/dp = (1-l)/(1+eps-p) - l/(p+eps) (logLoss.cpp's own
// `dLdp = oneMinusLabels/(1+eps-p) - labels/(p+eps)`, lines 271-278). Not a
// pure difference-of-(p-l) loss (eps enters asymmetrically), so
// hasExplicitDLabels is set: dE/dl = log((1+2*eps)/(p+eps) - 1) (logLoss.
// cpp's own `ratio = (1+2eps)/(p+eps); dLdl = log(ratio - 1)`, lines
// 280-288), reproduced via the identical divide-then-subtract-then-log
// sequence rather than an algebraically-equivalent log1p(eps-p)-log(p+eps)
// rewrite, to stay bit-exact with native's own rounding.
LossElementProgram logLossProgram() {
  LossElementProgram p;
  // logLoss.cpp's own nine-op chain, forward (:73-101) and _grad (:290-308, "as in the
  // forward op") alike: predPlusEps = storageRound(pred+eps); logPredPlusEps =
  // storageRound(log(predPlusEps)); negLabels = storageRound(-lab); term1 =
  // storageRound(negLabels*logPredPlusEps); oneMinusLabels = storageRound(1-lab);
  // epsMinusPred = storageRound(eps-pred); logOnePlusEpsMinusPred =
  // storageRound(log1p(epsMinusPred)); term2 = storageRound(oneMinusLabels *
  // logOnePlusEpsMinusPred); E = storageRound(term1 - term2) -- wrapped too since forward
  // reassigns E to hold E*weightsBroad in place (logLoss.cpp:104-108) before any reduction.
  // Every host scalar below (epsilon, 1 + epsilon, 1 + 2 * epsilon) reaches its kernel through
  // NDArray::applyScalar(op, T scalar, ...), which builds the scalar as an array of the RECEIVER's
  // storage type (NDArray.hXX applyScalar -> NDArrayFactory::create<T>(dataType(), scalar)): the
  // host double is rounded to storage first, so 1 + 1e-7 is exactly 1 in HALF / BFLOAT16.
  // Every logarithm is the transform functor native applies (transform::Log = sd_log<T, T>,
  // transform::Log1p = sd_log1p<T, T>), so it is that functor's central equation, pole included:
  // logEquation / sdLog1p answer log(SD_EPSILON) at 0 / -1 where the bare primitive is -inf. A
  // 16-bit prediction of exactly 1 reaches both poles (epsilon - 1 rounds to -1, and
  // (1 + 2 * epsilon) / (1 + epsilon) - 1 to 0).
  p.element = exprGraphOf([](ExprGraph& g) {
    Expr pred = g.input(0);
    Expr lab = g.input(1);
    Expr eps = storageRound(g.scalarParam(0));
    Expr predPlusEps = storageRound(pred + eps);
    Expr logPredPlusEps = storageRound(logEquation(predPlusEps));
    Expr negLabels = storageRound(-lab);
    Expr term1 = storageRound(negLabels * logPredPlusEps);
    Expr oneMinusLabels = storageRound(g.c(1.0) - lab);
    Expr epsMinusPred = storageRound(eps - pred);
    Expr logOnePlusEpsMinusPred = storageRound(sdLog1p(epsMinusPred));
    Expr term2 = storageRound(oneMinusLabels * logOnePlusEpsMinusPred);
    // term1 and term2 are each their own product, stored as their own
    // native array (logLoss.cpp's own separate statements) before the
    // subtract -- the same ambiguous two-product ADD/SUB FmaSumContraction
    // declines without a stated boundary.
    return storageRound(materializedSum(term1, -term2));
  });
  // dLdp (logLoss.cpp:271-278): oneMinusLabels/onePlusEpsMinusPred/predPlusEps are each
  // their own stored array before the two divides, whose difference stores directly into
  // the dLdp output -- the store lossElementGraphFor states for every program.
  p.dElementDPred = exprGraphOf([](ExprGraph& g) {
    Expr pred = g.input(0);
    Expr lab = g.input(1);
    Expr oneMinusLab = storageRound(g.c(1.0) - lab);
    Expr onePlusEpsMinusPred = storageRound(storageRound(g.scalarParam(0) + g.c(1.0)) - pred);
    Expr predPlusEps = storageRound(pred + storageRound(g.scalarParam(0)));
    Expr oneMinusDiv = storageRound(oneMinusLab / onePlusEpsMinusPred);
    Expr labelsDiv = storageRound(lab / predPlusEps);
    return oneMinusDiv - labelsDiv;
  });
  p.hasExplicitDLabels = true;
  // dLdl (logLoss.cpp:280-288): onePlus2Eps is the host double (1. + 2.*epsilon) handed to
  // applyScalar(ReverseDivide), so it too is rounded to storage once; predPlusEps/ratio/ratioMinus1
  // are each their own stored array, and the final Log stores directly into the dLdl output
  // (lossElementGraphFor's store).
  p.dElementDLabels = exprGraphOf([](ExprGraph& g) {
    Expr pred = g.input(0);
    Expr predPlusEps = storageRound(pred + storageRound(g.scalarParam(0)));
    Expr onePlus2Eps = storageRound(g.scalarParam(0) * g.c(2.0) + g.c(1.0));
    Expr ratio = storageRound(onePlus2Eps / predPlusEps);
    Expr ratioMinus1 = storageRound(ratio - g.c(1.0));
    return logEquation(ratioMinus1);
  });
  return p;
}

// sigmCrossEntropy.cpp's label smoothing, shared by the forward (:79-84) and _grad (:246-251)
// chains: when labelsSmoothing != 0, newLabels = SXELogitsSmoother(labels, ls), i.e.
// labels * (1 - ls) + 0.5 * ls (ops.h:667-668), each product, the difference and the sum stored
// in the labels' own type (materializedSum for the add). At ls == 0 native never touches the
// labels array (a -0 label keeps its sign), so the smoothed value is selected only when ls != 0.
namespace {

Expr sigmSmoothedLabels(ExprGraph& g, Expr lab, Expr ls) {
  Expr oneMinusLs = storageRound(g.c(1.0) - ls);
  Expr smoothed = storageRound(materializedSum(storageRound(lab * oneMinusLs), storageRound(g.c(0.5) * ls)));
  return select(ne(ls, g.c(0.0)), smoothed, lab);
}

}  // namespace

// sigm_cross_entropy_loss and its _grad row (sigmCrossEntropy.cpp). Both rows share this program.
// The forward E (:89-113) is materialized step by step, each intermediate its own NDArray in the
// logits' type: absX, maxX0 = (x + |x|) / 2, xTimesY = x * newLabels, negAbsX, expNegAbsX =
// exp(-|x|), logTerm = log1p(expNegAbsX), temp = maxX0 - xTimesY, then E = temp + logTerm.
LossElementProgram sigmCrossEntropyLossProgram() {
  LossElementProgram p;
  p.element = exprGraphOf([](ExprGraph& g) {
    Expr x = g.input(0);
    Expr labels = sigmSmoothedLabels(g, g.input(1), storageRound(g.scalarParam(0)));
    Expr absX = storageRound(abs(x));
    Expr maxX0 = storageRound(storageRound(x + absX) / g.c(2.0));
    Expr xTimesY = storageRound(x * labels);
    Expr negAbsX = storageRound(-absX);
    Expr expNegAbsX = storageRound(sdExp(negAbsX));
    Expr logTerm = storageRound(sdLog1p(expNegAbsX));
    Expr temp = storageRound(materializedSum(maxX0, -xTimesY));
    return storageRound(temp + logTerm);
  });
  // dLdp (sigmCrossEntropy.cpp:288-298): sigmoid = 1 / (1 + exp(-x)), each step stored
  // (negLogits, expNegLogits, onePlusExpNeg, sigmoid), then dLdp = sigmoid - newLabels stored
  // straight into the dLdp output.
  p.dElementDPred = exprGraphOf([](ExprGraph& g) {
    Expr x = g.input(0);
    Expr labels = sigmSmoothedLabels(g, g.input(1), storageRound(g.scalarParam(0)));
    Expr negLogits = storageRound(-x);
    Expr expNegLogits = storageRound(sdExp(negLogits));
    Expr onePlusExpNeg = storageRound(expNegLogits + g.c(1.0));
    Expr sigmoid = storageRound(g.c(1.0) / onePlusExpNeg);
    return sigmoid - labels;
  });
  // dLdl (sigmCrossEntropy.cpp:301-305): logits * (labelsSmoothing - 1), the scalar being the
  // storage-typed (ls - 1). Labels-independent, and not -dLdp (ls scales it by 1 - ls).
  p.hasExplicitDLabels = true;
  p.dElementDLabels = exprGraphOf([](ExprGraph& g) {
    Expr x = g.input(0);
    Expr smoothingMinus1 = storageRound(storageRound(g.scalarParam(0)) - g.c(1.0));
    return x * smoothingMinus1;
  });
  return p;
}

namespace {

// select(y == 0, 0, x / select(y == 0, 1, y)) -- KernelSpecOpTable.cpp's own
// file-local divideNoNanEquation, reproduced here since that one is scoped to
// its own translation unit and not safely cross-TU-linkable.
Expr divideNoNan(Expr x, Expr y) {
  ExprGraph* g = x.graph();
  Expr isZero = eq(y, g->c(0.0));
  return select(isZero, g->c(0.0), x / select(isZero, g->c(1.0), y));
}

}  // namespace

LossReductionProgram lossReductionProgramOf(const LossReductionContract& contract) {
  LossReductionProgram program;
  if (!contract.supported()) {
    program.error = contract.reason;
    return program;
  }
  if (!contract.row || !contract.row->lossReductionAuthored.present()) {
    program.error = "contract has no row-authored loss element program";
    return program;
  }
  const LossElementProgram element =
      (contract.row->lossReductionAuthored.build == &sideLoadedLossElementProgramSentinel)
          ? resolveSideLoadedLossElementProgram(*contract.row)
          : contract.row->lossReductionAuthored.build();
  if (!element.ok()) {
    program.error = element.error;
    return program;
  }

  // prologue: the raw per-element loss term E, INPUT(0) = predictions elem,
  // INPUT(1) = labels elem -- exactly LossElementProgram::element's own
  // convention, so the row-authored graph is used verbatim as the program's
  // prologue. Every pass below folds it (stream 0) alongside the weights
  // operand's own element (stream 1); dE/dp and dE/dl never feed a pass --
  // native never reduces either of them, only E and the weights operand.
  program.prologue = element.element;

  const bool scalarWeights = contract.weightsKind == LossWeightsShape::SCALAR;
  const double count = static_cast<double>(contract.count);

  if (!contract.isGrad) {
    // ---- forward row: exactly one output, elementKind E (the default) ----
    LossReductionOutput out0;
    switch (contract.mode) {
      case LossReductionMode::NONE: {
        // output = EWeighted = storageRound(E * weightsElem), no reduction at all; P == 0,
        // so the weights element is at INPUT(1 + 0). Native always separately materializes
        // EWeighted in E's own (narrow) storage (E.applyTrueBroadcast(Multiply, weightsBroad,
        // &EWeighted, ...)) BEFORE the mode-0 output->assign(&EWeighted) widen -- without this
        // round, a weightsElem == 0 against a native-overflowed (+-Inf) E reproduces 0.0
        // instead of native's Inf * 0 == NaN.
        out0.epilogue = exprGraphOf([](ExprGraph& g) { return storageRound(g.input(0) * g.input(1 + 0)); });
        if (!contract.fp8BodyOutputs.empty() && contract.fp8BodyOutputs.front() != contract.outputType)
          out0.epilogue = bindStorageRounds(out0.epilogue, contract.outputType, contract.accumulatorType);
        break;
      }
      case LossReductionMode::WEIGHTED_SUM: {
        // native (meanSqErr.cpp/absoluteDifference.cpp etc.): EWeighted =
        // E.applyTrueBroadcast(Multiply, weightsBroad, ...) -- its own,
        // separate elementwise kernel -- THEN EWeighted.reduceNumber(Sum,
        // output) -- a wholly separate reduce kernel over the already-
        // materialized array. mapMaterialized=true so the shared template's
        // SUM step cannot fuse the multiply into the accumulate the way a
        // CONTRACT_ONE_PRODUCT lane otherwise might.
        program.passes.push_back(reducePass(
            ReduceMonoid::SUM, 0.0,
            exprGraphOf([](ExprGraph& g) { return storageRound(g.input(0) * g.input(1)); }),  // map: EWeighted
            exprGraphOf([](ExprGraph& g) { return g.input(0); }),               // finalize: identity
            /*mapMaterialized=*/true));
        // output = r0 (the sum), independent of the per-element position.
        out0.epilogue = exprGraphOf([](ExprGraph& g) { return g.input(1 + 0); });
        break;
      }
      case LossReductionMode::WEIGHTED_MEAN_BY_WEIGHTS: {
        // pass0: sum(EWeighted), EWeighted = storageRound(E * weightsElem), always folded
        // (P starts at 1). native (meanSqErr.cpp/absoluteDifference.cpp etc.): pass0's
        // map is reduceNumber(Sum, ...)'d over the SAME shared EWeighted buffer a separate,
        // already-executed elementwise Multiply kernel produced -- never a fused
        // multiply-accumulate. The storageRound replays that kernel's own round (into E's
        // narrow storage, not the wide accumulator); mapMaterialized additionally keeps the
        // shared template's SUM step from fusing the two.
        program.passes.push_back(reducePass(
            ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) { return storageRound(g.input(0) * g.input(1)); }),
            exprGraphOf([](ExprGraph& g) { return g.input(0); }), /*mapMaterialized=*/true));
        if (scalarWeights) {
          // native never folds a single-element weights array for `sum`: it
          // reads it directly and multiplies by the statically known
          // element count (meanSqErr.cpp's own `weights->applyScalar(
          // Multiply, lengthOf(), &sum)`). P == 1, so the weights element
          // (a plain broadcast read, not a fold) is at INPUT(1 + 1).
          out0.epilogue = exprGraphOf([count](ExprGraph& g) {
            return divideNoNan(g.input(1 + 0), g.input(1 + 1) * g.c(count));
          });
        } else {
          // SAME_SHAPE or BROADCAST: sum = reduceNumber(Sum, weightsBroad),
          // a genuine second pass. P == 2.
          program.passes.push_back(reducePass(
              ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) { return g.input(1); }),
              exprGraphOf([](ExprGraph& g) { return g.input(0); })));
          out0.epilogue = exprGraphOf([](ExprGraph& g) { return divideNoNan(g.input(1 + 0), g.input(1 + 1)); });
        }
        break;
      }
      case LossReductionMode::WEIGHTED_MEAN_BY_NONZERO: {
        // pass0: sum(EWeighted), EWeighted = storageRound(E * weightsElem), always folded
        // (P starts at 1). native (meanSqErr.cpp/absoluteDifference.cpp etc.): pass0's
        // map is reduceNumber(Sum, ...)'d over the SAME shared EWeighted buffer a separate,
        // already-executed elementwise Multiply kernel produced -- never a fused
        // multiply-accumulate. The storageRound replays that kernel's own round (into E's
        // narrow storage, not the wide accumulator); mapMaterialized additionally keeps the
        // shared template's SUM step from fusing the two.
        program.passes.push_back(reducePass(
            ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) { return storageRound(g.input(0) * g.input(1)); }),
            exprGraphOf([](ExprGraph& g) { return g.input(0); }), /*mapMaterialized=*/true));
        if (scalarWeights) {
          // nonZeroWeightCount's isScalar() branch: countNonZero over a
          // single-element array is just "is it nonzero", times numLosses --
          // read the one element directly, no fold. P == 1, weights element
          // at INPUT(1 + 1).
          out0.epilogue = exprGraphOf([count](ExprGraph& g) {
            Expr w = g.input(1 + 1);
            Expr cnt = select(eq(w, g.c(0.0)), g.c(0.0), g.c(1.0)) * g.c(count);
            return divideNoNan(g.input(1 + 0), cnt);
          });
        } else {
          // SAME_SHAPE or BROADCAST: countNonZero folds the full weightsBroad
          // array directly, no post-multiply. P == 2.
          program.passes.push_back(reducePass(
              ReduceMonoid::SUM, 0.0,
              exprGraphOf([](ExprGraph& g) { return select(eq(g.input(1), g.c(0.0)), g.c(0.0), g.c(1.0)); }),
              exprGraphOf([](ExprGraph& g) { return g.input(0); })));
          out0.epilogue = exprGraphOf([](ExprGraph& g) { return divideNoNan(g.input(1 + 0), g.input(1 + 1)); });
        }
        break;
      }
    }
    program.outputs.push_back(out0);
    return program;
  }

  // ---- _grad row: dLdp, dLdw, dLdl, in that order ----
  // dLdl is, for every reductionMode, structurally identical to dLdp: native
  // computes it as a final `transform::Neg` over the whole dLdp array
  // (meanSqErr.cpp:358's `dLdp->applyTransform(Neg, dLdl)`), after dLdp is
  // fully formed. Binding dLdl's elementKind to D_LABELS (== -dE/dp by
  // LossElementProgram's own default) reproduces that Neg through the
  // *input* rather than the output -- both read the SAME epilogue formula,
  // so dLdl's epilogue is always copied verbatim from dLdp's, never
  // re-derived, to keep the two from silently drifting apart.
  LossReductionOutput dLdp, dLdw, dLdl;
  dLdp.elementKind = LossElementKind::D_PRED;
  dLdw.elementKind = LossElementKind::E;
  dLdl.elementKind = LossElementKind::D_LABELS;
  switch (contract.mode) {
    case LossReductionMode::NONE: {
      // Unreachable: describeLossReductionContractCore promotes NONE to
      // WEIGHTED_SUM for every _grad row, matching native's own
      // `if (reductionMode == 0) reductionMode = 1;`.
      program.error = "NONE reductionMode is not a valid _grad contract (promoted to WEIGHTED_SUM upstream)";
      return program;
    }
    case LossReductionMode::WEIGHTED_SUM: {
      if (scalarWeights) {
        // dLdw = sum(E) (meanSqErr.cpp case 1's scalar-weights branch).
        // P == 1, so the weights element is at INPUT(1 + 1).
        program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0,
                                            exprGraphOf([](ExprGraph& g) { return g.input(0); }),  // map: E
                                            exprGraphOf([](ExprGraph& g) { return g.input(0); })));
        dLdw.epilogue = exprGraphOf([](ExprGraph& g) { return g.input(1 + 0); });
        dLdp.epilogue = exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(1 + 1); });
      } else {
        // SAME_SHAPE: dLdw = E, written directly over the full data shape.
        // BROADCAST: the same E is instead summed over the weights
        // operand's broadcast axes down to its own shape -- native's
        // meanSqErr.cpp case 1 does `E.reduceAlongDimension(reduce::Sum,
        // dLdw, &axesToReduceAlong, true)` there, vs this same branch's
        // `dLdw->assign(&E)` under SAME_SHAPE; sumsToWeightsShape carries
        // that distinction through to the emitter (LossReductionOutput's
        // own doc). P == 0 either way.
        dLdw.epilogue = exprGraphOf([](ExprGraph& g) { return g.input(0); });
        dLdw.sumsToWeightsShape = contract.weightsKind == LossWeightsShape::BROADCAST;
        dLdp.epilogue = exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(1 + 0); });
      }
      dLdl.epilogue = dLdp.epilogue;
      break;
    }
    case LossReductionMode::WEIGHTED_MEAN_BY_WEIGHTS: {
      if (scalarWeights) {
        // Native: dLdw = 0 outright; sum = weights * lengthOf(), read
        // directly, no fold at all. P == 0. weightsDivSum = storageRound(weightsBroad / sum)
        // is its own (weightsBroad->shapeInfo(), narrow) array (meanSqErr.cpp's own
        // `weightsBroad->applyTrueBroadcast(DivideNoNan, &sum, &weightsDivSum, ...)`, run
        // even under scalar weights since weightsBroad == weights there too); dLdp *
        // weightsDivSum then stores directly into the (wide) dLdp output, so only the
        // weight-factor itself needs the round, not dLdp's own product.
        dLdw.epilogue = exprGraphOf([](ExprGraph& g) { return g.c(0.0); });
        dLdp.epilogue = exprGraphOf([count](ExprGraph& g) {
          Expr w = g.input(1 + 0);
          return g.input(0) * storageRound(divideNoNan(w, w * g.c(count)));
        });
      } else {
        // SAME_SHAPE or BROADCAST: sum = reduceNumber(Sum, weightsBroad)
        // (pass0); dLdw's numerator additionally needs sum(EWeighted)
        // (pass1). P == 2. Native's meanSqErr.cpp case 2 computes this same
        // per-position gradTemp = storageRound(storageRound(storageRound(E*sum) -
        // EWeightedSum) / (sum*sum)) regardless of weightsKind (ESum/numerator/gradTemp are
        // each their own (E->shapeInfo(), narrow) array -- meanSqErr.cpp:280-317's own
        // EWeighted/ESum/numerator/gradTemp chain), then under BROADCAST further reduces it
        // with `gradTemp.reduceAlongDimension(reduce::Sum, dLdw,
        // &axesToReduceAlong, true)` instead of assigning it directly;
        // sumsToWeightsShape below carries that distinction to the emitter.
        program.passes.push_back(reducePass(
            ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) { return g.input(1); }),
            exprGraphOf([](ExprGraph& g) { return g.input(0); })));
        // native (meanSqErr.cpp/absoluteDifference.cpp etc.): pass1's map is
        // reduceNumber(Sum, ...)'d over the SAME shared EWeighted buffer a separate,
        // already-executed elementwise Multiply kernel produced -- never a fused
        // multiply-accumulate. The storageRound replays that kernel's own round;
        // mapMaterialized additionally keeps the shared template's SUM step from fusing
        // the two.
        program.passes.push_back(reducePass(
            ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) { return storageRound(g.input(0) * g.input(1)); }),
            exprGraphOf([](ExprGraph& g) { return g.input(0); }), /*mapMaterialized=*/true));
        dLdp.epilogue = exprGraphOf([](ExprGraph& g) {
          Expr sum = g.input(1 + 0), w = g.input(1 + 2);
          return g.input(0) * storageRound(divideNoNan(w, sum));
        });
        dLdw.epilogue = exprGraphOf([](ExprGraph& g) {
          Expr e = g.input(0), sum = g.input(1 + 0), ewSum = g.input(1 + 1);
          Expr eSum = storageRound(e * sum);
          Expr numerator = storageRound(eSum - ewSum);
          return storageRound(divideNoNan(numerator, sum * sum));
        });
        dLdw.sumsToWeightsShape = contract.weightsKind == LossWeightsShape::BROADCAST;
      }
      dLdl.epilogue = dLdp.epilogue;
      break;
    }
    case LossReductionMode::WEIGHTED_MEAN_BY_NONZERO: {
      if (scalarWeights) {
        // dLdw = sum(E) / countResult, countResult read directly (no fold)
        // and *numLosses. P == 1 (pass0: sum(E)); weights element at
        // INPUT(1 + 1).
        program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0,
                                            exprGraphOf([](ExprGraph& g) { return g.input(0); }),  // map: E
                                            exprGraphOf([](ExprGraph& g) { return g.input(0); })));
        dLdw.epilogue = exprGraphOf([count](ExprGraph& g) {
          Expr w = g.input(1 + 1);
          Expr cnt = select(eq(w, g.c(0.0)), g.c(0.0), g.c(1.0)) * g.c(count);
          return divideNoNan(g.input(1 + 0), cnt);
        });
        // temp = storageRound(weightsBroad / countResult) is its own (weightsBroad's,
        // narrow) array even under scalar weights (meanSqErr.cpp's own
        // `weightsBroad->applyTrueBroadcast(DivideNoNan, &countResult, &temp, ...)`); dLdp *
        // temp then stores directly into the (wide) dLdp output.
        dLdp.epilogue = exprGraphOf([count](ExprGraph& g) {
          Expr w = g.input(1 + 1);
          Expr cnt = select(eq(w, g.c(0.0)), g.c(0.0), g.c(1.0)) * g.c(count);
          return g.input(0) * storageRound(divideNoNan(w, cnt));
        });
      } else {
        // SAME_SHAPE or BROADCAST: countResult folds weightsBroad directly
        // (pass0); dLdw = E / countResult is elementwise, no second pass.
        // P == 1. Native's lossMeanGradient (LossMeanReduction.cpp, the one
        // mean-mode gradient every loss op calls) computes this same
        // per-position E / countResult regardless of weightsKind, then under
        // BROADCAST reduces it with `perLoss.reduceAlongDimension(
        // reduce::Sum, ..., &axesToReduceAlong, true)` -- divide, then sum --
        // instead of assigning it directly; sumsToWeightsShape below carries
        // that distinction to the emitter. dLdw's own E/countResult quotient is written DIRECTLY into the
        // (wide) dLdw output (or reduced into it) in every one of native's three weightsKind
        // branches -- never its own separate narrow array -- so no storageRound is added here.
        program.passes.push_back(reducePass(
            ReduceMonoid::SUM, 0.0,
            exprGraphOf([](ExprGraph& g) { return select(eq(g.input(1), g.c(0.0)), g.c(0.0), g.c(1.0)); }),
            exprGraphOf([](ExprGraph& g) { return g.input(0); })));
        dLdw.epilogue = exprGraphOf([](ExprGraph& g) { return divideNoNan(g.input(0), g.input(1 + 0)); });
        dLdw.sumsToWeightsShape = contract.weightsKind == LossWeightsShape::BROADCAST;
        // temp = storageRound(weightsBroad / countResult), same narrow boundary as the
        // scalarWeights branch above; dLdp * temp stores directly into the wide dLdp output.
        dLdp.epilogue = exprGraphOf([](ExprGraph& g) {
          Expr cnt = g.input(1 + 0), w = g.input(1 + 1);
          return g.input(0) * storageRound(divideNoNan(w, cnt));
        });
      }
      dLdl.epilogue = dLdp.epilogue;
      break;
    }
  }
  program.outputs.push_back(dLdp);
  program.outputs.push_back(dLdw);
  program.outputs.push_back(dLdl);
  return program;
}

bool lossOutputIsWholeTensorOnly(const LossReductionContract& contract, const LossReductionOutput& out) {
  if (!contract.isGrad) {
    // Forward row's one output: NONE keeps E per position (full data
    // shape); every other mode's out0.epilogue above reads only pass
    // values (WEIGHTED_SUM/_MEAN_BY_WEIGHTS/_MEAN_BY_NONZERO), i.e. is
    // itself the finalized scalar.
    return contract.mode != LossReductionMode::NONE;
  }
  // _grad row: only dLdw (elementKind == E) can be whole-tensor-only, and
  // only under scalar weights -- dLdp/dLdl (D_PRED/D_LABELS) are always
  // written over the full data shape, every mode.
  return out.elementKind == LossElementKind::E && contract.weightsKind == LossWeightsShape::SCALAR;
}

namespace {
// Appends exactly one ExprOp::NEG node over `src`'s existing root and
// re-roots the copy there, via ExprGraph's own public unary() builder (node
// construction stays inside ExprGraph; push()/ExprNode fields are private).
// `nodes_` is a plain std::vector<ExprNode> (value semantics), so the
// copy-then-append keeps every existing node's index stable -- the new NEG
// node's child index is the old root, satisfying the "topologically
// ordered by construction" invariant other ExprGraph builders rely on.
ExprGraph negateExprGraph(const ExprGraph& src) {
  ExprGraph g = src;
  Expr oldRoot(&g, g.rootIndex());
  g.setRoot(g.unary(ExprOp::NEG, oldRoot));
  return g;
}
// `src` with its result held in the bound storage type. Every native _grad op writes dE/dp and
// dE/dl into the dLdp / dLdl output arrays first and only then multiplies those arrays by the
// weighting (e.g. logLoss.cpp:304 then :343), so the derivative is a value of the output's
// dtype before any weight reaches it. Stated here once for every program rather than as a
// root wrap each program has to remember.
ExprGraph storedExprGraph(const ExprGraph& src) {
  ExprGraph g = src;
  if (g.nodes()[static_cast<size_t>(g.rootIndex())].op == ExprOp::STORAGE_ROUND) return g;
  Expr oldRoot(&g, g.rootIndex());
  g.setRoot(storageRound(oldRoot));
  return g;
}
}  // namespace

ExprGraph lossElementGraphFor(const LossElementProgram& element, LossElementKind kind, bool /*isGrad*/) {
  switch (kind) {
    case LossElementKind::E:
      return element.element;
    case LossElementKind::D_PRED:
      return storedExprGraph(element.dElementDPred);
    case LossElementKind::D_LABELS:
      // LossElementProgram's own contract: a row that never sets
      // hasExplicitDLabels wants dE/dl == -dElementDPred (every
      // difference-based loss -- mean_sqerr, absolute_difference, huber --
      // matches native's final transform::Neg applied through the labels
      // input, e.g. meanSqErr.cpp's grad kernel). Shared here once so no
      // lane re-derives the negation itself.
      return storedExprGraph(element.hasExplicitDLabels ? element.dElementDLabels
                                                        : negateExprGraph(element.dElementDPred));
  }
  return element.element;
}

}  // namespace kernelspec
}  // namespace sd
