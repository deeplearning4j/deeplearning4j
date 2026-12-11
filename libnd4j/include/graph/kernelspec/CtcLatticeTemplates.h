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

#ifndef LIBND4J_KERNELSPEC_CTCLATTICETEMPLATES_H
#define LIBND4J_KERNELSPEC_CTCLATTICETEMPLATES_H

#include <graph/kernelspec/CtcContract.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/ReduceContract.h>
#include <math/KernelMathConstants.h>
#include <system/common.h>

#include <functional>
#include <limits>
#include <string>
#include <vector>

// The CTC forward-backward lattice (ctc_loss, ctc_loss_grad) as ONE central composition over the carried-region
// primitives, run by every lane that carries a region (ADR-0184 decision 3: the CTC delegation-only kind moves onto
// primitives; a vendor's CTC/1 mapping stays an op-list entry beside it).
//
// ── The native algorithm this reproduces, exactly ────────────────────────────────────────────────────────────────────
// Reference: helpers/cpu/ctcLoss.cpp (forward :37-86, backwardAndGrad :90-259, unitLossAndGrad :274-320, ctc_loss_
// :332-423) and helpers/cuda/ctcLoss.cu (forward :62-117, backward + gradient :123-225, one batch element :231-323);
// the log-sum-exps are CtcContract.h's ctcLogSumExp / ctcLogSumExp3, the blank rule normalizeCtcBlankIndex and the
// lengths ctcEffectiveLengths. One batch element b, classes K, padded extents T (frames) and S (labels), `Type` the
// logits dtype (every native operation below rounds its result to `Type`):
//   lengths   frames = min(inputLength, T), labels0 = min(labelLength, S); the sample is EMPTY when frames <= 0 or
//             labels0 <= 0 (loss -infinity, every gradient frame 0); otherwise labels = min(labels0, frames).
//   extended  lenSB = 2 * labels + 1; state s of the blank-extended label sequence is the blank for even s and
//             lbl[s / 2] for odd s. P(t, c) is the logits element [b, t, c].
//   forward   alpha[0][0] = P(0, blank), alpha[0][1] = P(0, lbl[0]), every other state -infinity. For t = 1 .. frames-1,
//             s from max(0, lenSB - 2 * (frames - t)) to lenSB - 1 (the states that can still reach the end; the rest
//             of the row stays -infinity):
//               cur = state class; p = P(t, cur); a0 = alpha[t-1][s]; a1 = s > 0 ? alpha[t-1][s-1] : -inf
//               s > 1 && cur != blank && cur != lbl[s/2 - 1]:  alpha[t][s] = lse3(a0, a1, alpha[t-1][s-2]) + p
//               otherwise                                       alpha[t][s] = lse2(a0, a1) + p
//             loss = -lse2(alpha[frames-1][lenSB-1], alpha[frames-1][lenSB-2]).
//   backward  beta[frames-1][lenSB-1] = P(frames-1, blank), beta[frames-1][lenSB-2] = P(frames-1, lbl[labels-1]), the
//             rest -infinity. For t = frames-2 .. 0, s from min(2t + 2, lenSB - 1) down to 0 (the rest -infinity):
//               b0 = beta[t+1][s]; b1 = s < lenSB-1 ? beta[t+1][s+1] : -inf
//               s < lenSB-2 && cur != blank && cur != lbl[s/2 + 1]: beta[t][s] = lse3(b0, b1, beta[t+1][s+2]) + p
//               otherwise                                            beta[t][s] = lse2(b0, b1) + p
//   gradient  per frame t < frames and class k: g_k = fold over the states s ascending with class(s) == k of
//               g_k = (g_k == -inf) ? ab : lse2(g_k, ab),  ab = alpha[t][s] + beta[t][s]        (g_k starts at -inf)
//             grad[t][k] = sd_exp(P(t,k)) - sd_exp((g_k + loss) - P(t,k)); frames t >= frames are 0.
//   Quirks kept (the composition is the same arithmetic, so it has them too): the log of an all-zero sum substitutes
//   SD_EPSILON (p_log), so lse3(-inf, -inf, -inf) = log(1e-5), a phantom alpha / beta in an unreachable 3-way state
//   that feeds the later frames; the gradient finalize clamps its exponent to [-88, 88] (sd_exp, a HALF result capped
//   at 65504 so HALF never returns +infinity) in the CPU helper and the CUDA kernel alike (the CUDA finalize, :216-217,
//   called the unclamped p_exp until it was aligned with the host reference), so one finalize graph is every backend's.
//
// ── The composition ──────────────────────────────────────────────────────────────────────────────────────────────────
// Every value is an ExprGraph below, authored once: the log-sum-exps with native's operation order and a storageRound
// after every native operation (a HALF / BFLOAT16 sample computes in FLOAT with Type's rounding points,
// WIDEN_HALF_BF16), the lattice step, the gradient fold and finalize, and the integral gate graphs of the sample's
// lengths and the row predicates. The two programs below only order them over a carried region:
//   emitCtcStreamed     one invocation per batch element (CarriedStageHooks.h CarriedRegion). The T loop and the state
//                       row loop are runtime LOOPs; alpha lives in the invocation's plan scratch (the lattice native
//                       keeps in its workspace), beta is one scratch row updated in place, and the gradient fold of a
//                       frame is a scratch row indexed by class, read-modify-written in ascending state order.
//   emitCtcTensorized   every batch element at once (CarriedStageHooks.h TensorizedRegion): the state row is a tensor
//                       over the iteration domain [batch, 2S + 1], the shifted rows s-1, s-2, s+1, s+2 are gathers from
//                       the carried tensor, alpha and alpha*beta histories are loop-carried [batch, T, 2S + 1] tensors
//                       scattered one frame per step, and the loss and the gradient are pointwise regions over [batch]
//                       and [batch, T, classes].
// Both reproduce the same operations in the same order for every element, so they agree with native and with each
// other bit for bit except through a lane's own declared exp / log / log1p ULP (TranscendentalUlp).

namespace sd {
namespace kernelspec {

// What a lane needs of the dispatch, read once from the row's CtcContract and operand ordinals.
struct CtcLatticeGeometry {
  CtcOpKind op = CtcOpKind::NONE;
  LongType batch = 0, frames = 0, classes = 0, maxLabels = 0;
  LongType blank = 0;  // normalizeCtcBlankIndex(raw, classes)
  // A HALF / BFLOAT16 sample: native's p_log1p<T> has no 16-bit specialization, so the generic template runs
  // log1p(static_cast<double>(e)) and rounds ONCE to T (platformmath.h:1105-1110); FLOAT and DOUBLE have their own
  // specializations (log1pf / log1p). The lattice's log1p leaf is evaluated where native evaluates it.
  bool log1pInDouble = false;
  // Kernel inputs: labels [batch, S], logits [batch, T, K], label lengths [batch], input lengths [batch]; and the one
  // output (ctc_loss: losses [batch]; ctc_loss_grad: gradients [batch, T, K]).
  int labels = -1, logits = -1, labelLengths = -1, inputLengths = -1;
  int output = -1;

  bool grad() const { return op == CtcOpKind::LOSS_GRAD; }
  // The blank-extended label row.
  LongType rows() const { return 2 * maxLabels + 1; }
  // One invocation's plan scratch (compute-type elements; the streamed program): alpha [T, rows], then (gradient) one
  // beta row and one gradient row of K classes.
  LongType alphaElements() const { return frames * rows(); }
  LongType betaOffset() const { return alphaElements(); }
  LongType gradOffset() const { return betaOffset() + rows(); }
  LongType scratchPerInvocation() const { return grad() ? gradOffset() + classes : alphaElements(); }
};

namespace ctc_lattice {

inline Expr negativeInfinity(ExprGraph& g) { return g.c(-std::numeric_limits<double>::infinity()); }

// ctcLog1pExp<T>(d): e = p_exp<T>(d); e >= 0 ? p_log1p<T>(e) : -infinity (a NaN d, both log-sum-exp arguments
// -infinity, fails the compare). Each native operation rounds to T. `log1pInDouble` (a HALF / BFLOAT16 sample): the
// log1p node is scoped to DOUBLE and the one storageRound after it is native's single rounding of the double result.
inline Expr log1pOfExp(ExprGraph& g, Expr d, bool log1pInDouble) {
  const Expr e = storageRound(exp(d));
  const Expr logged = log1p(e);
  if (log1pInDouble) g.setNodePolicy(logged, DataType::DOUBLE, false);
  return select(e >= 0.0, storageRound(logged), negativeInfinity(g));
}

// ctcLogSumExp<T>(a, b) = a >= b ? a + ctcLog1pExp(b - a) : b + ctcLog1pExp(a - b)
inline Expr logSumExp2(ExprGraph& g, Expr a, Expr b, bool log1pInDouble) {
  return select(a >= b, storageRound(a + log1pOfExp(g, storageRound(b - a), log1pInDouble)),
                storageRound(b + log1pOfExp(g, storageRound(a - b), log1pInDouble)));
}

// ctcLogSumExp3<T>(a, b, c): top = max(a, b, c) (a > b ? a : b, then > c ? : c); when top is -infinity
// all three inputs are -infinity and the log-sum-exp is -infinity (matching CtcContract.h ctcLogSumExp3).
inline Expr logSumExp3(ExprGraph& g, Expr a, Expr b, Expr c) {
  const Expr negInf = negativeInfinity(g);
  Expr topRaw = sdMax(a, b);
  topRaw = sdMax(topRaw, c);
  const Expr allNegInf = eq(topRaw, negInf);
  const Expr top = select(allNegInf, g.c(0.0), topRaw);
  const Expr ea = storageRound(exp(storageRound(a - top)));
  const Expr eb = storageRound(exp(storageRound(b - top)));
  const Expr ec = storageRound(exp(storageRound(c - top)));
  const Expr sum = storageRound(storageRound(ea + eb) + ec);
  const Expr logged =
      storageRound(log(select(eq(sum, g.c(0.0)), storageRound(g.c(static_cast<double>(SD_EPSILON))), sum)));
  return select(allNegInf, negInf, storageRound(logged + top));
}

// sd_exp<T, T>, rounded to T: exp of the exponent clamped to [-88, 88]; the HALF specialization caps its result at
// 65504 so HALF never returns +infinity (no other storage type can overflow from exp(88), so the probe is true only for
// HALF).
inline Expr clampedExp(ExprGraph& g, Expr x) {
  const Expr r = storageRound(sdExp(x));
  return select(eq(r, g.c(std::numeric_limits<double>::infinity())), g.c(math::kernel::kHalfMax), r);
}

}  // namespace ctc_lattice

// ── value graphs (the program's compute type, rounding where native's Type rounds) ─────────────────────────────────

// lse2(alpha[t-1][s], alpha[t-1][s-1]) + P: the lattice step through a state that takes from s and s - 1 (INPUT 0, 1:
// the two previous-frame states; INPUT 2: the frame's log-probability of the state's class). Beta's step has the same
// form over s and s + 1.
inline ExprGraph ctcStepGraph(bool log1pInDouble) {
  return exprGraphOf([log1pInDouble](ExprGraph& g) {
    return storageRound(ctc_lattice::logSumExp2(g, g.input(0), g.input(1), log1pInDouble) + g.input(2));
  });
}

// lse3(a0, a1, a2) + P: the step through a state that may also take from s - 2 (alpha) / s + 2 (beta).
inline ExprGraph ctcSkipStepGraph() {
  return exprGraphOf([](ExprGraph& g) {
    return storageRound(ctc_lattice::logSumExp3(g, g.input(0), g.input(1), g.input(2)) + g.input(3));
  });
}

// -lse2(alpha[frames-1][lenSB-1], alpha[frames-1][lenSB-2]): the sample's log loss.
inline ExprGraph ctcNegativeLogSumExpGraph(bool log1pInDouble) {
  return exprGraphOf(
      [log1pInDouble](ExprGraph& g) { return -ctc_lattice::logSumExp2(g, g.input(0), g.input(1), log1pInDouble); });
}

// The per-class gradient fold's step: (acc == -inf) ? term : lse2(acc, term) (INPUT 0 acc, INPUT 1 alpha*beta).
inline ExprGraph ctcAccumulateGraph(bool log1pInDouble) {
  return exprGraphOf([log1pInDouble](ExprGraph& g) {
    const Expr acc = g.input(0);
    return select(eq(acc, ctc_lattice::negativeInfinity(g)), g.input(1),
                  ctc_lattice::logSumExp2(g, acc, g.input(1), log1pInDouble));
  });
}

// alpha + beta, one native operation (a Type).
inline ExprGraph ctcAlphaBetaGraph() {
  return exprGraphOf([](ExprGraph& g) { return storageRound(g.input(0) + g.input(1)); });
}

// sd_exp(P) - sd_exp((g + loss) - P) (INPUT 0 the class's folded log alpha*beta, 1 the forward log loss, 2 P).
inline ExprGraph ctcGradientGraph() {
  return exprGraphOf([](ExprGraph& g) {
    const Expr shifted = storageRound(storageRound(g.input(0) + g.input(1)) - g.input(2));
    const Expr p2 = ctc_lattice::clampedExp(g, shifted);
    return storageRound(ctc_lattice::clampedExp(g, g.input(2)) - p2);
  });
}

// ── gate graphs (the integral position domain: every INPUT and the result are INT64; predicates are booleans) ──────

// min(raw, maximum): ctcEffectiveLengths' clamp of an input / label length to the padded extent.
inline ExprGraph ctcClampLengthGraph(LongType maximum) {
  return exprGraphOf([maximum](ExprGraph& g) {
    const Expr raw = g.input(0);
    return select(raw > static_cast<double>(maximum), g.c(static_cast<double>(maximum)), raw);
  });
}

// The sample is empty: frames <= 0 or labels <= 0 (INPUT 0 frames, 1 labels0).
inline ExprGraph ctcEmptyGraph() {
  return exprGraphOf([](ExprGraph& g) { return logicalOr(g.input(0) <= 0.0, g.input(1) <= 0.0); });
}

// The frame count addressing may read: frames, or 1 for an empty sample (so every coordinate stays in bounds).
inline ExprGraph ctcFramesUsedGraph() {
  return exprGraphOf([](ExprGraph& g) {
    return select(logicalOr(g.input(0) <= 0.0, g.input(1) <= 0.0), g.c(1.0), g.input(0));
  });
}

// The label count addressing may read: min(labels0, frames) (native truncates the label sequence to the frame
// count), or 1 for an empty sample.
inline ExprGraph ctcLabelsUsedGraph() {
  return exprGraphOf([](ExprGraph& g) {
    const Expr frames = g.input(0);
    const Expr labels = g.input(1);
    return select(logicalOr(frames <= 0.0, labels <= 0.0), g.c(1.0), select(labels > frames, frames, labels));
  });
}

// lenSB = 2 * labels + 1.
inline ExprGraph ctcExtendedLengthGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) * 2.0 + 1.0; });
}

// INPUT 0 + delta: a counter step (+1, -1) and the extended-row neighbours lenSB - 1, lenSB - 2, labels - 1.
inline ExprGraph ctcOffsetGraph(double delta) {
  return exprGraphOf([delta](ExprGraph& g) { return g.input(0) + delta; });
}

// A label inside [0, classes) is its own class; anything else reads the blank class, so a padded label past the
// sample's sequence never addresses outside the logits.
inline Expr ctcSaneClass(ExprGraph& g, Expr label, LongType classes, LongType blank) {
  return select(logicalAnd(label >= 0.0, label < static_cast<double>(classes)), label,
                g.c(static_cast<double>(blank)));
}
inline ExprGraph ctcSaneClassGraph(LongType classes, LongType blank) {
  return exprGraphOf([classes, blank](ExprGraph& g) { return ctcSaneClass(g, g.input(0), classes, blank); });
}

// The label of extended state s + delta's real index: min(max(s / 2 + delta, 0), S - 1) (INPUT 0 s).
inline ExprGraph ctcLabelIndexGraph(LongType maxLabels, double delta) {
  return exprGraphOf([maxLabels, delta](ExprGraph& g) {
    return min(max(g.input(0) / 2.0 + delta, 0.0), static_cast<double>(maxLabels - 1));
  });
}

// The extended row clamped to [0, rows - 1] after a shift by delta (the in-bounds neighbour a masked read addresses).
inline ExprGraph ctcShiftGraph(LongType rows, double delta) {
  return exprGraphOf([rows, delta](ExprGraph& g) {
    return min(max(g.input(0) + delta, 0.0), static_cast<double>(rows - 1));
  });
}

// The class of state s: blank for an even s (and past lenSB), the sample's label otherwise (INPUT 0 s, 1 lenSB, 2 the
// label lbl[s / 2]).
inline ExprGraph ctcClassGraph(LongType classes, LongType blank) {
  return exprGraphOf([classes, blank](ExprGraph& g) {
    const Expr s = g.input(0);
    const Expr evenState = eq(s - (s / 2.0) * 2.0, g.c(0.0));
    return select(logicalOr(evenState, s >= g.input(1)), g.c(static_cast<double>(blank)),
                  ctcSaneClass(g, g.input(2), classes, blank));
  });
}

// INPUT 0 > threshold: a state has a predecessor s - 1 (0) / s - 2 (1).
inline ExprGraph ctcAboveGraph(double threshold) {
  return exprGraphOf([threshold](ExprGraph& g) { return g.input(0) > threshold; });
}

// INPUT 0 < limit.
inline ExprGraph ctcBelowConstantGraph(double limit) {
  return exprGraphOf([limit](ExprGraph& g) { return g.input(0) < limit; });
}

// INPUT 0 < INPUT 1: a state inside lenSB, a frame inside the sample's frames.
inline ExprGraph ctcLessGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) < g.input(1); });
}

// s < lenSB - 1: beta's state s + 1 exists (INPUT 0 s, 1 lenSB).
inline ExprGraph ctcHasNextGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) < g.input(1) - 1.0; });
}

// INPUT 0 == INPUT 1.
inline ExprGraph ctcEqualGraph() {
  return exprGraphOf([](ExprGraph& g) { return eq(g.input(0), g.input(1)); });
}

// Alpha takes from s - 2: s > 1 && cur != blank && cur != lbl[s / 2 - 1] (INPUT 0 s, 1 cur, 2 the previous label).
inline ExprGraph ctcSkipAlphaGraph(LongType blank) {
  return exprGraphOf([blank](ExprGraph& g) {
    const Expr cur = g.input(1);
    return logicalAnd(logicalAnd(g.input(0) > 1.0, ne(cur, g.c(static_cast<double>(blank)))), ne(cur, g.input(2)));
  });
}

// Beta takes from s + 2: s < lenSB - 2 && cur != blank && cur != lbl[s / 2 + 1] (INPUT 0 s, 1 lenSB, 2 cur, 3 the
// next label).
inline ExprGraph ctcSkipBetaGraph(LongType blank) {
  return exprGraphOf([blank](ExprGraph& g) {
    const Expr cur = g.input(2);
    return logicalAnd(logicalAnd(g.input(0) < g.input(1) - 2.0, ne(cur, g.c(static_cast<double>(blank)))),
                      ne(cur, g.input(3)));
  });
}

// Alpha computes state s of frame t: s >= max(0, lenSB - 2 * (frames - t)) && s < lenSB (INPUT 0 s, 1 t, 2 lenSB,
// 3 frames); the other states of the frame stay -infinity.
inline ExprGraph ctcAlphaActiveGraph() {
  return exprGraphOf([](ExprGraph& g) {
    const Expr first = max(g.input(2) - (g.input(3) - g.input(1)) * 2.0, 0.0);
    return logicalAnd(g.input(0) >= first, g.input(0) < g.input(2));
  });
}

// Beta computes state s of frame t: s <= min(2t + 2, lenSB - 1) (INPUT 0 s, 1 t, 2 lenSB).
inline ExprGraph ctcBetaActiveGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) <= min(g.input(1) * 2.0 + 2.0, g.input(2) - 1.0); });
}

// t is the sample's last frame: t + 1 == frames (INPUT 0 t, 1 frames); t + 1 < frames is a frame beta updates.
inline ExprGraph ctcLastFrameGraph() {
  return exprGraphOf([](ExprGraph& g) { return eq(g.input(0) + 1.0, g.input(1)); });
}
inline ExprGraph ctcUpdateFrameGraph() {
  return exprGraphOf([](ExprGraph& g) { return (g.input(0) + 1.0) < g.input(1); });
}

// A frame whose gradient is written from the lattice: t < frames of a non-empty sample (INPUT 0 t, 1 frames,
// 2 labels0).
inline ExprGraph ctcGradientLiveGraph() {
  return exprGraphOf([](ExprGraph& g) {
    return logicalAnd(g.input(0) < g.input(1), logicalAnd(g.input(1) > 0.0, g.input(2) > 0.0));
  });
}

// Every graph the programs evaluate, built once from the dispatch's geometry. Admission walks ctcLatticeGraphUses over
// this struct; emission evaluates the same members.
struct CtcLatticeGraphs {
  // value domain
  ExprGraph step, skipStep, negativeLogSumExp, accumulate, alphaBeta, gradient;
  // gate domain, numeric
  ExprGraph frames, labels, framesUsed, labelsUsed, extended, advance, retreat, offsetM1, offsetM2, sane, labelCur,
      labelPrevious, labelNext, shiftM1, shiftM2, shiftP1, shiftP2, stateClass;
  // gate domain, predicates
  ExprGraph empty, hasPrevious1, hasPrevious2, hasNext, belowTwo, less, equal, skipAlpha, skipBeta, alphaActive,
      betaActive, lastFrame, updateFrame, gradientLive;
};

inline CtcLatticeGraphs ctcLatticeGraphsOf(const CtcLatticeGeometry& c) {
  CtcLatticeGraphs k;
  const LongType rows = c.rows();
  k.step = ctcStepGraph(c.log1pInDouble);
  k.skipStep = ctcSkipStepGraph();
  k.negativeLogSumExp = ctcNegativeLogSumExpGraph(c.log1pInDouble);
  k.accumulate = ctcAccumulateGraph(c.log1pInDouble);
  k.alphaBeta = ctcAlphaBetaGraph();
  k.gradient = ctcGradientGraph();
  k.frames = ctcClampLengthGraph(c.frames);
  k.labels = ctcClampLengthGraph(c.maxLabels);
  k.framesUsed = ctcFramesUsedGraph();
  k.labelsUsed = ctcLabelsUsedGraph();
  k.extended = ctcExtendedLengthGraph();
  k.advance = ctcOffsetGraph(1.0);
  k.retreat = ctcOffsetGraph(-1.0);
  k.offsetM1 = ctcOffsetGraph(-1.0);
  k.offsetM2 = ctcOffsetGraph(-2.0);
  k.sane = ctcSaneClassGraph(c.classes, c.blank);
  k.labelCur = ctcLabelIndexGraph(c.maxLabels, 0.0);
  k.labelPrevious = ctcLabelIndexGraph(c.maxLabels, -1.0);
  k.labelNext = ctcLabelIndexGraph(c.maxLabels, 1.0);
  k.shiftM1 = ctcShiftGraph(rows, -1.0);
  k.shiftM2 = ctcShiftGraph(rows, -2.0);
  k.shiftP1 = ctcShiftGraph(rows, 1.0);
  k.shiftP2 = ctcShiftGraph(rows, 2.0);
  k.stateClass = ctcClassGraph(c.classes, c.blank);
  k.empty = ctcEmptyGraph();
  k.hasPrevious1 = ctcAboveGraph(0.0);
  k.hasPrevious2 = ctcAboveGraph(1.0);
  k.hasNext = ctcHasNextGraph();
  k.belowTwo = ctcBelowConstantGraph(2.0);
  k.less = ctcLessGraph();
  k.equal = ctcEqualGraph();
  k.skipAlpha = ctcSkipAlphaGraph(c.blank);
  k.skipBeta = ctcSkipBetaGraph(c.blank);
  k.alphaActive = ctcAlphaActiveGraph();
  k.betaActive = ctcBetaActiveGraph();
  k.lastFrame = ctcLastFrameGraph();
  k.updateFrame = ctcUpdateFrameGraph();
  k.gradientLive = ctcGradientLiveGraph();
  return k;
}

// One ExprGraph evaluation a program makes, with the INPUT count it binds. Admission walks exactly this list.
struct CtcLatticeGraphUse {
  const ExprGraph* graph = nullptr;
  int inputs = 0;
  bool gate = false;       // the integral position domain
  bool predicate = false;  // a boolean value
  const char* what = "";
};

// The graphs `tensorized` (every element at once) or the streamed program evaluates for this dispatch, forward first,
// the gradient's backward pass after (ctc_loss_grad only).
inline std::vector<CtcLatticeGraphUse> ctcLatticeGraphUses(const CtcLatticeGraphs& k, const CtcLatticeGeometry& c,
                                                            bool tensorized) {
  std::vector<CtcLatticeGraphUse> uses;
  const auto valued = [&](const ExprGraph& graph, int inputs, const char* what) {
    uses.push_back(CtcLatticeGraphUse{&graph, inputs, false, false, what});
  };
  const auto numeric = [&](const ExprGraph& graph, int inputs, const char* what) {
    uses.push_back(CtcLatticeGraphUse{&graph, inputs, true, false, what});
  };
  const auto boolean = [&](const ExprGraph& graph, int inputs, const char* what) {
    uses.push_back(CtcLatticeGraphUse{&graph, inputs, true, true, what});
  };
  // The sample's lengths.
  numeric(k.frames, 1, "frames");
  numeric(k.labels, 1, "labels");
  boolean(k.empty, 2, "empty");
  numeric(k.framesUsed, 2, "framesUsed");
  numeric(k.labelsUsed, 2, "labelsUsed");
  numeric(k.extended, 1, "extended length");
  // The forward lattice.
  numeric(k.labelCur, 1, "label index");
  numeric(k.labelPrevious, 1, "previous label index");
  numeric(k.stateClass, 3, "state class");
  numeric(k.shiftM1, 1, "shift s-1");
  numeric(k.shiftM2, 1, "shift s-2");
  boolean(k.hasPrevious1, 1, "has s-1");
  boolean(k.hasPrevious2, 1, "has s-2");
  boolean(k.skipAlpha, 3, "alpha skip");
  boolean(k.alphaActive, 4, "alpha window");
  numeric(k.advance, 1, "counter advance");
  valued(k.step, 3, "lattice step");
  valued(k.skipStep, 4, "lattice skip step");
  valued(k.negativeLogSumExp, 2, "log loss");
  if (tensorized) {
    boolean(k.belowTwo, 1, "first frame states");
    boolean(k.less, 2, "inside");
    numeric(k.offsetM1, 1, "extended length - 1");
    numeric(k.offsetM2, 1, "extended length - 2");
  } else {
    numeric(k.sane, 1, "sane class");
  }
  if (!c.grad()) return uses;
  // The backward lattice and the gradient.
  numeric(k.labelNext, 1, "next label index");
  numeric(k.shiftP1, 1, "shift s+1");
  numeric(k.shiftP2, 1, "shift s+2");
  boolean(k.hasNext, 2, "has s+1");
  boolean(k.skipBeta, 4, "beta skip");
  boolean(k.betaActive, 3, "beta window");
  boolean(k.lastFrame, 2, "last frame");
  boolean(k.updateFrame, 2, "update frame");
  boolean(k.equal, 2, "equal");
  boolean(k.gradientLive, 3, "gradient frame");
  numeric(k.retreat, 1, "counter retreat");
  valued(k.alphaBeta, 2, "alpha + beta");
  valued(k.accumulate, 2, "gradient fold");
  valued(k.gradient, 3, "gradient");
  if (tensorized) {
    numeric(k.sane, 1, "sane class");
  } else {
    boolean(k.less, 2, "inside");
    numeric(k.offsetM1, 1, "extended length - 1");
    numeric(k.offsetM2, 1, "extended length - 2");
  }
  return uses;
}

// ── region plumbing shared by the two programs ────────────────────────────────────────────────────────────────────

// One sample's effective lengths in the gate domain.
template <typename Region>
struct CtcSample {
  typename Region::Value frames, labels0, empty, framesUsed, labelsUsed, extended;
};

template <typename Region>
CtcSample<Region> ctcSampleOf(Region& g, const CtcLatticeGeometry& c, const CtcLatticeGraphs& k,
                              const typename Region::Index& b) {
  using Value = typename Region::Value;
  using Values = std::vector<Value>;
  using Indices = std::vector<typename Region::Index>;
  CtcSample<Region> sample;
  sample.frames = g.gate(k.frames, Values{g.gateLoad(c.inputLengths, Indices{b})});
  sample.labels0 = g.gate(k.labels, Values{g.gateLoad(c.labelLengths, Indices{b})});
  sample.empty = g.gate(k.empty, Values{sample.frames, sample.labels0});
  sample.framesUsed = g.gate(k.framesUsed, Values{sample.frames, sample.labels0});
  sample.labelsUsed = g.gate(k.labelsUsed, Values{sample.frames, sample.labels0});
  sample.extended = g.gate(k.extended, Values{sample.labelsUsed});
  return sample;
}

// The tensorized region's provider gather / unique scatter over a loop-carried tensor of `shape` held in the compute
// type (a program intermediate: neither a kernel input nor an output), at runtime INT64 coordinates over the region's
// domain.
template <typename Region>
typename Region::Value ctcGather(Region& g, const typename Region::Value& base, const std::vector<LongType>& shape,
                                 const std::vector<typename Region::Index>& coordinates) {
  (void)g.bound(g.values);
  return g.indexed.gather(base, shape, g.lane.boundCompute(), coordinates, g.domain);
}

template <typename Region>
typename Region::Value ctcScatter(Region& g, const typename Region::Value& base, const std::vector<LongType>& shape,
                                  const std::vector<typename Region::Index>& coordinates,
                                  const typename Region::Value& updates) {
  (void)g.bound(g.values);
  return g.indexed.scatterUnique(base, shape, g.lane.boundCompute(), coordinates, g.domain, updates);
}

// A region over the same lane, types and operands with another iteration domain.
template <typename Region>
Region ctcRegionOver(const Region& g, std::vector<LongType> domain) {
  Region sibling(g);
  sibling.domain = std::move(domain);
  return sibling;
}

// A tensor of `shape` filled with `value` in the compute type: a loop-carried history or table's starting state.
template <typename Region>
typename Region::Value ctcFilled(Region& g, const std::vector<LongType>& shape, double value) {
  return g.bound(g.values).fill(shape, value);
}

// Output `output` written whole from `value`, a compute tensor of exactly the output's shape (the region's domain is
// the output's shape): narrowed to the output's storage type, then published once (TensorizedRegion::store).
template <typename Region>
void ctcStoreWhole(Region& g, int output, const typename Region::Value& value) {
  const DataType type = g.d.slot.outputs.at(static_cast<size_t>(output)).type;
  const auto e = g.bound(g.values);
  g.store(output, std::vector<typename Region::Index>{}, e.narrow(value, type, g.values.compute));
}

// ── the streamed program ─────────────────────────────────────────────────────────────────────────────────────────────

// One invocation per batch element `b` (CarriedRegion). Scratch layout (c.scratchPerInvocation() compute elements per
// invocation): alpha [T][rows] from 0; for ctc_loss_grad one beta row at betaOffset() and one gradient row of K
// classes at gradOffset(). Every runtime loop carries an INT64 gate counter beside its Index ordinal, so the row
// predicates stay in the gate domain.
template <typename Region>
void emitCtcStreamed(Region& g, const CtcLatticeGeometry& c, const CtcLatticeGraphs& k,
                     const typename Region::Index& b) {
  using Value = typename Region::Value;
  using Index = typename Region::Index;
  using Values = std::vector<Value>;
  using Indices = std::vector<Index>;
  const LongType T = c.frames, K = c.classes, R = c.rows();
  const auto at = [&](LongType v) { return g.index(v); };

  const Value negInf = g.constant(-std::numeric_limits<double>::infinity());
  const CtcSample<Region> sample = ctcSampleOf(g, c, k, b);
  const Index base = g.scale(b, c.scratchPerInvocation());
  const Index extended = g.indexFromLength(sample.extended);
  const auto alphaAt = [&](const Index& row, const Index& state) { return g.add(base, g.add(row, state)); };
  const auto indexOf = [&](const ExprGraph& graph, const Value& s) -> Index {
    return g.indexFromLength(g.gate(graph, Values{s}));
  };
  const auto labelAt = [&](const ExprGraph& indexGraph, const Value& s) -> Value {
    return g.gateLoad(c.labels, Indices{b, indexOf(indexGraph, s)});
  };

  // alpha[0]: P(0, blank) at state 0, P(0, lbl[0]) at state 1, -infinity at every other state.
  const Index firstRow = at(0);
  g.scratchStore(alphaAt(firstRow, at(0)), g.load(c.logits, Indices{b, at(0), at(c.blank)}));
  const Value firstLabel = g.gate(k.sane, Values{g.gateLoad(c.labels, Indices{b, at(0)})});
  g.scratchStore(alphaAt(firstRow, at(1)), g.load(c.logits, Indices{b, at(0), g.indexFromLength(firstLabel)}));
  g.loop(R - 2, Values{}, [&](const Index& i, const Values&) -> Values {
    g.scratchStore(alphaAt(firstRow, g.add(i, at(2))), negInf);
    return Values{};
  });

  // alpha[t], t = 1 .. T-1, from alpha[t-1]; the states the frame cannot reach stay -infinity.
  if (T > 1) {
    g.loop(T - 1, Values{g.gateConstant(1.0)}, [&](const Index& i, const Values& outer) -> Values {
      const Value tv = outer[0];
      const Index t = g.add(i, at(1));
      const Index previousRow = g.scale(i, R);
      const Index currentRow = g.scale(t, R);
      g.loop(R, Values{g.gateConstant(0.0)}, [&](const Index& s, const Values& inner) -> Values {
        const Value sv = inner[0];
        const Value label = labelAt(k.labelCur, sv);
        const Value previousLabel = labelAt(k.labelPrevious, sv);
        const Value cur = g.gate(k.stateClass, Values{sv, sample.extended, label});
        const Value prob = g.load(c.logits, Indices{b, t, g.indexFromLength(cur)});
        const Value stay = g.scratchLoad(alphaAt(previousRow, s));
        const Value one = g.select(g.gate(k.hasPrevious1, Values{sv}),
                                   g.scratchLoad(alphaAt(previousRow, indexOf(k.shiftM1, sv))), negInf);
        const Value two = g.select(g.gate(k.hasPrevious2, Values{sv}),
                                   g.scratchLoad(alphaAt(previousRow, indexOf(k.shiftM2, sv))), negInf);
        const Value viaTwo = g.apply(k.step, Values{stay, one, prob});
        const Value viaThree = g.apply(k.skipStep, Values{stay, one, two, prob});
        Value row = g.select(g.gate(k.skipAlpha, Values{sv, cur, previousLabel}), viaThree, viaTwo);
        row = g.select(g.gate(k.alphaActive, Values{sv, tv, sample.extended, sample.framesUsed}), row, negInf);
        g.scratchStore(alphaAt(currentRow, s), row);
        return Values{g.gate(k.advance, Values{sv})};
      });
      return Values{g.gate(k.advance, Values{tv})};
    });
  }

  // loss = -lse2(alpha[frames-1][lenSB-1], alpha[frames-1][lenSB-2])
  const Index lastRow = g.scale(g.add(g.indexFromLength(sample.framesUsed), at(-1)), R);
  const Value lastState = g.scratchLoad(alphaAt(lastRow, g.add(extended, at(-1))));
  const Value beforeLastState = g.scratchLoad(alphaAt(lastRow, g.add(extended, at(-2))));
  const Value forward = g.apply(k.negativeLogSumExp, Values{lastState, beforeLastState});
  if (!c.grad()) {
    g.store(c.output, Indices{b}, g.select(sample.empty, negInf, forward));
    return;
  }

  // beta and the gradient, frames descending. Beta is one scratch row updated in place in ascending state order (state
  // s reads the previous frame's s, s+1, s+2, none of them rewritten yet); the frame's gradient fold is the gradient
  // row.
  const Index betaBase = g.add(base, at(c.betaOffset()));
  const Index gradBase = g.add(base, at(c.gradOffset()));
  const Value extendedM1 = g.gate(k.offsetM1, Values{sample.extended});
  const Value extendedM2 = g.gate(k.offsetM2, Values{sample.extended});
  const Value lastLabel = g.gate(
      k.sane, Values{g.gateLoad(c.labels, Indices{b, g.indexFromLength(g.gate(k.offsetM1, Values{sample.labelsUsed}))})});
  // Native's beta buffer starts at -infinity: the frames past the sample's last never touch the row.
  g.loop(R, Values{}, [&](const Index& s, const Values&) -> Values {
    g.scratchStore(g.add(betaBase, s), negInf);
    return Values{};
  });
  g.loop(T, Values{g.gateConstant(static_cast<double>(T - 1))}, [&](const Index& i, const Values& outer) -> Values {
    const Value tv = outer[0];
    const Index t = g.add(at(T - 1), g.scale(i, -1));
    const Value isLast = g.gate(k.lastFrame, Values{tv, sample.framesUsed});
    const Value isUpdate = g.gate(k.updateFrame, Values{tv, sample.framesUsed});
    const Value blankProb = g.load(c.logits, Indices{b, t, at(c.blank)});
    const Value lastProb = g.load(c.logits, Indices{b, t, g.indexFromLength(lastLabel)});
    g.loop(R, Values{g.gateConstant(0.0)}, [&](const Index& s, const Values& inner) -> Values {
      const Value sv = inner[0];
      const Value label = labelAt(k.labelCur, sv);
      const Value nextLabel = labelAt(k.labelNext, sv);
      const Value cur = g.gate(k.stateClass, Values{sv, sample.extended, label});
      const Value prob = g.load(c.logits, Indices{b, t, g.indexFromLength(cur)});
      const Value stay = g.scratchLoad(g.add(betaBase, s));
      const Value one = g.select(g.gate(k.hasNext, Values{sv, sample.extended}),
                                 g.scratchLoad(g.add(betaBase, indexOf(k.shiftP1, sv))), negInf);
      const Value two = g.scratchLoad(g.add(betaBase, indexOf(k.shiftP2, sv)));
      const Value viaTwo = g.apply(k.step, Values{stay, one, prob});
      const Value viaThree = g.apply(k.skipStep, Values{stay, one, two, prob});
      Value row = g.select(g.gate(k.skipBeta, Values{sv, sample.extended, cur, nextLabel}), viaThree, viaTwo);
      row = g.select(g.gate(k.betaActive, Values{sv, tv, sample.extended}), row, negInf);
      const Value start = g.select(g.gate(k.equal, Values{sv, extendedM1}), blankProb,
                                   g.select(g.gate(k.equal, Values{sv, extendedM2}), lastProb, negInf));
      g.scratchStore(g.add(betaBase, s), g.select(isLast, start, g.select(isUpdate, row, stay)));
      return Values{g.gate(k.advance, Values{sv})};
    });
    // The frame's gradient fold: -infinity per class, then the states in ascending order, then the finalize per class.
    g.loop(K, Values{}, [&](const Index& kk, const Values&) -> Values {
      g.scratchStore(g.add(gradBase, kk), negInf);
      return Values{};
    });
    const Index frameRow = g.scale(t, R);
    g.loop(R, Values{g.gateConstant(0.0)}, [&](const Index& s, const Values& inner) -> Values {
      const Value sv = inner[0];
      const Value label = labelAt(k.labelCur, sv);
      const Value cur = g.gate(k.stateClass, Values{sv, sample.extended, label});
      const Index slot = g.add(gradBase, g.indexFromLength(cur));
      const Value term =
          g.apply(k.alphaBeta, Values{g.scratchLoad(alphaAt(frameRow, s)), g.scratchLoad(g.add(betaBase, s))});
      const Value folded = g.scratchLoad(slot);
      const Value merged = g.apply(k.accumulate, Values{folded, term});
      g.scratchStore(slot, g.select(g.gate(k.less, Values{sv, sample.extended}), merged, folded));
      return Values{g.gate(k.advance, Values{sv})};
    });
    const Value live = g.gate(k.gradientLive, Values{tv, sample.frames, sample.labels0});
    g.loop(K, Values{}, [&](const Index& kk, const Values&) -> Values {
      const Value prob = g.load(c.logits, Indices{b, t, kk});
      const Value value = g.apply(k.gradient, Values{g.scratchLoad(g.add(gradBase, kk)), forward, prob});
      g.store(c.output, Indices{b, t, kk}, g.select(live, value, g.constant(0.0)));
      return Values{};
    });
    return Values{g.gate(k.retreat, Values{tv})};
  });
}

// ── the tensorized program ───────────────────────────────────────────────────────────────────────────────────────────

// Every batch element at once (TensorizedRegion over the domain [batch, 2S + 1]: element (b, s) is state s of sample
// b). The state row is a loop-carried tensor; its shifted rows are provider gathers from it at clamped coordinates; the
// histories the gradient reads (alpha, then alpha + beta, both [batch, T, rows]) ride the loop tuple, one frame
// scattered per step. The loss is read from the frozen final alpha state in a region over [batch]. The per-class fold
// of alpha + beta is `rows` rounds over [batch, T], each folding one state of every (sample, frame) into its class's
// slot of a carried [batch, T, K] table by a unique scatter (a (sample, frame) element holds one class per round); the
// gradient is then pointwise over [batch, T, K] from that table.
template <typename Region>
void emitCtcTensorized(Region& g, const CtcLatticeGeometry& c, const CtcLatticeGraphs& k) {
  static_assert(Region::tensorized, "emitCtcTensorized is the tensorized region's program");
  using Value = typename Region::Value;
  using Index = typename Region::Index;
  using Values = std::vector<Value>;
  using Indices = std::vector<Index>;
  const LongType B = c.batch, T = c.frames, K = c.classes, R = c.rows();
  const std::vector<LongType> rowShape{B, R};
  const std::vector<LongType> historyShape{B, T, R};
  const auto at = [&](LongType v) { return g.index(v); };

  const Value negInf = g.constant(-std::numeric_limits<double>::infinity());
  const Index b = g.coordinate(0);
  const Index s = g.coordinate(1);
  const CtcSample<Region> sample = ctcSampleOf(g, c, k, b);

  // State s's class, its label neighbours and the predicates of the row, once for every frame.
  const Value label = g.gateLoad(c.labels, Indices{b, g.gate(k.labelCur, Values{s})});
  const Value previousLabel = g.gateLoad(c.labels, Indices{b, g.gate(k.labelPrevious, Values{s})});
  const Value cur = g.gate(k.stateClass, Values{s, sample.extended, label});
  const Value skipAlpha = g.gate(k.skipAlpha, Values{s, cur, previousLabel});
  const Value hasPrevious1 = g.gate(k.hasPrevious1, Values{s});
  const Value hasPrevious2 = g.gate(k.hasPrevious2, Values{s});
  const Index shiftM1 = g.gate(k.shiftM1, Values{s});
  const Index shiftM2 = g.gate(k.shiftM2, Values{s});

  // alpha[0]: P(0, cur) at the first two states, -infinity elsewhere.
  const Value firstFrame = g.select(g.gate(k.belowTwo, Values{s}), g.load(c.logits, Indices{b, at(0), cur}), negInf);
  Values initial{firstFrame, g.gateConstant(1.0)};
  if (c.grad()) initial.push_back(ctcScatter(g, g.zero(historyShape), historyShape, Indices{b, at(0), s}, firstFrame));
  Values forwardLast = initial;
  if (T > 1) {
    forwardLast = g.loop(T - 1, initial, [&](const Index& i, const Values& carried) -> Values {
      const Value& state = carried[0];
      const Value tv = carried[1];
      const Index t = g.add(i, at(1));
      const Value prob = g.load(c.logits, Indices{b, t, cur});
      const Value one = g.select(hasPrevious1, ctcGather(g, state, rowShape, Indices{b, shiftM1}), negInf);
      const Value two = g.select(hasPrevious2, ctcGather(g, state, rowShape, Indices{b, shiftM2}), negInf);
      const Value viaTwo = g.apply(k.step, Values{state, one, prob});
      const Value viaThree = g.apply(k.skipStep, Values{state, one, two, prob});
      Value row = g.select(skipAlpha, viaThree, viaTwo);
      row = g.select(g.gate(k.alphaActive, Values{s, tv, sample.extended, sample.framesUsed}), row, negInf);
      // After the sample's last frame the state stays alpha[frames-1].
      Values next{g.select(g.gate(k.less, Values{tv, sample.framesUsed}), row, state), g.gate(k.advance, Values{tv})};
      if (c.grad()) next.push_back(ctcScatter(g, carried[2], historyShape, Indices{b, t, s}, row));
      return next;
    });
  }

  // loss = -lse2(alpha[frames-1][lenSB-1], alpha[frames-1][lenSB-2]), one value per batch element.
  Region perSample = ctcRegionOver(g, std::vector<LongType>{B});
  const Index bb = perSample.coordinate(0);
  const CtcSample<Region> own = ctcSampleOf(perSample, c, k, bb);
  const Value lastState =
      ctcGather(perSample, forwardLast[0], rowShape, Indices{bb, perSample.gate(k.offsetM1, Values{own.extended})});
  const Value beforeLastState =
      ctcGather(perSample, forwardLast[0], rowShape, Indices{bb, perSample.gate(k.offsetM2, Values{own.extended})});
  const Value forward = perSample.apply(k.negativeLogSumExp, Values{lastState, beforeLastState});
  if (!c.grad()) {
    ctcStoreWhole(perSample, c.output,
                  perSample.select(own.empty, perSample.constant(-std::numeric_limits<double>::infinity()), forward));
    return;
  }

  // beta, frames descending, with the alpha + beta history the gradient folds.
  const Value alphaHistory = forwardLast[2];
  const Value extendedM1 = g.gate(k.offsetM1, Values{sample.extended});
  const Value extendedM2 = g.gate(k.offsetM2, Values{sample.extended});
  const Value lastLabel =
      g.gate(k.sane, Values{g.gateLoad(c.labels, Indices{b, g.gate(k.offsetM1, Values{sample.labelsUsed})})});
  const Value atLast = g.gate(k.equal, Values{s, extendedM1});
  const Value atBeforeLast = g.gate(k.equal, Values{s, extendedM2});
  const Value nextLabel = g.gateLoad(c.labels, Indices{b, g.gate(k.labelNext, Values{s})});
  const Value skipBeta = g.gate(k.skipBeta, Values{s, sample.extended, cur, nextLabel});
  const Value hasNext = g.gate(k.hasNext, Values{s, sample.extended});
  const Index shiftP1 = g.gate(k.shiftP1, Values{s});
  const Index shiftP2 = g.gate(k.shiftP2, Values{s});
  const Values backward = g.loop(
      T, Values{negInf, g.gateConstant(static_cast<double>(T - 1)), g.zero(historyShape)},
      [&](const Index& i, const Values& carried) -> Values {
        const Value& beta = carried[0];
        const Value tv = carried[1];
        const Index t = g.add(g.scale(i, -1), at(T - 1));
        const Value isLast = g.gate(k.lastFrame, Values{tv, sample.framesUsed});
        const Value isUpdate = g.gate(k.updateFrame, Values{tv, sample.framesUsed});
        const Value prob = g.load(c.logits, Indices{b, t, cur});
        const Value blankProb = g.load(c.logits, Indices{b, t, at(c.blank)});
        const Value lastProb = g.load(c.logits, Indices{b, t, lastLabel});
        const Value one = g.select(hasNext, ctcGather(g, beta, rowShape, Indices{b, shiftP1}), negInf);
        const Value two = ctcGather(g, beta, rowShape, Indices{b, shiftP2});
        const Value viaTwo = g.apply(k.step, Values{beta, one, prob});
        const Value viaThree = g.apply(k.skipStep, Values{beta, one, two, prob});
        Value row = g.select(skipBeta, viaThree, viaTwo);
        row = g.select(g.gate(k.betaActive, Values{s, tv, sample.extended}), row, negInf);
        const Value start = g.select(atLast, blankProb, g.select(atBeforeLast, lastProb, negInf));
        const Value next = g.select(isLast, start, g.select(isUpdate, row, beta));
        const Value alphaHere = ctcGather(g, alphaHistory, historyShape, Indices{b, t, s});
        const Value term = g.apply(k.alphaBeta, Values{alphaHere, next});
        return Values{next, g.gate(k.retreat, Values{tv}),
                      ctcScatter(g, carried[2], historyShape, Indices{b, t, s}, term)};
      });
  const Value termHistory = backward[2];

  // The per-class fold of alpha * beta, over [batch, T]: round s folds state s of every (sample, frame) into its class's
  // slot of the carried [batch, T, K] table, in ascending state order (the order native's fold takes). A (sample, frame)
  // element holds one class per round, so the unique scatter's destinations are distinct across the domain.
  const std::vector<LongType> tableShape{B, T, K};
  Region perFrame = ctcRegionOver(g, std::vector<LongType>{B, T});
  const Index bt = perFrame.coordinate(0);
  const Index tt = perFrame.coordinate(1);
  const CtcSample<Region> frameSample = ctcSampleOf(perFrame, c, k, bt);
  const Values folded = perFrame.loop(
      R, Values{ctcFilled(perFrame, tableShape, -std::numeric_limits<double>::infinity())},
      [&](const Index& i, const Values& carried) -> Values {
        const Value& table = carried[0];
        const Value sv = perFrame.broadcastIndex(i, perFrame.domainShape());
        const Value stateLabel = perFrame.gateLoad(c.labels, Indices{bt, perFrame.gate(k.labelCur, Values{sv})});
        const Value stateClass = perFrame.gate(k.stateClass, Values{sv, frameSample.extended, stateLabel});
        const Value term = ctcGather(perFrame, termHistory, historyShape, Indices{bt, tt, i});
        const Value held = ctcGather(perFrame, table, tableShape, Indices{bt, tt, stateClass});
        const Value merged = perFrame.apply(k.accumulate, Values{held, term});
        const Value takes = perFrame.gate(k.less, Values{sv, frameSample.extended});
        return Values{ctcScatter(perFrame, table, tableShape, Indices{bt, tt, stateClass},
                                 perFrame.select(takes, merged, held))};
      });

  // The gradient: pointwise over [batch, T, K] from the folded table, the sample's loss and the logits.
  Region perElement = ctcRegionOver(g, tableShape);
  const Index bk = perElement.coordinate(0);
  const Index tk = perElement.coordinate(1);
  const Index kk = perElement.coordinate(2);
  const CtcSample<Region> mine = ctcSampleOf(perElement, c, k, bk);
  const Value lossHere = ctcGather(perElement, forward, std::vector<LongType>{B}, Indices{bk});
  const Value prob = perElement.load(c.logits, Indices{bk, tk, kk});
  const Value value = perElement.apply(k.gradient, Values{folded[0], lossHere, prob});
  const Value live = perElement.gate(k.gradientLive, Values{tk, mine.frames, mine.labels0});
  ctcStoreWhole(perElement, c.output, perElement.select(live, value, perElement.constant(0.0)));
}

// The program a region runs: `invocation` names the batch element on a streamed region; a tensorized region holds
// every element as an element of its domain and ignores it.
template <typename Region>
void emitCtcLatticeProgram(Region& g, const CtcLatticeGeometry& c, const CtcLatticeGraphs& k,
                           const typename Region::Index& invocation) {
  if constexpr (Region::tensorized) {
    (void)invocation;
    emitCtcTensorized(g, c, k);
  } else {
    emitCtcStreamed(g, c, k, invocation);
  }
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CTCLATTICETEMPLATES_H
