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

#ifndef LIBND4J_KERNELSPEC_FOLDULPBOUNDS_H
#define LIBND4J_KERNELSPEC_FOLDULPBOUNDS_H

#include <array/DataType.h>
#include <graph/kernelspec/ContractionUlpBounds.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

// How far a fold (a reduction, a normalization row, a pooling or LRN window, the T carried steps of a recurrence)
// evaluated by a lane or a vendor library may sit from native's own result -- the sibling of ContractionUlpBounds.h.
// Who orders the fold is read off the registrations (FoldOrder below), never off a hand-maintained engine table. Unlike
// a contraction, whose residual is declared per (artifact, registrant, dtype) (ContractionUlpBounds.h
// contractionResidualUlp), no fold figure is declared per engine: a pair that does not owe its bits is held to
// foldCeilingUlp.
//
// Parity against native is bit-exact (ADR-0184, decision 5) where both sides fold in native's association. The
// framework states that association once, as data (ReduceBlock.h: ReduceBlockSpec, ReduceOrder in KernelLaneTables.h;
// the CPU whole-array fold is `chunks` contiguous partials merged linearly, chunks = min(max(1, n / 1024), min(64,
// env_maxThreads())), so on CPU it depends on the thread count for n >= 2048 and nativeCpuReduceThreadCap() is the one
// function that resolves it; the CUDA fold and every norm row are declared trees that do not), and every lane whose
// REDUCE EXPANDS folds in it. Such a lane owes native its bits for every plain fold family, and a residual there is a
// lowering defect to repair at the line that consumes the resolved order, never a tolerance.
//
// The exception is a fold whose association the evaluator owns: an eager vendor library (oneDNN, cuDNN, MIOpen, ACL,
// MPS, Accelerate, TPU/XLA), a delegation lane whose emitted REDUCE is a library primitive declared not native-ordered
// (onednn_graph, acl, nnapi: LibraryReduceSemantics::nativeFoldOrder false), and a recurrence, whose T steps each carry
// a K contraction in the lane's own contraction order (ContractionUlpBounds.h). Such a pair is held to the
// reassociation envelope foldCeilingUlp below at the call's own fold length. The translation of such an engine still
// sets every numeric knob the vendor exposes (an accumulator at least as wide as native's, a deterministic algorithm,
// no atomics), but no residual figure is declared for it. KernelSpecConsistency.cpp's catalog inventory prints
// FOLD_FAMILY, ENGINE_FOLD_ORDER, NATIVE_FOLD_ORDER, FOLD_ULP_CEILING and FOLD_ROW lines (read by FoldUlp.java);
// platform-tests' FoldUlpMeasurementTest prints what each engine really reaches (FOLD_ULP_MEASURED), against that
// envelope. No parity test states an epsilon of its own for a fold.
//
// The unit. The envelope is relative to the magnitude M of the fold, in units of the output dtype's unit in the
// last place at magnitude 1 (contractionUlpUnit: 2^-52 DOUBLE, 2^-23 FLOAT32, 2^-10 HALF, 2^-7 BFLOAT16):
//
//   |native - engine| <= ulp * contractionUlpUnit(dtype) * M
//
// It is relative to M and not to the result because a fold that cancels leaves a result far smaller than the terms it
// summed, and a reassociation moves it by a share of the terms, not of the result. M per family (FoldMagnitude.java):
//   SUM, NORM1     sum |x_i|                         MEAN      sum |x_i| / n
//   PROD           |prod x_i|                        NORM2     sqrt(sum x_i^2)
//   AVG_POOL       sum over the window |x| / taps    SOFTMAX   p_i, the row's probability
//   LOGSUMEXP, LOG_SOFTMAX   1 + |result|            LRN       |result|
//   SOFTMAX_BP     s_i (|g_i| + sum_j |g_j s_j|)
//   LAYER_NORM, GROUP_NORM   |gamma_i| r (mean|x| + |x_i - mu|) + |beta_i|, r = 1 / sqrt(var + eps)
//   RMS_NORM       |gamma_i x_i| r + |beta_i|        BATCH_NORM  |gamma_i| r |x_i - mean_i| + |beta_i|
//   RECURRENCE     the largest single-step magnitude, max_t,j (sum_k |W_jk| + sum_k |U_jk x_tk| + |b_j|), for a
//                  carried state with |h| <= 1.
//   SUM_SQUARES    sum x_i^2                         MEAN_SQUARES  sum x_i^2 / n
//   L2_NORMALIZE   |x_i| / sqrt(sum_j x_j^2 + eps), the result's own magnitude
//   LAYER_NORM_BP  the input gradient (output 0) of a layer norm, dx_i = r (a_i - A - xhat_i B) with a = gradOut * gain,
//                  xhat = (x - mu) r, A = mean a, B = mean(a xhat): r (|a_i| + 2 m_a + r m_x m_ax
//                  + |xhat_i| (4 m_ax + r m_x m_a)), m_a = mean|a|, m_ax = mean|a xhat|, m_x = mean|x|.
//   LAYER_NORM_BP_STORED  the same input gradient composed of stored steps (layer_norm_bp): r ((1 + r m_x) (|a_i|
//                  + m_a + 3 |xhat_i| m_ax) + m_a + r m_x m_ax + |xhat_i| (m_ax + r m_x m_a)), r = 1 / sqrt(var + eps).
//                  Both layer-norm backward families state their means over each normalized group (any set of
//                  normalized axes), and their other outputs: the gain gradient of channel c folds d xhat over the
//                  elements of c, M_c = sum_c |d| (|xhat| (2 + w r m_x) + r m_x), w = 1 for the stored family's
//                  Welford variance, 0 otherwise; the bias gradient folds d, M_c = sum_c |d|.
//
// The ceiling. Two orders of the same n-term fold differ by at most 2 gamma_{n-1} sum|x_i| (Higham, 4.1), gamma_k =
// k a / (1 - k a) at the accumulator's unit roundoff a (never above FLOAT32's 2^-24: HALF and BFLOAT16 accumulate in
// FLOAT32, as ReduceContract's accumulatorType and contractionCeilingUlp assume). Every rounding after the fold
// (the divide by n, the sqrt, the epilogue operations, the store) happens once per side on a value of magnitude at
// most (1 + gamma) M. foldCeilingCoefficient states the bound of each family as a coefficient of M, and
// foldEpilogueRoundings the count k of separately rounded accumulator-type operations after the fold, per side:
//   SUM NORM1 PROD   2 g1 + 2 (u) (1 + g1)                            k = 0
//   MEAN AVG_POOL    2 g1 + 2 (a + u) (1 + g1)                        k = 1 (the divide)
//   NORM2            gn / sqrt(1 - gn) + 2 (a + u) (1 + gn)           k = 1 (the sqrt); the sqrt halves a relative error
//   SOFTMAX          2 g1 / (1 - g1)^2 + 2 (a + u) (1 + g1)           k = 1 (the divide); 1/S moves by 2 g1 / (1 - g1)^2
//   LOGSUMEXP        2 g1 / (1 - g1) + 2 a ln n + 2 (a + u)           k = 1 (the add of the max); ln S moves by
//   LOG_SOFTMAX                                                       2 g1 / (1 - g1) absolute, S in [1, n]
//   SOFTMAX_BP       2 g1 + 2 (2 a + u) (1 + g1)                      k = 2 (the difference, the product)
//   LAYER_NORM       2 gn + 2 (9 a + u) (1 + gn)                      k = 9 (mean, center, variance, eps, sqrt, 1/x,
//   GROUP_NORM                                                        scale, gain, bias)
//   RMS_NORM         gn / sqrt(1 - gn) + 2 (6 a + u) (1 + gn)         k = 6
//   BATCH_NORM       2 (7 a + u)                                      k = 7; no fold (the moments are supplied): the
//                                                                     residual is the vendor's evaluation order of
//                                                                     the elementwise epilogue
//   LRN              2 beta gn + 2 (3 a + u) (1 + gn)                 k = 3 (bias + alpha s, pow, product); (c + s)^-beta
//                                                                     has relative sensitivity <= beta to s; n = window
//   RECURRENCE       T (2 gK + 4 u + 2 (8 a))                         per step: the K contraction's own envelope
//                                                                     (contractionCeilingUlp) plus 8 elementwise
//                                                                     roundings; T steps of a carried state that does
//                                                                     not expand (gates in [0, 1], |h| <= 1) add
//   SUM_SQUARES      2 gn + 2 (u) (1 + gn)                          k = 0; each term x_i * x_i rounds once in the
//                                                                   accumulator type (or not at all, fused into the
//                                                                   add), so with the n - 1 adds of any association
//                                                                   a term carries at most n roundings: gn per side,
//                                                                   the fold NORM2 takes before its root
//   MEAN_SQUARES     2 e + 2 (a + u) (1 + e), e = gn + u (1 + gn)   k = 1 (the divide); each term is
//                                                                   storageRound(x_i * x_i): the product's rounding a,
//                                                                   the storage rounding u, then the n - 1 adds, so a
//                                                                   term moves by at most (1 + a)(1 + u)(1 + g1) - 1
//                                                                   <= (1 + gn)(1 + u) - 1 = e per side
//   L2_NORMALIZE     gn / (1 - gn)^(3/2) + 2 (3 a + u) / sqrt(1 - gn)  k = 3 (the eps add, the sqrt, the divide); S =
//                                                                   sum x^2 moves by at most gn S per side (as
//                                                                   SUM_SQUARES' fold), and S + eps by the same share
//                                                                   (eps >= 0), so y = x / sqrt(S + eps) is the
//                                                                   exact result times (1 + t)^(-1/2), |t| <= gn; two
//                                                                   such factors differ by at most gn (1 - gn)^(-3/2)
//                                                                   (mean value: the derivative is at most
//                                                                   (1 - gn)^(-3/2) / 2 over an interval of 2 gn), and
//                                                                   each rounding acts on |y| <= M / sqrt(1 - gn)
//   LAYER_NORM_BP    2 gn + 2 (14 a + u) (1 + gn)                   k = 14, first order. Per side, each fold moves by
//                                                                   at most gn of its terms' magnitude: A by gn m_a, B
//                                                                   by gn m_ax, mu by gn m_x, and r by gn relatively
//                                                                   (the centered variance carries n + 1 roundings per
//                                                                   term, gamma_{n+1}, and the root halves it). Those
//                                                                   move xhat_i by r gn m_x + gn |xhat_i| and B by gn
//                                                                   (2 m_ax + r m_x m_a); collected through dx_i = r (a_i
//                                                                   - A - xhat_i B) with |A| <= m_a and |B| <= m_ax, every
//                                                                   share is at most gn M_i. The 14 separately rounded
//                                                                   accumulator-type operations: the mean and variance
//                                                                   divides, the eps add, the sqrt and the reciprocal
//                                                                   (5, shared by the row); then a, the centering, the
//                                                                   scale by r, the two mean divides, xhat_i B, a - A,
//                                                                   the subtraction and the final scale by r (9). Each
//                                                                   perturbs dx_i by at most a share a of a term M_i
//                                                                   already bounds, of magnitude at most (1 + gn) M_i.
//                                                                   The centering's second-order term n (mu~ - mu)^2 in
//                                                                   the variance is dropped, as every line here drops
//                                                                   the products of two roundings. The fused backward
//                                                                   (LayerNormTemplates.h, unstored forms) rounds in
//                                                                   AccT. Its gain and bias gradients (outputs 1 and
//                                                                   2) fold the R elements of a channel: d_j xhat_j and
//                                                                   d_j. Per side the fold moves by gamma_R of its
//                                                                   terms, and each xhat_j by r_j gn m_x + gn |xhat_j|
//                                                                   (its group's folds) plus 7 roundings (the 5 shared
//                                                                   statistics, the centering and the scale), so the
//                                                                   SAME coefficient evaluated at N = max(R, n) bounds
//                                                                   them (gamma_R, gamma_n <= gamma_N, and 7 <= k), with
//                                                                   the per-output M stated above.
//   LAYER_NORM_BP_STORED  2 gn + 2 (14 a + 15 u) (1 + gn)           k = 14, first order: layer_norm_bp
//                                                                   (layer_norm.cpp) composes NDArray steps, each
//                                                                   writing its result to the storage type. The 14
//                                                                   steps are the stored mean and variance, the eps
//                                                                   add, the sqrt, the centering, the divide giving
//                                                                   xhat, a = gradOut * gain, the stored mean of a,
//                                                                   a xhat, its stored mean, xhat B, a - A, the
//                                                                   subtraction and the final divide; each rounds in
//                                                                   the accumulator type (a) and to storage (u), the
//                                                                   last u being the output's store, and eps itself
//                                                                   is stored once more (u): 14 a + 15 u. The folds
//                                                                   move as LAYER_NORM_BP's, except the variance:
//                                                                   SummaryStatsVariance is Welford's updating fold,
//                                                                   whose relative error is n kappa a (Chan, Golub and
//                                                                   LeVeque 1983, the updating algorithm), kappa <= 1 +
//                                                                   |mu| / sigma. Relative to var + eps that is at most
//                                                                   gn (1 + r |mu|) <= gn (1 + r m_x), so r moves by
//                                                                   that share (twice the root's half, kept as slack
//                                                                   for the update's lower-order terms) and the
//                                                                   r-relative part of M_i, r (|a_i| + m_a + 3 |xhat_i|
//                                                                   m_ax), carries the factor (1 + r m_x). Its gain and
//                                                                   bias gradients are LAYER_NORM_BP's, at N = max(R,
//                                                                   n), with xhat's r-relative move gn (1 + r m_x)
//                                                                   |xhat| and 8 stored steps (8 a + 9 u, inside 14 a +
//                                                                   15 u).
// (g1 = gamma_{n-1}, gn = gamma_n, K = the contraction length, T = the step count.) A ceiling is the largest residual a
// reassociation can produce: a residual above it is a defect of the lane or of the measurement, never a tolerance.
// The inventory prints it at two fold lengths per (family, dtype) (FOLD_ULP_CEILING) so FoldUlpTableConsistencyTest
// can tie the Java copy of these formulas to this one; a comparison is held to the ceiling at its own n.

namespace sd {
namespace kernelspec {

// The fold families. A family names a way of folding, never an op: which catalog row belongs to which
// family is stated structurally by KernelSpecConsistency.cpp's FOLD_ROW lines (the row's own norm, reduce or
// convolution expansion and its reduce program), so no consumer keeps a second name table.
enum class FoldFamily : uint8_t {
  SUM = 0,
  MEAN,
  PROD,
  NORM1,
  NORM2,
  LOGSUMEXP,
  SOFTMAX,
  LOG_SOFTMAX,
  SOFTMAX_BP,
  LAYER_NORM,
  GROUP_NORM,
  RMS_NORM,
  BATCH_NORM,
  LRN,
  AVG_POOL,
  RECURRENCE,
  SUM_SQUARES,
  MEAN_SQUARES,
  L2_NORMALIZE,
  LAYER_NORM_BP,
  LAYER_NORM_BP_STORED,
};

inline const std::vector<FoldFamily>& foldFamilies() {
  static const std::vector<FoldFamily> families{
      FoldFamily::SUM,        FoldFamily::MEAN,       FoldFamily::PROD,       FoldFamily::NORM1,
      FoldFamily::NORM2,      FoldFamily::LOGSUMEXP,  FoldFamily::SOFTMAX,    FoldFamily::LOG_SOFTMAX,
      FoldFamily::SOFTMAX_BP, FoldFamily::LAYER_NORM, FoldFamily::GROUP_NORM, FoldFamily::RMS_NORM,
      FoldFamily::BATCH_NORM, FoldFamily::LRN,        FoldFamily::AVG_POOL,   FoldFamily::RECURRENCE,
      FoldFamily::SUM_SQUARES, FoldFamily::MEAN_SQUARES, FoldFamily::L2_NORMALIZE, FoldFamily::LAYER_NORM_BP,
      FoldFamily::LAYER_NORM_BP_STORED};
  return families;
}

inline const char* foldFamilyName(FoldFamily family) {
  switch (family) {
    case FoldFamily::SUM:
      return "SUM";
    case FoldFamily::MEAN:
      return "MEAN";
    case FoldFamily::PROD:
      return "PROD";
    case FoldFamily::NORM1:
      return "NORM1";
    case FoldFamily::NORM2:
      return "NORM2";
    case FoldFamily::LOGSUMEXP:
      return "LOGSUMEXP";
    case FoldFamily::SOFTMAX:
      return "SOFTMAX";
    case FoldFamily::LOG_SOFTMAX:
      return "LOG_SOFTMAX";
    case FoldFamily::SOFTMAX_BP:
      return "SOFTMAX_BP";
    case FoldFamily::LAYER_NORM:
      return "LAYER_NORM";
    case FoldFamily::GROUP_NORM:
      return "GROUP_NORM";
    case FoldFamily::RMS_NORM:
      return "RMS_NORM";
    case FoldFamily::BATCH_NORM:
      return "BATCH_NORM";
    case FoldFamily::LRN:
      return "LRN";
    case FoldFamily::AVG_POOL:
      return "AVG_POOL";
    case FoldFamily::RECURRENCE:
      return "RECURRENCE";
    case FoldFamily::SUM_SQUARES:
      return "SUM_SQUARES";
    case FoldFamily::MEAN_SQUARES:
      return "MEAN_SQUARES";
    case FoldFamily::L2_NORMALIZE:
      return "L2_NORMALIZE";
    case FoldFamily::LAYER_NORM_BP:
      return "LAYER_NORM_BP";
    case FoldFamily::LAYER_NORM_BP_STORED:
      return "LAYER_NORM_BP_STORED";
  }
  return "UNKNOWN";
}

// The fold lengths of FoldUlpMeasurementTest's corpus, and the second, small length the ceiling is also printed at.
// Reductions and rows fold kFoldMeasurementN elements, a pooling or LRN window kFoldMeasurementWindow (7 x 7), a
// recurrence carries a K = kFoldMeasurementRecurrenceK contraction for kFoldMeasurementRecurrenceT steps.
inline constexpr int kFoldMeasurementN = 4096;
inline constexpr int kFoldMeasurementSmallN = 16;
inline constexpr int kFoldMeasurementWindow = 49;
inline constexpr int kFoldMeasurementRecurrenceK = 256;
inline constexpr int kFoldMeasurementRecurrenceT = 64;
// The largest LRN beta the ceiling covers (beta in (0, 1]).
inline constexpr double kFoldLrnBetaMax = 1.0;

// One (n, aux) point a ceiling is stated at: n is the fold length (a window, or K of a recurrence); aux is the LRN
// beta or the recurrence's step count T, 0 for every other family.
struct FoldCeilingPoint {
  double n;
  double aux;
};

// The points the inventory prints a family's ceiling at: a small length first, the corpus length LAST.
inline std::vector<FoldCeilingPoint> foldCeilingPoints(FoldFamily family) {
  const double small = static_cast<double>(kFoldMeasurementSmallN);
  switch (family) {
    case FoldFamily::LRN:
      return {{small, kFoldLrnBetaMax}, {static_cast<double>(kFoldMeasurementWindow), kFoldLrnBetaMax}};
    case FoldFamily::AVG_POOL:
      return {{small, 0.0}, {static_cast<double>(kFoldMeasurementWindow), 0.0}};
    case FoldFamily::RECURRENCE:
      return {{small, 1.0},
              {static_cast<double>(kFoldMeasurementRecurrenceK),
               static_cast<double>(kFoldMeasurementRecurrenceT)}};
    default:
      return {{small, 0.0}, {static_cast<double>(kFoldMeasurementN), 0.0}};
  }
}

// The count of separately rounded accumulator-type operations a family performs after its fold, per side (the
// k of the ceiling formulas above; for RECURRENCE, per step).
inline int foldEpilogueRoundings(FoldFamily family) {
  switch (family) {
    case FoldFamily::SUM:
    case FoldFamily::NORM1:
    case FoldFamily::PROD:
    case FoldFamily::SUM_SQUARES:
      return 0;
    case FoldFamily::MEAN_SQUARES:
    case FoldFamily::MEAN:
    case FoldFamily::NORM2:
    case FoldFamily::LOGSUMEXP:
    case FoldFamily::LOG_SOFTMAX:
    case FoldFamily::SOFTMAX:
    case FoldFamily::AVG_POOL:
      return 1;
    case FoldFamily::SOFTMAX_BP:
      return 2;
    case FoldFamily::LRN:
    case FoldFamily::L2_NORMALIZE:
      return 3;
    case FoldFamily::LAYER_NORM_BP:
    case FoldFamily::LAYER_NORM_BP_STORED:
      return 14;
    case FoldFamily::RMS_NORM:
      return 6;
    case FoldFamily::BATCH_NORM:
      return 7;
    case FoldFamily::RECURRENCE:
      return 8;
    case FoldFamily::LAYER_NORM:
    case FoldFamily::GROUP_NORM:
      return 9;
  }
  return 0;
}

// The accumulator's unit roundoff: the output storage's, never above FLOAT32's 2^-24 (HALF and BFLOAT16 accumulate
// in FLOAT32). 0.0 for a dtype that carries no declaration.
inline double foldAccumulatorRoundoff(DataType outputType) {
  const double unit = contractionUlpUnit(outputType);
  if (unit <= 0.0) return 0.0;
  const double u = unit / 2.0;
  const double single = std::ldexp(1.0, -24);
  return u < single ? u : single;
}

// gamma_k = k a / (1 - k a), infinity once k a >= 1 (gamma is undefined) and 0 for an empty fold.
inline double foldGamma(double k, double accumulatorRoundoff) {
  if (k <= 0.0) return 0.0;
  if (k * accumulatorRoundoff >= 1.0) return std::numeric_limits<double>::infinity();
  return k * accumulatorRoundoff / (1.0 - k * accumulatorRoundoff);
}

// The ceiling of `family` at fold length n (and aux, see FoldCeilingPoint), as a coefficient of M:
// |native - engine| <= foldCeilingCoefficient * M for ANY association of the fold. 0.0 for a dtype that carries no
// declaration or an empty fold; infinity when gamma is undefined at this n.
inline double foldCeilingCoefficient(FoldFamily family, DataType outputType, double n, double aux) {
  const double unit = contractionUlpUnit(outputType);
  if (unit <= 0.0 || n < 1.0) return 0.0;
  const double infinity = std::numeric_limits<double>::infinity();
  const double u = unit / 2.0;
  const double a = foldAccumulatorRoundoff(outputType);
  const double k = static_cast<double>(foldEpilogueRoundings(family));
  const double g1 = foldGamma(n - 1.0, a);
  const double gn = foldGamma(n, a);
  // k accumulator-type roundings and the store's, on each side, of a value of magnitude at most (1 + g) M.
  const auto rounding = [&](double g) { return 2.0 * (k * a + u) * (1.0 + g); };
  switch (family) {
    case FoldFamily::SUM:
    case FoldFamily::NORM1:
    case FoldFamily::PROD:
    case FoldFamily::MEAN:
    case FoldFamily::AVG_POOL:
    case FoldFamily::SOFTMAX_BP:
      return 2.0 * g1 + rounding(g1);
    case FoldFamily::NORM2:
    case FoldFamily::RMS_NORM:
      if (!(gn < 1.0)) return infinity;
      return gn / std::sqrt(1.0 - gn) + rounding(gn);
    case FoldFamily::SOFTMAX:
      if (!(g1 < 1.0)) return infinity;
      return 2.0 * g1 / ((1.0 - g1) * (1.0 - g1)) + rounding(g1);
    case FoldFamily::LOGSUMEXP:
    case FoldFamily::LOG_SOFTMAX:
      if (!(g1 < 1.0)) return infinity;
      return 2.0 * g1 / (1.0 - g1) + 2.0 * a * std::log(n) + 2.0 * (k * a + u);
    case FoldFamily::LAYER_NORM:
    case FoldFamily::GROUP_NORM:
      return 2.0 * gn + rounding(gn);
    case FoldFamily::BATCH_NORM:
      return rounding(0.0);
    case FoldFamily::LRN:
      return 2.0 * aux * gn + rounding(gn);
    case FoldFamily::RECURRENCE:
      return aux * (2.0 * gn + 4.0 * u + 2.0 * k * a);
    case FoldFamily::SUM_SQUARES:
    case FoldFamily::LAYER_NORM_BP:
      return 2.0 * gn + rounding(gn);
    case FoldFamily::MEAN_SQUARES: {
      const double e = gn + u * (1.0 + gn);
      return 2.0 * e + rounding(e);
    }
    case FoldFamily::L2_NORMALIZE: {
      if (!(gn < 1.0)) return infinity;
      const double root = std::sqrt(1.0 - gn);
      return gn / (root * root * root) + rounding(1.0 / root - 1.0);
    }
    case FoldFamily::LAYER_NORM_BP_STORED:
      // Each of the k stored steps rounds at a and then to storage at u; eps's own storage rounding is the one u more.
      return 2.0 * gn + 2.0 * (k * a + (k + 1.0) * u) * (1.0 + gn);
  }
  return 0.0;
}

// foldCeilingCoefficient in the unit of contractionUlpUnit: the envelope a comparison whose two sides do not owe each
// other their bits is held to at (n, aux).
inline double foldCeilingUlp(FoldFamily family, DataType outputType, double n, double aux) {
  const double unit = contractionUlpUnit(outputType);
  if (unit <= 0.0) return 0.0;
  return foldCeilingCoefficient(family, outputType, n, aux) / unit;
}

// Who orders a fold (ADR-0184 decision 5). Every value is read off a registration, never a hand-maintained engine
// list -- the fold counterpart of ContractionOrder:
//   FRAMEWORK  the fold runs in native's association: an EXPANDed REDUCE takes the central ReduceOrder, and a lane
//              that EMITs REDUCE without declaring library semantics states its statements are native-exact folds
//              (TensorLaneTable::monoidSemantics; openvino's CumSum, say, adds a floating SUM in native's order).
//   VENDOR     a library orders it: a lane whose emitted REDUCE is a library primitive declared not native-ordered
//              (LibraryReduceSemantics::nativeFoldOrder false; a floating fold reaches it only under ADR-0180's
//              permission), or an eager vendor helper (its REDUCE/1 and NORM/1 mappings are the vendor's own folds).
// Two folds owe each other their bits only when both are FRAMEWORK -- and, for a RECURRENCE, only when its steps'
// contractions owe theirs too (contractionOrdersOweBits). Every other pair is held to foldCeilingUlp at the call's
// own fold length: a bound for ANY two associations. No fold figure is declared per engine (the contraction's
// residual is, ContractionUlpBounds.h).
enum class FoldOrder : uint8_t { FRAMEWORK = 0, VENDOR };

inline const char* foldOrderName(FoldOrder order) {
  switch (order) {
    case FoldOrder::FRAMEWORK: return "FRAMEWORK";
    case FoldOrder::VENDOR: return "VENDOR";
  }
  return "?";
}

inline bool foldOrdersOweBits(FoldOrder left, FoldOrder right) {
  return left == FoldOrder::FRAMEWORK && right == FoldOrder::FRAMEWORK;
}

// The order of `lane`'s folds, from its own tensor table (impl/ContractTemplates.cpp).
FoldOrder laneFoldOrder(const RegisteredLaneTables& lane);

// The order of native's own folds on this artifact (impl/ContractTemplates.cpp): libnd4j's own, the association
// ReduceOrder states, except on a descriptor artifact, whose every eager op runs on its own lane.
FoldOrder nativeFoldOrder();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_FOLDULPBOUNDS_H
