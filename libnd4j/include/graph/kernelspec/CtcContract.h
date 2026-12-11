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

#ifndef LIBND4J_KERNELSPEC_CTCCONTRACT_H
#define LIBND4J_KERNELSPEC_CTCCONTRACT_H

#include <array/DataType.h>
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/CtcOpKind.h>
#include <math/platformmath.h>
#include <system/common.h>

#include <string>
#include <vector>

// The CTC region (ADR-0159): the one statement of what ctc_loss / ctc_loss_grad / ctc_beam /
// ctc_greedy_decoder mean, shared by the native CPU and CUDA helpers and the carried-region lattice (ADR-0184). No
// delegation vendor lists the op: cuDNN's CTC loss normalizes with a softmax (below) and MIOpen has no admissible
// row. The native helpers (helpers/cpu/ctcLoss.cpp, helpers/cuda/ctcLoss.cu,
// helpers/impl/ctcBeam.cpp, helpers/{cpu,cuda}/ctc_decode.*) are the reference.
//
//  - Blank: ONE rule, defined against the class count K (the logits' last extent): a blank index in
//    [0, K) is used as given; any other value (-1 included) selects the last class, K - 1.
//  - Effective lengths: frames = min(inputLength, T); labels = min(labelLength, S) (T, S the padded
//    extents); a sample with frames <= 0 or labels <= 0 is EMPTY; otherwise labels = min(labels,
//    frames) (native truncates the label sequence to the frame count).
//  - Empty sample: loss = -infinity (native's value), gradient rows all zero.
//  - Gradient frames t >= frames are zero (the loss does not depend on those logits).
//  - Input normalization: native uses the logits x AS log-probabilities (the op documents log-softmax
//    input and never checks); its loss is -log p(x) and its gradient exp(x) - gamma, gamma the CTC
//    posterior. A vendor that applies its own softmax (cuDNN CUDNN_LOSS_NORMALIZATION_SOFTMAX) computes
//    on x - lse_t(x) instead. Every alignment path visits each frame once, so the two differ by exact
//    per-frame terms and gamma is the same: over a sample's frames t < frames,
//      loss_native = loss_vendor - sum_t lse_t(x)
//      grad_native = grad_vendor + exp(x) - exp(x - lse_t(x))
//    Reaching native's result from such a vendor takes a native edit of the vendor's loss and gradient (and of
//    its values for an empty sample, frames t >= frames and an infeasible sample below). A delegation never edits a
//    vendor result (ADR-0184), so no vendor lists ctc_loss / ctc_loss_grad and the native op, or the lattice lane,
//    computes them. Native's own values: an empty sample (below), frames t >= frames (zero gradient), and an
//    infeasible sample (frames < labels + adjacent repeated labels: no alignment, loss +infinity, gradient rows
//    t < frames NaN, since native's exp(x) - exp(-inf + inf - x)).
//  - Index dtype: labels and both length arrays may each arrive as any ALL_INDICES dtype; the
//    native helpers (helpers/{cpu,cuda}/ctcLoss.*, ctcWidestIndexType in helpers/ctc.h) dispatch all
//    three at one shared index type, the widest of the three by element size, so unifying them for
//    the templated kernel body never narrows (truncates) any one of them.
//  - Log-sum-exp: ctcLogSumExp / ctcLogSumExp3 below, the only implementation (host and device).
namespace sd {
namespace kernelspec {

// CtcOpKind and ctcOpKindName: CtcOpKind.h.

// What the native op assumes about its logits.
enum class CtcInputNormalization : uint8_t {
  LOG_SOFTMAX_ASSUMED = 0,  // ctc_loss / ctc_loss_grad / ctc_greedy_decoder: used as log-probabilities, unchecked
  NORMALIZED_BY_OP,         // ctc_beam with normalize_logits: the op subtracts log-sum-exp per frame itself
};

template <typename T>
SD_HOST_DEVICE SD_INLINE T ctcNegativeInfinity() {
  // log(0): a real -infinity for every float type (half/bfloat16 included), the identity of the recursion
  return -DataTypeUtils::infinityOrMax<T>();
}

// log(x) for x > 0, -infinity otherwise.
template <typename T>
SD_HOST_DEVICE SD_INLINE T ctcLogOrNegativeInfinity(T x) {
  return x > static_cast<T>(0) ? math::p_log<T>(x) : ctcNegativeInfinity<T>();
}

// log(1 + e^d) for d <= 0 through log1p (keeps the e^d tail log(1 + e^d) would round away); a NaN d
// (both log-sum-exp arguments -infinity) gives -infinity.
template <typename T>
SD_HOST_DEVICE SD_INLINE T ctcLog1pExp(T d) {
  const T e = math::p_exp<T>(d);
  return e >= static_cast<T>(0) ? math::p_log1p<T>(e) : ctcNegativeInfinity<T>();
}

// log(e^a + e^b)
template <typename T>
SD_HOST_DEVICE SD_INLINE T ctcLogSumExp(T a, T b) {
  return a >= b ? a + ctcLog1pExp<T>(b - a) : b + ctcLog1pExp<T>(a - b);
}

// log(e^a + e^b + e^c)
template <typename T>
SD_HOST_DEVICE SD_INLINE T ctcLogSumExp3(T a, T b, T c) {
  T top = a > b ? a : b;
  top = top > c ? top : c;
  // All three inputs are -infinity -> log(0) = -infinity (p_log(0) substitutes SD_EPSILON, which would
  // fabricate a finite log-probability on unreachable states of infeasible alignments).
  if (top == ctcNegativeInfinity<T>()) return ctcNegativeInfinity<T>();
  return math::p_log<T>(math::p_exp<T>(a - top) + math::p_exp<T>(b - top) + math::p_exp<T>(c - top)) + top;
}

// The one blank rule: [0, classes) as given, anything else the last class.
SD_HOST_DEVICE SD_INLINE LongType normalizeCtcBlankIndex(LongType blank, LongType classes) {
  return blank >= 0 && blank < classes ? blank : classes - 1;
}

struct CtcLengths {
  LongType frames = 0;
  LongType labels = 0;
  bool empty = true;
};

// The effective lengths of one sample (header comment).
SD_HOST_DEVICE SD_INLINE CtcLengths ctcEffectiveLengths(LongType rawFrames, LongType rawLabels, LongType maxFrames,
                                                        LongType maxLabels) {
  CtcLengths lengths;
  lengths.frames = rawFrames > maxFrames ? maxFrames : rawFrames;
  lengths.labels = rawLabels > maxLabels ? maxLabels : rawLabels;
  lengths.empty = lengths.frames <= 0 || lengths.labels <= 0;
  if (!lengths.empty && lengths.labels > lengths.frames) lengths.labels = lengths.frames;
  return lengths;
}

struct CtcContract {
  // Non-empty: a delegated vendor cannot reproduce this call's native semantics (the native op still runs).
  std::string reason;
  bool supported() const { return reason.empty(); }

  CtcOpKind op = CtcOpKind::NONE;
  LongType batch = 0, maxFrames = 0, classes = 0, maxLabels = 0;
  LongType rawBlank = -1;
  LongType blank = -1;  // normalizeCtcBlankIndex(rawBlank, classes)

  DataType logitType = DataType::UNKNOWN;
  DataType labelType = DataType::UNKNOWN;
  DataType inputLengthType = DataType::UNKNOWN;
  DataType labelLengthType = DataType::UNKNOWN;

  CtcInputNormalization normalization = CtcInputNormalization::LOG_SOFTMAX_ASSUMED;

  // The native results the region states (header comment); every vendor must reproduce them.
  bool emptyLossIsNegativeInfinity = true;
  bool zeroGradientOutsideFrames = true;
};

// Shape/dtype core; operands in the native op's own order (ctc_loss: labels, logits, labelLengths,
// inputLengths; ctc_beam / ctc_greedy_decoder: logits[, sequence lengths]).
CtcContract describeCtcContract(CtcOpKind op, const std::vector<std::vector<LongType>>& inputShapes,
                                const std::vector<DataType>& inputTypes, LongType rawBlank);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CTCCONTRACT_H
