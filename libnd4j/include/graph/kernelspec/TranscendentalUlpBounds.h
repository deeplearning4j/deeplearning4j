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

#ifndef LIBND4J_KERNELSPEC_TRANSCENDENTALULPBOUNDS_H
#define LIBND4J_KERNELSPEC_TRANSCENDENTALULPBOUNDS_H

#include <array/DataType.h>
#include <graph/kernelspec/KernelExpr.h>

#include <cmath>
#include <cstdint>
#include <vector>

// How far a transcendental evaluated by a vendor primitive may sit from native's own libm result.
//
// Parity against native is bit-exact. The one declared exception is the transcendental class below (exp, expm1,
// log, log1p, sqrt, tanh, sin, cos, tan, asin, acos, atan, atan2, sinh, cosh, asinh, acosh, atanh, erf, erfc,
// pow) when a lane maps the op to its target's own library primitive (stablehlo.exponential, mx::exp, a
// libdevice call) instead of composing it from the shared bodies in KernelExprMath.cpp. That primitive is the
// vendor's rounding, which native cannot reproduce, so the lane may differ from native by a small number of
// ULP of the OUTPUT dtype. This header is the ONE place that number is declared, per (evaluator, op, output
// dtype). Every consumer reads it from here and states no epsilon of its own:
//   - ApproximateLeaves.cpp's declaredVendorLeaves: the lane-keyed leaf walk that gives a row its vendor ULP
//     bound (CONTRACT_ROW_VENDOR_ULP) and the leaf-envelope radius (LeafEnvelope.cpp);
//   - KernelSpecConsistency.cpp's catalog inventory, which prints ENGINE_TRANSCENDENTAL_EVALUATOR per lane and
//     one TRANSCENDENTAL_ULP line per declared (evaluator, op, dtype), the census's and the parity tests' view;
//   - platform-tests' TranscendentalUlp, which reads those report lines.
// Nothing outside the class gets an allowance: every other op, and every transcendental a lane evaluates
// through a libm leaf that is bit-exact with native's (the EXACT evaluator), stays bit-exact. A NaN, an
// infinity or a signed zero is never inside any bound: a different special-value outcome is a defect to fix
// at its root (NumericsPermission.h, "SIGNIFICANT"), not a rounding difference.
//
// The numbers. Every entry starts from the threshold the framework already states for a deviation that is not
// significant (NumericsPermission.h): a FLOAT32 / DOUBLE output within kNotSignificantUlpWide ULP, a HALF /
// BFLOAT16 output within kNotSignificantUlpNarrow ULP measured after rounding to storage. A narrow output is
// computed in FLOAT32 on every lane and rounded once, so a FLOAT32 deviation of a few ULP moves the stored value
// by at most one narrow ULP. The constants below repeat those thresholds only because this header must not pull
// Environment.h into every lane table; ApproximateLeaves.cpp static_asserts them equal to NumericsPermission.h's.
// An entry changes here, together with its source token, when a published or measured figure replaces the
// default: the parity comparators report the largest observed distance beside the declared one so the
// replacement is a measurement and not a guess.
//
// CUDA_LIBDEVICE is the one evaluator whose vendor publishes a per-function table, so its FLOAT32 and DOUBLE
// entries are per op: the larger of the default and the maximum ULP error NVIDIA documents for the libdevice
// function native CUDA calls for that op (cudaLibdeviceDocumentedUlp). A declaration under that maximum states
// what the vendor says is false. The documented figure is the distance from the correctly rounded result, the
// vendor's "maximum observed" error over extensive but not exhaustive testing: a stated bound, not a guarantee.
// It does not include the error of a host libm that a comparison uses as its reference, so a cross-artifact
// comparison against that libm can exceed it by that libm's own error; the parity test measures against a
// correctly rounded reference.
//
// The intrinsic class is the one entry that is not a flat number: CUDA's __expf is documented at
// 2 + floor(abs(1.173 * x)) ULP, so its bound grows with the argument and is meaningful only where the
// comparison holds the argument (a cross-artifact parity test), never as a per-row flat bound.
//
// One entry carries an ABSOLUTE component beside its relative figure: oneDNN's jit log (kOneDnnLogTableAbsUlp). Its
// table folds the exponent bias into entries near -88, so it errs by a fixed amount, not by a fraction of the result.
// Near log = 0 no relative figure holds that, so the component is stated on its own (TranscendentalUlpBound::
// ulpAbsAtUnit) and read only where a comparison is on an absolute scale (a LOG_SOFTMAX / LOGSUMEXP fold, M >= 1).

namespace sd {
namespace kernelspec {

// Who evaluates a lane's, or a native artifact's, transcendental primitives.
//   EXACT                a libm leaf bit-exact with native's own call (the host libm on a CPU lane, the
//                        libdevice call native CUDA makes on a CUDA lane), or a shared composition that
//                        replays it: no allowance, the comparison stays bit-exact.
//   XLA_TPU              the elementary-function library behind PJRT/XLA's stablehlo.exponential, log, tanh,
//                        sine, cosine, tan, power, atan2, ... (StableHloKernelExprEmitter.cpp).
//   MLX_DEVICE           mlx::core's GPU-class kernels (Metal, MLX's CUDA backend) behind mx::exp, mx::log,
//                        mx::tanh, ... (MlxKernelExprLane.cpp's kexprDirect on a non-CPU device).
//   CUDA_LIBDEVICE       a native CUDA kernel's libdevice call compared with the host libm artifact: the
//                        cross-artifact case where native itself uses two libms.
//   CUDA_FAST_INTRINSIC  a native CUDA kernel that calls the hardware intrinsic form (__expf) where the host
//                        artifact calls expf: the attention softmax of the FP8-KV readers.
//   ONEDNN_ELTWISE       oneDNN's JIT eltwise injector (jit_uni_eltwise_injector.cpp) behind an eager oneDNN
//                        activation or activation-gradient row (ProgramApiMapping::transcendentalEvaluator): its
//                        own polynomial exp / log / log1p / tanh, not the host libm native calls, and eltwise_pow's
//                        closed forms beside the libm powf of its general path.
//   ACL_NEON             Arm Compute Library's NEON kernels (NEExpLayer, NELogLayer, NEActivationLayer TANH /
//                        LOGISTIC / ELU / SOFT_RELU / SWISH, NEElementwisePower, NESoftmaxLayer,
//                        NENormalizationLayer, NEBatchNormalizationLayer) behind an eager ACL row: its own vectorised
//                        exp / log / tanh / pow, and the reciprocal-square-root estimate with Newton steps for sqrt. Delegated by user ruling 2026-11-25 with NO declared bound: accuracy is UNTESTED
//                        on the dev host (no ARM runner), so declaredTranscendentalUlp declares nothing and the
//                        census prints such a row as COVERAGE_DELEGATION_UNTESTED (KernelSpecConsistency.cpp).
//   CUDNN                cuDNN's own kernels behind an eager cuDNN row (cudnnActivationForward / Backward SIGMOID,
//                        TANH, ELU, SWISH; cudnnSoftmaxForward ACCURATE / LOG; cudnnLRNCrossChannelForward /
//                        Backward's pow; the cudnnRNN tanh / sigmoid gates): its own exp / expm1 / log / tanh / pow,
//                        not native's libdevice calls. No bound is declared until the cuDNN measurement test
//                        (platform-tests, on the CUDA host) states one, so the census prints its rows as
//                        COVERAGE_DELEGATION_UNTESTED meanwhile; the measured figure replaces that, never a guess.
//   MIOPEN               MIOpen's own kernels behind an eager MIOpen row (miopenActivationForward / Backward LOGISTIC,
//                        TANH, ELU, SOFTRELU, POWER; miopenSoftmaxForward_V2 ACCURATE / LOG and the log-softmax
//                        backward that recomputes it; miopenLRNForward / Backward's pow). Delegated with NO declared
//                        bound, following the user's ACL ruling of 2026-11-25: no ROCm runner measures it, so its
//                        rows are COVERAGE_DELEGATION_UNTESTED.
//   OPENVINO_JIT         the OpenVINO CPU plugin's own JIT exp (jit_exp_emitter, OpenVINO 2026.0.0) behind the
//                        OpenVINO lane's EXP leaf (OpenVinoKernelExprLane.cpp's kexprExpLeaf), between the special
//                        points the leaf takes from native's expf. EXP only: the lane declares no other function.
enum class TranscendentalEvaluator : uint8_t {
  EXACT = 0,
  XLA_TPU = 1,
  MLX_DEVICE = 2,
  CUDA_LIBDEVICE = 3,
  CUDA_FAST_INTRINSIC = 4,
  ONEDNN_ELTWISE = 5,
  ACL_NEON = 6,
  CUDNN = 7,
  MIOPEN = 8,
  OPENVINO_JIT = 9,
};

inline constexpr int kTranscendentalEvaluatorCount = 10;

// ULP of a FLOAT32 / DOUBLE output, and of a HALF / BFLOAT16 output after the storage round. Equal to
// NumericsPermission.h's kNotSignificantUlpWide / kNotSignificantUlpNarrow (ApproximateLeaves.cpp asserts it).
inline constexpr double kTranscendentalUlpWide = 2.0;
inline constexpr double kTranscendentalUlpNarrow = 1.0;

// CUDA C++ Programming Guide 12.9.0, "Mathematical Functions", intrinsic functions (the 13.5 guide's single-precision
// intrinsic table states the same): the maximum ULP error of __expf(x) is 2 + floor(abs(1.173 * x)).
inline constexpr double kCudaFastExpBaseUlp = 2.0;
inline constexpr double kCudaFastExpUlpPerAbsInput = 1.173;

// Source tokens: one word each, printed on the TRANSCENDENTAL_ULP report line. A CUDA_LIBDEVICE figure that is
// NVIDIA's documented maximum for a function carries cuda-math-api-doc-<function> (cudaLibdeviceDocumentedUlp).
inline constexpr const char* kTranscendentalSourcePolicy = "numerics-policy-default";
inline constexpr const char* kTranscendentalSourceCudaFastExp = "cuda-guide-expf-intrinsic";
inline constexpr const char* kTranscendentalSourceOneDnnExp = "onednn-3.8.1-exp-ln2f-reduction";
inline constexpr const char* kTranscendentalSourceOneDnnExpm1 = "onednn-3.8.1-elu-exp-minus-one-below-minus-one";

// oneDNN 3.8.1's exp (jit_uni_eltwise_injector.cpp, exp_compute_vector_fwd) reduces r = x - n * ln2 with ONE float
// constant, ln2f = 0x3f317218 = 0.693147182464599609375, where native's expf is correctly rounded within one ULP. The
// constant sits |ln2f - ln2| = 1.9047e-9 from ln2, so r carries an absolute error of n * 1.9047e-9 and exp(x) the same
// relative error: n * 1.9047e-9 * 2^24 = n * 0.03196 ULP at the narrowest relative spacing. The injector clamps x to
// [ln FLT_MIN, ln FLT_MAX] (exp_ln_flt_max_f = 0x42b17218), so n <= 128 and the reduction alone contributes at most
// 4.09 ULP: floor 4, added to the policy default that covers its fifth-order polynomial. Measured 3 ULP at x = 87
// (n = 126, DerivedDelegationHelperParityTest#expHalfOverflowCapIsPeeledAndHonoured). A VENDOR GAP, tracked in
// ADR-0157 "Numerics": a two-constant (hi + lo) ln2 reduction would close it.
inline constexpr double kOneDnnExpReductionUlp = 4.0;

// oneDNN 3.8.1's eltwise_elu evaluates expm1 as exp(x) - 1 with the exp above. Its error relative to |exp(x) - 1|
// grows without bound as x -> 0, so the eager oneDNN ELU row (onednnPrimitives.cpp eluFixup) recomputes natively
// every x in (-1, 0), both zeros, the subnormals and NaN, and keeps the vendor's value only on x <= -1 (x > 0 is
// x itself). There e = exp(x) < 1/2 and r = e - 1 lies in [-1, -1/2), so ULP(e) <= ULP(r) / 2: exp's declared
// figure (kTranscendentalUlpWide + kOneDnnExpReductionUlp ULP of e) is at most half that many ULP of r, and the
// subtraction rounds once more, half an ULP of r. Measured 1 ULP at x = -1 (OneDnnHelperParityTest#eluMatchesGeneric).
inline constexpr double kOneDnnExpm1Ulp = (kTranscendentalUlpWide + kOneDnnExpReductionUlp) / 2.0 + 0.5;

// oneDNN 3.8.1's log (jit_uni_eltwise_injector.cpp, log_compute_vector_fwd) takes the BIASED exponent E of x and the
// 5-bit mantissa index i, and returns E * ln2f + entry_i + p(z), z = m * r_i - 1. entry_i (log_predefined_values)
// stores -127 ln2 - log(r_i) as ONE float. The entries lie in [-88.31, -87.65], where the float spacing is 2^-17,
// so each one carries up to 2^-18 = 32 * 2^-23 of ABSOLUTE rounding error. pres = E * ln2f + entry_i (|pres| <=
// |log x| + 0.42) keeps that error through the cancellation, and E * |ln2f - ln2| <= 254 * 1.9047e-9 = 4.06 * 2^-23
// adds to it. The polynomial in |z| <= 1/32 contributes under 0.01 * 2^-23. So the log errs by up to 36.07 * 2^-23
// absolutely beside its relative rounding (the policy default). Near log x = 0 that is many ULP of the result: pres
// for i = 0 is 127 * ln2f - 88.029693603515625 = -1.4305e-6, so log(1 + 2^-23) comes out about -1.31e-6, and only
// x == 1 exactly is blended to 0. Entry 9 (r = 0.875) gives pres = 0.1335282326 against -log(0.875) = 0.1335313926.
// That -3.160e-6 is the gap OneDnnHelperParityTest's log_softmax length=2 row measured: vendor -0.1269249 against
// native -0.1269280 at x = {3.25, 1.25}. The figure is in units of 2^-23 at magnitude 1 (ulpAbsAtUnit), and
// OneDnnHelperParityTest#logSoftmaxLogLeafCarriesTheInjectorTableAbsoluteError prints the measured leaf
// (ONEDNN_LOG_LEAF_ABS_MAX) beside it. A narrow output keeps the narrow default: 37 * 2^-23 is 0.0045 of a HALF ULP
// at 1. A VENDOR GAP, tracked in ADR-0157 "Numerics": an unbiased-exponent table would close it.
inline constexpr double kOneDnnLogTableAbsUlp = 37.0;
inline constexpr const char* kTranscendentalSourceOneDnnLog = "onednn-3.8.1-log-biased-exponent-table";

// oneDNN 3.8.1's eltwise_pow(alpha = 1, beta) (pow_compute_vector_fwd). The general path calls libm powf, native's own
// call (platformmath.h p_pow). The closed forms (beta == -1: 1 / x, 0.5: sqrt(x), 2: x * x, and the exact 0 and 1)
// are correctly rounded, where glibc's powf is documented within 0.82 ULP, so they may sit one ULP from native: inside
// the policy default. beta == 0.5 also moves two value classes, a declared vendor edge and not a ULP figure:
// sqrt(-0) = -0 where powf(-0, 0.5) = +0, and sqrt(-inf) = NaN where powf(-inf, 0.5) = +inf.
inline constexpr const char* kTranscendentalSourceOneDnnPow = "onednn-3.8.1-pow-closed-forms";

// The OpenVINO CPU plugin's jit_exp_emitter (OpenVINO 2026.0.0) against native's expf at FLOAT32, between the points
// the lane's EXP leaf takes from expf itself (NaN, overflow, +-88, the subnormal tail): measured 6 ULP at most over all
// 2^32 FLOAT32 bit patterns, at x = 87.1607132 (0x42ae5249; OpenVinoTranscendentalUlpMeasurementTest exhaustive sweep),
// with the subnormal-tail form's 2 ULP inside it. HALF and BFLOAT16 keep the narrow policy default (measured 1).
inline constexpr double kOpenVinoExpMeasuredUlp = 6.0;
inline constexpr const char* kTranscendentalSourceOpenVinoExp = "openvino-2026.0-jit-exp-measured";

// One declared bound, in ULP of the output dtype.
struct TranscendentalUlpBound {
  // The most ULP the evaluator's result may sit from native's at an argument of 0. 0.0 declares no allowance.
  double ulp = 0.0;
  // Additional ULP per unit of |argument|; 0.0 for every flat entry.
  double ulpPerAbsInput = 0.0;
  // An ABSOLUTE error beside `ulp`, in units of the output dtype's ULP at magnitude 1 (unit(dtype), 2^-23 at
  // FLOAT32): the evaluator may sit ulp * ULP(result) + ulpAbsAtUnit * unit from native. 0.0 for every relative
  // entry. No relative figure states it near a zero result, so only a comparison on an absolute scale reads it (a
  // fold whose magnitude is M = 1 + |result| >= 1: KernelSpecConsistency.cpp's delegationVendorUlpBound). Every
  // relative consumer reads `ulp` alone, which under-counts there, so the comparison fails loudly rather than
  // admitting a difference it cannot bound.
  double ulpAbsAtUnit = 0.0;
  // Where the figure comes from (a kTranscendentalSource* token).
  const char* source = "";

  bool declared() const { return ulp > 0.0 || ulpAbsAtUnit > 0.0; }
  // True when the bound carries an absolute component (ulpAbsAtUnit).
  bool hasAbsoluteComponent() const { return ulpAbsAtUnit > 0.0; }
  // True when the bound depends on the argument, so no flat row-level number states it.
  bool inputDependent() const { return ulpPerAbsInput > 0.0; }
  // The bound at |argument| == absInput.
  double at(double absInput) const { return ulp + std::floor(ulpPerAbsInput * absInput); }
};

// The transcendental class: the ops whose evaluation by a vendor primitive may carry a declared bound. The one
// list; every other function here and every consumer asks it.
inline const std::vector<ExprOp>& transcendentalOps() {
  static const std::vector<ExprOp> ops{
      ExprOp::EXP,   ExprOp::EXPM1, ExprOp::LOG,   ExprOp::LOG1P, ExprOp::SQRT,  ExprOp::TANH, ExprOp::SIN,
      ExprOp::COS,   ExprOp::TAN,   ExprOp::ASIN,  ExprOp::ACOS,  ExprOp::ATAN,  ExprOp::ATAN2, ExprOp::SINH,
      ExprOp::COSH,  ExprOp::ASINH, ExprOp::ACOSH, ExprOp::ATANH, ExprOp::ERF,   ExprOp::ERFC, ExprOp::POW,
      ExprOp::LOG10, ExprOp::LOG2};
  return ops;
}

inline bool isTranscendentalOp(ExprOp op) {
  for (const ExprOp member : transcendentalOps())
    if (member == op) return true;
  return false;
}

// The output dtypes a bound is declared for: the floating types a transcendental row produces.
inline const std::vector<DataType>& transcendentalOutputTypes() {
  static const std::vector<DataType> types{DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32, DataType::DOUBLE};
  return types;
}

// Every evaluator, in enum order.
inline const std::vector<TranscendentalEvaluator>& transcendentalEvaluators() {
  static const std::vector<TranscendentalEvaluator> evaluators{
      TranscendentalEvaluator::EXACT, TranscendentalEvaluator::XLA_TPU, TranscendentalEvaluator::MLX_DEVICE,
      TranscendentalEvaluator::CUDA_LIBDEVICE, TranscendentalEvaluator::CUDA_FAST_INTRINSIC,
      TranscendentalEvaluator::ONEDNN_ELTWISE, TranscendentalEvaluator::ACL_NEON, TranscendentalEvaluator::CUDNN,
      TranscendentalEvaluator::MIOPEN, TranscendentalEvaluator::OPENVINO_JIT};
  return evaluators;
}

inline const char* transcendentalEvaluatorName(TranscendentalEvaluator evaluator) {
  switch (evaluator) {
    case TranscendentalEvaluator::XLA_TPU:
      return "XLA_TPU";
    case TranscendentalEvaluator::MLX_DEVICE:
      return "MLX_DEVICE";
    case TranscendentalEvaluator::CUDA_LIBDEVICE:
      return "CUDA_LIBDEVICE";
    case TranscendentalEvaluator::CUDA_FAST_INTRINSIC:
      return "CUDA_FAST_INTRINSIC";
    case TranscendentalEvaluator::ONEDNN_ELTWISE:
      return "ONEDNN_ELTWISE";
    case TranscendentalEvaluator::ACL_NEON:
      return "ACL_NEON";
    case TranscendentalEvaluator::CUDNN:
      return "CUDNN";
    case TranscendentalEvaluator::MIOPEN:
      return "MIOPEN";
    case TranscendentalEvaluator::OPENVINO_JIT:
      return "OPENVINO_JIT";
    default:
      return "EXACT";
  }
}

// Whether `evaluator` evaluates `op` with its own primitive: the ops a lane of that evaluator maps straight to
// its target's library, or builds in a mapped handler whose numeric accuracy is bounded by the policy default (such
// as the MLX GPU class's binary32 composeSinCos<32>, ~1 ULP against host libm, registered via .map() rather than
// .compose()). An op the lane .compose()s from the shared ExprGraph bodies is accounted for separately by
// exprCompositionApproximateUlpBound.
inline bool transcendentalEvaluates(TranscendentalEvaluator evaluator, ExprOp op) {
  switch (evaluator) {
    case TranscendentalEvaluator::XLA_TPU:
      switch (op) {
        case ExprOp::EXP:
        case ExprOp::EXPM1:
        case ExprOp::LOG:
        // stablehlo.log times 1 / ln b (StableHloKernelExprEmitter.cpp's emitLogBase).
        case ExprOp::LOG10:
        case ExprOp::LOG2:
        case ExprOp::LOG1P:
        case ExprOp::SQRT:
        case ExprOp::TANH:
        case ExprOp::SIN:
        case ExprOp::COS:
        case ExprOp::TAN:
        case ExprOp::ATAN2:
        case ExprOp::POW:
          return true;
        default:
          return false;
      }
    case TranscendentalEvaluator::MLX_DEVICE:
      switch (op) {
        case ExprOp::EXP:
        case ExprOp::EXPM1:
        case ExprOp::LOG:
        case ExprOp::LOG10:
        case ExprOp::LOG2:
        case ExprOp::LOG1P:
        case ExprOp::SQRT:
        case ExprOp::TANH:
        case ExprOp::SIN:
        case ExprOp::COS:
        case ExprOp::TAN:
        case ExprOp::ASIN:
        case ExprOp::ACOS:
        case ExprOp::ATAN:
        case ExprOp::ATAN2:
        case ExprOp::SINH:
        case ExprOp::COSH:
        case ExprOp::ASINH:
        case ExprOp::ACOSH:
        case ExprOp::ATANH:
        case ExprOp::POW:
          return true;
        default:
          return false;
      }
    case TranscendentalEvaluator::CUDA_LIBDEVICE:
      return isTranscendentalOp(op);
    case TranscendentalEvaluator::CUDA_FAST_INTRINSIC:
      return op == ExprOp::EXP;
    case TranscendentalEvaluator::ONEDNN_ELTWISE:
      // The injector's own kernels: exp_compute_vector_fwd, log_compute_vector_fwd, the soft_relu log1p(exp) and
      // tanh_compute_vector_fwd, plus eltwise_elu's exp(x) - 1 (EXPM1), declared only for the domain the ELU row
      // keeps from the vendor (kOneDnnExpm1Ulp), and pow_compute_vector_fwd's closed forms (POW,
      // kTranscendentalSourceOneDnnPow).
      switch (op) {
        case ExprOp::EXP:
        case ExprOp::EXPM1:
        case ExprOp::LOG:
        case ExprOp::LOG1P:
        case ExprOp::TANH:
        case ExprOp::POW:
          return true;
        default:
          return false;
      }
    case TranscendentalEvaluator::ACL_NEON:
      // ACL's own NEON exp / log / tanh (NEExpLayer, NELogLayer, NEActivationLayer's TANH, the exp inside
      // LOGISTIC / ELU / SWISH, the log(1 + exp) of SOFT_RELU, NEElementwisePower's and NENormalizationLayer's pow).
      switch (op) {
        case ExprOp::EXP:
        case ExprOp::EXPM1:
        case ExprOp::LOG:
        case ExprOp::LOG1P:
        case ExprOp::TANH:
        case ExprOp::POW:
        // NEBatchNormalizationLayer's 1 / sqrt(var + eps): vinvsqrtq_f32 / svrsqrte + svrsqrts.
        case ExprOp::SQRT:
          return true;
        default:
          return false;
      }
    case TranscendentalEvaluator::CUDNN:
      // cuDNN's activation (SIGMOID / TANH / ELU / SWISH), softmax (ACCURATE / LOG), LRN pow and RNN gate kernels.
      switch (op) {
        case ExprOp::EXP:
        case ExprOp::EXPM1:
        case ExprOp::LOG:
        case ExprOp::TANH:
        case ExprOp::POW:
          return true;
        default:
          return false;
      }
    case TranscendentalEvaluator::MIOPEN:
      // MIOpen's activation (LOGISTIC / TANH / ELU / SOFTRELU / POWER), softmax (ACCURATE / LOG) and LRN pow kernels.
      switch (op) {
        case ExprOp::EXP:
        case ExprOp::EXPM1:
        case ExprOp::LOG:
        case ExprOp::LOG1P:
        case ExprOp::TANH:
        case ExprOp::POW:
          return true;
        default:
          return false;
      }
    case TranscendentalEvaluator::OPENVINO_JIT:
      return op == ExprOp::EXP || op == ExprOp::TANH;
    default:
      return false;
  }
}

// The maximum ULP error NVIDIA documents for the libdevice function a native CUDA kernel calls for `op`: the float
// function at FLOAT32 (expf, tanf, ...) and the double function at FLOAT64 (exp, tan, ...), each beside the source
// token that names it (cuda-math-api-doc-<function>). Source: the CUDA C++ Programming Guide 12.9.0, the toolkit
// libnd4j's CUDA build uses, appendix "Mathematical Functions", section "Standard Functions", the tables
// "Single-Precision Mathematical Standard Library Functions with Maximum ULP Error" and "Double-Precision
// Mathematical Standard Library Functions with Maximum ULP Error"; the 13.5 guide (section 5.6.7, "C Math API
// Mapping and Accuracy (Maximum ULP)") states the same figure for each of the first 21 ops below. LOG10 and LOG2
// (appended for ADR-0184's a_weighting and chroma_features) are read from the 12.9.0 tables only: log10f 2, log2f 1
// at single precision and log10 1, log2 1 at double precision, each over the full range. The figures are stated
// for nvcc's default math options (no --use_fast_math, no -ftz, -prec-sqrt and -prec-div on). libnd4j's CUDA build
// keeps all of those and also sets --fmad=false (CudaConfiguration.cmake), whose effect on the library's own
// code the table does not state, so the largest distance the parity test observes is what confirms a figure on
// this build. A row states both figures even where the declared bound is the default above it: this is the one
// place a changed vendor figure or a measured replacement is read and edited.
//
// A HALF / BFLOAT16 output of this evaluator is the FLOAT32 function's result rounded once to storage
// (platformmath.h's float16 / bfloat16 overloads call the float function and convert once), so it keeps the
// narrow default of 1 however large the FLOAT32 figure is. With k the FLOAT32 figure and h the other artifact's own
// FLOAT32 error, in ULP, the two FLOAT32 results are within (k + h) ULP of each other: at most (k + h) * 2^-22 of
// the base B of the lower binade they touch (the 2^-22 allows a pair that straddles a binade edge). Storage
// rounding changes at the midpoints between adjacent storage values, which are at least B * 2^(1 - p) apart
// (p = 11 for HALF, 8 for BFLOAT16), and two values closer together than that straddle at most one midpoint, so
// they round to storage values at most one narrow ULP apart whenever k + h < 2^(23 - p): 4096 for HALF, 32768
// for BFLOAT16. The largest FLOAT32 figure below is 4 and a host libm's own error is a few ULP. Subnormal
// storage values keep a constant spacing that is at least as wide against the FLOAT32 spacing, so the same
// condition holds there. A result that crosses the overflow or underflow threshold differs by a special value,
// which no ULP bound states.
struct CudaLibdeviceDocumentedUlp {
  double singlePrecision;
  double doublePrecision;
  const char* singleSource;
  const char* doubleSource;
};

inline CudaLibdeviceDocumentedUlp cudaLibdeviceDocumentedUlp(ExprOp op) {
  switch (op) {
    case ExprOp::EXP:
      return {2.0, 1.0, "cuda-math-api-doc-expf", "cuda-math-api-doc-exp"};
    case ExprOp::EXPM1:
      return {1.0, 1.0, "cuda-math-api-doc-expm1f", "cuda-math-api-doc-expm1"};
    case ExprOp::LOG:
      return {1.0, 1.0, "cuda-math-api-doc-logf", "cuda-math-api-doc-log"};
    case ExprOp::LOG1P:
      return {1.0, 1.0, "cuda-math-api-doc-log1pf", "cuda-math-api-doc-log1p"};
    case ExprOp::SQRT:
      return {0.0, 0.0, "cuda-math-api-doc-sqrtf", "cuda-math-api-doc-sqrt"};
    case ExprOp::TANH:
      return {2.0, 1.0, "cuda-math-api-doc-tanhf", "cuda-math-api-doc-tanh"};
    case ExprOp::SIN:
      return {2.0, 2.0, "cuda-math-api-doc-sinf", "cuda-math-api-doc-sin"};
    case ExprOp::COS:
      return {2.0, 2.0, "cuda-math-api-doc-cosf", "cuda-math-api-doc-cos"};
    case ExprOp::TAN:
      return {4.0, 2.0, "cuda-math-api-doc-tanf", "cuda-math-api-doc-tan"};
    case ExprOp::ASIN:
      return {2.0, 2.0, "cuda-math-api-doc-asinf", "cuda-math-api-doc-asin"};
    case ExprOp::ACOS:
      return {2.0, 2.0, "cuda-math-api-doc-acosf", "cuda-math-api-doc-acos"};
    case ExprOp::ATAN:
      return {2.0, 2.0, "cuda-math-api-doc-atanf", "cuda-math-api-doc-atan"};
    case ExprOp::ATAN2:
      return {3.0, 2.0, "cuda-math-api-doc-atan2f", "cuda-math-api-doc-atan2"};
    case ExprOp::SINH:
      return {3.0, 2.0, "cuda-math-api-doc-sinhf", "cuda-math-api-doc-sinh"};
    case ExprOp::COSH:
      return {2.0, 1.0, "cuda-math-api-doc-coshf", "cuda-math-api-doc-cosh"};
    case ExprOp::ASINH:
      return {3.0, 3.0, "cuda-math-api-doc-asinhf", "cuda-math-api-doc-asinh"};
    case ExprOp::ACOSH:
      return {4.0, 3.0, "cuda-math-api-doc-acoshf", "cuda-math-api-doc-acosh"};
    case ExprOp::ATANH:
      return {3.0, 2.0, "cuda-math-api-doc-atanhf", "cuda-math-api-doc-atanh"};
    case ExprOp::ERF:
      return {2.0, 2.0, "cuda-math-api-doc-erff", "cuda-math-api-doc-erf"};
    case ExprOp::ERFC:
      return {4.0, 5.0, "cuda-math-api-doc-erfcf", "cuda-math-api-doc-erfc"};
    case ExprOp::POW:
      return {4.0, 2.0, "cuda-math-api-doc-powf", "cuda-math-api-doc-pow"};
    case ExprOp::LOG10:
      return {2.0, 1.0, "cuda-math-api-doc-log10f", "cuda-math-api-doc-log10"};
    case ExprOp::LOG2:
      return {1.0, 1.0, "cuda-math-api-doc-log2f", "cuda-math-api-doc-log2"};
    default:
      return {0.0, 0.0, kTranscendentalSourcePolicy, kTranscendentalSourcePolicy};
  }
}

// The declared bound of (evaluator, op, outputType); a default-constructed bound (declared() == false, no
// allowance) when the evaluator does not evaluate the op with its own primitive or the dtype carries no
// declaration. CUDA_LIBDEVICE at FLOAT32 and DOUBLE is per op (cudaLibdeviceDocumentedUlp); every other entry is
// flat unless its own branch below says otherwise.
inline TranscendentalUlpBound declaredTranscendentalUlp(TranscendentalEvaluator evaluator, ExprOp op,
                                                        DataType outputType) {
  TranscendentalUlpBound bound;
  if (!transcendentalEvaluates(evaluator, op)) return bound;
  // ACL NEON: delegated by user ruling 2026-11-25, accuracy UNTESTED (no ARM runner), no bound declared.
  if (evaluator == TranscendentalEvaluator::ACL_NEON) return bound;
  // MIOpen: delegated with no bound by the same ruling (no ROCm runner). cuDNN: no bound until its measurement test
  // states one (UNTESTED meanwhile, never a guessed figure).
  if (evaluator == TranscendentalEvaluator::CUDNN || evaluator == TranscendentalEvaluator::MIOPEN) return bound;
  const bool narrow = outputType == DataType::HALF || outputType == DataType::BFLOAT16;
  const bool wide = outputType == DataType::FLOAT32 || outputType == DataType::DOUBLE;
  if (!narrow && !wide) return bound;
  // PJRT/XLA execution has no FLOAT64 primitive (StableHloKernelExprEmitter.cpp's node policy declines DOUBLE),
  // so a FLOAT64 output never reaches this evaluator and no bound is declared for it.
  if (evaluator == TranscendentalEvaluator::XLA_TPU && outputType == DataType::DOUBLE) return bound;
  if (evaluator == TranscendentalEvaluator::CUDA_FAST_INTRINSIC) {
    // __expf is a FLOAT32 intrinsic (native's FLOAT64 path calls sd_exp). A narrow output is the FLOAT32 value
    // rounded once to storage, which absorbs the argument-dependent growth below FLOAT32's overflow bound.
    if (outputType == DataType::DOUBLE) return bound;
    bound.source = kTranscendentalSourceCudaFastExp;
    if (narrow) {
      bound.ulp = kTranscendentalUlpNarrow;
    } else {
      bound.ulp = kCudaFastExpBaseUlp;
      bound.ulpPerAbsInput = kCudaFastExpUlpPerAbsInput;
    }
    return bound;
  }
  if (evaluator == TranscendentalEvaluator::ONEDNN_ELTWISE) {
    // oneDNN's eltwise kernels have no FLOAT64 path: an eager oneDNN activation row stores FLOAT32, BFLOAT16 or HALF.
    if (outputType == DataType::DOUBLE) return bound;
    // exp's single-constant range reduction (kOneDnnExpReductionUlp). A narrow output keeps the default below: the
    // FLOAT32 deviation stays far under the 2^(23 - p) a narrow storage round absorbs (see the libdevice note).
    if (op == ExprOp::EXP && !narrow) {
      bound.ulp = kTranscendentalUlpWide + kOneDnnExpReductionUlp;
      bound.source = kTranscendentalSourceOneDnnExp;
      return bound;
    }
    // eltwise_elu's exp(x) - 1 on x <= -1 (kOneDnnExpm1Ulp); a narrow output keeps the default below.
    if (op == ExprOp::EXPM1 && !narrow) {
      bound.ulp = kOneDnnExpm1Ulp;
      bound.source = kTranscendentalSourceOneDnnExpm1;
      return bound;
    }
    // log's biased-exponent table (kOneDnnLogTableAbsUlp): the policy default relative, plus the table's absolute
    // error. A narrow output keeps the default below, which absorbs it.
    if (op == ExprOp::LOG && !narrow) {
      bound.ulp = kTranscendentalUlpWide;
      bound.ulpAbsAtUnit = kOneDnnLogTableAbsUlp;
      bound.source = kTranscendentalSourceOneDnnLog;
      return bound;
    }
    // pow's closed forms (kTranscendentalSourceOneDnnPow): the policy default at every dtype, with its own source.
    if (op == ExprOp::POW) {
      bound.ulp = narrow ? kTranscendentalUlpNarrow : kTranscendentalUlpWide;
      bound.source = kTranscendentalSourceOneDnnPow;
      return bound;
    }
  }
  if (evaluator == TranscendentalEvaluator::OPENVINO_JIT) {
    // The plugin's Exp and Tanh emitters are FLOAT32 only (admitOpenVinoTranscendental) and the plugin runs no FLOAT64 Eltwise.
    if (outputType == DataType::DOUBLE) return bound;
    if (op == ExprOp::EXP && !narrow) {
      bound.ulp = kOpenVinoExpMeasuredUlp;
      bound.source = kTranscendentalSourceOpenVinoExp;
      return bound;
    }
    // TANH (oneDNN tanh_compute_vector_fwd, measured maxUlp=2 at FLOAT, 0 at HALF/BFLOAT16, 0 special-value diffs in
    // OpenVinoTranscendentalUlpMeasurementTest) keeps the policy default below (kTranscendentalUlpWide / Narrow).
  }
  if (evaluator == TranscendentalEvaluator::CUDA_LIBDEVICE && wide) {
    // The libdevice function's documented maximum replaces the default wherever it is at least the default; a
    // narrow output keeps the default below (see cudaLibdeviceDocumentedUlp).
    const CudaLibdeviceDocumentedUlp documented = cudaLibdeviceDocumentedUlp(op);
    const bool isDouble = outputType == DataType::DOUBLE;
    const double maximum = isDouble ? documented.doublePrecision : documented.singlePrecision;
    if (maximum >= kTranscendentalUlpWide) {
      bound.ulp = maximum;
      bound.source = isDouble ? documented.doubleSource : documented.singleSource;
      return bound;
    }
  }
  bound.ulp = narrow ? kTranscendentalUlpNarrow : kTranscendentalUlpWide;
  bound.source = kTranscendentalSourcePolicy;
  return bound;
}

// Whether `evaluator`'s bounds can be stated per row, without the argument: false for an evaluator whose
// bound grows with |argument| (CUDA_FAST_INTRINSIC). A row-level consumer treats such a lane as strict.
inline bool transcendentalEvaluatorHasRowBound(TranscendentalEvaluator evaluator) {
  return evaluator != TranscendentalEvaluator::CUDA_FAST_INTRINSIC;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_TRANSCENDENTALULPBOUNDS_H
