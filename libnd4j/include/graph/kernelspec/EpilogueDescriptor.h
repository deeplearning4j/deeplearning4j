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

#ifndef LIBND4J_KERNELSPEC_EPILOGUEDESCRIPTOR_H
#define LIBND4J_KERNELSPEC_EPILOGUEDESCRIPTOR_H

#include <array/DataType.h>
#include <graph/kernelspec/EpiloguePlanRecord.h>
#include <graph/kernelspec/FusionHazards.h>
#include <graph/kernelspec/KernelExpr.h>

#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

// The central description of a contraction epilogue that a vendor can fuse
// (ADR-0141 §4, "Epilogue and fusion admission" amendment).
//
// A MatmulProgram / ConvolutionContract epilogue is an ExprGraph. Vendors do
// not run ExprGraphs; they run a small, fixed set of epilogue families
// (cuBLASLt CUBLASLT_EPILOGUE_*, oneDNN post-ops, ACL ActivationLayerInfo,
// NNAPI fused activation codes, OpenVINO fused subgraphs). This header
// classifies an epilogue graph into exactly such a family -- or names why it
// is none -- from the graph's own structure (ProgramIdioms/KernelExpr idioms:
// the select-compare and logistic recognizers), never from an op name. The
// family is the one thing a vendor fusion is admitted against:
//
//   out = activation(alpha * acc  [+ betaTerm]  [+ bias]  [+ residual])  [+ residual]
//
//   - acc: the contraction accumulator (INPUT(accumulator));
//   - LINEAR(alpha, betaTerm): alpha scales the accumulator, betaTerm is the
//     folded beta * prior-output addend (DSP pre-zeroes the output, so it is
//     the constant beta * +0 in the accumulator type, MatmulContract.h);
//   - BIAS: a broadcast row vector (INPUT(bias));
//   - RESIDUAL: a tensor of the producer output's own shape added either
//     before the activation or after it (EpilogueResidual), exactly as the
//     matched graph orders the residual add relative to the activation;
//   - activation: RELU (scalar::RELU with threshold +0), GELU_SIGMOID (this
//     framework's gelu, x * sigmoid(1.702 x)), SILU (x * sigmoid(x)), CLAMP
//     (two constant bounds, with native's NaN result), LEAKY_RELU (alpha),
//     SIGMOID, TANH, ELU (alpha), GELU_TANH (PreciseGELU), and HARD_SWISH /
//     GELU_ERF (named for vendor mappings; no native unary row computes
//     either, so no graph classifies as them).
//
// The chain's members, positionally (epilogueChainOrder): the bias add, a
// residual add before the activation, the activation, a residual add after
// it. A consumer applies a prefix of that order.
//
// Numerical facts a vendor must honor travel with the family: whether native
// rounds the product to storage before the bias add, whether the activation
// rounds intermediates to storage or clamps its exp argument (sd_exp), and
// the ordered-pick hazards (FusionHazards.h) of RELU/CLAMP. Admission
// (admitEpilogue) compares them with a consumer's declared profile; it never
// approximates a family silently.
namespace sd {
namespace kernelspec {

// Stable ordinals (EpiloguePlanRecord, epilogue_activation attributes,
// epilogueActivationBit): append only.
enum class EpilogueActivation : uint8_t {
  NONE = 0,
  RELU = 1,
  GELU_SIGMOID = 2,
  SILU = 3,
  // Two constant bounds (clampLow <= clampHigh); clampNan states native's
  // NaN result, activationPick its +0/-0 tie rule at a zero bound.
  CLAMP = 4,
  // scalar::LeakyRELU: x < 0 ? activationAlpha * x : x (NaN and -0 pass through).
  LEAKY_RELU = 5,
  // sd_sigmoid: 1 / (1 + exp(clamp(-x, -88, 88))).
  SIGMOID = 6,
  // sd_tanh: tanh(x) in the compute type, rounded to storage.
  TANH = 7,
  // sd_elu: x >= 0 ? x : activationAlpha * expm1(clamp(x, -88, 88)) (-0 passes through).
  ELU = 8,
  // x * min(max(x + 3, 0), 6) / 6. No native unary row computes it.
  HARD_SWISH = 9,
  // 0.5 x (1 + erf(x / sqrt(2))). No native unary row computes it.
  GELU_ERF = 10,
  // transform::PreciseGELU: (x / 2) (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))).
  GELU_TANH = 11,
  // simdOps::Mish: x * sd_tanh(sd_softplus(x)), sd_softplus = max(0,x) +
  // sd_log1p(sd_exp(-|x|)). No native row computes a vendor-fusible epilogue
  // of it (no EpilogueConsumerProfile declares this bit); it exists so the
  // central ELEMENTWISE/1 region (RowDispatch.cpp's MAP case) can name a
  // standalone oneDNN eltwise_mish entry under the approximate-transcendental
  // permission (ADR-0155 Section 9 item 5, NumericsPermission.h).
  MISH = 12,
  // simdOps::LogSigmoid: -sd_log1p(sd_exp(clamp(-x, -88, 88))). Same role as
  // MISH above: standalone-only, never a fused epilogue member.
  LOG_SIGMOID = 13,
  // sd_exp: exp(clamp(x, -88, 88)). Same role as MISH/LOG_SIGMOID: standalone
  // oneDNN eltwise_exp under the permission, never a fused epilogue member.
  EXP = 14,
  // ADR-0159 Section 5 item G3. Every member below is standalone-only, the
  // SAME role MISH/LOG_SIGMOID/EXP play above: no EpilogueConsumerProfile
  // declares their bit, so epilogueFamily() always returns NONE for them --
  // they exist so the central ELEMENTWISE/1 region (RowDispatch.cpp's MAP
  // case) can name a standalone vendor eltwise entry for each, the forward
  // direction under the approximate-transcendental permission where native's
  // own exp/log1p/expm1 is involved, the backward direction (gradI = gradO *
  // f'(x)) through ElementwiseBinaryRegion.h's ACTIVATION_GRADIENT body.
  //
  // simdOps::SELU / seluEquation (KernelSpecBuiltinRegistration.h): x > 0 ?
  // lambda * x : lambda * alpha * sd_expm1(x), lambda/alpha each a T-typed
  // constant (SELU_LAMBDA ~1.0507009873554805, SELU_ALPHA ~1.6732632423543772),
  // the product/sum each rounded to storage; sd_expm1 clamps its argument to
  // [-88, 88] (EPILOGUE_CLAMPED_EXP). -0 passes through the x > 0 ? branch
  // (false, since -0 > 0 is false) into the expm1 branch, matching sd_expm1(-0)
  // == -0. NaN fails the compare and also takes the expm1 branch.
  // activationScale carries lambda, activationAlpha carries alpha.
  SELU = 15,
  // sd_softplus<T, T> / softplus() (KernelExpr.cpp): max(x, 0) +
  // sd_log1p(sd_exp(-|x|)), max/abs each native's own x < 0 ? -x : x / x > 0 ?
  // x : 0 select form (NOT a literal MAX/ABS ExprOp node -- the actual
  // softplus() builder below never emits either), sd_exp's argument already
  // nonpositive (-|x|) so its own [-88, 88] clamp never triggers, the final
  // add rounded to storage once. No vendor fuses it (no EpilogueConsumerProfile
  // bit); standalone oneDNN eltwise_soft_relu (alpha 1) under the
  // approximate-transcendental permission.
  SOFTPLUS = 16,
  // HardSigmoid (ops.h) / hardSigmoid() (KernelExpr.cpp): sd_min(1,
  // sd_max(0, (T)0.2f * x + 0.5)) -- 0.2f is the FLOAT literal rounded to T
  // (DOUBLE storage sees 0.20000000298023224, not the double 0.2), the
  // product rounds to storage, 0.5 is exact in every T so only the sum needs
  // a round; sd_min/sd_max are the ordered-pick SELECT idiom (sdMin/sdMax,
  // KernelExpr.cpp), never a literal MIN/MAX ExprOp node. No vendor fuses it;
  // standalone oneDNN eltwise_hardsigmoid (alpha 0.2, beta 0.5) under the
  // approximate-transcendental permission (the 0.2f rounding is not bit-exact
  // in every storage type). activationAlpha/activationScale are unused (both
  // constants are fixed, never a row parameter); clampLow/clampHigh are
  // unused.
  HARD_SIGMOID = 17,
  // transform::SoftSign / softSignEquation (KernelSpecBuiltinRegistration.h):
  // (T)x / ((T)1 + sd_abs(x)), the sum rounded to storage (the ADD, not the
  // DIV, is the one STORAGE_ROUND boundary -- the division itself is never
  // separately rounded beyond its own storage-typed result). sd_abs is the
  // native fabs: NaN propagates, -0 becomes +0, so softsign(-0) == -0 / 1 ==
  // -0 (the division preserves the sign of a zero numerator). No vendor
  // fuses it; no standalone vendor row today either (no exact native
  // division-based primitive match exists) -- the enum member
  // exists for ELEMENTWISE_BINARY/1's softsign_bp classification (ADR-0159
  // G3's gradient side) even though no forward vendor row claims it yet.
  SOFTSIGN = 18,
  // thresholdRelu_ (helpers/activations.cpp) / thresholdedReluEquation
  // (KernelSpecBuiltinRegistration.h): x > (T)threshold ? x : 0, threshold
  // read from tArg 0 (default 0.0) and rounded to storage ONCE before the
  // compare (FLOAT32 storage's own row instead compares in DOUBLE compute,
  // the un-rounded threshold against x promoted to double -- see
  // thresholdedrelu_bp's own comment, KernelSpecOpTable.cpp). NaN and -0
  // (neither compares greater than a nonnegative threshold, and -0 > 0 is
  // false) both take the zero branch when threshold >= 0; threshold is a
  // genuine row parameter (never a fixed constant like SELU's), so only a
  // row whose tArg resolves to a BOUND constant at classification time (the
  // same `boundInputs` convention classifyActivationBody/
  // classifyActivationGradientBody already take) can classify at all.
  // activationAlpha carries the threshold.
  THRESHOLDED_RELU = 19,
  // simdOps::Swish / swish() (KernelExpr.cpp): x * sd_sigmoid(beta * x), beta a genuine row
  // parameter (never a fixed constant) read from tArg 0 and carried in activationAlpha -- the same
  // convention THRESHOLDED_RELU above uses for its own single runtime scalar. SILU (ordinal 3
  // above) and GELU_SIGMOID (ordinal 2) are this same formula at their own fixed constant beta (1
  // and kFastGeluScaleF32 respectively); they keep their own ordinals, classifier shape and vendor
  // coverage, surveyed and wired independently before this one existed. activationScale/clampLow/
  // clampHigh are unused.
  SWISH = 20,
};
constexpr int kEpilogueActivationCount = 21;

// Where a residual add sits relative to the activation (none: no residual).
enum class EpilogueResidual : uint8_t { NONE = 0, BEFORE_ACTIVATION = 1, AFTER_ACTIVATION = 2 };

// CLAMP: the value native returns for a NaN element. UNSPECIFIED is only a
// consumer declaration (undocumented); a descriptor always states one.
enum class EpilogueClampNaN : uint8_t { UNSPECIFIED = 0, ELEMENT = 1, LOW_BOUND = 2, HIGH_BOUND = 3 };

// One chain member's role.
enum class EpilogueMember : uint8_t { BIAS = 0, RESIDUAL = 1, ACTIVATION = 2 };

// Stable ordinals: NativeSlot::flags.ltEpilogueType carries one, and plan
// disk caches serialize that field. Append only. BIAS / BIAS_RELU /
// BIAS_GELU_SIGMOID keep the ordinals the pre-descriptor integer code used.
// The family names the bias + activation members; a residual stage travels in
// the descriptor (RESIDUAL names a chain whose only member is the residual).
enum class EpilogueFamily : int32_t {
  NONE = 0,
  BIAS = 1,
  BIAS_RELU = 2,
  BIAS_GELU_SIGMOID = 3,
  BIAS_SILU = 4,
  BIAS_CLAMP = 5,
  RELU = 6,
  GELU_SIGMOID = 7,
  SILU = 8,
  CLAMP = 9,
  LINEAR = 10,
  BIAS_LEAKY_RELU = 11,
  LEAKY_RELU = 12,
  BIAS_SIGMOID = 13,
  SIGMOID = 14,
  BIAS_TANH = 15,
  TANH = 16,
  BIAS_ELU = 17,
  ELU = 18,
  BIAS_HARD_SWISH = 19,
  HARD_SWISH = 20,
  BIAS_GELU_ERF = 21,
  GELU_ERF = 22,
  BIAS_GELU_TANH = 23,
  GELU_TANH = 24,
  RESIDUAL = 25,
};

enum EpilogueNumericBit : uint32_t {
  EPILOGUE_NUMERICS_NONE = 0u,
  // Native rounds the value to storage at an interior node (STORAGE_ROUND):
  // the identity for FLOAT32/DOUBLE storage, a real rounding for HALF/BF16.
  EPILOGUE_STORAGE_ROUNDS = 1u << 0,
  // Native's logistic clamps its exp argument to [-88, 88] (sd_exp).
  EPILOGUE_CLAMPED_EXP = 1u << 1,
  // Native stores alpha*acc(+betaTerm) to the output's storage type before
  // the bias add reads it (a separate add op, or storageRound(acc) + bias).
  EPILOGUE_PRODUCT_STORED = 1u << 2,
  // Native's sd_exp<float16> specialization caps the float result at 65504
  // before the HALF store (expEquation's select(r == +inf, 65504, r)), so
  // HALF exp never returns +inf. Dead for every other storage type: no other
  // type can overflow from exp(88), so admitEpilogue exempts it there.
  EPILOGUE_HALF_OVERFLOW_CAP = 1u << 3,
};

struct EpilogueDescriptor {
  double alpha = 1.0;
  bool hasBetaTerm = false;
  double betaTerm = 0.0;
  // An eager GEMM's beta * C addend, C the caller-supplied output's CURRENT content
  // (MatmulContract::priorOutputInput; generic/blas/matmul.cpp's z = alpha*(A@B) + beta*z): part of the
  // linear part, out = T(alpha*acc + priorScale*C) in the accumulator type. Never set for a
  // framework-allocated, pre-zeroed output (DSP, ADR-0131), whose beta term is the constant betaTerm above.
  bool priorOutput = false;
  double priorScale = 0.0;
  bool bias = false;
  EpilogueActivation activation = EpilogueActivation::NONE;
  // GELU_SIGMOID: the scale (the FLOAT literal 1.702f, as native rounds it);
  // SILU: 1. Unused otherwise.
  double activationScale = 0.0;
  // LEAKY_RELU / ELU: the negative-side alpha (native's value before its
  // storage rounding, which activationNumerics records). Unused otherwise.
  double activationAlpha = 0.0;
  double clampLow = 0.0, clampHigh = 0.0;
  // CLAMP only, and only set by classifyActivationBody's valueBakedInputs
  // path (clipbyvalue's dynamic min/max tensors, never a tArg literal): the
  // MAP body's own input ordinal the low/high bound reads at call time, -1
  // when that bound is the ordinary tArg-literal `clampLow`/`clampHigh`
  // above. When either is >= 0, clampLow/clampHigh themselves carry NaN
  // (classifyActivationBody's own placeholder) -- a consumer MUST check
  // these two fields before trusting clampLow/clampHigh for CLAMP.
  int clampLowInput = -1, clampHighInput = -1;
  // CLAMP: the value each bound COMPARES against, when it differs from the
  // value it returns (clipbyvalue's tArg form, clip_bound_words.h: x > c_hi ?
  // v_hi : x < c_lo ? v_lo : x, with clampLow/clampHigh the v and these the c).
  // NaN (the default, and every non-classifier producer): the bound compares
  // against its own value. classifyActivationBody fills both for every CLAMP
  // it recognises (the value itself when they agree); a value-baked bound's
  // stays NaN until resolveValueBakedClamp reads it. Read them through
  // epilogueClampLowCompare / epilogueClampHighCompare.
  double clampLowCompare = std::numeric_limits<double>::quiet_NaN();
  double clampHighCompare = std::numeric_limits<double>::quiet_NaN();
  // CLAMP: native's result for a NaN element.
  EpilogueClampNaN clampNan = EpilogueClampNaN::UNSPECIFIED;
  // A residual add of a producer-output-shaped tensor, and its numerics (the
  // add reads the value before it stored to the output type: PRODUCT_STORED).
  EpilogueResidual residual = EpilogueResidual::NONE;
  uint32_t residualNumerics = EPILOGUE_NUMERICS_NONE;
  // EpilogueNumericBits of the linear + bias part, and of the activation.
  uint32_t numerics = EPILOGUE_NUMERICS_NONE;
  uint32_t activationNumerics = EPILOGUE_NUMERICS_NONE;
  // RELU: the native ordered-pick rule (NaN and +0/-0 tie) a vendor
  // activation must keep. CLAMP: the +0/-0 tie rule at a zero bound only (its
  // NaN result is clampNan); operand 0 is the element, 1 the bound.
  OrderedPick activationPick;
  // Non-empty: the graph is not one vendor-recognisable family.
  std::string reason;

  bool recognised() const { return reason.empty(); }
  bool linearIdentity() const { return alpha == 1.0 && !hasBetaTerm && !priorOutput; }
  // The descriptor with the consumer's own GEMM alpha/beta folded in (an
  // eager consumer receives them as call arguments, not as a graph).
  EpilogueDescriptor withLinear(double gemmAlpha, double gemmBeta) const;
};

EpilogueFamily epilogueFamily(const EpilogueDescriptor& descriptor);
const char* epilogueFamilyName(EpilogueFamily family);
const char* epilogueActivationName(EpilogueActivation activation);
const char* epilogueResidualName(EpilogueResidual residual);
const char* epilogueClampNanName(EpilogueClampNaN clampNan);
// The descriptor a stable family ordinal stands for, with the constant
// parameters every member of that family has (RELU threshold +0, GELU scale
// 1.702f, SILU scale 1, SIGMOID / TANH / GELU_TANH as native's rows compute
// them). Families with parameters (CLAMP bounds, LEAKY_RELU / ELU alpha), a
// residual stage, HARD_SWISH / GELU_ERF (no native definition) and LINEAR are
// rejected here: a plan carries those as an EpiloguePlanRecord.
// `productStored` adds EPILOGUE_PRODUCT_STORED (a DSP chain's bias add reads
// the stored product).
EpilogueDescriptor epilogueOfFamily(EpilogueFamily family, bool productStored);
// Whether epilogueOfFamily(epilogueFamily(d), productStored) reproduces `d`
// exactly (activation, parameters, numerics, pick rule): only such a
// descriptor may be carried as a bare family ordinal.
bool epilogueFamilyReconstructs(const EpilogueDescriptor& descriptor, bool productStored);
// One line for diagnostics and artifact fingerprints.
std::string epilogueDescriptorText(const EpilogueDescriptor& descriptor);

// The plan-carried form of a recognised descriptor and back, exactly
// (EpiloguePlanRecord.h). epilogueOfPlanRecord sets `reason` for a record
// whose enums are out of range.
EpiloguePlanRecord epiloguePlanRecord(const EpilogueDescriptor& descriptor);
EpilogueDescriptor epilogueOfPlanRecord(const EpiloguePlanRecord& record);

// The chain members `descriptor` carries, in execution order: BIAS, a
// BEFORE_ACTIVATION RESIDUAL, ACTIVATION, an AFTER_ACTIVATION RESIDUAL.
std::vector<EpilogueMember> epilogueChainOrder(const EpilogueDescriptor& descriptor);
// The descriptor of only the first `members` chain members (the linear part
// unchanged); the full descriptor for members >= its member count.
EpilogueDescriptor epilogueChainPrefix(const EpilogueDescriptor& descriptor, int members);

// ── classification ──────────────────────────────────────────────────────────

// Which INPUT ordinals of an epilogue graph are the accumulator, the bias and an eager GEMM's prior output C
// read by beta (-1: the graph has no such operand). Only a caller that knows its contract reads the output
// (classifyMatmulContractEpilogue, MatmulContract::priorOutputInput) names `prior`.
struct EpilogueOperands {
  int accumulator = 0;
  int bias = -1;
  int prior = -1;
};

// Classifies `graph` (output 0) into one family. `scalars` binds its
// SCALAR_PARAMs (MatmulContract::scalars, ConvolutionContract::scalars); a
// SELECT whose condition compares bound constants is resolved first, so an
// activation chosen by a scalar code (temporal convolution) classifies as the
// chosen activation. Never throws; an unrecognised graph sets `reason`.
EpilogueDescriptor classifyEpilogueGraph(const ExprGraph& graph, const EpilogueOperands& operands,
                                         const std::vector<double>& scalars);

// Classifies a per-element MAP body over INPUT(0) (an activation row's own
// body) as exactly one activation; `scalars` binds the row's scalar params
// for this invocation and `boundInputs` the (input ordinal, value) pairs of
// inputs the invocation binds as constants (clip bounds or a legacy scalar
// operand taken from tArgs, already rounded to their storage type). A body
// that is not exactly one activation sets `reason`. `valueBakedInputs`:
// ordinals (ascending, the row's own scalarBoundInputs order) the vendor
// reads at call time rather than at classification time -- clipbyvalue's
// dynamic min/max tensors (RowDispatch.cpp's MAP case / KernelExprMapInput::
// valueBaked), never a tArg literal (those are `boundInputs` above, already
// value-known here). A CLAMP recognised through one of these ordinals sets
// clampLowInput/clampHighInput to it and leaves clampLow/clampHigh as NaN;
// every other activation shape ignores `valueBakedInputs` (a value-baked
// operand elsewhere in the body still fails to fold, exactly as before).
// `valueBakedAliases`: (ordinal, the value-baked input it reads) for an input
// that reads the same stream as another (clipbyvalue's tensor-form compare
// words read their bound tensors: KernelSpec::scalarBoundCompareInputs), so
// the matcher sees one bound.
EpilogueDescriptor classifyActivationBody(const ExprGraph& body, const std::vector<double>& scalars,
                                          const std::vector<std::pair<int, double>>& boundInputs = {},
                                          const std::vector<int>& valueBakedInputs = {},
                                          const std::vector<std::pair<int, int>>& valueBakedAliases = {});

// A CLAMP bound's effective compare value (EpilogueDescriptor::clampLowCompare/
// clampHighCompare; NaN: the bound's own value).
inline double epilogueClampLowCompare(const EpilogueDescriptor& d) {
  return d.clampLowCompare == d.clampLowCompare ? d.clampLowCompare : d.clampLow;
}
inline double epilogueClampHighCompare(const EpilogueDescriptor& d) {
  return d.clampHighCompare == d.clampHighCompare ? d.clampHighCompare : d.clampHigh;
}

// The activation-BACKWARD sibling of classifyActivationBody (ADR-0159
// Section 5 item G2, ElementwiseBinaryRegion.h's ElementwiseBody::
// ACTIVATION_GRADIENT): classifies a per-element MAP body over the FIXED
// pair INPUT(0) = x (the forward activation's own input) and INPUT(1) =
// gradO (the incoming gradient) -- the exact convention every activation
// backprop row in KernelSpecOpTable.cpp follows (relu_bp, sigmoid_bp,
// tanh_bp, elu_bp, lrelu_bp, fused_gelu_bp, silu_bp, ...) -- as exactly one
// activation's own derivative, "gradI = gradO (op) f'(x)". Recognises,
// structurally (never from an op name, and never by re-using
// classifyActivationBody on the "f'(x)" factor as if it were a FORWARD body:
// a factor that happens to equal some OTHER activation's forward shape, such
// as softplus_bp's bare sigmoid(x), is NOT that activation's own derivative
// and must decline, not silently misreport):
//   - the indicator-select form select(cond(x), scaled(gradO), other(gradO))
//     -- a forward RELU/LEAKY_RELU/CLAMP row's own threshold/clamp idiom
//     applied to gradO's two branches instead of x's (relu_bp, relu6_bp,
//     lrelu_bp);
//   - the factor form gradO * D(x), where D(x) is exactly SIGMOID's, TANH's,
//     ELU's, CLAMP's, GELU_SIGMOID's or SILU's own derivative shape
//     (sigmoid_bp, tanh_bp, elu_bp, hardtanh_bp, fused_gelu_bp, silu_bp).
// `scalars` / `boundInputs` follow classifyActivationBody's own convention
// (a bound tArg such as lrelu_bp's/elu_bp's alpha, held at INPUT ordinal 2+).
// A body this cannot prove is exactly one recognised activation's own
// derivative -- including a derivative-shaped row no forward activation in
// this vocabulary owns (SELU, SOFTSIGN, HARDSIGMOID, rational tanh, cube) --
// declines with `reason` set and `activation` left NONE: native serves those
// rows, this classifier never guesses.
EpilogueDescriptor classifyActivationGradientBody(const ExprGraph& body, const std::vector<double>& scalars,
                                                   const std::vector<std::pair<int, double>>& boundInputs = {});

// ── consumer admission ─────────────────────────────────────────────────────

inline constexpr uint32_t epilogueActivationBit(EpilogueActivation activation) {
  return 1u << static_cast<uint32_t>(activation);
}
inline constexpr uint32_t epilogueResidualBit(EpilogueResidual residual) {
  return 1u << static_cast<uint32_t>(residual);
}

// What one fused-epilogue consumer (a vendor GEMM epilogue, an eager platform
// helper, a delegation lane's mapped call) executes, declared once by the
// consumer. Admission compares an offered descriptor against it.
struct EpilogueConsumerProfile {
  const char* consumer = "";
  bool bias = false;
  // epilogueActivationBit() of every activation it applies after the bias.
  uint32_t activations = 0;
  // The subset of `activations` the consumer evaluates with its own approximation of a transcendental (a vendor
  // polynomial or intrinsic, not native's libm). A report fact: its accuracy is a parity-test tolerance
  // (NumericsPermission.h), never an admission input.
  uint32_t approximateActivations = 0;
  // The consumer applies bias/activation after alpha*acc + beta*prior (true),
  // or only for an identity linear part (false).
  bool appliesAfterLinear = false;
  // Storage types it fuses for.
  std::vector<DataType> storage;
  // EpilogueNumericBits the consumer reproduces exactly (e.g. it rounds the
  // product to storage before the bias).
  uint32_t exactNumerics = EPILOGUE_NUMERICS_NONE;
  // The consumer's RELU pick rules and the vendor slot the activation input
  // occupies (FusionHazards.h).
  VendorPickContract activationPick;
  // The consumer's CLAMP: its +0/-0 tie rule (element in slot 0, bound in
  // slot 1) and what it returns for a NaN element. Only consulted when
  // `activations` declares CLAMP.
  VendorPickContract clampPick;
  EpilogueClampNaN clampNan = EpilogueClampNaN::UNSPECIFIED;
  // epilogueResidualBit() of every residual stage it applies (0: none). The
  // consumer must bind a residual of exactly the output's shape and type.
  uint32_t residualStages = 0;
  // The consumer adds an eager GEMM's beta * prior output (EpilogueDescriptor::priorOutput) itself, exactly
  // as native evaluates it on that backend. False for every consumer today (oneDNN's sum post-op rounds
  // alpha*acc + beta*dst once in f32, which is not native's evaluation).
  bool priorOutput = false;
  // Optional parameter constraint of a declared activation (e.g. a vendor
  // leaky relu that is native's only for alpha > 0): empty when the consumer
  // computes `offered.activation` with exactly the offered parameters, else
  // why not. Never consulted for an activation the profile does not declare.
  std::string (*activationParameters)(const EpilogueDescriptor& offered) = nullptr;
};

struct EpilogueAdmission {
  // Chain members applied, as a prefix of the offered chain
  // (epilogueChainOrder: bias add, residual-before-activation, activation,
  // residual-after-activation): 0 none. A member is never applied without
  // every member before it; a chain without a bias add (the producer consumed
  // its own bias operand) starts at its next member.
  int members = 0;
  // The part of the offered descriptor the consumer applies.
  EpilogueDescriptor applied;
  // Why the remaining members (if any) are not applied.
  std::string reason;
};

// The members `profile` applies of `offered` for output `storage`.
EpilogueAdmission admitEpilogue(const EpilogueDescriptor& offered, const EpilogueConsumerProfile& profile,
                                DataType storage);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_EPILOGUEDESCRIPTOR_H
