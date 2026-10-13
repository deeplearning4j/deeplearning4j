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

//
// Eager-parity CUDA C expression lowering used by the NVRTC source generator
// (NvrtcGraphBackend::generateCudaSource).
//
// Contract: a compiled NVRTC segment must compute exactly what the eager
// libnd4j CUDA kernels compute for FLOAT32 storage:
//   * no approximate intrinsics (__expf/__logf/__sinf/__cosf/__fdividef) and
//     no -use_fast_math; division/sqrt are IEEE round-to-nearest and
//     denormals are preserved (see appendIeeeCompileOptions);
//   * no implicit multiply-add contraction across ops: every eager op is its
//     own kernel, so its result is rounded before the next op reads it. A
//     fused kernel compiled with --fmad=true would turn "mul then add" into a
//     single-rounding fma. Contraction is disabled, and the few eager ops whose
//     own single expression nvcc contracts (hard_sigmoid, mod) emit
//     __fmaf_rn explicitly so they still match the eager kernel bit for bit;
//   * sd_exp clamps its argument to [-88, 88] before expf;
//   * sd_log substitutes SD_EPSILON for an exact zero before logf;
//   * sd_expm1 clamps like sd_exp, then expm1f; sd_log1p is log1pf except
//     x == -1, which is sd_log(0) = logf(SD_EPSILON) (the CUDA math library's
//     expm1f / log1pf, the same functions the eager kernels call);
//   * sigmoid / softplus / tanh / swish / mish / gelu / elu / selu are built
//     from those primitives exactly as templatemath.h / ops.h compose them;
//   * Divide is plain IEEE division (x/0 = +-inf, 0/0 = NaN) like sd_divide;
//   * min / max / relu / hardtanh / hard_sigmoid use the eager comparison
//     ternaries (sd_max(a, b) = a > b ? a : b, sd_min(a, b) = a < b ? a : b),
//     never fminf/fmaxf, which drop a NaN operand instead of propagating it
//     the way eager does;
//   * scalar operands baked from tArgs are emitted bit-exactly, and only when
//     eager would read the tArg (a legacy scalar op with a second input reads
//     that input instead);
//   * op names are matched exactly (declared name, DECLARE_SYN synonym or Java
//     opName()); legacy ops whose slot name is not authoritative (scalar Pow,
//     the ClipByValue transform) are identified by legacy family and number.
// Any op (or op form) this lowering cannot express returns an empty string so
// the generator declines the segment and the resolver picks another backend.
//

#ifndef LIBND4J_GRAPH_GPU_NVRTC_EAGER_MATH_H
#define LIBND4J_GRAPH_GPU_NVRTC_EAGER_MATH_H

#ifdef SD_CUDA

#include <graph/DspDiagnostics.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/gpu/JitGraphBackendCommon.h>
#include <system/common.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace sd {
namespace graph {
namespace nvrtc_eager {

// SELU constants, identical to ops/ops.h SELU_ALPHA / SELU_LAMBDA.
static constexpr double kSeluAlpha = 1.6732632423543772848170429916717;
static constexpr double kSeluLambda = 1.0507009873554804934193349852946;
// Euler's number as used by neu_tanh (float e(M_E)).
static constexpr double kEuler = 2.71828182845904523536028747135266250;

/**
 * Bit-exact FLOAT32 literal for generated CUDA C. The value is narrowed to
 * float exactly as the eager kernels narrow a double tArg for FLOAT32 data,
 * and the resulting bit pattern is reinterpreted on device, so no decimal
 * round trip (std::to_string keeps only 6 fractional digits and turns 1e-7
 * into 0) can change the operand.
 */
inline std::string floatLiteral(double value) {
  const float narrowed = static_cast<float>(value);
  uint32_t bits = 0;
  std::memcpy(&bits, &narrowed, sizeof(bits));
  char buf[64];
  std::snprintf(buf, sizeof(buf), "__int_as_float((int)0x%08xu)", bits);
  return std::string(buf);
}

/**
 * NVRTC options that pin IEEE semantics. These are the nvcc defaults the eager
 * libnd4j CUDA kernels are built with; pinning them makes the JIT contract
 * explicit and immune to a changed NVRTC default. Fast-math is never enabled.
 */
inline void appendIeeeCompileOptions(std::vector<const char*>& options) {
  options.push_back("--ftz=false");
  options.push_back("--prec-div=true");
  options.push_back("--prec-sqrt=true");
  // Eager runs one kernel per op, so a multiply feeding an add is rounded
  // twice. Contraction inside the fused kernel would round once (fma) and
  // change the bits; intra-op contractions eager does perform are emitted as
  // explicit __fmaf_rn by the lowering below.
  options.push_back("--fmad=false");
}

/**
 * Device helpers prepended to every generated NVRTC translation unit. Each one
 * mirrors the corresponding sd::math primitive for float.
 */
inline std::string prelude() {
  std::string s;
  s += "// libnd4j eager-parity math (templatemath.h / platformmath.h)\n";
  // sd_exp: clamp to [-88, 88]; NaN passes through both comparisons.
  s += "__device__ __forceinline__ float sd_jit_exp(float x) {\n"
       "  if (x > 88.0f) x = 88.0f;\n"
       "  if (x < -88.0f) x = -88.0f;\n"
       "  return expf(x);\n"
       "}\n";
  // sd_log -> p_log<float>: exact zero becomes SD_EPSILON.
  s += "__device__ __forceinline__ float sd_jit_log(float x) {\n"
       "  if (x == 0.0f) x = " + floatLiteral(SD_EPSILON) + ";\n"
       "  return logf(x);\n"
       "}\n";
  // sd_expm1<float>: sd_exp's [-88, 88] clamp, then p_expm1<float> = expm1f
  // (accurate near 0 where expf(x) - 1 cancels).
  s += "__device__ __forceinline__ float sd_jit_expm1(float x) {\n"
       "  if (x > 88.0f) x = 88.0f;\n"
       "  if (x < -88.0f) x = -88.0f;\n"
       "  return expm1f(x);\n"
       "}\n";
  // sd_log1p<float>: the pole x == -1 is sd_log(0) = logf(SD_EPSILON);
  // otherwise p_log1p<float> = log1pf.
  s += "__device__ __forceinline__ float sd_jit_log1p(float x) {\n"
       "  return x == -1.0f ? logf(" + floatLiteral(SD_EPSILON) + ") : log1pf(x);\n"
       "}\n";
  // sd_sigmoid (ComputeT == float).
  s += "__device__ __forceinline__ float sd_jit_sigmoid(float x) {\n"
       "  return 1.0f / (1.0f + sd_jit_exp(-x));\n"
       "}\n";
  // sd_softplus: max(0, x) + sd_log1p(sd_exp(-|x|)).
  s += "__device__ __forceinline__ float sd_jit_softplus(float x) {\n"
       "  float ax = x < 0.0f ? -x : x;\n"
       "  float m = x > 0.0f ? x : 0.0f;\n"
       "  return m + sd_jit_log1p(sd_jit_exp(-ax));\n"
       "}\n";
  // sd_tanh<float> -> sign * neu_tanh(x, sign).
  s += "__device__ __forceinline__ float sd_jit_tanh(float x) {\n"
       "  float sign = copysignf(1.0f, x);\n"
       "  float av = sign * x;\n"
       "  float p = powf(" + floatLiteral(kEuler) + ", -av * 2.0f);\n"
       "  return sign * ((1.0f - p) / (1.0f + p));\n"
       "}\n";
  // FloorMod: fmod with sign correction (ops.h FloorMod::op_logic).
  s += "__device__ __forceinline__ float sd_jit_floormod(float a, float b) {\n"
       "  float m = fmodf(a, b);\n"
       "  return ((a < 0.0f) == (b < 0.0f)) ? m : fmodf(m + b, b);\n"
       "}\n";
  // Mod: d1 - floor(d1 / d2) * d2 (ops.h Mod::op_logic). nvcc contracts the
  // eager "d1 - f * dx" into one fma; --fmad=false is in force here, so the
  // contraction is spelled out.
  s += "__device__ __forceinline__ float sd_jit_mod(float a, float b) {\n"
       "  float f = floorf(a / b);\n"
       "  return __fmaf_rn(-f, b, a);\n"
       "}\n";
  // sd_max / sd_min (templatemath.h SD_PROMOTE_FUNC): plain comparison
  // ternaries. max(NaN, y) = y, max(x, NaN) = NaN (likewise for min), which
  // is what every eager pairwise / activation kernel built on them returns.
  s += "__device__ __forceinline__ float sd_jit_max(float a, float b) {\n"
       "  return a > b ? a : b;\n"
       "}\n";
  s += "__device__ __forceinline__ float sd_jit_min(float a, float b) {\n"
       "  return a < b ? a : b;\n"
       "}\n";
  // FloorDiv: floor computed on the double quotient, narrowed once.
  s += "__device__ __forceinline__ float sd_jit_floordiv(float a, float b) {\n"
       "  return (float)floor((double)a / (double)b);\n"
       "}\n";
  s += "\n";
  return s;
}

/**
 * Binary elementwise lowering. Empty string = not expressible (decline).
 *
 * Every name is matched exactly: the declared op name, one of its DECLARE_SYN
 * synonyms, or the Java opName() that reaches the slot. Reached only through
 * jitOpCategory(slot) == BINARY_ELEMENTWISE, so "tf_atan2" here is always the
 * declarable custom op.
 */
inline std::string binaryExpr(const char* backendName, const std::string& opName,
                              const std::string& a, const std::string& b) {
  if (opName == "add") return "(" + a + " + " + b + ")";
  // subtract: DECLARE_SYN(Sub, subtract).
  if (opName == "subtract" || opName == "Sub") return "(" + a + " - " + b + ")";
  // multiply: DECLARE_SYN(Mul, multiply).
  if (opName == "multiply" || opName == "Mul") return "(" + a + " * " + b + ")";
  // sd_divide: plain IEEE division. x/0 is +-inf and 0/0 is NaN in eager.
  // divide: DECLARE_SYN(Div, divide); realdiv: DECLARE_SYN(RealDiv, realdiv).
  if (opName == "divide" || opName == "Div" || opName == "RealDiv")
    return "(" + a + " / " + b + ")";
  if (opName == "reversedivide")
    return "(" + b + " / " + a + ")";
  // pairwise::MinPairwise / MaxPairwise = sd_min / sd_max(d1, d2); operand
  // order matters for NaN, so a stays first.
  if (opName == "minimum" || opName == "min_pairwise")
    return "sd_jit_min(" + a + ", " + b + ")";
  if (opName == "maximum" || opName == "max_pairwise")
    return "sd_jit_max(" + a + ", " + b + ")";
  if (opName == "mod")
    return "sd_jit_mod(" + a + ", " + b + ")";
  if (opName == "floormod")
    return "sd_jit_floormod(" + a + ", " + b + ")";
  // tf_atan2(y, x): input 0 is y, input 1 is x; eager applies
  // BroadcastOpsTuple::custom(scalar::Atan2, ...) = sd_atan2(y, x) = atan2f(y, x)
  // for float.
  if (opName == "tf_atan2")
    return "atan2f(" + a + ", " + b + ")";
  if (opName == "floordiv")
    return "sd_jit_floordiv(" + a + ", " + b + ")";
  if (opName == "reversesubtract")
    return "(" + b + " - " + a + ")";
  if (opName == "squaredsubtract")
    return "((" + a + " - " + b + ") * (" + a + " - " + b + "))";
  // The two-input custom op Pow (DECLARE_BROADCASTABLE_OP(Pow), Java
  // transforms.custom.Pow opName "Pow"): pairwise::Pow = sd_pow(x, y), which is
  // powf for float. The one-input Java scalar Pow ("pow") is a UNARY op.
  if (opName == "Pow")
    return "powf(" + a + ", " + b + ")";
  // swish_mul(x, y) = (x * sd_sigmoid(x)) * y (siluAndMul helper).
  if (opName == "swish_mul")
    return "((" + a + " * sd_jit_sigmoid(" + a + ")) * " + b + ")";
  DSP_DIAG(COMPILE,
           "%s: no eager-parity binary lowering for op '%s' — failing source "
           "generation (backend must not silently substitute)",
           backendName, opName.c_str());
  return "";
}

/**
 * Unary elementwise lowering (including tArg-parameterized and scalar ops).
 * Empty string = not expressible (decline).
 */
inline std::string unaryExpr(const char* backendName, const std::string& opName,
                             const std::string& val, const NativeSlot& slot) {
  const int numT = slot.args.numTArgs;
  const double* tArgs = slot.args.tArgs;
  auto decline = [&](const char* why) -> std::string {
    DSP_DIAG(COMPILE,
             "%s: op '%s' declined by eager-parity lowering: %s",
             backendName, opName.c_str(), why);
    return "";
  };

  // Every name below is matched exactly: the declared op name, a DECLARE_SYN
  // synonym, or the Java opName() that reaches the slot (no case folding).
  if (opName == "relu") {
    // scalar::RELU with cutoff tArg (default 0): x < c ? c : x (NaN passes).
    // As a legacy scalar op the cutoff is input 1 whenever there are two
    // inputs, which the fused kernel does not bind.
    if (slot.wiring.numInputs >= 2) return decline("relu cutoff is a tensor input; the fused kernel binds only input 0");
    const std::string c = floatLiteral(numT > 0 && tArgs ? tArgs[0] : 0.0);
    return "(" + val + " < " + c + " ? " + c + " : " + val + ")";
  }
  if (opName == "relu6") {
    // scalar::RELU6 with the required cutoff tArg: min(relu(x, c), 6).
    if (slot.wiring.numInputs >= 2) return decline("relu6 cutoff is a tensor input; the fused kernel binds only input 0");
    if (numT < 1 || !tArgs) return decline("relu6 requires its cutoff tArg");
    const std::string c = floatLiteral(tArgs[0]);
    const std::string r = "(" + val + " < " + c + " ? " + c + " : " + val + ")";
    return "(" + r + " < 6.0f ? " + r + " : 6.0f)";
  }
  if (opName == "sigmoid")
    return "sd_jit_sigmoid(" + val + ")";
  if (opName == "tanh")
    return "sd_jit_tanh(" + val + ")";
  // transform::GELU: x * sd_sigmoid(1.702 * x).
  if (opName == "gelu")
    return "(" + val + " * sd_jit_sigmoid(1.702f * " + val + "))";
  if (opName == "exp")
    return "sd_jit_exp(" + val + ")";
  if (opName == "log")
    return "sd_jit_log(" + val + ")";
  if (opName == "abs")
    return "fabsf(" + val + ")";
  if (opName == "neg")
    return "(-" + val + ")";
  if (opName == "square")
    return "(" + val + " * " + val + ")";
  // sd_sqrt: IEEE sqrt (negative input -> NaN, as eager).
  if (opName == "sqrt")
    return "sqrtf(" + val + ")";
  if (opName == "swish" || opName == "silu")
    return "(" + val + " * sd_jit_sigmoid(" + val + "))";
  if (opName == "mish")
    return "(" + val + " * sd_jit_tanh(sd_jit_softplus(" + val + ")))";
  if (opName == "rsqrt")
    return "(1.0f / sqrtf(" + val + "))";
  // Java Reciprocal.opName() is "Reciprocal".
  if (opName == "Reciprocal")
    return "(1.0f / " + val + ")";
  if (opName == "sign")
    return "(" + val + " > 0.0f ? 1.0f : (" + val + " < 0.0f ? -1.0f : 0.0f))";
  if (opName == "erf")
    return "erff(" + val + ")";
  if (opName == "erfc")
    return "erfcf(" + val + ")";
  // Log1p = sd_log1p(x); the declared op is "Log1p" with DECLARE_SYN(log1p, Log1p).
  if (opName == "log1p" || opName == "Log1p")
    return "sd_jit_log1p(" + val + ")";
  if (opName == "expm1")
    return "sd_jit_expm1(" + val + ")";
  if (opName == "logsigmoid")
    return "(-sd_jit_log1p(sd_jit_exp(-(" + val + "))))";
  if (opName == "ceil")
    return "ceilf(" + val + ")";
  // The declared op is "Floor" with DECLARE_SYN(floor, Floor).
  if (opName == "floor" || opName == "Floor")
    return "floorf(" + val + ")";
  // sd_round -> roundf (half away from zero).
  if (opName == "round")
    return "roundf(" + val + ")";
  if (opName == "sin")
    return "sinf(" + val + ")";
  if (opName == "cos")
    return "cosf(" + val + ")";
  // Java scalar Pow (opName "pow", legacy SCALAR #31): z = sd_pow(x, s) =
  // powf(x, s) for float, with s = (float)tArg 0 (LegacyScalarOp materializes
  // the tArg in x's dtype). Identified by family and number; the two-input
  // custom op "Pow" is the BINARY lowering.
  if (opName == "pow") {
    if (!jitIsLegacyScalarPowSlot(slot)) return decline("'pow' slot is not the legacy scalar Pow (SCALAR #31)");
    if (!jitScalarOperandIsTArg(slot))
      return decline("scalar pow exponent is a tensor input (or missing); the fused kernel binds only input 0");
    return "powf(" + val + ", " + floatLiteral(tArgs[0]) + ")";
  }
  if (opName == "elu") {
    // sd_elu(x, alpha) = x >= 0 ? x : alpha * sd_expm1(x), alpha = tArg 0 (default 1).
    const std::string alpha = floatLiteral(numT > 0 && tArgs ? tArgs[0] : 1.0);
    return "(" + val + " >= 0.0f ? " + val + " : " + alpha + " * sd_jit_expm1(" + val + "))";
  }
  if (opName == "selu") {
    const std::string lambda = floatLiteral(kSeluLambda);
    const std::string alpha = floatLiteral(kSeluAlpha);
    // Eager "LAMBDA * (ALPHA * sd_expm1(x))": two separately rounded products,
    // nothing for nvcc to contract.
    return "(" + val + " > 0.0f ? " + lambda + " * " + val + " : " + lambda + " * (" + alpha +
           " * sd_jit_expm1(" + val + ")))";
  }
  if (opName == "softplus")
    return "sd_jit_softplus(" + val + ")";
  if (opName == "softsign")
    return "(" + val + " / (1.0f + fabsf(" + val + ")))";
  // transform::HardSigmoid: sd_min(1, sd_max(0, 0.2f * x + 0.5f)); the affine
  // part is one contracted fma in the eager kernel. NaN propagates (sd_max(0,
  // NaN) = NaN, sd_min(1, NaN) = NaN) where fminf/fmaxf would return 0.
  if (opName == "hard_sigmoid")
    return "sd_jit_min(1.0f, sd_jit_max(0.0f, __fmaf_rn(" + floatLiteral(0.2f) + ", " + val + ", 0.5f)))";
  // transform::HardTanh: x < -1 ? -1 : (x > 1 ? 1 : x); NaN passes through.
  if (opName == "hardtanh")
    return "(" + val + " < -1.0f ? -1.0f : (" + val + " > 1.0f ? 1.0f : " + val + "))";
  if (jitIsLegacyClipByValueSlot(slot)) {
    // Legacy transform ops.h ClipByValue: params[i] = (float)tArg i, only input
    // 0 is read and there is no lo < hi requirement.
    if (slot.wiring.numInputs != 1) return decline("the legacy ClipByValue transform reads exactly one input");
    if (numT < 2 || !tArgs) return decline("legacy ClipByValue requires min/max tArgs");
    const std::string lo = floatLiteral(tArgs[0]);
    const std::string hi = floatLiteral(tArgs[1]);
    return "(" + val + " > " + hi + " ? " + hi + " : (" + val + " < " + lo + " ? " + lo + " : " +
           val + "))";
  }
  if (jitIsDeclarableClipByValueSlot(slot)) {
    // Only the tArg form is expressible: the 3-input form (bounds as tensors)
    // needs the bound arrays, but a UNARY slot binds only its first operand,
    // so decline it rather than clamp against the wrong values.
    if (slot.wiring.numInputs >= 3)
      return decline("clipbyvalue with tensor bounds: the fused kernel binds only the clipped operand");
    if (numT < 2 || !tArgs) return decline("clipbyvalue requires min/max tArgs");
    // Eager REQUIRE_TRUE(left < right) rejects this call; never compile it.
    if (!(tArgs[0] < tArgs[1])) return decline("clipbyvalue left bound is not less than right bound");
    const std::string lo = floatLiteral(tArgs[0]);
    const std::string hi = floatLiteral(tArgs[1]);
    // helpers clip: x > hi ? hi : (x < lo ? lo : x)
    return "(" + val + " > " + hi + " ? " + hi + " : (" + val + " < " + lo + " ? " + lo + " : " +
           val + "))";
  }
  if (opName == "clipbyvalue" || opName == "ClipByValue")
    return decline("clipbyvalue slot is neither the declarable op nor the legacy ClipByValue transform");
  if (opName == "leakyrelu") {
    // LeakyRELU: x < 0 ? alpha * x : x, alpha = tArg 0 (default 0.01). As a
    // legacy scalar op alpha is input 1 whenever there are two inputs.
    if (slot.wiring.numInputs >= 2) return decline("leakyrelu alpha is a tensor input; the fused kernel binds only input 0");
    const std::string alpha = floatLiteral(numT > 0 && tArgs ? tArgs[0] : 0.01);
    return "(" + val + " < 0.0f ? " + alpha + " * " + val + " : " + val + ")";
  }
  // Legacy scalar ops (Java opName add_scalar / sub_scalar / mul_scalar /
  // div_scalar / rsub_scalar / rdiv_scalar): the scalar is tArg 0 only when the
  // slot has one input; eager LegacyScalarOp reads input 1 otherwise.
  const bool isScalarOp = opName == "add_scalar" || opName == "sub_scalar" ||
                          opName == "mul_scalar" || opName == "div_scalar" ||
                          opName == "rsub_scalar" || opName == "rdiv_scalar";
  if (isScalarOp) {
    if (!jitScalarOperandIsTArg(slot))
      return decline("scalar operand is a tensor input (or missing); the fused kernel binds only input 0");
    const std::string scalar = floatLiteral(tArgs[0]);
    if (opName == "add_scalar") return "(" + val + " + " + scalar + ")";
    if (opName == "sub_scalar") return "(" + val + " - " + scalar + ")";
    if (opName == "mul_scalar") return "(" + val + " * " + scalar + ")";
    if (opName == "div_scalar") return "(" + val + " / " + scalar + ")";
    if (opName == "rsub_scalar") return "(" + scalar + " - " + val + ")";
    return "(" + scalar + " / " + val + ")";  // rdiv_scalar
  }
  DSP_DIAG(COMPILE,
           "%s: no eager-parity unary lowering for op '%s' — failing source "
           "generation (backend must not silently substitute)",
           backendName, opName.c_str());
  return "";
}

}  // namespace nvrtc_eager
}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA

#endif  // LIBND4J_GRAPH_GPU_NVRTC_EAGER_MATH_H
