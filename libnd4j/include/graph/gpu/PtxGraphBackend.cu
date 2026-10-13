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


#include <graph/gpu/PtxGraphBackend.h>
#include <graph/DspDiagnostics.h>
#include <graph/gpu/GpuKernelLauncher.h>
#include <graph/gpu/OpCategoryTable.h>
#include <system/common.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace sd {
namespace graph {

// ---- Singleton ----

PtxGraphBackend& PtxGraphBackend::getInstance() {
  static PtxGraphBackend* instance = nullptr;
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    instance = new PtxGraphBackend();
  });
  return *instance;
}

PtxGraphBackend::PtxGraphBackend() = default;

PtxGraphBackend::~PtxGraphBackend() {
  invalidateCache();
}

// ---- Availability ----

bool PtxGraphBackend::isAvailable() const {
  return true;  // Always available on CUDA builds
}

bool PtxGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_PTX_JIT ||
         request.executionMode == GraphExecutionMode::GEM_AUTO;
}

int PtxGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_PTX_JIT ? 1000 : 500;
}

// ---- SM version ----

int PtxGraphBackend::getSmVersion() {
  cudaDeviceProp props;
  int device = 0;
  cudaGetDevice(&device);
  cudaGetDeviceProperties(&props, device);
  return props.major * 10 + props.minor;
}

// ---- PTX instruction generation helpers ----
//
// Eager-parity contract. PTX has no correctly rounded transcendental
// instructions (ex2/lg2/sin/cos/rsqrt/rcp exist only as .approx), so every op
// whose eager kernel calls expf/logf/powf/sinf/cosf/erff/... (exp, log,
// sigmoid, tanh, swish/silu, mish, gelu, softplus, elu, selu, sin, cos, log1p,
// erf, erfc, pow, swish_mul, atan2, floormod) is DECLINED: canFuseSegment does
// not admit a segment containing one, so those ops run native (or through
// NVRTC, which calls the same libdevice functions as the eager kernels).
// Everything that is lowered is bit-exact with the eager FLOAT32 kernels:
//   * add/sub/mul carry .rn so ptxas cannot contract them into an fma (eager
//     runs each op as its own kernel and rounds every result);
//   * div.rn / sqrt.rn are IEEE (eager builds with prec-div/prec-sqrt);
//   * the explicit fma.rn sites (hard_sigmoid, mod) are the contractions
//     nvcc performs inside the eager op's own expression;
//   * min/max/relu/hardtanh/hard_sigmoid/clip follow the eager comparison
//     ternaries (sd_max(a, b) = a > b ? a : b), so NaN propagates exactly as
//     eager does, unlike min.f32/max.f32 which drop a NaN operand;
//   * comparisons follow C semantics: != is the unordered setp.neu (NaN != x
//     is true), all other relations are ordered.

namespace {

struct PtxRegAlloc {
  int nextFloat = 0;
  int nextPred = 0;

  std::string allocFloat() { return "f" + std::to_string(nextFloat++); }
  std::string allocPred() { return "p" + std::to_string(nextPred++); }
};

// Bit-exact PTX f32 immediate: the value is narrowed to float exactly as the
// eager kernels narrow a double tArg for FLOAT32 data.
std::string ptxF32(double value) {
  const float narrowed = static_cast<float>(value);
  uint32_t bits = 0;
  std::memcpy(&bits, &narrowed, sizeof(bits));
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0f%08X", bits);
  return std::string(buf);
}

const char* const kZero = "0f00000000";
const char* const kOne = "0f3F800000";
const char* const kMinusOne = "0fBF800000";
const char* const kSix = "0f40C00000";

std::string declinePtx(const std::string& opName, const char* why) {
  DSP_DIAG(COMPILE, "PtxGraphBackend: op '%s' declined: %s", opName.c_str(), why);
  return "";
}

// result = cond ? a : b
void emitSelect(std::ostringstream& out, PtxRegAlloc& ra, const std::string& result,
                const char* cmp, const std::string& lhs, const std::string& rhs,
                const std::string& ifTrue, const std::string& ifFalse) {
  const std::string p = ra.allocPred();
  out << "    setp." << cmp << ".f32 " << p << ", " << lhs << ", " << rhs << ";\n";
  out << "    selp.f32 " << result << ", " << ifTrue << ", " << ifFalse << ", " << p << ";\n";
}

/**
 * Emit PTX instructions for a binary element-wise op.
 */
std::string emitPtxBinaryOp(std::ostringstream& out, PtxRegAlloc& ra,
                            const std::string& opName,
                            const std::string& a,
                            const std::string& b) {
  if (opName == "add") {
    const std::string r = ra.allocFloat();
    out << "    add.rn.f32 " << r << ", " << a << ", " << b << ";\n";
    return r;
  }
  if (opName == "subtract" || opName == "Sub") {
    const std::string r = ra.allocFloat();
    out << "    sub.rn.f32 " << r << ", " << a << ", " << b << ";\n";
    return r;
  }
  if (opName == "multiply" || opName == "Mul") {
    const std::string r = ra.allocFloat();
    out << "    mul.rn.f32 " << r << ", " << a << ", " << b << ";\n";
    return r;
  }
  if (opName == "divide" || opName == "Div" || opName == "RealDiv") {
    const std::string r = ra.allocFloat();
    out << "    div.rn.f32 " << r << ", " << a << ", " << b << ";\n";
    return r;
  }
  if (opName == "reversesubtract") {
    const std::string r = ra.allocFloat();
    out << "    sub.rn.f32 " << r << ", " << b << ", " << a << ";\n";
    return r;
  }
  if (opName == "reversedivide") {
    const std::string r = ra.allocFloat();
    out << "    div.rn.f32 " << r << ", " << b << ", " << a << ";\n";
    return r;
  }
  if (opName == "minimum" || opName == "min_pairwise") {
    // sd_min(a, b) = a < b ? a : b
    const std::string r = ra.allocFloat();
    emitSelect(out, ra, r, "lt", a, b, a, b);
    return r;
  }
  if (opName == "maximum" || opName == "max_pairwise") {
    // sd_max(a, b) = a > b ? a : b
    const std::string r = ra.allocFloat();
    emitSelect(out, ra, r, "gt", a, b, a, b);
    return r;
  }
  if (opName == "squaredsubtract") {
    const std::string d = ra.allocFloat();
    const std::string r = ra.allocFloat();
    out << "    sub.rn.f32 " << d << ", " << a << ", " << b << ";\n";
    out << "    mul.rn.f32 " << r << ", " << d << ", " << d << ";\n";
    return r;
  }
  if (opName == "mod") {
    // ops.h Mod: f = floor(a / b); a - f * b, which nvcc contracts into
    // fma(-f, b, a) in the eager kernel.
    const std::string q = ra.allocFloat();
    const std::string f = ra.allocFloat();
    const std::string nf = ra.allocFloat();
    const std::string r = ra.allocFloat();
    out << "    div.rn.f32 " << q << ", " << a << ", " << b << ";\n";
    out << "    cvt.rmi.f32.f32 " << f << ", " << q << ";\n";
    out << "    neg.f32 " << nf << ", " << f << ";\n";
    out << "    fma.rn.f32 " << r << ", " << nf << ", " << b << ", " << a << ";\n";
    return r;
  }
  if (opName == "floordiv") {
    // floor computed on the double quotient, narrowed once (ops.h FloorDiv);
    // f64 division and conversions are exact-rounded, like the eager kernel.
    const std::string r = ra.allocFloat();
    out << "    {\n";
    out << "    .reg .f64 fdA, fdB, fdQ;\n";
    out << "    cvt.f64.f32 fdA, " << a << ";\n";
    out << "    cvt.f64.f32 fdB, " << b << ";\n";
    out << "    div.rn.f64 fdQ, fdA, fdB;\n";
    out << "    cvt.rmi.f64.f64 fdQ, fdQ;\n";
    out << "    cvt.rn.f32.f64 " << r << ", fdQ;\n";
    out << "    }\n";
    return r;
  }
  if (opName == "Pow" || opName == "tf_atan2" || opName == "swish_mul" || opName == "floormod") {
    return declinePtx(opName, "eager calls a correctly rounded libm function; PTX has only "
                              "approximate transcendentals (runs native / NVRTC)");
  }
  return declinePtx(opName, "no PTX lowering for this binary op");
}

/**
 * Emit PTX instructions for a unary element-wise op.
 */
std::string emitPtxUnaryOp(std::ostringstream& out, PtxRegAlloc& ra,
                           const std::string& opName,
                           const std::string& x,
                           const NativeSlot& slot) {
  const int numT = slot.args.numTArgs;
  const double* tArgs = slot.args.tArgs;

  if (opName == "relu") {
    // scalar::RELU with cutoff tArg (default 0): x < c ? c : x. As a legacy
    // scalar op the cutoff is input 1 whenever there are two inputs.
    if (slot.wiring.numInputs >= 2)
      return declinePtx(opName, "relu cutoff is a tensor input; the fused kernel binds only input 0");
    const std::string c = ptxF32(numT > 0 && tArgs ? tArgs[0] : 0.0);
    const std::string r = ra.allocFloat();
    emitSelect(out, ra, r, "lt", x, c, c, x);
    return r;
  }
  if (opName == "relu6") {
    if (slot.wiring.numInputs >= 2)
      return declinePtx(opName, "relu6 cutoff is a tensor input; the fused kernel binds only input 0");
    if (numT < 1 || !tArgs) return declinePtx(opName, "relu6 requires its cutoff tArg");
    const std::string c = ptxF32(tArgs[0]);
    const std::string t = ra.allocFloat();
    const std::string r = ra.allocFloat();
    emitSelect(out, ra, t, "lt", x, c, c, x);
    emitSelect(out, ra, r, "lt", t, kSix, t, kSix);
    return r;
  }
  if (opName == "abs") {
    const std::string r = ra.allocFloat();
    out << "    abs.f32 " << r << ", " << x << ";\n";
    return r;
  }
  if (opName == "neg") {
    const std::string r = ra.allocFloat();
    out << "    neg.f32 " << r << ", " << x << ";\n";
    return r;
  }
  if (opName == "square") {
    const std::string r = ra.allocFloat();
    out << "    mul.rn.f32 " << r << ", " << x << ", " << x << ";\n";
    return r;
  }
  if (opName == "sqrt") {
    const std::string r = ra.allocFloat();
    out << "    sqrt.rn.f32 " << r << ", " << x << ";\n";
    return r;
  }
  if (opName == "rsqrt") {
    // RSqrt = 1 / sd_sqrt(x): two IEEE roundings, never rsqrt.approx.
    const std::string s = ra.allocFloat();
    const std::string r = ra.allocFloat();
    out << "    sqrt.rn.f32 " << s << ", " << x << ";\n";
    out << "    div.rn.f32 " << r << ", " << kOne << ", " << s << ";\n";
    return r;
  }
  if (opName == "Reciprocal") {
    const std::string r = ra.allocFloat();
    out << "    div.rn.f32 " << r << ", " << kOne << ", " << x << ";\n";
    return r;
  }
  if (opName == "sign") {
    // (x > 0) - (x < 0); NaN -> 0
    const std::string t = ra.allocFloat();
    const std::string r = ra.allocFloat();
    emitSelect(out, ra, t, "gt", x, kZero, kOne, kZero);
    emitSelect(out, ra, r, "lt", x, kZero, kMinusOne, t);
    return r;
  }
  if (opName == "ceil") {
    const std::string r = ra.allocFloat();
    out << "    cvt.rpi.f32.f32 " << r << ", " << x << ";\n";
    return r;
  }
  if (opName == "floor" || opName == "Floor") {
    const std::string r = ra.allocFloat();
    out << "    cvt.rmi.f32.f32 " << r << ", " << x << ";\n";
    return r;
  }
  if (opName == "round") {
    // roundf: half away from zero. t = trunc(x); x - t is exact; step away
    // from zero by one when |x - t| >= 0.5. NaN stays NaN, +-inf stays +-inf,
    // and a zero result keeps x's sign, exactly like roundf.
    const std::string t = ra.allocFloat();
    const std::string fr = ra.allocFloat();
    const std::string afr = ra.allocFloat();
    const std::string unit = ra.allocFloat();
    const std::string one = ra.allocFloat();
    const std::string up = ra.allocFloat();
    const std::string r = ra.allocFloat();
    out << "    cvt.rzi.f32.f32 " << t << ", " << x << ";\n";
    out << "    sub.rn.f32 " << fr << ", " << x << ", " << t << ";\n";
    out << "    abs.f32 " << afr << ", " << fr << ";\n";
    out << "    mov.f32 " << unit << ", " << kOne << ";\n";
    // copysign.f32 d, a, b: d = b with the sign of a
    out << "    copysign.f32 " << one << ", " << x << ", " << unit << ";\n";
    out << "    add.rn.f32 " << up << ", " << t << ", " << one << ";\n";
    emitSelect(out, ra, r, "ge", afr, "0f3F000000", up, t);
    return r;
  }
  if (opName == "softsign") {
    // x / (1 + |x|)
    const std::string ax = ra.allocFloat();
    const std::string d = ra.allocFloat();
    const std::string r = ra.allocFloat();
    out << "    abs.f32 " << ax << ", " << x << ";\n";
    out << "    add.rn.f32 " << d << ", " << kOne << ", " << ax << ";\n";
    out << "    div.rn.f32 " << r << ", " << x << ", " << d << ";\n";
    return r;
  }
  if (opName == "hard_sigmoid") {
    // sd_min(1, sd_max(0, 0.2f * x + 0.5f)); the affine part is one fma in
    // the eager kernel. NaN propagates through both ternaries.
    const std::string t = ra.allocFloat();
    const std::string m = ra.allocFloat();
    const std::string r = ra.allocFloat();
    out << "    fma.rn.f32 " << t << ", " << x << ", " << ptxF32(0.2f) << ", 0f3F000000;\n";
    emitSelect(out, ra, m, "lt", t, kZero, kZero, t);   // 0 > t ? 0 : t
    emitSelect(out, ra, r, "gt", m, kOne, kOne, m);     // 1 < m ? 1 : m
    return r;
  }
  if (opName == "hardtanh") {
    // x < -1 ? -1 : (x > 1 ? 1 : x)
    const std::string t = ra.allocFloat();
    const std::string r = ra.allocFloat();
    emitSelect(out, ra, t, "gt", x, kOne, kOne, x);
    emitSelect(out, ra, r, "lt", x, kMinusOne, kMinusOne, t);
    return r;
  }
  if (opName == "leakyrelu") {
    // x < 0 ? alpha * x : x, alpha = tArg 0 (default 0.01). As a legacy scalar
    // op alpha is input 1 whenever there are two inputs.
    if (slot.wiring.numInputs >= 2)
      return declinePtx(opName, "leakyrelu alpha is a tensor input; the fused kernel binds only input 0");
    const std::string alpha = ptxF32(numT > 0 && tArgs ? tArgs[0] : 0.01);
    const std::string s = ra.allocFloat();
    const std::string r = ra.allocFloat();
    out << "    mul.rn.f32 " << s << ", " << alpha << ", " << x << ";\n";
    emitSelect(out, ra, r, "lt", x, kZero, s, x);
    return r;
  }
  if (jitIsLegacyClipByValueSlot(slot)) {
    // Legacy transform ops.h ClipByValue: params[i] = (float)tArg i, only input
    // 0 is read and there is no lo < hi requirement.
    if (slot.wiring.numInputs != 1)
      return declinePtx(opName, "the legacy ClipByValue transform reads exactly one input");
    if (numT < 2 || !tArgs) return declinePtx(opName, "legacy ClipByValue requires min/max tArgs");
    const std::string lo = ptxF32(tArgs[0]);
    const std::string hi = ptxF32(tArgs[1]);
    const std::string t = ra.allocFloat();
    const std::string r = ra.allocFloat();
    emitSelect(out, ra, t, "lt", x, lo, lo, x);
    emitSelect(out, ra, r, "gt", x, hi, hi, t);
    return r;
  }
  if (jitIsDeclarableClipByValueSlot(slot)) {
    if (slot.wiring.numInputs >= 3)
      return declinePtx(opName, "clip_by_value with tensor bounds: the fused kernel binds only "
                                "the clipped operand");
    if (numT < 2 || !tArgs) return declinePtx(opName, "clip_by_value requires min/max tArgs");
    if (!(tArgs[0] < tArgs[1]))
      return declinePtx(opName, "clip_by_value left bound is not less than right bound");
    // x > hi ? hi : (x < lo ? lo : x)
    const std::string lo = ptxF32(tArgs[0]);
    const std::string hi = ptxF32(tArgs[1]);
    const std::string t = ra.allocFloat();
    const std::string r = ra.allocFloat();
    emitSelect(out, ra, t, "lt", x, lo, lo, x);
    emitSelect(out, ra, r, "gt", x, hi, hi, t);
    return r;
  }
  const bool isScalarOp = opName == "add_scalar" || opName == "sub_scalar" ||
                          opName == "mul_scalar" || opName == "div_scalar" ||
                          opName == "rsub_scalar" || opName == "rdiv_scalar";
  if (isScalarOp) {
    // Eager LegacyScalarOp reads the scalar from input 1 whenever the op has a
    // second input; the fused kernel binds only input 0.
    if (!jitScalarOperandIsTArg(slot))
      return declinePtx(opName, "scalar operand is a tensor input (or missing); the fused kernel "
                                "binds only input 0");
    const std::string imm = ptxF32(tArgs[0]);
    const std::string r = ra.allocFloat();
    if (opName == "add_scalar") {
      out << "    add.rn.f32 " << r << ", " << x << ", " << imm << ";\n";
    } else if (opName == "sub_scalar") {
      out << "    sub.rn.f32 " << r << ", " << x << ", " << imm << ";\n";
    } else if (opName == "mul_scalar") {
      out << "    mul.rn.f32 " << r << ", " << x << ", " << imm << ";\n";
    } else if (opName == "div_scalar") {
      out << "    div.rn.f32 " << r << ", " << x << ", " << imm << ";\n";
    } else if (opName == "rsub_scalar") {
      out << "    sub.rn.f32 " << r << ", " << imm << ", " << x << ";\n";
    } else {  // rdiv_scalar
      out << "    div.rn.f32 " << r << ", " << imm << ", " << x << ";\n";
    }
    return r;
  }
  return declinePtx(opName, "no eager-exact PTX lowering (transcendental ops have only "
                            ".approx PTX instructions; the op runs native / NVRTC)");
}

/**
 * Emit PTX instructions for a comparison op (C semantics, 1.0f / 0.0f).
 */
std::string emitPtxComparisonOp(std::ostringstream& out, PtxRegAlloc& ra,
                                const std::string& opName,
                                const std::string& a,
                                const std::string& b) {
  const char* cmp = nullptr;
  // Exact declared names only. "Equals"/"NotEquals" are DECLARE_SYNs of the
  // eq_scalar/neq_scalar BOOLEAN_OPs (a single reduced condition), not of the
  // per-element equals/not_equals, so they must never select this lowering.
  if (opName == "greater") cmp = "gt";
  else if (opName == "greater_equal") cmp = "ge";
  else if (opName == "less") cmp = "lt";
  else if (opName == "less_equal") cmp = "le";
  else if (opName == "equals") cmp = "eq";
  else if (opName == "not_equals") cmp = "neu";  // NaN != x is true
  else return declinePtx(opName, "no comparison lowering");
  const std::string r = ra.allocFloat();
  emitSelect(out, ra, r, cmp, a, b, kOne, kZero);
  return r;
}

/**
 * Emit PTX instructions for a logical op. Operands are truthy when != 0
 * (C semantics: NaN is truthy).
 */
std::string emitPtxLogicalOp(std::ostringstream& out, PtxRegAlloc& ra,
                             const std::string& opName,
                             const std::string& a,
                             const std::string& b) {
  const std::string r = ra.allocFloat();
  if (opName == "boolean_not") {
    emitSelect(out, ra, r, "eq", a, kZero, kOne, kZero);
    return r;
  }
  const char* combine = nullptr;
  if (opName == "boolean_and") combine = "and";
  else if (opName == "boolean_or") combine = "or";
  else if (opName == "boolean_xor") combine = "xor";
  else return declinePtx(opName, "no logical lowering");
  const std::string pA = ra.allocPred();
  const std::string pB = ra.allocPred();
  const std::string pR = ra.allocPred();
  out << "    setp.neu.f32 " << pA << ", " << a << ", " << kZero << ";\n";
  out << "    setp.neu.f32 " << pB << ", " << b << ", " << kZero << ";\n";
  out << "    " << combine << ".pred " << pR << ", " << pA << ", " << pB << ";\n";
  out << "    selp.f32 " << r << ", " << kOne << ", " << kZero << ", " << pR << ";\n";
  return r;
}

/**
 * Dispatch to the PTX emitter for the op category. "" = not expressible.
 */
std::string emitPtxOpByCategory(std::ostringstream& out, PtxRegAlloc& ra,
                                TritonOpCategory cat, const std::string& opName,
                                const std::string& a,
                                const std::string& b,
                                const std::string& c,
                                const NativeSlot& slot) {
  switch (cat) {
    case TritonOpCategory::BINARY_ELEMENTWISE:
      return emitPtxBinaryOp(out, ra, opName, a, b);
    case TritonOpCategory::UNARY_ELEMENTWISE:
      return emitPtxUnaryOp(out, ra, opName, a, slot);
    case TritonOpCategory::COMPARISON:
      return emitPtxComparisonOp(out, ra, opName, a, b);
    case TritonOpCategory::LOGICAL:
      return emitPtxLogicalOp(out, ra, opName, a, b);
    case TritonOpCategory::TERNARY: {
      // cond != 0 ? t : f (NaN condition is truthy, as in C)
      const std::string r = ra.allocFloat();
      emitSelect(out, ra, r, "neu", a, kZero, b, c);
      return r;
    }
    case TritonOpCategory::CAST:
    case TritonOpCategory::IDENTITY: {
      const std::string r = ra.allocFloat();
      out << "    mov.f32 " << r << ", " << a << ";\n";
      return r;
    }
    default:
      return declinePtx(opName, "category has no PTX lowering");
  }
}

// PTX ISA version compatible with the target SM architecture.
// Mapping sourced from LLVM NVPTX getMinPTXVersionForSM() (2026).
// NOTE: Blackwell numbering is non-monotonic in PTX requirements:
//   sm_110 (11.0 family, Jetson Thor) needs PTX 9.0
//   sm_120/121 (12.x family, RTX 50xx) needs PTX 8.7/8.8
//   sm_100/103 (10.x family, B100/B200/B300) needs PTX 8.6/8.8
// So we switch on the major version first, then the minor.
const char* ptxVersionForSm(int smVersion) {
  const int smMajor = smVersion / 10;
  const int smMinor = smVersion % 10;
  switch (smMajor) {
    case 12:  // Blackwell consumer (RTX 50xx): sm_120->8.7, sm_121->8.8
      return (smMinor >= 1) ? "8.8" : "8.7";
    case 11:  // Jetson Thor: sm_110->9.0
      return "9.0";
    case 10:  // Blackwell datacenter (B100/B200/B300): sm_100/101->8.6, sm_103->8.8
      return (smMinor >= 3) ? "8.8" : "8.6";
    case 9:   // Hopper: sm_90->7.8 (sm_90a needs 8.0 but we emit base sm_90)
      return "7.8";
    case 8:   // Ampere/Ada: sm_80->7.0, sm_86->7.1, sm_87->7.4, sm_88->9.0, sm_89->7.8
      if (smMinor >= 9) return "7.8";
      if (smMinor == 8) return "9.0";  // sm_88 (future arch, per LLVM)
      if (smMinor >= 7) return "7.4";
      if (smMinor >= 6) return "7.1";
      return "7.0";
    case 7:   // Volta/Turing: sm_70->6.0, sm_72->6.1, sm_75->6.3
      if (smMinor >= 5) return "6.3";
      if (smMinor >= 2) return "6.1";
      return "6.0";
    case 6:   // Pascal: sm_60/61/62->5.0
      return "5.0";
    default:  // Maxwell and older: sm_53->4.2, sm_50/52->4.1
      return (smMinor >= 3) ? "4.2" : "4.1";
  }
}

}  // namespace

// ---- Segment fusibility ----

bool PtxGraphBackend::canFuseSegment(NativeSlot* slots, int start, int end) {
  if (!jitCanFuseSegment(slots, start, end)) return false;
  // Admit only segments whose every op has an eager-exact PTX lowering, so an
  // approximate-only op (exp, log, sigmoid, ...) runs native rather than
  // failing the compile of an admitted segment.
  for (int si = start; si <= end; ++si) {
    const auto& slot = slots[si];
    std::ostringstream scratch;
    PtxRegAlloc ra;
    const auto cat = jitOpCategory(slot);
    if (emitPtxOpByCategory(scratch, ra, cat, slot.ident.opName, "fa", "fb", "fc", slot).empty()) {
      DSP_DIAG(JIT,
               "PtxGraphBackend::canFuseSegment: op '%s' at slot %d has no eager-exact PTX "
               "lowering — segment [%d-%d] not admitted",
               slot.ident.opName.c_str(), si, start, end);
      return false;
    }
  }
  return true;
}

// ---- PTX generation ----

std::string PtxGraphBackend::generatePtx(
    NativeSlot* slots, int startSlot, int endSlot,
    const JitSegmentPlan& plan,
    JitCompiledKernel& result) {
  // Shared JIT ABI (JitGraphBackendCommon.h): one .u64 pointer per argMap
  // entry, then n (.s64), rank (.s32), flat (.s32), the innermost-first shape
  // table and one stride table per pointer (each .b8[64] = 8 x s64). The
  // kernel grid-strides over [0, n) with 64-bit indices and addresses every
  // operand through its own strides, so broadcast operands and strided views
  // are handled; every planned output is stored.
  result.argMap.clear();
  jitAppendArgMap(plan, result);
  const int numIn = static_cast<int>(plan.inputBindings.size());
  const int numOut = static_cast<int>(plan.outputSlotIndices.size());
  const int numArgs = numIn + numOut;

  std::ostringstream body;
  PtxRegAlloc ra;
  std::unordered_map<int, std::string> values;  // binding / output slot -> register

  for (int p = 0; p < numIn; ++p) {
    const std::string reg = ra.allocFloat();
    body << "    shl.b64 adr0, off" << p << ", 2;\n";
    body << "    add.s64 adr0, base" << p << ", adr0;\n";
    body << "    ld.global.f32 " << reg << ", [adr0];\n";
    values[plan.inputBindings[p]] = reg;
  }

  for (int si = startSlot; si <= endSlot; si++) {
    auto& slot = slots[si];
    const auto cat = jitOpCategory(slot);
    const int readCount = jitSlotReadCount(slot);
    std::string operands[3] = {kZero, kZero, kZero};
    for (int i = 0; i < readCount && i < 3; ++i) {
      auto it = values.find(slot.wiring.inputSourceIndices[i]);
      if (it == values.end()) {
        DSP_DIAG(COMPILE,
                 "PtxGraphBackend: slot %d ('%s') operand %d (binding %d) is not bound in "
                 "segment [%d-%d]; declining",
                 si, slot.ident.opName.c_str(), i, slot.wiring.inputSourceIndices[i],
                 startSlot, endSlot);
        return "";
      }
      operands[i] = it->second;
    }
    body << "    // slot " << si << ": " << slot.ident.opName << "\n";
    const std::string reg = emitPtxOpByCategory(body, ra, cat, slot.ident.opName, operands[0],
                                                operands[1], operands[2], slot);
    if (reg.empty()) {
      DSP_DIAG(COMPILE,
               "PtxGraphBackend: PTX generation failed at slot %d — no eager-exact lowering "
               "for op '%s' (category %d); backend declines",
               si, slot.ident.opName.c_str(), static_cast<int>(cat));
      return "";
    }
    values[slot.wiring.outputSlotIndices[0]] = reg;
  }

  for (int o = 0; o < numOut; ++o) {
    auto it = values.find(plan.outputSlotIndices[o]);
    if (it == values.end()) {
      DSP_DIAG(COMPILE, "PtxGraphBackend: planned output slot %d has no value; declining",
               plan.outputSlotIndices[o]);
      return "";
    }
    const int j = numIn + o;
    body << "    shl.b64 adr0, off" << j << ", 2;\n";
    body << "    add.s64 adr0, base" << j << ", adr0;\n";
    body << "    st.global.f32 [adr0], " << it->second << ";\n";
  }

  const int smVersion = getSmVersion();
  std::ostringstream ptx;
  ptx << ".version " << ptxVersionForSm(smVersion) << "\n";
  ptx << ".target sm_" << smVersion << "\n";
  ptx << ".address_size 64\n\n";

  ptx << ".visible .entry ptx_fused_kernel(\n";
  for (int j = 0; j < numArgs; ++j) ptx << "    .param .u64 a" << j << ",\n";
  ptx << "    .param .s64 n,\n";
  ptx << "    .param .s32 rank,\n";
  ptx << "    .param .s32 flat,\n";
  ptx << "    .param .align 8 .b8 shape[" << 8 * JIT_MAX_RANK << "]";
  for (int j = 0; j < numArgs; ++j) {
    ptx << ",\n    .param .align 8 .b8 st" << j << "[" << 8 * JIT_MAX_RANK << "]";
  }
  ptx << "\n) {\n";

  ptx << "    .reg .pred ctl<3>;\n";
  ptx << "    .reg .b32 cr<4>;\n";
  ptx << "    .reg .b64 ix<8>;\n";
  ptx << "    .reg .b64 adr<1>;\n";
  ptx << "    .reg .b64 base<" << numArgs << ">;\n";
  ptx << "    .reg .b64 off<" << numArgs << ">;\n";
  ptx << "    .reg .f32 f<" << std::max(1, ra.nextFloat) << ">;\n";
  ptx << "    .reg .pred p<" << std::max(1, ra.nextPred) << ">;\n\n";

  // ix0 = linear index, ix1 = grid stride, ix2 = n
  ptx << "    ld.param.s64 ix2, [n];\n";
  ptx << "    ld.param.s32 cr0, [rank];\n";
  ptx << "    ld.param.s32 cr1, [flat];\n";
  ptx << "    setp.ne.s32 ctl0, cr1, 0;\n";
  for (int j = 0; j < numArgs; ++j) {
    ptx << "    ld.param.u64 base" << j << ", [a" << j << "];\n";
    ptx << "    cvta.to.global.u64 base" << j << ", base" << j << ";\n";
  }
  ptx << "    mov.u32 cr2, %ctaid.x;\n";
  ptx << "    mov.u32 cr3, %ntid.x;\n";
  ptx << "    mul.wide.u32 ix0, cr2, cr3;\n";
  ptx << "    mov.u32 cr2, %tid.x;\n";
  ptx << "    cvt.u64.u32 ix7, cr2;\n";
  ptx << "    add.s64 ix0, ix0, ix7;\n";
  ptx << "    mov.u32 cr2, %nctaid.x;\n";
  ptx << "    mul.wide.u32 ix1, cr3, cr2;\n";
  ptx << "LOOP:\n";
  ptx << "    setp.ge.s64 ctl1, ix0, ix2;\n";
  ptx << "    @ctl1 bra EXIT;\n";
  ptx << "    @ctl0 bra FLAT;\n";
  // Innermost-first decomposition of the linear index over rank dimensions.
  ptx << "    mov.b64 ix3, ix0;\n";
  for (int j = 0; j < numArgs; ++j) ptx << "    mov.b64 off" << j << ", 0;\n";
  for (int k = 0; k < JIT_MAX_RANK; ++k) {
    ptx << "    setp.le.s32 ctl2, cr0, " << k << ";\n";
    ptx << "    @ctl2 bra OFFS;\n";
    ptx << "    ld.param.s64 ix4, [shape+" << 8 * k << "];\n";
    ptx << "    rem.s64 ix5, ix3, ix4;\n";
    ptx << "    div.s64 ix3, ix3, ix4;\n";
    for (int j = 0; j < numArgs; ++j) {
      ptx << "    ld.param.s64 ix6, [st" << j << "+" << 8 * k << "];\n";
      ptx << "    mad.lo.s64 off" << j << ", ix5, ix6, off" << j << ";\n";
    }
  }
  ptx << "    bra OFFS;\n";
  ptx << "FLAT:\n";
  for (int j = 0; j < numArgs; ++j) ptx << "    mov.b64 off" << j << ", ix0;\n";
  ptx << "OFFS:\n";
  ptx << body.str();
  ptx << "    add.s64 ix0, ix0, ix1;\n";
  ptx << "    bra LOOP;\n";
  ptx << "EXIT:\n";
  ptx << "    ret;\n";
  ptx << "}\n";

  result.numArgs = 2 * numArgs + 4;
  return ptx.str();
}

// ---- Compilation ----

bool PtxGraphBackend::compileSegment(GraphSegment& seg, NativeSlot* slots,
                                      NDArray** externalInputs, int numExternalInputs,
                                      NDArray** outputSlots, int totalOutputSlots,
                                      LongType shapeKey,
                                      int totalSlots,
                                      int* requestedOutputSlotIndices,
                                      int numRequestedOutputs) {
  auto decline = [&](const std::string& reason) {
    CompilationAuditEntry entry;
    entry.slotIndex = seg.def.startSlot;
    entry.wasCompiled = false;
    entry.reason = reason;
    lastCompilationAudit_ = {entry};
    DSP_DIAG(COMPILE, "PtxGraphBackend: segment [%d-%d] declined: %s",
             seg.def.startSlot, seg.def.endSlot, reason.c_str());
    return false;
  };

  // Admission precedes cache hits, code generation, and module loading.
  std::string dtypeReason;
  if (!jitValidateFloatTensorBindings(slots, seg.def.startSlot, seg.def.endSlot,
                                     externalInputs, numExternalInputs,
                                     outputSlots, totalOutputSlots, dtypeReason)) {
    return decline(dtypeReason);
  }

  JitSegmentPlan plan;
  std::string planReason;
  if (!jitPlanSegment(slots, seg.def.startSlot, seg.def.endSlot, totalSlots,
                      requestedOutputSlotIndices, numRequestedOutputs, plan, planReason)) {
    return decline(planReason);
  }
  JitCompiledKernel compiled;
  jitAppendArgMap(plan, compiled);
  // Large fused segments can exceed kernel parameter space; the driver would
  // reject the module at load time.
  if (jitKernelParamBytes(compiled.argMap.size()) > JIT_MAX_KERNEL_PARAM_BYTES) {
    return decline("kernel needs " + std::to_string(jitKernelParamBytes(compiled.argMap.size())) +
                   " parameter bytes for " + std::to_string(compiled.argMap.size()) +
                   " tensors; limit is " + std::to_string(JIT_MAX_KERNEL_PARAM_BYTES));
  }
  {
    JitLaunchLayout layout;
    std::string layoutReason;
    if (!jitBuildLaunchLayout(slots, seg.def.startSlot, seg.def.endSlot, compiled.argMap,
                              externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
                              layout, layoutReason)) {
      return decline(layoutReason);
    }
  }

  // ── Device management (mirrors TritonGraphBackend::compileSegment) ─────────
  // Determine the target compile device.  On async precompile threads the
  // CUDA runtime may not have been initialized at all — cudaSetDevice ensures
  // the primary context exists before any driver API calls (cuModuleLoadDataEx).
  int activeDevice = -1;
  cudaGetDevice(&activeDevice);
  int targetDevice = (seg.def.startSlot >= 0) ? slots[seg.def.startSlot].targetDeviceId : -1;
  int compileDevice = (targetDevice >= 0) ? targetDevice : activeDevice;
  cudaSetDevice(compileDevice);

  JitSegmentCacheKey key{seg.def.startSlot, seg.def.endSlot, shapeKey};
  key.deviceId = compileDevice;

  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    auto it = cache_.find(key);
    if (it != cache_.end()) {
      lastCompilationAudit_ = it->second.audit;
      return true;
    }
  }

  std::string ptxSrc = generatePtx(slots, seg.def.startSlot, seg.def.endSlot, plan, compiled);
  if (ptxSrc.empty()) {
    return decline("PTX generation failed (an op has no eager-exact PTX lowering)");
  }

  // Build audit: generation succeeded, so every slot was lowered.
  for (int i = seg.def.startSlot; i <= seg.def.endSlot; i++) {
    CompilationAuditEntry entry;
    entry.slotIndex = i;
    entry.opName = slots[i].ident.opName;
    entry.wasCompiled = true;
    compiled.audit.push_back(entry);
  }

  // Load PTX directly (JIT compilation by CUDA driver)
  compiled.gpuModule = GpuKernelLauncher::loadPtxModule(ptxSrc.c_str(), ptxSrc.size());
  if (!compiled.gpuModule) {
    DSP_DIAG(COMPILE, "PtxGraphBackend: PTX module load failed for segment [%d-%d]",
             seg.def.startSlot, seg.def.endSlot);
    return false;
  }

  compiled.kernelFunction = GpuKernelLauncher::getKernelFunc(compiled.gpuModule, "ptx_fused_kernel");
  if (!compiled.kernelFunction) {
    DSP_DIAG(COMPILE, "PtxGraphBackend: kernel function not found in module");
    GpuKernelLauncher::unloadModule(compiled.gpuModule);
    compiled.gpuModule = nullptr;
    return false;
  }

  lastCompilationAudit_ = compiled.audit;

  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    cache_[key] = std::move(compiled);
  }

  DSP_DIAG(JIT, "PtxGraphBackend: loaded segment [%d-%d] (%zu bytes PTX, shape key %lld)",
            seg.def.startSlot, seg.def.endSlot, ptxSrc.size(), shapeKey);
  return true;
}

// ---- Execution (delegates to shared logic) ----

Status PtxGraphBackend::executeSegment(GraphSegment& seg, NativeSlot* slots,
                                        NDArray** externalInputs, int numExternalInputs,
                                        NDArray** outputSlots, int totalOutputSlots,
                                        void* stream) {
  // The execution device is the currently active CUDA device managed by the
  // caller's LaunchContext.  Include it in the key so we look up the module
  // that was compiled for this device, not a stale entry from device 0.
  int currentDevice = -1;
  cudaGetDevice(&currentDevice);
  JitSegmentCacheKey key{seg.def.startSlot, seg.def.endSlot, seg.def.shapeKeyState.compiledShapeKey};
  key.deviceId = currentDevice;
  return jitExecuteSegment(key, cache_, cacheMtx_, "PtxGraphBackend",
                           slots, externalInputs, numExternalInputs,
                           outputSlots, totalOutputSlots, stream);
}

// ---- Cache invalidation (delegates to shared logic) ----

void PtxGraphBackend::invalidateCache() {
  jitInvalidateCache(cache_, cacheMtx_, lastCompilationAudit_);
}

// ---- Audit ----

std::vector<CompilationAuditEntry> PtxGraphBackend::getLastCompilationAudit() const {
  return lastCompilationAudit_;
}

}  // namespace graph
}  // namespace sd
