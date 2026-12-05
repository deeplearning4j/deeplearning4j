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

#ifndef LIBND4J_GRAPH_REFERENCE_REFERENCELIBMAUTHORITY_H
#define LIBND4J_GRAPH_REFERENCE_REFERENCELIBMAUTHORITY_H

// ADR-0141 W-next: the reference lane's libm-leaf authority. Every
// refLibmUnaryAt/refLibmBinaryAt-dispatched ExprOp (SQRT and EXP_SCALED
// excepted -- SQRT is an exact IEEE primitive handled elsewhere,
// EXP_SCALED is its own independent oracle, see ReferenceArithmetic.h) is
// evaluated through refLibmAuthorityEvaluateUnary/Binary below, which picks
// its exact implementation at COMPILE TIME per artifact (mirroring
// kernelspec::nativeArtifactFoldOrder()'s own #ifdef SD_CUDA pattern,
// KernelTemplates.h):
//   - CPU (neither SD_CUDA nor SD_VULKAN defined): the host loop in
//     ReferenceLibmAuthority.cpp, calling refLibmAuthorityUnaryAt/BinaryAt
//     below directly.
//   - SD_CUDA (also covers ZLUDA, which stays SD_CUDA -- backend-coverage.md):
//     ReferenceLibmAuthorityCuda.cu launches a kernel that calls the exact
//     same refLibmAuthorityUnaryAt/BinaryAt templates on-device (SD_HOST_DEVICE,
//     one switch, no second copy to keep in sync by hand).
//   - SD_VULKAN: ReferenceLibmAuthorityVulkan.cpp evaluates the RAW ExprOp
//     primitive itself for every leaf (including EXP/EXPM1/LOG1P/TRUNC) --
//     never a composed op that merely approximates it. It builds a
//     transient, UNREGISTERED KernelSpec whose entire body is that one
//     ExprOp (TransientElementwiseRow.h) and dispatches it by pointer
//     (kernelspec::EagerIdentity::resolvedRow / SlotDescriptor::resolvedRow,
//     RowDispatch.h/EagerDispatch.h's dispatch-by-row-pointer addendum to
//     ADR-0137/ADR-0139) through VulkanEagerExecutor::executeResolvedRow --
//     the SAME capture/compile/replay lifecycle (VulkanSegmentRecorder::
//     recordOp -> VulkanOpLowerings' real SPIR-V conversion -> a real device
//     dispatch and readback) every other Vulkan op call already uses, never
//     a second, simplified path. The row is never passed through
//     KernelSpecRegistry::add() (which requires a real ops::DeclarableOp for
//     a CANONICAL-identity row), so there is no per-leaf legacy-identity
//     table, no op name, and no clamp/pole domain restriction: this authority
//     is bit-exact with the primitive over its full mathematical domain, not
//     merely inside some other op's no-op window (formerly ADR-0141's "Open
//     item" for EXP/EXPM1/LOG1P specifically -- now closed for every leaf).
//
// `in`/`out`/`a`/`b` are dense, `n`-wide double arrays at `computeType`'s own
// precision (FLOAT32 or DOUBLE only, refRequireLibmCompute's existing
// contract, ReferenceArithmetic.h). This header has no dependency on
// RefValue so the CPU-only, CUDA-only, and Vulkan-only translation units
// that define these two functions do not need to pull in the rest of the
// reference lane.

#include <array/DataType.h>
#include <graph/kernelspec/KernelExpr.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/gammaMathFunc.h>
#include <system/common.h>

#include <cmath>
#include <cstddef>

namespace sd {
namespace kernelspec {
namespace reference {

// The single switch mapping every refLibmUnaryAt/refLibmBinaryAt-dispatched
// unary ExprOp to the native math function that realizes that PRIMITIVE.
// sd::math::sd_* is a thin cast wrapper around the matching p_* for most
// leaves (identical value at FLOAT32/DOUBLE, since T == the eval type here).
// EXP, EXPM1 and LOG1P are the exception: sd_exp/sd_expm1 clamp the argument
// to [-88, 88] and sd_log1p maps the x == -1 pole to p_log(0), but those
// policies are not part of the primitive. The shared graph composes them
// explicitly around the raw leaf (sdExp / sdExpm1 / sdLog1p, KernelExpr.cpp),
// and every compiled lane maps ExprOp::EXP/EXPM1/LOG1P to the raw libm call.
// These three leaves therefore call the raw p_exp / p_expm1 / p_log1p. A
// clamped leaf would make the reference lane's EXP disagree with every other
// lane's EXP for |x| > 88, and would hide a composition that omits the clamp.
// SD_HOST_DEVICE so the CPU authority
// (ReferenceLibmAuthority.cpp) and the CUDA kernel
// (ReferenceLibmAuthorityCuda.cu) share this literal switch instead of
// keeping two copies in sync by hand. ExprOp::TRUNC has no sd_*/p_* wrapper
// (platformmath.h has no p_trunc; native truncates with the bare C
// trunc/truncf, KernelExprMath.cpp's kexprLibdevice table comment) -- using
// double-precision trunc() and casting back is exact for any float/double
// input, so there is no precision policy to match here.
//
// ExprOp::LOG10 / LOG2 are the project's RAW leaves at the evaluation width (ADR-0196: math/LogarithmCompositions.h's
// sd_log10_raw / sd_log2_raw, composeLogarithmInBase over the scalar lane; C99 Annex F specials, no zero policy) --
// what helpers/cpu/audio.cpp and helpers/cuda/audio.cu call, and the sequence every lane composes. Not p_log2 /
// sd_log2 (platformmath.h), which substitute SD_EPSILON for a zero argument: that guard is a row body's own
// composite, never part of the primitive. The oracle's independence for these two leaves is the exhaustive binary32
// sweep against CORE-MATH (ADR-0196 Validation), not a second libm.
SD_HOST_DEVICE SD_INLINE float refRawLog10(float x) { return sd::math::sd_log10_raw(x); }
SD_HOST_DEVICE SD_INLINE double refRawLog10(double x) { return sd::math::sd_log10_raw(x); }
SD_HOST_DEVICE SD_INLINE float refRawLog2(float x) { return sd::math::sd_log2_raw(x); }
SD_HOST_DEVICE SD_INLINE double refRawLog2(double x) { return sd::math::sd_log2_raw(x); }

// ExprOp::LOG is the raw logf / log (KernelExprMath.h: p_log's zero-to-SD_EPSILON guard belongs to the spec body's
// sd_log composite, logEquation, not to the primitive) -- the same libm call p_log<float> / p_log<double> make after
// their substitution, and the call every compiled lane maps ExprOp::LOG to. sd_log here made the reference answer
// log(1e-5) at a zero where every lane answers -inf, hiding a body that wrote log() for native's sd_log (Pow_bp).
SD_HOST_DEVICE SD_INLINE float refRawLog(float x) { return ::logf(x); }
SD_HOST_DEVICE SD_INLINE double refRawLog(double x) { return ::log(x); }

// ExprOp::FAST_EXP_APPROX (KernelExpr.h): CUDA's __expf at float32 on CUDA devices
// (matching FlashAttentionHelper.cu's flashExp<float> and NVRTC/PTX/Triton's FAST_EXP_APPROX);
// exact exp on host/CPU and at float64.
SD_HOST_DEVICE SD_INLINE float refFastExpApprox(float x) {
#if defined(__CUDA_ARCH__)
  return __expf(x);
#else
  return sd::math::p_exp<float>(x);
#endif
}
SD_HOST_DEVICE SD_INLINE double refFastExpApprox(double x) { return sd::math::p_exp<double>(x); }

template <typename T>
SD_HOST_DEVICE SD_INLINE T refLibmAuthorityUnaryAt(ExprOp op, T x) {
  switch (op) {
    case ExprOp::EXP: return sd::math::p_exp<T>(x);
    case ExprOp::FAST_EXP_APPROX: return refFastExpApprox(x);
    case ExprOp::LOG: return refRawLog(x);
    case ExprOp::LOG10: return refRawLog10(x);
    case ExprOp::LOG2: return refRawLog2(x);
    case ExprOp::TANH: return sd::math::sd_tanh<T, T>(x);
    case ExprOp::SIN: return sd::math::sd_sin<T, T>(x);
    case ExprOp::COS: return sd::math::sd_cos<T, T>(x);
    case ExprOp::ERF: return sd::math::sd_erf<T, T>(x);
    case ExprOp::ERFC: return sd::math::sd_erfc<T, T>(x);
    case ExprOp::FLOOR: return sd::math::sd_floor<T, T>(x);
    case ExprOp::CEIL: return sd::math::sd_ceil<T, T>(x);
    case ExprOp::ROUND: return sd::math::sd_round<T, T>(x);
    case ExprOp::RINT: return sd::math::sd_rint<T, T>(x);
    case ExprOp::ASIN: return sd::math::sd_asin<T, T>(x);
    case ExprOp::ACOS: return sd::math::sd_acos<T, T>(x);
    case ExprOp::ATAN: return sd::math::sd_atan<T, T>(x);
    case ExprOp::SINH: return sd::math::sd_sinh<T, T>(x);
    case ExprOp::COSH: return sd::math::sd_cosh<T, T>(x);
    case ExprOp::TAN: return sd::math::sd_tan<T, T>(x);
    case ExprOp::TRUNC: return static_cast<T>(::trunc(static_cast<double>(x)));
    case ExprOp::EXPM1: return sd::math::p_expm1<T>(x);
    case ExprOp::LOG1P: return sd::math::p_log1p<T>(x);
    case ExprOp::ASINH: return sd::math::sd_asinh<T, T>(x);
    case ExprOp::ACOSH: return sd::math::sd_acosh<T, T>(x);
    case ExprOp::ATANH: return sd::math::sd_atanh<T, T>(x);
    // The special functions (lgamma and digamma here; igamma, igammac and polygamma in the binary switch) are
    // native's own scalar implementation (templatemath.h / gammaMathFunc.h, SD_HOST_DEVICE), and that
    // implementation calls exp/log inside it. Native evaluates it on the artifact's device, where those calls
    // resolve to the device math library, so the reference evaluates it here too. A host call rounded the inner
    // exp/log with glibc and parted from CUDA/Vulkan native by one ulp (LEAF_LGAMMA lgamma(0.5) F64; the same
    // root as igamma/igammac below), while LEAF_LOG/LEAF_EXP, already here, agreed.
    case ExprOp::LGAMMA: return sd::math::sd_lgamma<T, T>(x);
    case ExprOp::DIGAMMA: return sd::ops::helpers::diGammaScalar<T>(x);
    default:
#if defined(__CUDA_ARCH__)
      return T(0);
#else
      THROW_EXCEPTION("refLibmAuthorityUnaryAt: not a unary libm ExprOp");
      return T(0);
#endif
  }
}

// Binary analog: POW/ATAN2/FMOD, the same sd::math::sd_* wrapper native's
// own simdOps::Pow / DECLARE_BINARY_MATH_OP_XZ(Atan2, sd_atan2) /
// DECLARE_BINARY_MATH_OP_XZ(FMod?, sd_fmod)-style functor calls (ops.h,
// op_macros_binary.h). sd_pow/sd_atan2/sd_fmod are all thin p_* cast
// wrappers with no extra clamp/pole policy, so this is value-identical to
// the previous p_pow/p_atan2/p_fmod dispatch for every finite input; see
// the report for the one documented, pre-existing exception (integer
// narrowing of an infinite POW result, §5 of the design doc) that no
// leaf-authority choice can change.
template <typename T>
SD_HOST_DEVICE SD_INLINE T refLibmAuthorityBinaryAt(ExprOp op, T a, T b) {
  switch (op) {
    case ExprOp::POW: return sd::math::sd_pow<T, T, T>(a, b);
    case ExprOp::ATAN2: return sd::math::sd_atan2<T, T>(a, b);
    case ExprOp::FMOD: return sd::math::sd_fmod<T, T, T>(a, b);
    // Regularized incomplete gamma P(a, x) / Q(a, x): native's scalar implementation (templatemath.h), evaluated
    // where native evaluates it for the reason LGAMMA above states.
    case ExprOp::IGAMMA: return sd::math::sd_igamma<T, T, T>(a, b);
    case ExprOp::IGAMMAC: return sd::math::sd_igammac<T, T, T>(a, b);
    case ExprOp::POLYGAMMA: return sd::ops::helpers::polyGammaScalar<T>(a, b);
    default:
#if defined(__CUDA_ARCH__)
      return T(0);
#else
      THROW_EXCEPTION("refLibmAuthorityBinaryAt: not a binary libm ExprOp");
      return T(0);
#endif
  }
}

// Batch entry points `refApplyLibmUnary`/`refApplyLibmBinary`
// (ReferenceArithmetic.h) call once per libm ExprOp statement. Defined in
// ReferenceLibmAuthority.cpp; dispatch to the CUDA/Vulkan launcher is an
// implementation detail of that one translation unit (see the file comment
// above).
void refLibmAuthorityEvaluateUnary(ExprOp op, DataType computeType, const double* in, double* out, size_t n);
void refLibmAuthorityEvaluateBinary(ExprOp op, DataType computeType, const double* a, const double* b, double* out,
                                    size_t n);

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_REFERENCE_REFERENCELIBMAUTHORITY_H
