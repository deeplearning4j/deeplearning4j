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
// ADR-0159 Section 3a: the oneDNN VendorPrimitive implementations. Every
// dnnl call below is lifted, unchanged, from the hand-written file or the
// prior (ADR-0155/0157/0158) DerivedDelegationHelper executor it replaces --
// named in each primitive's own comment. No op name, no iArg/tArg decode: a
// primitive reads only kernelspec decode helpers (decodeWindowRegion,
// decodeNormRegion) and ResolvedProgramCall attributes (callInts/callReals/
// callText) or a literal onednnOps.cpp attached via kernelspec::withLiteral.
//

#include "onednnPrimitives.h"

#include <array/DataTypeUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/FrozenConstantBufferRegistry.h>
#include <graph/cpu/CpuIslandSupplier.h>
#include <graph/kernelspec/BatchnormAffineTerms.h>
#include <graph/kernelspec/ConvolutionPadding.h>
#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/MatmulEpilogueBinding.h>
#include <graph/kernelspec/NormRegion.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/OneDnnNumerics.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/TernarySelectRegion.h>
#include <graph/kernelspec/VendorAdmission.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/VendorTensorLayoutSlot.h>
#include <helpers/MKLDNNStream.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/batchnorm_scale.h>
#include <ops/declarable/helpers/lrn.h>
#include <ops/declarable/platform/VendorNativeFixup.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/activation_gradients.h>
#include <ops/declarable/helpers/cpu/SoftmaxNumerics.h>
#include <ops/ops.h>

#ifdef HAVE_MKL_VML
#include <helpers/MklVmlHelper.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <execution/Threads.h>

#include "mkldnnEltwise.h"
#include "mkldnnUtils.h"
#if defined(DNNL_CPU_THREADING_RUNTIME) && DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
#include <dnnl_threadpool.hpp>
#include "OneDnnFastSgemm.h"
#endif

using namespace dnnl;

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuDecodeSpinPoolMaxThreads();
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuWideSpinPoolMaxThreads();
}  // namespace detail
namespace ops {
namespace helpers {
SD_LIB_HIDDEN void fusedUnaryExpRangeF32(const float* x, float* z, LongType start, LongType stop);
SD_LIB_HIDDEN void fusedUnaryPreciseGeluRangeF32(const float* x, float* z, LongType start, LongType stop);
}  // namespace helpers
namespace platforms {

namespace {

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool primHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static __attribute__((target("avx2"))) void primSquareF32Avx2_(const float* x, float* z, LongType s, LongType e) {
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const __m256 v0 = _mm256_loadu_ps(x + i);
    const __m256 v1 = _mm256_loadu_ps(x + i + 8);
    _mm256_storeu_ps(z + i, _mm256_mul_ps(v0, v0));
    _mm256_storeu_ps(z + i + 8, _mm256_mul_ps(v1, v1));
  }
  for (; i + 8 <= e; i += 8) {
    const __m256 v0 = _mm256_loadu_ps(x + i);
    _mm256_storeu_ps(z + i, _mm256_mul_ps(v0, v0));
  }
  for (; i < e; ++i) z[i] = x[i] * x[i];
}
#elif defined(__aarch64__)
static void primSquareF32Neon_(const float* x, float* z, LongType s, LongType e) {
  LongType i = s;
  for (; i + 8 <= e; i += 8) {
    const float32x4_t v0 = vld1q_f32(x + i);
    const float32x4_t v1 = vld1q_f32(x + i + 4);
    vst1q_f32(z + i, vmulq_f32(v0, v0));
    vst1q_f32(z + i + 4, vmulq_f32(v1, v1));
  }
  for (; i + 4 <= e; i += 4) {
    const float32x4_t v0 = vld1q_f32(x + i);
    vst1q_f32(z + i, vmulq_f32(v0, v0));
  }
  for (; i < e; ++i) z[i] = x[i] * x[i];
}
#endif

static bool tryRunFastSquareF32_(NDArray* x, NDArray* z) {
  if (x == nullptr || z == nullptr) return false;
  if (x->dataType() != DataType::FLOAT32 || z->dataType() != DataType::FLOAT32) return false;
  if (x->hasPaddedBuffer() || z->hasPaddedBuffer()) return false;
  if (!shape::isDenseRowMajor(x->shapeInfo()) || !shape::isDenseRowMajor(z->shapeInfo())) return false;
  const LongType n = z->lengthOf();
  if (n <= 0 || x->lengthOf() != n) return false;
  const auto* xPtr = static_cast<const float*>(x->buffer());
  auto* zPtr = static_cast<float*>(z->buffer());
  if (xPtr != zPtr) {
    const auto xs = reinterpret_cast<uintptr_t>(xPtr);
    const auto zs = reinterpret_cast<uintptr_t>(zPtr);
    const uintptr_t bytes = static_cast<uintptr_t>(n) * sizeof(float);
    if (!((xs + bytes <= zs) || (zs + bytes <= xs))) return false;
  }
  auto runRange = [&](LongType s, LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (primHasAvx2_()) {
      primSquareF32Avx2_(xPtr, zPtr, s, e);
      return;
    }
#elif defined(__aarch64__)
    primSquareF32Neon_(xPtr, zPtr, s, e);
    return;
#endif
    PRAGMA_OMP_SIMD
    for (LongType i = s; i < e; ++i) zPtr[i] = xPtr[i] * xPtr[i];
  };
#if defined(__aarch64__)
  constexpr LongType kInlineThreshold = 65536;
#else
  constexpr LongType kInlineThreshold = 16384;
#endif
  if (n <= kInlineThreshold) {
    runRange(0, n);
    return true;
  }
  const LongType envMax =
      std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const LongType physMax = std::min<LongType>(16, envMax);
  using FnT = decltype(runRange);
  struct SpinCtx {
    FnT* fn;
    LongType n;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->n / c->numTasks;
    const LongType rem = c->n % c->numTasks;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (n <= 131072) {
    const int numTasks = static_cast<int>(std::min<LongType>({n, physMax, 8}));
    if (numTasks > 1) {
      SpinCtx ctx{&runRange, n, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return true;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<LongType>(n, physMax));
    if (numTasks > 1) {
      SpinCtx ctx{&runRange, n, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return true;
    }
  }
  auto work = PRAGMA_THREADS_FOR { runRange(start, stop); };
  samediff::Threads::parallel_tad(work, 0, n, 1, std::min<LongType>(n, physMax));
  return true;
}

// 0-ULP bit-exact single-pass FLOAT32 PreciseGELU (tanh-approximation GELU) over the CPU spin pool.
// Avoids oneDNN eltwise_gelu_tanh + geluTanhFixup (which runs oneDNN and then forks OpenMP to
// recompute every negative element ~50% of the tensor via scalar simdOps::PreciseGELU).
static bool tryRunFastPreciseGeluF32_(NDArray* x, NDArray* z) {
  if (x == nullptr || z == nullptr) return false;
  if (x->dataType() != DataType::FLOAT32 || z->dataType() != DataType::FLOAT32) return false;
  if (x->hasPaddedBuffer() || z->hasPaddedBuffer()) return false;
  if (!shape::isDenseRowMajor(x->shapeInfo()) || !shape::isDenseRowMajor(z->shapeInfo())) return false;
  const LongType n = z->lengthOf();
  if (n <= 0 || x->lengthOf() != n) return false;
  const auto* xPtr = static_cast<const float*>(x->buffer());
  auto* zPtr = static_cast<float*>(z->buffer());
  if (xPtr != zPtr) {
    const auto xs = reinterpret_cast<uintptr_t>(xPtr);
    const auto zs = reinterpret_cast<uintptr_t>(zPtr);
    const uintptr_t bytes = static_cast<uintptr_t>(n) * sizeof(float);
    if (!((xs + bytes <= zs) || (zs + bytes <= xs))) return false;
  }
  auto runRange = [&](LongType s, LongType e) {
    sd::ops::helpers::fusedUnaryPreciseGeluRangeF32(xPtr, zPtr, s, e);
  };
  if (n <= 2048) {
    runRange(0, n);
    return true;
  }
  const LongType envMax =
      std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  LongType physMax = std::min<LongType>(16, envMax);
#if defined(__aarch64__)
  static const bool kSmallArmCluster = (std::thread::hardware_concurrency() <= 4);
  if (kSmallArmCluster) physMax = std::min<LongType>(physMax, 4);
#endif
  using FnT = decltype(runRange);
  struct SpinCtx {
    FnT* fn;
    LongType n;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->n / c->numTasks;
    const LongType rem = c->n % c->numTasks;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  const bool useWide = (n >= 16384);
  const int cap = useWide
                      ? static_cast<int>(std::min<LongType>(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads())))
                      : static_cast<int>(std::min<LongType>(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads())));
  const int numTasks = static_cast<int>(std::min<LongType>({n, static_cast<LongType>(cap), std::max<LongType>(2, n / 1536)}));
  if (numTasks > 1) {
    SpinCtx ctx{&runRange, n, numTasks};
    const bool ran = useWide
                         ? sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)
                         : sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx);
    if (ran) return true;
  }
  auto work = PRAGMA_THREADS_FOR { runRange(start, stop); };
  samediff::Threads::parallel_tad(work, 0, n, 1, std::min<LongType>(n, physMax));
  return true;
}

using kernelspec::EpilogueActivation;
using kernelspec::EpilogueAdmission;
using kernelspec::EpilogueClampNaN;
using kernelspec::EpilogueDescriptor;
using kernelspec::ResolvedProgramCall;

// ============================================================================
// Shared: the four central ELEMENTWISE/1 activation attributes, decoded once
// for both the forward (ACTIVATION) and the ELEMENTWISE_BINARY/1
// ACTIVATION_GRADIENT shape.
// The gradient classifier (ADR-0159 G2, ElementwiseBinaryRegion.h's
// activationGradientMapping) publishes the SAME four attributes the forward
// classifier does, since both describe one EpilogueDescriptor.
// ============================================================================

// This file's own decode was already feature-complete (it is what
// kernelspec::decodeOfferedActivation / kernelspec::callAttribute now ARE, verbatim -- the
// MIOpen and ACL copies were the ones missing "clamp_bound_inputs"), so it now forwards to the
// central primitive instead of keeping a second copy of the same body. Kept as local names
// (rather than qualifying every call site below with kernelspec::) since this file calls them
// from many places.
const kernelspec::ProgramAttribute* findAttribute(const ResolvedProgramCall& call, const char* name) {
  return kernelspec::callAttribute(call, name);
}

// The offered ELEMENTWISE/1 activation of `call`, decoded once per call through its DelegationCallState.
const kernelspec::OfferedActivationRegion& offeredActivation(const ResolvedProgramCall& call,
                                                             kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::OfferedActivationRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeOfferedActivationRegion(c); });
}

// Every fact kernelspec::admitEpilogue checks EXCEPT the NaN/tie pick rule:
// RELU and CLAMP's pick-rule mismatch against onednnEpilogueProfile (NaN, the zero
// tie) is never a decline: both run as the vendor op, and the picks are declared on their mappings
// (onednnOps.cpp's oneDnnReluEdges / oneDnnClampEdges and the gradient rows' edges, VendorEdgeFacts.h).
std::string oneDnnEpilogueFactsExceptPickRule(const EpilogueDescriptor& offered, DataType storage) {
  if (!offered.recognised()) return offered.reason;
  const auto& profile = onednnUtils::onednnEpilogueProfile();
  if ((profile.activations & kernelspec::epilogueActivationBit(offered.activation)) == 0)
    return std::string("oneDNN ELEMENTWISE applies no ") + kernelspec::epilogueActivationName(offered.activation) +
           " epilogue";
  if (std::find(profile.storage.begin(), profile.storage.end(), storage) == profile.storage.end())
    return "oneDNN ELEMENTWISE fuses no epilogue for this storage type";
  if (profile.activationParameters != nullptr) {
    const std::string parameters = profile.activationParameters(offered);
    if (!parameters.empty()) return parameters;
  }
  return std::string();
}

// A scalar parameter of a oneDNN eltwise call (a value-baked clamp bound, a POW exponent) as the native op
// uses it: rounded to the operand's storage type, then widened to the float the vendor primitive takes.
static DataType unwidenedStorageType(const ResolvedProgramCall& call, DataType fallback) {
  if (call.widening.active) {
    const auto& orig = kernelspec::callInts(call, "original_storage_type");
    if (!orig.empty()) return static_cast<DataType>(orig[0]);
  }
  return fallback;
}

static float storageRoundedParameter(DataType storage, double value) {
  float rounded = static_cast<float>(value);
  vendorfixup::dispatchFloatStorage(storage, [&](auto tag) {
    using T = decltype(tag);
    rounded = static_cast<float>(static_cast<T>(value));
  });
  return rounded;
}

// oneDNN's eltwise forward/backward and pow kernels run whenever the vendor implements the
// activation: their distance from the native functor (an overflow, a flushed subnormal, a tie)
// is the vendor's accuracy, a parity-test tolerance (NumericsPermission.h), never a decline.
// The clamp family (RELU / CLAMP / LEAKY_RELU: relu, relu6, hardtanh, clipbyvalue, lrelu and their
// gradients) runs as the vendor op: oneDNN picks NaN and the +-0 tie by its own convention, and the
// rows declare those picks (onednnOps.cpp, VendorEdgeFacts.h) instead of overwriting them.

// ============================================================================
// Native fix-ups of the activations whose edges are not yet declared on their rows
// (the vendor-op ruling's C3.. families): the vendor runs, then native recomputes
// every element the vendor is not trusted on, templated on the storage type
// kOnednnActivationTable registers (FLOAT32 / BFLOAT16 / HALF).
// ============================================================================

// The drivers (vendor run + native recompute of every untrusted element, alias-safe) live in
// platform/VendorNativeFixup.h, shared by every host vendor engine.
using vendorfixup::fixupActivation;
using vendorfixup::fixupEdgesAliasSafe;
using vendorfixup::fixupEdgesBinaryAliasSafe;

// oneDNN 3.8.1's jit exp (jit_uni_eltwise_injector exp_compute_vector_fwd, shared by eltwise_elu_bp's
// alpha * exp(s) and eltwise_soft_relu_bp's logistic) evaluates 2 * 2^(n-1) * p(r) with
// n = floor(x * log2(e) + 0.5), building 2^(n-1) directly in the exponent field. Once n - 1 <= -127
// (x < -125.5 / log2(e) = -86.989) that field is 0 and the lane is exactly 0 -- above log(FLT_MIN) =
// -87.337, the only cut it masks explicitly. Native's sd_exp keeps e^x down to its -88 clamp
// (e^-87 = 1.65e-38, e^-88 = 6.05e-39), so an exp-built vendor result is trusted only from x >= -86: a
// unit above the flush and inside native's clamp. onednnOps.cpp's kOneDnnExpFlushTop is the same -86 for the rows that
// declare the flush instead of recomputing it.
constexpr float kOneDnnExpUnflushedFloor = -86.f;

// Whether oneDNN's softmax / log_softmax computes this row in its unflushed range: every element finite, the
// row's spread (min - max, the most negative exponent argument) at or above kOneDnnExpUnflushedFloor, and the
// smallest quotient e^spread / length FLOAT32-normal (oneDNN multiplies exp by 1/sum in f32, sum <= length).
// A row outside it goes to native's own row body.
template <typename T>
bool oneDnnSoftmaxRowTrusted(const T* row, LongType stride, LongType length) {
  if (length <= 0) return true;
  double lo = std::numeric_limits<double>::infinity(), hi = -std::numeric_limits<double>::infinity();
  for (LongType i = 0; i < length; ++i) {
    double v;
    if constexpr (std::is_same<T, double>::value)
      v = row[i * stride];
    else
      v = static_cast<double>(static_cast<float>(row[i * stride]));
    if (!std::isfinite(v)) return false;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const double spread = lo - hi;
  if (spread < static_cast<double>(kOneDnnExpUnflushedFloor)) return false;
  return std::exp(spread) / static_cast<double>(length) >= 2.0 * static_cast<double>(std::numeric_limits<float>::min());
}

// oneDNN's eltwise_soft_relu evaluates softplus as n ln2 + ln(2^-n + e^r), n = round(x / ln2)
// which cancels once n < 0: 1.3% from softplus at x = -10, and 0 for
// x <= -17 where native keeps the e^x tail. From x >= -ln2 / 2 (= -0.3466; n = 0 for x >= -0.34) both
// terms are non-negative and nothing cancels.
constexpr float kOneDnnSoftReluNoCancelFloor = -0.34f;

// Every exp-family trust predicate below is oneDnnTrusted(float(x), lo, hi): trusted iff x >= lo && x < hi on the
// element converted to float, the type the vendor computes in. Both compares are ordered, so a NaN fails every band and
// is recomputed natively. That matters because the vendor does not carry a NaN through its exp: exp_compute_vector_fwd's
// minps/maxps argument clamp replaces it with ln FLT_MAX, so the vendor's exp(NaN) is +inf and its softplus(NaN) is
// ln FLT_MAX = 88.72284 (its logistic(NaN) is inf / inf, NaN again). hi = +inf (kOneDnnTrustedUnbounded) sends +inf itself to native as well. Native is always
// correct, so a band only has to lie inside the region where the vendor's result equals native's within the row's
// declared bound; everything outside it is recomputed.
inline bool oneDnnTrusted(float v, float lo, float hi) { return v >= lo && v < hi; }
constexpr float kOneDnnTrustedUnbounded = std::numeric_limits<float>::infinity();

// ELU (oneDNN row): eltwise_elu evaluates alpha * (exp(x) - 1), whose error relative to |exp(x) - 1| has no
// flat bound as x -> 0. On x <= -1, exp(x) < 1/2 and the declared ONEDNN_ELTWISE EXPM1 figure
// (TranscendentalUlpBounds.h) holds; native's sd_elu (x >= 0 ? x : T(alpha) * expm1(x)) recomputes the rest of
// the negative band, both zeros (exp(-0) - 1 is +0 where native keeps -0), a positive subnormal (the vendor may
// flush it) and NaN. Native multiplies by T(alpha) and the vendor by the float alpha, so a storage that rounds
// alpha recomputes every element.
template <typename T, typename Vendor>
void eluFixup(NDArray& x, NDArray& z, double alpha, Vendor vendor) {
  const T alphaT = static_cast<T>(alpha);
  const bool alphaTrusted = static_cast<float>(alphaT) == static_cast<float>(alpha);
  fixupEdgesAliasSafe<T>(
      x, z,
      [alphaTrusted](T v) {
        const float f = static_cast<float>(v);
        return alphaTrusted && (f >= std::numeric_limits<float>::min() || f <= -1.f);
      },
      [alphaT](T v) -> T { return sd::math::sd_elu<T, T>(v, alphaT); }, vendor);
}

// SOFTPLUS (oneDNN row eltwise_soft_relu at alpha = +1): trusted on [kOneDnnSoftReluNoCancelFloor, 88] -- no
// cancellation, inside sd_exp's clamp; native's simdOps::SoftPlus (max(0, x) + sd_log1p(sd_exp(-|x|)), through
// the shared native table) recomputes the cancelling negative band, above 88, and NaN / infinities.
template <typename T, typename Vendor>
void softplusFixup(const EpilogueDescriptor& offered, NDArray& x, NDArray& z, Vendor vendor) {
  fixupActivation<T>(
      offered, x, z,
      [](T v) {
        const float f = static_cast<float>(v);
        return f >= kOneDnnSoftReluNoCancelFloor && f <= 88.f;
      },
      vendor);
}

// LOG_SIGMOID (oneDNN row): the same eltwise_soft_relu at alpha = -1, log_sigmoid(x) = -soft_relu(-x). Its argument
// -x cancels as SOFTPLUS's does when -x < 0, i.e. on x > 0, and for -x > ln FLT_MAX it returns x itself, where
// native's -log1p(sd_exp(-x)) (simdOps::LogSigmoid, in the aggregate type with one storage rounding) saturates at
// -log1p(e^88) = -88 for every x <= -88. A NaN x becomes the clamp bound. Trusted on [-88, 0] (both zeros; the band's
// open end is the least positive subnormal), where -x is a non-negative argument under native's clamp, recomputed
// natively everywhere else.
template <typename T, typename Vendor>
void logSigmoidFixup(NDArray& x, NDArray& z, Vendor vendor) {
  fixupEdgesAliasSafe<T>(
      x, z,
      [](T v) {
        return oneDnnTrusted(static_cast<float>(v), -88.f, std::numeric_limits<float>::denorm_min());
      },
      [](T v) -> T { return simdOps::LogSigmoid<T>::op(v, nullptr); }, vendor);
}

// sigmoid_bp (oneDNN row): eltwise_logistic's backward from x is d * (1 - d) (logistic_compute_vector_bwd), d the
// logistic forward (logistic_compute_vector_fwd: e = exp(-|x|) with the injector's exp, d = e / (e + 1) on x < 0
// and 1 - d on x >= 0), times dLdz. On x >= 0, d is 1 - e / (e + 1) rounded to float, so 1 - d recovers e / (e + 1) only
// to that rounding's absolute error, up to 2^-25: the relative error of d * (1 - d) grows as e^x, and once d rounds
// to 1 (x above 25 ln 2 = 17.33) the vendor returns a signed zero (NaN for an infinite dLdz) where native's
// dLdz / (2 + e^x + e^-x) (activation_gradient::sigmoid) is a normal number. Both zeros give d = 1/2 exactly but are
// left to native with the rest of x >= 0. On x < 0, d = e / (e + 1) is direct, 1 - d lies in (1/2, 1) and nothing
// cancels; below kOneDnnExpUnflushedFloor d is +0 and the product a signed zero where native divides by the clamped
// e^88. Trusted on [floor, 0) with dLdz usable.
template <typename T, typename Vendor>
void sigmoidBpFixup(NDArray& x, NDArray& dLdz, NDArray& dLdx, Vendor vendor) {
  fixupEdgesBinaryAliasSafe<T>(
      x, dLdz, dLdx,
      [](T xt, T yt) {
        return oneDnnTrusted(static_cast<float>(xt), kOneDnnExpUnflushedFloor, 0.f) &&
               vendorfixup::vendorScalarUsable(static_cast<float>(yt));
      },
      [](T xt, T yt) -> T { return sd::ops::helpers::activation_gradient::sigmoid<T>(xt, yt); }, vendor);
}

// silu_bp and fused_gelu_bp (oneDNN rows SILU and GELU_SIGMOID backward): eltwise_swish's backward
// (swish_compute_vector_bwd) evaluates R = x * k, Q = logistic(R) and Q * (1 + T) with T = R * (1 - Q) (fused as
// R - R * Q from AVX2 on), times dLdz. Three regions differ from native beyond the vendor's rounding:
//  - R below kOneDnnExpUnflushedFloor: Q is +0 and the result a signed zero (NaN for an infinite dLdz) where native's
//    derivative is a normal number (k = 1, R = -87: -1.4154e-36).
//  - R >= 0: Q = 1 - e / (e + 1) is rounded to float, so 1 - Q, and with it T, carries an absolute error of up to
//    R * 2^-25 against a true R * (1 - Q) that decays as R e^-R: several ulp near R = 16 (about 8.6 at R = 16.6),
//    and past R = 25 ln 2 = 17.33 Q is 1, T is 0 and the vendor returns dLdz where native's s + R / (2 + e^R + e^-R)
//    is 1 + R e^-R.
//  - R in [-2.5, -0.75): 1 + T cancels. T = -1 at R* = -1.2785, the derivative's own zero, and the condition number
//    |T| / |1 + T| of that sum passes 2 on [-2.21, -0.93] and is unbounded at R*, so the vendor's relative error is
//    unbounded there. Outside the band it is at most 1.76 (R = -2.5) and tends to 1 toward the floor and toward 0.
// Trusted where R = float(x) * k is in [floor, -2.5) or [-0.75, 0) and dLdz is usable. Native: silu_bp rounds
// activation_gradient::siluDerivative to T and multiplies by dLdz in T (generic/nn/llm_ops.cpp); fused_gelu_bp is
// activation_gradient::fastGelu in the aggregate type, rounded once (helpers/cpu/fused_llm_ops.cpp).
template <typename T, typename Vendor>
void swishBpFixup(NDArray& x, NDArray& dLdz, NDArray& dLdx, float vendorK, bool gelu, Vendor vendor) {
  using Acc = typename simdOps::AggregateType<T>::type;
  fixupEdgesBinaryAliasSafe<T>(
      x, dLdz, dLdx,
      [vendorK](T xt, T yt) {
        const float r = static_cast<float>(xt) * vendorK;
        return (oneDnnTrusted(r, kOneDnnExpUnflushedFloor, -2.5f) || oneDnnTrusted(r, -0.75f, 0.f)) &&
               vendorfixup::vendorScalarUsable(static_cast<float>(yt));
      },
      [gelu](T xt, T yt) -> T {
        if (gelu)
          return static_cast<T>(
              sd::ops::helpers::activation_gradient::fastGelu<Acc>(static_cast<Acc>(xt), static_cast<Acc>(yt)));
        const T derivative =
            static_cast<T>(sd::ops::helpers::activation_gradient::siluDerivative<Acc>(static_cast<Acc>(xt)));
        return static_cast<T>(yt * derivative);
      },
      vendor);
}

// MISH (oneDNN row): eltwise_mish (mish_compute_vector_fwd) evaluates x * ((e + 1)^2 - 1) / ((e + 1)^2 + 1) with
// e = exp(min(x, ln FLT_MAX / 2)). On x < 0, e < 1 and (e + 1)^2 - 1 subtracts 1 from a float near 1, keeping only
// the square's absolute precision 2^-24 against a true value 2e + e^2: the relative error grows as 1 / e (x = -10:
// about 5.5e3 ulp), and below kOneDnnExpUnflushedFloor e is +0 and the result -0 where native's
// x * tanh(softplus(x)) (simdOps::Mish, ops.h) is a nonzero product. On x >= 0, e >= 1, the square is at least 4 and
// subtracting 1 at most scales its rounding by 4/3; above ln FLT_MAX / 2 the ratio rounds to 1 and the result is x,
// as native's is. Trusted on [0, +inf) (both zeros).
template <typename T, typename Vendor>
void mishFixup(NDArray& x, NDArray& z, Vendor vendor) {
  fixupEdgesAliasSafe<T>(
      x, z, [](T v) { return oneDnnTrusted(static_cast<float>(v), 0.f, kOneDnnTrustedUnbounded); },
      [](T v) -> T { return simdOps::Mish<T>::op(v, nullptr); }, vendor);
}

// GELU_TANH (oneDNN row): eltwise_gelu_tanh (gelu_tanh_compute_vector_fwd) evaluates
// 0.5 * x * (1 + tanh(G)), G = sqrt(2 / pi) * x * (1 + 0.044715 * x^2), with the injector's tanh
// (tanh_compute_vector_fwd: a degree-6 polynomial per half binade, x below 0x1.bb67aep-12 returned as x, +-1 above
// 0x1.205966p3, and a NaN argument returned as +-1 because both saturation compares are ordered). Native
// simdOps::PreciseGELU (ops.h) is the same tanh form, (x / 2) * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3))),
// each step rounded to T. On x < 0, G < 0 and 1 + tanh(G) cancels: its condition number |t| / (1 + t) passes 2 once
// G < atanh(-2/3) = -0.8047 (x below -0.97) and grows as e^(2|G|), so the vendor polynomial's ulp of tanh becomes
// hundreds of ulp of the result (x = -3: G = -3.357, t = -0.99758, condition number 411). On x >= 0, 1 + tanh(G) lies in [1, 2], nothing cancels,
// and once tanh saturates the result is x on both sides. Trusted on [0, +inf) (both zeros), recomputed natively
// everywhere else, NaN included.
template <typename T, typename Vendor>
void geluTanhFixup(NDArray& x, NDArray& z, Vendor vendor) {
  if constexpr (std::is_same<T, float>::value) {
    if (tryRunFastPreciseGeluF32_(&x, &z)) return;
  }
  fixupEdgesAliasSafe<T>(
      x, z, [](T v) { return oneDnnTrusted(static_cast<float>(v), 0.f, kOneDnnTrustedUnbounded); },
      [](T v) -> T { return simdOps::PreciseGELU<T>::op(v, nullptr); }, vendor);
}

// TANH (eltwise_tanh). The injector returns x below |x| = 4.2286e-4, +-1 above 9.0109, a degree-6 polynomial between,
// and +-1 for NaN; no ULP bound against native is declared for it (TranscendentalUlpBounds.h has none, by ruling),
// so only cells where both sides are provably equal are trusted. For |x| >= 10 native tanhf is 1 - 4.1e-9, which
// rounds to +-1 in float and in every 16-bit storage type, and the injector clamps to +-1: trusted there, both
// infinities included. Everything else, NaN and the tiny-|x| identity band (native tanhf can round x - x^3/3 below
// x near 4.2e-4), is recomputed natively.
constexpr float kOneDnnTanhSaturated = 10.f;

template <typename T, typename Vendor>
void tanhFixup(NDArray& x, NDArray& z, Vendor vendor) {
  fixupEdgesAliasSafe<T>(
      x, z, [](T v) { return std::fabs(static_cast<float>(v)) >= kOneDnnTanhSaturated; },
      [](T v) -> T { return simdOps::Tanh<T>::op(v, nullptr); }, vendor);
}

// tanh_bp: the vendor's dLdz * (1 - t^2) cancels wherever |t| approaches 1. Native (legacy_helper.cpp tanhDerivative_)
// is y * (1 - th * th) in T with th = sd_tanh<T, T>(x). Both sides give dLdz * 0, the signed zero of dLdz, only where
// t is exactly +-1 on both sides, i.e. |x| >= kOneDnnTanhSaturated, with dLdz usable. Everything else is native.
template <typename T, typename Vendor>
void tanhBpFixup(NDArray& x, NDArray& dLdz, NDArray& dLdx, Vendor vendor) {
  fixupEdgesBinaryAliasSafe<T>(
      x, dLdz, dLdx,
      [](T xt, T yt) {
        return std::fabs(static_cast<float>(xt)) >= kOneDnnTanhSaturated &&
               vendorfixup::vendorScalarUsable(static_cast<float>(yt));
      },
      [](T xt, T yt) -> T {
        const T th = sd::math::sd_tanh<T, T>(xt);
        return yt * (static_cast<T>(1.0f) - th * th);
      },
      vendor);
}

// ============================================================================
// Eltwise primitive: ELEMENTWISE/1 (activation), UNARY_MATH, and
// ELEMENTWISE_BINARY/1 ACTIVATION_GRADIENT. Distinguishes the three shapes by
// operand count (1 in -> forward; 2 in -> gradient) and, for forward, by the
// "onednn_shape" literal onednnOps.cpp attaches ("activation" | "unary_math").
// ============================================================================

// Built eltwise primitives (descriptors only, never a buffer), reused through
// DelegationArtifactCache by call fingerprint -- the SAME dnnl calls
// onednnUtils::eltwiseFwdMKLDNN still makes, verbatim, for the remaining
// per-op legacy PLATFORM_IMPL files that call it directly (pow.cpp, clip.cpp;
// mkldnnEltwise.h's DEFINE_MKLDNN_ELTWISE_FWD macro, a separate code path
// this file never touches), lifted here so a KernelSpec-dispatched row's
// memory::desc/primitive_desc/primitive build only once per (shape, alg,
// alpha, beta) -- all already part of call.fingerprint (RowDispatch.cpp's
// descriptorKey covers operand shape/stride/type, attributeKey covers the
// onednn_alg/onednn_alpha/onednn_beta literals and the decoded epilogue's own
// attributes) -- rather than on every run(). eltwiseBpMKLDNN and
// DEFINE_MKLDNN_ELTWISE_BP's backward counterpart are gone: their only
// callers (elu.cpp, hardsigmoid.cpp) were deleted once the rows below covered
// every dtype and direction those hand files served.
struct EltwiseForwardArtifact {
  dnnl::memory::desc xUser, zUser;
  dnnl::eltwise_forward::primitive_desc pd;
  dnnl::eltwise_forward primitive;
  dnnl::memory xMem, zMem;
  bool directLayout = false;
};

struct EltwiseBackwardArtifact {
  dnnl::memory::desc xUser, gradOUser, gradIUser;
  dnnl::eltwise_forward::primitive_desc forwardPd;  // hint only, never executed
  dnnl::eltwise_backward::primitive_desc pd;
  dnnl::eltwise_backward primitive;
};

EltwiseForwardArtifact buildEltwiseForward(NDArray* x, NDArray* z, dnnl::algorithm alg, float alpha, float beta) {
  EltwiseForwardArtifact built;
  const dnnl::memory::dims shape = *x->getShapeAsFlatVector();
  built.xUser = dnnl::memory::desc(shape, onednnUtils::storageType(x->dataType()), onednnUtils::getFormat(*x));
  onednnUtils::setBlockStrides(*x, built.xUser);
  built.zUser = dnnl::memory::desc(shape, onednnUtils::storageType(z->dataType()), onednnUtils::getFormat(*z));
  onednnUtils::setBlockStrides(*z, built.zUser);
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::primitive_attr attr = kernelspec::oneDnnStrictAttr();
  // Every oneDNN 3.8.1 eltwise forward implementation requires dst_md == src_md (ref_eltwise.hpp:64,
  // x64/jit_uni_eltwise.cpp:312, jit_uni_eltwise_int.cpp:461): the primitive writes its result in x's own layout.
  // A z laid out differently (the UNARY_MATH row takes any strided view, e.g. a transposed x into a packed z)
  // receives it through runEltwiseForward's reorder (pd.dst_desc() != z's desc). For a z in x's layout the two
  // descs are equal and nothing is reordered.
  dnnl::memory::desc primitiveDst(shape, onednnUtils::storageType(z->dataType()), onednnUtils::getFormat(*x));
  onednnUtils::setBlockStrides(*x, primitiveDst);
  // OneDNN 3.x API: primitive_desc(engine, prop_kind, algorithm, src_md, dst_md, alpha, beta, attr).
  built.pd = dnnl::eltwise_forward::primitive_desc(engine, dnnl::prop_kind::forward_inference, alg, built.xUser,
                                                   primitiveDst, alpha, beta, attr);
  built.primitive = dnnl::eltwise_forward(built.pd);
  built.directLayout = (built.pd.src_desc() == built.xUser) && (built.pd.dst_desc() == built.zUser);
  if (built.directLayout) {
    built.xMem = dnnl::memory(built.xUser, engine, DNNL_MEMORY_NONE);
    built.zMem = dnnl::memory(built.zUser, engine, DNNL_MEMORY_NONE);
  }
  return built;
}

// Gradual underflow on the calling thread too (the SEQ runtime runs the primitive here; under THREADPOOL every
// share also takes it in mkldnnUtils.cpp's runShare): an eltwise kernel's subnormal handling is native's.
void runEltwiseForward(EltwiseForwardArtifact& artifact, NDArray* x, NDArray* z) {
  const graph::CpuIslandNativeMathScope nativeMath;
  const onednnUtils::ElementwiseTeamScope team(x->lengthOf());
  dnnl::stream& stream = onednnUtils::threadStream();
  if (artifact.directLayout) {
    artifact.xMem.set_data_handle(x->buffer());
    artifact.zMem.set_data_handle(z->buffer());
    const dnnl_exec_arg_t execArgs[2] = {
        {DNNL_ARG_SRC, artifact.xMem.get()},
        {DNNL_ARG_DST, artifact.zMem.get()},
    };
    const dnnl_status_t st = dnnl_primitive_execute(artifact.primitive.get(), stream.get(), 2, execArgs);
    if (st != dnnl_success) throw dnnl::error(st, "could not execute a primitive");
    stream.wait();
    return;
  }
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  std::unordered_map<int, dnnl::memory> args;
  onednnUtils::loadDataToMklStream(*x, engine, stream, artifact.xUser, artifact.pd.src_desc(), args[DNNL_ARG_SRC]);
  auto zMem =
      onednnUtils::loadDataToMklStream(*z, engine, stream, artifact.zUser, artifact.pd.dst_desc(), args[DNNL_ARG_DST]);
  artifact.primitive.execute(stream, args);
  if (artifact.pd.dst_desc() != zMem.get_desc())
    dnnl::reorder(args[DNNL_ARG_DST], zMem, kernelspec::oneDnnStrictAttr()).execute(stream, args[DNNL_ARG_DST], zMem);
  stream.wait();
}

EltwiseBackwardArtifact buildEltwiseBackward(NDArray* x, NDArray* gradO, NDArray* gradI, dnnl::algorithm alg,
                                             float alpha, float beta) {
  EltwiseBackwardArtifact built;
  const dnnl::memory::dims shape = *x->getShapeAsFlatVector();
  built.xUser = dnnl::memory::desc(shape, onednnUtils::storageType(x->dataType()), onednnUtils::getFormat(*x));
  onednnUtils::setBlockStrides(*x, built.xUser);
  built.gradOUser =
      dnnl::memory::desc(shape, onednnUtils::storageType(gradO->dataType()), onednnUtils::getFormat(*gradO));
  onednnUtils::setBlockStrides(*gradO, built.gradOUser);
  built.gradIUser =
      dnnl::memory::desc(shape, onednnUtils::storageType(gradI->dataType()), onednnUtils::getFormat(*gradI));
  onednnUtils::setBlockStrides(*gradI, built.gradIUser);
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  // Forward hint (OneDNN 3.x): primitive_desc(engine, prop_kind, algorithm, src_md, dst_md, alpha, beta). x's own
  // user desc doubles as both src and dst, exactly as the now-deleted eltwiseBpMKLDNN's own x_mkl_md reused for
  // this hint's dst -- the hint's dst is never executed, only consulted by the backward primitive_desc for
  // shape/format metadata.
  built.forwardPd = dnnl::eltwise_forward::primitive_desc(engine, dnnl::prop_kind::forward_training, alg,
                                                          built.xUser, built.xUser, alpha, beta,
                                                          kernelspec::oneDnnStrictAttr());
  // Backward (OneDNN 3.x): primitive_desc(engine, algorithm, diff_src_md, diff_dst_md, data_md, alpha, beta, hint,
  // attr).
  built.pd = dnnl::eltwise_backward::primitive_desc(engine, alg, built.gradIUser, built.gradOUser, built.xUser, alpha,
                                                    beta, built.forwardPd, kernelspec::oneDnnStrictAttr());
  built.primitive = dnnl::eltwise_backward(built.pd);
  return built;
}

// Gradual underflow on the calling thread, as runEltwiseForward: a share oneDNN runs here rather than on the pool
// (a SEQ runtime, or one thread) otherwise inherits whatever FTZ/DAZ state the caller carried, and the declared
// gradient edges (onednnOps.cpp) state the vendor under native's own subnormal handling.
void runEltwiseBackward(EltwiseBackwardArtifact& artifact, NDArray* x, NDArray* gradO, NDArray* gradI) {
  const graph::CpuIslandNativeMathScope nativeMath;
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::stream& stream = onednnUtils::threadStream();
  std::unordered_map<int, dnnl::memory> args;
  onednnUtils::loadDataToMklStream(*x, engine, stream, artifact.xUser, artifact.pd.src_desc(), args[DNNL_ARG_SRC]);
  onednnUtils::loadDataToMklStream(*gradO, engine, stream, artifact.gradOUser, artifact.pd.diff_dst_desc(),
                                   args[DNNL_ARG_DIFF_DST]);
  auto gradIMem = onednnUtils::loadDataToMklStream(*gradI, engine, stream, artifact.gradIUser,
                                                   artifact.pd.diff_src_desc(), args[DNNL_ARG_DIFF_SRC]);
  artifact.primitive.execute(stream, args);
  if (artifact.pd.diff_src_desc() != gradIMem.get_desc())
    dnnl::reorder(args[DNNL_ARG_DIFF_SRC], gradIMem, kernelspec::oneDnnStrictAttr())
        .execute(stream, args[DNNL_ARG_DIFF_SRC], gradIMem);
  stream.wait();
}

// Integer-exponent POW via repeated multiplication (square steps=1, cube steps=2):
// generalizes the deleted eltwise_misc.cpp cube hand file's own ONE
// jit_uni_binary_t primitive -- dst = binary_mul(x, x), then (steps - 1) binary_mul post-ops each
// multiplying by x again -- to any kernelspec::integerPowMultiplySteps step count (RowDispatch.h).
// That file's own extensive comment (preserved there, now above a central row instead of a hand
// PLATFORM_IMPL) explains why this must be ONE dnnl::binary primitive with post-ops, never an
// eltwise_square/eltwise_pow primitive chained with a separate binary_mul: the x64 JIT eltwise
// kernel's pd_t::init rejects any non-default attr outright (falls back to a scalar reference
// loop), while the JIT binary kernel explicitly allows post-ops.
struct IntegerPowMultiplyArtifact {
  dnnl::memory::desc xMd, zMd;
  dnnl::binary::primitive_desc pd;
  dnnl::binary primitive;
  dnnl::memory xMem, zMem;
  int steps = 1;
};

IntegerPowMultiplyArtifact buildIntegerPowMultiply(NDArray* x, NDArray* z, int steps) {
  IntegerPowMultiplyArtifact built;
  built.steps = steps;
  const dnnl::memory::dims shape = *x->getShapeAsFlatVector();
  built.xMd = dnnl::memory::desc(shape, onednnUtils::storageType(x->dataType()), onednnUtils::getFormat(*x));
  onednnUtils::setBlockStrides(*x, built.xMd);
  built.zMd = dnnl::memory::desc(shape, onednnUtils::storageType(z->dataType()), onednnUtils::getFormat(*z));
  onednnUtils::setBlockStrides(*z, built.zMd);
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::primitive_attr attr = kernelspec::oneDnnStrictAttr();
  if (steps > 1) {
    dnnl::post_ops po;
    for (int i = 1; i < steps; ++i) po.append_binary(dnnl::algorithm::binary_mul, built.xMd);
    attr.set_post_ops(po);
  }
  built.pd = dnnl::binary::primitive_desc(engine, dnnl::algorithm::binary_mul, built.xMd, built.xMd, built.zMd, attr);
  built.primitive = dnnl::binary(built.pd);
  built.xMem = dnnl::memory(built.xMd, engine, DNNL_MEMORY_NONE);
  built.zMem = dnnl::memory(built.zMd, engine, DNNL_MEMORY_NONE);
  return built;
}

void runIntegerPowMultiply(IntegerPowMultiplyArtifact& artifact, NDArray* x, NDArray* z) {
  const onednnUtils::ElementwiseTeamScope team(x->lengthOf());
  dnnl::stream& stream = onednnUtils::threadStream();
  // No loadDataToMklStream reorder negotiation: binary_mul accepts the arrays' own strided
  // layout directly (the deleted cube hand file's own approach -- binary primitives, unlike
  // eltwise_forward, never request format_tag::any).
  artifact.xMem.set_data_handle(x->buffer());
  artifact.zMem.set_data_handle(z->buffer());
  const int nArgs = 2 + artifact.steps;
  dnnl_exec_arg_t stackArgs[16];
  std::vector<dnnl_exec_arg_t> heapArgs;
  dnnl_exec_arg_t* execArgs = stackArgs;
  if (nArgs > 16) {
    heapArgs.resize(static_cast<size_t>(nArgs));
    execArgs = heapArgs.data();
  }
  execArgs[0] = {DNNL_ARG_SRC_0, artifact.xMem.get()};
  execArgs[1] = {DNNL_ARG_SRC_1, artifact.xMem.get()};
  execArgs[2] = {DNNL_ARG_DST, artifact.zMem.get()};
  for (int i = 1; i < artifact.steps; ++i) {
    execArgs[2 + i] = {DNNL_ARG_ATTR_MULTIPLE_POST_OP(i - 1) | DNNL_ARG_SRC_1, artifact.xMem.get()};
  }
  const dnnl_status_t st = dnnl_primitive_execute(artifact.primitive.get(), stream.get(), nArgs, execArgs);
  if (st != dnnl_success) throw dnnl::error(st, "could not execute a primitive");
  stream.wait();
}

// The ELEMENTWISE/1 activation forward over x into z (z may be x itself): the vendor eltwise, then, for an
// activation whose edges are not yet declared on its mapping (VendorEdgeFacts.h), the native fix-up of every element
// outside the activation's trusted band. RELU, CLAMP, LEAKY_RELU, HARD_SIGMOID, SIGMOID, EXP and SILU / GELU_SIGMOID /
// SWISH run as the vendor op alone: their edges are declared (onednnOps.cpp's oneDnnActivationEdges, and the
// NATIVE_OUTPUT / PRE_ACTIVATION forms on a matmul region). Shared by OneDnnEltwisePrimitive's standalone rows and
// OneDnnMatmulPrimitive's unfused region activation, so both apply the same handling.
template <typename Vendor>
void runActivationForward(const EpilogueDescriptor& offered, NDArray* x, NDArray* z, Vendor vendor) {
  switch (offered.activation) {
    case EpilogueActivation::ELU:
      vendorfixup::dispatchFloatStorage(x->dataType(), [&](auto tag) {
        using T = decltype(tag);
        eluFixup<T>(*x, *z, offered.activationAlpha, vendor);
      });
      break;
    case EpilogueActivation::SOFTPLUS:
      vendorfixup::dispatchFloatStorage(x->dataType(), [&](auto tag) {
        using T = decltype(tag);
        softplusFixup<T>(offered, *x, *z, vendor);
      });
      break;
    case EpilogueActivation::LOG_SIGMOID:
      vendorfixup::dispatchFloatStorage(x->dataType(), [&](auto tag) {
        using T = decltype(tag);
        logSigmoidFixup<T>(*x, *z, vendor);
      });
      break;
    case EpilogueActivation::MISH:
      vendorfixup::dispatchFloatStorage(x->dataType(), [&](auto tag) {
        using T = decltype(tag);
        mishFixup<T>(*x, *z, vendor);
      });
      break;
    case EpilogueActivation::GELU_TANH:
      vendorfixup::dispatchFloatStorage(x->dataType(), [&](auto tag) {
        using T = decltype(tag);
        geluTanhFixup<T>(*x, *z, vendor);
      });
      break;
    case EpilogueActivation::TANH:
      vendorfixup::dispatchFloatStorage(x->dataType(), [&](auto tag) {
        using T = decltype(tag);
        tanhFixup<T>(*x, *z, vendor);
      });
      break;
    default:
      vendor();
      break;
  }
}

class OneDnnEltwisePrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDNN eltwise"; }

  // ELEMENTWISE_BINARY/1 (POW body, activation gradients) discriminates on "elementwise_body";
  // ELEMENTWISE/1 routes on the row's "onednn_shape" literal, and the UNARY_MATH shapes then read
  // their own per-row literals (onednnOps.cpp's unaryRow / integerPowRow).
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping& mapping) const override {
    if (mapping.semantic == "ELEMENTWISE_BINARY/1") return {"elementwise_body"};
    std::vector<const char*> reads = {"onednn_shape"};
    for (const auto& projection : mapping.attributes) {
      if (projection.target != "onednn_shape" || !projection.source.empty()) continue;
      if (projection.literal.text == "unary_math") {
        reads.insert(reads.end(), {"onednn_alg", "onednn_alpha", "onednn_beta"});
      } else if (projection.literal.text == "unary_math_multiply") {
        reads.push_back("pow_multiply_steps");
      }
    }
    return reads;
  }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    if (outputs.size() != 1) return "oneDNN eltwise needs exactly one result";
    if (inputs.size() == 1) {
      NDArray* x = inputs[0];
      NDArray* z = outputs[0];
      if (x->rankOf() > DNNL_MAX_NDIMS) return "oneDNN eltwise takes rank <= DNNL_MAX_NDIMS (12)";
      const std::string operands = onednnUtils::operandRejection("ONEDNN ELTWISE", kernelspec::OneDnnTypeCheck::DATA_TYPE, {x, z});
      if (!operands.empty()) return operands;
      if (x->dataType() != z->dataType()) return "oneDNN ELEMENTWISE/1 needs matching input/output storage";
      const std::string& shape = kernelspec::callText(call, "onednn_shape");
      // UNARY_MATH -- the single-algorithm rows (square/sqrt/abs/neg/round/reciprocal) and the
      // integer-exponent POW via repeated multiplication (square/cube) -- registers one row per storage
      // type this CPU computes (onednnOps.cpp). The call is held to the type of the row it resolved, not
      // to a second literal that a row would silently disagree with.
      if (shape == "unary_math" || shape == "unary_math_multiply") {
        if (call.results.size() != 1 || x->dataType() != call.results[0].type)
          return "this oneDNN UNARY_MATH operand is not the storage type of the row it resolved";
        // The repeated-multiplication row reads its operands linearly, so it needs packed operands
        // (the exact alias x == z keeps the vendor path: binary_mul reads x before writing z).
        if (shape != "unary_math_multiply") return "";
        if (!kernelspec::packedOperandsDisjointOrIdentical(x, z))
          return "oneDNN POW by repeated multiplication needs packed, same-shape, same-order operands with no "
                 "partial overlap";
        return "";
      }
      const kernelspec::OfferedActivationRegion& region = offeredActivation(call, state);
      if (!region.ok()) return region.reason;
      const EpilogueDescriptor& offered = region.offered;
      // The eltwise kernel reads each x before writing its z, so the exact in-place alias z == x keeps
      // the vendor path; partial overlap never does.
      if (!kernelspec::packedOperandsDisjointOrIdentical(x, z))
        return "oneDNN ELEMENTWISE needs packed, same-shape, same-order operands with no partial overlap";
      // Every activation oneDNN's eltwise implements runs on every storage type the vendor computes for
      // it (kOnednnActivationTable's forward mask) that this CPU's ISA computes (isSupportedEltwiseType,
      // a dynamic, CPU-feature-dependent check the table cannot record).
      const auto notComputed = [&]() -> std::string {
        if (onednnUtils::onednnActivationForwardAllowed(offered.activation, x->dataType()) &&
            onednnUtils::isSupportedEltwiseType(x->dataType(), kernelspec::OneDnnTypeCheck::DATA_TYPE))
          return std::string();
        return std::string("oneDNN ELEMENTWISE ") + kernelspec::epilogueActivationName(offered.activation) +
               " is not computed for " + DataTypeUtils::asString(x->dataType()) + " on this CPU";
      };
      switch (offered.activation) {
        case EpilogueActivation::RELU:
        case EpilogueActivation::CLAMP: {
          const std::string storage = notComputed();
          if (!storage.empty()) return storage;
          return oneDnnEpilogueFactsExceptPickRule(offered, x->dataType());
        }
        case EpilogueActivation::LEAKY_RELU: {
          const std::string storage = notComputed();
          if (!storage.empty()) return storage;
          const EpilogueAdmission admitted =
              kernelspec::admitEpilogue(offered, onednnUtils::onednnEpilogueProfile(), x->dataType());
          return admitted.members <= 0 ? admitted.reason : std::string();
        }
        // SIGMOID/TANH/GELU_TANH/SILU/GELU_SIGMOID/SWISH/EXP/MISH/LOG_SIGMOID/SOFTPLUS/HARD_SIGMOID/ELU
        // carry no parameter or pick rule the vendor algorithm could disagree with structurally; the
        // algorithm and its alpha/beta come from kOnednnActivationTable at run time.
        case EpilogueActivation::SIGMOID:
        case EpilogueActivation::TANH:
        case EpilogueActivation::EXP:
        case EpilogueActivation::MISH:
        case EpilogueActivation::LOG_SIGMOID:
        case EpilogueActivation::GELU_TANH:
        case EpilogueActivation::SILU:
        case EpilogueActivation::GELU_SIGMOID:
        case EpilogueActivation::SWISH:
        case EpilogueActivation::SOFTPLUS:
        case EpilogueActivation::HARD_SIGMOID:
        case EpilogueActivation::ELU:
          return notComputed();
        default:
          return std::string("oneDNN ELEMENTWISE has no entry for ") +
                 kernelspec::epilogueActivationName(offered.activation);
      }
    }
    // A value-baked CLAMP forward call (clipbyvalue's dynamic min/max
    // tensors, never a tArg literal): result.inputs is {x, lowInput?,
    // highInput?}, exactly the operands clampLowInput/clampHighInput named
    // (RowDispatch.cpp). Only the forward MAP/ELEMENTWISE-1 case ever
    // attaches "clamp_bound_inputs" -- the ACTIVATION_GRADIENT shape below
    // never does -- so this is unambiguous even though it also starts from
    // `inputs.size() > 1`.
    {
      const auto* clampBoundInputs = findAttribute(call, "clamp_bound_inputs");
      if (clampBoundInputs != nullptr && clampBoundInputs->integers.size() == 2 &&
          (clampBoundInputs->integers[0] >= 0 || clampBoundInputs->integers[1] >= 0)) {
        if (inputs.empty() || outputs.size() != 1) return "oneDNN ELEMENTWISE CLAMP needs x and one result";
        NDArray* x = inputs[0];
        NDArray* z = outputs[0];
        if (x->rankOf() > DNNL_MAX_NDIMS) return "oneDNN eltwise takes rank <= DNNL_MAX_NDIMS (12)";
        const std::string operands = onednnUtils::operandRejection("ONEDNN ELTWISE", kernelspec::OneDnnTypeCheck::DATA_TYPE, {x, z});
        if (!operands.empty()) return operands;
        if (x->dataType() != z->dataType()) return "oneDNN ELEMENTWISE/1 needs matching input/output storage";
        if (!onednnUtils::isSupportedEltwiseType(x->dataType(), kernelspec::OneDnnTypeCheck::DATA_TYPE))
          return "oneDNN ELEMENTWISE CLAMP needs FLOAT32, BFLOAT16, or HALF";
        if (!kernelspec::packedOperandsDisjointOrIdentical(x, z))
          return "oneDNN ELEMENTWISE needs packed, same-shape, same-order operands with no partial overlap";
        for (LongType idx : {clampBoundInputs->integers[0], clampBoundInputs->integers[1]}) {
          if (idx < 0) continue;
          if (static_cast<size_t>(idx) >= inputs.size() || inputs[static_cast<size_t>(idx)] == nullptr)
            return "oneDNN ELEMENTWISE CLAMP: a value-baked bound operand is missing";
          NDArray* bound = inputs[static_cast<size_t>(idx)];
          if (!bound->isScalar()) return "oneDNN ELEMENTWISE CLAMP needs a scalar bound tensor";
        }
        const kernelspec::OfferedActivationRegion& region = offeredActivation(call, state);
        if (!region.ok()) return region.reason;
        // A copy: resolveValueBakedClamp writes the bound values into it.
        EpilogueDescriptor resolved = region.offered;
        const std::string unresolved = kernelspec::resolveValueBakedClamp(inputs, resolved);
        if (!unresolved.empty()) return "oneDNN ELEMENTWISE CLAMP: " + unresolved;
        return oneDnnEpilogueFactsExceptPickRule(resolved, x->dataType());
      }
    }
    // POW (ElementwiseBinaryRegion.h's BINARY_OP body, never
    // ACTIVATION_GRADIENT): x, exponent -> z. Both shapes are 2 real tensor
    // inputs; "elementwise_body" (ElementwiseBinaryRegion.cpp) is the only
    // discriminator, never an op name.
    {
      const auto& body = kernelspec::callInts(call, "elementwise_body");
      if (!body.empty() && body[0] == static_cast<LongType>(kernelspec::ElementwiseBody::BINARY_OP))
        return capabilityPow(inputs, outputs);
    }
    // Gradient shape: x, gradO -> gradI.
    if (inputs.size() != 2) return "oneDNN eltwise gradient needs exactly two data operands";
    NDArray* x = inputs[0];
    NDArray* gradO = inputs[1];
    NDArray* gradI = outputs[0];
    if (x->rankOf() > DNNL_MAX_NDIMS) return "oneDNN eltwise takes rank <= DNNL_MAX_NDIMS (12)";
    if (x->dataType() != gradO->dataType() || x->dataType() != gradI->dataType())
      return "oneDNN ELEMENTWISE_BINARY/1 gradient needs matching x/gradO/gradI storage";
    const std::string operands = onednnUtils::operandRejection("ONEDNN ELTWISE BP", kernelspec::OneDnnTypeCheck::DATA_TYPE, {x, gradO, gradI});
    if (!operands.empty()) return operands;
    // The in-place gradient (gradI == gradO) keeps the vendor path: the kernel reads x and gradO before
    // it writes gradI. oneDNN's eltwise_backward supports no other alias, so x must never overlap gradI.
    if (!kernelspec::packedOperandsDisjoint(x, gradI) || !kernelspec::packedOperandsDisjointOrIdentical(gradO, gradI))
      return "oneDNN ELEMENTWISE gradient needs packed, same-shape, same-order operands; x must not overlap gradI "
             "and gradO may alias it only exactly";
    const kernelspec::OfferedActivationRegion& region = offeredActivation(call, state);
    if (!region.ok()) return region.reason;
    const EpilogueDescriptor& offered = region.offered;
    switch (offered.activation) {
      // Every gradient oneDNN's eltwise_backward implements runs on every storage type the vendor
      // computes for it (kOnednnActivationTable's backward mask) that this CPU's ISA computes.
      case EpilogueActivation::RELU:
      case EpilogueActivation::CLAMP:
      case EpilogueActivation::LEAKY_RELU:
      case EpilogueActivation::SOFTPLUS:
      case EpilogueActivation::HARD_SIGMOID:
      case EpilogueActivation::ELU:
      case EpilogueActivation::SIGMOID:
      case EpilogueActivation::TANH:
      case EpilogueActivation::SILU:
      case EpilogueActivation::GELU_SIGMOID:
        if (!onednnUtils::onednnActivationBackwardAllowed(offered.activation, x->dataType()) ||
            !onednnUtils::isSupportedEltwiseType(x->dataType(), kernelspec::OneDnnTypeCheck::DATA_TYPE))
          return std::string("oneDNN ELEMENTWISE gradient ") + kernelspec::epilogueActivationName(offered.activation) +
                 " is not computed for " + DataTypeUtils::asString(x->dataType()) + " on this CPU";
        return "";
      default:
        return std::string("oneDNN ELEMENTWISE gradient has no entry for ") +
               kernelspec::epilogueActivationName(offered.activation);
    }
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    if (inputs.size() == 1) {
      NDArray* x = inputs[0];
      NDArray* z = outputs[0];
      const std::string& shape = kernelspec::callText(call, "onednn_shape");
      if (shape == "unary_math") {
        const std::string& alg = kernelspec::callText(call, "onednn_alg");
        const auto& alphaVec = kernelspec::callReals(call, "onednn_alpha");
        const auto& betaVec = kernelspec::callReals(call, "onednn_beta");
        EltwiseForwardArtifact& artifact = _forward.getOrBuild(call, [&]() {
          return buildEltwiseForward(x, z, unaryAlgorithmByName(alg), static_cast<float>(alphaVec.at(0)),
                                     static_cast<float>(betaVec.at(0)));
        });
        // Every UNARY_MATH row runs as the vendor op; NEG's and ABS's edges are declared on their mappings
        // (onednnOps.cpp's unaryRow).
        runEltwiseForward(artifact, x, z);
        return Status::OK;
      }
      if (shape == "unary_math_multiply") {
        const int steps = static_cast<int>(kernelspec::callInts(call, "pow_multiply_steps").at(0));
        IntegerPowMultiplyArtifact& artifact =
            _integerPowMultiply.getOrBuild(call, [&]() { return buildIntegerPowMultiply(x, z, steps); });
        runIntegerPowMultiply(artifact, x, z);
        return Status::OK;
      }
      const kernelspec::OfferedActivationRegion& region = offeredActivation(call, state);
      if (!region.ok()) throw std::runtime_error("oneDNN ELEMENTWISE run: " + region.reason);
      const EpilogueDescriptor& offered = region.offered;
      if (offered.activation == EpilogueActivation::GELU_TANH && tryRunFastPreciseGeluF32_(x, z)) {
        return Status::OK;
      }
      const onednnUtils::OnednnEltwiseAlgorithm algorithm =
          onednnUtils::onednnActivationAlgorithm(offered, "ONEDNN ELEMENTWISE");
      EltwiseForwardArtifact& artifact = _forward.getOrBuild(call, [&]() {
        return buildEltwiseForward(x, z, algorithm.algorithm, algorithm.alpha, algorithm.beta);
      });
      const auto vendor = [&]() { runEltwiseForward(artifact, x, z); };
      runActivationForward(offered, x, z, vendor);
      return Status::OK;
    }
    // A value-baked CLAMP forward call (clipbyvalue's dynamic min/max
    // tensors): capability() above already proved x/z admission, that
    // every bound operand is a scalar exact in storage and that every
    // element lies in the resolved clamp's domain. Resolve the real
    // bound(s) once and fold them into the artifact cache key (a different
    // bound must build/look up its own dnnl::eltwise_forward, never replay
    // another bound's).
    if (const auto* clampBoundInputs = findAttribute(call, "clamp_bound_inputs");
        clampBoundInputs != nullptr && clampBoundInputs->integers.size() == 2 &&
        (clampBoundInputs->integers[0] >= 0 || clampBoundInputs->integers[1] >= 0)) {
      NDArray* x = inputs[0];
      NDArray* z = outputs[0];
      const kernelspec::OfferedActivationRegion& region = offeredActivation(call, state);
      if (!region.ok()) throw std::runtime_error("oneDNN ELEMENTWISE CLAMP run: " + region.reason);
      // A copy: resolveValueBakedClamp writes the bound values into it.
      EpilogueDescriptor resolved = region.offered;
      const std::string unresolved = kernelspec::resolveValueBakedClamp(inputs, resolved);
      if (!unresolved.empty()) throw std::runtime_error("oneDNN ELEMENTWISE CLAMP run: " + unresolved);
      // The bounds as native compares them: rounded to x's original storage type.
      const DataType clampStorage = unwidenedStorageType(call, x->dataType());
      resolved.clampLow = storageRoundedParameter(clampStorage, resolved.clampLow);
      resolved.clampHigh = storageRoundedParameter(clampStorage, resolved.clampHigh);
      const onednnUtils::OnednnEltwiseAlgorithm algorithm =
          onednnUtils::onednnActivationAlgorithm(resolved, "ONEDNN ELEMENTWISE");
      const std::string suffix = kernelspec::valueBakedCacheKeySuffix(call, inputs);
      EltwiseForwardArtifact& artifact = _forward.getOrBuild(call, suffix, [&]() {
        return buildEltwiseForward(x, z, algorithm.algorithm, algorithm.alpha, algorithm.beta);
      });
      // The vendor op alone: CLAMP's edges are declared on the row (onednnOps.cpp's oneDnnClampEdges), its bounds
      // resolved from these same operands (DerivedDelegationHelper.cpp's vendorEdgeCallParams).
      runEltwiseForward(artifact, x, z);
      return Status::OK;
    }
    if (const auto& body = kernelspec::callInts(call, "elementwise_body");
        !body.empty() && body[0] == static_cast<LongType>(kernelspec::ElementwiseBody::BINARY_OP))
      return runPow(call, inputs, outputs);
    // Gradient shape.
    NDArray* x = inputs[0];
    NDArray* gradO = inputs[1];
    NDArray* gradI = outputs[0];
    const kernelspec::OfferedActivationRegion& region = offeredActivation(call, state);
    if (!region.ok()) throw std::runtime_error("oneDNN ELEMENTWISE gradient run: " + region.reason);
    const EpilogueDescriptor& offered = region.offered;
    const onednnUtils::OnednnEltwiseAlgorithm algorithm =
        onednnUtils::onednnActivationAlgorithm(offered, "ONEDNN ELEMENTWISE BP");
    EltwiseBackwardArtifact& artifact = _backward.getOrBuild(call, [&]() {
      return buildEltwiseBackward(x, gradO, gradI, algorithm.algorithm, algorithm.alpha, algorithm.beta);
    });
    const auto vendor = [&]() { runEltwiseBackward(artifact, x, gradO, gradI); };
    // RELU, CLAMP, LEAKY_RELU, HARD_SIGMOID, ELU and SOFTPLUS run as the vendor op (default below): their edges are
    // declared on their mappings (onednnOps.cpp's oneDnnActivationGradientEdges).
    switch (offered.activation) {
      case EpilogueActivation::SIGMOID:
        vendorfixup::dispatchFloatStorage(x->dataType(), [&](auto tag) {
          using T = decltype(tag);
          sigmoidBpFixup<T>(*x, *gradO, *gradI, vendor);
        });
        break;
      case EpilogueActivation::TANH:
        vendorfixup::dispatchFloatStorage(x->dataType(), [&](auto tag) {
          using T = decltype(tag);
          tanhBpFixup<T>(*x, *gradO, *gradI, vendor);
        });
        break;
      case EpilogueActivation::SILU:
      case EpilogueActivation::GELU_SIGMOID: {
        const bool gelu = offered.activation == EpilogueActivation::GELU_SIGMOID;
        vendorfixup::dispatchFloatStorage(x->dataType(), [&](auto tag) {
          using T = decltype(tag);
          swishBpFixup<T>(*x, *gradO, *gradI, algorithm.alpha, gelu, vendor);
        });
        break;
      }
      default:
        vendor();
        break;
    }
    return Status::OK;
  }

 private:
  // POW with a scalar exponent: the exponent and the operand layout are proven here. The exact
  // in-place alias z == x keeps the vendor path (the kernel reads x before writing z); partial
  // overlap never does.
  std::string capabilityPow(const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs) const {
    if (outputs.size() != 1) return "oneDNN ELEMENTWISE POW needs exactly one result";
    if (inputs.size() != 2) return "oneDNN ELEMENTWISE POW needs exactly x and its exponent";
    NDArray* x = inputs[0];
    NDArray* y = inputs[1];
    NDArray* z = outputs[0];
    if (x->rankOf() > DNNL_MAX_NDIMS) return "oneDNN eltwise takes rank <= DNNL_MAX_NDIMS (12)";
    if (!y->isScalar()) return "oneDNN ELEMENTWISE POW needs a scalar exponent";
    if (x->dataType() != z->dataType()) return "oneDNN ELEMENTWISE POW needs matching input/output storage";
    const std::string operands = onednnUtils::operandRejection("ONEDNN ELTWISE POW", kernelspec::OneDnnTypeCheck::DATA_TYPE, {x, z});
    if (!operands.empty()) return operands;
    if (!onednnUtils::isSupportedEltwiseType(x->dataType(), kernelspec::OneDnnTypeCheck::DATA_TYPE))
      return "oneDNN ELEMENTWISE POW needs FLOAT32, BFLOAT16, or HALF";
    if (!kernelspec::packedOperandsDisjointOrIdentical(x, z))
      return "oneDNN ELEMENTWISE needs packed, same-shape, same-order operands with no partial overlap";
    return "";
  }

  // Reads the exponent once (its VALUE, not a shape/dtype fact, selects the
  // vendor artifact -- exactly kernelspec::valueBakedCacheKeySuffix's own
  // "broadcast"/SINGLE_ELEMENT case, ElementwiseBinaryRegion.h) and folds it
  // into the artifact cache key so a different exponent on the same shape
  // builds/looks up its own dnnl::eltwise_forward rather than silently
  // replaying a stale one.
  Status runPow(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
               const std::vector<NDArray*>& outputs) {
    NDArray* x = inputs[0];
    NDArray* y = inputs[1];
    NDArray* z = outputs[0];
    // The exponent as native uses it: rounded to x's original storage type.
    const float exponent = storageRoundedParameter(unwidenedStorageType(call, x->dataType()), y->e<double>(0));
    if (exponent == 2.0f && tryRunFastSquareF32_(x, z)) {
      return Status::OK;
    }
    const std::string suffix = kernelspec::valueBakedCacheKeySuffix(call, inputs);
    EltwiseForwardArtifact& artifact = _forward.getOrBuild(
        call, suffix, [&]() { return buildEltwiseForward(x, z, dnnl::algorithm::eltwise_pow, 1.f, exponent); });
    if (exponent == 0.5f) {
      // oneDNN lowers eltwise_pow(1, 0.5) to sqrt(x), where sqrt(-0.0) = -0.0 and sqrt(-inf) = NaN,
      // while IEEE/C pow(-0.0, 0.5) = +0.0 and pow(-inf, 0.5) = +inf.
      vendorfixup::dispatchFloatStorage(x->dataType(), [&](auto tag) {
        using T = decltype(tag);
        fixupEdgesAliasSafe<T>(
            *x, *z,
            [](T v) {
              const float f = static_cast<float>(v);
              return !((f == 0.f && std::signbit(f)) || (std::isinf(f) && f < 0.f));
            },
            [](T v) -> T {
              const float f = static_cast<float>(v);
              return (f == 0.f) ? static_cast<T>(0.f) : static_cast<T>(std::numeric_limits<float>::infinity());
            },
            [&]() { runEltwiseForward(artifact, x, z); });
      });
      return Status::OK;
    }
    runEltwiseForward(artifact, x, z);
    return Status::OK;
  }

  // UNARY_MATH rows attach the dnnl algorithm name as a literal
  // (onednnOps.cpp); this is the one place that literal is turned back into a
  // dnnl::algorithm. The parameter is named `alg` (a dnnl algorithm-literal
  // decode, never an op-name lookup) because every comparison below reads a
  // vendor SDK algorithm spelling ("eltwise_square" etc.), not a catalog op
  // identity. SQUARE/SQRT/ABS/NEG/RINT: the exact set the one-line
  // DEFINE_MKLDNN_ELTWISE_FWD files (square.cpp, sqrt.cpp, abs.cpp,
  // negative.cpp, round.cpp) proved exact. eltwise_pow (ADR-0159 Section 3a):
  // reciprocal's constant-exponent idiom row (onednnOps.cpp's unaryRow) lands here too,
  // alpha=1.0 and beta=-1.0 (alpha / x) -- the SAME dnnl::algorithm::eltwise_pow
  // runPow() below uses for the separate runtime-exponent "pow" op, just with
  // a compile-time-fixed beta instead of a value-baked one. Square/cube no
  // longer come through here at all -- onednnOps.cpp's integerPowRow routes
  // them to buildIntegerPowMultiply/runIntegerPowMultiply below instead (one
  // shared binary_mul-based primitive, never eltwise_square/eltwise_pow).
  static dnnl::algorithm unaryAlgorithmByName(const std::string& alg) {
    if (alg == "eltwise_square") return dnnl::algorithm::eltwise_square;
    if (alg == "eltwise_sqrt") return dnnl::algorithm::eltwise_sqrt;
    if (alg == "eltwise_abs") return dnnl::algorithm::eltwise_abs;
    if (alg == "eltwise_linear") return dnnl::algorithm::eltwise_linear;
    if (alg == "eltwise_round") return dnnl::algorithm::eltwise_round;
    if (alg == "eltwise_pow") return dnnl::algorithm::eltwise_pow;
    throw std::runtime_error("oneDNN ELEMENTWISE: unknown onednn_alg literal '" + alg + "'");
  }

  // Shared by the unary_math and activation forward shapes: both are plain
  // x -> z eltwise_forward calls distinguished only by which fingerprint
  // attributes feed buildEltwiseForward's alg/alpha/beta, so one cache
  // keyed by call.fingerprint covers both without collision.
  kernelspec::DelegationArtifactCache<EltwiseForwardArtifact> _forward;
  kernelspec::DelegationArtifactCache<EltwiseBackwardArtifact> _backward;
  // Integer-exponent POW via repeated multiplication (square/cube): its own cache, a different
  // dnnl primitive kind (dnnl::binary, not dnnl::eltwise_forward) from everything above.
  kernelspec::DelegationArtifactCache<IntegerPowMultiplyArtifact> _integerPowMultiply;
};

// ============================================================================
// Reduction primitive (REDUCE/1): dnnl::reduction, ported from reductions.cpp.
// ============================================================================

// Shared thread-local 64-byte-aligned scratchpad for user-mode oneDNN primitives.
// Under DNNL_ENABLE_CONCURRENT_EXEC=ON, default scratchpad_mode::library allocates a
// private concurrent_scratchpad_t inside every cached dnnl::primitive instance; sharing
// one bounded thread_local buffer across cached primitives eliminates O(N_cached) RSS
// bloat on dynamic-shape models (e.g. Piper VITS / Kokoro TTS).
struct OneDnnSharedScratchBuffer {
  static constexpr size_t kMaxRetainedBytes = 16ULL * 1024ULL * 1024ULL;
  std::vector<uint8_t> retained;

  void* acquire(size_t bytes, std::vector<uint8_t>& transient) {
    const size_t need = bytes + 64u;
    std::vector<uint8_t>* target = &retained;
    if (bytes > kMaxRetainedBytes) {
      transient.resize(need);
      target = &transient;
    } else if (retained.size() < need) {
      retained.resize(need);
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(target->data());
    return reinterpret_cast<void*>((addr + 63u) & ~uintptr_t(63u));
  }
};

OneDnnSharedScratchBuffer& oneDnnSharedPrimitiveScratchpad() {
  static thread_local OneDnnSharedScratchBuffer buf;
  return buf;
}

struct ReduceArtifact {
  dnnl::memory::desc xDesc;
  dnnl::memory::desc zDesc;
  dnnl::reduction::primitive_desc primDesc;
  dnnl::reduction primitive;
  // Every reduced axis has extent 1, so src and dst (in dnnl's kept-axis form) have the same
  // dims. dnnl::reduction refuses that descriptor ("reduction primitive doesn't support identity
  // operation", oneDNN 3.8.1 src/common/reduction.cpp), and the sum, mean and product of one
  // element are that element: the call is oneDNN's copy.
  bool identity = false;
  dnnl::reorder::primitive_desc copyDesc;
  dnnl::reorder copyPrimitive;
  dnnl::memory xMem;
  dnnl::memory zMem;
  size_t scratchBytes = 0;
  dnnl::memory scratchMem;
};

// Shared by capability() and run() below: the central "reduce"/"axes"
// attributes (RowDispatch.cpp's REDUCE/1 projection: ints("axes", c.axes) and
// ints("reduce", {keepDims, identity, count})), decoded once into a per-axis
// reduced/not-reduced flag so both capability's shape validation and run's
// memory-descriptor construction read the SAME axis set -- never two
// independent derivations of which axes a call collapses.
struct OneDnnReduceAxes {
  bool keepDims = false;
  bool reducedAxis[DNNL_MAX_NDIMS] = {};
  int reducedCount = 0;
};

std::string decodeOneDnnReduceAxes(const ResolvedProgramCall& call, int rank, OneDnnReduceAxes& out) {
  if (rank <= 0 || rank > DNNL_MAX_NDIMS) return "the rank must be in [1, DNNL_MAX_NDIMS (12)]";
  const auto* reduce = findAttribute(call, "reduce");
  if (reduce == nullptr || reduce->integers.size() != 3) return "the central reduce region is incomplete";
  out.keepDims = reduce->integers[0] != 0;
  const bool identity = reduce->integers[1] != 0;
  if (identity) return "an empty axes input returns the input unchanged";
  const auto* axesAttr = findAttribute(call, "axes");
  if (axesAttr == nullptr || axesAttr->integers.empty()) return "the central reduce axes list is incomplete";
  for (int i = 0; i < rank; ++i) out.reducedAxis[i] = false;
  for (LongType rawAxis : axesAttr->integers) {
    LongType axis = rawAxis < 0 ? rawAxis + rank : rawAxis;
    if (axis < 0 || axis >= rank) return "a reduce axis is out of range";
    out.reducedAxis[axis] = true;
  }
  out.reducedCount = 0;
  for (int i = 0; i < rank; ++i)
    if (out.reducedAxis[i]) ++out.reducedCount;
  if (out.reducedCount == 0) return "no dimension is collapsed";
  return "";
}

class OneDnnReductionPrimitive final : public kernelspec::VendorPrimitive {
 public:
  const char* name() const override { return "oneDNN reduction"; }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override {
    if (inputs.size() != 1 || outputs.size() != 1 || call.operands.size() != 1 || call.results.size() != 1)
      return "oneDNN REDUCE needs exactly one data operand and one result";
    NDArray* x = inputs[0];
    NDArray* z = outputs[0];
    // The row's own storage type (onednnOps.cpp reduceMappings: every storage type this CPU computes; the
    // descriptors run() builds take the operands' types), read off the row the call resolved.
    if (x->dataType() != call.operands[0].type || z->dataType() != call.results[0].type)
      return "oneDNN REDUCE: an operand is not the storage type of the row it resolved";
    if (x->isEmpty()) return "input is empty";
    const int rank = x->rankOf();
    if (rank <= 0 || rank > DNNL_MAX_NDIMS) return "the rank must be in [1, DNNL_MAX_NDIMS (12)]";
    OneDnnReduceAxes decoded;
    const std::string axesRejection = decodeOneDnnReduceAxes(call, rank, decoded);
    if (!axesRejection.empty()) return axesRejection;
    // dnnl::reduction always requires dst with the SAME ndims as src, every reduced axis present
    // at size 1 -- common/reduction.cpp's src_desc->ndims == dst_desc->ndims check (oneDNN 3.8.1
    // source, libnd4j/blasbuild/cpu/onednn_external/src/oneDNN-3.8.1/src/common/reduction.cpp);
    // there is no keepDims knob in the vendor API itself. A keepDims=true caller's output already
    // has that shape; a keepDims=false caller's output is the IDENTICAL result with every reduced
    // (size-1) axis squeezed out -- same element count, same order -- so this primitive always
    // targets the keepDims=true shape over the caller's own buffer (run() below describes it,
    // never copies it). Validate whichever convention the caller actually used.
    //
    // reduce_mean used to additionally decline rank 1 and rank 3 here. oneDNN's generic reference
    // kernel (cpu/ref_reduction.cpp's execute_ref/finalize) divides by the reduced element count
    // the same rank-agnostic way for every algorithm (mean/sum/mul), and its pd_t::init
    // (cpu/ref_reduction.hpp) imposes no ndims restriction at all, tied to the algorithm or
    // otherwise -- the ref implementation is always in oneDNN's reduction impl list
    // (cpu/cpu_reduction_list.cpp) as the fallback beneath jit_uni_reduction_t, so
    // dnnl::reduction::primitive_desc construction does not fail for mean at any rank a sibling
    // monoid (sum/prod) already proves this same primitive runs at. No oneDNN source or doc
    // supports the restriction, so it is removed rather than re-justified.
    const int expectedRank = decoded.keepDims ? rank : (rank - decoded.reducedCount);
    if (z->rankOf() != expectedRank) return "output rank disagrees with keepDims and the reduced axes count";
    int zi = 0;
    for (int i = 0; i < rank; ++i) {
      if (decoded.reducedAxis[i]) {
        if (decoded.keepDims) {
          if (z->sizeAt(i) != 1) return "a kept reduced axis must have size 1";
          ++zi;
        }
        continue;
      }
      if (z->sizeAt(zi) != x->sizeAt(i)) return "a non-reduced output dimension disagrees with the input";
      ++zi;
    }
    return "";
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override {
    NDArray* x = inputs[0];
    NDArray* z = outputs[0];
    if ((call.entry == "reduction_mean" || call.entry == "reduction_sum") &&
        x->dataType() == DataType::FLOAT32 && z->dataType() == DataType::FLOAT32 &&
        !x->hasPaddedBuffer() && !z->hasPaddedBuffer() &&
        shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(z->shapeInfo())) {
      const int rank = x->rankOf();
      OneDnnReduceAxes decoded;
      if (decodeOneDnnReduceAxes(call, rank, decoded).empty() && decoded.reducedCount > 0) {
        // Match trailing contiguous reduced axes: [false, ..., false, true, ..., true].
        bool isTrailing = true;
        bool seenReduced = false;
        for (int i = 0; i < rank; ++i) {
          if (decoded.reducedAxis[i]) {
            seenReduced = true;
          } else if (seenReduced) {
            isTrailing = false;
            break;
          }
        }
        const LongType xLen = x->lengthOf();
        const LongType zLen = z->lengthOf();
        const auto* xPtr = static_cast<const float*>(x->buffer());
        auto* zPtr = static_cast<float*>(z->buffer());
        const auto xs = reinterpret_cast<uintptr_t>(xPtr);
        const auto zs = reinterpret_cast<uintptr_t>(zPtr);
        const bool disjoint =
            (xs + static_cast<uintptr_t>(xLen) * sizeof(float) <= zs) ||
            (zs + static_cast<uintptr_t>(zLen) * sizeof(float) <= xs);
        if (isTrailing && disjoint && xLen > 0 && zLen > 0 && (xLen % zLen) == 0) {
          const LongType outer = zLen;
          const LongType inner = xLen / zLen;
          const bool isMean = (call.entry == "reduction_mean");
          auto sumRowF32 = [](const float* p, LongType n) -> float {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
            if (n >= 16 && primHasAvx2_()) {
              auto avx2Sum = []() -> float (*)(const float*, LongType) {
                static auto fn = +[](const float* ptr, LongType len) __attribute__((target("avx2"))) -> float {
                  __m256 s0 = _mm256_setzero_ps();
                  __m256 s1 = _mm256_setzero_ps();
                  LongType i = 0;
                  for (; i + 16 <= len; i += 16) {
                    s0 = _mm256_add_ps(s0, _mm256_loadu_ps(ptr + i));
                    s1 = _mm256_add_ps(s1, _mm256_loadu_ps(ptr + i + 8));
                  }
                  s0 = _mm256_add_ps(s0, s1);
                  for (; i + 8 <= len; i += 8) s0 = _mm256_add_ps(s0, _mm256_loadu_ps(ptr + i));
                  const __m128 lo = _mm256_castps256_ps128(s0);
                  const __m128 hi = _mm256_extractf128_ps(s0, 1);
                  __m128 m4 = _mm_add_ps(lo, hi);
                  __m128 m2 = _mm_add_ps(m4, _mm_movehl_ps(m4, m4));
                  __m128 m1 = _mm_add_ss(m2, _mm_shuffle_ps(m2, m2, 1));
                  float acc = _mm_cvtss_f32(m1);
                  for (; i < len; ++i) acc += ptr[i];
                  return acc;
                };
                return fn;
              }();
              return avx2Sum(p, n);
            }
#elif defined(__aarch64__)
            if (n >= 8) {
              float32x4_t s0 = vdupq_n_f32(0.0f);
              float32x4_t s1 = vdupq_n_f32(0.0f);
              LongType i = 0;
              for (; i + 8 <= n; i += 8) {
                s0 = vaddq_f32(s0, vld1q_f32(p + i));
                s1 = vaddq_f32(s1, vld1q_f32(p + i + 4));
              }
              float acc = vaddvq_f32(vaddq_f32(s0, s1));
              for (; i < n; ++i) acc += p[i];
              return acc;
            }
#endif
            float acc = 0.0f;
            for (LongType i = 0; i < n; ++i) acc += p[i];
            return acc;
          };

          const float invInner = isMean ? (1.0f / static_cast<float>(inner)) : 1.0f;
          if (outer == 1) {
            if (inner <= 16384) {
              const float s = sumRowF32(xPtr, inner);
              zPtr[0] = isMean ? (s * invInner) : s;
            } else {
              const int maxPhys = std::min<int>(16, std::max<int>(1, Environment::getInstance().maxMasterThreads()));
              const int numTasks = static_cast<int>(std::min<LongType>(maxPhys, std::max<LongType>(2, inner / 8192)));
              float partials[16];
              struct WholeCtx {
                const float* xPtr;
                LongType inner;
                int numTasks;
                float* partials;
                decltype(&sumRowF32) fn;
              };
              WholeCtx ctx{xPtr, inner, numTasks, partials, &sumRowF32};
              auto taskFn = +[](int tid, void* raw) {
                const auto* c = static_cast<const WholeCtx*>(raw);
                const LongType s = (static_cast<LongType>(tid) * c->inner) / c->numTasks;
                const LongType e = (static_cast<LongType>(tid + 1) * c->inner) / c->numTasks;
                c->partials[tid] = (s < e) ? (*c->fn)(c->xPtr + s, e - s) : 0.0f;
              };
              const bool ran = (inner <= 65536)
                                   ? sd::detail::tryRunCpuDecodeSpinTasks(numTasks, taskFn, &ctx)
                                   : sd::detail::tryRunCpuWideSpinTasks(numTasks, taskFn, &ctx);
              if (!ran) {
                for (int t = 0; t < numTasks; ++t) taskFn(t, &ctx);
              }
              float total = 0.0f;
              for (int t = 0; t < numTasks; ++t) total += partials[t];
              zPtr[0] = isMean ? (total * invInner) : total;
            }
            return Status::OK;
          }

          auto runRows = [&](LongType rStart, LongType rStop) {
            for (LongType r = rStart; r < rStop; ++r) {
              const float s = sumRowF32(xPtr + r * inner, inner);
              zPtr[r] = isMean ? (s * invInner) : s;
            }
          };
          if (xLen <= 4096) {
            runRows(0, outer);
          } else {
            const int maxPhys = std::min<int>(16, std::max<int>(1, Environment::getInstance().maxMasterThreads()));
            const int numTasks = static_cast<int>(
                std::min<LongType>(outer, (xLen <= 65536) ? std::min<LongType>(8, std::max<LongType>(2, xLen / 4096))
                                                          : std::min<LongType>(maxPhys, std::max<LongType>(2, xLen / 4096))));
            bool ran = false;
            if (numTasks > 1) {
              struct RowCtx {
                decltype(&runRows) fn;
                LongType outer;
                int numTasks;
              };
              RowCtx ctx{&runRows, outer, numTasks};
              auto taskFn = +[](int tid, void* raw) {
                const auto* c = static_cast<const RowCtx*>(raw);
                const LongType s = (static_cast<LongType>(tid) * c->outer) / c->numTasks;
                const LongType e = (static_cast<LongType>(tid + 1) * c->outer) / c->numTasks;
                if (s < e) (*c->fn)(s, e);
              };
              ran = (xLen <= 65536) ? sd::detail::tryRunCpuDecodeSpinTasks(numTasks, taskFn, &ctx)
                                    : sd::detail::tryRunCpuWideSpinTasks(numTasks, taskFn, &ctx);
            }
            if (!ran) {
              auto func = PRAGMA_THREADS_FOR { runRows(start, stop); };
              samediff::Threads::parallel_tad(func, 0, outer);
            }
          }
          return Status::OK;
        }
      }
    }
    ReduceArtifact& artifact = _cache.getOrBuild(call, [&]() {
      const int rank = x->rankOf();
      OneDnnReduceAxes decoded;
      const std::string axesRejection = decodeOneDnnReduceAxes(call, rank, decoded);
      if (!axesRejection.empty())
        throw std::runtime_error("oneDNN REDUCE run: " + axesRejection);
      const dnnl::algorithm alg = call.entry == "reduction_sum" ? dnnl::algorithm::reduction_sum
                                  : call.entry == "reduction_mean" ? dnnl::algorithm::reduction_mean
                                                                    : dnnl::algorithm::reduction_mul;
      auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
      ReduceArtifact entry;
      dnnl::memory::dims xDims = *x->getShapeAsFlatVector();
      const dnnl::memory::data_type xType = onednnUtils::storageType(x->dataType());
      const dnnl::memory::data_type zType = onednnUtils::storageType(z->dataType());
      entry.xDesc = dnnl::memory::desc(xDims, xType, onednnUtils::getFormat(*x));
      onednnUtils::setBlockStrides(*x, entry.xDesc);
      if (decoded.keepDims) {
        dnnl::memory::dims zDims = *z->getShapeAsFlatVector();
        entry.zDesc = dnnl::memory::desc(zDims, zType, onednnUtils::getFormat(*z));
        onednnUtils::setBlockStrides(*z, entry.zDesc);
      } else {
        // keepDims=false: dnnl's dst still needs every reduced axis present at size 1 (see
        // capability() above). Describe it directly over z's own buffer with those axes
        // reinserted at size 1 -- never a copy. Assign canonical descending strides to
        // size-1 reduced axes (instead of 0) so dense C-order outputs still match oneDNN's
        // plain nchw/ncw/nc format tags and select jit_uni_reduction_t instead of ref_reduction_t.
        dnnl::memory::dims zDims(rank), zStrides(rank);
        int zi = 0;
        for (int i = 0; i < rank; ++i) {
          if (decoded.reducedAxis[i]) {
            zDims[i] = 1;
            zStrides[i] = 0;
          } else {
            zDims[i] = z->sizeAt(zi);
            zStrides[i] = z->strideAt(zi);
            ++zi;
          }
        }
        dnnl::memory::dim runningStride = 1;
        for (int i = rank - 1; i >= 0; --i) {
          if (decoded.reducedAxis[i]) {
            zStrides[i] = runningStride;
          } else {
            runningStride = zStrides[i] * zDims[i];
          }
        }
        entry.zDesc = dnnl::memory::desc(zDims, zType, zStrides);
      }
      entry.identity = true;
      for (int i = 0; i < rank; ++i)
        if (decoded.reducedAxis[i] && x->sizeAt(i) != 1) entry.identity = false;
      dnnl::primitive_attr userScratchAttr = kernelspec::oneDnnStrictAttr();
      userScratchAttr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
      if (entry.identity) {
        entry.copyDesc =
            dnnl::reorder::primitive_desc(engine, entry.xDesc, engine, entry.zDesc, userScratchAttr);
        entry.copyPrimitive = dnnl::reorder(entry.copyDesc);
        const auto spDesc = entry.copyDesc.scratchpad_desc();
        entry.scratchBytes = spDesc.get_size();
        if (entry.scratchBytes > 0) entry.scratchMem = dnnl::memory(spDesc, engine, DNNL_MEMORY_NONE);
      } else {
        entry.primDesc = dnnl::reduction::primitive_desc(engine, alg, entry.xDesc, entry.zDesc, 0.f, 0.f,
                                                         userScratchAttr);
        entry.primitive = dnnl::reduction(entry.primDesc);
        const auto spDesc = entry.primDesc.scratchpad_desc();
        entry.scratchBytes = spDesc.get_size();
        if (entry.scratchBytes > 0) entry.scratchMem = dnnl::memory(spDesc, engine, DNNL_MEMORY_NONE);
      }
      entry.xMem = dnnl::memory(entry.xDesc, engine, DNNL_MEMORY_NONE);
      entry.zMem = dnnl::memory(entry.zDesc, engine, DNNL_MEMORY_NONE);
      return entry;
    });
    const onednnUtils::ElementwiseTeamScope team(x->lengthOf());
    dnnl::stream& stream = onednnUtils::threadStream();
    std::vector<uint8_t> transientSp;
    artifact.xMem.set_data_handle(x->buffer());
    artifact.zMem.set_data_handle(z->buffer());
    dnnl_exec_arg_t execArgs[3];
    int nArgs = 0;
    execArgs[nArgs++] = {DNNL_ARG_SRC, artifact.xMem.get()};
    execArgs[nArgs++] = {DNNL_ARG_DST, artifact.zMem.get()};
    if (artifact.scratchBytes > 0) {
      artifact.scratchMem.set_data_handle(
          oneDnnSharedPrimitiveScratchpad().acquire(artifact.scratchBytes, transientSp));
      execArgs[nArgs++] = {DNNL_ARG_SCRATCHPAD, artifact.scratchMem.get()};
    }
    dnnl_primitive_t prim = artifact.identity ? artifact.copyPrimitive.get() : artifact.primitive.get();
    const dnnl_status_t st = dnnl_primitive_execute(prim, stream.get(), nArgs, execArgs);
    if (st != dnnl_success) throw dnnl::error(st, "could not execute a primitive");
    stream.wait();
    return Status::OK;
  }

 private:
  kernelspec::DelegationArtifactCache<ReduceArtifact> _cache{96};
};

// ============================================================================
// Pooling primitive (POOL/1): dnnl pooling forward/backward.
// ============================================================================

std::string poolAdmissionRejection(const kernelspec::WindowRegion& region, NDArray* x) {
  if (region.spatial != 2 && region.spatial != 3) return "oneDNN pooling supports spatial rank 2 or 3 only";
  if (x->rankOf() != region.spatial + 2) return "pooling operand rank disagrees with the window region's spatial rank";
  // HALF/BFLOAT16 are claimed only where kernelspec::oneDnnIsaHalfTypes admits them (poolMappings(),
  // onednnOps.cpp); this is the defense-in-depth ISA check every other oneDNN capability() in this
  // file pairs with that row-registration claim (e.g. OneDnnMatmulPrimitive's own floatingPair
  // check above), so a stale build (DNNL_MAX_CPU_ISA set below the row's registration-time host)
  // still declines instead of building a primitive descriptor with an ISA dnnl cannot execute. The 16-bit
  // floats are read off the element table (a float stored in 16 bits), not restated as a type pair.
  // Forward only: the backward stages 16-bit operands to f32 through the framework's own casts and runs an f32
  // primitive (OneDnnPoolingPrimitive::run), so it needs no 16-bit ISA support.
  const kernelspec::ElementTypeInfo& operandInfo = kernelspec::elementTypeInfo(x->dataType());
  if (region.forwardOnly() && operandInfo.isFloat() && operandInfo.storageBits == 16 &&
      !kernelspec::oneDnnIsaComputes(x->dataType(), kernelspec::OneDnnTypeCheck::DATA_TYPE))
    return "oneDNN pooling: this CPU's ISA does not compute " + DataTypeUtils::asString(x->dataType());
  // oneDNN's CPU pooling implementation list (oneDNN-3.8.1/src/cpu/cpu_pooling_list.cpp)
  // registers no f64 kernel for pooling_forward or pooling_backward at all (only
  // f32/bf16/f16/f8_e5m2/f8_e4m3/s32/s8/u8), so a DOUBLE primitive_desc never has a matching
  // implementation and dnnl_pooling_forward_primitive_desc_create always fails with "could not
  // create a descriptor for a pooling forward propagation primitive" -- a measured vendor fact,
  // not a probed-and-passed capability. poolMappings() (onednnOps.cpp) no longer registers
  // DOUBLE rows at all; this is the same defense-in-depth pairing the BFLOAT16/HALF ISA check
  // above gives that row-registration claim.
  if (x->dataType() == DataType::DOUBLE)
    return "oneDNN pooling: oneDNN's CPU implementation list registers no f64 pooling kernel (forward or backward)";
  // INT32/INT8/UINT8: poolMappings() (onednnOps.cpp) registers MAX_POOL forward only for INT8/
  // UINT8 (INT32 is declined below, not registered -- see that check). MAX_POOL_BP/AVG_POOL_BP
  // get the same defense-in-depth pairing poolAdmissionRejection already gives the BFLOAT16/HALF
  // ISA check and the DOUBLE check above (poolMappings() registers no row for either, so
  // capability() is the backstop, not the primary gate), and AVG_POOL gets the real decline here:
  // poolMappings() DOES register that row, deliberately, so capability() is the one place this
  // specific rounding mismatch is ever checked.
  if (x->dataType() == DataType::INT32 || x->dataType() == DataType::INT8 || x->dataType() == DataType::UINT8) {
    if (region.expansion == kernelspec::ConvolutionExpansion::MAX_POOL_BP ||
        region.expansion == kernelspec::ConvolutionExpansion::AVG_POOL_BP)
      return "oneDNN pooling: ref_pooling_bwd_t::pd_t::init (oneDNN-3.8.1/src/cpu/ref_pooling.hpp) requires "
             "diff_src_type and diff_dst_type in {f32, bf16, f16}; this build's CPU pooling implementation list "
             "(cpu_pooling_list.cpp) registers zero backward kernels for INT32/INT8/UINT8 at all (forward-only: "
             "ref_pooling_fwd_t<s32>/<s8,s32>/<u8,s32>, jit_uni_i8i8_pooling_fwd_t on x64), so a "
             "pooling-backward primitive_desc for this dtype always fails to build";
    if (region.expansion == kernelspec::ConvolutionExpansion::AVG_POOL)
      return "oneDNN pooling: dnnl's forward ref_pooling_fwd_t<s32/s8,s32/u8,s32> average rounds the float "
             "accumulator with cpu::q10n::saturate_and_round (round-to-nearest-even via the CPU's MXCSR mode, "
             "ref_pooling.cpp), but native's convolutions_pooling2d.cpp/convolutions_pooling3d.cpp pooling2d_/"
             "pooling3d_ divide with a plain integer `sum /= static_cast<T>(a*r)` (truncates toward zero) -- the "
             "two disagree on every non-exact division, so average pooling at this dtype stays a native slot "
             "region";
    // MAX_POOL forward, INT32 only: oneDNN's CPU pooling implementation list
    // (cpu_pooling_list.cpp:90) registers exactly one s32 forward kernel,
    // ref_pooling_fwd_t<s32>, and that kernel's ker_max (ref_pooling.cpp:100,115)
    // accumulates the running max in `float`, not `s32` -- a vendor-library fact
    // independent of the memory descriptor dtype libnd4j negotiates for this
    // primitive. Any INT32 magnitude >= 2^24 can lose exactness in the running
    // comparison itself (not just the final store), so this is declined rather
    // than "fixed": there is no s32 compute path in this vendor kernel to opt
    // into. poolMappings() (onednnOps.cpp) no longer registers an INT32
    // MAX_POOL row either; this check is the same defense-in-depth pairing the
    // BFLOAT16/HALF ISA check and the DOUBLE check above give their own
    // row-registration claims.
    if (x->dataType() == DataType::INT32)
      return "oneDNN pooling: ref_pooling_fwd_t<s32> (oneDNN-3.8.1/src/cpu/cpu_pooling_list.cpp) is the only "
             "registered CPU s32 forward pooling kernel, and its ker_max (ref_pooling.cpp) accumulates the "
             "running max in float, silently losing exactness for |value| >= 2^24 -- a vendor-kernel limitation "
             "this descriptor cannot opt out of, so INT32 MAX_POOL forward stays a native slot region";
    // MAX_POOL forward, INT8/UINT8: registered and bit-exact on every window with an in-range tap. dnnl's ker_max
    // is a plain `>` comparison (ref_pooling.cpp) seeded with numeric_limits<T>::lowest(); native's WindowMaxFold
    // (helpers/max_fold_seed.h) seeds with the first in-range tap and keeps the first on ties, which is the same
    // value for an integer. They differ only on a window wholly in the padding (native writes +0, pooling ADR 0181
    // rule 1): capability() declines that geometry.
  }
  for (int i = 0; i < region.spatial; ++i) {
    if (region.strides[i] < 1) return "oneDNN pooling requires stride >= 1";
    if (region.dilations[i] < 0) return "oneDNN pooling requires dilation >= 0";
    if (region.padsBegin[i] < 0) return "oneDNN pooling requires padding_l >= 0";
    if (region.padsEnd[i] + region.strides[i] < 0) return "oneDNN pooling requires padding_r + stride >= 0";
  }
  return "";
}

// The dnnl pooling geometry of a POOL/1 window region over x (input) and z
// (output, or gradO for the backward): dnnl's own [N, C, spatial...] dims, the
// physical format (with the NHWC permutation setBlockStrides applies), dilation
// in dnnl's d - 1 convention, and padding_r from the EFFECTIVE (dilated) kernel
// so a dilated window is never built with a wrong right padding.
struct PoolGeometry {
  dnnl::memory::dims xDims, zDims, kernel, strides, dilation, padding, paddingR;
  dnnl::memory::format_tag format = dnnl::memory::format_tag::nchw;
  std::vector<int> permut;
};

PoolGeometry poolGeometry(NDArray* x, NDArray* z, const kernelspec::WindowRegion& region) {
  PoolGeometry g;
  const bool channelsFirst = region.channelsFirst;
  const auto extent = [&](NDArray* a, int i) { return a->sizeAt(channelsFirst ? 2 + i : 1 + i); };
  g.xDims = {x->sizeAt(0), channelsFirst ? x->sizeAt(1) : x->sizeAt(-1)};
  g.zDims = {z->sizeAt(0), channelsFirst ? z->sizeAt(1) : z->sizeAt(-1)};
  for (int i = 0; i < region.spatial; ++i) {
    const LongType k = region.kernel[i], s = region.strides[i], p = region.padsBegin[i], d = region.dilations[i];
    g.xDims.push_back(extent(x, i));
    g.zDims.push_back(extent(z, i));
    g.kernel.push_back(k);
    g.strides.push_back(s);
    g.padding.push_back(p);
    g.dilation.push_back(d - 1);
    g.paddingR.push_back(kernelspec::convolutionTrailingPad(extent(x, i), extent(z, i), p, k, s, d));
  }
  // ADR-0159 B6 item 5: onednnUtils::onednnDataFormatTag is THE one oneDNN
  // (spatial rank, channelsFirst) -> tag table (mkldnnUtils.cpp); this no
  // longer keeps its own copy of the nchw/nhwc vs. ncdhw/ndhwc split.
  g.format = onednnUtils::onednnDataFormatTag(region.spatial, channelsFirst);
  if (!channelsFirst) g.permut = region.spatial == 2 ? std::vector<int>{0, 3, 1, 2} : std::vector<int>{0, 4, 1, 2, 3};
  return g;
}

dnnl::memory::desc poolUserDesc(NDArray& array, const dnnl::memory::dims& dims, dnnl::memory::data_type type,
                                const PoolGeometry& g) {
  dnnl::memory::desc md(dims, type, g.format);
  onednnUtils::setBlockStrides(array, md, g.permut);
  return md;
}

// Built pooling primitives (descriptors only), reused through
// DelegationArtifactCache by call fingerprint.
struct PoolForwardArtifact {
  dnnl::memory::desc xUser, zUser;
  dnnl::pooling_forward::primitive_desc pd;
  dnnl::pooling_forward primitive;
};

struct PoolBackwardArtifact {
  // Non-empty when no oneDNN backward implementation folds in native's order (findAscendingPoolBackward); the
  // primitive is then left unbuilt and run() throws this text.
  std::string orderRefusal;
  // HALF/BFLOAT16 only: f32 staging owned by this artifact, allocated once at build for this call's fixed
  // geometry and reused by every run (never reallocated in a frozen or replaying plan). x32 exists only for max
  // pooling (average pooling never reads x). Operand addresses are still rebound per run (ADR-0155 Section 5).
  bool staged = false;
  NDArray x32, gradO32, gradI32;
  dnnl::memory::desc xUser, gradOUser, gradIUser;
  dnnl::pooling_forward::primitive_desc forwardPd;
  dnnl::pooling_forward forward;  // max pooling only: produces the argmax workspace
  dnnl::pooling_backward::primitive_desc pd;
  dnnl::pooling_backward primitive;
};

// The ONE forward primitive_desc construction (buildPool builds with it, capability() probes with it). Returns oneDNN's
// own reason when no implementation accepts this geometry and dtype (empty on success, `pd` then holds the descriptor).
std::string probePoolForward(const PoolGeometry& g, dnnl::algorithm mode, DataType storage,
                             dnnl::pooling_forward::primitive_desc& pd) {
  const auto type = onednnUtils::storageType(storage);
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  try {
    pd = dnnl::pooling_forward::primitive_desc(
        engine, dnnl::prop_kind::forward_inference, mode, dnnl::memory::desc(g.xDims, type, g.format),
        dnnl::memory::desc(g.zDims, type, dnnl::memory::format_tag::any), g.strides, g.kernel, g.dilation, g.padding,
        g.paddingR, kernelspec::oneDnnStrictAttr());
  } catch (const dnnl::error& e) {
    return std::string("oneDNN pooling forward: no implementation accepts this ") + DataTypeUtils::asString(storage) +
           " geometry: " + e.what();
  }
  return "";
}

PoolForwardArtifact buildPool(NDArray* x, NDArray* z, const kernelspec::WindowRegion& region, dnnl::algorithm mode) {
  PoolForwardArtifact built;
  const PoolGeometry g = poolGeometry(x, z, region);
  const auto type = onednnUtils::storageType(x->dataType());
  built.xUser = poolUserDesc(*x, g.xDims, type, g);
  built.zUser = poolUserDesc(*z, g.zDims, type, g);
  const std::string refusal = probePoolForward(g, mode, x->dataType(), built.pd);
  if (!refusal.empty()) THROW_EXCEPTION(refusal.c_str());
  built.primitive = dnnl::pooling_forward(built.pd);
  return built;
}

// True when some output cell's window holds no in-range tap (it lies wholly in the padding). Pooling ADR 0181 rule 1
// gives such a cell +0; oneDNN's integer max writes its lowest() seed there. Decidable from the geometry alone.
// Non-const NDArray*, like buildPool above: NDArray::sizeAt is not a const member.
bool poolWindowsCanBeEmpty(NDArray* x, NDArray* z, const kernelspec::WindowRegion& region) {
  const auto extent = [&](NDArray* a, int i) { return a->sizeAt(region.channelsFirst ? 2 + i : 1 + i); };
  for (int i = 0; i < region.spatial; ++i) {
    const LongType in = extent(x, i), out = extent(z, i);
    const LongType k = region.kernel[i], s = region.strides[i], p = region.padsBegin[i], d = region.dilations[i];
    for (LongType o = 0; o < out; ++o) {
      bool anyTap = false;
      for (LongType t = 0; t < k && !anyTap; ++t) {
        const LongType position = o * s - p + t * d;
        anyTap = position >= 0 && position < in;
      }
      if (!anyTap) return true;
    }
  }
  return false;
}

// The dnnl pooling algorithm of a POOL/1 window region (shared by capability() and run()).
dnnl::algorithm poolAlgorithm(const kernelspec::WindowRegion& region) {
  const kernelspec::WindowPoolKind kind = kernelspec::decodeWindowPoolKind(region.excludePad, region.forwardOnly());
  if (!kind.average) return dnnl::algorithm::pooling_max;
  return region.excludePad == 1 ? dnnl::algorithm::pooling_avg_exclude_padding
                                : dnnl::algorithm::pooling_avg_include_padding;
}

// The forward hint and backward primitive descriptor of a pooling backward whose op dtype is `storage`. Both run at
// native's accumulator dtype (AggregateType<T> == DataTypeUtils::accumulatorType): f32 for HALF/BFLOAT16, the storage
// type itself for FLOAT32 (the only other dtype these rows admit), so a gradient element covered by several windows is
// summed in f32 and rounded to storage once. The rows stay storage == compute (windowRegionMapping projects
// compute_type as the pool's own storage type and a pool tuple has no accumulator slot), so the widening lives here, as
// cuDNN's RESAMPLE_COMP_TYPE does (cudnnPrimitives.cu setResampleDescriptorNoThrow).
//
// Every dtype must fold each gradient element in native's ORDER (pooling ADR 0181): ascending (od, oh, ow), in AccT,
// one rounding (convolutions_pooling2d/3dBP.cpp AccT plane), FLOAT32 as much as HALF/BFLOAT16. oneDNN's jit:* backward
// folds a row's windows in descending ow (x64/jit_uni_pool_kernel.cpp:892-918), so every dtype takes simple_nchw /
// simple_nhwc / ref:any, which zero an f32 plane and add f32(d) / num_summands in ascending output order
// (nchw_pooling.cpp:441-582, nhwc_pooling.cpp:487-622, ref_pooling.cpp:200-372). Those implementations need plain
// layouts, so the descriptors pin the operand's own tag instead of `any`; the max forward hint then writes a plain
// workspace that compare_ws accepts. An implementation is accepted by its impl_info_str() prefix, never by exclusion.
//
// Returns the refusal (empty on success): no order-preserving implementation, or none at all, for this geometry.
bool poolBackwardFoldsAscending(const std::string& implementation) {
  return implementation.compare(0, 11, "simple_nchw") == 0 || implementation.compare(0, 11, "simple_nhwc") == 0 ||
         implementation.compare(0, 4, "ref:") == 0;
}

std::string findAscendingPoolBackward(const PoolGeometry& g, dnnl::algorithm mode, DataType storage,
                                      dnnl::pooling_forward::primitive_desc& forwardPd,
                                      dnnl::pooling_backward::primitive_desc& pd) {
  const auto accType = onednnUtils::storageType(DataTypeUtils::accumulatorType(storage));
  const auto layout = g.format;
  const dnnl::memory::desc gradOAny(g.zDims, accType, layout);
  const dnnl::memory::desc gradIAny(g.xDims, accType, layout);
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  try {
    forwardPd = dnnl::pooling_forward::primitive_desc(engine, dnnl::prop_kind::forward, mode,
                                                      dnnl::memory::desc(g.xDims, accType, g.format), gradOAny,
                                                      g.strides, g.kernel, g.dilation, g.padding, g.paddingR,
                                                      kernelspec::oneDnnStrictAttr());
    pd = dnnl::pooling_backward::primitive_desc(engine, mode, gradIAny, gradOAny, g.strides, g.kernel, g.dilation,
                                                g.padding, g.paddingR, forwardPd, kernelspec::oneDnnStrictAttr());
  } catch (const dnnl::error& e) {
    return std::string("oneDNN pooling backward: no implementation accepts this ") + DataTypeUtils::asString(storage) +
           " geometry: " + e.what();
  }
  // Walk oneDNN's own implementation list (cpu_pooling_list.cpp:95-110) to the first ascending-fold entry. next_impl()
  // returns false once the list is exhausted; the artifact then carries the refusal and is never executed.
  while (!poolBackwardFoldsAscending(pd.impl_info_str())) {
    if (!pd.next_impl())
      return "oneDNN pooling backward: no ascending-fold implementation (simple_nchw/simple_nhwc/ref) accepts this " +
             DataTypeUtils::asString(storage) + " geometry";
  }
  return "";
}

// Builds `built` in place at its final cache address (the staging arrays it owns never move).
void buildPoolBackward(PoolBackwardArtifact& built, NDArray* x, NDArray* gradO, NDArray* gradI,
                       const kernelspec::WindowRegion& region, dnnl::algorithm mode) {
  const DataType storage = gradI->dataType();
  const PoolGeometry g = poolGeometry(x, gradO, region);
  built.orderRefusal = findAscendingPoolBackward(g, mode, storage, built.forwardPd, built.pd);
  if (!built.orderRefusal.empty()) return;
  const bool max = mode == dnnl::algorithm::pooling_max;
  NDArray* xIn = x;
  NDArray* gradOIn = gradO;
  NDArray* gradIIn = gradI;
  // HALF/BFLOAT16: every operand is staged to and from f32 with the framework's own exact casts (NDArray::assign:
  // exact widening, one RNE narrowing that keeps subnormals, types/bfloat16.h / types/float16.h). On an ISA without
  // avx512_core / avx2_vnni_2 oneDNN's reference f32 -> bf16 reorder flushes subnormals (oneDNN
  // common/bfloat16.cpp:27-33), so the primitive must only ever see f32. The staging lives on the default context: a
  // block workspace would make it attached, and an artifact outlives its call.
  built.staged = storage == DataType::HALF || storage == DataType::BFLOAT16;
  if (built.staged) {
    const auto shapeOf = [](NDArray* a) {
      std::vector<LongType> shape;
      for (int e = 0; e < a->rankOf(); ++e) shape.push_back(a->sizeAt(e));
      return shape;
    };
    std::vector<LongType> xShape = shapeOf(x);
    std::vector<LongType> gradOShape = shapeOf(gradO);
    LaunchContext* context = LaunchContext::defaultContext();
    if (max) built.x32 = NDArray('c', xShape, DataType::FLOAT32, context);
    built.gradO32 = NDArray('c', gradOShape, DataType::FLOAT32, context);
    built.gradI32 = NDArray('c', xShape, DataType::FLOAT32, context);
    if ((max && built.x32.isAttached()) || built.gradO32.isAttached() || built.gradI32.isAttached())
      THROW_EXCEPTION("oneDNN pooling backward: f32 staging must not be workspace-attached");
    if (max) xIn = &built.x32;
    gradOIn = &built.gradO32;
    gradIIn = &built.gradI32;
  }
  // The user descriptors describe the operands the primitive reads and writes: storage dtype, or the f32 staging.
  const auto type = onednnUtils::storageType(built.staged ? DataType::FLOAT32 : storage);
  if (max) built.xUser = poolUserDesc(*xIn, g.xDims, type, g);
  built.gradOUser = poolUserDesc(*gradOIn, g.zDims, type, g);
  built.gradIUser = poolUserDesc(*gradIIn, g.xDims, type, g);
  if (max) built.forward = dnnl::pooling_forward(built.forwardPd);
  built.primitive = dnnl::pooling_backward(built.pd);
}

// The window region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::WindowRegion& windowRegion(const ResolvedProgramCall& call, kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::WindowRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeWindowRegion(c); });
}

// The NORM/1 region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::NormRegion& normRegion(const ResolvedProgramCall& call, kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::NormRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeNormRegion(c); });
}

class OneDnnPoolingPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDNN pooling"; }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::WindowRegion& region = windowRegion(call, state);
    if (!region.ok()) return region.reason;
    // The central kernelspec::decodeWindowPoolKind, not `call.entry` string
    // matching.
    const bool backward = kernelspec::decodeWindowPoolKind(region.excludePad, region.forwardOnly()).backward;
    if (outputs.size() != 1 || inputs.size() != (backward ? 2u : 1u))
      return "oneDNN POOL needs exactly one result and one (two for backward) data operand(s)";
    NDArray* x = inputs[0];
    if (x->isEmpty() || outputs[0]->isEmpty()) return "pooling operand is empty";
    const std::string rejection = poolAdmissionRejection(region, x);
    if (!rejection.empty()) return rejection;
    // Pooling ADR 0181 rule 5: native's max is NaN-first (the first NaN wins with its own bits) and an all -inf window
    // pools to -inf. oneDNN's max seeds lowest() and compares with a strict `>` (nchw_pooling.cpp:111/187), so it drops
    // every NaN and turns an all -inf window into the seed: a float MAX_POOL / MAX_POOL_BP stays a native slot region
    // until the per-tap fold composition lands. The decline is by op and dtype, never by data value. An integer max has
    // no NaN and the same first-tap-wins ties; it differs only on a window wholly in the padding (rule 1 writes +0,
    // oneDNN writes its lowest() seed), which the geometry decides.
    if (!kernelspec::decodeWindowPoolKind(region.excludePad, region.forwardOnly()).average) {
      if (kernelspec::elementTypeInfo(x->dataType()).isFloat())
        return "oneDNN max pooling seeds lowest() and ignores NaN (pooling ADR 0181 rule 5)";
      if (!backward && poolWindowsCanBeEmpty(x, outputs[0], region))
        return "oneDNN max pooling writes its lowest() seed for a window wholly in the padding; native writes +0 "
               "(pooling ADR 0181 rule 1)";
    }
    const DataType storage = outputs[0]->dataType();
    // The implementation oneDNN selects depends on the geometry and dtype, so it is asked per call (the reorder-cast
    // precedent, onednnIdiomPrimitives.cpp): backward needs an ascending-fold implementation, forward any
    // implementation at all. Only the descriptors are probed: no staging is allocated here.
    if (!backward) {
      dnnl::pooling_forward::primitive_desc pd;
      return probePoolForward(poolGeometry(x, outputs[0], region), poolAlgorithm(region), storage, pd);
    }
    dnnl::pooling_forward::primitive_desc forwardPd;
    dnnl::pooling_backward::primitive_desc pd;
    return findAscendingPoolBackward(poolGeometry(x, inputs[1], region), poolAlgorithm(region), storage, forwardPd,
                                     pd);
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::WindowRegion& region = windowRegion(call, state);
    // The central kernelspec::decodeWindowPoolKind, not `call.entry` string
    // matching.
    const kernelspec::WindowPoolKind kind = kernelspec::decodeWindowPoolKind(region.excludePad, region.forwardOnly());
    const bool backward = kind.backward;
    const dnnl::algorithm mode = poolAlgorithm(region);
    auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    dnnl::stream& stream = onednnUtils::threadStream();
    std::unordered_map<int, dnnl::memory> args;
    NDArray* x = inputs[0];

    if (!backward) {
      NDArray* z = outputs[0];
      PoolForwardArtifact& artifact = _forward.getOrBuild(call, [&]() { return buildPool(x, z, region, mode); });
      onednnUtils::loadDataToMklStream(*x, engine, stream, artifact.xUser, artifact.pd.src_desc(), args[DNNL_ARG_SRC]);
      auto zMem =
          onednnUtils::loadDataToMklStream(*z, engine, stream, artifact.zUser, artifact.pd.dst_desc(), args[DNNL_ARG_DST]);
      artifact.primitive.execute(stream, args);
      if (artifact.pd.dst_desc() != zMem.get_desc())
        dnnl::reorder(args[DNNL_ARG_DST], zMem, kernelspec::oneDnnStrictAttr())
            .execute(stream, args[DNNL_ARG_DST], zMem);
      stream.wait();
      return Status::OK;
    }

    NDArray* gradO = inputs[1];
    NDArray* gradI = outputs[0];
    PoolBackwardArtifact& artifact = _backward.getOrBuild(
        call, [&](PoolBackwardArtifact& built) { buildPoolBackward(built, x, gradO, gradI, region, mode); });
    // Fail-closed backstop; capability() already returned this refusal for the call.
    if (!artifact.orderRefusal.empty()) THROW_EXCEPTION(artifact.orderRefusal.c_str());
    NDArray* xIn = x;
    NDArray* gradOIn = gradO;
    NDArray* gradIOut = gradI;
    if (artifact.staged) {
      // HALF/BFLOAT16: widen into the artifact's f32 staging (exact; no allocation per run).
      if (mode == dnnl::algorithm::pooling_max) {
        artifact.x32.assign(x);
        xIn = &artifact.x32;
      }
      artifact.gradO32.assign(gradO);
      gradOIn = &artifact.gradO32;
      gradIOut = &artifact.gradI32;
    }
    onednnUtils::loadDataToMklStream(*gradOIn, engine, stream, artifact.gradOUser, artifact.pd.diff_dst_desc(),
                                     args[DNNL_ARG_DIFF_DST]);
    auto gradIMem = onednnUtils::loadDataToMklStream(*gradIOut, engine, stream, artifact.gradIUser,
                                                     artifact.pd.diff_src_desc(), args[DNNL_ARG_DIFF_SRC]);
    if (mode == dnnl::algorithm::pooling_max) {
      // Max pooling's backward reads the argmax workspace its forward writes.
      onednnUtils::loadDataToMklStream(*xIn, engine, stream, artifact.xUser, artifact.forwardPd.src_desc(),
                                       args[DNNL_ARG_SRC]);
      args[DNNL_ARG_DST] = dnnl::memory(artifact.forwardPd.dst_desc(), engine);
      args[DNNL_ARG_WORKSPACE] = dnnl::memory(artifact.forwardPd.workspace_desc(), engine);
      artifact.forward.execute(stream, args);
    }
    artifact.primitive.execute(stream, args);
    if (artifact.pd.diff_src_desc() != gradIMem.get_desc())
      dnnl::reorder(args[DNNL_ARG_DIFF_SRC], gradIMem, kernelspec::oneDnnStrictAttr())
          .execute(stream, args[DNNL_ARG_DIFF_SRC], gradIMem);
    stream.wait();
    // The one f32 -> storage rounding: native's own cast (RNE, subnormals kept), through gradI's own strides.
    if (artifact.staged) gradI->assign(&artifact.gradI32);
    return Status::OK;
  }

 private:
  kernelspec::DelegationArtifactCache<PoolForwardArtifact> _forward;
  kernelspec::DelegationArtifactCache<PoolBackwardArtifact> _backward;
};

// ============================================================================
// Softmax primitive (NORM/1 SOFTMAX/LOG_SOFTMAX/SOFTMAX_BP): dnnl softmax
// forward/backward.
// ============================================================================

dnnl::memory::desc normUserDesc(NDArray& array, const dnnl::memory::dims& dims, dnnl::memory::data_type type) {
  dnnl::memory::desc md(dims, type, onednnUtils::getFormat(array));
  onednnUtils::setBlockStrides(array, md);
  return md;
}

// Built softmax primitives (descriptors only, never a buffer), reused through
// DelegationArtifactCache by call fingerprint.
struct SoftmaxForwardArtifact {
  dnnl::memory::desc xUser, zUser;
  dnnl::softmax_forward::primitive_desc pd;
  dnnl::softmax_forward primitive;
  size_t scratchBytes = 0;
  dnnl::memory scratchMem;
};

struct SoftmaxBackwardArtifact {
  dnnl::memory::desc sUser, gradOUser, gradIUser;
  dnnl::softmax_backward::primitive_desc pd;
  dnnl::softmax_backward primitive;
};

SoftmaxForwardArtifact buildSoftmax(NDArray* x, NDArray* z, LongType axis, bool logarithmic) {
  SoftmaxForwardArtifact built;
  const dnnl::memory::dims shape = *x->getShapeAsFlatVector();
  const auto type = onednnUtils::storageType(x->dataType());
  built.xUser = normUserDesc(*x, shape, type);
  built.zUser = normUserDesc(*z, shape, type);
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::primitive_attr attr = kernelspec::oneDnnStrictAttr();
  attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
  built.pd = dnnl::softmax_forward::primitive_desc(
      engine, dnnl::prop_kind::forward_inference,
      logarithmic ? dnnl::algorithm::softmax_log : dnnl::algorithm::softmax_accurate, built.xUser, built.zUser,
      static_cast<int>(axis), attr);
  built.primitive = dnnl::softmax_forward(built.pd);
  const auto spDesc = built.pd.scratchpad_desc();
  built.scratchBytes = spDesc.get_size();
  if (built.scratchBytes > 0) built.scratchMem = dnnl::memory(spDesc, engine, DNNL_MEMORY_NONE);
  return built;
}

void runSoftmax(SoftmaxForwardArtifact& artifact, NDArray* x, NDArray* z) {
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  std::unordered_map<int, dnnl::memory> args;
  dnnl::stream& stream = onednnUtils::threadStream();
  std::vector<uint8_t> transientSp;
  onednnUtils::loadDataToMklStream(*x, engine, stream, artifact.xUser, artifact.pd.src_desc(), args[DNNL_ARG_SRC]);
  auto zMem =
      onednnUtils::loadDataToMklStream(*z, engine, stream, artifact.zUser, artifact.pd.dst_desc(), args[DNNL_ARG_DST]);
  if (artifact.scratchBytes > 0) {
    artifact.scratchMem.set_data_handle(
        oneDnnSharedPrimitiveScratchpad().acquire(artifact.scratchBytes, transientSp));
    args[DNNL_ARG_SCRATCHPAD] = artifact.scratchMem;
  }
  artifact.primitive.execute(stream, args);
  if (artifact.pd.dst_desc() != zMem.get_desc())
    dnnl::reorder(args[DNNL_ARG_DST], zMem, kernelspec::oneDnnStrictAttr()).execute(stream, args[DNNL_ARG_DST], zMem);
  stream.wait();
}

SoftmaxBackwardArtifact buildSoftmaxBackward(NDArray* s, NDArray* gradO, NDArray* gradI, LongType axis) {
  SoftmaxBackwardArtifact built;
  const dnnl::memory::dims shape = *s->getShapeAsFlatVector();
  const auto type = onednnUtils::storageType(s->dataType());
  built.sUser = normUserDesc(*s, shape, type);
  built.gradOUser = normUserDesc(*gradO, shape, type);
  built.gradIUser = normUserDesc(*gradI, shape, type);
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::softmax_forward::primitive_desc hint(engine, dnnl::prop_kind::forward_training,
                                             dnnl::algorithm::softmax_accurate, built.sUser, built.sUser,
                                             static_cast<int>(axis), kernelspec::oneDnnStrictAttr());
  built.pd = dnnl::softmax_backward::primitive_desc(engine, dnnl::algorithm::softmax_accurate, built.gradIUser,
                                                    built.gradOUser, built.sUser, static_cast<int>(axis), hint,
                                                    kernelspec::oneDnnStrictAttr());
  built.primitive = dnnl::softmax_backward(built.pd);
  return built;
}

void runSoftmaxBackward(SoftmaxBackwardArtifact& artifact, NDArray* s, NDArray* gradO, NDArray* gradI) {
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  std::unordered_map<int, dnnl::memory> args;
  dnnl::stream& stream = onednnUtils::threadStream();
  onednnUtils::loadDataToMklStream(*s, engine, stream, artifact.sUser, artifact.pd.dst_desc(), args[DNNL_ARG_DST]);
  onednnUtils::loadDataToMklStream(*gradO, engine, stream, artifact.gradOUser, artifact.pd.diff_dst_desc(),
                                   args[DNNL_ARG_DIFF_DST]);
  auto gradIMem = onednnUtils::loadDataToMklStream(*gradI, engine, stream, artifact.gradIUser,
                                                   artifact.pd.diff_src_desc(), args[DNNL_ARG_DIFF_SRC]);
  artifact.primitive.execute(stream, args);
  if (artifact.pd.diff_src_desc() != gradIMem.get_desc())
    dnnl::reorder(args[DNNL_ARG_DIFF_SRC], gradIMem, kernelspec::oneDnnStrictAttr())
        .execute(stream, args[DNNL_ARG_DIFF_SRC], gradIMem);
  stream.wait();
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static __attribute__((target("avx2"))) bool fastSoftmaxRowPrepAvx2F32_(
    const float* xRow, float* zRow, LongType length, float negDom, float& outMax, bool& outAnyBelow) {
  __m256 vMax = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
  __m256 vNanAcc = _mm256_setzero_ps();
  LongType j = 0;
  for (; j + 8 <= length; j += 8) {
    const __m256 v = _mm256_loadu_ps(xRow + j);
    vNanAcc = _mm256_or_ps(vNanAcc, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
    vMax = _mm256_max_ps(vMax, v);
  }
  if (_mm256_movemask_ps(vNanAcc) != 0) return false;
  alignas(32) float maxBuf[8];
  _mm256_store_ps(maxBuf, vMax);
  float maxVal = maxBuf[0];
  for (int k = 1; k < 8; ++k) {
    if (maxBuf[k] > maxVal) maxVal = maxBuf[k];
  }
  for (; j < length; ++j) {
    const float v = xRow[j];
    if (v != v) return false;
    if (v > maxVal) maxVal = v;
  }
  if (!std::isfinite(maxVal)) return false;
  outMax = maxVal;

  const __m256 vMaxSplat = _mm256_set1_ps(maxVal);
  const __m256 vNegDom = _mm256_set1_ps(negDom);
  __m256 vBelowAcc = _mm256_setzero_ps();
  j = 0;
  for (; j + 8 <= length; j += 8) {
    const __m256 shift = _mm256_sub_ps(_mm256_loadu_ps(xRow + j), vMaxSplat);
    vBelowAcc = _mm256_or_ps(vBelowAcc, _mm256_cmp_ps(shift, vNegDom, _CMP_LT_OQ));
    _mm256_storeu_ps(zRow + j, shift);
  }
  bool anyBelow = (_mm256_movemask_ps(vBelowAcc) != 0);
  for (; j < length; ++j) {
    const float shift = xRow[j] - maxVal;
    if (shift < negDom) anyBelow = true;
    zRow[j] = shift;
  }
  outAnyBelow = anyBelow;
  return true;
}

static __attribute__((target("avx2"))) void fastSoftmaxRowMaskZeroAvx2F32_(
    const float* xRow, float* zRow, LongType length, float maxVal, float negDom) {
  const __m256 vMax = _mm256_set1_ps(maxVal);
  const __m256 vNegDom = _mm256_set1_ps(negDom);
  const __m256 vZero = _mm256_setzero_ps();
  LongType j = 0;
  for (; j + 8 <= length; j += 8) {
    const __m256 shift = _mm256_sub_ps(_mm256_loadu_ps(xRow + j), vMax);
    const __m256 mask = _mm256_cmp_ps(shift, vNegDom, _CMP_LT_OQ);
    const __m256 cur = _mm256_loadu_ps(zRow + j);
    _mm256_storeu_ps(zRow + j, _mm256_blendv_ps(cur, vZero, mask));
  }
  for (; j < length; ++j) {
    if ((xRow[j] - maxVal) < negDom) zRow[j] = 0.0f;
  }
}

static __attribute__((target("avx2"))) SD_INLINE float fastSoftmaxTreeSum32Avx2_(const float* p) {
  const __m256 a0 = _mm256_add_ps(_mm256_load_ps(p + 0), _mm256_load_ps(p + 16));
  const __m256 a1 = _mm256_add_ps(_mm256_load_ps(p + 8), _mm256_load_ps(p + 24));
  const __m256 b = _mm256_add_ps(a0, a1);
  const __m128 c = _mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps(b, 1));
  const __m128 d = _mm_add_ps(c, _mm_movehl_ps(c, c));
  return _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps(d, d, 1)));
}

static __attribute__((target("avx2"))) float fastSoftmaxRowBlockSumAvx2F32_(
    const float* zRow, LongType length, int lanes, int group) {
  const __m256 vZero = _mm256_setzero_ps();
  if (length <= 32 && lanes == 32 && group == 32) {
    alignas(32) float buf[32];
    _mm256_store_ps(buf + 0, vZero);
    _mm256_store_ps(buf + 8, vZero);
    _mm256_store_ps(buf + 16, vZero);
    _mm256_store_ps(buf + 24, vZero);
    LongType j = 0;
    for (; j + 8 <= length; j += 8) _mm256_store_ps(buf + j, _mm256_loadu_ps(zRow + j));
    for (; j < length; ++j) buf[j] = zRow[j];
    return fastSoftmaxTreeSum32Avx2_(buf);
  }
  alignas(32) float partials[sd::ops::helpers::kRowBlockFoldMaxLanes];
  for (int l = 0; l < lanes; l += 8) _mm256_store_ps(partials + l, vZero);
  LongType base = 0;
  for (; base + lanes <= length; base += lanes) {
    const float* chunk = zRow + base;
    for (int l = 0; l < lanes; l += 8) {
      _mm256_store_ps(partials + l, _mm256_add_ps(_mm256_load_ps(partials + l), _mm256_loadu_ps(chunk + l)));
    }
  }
  const int rem = static_cast<int>(length - base);
  if (rem > 0) {
    const float* chunk = zRow + base;
    int l = 0;
    for (; l + 8 <= rem; l += 8) {
      _mm256_store_ps(partials + l, _mm256_add_ps(_mm256_load_ps(partials + l), _mm256_loadu_ps(chunk + l)));
    }
    for (; l < rem; ++l) partials[l] = partials[l] + chunk[l];
  }
  const int groups = lanes / group;
  if (group == 32) {
    alignas(32) float groupTotals[32];
    for (int g = 0; g < 32; g += 8) _mm256_store_ps(groupTotals + g, vZero);
    for (int g = 0; g < groups; ++g) groupTotals[g] = fastSoftmaxTreeSum32Avx2_(partials + g * 32);
    return fastSoftmaxTreeSum32Avx2_(groupTotals);
  }
  auto addF = [](float a, float b) { return a + b; };
  for (int g = 0; g < groups; ++g) sd::ops::helpers::rowBlockTreeMerge(partials + g * group, group / 2, addF);
  float groupTotals[sd::ops::helpers::kRowBlockFoldMaxLanes];
  for (int g = 0; g < group; ++g) groupTotals[g] = 0.0f;
  for (int g = 0; g < groups; ++g) groupTotals[g] = partials[g * group];
  sd::ops::helpers::rowBlockTreeMerge(groupTotals, group / 2, addF);
  return groupTotals[0];
}

static __attribute__((target("avx2"))) void fastSoftmaxRowDivAvx2F32_(
    float* zRow, LongType length, float sum) {
  const __m256 vSum = _mm256_set1_ps(sum);
  LongType j = 0;
  for (; j + 16 <= length; j += 16) {
    _mm256_storeu_ps(zRow + j, _mm256_div_ps(_mm256_loadu_ps(zRow + j), vSum));
    _mm256_storeu_ps(zRow + j + 8, _mm256_div_ps(_mm256_loadu_ps(zRow + j + 8), vSum));
  }
  for (; j + 8 <= length; j += 8) {
    _mm256_storeu_ps(zRow + j, _mm256_div_ps(_mm256_loadu_ps(zRow + j), vSum));
  }
  for (; j < length; ++j) zRow[j] /= sum;
}
#elif defined(__aarch64__)
static SD_INLINE float fastSoftmaxTreeSum32Neon_(const float* p) {
  const float32x4_t a0 = vaddq_f32(vld1q_f32(p + 0), vld1q_f32(p + 16));
  const float32x4_t a1 = vaddq_f32(vld1q_f32(p + 4), vld1q_f32(p + 20));
  const float32x4_t a2 = vaddq_f32(vld1q_f32(p + 8), vld1q_f32(p + 24));
  const float32x4_t a3 = vaddq_f32(vld1q_f32(p + 12), vld1q_f32(p + 28));
  const float32x4_t b0 = vaddq_f32(a0, a2);
  const float32x4_t b1 = vaddq_f32(a1, a3);
  const float32x4_t c = vaddq_f32(b0, b1);
  const float32x2_t d = vadd_f32(vget_low_f32(c), vget_high_f32(c));
  return vget_lane_f32(d, 0) + vget_lane_f32(d, 1);
}

static float fastSoftmaxRowBlockSumNeonF32_(const float* zRow, LongType length, int lanes, int group) {
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  if (length <= 32 && lanes == 32 && group == 32) {
    alignas(16) float buf[32];
    for (int k = 0; k < 32; k += 4) vst1q_f32(buf + k, vZero);
    LongType j = 0;
    for (; j + 4 <= length; j += 4) vst1q_f32(buf + j, vld1q_f32(zRow + j));
    for (; j < length; ++j) buf[j] = zRow[j];
    return fastSoftmaxTreeSum32Neon_(buf);
  }
  alignas(16) float partials[sd::ops::helpers::kRowBlockFoldMaxLanes];
  for (int l = 0; l < lanes; l += 4) vst1q_f32(partials + l, vZero);
  LongType base = 0;
  for (; base + lanes <= length; base += lanes) {
    const float* chunk = zRow + base;
    for (int l = 0; l < lanes; l += 4) {
      vst1q_f32(partials + l, vaddq_f32(vld1q_f32(partials + l), vld1q_f32(chunk + l)));
    }
  }
  const int rem = static_cast<int>(length - base);
  if (rem > 0) {
    const float* chunk = zRow + base;
    int l = 0;
    for (; l + 4 <= rem; l += 4) {
      vst1q_f32(partials + l, vaddq_f32(vld1q_f32(partials + l), vld1q_f32(chunk + l)));
    }
    for (; l < rem; ++l) partials[l] = partials[l] + chunk[l];
  }
  const int groups = lanes / group;
  if (group == 32) {
    alignas(16) float groupTotals[32];
    for (int g = 0; g < 32; g += 4) vst1q_f32(groupTotals + g, vZero);
    for (int g = 0; g < groups; ++g) groupTotals[g] = fastSoftmaxTreeSum32Neon_(partials + g * 32);
    return fastSoftmaxTreeSum32Neon_(groupTotals);
  }
  auto addF = [](float a, float b) { return a + b; };
  for (int g = 0; g < groups; ++g) sd::ops::helpers::rowBlockTreeMerge(partials + g * group, group / 2, addF);
  float groupTotals[sd::ops::helpers::kRowBlockFoldMaxLanes];
  for (int g = 0; g < group; ++g) groupTotals[g] = 0.0f;
  for (int g = 0; g < groups; ++g) groupTotals[g] = partials[g * group];
  sd::ops::helpers::rowBlockTreeMerge(groupTotals, group / 2, addF);
  return groupTotals[0];
}
#endif

static void fastSoftmaxRowF32_(const float* xRow, float* zRow, LongType length,
                               const kernelspec::ReduceBlock& block, bool useAvx2) {
  const float negDom = static_cast<float>(-kernelspec::kSoftmaxExpDomain);
  float maxVal = -std::numeric_limits<float>::infinity();
  bool anyBelow = false;
  bool fastOk = false;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (useAvx2) {
    fastOk = fastSoftmaxRowPrepAvx2F32_(xRow, zRow, length, negDom, maxVal, anyBelow);
  } else
#endif
  {
    (void)useAvx2;
    bool hasNan = false;
    for (LongType j = 0; j < length; ++j) {
      const float v = xRow[j];
      if (v != v) { hasNan = true; break; }
      if (v > maxVal) maxVal = v;
    }
    if (!hasNan && std::isfinite(maxVal)) {
      for (LongType j = 0; j < length; ++j) {
        const float shift = xRow[j] - maxVal;
        if (shift < negDom) anyBelow = true;
        zRow[j] = shift;
      }
      fastOk = true;
    }
  }
  if (!fastOk) {
    sd::ops::helpers::softmaxnumerics::boundedRow(xRow, 1, zRow, 1, length, false);
    return;
  }

  sd::ops::helpers::fusedUnaryExpRangeF32(zRow, zRow, 0, length);

  if (anyBelow) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2) {
      fastSoftmaxRowMaskZeroAvx2F32_(xRow, zRow, length, maxVal, negDom);
    } else
#endif
    {
      for (LongType j = 0; j < length; ++j) {
        if ((xRow[j] - maxVal) < negDom) zRow[j] = 0.0f;
      }
    }
  }

  float sum = 0.0f;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (useAvx2) {
    sum = fastSoftmaxRowBlockSumAvx2F32_(zRow, length, static_cast<int>(block.lanes), static_cast<int>(block.group));
  } else
#elif defined(__aarch64__)
  sum = fastSoftmaxRowBlockSumNeonF32_(zRow, length, static_cast<int>(block.lanes), static_cast<int>(block.group));
  if (false)
#endif
  {
    auto add = [](float a, float b) { return a + b; };
    sum = sd::ops::helpers::rowBlockFold<float>(
        length, block, 0.0f, [zRow](LongType j) { return zRow[j]; }, add, add);
  }
  const float sumFloor = static_cast<float>(kernelspec::kRowSoftmaxSumFloor);
  if (sum < sumFloor) sum = sumFloor;

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (useAvx2) {
    fastSoftmaxRowDivAvx2F32_(zRow, length, sum);
    return;
  }
#elif defined(__aarch64__)
  const float32x4_t vSum = vdupq_n_f32(sum);
  LongType j = 0;
  for (; j + 8 <= length; j += 8) {
    vst1q_f32(zRow + j, vdivq_f32(vld1q_f32(zRow + j), vSum));
    vst1q_f32(zRow + j + 4, vdivq_f32(vld1q_f32(zRow + j + 4), vSum));
  }
  for (; j + 4 <= length; j += 4) {
    vst1q_f32(zRow + j, vdivq_f32(vld1q_f32(zRow + j), vSum));
  }
  for (; j < length; ++j) zRow[j] /= sum;
  return;
#endif
  for (LongType j = 0; j < length; ++j) zRow[j] /= sum;
}

static void fastSoftmaxRowsRangeF32_(const float* xBase, float* zBase, LongType rStart, LongType rStop,
                                     LongType length, const kernelspec::ReduceBlock& block, bool useAvx2) {
  if (length <= 64 && (rStop - rStart) >= 4) {
    const float negDom = static_cast<float>(-kernelspec::kSoftmaxExpDomain);
    const float sumFloor = static_cast<float>(kernelspec::kRowSoftmaxSumFloor);
    const int lanes = static_cast<int>(block.lanes);
    const int group = static_cast<int>(block.group);
    constexpr LongType kMaxStripRows = 64;
    const LongType stripRows = std::min<LongType>(kMaxStripRows, std::max<LongType>(4, 2048 / std::max<LongType>(1, length)));
    float rowMax[kMaxStripRows];
    uint8_t rowBelow[kMaxStripRows];
    for (LongType r0 = rStart; r0 < rStop; r0 += stripRows) {
      const LongType cnt = std::min<LongType>(stripRows, rStop - r0);
      bool allFast = true;
      for (LongType i = 0; i < cnt; ++i) {
        const float* xr = xBase + (r0 + i) * length;
        float* zr = zBase + (r0 + i) * length;
        float mv = -std::numeric_limits<float>::infinity();
        bool ab = false;
        bool ok = false;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (useAvx2) {
          ok = fastSoftmaxRowPrepAvx2F32_(xr, zr, length, negDom, mv, ab);
        } else
#endif
        {
          bool hasNan = false;
          for (LongType j = 0; j < length; ++j) {
            const float v = xr[j];
            if (v != v) { hasNan = true; break; }
            if (v > mv) mv = v;
          }
          if (!hasNan && std::isfinite(mv)) {
            for (LongType j = 0; j < length; ++j) {
              const float shift = xr[j] - mv;
              if (shift < negDom) ab = true;
              zr[j] = shift;
            }
            ok = true;
          }
        }
        if (!ok) {
          allFast = false;
          break;
        }
        rowMax[i] = mv;
        rowBelow[i] = ab ? 1 : 0;
      }
      if (!allFast) {
        for (LongType i = 0; i < cnt; ++i) {
          fastSoftmaxRowF32_(xBase + (r0 + i) * length, zBase + (r0 + i) * length, length, block, useAvx2);
        }
        continue;
      }
      // Single contiguous SIMD exp across the entire L1-hot strip (eliminates cnt-fold per-row scalar tails & call overhead).
      sd::ops::helpers::fusedUnaryExpRangeF32(zBase + r0 * length, zBase + r0 * length, 0, cnt * length);
      for (LongType i = 0; i < cnt; ++i) {
        const float* xr = xBase + (r0 + i) * length;
        float* zr = zBase + (r0 + i) * length;
        if (rowBelow[i]) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          if (useAvx2) {
            fastSoftmaxRowMaskZeroAvx2F32_(xr, zr, length, rowMax[i], negDom);
          } else
#endif
          {
            for (LongType j = 0; j < length; ++j) {
              if ((xr[j] - rowMax[i]) < negDom) zr[j] = 0.0f;
            }
          }
        }
        float sum = 0.0f;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (useAvx2) {
          sum = fastSoftmaxRowBlockSumAvx2F32_(zr, length, lanes, group);
        } else
#elif defined(__aarch64__)
        sum = fastSoftmaxRowBlockSumNeonF32_(zr, length, lanes, group);
        if (false)
#endif
        {
          auto add = [](float a, float b) { return a + b; };
          sum = sd::ops::helpers::rowBlockFold<float>(
              length, block, 0.0f, [zr](LongType j) { return zr[j]; }, add, add);
        }
        if (sum < sumFloor) sum = sumFloor;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (useAvx2) {
          fastSoftmaxRowDivAvx2F32_(zr, length, sum);
          continue;
        }
#elif defined(__aarch64__)
        const float32x4_t vSum = vdupq_n_f32(sum);
        LongType j = 0;
        for (; j + 8 <= length; j += 8) {
          vst1q_f32(zr + j, vdivq_f32(vld1q_f32(zr + j), vSum));
          vst1q_f32(zr + j + 4, vdivq_f32(vld1q_f32(zr + j + 4), vSum));
        }
        for (; j + 4 <= length; j += 4) {
          vst1q_f32(zr + j, vdivq_f32(vld1q_f32(zr + j), vSum));
        }
        for (; j < length; ++j) zr[j] /= sum;
        continue;
#endif
        for (LongType j = 0; j < length; ++j) zr[j] /= sum;
      }
    }
    return;
  }
  for (LongType r = rStart; r < rStop; ++r) {
    fastSoftmaxRowF32_(xBase + r * length, zBase + r * length, length, block, useAvx2);
  }
}

static bool tryRunFastSoftmaxLastAxisF32_(NDArray* x, NDArray* z, LongType axis) {
  if (x == nullptr || z == nullptr || x->isEmpty() || z->isEmpty()) return false;
  if (x->dataType() != DataType::FLOAT32 || z->dataType() != DataType::FLOAT32) return false;
  const int rank = x->rankOf();
  if (rank <= 0 || axis != rank - 1) return false;
  if (x->dataBuffer() == z->dataBuffer()) return false;
  if (!shape::isDenseRowMajor(x->shapeInfo()) || !shape::isDenseRowMajor(z->shapeInfo())) return false;
  const LongType length = x->sizeAt(rank - 1);
  if (length <= 0) return false;
  const LongType totalElems = x->lengthOf();
  const LongType numRows = totalElems / length;
  if (numRows <= 0) return false;

  const float* xBase = x->bufferAsT<float>();
  float* zBase = z->bufferAsT<float>();
  const kernelspec::ReduceBlock block = kernelspec::resolveReduceBlock(kernelspec::softmaxRowBlock(), length);
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  const bool useAvx2 = primHasAvx2_();
#else
  const bool useAvx2 = false;
#endif

  auto runRows = [&](LongType rStart, LongType rStop) {
    fastSoftmaxRowsRangeF32_(xBase, zBase, rStart, rStop, length, block, useAvx2);
  };

  if (numRows <= 1 || totalElems <= 2048) {
    runRows(0, numRows);
    return true;
  }

  const LongType envMax = std::max<LongType>(1, static_cast<LongType>(Environment::getInstance().maxMasterThreads()));
  const LongType physMax = std::min<LongType>(16, envMax);
  const bool useDecode = (totalElems <= 65536);
  const LongType cap = useDecode ? std::min<LongType>(physMax, std::max<LongType>(1, sd::detail::cpuDecodeSpinPoolMaxThreads()))
                                 : std::min<LongType>(physMax, std::max<LongType>(1, sd::detail::cpuWideSpinPoolMaxThreads()));
  const int workers = static_cast<int>(std::min<LongType>({numRows, cap, std::max<LongType>(2, totalElems / 2048)}));
  bool ranSpin = false;
  if (workers > 1) {
    struct SmCtx {
      decltype(runRows)* fn;
      LongType total;
      int workers;
    } sctx{&runRows, numRows, workers};
    auto spinFn = +[](int tid, void* raw) {
      const auto* c = static_cast<const SmCtx*>(raw);
      const LongType base = c->total / c->workers;
      const LongType rem = c->total % c->workers;
      const LongType st = tid * base + (tid < rem ? tid : rem);
      const LongType en = st + base + (tid < rem ? 1 : 0);
      if (st < en) (*c->fn)(st, en);
    };
    ranSpin = useDecode ? sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &sctx)
                        : sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &sctx);
  }
  if (!ranSpin) {
    auto parallelBody = PRAGMA_THREADS_FOR { runRows(start, stop); };
    samediff::Threads::parallel_tad(parallelBody, 0, numRows, 1, std::min<LongType>(numRows, physMax));
  }
  return true;
}

class OneDnnSoftmaxPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDNN softmax"; }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::NormRegion& region = normRegion(call, state);
    if (!region.ok()) return region.reason;
    NDArray* x = inputs.at(0);
    NDArray* z = outputs.at(0);
    if (x->rankOf() > DNNL_MAX_NDIMS) return "oneDNN softmax takes rank <= DNNL_MAX_NDIMS (12)";
    using Kind = kernelspec::NormRegionKind;
    if (region.kind == Kind::SOFTMAX_BP) {
      NDArray* gradO = inputs.at(1);
      NDArray* s = inputs.at(2);
      // Dims only: every operand carries its own strides and storage type in its memory desc.
      if (!s->isSameShape(*x) || !gradO->isSameShape(*x) || !z->isSameShape(*x))
        return "oneDNN softmax backward needs x, gradO, the forward output and gradI of one shape";
      return onednnUtils::operandRejection("ONEDNN SOFTMAX_BP", kernelspec::OneDnnTypeCheck::DATA_TYPE, {x, gradO, s, z});
    }
    return onednnUtils::operandRejection("ONEDNN SOFTMAX", kernelspec::OneDnnTypeCheck::DATA_TYPE, {x, z});
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::NormRegion& region = normRegion(call, state);
    using Kind = kernelspec::NormRegionKind;
    if (region.kind == Kind::SOFTMAX_BP) {
      SoftmaxBackwardArtifact& artifact = _backward.getOrBuild(
          call, [&]() { return buildSoftmaxBackward(inputs[2], inputs[1], outputs[0], region.axes[0]); });
      runSoftmaxBackward(artifact, inputs[2], inputs[1], outputs[0]);
    } else {
      const bool logarithmic = region.kind == Kind::LOG_SOFTMAX;
      if (!logarithmic && tryRunFastSoftmaxLastAxisF32_(inputs[0], outputs[0], region.axes[0])) {
        return Status::OK;
      }
      const auto vendor = [&]() {
        SoftmaxForwardArtifact& artifact = _forward.getOrBuild(
            call, [&]() { return buildSoftmax(inputs[0], outputs[0], region.axes[0], logarithmic); });
        runSoftmax(artifact, inputs[0], outputs[0]);
      };
      // Row fix-up (VendorNativeFixup.h): oneDNN's jit exp flushes a shift below -86.989 to 0 and picks its
      // own convention for a non-finite element, where native's row contract (RowSoftmaxTemplates.h) bounds
      // the exponential at sd_exp's domain edge (|shift| <= 88) and keeps e^shift for every shift above it.
      // oneDnnSoftmaxRowTrusted trusts only a row oneDNN computes in its unflushed range: every element finite,
      // the spread min - max >= kOneDnnExpUnflushedFloor, and the smallest quotient e^spread / length still
      // FLOAT32-normal. (softmaxnumerics::rowHasBoundedExponential is NOT that test: it flags |shift| > 88 only,
      // so a row whose most negative shift is in [-88, -86.989) would pass it while oneDNN flushes it.) Every
      // other row is recomputed by softmaxnumerics::boundedRow, the native CPU softmax's own per-row body
      // (rows<T> is boundedRow per TAD row), so it is native's result bit for bit. That includes the NaN payload
      // of a row holding non-finite elements (an all-NaN row with different payloads, INC-5d5ab7ac4f51): such a
      // row always takes boundedRow, never the vendor, and boundedRow is the very fold native runs for it --
      // helpers::softmax_ -> softmaxnumerics::rows -> boundedRow, threaded only ACROSS rows (parallel_tad), the
      // row's max and sum folded by rowBlockFold (RowBlockFold.h), a sequential block fold with no
      // thread-partitioned variant.
      vendorfixup::dispatchFloatStorage(inputs[0]->dataType(), [&](auto tag) {
        using T = decltype(tag);
        vendorfixup::fixupRowsAliasSafe<T>(
            *inputs[0], *outputs[0], static_cast<int>(region.axes[0]),
            [](const T* row, LongType stride, LongType length) {
              return oneDnnSoftmaxRowTrusted<T>(row, stride, length);
            },
            [logarithmic](const T* row, LongType rowStride, T* out, LongType outStride, LongType length) {
              sd::ops::helpers::softmaxnumerics::boundedRow(row, rowStride, out, outStride, length, logarithmic);
            },
            vendor);
      });
    }
    return Status::OK;
  }

 private:
  kernelspec::DelegationArtifactCache<SoftmaxForwardArtifact> _forward;
  kernelspec::DelegationArtifactCache<SoftmaxBackwardArtifact> _backward;
};

// ============================================================================
// Batch normalization primitive (NORM/1 BATCHNORM, inference statistics) as native's own seven roundings
// (helpers/cpu/batchnorm.cpp batchnorm_, compiled -ffp-contract=off), every value a T:
//   t1 = round_T(round_d(v + eps))  NATIVE prologue: helpers::batchnormVariancePlusEpsilon, native's own definition
//   t2 = sqrt(t1)                   eltwise_sqrt
//   t3 = 1 / t2                     binary_div
//   s  = t3 * gamma                 binary_mul (with gamma only: native's sigmaInvGam *= g)
//   d  = x - mean                   binary_sub
//   p  = d * s                      binary_mul
//   z  = p + beta                   binary_add (without beta: + 0, native's betaVal = 0, which turns -0 into +0)
// gamma and beta are independent (the op's applyScale / applyOffset iArgs): the call's affine_terms attribute
// (NormRegion.cpp) says which of them its operands after the variance carry, in that order.
// dnnl::batch_normalization_forward is not used: every oneDNN implementation of it scales by the single division
// gamma / sqrt(v + eps) where native rounds the reciprocal and then multiplies, and the one this build realizes
// (THREADPOOL runtime: jit_uni_tbb_batch_normalization) ends in an fma. ADR-0184 decision 5 owes a normalization
// native's bits, and precedent 4f37d0ad's second option is this native prologue plus an unfusable vendor graph.
// Each step is its own primitive with no post-ops (a post-op keeps a 16-bit storage's intermediate in f32) and its
// dst stored in T, so each is one correctly rounded IEEE operation in T whichever implementation oneDNN picks: the
// jit eltwise sqrt is vsqrtps (jit_uni_eltwise_injector.cpp sqrt_compute_vector_fwd), the jit binary ops are
// vdivps / vmulps / vsubps / vaddps, the reference binary computes each as one f32 operation (ref_binary.cpp),
// neither sets MXCSR (jit_generator.hpp), and a BFLOAT16 / HALF dst computed in f32 and rounded once on store
// equals the correctly rounded 16-bit operation (24 >= 2p + 2). t1 stays native because native adds the DOUBLE
// epsilon before rounding to T and oneDNN computes nothing in double (batchnorm_scale.h). It is a C-length
// per-channel parameter read from the variance's host memory inside this call (CPU: no device copy exists).
// batchnorm_bp has no row: dnnl::batch_normalization_backward cannot return the complete input gradient native
// computes from the supplied moments, so the backward runs natively.
// ============================================================================

void batchnormGeometry(NDArray* x, bool channelsFirst, dnnl::memory::dims& dims, dnnl::memory::format_tag& format) {
  const int rank = x->rankOf();
  dims = {x->sizeAt(0), channelsFirst ? x->sizeAt(1) : x->sizeAt(-1)};
  const int spatialStart = channelsFirst ? 2 : 1;
  for (int i = 0; i < rank - 2; ++i) dims.push_back(x->sizeAt(spatialStart + i));
  format = dnnl::memory::format_tag::nc;
  if (rank == 4) format = channelsFirst ? dnnl::memory::format_tag::nchw : dnnl::memory::format_tag::nhwc;
  if (rank == 5) format = channelsFirst ? dnnl::memory::format_tag::ncdhw : dnnl::memory::format_tag::ndhwc;
}

dnnl::memory::desc batchnormStridedDesc(NDArray& array, const dnnl::memory::dims& dims, dnnl::memory::data_type type,
                                        dnnl::memory::format_tag format) {
  dnnl::memory::desc md(dims, type, format);
  onednnUtils::setBlockStrides(array, md);
  return md;
}

// The seven-step chain's primitives (descriptors only), reused through DelegationArtifactCache by call fingerprint.
// x / z are described by their own strides (binary primitives take the arrays' strided layout directly, as
// buildIntegerPowMultiply does); the per-channel operands are dense C-length T vectors, bound once as {C} for the
// channel steps and once as the {1, C, 1, ...} broadcast over x's logical (N, C, spatial...) dims.
struct BatchnormChainArtifact {
  dnnl::memory::desc xUser, zUser, channel, channelBroadcast;
  dnnl::eltwise_forward sqrtStep;  // t2 = sqrt(t1), in place over t1
  dnnl::binary reciprocalStep;     // t3 = 1 / t2, in place over the ones vector
  dnnl::binary gainStep;           // s = t3 * gamma, in place (with gamma only)
  dnnl::binary centerStep;         // z = x - mean
  dnnl::binary scaleStep;          // z = z * s, in place
  dnnl::binary shiftStep;          // z = z + beta (or + 0), in place
  bool gain = false;
};

BatchnormChainArtifact buildBatchnormChain(NDArray* x, NDArray* z, bool gain, bool channelsFirst) {
  BatchnormChainArtifact built;
  built.gain = gain;
  dnnl::memory::dims dims;
  dnnl::memory::format_tag format;
  batchnormGeometry(x, channelsFirst, dims, format);
  const auto type = onednnUtils::storageType(x->dataType());
  built.xUser = batchnormStridedDesc(*x, dims, type, format);
  built.zUser = batchnormStridedDesc(*z, dims, onednnUtils::storageType(z->dataType()), format);
  const dnnl::memory::dim channels = dims[1];
  built.channel = dnnl::memory::desc({channels}, type, dnnl::memory::format_tag::a);
  dnnl::memory::dims broadcastDims(dims.size(), 1);
  broadcastDims[1] = channels;
  // Dense over the one non-unit dim: the channel stride is 1, the batch stride C, every spatial stride 1 (extent 1).
  dnnl::memory::dims broadcastStrides(dims.size(), 1);
  broadcastStrides[0] = channels;
  built.channelBroadcast = dnnl::memory::desc(broadcastDims, type, broadcastStrides);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  // Every attr is the strict configuration with NO post-ops: each step is one primitive and one rounding to T.
  const auto binaryStep = [&](dnnl::algorithm alg, const dnnl::memory::desc& src0, const dnnl::memory::desc& src1,
                              const dnnl::memory::desc& dst) {
    return dnnl::binary(dnnl::binary::primitive_desc(engine, alg, src0, src1, dst, kernelspec::oneDnnStrictAttr()));
  };
  built.sqrtStep = dnnl::eltwise_forward(dnnl::eltwise_forward::primitive_desc(
      engine, dnnl::prop_kind::forward_inference, dnnl::algorithm::eltwise_sqrt, built.channel, built.channel, 0.f,
      0.f, kernelspec::oneDnnStrictAttr()));
  built.reciprocalStep = binaryStep(dnnl::algorithm::binary_div, built.channel, built.channel, built.channel);
  if (gain) built.gainStep = binaryStep(dnnl::algorithm::binary_mul, built.channel, built.channel, built.channel);
  built.centerStep = binaryStep(dnnl::algorithm::binary_sub, built.xUser, built.channelBroadcast, built.zUser);
  built.scaleStep = binaryStep(dnnl::algorithm::binary_mul, built.zUser, built.channelBroadcast, built.zUser);
  built.shiftStep = binaryStep(dnnl::algorithm::binary_add, built.zUser, built.channelBroadcast, built.zUser);
  return built;
}

// A dense C-order copy of a per-channel operand in its OWN type (native reads every parameter as T: no widening).
// The operand is shape {C} or the op's broadcast shape {1, .., C, .., 1}; either way its C elements in C order are
// the channels in order.
NDArray* denseChannelCopy(NDArray* v, std::vector<NDArray*>& owned) {
  NDArray* copy = v->dup('c');
  owned.push_back(copy);
  return copy;
}

// A C-length T vector holding `value` in every element (the reciprocal's numerator, the beta-less + 0).
NDArray* channelConstant(NDArray* like, LongType channels, double value, std::vector<NDArray*>& owned) {
  std::vector<LongType> shape = {channels};
  auto* constant = new NDArray('c', shape, like->dataType(), like->getContext());
  owned.push_back(constant);
  vendorfixup::dispatchFloatStorage(like->dataType(), [&](auto tag) {
    using T = decltype(tag);
    T* out = constant->bufferAsT<T>();
    const T stored = static_cast<T>(value);
    for (LongType j = 0; j < channels; ++j) out[j] = stored;
  });
  return constant;
}

// The native prologue, in place over the dense variance copy: t1[j] = batchnormVariancePlusEpsilon<T>(v[j], eps),
// the one definition native batchnorm_ calls. Host memory (the CPU primary buffer), read and written inside this
// call before any primitive reads it.
void batchnormNativeVarianceStep(NDArray* varianceDense, double epsilon) {
#if NOT_EXCLUDED(OP_batchnorm)
  vendorfixup::dispatchFloatStorage(varianceDense->dataType(), [&](auto tag) {
    using T = decltype(tag);
    T* t1 = varianceDense->bufferAsT<T>();
    const LongType channels = varianceDense->lengthOf();
    for (LongType j = 0; j < channels; ++j) t1[j] = sd::ops::helpers::batchnormVariancePlusEpsilon<T>(t1[j], epsilon);
  });
#else
  THROW_EXCEPTION("oneDNN batchnorm: batchnorm is excluded from this build, so its native variance step is not compiled");
#endif
}

void runBatchnormChain(BatchnormChainArtifact& artifact, NDArray* x, NDArray* mean, NDArray* variance, NDArray* gamma,
                       NDArray* beta, NDArray* z, double epsilon) {
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::stream& stream = onednnUtils::threadStream();
  const LongType channels = variance->lengthOf();
  std::vector<NDArray*> owned;
  NDArray* t1 = denseChannelCopy(variance, owned);
  batchnormNativeVarianceStep(t1, epsilon);
  NDArray* scale = channelConstant(x, channels, 1.0, owned);
  NDArray* meanDense = denseChannelCopy(mean, owned);
  NDArray* shift = beta != nullptr ? denseChannelCopy(beta, owned) : channelConstant(x, channels, 0.0, owned);

  dnnl::memory rootMem(artifact.channel, engine, t1->buffer());
  dnnl::memory scaleMem(artifact.channel, engine, scale->buffer());
  artifact.sqrtStep.execute(stream, {{DNNL_ARG_SRC, rootMem}, {DNNL_ARG_DST, rootMem}});
  artifact.reciprocalStep.execute(stream,
                                  {{DNNL_ARG_SRC_0, scaleMem}, {DNNL_ARG_SRC_1, rootMem}, {DNNL_ARG_DST, scaleMem}});
  if (gamma != nullptr) {
    if (!artifact.gain) THROW_EXCEPTION("oneDNN batchnorm: a gamma reached a chain built without its gain step");
    dnnl::memory gainMem(artifact.channel, engine, denseChannelCopy(gamma, owned)->buffer());
    artifact.gainStep.execute(stream,
                              {{DNNL_ARG_SRC_0, scaleMem}, {DNNL_ARG_SRC_1, gainMem}, {DNNL_ARG_DST, scaleMem}});
  }

  dnnl::memory xMem(artifact.xUser, engine, x->buffer());
  dnnl::memory zMem(artifact.zUser, engine, z->buffer());
  dnnl::memory meanBroadcast(artifact.channelBroadcast, engine, meanDense->buffer());
  dnnl::memory scaleBroadcast(artifact.channelBroadcast, engine, scale->buffer());
  dnnl::memory shiftBroadcast(artifact.channelBroadcast, engine, shift->buffer());
  artifact.centerStep.execute(stream, {{DNNL_ARG_SRC_0, xMem}, {DNNL_ARG_SRC_1, meanBroadcast}, {DNNL_ARG_DST, zMem}});
  artifact.scaleStep.execute(stream, {{DNNL_ARG_SRC_0, zMem}, {DNNL_ARG_SRC_1, scaleBroadcast}, {DNNL_ARG_DST, zMem}});
  artifact.shiftStep.execute(stream, {{DNNL_ARG_SRC_0, zMem}, {DNNL_ARG_SRC_1, shiftBroadcast}, {DNNL_ARG_DST, zMem}});
  stream.wait();
  for (NDArray* array : owned) delete array;
}

// The channel axis is the region's ONE feature axis (NormRegion::featureAxes,
// decoded centrally) -- never region.axes, which for batchnorm is the reduced
// complement (every non-channel axis).
std::string batchnormLayout(const kernelspec::NormRegion& region, int rank, bool* channelsFirst) {
  if (rank != 2 && rank != 4 && rank != 5) return "oneDNN batch normalization takes rank 2, 4 or 5";
  if (region.featureAxes.size() != 1) return "oneDNN batch normalization normalizes one channel axis";
  if (region.featureAxes[0] == 1) {
    *channelsFirst = true;
    return "";
  }
  if (rank > 2 && region.featureAxes[0] == rank - 1) {
    *channelsFirst = false;
    return "";
  }
  return "oneDNN batch normalization needs the channel axis at 1 or last";
}

class OneDnnBatchNormPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDNN batch_normalization"; }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::NormRegion& region = normRegion(call, state);
    if (!region.ok()) return region.reason;
    if (region.kind != kernelspec::NormRegionKind::BATCHNORM)
      return "oneDNN batch_normalization has no entry for this norm_kind";
    NDArray* x = inputs.at(0);
    NDArray* z = outputs.at(0);
    bool channelsFirst = true;
    const std::string layout = batchnormLayout(region, x->rankOf(), &channelsFirst);
    if (!layout.empty()) return layout;
    const LongType channels = x->sizeAt(static_cast<int>(region.featureAxes[0]));
    for (size_t i = 1; i < inputs.size(); ++i)
      if (inputs[i]->lengthOf() != channels) return "oneDNN batch normalization needs per-channel mean/variance/gamma/beta";
    // The chain realizes native's reciprocal of the once-rounded root, never an rsqrt: the program must pin that.
    const kernelspec::ProgramAttribute* order = findAttribute(call, "std_inverse_order");
    if (order == nullptr || order->text != kernelspec::kNormStdInverseReciprocalThenSqrtPolicy)
      return std::string("oneDNN batchnorm realizes std_inverse_order ") +
             kernelspec::kNormStdInverseReciprocalThenSqrtPolicy + " only";
#if !NOT_EXCLUDED(OP_batchnorm)
    return "oneDNN batchnorm: batchnorm is excluded from this build, so its native variance step is not compiled";
#endif
    // The native prologue and the per-channel constants are typed through vendorfixup::dispatchFloatStorage.
    if (!vendorfixup::floatStorageCompiled(x->dataType()))
      return "oneDNN batchnorm: the storage type is not compiled in this build";
    const kernelspec::BatchnormAffineTerms terms = kernelspec::decodeBatchnormAffineTerms(call, inputs.size());
    if (!terms.ok()) return "oneDNN batchnorm: " + terms.reason;
    // Every operand one T (native reads mean/variance/gamma/beta as T): one dtype, computed on this ISA under the
    // DATA_TYPE check every step's primitive runs (eltwise_forward inference, binary: OneDnnElements.h).
    constexpr kernelspec::OneDnnTypeCheck kCheck = kernelspec::OneDnnTypeCheck::DATA_TYPE;
    if (inputs.size() == 5)
      return onednnUtils::operandRejection("ONEDNN BATCHNORM", kCheck,
                                           {x, z, inputs[1], inputs[2], inputs[3], inputs[4]});
    if (inputs.size() == 4)
      return onednnUtils::operandRejection("ONEDNN BATCHNORM", kCheck, {x, z, inputs[1], inputs[2], inputs[3]});
    return onednnUtils::operandRejection("ONEDNN BATCHNORM", kCheck, {x, z, inputs[1], inputs[2]});
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::NormRegion& region = normRegion(call, state);
    bool channelsFirst = true;
    batchnormLayout(region, inputs[0]->rankOf(), &channelsFirst);
    const kernelspec::BatchnormAffineTerms terms = kernelspec::decodeBatchnormAffineTerms(call, inputs.size());
    if (!terms.ok()) THROW_EXCEPTION(("oneDNN batchnorm: " + terms.reason).c_str());
    NDArray* gamma = terms.gain ? inputs[terms.gammaOperand()] : nullptr;
    NDArray* beta = terms.offset ? inputs[terms.betaOperand()] : nullptr;
    NDArray* output = outputs[0];
    BatchnormChainArtifact& artifact = _forward.getOrBuild(
        call, [&]() { return buildBatchnormChain(inputs[0], output, terms.gain, channelsFirst); });
    runBatchnormChain(artifact, inputs[0], inputs[1], inputs[2], gamma, beta, output, region.epsilon);
    return Status::OK;
  }

 private:
  kernelspec::DelegationArtifactCache<BatchnormChainArtifact> _forward;
};

// ============================================================================
// LRN primitive (NORM/1 LOCAL_RESPONSE): dnnl::lrn_forward across_channels,
// ported verbatim from lrn.cpp's PLATFORM_IMPL(lrn, ENGINE_ONEDNN) -- same
// primitive_desc construction (local_size, alpha, beta, k) -- but reading
// geometry from the resolved call's NormRegion (decodeNormRegion's
// LOCAL_RESPONSE branch, NormRegion.cpp) instead of
// EagerInvocation/describeEagerNormArguments. `alphaTimesWindow` is the
// already-central cuDNN/MIOpen/oneDNN divide-by-window-width normalization
// (lrn_alpha_times_window, projectLocalResponseRegion) computed exactly
// once; this primitive never recomputes alpha * window itself. The eager
// hand file (lrn.cpp) stays in place for immediate (non-DSP) graph
// execution; this primitive only serves a DSP-compiled plan whose row
// classifies NORM/LOCAL_RESPONSE and routes DELEGATE. oneDNN's
// lrn_across_channels has no asymmetric window (depthAfter != depthBefore,
// e.g. an even ONNX LRN size) -- capability() declines exactly like
// PLATFORM_CHECK(lrn, ENGINE_ONEDNN) does, leaving that case to native's
// helper.
// ============================================================================

struct LrnForwardArtifact {
  dnnl::memory::desc lrnSrc, lrnDst, userSrc, userDst;
  dnnl::lrn_forward::primitive_desc pd;
  dnnl::lrn_forward primitive;
};

LrnForwardArtifact buildLrn(NDArray* x, NDArray* z, LongType window, double alphaTimesWindow, double beta,
                            double bias) {
  LrnForwardArtifact built;
  dnnl_memory_desc_t empty;
  dnnl::memory::desc lrnSrc(empty), lrnDst(empty), userSrc(empty), userDst(empty);
  onednnUtils::getONEDNNMemoryDescLrn(x, nullptr, z, &lrnSrc, nullptr, &lrnDst, &userSrc, nullptr, &userDst,
                                      x->rankOf() - 1);
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  built.pd = dnnl::lrn_forward::primitive_desc(
      engine, dnnl::prop_kind::forward_inference, dnnl::algorithm::lrn_across_channels, lrnSrc, lrnDst,
      static_cast<dnnl::memory::dim>(window), static_cast<float>(alphaTimesWindow), static_cast<float>(beta),
      static_cast<float>(bias), kernelspec::oneDnnStrictAttr());
  built.primitive = dnnl::lrn_forward(built.pd);
  built.lrnSrc = lrnSrc;
  built.lrnDst = lrnDst;
  built.userSrc = userSrc;
  built.userDst = userDst;
  return built;
}

void runLrn(LrnForwardArtifact& artifact, NDArray* x, NDArray* z) {
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::stream& stream = onednnUtils::threadStream();
  auto userSrcMemory = dnnl::memory(artifact.userSrc, engine, x->buffer());
  auto userDstMemory = dnnl::memory(artifact.userDst, engine, z->buffer());

  auto lrnSrcMemory = userSrcMemory;
  if (artifact.pd.src_desc() != userSrcMemory.get_desc()) {
    lrnSrcMemory = dnnl::memory(artifact.pd.src_desc(), engine);
    dnnl::reorder(userSrcMemory, lrnSrcMemory, kernelspec::oneDnnStrictAttr())
        .execute(stream, userSrcMemory, lrnSrcMemory);
  }
  auto lrnDstMemory = userDstMemory;
  if (artifact.pd.dst_desc() != userDstMemory.get_desc()) {
    lrnDstMemory = dnnl::memory(artifact.pd.dst_desc(), engine);
  }
  artifact.primitive.execute(stream, {{DNNL_ARG_SRC, lrnSrcMemory}, {DNNL_ARG_DST, lrnDstMemory}});
  if (artifact.pd.dst_desc() != userDstMemory.get_desc()) {
    dnnl::reorder(lrnDstMemory, userDstMemory, kernelspec::oneDnnStrictAttr())
        .execute(stream, lrnDstMemory, userDstMemory);
  }
  stream.wait();
}

class OneDnnLrnPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDNN lrn_forward"; }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::NormRegion& region = normRegion(call, state);
    if (!region.ok()) return region.reason;
    NDArray* x = inputs.at(0);
    NDArray* z = outputs.at(0);
    if (x->rankOf() != 4) return "oneDNN LRN needs rank 4";
    if (region.lrnDepthBefore != region.lrnDepthAfter)
      return "oneDNN LRN has no asymmetric window (depthAfter != depthBefore)";
    if (helpers::lrnSharesStorage(*z, *x))
      return "oneDNN LRN needs an output distinct from its input (the primitive reads neighbouring channels "
             "after writing dst)";
    // The row's own storage type (onednnOps.cpp normMappings: every storage type this CPU computes), read
    // off the row the call resolved rather than restated here: it is the one compute type this admission takes.
    if (call.results.size() != 1) return "oneDNN LRN needs exactly one resolved result";
    return onednnUtils::operandRejection("ONEDNN LRN", {x, z}, 1, 6, {call.results[0].type});
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::NormRegion& region = normRegion(call, state);
    NDArray* x = inputs.at(0);
    NDArray* z = outputs.at(0);
    const LongType window = region.lrnDepthBefore + region.lrnDepthAfter + 1;
    LrnForwardArtifact& artifact = _forward.getOrBuild(
        call, [&]() { return buildLrn(x, z, window, region.lrnAlphaTimesWindow, region.lrnBeta, region.lrnBias); });
    runLrn(artifact, x, z);
    return Status::OK;
  }

 private:
  kernelspec::DelegationArtifactCache<LrnForwardArtifact> _forward;
};

// NORM/1 LOCAL_RESPONSE_BP (lrn_bp): dnnl::lrn_backward reads src, diff_dst
// and the workspace its forward_training hint writes, so every call recomputes
// that forward first (OneDnnPoolingPrimitive's max-pool backward pattern). The
// window/alpha/beta/k come from the same NormRegion decode as the forward.
struct LrnBackwardArtifact {
  dnnl::memory::desc xUser, gradOUser, gradIUser;
  dnnl::lrn_forward::primitive_desc forwardPd;
  dnnl::lrn_forward forward;
  dnnl::lrn_backward::primitive_desc pd;
  dnnl::lrn_backward primitive;
};

LrnBackwardArtifact buildLrnBackward(NDArray* x, NDArray* gradO, NDArray* gradI, LongType window,
                                     double alphaTimesWindow, double beta, double bias) {
  LrnBackwardArtifact built;
  dnnl::memory::desc lrnSrc, lrnDiffSrc, lrnDiffDst;
  const int axis = x->rankOf() - 1;
  onednnUtils::getONEDNNMemoryDescLrn(x, gradI, nullptr, &lrnSrc, &lrnDiffSrc, nullptr, &built.xUser,
                                      &built.gradIUser, nullptr, axis);
  onednnUtils::getONEDNNMemoryDescLrn(gradO, nullptr, nullptr, &lrnDiffDst, nullptr, nullptr, &built.gradOUser,
                                      nullptr, nullptr, axis);
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  const auto localSize = static_cast<dnnl::memory::dim>(window);
  const float alpha = static_cast<float>(alphaTimesWindow);
  const float b = static_cast<float>(beta);
  const float k = static_cast<float>(bias);
  built.forwardPd = dnnl::lrn_forward::primitive_desc(engine, dnnl::prop_kind::forward_training,
                                                      dnnl::algorithm::lrn_across_channels, lrnSrc, lrnSrc,
                                                      localSize, alpha, b, k, kernelspec::oneDnnStrictAttr());
  built.forward = dnnl::lrn_forward(built.forwardPd);
  built.pd = dnnl::lrn_backward::primitive_desc(engine, dnnl::algorithm::lrn_across_channels, lrnDiffSrc,
                                                lrnDiffDst, lrnSrc, localSize, alpha, b, k, built.forwardPd,
                                                kernelspec::oneDnnStrictAttr());
  built.primitive = dnnl::lrn_backward(built.pd);
  return built;
}

class OneDnnLrnBackwardPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDNN lrn_backward"; }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::NormRegion& region = normRegion(call, state);
    if (!region.ok()) return region.reason;
    if (region.kind != kernelspec::NormRegionKind::LOCAL_RESPONSE_BP)
      return "oneDNN lrn_backward has no entry for this norm_kind";
    if (inputs.size() != 2 || outputs.size() != 1) return "oneDNN lrn_backward needs x, gradO and one gradI";
    NDArray* x = inputs[0];
    NDArray* gradO = inputs[1];
    NDArray* gradI = outputs[0];
    if (x->rankOf() != 4) return "oneDNN LRN needs rank 4";
    if (!x->isSameShape(gradO) || !x->isSameShape(gradI))
      return "oneDNN lrn_backward: x, gradO and gradI share one shape";
    if (region.lrnDepthBefore != region.lrnDepthAfter)
      return "oneDNN LRN has no asymmetric window (depthAfter != depthBefore)";
    if (helpers::lrnSharesStorage(*gradI, *x) || helpers::lrnSharesStorage(*gradI, *gradO))
      return "oneDNN lrn_backward needs a gradI distinct from x and gradO";
    // The row's own storage type (onednnOps.cpp normMappings: every storage type this CPU computes), read
    // off the row the call resolved rather than restated here: it is the one compute type this admission takes.
    if (call.results.size() != 1) return "oneDNN lrn_backward needs exactly one resolved result";
    return onednnUtils::operandRejection("ONEDNN LRN_BP", {x, gradO, gradI}, 1, 6, {call.results[0].type});
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::NormRegion& region = normRegion(call, state);
    if (!region.ok()) throw std::runtime_error("oneDNN lrn_backward run: " + region.reason);
    NDArray* x = inputs.at(0);
    NDArray* gradO = inputs.at(1);
    NDArray* gradI = outputs.at(0);
    const LongType window = region.lrnDepthBefore + region.lrnDepthAfter + 1;
    LrnBackwardArtifact& artifact = _backward.getOrBuild(call, [&]() {
      return buildLrnBackward(x, gradO, gradI, window, region.lrnAlphaTimesWindow, region.lrnBeta, region.lrnBias);
    });
    auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    dnnl::stream& stream = onednnUtils::threadStream();
    std::unordered_map<int, dnnl::memory> args;
    onednnUtils::loadDataToMklStream(*x, engine, stream, artifact.xUser, artifact.forwardPd.src_desc(),
                                     args[DNNL_ARG_SRC]);
    onednnUtils::loadDataToMklStream(*gradO, engine, stream, artifact.gradOUser, artifact.pd.diff_dst_desc(),
                                     args[DNNL_ARG_DIFF_DST]);
    auto gradIMem = onednnUtils::loadDataToMklStream(*gradI, engine, stream, artifact.gradIUser,
                                                     artifact.pd.diff_src_desc(), args[DNNL_ARG_DIFF_SRC]);
    args[DNNL_ARG_DST] = dnnl::memory(artifact.forwardPd.dst_desc(), engine);
    args[DNNL_ARG_WORKSPACE] = dnnl::memory(artifact.forwardPd.workspace_desc(), engine);
    artifact.forward.execute(stream, args);
    artifact.primitive.execute(stream, args);
    if (artifact.pd.diff_src_desc() != gradIMem.get_desc())
      dnnl::reorder(args[DNNL_ARG_DIFF_SRC], gradIMem, kernelspec::oneDnnStrictAttr())
          .execute(stream, args[DNNL_ARG_DIFF_SRC], gradIMem);
    stream.wait();
    return Status::OK;
  }

 private:
  kernelspec::DelegationArtifactCache<LrnBackwardArtifact> _backward;
};

// ============================================================================
// Matmul primitive (CONTRACT/1, CONTRACT_EPILOGUE/1): dnnl::matmul. A
// transposed operand arrives as the transposedLastTwo adapter's strided view
// and binds through its real strides (setBlockStrides); the primitive itself
// never permutes. The region's own epilogue (CONTRACT_EPILOGUE/1, bias =
// operand 2, then the activation) is decoded and admitted centrally by
// BoundDelegationExecutor against onednnEpilogueProfile(); this primitive
// binds the bias as DNNL_ARG_BIAS and runs the activation unfused over its
// stored result (runActivation: the standalone eltwise plus its native
// fix-up), never as a dnnl post-op.
// ============================================================================

class OneDnnMatmulPrimitive final : public kernelspec::VendorPrimitive {
 public:
  const char* name() const override { return "oneDNN matmul"; }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override {
    if (inputs.size() < 2 || outputs.size() != 1) return "oneDNN matmul needs two operands and one result";
    NDArray* x = inputs[0];
    NDArray* y = inputs[1];
    NDArray* z = outputs[0];
    if (x->isEmpty() || y->isEmpty()) return "matmul operand is empty";
    if (x->rankOf() < 1 || y->rankOf() < 1) return "matmul operands must have rank >= 1";
    const DataType left = x->dataType(), right = y->dataType(), result = z->dataType();
    if (left == right && right == result)
      return onednnUtils::operandRejection("ONEDNN MATMUL", kernelspec::OneDnnTypeCheck::DATA_TYPE, {x, y, z}, 1,
                                           DNNL_MAX_NDIMS);
    return mixedRejection(x, y, z, left, right, result);
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override {
    // regionEpilogueRejection admitted every member of the region's own epilogue at capability time.
    const kernelspec::DelegatedEpilogue epilogue = kernelspec::regionEpilogue(call, inputs);
    int applied = 0;
    const Status status = runMatmul(call, inputs[0], inputs[1], outputs[0], epilogue, applied);
    kernelspec::requireRegionEpilogueApplied(*this, epilogue, applied);
    return status;
  }

 private:
  // The mixed-storage combinations matmulRows offers, each computing where
  // native does (helpers/matmul.h mixedGemmComputeType: FLOAT32 whenever a
  // boundary is floating): BFLOAT16 / HALF pairs into FLOAT32 on the ISA that
  // computes them, and u8/s8 x s8 into FLOAT32. oneDNN accumulates the integer
  // pair in s32 and saturates, so the contraction extent is bounded where no
  // s32 partial sum can overflow (|x*y| <= 128 * 128 per step); below it the s32
  // sum is exact and the FLOAT32 result holds MatmulContractionBound -- where
  // the byte product is exact at all (kernelspec::oneDnnInt8ProductExact).
  static std::string mixedRejection(NDArray* x, NDArray* y, NDArray* z, DataType left, DataType right,
                                    DataType result) {
    if (result != DataType::FLOAT32)
      return "oneDNN matmul mixes storage only into FLOAT32, not " + DataTypeUtils::asString(result);
    kernelspec::VendorOperandRule rule;
    rule.vendor = "ONEDNN MATMUL";
    rule.storageMapped = &kernelspec::oneDnnMemoryStorageMapped;
    rule.uniformType = false;
    rule.minRank = 1;
    rule.maxRank = DNNL_MAX_NDIMS;
    rule.layout = kernelspec::VendorLayoutRule::STRIDED;
    rule.allowZeroStride = false;
    // A same-type 16-bit float pair is the combination matmulRows registers over
    // kernelspec::oneDnnIsaHalfTypes({}); it is read off the element table here (a float stored in
    // 16 bits) rather than restated as a BFLOAT16 / HALF literal, and the ISA predicate below is the
    // one that function applies.
    const kernelspec::ElementTypeInfo& leftInfo = kernelspec::elementTypeInfo(left);
    const bool floatingPair = left == right && leftInfo.isFloat() && leftInfo.storageBits == 16;
    const bool integerPair = (left == DataType::INT8 || left == DataType::UINT8) && right == DataType::INT8;
    if (floatingPair) {
      if (!kernelspec::oneDnnIsaComputes(left, kernelspec::OneDnnTypeCheck::DATA_TYPE))
        return "oneDNN matmul: this CPU's ISA does not compute " + DataTypeUtils::asString(left);
    } else if (integerPair) {
      if (!kernelspec::oneDnnInt8ProductExact())
        return "oneDNN matmul: without VNNI this CPU's u8/s8 x s8 product saturates at 16 bits";
      const LongType extent = x->sizeAt(-1);
      if (extent > std::numeric_limits<int32_t>::max() / (128 * 128))
        return "oneDNN matmul: s32 accumulation over K=" + std::to_string(extent) + " can saturate";
    } else {
      return "oneDNN matmul has no " + DataTypeUtils::asString(left) + " x " + DataTypeUtils::asString(right) +
             " -> FLOAT32 combination";
    }
    return kernelspec::vendorOperandRejection(rule, {x, y, z});
  }

  static bool matmulIsDenseC(NDArray* array) {
    return array != nullptr && !array->hasPaddedBuffer() && shape::isDenseRowMajor(array->shapeInfo());
  }

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static inline bool matmulCpuHasAvx2() {
#if defined(__AVX2__)
    return true;
#else
    static const bool has = __builtin_cpu_supports("avx2");
    return has;
#endif
  }

  static __attribute__((target("avx2"))) uint64_t matmulFastHash64Avx2_(const uint8_t* p, size_t bytes) {
    uint64_t h0 = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(bytes);
    uint64_t h1 = 0xbf58476d1ce4e5b9ULL;
    uint64_t h2 = 0x94d049bb133111ebULL;
    uint64_t h3 = 0x517cc1b727220a95ULL;
    size_t i = 0;
    if (bytes >= 128) {
      const __m256i m0 = _mm256_set1_epi32(static_cast<int>(0x85ebca6bU));
      const __m256i m1 = _mm256_set1_epi32(static_cast<int>(0xc2b2ae35U));
      const __m256i m2 = _mm256_set1_epi32(static_cast<int>(0x27d4eb2fU));
      const __m256i m3 = _mm256_set1_epi32(static_cast<int>(0x165667b1U));
      __m256i v0 = _mm256_set1_epi64x(static_cast<long long>(h0));
      __m256i v1 = _mm256_set1_epi64x(static_cast<long long>(h1));
      __m256i v2 = _mm256_set1_epi64x(static_cast<long long>(h2));
      __m256i v3 = _mm256_set1_epi64x(static_cast<long long>(h3));
      for (; i + 128 <= bytes; i += 128) {
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 32));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 64));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 96));
        v0 = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_shuffle_epi32(v0, _MM_SHUFFLE(2, 3, 0, 1)), d0), m0);
        v1 = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_shuffle_epi32(v1, _MM_SHUFFLE(2, 3, 0, 1)), d1), m1);
        v2 = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_shuffle_epi32(v2, _MM_SHUFFLE(2, 3, 0, 1)), d2), m2);
        v3 = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_shuffle_epi32(v3, _MM_SHUFFLE(2, 3, 0, 1)), d3), m3);
      }
      alignas(32) uint64_t lanes[16];
      _mm256_store_si256(reinterpret_cast<__m256i*>(lanes + 0), v0);
      _mm256_store_si256(reinterpret_cast<__m256i*>(lanes + 4), v1);
      _mm256_store_si256(reinterpret_cast<__m256i*>(lanes + 8), v2);
      _mm256_store_si256(reinterpret_cast<__m256i*>(lanes + 12), v3);
      for (int k = 0; k < 4; ++k) {
        h0 = (h0 ^ lanes[0 + k]) * 0x9e3779b185ebca87ULL;
        h1 = (h1 ^ lanes[4 + k]) * 0xc2b2ae3d27d4eb4fULL;
        h2 = (h2 ^ lanes[8 + k]) * 0x165667b19e3779f9ULL;
        h3 = (h3 ^ lanes[12 + k]) * 0x85ebca77c2b2ae63ULL;
      }
    }
    for (; i + 8 <= bytes; i += 8) {
      uint64_t w;
      std::memcpy(&w, p + i, 8);
      h0 = (h0 ^ w) * 0x9e3779b185ebca87ULL;
    }
    for (; i < bytes; ++i) {
      h1 = (h1 ^ static_cast<uint64_t>(p[i])) * 0xc2b2ae3d27d4eb4fULL;
    }
    uint64_t h = h0 ^ (h1 * 0x94d049bb133111ebULL) ^ (h2 * 0xbf58476d1ce4e5b9ULL) ^ (h3 * 0x517cc1b727220a95ULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
  }

  static __attribute__((target("avx2"))) void addBiasRowAvx2_(float* dst, const float* bias, LongType n) {
    LongType j = 0;
    for (; j + 8 <= n; j += 8) {
      __m256 zv = _mm256_loadu_ps(dst + j);
      __m256 bv = _mm256_loadu_ps(bias + j);
      _mm256_storeu_ps(dst + j, _mm256_add_ps(zv, bv));
    }
    for (; j < n; ++j) dst[j] += bias[j];
  }
#endif

  static inline void addBiasRowF32(float* dst, const float* bias, LongType n) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (n >= 8 && matmulCpuHasAvx2()) {
      addBiasRowAvx2_(dst, bias, n);
      return;
    }
#elif defined(__aarch64__) || defined(__ARM_NEON)
    LongType j = 0;
    for (; j + 4 <= n; j += 4) {
      float32x4_t zv = vld1q_f32(dst + j);
      float32x4_t bv = vld1q_f32(bias + j);
      vst1q_f32(dst + j, vaddq_f32(zv, bv));
    }
    for (; j < n; ++j) dst[j] += bias[j];
    return;
#endif
    for (LongType j = 0; j < n; ++j) dst[j] += bias[j];
  }

  static uint64_t matmulFastHash64(const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (bytes >= 128 && matmulCpuHasAvx2()) {
      return matmulFastHash64Avx2_(p, bytes);
    }
#endif
    uint64_t h0 = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(bytes);
    uint64_t h1 = 0xbf58476d1ce4e5b9ULL;
    uint64_t h2 = 0x94d049bb133111ebULL;
    uint64_t h3 = 0x517cc1b727220a95ULL;
    size_t i = 0;
    for (; i + 32 <= bytes; i += 32) {
      uint64_t w0, w1, w2, w3;
      std::memcpy(&w0, p + i, 8);
      std::memcpy(&w1, p + i + 8, 8);
      std::memcpy(&w2, p + i + 16, 8);
      std::memcpy(&w3, p + i + 24, 8);
      h0 = (h0 ^ w0) * 0x9e3779b185ebca87ULL;
      h1 = (h1 ^ w1) * 0xc2b2ae3d27d4eb4fULL;
      h2 = (h2 ^ w2) * 0x165667b19e3779f9ULL;
      h3 = (h3 ^ w3) * 0x85ebca77c2b2ae63ULL;
    }
    for (; i + 8 <= bytes; i += 8) {
      uint64_t w;
      std::memcpy(&w, p + i, 8);
      h0 = (h0 ^ w) * 0x9e3779b185ebca87ULL;
    }
    for (; i < bytes; ++i) {
      h1 = (h1 ^ static_cast<uint64_t>(p[i])) * 0xc2b2ae3d27d4eb4fULL;
    }
    uint64_t h = h0 ^ (h1 * 0x94d049bb133111ebULL) ^ (h2 * 0xbf58476d1ce4e5b9ULL) ^ (h3 * 0x517cc1b727220a95ULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
  }

  struct MatmulScratchBuffer {
    static constexpr size_t kMaxRetainedBytes = 16ULL * 1024ULL * 1024ULL;
    std::vector<uint8_t> retained;

    void* acquire(size_t bytes, std::vector<uint8_t>& transient) {
      const size_t need = bytes + 64u;
      std::vector<uint8_t>* target = &retained;
      if (bytes > kMaxRetainedBytes) {
        transient.resize(need);
        target = &transient;
      } else if (retained.size() < need) {
        retained.resize(need);
      }
      const uintptr_t addr = reinterpret_cast<uintptr_t>(target->data());
      return reinterpret_cast<void*>((addr + 63u) & ~uintptr_t(63u));
    }
  };

  struct MatmulThreadScratch {
    MatmulScratchBuffer src;
    MatmulScratchBuffer dst;
    MatmulScratchBuffer nonDenseWeights;
    MatmulScratchBuffer scratchpad;
  };

  static MatmulThreadScratch& matmulThreadScratch() {
    static thread_local MatmulThreadScratch scratch;
    return scratch;
  }

  class MatmulPackedWeightCache {
   public:
    static constexpr size_t kMaxBytes = 128ULL * 1024ULL * 1024ULL;
    static constexpr size_t kMaxEntries = 512;

    MatmulPackedWeightCache() {
      _purgeEpoch = sd::graph::weightCachePurgeEpoch();
      sd::graph::ThreadLocalWeightCacheHooks hooks;
      hooks.ctx = this;
      hooks.clearAll = &clearAllThunk;
      sd::graph::registerThreadLocalWeightCache(hooks);
    }

    ~MatmulPackedWeightCache() {
      sd::graph::unregisterThreadLocalWeightCache(this);
    }

    struct Entry {
      const void* weightPtr = nullptr;
      dnnl::memory::desc wDesc;
      size_t userBytes = 0;
      uint64_t userHash = 0;
      bool hasHash = false;
      bool isConstant = false;
      uint64_t contentGen = 0;
      size_t packedBytes = 0;
      dnnl::memory packedMem;
    };

    void clear() {
      _lru.clear();
      _byPtr.clear();
      _totalBytes = 0;
      _purgeEpoch = sd::graph::weightCachePurgeEpoch();
    }

    dnnl::memory& getOrPack(const void* weightPtr, const DataBuffer* weightBuf, const dnnl::memory::desc& wDesc,
                            size_t userBytes, const dnnl::engine& engine, const dnnl::stream& stream,
                            dnnl::memory& yUserMem, const dnnl::reorder& wReorder) {
      const uint64_t curEpoch = sd::graph::weightCachePurgeEpoch();
      if (_purgeEpoch != curEpoch) {
        clear();
        _purgeEpoch = curEpoch;
      }
      bool isSealedFrozen = false;
      const bool isConst =
          (weightBuf != nullptr &&
           (weightBuf->isConstant ||
            (isSealedFrozen = sd::graph::isSealedFrozenConstantBuffer(weightBuf, weightBuf->contentGeneration()))));
      const uint64_t gen = (weightBuf != nullptr) ? weightBuf->contentGeneration() : 0ULL;
      auto mapIt = _byPtr.find(weightPtr);
      if (mapIt != _byPtr.end()) {
        for (auto it : mapIt->second) {
          if (it->wDesc == wDesc) {
            if (it != _lru.begin()) _lru.splice(_lru.begin(), _lru, it);
            if (isConst && (it->isConstant || isSealedFrozen) && it->contentGen == gen &&
                it->userBytes == userBytes) {
              it->isConstant = true;
              return it->packedMem;
            }
            const uint64_t userHash = matmulFastHash64(weightPtr, userBytes);
            if (!it->hasHash || it->userBytes != userBytes || it->userHash != userHash) {
              const dnnl_exec_arg_t wArgs[2] = {
                  {DNNL_ARG_FROM, yUserMem.get()},
                  {DNNL_ARG_TO, it->packedMem.get()},
              };
              const dnnl_status_t st = dnnl_primitive_execute(wReorder.get(), stream.get(), 2, wArgs);
              if (st != dnnl_success) throw dnnl::error(st, "could not reorder matmul weights");
              it->userBytes = userBytes;
              it->userHash = userHash;
              it->hasHash = true;
            }
            it->isConstant = isConst;
            it->contentGen = gen;
            return it->packedMem;
          }
        }
      }
      const size_t packedBytes = wDesc.get_size();
      dnnl::memory packedMem(wDesc, engine);
      const dnnl_exec_arg_t wArgs[2] = {
          {DNNL_ARG_FROM, yUserMem.get()},
          {DNNL_ARG_TO, packedMem.get()},
      };
      const dnnl_status_t st = dnnl_primitive_execute(wReorder.get(), stream.get(), 2, wArgs);
      if (st != dnnl_success) throw dnnl::error(st, "could not reorder matmul weights");
      const bool hasHash = !isConst;
      const uint64_t userHash = hasHash ? matmulFastHash64(weightPtr, userBytes) : 0ULL;

      while (!_lru.empty() && (_totalBytes + packedBytes > kMaxBytes || _lru.size() >= kMaxEntries)) {
        evictBack();
      }
      _lru.push_front(Entry{weightPtr, wDesc, userBytes, userHash, hasHash, isConst, gen, packedBytes,
                            std::move(packedMem)});
      _byPtr[weightPtr].push_back(_lru.begin());
      _totalBytes += packedBytes;
      return _lru.front().packedMem;
    }

   private:
    static void clearAllThunk(void* ctx) {
      static_cast<MatmulPackedWeightCache*>(ctx)->clear();
    }

    void evictBack() {
      auto lastIt = std::prev(_lru.end());
      _totalBytes -= lastIt->packedBytes;
      auto mapIt = _byPtr.find(lastIt->weightPtr);
      if (mapIt != _byPtr.end()) {
        auto& vec = mapIt->second;
        for (size_t i = 0; i < vec.size(); ++i) {
          if (vec[i] == lastIt) {
            vec[i] = vec.back();
            vec.pop_back();
            break;
          }
        }
        if (vec.empty()) _byPtr.erase(mapIt);
      }
      _lru.erase(lastIt);
    }

    std::list<Entry> _lru;
    std::unordered_map<const void*, std::vector<std::list<Entry>::iterator>> _byPtr;
    size_t _totalBytes = 0;
    uint64_t _purgeEpoch = 0;
  };

  static MatmulPackedWeightCache& matmulPackedWeightCache() {
    static thread_local MatmulPackedWeightCache cache;
    return cache;
  }

  // The built primitive for one (call, attached epilogue): lightweight descriptors,
  // pre-built reorders, and descriptor-only handles. Activation scratch comes from
  // matmulThreadScratch() and packed weights come from matmulPackedWeightCache().
  struct MatmulArtifact {
    dnnl::memory::desc xUser, yUser, zUser;
    dnnl::memory::desc srcDesc, wDesc, dstDesc;
    dnnl::matmul::primitive_desc pd;
    dnnl::matmul primitive;
    bool hasBias = false;

    dnnl::memory xUserMem, yUserMem, zUserMem, biasMem;
    size_t matmulScratchBytes = 0;
    dnnl::memory matmulScratchMem;
    bool needSrcReorder = false;
    size_t srcScratchBytes = 0;
    dnnl::memory srcScratchMem;
    dnnl::reorder srcReorder;
    bool needWeightsReorder = false;
    size_t wScratchBytes = 0;
    dnnl::memory wScratchMem;
    dnnl::reorder wReorder;
    bool needDstReorder = false;
    size_t dstScratchBytes = 0;
    dnnl::memory dstScratchMem;
    dnnl::reorder dstReorder;
  };

  Status runMatmul(const ResolvedProgramCall& call, NDArray* x, NDArray* y, NDArray* z,
                   const kernelspec::DelegatedEpilogue& epilogue, int& applied) {
    applied = 0;
    // Fast path for FP32 M=1 decode GEMV (plain or plain FP32 bias-only, e.g. xw_plus_b):
    // bypasses dnnl::matmul's per-call wrapping and 32-thread ThreadPool futex wakeups,
    // routing directly into MmulHelper::matmul's 0-ULP AVX2+FMA short-spin pool.
    const bool noEpilogue = (epilogue.members == 0);
    const bool plainFp32BiasOnly =
        (epilogue.members == 1 && epilogue.bias != nullptr &&
         epilogue.applied.activation == EpilogueActivation::NONE &&
         epilogue.applied.residual == kernelspec::EpilogueResidual::NONE &&
         epilogue.bias->dataType() == DataType::FLOAT32 && epilogue.bias->lengthOf() == z->sizeAt(-1) &&
         matmulIsDenseC(epilogue.bias) && matmulIsDenseC(z) && epilogue.bias->dataBuffer() != z->dataBuffer());
    if ((noEpilogue || plainFp32BiasOnly) && x->dataType() == DataType::FLOAT32 &&
        y->dataType() == DataType::FLOAT32 && z->dataType() == DataType::FLOAT32 &&
        x->dataBuffer() != z->dataBuffer() && y->dataBuffer() != z->dataBuffer()) {
      const int xRank = x->rankOf();
      const int yRank = y->rankOf();
      const int zRank = z->rankOf();
      const bool isM1Rank3 = (xRank == 3 && zRank == 3 && (yRank == 2 || (yRank == 3 && y->sizeAt(0) == 1)) &&
                              x->sizeAt(0) == 1 && z->sizeAt(0) == 1 && x->sizeAt(1) == 1 && z->sizeAt(1) == 1);
      const bool isM1Rank2 = (xRank == 2 && yRank == 2 && zRank == 2 && x->sizeAt(0) == 1 && z->sizeAt(0) == 1);
      if (isM1Rank3 || isM1Rank2) {
        MmulHelper::matmul(x, y, z, false, false, 1.0, 0.0);
        if (plainFp32BiasOnly) {
          float* zPtr = static_cast<float*>(z->buffer());
          const float* bPtr = static_cast<const float*>(epilogue.bias->buffer());
          const LongType n = z->sizeAt(-1);
          addBiasRowF32(zPtr, bPtr, n);
          applied = epilogue.members;
        }
        return Status::OK;
      }
#if defined(DNNL_CPU_THREADING_RUNTIME) && DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
      // Zero-futex 2D-tiled (mTiles, nTiles) spin-pool SGEMM fast path for rank >= 2 FP32 matmuls
      // and plain-bias xw_plus_b (2D ALBERT/LLM linear layers + 3D/4D batched multi-head attention).
      // Eliminates 32-thread oneDNN ThreadPool futex wakeups and weight-hash cache overhead on medium
      // GEMMs (e.g. Kokoro 72x ALBERT M=15..81, N=768/2048 xw_plus_b and Piper 4D attention).
      if (zRank >= 2 && xRank >= 2 && yRank >= 2 && xRank <= zRank && yRank <= zRank &&
          !x->hasPaddedBuffer() && !y->hasPaddedBuffer() && !z->hasPaddedBuffer()) {
        const LongType M = z->sizeAt(zRank - 2);
        const LongType N = z->sizeAt(zRank - 1);
        const LongType K = x->sizeAt(xRank - 1);
        if (M >= 1 && N >= 1 && K >= 1 && x->sizeAt(xRank - 2) == M && y->sizeAt(yRank - 2) == K &&
            y->sizeAt(yRank - 1) == N) {
          const LongType* aS = x->stridesOf();
          const LongType* bS = y->stridesOf();
          const LongType* cS = z->stridesOf();
          const bool aRowMaj = (K <= 1 || aS[xRank - 1] == 1) && (M <= 1 || aS[xRank - 2] >= K);
          const bool aColMaj = !aRowMaj && (M <= 1 || aS[xRank - 2] == 1) && (K <= 1 || aS[xRank - 1] >= M);
          const bool bRowMaj = (N <= 1 || bS[yRank - 1] == 1) && (K <= 1 || bS[yRank - 2] >= N);
          const bool bColMaj = !bRowMaj && (K <= 1 || bS[yRank - 2] == 1) && (N <= 1 || bS[yRank - 1] >= K);
          const bool cRowMaj = (N <= 1 || cS[zRank - 1] == 1) && (M <= 1 || cS[zRank - 2] >= N);
          const int batchRank = zRank - 2;
          if ((aRowMaj || aColMaj) && (bRowMaj || bColMaj) && cRowMaj && batchRank <= SD_MAX_RANK) {
            const int xBatchOff = batchRank - (xRank - 2);
            const int yBatchOff = batchRank - (yRank - 2);
            LongType zBatchShape[SD_MAX_RANK];
            LongType aBatchStride[SD_MAX_RANK];
            LongType bBatchStride[SD_MAX_RANK];
            LongType cBatchStride[SD_MAX_RANK];
            LongType totalBatch = 1;
            bool batchOk = true;
            for (int d = 0; d < batchRank; ++d) {
              const LongType dz = z->sizeAt(d);
              const LongType dx = (d < xBatchOff) ? 1 : x->sizeAt(d - xBatchOff);
              const LongType dy = (d < yBatchOff) ? 1 : y->sizeAt(d - yBatchOff);
              if (dz <= 0 || (dx != dz && dx != 1) || (dy != dz && dy != 1)) {
                batchOk = false;
                break;
              }
              const LongType aStr = (d < xBatchOff || dx == 1) ? 0 : aS[d - xBatchOff];
              const LongType bStr = (d < yBatchOff || dy == 1) ? 0 : bS[d - yBatchOff];
              const LongType cStr = cS[d];
              if (aStr < 0 || bStr < 0 || cStr < 0) {
                batchOk = false;
                break;
              }
              zBatchShape[d] = dz;
              aBatchStride[d] = aStr;
              bBatchStride[d] = bStr;
              cBatchStride[d] = cStr;
              totalBatch *= dz;
            }
            if (batchOk && totalBatch >= 1) {
              const char transA = aRowMaj ? 'N' : 'T';
              const char transB = bRowMaj ? 'N' : 'T';
              const LongType lda = aRowMaj ? (M > 1 ? aS[xRank - 2] : K) : (K > 1 ? aS[xRank - 1] : M);
              const LongType ldb = bRowMaj ? (K > 1 ? bS[yRank - 2] : N) : (N > 1 ? bS[yRank - 1] : K);
              const LongType ldc = (M > 1 ? cS[zRank - 2] : N);

              const float* xPtr = x->bufferAsT<float>();
              const float* yPtr = y->bufferAsT<float>();
              float* zPtr = z->bufferAsT<float>();
              const float* bPtr = plainFp32BiasOnly ? epilogue.bias->bufferAsT<float>() : nullptr;

              const LongType totalMacs = totalBatch * M * N * K;
              const bool logTiming = DSP_DIAG_ENABLED(TIMING) && totalMacs >= 1000000LL;
              const auto t0 = logTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
              const int physMax = std::max(1, Environment::getInstance().maxMasterThreads());
              const bool useWidePool = (totalMacs >= 4194304LL);
              const int poolCap =
                  useWidePool ? std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()))
                              : std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
              const int maxWorkers = (totalMacs < 32768LL) ? 1 : poolCap;

              LongType mTile = M;
              LongType nTile = N;
              if (maxWorkers > 1 && totalBatch < maxWorkers) {
                const LongType wantPerBatch = (static_cast<LongType>(maxWorkers) + totalBatch - 1) / totalBatch;
                const LongType maxMTiles = (M >= 32) ? std::min<LongType>(wantPerBatch, M / 16) : 1;
                const LongType maxNTiles = (N >= 64) ? std::min<LongType>(wantPerBatch, N / 32) : 1;
                if (maxNTiles >= maxMTiles && maxNTiles > 1 && M < wantPerBatch * 16) {
                  const LongType nTilesWant = std::min<LongType>(wantPerBatch, maxNTiles);
                  nTile = std::max<LongType>(32, (N + nTilesWant - 1) / nTilesWant);
                  const LongType actualNTiles = (N + nTile - 1) / nTile;
                  const LongType remWant = (wantPerBatch + actualNTiles - 1) / actualNTiles;
                  if (remWant > 1 && M >= 32) {
                    mTile = std::max<LongType>(16, (M + remWant - 1) / remWant);
                  }
                } else if (maxMTiles > 1) {
                  const LongType mTilesWant = std::min<LongType>(wantPerBatch, maxMTiles);
                  mTile = std::max<LongType>(16, (M + mTilesWant - 1) / mTilesWant);
                  const LongType actualMTiles = (M + mTile - 1) / mTile;
                  const LongType remWant = (wantPerBatch + actualMTiles - 1) / actualMTiles;
                  if (remWant > 1 && N >= 64) {
                    nTile = std::max<LongType>(32, (N + remWant - 1) / remWant);
                  }
                }
              }
              const LongType mTiles = (M + mTile - 1) / mTile;
              const LongType nTiles = (N + nTile - 1) / nTile;
              const LongType mnTiles = mTiles * nTiles;
              const LongType totalTasks = totalBatch * mnTiles;
              std::atomic<bool> anyFailed{false};

              auto runTaskRange = [&](LongType tStart, LongType tStop) {
                for (LongType t = tStart; t < tStop; ++t) {
                  const LongType b = t / mnTiles;
                  const LongType mn = t - b * mnTiles;
                  const LongType mt = mn / nTiles;
                  const LongType nt = mn - mt * nTiles;
                  const LongType m0 = mt * mTile;
                  const LongType mLen = std::min(mTile, M - m0);
                  const LongType n0 = nt * nTile;
                  const LongType nLen = std::min(nTile, N - n0);
                  LongType rem = b;
                  LongType aOff = 0;
                  LongType bOff = 0;
                  LongType cOff = 0;
                  for (int d = batchRank - 1; d >= 0; --d) {
                    const LongType dim = zBatchShape[d];
                    const LongType coord = rem % dim;
                    rem /= dim;
                    aOff += coord * aBatchStride[d];
                    bOff += coord * bBatchStride[d];
                    cOff += coord * cBatchStride[d];
                  }
                  const float* aTile = xPtr + aOff + (transA == 'N' ? m0 * lda : m0);
                  const float* bTile = yPtr + bOff + (transB == 'N' ? n0 : n0 * ldb);
                  float* cTile = zPtr + cOff + m0 * ldc + n0;
                  if (!sd::detail::fastSingleThreadSgemmF32(transA, transB, mLen, nLen, K, 1.0f, aTile, lda, bTile, ldb,
                                                            0.0f, cTile, ldc)) {
                    anyFailed.store(true, std::memory_order_relaxed);
                    return;
                  }
                  if (bPtr != nullptr) {
                    for (LongType r = 0; r < mLen; ++r) {
                      addBiasRowF32(cTile + r * ldc, bPtr + n0, nLen);
                    }
                  }
                }
              };

              if (maxWorkers <= 1 || totalTasks <= 1) {
                runTaskRange(0, totalTasks);
              } else {
                const int numWorkers = static_cast<int>(std::min<LongType>(totalTasks, maxWorkers));
                struct SpinCtx {
                  decltype(runTaskRange)* fn;
                  LongType total;
                  int workers;
                } sctx{&runTaskRange, totalTasks, numWorkers};
                auto spinFn = [](int tid, void* raw) {
                  auto* c = static_cast<SpinCtx*>(raw);
                  const LongType s = (c->total * tid) / c->workers;
                  const LongType e = (c->total * (tid + 1)) / c->workers;
                  if (s < e) (*c->fn)(s, e);
                };
                const bool ran = useWidePool ? sd::detail::tryRunCpuWideSpinTasks(numWorkers, spinFn, &sctx)
                                             : sd::detail::tryRunCpuDecodeSpinTasks(numWorkers, spinFn, &sctx);
                if (!ran) {
                  auto work = PRAGMA_THREADS_FOR { runTaskRange(start, stop); };
                  samediff::Threads::parallel_for(work, 0, totalTasks, 1, numWorkers);
                }
              }

              if (!anyFailed.load(std::memory_order_relaxed)) {
                if (logTiming) {
                  const double us = std::chrono::duration<double, std::micro>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count();
                  DSP_DIAG(TIMING,
                           "onednn_matmul_detail path=spin_sgemm trans=(%c,%c) B=%lld M=%lld N=%lld K=%lld "
                           "ld=(%lld,%lld,%lld) mTile=%lld tasks=%lld wide=%d bias=%d total_us=%.1f",
                           transA, transB, static_cast<long long>(totalBatch), static_cast<long long>(M),
                           static_cast<long long>(N), static_cast<long long>(K), static_cast<long long>(lda),
                           static_cast<long long>(ldb), static_cast<long long>(ldc), static_cast<long long>(mTile),
                           static_cast<long long>(totalTasks), useWidePool ? 1 : 0, plainFp32BiasOnly ? 1 : 0, us);
                }
                if (plainFp32BiasOnly) applied = epilogue.members;
                return Status::OK;
              }
            }
          }
        }
      }
#endif
    }
    const bool logDnnlMatmul = DSP_DIAG_ENABLED(TIMING);
    const auto tDnnl0 = logDnnlMatmul ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    const bool yDense = matmulIsDenseC(y);
    const bool yDense2D = yDense && y->rankOf() == 2;
    // The epilogue members attached as post-ops are not in the call fingerprint.
    MatmulArtifact& artifact = _cache.getOrBuild(call, kernelspec::epilogueCacheKey(epilogue), [&]() {
      MatmulArtifact built;
      const dnnl::memory::dims xShape(x->shapeOf(), x->shapeOf() + x->rankOf());
      const dnnl::memory::dims yShape(y->shapeOf(), y->shapeOf() + y->rankOf());
      const dnnl::memory::dims zShape(z->shapeOf(), z->shapeOf() + z->rankOf());
      const auto yType = onednnUtils::storageType(y->dataType());
      const auto zType = onednnUtils::storageType(z->dataType());

      dnnl::memory::desc xMkl(xShape, onednnUtils::storageType(x->dataType()), onednnUtils::getFormat(*x));
      built.xUser = xMkl;
      onednnUtils::setBlockStrides(*x, built.xUser);
      dnnl::memory::desc yUserDesc(yShape, yType, onednnUtils::getFormat(*y));
      built.yUser = yUserDesc;
      onednnUtils::setBlockStrides(*y, built.yUser);
      // For 2D dense C-order weights (linear layers), let oneDNN pick its optimal pre-packed
      // weights layout (format_tag::any) so constant weights are packed once and cached.
      dnnl::memory::desc yMkl =
          yDense2D ? dnnl::memory::desc(yShape, yType, dnnl::memory::format_tag::any) : yUserDesc;
      dnnl::memory::desc zMkl(zShape, zType, onednnUtils::getFormat(*z));
      built.zUser = zMkl;
      onednnUtils::setBlockStrides(*z, built.zUser);

      dnnl::primitive_attr attr = kernelspec::oneDnnStrictAttr();
      attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
      built.hasBias = epilogue.members > 0 && epilogue.bias != nullptr;
      dnnl::memory::desc biasMkl;
      if (built.hasBias) {
        dnnl::memory::dims biasShape(zShape.size(), 1);
        biasShape.back() = zShape.back();
        biasMkl = dnnl::memory::desc(biasShape, zType, dnnl::memory::format_tag::any);
      }
      // No activation post-op: runActivation applies the region's activation after the matmul.
      built.pd = built.hasBias ? dnnl::matmul::primitive_desc(engine, xMkl, yMkl, biasMkl, zMkl, attr)
                               : dnnl::matmul::primitive_desc(engine, xMkl, yMkl, zMkl, attr);
      built.primitive = dnnl::matmul(built.pd);
      const auto spDesc = built.pd.scratchpad_desc();
      built.matmulScratchBytes = spDesc.get_size();
      if (built.matmulScratchBytes > 0) built.matmulScratchMem = dnnl::memory(spDesc, engine, DNNL_MEMORY_NONE);

      built.srcDesc = built.pd.src_desc();
      built.wDesc = built.pd.weights_desc();
      built.dstDesc = built.pd.dst_desc();
      built.xUserMem = dnnl::memory(built.xUser, engine, DNNL_MEMORY_NONE);
      built.yUserMem = dnnl::memory(built.yUser, engine, DNNL_MEMORY_NONE);
      built.zUserMem = dnnl::memory(built.zUser, engine, DNNL_MEMORY_NONE);
      if (built.hasBias) built.biasMem = dnnl::memory(built.pd.bias_desc(), engine, DNNL_MEMORY_NONE);

      built.needSrcReorder = (built.srcDesc != built.xUser);
      if (built.needSrcReorder) {
        built.srcScratchBytes = built.srcDesc.get_size();
        built.srcScratchMem = dnnl::memory(built.srcDesc, engine, DNNL_MEMORY_NONE);
        built.srcReorder = dnnl::reorder(
            dnnl::reorder::primitive_desc(engine, built.xUser, engine, built.srcDesc, kernelspec::oneDnnStrictAttr()));
      }
      built.needWeightsReorder = (built.wDesc != built.yUser);
      if (built.needWeightsReorder) {
        built.wScratchBytes = built.wDesc.get_size();
        built.wScratchMem = dnnl::memory(built.wDesc, engine, DNNL_MEMORY_NONE);
        built.wReorder = dnnl::reorder(
            dnnl::reorder::primitive_desc(engine, built.yUser, engine, built.wDesc, kernelspec::oneDnnStrictAttr()));
      }
      built.needDstReorder = (built.dstDesc != built.zUser);
      if (built.needDstReorder) {
        built.dstScratchBytes = built.dstDesc.get_size();
        built.dstScratchMem = dnnl::memory(built.dstDesc, engine, DNNL_MEMORY_NONE);
        built.dstReorder = dnnl::reorder(
            dnnl::reorder::primitive_desc(engine, built.dstDesc, engine, built.zUser, kernelspec::oneDnnStrictAttr()));
      }
      return built;
    });

    dnnl::stream& stream = onednnUtils::threadStream();
    auto& scratch = matmulThreadScratch();
    std::vector<uint8_t> transientSrc, transientDst, transientW;

    artifact.xUserMem.set_data_handle(x->buffer());
    artifact.zUserMem.set_data_handle(z->buffer());
    if (artifact.needSrcReorder) {
      artifact.srcScratchMem.set_data_handle(scratch.src.acquire(artifact.srcScratchBytes, transientSrc));
      const dnnl_exec_arg_t srcArgs[2] = {
          {DNNL_ARG_FROM, artifact.xUserMem.get()},
          {DNNL_ARG_TO, artifact.srcScratchMem.get()},
      };
      const dnnl_status_t st = dnnl_primitive_execute(artifact.srcReorder.get(), stream.get(), 2, srcArgs);
      if (st != dnnl_success) throw dnnl::error(st, "could not reorder matmul src");
    }

    dnnl_memory_t weightsHandle = nullptr;
    if (artifact.needWeightsReorder) {
      artifact.yUserMem.set_data_handle(y->buffer());
      if (yDense) {
        const size_t yBytes = static_cast<size_t>(y->lengthOf()) * y->sizeOfT();
        dnnl::memory& packed = matmulPackedWeightCache().getOrPack(
            y->buffer(), y->dataBuffer(), artifact.wDesc, yBytes, engine, stream, artifact.yUserMem,
            artifact.wReorder);
        weightsHandle = packed.get();
      } else {
        artifact.wScratchMem.set_data_handle(scratch.nonDenseWeights.acquire(artifact.wScratchBytes, transientW));
        const dnnl_exec_arg_t wArgs[2] = {
            {DNNL_ARG_FROM, artifact.yUserMem.get()},
            {DNNL_ARG_TO, artifact.wScratchMem.get()},
        };
        const dnnl_status_t st = dnnl_primitive_execute(artifact.wReorder.get(), stream.get(), 2, wArgs);
        if (st != dnnl_success) throw dnnl::error(st, "could not reorder matmul weights");
        weightsHandle = artifact.wScratchMem.get();
      }
    } else {
      artifact.yUserMem.set_data_handle(y->buffer());
      weightsHandle = artifact.yUserMem.get();
    }

    const bool inPlaceAlias =
        (z->dataBuffer() == x->dataBuffer() || z->dataBuffer() == y->dataBuffer());
    dnnl::memory aliasScratch;
    dnnl_memory_t dstHandle = nullptr;
    if (artifact.needDstReorder) {
      artifact.dstScratchMem.set_data_handle(scratch.dst.acquire(artifact.dstScratchBytes, transientDst));
      dstHandle = artifact.dstScratchMem.get();
    } else if (inPlaceAlias) {
      // dnnl::matmul does not support in-place execution when DST aliases SRC or WEIGHTS;
      // write into a scratch dst memory and copy back to z after the matmul completes.
      aliasScratch = dnnl::memory(artifact.dstDesc, engine);
      dstHandle = aliasScratch.get();
    } else {
      dstHandle = artifact.zUserMem.get();
    }

    std::vector<uint8_t> transientSp;
    dnnl_exec_arg_t execArgs[5];
    int nArgs = 0;
    execArgs[nArgs++] = {DNNL_ARG_SRC, (artifact.needSrcReorder ? artifact.srcScratchMem : artifact.xUserMem).get()};
    execArgs[nArgs++] = {DNNL_ARG_WEIGHTS, weightsHandle};
    execArgs[nArgs++] = {DNNL_ARG_DST, dstHandle};
    if (artifact.hasBias) {
      artifact.biasMem.set_data_handle(epilogue.bias->buffer());
      execArgs[nArgs++] = {DNNL_ARG_BIAS, artifact.biasMem.get()};
    }
    if (artifact.matmulScratchBytes > 0) {
      artifact.matmulScratchMem.set_data_handle(scratch.scratchpad.acquire(artifact.matmulScratchBytes, transientSp));
      execArgs[nArgs++] = {DNNL_ARG_SCRATCHPAD, artifact.matmulScratchMem.get()};
    }

    const dnnl_status_t mmSt = dnnl_primitive_execute(artifact.primitive.get(), stream.get(), nArgs, execArgs);
    if (mmSt != dnnl_success) throw dnnl::error(mmSt, "could not execute matmul primitive");

    if (artifact.needDstReorder) {
      const dnnl_exec_arg_t dstArgs[2] = {
          {DNNL_ARG_FROM, artifact.dstScratchMem.get()},
          {DNNL_ARG_TO, artifact.zUserMem.get()},
      };
      const dnnl_status_t dstSt = dnnl_primitive_execute(artifact.dstReorder.get(), stream.get(), 2, dstArgs);
      if (dstSt != dnnl_success) throw dnnl::error(dstSt, "could not reorder matmul dst");
    } else if (inPlaceAlias) {
      dnnl::reorder(aliasScratch, artifact.zUserMem, kernelspec::oneDnnStrictAttr())
          .execute(stream, aliasScratch, artifact.zUserMem);
    }
    stream.wait();
    if (logDnnlMatmul) {
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tDnnl0).count();
      if (us >= 80.0) {
        const LongType zM = (z->rankOf() >= 2) ? z->sizeAt(-2) : 1;
        const LongType zN = (z->rankOf() >= 1) ? z->sizeAt(-1) : 1;
        const LongType xK = (x->rankOf() >= 1) ? x->sizeAt(-1) : 1;
        DSP_DIAG(TIMING,
                 "onednn_matmul_detail path=dnnl_matmul xRank=%d yRank=%d zRank=%d M=%lld N=%lld K=%lld "
                 "needR=(%d,%d,%d) ep=%d total_us=%.1f",
                 x->rankOf(), y->rankOf(), z->rankOf(), static_cast<long long>(zM), static_cast<long long>(zN),
                 static_cast<long long>(xK), artifact.needSrcReorder ? 1 : 0, artifact.needWeightsReorder ? 1 : 0,
                 artifact.needDstReorder ? 1 : 0, epilogue.members, us);
      }
    }

    if (epilogue.members > 0 && epilogue.applied.activation != EpilogueActivation::NONE)
      runActivation(call, epilogue, z);

    applied = epilogue.members;
    return Status::OK;
  }

  // The region's activation member, unfused (fuse-only-if-exact, the ACL NEGEMM precedent): a dnnl post-op
  // computes the activation inside the matmul and leaves no pre-activation value for a native fix-up, and none of
  // the activations onednnEpilogueProfile() declares is exact over its whole domain as a post-op -- RELU / CLAMP
  // pick NaN and the zero tie by the vendor's convention, SIGMOID / SILU / GELU_SIGMOID meet the injector exp's
  // zero floor and NaN clamp, TANH / GELU_TANH are vendor polynomials, and every post-op reads the float
  // accumulator where native reads the product stored to z's type (HALF / BFLOAT16). So the matmul and its bias
  // write z, and the activation runs over z in place through the standalone ELEMENTWISE/1 path: the same oneDNN
// eltwise, with the same per-activation handling (runActivationForward; RELU's, CLAMP's, LEAKY_RELU's and SIGMOID's
// edges are declared on the matmul row over its native output, CLAMP's NaN pick and SILU's / GELU_SIGMOID's flushed
// factor over the pre-activation, onednnOps.cpp's matmulEpilogueRows). The matmul still runs on oneDNN: this is
// fusion policy, not a decline.
  void runActivation(const ResolvedProgramCall& call, const kernelspec::DelegatedEpilogue& epilogue, NDArray* z) {
    const EpilogueDescriptor& activation = epilogue.applied;
    if (activation.residual != kernelspec::EpilogueResidual::NONE)
      THROW_EXCEPTION("oneDNN matmul: a region's own epilogue carries no residual member");
    const onednnUtils::OnednnEltwiseAlgorithm algorithm =
        onednnUtils::onednnActivationAlgorithm(activation, "oneDNN matmul activation");
    const auto activate = [&](NDArray* target) {
      EltwiseForwardArtifact& artifact = _activation.getOrBuild(call, kernelspec::epilogueCacheKey(epilogue), [&]() {
        return buildEltwiseForward(target, target, algorithm.algorithm, algorithm.alpha, algorithm.beta);
      });
      runActivationForward(activation, target, target, [&]() { runEltwiseForward(artifact, target, target); });
    };
    // The fix-up indexes its operands linearly: a z that is not packed is gathered into a dense C-ordered copy,
    // activated in place there and assigned back. Whether z is packed is fixed by the call's own layout, so one
    // call always builds its eltwise artifact over the same kind of operand.
    if (kernelspec::packedOperandsDisjointOrIdentical(z, z)) {
      activate(z);
      return;
    }
    std::vector<LongType>* shape = z->getShapeAsVector();
    NDArray dense('c', *shape, z->dataType(), z->getContext());
    delete shape;
    dense.assign(z);
    activate(&dense);
    z->assign(&dense);
  }

  kernelspec::DelegationArtifactCache<MatmulArtifact> _cache{256};
  kernelspec::DelegationArtifactCache<EltwiseForwardArtifact> _activation{96};
};

#ifdef HAVE_MKL_VML
// ELEMENTWISE/1 UNARY_MATH, ERF/ERFC (ADR-0159 Section 3a): ported
// verbatim from the deleted erf.cpp's PLATFORM_TRANSFORM_STRICT_IMPL(Erf/Erfc, ENGINE_ONEDNN).
// Intel MKL VML, not a dnnl primitive at all -- there is no dnnl algorithm for erf/erfc. One
// class serves both ops (never one class per op, per this file's own header comment): the
// classifier's own "unary_op" resolved attribute (ExprOp::ERF vs ExprOp::ERFC, set by
// classifyUnaryMathDispatch, RowDispatch.cpp) distinguishes them at run() time, exactly the same
// signal the UNARY_MATH eltwise shape above reads its "onednn_alg" literal from, just read
// directly off the classifier's own attribute instead of a per-row literal since there is
// nothing else a VML row would need to attach.
class OneDnnVmlErfPrimitive : public kernelspec::VendorPrimitive {
 public:
  const char* name() const override { return "oneDNN VML erf/erfc"; }

  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping& mapping) const override {
    return {"unary_op"};
  }

  // VML erf/erfc run at the vendor's accuracy. VML reads the buffers linearly, so the operands must be
  // packed; the exact in-place alias is admitted (VML reads each x before writing its z).
  std::string capability(const ResolvedProgramCall&, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override {
    if (inputs.size() != 1 || outputs.size() != 1) return "oneDNN VML needs exactly one input and one result";
    NDArray* x = inputs[0];
    NDArray* z = outputs[0];
    if (!kernelspec::packedOperandsDisjointOrIdentical(x, z))
      return "oneDNN VML needs packed, same-shape, same-order operands with no partial overlap";
    return "";
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override {
    NDArray* x = inputs[0];
    NDArray* z = outputs[0];
    const bool isErfc = kernelspec::resolvedUnaryMathOpIsErfc(call);
    const auto n = static_cast<MKL_INT>(x->lengthOf());
    if (isErfc) {
      // The complementary form used to be computed as 1 - erf(x): that cancels catastrophically
      // for x > ~1 (its value at 4 is 1.5e-8, which came out as 0 in float) and did not match the
      // native complementary libm call; the vendor's own complementary-form VML entry points
      // (vsErfc/vdErfc) are exact to vendor-ulp accuracy instead.
      if (x->dataType() == DataType::DOUBLE)
        vdErfc(n, x->bufferAsT<double>(), z->bufferAsT<double>());
      else
        vsErfc(n, x->bufferAsT<float>(), z->bufferAsT<float>());
    } else {
      if (x->dataType() == DataType::DOUBLE)
        sd::vml::transcendentalErrorFunction(n, x->bufferAsT<double>(), z->bufferAsT<double>());
      else
        sd::vml::transcendentalErrorFunction(n, x->bufferAsT<float>(), z->bufferAsT<float>());
    }
    return Status::OK;
  }
};
#endif  // HAVE_MKL_VML

// ============================================================================
// Select primitive (TERNARY_SELECT/1, ADR-0159 G18): dnnl::binary with
// algorithm::binary_select, dst = src2 ? src0 : src1. See onednnPrimitives.h.
// ============================================================================

struct SelectArtifact {
  dnnl::memory::desc condition, x, y, z;
  dnnl::binary::primitive_desc pd;
  dnnl::binary primitive;
};

// The array's own dims and element strides: every operand is bound as it
// already lies in memory, never reordered.
dnnl::memory::desc selectOperandDesc(NDArray* array, dnnl::memory::data_type type) {
  dnnl::memory::dims dims, strides;
  for (int axis = 0; axis < array->rankOf(); ++axis) {
    dims.push_back(static_cast<dnnl::memory::dim>(array->sizeAt(axis)));
    strides.push_back(static_cast<dnnl::memory::dim>(array->strideAt(axis)));
  }
  return dnnl::memory::desc(dims, type, strides);
}

// A condition that broadcasts by unit axes, at the shape the region aligned it to: the result's
// rank, each extent 1 or the result's own (binary_md_check's rule for src2). capability() proved the
// condition's buffer is dense C with exactly that many elements, so the strides are that shape's own.
dnnl::memory::desc alignedConditionDesc(const std::vector<LongType>& alignedShape) {
  const dnnl::memory::dims dims(alignedShape.begin(), alignedShape.end());
  dnnl::memory::dims strides(dims.size(), 1);
  for (int d = static_cast<int>(dims.size()) - 2; d >= 0; --d) strides[d] = strides[d + 1] * dims[d + 1];
  return dnnl::memory::desc(dims, dnnl::memory::data_type::s8, strides);
}

// The BOOL condition's bytes are 0/1, which s8 reads as the same values;
// binary_select treats any nonzero src2 as true -- native truthiness of BOOL.
// `conditionAligned` is empty for a condition shaped like the result.
SelectArtifact buildSelect(NDArray* condition, const std::vector<LongType>& conditionAligned, NDArray* x, NDArray* y,
                           NDArray* z, bool allowEmpty) {
  SelectArtifact built;
  built.condition = conditionAligned.empty() ? selectOperandDesc(condition, dnnl::memory::data_type::s8)
                                             : alignedConditionDesc(conditionAligned);
  built.x = selectOperandDesc(x, onednnUtils::storageType(x->dataType()));
  built.y = selectOperandDesc(y, onednnUtils::storageType(y->dataType()));
  built.z = selectOperandDesc(z, onednnUtils::storageType(z->dataType()));
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  built.pd = dnnl::binary::primitive_desc(engine, dnnl::algorithm::binary_select, built.x, built.y, built.condition,
                                          built.z, kernelspec::oneDnnStrictAttr(), allowEmpty);
  if (built.pd.get(true) != nullptr) built.primitive = dnnl::binary(built.pd);
  return built;
}

// The ternary-select region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::TernarySelectRegion& ternarySelectRegion(const ResolvedProgramCall& call,
                                                           kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::TernarySelectRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeTernarySelectRegion(c); });
}

class OneDnnSelectPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDNN binary_select"; }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::TernarySelectRegion& region = ternarySelectRegion(call, state);
    if (!region.ok()) return region.reason;
    if (inputs.size() != 3 || outputs.size() != 1) return "oneDNN binary_select needs (condition, x, y) and one result";
    NDArray* condition = inputs[0];
    NDArray* x = inputs[1];
    NDArray* y = inputs[2];
    NDArray* z = outputs[0];
    using kernelspec::ElementwisePlacement;
    // dnnl binary_select broadcasts only its condition (binary_md_check: src2's extent on an axis is 1
    // or the result's); the two values are the result's own shape.
    const bool conditionBroadcast = region.placements.condition == ElementwisePlacement::BROADCAST;
    if ((!conditionBroadcast && region.placements.condition != ElementwisePlacement::FULL) ||
        region.placements.x != ElementwisePlacement::FULL || region.placements.y != ElementwisePlacement::FULL)
      return "oneDNN binary_select is bound for identically shaped values and a condition that is shaped like "
             "them or broadcasts by unit axes";
    if (!x->isSameShape(z) || !y->isSameShape(z)) return "oneDNN binary_select needs both values shaped like the result";
    const std::string values = onednnUtils::operandRejection("ONEDNN SELECT", kernelspec::OneDnnTypeCheck::DATA_TYPE, {x, y, z});
    if (!values.empty()) return values;
    // A non-BOOL condition is bound denseAs(BOOL) (onednnOps.cpp), so run()
    // receives the BOOL bits it binds as s8, dense, at the condition's own shape.
    if (conditionBroadcast) {
      const std::vector<LongType>& aligned = region.alignedShape[0];
      if (static_cast<int>(aligned.size()) != z->rankOf())
        return "oneDNN binary_select needs the condition's aligned shape at the result's rank";
      LongType alignedLength = 1;
      for (int d = 0; d < z->rankOf(); ++d) {
        const LongType extent = aligned[static_cast<size_t>(d)];
        if (extent != 1 && extent != z->sizeAt(d)) return "oneDNN binary_select: the condition does not broadcast to the result";
        alignedLength *= extent;
      }
      if (condition->isEmpty() || alignedLength != condition->lengthOf())
        return "oneDNN binary_select: the condition's aligned shape does not cover the condition";
      if (condition->dataType() == DataType::BOOL && !kernelspec::vendorTensorLayoutOf(*condition).isDenseC())
        return "oneDNN binary_select binds a broadcast condition at its aligned shape, which needs a dense C-order "
               "buffer";
    } else {
      if (!condition->isSameShape(z)) return "oneDNN binary_select needs a FULL condition shaped like the result";
      for (int axis = 0; axis < condition->rankOf(); ++axis)
        if (condition->sizeAt(axis) > 1 && condition->strideAt(axis) <= 0)
          return "oneDNN binary_select needs a condition with positive strides";
    }
    // The documented pairing (s8 condition; this value type on this ISA) is
    // proven by building the descriptor, not assumed.
    const SelectArtifact probe = buildSelect(condition, conditionBroadcast ? region.alignedShape[0] : std::vector<LongType>{},
                                             x, y, z, /*allowEmpty=*/true);
    if (probe.pd.get(true) == nullptr) return "this oneDNN build has no binary_select for this value type";
    return "";
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    NDArray* condition = inputs.at(0);
    NDArray* x = inputs.at(1);
    NDArray* y = inputs.at(2);
    NDArray* z = outputs.at(0);
    if (condition->dataType() != DataType::BOOL)
      THROW_EXCEPTION("oneDNN binary_select binds its condition as s8: its condition slot must be bound denseAs(BOOL)");
    SelectArtifact& artifact = _select.getOrBuild(call, [&]() {
      // The region capability() decoded for this call.
      const kernelspec::TernarySelectRegion& region = ternarySelectRegion(call, state);
      const bool conditionBroadcast = region.placements.condition == kernelspec::ElementwisePlacement::BROADCAST;
      return buildSelect(condition, conditionBroadcast ? region.alignedShape[0] : std::vector<LongType>{}, x, y, z,
                         /*allowEmpty=*/false);
    });
    auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    dnnl::stream& stream = onednnUtils::threadStream();
    dnnl::memory conditionMemory(artifact.condition, engine, condition->buffer());
    dnnl::memory xMemory(artifact.x, engine, x->buffer());
    dnnl::memory yMemory(artifact.y, engine, y->buffer());
    dnnl::memory zMemory(artifact.z, engine, z->buffer());
    artifact.primitive.execute(stream, {{DNNL_ARG_SRC_0, xMemory},
                                        {DNNL_ARG_SRC_1, yMemory},
                                        {DNNL_ARG_SRC_2, conditionMemory},
                                        {DNNL_ARG_DST, zMemory}});
    stream.wait();
    return Status::OK;
  }

 private:
  kernelspec::DelegationArtifactCache<SelectArtifact> _select;
};

}  // namespace

kernelspec::VendorPrimitive& oneDnnSelectPrimitive() {
  static OneDnnSelectPrimitive primitive;
  return primitive;
}

kernelspec::VendorPrimitive& oneDnnEltwisePrimitive() {
  static OneDnnEltwisePrimitive primitive;
  return primitive;
}

kernelspec::VendorPrimitive& oneDnnReductionPrimitive() {
  static OneDnnReductionPrimitive primitive;
  return primitive;
}

kernelspec::VendorPrimitive& oneDnnPoolingPrimitive() {
  static OneDnnPoolingPrimitive primitive;
  return primitive;
}

kernelspec::VendorPrimitive& oneDnnSoftmaxPrimitive() {
  static OneDnnSoftmaxPrimitive primitive;
  return primitive;
}

kernelspec::VendorPrimitive& oneDnnBatchNormPrimitive() {
  static OneDnnBatchNormPrimitive primitive;
  return primitive;
}

kernelspec::VendorPrimitive& oneDnnLrnPrimitive() {
  static OneDnnLrnPrimitive primitive;
  return primitive;
}

kernelspec::VendorPrimitive& oneDnnLrnBackwardPrimitive() {
  static OneDnnLrnBackwardPrimitive primitive;
  return primitive;
}

kernelspec::VendorPrimitive& oneDnnMatmulPrimitive() {
  static OneDnnMatmulPrimitive primitive;
  return primitive;
}

kernelspec::VendorPrimitive& oneDnnVmlErfPrimitive() {
#ifdef HAVE_MKL_VML
  static OneDnnVmlErfPrimitive primitive;
  return primitive;
#else
  // Never reached: onednnOps.cpp only registers a DelegatedOp naming this primitive inside its
  // own #ifdef HAVE_MKL_VML block, exactly as the deleted erf.cpp was entirely guarded by it.
  throw std::runtime_error("oneDNN VML transcendental-pair primitive requested without HAVE_MKL_VML");
#endif
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
