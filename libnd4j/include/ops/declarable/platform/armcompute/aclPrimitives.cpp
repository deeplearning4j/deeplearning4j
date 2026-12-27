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

#include "aclPrimitives.h"

#include <graph/cpu/AclKernelExprLane.h>
#include <graph/kernelspec/AclElements.h>
#include <graph/kernelspec/BatchnormAffineTerms.h>
#include <graph/kernelspec/ContractRegion.h>
#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/IndexReadRegionMapping.h>
#include <graph/kernelspec/NormRegion.h>
#include <graph/kernelspec/NumericsPermission.h>
#include <graph/kernelspec/TernarySelectRegion.h>
#include <graph/kernelspec/VendorLayoutMap.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/VendorTensorLayoutSlot.h>
#include <math/KernelMathConstants.h>
#include <ops/declarable/helpers/addBias.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/lrn.h>
#include <ops/declarable/platform/VendorNativeFixup.h>
#include <ops/declarable/helpers/cpu/SoftmaxNumerics.h>
#include <execution/Threads.h>
#include <ops/declarable/helpers/batchnorm.h>

#include <algorithm>
#include <deque>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// Covers every unqualified kernelspec:: name (ExprOp, ResolvedProgramCall,
// AdapterQuery, OperandAdapter, EpilogueActivation, ElementwiseBinaryRegion,
// NormRegionKind, WindowRegion, ...) for the REST of this translation unit,
// across every anonymous namespace and out-of-line member definition below --
// a using-directive at this (platforms) scope is visible to every nested
// block opened afterward in the same enclosing namespace.
using namespace kernelspec;  // NOLINT

namespace {

bool aclIsDenseContiguousC(NDArray* array) {
  return array != nullptr && !array->hasPaddedBuffer() && shape::isDenseRowMajor(array->shapeInfo());
}

// Fast 4-way unrolled 64-bit content hash over dense contiguous weight bytes.
// Used to safely cache ACL layers that run prepare() (weight packing) once while
// immediately rebuilding if weights are mutated in-place (training / unit tests).
uint64_t aclFastContentHash64(const void* data, size_t bytes) {
  uint64_t h0 = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(bytes);
  uint64_t h1 = 0xbf58476d1ce4e5b9ULL;
  uint64_t h2 = 0x94d049bb133111ebULL;
  uint64_t h3 = 0x517cc1b727220a95ULL;
  const auto* p = static_cast<const uint8_t*>(data);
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

std::string aclWeightPtrCacheSuffix(NDArray* weights) {
  const uintptr_t ptr = reinterpret_cast<uintptr_t>(weights->buffer());
  static constexpr char kHex[] = "0123456789abcdef";
  char buf[18];
  buf[0] = 'w';
  buf[1] = '=';
  for (int shift = 60, pos = 2; shift >= 0; shift -= 4, ++pos) {
    buf[pos] = kHex[(ptr >> shift) & 0xFULL];
  }
  return std::string(buf, sizeof(buf));
}

// The one ACL representability adapter: wraps the SAME aclOperandRule()
// admission armOperandRejection itself wraps, so a row built from this
// adapter accepts exactly the operands the equivalent hand-written
// PLATFORM_CHECK's armOperandRejection({...}, computeTypes) call did. adapt()
// is identity -- every primitive below builds its own ACL tensor
// import/allocate/copy (ArmFunction, ArmFunctionWeighted, or the raw
// Arm_Tensor pattern) directly from the NDArray it is handed, exactly as the
// hand-written helpers this replaces already did.
class AclRepresentableAdapter final : public OperandAdapter {
 public:
  explicit AclRepresentableAdapter(std::vector<DataType> computeTypes) : _computeTypes(std::move(computeTypes)) {}
  const char* name() const override { return "acl.representable"; }
  std::string admit(const AdapterQuery& query) const override {
    kernelspec::VendorOperandRule rule = kernelspec::aclOperandRule();
    rule.computeTypes = _computeTypes;
    return kernelspec::vendorOperandRejection(rule, {query.operand()});
  }

 private:
  std::vector<DataType> _computeTypes;
};

// ── configured-artifact caching, written once ───────────────────────────────
// ACL's own configure() (NEGEMM especially) is expensive -- building and
// re-configuring a vendor function on every call throws that cost away every
// time the SAME (shape, stride, dtype, order, entry, values) call repeats, as
// every decode-loop step does. kernelspec::DelegationArtifactCache<Artifact>
// keys on call.fingerprint, which already carries all of that, so a
// configured artifact built once is valid for every later call with the same
// key. Only the buffer BINDING is redone per call (below); the TensorInfo and
// the configured function are reused as-is.
//
// armPrepareCachedTensor makes the same import-or-copy decision every
// hand-written helper this file replaced used to make per call (import the
// caller's own buffer when unpadded, else allocate ACL's own dense buffer and
// stage through copyToTensor/copyFromTensor), now made ONCE at artifact-build
// time and recorded in the returned bool so every later call on the same key
// repeats the identical decision without re-testing it: the fingerprint
// already fixes the operand's strides (hence its padding), so the decision
// cannot change between two calls sharing one key.
bool armPrepareCachedTensor(NDArray* array, Arm_Tensor& tensor) {
  const bool imported = !array->hasPaddedBuffer() && !tensor.info()->has_padding();
  if (imported) {
    tensor.allocator()->import_memory(array->buffer());
  } else {
    tensor.allocator()->allocate();
  }
  return imported;
}

// Re-binds `tensor`'s buffer for THIS call of an already-built, cached
// artifact. `imported` is armPrepareCachedTensor's own recorded decision for
// this tensor: true re-imports `array`'s own (possibly new) buffer address --
// ACL requires free() before a second import_memory() on one allocator, so
// free() always runs first -- false leaves the tensor's persistently
// allocated (at build time) ACL-owned buffer alone and instead reports
// `array` through `stageCopyFrom` for the caller's own copyToTensor/
// copyFromTensor around the run, exactly as the uncached helpers always did.
void armRebindCachedTensor(NDArray* array, Arm_Tensor& tensor, bool imported, NDArray** stageCopyFrom) {
  if (imported) {
    if (!tensor.allocator()->is_allocated() || tensor.buffer() != static_cast<uint8_t*>(array->buffer())) {
      if (tensor.allocator()->is_allocated()) tensor.allocator()->free();
      tensor.allocator()->import_memory(array->buffer());
    }
  } else {
    *stageCopyFrom = array;
  }
}

// The cached counterpart of the two-input, one-output raw-tensor artifact
// every arithmetic op (add/subtract/multiply/divide/minimum/maximum/pow) and
// unary-math square share: the TensorInfo-initialized tensors and the
// configured `F` are built once per call.fingerprint and kept; only the
// buffer binding (armRebindCachedTensor) and the run/copy-back repeat.
template <typename F>
struct ArmBinaryArtifact {
  Arm_Tensor aTensor, bTensor, outTensor;
  bool aImported = false, bImported = false, outImported = false;
  F function;
};

// The shared two-input, one-output raw-tensor primitive body: every
// arithmetic op (add/subtract/multiply/divide/minimum/maximum/pow) imports
// `a`/`b`/`out` through getArmTensorInfo exactly as add.cpp did, configures
// `F` with `args...`, runs it and copies the output back when ACL could not
// import it directly. Written once; `F::configure`'s own argument list
// (ConvertPolicy for ADD/SUB, scale+ConvertPolicy+RoundingPolicy for MUL,
// nothing for DIV/MIN/MAX/POW) is forwarded unchanged per call site. One
// `DelegationArtifactCache<ArmBinaryArtifact<F>>` per distinct `F` (a
// function-local static of this template -- one instantiation, hence one
// cache, per concrete ACL function type: ADD, SUB, MUL, DIV, MIN, MAX, POW,
// and square's own NEPixelWiseMultiplication, never share a cache).
template <typename F, typename... ConfigArgs>
void runArmBinaryFunction(const ResolvedProgramCall& call, NDArray* a, NDArray* b, NDArray* out,
                          ConfigArgs&&... args) {
  static kernelspec::DelegationArtifactCache<ArmBinaryArtifact<F>> cache;
  ArmBinaryArtifact<F>& artifact = cache.getOrBuild(call, [&](ArmBinaryArtifact<F>& built) {
    built.aTensor.allocator()->init(getArmTensorInfo(*a, Arm_DataLayout::UNKNOWN));
    built.bTensor.allocator()->init(getArmTensorInfo(*b, Arm_DataLayout::UNKNOWN));
    built.outTensor.allocator()->init(getArmTensorInfo(*out, Arm_DataLayout::UNKNOWN));
    built.function.configure(&built.aTensor, &built.bTensor, &built.outTensor, args...);
    built.aImported = armPrepareCachedTensor(a, built.aTensor);
    built.bImported = armPrepareCachedTensor(b, built.bTensor);
    built.outImported = armPrepareCachedTensor(out, built.outTensor);
  });

  NDArray* copyA = nullptr;
  NDArray* copyB = nullptr;
  NDArray* copyOut = nullptr;
  armRebindCachedTensor(a, artifact.aTensor, artifact.aImported, &copyA);
  armRebindCachedTensor(b, artifact.bTensor, artifact.bImported, &copyB);
  armRebindCachedTensor(out, artifact.outTensor, artifact.outImported, &copyOut);
  if (copyA) copyToTensor(*copyA, artifact.aTensor);
  if (copyB) copyToTensor(*copyB, artifact.bTensor);

  syncAclPrimitiveThreads();
  artifact.function.run();
  if (copyOut) copyFromTensor(artifact.outTensor, *copyOut);
}

// The one-input, one-output counterpart of ArmBinaryArtifact/runArmBinaryFunction
// above, for every single-tensor-stream ACL primitive (NEActivationLayer's
// RELU/CLAMP/LEAKY_RELU/TANH, NEExpLayer, NELogLayer): built once per
// call.fingerprint, replayed through armRebindCachedTensor on every later
// call sharing that key.
template <typename F>
struct ArmUnaryArtifact {
  Arm_Tensor inTensor, outTensor;
  bool inImported = false, outImported = false;
  F function;
};

template <typename F, typename... ConfigArgs>
void runArmUnaryFunction(const ResolvedProgramCall& call, NDArray* x, NDArray* z, ConfigArgs&&... args) {
  static kernelspec::DelegationArtifactCache<ArmUnaryArtifact<F>> cache;
  ArmUnaryArtifact<F>& artifact = cache.getOrBuild(call, [&](ArmUnaryArtifact<F>& built) {
    built.inTensor.allocator()->init(getArmTensorInfo(*x, Arm_DataLayout::UNKNOWN));
    built.outTensor.allocator()->init(getArmTensorInfo(*z, Arm_DataLayout::UNKNOWN));
    built.function.configure(&built.inTensor, &built.outTensor, args...);
    built.inImported = armPrepareCachedTensor(x, built.inTensor);
    built.outImported = armPrepareCachedTensor(z, built.outTensor);
  });

  NDArray* copyIn = nullptr;
  NDArray* copyOut = nullptr;
  armRebindCachedTensor(x, artifact.inTensor, artifact.inImported, &copyIn);
  armRebindCachedTensor(z, artifact.outTensor, artifact.outImported, &copyOut);
  if (copyIn) copyToTensor(*copyIn, artifact.inTensor);

  syncAclPrimitiveThreads();
  artifact.function.run();
  if (copyOut) copyFromTensor(artifact.outTensor, *copyOut);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// AclActivationPrimitive -- ELEMENTWISE/1 ACTIVATION body. Lifted verbatim
// from aclElementwiseDerived.cpp's AclElementwiseExecutor.
// ════════════════════════════════════════════════════════════════════════════
namespace {

// ADR-0159 Section 3b: SILU and GELU (central GELU_SIGMOID) rows route through the sealed ACL
// KernelExpr lane (runArmKernelExpr), which needs a live graph::Context this builder's
// VendorPrimitive::run never receives; both are a plain ActivationLayerInfo call instead, the same
// shape SIGMOID/ELU/SOFTPLUS use. Confirmed against the pinned ACL release
// (v25.04, libnd4j/cmake/Dependencies.cmake's ARMCOMPUTE_VERSION; cached headers under
// ~/.libnd4j/dep-cache/armcompute/v25.04-00bea431/install/arm_compute/function_info/
// ActivationLayerInfo.h): ACL's SWISH activation function enumerator (f(x) = x / (1 + exp(-a*x)) =
// x * logistic(a*x)) IS present in this release. gelu.cpp's own prior comment already established
// that sd's `gelu` op is the sigmoid/swish approximation (EpilogueActivation::GELU_SIGMOID, scale
// kFastGeluScaleF32), NOT the erf form ACL's own GELU enumerator computes (0.5 x (1 +
// erf(x / sqrt(2))), which differs from the swish form by up to ~2e-2 absolute, per that file's own
// measurement) -- so GELU_SIGMOID is admitted here through ACL's SWISH enumerator at
// a=kFastGeluScaleF32, never through ACL's native GELU enumerator, exactly preserving the deleted
// hand file's numerics. SILU is ACL's SWISH enumerator at a=1 (silu.cpp's own x * sigmoid(x) =
// x / (1 + exp(-x))). Both run on every element at the vendor's accuracy.

// The offered ELEMENTWISE/1 activation of `call`, decoded once per call through its DelegationCallState.
const kernelspec::OfferedActivationRegion& aclOfferedActivation(const ResolvedProgramCall& call,
                                                                kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::OfferedActivationRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeOfferedActivationRegion(c); });
}

// ACL's activation and exp kernels run whenever the vendor implements the activation. RELU, CLAMP and
// LEAKY_RELU are fixed up to the native functor by aclActivationFixup (NaN, +-0, infinite and subnormal
// edges are recomputed natively). The transcendental activations (TANH, EXP, ELU, SIGMOID, SOFTPLUS, SILU,
// GELU_SIGMOID, SWISH): delegated to ACL NEON by user ruling 2026-11-25. Accuracy is UNTESTED on the dev
// host (no ARM runner) and no NEON evaluator bound is declared in TranscendentalUlpBounds.h.

}  // namespace

// ── ACL fix-up helpers (contract: ops/declarable/platform/VendorNativeFixup.h) ──
// A trust predicate answers whether the ACL result for one element is known to equal the native functor's
// result. Untrusted elements are recomputed natively, so the output is native-exact where the predicate fails.
namespace {

// Normal, nonzero, finite magnitude (zero, subnormal, NaN and infinity all fail).
template <typename T>
inline bool aclNormalNonzeroFinite(T v) {
  return std::isfinite(v) && std::fabs(v) >= std::numeric_limits<T>::min();
}

// Zero or a non-subnormal value (NaN fails).
template <typename T>
inline bool aclNotSubnormal(T v) {
  return v == T(0) || std::fabs(v) >= std::numeric_limits<T>::min();
}

// alpha * x is computed exactly in double (exact for T = float) and judged against T's normal range without
// narrowing the product: trusted only for an exact zero or a magnitude in [min, max] of T, so the rounded
// T product is normal (never subnormal, never overflowed).
template <typename T>
inline bool aclProductNormalOrZero(T x, T alpha) {
  const double p = static_cast<double>(x) * static_cast<double>(alpha);
  if (p == 0.0) return true;
  const double m = std::fabs(p);
  return m >= static_cast<double>(std::numeric_limits<T>::min()) &&
         m <= static_cast<double>(std::numeric_limits<T>::max());
}

// MIN/MAX pair trust: no NaN, no +0/-0 tie, no subnormal operand.
template <typename T>
inline bool aclPairTrusted(T a, T b) {
  return !std::isnan(a) && !std::isnan(b) && !(a == T(0) && b == T(0)) && aclNotSubnormal(a) && aclNotSubnormal(b);
}

// PRELU trust (x = input, alpha = slope): x is normal and nonzero, and alpha * x is normal or exactly zero.
template <typename T>
inline bool aclPreluTrusted(T x, T alpha) {
  return aclNormalNonzeroFinite(x) && aclProductNormalOrZero(x, alpha);
}

// LEAKY_RELU trust: v is normal and nonzero, and alpha * v is normal or exactly zero.
template <typename T>
inline bool aclLeakyTrusted(T v, T alpha) {
  return aclNormalNonzeroFinite(v) && aclProductNormalOrZero(v, alpha);
}

// Clamp family. Native (helpers/cpu/clip.cpp:269-271, high bound first): v > cHi ? hi : (v < cLo ? lo : v), NaN
// resolved by clampNan. The high-first order is native's literal order. cLo <= cHi does NOT always hold: two
// ascending bounds strictly inside one gap between adjacent T values give cLo = ceil_T(b_lo) one step above
// cHi = floor_T(b_hi). No T value lies strictly between two adjacent T values, so x > cHi and x < cLo never
// both hold there and this select is native's for every x. The values still satisfy lo <= hi (ties round alike). lo / hi are the bound VALUES
// T(b) and cLo / cHi the exact-compare thresholds ceil_T(b) / floor_T(b), already resolved by the caller through
// kernelspec::epilogueClampLowCompare / epilogueClampHighCompare (which own the NaN = the value rule). ACL's LU_BOUNDED_RELU compares against the value,
// which is native everywhere except x = +-0 against a zero value whose threshold is not that zero (a nonzero bound
// rounded to zero): native returns the value there. Every +-0 is untrusted whenever a value is zero, so that cell is
// always recomputed here. Infinite inputs are never trusted, so RELU's +inf (native RELU has no upper bound) is
// always recomputed natively.
inline uint32_t aclFloatBits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

template <typename T>
void aclClampFixup(NDArray& x, NDArray& z, T lo, T hi, T cLo, T cHi, kernelspec::EpilogueClampNaN nan,
                   const std::function<void()>& vendor) {
  const bool zeroUntrusted = lo == T(0) || hi == T(0);
  auto nativeFn = [lo, hi, cLo, cHi, nan](T v) -> T {
    if (std::isnan(v)) {
      switch (nan) {
        case kernelspec::EpilogueClampNaN::LOW_BOUND: return lo;
        case kernelspec::EpilogueClampNaN::HIGH_BOUND: return hi;
        default: return v;
      }
    }
    return v > cHi ? hi : (v < cLo ? lo : v);
  };
  if constexpr (std::is_same_v<T, float>) {
    // IEEE-754 float magnitude bit range: normal finite floats have mag in [0x00800000, 0x7F7FFFFF];
    // +-0 has mag == 0; subnormals, +-inf, and NaN all fail (mag - 0x00800000u) < 0x7F000000u.
    vendorfixup::fixupEdgesAliasSafe<float>(
        x, z,
        [zeroUntrusted](float v) {
          const uint32_t mag = aclFloatBits(v) & 0x7FFFFFFFu;
          const bool normalFinite = (mag - 0x00800000u) < 0x7F000000u;
          return zeroUntrusted ? normalFinite : (normalFinite || mag == 0u);
        },
        nativeFn, vendor);
    return;
  }
  vendorfixup::fixupEdgesAliasSafe<T>(x, z,
      [zeroUntrusted](T v) {
        if (!std::isfinite(v)) return false;
        if (v == T(0)) return !zeroUntrusted;
        const T a = v < T(0) ? -v : v;
        return a >= std::numeric_limits<T>::min();
      },
      nativeFn, vendor);
}

// MIN/MAX. Native sd_max<T>/sd_min<T,T,T> return the second operand on a NaN or a tie (ops.h:301-311).
template <typename T>
void aclBinaryMinMaxFixup(NDArray& x, NDArray& y, NDArray& z, bool isMax, const std::function<void()>& vendor) {
  if (isMax) {
    vendorfixup::fixupEdgesBinaryAliasSafe<T>(x, y, z, [](T a, T b) { return aclPairTrusted<T>(a, b); },
                                              [](T a, T b) -> T { return sd::math::sd_max<T>(a, b); }, vendor);
  } else {
    vendorfixup::fixupEdgesBinaryAliasSafe<T>(x, y, z, [](T a, T b) { return aclPairTrusted<T>(a, b); },
                                              [](T a, T b) -> T { return sd::math::sd_min<T, T, T>(a, b); }, vendor);
  }
}

// PRELU. Native (helpers/cpu/activations.cpp:158-163): x < 0 ? x * alpha : x. ACL NEPReluLayer computes
// x > 0 ? x : alpha * x. Both agree on normal nonzero x, so the untrusted +-0 edges are recomputed natively.
// Supports both identically shaped alpha and right-aligned trailing-broadcast alpha (both C-order packed).
template <typename T>
void aclPreluFixup(NDArray& x, NDArray& alpha, NDArray& z, const std::function<void()>& vendor) {
  if (x.isSameShape(&alpha)) {
    vendorfixup::fixupEdgesBinaryAliasSafe<T>(x, alpha, z, [](T v, T a) { return aclPreluTrusted<T>(v, a); },
                                              [](T v, T a) -> T { return v < T(0) ? v * a : v; }, vendor);
    return;
  }
  const int rank = x.rankOf();
  const int aRank = alpha.rankOf();
  const int pad = rank - aRank;
  std::vector<LongType> xShape(static_cast<size_t>(rank));
  std::vector<LongType> aBcastStrides(static_cast<size_t>(rank), 0);
  for (int d = 0; d < rank; ++d) {
    xShape[static_cast<size_t>(d)] = x.sizeAt(d);
    if (d >= pad) {
      const int ad = d - pad;
      aBcastStrides[static_cast<size_t>(d)] = alpha.sizeAt(ad) == 1 ? 0 : alpha.strideAt(ad);
    }
  }
  const T* xp = x.bufferAsT<T>();
  const T* ap = alpha.bufferAsT<T>();
  auto alphaAt = [&](LongType flatIdx) -> T {
    LongType rem = flatIdx;
    LongType aOff = 0;
    for (int d = rank - 1; d >= 0; --d) {
      const LongType dim = xShape[static_cast<size_t>(d)];
      const LongType coord = rem % dim;
      rem /= dim;
      aOff += coord * aBcastStrides[static_cast<size_t>(d)];
    }
    return ap[aOff];
  };
  vendorfixup::fixupIndexed<T>(
      x.lengthOf(), z.bufferAsT<T>(), x.buffer() == z.buffer() || alpha.buffer() == z.buffer(),
      [&](LongType i) { return aclPreluTrusted<T>(xp[i], alphaAt(i)); },
      [&](LongType i) -> T {
        const T v = xp[i];
        return v < T(0) ? v * alphaAt(i) : v;
      },
      vendor);
}

// ── Structural edges of the delegated NEON transcendentals ──
// ACL v25.04 src/core/NEON/NEMath.inl: vexpq_f32 (:169-228) SELECTS 0 below -86.64 and +inf above 88.37;
// vlogq_f32 (:295-310) decodes the exponent bits, so a zero, negative, subnormal or non-finite argument yields no
// logarithm; vpowq_f32 (:333-335) is vexpq_f32(n * vlogq_f32(x)). Native sd_exp clamps its argument to [-88, 88]
// (templatemath.h) and p_log substitutes SD_EPSILON, rounded to T, for 0 (platformmath.h). Those are discrete native
// semantics, not accuracy: an element outside the bands below is recomputed by native's own functor, never a
// hardcoded value. Inside them the NEON interior stays delegated (user ruling 2026-11-25; accuracy UNTESTED on the
// dev host, no NEON evaluator bound declared in TranscendentalUlpBounds.h).
constexpr float kAclExpArgumentLow = -86.0f;  // above vexpq_f32's -86.64 flush to 0; exp(-86) = 4.5e-38 is normal
constexpr float kAclExpArgumentHigh = 88.0f;  // native's own clamp edge, below vexpq_f32's 88.37 overflow

// An exp argument both evaluate the same way structurally: finite and inside [kAclExpArgumentLow, kAclExpArgumentHigh].
template <typename T>
inline bool aclExpArgumentTrusted(T t) {
  return std::isfinite(t) && t >= static_cast<T>(kAclExpArgumentLow) && t <= static_cast<T>(kAclExpArgumentHigh);
}

// Finite and zero or normal: a subnormal argument may be flushed by a NEON kernel.
template <typename T>
inline bool aclFiniteNotSubnormal(T v) {
  return std::isfinite(v) && (v == T(0) || std::fabs(v) >= std::numeric_limits<T>::min());
}

// A logarithm argument vlogq_f32 decodes as native's logf does: finite, normal and positive.
template <typename T>
inline bool aclLogArgumentTrusted(T v) {
  return std::isfinite(v) && v >= std::numeric_limits<T>::min();
}

// SWISH-shaped x / (1 + exp(-a * x)) (SILU a = 1, GELU_SIGMOID a = 1.702, SWISH a = beta): exp(-a * x) overflows to
// +inf above 88.37 (result +-0) where native clamps to exp(88).
template <typename T>
inline bool aclSwishTrusted(T v, T a) {
  const T ax = a * v;
  return aclFiniteNotSubnormal(v) && std::isfinite(ax) && -ax <= static_cast<T>(-kAclExpArgumentLow);
}

// A softmax / log_softmax row NESoftmaxLayer / NELogSoftmaxLayer computes as native does structurally: every element
// finite and every shift x - rowMax at or above kAclExpArgumentLow, so no exponential of a shift reaches vexpq_f32's
// flush to 0 (native's weight there is exp(shift) down to sd_exp's domain edge, kSoftmaxExpDomain). Any other row is
// native's own softmaxnumerics::boundedRow, bit for bit.
inline bool aclSoftmaxRowTrusted(const float* row, LongType stride, LongType length) {
  float lo = std::numeric_limits<float>::infinity();
  float hi = -std::numeric_limits<float>::infinity();
  for (LongType j = 0; j < length; ++j) {
    const float v = row[j * stride];
    if (!std::isfinite(v)) return false;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return length == 0 || (lo - hi) >= kAclExpArgumentLow;
}

// Whether `pred` holds for every element of `a` (FLOAT32 storage), each read through its own offsets: the TADs of `a`
// along its last axis, so a view is walked correctly.
template <typename Pred>
bool aclEveryElement(NDArray& a, Pred pred) {
  if (a.isEmpty()) return true;
  const int last = a.rankOf() - 1;
  auto pack = ConstantTadHelper::getInstance().tadForDimensions(a.shapeInfo(), static_cast<LongType>(last));
  const LongType* offsets = pack->primaryOffsets();
  const LongType rows = pack->numberOfTads();
  const LongType length = a.sizeAt(last);
  const LongType stride = a.strideAt(last);
  const float* p = a.bufferAsT<float>();
  for (LongType r = 0; r < rows; ++r)
    for (LongType j = 0; j < length; ++j)
      if (!pred(p[offsets[r] + j * stride])) return false;
  return true;
}

// NEBatchNormalizationLayer computes 1 / sqrt(var + eps) with the reciprocal-square-root ESTIMATE and Newton steps on
// every fp32 path (ACL v25.04: batchnormalization/impl/NEON/fp32.cpp wrapper::vinvsqrt = NEMath.inl:124
// vinvsqrtq_f32; impl/SVE/fp32.cpp svrsqrte_f32 + 2x svrsqrts_f32; fuse_batch_normalization/generic/impl.h:109),
// where native (helpers/cpu/batchnorm.cpp:111-138) divides by sd_sqrt(v + eps). The interior is delegated (user
// ruling 2026-11-25, accuracy UNTESTED). Its structural edges are native: a var + eps (in double, as native forms
// it) that is zero, subnormal, negative, infinite or NaN -- where the Newton step's 0 * inf yields NaN and native
// yields +-inf or 0 -- or a non-finite mean / gamma / beta / x. Then native's own helpers::batchnorm computes the
// tensor (its helper is per tensor).
bool aclBatchnormTrusted(const std::vector<NDArray*>& inputs, double epsilon) {
  const double floatMin = static_cast<double>(std::numeric_limits<float>::min());
  const double floatMax = static_cast<double>(std::numeric_limits<float>::max());
  const auto finite = [](float v) { return std::isfinite(v); };
  const bool varianceTrusted = aclEveryElement(*inputs[2], [epsilon, floatMin, floatMax](float v) {
    const double s = static_cast<double>(v) + epsilon;
    return std::isfinite(s) && s >= floatMin && s <= floatMax;
  });
  if (!varianceTrusted) return false;
  if (!aclEveryElement(*inputs[1], finite)) return false;
  if (inputs.size() == 5 && (!aclEveryElement(*inputs[3], finite) || !aclEveryElement(*inputs[4], finite)))
    return false;
  return aclEveryElement(*inputs[0], finite);
}

// NENormalizationLayer (ACL v25.04 src/cpu/kernels/norm_layer/generic/neon/impl.h) forms
// normalized = vpow(kappa + coeff * S, beta) and writes x * vinv(normalized). The tensor is trusted when every x is
// finite and zero or normal, bias is a normal positive float and alpha >= 0 (so the base is normal over its whole
// range [bias, bias + alpha * window * max x^2]), beta * log(base) stays within +-86 over that range (vexpq_f32's
// trusted band, and a normal reciprocal), and every quotient |x| / base^beta is zero or normal. Otherwise native's
// own lrn helper computes the tensor: the window couples a row's elements, and the helper is per tensor.
bool aclLrnTensorTrusted(NDArray& x, const kernelspec::NormRegion& region) {
  const double floatMin = static_cast<double>(std::numeric_limits<float>::min());
  const double floatMax = static_cast<double>(std::numeric_limits<float>::max());
  if (!std::isfinite(region.lrnBias) || region.lrnBias < floatMin) return false;
  if (!std::isfinite(region.lrnAlphaTimesWindow) || region.lrnAlphaTimesWindow < 0.0) return false;
  if (!std::isfinite(region.lrnBeta)) return false;
  auto pack = ConstantTadHelper::getInstance().tadForDimensions(x.shapeInfo(), static_cast<LongType>(x.rankOf() - 1));
  const LongType* offsets = pack->primaryOffsets();
  const LongType rows = pack->numberOfTads();
  const LongType length = x.sizeAt(x.rankOf() - 1);
  const LongType stride = x.strideAt(x.rankOf() - 1);
  const float* xp = x.bufferAsT<float>();
  double maxAbs = 0.0;
  double minNonzeroAbs = floatMax;
  for (LongType r = 0; r < rows; ++r) {
    const float* row = xp + offsets[r];
    for (LongType j = 0; j < length; ++j) {
      const float v = row[j * stride];
      if (!aclFiniteNotSubnormal(v)) return false;
      const double magnitude = std::fabs(static_cast<double>(v));
      if (magnitude > maxAbs) maxAbs = magnitude;
      if (magnitude > 0.0 && magnitude < minNonzeroAbs) minNonzeroAbs = magnitude;
    }
  }
  const double baseLow = region.lrnBias;
  const double baseHigh = region.lrnBias + region.lrnAlphaTimesWindow * maxAbs * maxAbs;
  if (!(baseHigh <= floatMax)) return false;
  const double tA = region.lrnBeta * std::log(baseLow);
  const double tB = region.lrnBeta * std::log(baseHigh);
  const double tMin = std::min(tA, tB);
  const double tMax = std::max(tA, tB);
  const double band = -static_cast<double>(kAclExpArgumentLow);
  if (tMin < -band || tMax > band) return false;
  if (maxAbs == 0.0) return true;
  return minNonzeroAbs * std::exp(-tMax) >= floatMin && maxAbs * std::exp(-tMin) <= floatMax;
}

// Activation fix-up for one offered EpilogueDescriptor. RELU, CLAMP and LEAKY_RELU are made native-exact on their
// edges here. The transcendental activations are delegated to ACL NEON by user ruling 2026-11-25 (accuracy
// UNTESTED on the dev host, no NEON evaluator bound declared in TranscendentalUlpBounds.h); only their structural
// edges (the bands above) are recomputed by native's functor through vendorfixup::fixupActivation. Called with the
// vendor's whole-tensor call as `vendor`, by AclActivationPrimitive and by the GEMM epilogue.
template <typename T>
void aclActivationFixup(const kernelspec::EpilogueDescriptor& d, NDArray& x, NDArray& z,
                        const std::function<void()>& vendor) {
  switch (d.activation) {
    case EpilogueActivation::RELU:
      // Native RELU is x < cutoff ? cutoff : x (ops.h:1181-1203) with no upper bound: high bound is +inf.
      aclClampFixup<T>(x, z, static_cast<T>(d.clampLow), std::numeric_limits<T>::infinity(),
                       static_cast<T>(kernelspec::epilogueClampLowCompare(d)), std::numeric_limits<T>::infinity(),
                       d.clampNan, vendor);
      return;
    case EpilogueActivation::CLAMP:
      aclClampFixup<T>(x, z, static_cast<T>(d.clampLow), static_cast<T>(d.clampHigh),
                       static_cast<T>(kernelspec::epilogueClampLowCompare(d)),
                       static_cast<T>(kernelspec::epilogueClampHighCompare(d)), d.clampNan, vendor);
      return;
    case EpilogueActivation::LEAKY_RELU: {
      // Native LeakyRELU: val < 0 ? alpha * val : val (ops.h:1181-1203).
      const T alpha = static_cast<T>(d.activationAlpha);
      if constexpr (std::is_same_v<T, float>) {
        // Precompute the exact conservative float magnitude interval [loBits, hiBits]
        // where v is normal finite nonzero and double(v) * double(alpha) is in [FLT_MIN, FLT_MAX]
        // (or exact 0 when alpha == 0). Eliminates per-element double promotion & FP multiply
        // across multi-megabyte HiFi-GAN tensors while remaining bit-for-bit identical on all edges.
        uint32_t loBits = 1u;
        uint32_t hiBits = 0u;
        if (std::isfinite(alpha)) {
          if (alpha == 0.0f) {
            loBits = 0x00800000u;
            hiBits = 0x7F7FFFFFu;
          } else if (std::fabs(alpha) >= std::numeric_limits<float>::min()) {
            const double absA = std::fabs(static_cast<double>(alpha));
            const double minD = static_cast<double>(std::numeric_limits<float>::min());
            const double maxD = static_cast<double>(std::numeric_limits<float>::max());
            const double loD = std::max(minD, minD / absA);
            const double hiD = std::min(maxD, maxD / absA);
            if (loD <= hiD) {
              float loF = static_cast<float>(loD);
              if (static_cast<double>(loF) * absA < minD) {
                loF = std::nextafter(loF, std::numeric_limits<float>::infinity());
              }
              float hiF = static_cast<float>(hiD);
              if (static_cast<double>(hiF) * absA > maxD) {
                hiF = std::nextafter(hiF, 0.0f);
              }
              if (std::isfinite(loF) && std::isfinite(hiF) && loF <= hiF) {
                loBits = aclFloatBits(loF) & 0x7FFFFFFFu;
                hiBits = aclFloatBits(hiF) & 0x7FFFFFFFu;
              }
            }
          }
        }
        const bool validRange = hiBits >= loBits;
        const uint32_t span = validRange ? (hiBits - loBits) : 0u;
        vendorfixup::fixupEdgesAliasSafe<float>(
            x, z,
            [validRange, loBits, span](float v) {
              const uint32_t mag = aclFloatBits(v) & 0x7FFFFFFFu;
              return validRange && (mag - loBits) <= span;
            },
            [alpha](float v) -> float { return v < 0.0f ? alpha * v : v; }, vendor);
        return;
      }
      vendorfixup::fixupEdgesAliasSafe<T>(x, z, [alpha](T v) { return aclLeakyTrusted<T>(v, alpha); },
                                          [alpha](T v) -> T { return v < T(0) ? alpha * v : v; }, vendor);
      return;
    }
    // TANH, EXP, ELU, SIGMOID, SOFTPLUS, SILU, GELU_SIGMOID, SWISH: the NEON interior is delegated to ACL by user
    // ruling 2026-11-25 (accuracy UNTESTED on the dev host, no NEON evaluator bound declared in
    // TranscendentalUlpBounds.h). An element at a structural edge is recomputed by native's exact scalar functor
    // directly via fixupEdgesAliasSafe (matching visitNativeActivation in VendorNativeFixup.h) instead of
    // re-switching through fixupActivation's 18-way template dispatch on every branch.
    case EpilogueActivation::EXP:
      vendorfixup::fixupEdgesAliasSafe<T>(
          x, z, [](T v) { return aclExpArgumentTrusted<T>(v); },
          [](T v) -> T { return simdOps::Exp<T>::op(v, nullptr); }, vendor);
      return;
    case EpilogueActivation::SOFTPLUS:
      // SOFT_RELU is log(1 + exp(x)): the same exp argument band.
      vendorfixup::fixupEdgesAliasSafe<T>(
          x, z, [](T v) { return aclExpArgumentTrusted<T>(v); },
          [](T v) -> T { return simdOps::SoftPlus<T>::op(v, nullptr); }, vendor);
      return;
    case EpilogueActivation::SIGMOID:
      // LOGISTIC is 1 / (1 + exp(-x)): exp(-x) overflows to +inf (result 0) where native clamps to exp(88). Where
      // exp(-x) flushes to 0 both give exactly 1.
      vendorfixup::fixupEdgesAliasSafe<T>(
          x, z, [](T v) { return std::isfinite(v) && -v <= static_cast<T>(-kAclExpArgumentLow); },
          [](T v) -> T { return simdOps::Sigmoid<T>::op(v, nullptr); }, vendor);
      return;
    case EpilogueActivation::TANH:
      // vtanhq_f32 clamps to [-10, 10], where tanh is 1.0f either way; a subnormal or non-finite argument is native's.
      vendorfixup::fixupEdgesAliasSafe<T>(
          x, z, [](T v) { return aclFiniteNotSubnormal<T>(v); },
          [](T v) -> T { return simdOps::Tanh<T>::op(v, nullptr); }, vendor);
      return;
    case EpilogueActivation::ELU: {
      // Below the exp flush both give -alpha (native's expm1 clamps at -88 to -1); negative zero (-0.0, which NEON
      // ELU flushes to +0.0), -FLT_MIN, negative subnormals, and non-finite arguments are native's.
      const T alpha = static_cast<T>(d.activationAlpha);
      vendorfixup::fixupEdgesAliasSafe<T>(
          x, z,
          [](T v) {
            return std::isfinite(v) && !(v == T(0) && std::signbit(v)) &&
                   !(v < T(0) && v >= -std::numeric_limits<T>::min());
          },
          [alpha](T v) -> T { return sd::math::sd_elu<T, T>(v, alpha); }, vendor);
      return;
    }
    case EpilogueActivation::SILU:
      if ((d.activationNumerics & kernelspec::EPILOGUE_STORAGE_ROUNDS) != 0) {
        vendorfixup::fixupEdgesAliasSafe<T>(
            x, z, [](T v) { return aclSwishTrusted<T>(v, T(1)); },
            [](T v) -> T {
              const T s = simdOps::Sigmoid<T>::op(v, nullptr);
              return simdOps::Multiply<T, T, T>::op(v, s);
            },
            vendor);
      } else {
        vendorfixup::fixupEdgesAliasSafe<T>(
            x, z, [](T v) { return aclSwishTrusted<T>(v, T(1)); },
            [](T v) -> T { return simdOps::Swish<T>::op(v, nullptr); }, vendor);
      }
      return;
    case EpilogueActivation::GELU_SIGMOID: {
      const T a = static_cast<T>(math::kernel::kFastGeluScaleF32);
      vendorfixup::fixupEdgesAliasSafe<T>(
          x, z, [a](T v) { return aclSwishTrusted<T>(v, a); },
          [](T v) -> T { return simdOps::GELU<T>::op(v, nullptr); }, vendor);
      return;
    }
    case EpilogueActivation::SWISH: {
      const T a = static_cast<T>(d.activationAlpha);
      vendorfixup::fixupEdgesAliasSafe<T>(
          x, z, [a](T v) { return aclSwishTrusted<T>(v, a); },
          [a](T v) -> T {
            T params[1] = {a};
            return simdOps::Swish<T>::op(v, params);
          },
          vendor);
      return;
    }
    default:
      throw std::runtime_error("ACL activation fix-up: the offered activation has no ACL row");
  }
}

}  // namespace

std::string AclActivationPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                               const std::vector<NDArray*>& outputs,
                                               kernelspec::DelegationCallState& state) const {
  if (inputs.size() != 1 || outputs.size() != 1)
    return "ACL ELEMENTWISE/1 admits exactly one input and one output";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  if (x->isEmpty() || z->isEmpty()) return "ACL ELEMENTWISE/1 declines an empty operand";

  const kernelspec::OfferedActivationRegion& region = aclOfferedActivation(call, state);
  if (!region.ok()) return region.reason;
  const EpilogueDescriptor& offered = region.offered;

  // ACL's elementwise kernels read each x before writing its z, so the exact in-place alias keeps the
  // ACL path for every activation; partial overlap never does.
  if (!kernelspec::packedOperandsDisjointOrIdentical(x, z))
    return "ACL ELEMENTWISE/1 needs packed, same-shape, same-order operands with no partial overlap";

  // Every activation ACL implements runs (the namespace comment above states why).
  switch (offered.activation) {
    case EpilogueActivation::RELU:
    case EpilogueActivation::CLAMP:
    case EpilogueActivation::LEAKY_RELU:
    case EpilogueActivation::TANH:
    case EpilogueActivation::EXP:
    case EpilogueActivation::ELU:
    case EpilogueActivation::SIGMOID:
    case EpilogueActivation::SOFTPLUS:
    case EpilogueActivation::SILU:
    case EpilogueActivation::GELU_SIGMOID:
    case EpilogueActivation::SWISH:
      return "";
    // HARD_SIGMOID and THRESHOLDED_RELU have no ACL ActivationFunction enumerator (a single vendor
    // call would not compute them), so they have no mapping here.
    default:
      return "ACL ELEMENTWISE/1 has no mapping for this activation family";
  }
}

Status AclActivationPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                   const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) {
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const kernelspec::OfferedActivationRegion& region = aclOfferedActivation(call, state);
  if (!region.ok()) throw std::runtime_error("ACL ELEMENTWISE run: " + region.reason);
  const EpilogueDescriptor& offered = region.offered;

  switch (offered.activation) {
    case EpilogueActivation::RELU:
    case EpilogueActivation::CLAMP: {
      // RELU is max(x, cutoff) = CLAMP(cutoff, +inf); its descriptor carries no upper bound (clampHigh stays 0.0,
      // EpilogueDescriptor.h), so reading it would run LU_BOUNDED_RELU(a=0, b=0) = 0 for every element. The same
      // (clampLow, +inf) bounds are what aclActivationFixup's RELU case trusts.
      const bool relu = offered.activation == EpilogueActivation::RELU;
      const float low = static_cast<float>(offered.clampLow);
      const float high = relu ? std::numeric_limits<float>::infinity() : static_cast<float>(offered.clampHigh);
      const auto info = armActivationLayerInfo(ArmActivation::CLAMP, low, high);
      aclActivationFixup<float>(offered, *x, *z,
                                [&]() { runArmUnaryFunction<arm_compute::NEActivationLayer>(call, x, z, info); });
      return sd::Status::OK;
    }
    case EpilogueActivation::LEAKY_RELU: {
      const auto info = armActivationLayerInfo(ArmActivation::LEAKY_RELU, static_cast<float>(offered.activationAlpha));
      aclActivationFixup<float>(offered, *x, *z,
                                [&]() { runArmUnaryFunction<arm_compute::NEActivationLayer>(call, x, z, info); });
      return sd::Status::OK;
    }
    // TANH, EXP, ELU, SIGMOID, SOFTPLUS, SILU, GELU_SIGMOID and SWISH below: delegated to ACL NEON by user ruling
    // 2026-11-25. Accuracy is UNTESTED on the dev host (no ARM runner) and no NEON evaluator bound is declared in
    // TranscendentalUlpBounds.h.
    case EpilogueActivation::TANH: {
      const auto info = armActivationLayerInfo(ArmActivation::TANH);
      aclActivationFixup<float>(offered, *x, *z,
                                [&]() { runArmUnaryFunction<arm_compute::NEActivationLayer>(call, x, z, info); });
      return sd::Status::OK;
    }
    case EpilogueActivation::EXP: {
      aclActivationFixup<float>(offered, *x, *z, [&]() { runArmUnaryFunction<arm_compute::NEExpLayer>(call, x, z); });
      return sd::Status::OK;
    }
    case EpilogueActivation::ELU: {
      const float alpha = static_cast<float>(offered.activationAlpha);
      const arm_compute::ActivationLayerInfo info(arm_compute::ActivationLayerInfo::ActivationFunction::ELU, alpha);
      aclActivationFixup<float>(offered, *x, *z,
                                [&]() { runArmUnaryFunction<arm_compute::NEActivationLayer>(call, x, z, info); });
      return sd::Status::OK;
    }
    case EpilogueActivation::SIGMOID: {
      const arm_compute::ActivationLayerInfo info(arm_compute::ActivationLayerInfo::ActivationFunction::LOGISTIC);
      aclActivationFixup<float>(offered, *x, *z,
                                [&]() { runArmUnaryFunction<arm_compute::NEActivationLayer>(call, x, z, info); });
      return sd::Status::OK;
    }
    case EpilogueActivation::SOFTPLUS: {
      const arm_compute::ActivationLayerInfo info(arm_compute::ActivationLayerInfo::ActivationFunction::SOFT_RELU);
      aclActivationFixup<float>(offered, *x, *z,
                                [&]() { runArmUnaryFunction<arm_compute::NEActivationLayer>(call, x, z, info); });
      return sd::Status::OK;
    }
    case EpilogueActivation::SILU: {
      // silu.cpp, same ACL call (SWISH, a=1 -- ActivationLayerInfo's default a=0 would compute
      // x/2, so a=1 must be passed explicitly), now a direct ActivationLayerInfo call instead of
      // the sealed KernelExpr lane.
      const arm_compute::ActivationLayerInfo info(arm_compute::ActivationLayerInfo::ActivationFunction::SWISH, 1.0f);
      aclActivationFixup<float>(offered, *x, *z,
                                [&]() { runArmUnaryFunction<arm_compute::NEActivationLayer>(call, x, z, info); });
      return sd::Status::OK;
    }
    case EpilogueActivation::GELU_SIGMOID: {
      // gelu.cpp: sd's gelu op is the sigmoid/swish approximation, not ACL's native erf-form GELU
      // enumerator (see this file's own comment above) -- SWISH(a=1.702) reproduces it exactly.
      const arm_compute::ActivationLayerInfo info(arm_compute::ActivationLayerInfo::ActivationFunction::SWISH,
                                                   math::kernel::kFastGeluScaleF32);
      aclActivationFixup<float>(offered, *x, *z,
                                [&]() { runArmUnaryFunction<arm_compute::NEActivationLayer>(call, x, z, info); });
      return sd::Status::OK;
    }
    case EpilogueActivation::SWISH: {
      // swish (generic): the same ACL SWISH enumerator SILU/GELU_SIGMOID above use, now with a
      // runtime beta instead of a fixed constant.
      const float beta = static_cast<float>(offered.activationAlpha);
      const arm_compute::ActivationLayerInfo info(arm_compute::ActivationLayerInfo::ActivationFunction::SWISH, beta);
      aclActivationFixup<float>(offered, *x, *z,
                                [&]() { runArmUnaryFunction<arm_compute::NEActivationLayer>(call, x, z, info); });
      return sd::Status::OK;
    }
    default:
      throw std::runtime_error("ACL ELEMENTWISE run: unmapped activation family");
  }
}

// ════════════════════════════════════════════════════════════════════════════
// AclUnaryMathPrimitive -- ELEMENTWISE/1 UNARY_MATH body. square lifted from
// square.cpp, log lifted from log.cpp (NELogLayer). log: delegated to ACL NEON by
// user ruling 2026-11-25. Accuracy is UNTESTED on the dev host (no ARM runner) and
// no NEON evaluator bound is declared in TranscendentalUlpBounds.h.
// ════════════════════════════════════════════════════════════════════════════
std::string AclUnaryMathPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                              const std::vector<NDArray*>& outputs) const {
  if (inputs.size() != 1 || outputs.size() != 1)
    return "ACL ELEMENTWISE/1 (unary math) admits exactly one input and one output";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  if (x->isEmpty() || z->isEmpty()) return "ACL ELEMENTWISE/1 declines an empty operand";
  // log reads x before the vendor writes z and square reads x twice before writing z per element,
  // so the exact in-place alias is admitted; a partial overlap never is.
  if (!kernelspec::packedOperandsDisjointOrIdentical(x, z))
    return "ACL ELEMENTWISE/1 (unary math) needs packed, same-shape, same-order operands with no partial overlap";
  return "";
}

Status AclUnaryMathPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                  const std::vector<NDArray*>& outputs) {
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  if (call.entry == "acl_square") {
    // x*x through the SAME cached ArmBinaryArtifact<NEPixelWiseMultiplication>
    // template the arithmetic MUL row (below) uses; a different cache ENTRY
    // (this entry's own fingerprint), never a different cache mechanism.
    runArmBinaryFunction<arm_compute::NEPixelWiseMultiplication>(call, x, x, z, 1.0f,
                                                                 arm_compute::ConvertPolicy::SATURATE,
                                                                 arm_compute::RoundingPolicy::TO_NEAREST_EVEN);
    return sd::Status::OK;
  }
  if (call.entry == "acl_log") {
    // NELogLayer's vlogq_f32 decodes the exponent bits: a zero (native: log of SD_EPSILON rounded to T,
    // INC-b676396d13bd), negative, subnormal or non-finite argument is recomputed by native's own Log functor.
    vendorfixup::fixupEdgesAliasSafe<float>(
        *x, *z, [](float v) { return aclLogArgumentTrusted<float>(v); },
        [](float v) -> float { return simdOps::Log<float>::op(v, nullptr); },
        [&]() { runArmUnaryFunction<arm_compute::NELogLayer>(call, x, z); });
    return sd::Status::OK;
  }
  if (call.entry == "acl_not") {
    // Lifted verbatim from logical_not.cpp's own U8 staging (NELogicalNot
    // takes no import_memory fast path there either): a fresh S32-free U8
    // tensor pair per call, never cached, matching that hand file exactly.
    Arm_TensorShape xShape, outShape;
    xShape.set_num_dimensions(x->rankOf());
    outShape.set_num_dimensions(z->rankOf());
    for (int i = 0; i < x->rankOf(); i++) xShape[x->rankOf() - 1 - i] = x->sizeAt(i);
    for (int i = 0; i < z->rankOf(); i++) outShape[z->rankOf() - 1 - i] = z->sizeAt(i);
    Arm_TensorInfo xInfo(xShape, 1, arm_compute::DataType::U8);
    Arm_TensorInfo outInfo(outShape, 1, arm_compute::DataType::U8);
    Arm_Tensor xTensor, outTensor;
    xTensor.allocator()->init(xInfo);
    outTensor.allocator()->init(outInfo);
    arm_compute::NELogicalNot logicalNot;
    logicalNot.configure(&xTensor, &outTensor);
    xTensor.allocator()->allocate();
    outTensor.allocator()->allocate();
    auto* xPtr = reinterpret_cast<uint8_t*>(xTensor.buffer());
    for (sd::LongType i = 0; i < x->lengthOf(); i++) xPtr[i] = x->e<bool>(i) ? 1 : 0;
    logicalNot.run();
    auto* outPtr = reinterpret_cast<uint8_t*>(outTensor.buffer());
    for (sd::LongType i = 0; i < z->lengthOf(); i++) z->p(i, outPtr[i] != 0);
    return sd::Status::OK;
  }
  throw std::runtime_error("ACL ELEMENTWISE (unary math) run: unmapped entry " + call.entry);
}

// ════════════════════════════════════════════════════════════════════════════
// AclArithmeticPrimitive -- ELEMENTWISE_BINARY/1 BINARY_OP body, arithmetic.
// add/subtract/multiply/divide/minimum/maximum lifted verbatim from their own
// hand files. MIN/MAX run on every call: native's sd_min/sd_max return the
// SECOND operand on a NaN and on a +0/-0 tie, while ACL's NEElementwiseMin/Max
// run NEON FMIN/FMAX over the vector body (NaN propagates; -0 < +0) and
// std::min/std::max over the leftover tail. The NaN and +-0 tie edges are fixed up to native's semantics by
// aclBinaryMinMaxFixup (untrusted elements are recomputed natively); +-Inf compares exactly on both paths.
// ════════════════════════════════════════════════════════════════════════════
namespace {
// The ELEMENTWISE_BINARY/1 region of `call`, decoded once per call through its DelegationCallState.
const ElementwiseBinaryRegion& aclElementwiseBinaryRegion(const ResolvedProgramCall& call, DelegationCallState& state) {
  return state.region<ElementwiseBinaryRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeElementwiseBinaryRegion(c); });
}

// The ELEMENTWISE_BINARY/1 IDIOM region of `call`, decoded once per call through its DelegationCallState.
const ElementwiseBinaryRegion& aclBinaryIdiomRegion(const ResolvedProgramCall& call, DelegationCallState& state) {
  return state.region<ElementwiseBinaryRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeBinaryIdiomRegion(c); });
}
}  // namespace

std::string AclArithmeticPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                               const std::vector<NDArray*>& outputs,
                                               DelegationCallState& state) const {
  if (inputs.size() != 2 || outputs.size() != 1)
    return "ACL ELEMENTWISE_BINARY/1 (arithmetic) needs exactly two inputs and one output";
  NDArray* a = inputs[0];
  NDArray* b = inputs[1];
  NDArray* out = outputs[0];
  if (a->isEmpty() || b->isEmpty() || out->isEmpty()) return "ACL ELEMENTWISE_BINARY/1 declines an empty operand";
  const ElementwiseBinaryRegion& region = aclElementwiseBinaryRegion(call, state);
  if (!region.ok()) return region.reason;
  if (region.op == ExprOp::POW) {
    if (a->rankOf() == 0 || b->rankOf() == 0 || out->rankOf() == 0)
      return "ARM Compute NEElementwisePower needs rank > 0 operands";
    auto aInfo = getArmTensorInfo(*a, Arm_DataLayout::UNKNOWN);
    auto bInfo = getArmTensorInfo(*b, Arm_DataLayout::UNKNOWN);
    auto outInfo = getArmTensorInfo(*out, Arm_DataLayout::UNKNOWN);
    if (!static_cast<bool>(arm_compute::NEElementwisePower::validate(&aInfo, &bInfo, &outInfo)))
      return "NEElementwisePower::validate declined this call";
  }
  // MIN/MAX's native fix-up (aclBinaryMinMaxFixup) reads both operands at z's linear index: the rows are
  // FULL/FULL (aclOps.cpp), and a partial overlap is never admitted. acl_biasadd's FULL x BROADCAST ADD
  // row shares this primitive and keeps its broadcast, so the check is MIN/MAX only.
  if ((region.op == ExprOp::MIN || region.op == ExprOp::MAX || region.op == ExprOp::POW) &&
      (!kernelspec::packedOperandsDisjointOrIdentical(a, out) ||
       !kernelspec::packedOperandsDisjointOrIdentical(b, out)))
    return "ACL MIN/MAX/POW needs packed, same-shape, same-order operands with no partial overlap";
  switch (region.op) {
    case ExprOp::ADD:
    case ExprOp::SUB:
    case ExprOp::MUL:
    case ExprOp::DIV:
    case ExprOp::POW:
    case ExprOp::MIN:
    case ExprOp::MAX:
      return "";
    default:
      return "ACL ELEMENTWISE_BINARY/1 (arithmetic) has no mapping for this op";
  }
}

Status AclArithmeticPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                   const std::vector<NDArray*>& outputs, DelegationCallState& state) {
  NDArray* a = inputs[0];
  NDArray* b = inputs[1];
  NDArray* out = outputs[0];
  const ElementwiseBinaryRegion& region = aclElementwiseBinaryRegion(call, state);
  switch (region.op) {
    case ExprOp::ADD:
      runArmBinaryFunction<arm_compute::NEArithmeticAddition>(call, a, b, out, arm_compute::ConvertPolicy::SATURATE);
      return sd::Status::OK;
    case ExprOp::SUB:
      runArmBinaryFunction<arm_compute::NEArithmeticSubtraction>(call, a, b, out, arm_compute::ConvertPolicy::SATURATE);
      return sd::Status::OK;
    case ExprOp::MUL:
      runArmBinaryFunction<arm_compute::NEPixelWiseMultiplication>(call, a, b, out, 1.0f,
                                                                   arm_compute::ConvertPolicy::SATURATE,
                                                                   arm_compute::RoundingPolicy::TO_ZERO);
      return sd::Status::OK;
    case ExprOp::DIV:
      runArmBinaryFunction<arm_compute::NEElementwiseDivision>(call, a, b, out);
      return sd::Status::OK;
    case ExprOp::MIN:
      aclBinaryMinMaxFixup<float>(*a, *b, *out, /*isMax=*/false,
                                  [&]() { runArmBinaryFunction<arm_compute::NEElementwiseMin>(call, a, b, out); });
      return sd::Status::OK;
    case ExprOp::MAX:
      aclBinaryMinMaxFixup<float>(*a, *b, *out, /*isMax=*/true,
                                  [&]() { runArmBinaryFunction<arm_compute::NEElementwiseMax>(call, a, b, out); });
      return sd::Status::OK;
    case ExprOp::POW:
      // NEElementwisePower is vpowq_f32 = vexpq_f32(y * vlogq_f32(x)) (NEMath.inl:333-335): a base that is not a
      // finite normal positive float, a non-finite exponent, or a y * log(x) outside the exp band is recomputed by
      // native's own Pow functor (powf's sign, zero, one and infinity rules). The interior stays delegated (user
      // ruling 2026-11-25, accuracy UNTESTED).
      vendorfixup::fixupEdgesBinaryAliasSafe<float>(
          *a, *b, *out,
          [](float base, float exponent) {
            if (!aclLogArgumentTrusted<float>(base) || !std::isfinite(exponent)) return false;
            const double t = static_cast<double>(exponent) * std::log(static_cast<double>(base));
            return t >= static_cast<double>(kAclExpArgumentLow) && t <= static_cast<double>(kAclExpArgumentHigh);
          },
          [](float base, float exponent) -> float { return simdOps::Pow<float, float, float>::op(base, exponent); },
          [&]() { runArmBinaryFunction<arm_compute::NEElementwisePower>(call, a, b, out); });
      return sd::Status::OK;
    default:
      throw std::runtime_error("ACL ELEMENTWISE_BINARY (arithmetic) run: unmapped op");
  }
}

// ════════════════════════════════════════════════════════════════════════════
// AclIdiomPrimitive -- ELEMENTWISE_BINARY/1 IDIOM body (ADR-0159 G18 part 2).
// SQUARED_DIFFERENCE: NEElementwiseSquaredDiff. PRELU: NEPReluLayer, whose
// x > 0 ? x : alpha * x differs from native's x < 0 ? alpha * x : x only at
// x = +-0 (alpha * 0 instead of the zero itself); aclPreluFixup recomputes those edges, and every
// element whose alpha * x is not a normal float, natively.
// ════════════════════════════════════════════════════════════════════════════
std::string AclIdiomPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                          const std::vector<NDArray*>& outputs, DelegationCallState& state) const {
  const ElementwiseBinaryRegion& region = aclBinaryIdiomRegion(call, state);
  if (!region.ok()) return region.reason;
  if (inputs.size() != 2 || outputs.size() != 1) return "ACL ELEMENTWISE_BINARY/1 (idiom) needs two inputs and one output";
  using kernelspec::ElementwisePlacement;
  const bool isBroadcastPrelu = region.idiom == kernelspec::BinaryIdiom::PRELU &&
                                region.placements.a == ElementwisePlacement::FULL &&
                                region.placements.b == ElementwisePlacement::BROADCAST;
  if (!isBroadcastPrelu &&
      (region.placements.a != ElementwisePlacement::FULL || region.placements.b != ElementwisePlacement::FULL))
    return "ACL ELEMENTWISE_BINARY/1 (idiom) is bound for identically shaped operands (or broadcast PRELU alpha) only";
  NDArray* a = inputs[0];
  NDArray* b = inputs[1];
  NDArray* out = outputs[0];
  if (a->isEmpty() || b->isEmpty() || out->isEmpty()) return "ACL ELEMENTWISE_BINARY/1 (idiom) declines an empty operand";
  if (!kernelspec::packedOperandsDisjointOrIdentical(a, out))
    return "ACL ELEMENTWISE_BINARY/1 (idiom) needs packed, same-shape, same-order operands with no partial overlap";
  if (a->rankOf() == 0 || !a->isSameShape(out))
    return "ACL ELEMENTWISE_BINARY/1 (idiom) needs rank > 0 operands shaped like the result";
  if (isBroadcastPrelu) {
    if (a->ordering() != 'c' || b->ordering() != 'c' || !shape::strideDescendingCAscendingF(b->shapeInfo()))
      return "ACL PRELU broadcast needs C-order contiguous x and alpha";
    if (b->dataBuffer() == out->dataBuffer())
      return "ACL PRELU broadcast declines alpha aliasing output";
    if (b->rankOf() <= 0 || b->rankOf() > a->rankOf() ||
        region.alignedShape1.size() != static_cast<size_t>(a->rankOf()))
      return "ACL PRELU broadcast requires right-aligned alpha rank <= x rank";
    const int pad = a->rankOf() - b->rankOf();
    for (int d = 0; d < a->rankOf(); ++d) {
      const LongType expected = d < pad ? 1 : b->sizeAt(d - pad);
      if (region.alignedShape1[static_cast<size_t>(d)] != expected)
        return "ACL PRELU broadcast requires right-aligned trailing broadcast matching NEPReluLayer";
    }
  } else {
    if (!kernelspec::packedOperandsDisjointOrIdentical(b, out) || !b->isSameShape(out))
      return "ACL ELEMENTWISE_BINARY/1 (idiom) needs packed, same-shape, same-order operands with no partial overlap";
  }
  auto aInfo = getArmTensorInfo(*a, Arm_DataLayout::UNKNOWN);
  auto bInfo = getArmTensorInfo(*b, Arm_DataLayout::UNKNOWN);
  auto outInfo = getArmTensorInfo(*out, Arm_DataLayout::UNKNOWN);
  switch (region.idiom) {
    case kernelspec::BinaryIdiom::SQUARED_DIFFERENCE:
      return static_cast<bool>(arm_compute::NEElementwiseSquaredDiff::validate(&aInfo, &bInfo, &outInfo))
                 ? ""
                 : "NEElementwiseSquaredDiff::validate declined this call";
    case kernelspec::BinaryIdiom::PRELU:
      return static_cast<bool>(arm_compute::NEPReluLayer::validate(&aInfo, &bInfo, &outInfo))
                 ? ""
                 : "NEPReluLayer::validate declined this call";
    default:
      return "ACL ELEMENTWISE_BINARY/1 (idiom) has no entry for this idiom";
  }
}

Status AclIdiomPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                              const std::vector<NDArray*>& outputs, DelegationCallState& state) {
  const ElementwiseBinaryRegion& region = aclBinaryIdiomRegion(call, state);
  switch (region.idiom) {
    case kernelspec::BinaryIdiom::SQUARED_DIFFERENCE:
      runArmBinaryFunction<arm_compute::NEElementwiseSquaredDiff>(call, inputs[0], inputs[1], outputs[0]);
      return sd::Status::OK;
    case kernelspec::BinaryIdiom::PRELU:
      // capability() proved x, alpha and z packed, one shape, no partial overlap (FULL/FULL only).
      aclPreluFixup<float>(*inputs[0], *inputs[1], *outputs[0], [&]() {
        runArmBinaryFunction<arm_compute::NEPReluLayer>(call, inputs[0], inputs[1], outputs[0]);
      });
      return sd::Status::OK;
    default:
      throw std::runtime_error("ACL ELEMENTWISE_BINARY (idiom) run: unmapped idiom");
  }
}

// ════════════════════════════════════════════════════════════════════════════
// AclComparisonPrimitive -- ELEMENTWISE_BINARY/1 BINARY_OP body, compare.
// Lifted verbatim from greater.cpp's own manual U8 output construction and
// bool-cast copy-back, shared by every CMP_* row.
// ════════════════════════════════════════════════════════════════════════════
namespace {
arm_compute::ComparisonOperation aclComparisonOp(ExprOp op) {
  switch (op) {
    case ExprOp::CMP_GT: return arm_compute::ComparisonOperation::Greater;
    case ExprOp::CMP_GE: return arm_compute::ComparisonOperation::GreaterEqual;
    case ExprOp::CMP_LT: return arm_compute::ComparisonOperation::Less;
    case ExprOp::CMP_LE: return arm_compute::ComparisonOperation::LessEqual;
    case ExprOp::CMP_EQ: return arm_compute::ComparisonOperation::Equal;
    case ExprOp::CMP_NE: return arm_compute::ComparisonOperation::NotEqual;
    default: throw std::runtime_error("ACL comparison: unmapped ExprOp");
  }
}

// x/y import exactly as every other raw-tensor primitive (armPrepareCachedTensor);
// output is U8 (never the BOOL NDArray's own representation), so it is always
// a persistent ACL-owned buffer allocated once at build time and read back
// through a manual byte loop every call -- never imported, never re-bound.
struct ArmComparisonArtifact {
  Arm_Tensor xTensor, yTensor, outTensor;
  bool xImported = false, yImported = false;
  arm_compute::NEElementwiseComparison compare;
};

}  // namespace

std::string AclComparisonPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                               const std::vector<NDArray*>& outputs,
                                               DelegationCallState& state) const {
  if (inputs.size() != 2 || outputs.size() != 1)
    return "ACL ELEMENTWISE_BINARY/1 (compare) needs exactly two inputs and one output";
  if (inputs[0]->isEmpty() || inputs[1]->isEmpty() || outputs[0]->isEmpty())
    return "ACL ELEMENTWISE_BINARY/1 declines an empty operand";
  const ElementwiseBinaryRegion& region = aclElementwiseBinaryRegion(call, state);
  if (!region.ok()) return region.reason;
  switch (region.op) {
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE:
      return "";
    default:
      return "ACL ELEMENTWISE_BINARY/1 (compare) has no mapping for this op";
  }
}

Status AclComparisonPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                   const std::vector<NDArray*>& outputs, DelegationCallState& state) {
  NDArray* x = inputs[0];
  NDArray* y = inputs[1];
  NDArray* output = outputs[0];
  const ElementwiseBinaryRegion& region = aclElementwiseBinaryRegion(call, state);

  static kernelspec::DelegationArtifactCache<ArmComparisonArtifact> cache;
  ArmComparisonArtifact& artifact = cache.getOrBuild(call, [&](ArmComparisonArtifact& built) {
    built.xTensor.allocator()->init(getArmTensorInfo(*x, Arm_DataLayout::UNKNOWN));
    built.yTensor.allocator()->init(getArmTensorInfo(*y, Arm_DataLayout::UNKNOWN));

    Arm_TensorShape outShape;
    outShape.set_num_dimensions(output->rankOf());
    for (int i = 0; i < output->rankOf(); i++) outShape[output->rankOf() - 1 - i] = output->sizeAt(i);
    Arm_TensorInfo outInfo(outShape, 1, arm_compute::DataType::U8);
    built.outTensor.allocator()->init(outInfo);

    built.compare.configure(&built.xTensor, &built.yTensor, &built.outTensor, aclComparisonOp(region.op));
    built.xImported = armPrepareCachedTensor(x, built.xTensor);
    built.yImported = armPrepareCachedTensor(y, built.yTensor);
    built.outTensor.allocator()->allocate();
  });

  NDArray* copyX = nullptr;
  NDArray* copyY = nullptr;
  armRebindCachedTensor(x, artifact.xTensor, artifact.xImported, &copyX);
  armRebindCachedTensor(y, artifact.yTensor, artifact.yImported, &copyY);
  if (copyX) copyToTensor(*copyX, artifact.xTensor);
  if (copyY) copyToTensor(*copyY, artifact.yTensor);

  artifact.compare.run();

  auto outPtr = reinterpret_cast<uint8_t*>(artifact.outTensor.buffer());
  for (sd::LongType i = 0; i < output->lengthOf(); i++) output->p(i, outPtr[i] != 0);
  return sd::Status::OK;
}

// ════════════════════════════════════════════════════════════════════════════
// AclLogicalPrimitive -- ELEMENTWISE_BINARY/1 BINARY_OP body, logical (TRUTH
// policy). Lifted verbatim from logical_and.cpp's own manual U8 bool-cast
// import and unconditional allocate (no import_memory fast path).
// ════════════════════════════════════════════════════════════════════════════
namespace {
// x/y/out are always allocate()'d once (never imported: BOOL's own storage is
// never assumed byte-identical to ACL's U8 "1 or 0" convention, exactly as
// logical_and.cpp's own manual cast loop already assumed) and kept for every
// later call sharing one cache key; only the manual fill/read loops repeat.
template <typename F>
struct ArmLogicalArtifact {
  Arm_Tensor xTensor, yTensor, outTensor;
  F logical;
};
}  // namespace

std::string AclLogicalPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                            const std::vector<NDArray*>& outputs, DelegationCallState& state) const {
  if (inputs.size() != 2 || outputs.size() != 1)
    return "ACL ELEMENTWISE_BINARY/1 (logical) needs exactly two inputs and one output";
  if (inputs[0]->isEmpty() || inputs[1]->isEmpty() || outputs[0]->isEmpty())
    return "ACL ELEMENTWISE_BINARY/1 declines an empty operand";
  const ElementwiseBinaryRegion& region = aclElementwiseBinaryRegion(call, state);
  if (!region.ok()) return region.reason;
  switch (region.op) {
    case ExprOp::AND:
    case ExprOp::OR:
      return "";
    default:
      return "ACL ELEMENTWISE_BINARY/1 (logical) has no mapping for this op";
  }
}

template <typename F>
static Status runArmLogical(const ResolvedProgramCall& call, NDArray* x, NDArray* y, NDArray* output) {
  static kernelspec::DelegationArtifactCache<ArmLogicalArtifact<F>> cache;
  ArmLogicalArtifact<F>& artifact = cache.getOrBuild(call, [&](ArmLogicalArtifact<F>& built) {
    Arm_TensorShape xShape, yShape, outShape;
    xShape.set_num_dimensions(x->rankOf());
    yShape.set_num_dimensions(y->rankOf());
    outShape.set_num_dimensions(output->rankOf());
    for (int i = 0; i < x->rankOf(); i++) xShape[x->rankOf() - 1 - i] = x->sizeAt(i);
    for (int i = 0; i < y->rankOf(); i++) yShape[y->rankOf() - 1 - i] = y->sizeAt(i);
    for (int i = 0; i < output->rankOf(); i++) outShape[output->rankOf() - 1 - i] = output->sizeAt(i);
    built.xTensor.allocator()->init(Arm_TensorInfo(xShape, 1, arm_compute::DataType::U8));
    built.yTensor.allocator()->init(Arm_TensorInfo(yShape, 1, arm_compute::DataType::U8));
    built.outTensor.allocator()->init(Arm_TensorInfo(outShape, 1, arm_compute::DataType::U8));
    built.logical.configure(&built.xTensor, &built.yTensor, &built.outTensor);
    built.xTensor.allocator()->allocate();
    built.yTensor.allocator()->allocate();
    built.outTensor.allocator()->allocate();
  });

  auto xPtr = reinterpret_cast<uint8_t*>(artifact.xTensor.buffer());
  auto yPtr = reinterpret_cast<uint8_t*>(artifact.yTensor.buffer());
  for (sd::LongType i = 0; i < x->lengthOf(); i++) xPtr[i] = x->e<bool>(i) ? 1 : 0;
  for (sd::LongType i = 0; i < y->lengthOf(); i++) yPtr[i] = y->e<bool>(i) ? 1 : 0;
  artifact.logical.run();

  auto outPtr = reinterpret_cast<uint8_t*>(artifact.outTensor.buffer());
  for (sd::LongType i = 0; i < output->lengthOf(); i++) output->p(i, outPtr[i] != 0);
  return sd::Status::OK;
}

Status AclLogicalPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                const std::vector<NDArray*>& outputs, DelegationCallState& state) {
  NDArray* x = inputs[0];
  NDArray* y = inputs[1];
  NDArray* output = outputs[0];
  const ElementwiseBinaryRegion& region = aclElementwiseBinaryRegion(call, state);
  if (region.op == ExprOp::AND) return runArmLogical<arm_compute::NELogicalAnd>(call, x, y, output);
  return runArmLogical<arm_compute::NELogicalOr>(call, x, y, output);
}

// ════════════════════════════════════════════════════════════════════════════
// AclSelectPrimitive -- TERNARY_SELECT/1 (where/select). z = truth(c) ? x : y via NESelect, which
// copies bits, never computes -- exact for every value type it configures for. Condition is BOOL,
// never import_memory'd (BOOL's own storage is never assumed byte-identical to ACL's U8 "1 or 0"
// convention, the same discipline AclLogicalPrimitive's own manual cast loop above uses); x/y/z
// are FLOAT32 and use the standard import/allocate path (armPrepareCachedTensor/
// armRebindCachedTensor), same as AclArithmeticPrimitive.
// ════════════════════════════════════════════════════════════════════════════
namespace {
struct ArmSelectArtifact {
  Arm_Tensor conditionTensor, xTensor, yTensor, outTensor;
  bool xImported = false, yImported = false, outImported = false;
  arm_compute::NESelect select;
};
}  // namespace

std::string AclSelectPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                           const std::vector<NDArray*>& outputs) const {
  if (inputs.size() != 3 || outputs.size() != 1)
    return "ACL TERNARY_SELECT/1 needs (condition, x, y) and one output";
  NDArray* condition = inputs[0];
  NDArray* x = inputs[1];
  NDArray* y = inputs[2];
  NDArray* z = outputs[0];
  if (condition->isEmpty() || x->isEmpty() || y->isEmpty() || z->isEmpty())
    return "ACL TERNARY_SELECT/1 declines an empty operand";
  const TernarySelectRegion region = kernelspec::decodeTernarySelectRegion(call);
  if (!region.ok()) return region.reason;
  if (region.placements.condition != ElementwisePlacement::FULL || region.placements.x != ElementwisePlacement::FULL ||
      region.placements.y != ElementwisePlacement::FULL)
    return "ACL TERNARY_SELECT/1 is bound for identically shaped operands only";
  // A non-BOOL condition is bound denseAs(BOOL) (aclOps.cpp), so run()
  // receives the BOOL condition it copies into the U8 tensor.
  if (z->rankOf() <= 0 || !condition->isSameShape(z) || !x->isSameShape(z) || !y->isSameShape(z))
    return "ACL TERNARY_SELECT/1 needs rank > 0 operands shaped like the result";
  Arm_TensorShape conditionShape;
  conditionShape.set_num_dimensions(condition->rankOf());
  for (int i = 0; i < condition->rankOf(); i++) conditionShape[condition->rankOf() - 1 - i] = condition->sizeAt(i);
  Arm_TensorInfo cInfo(conditionShape, 1, arm_compute::DataType::U8);
  Arm_TensorInfo xInfo = getArmTensorInfo(*x, Arm_DataLayout::UNKNOWN);
  Arm_TensorInfo yInfo = getArmTensorInfo(*y, Arm_DataLayout::UNKNOWN);
  Arm_TensorInfo zInfo = getArmTensorInfo(*z, Arm_DataLayout::UNKNOWN);
  if (!static_cast<bool>(arm_compute::NESelect::validate(&cInfo, &xInfo, &yInfo, &zInfo)))
    return "NESelect::validate declined this call";
  return "";
}

Status AclSelectPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                               const std::vector<NDArray*>& outputs) {
  NDArray* condition = inputs[0];
  NDArray* x = inputs[1];
  NDArray* y = inputs[2];
  NDArray* z = outputs[0];
  if (condition->dataType() != DataType::BOOL)
    THROW_EXCEPTION("ACL TERNARY_SELECT/1 binds its condition as U8: its condition slot must be bound denseAs(BOOL)");

  static kernelspec::DelegationArtifactCache<ArmSelectArtifact> cache;
  ArmSelectArtifact& artifact = cache.getOrBuild(call, [&](ArmSelectArtifact& built) {
    Arm_TensorShape conditionShape;
    conditionShape.set_num_dimensions(condition->rankOf());
    for (int i = 0; i < condition->rankOf(); i++) conditionShape[condition->rankOf() - 1 - i] = condition->sizeAt(i);
    built.conditionTensor.allocator()->init(Arm_TensorInfo(conditionShape, 1, arm_compute::DataType::U8));
    built.xTensor.allocator()->init(getArmTensorInfo(*x, Arm_DataLayout::UNKNOWN));
    built.yTensor.allocator()->init(getArmTensorInfo(*y, Arm_DataLayout::UNKNOWN));
    built.outTensor.allocator()->init(getArmTensorInfo(*z, Arm_DataLayout::UNKNOWN));
    built.select.configure(&built.conditionTensor, &built.xTensor, &built.yTensor, &built.outTensor);
    built.conditionTensor.allocator()->allocate();
    built.xImported = armPrepareCachedTensor(x, built.xTensor);
    built.yImported = armPrepareCachedTensor(y, built.yTensor);
    built.outImported = armPrepareCachedTensor(z, built.outTensor);
  });

  auto conditionPtr = reinterpret_cast<uint8_t*>(artifact.conditionTensor.buffer());
  for (sd::LongType i = 0; i < condition->lengthOf(); i++) conditionPtr[i] = condition->e<bool>(i) ? 1 : 0;

  NDArray* copyX = nullptr;
  NDArray* copyY = nullptr;
  NDArray* copyOut = nullptr;
  armRebindCachedTensor(x, artifact.xTensor, artifact.xImported, &copyX);
  armRebindCachedTensor(y, artifact.yTensor, artifact.yImported, &copyY);
  armRebindCachedTensor(z, artifact.outTensor, artifact.outImported, &copyOut);
  if (copyX) copyToTensor(*copyX, artifact.xTensor);
  if (copyY) copyToTensor(*copyY, artifact.yTensor);

  artifact.select.run();
  if (copyOut) copyFromTensor(artifact.outTensor, *copyOut);
  return sd::Status::OK;
}

// ════════════════════════════════════════════════════════════════════════════
// AclReductionPrimitive -- REDUCE/1. Lifted verbatim from
// aclReduceDerived.cpp's AclReduceExecutor.
// ════════════════════════════════════════════════════════════════════════════
namespace {

std::vector<int> collapsedAxes(NDArray* x, NDArray* z) {
  std::vector<int> dimensions;
  const int rank = x->rankOf();
  for (int i = 0; i < rank; ++i)
    if (x->sizeAt(i) != z->sizeAt(i)) dimensions.push_back(i);
  return dimensions;
}

// Cached: one entry per call.fingerprint (which already fixes which axis and
// which ReductionOperation -- "acl_reduce_sum" and "acl_reduce_prod" are
// different entries, hence different fingerprints, so SUM and PROD never
// collide in the same cache despite sharing this one Artifact type).
struct ArmReductionArtifact {
  Arm_Tensor inTensor, outTensor;
  bool inImported = false, outImported = false;
  arm_compute::NEReductionOperation reduce;
};

void runSingleAxisReduction(const ResolvedProgramCall& call, NDArray* x, NDArray* z, int rank, int axis,
                            arm_compute::ReductionOperation op) {
  static kernelspec::DelegationArtifactCache<ArmReductionArtifact> cache;
  ArmReductionArtifact& artifact = cache.getOrBuild(call, [&](ArmReductionArtifact& built) {
    built.inTensor.allocator()->init(getArmTensorInfo(*x, Arm_DataLayout::UNKNOWN));
    built.outTensor.allocator()->init(getArmTensorInfo(*z, Arm_DataLayout::UNKNOWN));
    const unsigned int armAxis = static_cast<unsigned int>(rank - 1 - axis);
    built.reduce.configure(&built.inTensor, &built.outTensor, armAxis, op, /*keepDims=*/true);
    built.inImported = armPrepareCachedTensor(x, built.inTensor);
    built.outImported = armPrepareCachedTensor(z, built.outTensor);
  });

  NDArray* copyIn = nullptr;
  NDArray* copyOut = nullptr;
  armRebindCachedTensor(x, artifact.inTensor, artifact.inImported, &copyIn);
  armRebindCachedTensor(z, artifact.outTensor, artifact.outImported, &copyOut);
  if (copyIn) copyToTensor(*copyIn, artifact.inTensor);
  artifact.reduce.run();
  if (copyOut) copyFromTensor(artifact.outTensor, *copyOut);
}

struct ArmReduceMeanArtifact {
  Arm_Tensor inTensor, outTensor;
  bool inImported = false, outImported = false;
  arm_compute::NEReduceMean reduceMean;
};

void runReduceMean(const ResolvedProgramCall& call, NDArray* x, NDArray* z, int rank,
                   const std::vector<int>& dimensions) {
  static kernelspec::DelegationArtifactCache<ArmReduceMeanArtifact> cache;
  ArmReduceMeanArtifact& artifact = cache.getOrBuild(call, [&](ArmReduceMeanArtifact& built) {
    arm_compute::Coordinates reductionAxis;
    for (int dim : dimensions) reductionAxis.set(reductionAxis.num_dimensions(), rank - 1 - dim);
    built.inTensor.allocator()->init(getArmTensorInfo(*x, Arm_DataLayout::UNKNOWN));
    built.outTensor.allocator()->init(getArmTensorInfo(*z, Arm_DataLayout::UNKNOWN));
    built.reduceMean.configure(&built.inTensor, reductionAxis, /*keepDims=*/true, &built.outTensor);
    built.inImported = armPrepareCachedTensor(x, built.inTensor);
    built.outImported = armPrepareCachedTensor(z, built.outTensor);
  });

  NDArray* copyIn = nullptr;
  NDArray* copyOut = nullptr;
  armRebindCachedTensor(x, artifact.inTensor, artifact.inImported, &copyIn);
  armRebindCachedTensor(z, artifact.outTensor, artifact.outImported, &copyOut);
  if (copyIn) copyToTensor(*copyIn, artifact.inTensor);
  artifact.reduceMean.run();
  if (copyOut) copyFromTensor(artifact.outTensor, *copyOut);
}

}  // namespace

std::string AclReductionPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                              const std::vector<NDArray*>& outputs) const {
  if (inputs.size() != 1 || outputs.size() != 1)
    return "ACL REDUCE/1 needs exactly one data operand and one result";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  if (x->isEmpty() || z->isEmpty()) return "ACL REDUCE/1 declines an empty operand";
  const int rank = x->rankOf();
  if (rank <= 0) return "the rank must be > 0";

  const auto* reduce = callAttribute(call, "reduce");
  if (reduce == nullptr || reduce->integers.size() != 3) return "the central reduce region is incomplete";
  const bool keepDims = reduce->integers[0] != 0;
  const bool identity = reduce->integers[1] != 0;
  if (identity) return "an empty axes input returns the input unchanged";
  if (!keepDims) return "this derived ACL REDUCE/1 coverage requires keepDims (axes inferred from output shape)";
  if (z->rankOf() != rank) return "output is not the reduction's value shape";

  const std::vector<int> dimensions = collapsedAxes(x, z);
  if (dimensions.empty()) return "no dimension is collapsed";
  // aclOps.cpp's REDUCE/1 rows register exactly one (monoid, finalize) pair
  // per entry -- SUM/IDENTITY for "acl_reduce_sum", SUM/DIVIDE_BY_COUNT for "acl_reduce_mean",
  // PROD/IDENTITY for "acl_reduce_prod" -- so the central "monoid"/"reduce_finalize" attributes
  // (RowDispatch.cpp's REDUCE/1 projection) decide the same thing `call.entry` used to, without
  // re-deriving it from the entry string.
  const auto* monoidAttr = callAttribute(call, "monoid");
  const auto* finalizeAttr = callAttribute(call, "reduce_finalize");
  if (monoidAttr == nullptr || monoidAttr->integers.size() != 1 || finalizeAttr == nullptr ||
      finalizeAttr->integers.size() != 1)
    return "the central reduce monoid/finalize attributes are incomplete";
  const auto monoid = static_cast<kernelspec::ReduceMonoid>(monoidAttr->integers[0]);
  const auto finalize = static_cast<kernelspec::ReduceFinalizeShape>(finalizeAttr->integers[0]);
  // NEReductionOperation folds exactly one axis per call, so a multi-axis SUM, PROD, MAX or MIN
  // would be a chain of vendor calls; NEReduceMean (SUM / DIVIDE_BY_COUNT) takes every axis in one.
  if (!(monoid == kernelspec::ReduceMonoid::SUM && finalize == kernelspec::ReduceFinalizeShape::DIVIDE_BY_COUNT) &&
      dimensions.size() != 1)
    return "ACL NEReductionOperation folds exactly one axis per call";
  // reduce_max/reduce_min: NEReductionOperation.h documents QASYMM8/
  // QASYMM8_SIGNED/F16/F32/S32 for MAX/MIN and no NaN-handling parameter at
  // all -- the same UNPROVEN-NaN-rule situation cudnnPrimitives.cu's
  // reduceTensorCUDNN resolves for cuDNN by picking its own closer-matching
  // nanOpt flag (this .h's own AclReductionPrimitive doc comment). This row
  // is registered only at the AclStorageClass::FLOAT and INTEGER storage
  // (aclOps.cpp), never QASYMM8 (this provider has no zero-point/scale model)
  // nor F16 (armcomputeUtils.h states why HALF is not in the storage table).
  if ((monoid == kernelspec::ReduceMonoid::MAX || monoid == kernelspec::ReduceMonoid::MIN) &&
      finalize != kernelspec::ReduceFinalizeShape::IDENTITY)
    return "ACL NEReductionOperation (MAX/MIN) has no finalize shape beyond IDENTITY";
  return "";
}

Status AclReductionPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                  const std::vector<NDArray*>& outputs) {
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const int rank = x->rankOf();
  std::vector<int> dimensions = collapsedAxes(x, z);

  const auto* monoidAttr = callAttribute(call, "monoid");
  const auto* finalizeAttr = callAttribute(call, "reduce_finalize");
  if (monoidAttr == nullptr || monoidAttr->integers.size() != 1 || finalizeAttr == nullptr ||
      finalizeAttr->integers.size() != 1)
    throw std::runtime_error("ACL REDUCE run: resolved call is missing its central monoid/reduce_finalize attributes");
  const auto monoid = static_cast<kernelspec::ReduceMonoid>(monoidAttr->integers[0]);
  const auto finalize = static_cast<kernelspec::ReduceFinalizeShape>(finalizeAttr->integers[0]);

  if (monoid == kernelspec::ReduceMonoid::SUM && finalize == kernelspec::ReduceFinalizeShape::IDENTITY) {
    runSingleAxisReduction(call, x, z, rank, dimensions[0], arm_compute::ReductionOperation::SUM);
    return sd::Status::OK;
  }
  if (monoid == kernelspec::ReduceMonoid::SUM && finalize == kernelspec::ReduceFinalizeShape::DIVIDE_BY_COUNT) {
    runReduceMean(call, x, z, rank, dimensions);
    return sd::Status::OK;
  }
  if (monoid == kernelspec::ReduceMonoid::PROD) {
    runSingleAxisReduction(call, x, z, rank, dimensions.at(0), arm_compute::ReductionOperation::PROD);
    return sd::Status::OK;
  }
  if (monoid == kernelspec::ReduceMonoid::MAX || monoid == kernelspec::ReduceMonoid::MIN) {
    const auto op =
        monoid == kernelspec::ReduceMonoid::MAX ? arm_compute::ReductionOperation::MAX : arm_compute::ReductionOperation::MIN;
    runSingleAxisReduction(call, x, z, rank, dimensions.at(0), op);
    return sd::Status::OK;
  }
  throw std::runtime_error("ACL REDUCE run: unmapped monoid/finalize combination");
}

// ════════════════════════════════════════════════════════════════════════════
// AclIndexReadPrimitive -- INDEX_READ/1. gather.cpp/embedding_lookup.cpp
// (deleted) both read the central kernelspec::IndexReadProgram instead of
// re-deriving it from a live graph::Context (describeEagerIndexReadProgram);
// armGatherProgramUsable's own restriction (gather.cpp) becomes this
// primitive's capability() check, verbatim.
// ════════════════════════════════════════════════════════════════════════════
namespace {
bool aclIndexReadUsable(const kernelspec::IndexReadProgram& p) {
  return p.supported() && !p.literalIndicesPresent && !p.clampOutOfRange && !p.binding.stackData &&
         p.tupleDepth == 0 && p.binding.dataInputs.size() == 1 && p.binding.movement.indexOperand >= 0;
}

// The INDEX_READ/1 program of `call`, decoded once per call through its DelegationCallState.
const kernelspec::IndexReadProgram& aclIndexReadProgram(const ResolvedProgramCall& call, DelegationCallState& state) {
  return state.region<kernelspec::IndexReadProgram>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeIndexReadRegion(c); });
}
}  // namespace

std::string AclIndexReadPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                              const std::vector<NDArray*>& outputs, DelegationCallState& state) const {
  const kernelspec::IndexReadProgram& p = aclIndexReadProgram(call, state);
  if (!aclIndexReadUsable(p))
    return p.supported() ? "ACL INDEX_READ/1 has no single-table NEGather form" : p.reason;
  if (outputs.size() != 1 || outputs[0] == nullptr) return "ACL INDEX_READ/1 needs exactly one output";
  NDArray* z = outputs[0];
  const int idInput = p.binding.movement.indexOperand;
  if (idInput < 0 || idInput >= static_cast<int>(inputs.size()) || inputs[idInput] == nullptr)
    return "ACL INDEX_READ/1 has an unbound index operand";
  NDArray* indices = inputs[idInput];
  if (!indices->isZ()) return "ACL NEGather needs integral indices";
  const int tableOrdinal = p.binding.dataInputs.at(0);
  if (tableOrdinal >= static_cast<int>(inputs.size()) || inputs[tableOrdinal] == nullptr)
    return "ACL INDEX_READ/1 has an unbound table operand";
  NDArray* table = inputs[tableOrdinal];
  if (z->isEmpty()) return "";
  if (table->dataType() != z->dataType()) return "ACL NEGather storage dtypes differ";
  // NEGather.h: "Supported tensor rank: up to 4" (table), "up to 3" (indices).
  if (table->rankOf() <= 0 || table->rankOf() > 4) return "ACL NEGather table rank must be in [1, 4]";
  if (indices->rankOf() > 3) return "ACL NEGather indices rank must be <= 3";
  if (table->sizeAt(p.axis) <= 0) return "ACL NEGather needs a non-empty gathered axis";
  // Widened from gather.cpp's own FLOAT32-only admission to
  // AclStorageClass::MOVEMENT (armcomputeUtils.h): NEGather.h documents "All"
  // for both src and dst, and a gather/embedding_lookup is a byte-preserving
  // table lookup with no numeric computation, so no additional ACL capability
  // needs proving.
  const std::string operands = armOperandRejection({table, z}, AclStorageClass::MOVEMENT);
  if (!operands.empty()) return operands;
  return "";
}

Status AclIndexReadPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                  const std::vector<NDArray*>& outputs, DelegationCallState& state) {
  const kernelspec::IndexReadProgram& p = aclIndexReadProgram(call, state);
  NDArray* table = inputs.at(p.binding.dataInputs.at(0));
  NDArray* indices = inputs.at(p.binding.movement.indexOperand);
  NDArray* output = outputs.at(0);
  if (output->isEmpty()) return sd::Status::OK;

  // check_indices (gather.cpp's own REQUIRE_TRUE-before-helpers::gather
  // order, ADR 0128): a checked row throws on an out-of-range id before
  // NEGather ever configures; an unchecked row (embedding_lookup) relies on
  // NEGather's own zero-fill for an out-of-range S32 index, matching
  // embedding_lookup.cpp's own comment exactly.
  const auto* checkAttr = kernelspec::callAttribute(call, "check_indices");
  const bool checkIndices = checkAttr != nullptr && !checkAttr->integers.empty() && checkAttr->integers[0] != 0;
  const LongType limit = table->sizeAt(p.axis);
  if (checkIndices) {
    sd::LongType numOfBadIndx = 0;
    for (sd::LongType i = 0; i < indices->lengthOf(); i++) {
      const sd::LongType v = indices->e<sd::LongType>(i);
      if (v < 0 || v >= limit) numOfBadIndx++;
    }
    if (numOfBadIndx != 0)
      throw std::runtime_error("ACL INDEX_READ/1 (checked): " + std::to_string(numOfBadIndx) +
                               " index value(s) out of range");
  }

  // ARM Compute uses reversed axis ordering (gather.cpp's own convention).
  const unsigned int armAxis = table->rankOf() - 1 - static_cast<unsigned int>(p.axis);

  auto inInfo = getArmTensorInfo(*table, Arm_DataLayout::UNKNOWN);
  auto outInfo = getArmTensorInfo(*output, Arm_DataLayout::UNKNOWN);
  Arm_TensorShape indicesShape;
  indicesShape.set_num_dimensions(indices->rankOf());
  for (int i = 0; i < indices->rankOf(); i++) indicesShape[indices->rankOf() - 1 - i] = indices->sizeAt(i);
  Arm_TensorInfo indicesInfo(indicesShape, 1, arm_compute::DataType::S32);

  Arm_Tensor inTensor, indicesTensor, outTensor;
  inTensor.allocator()->init(inInfo);
  indicesTensor.allocator()->init(indicesInfo);
  outTensor.allocator()->init(outInfo);

  arm_compute::NEGather gather;
  gather.configure(&inTensor, &indicesTensor, &outTensor, armAxis);

  if (!table->hasPaddedBuffer() && !inTensor.info()->has_padding()) {
    inTensor.allocator()->import_memory(table->buffer());
  } else {
    inTensor.allocator()->allocate();
    copyToTensor(*table, inTensor);
  }

  // Indices are host-resident and always staged (potential type conversion
  // and 64->32 bit narrowing to ACL's S32, embedding_lookup.cpp's own
  // out-of-int32_t-range restaging to -1 -- still out of [0, rows), which
  // NEGather also zero-fills).
  indicesTensor.allocator()->allocate();
  auto* indicesPtr = reinterpret_cast<int32_t*>(indicesTensor.buffer());
  for (sd::LongType i = 0; i < indices->lengthOf(); i++) {
    const sd::LongType v = indices->e<sd::LongType>(i);
    const bool fitsS32 = v >= static_cast<sd::LongType>(std::numeric_limits<int32_t>::min()) &&
                         v <= static_cast<sd::LongType>(std::numeric_limits<int32_t>::max());
    indicesPtr[i] = fitsS32 ? static_cast<int32_t>(v) : static_cast<int32_t>(-1);
  }

  bool copyOutput = false;
  if (!output->hasPaddedBuffer() && !outTensor.info()->has_padding()) {
    outTensor.allocator()->import_memory(output->buffer());
  } else {
    outTensor.allocator()->allocate();
    copyOutput = true;
  }

  gather.run();

  if (copyOutput) copyFromTensor(outTensor, *output);
  return sd::Status::OK;
}

// ════════════════════════════════════════════════════════════════════════════
// AclIndexReducePrimitive -- REDUCE/1 index output (ARGMAX/ARGMIN). Ported
// from argmax.cpp/argmin.cpp's Context-bound runArmIndexReduction
// (armcomputeUtils.cpp), reading the same monoid/reduce/axes facts off the
// resolved call that CudnnIndexReducePrimitive (cudnnPrimitives.cu) reads,
// instead of re-deriving them from a live graph::Context. The NEArgMinMaxLayer
// call sequence, the dense-staging rationale, and the manual strided read-back
// (ACL's index output has no NDArray-shaped accessor) are unchanged from the
// hand file. The op's declared index type is the core's: aclOps.cpp binds the
// result kernelspec::denseAs(INT32), so run() always writes ACL's own S32
// positions into a dense INT32 tensor and the core widens them on commit.
//
// The NaN/tie FACT (ADR-0159 G16), decided centrally by
// kernelspec::reduceMonoidLegality: NEArgMinMaxLayer keeps the first extreme
// position (each lane folds with a strict compare, and the cross-lane merge
// takes the lowest index among lanes holding the extreme -- the property the
// former Context-bound armIndexPrimitive already relied on), so its tie rule
// is native's FIRST. Its own NaN rule is not native's (a lane seeded from a
// NaN element keeps it and the cross-lane pick then never matches a NaN lane),
// so run() implements ADR-0182's NaN-first itself (NanFirstPosition.h's
// contract): every output slice holding a NaN reports its first NaN's position
// along the reduced axis, and NEArgMinMaxLayer's pick stands for every other
// slice. The primitive's semantics are therefore FIRST_NAN_EXACT for every
// operand; no host proof gates the call (ADR-0201 Decision 4). Integral data
// holds no NaN, so its slices keep the vendor's pick.
// ════════════════════════════════════════════════════════════════════════════
namespace {
const kernelspec::LibraryReduceSemantics kAclArgMinMaxSemantics{kernelspec::LibraryNanRule::FIRST_NAN_EXACT,
                                                                kernelspec::LibraryTieRule::FIRST};

// The first-NaN position of every slice of `x` along `axis`, written over `positions` (one INT32 per slice, slices
// in C order over x's other axes: the dense C index result's own layout). A slice without a NaN is left as is.
// Reads x through its own strides from its host buffer (already at the view's base).
template <typename T>
void writeNanFirstSlicePositions(NDArray& x, int axis, int32_t* positions) {
  const int rank = x.rankOf();
  const LongType* shape = x.shapeOf();
  const LongType* strides = x.stridesOf();
  const LongType extent = shape[axis];
  if (extent <= 0) return;
  const LongType axisStride = strides[axis];
  const LongType slices = x.lengthOf() / extent;
  const T* base = static_cast<const T*>(x.buffer());
  auto body = PRAGMA_THREADS_FOR {
    for (auto slice = start; slice < stop; ++slice) {
      LongType rest = slice;
      LongType offset = 0;
      for (int d = rank - 1; d >= 0; --d) {
        if (d == axis) continue;
        offset += (rest % shape[d]) * strides[d];
        rest /= shape[d];
      }
      for (LongType k = 0; k < extent; ++k) {
        if (sd::math::sd_isnan<T>(base[offset + k * axisStride])) {
          positions[slice] = static_cast<int32_t>(k);
          break;
        }
      }
    }
  };
  samediff::Threads::parallel_for(body, 0, slices);
}

// writeNanFirstSlicePositions at x's floating storage type; integral and BOOL storage hold no NaN.
void writeNanFirstPositions(NDArray& x, int axis, int32_t* positions) {
  switch (x.dataType()) {
    case DataType::FLOAT32:
      writeNanFirstSlicePositions<float>(x, axis, positions);
      return;
    case DataType::DOUBLE:
      writeNanFirstSlicePositions<double>(x, axis, positions);
      return;
    case DataType::HALF:
      writeNanFirstSlicePositions<float16>(x, axis, positions);
      return;
    case DataType::BFLOAT16:
      writeNanFirstSlicePositions<bfloat16>(x, axis, positions);
      return;
    default:
      return;
  }
}
}  // namespace

std::string AclIndexReducePrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                                const std::vector<NDArray*>& outputs) const {
  if (inputs.size() != 1 || outputs.size() != 1)
    return "ACL index REDUCE/1 needs exactly one data operand and one result";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  if (x->isEmpty() || z->isEmpty()) return "ACL index REDUCE/1 declines an empty operand";
  if (z->dataType() != INT32 && z->dataType() != INT64)
    return "ACL index reduce: the index output must be INT32 or INT64";

  const auto* monoidAttr = callAttribute(call, "monoid");
  const auto* accumulatorAttr = callAttribute(call, "accumulator");
  if (monoidAttr == nullptr || monoidAttr->integers.size() != 1 || accumulatorAttr == nullptr ||
      accumulatorAttr->integers.size() != 1)
    return "the central reduce region has no monoid/accumulator attribute";
  const auto monoid = static_cast<kernelspec::ReduceMonoid>(monoidAttr->integers[0]);
  if (monoid != kernelspec::ReduceMonoid::ARGMAX && monoid != kernelspec::ReduceMonoid::ARGMIN)
    return "ACL index reduce only implements the ARGMAX/ARGMIN monoids";
  const auto accumulator = static_cast<DataType>(accumulatorAttr->integers[0]);
  const std::string legality = kernelspec::reduceMonoidLegality(monoid, accumulator, kAclArgMinMaxSemantics);
  if (!legality.empty()) return "NEArgMinMaxLayer: " + legality;

  const auto* reduce = callAttribute(call, "reduce");
  if (reduce == nullptr || reduce->integers.size() != 3) return "the central reduce region is incomplete";
  if (reduce->integers[1] != 0) return "empty axes input keeps the native copy";

  const auto* axes = callAttribute(call, "axes");
  // NEArgMinMaxLayer's own `axis` parameter names exactly one reduced
  // dimension, the same single-axis restriction CudnnIndexReducePrimitive
  // states for cuDNN's flattened index -- not an ACL-specific limitation
  // this primitive invents.
  if (axes == nullptr || axes->integers.size() != 1) return "ACL index reduce only implements a single reduced axis";

  // NEArgMinMaxLayer compares S32 without an intermediate F32 conversion
  // (armIndexPrimitive's own doc comment, armcomputeUtils.cpp): the admitted
  // compute pair is F32 storage / S32 compare, the same pair the Context-bound
  // hand file already proved.
  kernelspec::VendorOperandRule rule = kernelspec::aclOperandRule("ACL index reduce");
  rule.computeTypes = aclStorageUnion({AclStorageClass::FLOAT, AclStorageClass::INTEGER});
  rule.layout = kernelspec::VendorLayoutRule::STRIDED;
  rule.allowZeroStride = true;
  return kernelspec::vendorOperandRejection(rule, {x});
}

Status AclIndexReducePrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                    const std::vector<NDArray*>& outputs) {
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const auto* monoidAttr = callAttribute(call, "monoid");
  const auto* axes = callAttribute(call, "axes");
  if (monoidAttr == nullptr || monoidAttr->integers.size() != 1 || axes == nullptr || axes->integers.size() != 1)
    throw std::runtime_error("ACL index REDUCE run: resolved call is missing its central monoid/axes attributes");
  const auto monoid = static_cast<kernelspec::ReduceMonoid>(monoidAttr->integers[0]);
  const auto operation = monoid == kernelspec::ReduceMonoid::ARGMAX ? arm_compute::ReductionOperation::ARG_IDX_MAX
                                                                    : arm_compute::ReductionOperation::ARG_IDX_MIN;
  const int rank = x->rankOf();
  LongType axis = axes->integers[0];
  if (axis < 0) axis += rank;
  if (axis < 0 || axis >= rank) throw std::runtime_error("ACL index reduce: reduction axis out of range");
  // The bound denseAs(INT32) result (aclOps.cpp) is the core's translation
  // of the op's index type; anything else here is a binding defect.
  if (z->dataType() != INT32 || !kernelspec::vendorTensorLayoutOf(*z).isDenseC())
    throw std::runtime_error("ACL index reduce: the core did not present a dense INT32 index result");

  std::vector<LongType> inputShape;
  for (int i = 0; i < rank; ++i) inputShape.push_back(x->sizeAt(i));
  std::vector<LongType> outShape = inputShape;
  outShape.erase(outShape.begin() + axis);
  Arm_TensorShape targetShape;
  if (outShape.empty()) targetShape.set(0, 1);
  for (size_t i = 0; i < outShape.size(); ++i)
    targetShape.set(outShape.size() - 1 - i, static_cast<unsigned int>(outShape[i]));

  // Dense vendor staging (never the view's strides on ACL-owned memory); the
  // central byte transporter maps any admitted view into it -- identical to
  // runArmIndexReduction's own approach.
  Arm_Tensor source, target;
  source.allocator()->init(
      Arm_TensorInfo(armReversedTensorShape(inputShape), 1, kernelspec::aclStorageElements()(x->dataType())));
  target.allocator()->init(Arm_TensorInfo(targetShape, 1, Arm_DataType::S32));
  arm_compute::NEArgMinMaxLayer function;
  function.configure(&source, rank - 1 - static_cast<int>(axis), &target, operation);
  NDArray::preparePrimaryUse({z}, {x});
  source.allocator()->allocate();
  graph::copyAclTensorBytes(*x, source, false);
  target.allocator()->allocate();
  function.run();
  // z is dense C INT32 (the core's denseAs result), so each position lands at
  // its own linear element; the target may be padded, so it is walked by its
  // own strides.
  auto* positions = z->bufferAsT<int32_t>();
  for (LongType linear = 0; linear < z->lengthOf(); ++linear) {
    size_t remaining = static_cast<size_t>(linear);
    size_t offset = target.info()->offset_first_element_in_bytes();
    for (size_t dimension = 0; dimension < target.info()->num_dimensions(); ++dimension) {
      const size_t coordinate = remaining % target.info()->dimension(dimension);
      remaining /= target.info()->dimension(dimension);
      offset += coordinate * target.info()->strides_in_bytes()[dimension];
    }
    positions[linear] = *reinterpret_cast<const int32_t*>(target.buffer() + offset);
  }
  // ADR-0182 NaN-first over the reduced axis (see the class comment): a slice holding a NaN reports its first NaN.
  writeNanFirstPositions(*x, static_cast<int>(axis), positions);
  NDArray::registerPrimaryUse({z}, {x});
  return sd::Status::OK;
}

// ════════════════════════════════════════════════════════════════════════════
// AclNormPrimitive -- NORM/1. Lifted verbatim from aclNormDerived.cpp's
// AclNormExecutor.
// ════════════════════════════════════════════════════════════════════════════
namespace {
using NormKind = kernelspec::NormRegionKind;

template <typename F>
struct ArmSoftmaxArtifact {
  Arm_Tensor inTensor, outTensor;
  bool inImported = false, outImported = false;
  F function;
};

template <typename F>
void runSoftmaxCached(const ResolvedProgramCall& call, NDArray* x, NDArray* z, int armAxis, float beta) {
  static kernelspec::DelegationArtifactCache<ArmSoftmaxArtifact<F>> cache;
  ArmSoftmaxArtifact<F>& artifact = cache.getOrBuild(call, [&](ArmSoftmaxArtifact<F>& built) {
    built.inTensor.allocator()->init(getArmTensorInfo(*x, Arm_DataLayout::UNKNOWN));
    built.outTensor.allocator()->init(getArmTensorInfo(*z, Arm_DataLayout::UNKNOWN));
    built.function.configure(&built.inTensor, &built.outTensor, beta, armAxis);
    built.inImported = armPrepareCachedTensor(x, built.inTensor);
    built.outImported = armPrepareCachedTensor(z, built.outTensor);
  });

  NDArray* copyIn = nullptr;
  NDArray* copyOut = nullptr;
  armRebindCachedTensor(x, artifact.inTensor, artifact.inImported, &copyIn);
  armRebindCachedTensor(z, artifact.outTensor, artifact.outImported, &copyOut);
  if (copyIn) copyToTensor(*copyIn, artifact.inTensor);
  artifact.function.run();
  if (copyOut) copyFromTensor(artifact.outTensor, *copyOut);
}

void runSoftmax(const ResolvedProgramCall& call, NDArray* x, NDArray* z, LongType axis, bool logarithmic) {
  const int rank = x->rankOf();
  const int armAxis = rank - 1 - static_cast<int>(axis);
  const float beta = 1.0f;
  if (logarithmic)
    runSoftmaxCached<arm_compute::NELogSoftmaxLayer>(call, x, z, armAxis, beta);
  else
    runSoftmaxCached<arm_compute::NESoftmaxLayer>(call, x, z, armAxis, beta);
}

struct ArmBatchnormArtifact {
  Arm_Tensor inTensor, outTensor, meanTensor, varTensor, gammaTensor, betaTensor;
  bool inImported = false, outImported = false, meanImported = false, varImported = false;
  bool gammaImported = false, betaImported = false;
  bool hasGamma = false, hasBeta = false;
  arm_compute::NEBatchNormalizationLayer batchnorm;
};

void runBatchnorm(const ResolvedProgramCall& call, const std::vector<NDArray*>& apiInputs, NDArray* output,
                  LongType axis, double epsilon) {
  NDArray* input = apiInputs[0];
  NDArray* mean = apiInputs[1];
  NDArray* variance = apiInputs[2];
  // gamma and beta are independent (applyScale / applyOffset); NEBatchNormalizationLayer takes each optionally.
  const kernelspec::BatchnormAffineTerms terms = kernelspec::decodeBatchnormAffineTerms(call, apiInputs.size());
  if (!terms.ok()) throw std::runtime_error("ACL NORM run: " + terms.reason);
  NDArray* gamma = terms.gain ? apiInputs[terms.gammaOperand()] : nullptr;
  NDArray* beta = terms.offset ? apiInputs[terms.betaOperand()] : nullptr;
  const bool isNCHW = axis == 1;
  auto dataLayout = isNCHW ? arm_compute::DataLayout::NCHW : arm_compute::DataLayout::NHWC;

  static kernelspec::DelegationArtifactCache<ArmBatchnormArtifact> cache;
  ArmBatchnormArtifact& artifact = cache.getOrBuild(call, [&](ArmBatchnormArtifact& built) {
    built.inTensor.allocator()->init(getArmTensorInfo(*input, dataLayout));
    built.outTensor.allocator()->init(getArmTensorInfo(*output, dataLayout));
    built.meanTensor.allocator()->init(getArmTensorInfo(*mean, Arm_DataLayout::UNKNOWN));
    built.varTensor.allocator()->init(getArmTensorInfo(*variance, Arm_DataLayout::UNKNOWN));
    Arm_Tensor* gammaPtr = nullptr;
    Arm_Tensor* betaPtr = nullptr;
    built.hasGamma = gamma != nullptr;
    built.hasBeta = beta != nullptr;
    if (built.hasGamma) {
      built.gammaTensor.allocator()->init(getArmTensorInfo(*gamma, Arm_DataLayout::UNKNOWN));
      gammaPtr = &built.gammaTensor;
    }
    if (built.hasBeta) {
      built.betaTensor.allocator()->init(getArmTensorInfo(*beta, Arm_DataLayout::UNKNOWN));
      betaPtr = &built.betaTensor;
    }
    built.batchnorm.configure(&built.inTensor, &built.outTensor, &built.meanTensor, &built.varTensor, betaPtr,
                              gammaPtr, static_cast<float>(epsilon), arm_compute::ActivationLayerInfo());
    built.inImported = armPrepareCachedTensor(input, built.inTensor);
    built.outImported = armPrepareCachedTensor(output, built.outTensor);
    built.meanImported = armPrepareCachedTensor(mean, built.meanTensor);
    built.varImported = armPrepareCachedTensor(variance, built.varTensor);
    if (built.hasGamma) built.gammaImported = armPrepareCachedTensor(gamma, built.gammaTensor);
    if (built.hasBeta) built.betaImported = armPrepareCachedTensor(beta, built.betaTensor);
  });

  NDArray* copyIn = nullptr;
  NDArray* copyOut = nullptr;
  NDArray* copyMean = nullptr;
  NDArray* copyVar = nullptr;
  armRebindCachedTensor(input, artifact.inTensor, artifact.inImported, &copyIn);
  armRebindCachedTensor(output, artifact.outTensor, artifact.outImported, &copyOut);
  armRebindCachedTensor(mean, artifact.meanTensor, artifact.meanImported, &copyMean);
  armRebindCachedTensor(variance, artifact.varTensor, artifact.varImported, &copyVar);
  if (copyIn) copyToTensor(*copyIn, artifact.inTensor);
  if (copyMean) copyToTensor(*copyMean, artifact.meanTensor);
  if (copyVar) copyToTensor(*copyVar, artifact.varTensor);
  if (artifact.hasGamma) {
    NDArray* copyGamma = nullptr;
    armRebindCachedTensor(gamma, artifact.gammaTensor, artifact.gammaImported, &copyGamma);
    if (copyGamma) copyToTensor(*copyGamma, artifact.gammaTensor);
  }
  if (artifact.hasBeta) {
    NDArray* copyBeta = nullptr;
    armRebindCachedTensor(beta, artifact.betaTensor, artifact.betaImported, &copyBeta);
    if (copyBeta) copyToTensor(*copyBeta, artifact.betaTensor);
  }

  artifact.batchnorm.run();
  if (copyOut) copyFromTensor(artifact.outTensor, *copyOut);
}

// The NORM/1 region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::NormRegion& aclNormRegion(const ResolvedProgramCall& call, DelegationCallState& state) {
  return state.region<kernelspec::NormRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeNormRegion(c); });
}
}  // namespace

std::string AclNormPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                         const std::vector<NDArray*>& outputs, DelegationCallState& state) const {
  const kernelspec::NormRegion& region = aclNormRegion(call, state);
  if (!region.ok()) return region.reason;

  switch (region.kind) {
    case NormKind::SOFTMAX: {
      NDArray* x = inputs.at(0);
      NDArray* z = outputs.at(0);
      if (x->rankOf() <= 0) return "ARM Compute softmax needs rank > 0";
      // The row fix-up (fixupRowsAliasSafe) handles the exact alias and disjoint storage, never a partial overlap.
      if (helpers::lrnSharesStorage(*z, *x) && !helpers::lrnExactAlias(*z, *x))
        return "ARM Compute softmax needs an output that is its input or disjoint from it";
      return armOperandRejection({x, z}, AclStorageClass::FLOAT);
    }
    case NormKind::LOG_SOFTMAX: {
      NDArray* x = inputs.at(0);
      NDArray* z = outputs.at(0);
      if (x->rankOf() <= 1) return "ARM Compute log_softmax needs rank > 1";
      if (helpers::lrnSharesStorage(*z, *x) && !helpers::lrnExactAlias(*z, *x))
        return "ARM Compute log_softmax needs an output that is its input or disjoint from it";
      return armOperandRejection({x, z}, AclStorageClass::FLOAT);
    }
    case NormKind::BATCHNORM: {
      if (inputs.size() < 3 || inputs.size() > 5)
        return "ARM Compute batchnorm needs mean+variance[+gamma][+beta]";
      {
        // Which of gamma / beta the operands after the variance are (a three-operand call carries exactly one).
        const kernelspec::BatchnormAffineTerms terms = kernelspec::decodeBatchnormAffineTerms(call, inputs.size());
        if (!terms.ok()) return "ARM Compute batchnorm: " + terms.reason;
      }
      NDArray* x = inputs.at(0);
      NDArray* mean = inputs.at(1);
      NDArray* variance = inputs.at(2);
      NDArray* z = outputs.at(0);
      const int inRank = x->rankOf();
      // The channel axis is NormRegion::featureAxes (decoded centrally), never
      // region.axes -- for batchnorm that is the reduced complement.
      if (region.featureAxes.size() != 1) return "ARM Compute batchnorm supports only one channel axis";
      if (inRank != 4) return "ARM Compute batchnorm supports only rank 4 input (NCHW/NHWC)";
      const LongType axis = region.featureAxes[0];
      if (axis != 1 && axis != inRank - 1)
        return "ARM Compute batchnorm needs the channel axis at 1 (NCHW) or the last axis (NHWC)";
      std::string operands = armOperandRejection({x, mean, variance, z}, AclStorageClass::FLOAT);
      if (!operands.empty()) return operands;
      for (size_t i = 3; i < inputs.size(); ++i) {
        operands = armOperandRejection({inputs.at(i)}, AclStorageClass::FLOAT);
        if (!operands.empty()) return operands;
      }
      return "";
    }
    // layer_norm and l2_normalize have no mapping: no single ACL function computes native's layer
    // norm with its gain and bias (NEMeanStdDevNormalizationLayer takes neither), and
    // NEL2NormalizeLayer computes x / sqrt(max(sum(x^2), eps)) where native computes
    // x / sqrt(sum(x^2) + eps). Each would be a chain of ACL functions.
    default:
      return "ACL NORM has no executor for this norm kind";
  }
}

Status AclNormPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                             const std::vector<NDArray*>& outputs, DelegationCallState& state) {
  // The region capability() decoded for this call.
  const kernelspec::NormRegion& region = aclNormRegion(call, state);
  switch (region.kind) {
    case NormKind::SOFTMAX:
    case NormKind::LOG_SOFTMAX: {
      // Row fix-up (VendorNativeFixup.h): a row aclSoftmaxRowTrusted rejects (a non-finite element, or a shift
      // below vexpq_f32's flush) is native's own softmaxnumerics::boundedRow, bit for bit; every other row keeps
      // ACL's result, whose NEON interior is delegated (user ruling 2026-11-25, accuracy UNTESTED).
      const bool logarithmic = region.kind == NormKind::LOG_SOFTMAX;
      NDArray* x = inputs[0];
      NDArray* z = outputs[0];
      const LongType axis = region.axes[0];
      vendorfixup::fixupRowsAliasSafe<float>(
          *x, *z, static_cast<int>(axis),
          [](const float* row, LongType stride, LongType length) { return aclSoftmaxRowTrusted(row, stride, length); },
          [logarithmic](const float* row, LongType rowStride, float* out, LongType outStride, LongType length) {
            helpers::softmaxnumerics::boundedRow(row, rowStride, out, outStride, length, logarithmic);
          },
          [&]() { runSoftmax(call, x, z, axis, logarithmic); });
      return sd::Status::OK;
    }
    case NormKind::BATCHNORM: {
      // Structural edges (aclBatchnormTrusted): outside them native's own helper computes the tensor, bit for bit,
      // exactly as the generic batchnorm op calls it (generic/nn/batchnorm.cpp:104); inside them
      // NEBatchNormalizationLayer's rsqrt-estimate interior is delegated (user ruling 2026-11-25, accuracy UNTESTED).
      if (!aclBatchnormTrusted(inputs, region.epsilon)) {
        const kernelspec::BatchnormAffineTerms terms = kernelspec::decodeBatchnormAffineTerms(call, inputs.size());
        NDArray* gamma = terms.gain ? inputs[terms.gammaOperand()] : nullptr;
        NDArray* beta = terms.offset ? inputs[terms.betaOperand()] : nullptr;
        const std::vector<LongType> axes = {region.featureAxes[0]};
        helpers::batchnorm(inputs[0], inputs[1], inputs[2], gamma, beta, outputs[0], axes, region.epsilon);
        return sd::Status::OK;
      }
      runBatchnorm(call, inputs, outputs[0], region.featureAxes[0], region.epsilon);
      return sd::Status::OK;
    }
    default:
      throw std::runtime_error("ACL NORM run: unmapped norm kind");
  }
}

// ════════════════════════════════════════════════════════════════════════════
// AclLrnPrimitive -- NORM/1 LOCAL_RESPONSE.
// Native always normalizes the LAST axis, which is ARM dimension 0 under
// NHWC (getArmTensorInfo reverses the shape) -- the same axis
// NormType::CROSS_MAP normalizes under NHWC, lifted from lrn.cpp's own
// comment -- so no permute is needed, only the cached-artifact pattern
// AclPoolingPrimitive's runArmPool already established in place of the hand
// file's per-call configure/import.
// ════════════════════════════════════════════════════════════════════════════
namespace {
struct ArmLrnArtifact {
  Arm_Tensor inTensor, outTensor;
  bool inImported = false, outImported = false;
  arm_compute::NENormalizationLayer lrn;
};

void runArmLrn(const ResolvedProgramCall& call, NDArray* input, NDArray* output, int windowSize,
               double alphaTimesWindow, double beta, double bias) {
  static kernelspec::DelegationArtifactCache<ArmLrnArtifact> cache;
  ArmLrnArtifact& artifact = cache.getOrBuild(call, [&](ArmLrnArtifact& built) {
    auto dataLayout = arm_compute::DataLayout::NHWC;
    built.inTensor.allocator()->init(getArmTensorInfo(*input, dataLayout));
    built.outTensor.allocator()->init(getArmTensorInfo(*output, dataLayout));
    arm_compute::NormalizationLayerInfo normInfo(arm_compute::NormType::CROSS_MAP, windowSize,
                                                 static_cast<float>(alphaTimesWindow), static_cast<float>(beta),
                                                 static_cast<float>(bias));
    built.lrn.configure(&built.inTensor, &built.outTensor, normInfo);
    built.inImported = armPrepareCachedTensor(input, built.inTensor);
    built.outImported = armPrepareCachedTensor(output, built.outTensor);
  });

  NDArray* copyIn = nullptr;
  NDArray* copyOut = nullptr;
  armRebindCachedTensor(input, artifact.inTensor, artifact.inImported, &copyIn);
  armRebindCachedTensor(output, artifact.outTensor, artifact.outImported, &copyOut);
  if (copyIn) copyToTensor(*copyIn, artifact.inTensor);
  artifact.lrn.run();
  if (copyOut) copyFromTensor(artifact.outTensor, *copyOut);
}
}  // namespace

std::string AclLrnPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                        const std::vector<NDArray*>& outputs, DelegationCallState& state) const {
  const kernelspec::NormRegion& region = aclNormRegion(call, state);
  if (!region.ok()) return region.reason;
  if (region.kind != NormKind::LOCAL_RESPONSE) return "ACL LRN has no entry for this norm_kind";
  if (inputs.size() != 1 || outputs.size() != 1) return "ACL LRN needs one input and one output";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  if (x->isEmpty() || z->isEmpty()) return "ACL LRN declines an empty operand";
  if (x->rankOf() != 4) return "ACL LRN needs rank 4";
  if (region.lrnDepthBefore != region.lrnDepthAfter)
    return "ACL LRN has no asymmetric window (depthAfter != depthBefore)";
  // NENormalizationLayer documents no in-place mode; an output sharing
  // storage with the input (lrn is inplaceable, and views can overlap)
  // stays on native, which handles both the exact alias and overlap -- the
  // same reasoning the cuDNN/oneDNN/MIOpen LRN primitives give.
  if (helpers::lrnSharesStorage(*z, *x)) return "ACL LRN needs an output distinct from its input";
  return armOperandRejection({x, z}, AclStorageClass::FLOAT);
}

Status AclLrnPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                            const std::vector<NDArray*>& outputs, DelegationCallState& state) {
  const kernelspec::NormRegion& region = aclNormRegion(call, state);
  if (!region.ok()) throw std::runtime_error("ACL LRN run: " + region.reason);
  const int window = static_cast<int>(region.lrnDepthBefore + region.lrnDepthAfter + 1);
  // Structural edges (aclLrnTensorTrusted): outside them native's own lrn helper computes the tensor, bit for bit;
  // inside them NENormalizationLayer's NEON interior is delegated (user ruling 2026-11-25, accuracy UNTESTED).
  // capability() admitted only disjoint storage, which lrnFunctor handles too; it does not read its Context.
  if (!aclLrnTensorTrusted(*inputs[0], region)) {
    sd::graph::Context block(0);
    return helpers::lrnFunctor(block, inputs[0], outputs[0], static_cast<int>(region.lrnDepthBefore),
                               static_cast<int>(region.lrnDepthAfter), region.lrnBias, region.lrnAlpha, region.lrnBeta);
  }
  runArmLrn(call, inputs[0], outputs[0], window, region.lrnAlphaTimesWindow, region.lrnBeta, region.lrnBias);
  return sd::Status::OK;
}

// ════════════════════════════════════════════════════════════════════════════
// AclPoolingPrimitive -- POOL/1. Lifted verbatim from avgpooling2d.cpp /
// maxpooling2d.cpp; geometry from kernelspec::decodeWindowRegion(call).
// ════════════════════════════════════════════════════════════════════════════
namespace {
struct ArmPoolArtifact {
  Arm_Tensor inTensor, outTensor;
  bool inImported = false, outImported = false;
  arm_compute::NEPoolingLayer pool;
};

void runArmPool(const ResolvedProgramCall& call, NDArray* input, NDArray* output, arm_compute::DataLayout dataLayout,
               const arm_compute::PoolingLayerInfo& poolInfo) {
  static kernelspec::DelegationArtifactCache<ArmPoolArtifact> cache;
  ArmPoolArtifact& artifact = cache.getOrBuild(call, [&](ArmPoolArtifact& built) {
    // Arm_DataLayout IS arm_compute::DataLayout (armcomputeUtils.h's own
    // alias) -- `dataLayout` passes straight through, no conversion.
    built.inTensor.allocator()->init(getArmTensorInfo(*input, dataLayout));
    built.outTensor.allocator()->init(getArmTensorInfo(*output, dataLayout));
    built.pool.configure(&built.inTensor, &built.outTensor, poolInfo);
    built.inImported = armPrepareCachedTensor(input, built.inTensor);
    built.outImported = armPrepareCachedTensor(output, built.outTensor);
  });

  NDArray* copyIn = nullptr;
  NDArray* copyOut = nullptr;
  armRebindCachedTensor(input, artifact.inTensor, artifact.inImported, &copyIn);
  armRebindCachedTensor(output, artifact.outTensor, artifact.outImported, &copyOut);
  if (copyIn) copyToTensor(*copyIn, artifact.inTensor);
  artifact.pool.run();
  if (copyOut) copyFromTensor(artifact.outTensor, *copyOut);
}

// The WINDOW/1 region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::WindowRegion& aclWindowRegion(const ResolvedProgramCall& call, DelegationCallState& state) {
  return state.region<kernelspec::WindowRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeWindowRegion(c); });
}
}  // namespace

std::string AclPoolingPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                            const std::vector<NDArray*>& outputs, DelegationCallState& state) const {
  if (inputs.size() != 1 || outputs.size() != 1) return "ACL POOL/1 needs exactly one data operand and one result";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  if (x->isEmpty() || z->isEmpty()) return "ACL POOL/1 declines an empty operand";
  if (x->rankOf() != 4) return "ACL POOL/1 (2D) needs rank-4 input";
  const kernelspec::WindowRegion& region = aclWindowRegion(call, state);
  if (!region.ok()) return region.reason;
  if (region.spatial != 2) return "ACL POOL/1 supports spatial rank 2 only";
  return armOperandRejection({x, z}, AclStorageClass::FLOAT);
}

// `region.excludePad` (via the central kernelspec::decodeWindowPoolKind), not
// `call.entry` string matching, tells max apart from average -- windowRegionMapping
// (RowDispatch.cpp) attaches the "exclude_pad" literal ONLY for an average-pool row. ACL's
// pooling rows have no backward (_bp) entry, so only `average` is read here.
Status AclPoolingPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                const std::vector<NDArray*>& outputs, DelegationCallState& state) {
  NDArray* input = inputs[0];
  NDArray* output = outputs[0];
  const kernelspec::WindowRegion& region = aclWindowRegion(call, state);
  const bool avg = kernelspec::decodeWindowPoolKind(region.excludePad, region.forwardOnly()).average;

  const sd::LongType kH = region.kernel[0], kW = region.kernel[1];
  const sd::LongType sH = region.strides[0], sW = region.strides[1];
  const sd::LongType padTop = region.padsBegin[0], padLeft = region.padsBegin[1];
  const sd::LongType padBottom = region.padsEnd[0], padRight = region.padsEnd[1];
  auto dataLayout = armDataLayoutTag(region.channelsFirst);
  auto pad = arm_compute::PadStrideInfo(sW, sH, padLeft, padRight, padTop, padBottom,
                                        arm_compute::DimensionRoundingType::FLOOR);

  if (avg) {
    const bool excludePadding = region.excludePad != 0;
    auto poolInfo = arm_compute::PoolingLayerInfo(arm_compute::PoolingType::AVG, arm_compute::Size2D(kW, kH),
                                                  dataLayout, pad, excludePadding);
    runArmPool(call, input, output, dataLayout, poolInfo);
    return sd::Status::OK;
  }
  auto poolInfo = arm_compute::PoolingLayerInfo(arm_compute::PoolingType::MAX, arm_compute::Size2D(kW, kH),
                                                dataLayout, pad);
  runArmPool(call, input, output, dataLayout, poolInfo);
  return sd::Status::OK;
}

// ════════════════════════════════════════════════════════════════════════════
// AclConvolutionPrimitive -- CONVOLUTION/1 (conv2d, depthwise_conv2d, conv1d,
// deconv2d forward). See aclPrimitives.h's own comment on this class for the
// per-entry epilogue/permutation decisions and the one UNVERIFIED fact
// (the weight-permutation index convention below).
// ════════════════════════════════════════════════════════════════════════════
namespace {

// Which ACL composition a call picks, decoded from the central
// `region.expansion` (ConvolutionExpansion, WindowRegion/RowDispatch.h) instead of matching
// `call.entry` against "acl_X"/"acl_X_bias" -- the same transformation onednnConvolution.cpp's
// kindOfExpansion already applies. ConvolutionExpansion has no spatial-rank axis, so PLAIN alone
// does not distinguish "acl_conv2d" (spatial 2) from "acl_conv1d" (spatial 1); every call site
// below that needs the distinction pairs `kind == ConvKind::PLAIN` with the region's own
// `spatial`, which the row-matching step has already pinned per entry by the time any of these
// functions run (each row constrains its own spatial rank), so this is the same selection
// `aclConvEntryIs` made, just read from the decoded region instead of the entry string.
enum class ConvKind { PLAIN, DEPTHWISE, DECONV, OTHER };

ConvKind aclKindOfExpansion(kernelspec::ConvolutionExpansion expansion) {
  using Expansion = kernelspec::ConvolutionExpansion;
  switch (expansion) {
    case Expansion::DEPTHWISE_IM2COL_GEMM:
    case Expansion::DEPTHWISE_IM2COL_GEMM_BP:
      return ConvKind::DEPTHWISE;
    case Expansion::DECONV_GEMM_COL2IM:
    case Expansion::DECONV_GEMM_COL2IM_BP:
      return ConvKind::DECONV;
    case Expansion::CONV_IM2COL_GEMM:
    case Expansion::CONV_IM2COL_GEMM_BP:
      return ConvKind::PLAIN;
    default:
      return ConvKind::OTHER;
  }
}

// windowWeights()'s own header comment: "the weights permutation into the
// [leading channel slot, trailing channel slot, kernel...] order ... an API
// reads as OIX / IOX" -- i.e. already in the convention a vendor consumes
// directly. This copies it into arm_compute::PermutationVector index-for-
// index (permutation[i] is the SOURCE axis landing at destination axis i),
// the same convention ArmFunctionWeighted's own internal permute-kernel
// branch (armcomputeUtils.h) already assumes for its hand-built literal
// vectors. NOT independently confirmed against an ACL build on this host --
// see the class comment in aclPrimitives.h.
// Convert an ND4J (outermost-first) axis permutation `dst[d] = src[nd4jPerm[d]]`
// into ACL's innermost-first PermutationVector:
//   dstAcl[a] = srcAcl[rank - 1 - nd4jPerm[rank - 1 - a]].
arm_compute::PermutationVector armAclPermutationFromNd4j(const std::vector<int64_t>& nd4jPerm) {
  const size_t rank = nd4jPerm.size();
  arm_compute::PermutationVector vector;
  vector.set_num_dimensions(rank);
  for (size_t a = 0; a < rank; ++a) {
    vector[a] = static_cast<unsigned int>(rank - 1 - static_cast<size_t>(nd4jPerm[rank - 1 - a]));
  }
  return vector;
}

// Derive the 4D ND4J weight permutation needed to put `weights` into the
// exact layout ACL's NEConvolutionLayer / NEDeconvolutionLayer expects:
//   - NCHW (`region.channelsFirst == true`):  ND4J [oC, iC, kH, kW] -> ACL [kW, kH, iC, oC]
//   - NHWC (`region.channelsFirst == false`): ND4J [oC, kH, kW, iC] -> ACL [iC, kW, kH, oC]
// For deconv2d, DL4J's weight layouts store (iC, oC) in the opposite slots of
// conv2d (`wFormat 0: [kH,kW,oC,iC]`, `1: [iC,oC,kH,kW]`, `2: [iC,kH,kW,oC]`),
// so windowWeights' toFormat1 yields [iC, oC, kH, kW] and we swap axes 0 and 1.
// Returns an empty vector when the weights are already in ACL's target order.
std::vector<int64_t> aclConvWeightNd4jPerm(const kernelspec::WindowRegion& region,
                                           const std::vector<LongType>& weightShape, bool isDeconv,
                                           std::string& error) {
  const kernelspec::WindowWeights perm = kernelspec::windowWeights(region, weightShape, /*grouped=*/false);
  if (!perm.reason.empty()) {
    error = perm.reason;
    return {};
  }
  std::vector<int64_t> toFormat1 =
      perm.permutation.empty() ? std::vector<int64_t>{0, 1, 2, 3} : perm.permutation;
  if (toFormat1.size() != 4) {
    error = "ACL 2D convolution weight permutation requires rank 4";
    return {};
  }
  if (isDeconv) std::swap(toFormat1[0], toFormat1[1]);
  std::vector<int64_t> nd4jPerm =
      region.channelsFirst ? toFormat1
                           : std::vector<int64_t>{toFormat1[0], toFormat1[2], toFormat1[3], toFormat1[1]};
  bool identity = true;
  for (size_t d = 0; d < 4; ++d) identity = identity && nd4jPerm[d] == static_cast<int64_t>(d);
  if (identity) nd4jPerm.clear();
  return nd4jPerm;
}

void armStageConvInput(NDArray* array, Arm_Tensor& tensor) {
  if (!array->hasPaddedBuffer() && !tensor.info()->has_padding()) {
    tensor.allocator()->import_memory(array->buffer());
  } else {
    tensor.allocator()->allocate();
    copyToTensor(*array, tensor);
  }
}

bool armStageConvOutput(NDArray* array, Arm_Tensor& tensor) {
  if (!array->hasPaddedBuffer() && !tensor.info()->has_padding()) {
    tensor.allocator()->import_memory(array->buffer());
    return false;
  }
  tensor.allocator()->allocate();
  return true;
}

// Native's convolution bias add, on the FINISHED output: helpers::addBias, exactly as convolutions_conv2d.cpp:188-191,
// convolutions_depthwiseConv2d.cpp:136-137 and deconv2d.cpp:145-147 do. No ACL convolution layer is handed the bias
// (ACL v25.04):
//   - NEConvolutionLayer, and NEDeconvolutionLayer's upsampled NEConvolutionLayer, run CpuGemmConv2d, whose float
//     path hands the bias to CpuGemm as C with beta = 1 (CpuGemmConv2d.cpp:322): the C operand arm_gemm adds on
//     the FIRST K pass only (arm_gemm/gemm_interleaved.hpp:896-962, see addBiasAtStorage below);
//   - NEDepthwiseConvolutionLayer's arm_conv kernels SEED every accumulator with the bias before the first tap
//     (depthwise_depthfirst.hpp:399-406 stashes it; kernels/a64_fp32_nhwc_generic_output9_mla_depthfirst/
//     generic.cpp: ldr q23, [bias]; mov v24..v31, v23; then fmla per tap).
// Either way the bias is summed into the partial accumulator instead of added to the finished value.
void addConvBiasAtStorage(NDArray* bias, NDArray* output, bool channelsFirst) {
  sd::graph::Context block(0);  // addBias reads nothing from its Context (helpers/cpu/addBias.cpp)
  helpers::addBias(block, *output, *bias, *output, channelsFirst);
}

// ── conv2d / conv1d (cached NEGEMM 1x1 NCHW fast path + weight-hash-verified NEConvolutionLayer) ─
struct ArmConv1x1GemmArtifact {
  struct Inner {
    uint64_t weightHash = 0;
    bool zeroCopySupported = false;
    std::vector<float> wBuf;
    Arm_Tensor wTensor, xTensor, zTensor;
    arm_compute::NEGEMM gemm;
  };
  std::unique_ptr<Inner> inner;
};

struct ArmConvArtifact {
  struct Inner {
    uint64_t weightHash = 0;
    bool hasPermute = false;
    bool inImported = false;
    bool outImported = false;
    Arm_Tensor inTensor, outTensor, wTensor, wPermTensor;
    arm_compute::NEPermute permuter;
    arm_compute::NEConvolutionLayer conv;
  };
  std::unique_ptr<Inner> inner;
};

Status runAclConv2DCore(const ResolvedProgramCall& call, NDArray* input, NDArray* weights, NDArray* bias,
                        NDArray* output, const kernelspec::WindowRegion& region) {
  const auto dataLayout = armDataLayoutTag(region.channelsFirst);
  const bool hasBias = bias != nullptr;
  const bool weightsDense = aclIsDenseContiguousC(weights);

  // Fast path: 1x1 NCHW F32 conv1d/conv2d (kH=1, kW=1, sH=1, sW=1, pH=0, pW=0) via direct cached NEGEMM:
  //   Z[oC, HW] = W_oi[oC, iC] @ X[iC, HW]
  // Eliminates im2col, NEPermute, and NEConvolutionLayer setup on >50% of Piper/HiFi-GAN conv1d layers.
  const LongType kH = region.kernel[0];
  const LongType kW = region.kernel[region.kernel.size() - 1];
  const LongType sH = region.strides[0];
  const LongType sW = region.strides[region.strides.size() - 1];
  const LongType pH = region.padsBegin[0];
  const LongType pW = region.padsBegin[region.padsBegin.size() - 1];
  const LongType pHEnd = region.padsEnd[0];
  const LongType pWEnd = region.padsEnd[region.padsEnd.size() - 1];
  const bool canUse1x1Gemm =
      region.channelsFirst && kH == 1 && kW == 1 && sH == 1 && sW == 1 && pH == 0 && pW == 0 && pHEnd == 0 &&
      pWEnd == 0 && input->rankOf() == 4 && output->rankOf() == 4 && weights->rankOf() == 4 &&
      input->sizeAt(2) == output->sizeAt(2) && input->sizeAt(3) == output->sizeAt(3) &&
      input->dataType() == DataType::FLOAT32 && weights->dataType() == DataType::FLOAT32 &&
      output->dataType() == DataType::FLOAT32 && aclIsDenseContiguousC(input) && weightsDense &&
      aclIsDenseContiguousC(output) && input->buffer() != output->buffer() && region.weightLayout >= 0 &&
      region.weightLayout <= 2;

  if (canUse1x1Gemm) {
    const LongType bS = input->sizeAt(0);
    const LongType iC = input->sizeAt(1);
    const LongType hw = input->sizeAt(2) * input->sizeAt(3);
    const LongType oC = output->sizeAt(1);
    const size_t wBytes = static_cast<size_t>(weights->lengthOf()) * weights->sizeOfT();
    const uint64_t wHash = aclFastContentHash64(weights->buffer(), wBytes);
    static kernelspec::DelegationArtifactCache<ArmConv1x1GemmArtifact> cache1x1(128);
    ArmConv1x1GemmArtifact& artifact =
        cache1x1.getOrBuild(call, aclWeightPtrCacheSuffix(weights), [](ArmConv1x1GemmArtifact&) {});
    if (!artifact.inner || artifact.inner->weightHash != wHash) {
      auto built = std::make_unique<ArmConv1x1GemmArtifact::Inner>();
      built->weightHash = wHash;
      built->wTensor.allocator()->init(
          Arm_TensorInfo(armReversedTensorShape({oC, iC}), 1, getArmType(DataType::FLOAT32)));
      built->xTensor.allocator()->init(
          Arm_TensorInfo(armReversedTensorShape({iC, hw}), 1, getArmType(DataType::FLOAT32)));
      built->zTensor.allocator()->init(
          Arm_TensorInfo(armReversedTensorShape({oC, hw}), 1, getArmType(DataType::FLOAT32)));
      arm_compute::GEMMInfo gemmInfo = aclStrictGemmInfo();
      built->gemm.configure(&built->wTensor, &built->xTensor, nullptr, &built->zTensor,
                            /*alpha=*/1.0f, /*beta=*/0.0f, gemmInfo);
      if (!built->wTensor.info()->has_padding() && !built->xTensor.info()->has_padding() &&
          !built->zTensor.info()->has_padding()) {
        if (region.weightLayout == 0) {
          // [1, 1, iC, oC] -> [oC, iC]
          built->wBuf.resize(static_cast<size_t>(oC * iC));
          const auto* wPtr = static_cast<const float*>(weights->buffer());
          for (LongType oc = 0; oc < oC; ++oc) {
            float* dstRow = built->wBuf.data() + oc * iC;
            for (LongType ic = 0; ic < iC; ++ic) {
              dstRow[ic] = wPtr[ic * oC + oc];
            }
          }
          built->wTensor.allocator()->import_memory(built->wBuf.data());
        } else {
          // weightLayout 1 ([oC, iC, 1, 1]) and 2 ([oC, 1, 1, iC]) are already contiguous [oC, iC].
          built->wTensor.allocator()->import_memory(weights->buffer());
        }
        built->zeroCopySupported = true;
      }
      artifact.inner = std::move(built);
    }

    if (artifact.inner->zeroCopySupported) {
      auto& inner = *artifact.inner;
      auto* inBase = static_cast<uint8_t*>(input->buffer());
      auto* outBase = static_cast<uint8_t*>(output->buffer());
      const size_t inBatchBytes = static_cast<size_t>(iC * hw) * sizeof(float);
      const size_t outBatchBytes = static_cast<size_t>(oC * hw) * sizeof(float);
      syncAclPrimitiveThreads();
      for (LongType b = 0; b < bS; ++b) {
        uint8_t* xPtr = inBase + static_cast<size_t>(b) * inBatchBytes;
        uint8_t* zPtr = outBase + static_cast<size_t>(b) * outBatchBytes;
        if (!inner.xTensor.allocator()->is_allocated() || inner.xTensor.buffer() != xPtr) {
          if (inner.xTensor.allocator()->is_allocated()) inner.xTensor.allocator()->free();
          inner.xTensor.allocator()->import_memory(xPtr);
        }
        if (!inner.zTensor.allocator()->is_allocated() || inner.zTensor.buffer() != zPtr) {
          if (inner.zTensor.allocator()->is_allocated()) inner.zTensor.allocator()->free();
          inner.zTensor.allocator()->import_memory(zPtr);
        }
        inner.gemm.run();
      }
      if (hasBias) addConvBiasAtStorage(bias, output, region.channelsFirst);
      return sd::Status::OK;
    }
  }

  const std::vector<LongType> weightShape(weights->shapeOf(), weights->shapeOf() + weights->rankOf());
  std::string permError;
  const std::vector<int64_t> nd4jPerm = aclConvWeightNd4jPerm(region, weightShape, /*isDeconv=*/false, permError);
  if (!permError.empty()) throw std::runtime_error("ACL CONVOLUTION run: " + permError);

  Arm_WeightsInfo weightsInfo(false, static_cast<unsigned int>(kW), static_cast<unsigned int>(kH), 1);
  arm_compute::Size2D dilation(static_cast<unsigned int>(region.dilations[region.dilations.size() - 1]),
                               static_cast<unsigned int>(region.dilations[0]));
  arm_compute::PadStrideInfo pad(
      static_cast<unsigned int>(sW), static_cast<unsigned int>(sH),
      static_cast<unsigned int>(pW), static_cast<unsigned int>(pWEnd),
      static_cast<unsigned int>(pH), static_cast<unsigned int>(pHEnd),
      arm_compute::DimensionRoundingType::FLOOR);

  if (weightsDense) {
    const size_t wBytes = static_cast<size_t>(weights->lengthOf()) * weights->sizeOfT();
    const uint64_t wHash = aclFastContentHash64(weights->buffer(), wBytes);
    static kernelspec::DelegationArtifactCache<ArmConvArtifact> cache(128);
    ArmConvArtifact& artifact =
        cache.getOrBuild(call, aclWeightPtrCacheSuffix(weights), [](ArmConvArtifact&) {});
    if (!artifact.inner || artifact.inner->weightHash != wHash) {
      auto built = std::make_unique<ArmConvArtifact::Inner>();
      built->weightHash = wHash;
      built->inTensor.allocator()->init(getArmTensorInfo(*input, dataLayout));
      built->outTensor.allocator()->init(getArmTensorInfo(*output, dataLayout));
      built->wTensor.allocator()->init(getArmTensorInfo(*weights, dataLayout));

      Arm_Tensor* weightOperand = &built->wTensor;
      built->hasPermute = !nd4jPerm.empty();
      if (built->hasPermute) {
        const arm_compute::PermutationVector permVector = armAclPermutationFromNd4j(nd4jPerm);
        Arm_TensorShape permShape;
        permShape.set_num_dimensions(4);
        const auto* wInfoPtr = built->wTensor.info();
        for (int i = 0; i < 4; i++) permShape[i] = wInfoPtr->dimension(permVector[i]);
        for (int i = 4; i < arm_compute::MAX_DIMS; i++) permShape[i] = 1;
        Arm_TensorInfo permInfo(permShape, 1, wInfoPtr->data_type(), dataLayout);
        built->wPermTensor.allocator()->init(permInfo);
        built->permuter.configure(&built->wTensor, &built->wPermTensor, permVector);
        weightOperand = &built->wPermTensor;
      }

      // No bias operand: the bias is added at storage after the contraction (addConvBiasAtStorage).
      // ADR-0184 decision 5: enable_fast_math=false keeps Winograd and reduced-precision kernels out.
      built->conv.configure(&built->inTensor, weightOperand, /*biases=*/nullptr, &built->outTensor, pad, weightsInfo,
                            dilation, arm_compute::ActivationLayerInfo(), /*enable_fast_math=*/false,
                            /*num_groups=*/1);

      if (built->hasPermute) built->wPermTensor.allocator()->allocate();
      built->inImported = armPrepareCachedTensor(input, built->inTensor);
      built->outImported = armPrepareCachedTensor(output, built->outTensor);
      armStageConvInput(weights, built->wTensor);
      syncAclPrimitiveThreads();
      if (built->hasPermute) built->permuter.run();
      artifact.inner = std::move(built);
    }

    auto& inner = *artifact.inner;
    NDArray* copyIn = nullptr;
    NDArray* copyOut = nullptr;
    armRebindCachedTensor(input, inner.inTensor, inner.inImported, &copyIn);
    armRebindCachedTensor(output, inner.outTensor, inner.outImported, &copyOut);
    if (copyIn) copyToTensor(*copyIn, inner.inTensor);

    syncAclPrimitiveThreads();
    inner.conv.run();
    if (copyOut) copyFromTensor(inner.outTensor, *copyOut);
    if (hasBias) addConvBiasAtStorage(bias, output, region.channelsFirst);
    return sd::Status::OK;
  }

  Arm_Tensor inTensor, outTensor, wTensor, wPermTensor;
  inTensor.allocator()->init(getArmTensorInfo(*input, dataLayout));
  outTensor.allocator()->init(getArmTensorInfo(*output, dataLayout));
  wTensor.allocator()->init(getArmTensorInfo(*weights, dataLayout));

  Arm_Tensor* weightOperand = &wTensor;
  arm_compute::NEPermute permuter;
  const bool hasPermute = !nd4jPerm.empty();
  if (hasPermute) {
    const arm_compute::PermutationVector permVector = armAclPermutationFromNd4j(nd4jPerm);
    Arm_TensorShape permShape;
    permShape.set_num_dimensions(4);
    const auto* wInfoPtr = wTensor.info();
    for (int i = 0; i < 4; i++) permShape[i] = wInfoPtr->dimension(permVector[i]);
    for (int i = 4; i < arm_compute::MAX_DIMS; i++) permShape[i] = 1;
    Arm_TensorInfo permInfo(permShape, 1, wInfoPtr->data_type(), dataLayout);
    wPermTensor.allocator()->init(permInfo);
    permuter.configure(&wTensor, &wPermTensor, permVector);
    weightOperand = &wPermTensor;
  }

  arm_compute::NEConvolutionLayer conv;
  conv.configure(&inTensor, weightOperand, /*biases=*/nullptr, &outTensor, pad, weightsInfo, dilation,
                 arm_compute::ActivationLayerInfo(), /*enable_fast_math=*/false, /*num_groups=*/1);

  if (hasPermute) wPermTensor.allocator()->allocate();
  armStageConvInput(input, inTensor);
  armStageConvInput(weights, wTensor);
  const bool copyOut = armStageConvOutput(output, outTensor);

  syncAclPrimitiveThreads();
  if (hasPermute) permuter.run();
  conv.run();
  if (copyOut) copyFromTensor(outTensor, *output);
  if (hasBias) addConvBiasAtStorage(bias, output, region.channelsFirst);
  return sd::Status::OK;
}

// ── depthwise_conv2d (weight-hash-verified cached NEDepthwiseConvolutionLayer) ─
// ACL v25.04 NEDepthwiseConvolutionLayer expects 3D weights:
//   - NCHW: ACL [kW, kH, iC * mC]  (ND4J [iC * mC, kH, kW], channel = ic * mC + m)
//   - NHWC: ACL [iC * mC, kW, kH]  (ND4J [kH, kW, iC * mC], channel = ic * mC + m)
struct ArmDepthwiseArtifact {
  struct Inner {
    uint64_t weightHash = 0;
    bool inImported = false;
    bool outImported = false;
    NDArray* wOwned = nullptr;
    NDArray* w3d = nullptr;
    Arm_Tensor inTensor, outTensor, wTensor;
    arm_compute::NEDepthwiseConvolutionLayer depthwise;
    ~Inner() {
      if (wTensor.allocator()->is_allocated()) wTensor.allocator()->free();
      delete w3d;
      delete wOwned;
    }
  };
  std::unique_ptr<Inner> inner;
};

Status runAclDepthwiseConv2DCore(const ResolvedProgramCall& call, NDArray* input, NDArray* weights, NDArray* bias,
                                 NDArray* output, const kernelspec::WindowRegion& region) {
  const auto dataLayout = armDataLayoutTag(region.channelsFirst);
  const bool hasBias = bias != nullptr;

  const LongType iC = region.channelsFirst ? input->sizeAt(1) : input->sizeAt(3);
  const LongType mC = region.depthMultiplier;
  const LongType kH = region.kernel[0];
  const LongType kW = region.kernel[1];

  std::vector<LongType> perm4d;
  if (region.channelsFirst) {
    // Target ND4J [iC, mC, kH, kW] -> reshape [iC * mC, kH, kW]
    if (region.weightLayout == 0) perm4d = {2, 3, 0, 1};       // [kH, kW, iC, mC]
    else if (region.weightLayout == 1) perm4d = {1, 0, 2, 3};  // [mC, iC, kH, kW]
    else if (region.weightLayout == 2) perm4d = {3, 0, 1, 2};  // [mC, kH, kW, iC]
    else throw std::runtime_error("ACL depthwise_conv2d: unsupported weightLayout");
  } else {
    // Target ND4J [kH, kW, iC, mC] -> reshape [kH, kW, iC * mC]
    if (region.weightLayout == 0) perm4d = {};                 // already [kH, kW, iC, mC]
    else if (region.weightLayout == 1) perm4d = {2, 3, 1, 0};  // [mC, iC, kH, kW]
    else if (region.weightLayout == 2) perm4d = {1, 2, 3, 0};  // [mC, kH, kW, iC]
    else throw std::runtime_error("ACL depthwise_conv2d: unsupported weightLayout");
  }

  std::vector<LongType> shape3d = region.channelsFirst
                                      ? std::vector<LongType>{iC * mC, kH, kW}
                                      : std::vector<LongType>{kH, kW, iC * mC};

  arm_compute::PadStrideInfo pad(
      static_cast<unsigned int>(region.strides[1]), static_cast<unsigned int>(region.strides[0]),
      static_cast<unsigned int>(region.padsBegin[1]), static_cast<unsigned int>(region.padsEnd[1]),
      static_cast<unsigned int>(region.padsBegin[0]), static_cast<unsigned int>(region.padsEnd[0]),
      arm_compute::DimensionRoundingType::FLOOR);
  arm_compute::Size2D dilation(static_cast<unsigned int>(region.dilations[1]),
                               static_cast<unsigned int>(region.dilations[0]));

  if (aclIsDenseContiguousC(weights)) {
    const size_t wBytes = static_cast<size_t>(weights->lengthOf()) * weights->sizeOfT();
    const uint64_t wHash = aclFastContentHash64(weights->buffer(), wBytes);
    static kernelspec::DelegationArtifactCache<ArmDepthwiseArtifact> cache(64);
    ArmDepthwiseArtifact& artifact =
        cache.getOrBuild(call, aclWeightPtrCacheSuffix(weights), [](ArmDepthwiseArtifact&) {});
    if (!artifact.inner || artifact.inner->weightHash != wHash) {
      auto built = std::make_unique<ArmDepthwiseArtifact::Inner>();
      built->weightHash = wHash;
      NDArray* wSrc = weights;
      if (!perm4d.empty()) {
        NDArray* wView = weights->permute(perm4d, /*copyToNewBuff=*/false, /*resetStrides=*/false);
        built->wOwned = wView->dup('c');
        delete wView;
        wSrc = built->wOwned;
      }
      const bool copyReshape = built->wOwned == nullptr && (weights->ordering() != 'c' || weights->isView());
      built->w3d = wSrc->reshape('c', shape3d, copyReshape);

      built->inTensor.allocator()->init(getArmTensorInfo(*input, dataLayout));
      built->outTensor.allocator()->init(getArmTensorInfo(*output, dataLayout));
      built->wTensor.allocator()->init(getArmTensorInfo(*built->w3d, dataLayout));

      // No bias operand: the arm_conv kernels would seed the accumulator with it (addConvBiasAtStorage).
      built->depthwise.configure(&built->inTensor, &built->wTensor, /*biases=*/nullptr, &built->outTensor, pad,
                                 static_cast<unsigned int>(region.depthMultiplier), arm_compute::ActivationLayerInfo(),
                                 dilation);

      built->inImported = armPrepareCachedTensor(input, built->inTensor);
      built->outImported = armPrepareCachedTensor(output, built->outTensor);
      armStageConvInput(built->w3d, built->wTensor);
      artifact.inner = std::move(built);
    }

    auto& inner = *artifact.inner;
    NDArray* copyIn = nullptr;
    NDArray* copyOut = nullptr;
    armRebindCachedTensor(input, inner.inTensor, inner.inImported, &copyIn);
    armRebindCachedTensor(output, inner.outTensor, inner.outImported, &copyOut);
    if (copyIn) copyToTensor(*copyIn, inner.inTensor);

    syncAclPrimitiveThreads();
    inner.depthwise.run();
    if (copyOut) copyFromTensor(inner.outTensor, *copyOut);
    if (hasBias) addConvBiasAtStorage(bias, output, region.channelsFirst);
    return sd::Status::OK;
  }

  NDArray* wOwned = nullptr;
  NDArray* wSrc = weights;
  if (!perm4d.empty()) {
    NDArray* wView = weights->permute(perm4d, /*copyToNewBuff=*/false, /*resetStrides=*/false);
    wOwned = wView->dup('c');
    delete wView;
    wSrc = wOwned;
  }
  const bool copyReshape = wOwned == nullptr && (weights->ordering() != 'c' || weights->isView());
  NDArray* w3d = wSrc->reshape('c', shape3d, copyReshape);

  Arm_Tensor inTensor, outTensor, wTensor;
  inTensor.allocator()->init(getArmTensorInfo(*input, dataLayout));
  outTensor.allocator()->init(getArmTensorInfo(*output, dataLayout));
  wTensor.allocator()->init(getArmTensorInfo(*w3d, dataLayout));

  arm_compute::NEDepthwiseConvolutionLayer depthwise;
  depthwise.configure(&inTensor, &wTensor, /*biases=*/nullptr, &outTensor, pad,
                      static_cast<unsigned int>(region.depthMultiplier), arm_compute::ActivationLayerInfo(), dilation);

  armStageConvInput(input, inTensor);
  armStageConvInput(w3d, wTensor);
  const bool copyOut = armStageConvOutput(output, outTensor);

  syncAclPrimitiveThreads();
  depthwise.run();
  if (copyOut) copyFromTensor(outTensor, *output);
  delete w3d;
  delete wOwned;
  if (hasBias) addConvBiasAtStorage(bias, output, region.channelsFirst);
  return sd::Status::OK;
}

// ── deconv2d (tiled cached NEGEMM + col2im for 1D NCHW sW>1 + cached NEDeconvolutionLayer) ─
// Keyed by weight identity + (oC, iC, kW, weightLayout) — independent of dynamic iW/oW!
// So HiFi-GAN upsamplers hit 100% of the time across arbitrary dynamic sentence lengths
// with only 1 cache entry per upsampler layer and 1 shared L2-sized thread-local scratch pair.
struct ArmDeconv1dGemmKey {
  const void* weightPtr = nullptr;
  LongType oC = 0;
  LongType iC = 0;
  LongType kW = 0;
  int weightLayout = 0;
  bool operator==(const ArmDeconv1dGemmKey& o) const {
    return weightPtr == o.weightPtr && oC == o.oC && iC == o.iC && kW == o.kW && weightLayout == o.weightLayout;
  }
};

struct ArmDeconv1dGemmKeyHash {
  size_t operator()(const ArmDeconv1dGemmKey& k) const {
    size_t h = reinterpret_cast<uintptr_t>(k.weightPtr);
    h ^= static_cast<size_t>(k.oC) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<size_t>(k.iC) * 0xbf58476d1ce4e5b9ULL;
    h ^= static_cast<size_t>(k.kW) * 0x94d049bb133111ebULL;
    h ^= static_cast<size_t>(k.weightLayout) * 0x517cc1b727220a95ULL;
    return h;
  }
};

struct ArmDeconv1dThreadScratch {
  std::vector<float> xTileBuf;
  std::vector<float> colBuf;
};

ArmDeconv1dThreadScratch& armDeconv1dThreadScratch() {
  static thread_local ArmDeconv1dThreadScratch scratch;
  return scratch;
}

struct ArmDeconv1dGemmEntry {
  uint64_t weightHash = 0;
  bool zeroCopySupported = false;
  LongType tileW = 0;
  std::vector<float> wBuf;
  Arm_Tensor wTensor, xMainTensor, colMainTensor;
  arm_compute::NEGEMM gemmMain;
};

struct ArmDeconvArtifact {
  struct Inner {
    uint64_t weightHash = 0;
    bool hasPermute = false;
    bool inImported = false;
    bool outImported = false;
    Arm_Tensor inTensor, outTensor, wTensor, wPermTensor;
    arm_compute::NEPermute permuter;
    arm_compute::NEDeconvolutionLayer deconv;
  };
  std::unique_ptr<Inner> inner;
};

Status runAclDeconv2DCore(const ResolvedProgramCall& call, NDArray* input, NDArray* weights, NDArray* bias,
                          NDArray* output, const kernelspec::WindowRegion& region) {
  const auto dataLayout = armDataLayoutTag(region.channelsFirst);
  const bool hasBias = bias != nullptr;
  const bool weightsDense = aclIsDenseContiguousC(weights);

  // Fast path: 1D NCHW F32 deconv2d with stride > 1 (HiFi-GAN upsamplers in Piper/Kokoro).
  // ACL's NEDeconvolutionLayer inserts (sW-1) zero columns between every input pixel and runs
  // full NEConvolutionLayer over all zero-stuffed positions (8x memory + 8x wasted FLOPs for sW=8).
  // Direct tiled cached NEGEMM ([oC*kW, iC] @ [iC, tileW]) + parallel col2im eliminates all zero
  // multiply-adds while keeping exact native col2im math and ACL's NEON assembly GEMM.
  const bool canUse1dGemm =
      region.channelsFirst && region.spatial == 2 && input->rankOf() == 4 && output->rankOf() == 4 &&
      weights->rankOf() == 4 && input->sizeAt(2) == 1 && output->sizeAt(2) == 1 && region.kernel[0] == 1 &&
      region.strides[0] == 1 && region.strides[1] > 1 && region.padsBegin[0] == 0 && region.padsEnd[0] == 0 &&
      region.dilations[0] == 1 && region.dilations[1] == 1 && input->dataType() == DataType::FLOAT32 &&
      weights->dataType() == DataType::FLOAT32 && output->dataType() == DataType::FLOAT32 &&
      aclIsDenseContiguousC(input) && weightsDense && aclIsDenseContiguousC(output) &&
      input->buffer() != output->buffer() && region.weightLayout >= 0 && region.weightLayout <= 2;

  if (canUse1dGemm) {
    const LongType bS = input->sizeAt(0);
    const LongType iC = input->sizeAt(1);
    const LongType iW = input->sizeAt(3);
    const LongType oC = output->sizeAt(1);
    const LongType oW = output->sizeAt(3);
    const LongType kW = region.kernel[1];
    const LongType sW = region.strides[1];
    const LongType pW = region.padsBegin[1];
    const LongType colRows = oC * kW;

    const size_t wBytes = static_cast<size_t>(weights->lengthOf()) * weights->sizeOfT();
    const uint64_t wHash = aclFastContentHash64(weights->buffer(), wBytes);
    const ArmDeconv1dGemmKey key{weights->buffer(), oC, iC, kW, region.weightLayout};
    static thread_local std::unordered_map<ArmDeconv1dGemmKey, std::unique_ptr<ArmDeconv1dGemmEntry>,
                                           ArmDeconv1dGemmKeyHash>
        cache1d;
    if (cache1d.size() > 64) cache1d.clear();
    std::unique_ptr<ArmDeconv1dGemmEntry>& entryPtr = cache1d[key];
    if (!entryPtr || entryPtr->weightHash != wHash) {
      auto built = std::make_unique<ArmDeconv1dGemmEntry>();
      built->weightHash = wHash;
      // Weight-amortized tileW (8 MiB cap -> tileW=256 on cori-high colRows=8192) independent
      // of dynamic iW so gemmMain hits 100% across sentences without tiny skinny-N tiles.
      const size_t maxTileColBytes =
          std::min<size_t>(sd::detail::cpuConv1dTileColBytes(), 8ULL * 1024ULL * 1024ULL);
      const size_t colRowBytes = static_cast<size_t>(colRows) * sizeof(float);
      built->tileW = std::max<LongType>(
          1, static_cast<LongType>(maxTileColBytes / std::max<size_t>(1, colRowBytes)));

      built->wTensor.allocator()->init(
          Arm_TensorInfo(armReversedTensorShape({colRows, iC}), 1, getArmType(DataType::FLOAT32)));
      built->xMainTensor.allocator()->init(
          Arm_TensorInfo(armReversedTensorShape({iC, built->tileW}), 1, getArmType(DataType::FLOAT32)));
      built->colMainTensor.allocator()->init(
          Arm_TensorInfo(armReversedTensorShape({colRows, built->tileW}), 1, getArmType(DataType::FLOAT32)));
      arm_compute::GEMMInfo gemmInfo = aclStrictGemmInfo();
      built->gemmMain.configure(&built->wTensor, &built->xMainTensor, nullptr, &built->colMainTensor,
                                /*alpha=*/1.0f, /*beta=*/0.0f, gemmInfo);

      if (!built->wTensor.info()->has_padding() && !built->xMainTensor.info()->has_padding() &&
          !built->colMainTensor.info()->has_padding()) {
        // Pack weights once into [oC * kW, iC].
        built->wBuf.resize(static_cast<size_t>(colRows * iC));
        const auto* wPtr = static_cast<const float*>(weights->buffer());
        if (region.weightLayout == 0) {
          // [1, kW, oC, iC]
          for (LongType oc = 0; oc < oC; ++oc) {
            for (LongType kw = 0; kw < kW; ++kw) {
              std::memcpy(built->wBuf.data() + (oc * kW + kw) * iC, wPtr + (kw * oC + oc) * iC,
                          static_cast<size_t>(iC) * sizeof(float));
            }
          }
        } else if (region.weightLayout == 1) {
          // [iC, oC, 1, kW]
          for (LongType oc = 0; oc < oC; ++oc) {
            for (LongType kw = 0; kw < kW; ++kw) {
              float* dstRow = built->wBuf.data() + (oc * kW + kw) * iC;
              for (LongType ic = 0; ic < iC; ++ic) {
                dstRow[ic] = wPtr[(ic * oC + oc) * kW + kw];
              }
            }
          }
        } else {
          // [iC, 1, kW, oC]
          for (LongType oc = 0; oc < oC; ++oc) {
            for (LongType kw = 0; kw < kW; ++kw) {
              float* dstRow = built->wBuf.data() + (oc * kW + kw) * iC;
              for (LongType ic = 0; ic < iC; ++ic) {
                dstRow[ic] = wPtr[(ic * kW + kw) * oC + oc];
              }
            }
          }
        }
        built->wTensor.allocator()->import_memory(built->wBuf.data());
        built->zeroCopySupported = true;
      }
      entryPtr = std::move(built);
    }

    if (entryPtr->zeroCopySupported) {
      auto& entry = *entryPtr;
      auto& scratch = armDeconv1dThreadScratch();
      const LongType tileW = entry.tileW;
      const LongType maxTw = std::min<LongType>(tileW, iW);
      const size_t needCol = static_cast<size_t>(colRows * maxTw);
      const size_t needX = static_cast<size_t>(iC * maxTw);
      if (scratch.colBuf.size() < needCol) scratch.colBuf.resize(needCol);
      if (scratch.xTileBuf.size() < needX) scratch.xTileBuf.resize(needX);

      const auto* inBase = static_cast<const float*>(input->buffer());
      auto* outBase = static_cast<float*>(output->buffer());
      const LongType inBatchStride = iC * iW;
      const LongType outBatchStride = oC * oW;

      syncAclPrimitiveThreads();
      for (LongType b = 0; b < bS; ++b) {
        const float* inBatch = inBase + b * inBatchStride;
        float* outBatch = outBase + b * outBatchStride;
        std::memset(outBatch, 0, static_cast<size_t>(outBatchStride) * sizeof(float));

        for (LongType iw0 = 0; iw0 < iW; iw0 += tileW) {
          const LongType tw = std::min<LongType>(tileW, iW - iw0);
          float* xPack = scratch.xTileBuf.data();
          const bool directIn = (iw0 == 0 && tw == iW);
          if (!directIn) {
            const size_t copyBytes = static_cast<size_t>(tw) * sizeof(float);
            if (iC * tw >= 32768) {
              auto packFn = PRAGMA_THREADS_FOR {
                for (LongType c = start; c < stop; ++c) {
                  std::memcpy(xPack + c * tw, inBatch + c * iW + iw0, copyBytes);
                }
              };
              samediff::Threads::parallel_for(packFn, 0, iC, 1);
            } else {
              for (LongType c = 0; c < iC; ++c) {
                std::memcpy(xPack + c * tw, inBatch + c * iW + iw0, copyBytes);
              }
            }
          }

          if (tw == tileW) {
            auto* xPtr = directIn ? const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(inBatch))
                                  : reinterpret_cast<uint8_t*>(xPack);
            auto* cPtr = reinterpret_cast<uint8_t*>(scratch.colBuf.data());
            if (!entry.xMainTensor.allocator()->is_allocated() || entry.xMainTensor.buffer() != xPtr) {
              if (entry.xMainTensor.allocator()->is_allocated()) entry.xMainTensor.allocator()->free();
              entry.xMainTensor.allocator()->import_memory(xPtr);
            }
            if (!entry.colMainTensor.allocator()->is_allocated() || entry.colMainTensor.buffer() != cPtr) {
              if (entry.colMainTensor.allocator()->is_allocated()) entry.colMainTensor.allocator()->free();
              entry.colMainTensor.allocator()->import_memory(cPtr);
            }
            entry.gemmMain.run();
          } else {
            // Tail tile (at most one per sentence): reuse already-packed wTensor & shared scratch.
            Arm_Tensor xTail, colTail;
            xTail.allocator()->init(Arm_TensorInfo(armReversedTensorShape({iC, tw}), 1, getArmType(DataType::FLOAT32)));
            colTail.allocator()->init(
                Arm_TensorInfo(armReversedTensorShape({colRows, tw}), 1, getArmType(DataType::FLOAT32)));
            arm_compute::NEGEMM gemmTail;
            gemmTail.configure(&entry.wTensor, &xTail, nullptr, &colTail, /*alpha=*/1.0f, /*beta=*/0.0f,
                               aclStrictGemmInfo());
            auto* xPtr = directIn ? const_cast<void*>(static_cast<const void*>(inBatch)) : static_cast<void*>(xPack);
            if (!xTail.info()->has_padding() && !colTail.info()->has_padding()) {
              xTail.allocator()->import_memory(xPtr);
              colTail.allocator()->import_memory(scratch.colBuf.data());
              gemmTail.run();
            } else {
              // Fallback if ACL requested padding on a tiny tail width: compute directly into scratch.colBuf.
              const float* xSrc = directIn ? inBatch : xPack;
              const float* wSrc = entry.wBuf.data();
              float* cDst = scratch.colBuf.data();
              for (LongType r = 0; r < colRows; ++r) {
                const float* wRow = wSrc + r * iC;
                float* cRow = cDst + r * tw;
                std::memset(cRow, 0, static_cast<size_t>(tw) * sizeof(float));
                for (LongType ic = 0; ic < iC; ++ic) {
                  const float wVal = wRow[ic];
                  const float* xRow = xSrc + ic * tw;
                  for (LongType j = 0; j < tw; ++j) cRow[j] += wVal * xRow[j];
                }
              }
            }
          }

          const float* colPtr = scratch.colBuf.data();
          auto scatter = PRAGMA_THREADS_FOR {
            for (LongType oc = start; oc < stop; ++oc) {
              float* outRow = outBatch + oc * oW;
              const float* colCh = colPtr + oc * kW * tw;
              for (LongType kw = 0; kw < kW; ++kw) {
                const float* colRow = colCh + kw * tw;
                const LongType baseO = kw - pW + iw0 * sW;
                LongType jStart = baseO >= 0 ? 0 : (-baseO + sW - 1) / sW;
                LongType jEnd = (oW - 1 - baseO) < 0 ? 0 : (oW - 1 - baseO) / sW + 1;
                if (jStart < 0) jStart = 0;
                if (jStart > tw) jStart = tw;
                if (jEnd < jStart) jEnd = jStart;
                if (jEnd > tw) jEnd = tw;
                for (LongType j = jStart; j < jEnd; ++j) {
                  outRow[baseO + j * sW] += colRow[j];
                }
              }
            }
          };
          samediff::Threads::parallel_for(scatter, 0, oC, 1);
        }
      }
      if (hasBias) addConvBiasAtStorage(bias, output, region.channelsFirst);
      return sd::Status::OK;
    }
  }

  const std::vector<LongType> weightShape(weights->shapeOf(), weights->shapeOf() + weights->rankOf());
  std::string permError;
  const std::vector<int64_t> nd4jPerm = aclConvWeightNd4jPerm(region, weightShape, /*isDeconv=*/true, permError);
  if (!permError.empty()) throw std::runtime_error("ACL CONVOLUTION (deconv2d) run: " + permError);

  arm_compute::PadStrideInfo pad(
      static_cast<unsigned int>(region.strides[1]), static_cast<unsigned int>(region.strides[0]),
      static_cast<unsigned int>(region.padsBegin[1]), static_cast<unsigned int>(region.padsEnd[1]),
      static_cast<unsigned int>(region.padsBegin[0]), static_cast<unsigned int>(region.padsEnd[0]),
      arm_compute::DimensionRoundingType::FLOOR);

  if (weightsDense) {
    const size_t wBytes = static_cast<size_t>(weights->lengthOf()) * weights->sizeOfT();
    const uint64_t wHash = aclFastContentHash64(weights->buffer(), wBytes);
    static kernelspec::DelegationArtifactCache<ArmDeconvArtifact> cache(32);
    ArmDeconvArtifact& artifact =
        cache.getOrBuild(call, aclWeightPtrCacheSuffix(weights), [](ArmDeconvArtifact&) {});
    if (!artifact.inner || artifact.inner->weightHash != wHash) {
      auto built = std::make_unique<ArmDeconvArtifact::Inner>();
      built->weightHash = wHash;
      built->inTensor.allocator()->init(getArmTensorInfo(*input, dataLayout));
      built->outTensor.allocator()->init(getArmTensorInfo(*output, dataLayout));
      built->wTensor.allocator()->init(getArmTensorInfo(*weights, dataLayout));

      Arm_Tensor* weightOperand = &built->wTensor;
      built->hasPermute = !nd4jPerm.empty();
      if (built->hasPermute) {
        const arm_compute::PermutationVector permVector = armAclPermutationFromNd4j(nd4jPerm);
        Arm_TensorShape permShape;
        permShape.set_num_dimensions(4);
        const auto* wInfoPtr = built->wTensor.info();
        for (int i = 0; i < 4; i++) permShape[i] = wInfoPtr->dimension(permVector[i]);
        for (int i = 4; i < arm_compute::MAX_DIMS; i++) permShape[i] = 1;
        Arm_TensorInfo permInfo(permShape, 1, wInfoPtr->data_type(), dataLayout);
        built->wPermTensor.allocator()->init(permInfo);
        built->permuter.configure(&built->wTensor, &built->wPermTensor, permVector);
        weightOperand = &built->wPermTensor;
      }

      // No bias operand: the upsampled NEConvolutionLayer would hand it to CpuGemm's C (addConvBiasAtStorage).
      // ADR-0184 decision 5: enable_fast_math=false, stated, as the forward convolution states it.
      built->deconv.configure(&built->inTensor, weightOperand, /*bias=*/nullptr, &built->outTensor, pad,
                              /*enable_fast_math=*/false);

      if (built->hasPermute) built->wPermTensor.allocator()->allocate();
      built->inImported = armPrepareCachedTensor(input, built->inTensor);
      built->outImported = armPrepareCachedTensor(output, built->outTensor);
      armStageConvInput(weights, built->wTensor);
      syncAclPrimitiveThreads();
      if (built->hasPermute) built->permuter.run();
      artifact.inner = std::move(built);
    }

    auto& inner = *artifact.inner;
    NDArray* copyIn = nullptr;
    NDArray* copyOut = nullptr;
    armRebindCachedTensor(input, inner.inTensor, inner.inImported, &copyIn);
    armRebindCachedTensor(output, inner.outTensor, inner.outImported, &copyOut);
    if (copyIn) copyToTensor(*copyIn, inner.inTensor);

    syncAclPrimitiveThreads();
    inner.deconv.run();
    if (copyOut) copyFromTensor(inner.outTensor, *copyOut);
    if (hasBias) addConvBiasAtStorage(bias, output, region.channelsFirst);
    return sd::Status::OK;
  }

  Arm_Tensor inTensor, outTensor, wTensor, wPermTensor;
  inTensor.allocator()->init(getArmTensorInfo(*input, dataLayout));
  outTensor.allocator()->init(getArmTensorInfo(*output, dataLayout));
  wTensor.allocator()->init(getArmTensorInfo(*weights, dataLayout));

  Arm_Tensor* weightOperand = &wTensor;
  arm_compute::NEPermute permuter;
  const bool hasPermute = !nd4jPerm.empty();
  if (hasPermute) {
    const arm_compute::PermutationVector permVector = armAclPermutationFromNd4j(nd4jPerm);
    Arm_TensorShape permShape;
    permShape.set_num_dimensions(4);
    const auto* wInfoPtr = wTensor.info();
    for (int i = 0; i < 4; i++) permShape[i] = wInfoPtr->dimension(permVector[i]);
    for (int i = 4; i < arm_compute::MAX_DIMS; i++) permShape[i] = 1;
    Arm_TensorInfo permInfo(permShape, 1, wInfoPtr->data_type(), dataLayout);
    wPermTensor.allocator()->init(permInfo);
    permuter.configure(&wTensor, &wPermTensor, permVector);
    weightOperand = &wPermTensor;
  }

  arm_compute::NEDeconvolutionLayer deconv;
  deconv.configure(&inTensor, weightOperand, /*bias=*/nullptr, &outTensor, pad, /*enable_fast_math=*/false);

  if (hasPermute) wPermTensor.allocator()->allocate();
  armStageConvInput(input, inTensor);
  armStageConvInput(weights, wTensor);
  const bool copyOut = armStageConvOutput(output, outTensor);

  syncAclPrimitiveThreads();
  if (hasPermute) permuter.run();
  deconv.run();
  if (copyOut) copyFromTensor(outTensor, *output);
  if (hasBias) addConvBiasAtStorage(bias, output, region.channelsFirst);
  return sd::Status::OK;
}

}  // namespace

std::string AclConvolutionPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                                const std::vector<NDArray*>& outputs,
                                                DelegationCallState& state) const {
  if (outputs.size() != 1) return "ACL CONVOLUTION/1 needs exactly one result";
  const kernelspec::WindowRegion& region = aclWindowRegion(call, state);
  if (!region.ok()) return region.reason;

  const ConvKind kind = aclKindOfExpansion(region.expansion);
  if (kind == ConvKind::PLAIN && region.spatial == 2) {
    if (inputs.size() != 2 && inputs.size() != 3) return "ACL conv2d needs input+weights, or +bias";
    NDArray* x = inputs[0];
    NDArray* w = inputs[1];
    NDArray* z = outputs[0];
    if (x->isEmpty() || w->isEmpty() || z->isEmpty()) return "ACL CONVOLUTION/1 declines an empty operand";
    std::string operands = armOperandRejection({x, w, z}, AclStorageClass::FLOAT);
    if (operands.empty() && inputs.size() == 3) operands = armOperandRejection({inputs[2]}, AclStorageClass::FLOAT);
    return operands;
  }
  if (kind == ConvKind::DEPTHWISE) {
    if (inputs.size() != 2 && inputs.size() != 3) return "ACL depthwise_conv2d needs input+weights, or +bias";
    if (region.spatial != 2) return "ACL depthwise_conv2d supports spatial rank 2 only";
    // No hand dilation check here: aclOps.cpp's depthwiseTuple sets
    // `.dilation = WindowDilation::UNIT`, so windowRegionMapping already attaches a
    // `unit_dilation == 1` constraint to this row, and resolveProgramRegionMapping
    // (RowDispatch.cpp) rejects the mapping before this capability() ever runs when the
    // call's real geometry has any dilation != 1 -- this function is never reached for
    // a dilated depthwise_conv2d call.
    NDArray* x = inputs[0];
    NDArray* w = inputs[1];
    NDArray* z = outputs[0];
    if (x->isEmpty() || w->isEmpty() || z->isEmpty()) return "ACL CONVOLUTION/1 declines an empty operand";
    std::string operands = armOperandRejection({x, w, z}, AclStorageClass::FLOAT);
    if (operands.empty() && inputs.size() == 3) operands = armOperandRejection({inputs[2]}, AclStorageClass::FLOAT);
    return operands;
  }
  if (kind == ConvKind::PLAIN && region.spatial == 1) {
    if (inputs.size() != 2 && inputs.size() != 3) return "ACL conv1d needs input+weights, or +bias";
    NDArray* x = inputs[0];
    NDArray* w = inputs[1];
    NDArray* z = outputs[0];
    if (x->rankOf() != 3 || z->rankOf() != 3) return "ACL conv1d needs rank-3 input/output (conv1d.cpp's own check)";
    if (x->isEmpty() || w->isEmpty() || z->isEmpty()) return "ACL CONVOLUTION/1 declines an empty operand";
    // conv1d.cpp's own PLATFORM_CHECK never verified bias's dtype either --
    // ported exactly, not fixed, per the "lift verbatim" rule.
    return armOperandRejection({x, w, z}, AclStorageClass::FLOAT);
  }
  if (kind == ConvKind::DECONV) {
    if (inputs.size() != 2 && inputs.size() != 3) return "ACL deconv2d needs input+weights, or +bias";
    if (region.spatial != 2) return "ACL deconv2d supports spatial rank 2 only";
    // No hand dilation check here: aclOps.cpp's deconvTuple sets
    // `.dilation = WindowDilation::UNIT`, so windowRegionMapping already attaches a
    // `unit_dilation == 1` constraint to this row, and resolveProgramRegionMapping
    // (RowDispatch.cpp) rejects the mapping before this capability() ever runs when the
    // call's real geometry has any dilation != 1 -- this function is never reached for
    // a dilated deconv2d call.
    NDArray* x = inputs[0];
    NDArray* w = inputs[1];
    NDArray* z = outputs[0];
    if (x->rankOf() != 4 || w->rankOf() != 4)
      return "ACL deconv2d needs rank-4 input/weights (deconv2d.cpp's own REQUIRE_TRUE)";
    if (x->isEmpty() || w->isEmpty() || z->isEmpty()) return "ACL CONVOLUTION/1 declines an empty operand";
    std::string operands = armOperandRejection({x, w, z}, AclStorageClass::FLOAT);
    if (operands.empty() && inputs.size() == 3) operands = armOperandRejection({inputs[2]}, AclStorageClass::FLOAT);
    return operands;
  }
  return "ACL CONVOLUTION/1 has no executor for this entry";
}

Status AclConvolutionPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                    const std::vector<NDArray*>& outputs, DelegationCallState& state) {
  const kernelspec::WindowRegion& region = aclWindowRegion(call, state);
  NDArray* output = outputs[0];
  NDArray* bias = inputs.size() == 3 ? inputs[2] : nullptr;
  const ConvKind kind = aclKindOfExpansion(region.expansion);

  if (kind == ConvKind::PLAIN && region.spatial == 2)
    return runAclConv2DCore(call, inputs[0], inputs[1], bias, output, region);
  if (kind == ConvKind::DEPTHWISE) return runAclDepthwiseConv2DCore(call, inputs[0], inputs[1], bias, output, region);
  if (kind == ConvKind::PLAIN && region.spatial == 1) {
    // conv1d.cpp's own 1x1-height trick: a synthetic height=1 axis so the
    // SAME NEConvolutionLayer core this file already wrote for conv2d runs
    // unchanged; the real spatial dim (iW) occupies the synthetic tensor's
    // width axis, matching conv1d.cpp's own reshape exactly.
    NDArray* input = inputs[0];
    NDArray* weights = inputs[1];
    const bool isNCW = region.channelsFirst;
    const sd::LongType bS = input->sizeAt(0);
    const sd::LongType iC = isNCW ? input->sizeAt(1) : input->sizeAt(2);
    const sd::LongType iW = isNCW ? input->sizeAt(2) : input->sizeAt(1);
    const sd::LongType oC = isNCW ? output->sizeAt(1) : output->sizeAt(2);
    const sd::LongType oW = isNCW ? output->sizeAt(2) : output->sizeAt(1);
    std::vector<sd::LongType> inputShape =
        isNCW ? std::vector<sd::LongType>{bS, iC, 1, iW} : std::vector<sd::LongType>{bS, 1, iW, iC};
    std::vector<sd::LongType> outputShape =
        isNCW ? std::vector<sd::LongType>{bS, oC, 1, oW} : std::vector<sd::LongType>{bS, 1, oW, oC};
    // The synthetic kH=1 axis must land at the slot region.weightLayout's own wFormat
    // convention puts the kernel dims at (ConvolutionUtils::expectWeightsShape, the same
    // helper conv1d.cpp's forward/backward reshapes use) -- for weightLayout 1/2 the channel
    // slots lead the weights shape, so blindly prepending 1 relabels oC/iC as kH/kW once
    // windowWeights()/runAclConv2DCore below reads region2D.weightLayout back out against this
    // shape, which configures NEConvolutionLayer against the wrong axes (and, when oC > kW,
    // reads past this tensor's real extent, the "execution failed" ACL throw this replaces).
    std::vector<sd::LongType> weightsShape = ConvolutionUtils::expectWeightsShape(
        region.weightLayout, 1, region.kernel[0], iC, oC);
    // reshape() (the `&`-qualified overload, since input/weights/output are
    // already NDArray*) returns an owning NDArray*, never freed here -- the
    // SAME lifetime convention conv1d.cpp's own hand code already relied on
    // (it never deletes input4D/output4D/weights4D either).
    NDArray* input4D = input->reshape(input->ordering(), inputShape, /*copyToNewBuff=*/false);
    NDArray* output4D = output->reshape(output->ordering(), outputShape, /*copyToNewBuff=*/false);
    NDArray* weights4D = weights->reshape(weights->ordering(), weightsShape, /*copyToNewBuff=*/false);
    kernelspec::WindowRegion region2D = region;
    region2D.spatial = 2;
    region2D.kernel = {1, region.kernel[0]};
    region2D.strides = {1, region.strides[0]};
    region2D.dilations = {1, region.dilations[0]};
    region2D.padsBegin = {0, region.padsBegin[0]};
    region2D.padsEnd = {0, region.padsEnd[0]};
    const Status status = runAclConv2DCore(call, input4D, weights4D, bias, output4D, region2D);
    delete input4D;
    delete output4D;
    delete weights4D;
    return status;
  }
  if (kind == ConvKind::DECONV) return runAclDeconv2DCore(call, inputs[0], inputs[1], bias, output, region);
  throw std::runtime_error("ACL CONVOLUTION run: unmapped entry " + call.entry);
}

// ════════════════════════════════════════════════════════════════════════════
// AclGemmPrimitive -- CONTRACT/1 + CONTRACT_EPILOGUE/1 (matmul, matmul+bias,
// matmul+activation, matmul+bias+activation). The plain body is lifted verbatim
// from matmul.cpp (alpha = 1, beta = 0, no C operand), and NEGEMM ALWAYS runs that
// way: a CONTRACT_EPILOGUE/1 row's bias is NOT NEGEMM's C operand. arm_gemm adds a
// C/bias operand on the FIRST K pass only (ACL v25.04 arm_gemm/gemm_interleaved.hpp
// :896-962, gemm_hybrid_indirect.hpp:459-530: bias when k0 == 0, accumulate after),
// so under K blocking the bias would be summed into the partial accumulator, not
// added to the finished product as native's matmul + bias does. The bias is added
// after the contraction, at storage, by native's own row-vector add
// (addBiasAtStorage). The activation is NOT fused into GEMMInfo either: it runs
// after the bias, in place on z, through aclActivationFixup (the native fix-up),
// because a fused activation loses the pre-activation value the fix-up needs.
// ════════════════════════════════════════════════════════════════════════════
// The post-GEMM ActivationLayerInfo stores f32 bounds and alpha, the float the
// f32-storage native compare uses too. RELU/CLAMP/LEAKY_RELU edges (NaN, +/-0,
// subnormal) are recomputed natively by aclActivationFixup. TANH/SIGMOID (NEON
// approximations): delegated to ACL NEON by user ruling 2026-11-25. Accuracy is
// UNTESTED on the dev host (no ARM runner) and no NEON evaluator bound is declared
// in TranscendentalUlpBounds.h.

const kernelspec::EpilogueConsumerProfile& armGemmEpilogueProfile() {
  static const kernelspec::EpilogueConsumerProfile profile = [] {
    kernelspec::EpilogueConsumerProfile p;
    p.consumer = "ACL NEGEMM";
    p.bias = true;
    // The activation is NOT fused into NEGEMM: it runs after the GEMM, in place on z,
    // through aclActivationFixup. RELU and CLAMP (LU_BOUNDED_RELU over the activation's
    // own bounds, the SAME call elementwiseRegionMapping's "acl_activation_relu"/
    // "acl_activation_clamp" entries make) and LEAKY_RELU: their NaN, +/-0 and subnormal
    // edges are recomputed natively by the fix-up. TANH and SIGMOID (LOGISTIC, NEON
    // approximation): delegated to ACL NEON by user ruling 2026-11-25. Accuracy is
    // UNTESTED on the dev host (no ARM runner) and no NEON evaluator bound is declared in
    // TranscendentalUlpBounds.h. The bias is applied at storage after the contraction (see
    // addBiasAtStorage). The admission set is unchanged (aclGemmFusibleActivationMask());
    // only the execution changed.
    // This profile is the CONTRACT_EPILOGUE/1 rows' OWN-region admission (DelegatedOp::epilogue,
    // checked by regionEpilogueRejection against the epilogue the call itself decodes). It is not
    // a DSP FusionPass offer consumer: only the native matmul helpers (cuBLASLt, Vulkan) call
    // claimEpilogue (MatmulEpilogueBinding.h), and a delegated op is one vendor call (ADR-0184).
    // No matmul row's own epilogue carries an activation today, so the activation branch below
    // has no producer yet. It is kept exact (RELU = CLAMP(cutoff, +inf), native fix-up) for the
    // first row that does.
    // Reads off kAclActivationTable (armcomputeUtils.h).
    p.activations = aclGemmFusibleActivationMask();
    p.appliesAfterLinear = false;
    p.storage = aclStorage(AclStorageClass::FLOAT);
    p.clampPick.primitive = "ACL LU_BOUNDED_RELU (NEON FMAX/FMIN)";
    p.clampPick.nan = kernelspec::VendorPickRule::PROPAGATES_NAN;
    p.clampPick.tie = kernelspec::VendorPickRule::UNSPECIFIED;
    p.clampNan = kernelspec::EpilogueClampNaN::ELEMENT;
    return p;
  }();
  return profile;
}

std::string AclGemmPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                         const std::vector<NDArray*>& outputs) const {
  if (inputs.size() < 2 || inputs.size() > 3 || outputs.size() != 1)
    return "ACL CONTRACT/1 needs two (or three, with a fused bias) inputs and one output";
  NDArray* x = inputs[0];
  NDArray* y = inputs[1];
  NDArray* z = outputs[0];
  // An empty result has no element for NEGEMM or its epilogue to write. A non-empty result over an
  // empty operand (a zero-length contraction) is the all-zero product plus the epilogue, which no
  // NEGEMM configuration produces.
  if (x->isEmpty() || y->isEmpty())
    return z->isEmpty() ? "" : "ACL GEMM has no zero-length contraction form (an empty operand, a non-empty result)";
  if (x->rankOf() != 2 || y->rankOf() != 2)
    return "ARM Compute NEGEMM currently supports only 2D matrix multiplication";
  // The epilogue rows register with transposes (aclGemmEpilogueRows): the operands arrive as stored and
  // the "transpose" attribute says which is transposed. NEGEMM runs only the untransposed form; a
  // transposed right operand with exactly a bias epilogue is NEFullyConnectedLayer with
  // transpose_weights, the deleted xw_plus_b.cpp's own call (runFullyConnected). A transposed left
  // operand, or a transposed right one with an activation member, stays native.
  const auto& transpose = callInts(call, "transpose");
  const bool transposeA = transpose.size() > 0 && transpose[0] != 0;
  const bool transposeB = transpose.size() > 1 && transpose[1] != 0;
  if (transposeA) return "ACL GEMM runs no transposed left operand";
  if (transposeB) {
    EpilogueDescriptor epilogue;
    if (!decodeContractEpilogue(call, epilogue) || !epilogue.bias || epilogue.activation != EpilogueActivation::NONE)
      return "ACL runs a transposed right operand only as NEFullyConnectedLayer with exactly a bias epilogue";
    if (inputs.size() != 3 || inputs[2] == nullptr) return "the bias epilogue binds no bias operand";
    NDArray* bias = inputs[2];
    if (bias->rankOf() != 1 || bias->lengthOf() != z->sizeAt(1))
      return "NEFullyConnectedLayer takes a [N] bias vector";
    return armOperandRejection({x, y, bias, z}, AclStorageClass::FLOAT);
  }
  EpilogueDescriptor gemmEpilogue;
  if (decodeContractEpilogue(call, gemmEpilogue) && gemmEpilogue.activation != EpilogueActivation::NONE &&
      !kernelspec::packedOperandsDisjointOrIdentical(z, z))
    return "ACL GEMM's in-place activation fix-up needs a packed result";
  return armOperandRejection({x, y, z}, AclStorageClass::FLOAT);
}

namespace {
struct ArmGemmArtifact {
  Arm_Tensor xTensor, yTensor, zTensor;
  bool xImported = false, yImported = false, zImported = false;
  bool hasBias = false;
  arm_compute::NEGEMM gemm;
};
}  // namespace

Status AclGemmPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                             const std::vector<NDArray*>& outputs) {
  // regionEpilogueRejection admitted every member of the region's own epilogue at capability time.
  const kernelspec::DelegatedEpilogue epilogue = kernelspec::regionEpilogue(call, inputs);
  int applied = 0;
  const Status status = runGemm(call, inputs[0], inputs[1], outputs[0], epilogue, applied);
  kernelspec::requireRegionEpilogueApplied(*this, epilogue, applied);
  return status;
}

namespace {
// Native's bias add, at storage, after the FULL contraction: xw_plus_b.cpp:155-166's own call
// (addiRowVector over the [1, N] row view of a [N] bias). Neither NEGEMM nor NEFullyConnectedLayer is
// handed the bias: arm_gemm adds a C/bias operand on the first K pass only (ACL v25.04
// arm_gemm/gemm_interleaved.hpp:896-962 "Only do bias on the first pass", gemm_hybrid_indirect.hpp
// :459-530), so under K blocking it computes ((acc_k0 + b) + acc_k1) + ..., not native's
// round(x * w) + b. CpuFullyConnected hands its bias to that same CpuGemm C operand.
void addBiasAtStorage(NDArray* bias, NDArray* z) {
  if (bias->rankOf() == 1) {
    // A view, not a copy: the bias is only read.
    std::vector<sd::LongType> rowShape = {1, bias->lengthOf()};
    NDArray* row = bias->reshape('c', rowShape, false);
    z->addiRowVector(row);
    delete row;
  } else {
    z->addiRowVector(bias);
  }
}

struct ArmFullyConnectedArtifact {
  struct Inner {
    uint64_t weightHash = 0;
    bool xImported = false;
    bool zImported = false;
    Arm_Tensor xTensor, wTensor, zTensor;
    arm_compute::NEFullyConnectedLayer fc;
  };
  std::unique_ptr<Inner> inner;
};

// x [M, K] times a transposed right operand stored [N, K]: NEFullyConnectedLayer with transpose_weights,
// lifted from the deleted xw_plus_b.cpp's PLATFORM_IMPL(xw_plus_b, ENGINE_ARM), configured WITHOUT its
// bias (the caller adds it at storage, addBiasAtStorage). The [N, K] weights are ACL shape (K, N), the
// FC default layout, which the layer transposes itself.
void runFullyConnected(const ResolvedProgramCall& call, NDArray* x, NDArray* w, NDArray* z) {
  if (aclIsDenseContiguousC(w)) {
    const size_t wBytes = static_cast<size_t>(w->lengthOf()) * w->sizeOfT();
    const uint64_t wHash = aclFastContentHash64(w->buffer(), wBytes);
    static kernelspec::DelegationArtifactCache<ArmFullyConnectedArtifact> cache(128);
    ArmFullyConnectedArtifact& artifact =
        cache.getOrBuild(call, aclWeightPtrCacheSuffix(w), [](ArmFullyConnectedArtifact&) {});
    if (!artifact.inner || artifact.inner->weightHash != wHash) {
      auto built = std::make_unique<ArmFullyConnectedArtifact::Inner>();
      built->weightHash = wHash;
      built->xTensor.allocator()->init(getArmTensorInfo(*x, Arm_DataLayout::UNKNOWN));
      built->wTensor.allocator()->init(getArmTensorInfo(*w, Arm_DataLayout::UNKNOWN));
      built->zTensor.allocator()->init(getArmTensorInfo(*z, Arm_DataLayout::UNKNOWN));

      // enable_fast_math=false stated, not defaulted (ADR-0184 decision 5's
      // numerics list: the ACL translation sets fast_math=false); the field's
      // default is already false, stating it keeps the strictness under edit.
      arm_compute::FullyConnectedLayerInfo fcInfo;
      fcInfo.transpose_weights = true;
      fcInfo.enable_fast_math = false;
      built->fc.configure(&built->xTensor, &built->wTensor, /*biases=*/nullptr, &built->zTensor, fcInfo);

      built->xImported = armPrepareCachedTensor(x, built->xTensor);
      built->zImported = armPrepareCachedTensor(z, built->zTensor);
      if (!w->hasPaddedBuffer() && !built->wTensor.info()->has_padding()) {
        built->wTensor.allocator()->import_memory(w->buffer());
      } else {
        built->wTensor.allocator()->allocate();
        copyToTensor(*w, built->wTensor);
      }
      artifact.inner = std::move(built);
    }

    auto& inner = *artifact.inner;
    NDArray* copyX = nullptr;
    NDArray* copyZ = nullptr;
    armRebindCachedTensor(x, inner.xTensor, inner.xImported, &copyX);
    armRebindCachedTensor(z, inner.zTensor, inner.zImported, &copyZ);
    if (copyX) copyToTensor(*copyX, inner.xTensor);

    syncAclPrimitiveThreads();
    inner.fc.run();
    if (copyZ) copyFromTensor(inner.zTensor, *copyZ);
    return;
  }

  auto xInfo = getArmTensorInfo(*x, Arm_DataLayout::UNKNOWN);
  auto wInfo = getArmTensorInfo(*w, Arm_DataLayout::UNKNOWN);
  auto zInfo = getArmTensorInfo(*z, Arm_DataLayout::UNKNOWN);

  Arm_Tensor xTensor, wTensor, zTensor;
  xTensor.allocator()->init(xInfo);
  wTensor.allocator()->init(wInfo);
  zTensor.allocator()->init(zInfo);

  arm_compute::NEFullyConnectedLayer fc;
  // enable_fast_math=false stated, not defaulted (ADR-0184 decision 5's
  // numerics list: the ACL translation sets fast_math=false); the field's
  // default is already false, stating it keeps the strictness under edit.
  arm_compute::FullyConnectedLayerInfo fcInfo;
  fcInfo.transpose_weights = true;
  fcInfo.enable_fast_math = false;
  fc.configure(&xTensor, &wTensor, /*biases=*/nullptr, &zTensor, fcInfo);

  const auto bind = [](NDArray* array, Arm_Tensor& tensor) {
    if (!array->hasPaddedBuffer() && !tensor.info()->has_padding()) {
      tensor.allocator()->import_memory(array->buffer());
    } else {
      tensor.allocator()->allocate();
      copyToTensor(*array, tensor);
    }
  };
  bind(x, xTensor);
  bind(w, wTensor);

  bool copyOutput = false;
  if (!z->hasPaddedBuffer() && !zTensor.info()->has_padding()) {
    zTensor.allocator()->import_memory(z->buffer());
  } else {
    zTensor.allocator()->allocate();
    copyOutput = true;
  }

  syncAclPrimitiveThreads();
  fc.run();
  if (copyOutput) copyFromTensor(zTensor, *z);
}
}  // namespace

Status AclGemmPrimitive::runGemm(const ResolvedProgramCall& call, NDArray* x, NDArray* y, NDArray* z,
                                 const kernelspec::DelegatedEpilogue& epilogue, int& applied) {
  applied = 0;
  // capability() admitted an empty operand only with an empty result: there is no element for NEGEMM
  // or the epilogue to write.
  if (x->isEmpty() || y->isEmpty()) {
    applied = epilogue.members;
    return sd::Status::OK;
  }

  // A transposed right operand: capability() admitted it only with exactly a bias epilogue.
  const auto& transpose = callInts(call, "transpose");
  if (transpose.size() > 1 && transpose[1] != 0) {
    if (epilogue.bias == nullptr)
      throw std::runtime_error("ACL GEMM: a transposed right operand was admitted without its bias epilogue");
    runFullyConnected(call, x, y, z);
    addBiasAtStorage(epilogue.bias, z);
    applied = epilogue.members;
    return sd::Status::OK;
  }

  const bool hasBias = epilogue.bias != nullptr;
  const bool hasActivation = epilogue.applied.activation != EpilogueActivation::NONE;

  // The cached NEGEMM is the plain product (no C operand, no fused activation),
  // so it does not depend on the epilogue at all. The bias VALUES are read from
  // epilogue.bias (API operand 2) on every call by addBiasAtStorage, never cached.
  static kernelspec::DelegationArtifactCache<ArmGemmArtifact> cache;
  ArmGemmArtifact& artifact = cache.getOrBuild(call, [&](ArmGemmArtifact& built) {
    built.xTensor.allocator()->init(getArmTensorInfo(*x, Arm_DataLayout::UNKNOWN));
    built.yTensor.allocator()->init(getArmTensorInfo(*y, Arm_DataLayout::UNKNOWN));
    auto zInfo = getArmTensorInfo(*z, Arm_DataLayout::UNKNOWN);
    built.zTensor.allocator()->init(zInfo);
    built.hasBias = hasBias;

    arm_compute::GEMMInfo gemmInfo = aclStrictGemmInfo();
    // No C operand: the bias is added after the contraction (addBiasAtStorage).
    built.gemm.configure(&built.xTensor, &built.yTensor, nullptr, &built.zTensor,
                         /*alpha=*/1.0f, /*beta=*/0.0f, gemmInfo);
    built.xImported = armPrepareCachedTensor(x, built.xTensor);
    built.yImported = armPrepareCachedTensor(y, built.yTensor);
    built.zImported = armPrepareCachedTensor(z, built.zTensor);
  });

  NDArray* copyX = nullptr;
  NDArray* copyY = nullptr;
  NDArray* copyZ = nullptr;
  armRebindCachedTensor(x, artifact.xTensor, artifact.xImported, &copyX);
  armRebindCachedTensor(y, artifact.yTensor, artifact.yImported, &copyY);
  armRebindCachedTensor(z, artifact.zTensor, artifact.zImported, &copyZ);
  if (copyX) copyToTensor(*copyX, artifact.xTensor);
  if (copyY) copyToTensor(*copyY, artifact.yTensor);

  syncAclPrimitiveThreads();
  artifact.gemm.run();
  if (copyZ) copyFromTensor(artifact.zTensor, *copyZ);

  // Native order: the finished product, then + bias at storage, then the activation.
  if (hasBias) addBiasAtStorage(epilogue.bias, z);

  if (hasActivation) {
    // The activation runs AFTER the GEMM, in place on z, with the native fix-up: a fused activation
    // would lose the pre-activation value the fix-up needs.
    const EpilogueDescriptor& offered = epilogue.applied;
    arm_compute::ActivationLayerInfo info;
    switch (offered.activation) {
      case EpilogueActivation::RELU:
        // RELU is max(x, cutoff) = CLAMP(cutoff, +inf): its descriptor carries no upper bound (clampHigh stays
        // 0.0, EpilogueDescriptor.h), which would run LU_BOUNDED_RELU(a=0, b=0) = 0 for every element.
        info = armActivationLayerInfo(ArmActivation::CLAMP, static_cast<float>(offered.clampLow),
                                      std::numeric_limits<float>::infinity());
        break;
      case EpilogueActivation::CLAMP:
        info = armActivationLayerInfo(ArmActivation::CLAMP, static_cast<float>(offered.clampLow),
                                      static_cast<float>(offered.clampHigh));
        break;
      case EpilogueActivation::LEAKY_RELU:
        info = armActivationLayerInfo(ArmActivation::LEAKY_RELU, static_cast<float>(offered.activationAlpha));
        break;
      case EpilogueActivation::TANH:
        info = armActivationLayerInfo(ArmActivation::TANH);
        break;
      case EpilogueActivation::SIGMOID:
        info = armActivationLayerInfo(ArmActivation::LOGISTIC);
        break;
      default:
        throw std::runtime_error("ACL GEMM: the region's epilogue activation has no ACL activation layer");
    }
    aclActivationFixup<float>(offered, *z, *z,
                              [&]() { runArmUnaryFunction<arm_compute::NEActivationLayer>(call, z, z, info); });
  }

  // Every member of the region's epilogue admitted centrally against armGemmEpilogueProfile() is applied:
  // the bias is added at storage after the contraction (addBiasAtStorage), and the activation is applied
  // after it, in place on z, through aclActivationFixup. Nothing is admitted and then dropped.
  applied = epilogue.members;
  return sd::Status::OK;
}

// ════════════════════════════════════════════════════════════════════════════
// AclFillPrimitive -- FILL/1. Lifted verbatim from fill.cpp's own NEFill call;
// the fill value comes from FILL/1's own "value" real attribute instead of
// fill.cpp's eager-only describeEagerLayoutContract redecoding.
// ════════════════════════════════════════════════════════════════════════════
std::string AclFillPrimitive::capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                         const std::vector<NDArray*>& outputs) const {
  if (outputs.size() != 1) return "ACL FILL/1 needs exactly one result";
  const auto* value = callAttribute(call, "value");
  if (value == nullptr || value->reals.size() != 1) return "the central FILL/1 region is incomplete";
  return armOperandRejection({outputs[0]}, AclStorageClass::FLOAT);
}

namespace {
struct ArmFillArtifact {
  Arm_Tensor outTensor;
  bool outImported = false;
  arm_compute::NEFill fill;
};
}  // namespace

Status AclFillPrimitive::run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                             const std::vector<NDArray*>& outputs) {
  NDArray* output = outputs[0];
  const auto* value = callAttribute(call, "value");
  if (value == nullptr || value->reals.size() != 1) throw std::runtime_error("ACL FILL run: missing value attribute");
  const float fillValue = static_cast<float>(value->reals[0]);

  // `value` is itself part of the fingerprint (a resolved call attribute), so
  // the configured NEFill -- which bakes the fill value in at configure()
  // time -- is valid for every later call sharing this fingerprint.
  static kernelspec::DelegationArtifactCache<ArmFillArtifact> cache;
  ArmFillArtifact& artifact = cache.getOrBuild(call, [&](ArmFillArtifact& built) {
    built.outTensor.allocator()->init(getArmTensorInfo(*output, Arm_DataLayout::UNKNOWN));
    built.fill.configure(&built.outTensor, arm_compute::PixelValue(fillValue));
    built.outImported = armPrepareCachedTensor(output, built.outTensor);
  });

  NDArray* copyOut = nullptr;
  armRebindCachedTensor(output, artifact.outTensor, artifact.outImported, &copyOut);
  artifact.fill.run();
  if (copyOut) copyFromTensor(artifact.outTensor, *copyOut);
  return sd::Status::OK;
}

// ════════════════════════════════════════════════════════════════════════════
// Shared adapter factory (process-lifetime singletons).
// ════════════════════════════════════════════════════════════════════════════
const kernelspec::OperandAdapter* aclRepresentable(DataType storage) {
  struct Entry {
    DataType type;
    std::unique_ptr<AclRepresentableAdapter> adapter;
  };
  static const std::vector<Entry> entries = [] {
    std::vector<Entry> built;
    for (DataType type : aclStorageUnion({AclStorageClass::FLOAT, AclStorageClass::BOOLEAN, AclStorageClass::INTEGER,
                                          AclStorageClass::MOVEMENT}))
      built.push_back({type, std::unique_ptr<AclRepresentableAdapter>(new AclRepresentableAdapter({type}))});
    return built;
  }();
  for (const Entry& entry : entries)
    if (entry.type == storage) return entry.adapter.get();
  THROW_EXCEPTION("aclRepresentable: the storage type is in no AclStorageClass");
  return nullptr;
}

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd
