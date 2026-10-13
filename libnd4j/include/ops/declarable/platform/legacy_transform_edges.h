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
// Edge fix-up shared by the typed legacy transform helpers (PLATFORM_TRANSFORM_*) of the
// host vendor engines (oneDNN, ARM Compute, Accelerate, MLIR), and by custom-op helpers that
// prove the same operand preconditions in their CHECK (fixupOperandsUsable below).
//
// A vendor elementwise kernel (oneDNN eltwise, ACL NEExpLayer, vForce vvexpf, MLIR math.exp)
// agrees with the native simdOps functor to vendor-ulp accuracy on the bulk of the domain, but
// not at the edges the native op defines explicitly:
//   - sd_exp clamps its argument to [-88, 88]; vendors overflow to +inf, flush to 0, or map NaN
//     to a finite value (oneDNN 3.8.1 exp maps NaN to ~FLT_MAX).
//   - p_log maps 0 to log(SD_EPSILON); vendors return -inf, and oneDNN is wrong for subnormals.
//   - sigmoid-based ops inherit the sd_exp clamp in their negative tail.
//   - sd_expm1 / sd_log1p are the TRUE expm1 / log1p (expm1 clamped to [-88, 88]; log1p(-1) is
//     log(SD_EPSILON)), relative-accurate at tiny |x|, and so are everything built on them:
//     ELU / SELU (alpha * sd_expm1), softplus (max(0,x) + sd_log1p(sd_exp(-|x|))), mish (via
//     softplus) and LogSigmoid (-sd_log1p(sd_exp(-x))). A vendor without expm1/log1p (exp - 1,
//     log(1 + x), oneDNN soft_relu's n ln2 + ln(2^-n + e^r)) cancels near the small results, so
//     those helpers derive a trusted domain against the true function and recompute the rest.
// Instead of a host prescan that decides between vendor and native for the WHOLE array (which
// costs a full pass and then loses the vendor kernel for every array holding one edge value),
// the native functor recomputes exactly the elements outside the vendor's trusted domain. Every
// predicate is written so that NaN fails it (comparisons with NaN are false), so NaN is always
// recomputed natively.
//
// Two drivers. fusedBlocks/fusedUnary (vendor kernels callable on any sub-range, e.g. vForce)
// run the vendor kernel and the fix-up block by block on the native transform's thread count,
// so the fix-up re-reads cache-resident data and adds no pass over memory. fixupEdges is a
// separate parallel pass for vendor kernels that must see the whole array in one call (oneDNN
// primitives, ACL functions, MLIR JIT); a legacy helper preempts native whenever its CHECK
// passes, so those helpers carry that extra read in their perf budget (their CHECK thresholds
// and PlatformLegacyHelperPerfTests).
//
// Preconditions (guaranteed by OpRegistrator::tryInvokeHelperLegacy admission, the only
// caller of typed legacy helpers): x and z are packed (ews 1), same order, same shape, same
// float dtype, and do not overlap -- so the input still holds the original values after the
// vendor kernel wrote z, and linear index i addresses the same element in both.
//
#ifndef SD_PLATFORM_LEGACY_TRANSFORM_EDGES_H
#define SD_PLATFORM_LEGACY_TRANSFORM_EDGES_H

#include <array/NDArray.h>
#include <execution/Threads.h>
#include <ops/declarable/PlatformHelperLegacy.h>
#include <ops/ops.h>

#include <cmath>
#include <limits>

namespace sd {
namespace ops {
namespace platforms {
namespace legacyedges {

// [FLT_MIN, FLT_MAX] (resp. double): normal, positive, finite. Domain of log / rsqrt / sqrt
// where every vendor kernel matches libm to vendor-ulp accuracy.
template <typename T>
SD_INLINE bool normalPositive(T v) {
  return v >= std::numeric_limits<T>::min() && v <= std::numeric_limits<T>::max();
}

// Zero or normal and finite: excludes subnormals (vendor JIT/NEON/Metal paths may flush them)
// and +-inf.
template <typename T>
SD_INLINE bool zeroOrNormalFinite(T v) {
  const T a = v < T(0) ? -v : v;
  return v == T(0) || (a >= std::numeric_limits<T>::min() && a <= std::numeric_limits<T>::max());
}

// Strictly inside sd_exp's clamp [-88, 88] with margin, where no vendor exp overflows,
// underflows to zero, or flushes: the vendor exp equals expf/exp to vendor-ulp accuracy.
template <typename T>
SD_INLINE bool expTrusted(T v) {
  return v > T(-87) && v < T(88);
}

// x * sigmoid(scale * x) (swish, sigmoid-form gelu): the native sigmoid is
// 1 / (1 + sd_exp(-scale*x)), whose clamp bites once -scale*x >= 88. lowerBound = -87 / scale.
// (LogSigmoid is not a sigmoid composition natively -- it is -sd_log1p(sd_exp(-x)) -- and derives
// its own domain, see mkldnn/logsigmoid.cpp.)
template <typename T>
SD_INLINE bool sigmoidTailTrusted(T v, T lowerBound) {
  return v > lowerBound && zeroOrNormalFinite(v);
}

// Custom-op helpers (PLATFORM_IMPL / PLATFORM_CHECK) get none of the legacy admission guarantees
// listed above, so a custom-op helper that runs fixupEdges after a whole-array vendor kernel must
// prove them in its CHECK: same dtype, same shape and order, both packed (linear index i is the
// same element of x and z), and no overlap (x still holds the inputs after the vendor wrote z).
// In-place and aliased calls then fail the CHECK and run native.
inline bool fixupOperandsUsable(NDArray* x, NDArray* z) {
  return x->dataType() == z->dataType() && x->isSameShape(z) && x->ordering() == z->ordering() &&
         isPackedLegacyShape(x->shapeInfo()) && isPackedLegacyShape(z->shapeInfo()) &&
         !legacyBuffersOverlap(x->buffer(), z->buffer(), static_cast<LongType>(x->lengthOf() * x->sizeOfT()));
}

// Same as fixupOperandsUsable, but the exact alias x == z (same buffer, same packed layout) is
// also admitted: for drivers that read x[i] and write z[i] in the same iteration and never read
// x[i] again afterwards, so in-place calls keep the vendor path.
inline bool elementwiseOperandsUsable(NDArray* x, NDArray* z) {
  return x->dataType() == z->dataType() && x->isSameShape(z) && x->ordering() == z->ordering() &&
         isPackedLegacyShape(x->shapeInfo()) && isPackedLegacyShape(z->shapeInfo()) &&
         (x->buffer() == z->buffer() ||
          !legacyBuffersOverlap(x->buffer(), z->buffer(), static_cast<LongType>(x->lengthOf() * x->sizeOfT())));
}

// Recompute with the native functor every element the vendor kernel is not trusted on.
// Parallel over the same thread pool the native transform uses; one read of x per element and
// a write only for the (rare) untrusted elements.
template <typename T, typename Trusted, typename Native>
void fixupEdges(NDArray& x, NDArray& z, Trusted trusted, Native native) {
  const T* xp = x.bufferAsT<T>();
  T* zp = z.bufferAsT<T>();
  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; i++) {
      const T v = xp[i];
      if (!trusted(v)) zp[i] = native(v);
    }
  };
  samediff::Threads::parallel_for(func, 0, x.lengthOf());
}

// fixupEdges for two-operand vendor kernels z = f(x, y) (activation backward: dLdx from x and dLdz).
// The CHECK proves fixupOperandsUsable(x, z) and fixupOperandsUsable(y, z), so linear index i is the
// same element of all three and neither input was overwritten by the vendor kernel (x and y may
// alias each other: both are only read).
template <typename T, typename Trusted, typename Native>
void fixupEdgesBinary(NDArray& x, NDArray& y, NDArray& z, Trusted trusted, Native native) {
  const T* xp = x.bufferAsT<T>();
  const T* yp = y.bufferAsT<T>();
  T* zp = z.bufferAsT<T>();
  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; i++) {
      const T xv = xp[i];
      const T yv = yp[i];
      if (!trusted(xv, yv)) zp[i] = native(xv, yv);
    }
  };
  samediff::Threads::parallel_for(func, 0, x.lengthOf());
}

// A scalar parameter a vendor kernel compares against or returns (clip / relu bounds) is usable
// when it is not NaN and not subnormal (a DAZ vendor JIT would read it as zero); infinities and
// signed zeros are compared exactly.
SD_INLINE bool vendorScalarUsable(float v) {
  const float a = v < 0.f ? -v : v;
  return v == 0.f || a >= std::numeric_limits<float>::min();
}

// Storage types of the f32-compute vendor helpers (oneDNN eltwise loads bf16/f16 into f32 and
// rounds once on store) whose fix-up is instantiated in this build (selective rendering).
inline bool floatStorageFixupCompiled(DataType dt) {
  if (dt == DataType::FLOAT32) return true;
#if defined(HAS_BFLOAT16)
  if (dt == DataType::BFLOAT16) return true;
#endif
#if defined(HAS_FLOAT16)
  if (dt == DataType::HALF) return true;
#endif
  return false;
}

// Calls fn(T()) with T the storage type of dt, one of the floatStorageFixupCompiled types.
template <typename Fn>
void dispatchFloatStorage(DataType dt, Fn&& fn) {
  switch (dt) {
    case DataType::FLOAT32:
      fn(float());
      return;
#if defined(HAS_BFLOAT16)
    case DataType::BFLOAT16:
      fn(bfloat16());
      return;
#endif
#if defined(HAS_FLOAT16)
    case DataType::HALF:
      fn(float16());
      return;
#endif
    default:
      THROW_EXCEPTION("legacyedges::dispatchFloatStorage: the storage type has no compiled fix-up");
  }
}

// True when the double parameter v is exactly representable in dt (a floatStorageFixupCompiled
// type), so every rounding path the native op may take to its storage type (static_cast, the
// NDArrayFactory scalar of applyScalar) yields v, and static_cast<float>(v) is the vendor's value.
inline bool exactInStorage(DataType dt, double v) {
  bool exact = false;
  dispatchFloatStorage(dt, [&](auto tag) {
    using T = decltype(tag);
    exact = static_cast<double>(static_cast<T>(v)) == v;
  });
  return exact;
}

// Elements per vendor call in fusedBlocks: one block of x and z (16 KiB each for float, 32 KiB
// for double) is still in L1/L2 when the fix-up re-reads it.
static constexpr sd::LongType kFusedBlock = 4096;

// Runs an elementwise vendor kernel vendor(z, x, count) (count <= kFusedBlock) block by block
// across the same pool and thread count the native transform uses (Threads::parallel_for keeps
// at least 1024 elements per thread, like the native parallel_do), and recomputes the untrusted
// elements of each block right after the vendor wrote it. Single-threaded vendor libraries
// (vForce) become as parallel as native, and the fix-up costs no extra pass over memory.
template <typename T, typename Vendor, typename Trusted, typename Native>
void fusedBlocks(const T* x, T* z, sd::LongType length, Vendor vendor, Trusted trusted, Native native) {
  auto func = PRAGMA_THREADS_FOR {
    for (auto b = start; b < stop; b += kFusedBlock) {
      const sd::LongType e = b + kFusedBlock < stop ? b + kFusedBlock : stop;
      vendor(z + b, x + b, static_cast<int>(e - b));
      for (auto i = b; i < e; i++) {
        const T v = x[i];
        if (!trusted(v)) z[i] = native(v);
      }
    }
  };
  samediff::Threads::parallel_for(func, 0, length);
}

// fusedBlocks dtype dispatch for vendor libraries with one float and one double entry point of
// the vForce shape f(out, in, &count). A vendor kernel that is exact on the whole domain passes
// a trusted predicate that is always true; the per-element check then folds away.
template <template <typename> class NativeOp, typename Trusted>
void fusedUnary(NDArray& x, NDArray& z, void (*vendorFloat)(float*, const float*, const int*),
                void (*vendorDouble)(double*, const double*, const int*), Trusted trusted) {
  if (x.dataType() == DataType::DOUBLE)
    fusedBlocks<double>(
        x.bufferAsT<double>(), z.bufferAsT<double>(), x.lengthOf(),
        [vendorDouble](double* out, const double* in, int count) { vendorDouble(out, in, &count); },
        [&](double v) { return trusted(v); }, [](double v) { return NativeOp<double>::op(v, nullptr); });
  else
    fusedBlocks<float>(
        x.bufferAsT<float>(), z.bufferAsT<float>(), x.lengthOf(),
        [vendorFloat](float* out, const float* in, int count) { vendorFloat(out, in, &count); },
        [&](float v) { return trusted(v); }, [](float v) { return NativeOp<float>::op(v, nullptr); });
}

// Dtype dispatch for helpers whose CHECK admits both FLOAT32 and DOUBLE.
template <template <typename> class NativeOp, typename Trusted>
void fixupUnary(NDArray& x, NDArray& z, Trusted trusted) {
  if (x.dataType() == DataType::DOUBLE)
    fixupEdges<double>(x, z, [&](double v) { return trusted(v); },
                       [](double v) { return NativeOp<double>::op(v, nullptr); });
  else
    fixupEdges<float>(x, z, [&](float v) { return trusted(v); },
                      [](float v) { return NativeOp<float>::op(v, nullptr); });
}

}  // namespace legacyedges
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_PLATFORM_LEGACY_TRANSFORM_EDGES_H
