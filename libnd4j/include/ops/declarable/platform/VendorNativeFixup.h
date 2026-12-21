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
// The vendor native fix-up: ONE mechanism every host vendor engine (oneDNN, ARM Compute, Apple
// Accelerate, MPS) uses to make a delegated elementwise result EXACTLY native's.
//
// The vendor kernel runs on the whole call. Every element on which the vendor is not trusted -- an
// operand value where its convention differs from native (NaN pick, the +-0 tie, a subnormal a DAZ
// kernel reads as zero, an exp it flushes below native's clamp, a cancelling log/expm1 band, a
// storage-rounded parameter) -- is then overwritten with the native functor's own result for that
// element. The vendor still runs; nothing declines; the output equals native bit for bit wherever the
// vendor is not trusted and within the row's declared delegation figure where it is.
//
// Contracts every driver below shares:
//   - z is packed (isPackedLegacyShape): linear index i addresses element i of z in z's own order.
//     The caller's capability() proves it, and proves every operand read through linear i (the
//     unary/binary forms) packed in the same shape and order.
//   - trusted / native read only the OPERANDS, never z: they decide from input values alone.
//   - aliasing: when z shares its buffer with an operand (the exact in-place alias -- partial overlap
//     is never admitted by any capability()), the native results of the untrusted elements are
//     computed from the pre-vendor operands first (per-thread buckets on the framework's parallel_for),
//     the vendor runs in place, and they are scattered into z. Otherwise the vendor runs first and one
//     parallel pass repairs z.
//   - T is the STORAGE type (float, bfloat16, float16 through dispatchFloatStorage below).
//
// Moved from mkldnn/onednnPrimitives.cpp (fixupEdges / fixupEdgesBinary / fixupEdgesAliasSafe /
// fixupEdgesBinaryAliasSafe, bodies unchanged); the clamp-family precedent they implement is HEAD's
// mkldnn relu/relu6/hardtanh/clip helpers.
//
#ifndef SD_PLATFORM_VENDOR_NATIVE_FIXUP_H
#define SD_PLATFORM_VENDOR_NATIVE_FIXUP_H

#include <array/NDArray.h>
#include <execution/Threads.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/MmulHelper.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/declarable/helpers/transforms.h>
#include <ops/ops.h>
#include <system/op_enums.h>
#include <system/Environment.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace sd {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
#endif
namespace ops {
namespace platforms {
namespace vendorfixup {

// Storage types of the f32-compute vendor primitives (oneDNN eltwise loads bf16/f16 into f32 and rounds once on
// store) whose fix-up drivers are instantiated in this build (selective rendering). Moved from the deleted
// VendorDomainAdmission.h (ADR-0201 DWU-1.2).
inline bool floatStorageCompiled(DataType dt) {
  if (dt == DataType::FLOAT32) return true;
#if defined(HAS_BFLOAT16)
  if (dt == DataType::BFLOAT16) return true;
#endif
#if defined(HAS_FLOAT16)
  if (dt == DataType::HALF) return true;
#endif
  return false;
}

// Calls fn(T()) with T the storage type of dt, one of the floatStorageCompiled types.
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
      THROW_EXCEPTION("vendorfixup::dispatchFloatStorage: the storage type is not a compiled float storage");
  }
}

// A scalar parameter a vendor kernel compares against or returns (clip / relu bounds) where a fix-up keeps the
// vendor's element: not NaN and not subnormal (a DAZ vendor JIT would read it as zero); infinities and signed zeros
// are compared exactly. A fix-up predicate, never an admission decline.
SD_INLINE bool vendorScalarUsable(float v) {
  const float a = v < 0.f ? -v : v;
  return v == 0.f || a >= std::numeric_limits<float>::min();
}

// Number of threads Threads::parallel_for(FUNC_1D, 0, length) dispatches with the default thread
// count and increment 1, so a per-thread container indexed by thread_id is always big enough.
inline int aliasSafeThreadCount(LongType length) {
  const int maxThreads = Environment::getInstance().maxMasterThreads();
  const int numThreads = samediff::ThreadsHelper::numberOfThreads(maxThreads, static_cast<uint64_t>(length));
  return numThreads > 0 ? numThreads : 1;
}

// ---------------------------------------------------------------------------------------------
// The core. Every other driver is this with its own operand reads.
//
//   length            elements of z
//   z                 z's host buffer (bufferAsT<T>(), already at the view's base)
//   zAliasesOperand   z shares its buffer with an operand the predicates read
//   trustedAt(i)      true when the vendor's z[i] is kept
//   nativeAt(i)       native's z[i]; called only where trustedAt(i) is false
//   vendor()          runs the vendor kernel over the whole call
// ---------------------------------------------------------------------------------------------
template <typename T, typename TrustedAt, typename NativeAt, typename Vendor>
void fixupIndexed(LongType length, T* z, bool zAliasesOperand, TrustedAt trustedAt, NativeAt nativeAt,
                  Vendor vendor) {
  if (length <= 0) {
    vendor();
    return;
  }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
  if (!zAliasesOperand) {
    vendor();
    if (length <= 16384) {
      for (LongType i = 0; i < length; ++i) {
        if (!trustedAt(i)) z[i] = nativeAt(i);
      }
      return;
    }
    const LongType envMax =
        std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
    const LongType physMax = std::min<LongType>(16, envMax);
    const bool useDecode = (length <= 131072);
    const LongType cap = useDecode ? std::min<LongType>(8, physMax) : physMax;
    const LongType chunkDiv = useDecode ? 16384 : 32768;
    const int workers = static_cast<int>(std::min<LongType>({length, cap, std::max<LongType>(2, length / chunkDiv)}));
    if (workers > 1) {
      struct RepairCtx {
        T* z;
        TrustedAt* trustedAt;
        NativeAt* nativeAt;
        LongType length;
        int workers;
      } ctx{z, &trustedAt, &nativeAt, length, workers};
      auto spinFn = +[](int taskId, void* raw) {
        const auto* c = static_cast<const RepairCtx*>(raw);
        const LongType base = c->length / c->workers;
        const LongType rem = c->length % c->workers;
        const LongType st = taskId * base + (taskId < rem ? taskId : rem);
        const LongType en = st + base + (taskId < rem ? 1 : 0);
        for (LongType i = st; i < en; ++i) {
          if (!(*c->trustedAt)(i)) c->z[i] = (*c->nativeAt)(i);
        }
      };
      const bool ranSpin = useDecode ? sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)
                                     : sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx);
      if (ranSpin) return;
    }
    auto repair = PRAGMA_THREADS_FOR {
      for (auto i = start; i < stop; i++)
        if (!trustedAt(i)) z[i] = nativeAt(i);
    };
    samediff::Threads::parallel_for(repair, 0, length, 1, std::min<LongType>(length, physMax));
    return;
  }
  if (length <= 16384) {
    std::vector<std::pair<LongType, T>> fixes;
    for (LongType i = 0; i < length; ++i) {
      if (!trustedAt(i)) fixes.emplace_back(i, nativeAt(i));
    }
    vendor();
    for (const auto& kv : fixes) z[kv.first] = kv.second;
    return;
  }
  {
    const LongType envMax =
        std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
    const LongType physMax = std::min<LongType>(16, envMax);
    const bool useDecode = (length <= 131072);
    const LongType cap = useDecode ? std::min<LongType>(8, physMax) : physMax;
    const LongType chunkDiv = useDecode ? 16384 : 32768;
    const int workers = static_cast<int>(std::min<LongType>({length, cap, std::max<LongType>(2, length / chunkDiv)}));
    if (workers > 1) {
      std::vector<std::vector<std::pair<LongType, T>>> perThread(static_cast<size_t>(workers));
      struct CaptureCtx {
        std::vector<std::vector<std::pair<LongType, T>>>* perThread;
        TrustedAt* trustedAt;
        NativeAt* nativeAt;
        LongType length;
        int workers;
      } ctx{&perThread, &trustedAt, &nativeAt, length, workers};
      auto spinFn = +[](int taskId, void* raw) {
        const auto* c = static_cast<const CaptureCtx*>(raw);
        auto& bucket = (*c->perThread)[static_cast<size_t>(taskId)];
        const LongType base = c->length / c->workers;
        const LongType rem = c->length % c->workers;
        const LongType st = taskId * base + (taskId < rem ? taskId : rem);
        const LongType en = st + base + (taskId < rem ? 1 : 0);
        for (LongType i = st; i < en; ++i) {
          if (!(*c->trustedAt)(i)) bucket.emplace_back(i, (*c->nativeAt)(i));
        }
      };
      const bool ranSpin = useDecode ? sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)
                                     : sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx);
      if (ranSpin) {
        vendor();
        for (auto& bucket : perThread)
          for (auto& kv : bucket) z[kv.first] = kv.second;
        return;
      }
    }
  }
#else
  if (!zAliasesOperand) {
    vendor();
    auto repair = PRAGMA_THREADS_FOR {
      for (auto i = start; i < stop; i++)
        if (!trustedAt(i)) z[i] = nativeAt(i);
    };
    samediff::Threads::parallel_for(repair, 0, length);
    return;
  }
#endif
  std::vector<std::vector<std::pair<LongType, T>>> perThread(aliasSafeThreadCount(length));
  auto capture = PRAGMA_THREADS_FOR {
    auto& bucket = perThread[thread_id];
    for (auto i = start; i < stop; i++)
      if (!trustedAt(i)) bucket.emplace_back(i, nativeAt(i));
  };
  samediff::Threads::parallel_for(capture, 0, length);
  vendor();
  for (auto& bucket : perThread)
    for (auto& kv : bucket) z[kv.first] = kv.second;
}

// Unary z = f(x), x and z packed in one shape and order; z may alias x exactly.
// trusted(T x) -> bool, native(T x) -> T.
template <typename T, typename Trusted, typename Native, typename Vendor>
void fixupEdgesAliasSafe(NDArray& x, NDArray& z, Trusted trusted, Native native, Vendor vendor) {
  const T* xp = x.bufferAsT<T>();
  fixupIndexed<T>(
      x.lengthOf(), z.bufferAsT<T>(), x.buffer() == z.buffer(), [&](LongType i) { return trusted(xp[i]); },
      [&](LongType i) { return native(xp[i]); }, vendor);
}

// Binary z = f(x, y), x, y and z packed in one shape and order (activation backward: dLdx from x and
// dLdz); z may alias x or y exactly. trusted(T x, T y) -> bool, native(T x, T y) -> T.
template <typename T, typename Trusted, typename Native, typename Vendor>
void fixupEdgesBinaryAliasSafe(NDArray& x, NDArray& y, NDArray& z, Trusted trusted, Native native, Vendor vendor) {
  const T* xp = x.bufferAsT<T>();
  const T* yp = y.bufferAsT<T>();
  fixupIndexed<T>(
      x.lengthOf(), z.bufferAsT<T>(), x.buffer() == z.buffer() || y.buffer() == z.buffer(),
      [&](LongType i) { return trusted(xp[i], yp[i]); }, [&](LongType i) { return native(xp[i], yp[i]); }, vendor);
}

// ---------------------------------------------------------------------------------------------
// Row-granular fix-up: an op whose elements are coupled along an axis (softmax / log_softmax: the
// row's max and normalizer) cannot repair one element alone, so an untrusted ROW is recomputed
// whole by native's own per-row contract. Rows are the TADs of x and z along `axis`, each read
// through its own offsets and stride (views included).
//
//   rowTrusted(const T* xRow, LongType xStride, LongType length) -> bool   decided from x alone
//   nativeRow(const T* xRow, LongType xStride, T* zRow, LongType zStride, LongType length)
//
// z may alias x exactly: the untrusted rows' native results are staged dense from the pre-vendor x,
// the vendor runs in place, then they are scattered. With no untrusted row the vendor alone runs.
// ---------------------------------------------------------------------------------------------
template <typename T, typename RowTrusted, typename NativeRow, typename Vendor>
void fixupRowsAliasSafe(NDArray& x, NDArray& z, int axis, RowTrusted rowTrusted, NativeRow nativeRow, Vendor vendor) {
  if (x.isEmpty()) {
    vendor();
    return;
  }
  if (axis < 0) axis += x.rankOf();
  auto xPack = ConstantTadHelper::getInstance().tadForDimensions(x.shapeInfo(), static_cast<LongType>(axis));
  auto zPack = ConstantTadHelper::getInstance().tadForDimensions(z.shapeInfo(), static_cast<LongType>(axis));
  const LongType* xOffsets = xPack->primaryOffsets();
  const LongType* zOffsets = zPack->primaryOffsets();
  const LongType count = xPack->numberOfTads();
  const LongType length = x.sizeAt(axis);
  const LongType xStride = x.strideAt(axis);
  const LongType zStride = z.strideAt(axis);
  const T* xp = x.bufferAsT<T>();
  T* zp = z.bufferAsT<T>();

  const LongType totalElems = count * length;
  auto runRowRange = [&](LongType numItems, auto&& bodyFn) {
    if (numItems <= 0) return;
    if (numItems <= 1 || totalElems <= 2048) {
      bodyFn(0, numItems);
      return;
    }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
    using BodyT = typename std::remove_reference<decltype(bodyFn)>::type;
    struct FixupSpinCtx {
      BodyT* fn;
      LongType total;
      int workers;
    };
    auto spinFn = +[](int taskId, void* raw) {
      const auto* c = static_cast<const FixupSpinCtx*>(raw);
      const LongType base = c->total / c->workers;
      const LongType rem = c->total % c->workers;
      const LongType st = taskId * base + (taskId < rem ? taskId : rem);
      const LongType en = st + base + (taskId < rem ? 1 : 0);
      if (st < en) (*c->fn)(st, en);
    };
    const LongType envMax =
        std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
    const LongType physMax = std::min<LongType>(16, envMax);
    const LongType cap = (totalElems <= 65536) ? std::min<LongType>(8, physMax) : physMax;
    const int workers =
        static_cast<int>(std::min<LongType>({numItems, cap, std::max<LongType>(2, totalElems / 2048)}));
    if (workers > 1) {
      FixupSpinCtx sctx{&bodyFn, numItems, workers};
      const bool ranSpin = (totalElems <= 65536) ? sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &sctx)
                                                 : sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &sctx);
      if (ranSpin) return;
    }
    auto parallelBody = PRAGMA_THREADS_FOR { bodyFn(start, stop); };
    samediff::Threads::parallel_tad(parallelBody, 0, numItems, 1, std::min<LongType>(numItems, physMax));
#else
    auto parallelBody = PRAGMA_THREADS_FOR { bodyFn(start, stop); };
    samediff::Threads::parallel_tad(parallelBody, 0, numItems);
#endif
  };

  std::vector<uint8_t> untrusted(static_cast<size_t>(count), 0);
  std::atomic<LongType> untrustedCount{0};
  runRowRange(count, [&](LongType start, LongType stop) {
    LongType localUntrusted = 0;
    for (LongType i = start; i < stop; i++) {
      if (!rowTrusted(xp + xOffsets[i], xStride, length)) {
        untrusted[static_cast<size_t>(i)] = 1;
        ++localUntrusted;
      }
    }
    if (localUntrusted > 0) untrustedCount.fetch_add(localUntrusted, std::memory_order_relaxed);
  });
  const LongType fixTotal = untrustedCount.load(std::memory_order_relaxed);
  if (fixTotal == 0) {
    vendor();
    return;
  }

  // When every row is untrusted (e.g. masked attention softmax where every row holds -1e4 / -inf),
  // nativeRow overwrites 100% of z, so running vendor() would waste a full pass and discard it.
  if (fixTotal == count) {
    if (x.buffer() != z.buffer()) {
      runRowRange(count, [&](LongType start, LongType stop) {
        for (LongType i = start; i < stop; i++)
          nativeRow(xp + xOffsets[i], xStride, zp + zOffsets[i], zStride, length);
      });
      return;
    }
    std::vector<T> staged(static_cast<size_t>(count * length));
    runRowRange(count, [&](LongType start, LongType stop) {
      for (LongType i = start; i < stop; i++)
        nativeRow(xp + xOffsets[i], xStride, staged.data() + i * length, 1, length);
    });
    runRowRange(count, [&](LongType start, LongType stop) {
      for (LongType i = start; i < stop; i++) {
        T* zRow = zp + zOffsets[i];
        const T* srcRow = staged.data() + i * length;
        if (zStride == 1) {
          std::memcpy(zRow, srcRow, static_cast<size_t>(length) * sizeof(T));
        } else {
          for (LongType j = 0; j < length; j++) zRow[j * zStride] = srcRow[j];
        }
      }
    });
    return;
  }

  if (x.buffer() != z.buffer()) {
    vendor();
    runRowRange(count, [&](LongType start, LongType stop) {
      for (LongType i = start; i < stop; i++)
        if (untrusted[static_cast<size_t>(i)]) nativeRow(xp + xOffsets[i], xStride, zp + zOffsets[i], zStride, length);
    });
    return;
  }

  std::vector<LongType> rows;
  rows.reserve(static_cast<size_t>(fixTotal));
  for (LongType i = 0; i < count; i++)
    if (untrusted[static_cast<size_t>(i)]) rows.push_back(i);
  const LongType fixCount = static_cast<LongType>(rows.size());
  std::vector<T> staged(static_cast<size_t>(fixCount * length));
  runRowRange(fixCount, [&](LongType start, LongType stop) {
    for (LongType r = start; r < stop; r++)
      nativeRow(xp + xOffsets[rows[static_cast<size_t>(r)]], xStride, staged.data() + r * length, 1, length);
  });
  vendor();
  for (LongType r = 0; r < fixCount; r++) {
    T* zRow = zp + zOffsets[rows[static_cast<size_t>(r)]];
    const T* srcRow = staged.data() + r * length;
    if (zStride == 1) {
      std::memcpy(zRow, srcRow, static_cast<size_t>(length) * sizeof(T));
    } else {
      for (LongType j = 0; j < length; j++) zRow[j * zStride] = srcRow[j];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Shared predicates.
// ---------------------------------------------------------------------------------------------

// A result magnitude (computed in double from the operands) lands on a NORMAL finite value of the
// storage type with a factor-2 margin on both sides, so neither side's rounding of it reaches a
// subnormal (KernelCatalogComparison is exact there, and a DAZ/FTZ vendor flushes it) or the overflow
// threshold (where the two sides' roundings pick inf differently).
//
// The limits are the storage's own: a storage wider than float (DOUBLE, through Accelerate) reads its
// numeric_limits directly in double -- through float, DBL_MIN would be 0 and DBL_MAX inf, admitting every
// double subnormal and overflow -- while float, float16 and bfloat16 go through float, which holds each
// of their limits exactly (the 16-bit types have no direct double conversion).
template <typename T>
inline bool resultNormalInStorage(double magnitude) {
  double lo = 0.0, hi = 0.0;
  if constexpr (std::is_floating_point<T>::value && sizeof(T) > sizeof(float)) {
    lo = 2.0 * static_cast<double>(std::numeric_limits<T>::min());
    hi = 0.5 * static_cast<double>(std::numeric_limits<T>::max());
  } else {
    lo = 2.0 * static_cast<double>(static_cast<float>(std::numeric_limits<T>::min()));
    hi = 0.5 * static_cast<double>(static_cast<float>(std::numeric_limits<T>::max()));
  }
  return magnitude >= lo && magnitude <= hi;
}

// ---------------------------------------------------------------------------------------------
// The per-activation native table, ONE switch with two forms per member, so they cannot drift:
//   - the native scalar: the native result of one forward EpilogueActivation at x, computed by the
//     SAME simdOps functor / sd::math function the native op runs (EpilogueDescriptor.h documents
//     each member's functor). A fix-up's replacement is native by construction.
//   - the native op: the legacy op sequence native's unfused graph runs for that member (the op the
//     fusion classifier matched it FROM), applied to an NDArray in place through the NDArray API, so
//     it runs on that array's backend and stream with no host access (the §3w storage epilogue).
// Parameters come from the descriptor. Scalar operands pass as double: applyScalar builds them as a
// z-typed array (one rounding to T, exactly as relu/lrelu/elu/relu6 pass their tArg).
//
// visitNativeActivation<T>(d, visit) calls visit(native, ops) ONCE, with native a callable T(T) and
// ops the NativeActivationOps, and returns true. It returns false without calling visit for a member
// that has no native function:
//   - HARD_SWISH / GELU_ERF: no native unary op computes them.
//   - RELU with a pick other than scalar::RELU's MAX_SWAPPED rule, CLAMP with clampNan UNSPECIFIED
//     or a value-baked bound (clampLow/clampHigh are NaN placeholders): no native function with
//     that rule / no constant to compare against.
// A member with a native function but no legacy op sequence gets ops.unavailable (the reason) and
// the functor still.
// NONE is the identity: functor v -> v, no op.
// fixupActivation callers never pass the pick members (RELU / CLAMP / LEAKY_RELU): a vendor either declares
// their picks on its rows (oneDNN, onednnOps.cpp) or keeps its own fix-up with its own trusted predicate.
// ---------------------------------------------------------------------------------------------
struct NativeActivationStep {
  enum class Kind : uint8_t { TRANSFORM_STRICT, TRANSFORM_SAME, SCALAR, THRESHOLDED_RELU, CLIP_BY_VALUE, SILU };
  Kind kind = Kind::TRANSFORM_STRICT;
  sd::transform::StrictOps strictOp = sd::transform::StrictOps{};
  sd::transform::SameOps sameOp = sd::transform::SameOps{};
  sd::scalar::Ops scalarOp = sd::scalar::Ops{};
  int paramCount = 0;
  double params[4] = {0.0, 0.0, 0.0, 0.0};
};

struct NativeActivationOps {
  NativeActivationStep steps[2];
  int count = 0;
  // Non-empty: no legacy op sequence computes this descriptor (the functor still does).
  std::string unavailable;

  void strict(sd::transform::StrictOps op) {
    NativeActivationStep& step = steps[count++];
    step.kind = NativeActivationStep::Kind::TRANSFORM_STRICT;
    step.strictOp = op;
  }
  void strict(sd::transform::StrictOps op, double param) {
    strict(op);
    steps[count - 1].paramCount = 1;
    steps[count - 1].params[0] = param;
  }
  void same(sd::transform::SameOps op, std::initializer_list<double> params) {
    NativeActivationStep& step = steps[count++];
    step.kind = NativeActivationStep::Kind::TRANSFORM_SAME;
    step.sameOp = op;
    for (double value : params) step.params[step.paramCount++] = value;
  }
  void scalar(sd::scalar::Ops op, double value) {
    NativeActivationStep& step = steps[count++];
    step.kind = NativeActivationStep::Kind::SCALAR;
    step.scalarOp = op;
    step.paramCount = 1;
    step.params[0] = value;
  }
  void thresholdedRelu(double threshold) {
    NativeActivationStep& step = steps[count++];
    step.kind = NativeActivationStep::Kind::THRESHOLDED_RELU;
    step.paramCount = 1;
    step.params[0] = threshold;
  }
  void clipByValue(double lo, double hi) {
    NativeActivationStep& step = steps[count++];
    step.kind = NativeActivationStep::Kind::CLIP_BY_VALUE;
    step.paramCount = 2;
    step.params[0] = lo;
    step.params[1] = hi;
  }
  void silu() {
    NativeActivationStep& step = steps[count++];
    step.kind = NativeActivationStep::Kind::SILU;
  }
};

// CLAMP's legacy op sequence, chosen by the descriptor's pick facts. Each candidate source op's own
// pick rule (FusionHazards.h: sd_max/sd_min return the second operand on NaN and on a tie):
//   transform::HardTanh            [-1, 1], NaN -> element, ties -> element      (hardtanh)
//   helpers::clipByValue(lo, hi)   NaN -> element, ties -> element               (clipbyvalue)
//   scalar::RELU6(lo)              RELU(x, lo) then relu < 6 ? relu : 6: NaN -> 6, tie at lo -> element
//                                  (relu6)
//   scalar::MaxPairwise(lo)        sd_max(x, lo): NaN -> lo, tie -> lo           (max(x, lo))
//   scalar::MinPairwise(hi)        sd_min(x, hi): NaN -> hi, tie -> hi           (min(x, hi))
// A tie is only observable at a zero bound (equal nonzero values have identical bits). A descriptor no
// single source op has (a select graph's rule) composes these with an exact repair step:
//   scalar::ReplaceNans(b)                      isnan(z) ? b : z
//   transform::CompareAndSetTransform{0, b, 0, 10}  z == 0 ? b : z (mode 10 is exact equality; NaN never
//                                               compares equal, so its bits stay)
// Every descriptor a native graph classifies as gets a sequence; nothing here declines.
// The tie -> bound sequences (MaxPairwise/MinPairwise pairs at a zero bound, and the select-graph repairs
// below) are UNREACHABLE on current paths: no producer epilogue carries a tie -> bound clamp (FusionPass.cpp's
// MATMUL/CONVOLUTION/NORM chain holds one activation slot, and the relu6 / hardtanh / clipbyvalue bodies
// tie to the element), and elementwise-chain fusion runs natively (helpers::fusedElementwiseChain), never
// through a vendor. They are kept because the descriptor states the rule: the op form must agree with it
// the moment a producer can carry such a clamp.
inline void clampNativeOps(const kernelspec::EpilogueDescriptor& d, NativeActivationOps& ops) {
  using kernelspec::EpilogueClampNaN;
  const double lo = d.clampLow, hi = d.clampHigh;
  const bool zeroBound = lo == 0.0 || hi == 0.0;
  const bool tieToBound = zeroBound && d.activationPick.tieWinner == 1;
  const bool tieToElement = zeroBound && !tieToBound;
  switch (d.clampNan) {
    case EpilogueClampNaN::ELEMENT:
      if (tieToBound) {
        // A select-graph source (x <= b ? b : x): clipbyvalue's element picks, then every zero -- after
        // the clip exactly a tie at the zero bound, or that bound itself -- becomes the bound's zero.
        // The bound is the one the functor tests first (lo, then hi).
        ops.clipByValue(lo, hi);
        ops.same(sd::transform::CompareAndSetTransform, {0.0, lo == 0.0 ? lo : hi, 0.0, 10.0});
        return;
      }
      if (lo == -1.0 && hi == 1.0)
        ops.strict(sd::transform::HardTanh);
      else
        ops.clipByValue(lo, hi);
      return;
    case EpilogueClampNaN::LOW_BOUND:
      if (!tieToElement) {
        // min(max(x, lo), hi): NaN -> lo, which min keeps (lo <= hi); ties -> the bound.
        ops.scalar(sd::scalar::MaxPairwise, lo);
        ops.scalar(sd::scalar::MinPairwise, hi);
      } else {
        // A select-graph source (element ties at the zero bound, NaN -> lo): clipbyvalue's element
        // picks, then NaN -> lo. Bit-identical: clipByValue leaves exactly the NaN elements NaN.
        ops.clipByValue(lo, hi);
        ops.scalar(sd::scalar::ReplaceNans, lo);
      }
      return;
    case EpilogueClampNaN::HIGH_BOUND:
      if (hi == 6.0 && !(tieToBound && lo == 0.0)) {
        ops.scalar(sd::scalar::RELU6, lo);
      } else if (!tieToElement) {
        // max(min(x, hi), lo): NaN -> hi, which max keeps (hi >= lo); ties -> the bound.
        ops.scalar(sd::scalar::MinPairwise, hi);
        ops.scalar(sd::scalar::MaxPairwise, lo);
      } else {
        ops.clipByValue(lo, hi);
        ops.scalar(sd::scalar::ReplaceNans, hi);
      }
      return;
    default:
      ops.unavailable = "clampNan is UNSPECIFIED";
      return;
  }
}

template <typename T, typename Visit>
bool visitNativeActivation(const kernelspec::EpilogueDescriptor& d, Visit&& visit) {
  using kernelspec::EpilogueActivation;
  using kernelspec::EpilogueClampNaN;
  using kernelspec::OrderedPick;
  NativeActivationOps ops;
  switch (d.activation) {
    case EpilogueActivation::NONE:
      visit([](T v) -> T { return v; }, ops);
      return true;
    case EpilogueActivation::SIGMOID:
      ops.strict(sd::transform::Sigmoid);
      visit([](T v) -> T { return simdOps::Sigmoid<T>::op(v, nullptr); }, ops);
      return true;
    case EpilogueActivation::TANH:
      ops.strict(sd::transform::Tanh);
      visit([](T v) -> T { return simdOps::Tanh<T>::op(v, nullptr); }, ops);
      return true;
    case EpilogueActivation::EXP:
      ops.strict(sd::transform::Exp);
      visit([](T v) -> T { return simdOps::Exp<T>::op(v, nullptr); }, ops);
      return true;
    case EpilogueActivation::SOFTPLUS:
      ops.strict(sd::transform::SoftPlus);
      visit([](T v) -> T { return simdOps::SoftPlus<T>::op(v, nullptr); }, ops);
      return true;
    case EpilogueActivation::MISH:
      ops.strict(sd::transform::Mish);
      visit([](T v) -> T { return simdOps::Mish<T>::op(v, nullptr); }, ops);
      return true;
    case EpilogueActivation::LOG_SIGMOID:
      ops.strict(sd::transform::LogSigmoid);
      visit([](T v) -> T { return simdOps::LogSigmoid<T>::op(v, nullptr); }, ops);
      return true;
    case EpilogueActivation::GELU_TANH:
      ops.strict(sd::transform::PreciseGELU);
      visit([](T v) -> T { return simdOps::PreciseGELU<T>::op(v, nullptr); }, ops);
      return true;
    case EpilogueActivation::GELU_SIGMOID:
      ops.strict(sd::transform::GELU);
      visit([](T v) -> T { return simdOps::GELU<T>::op(v, nullptr); }, ops);
      return true;
    case EpilogueActivation::SILU:
      if ((d.activationNumerics & kernelspec::EPILOGUE_STORAGE_ROUNDS) != 0) {
        // silu declarable (llm_ops.cpp / siluEquation): storage-rounded sigmoid(x) multiplied by x.
        // For HALF at x = -Inf, sigmoid(-Inf) rounds to +0.0h so +0.0h * -Inf = NaN, whereas Swish
        // keeps sigmoid in float and yields -Inf.
        ops.silu();
        visit(
            [](T v) -> T {
              const T s = simdOps::Sigmoid<T>::op(v, nullptr);
              return simdOps::Multiply<T, T, T>::op(v, s);
            },
            ops);
        return true;
      }
      // Single-boundary SiLU (no interior storage round): simdOps::Swish at default beta 1.
      ops.strict(sd::transform::Swish);
      visit([](T v) -> T { return simdOps::Swish<T>::op(v, nullptr); }, ops);
      return true;
    case EpilogueActivation::SWISH: {
      // beta is the row's tArg, a T param as the native transform passes it (ExtraArguments are
      // converted to z's type, so the op form reads the same T(beta)).
      const T beta = static_cast<T>(d.activationAlpha);
      ops.strict(sd::transform::Swish, d.activationAlpha);
      visit(
          [beta](T v) -> T {
            T params[1] = {beta};
            return simdOps::Swish<T>::op(v, params);
          },
          ops);
      return true;
    }
    case EpilogueActivation::ELU: {
      // elu: applyScalar(scalar::ELU, alpha) -> simdOps::ELU: sd_elu<X, Z>(d1, static_cast<X>(alpha)).
      const T alpha = static_cast<T>(d.activationAlpha);
      ops.scalar(sd::scalar::ELU, d.activationAlpha);
      visit([alpha](T v) -> T { return sd::math::sd_elu<T, T>(v, alpha); }, ops);
      return true;
    }
    case EpilogueActivation::SELU:
      ops.strict(sd::transform::SELU);
      visit([](T v) -> T { return simdOps::SELU<T>::op(v, nullptr); }, ops);
      return true;
    case EpilogueActivation::HARD_SIGMOID:
      ops.strict(sd::transform::HardSigmoid);
      visit([](T v) -> T { return simdOps::HardSigmoid<T>::op(v, nullptr); }, ops);
      return true;
    case EpilogueActivation::SOFTSIGN:
      ops.strict(sd::transform::SoftSign);
      visit([](T v) -> T { return simdOps::SoftSign<T>::op(v, nullptr); }, ops);
      return true;
    case EpilogueActivation::RELU: {
      // scalar::RELU (relu's applyScalar at threshold +0): xt < xf ? xf : xt with xf = T(+0), so
      // NaN and -0 return the element. That is the MAX_SWAPPED pick (nan 0, tie 0) every RELU
      // descriptor carries (classifyActivationBody, epilogueOfFamily); no native relu has another.
      const OrderedPick& pick = d.activationPick;
      if (pick.ordered() && (pick.nanWinner != 0 || pick.tieWinner != 0)) return false;
      ops.scalar(sd::scalar::RELU, 0.0);
      visit([](T v) -> T { return simdOps::RELU<T, T, T>::op(v, static_cast<T>(0.0f), nullptr); }, ops);
      return true;
    }
    case EpilogueActivation::LEAKY_RELU: {
      // lrelu: applyScalar(scalar::LeakyRELU, double alpha) builds the scalar as a T array (one
      // rounding of alpha to T), then val < 0 ? alpha * val : val in T (NaN and -0 pass through).
      const T alpha = static_cast<T>(d.activationAlpha);
      ops.scalar(sd::scalar::LeakyRELU, d.activationAlpha);
      visit([alpha](T v) -> T { return simdOps::LeakyRELU<T, T, T>::op(v, alpha, nullptr); }, ops);
      return true;
    }
    case EpilogueActivation::CLAMP: {
      // relu6 / hardtanh / clipbyvalue as the descriptor states them: NaN maps per clampNan, the
      // +0/-0 tie at a zero bound per activationPick.tieWinner (operand 0 the element, 1 the bound;
      // equal nonzero values have identical bits, so the rule is only observable at a zero bound),
      // every other element compares against the bound rounded to T. The compare is in T, so DOUBLE
      // storage compares at full precision.
      if (d.clampLowInput >= 0 || d.clampHighInput >= 0) return false;
      if (sd::math::sd_isnan<double>(d.clampLow) || sd::math::sd_isnan<double>(d.clampHigh)) return false;
      if (d.clampNan == EpilogueClampNaN::UNSPECIFIED) return false;
      const T lo = static_cast<T>(d.clampLow);
      const T hi = static_cast<T>(d.clampHigh);
      const EpilogueClampNaN nan = d.clampNan;
      const bool tieToBound = d.activationPick.tieWinner == 1;
      clampNativeOps(d, ops);
      visit(
          [lo, hi, nan, tieToBound](T v) -> T {
            if (sd::math::sd_isnan<T>(v)) return nan == EpilogueClampNaN::LOW_BOUND ? lo
                                                 : nan == EpilogueClampNaN::HIGH_BOUND ? hi
                                                                                       : v;
            if (v < lo || (tieToBound && v == lo)) return lo;
            if (v > hi || (tieToBound && v == hi)) return hi;
            return v;
          },
          ops);
      return true;
    }
    case EpilogueActivation::THRESHOLDED_RELU: {
      // thresholdRelu_ (helpers/cpu/activations.cpp): _x > (T)threshold ? _x : (T)0.f -- the
      // threshold (activationAlpha) rounded to T once; NaN and -0 take the +0 branch for a
      // nonnegative threshold.
      const T threshold = static_cast<T>(d.activationAlpha);
      ops.thresholdedRelu(d.activationAlpha);
      visit([threshold](T v) -> T { return v > threshold ? v : static_cast<T>(0.f); }, ops);
      return true;
    }
    default:
      return false;
  }
}

// The native scalar form: body(native) once, native a callable T(T).
template <typename T, typename Body>
bool dispatchNativeActivation(const kernelspec::EpilogueDescriptor& d, Body&& body) {
  return visitNativeActivation<T>(d, [&](auto native, const NativeActivationOps&) { body(native); });
}

// Pure: whether applyNativeActivation can compute d (true for NONE). `why` receives the reason when
// it cannot. The op form is type-independent; the float instantiation only drives the one switch.
inline bool nativeActivationOpAvailable(const kernelspec::EpilogueDescriptor& d, std::string* why = nullptr) {
  std::string unavailable;
  const bool known = visitNativeActivation<float>(
      d, [&](auto, const NativeActivationOps& ops) { unavailable = ops.unavailable; });
  if (!known)
    unavailable = std::string("no native function for ") + kernelspec::epilogueActivationName(d.activation) +
                  " with these parameters (no native op computes it, a non-native pick rule, or a value-baked "
                  "/ UNSPECIFIED-NaN clamp)";
  if (!unavailable.empty() && why != nullptr) *why = unavailable;
  return unavailable.empty();
}

// Applies native's own op sequence for d.activation to z in place, through the NDArray API (z's
// backend and stream, no host access). Returns false without touching z where
// nativeActivationOpAvailable(d) is false. NONE returns true and leaves z untouched.
inline bool applyNativeActivation(const kernelspec::EpilogueDescriptor& d, NDArray& z) {
  NativeActivationOps ops;
  const bool known = visitNativeActivation<float>(d, [&](auto, const NativeActivationOps& found) { ops = found; });
  if (!known || !ops.unavailable.empty()) return false;
  for (int i = 0; i < ops.count; ++i) {
    const NativeActivationStep& step = ops.steps[i];
    switch (step.kind) {
      case NativeActivationStep::Kind::TRANSFORM_STRICT:
        if (step.paramCount > 0) {
          ExtraArguments extra(std::vector<double>(step.params, step.params + step.paramCount));
          z.applyTransform(step.strictOp, &z, &extra);
        } else {
          z.applyTransform(step.strictOp, &z);
        }
        break;
      case NativeActivationStep::Kind::TRANSFORM_SAME: {
        ExtraArguments extra(std::vector<double>(step.params, step.params + step.paramCount));
        z.applyTransform(step.sameOp, &z, &extra);
        break;
      }
      case NativeActivationStep::Kind::SCALAR:
        z.applyScalar(step.scalarOp, step.params[0], &z);
        break;
      case NativeActivationStep::Kind::THRESHOLDED_RELU:
        helpers::thresholdRelu(z.getContext(), &z, step.params[0], &z);
        break;
      case NativeActivationStep::Kind::CLIP_BY_VALUE:
        helpers::clipByValue(z.getContext(), &z, step.params[0], step.params[1], &z);
        break;
      case NativeActivationStep::Kind::SILU: {
        NDArray* sigmoid = z.transform(sd::transform::Sigmoid);
        z.applyPairwiseTransform(sd::pairwise::Multiply, sigmoid, &z);
        MmulHelper::deleteTemporary(sigmoid);
        break;
      }
    }
  }
  return true;
}

// The shared forward activation fix-up: z = act(x) on the vendor, then native's functor (the table
// above) on every element trusted(x) rejects. Throws for a member without a table entry -- a
// capability() that admits such a row owns a dedicated fix-up instead.
template <typename T, typename Trusted, typename Vendor>
void fixupActivation(const kernelspec::EpilogueDescriptor& d, NDArray& x, NDArray& z, Trusted trusted, Vendor vendor) {
  const bool dispatched =
      dispatchNativeActivation<T>(d, [&](auto native) { fixupEdgesAliasSafe<T>(x, z, trusted, native, vendor); });
  if (!dispatched)
    throw std::invalid_argument(std::string("vendorfixup::fixupActivation: no native scalar for ") +
                                kernelspec::epilogueActivationName(d.activation));
}

}  // namespace vendorfixup
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_PLATFORM_VENDOR_NATIVE_FIXUP_H
