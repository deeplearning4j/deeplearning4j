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
// oneDNN ELEMENTWISE_BINARY/1 BINARY_OP ADD / SUB / MUL / DIV and CAST/1 primitives (ADR-0159 G18
// part 2), registered by onednnOps.cpp against the central binary-op, PRELU idiom and cast KernelSpec
// rows. Each primitive runs ONE dnnl primitive per call. PRELU is dnnl::prelu_forward, whose x64 JIT
// kernel computes min(0, x) * alpha + max(0, x) as one FMA. It runs as the vendor op: where it differs
// from native's z = x < 0 ? x * alpha : x (a non-finite alpha at x >= 0, a zero result's sign, the bf16
// store), the row declares it (onednnOps.cpp's prelu rows, VendorEdgeFacts.h).
//

#include <execution/Threads.h>
#include <graph/cpu/CpuIslandSupplier.h>
#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/OneDnnNumerics.h>
#include <graph/kernelspec/VendorAdmission.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/VendorTensorLayoutSlot.h>
#include <helpers/MKLDNNStream.h>
#include <helpers/cpu/x86_cpu_features.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/broadcastableFused.h>
#include <ops/declarable/platform/VendorNativeFixup.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "mkldnnUtils.h"
#include "onednnIdiomPrimitives.h"

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace platforms {

using kernelspec::ResolvedProgramCall;

namespace {

bool idiomIsDenseC_(NDArray* arr) {
  return arr != nullptr && !arr->hasPaddedBuffer() && shape::isDenseRowMajor(arr->shapeInfo());
}

template <typename Fn>
void idiomRunSpinOrParallel_(LongType totalRows, LongType totalWork, Fn&& fn) {
  if (totalRows <= 0) return;
#if defined(__aarch64__)
  constexpr LongType kInlineThreshold = 65536;
#else
  constexpr LongType kInlineThreshold = 16384;
#endif
  if (totalRows <= 1 || totalWork <= kInlineThreshold) {
    fn(0, totalRows);
    return;
  }
  const LongType envMax =
      std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const LongType physMax = std::min<LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType totalRows;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->totalRows / c->numTasks;
    const LongType rem = c->totalRows % c->numTasks;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalWork <= 131072) {
    const int numTasks = static_cast<int>(std::min<LongType>({totalRows, physMax, 8}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, totalRows, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<LongType>(totalRows, physMax));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, totalRows, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(work, 0, totalRows, 1, std::min<LongType>(totalRows, physMax));
}

// Classify a BROADCAST operand with right-aligned shape `aligned` relative to dense output `z`:
//   RowBroadcast: leading dims match z (product = outer), trailing dims are all 1 (product = inner).
//   ColBroadcast: leading dims are all 1 (product = outer), trailing dims match z (product = inner).
enum class FastBroadcastKind { NONE, ROW_BROADCAST, COL_BROADCAST };

FastBroadcastKind classifyFastBroadcast_(const std::vector<LongType>& aligned, NDArray* z, LongType& outerOut,
                                         LongType& innerOut) {
  const int rank = z->rankOf();
  if (static_cast<int>(aligned.size()) != rank || rank < 2) return FastBroadcastKind::NONE;
  // Split at the first axis where aligned[d] != z->sizeAt(d) (skipping size-1 output axes).
  // Check RowBroadcast: [matching prefix..., trailing 1s...]
  {
    int split = rank;
    for (int d = rank - 1; d >= 0; --d) {
      if (z->sizeAt(d) == 1) continue;
      if (aligned[static_cast<size_t>(d)] == 1) {
        split = d;
      } else {
        break;
      }
    }
    if (split > 0 && split < rank) {
      bool ok = true;
      LongType outer = 1;
      LongType inner = 1;
      for (int d = 0; d < split; ++d) {
        if (aligned[static_cast<size_t>(d)] != z->sizeAt(d)) {
          ok = false;
          break;
        }
        outer *= z->sizeAt(d);
      }
      for (int d = split; d < rank; ++d) {
        if (aligned[static_cast<size_t>(d)] != 1) {
          ok = false;
          break;
        }
        inner *= z->sizeAt(d);
      }
      if (ok && outer > 0 && inner > 1) {
        outerOut = outer;
        innerOut = inner;
        return FastBroadcastKind::ROW_BROADCAST;
      }
    }
  }
  // Check ColBroadcast: [leading 1s..., matching suffix...]
  {
    int split = 0;
    for (int d = 0; d < rank; ++d) {
      if (z->sizeAt(d) == 1) {
        split = d + 1;
        continue;
      }
      if (aligned[static_cast<size_t>(d)] == 1) {
        split = d + 1;
      } else {
        break;
      }
    }
    if (split > 0 && split < rank) {
      bool ok = true;
      LongType outer = 1;
      LongType inner = 1;
      for (int d = 0; d < split; ++d) {
        if (aligned[static_cast<size_t>(d)] != 1) {
          ok = false;
          break;
        }
        outer *= z->sizeAt(d);
      }
      for (int d = split; d < rank; ++d) {
        if (aligned[static_cast<size_t>(d)] != z->sizeAt(d)) {
          ok = false;
          break;
        }
        inner *= z->sizeAt(d);
      }
      if (ok && outer > 1 && inner > 0) {
        outerOut = outer;
        innerOut = inner;
        return FastBroadcastKind::COL_BROADCAST;
      }
    }
  }
  return FastBroadcastKind::NONE;
}

template <int OpCode>
static inline float applyBinaryF32_(float x, float y) {
  if constexpr (OpCode == 0) return x + y;
  if constexpr (OpCode == 1) return x - y;
  if constexpr (OpCode == 2) return x * y;
  return x / y;
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool idiomHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static bool idiomHasAvx2F16c_() {
  static const bool supported = __builtin_cpu_supports("avx2") && sd::cpuSupportsF16c();
  return supported;
}

template <int OpCode>
static __attribute__((target("avx2"))) inline __m256 idiomApplyAvx2F32_(__m256 a, __m256 b) {
  if constexpr (OpCode == 0) return _mm256_add_ps(a, b);
  if constexpr (OpCode == 1) return _mm256_sub_ps(a, b);
  if constexpr (OpCode == 2) return _mm256_mul_ps(a, b);
  return _mm256_div_ps(a, b);
}

template <int OpCode>
static __attribute__((target("avx2"))) void idiomVecVecF32Avx2_(const float* a, const float* b, float* z,
                                                                LongType s, LongType e) {
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const __m256 r0 = idiomApplyAvx2F32_<OpCode>(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    const __m256 r1 = idiomApplyAvx2F32_<OpCode>(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
    _mm256_storeu_ps(z + i, r0);
    _mm256_storeu_ps(z + i + 8, r1);
  }
  for (; i + 8 <= e; i += 8) {
    _mm256_storeu_ps(z + i, idiomApplyAvx2F32_<OpCode>(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
  }
  for (; i < e; ++i) z[i] = applyBinaryF32_<OpCode>(a[i], b[i]);
}

template <int OpCode>
static __attribute__((target("avx2"))) void idiomVecScalarF32Avx2_(const float* a, float bVal, float* z,
                                                                   LongType s, LongType e) {
  const __m256 vb = _mm256_set1_ps(bVal);
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const __m256 r0 = idiomApplyAvx2F32_<OpCode>(_mm256_loadu_ps(a + i), vb);
    const __m256 r1 = idiomApplyAvx2F32_<OpCode>(_mm256_loadu_ps(a + i + 8), vb);
    _mm256_storeu_ps(z + i, r0);
    _mm256_storeu_ps(z + i + 8, r1);
  }
  for (; i + 8 <= e; i += 8) {
    _mm256_storeu_ps(z + i, idiomApplyAvx2F32_<OpCode>(_mm256_loadu_ps(a + i), vb));
  }
  for (; i < e; ++i) z[i] = applyBinaryF32_<OpCode>(a[i], bVal);
}

template <int OpCode>
static __attribute__((target("avx2"))) void idiomScalarVecF32Avx2_(float aVal, const float* b, float* z,
                                                                   LongType s, LongType e) {
  const __m256 va = _mm256_set1_ps(aVal);
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const __m256 r0 = idiomApplyAvx2F32_<OpCode>(va, _mm256_loadu_ps(b + i));
    const __m256 r1 = idiomApplyAvx2F32_<OpCode>(va, _mm256_loadu_ps(b + i + 8));
    _mm256_storeu_ps(z + i, r0);
    _mm256_storeu_ps(z + i + 8, r1);
  }
  for (; i + 8 <= e; i += 8) {
    _mm256_storeu_ps(z + i, idiomApplyAvx2F32_<OpCode>(va, _mm256_loadu_ps(b + i)));
  }
  for (; i < e; ++i) z[i] = applyBinaryF32_<OpCode>(aVal, b[i]);
}
#elif defined(__aarch64__)
template <int OpCode>
static inline float32x4_t idiomApplyNeonF32_(float32x4_t a, float32x4_t b) {
  if constexpr (OpCode == 0) return vaddq_f32(a, b);
  if constexpr (OpCode == 1) return vsubq_f32(a, b);
  if constexpr (OpCode == 2) return vmulq_f32(a, b);
  return vdivq_f32(a, b);
}

template <int OpCode>
static void idiomVecVecF32Neon_(const float* a, const float* b, float* z, LongType s, LongType e) {
  LongType i = s;
  for (; i + 8 <= e; i += 8) {
    vst1q_f32(z + i, idiomApplyNeonF32_<OpCode>(vld1q_f32(a + i), vld1q_f32(b + i)));
    vst1q_f32(z + i + 4, idiomApplyNeonF32_<OpCode>(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)));
  }
  for (; i + 4 <= e; i += 4) {
    vst1q_f32(z + i, idiomApplyNeonF32_<OpCode>(vld1q_f32(a + i), vld1q_f32(b + i)));
  }
  for (; i < e; ++i) z[i] = applyBinaryF32_<OpCode>(a[i], b[i]);
}

template <int OpCode>
static void idiomVecScalarF32Neon_(const float* a, float bVal, float* z, LongType s, LongType e) {
  const float32x4_t vb = vdupq_n_f32(bVal);
  LongType i = s;
  for (; i + 8 <= e; i += 8) {
    vst1q_f32(z + i, idiomApplyNeonF32_<OpCode>(vld1q_f32(a + i), vb));
    vst1q_f32(z + i + 4, idiomApplyNeonF32_<OpCode>(vld1q_f32(a + i + 4), vb));
  }
  for (; i + 4 <= e; i += 4) {
    vst1q_f32(z + i, idiomApplyNeonF32_<OpCode>(vld1q_f32(a + i), vb));
  }
  for (; i < e; ++i) z[i] = applyBinaryF32_<OpCode>(a[i], bVal);
}

template <int OpCode>
static void idiomScalarVecF32Neon_(float aVal, const float* b, float* z, LongType s, LongType e) {
  const float32x4_t va = vdupq_n_f32(aVal);
  LongType i = s;
  for (; i + 8 <= e; i += 8) {
    vst1q_f32(z + i, idiomApplyNeonF32_<OpCode>(va, vld1q_f32(b + i)));
    vst1q_f32(z + i + 4, idiomApplyNeonF32_<OpCode>(va, vld1q_f32(b + i + 4)));
  }
  for (; i + 4 <= e; i += 4) {
    vst1q_f32(z + i, idiomApplyNeonF32_<OpCode>(va, vld1q_f32(b + i)));
  }
  for (; i < e; ++i) z[i] = applyBinaryF32_<OpCode>(aVal, b[i]);
}
#endif

template <int OpCode>
static inline void idiomVecVecF32_(const float* a, const float* b, float* z, LongType s, LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (idiomHasAvx2_()) {
    idiomVecVecF32Avx2_<OpCode>(a, b, z, s, e);
    return;
  }
#elif defined(__aarch64__)
  idiomVecVecF32Neon_<OpCode>(a, b, z, s, e);
  return;
#endif
  PRAGMA_OMP_SIMD
  for (LongType i = s; i < e; ++i) z[i] = applyBinaryF32_<OpCode>(a[i], b[i]);
}

template <int OpCode>
static inline void idiomVecScalarF32_(const float* a, float bVal, float* z, LongType s, LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (idiomHasAvx2_()) {
    idiomVecScalarF32Avx2_<OpCode>(a, bVal, z, s, e);
    return;
  }
#elif defined(__aarch64__)
  idiomVecScalarF32Neon_<OpCode>(a, bVal, z, s, e);
  return;
#endif
  PRAGMA_OMP_SIMD
  for (LongType i = s; i < e; ++i) z[i] = applyBinaryF32_<OpCode>(a[i], bVal);
}

template <int OpCode>
static inline void idiomScalarVecF32_(float aVal, const float* b, float* z, LongType s, LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (idiomHasAvx2_()) {
    idiomScalarVecF32Avx2_<OpCode>(aVal, b, z, s, e);
    return;
  }
#elif defined(__aarch64__)
  idiomScalarVecF32Neon_<OpCode>(aVal, b, z, s, e);
  return;
#endif
  PRAGMA_OMP_SIMD
  for (LongType i = s; i < e; ++i) z[i] = applyBinaryF32_<OpCode>(aVal, b[i]);
}

template <int OpCode>
bool runFastBinaryF32Op_(NDArray* a, NDArray* b, kernelspec::ElementwisePlacement pA,
                         const std::vector<LongType>& alignedA, kernelspec::ElementwisePlacement pB,
                         const std::vector<LongType>& alignedB, NDArray* z) {
  using kernelspec::ElementwisePlacement;
  const LongType n = z->lengthOf();
  if (n <= 0) return true;
  const float* aPtr = static_cast<const float*>(a->buffer());
  const float* bPtr = static_cast<const float*>(b->buffer());
  float* zPtr = static_cast<float*>(z->buffer());

  if (pA == ElementwisePlacement::FULL && pB == ElementwisePlacement::FULL) {
    if (!idiomIsDenseC_(a) || !idiomIsDenseC_(b)) return false;
    idiomRunSpinOrParallel_(n, n, [&](LongType start, LongType stop) {
      idiomVecVecF32_<OpCode>(aPtr, bPtr, zPtr, start, stop);
    });
    return true;
  }
  if (pA == ElementwisePlacement::FULL && pB == ElementwisePlacement::SINGLE_ELEMENT) {
    if (!idiomIsDenseC_(a)) return false;
    const float s = bPtr[0];
    idiomRunSpinOrParallel_(n, n, [&](LongType start, LongType stop) {
      idiomVecScalarF32_<OpCode>(aPtr, s, zPtr, start, stop);
    });
    return true;
  }
  if (pA == ElementwisePlacement::SINGLE_ELEMENT && pB == ElementwisePlacement::FULL) {
    if (!idiomIsDenseC_(b) || zPtr == aPtr) return false;
    const float s = aPtr[0];
    idiomRunSpinOrParallel_(n, n, [&](LongType start, LongType stop) {
      idiomScalarVecF32_<OpCode>(s, bPtr, zPtr, start, stop);
    });
    return true;
  }
  if (pA == ElementwisePlacement::FULL && pB == ElementwisePlacement::BROADCAST) {
    if (!idiomIsDenseC_(a) || !idiomIsDenseC_(b)) return false;
    LongType outer = 0, inner = 0;
    const FastBroadcastKind kind = classifyFastBroadcast_(alignedB, z, outer, inner);
    if (kind == FastBroadcastKind::ROW_BROADCAST && b->lengthOf() == outer) {
      if (outer >= 8) {
        idiomRunSpinOrParallel_(outer, n, [&](LongType rStart, LongType rStop) {
          for (LongType r = rStart; r < rStop; ++r) {
            idiomVecScalarF32_<OpCode>(aPtr + r * inner, bPtr[r], zPtr + r * inner, 0, inner);
          }
        });
      } else {
        for (LongType r = 0; r < outer; ++r) {
          const float s = bPtr[r];
          const float* aRow = aPtr + r * inner;
          float* zRow = zPtr + r * inner;
          idiomRunSpinOrParallel_(inner, inner, [&](LongType jStart, LongType jStop) {
            idiomVecScalarF32_<OpCode>(aRow, s, zRow, jStart, jStop);
          });
        }
      }
      return true;
    }
    if (kind == FastBroadcastKind::COL_BROADCAST && b->lengthOf() == inner) {
      idiomRunSpinOrParallel_(outer, n, [&](LongType rStart, LongType rStop) {
        for (LongType r = rStart; r < rStop; ++r) {
          idiomVecVecF32_<OpCode>(aPtr + r * inner, bPtr, zPtr + r * inner, 0, inner);
        }
      });
      return true;
    }
  }
  if (pA == ElementwisePlacement::BROADCAST && pB == ElementwisePlacement::FULL) {
    if (!idiomIsDenseC_(a) || !idiomIsDenseC_(b) || zPtr == aPtr) return false;
    LongType outer = 0, inner = 0;
    const FastBroadcastKind kind = classifyFastBroadcast_(alignedA, z, outer, inner);
    if (kind == FastBroadcastKind::ROW_BROADCAST && a->lengthOf() == outer) {
      if (outer >= 8) {
        idiomRunSpinOrParallel_(outer, n, [&](LongType rStart, LongType rStop) {
          for (LongType r = rStart; r < rStop; ++r) {
            idiomScalarVecF32_<OpCode>(aPtr[r], bPtr + r * inner, zPtr + r * inner, 0, inner);
          }
        });
      } else {
        for (LongType r = 0; r < outer; ++r) {
          const float s = aPtr[r];
          const float* bRow = bPtr + r * inner;
          float* zRow = zPtr + r * inner;
          idiomRunSpinOrParallel_(inner, inner, [&](LongType jStart, LongType jStop) {
            idiomScalarVecF32_<OpCode>(s, bRow, zRow, jStart, jStop);
          });
        }
      }
      return true;
    }
    if (kind == FastBroadcastKind::COL_BROADCAST && a->lengthOf() == inner) {
      idiomRunSpinOrParallel_(outer, n, [&](LongType rStart, LongType rStop) {
        for (LongType r = rStart; r < rStop; ++r) {
          idiomVecVecF32_<OpCode>(aPtr, bPtr + r * inner, zPtr + r * inner, 0, inner);
        }
      });
      return true;
    }
  }
  return false;
}

bool tryRunFastBinaryF32_(kernelspec::ExprOp op, NDArray* a, NDArray* b, kernelspec::ElementwisePlacement pA,
                          const std::vector<LongType>& alignedA, kernelspec::ElementwisePlacement pB,
                          const std::vector<LongType>& alignedB, NDArray* z) {
  if (a->dataType() != DataType::FLOAT32 || b->dataType() != DataType::FLOAT32 || z->dataType() != DataType::FLOAT32) {
    return false;
  }
  if (!idiomIsDenseC_(z) || z->buffer() == b->buffer()) return false;
  switch (op) {
    case kernelspec::ExprOp::ADD:
      return runFastBinaryF32Op_<0>(a, b, pA, alignedA, pB, alignedB, z);
    case kernelspec::ExprOp::SUB:
      return runFastBinaryF32Op_<1>(a, b, pA, alignedA, pB, alignedB, z);
    case kernelspec::ExprOp::MUL:
      return runFastBinaryF32Op_<2>(a, b, pA, alignedA, pB, alignedB, z);
    case kernelspec::ExprOp::DIV:
      return runFastBinaryF32Op_<3>(a, b, pA, alignedA, pB, alignedB, z);
    default:
      return false;
  }
}

// A broadcast operand at its right-aligned shape: dense C strides over that shape (a capability() check
// proves the operand's own buffer is dense C with exactly that many elements), in the row's storage type.
dnnl::memory::desc alignedAlphaDesc(const std::vector<LongType>& alignedShape, dnnl::memory::data_type type) {
  const dnnl::memory::dims dims(alignedShape.begin(), alignedShape.end());
  dnnl::memory::dims strides(dims.size(), 1);
  for (int d = static_cast<int>(dims.size()) - 2; d >= 0; --d) strides[d] = strides[d + 1] * dims[d + 1];
  return dnnl::memory::desc(dims, type, strides);
}

// "" when `operand`, read at `placement` over the result z, is bound the way the descriptors in this file
// bind it: one element; z's own shape; or a dense C-order buffer at its right-aligned shape whose extents
// are 1 or z's. `consumer` and `which` name the primitive and the operand in the reason.
std::string placedOperandRejection(const char* consumer, const char* which, NDArray* operand,
                                   kernelspec::ElementwisePlacement placement,
                                   const std::vector<LongType>& alignedShape, NDArray* z) {
  using kernelspec::ElementwisePlacement;
  const std::string prefix = std::string(consumer) + ": " + which;
  switch (placement) {
    case ElementwisePlacement::SINGLE_ELEMENT:
      return operand->lengthOf() == 1 ? "" : prefix + " read as one element holds more than one";
    case ElementwisePlacement::FULL:
      return operand->isSameShape(z) ? "" : prefix + " read in full is not shaped like the result";
    case ElementwisePlacement::BROADCAST: {
      if (static_cast<int>(alignedShape.size()) != z->rankOf())
        return prefix + "'s right-aligned shape is not at the result's rank";
      LongType alignedLength = 1;
      for (int d = 0; d < z->rankOf(); ++d) {
        const LongType extent = alignedShape[static_cast<size_t>(d)];
        if (extent != 1 && extent != z->sizeAt(d)) return prefix + " does not broadcast to the result";
        alignedLength *= extent;
      }
      if (operand->isEmpty() || alignedLength != operand->lengthOf())
        return prefix + "'s right-aligned shape does not cover it";
      if (!kernelspec::vendorTensorLayoutOf(*operand).isDenseC())
        return prefix + " is bound at its aligned shape, which needs a dense C-order buffer";
      return "";
    }
  }
  return prefix + " has no known placement";
}

// ELEMENTWISE_BINARY/1 BINARY_OP ADD, SUB, MUL and DIV (ADR-0159 G18 part 2): one dnnl::binary,
// a single correctly rounded IEEE f32 operation per element (no MXCSR change), a 16-bit operand
// widened exactly and the result rounded once into its storage, as native's float16 / bfloat16
// arithmetic does, so bit-identical to native's add / subtract / multiply / divide. The four differ only in the algorithm named
// (binaryArithmeticAlgorithm). Either source is FULL, BROADCAST (a dense C-order buffer bound at
// its right-aligned shape) or one broadcast element: oneDNN 3.8.1's
// descriptor rule (src/common/binary.cpp) takes each source extent as 1 or the result's, with at
// least one source at the result's extent on every axis. z may be a itself (dnnl binary runs in
// place on src0 with dst sharing src0's descriptor), never b. Which (op, placement pair) cells
// are served is the registration's (onednnOps.cpp).
struct BinaryArithmeticArtifact {
  dnnl::memory::desc aMd, bMd, zMd;
  dnnl::binary::primitive_desc pd;
  dnnl::binary primitive;
};

// The dnnl::binary algorithm that computes `op`; undef for an op this primitive does not serve.
dnnl::algorithm binaryArithmeticAlgorithm(kernelspec::ExprOp op) {
  switch (op) {
    case kernelspec::ExprOp::ADD: return dnnl::algorithm::binary_add;
    case kernelspec::ExprOp::SUB: return dnnl::algorithm::binary_sub;
    case kernelspec::ExprOp::MUL: return dnnl::algorithm::binary_mul;
    case kernelspec::ExprOp::DIV: return dnnl::algorithm::binary_div;
    default: return dnnl::algorithm::undef;
  }
}

BinaryArithmeticArtifact buildBinaryArithmetic(dnnl::algorithm algorithm, NDArray* a, NDArray* b,
                                               kernelspec::ElementwisePlacement placementA,
                                               const std::vector<LongType>& alignedShapeA,
                                               kernelspec::ElementwisePlacement placementB,
                                               const std::vector<LongType>& alignedShapeB, NDArray* z) {
  BinaryArithmeticArtifact built;
  const dnnl::memory::dims shape = *z->getShapeAsFlatVector();
  const dnnl::memory::data_type type = onednnUtils::storageType(z->dataType());
  switch (placementA) {
    case kernelspec::ElementwisePlacement::SINGLE_ELEMENT: {
      const dnnl::memory::dims ones(shape.size(), 1);
      built.aMd = dnnl::memory::desc(ones, type, onednnUtils::getFormat(*z));
      break;
    }
    case kernelspec::ElementwisePlacement::BROADCAST:
      built.aMd = alignedAlphaDesc(alignedShapeA, type);
      break;
    case kernelspec::ElementwisePlacement::FULL:
      built.aMd = dnnl::memory::desc(shape, type, onednnUtils::getFormat(*a));
      onednnUtils::setBlockStrides(*a, built.aMd);
      break;
  }
  built.zMd = dnnl::memory::desc(shape, type, onednnUtils::getFormat(*z));
  onednnUtils::setBlockStrides(*z, built.zMd);
  switch (placementB) {
    case kernelspec::ElementwisePlacement::SINGLE_ELEMENT: {
      const dnnl::memory::dims ones(shape.size(), 1);
      built.bMd = dnnl::memory::desc(ones, type, onednnUtils::getFormat(*z));
      break;
    }
    case kernelspec::ElementwisePlacement::BROADCAST:
      built.bMd = alignedAlphaDesc(alignedShapeB, type);
      break;
    case kernelspec::ElementwisePlacement::FULL:
      built.bMd = dnnl::memory::desc(shape, type, onednnUtils::getFormat(*b));
      onednnUtils::setBlockStrides(*b, built.bMd);
      break;
  }
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  // In place on src0: dst must carry src0's own descriptor.
  const dnnl::memory::desc& dstMd = z->buffer() == a->buffer() ? built.aMd : built.zMd;
  built.pd = dnnl::binary::primitive_desc(engine, algorithm, built.aMd, built.bMd, dstMd, kernelspec::oneDnnStrictAttr());
  built.primitive = dnnl::binary(built.pd);
  return built;
}

// The ELEMENTWISE_BINARY/1 region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::ElementwiseBinaryRegion& binaryArithmeticRegion(const ResolvedProgramCall& call,
                                                                  kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::ElementwiseBinaryRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeElementwiseBinaryRegion(c); });
}

class OneDnnBinaryArithmeticPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDNN binary arithmetic"; }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::ElementwiseBinaryRegion& region = binaryArithmeticRegion(call, state);
    if (!region.ok()) return region.reason;
    if (region.body != kernelspec::ElementwiseBody::BINARY_OP ||
        binaryArithmeticAlgorithm(region.op) == dnnl::algorithm::undef)
      return "oneDNN binary arithmetic serves only the ADD, SUB, MUL and DIV binary ops";
    if (inputs.size() != 2 || outputs.size() != 1) return "oneDNN binary arithmetic needs (a, b) and one result";
    using kernelspec::ElementwisePlacement;
    NDArray* a = inputs[0];
    NDArray* b = inputs[1];
    NDArray* z = outputs[0];
    if (z->rankOf() < 1 || z->rankOf() > DNNL_MAX_NDIMS)
      return "oneDNN binary arithmetic takes rank 1 to DNNL_MAX_NDIMS (12)";
    // a and b are checked symmetrically: oneDNN's binary primitive documents
    // broadcast semantics for EITHER source (doc/primitives/binary.md), so a
    // need not be FULL.
    switch (region.placements.a) {
      case ElementwisePlacement::SINGLE_ELEMENT:
        if (a->lengthOf() != 1) return "oneDNN binary arithmetic needs a single-element a to hold one element";
        break;
      case ElementwisePlacement::FULL:
        if (!a->isSameShape(z)) return "oneDNN binary arithmetic needs a FULL a shaped like the result";
        break;
      case ElementwisePlacement::BROADCAST: {
        if (static_cast<int>(region.alignedShape0.size()) != z->rankOf())
          return "oneDNN binary arithmetic needs a's right-aligned shape at the result's rank";
        LongType alignedLength = 1;
        for (int d = 0; d < z->rankOf(); ++d) {
          const LongType extent = region.alignedShape0[static_cast<size_t>(d)];
          if (extent != 1 && extent != z->sizeAt(d)) return "oneDNN binary arithmetic: a does not broadcast to the result";
          alignedLength *= extent;
        }
        if (a->isEmpty() || alignedLength != a->lengthOf())
          return "oneDNN binary arithmetic: a's right-aligned shape does not cover a";
        if (!kernelspec::vendorTensorLayoutOf(*a).isDenseC())
          return "oneDNN binary arithmetic binds a broadcast a at its aligned shape, which needs a dense C-order buffer";
        break;
      }
    }
    switch (region.placements.b) {
      case ElementwisePlacement::SINGLE_ELEMENT:
        if (b->lengthOf() != 1) return "oneDNN binary arithmetic needs a single-element b to hold one element";
        break;
      case ElementwisePlacement::FULL:
        if (!b->isSameShape(z)) return "oneDNN binary arithmetic needs a FULL b shaped like the result";
        break;
      case ElementwisePlacement::BROADCAST: {
        if (static_cast<int>(region.alignedShape1.size()) != z->rankOf())
          return "oneDNN binary arithmetic needs b's right-aligned shape at the result's rank";
        LongType alignedLength = 1;
        for (int d = 0; d < z->rankOf(); ++d) {
          const LongType extent = region.alignedShape1[static_cast<size_t>(d)];
          if (extent != 1 && extent != z->sizeAt(d)) return "oneDNN binary arithmetic: b does not broadcast to the result";
          alignedLength *= extent;
        }
        if (b->isEmpty() || alignedLength != b->lengthOf())
          return "oneDNN binary arithmetic: b's right-aligned shape does not cover b";
        if (!kernelspec::vendorTensorLayoutOf(*b).isDenseC())
          return "oneDNN binary arithmetic binds a broadcast b at its aligned shape, which needs a dense C-order buffer";
        break;
      }
    }
    // The row's own storage type (onednnOps.cpp: FLOAT32, plus BFLOAT16 / HALF where this CPU computes them),
    // read off the row the call resolved rather than restated here.
    if (call.results.size() != 1) return "oneDNN binary arithmetic needs exactly one resolved result";
    const DataType rowStorage = call.results[0].type;
    if (a->dataType() != rowStorage || b->dataType() != rowStorage || z->dataType() != rowStorage)
      return "oneDNN binary arithmetic: an operand is not the storage type of the row it resolved";
    if (z->buffer() == b->buffer())
      return "oneDNN binary arithmetic cannot write z over b (dnnl binary runs in place only on src0)";
    if (z->buffer() == a->buffer() && !shape::haveSameShapeAndStrides(z->shapeInfo(), a->shapeInfo()))
      return "oneDNN binary arithmetic writes z over a only when both share one layout";
    // operandRejection's own dense-layout check only applies to an operand
    // bound at its OWN full shape; a BROADCAST/SINGLE_ELEMENT operand was
    // already checked above (its own aligned-shape/dense-C requirement), on
    // either side now. operandRejection takes an initializer_list, not a
    // vector, so the FULL/FULL, FULL/not, not/FULL and neither combinations
    // are four literal calls rather than one built up by push_back.
    const bool aFull = region.placements.a == ElementwisePlacement::FULL;
    const bool bFull = region.placements.b == ElementwisePlacement::FULL;
    constexpr kernelspec::OneDnnTypeCheck kCheck = kernelspec::OneDnnTypeCheck::DATA_TYPE;  // ref_binary.hpp
    if (aFull && bFull) return onednnUtils::operandRejection("ONEDNN BINARY", kCheck, {a, b, z});
    if (aFull) return onednnUtils::operandRejection("ONEDNN BINARY", kCheck, {a, z});
    if (bFull) return onednnUtils::operandRejection("ONEDNN BINARY", kCheck, {b, z});
    return onednnUtils::operandRejection("ONEDNN BINARY", kCheck, {z});
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::ElementwiseBinaryRegion& region = binaryArithmeticRegion(call, state);
    NDArray* a = inputs.at(0);
    NDArray* b = inputs.at(1);
    NDArray* z = outputs.at(0);
    // Never a default-to-add: a mapped row that reached this primitive with an op it does not
    // implement must be impossible, so an unknown body is rejected rather than silently computed
    // as an add.
    const dnnl::algorithm algorithm = binaryArithmeticAlgorithm(region.op);
    if (algorithm == dnnl::algorithm::undef)
      THROW_EXCEPTION("oneDNN binary arithmetic: unsupported elementwise body");
    // Direct parallel IEEE-754 FLOAT32 path for dense C-order full, scalar, row-broadcast,
    // and column-broadcast binary arithmetic: eliminates per-shape dnnl::binary JIT builds on
    // dynamic TTS lengths and fixes oneDNN 3.8.1's 24x scalar ref_binary_t fallback on
    // reverse-broadcast SUB/DIV (where operand swapping is not legal).
    if (tryRunFastBinaryF32_(region.op, a, b, region.placements.a, region.alignedShape0, region.placements.b,
                             region.alignedShape1, z)) {
      return Status::OK;
    }
    // General row-wise SIMD broadcast fallback for outer-product ([...,M,1] op [...,1,N]),
    // strided views, and multi-axis broadcasts before falling through to dnnl::binary JIT builds.
    bool ranGeneral = false;
    switch (region.op) {
      case kernelspec::ExprOp::ADD:
        ranGeneral = sd::ops::helpers::tryFusedAddBroadcastGeneral(*a, *b, *z);
        break;
      case kernelspec::ExprOp::SUB:
        ranGeneral = sd::ops::helpers::tryFusedSubtractBroadcastGeneral(*a, *b, *z);
        break;
      case kernelspec::ExprOp::MUL:
        ranGeneral = sd::ops::helpers::tryFusedMultiplyBroadcastGeneral(*a, *b, *z);
        break;
      case kernelspec::ExprOp::DIV:
        ranGeneral = sd::ops::helpers::tryFusedDivideBroadcastGeneral(*a, *b, *z);
        break;
      default:
        break;
    }
    if (ranGeneral) {
      return Status::OK;
    }
    // oneDNN 3.8.1's x64 JIT (jit_uni_binary_t) only broadcasts SRC_1, never SRC_0:
    // passing a BROADCAST/SINGLE_ELEMENT SRC_0 with a FULL SRC_1 silently falls back to
    // scalar ref_binary_t (~24x slower). For commutative ops (ADD, MUL), swapping (a, b)
    // puts the FULL operand in SRC_0 so jit_uni_binary_t runs directly (matching native's
    // add.cpp / multiply.cpp operand swap on reverse row-broadcast). capability() already
    // rejects z->buffer() == b->buffer(), so swapped execution is never in-place on SRC_0.
    const bool swapCommutative =
        (region.op == kernelspec::ExprOp::ADD || region.op == kernelspec::ExprOp::MUL) &&
        region.placements.a != kernelspec::ElementwisePlacement::FULL &&
        region.placements.b == kernelspec::ElementwisePlacement::FULL;
    NDArray* src0 = swapCommutative ? b : a;
    NDArray* src1 = swapCommutative ? a : b;
    const kernelspec::ElementwisePlacement placement0 = swapCommutative ? region.placements.b : region.placements.a;
    const kernelspec::ElementwisePlacement placement1 = swapCommutative ? region.placements.a : region.placements.b;
    const std::vector<LongType>& aligned0 = swapCommutative ? region.alignedShape1 : region.alignedShape0;
    const std::vector<LongType>& aligned1 = swapCommutative ? region.alignedShape0 : region.alignedShape1;
    const std::string cacheTag = swapCommutative ? "swap" : (z->buffer() == a->buffer() ? "inplace" : "");
    BinaryArithmeticArtifact& artifact = _artifacts.getOrBuild(call, cacheTag, [&]() {
      return buildBinaryArithmetic(algorithm, src0, src1, placement0, aligned0, placement1, aligned1, z);
    });
    auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    dnnl::stream& stream = onednnUtils::threadStream();
    dnnl::memory aMemory(artifact.aMd, engine, src0->buffer());
    dnnl::memory bMemory(artifact.bMd, engine, src1->buffer());
    dnnl::memory zMemory(artifact.pd.dst_desc(), engine, z->buffer());
    const onednnUtils::ElementwiseTeamScope team(z->lengthOf());
    artifact.primitive.execute(stream, {{DNNL_ARG_SRC_0, aMemory}, {DNNL_ARG_SRC_1, bMemory}, {DNNL_ARG_DST, zMemory}});
    stream.wait();
    return Status::OK;
  }

 private:
  kernelspec::DelegationArtifactCache<BinaryArithmeticArtifact> _artifacts;
};

// ELEMENTWISE_BINARY/1 IDIOM PRELU: one dnnl::prelu_forward per call, z = max(0, x) + alpha * min(0, x)
// with alpha's extents 1 or x's (doc/primitives/prelu.md). x is FULL; alpha is FULL, BROADCAST (a dense
// C-order buffer bound at its right-aligned shape, helpers::preluAlphaShape's reshaped alpha) or one
// element. z may be x itself (the primitive runs in place on src), never alpha.
struct PreluArtifact {
  dnnl::memory::desc xMd, alphaMd, zMd;
  dnnl::prelu_forward::primitive_desc pd;
  dnnl::prelu_forward primitive;
};

PreluArtifact buildPrelu(NDArray* x, NDArray* alpha, kernelspec::ElementwisePlacement alphaPlacement,
                         const std::vector<LongType>& alphaAlignedShape, NDArray* z) {
  PreluArtifact built;
  const dnnl::memory::dims shape = *z->getShapeAsFlatVector();
  const dnnl::memory::data_type type = onednnUtils::storageType(z->dataType());
  built.xMd = dnnl::memory::desc(shape, type, onednnUtils::getFormat(*x));
  onednnUtils::setBlockStrides(*x, built.xMd);
  switch (alphaPlacement) {
    case kernelspec::ElementwisePlacement::SINGLE_ELEMENT: {
      const dnnl::memory::dims ones(shape.size(), 1);
      built.alphaMd = dnnl::memory::desc(ones, type, onednnUtils::getFormat(*z));
      break;
    }
    case kernelspec::ElementwisePlacement::BROADCAST:
      built.alphaMd = alignedAlphaDesc(alphaAlignedShape, type);
      break;
    case kernelspec::ElementwisePlacement::FULL:
      built.alphaMd = dnnl::memory::desc(shape, type, onednnUtils::getFormat(*alpha));
      onednnUtils::setBlockStrides(*alpha, built.alphaMd);
      break;
  }
  built.zMd = dnnl::memory::desc(shape, type, onednnUtils::getFormat(*z));
  onednnUtils::setBlockStrides(*z, built.zMd);
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  // In place on src: dst must carry src's own descriptor.
  const dnnl::memory::desc& dstMd = z->buffer() == x->buffer() ? built.xMd : built.zMd;
  built.pd = dnnl::prelu_forward::primitive_desc(engine, dnnl::prop_kind::forward_inference, built.xMd, built.alphaMd,
                                                 dstMd, kernelspec::oneDnnStrictAttr());
  built.primitive = dnnl::prelu_forward(built.pd);
  return built;
}

// The ELEMENTWISE_BINARY/1 IDIOM region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::ElementwiseBinaryRegion& binaryIdiomRegion(const ResolvedProgramCall& call,
                                                             kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::ElementwiseBinaryRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeBinaryIdiomRegion(c); });
}

class OneDnnPreluPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDNN prelu"; }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::ElementwiseBinaryRegion& region = binaryIdiomRegion(call, state);
    if (!region.ok()) return region.reason;
    if (region.idiom != kernelspec::BinaryIdiom::PRELU) return "oneDNN prelu serves only the PRELU idiom";
    if (inputs.size() != 2 || outputs.size() != 1) return "oneDNN prelu needs (x, alpha) and one result";
    NDArray* x = inputs[0];
    NDArray* alpha = inputs[1];
    NDArray* z = outputs[0];
    if (region.placements.a != kernelspec::ElementwisePlacement::FULL)
      return "oneDNN prelu reads x at the result's own shape";
    const std::string placedX =
        placedOperandRejection("oneDNN prelu", "x", x, region.placements.a, region.alignedShape0, z);
    if (!placedX.empty()) return placedX;
    const std::string placedAlpha =
        placedOperandRejection("oneDNN prelu", "alpha", alpha, region.placements.b, region.alignedShape1, z);
    if (!placedAlpha.empty()) return placedAlpha;
    if (call.results.size() != 1) return "oneDNN prelu needs exactly one resolved result";
    const DataType rowStorage = call.results[0].type;
    if (x->dataType() != rowStorage || alpha->dataType() != rowStorage || z->dataType() != rowStorage)
      return "oneDNN prelu: an operand is not the storage type of the row it resolved";
    if (z->buffer() == alpha->buffer()) return "oneDNN prelu cannot write z over alpha (it runs in place only on src)";
    if (z->buffer() == x->buffer() && !shape::haveSameShapeAndStrides(z->shapeInfo(), x->shapeInfo()))
      return "oneDNN prelu writes z over x only when both share one layout";
    if (region.placements.b == kernelspec::ElementwisePlacement::FULL)
      return onednnUtils::operandRejection("ONEDNN PRELU", kernelspec::OneDnnTypeCheck::DATA_TYPE, {x, alpha, z});
    return onednnUtils::operandRejection("ONEDNN PRELU", kernelspec::OneDnnTypeCheck::DATA_TYPE, {x, z});
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::ElementwiseBinaryRegion& region = binaryIdiomRegion(call, state);
    NDArray* x = inputs.at(0);
    NDArray* alpha = inputs.at(1);
    NDArray* z = outputs.at(0);
    const std::string inPlace = z->buffer() == x->buffer() ? "inplace" : "";
    PreluArtifact& artifact = _artifacts.getOrBuild(call, inPlace, [&]() {
      return buildPrelu(x, alpha, region.placements.b, region.alignedShape1, z);
    });
    auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    dnnl::stream& stream = onednnUtils::threadStream();
    dnnl::memory xMemory(artifact.xMd, engine, x->buffer());
    dnnl::memory alphaMemory(artifact.alphaMd, engine, alpha->buffer());
    dnnl::memory zMemory(artifact.pd.dst_desc(), engine, z->buffer());
    // The vendor op alone: its edges are declared on the row (onednnOps.cpp). Gradual underflow on the calling
    // thread, as runEltwiseForward: a SEQ runtime runs the kernel here, and every pool share already takes it in
    // mkldnnUtils.cpp's runShare, so the declared edges state the vendor under native's own subnormal handling.
    const graph::CpuIslandNativeMathScope nativeMath;
    const onednnUtils::ElementwiseTeamScope team(z->lengthOf());
    artifact.primitive.execute(stream,
                               {{DNNL_ARG_SRC, xMemory}, {DNNL_ARG_WEIGHTS, alphaMemory}, {DNNL_ARG_DST, zMemory}});
    stream.wait();
    return Status::OK;
  }

 private:
  kernelspec::DelegationArtifactCache<PreluArtifact> _artifacts;
};

// CAST/1 (ADR-0141): one dnnl::reorder per call, converting the forwarded
// input's storage into the output's storage at identical shape -- a plain
// dtype-converting copy, matching projectCastRegion's own contract
// (RowDispatch.cpp: a cast never broadcasts, same shape on both sides,
// proved at classification time by describeCast's kernelExprCopyRead).
// castProgram (KernelSpec.cpp) classifies every cross-type pair as
// CastStep::NARROW regardless of direction -- that name covers widening
// and narrowing alike, there being no other non-identity program step.
// Which (from, to) pairs this primitive serves is castPairRejection below;
// onednnOps.cpp registers a row for exactly the pairs it admits.
struct CastArtifact {
  dnnl::memory::desc xMd, zMd;
  dnnl::reorder::primitive_desc pd;
  dnnl::reorder primitive;
};

// The element a cast's source is read as. The primitive memory API spells no
// boolean element (OneDnnElements.h: dnnl_boolean is the Graph API's), so a
// BOOL source is bound as the unsigned byte it is stored in; every other
// source is the storage table's.
dnnl::memory::data_type castSourceElement(DataType type) {
  return type == DataType::BOOL ? dnnl::memory::data_type::u8 : onednnUtils::storageType(type);
}

// An element the CPU reorder converts and this primitive serves: an integer the primitive memory API
// stores (UINT8, INT8, INT32), FLOAT32, and BFLOAT16 / HALF only where the effective ISA computes them
// (kernelspec::oneDnnIsaComputes; the JIT reorder converts a 16-bit float only on the matching
// instructions, jit_uni_reorder.cpp:200-203); BOOL as a SOURCE only, read as the u8 it is stored in.
// The storage table maps three more floats and none is served: DOUBLE (oneDNN doc
// programming_model/data_types.md: "f64 configuration is not available for the CPU engine") and the two
// FLOAT8 formats (converted only through AMX emulation and never to or from u8 / s8,
// jit_uni_reorder.cpp:193-206). oneDnnIsaComputes is false for all three.
bool castElementAdmitted(DataType type, bool source) {
  if (type == DataType::BOOL) return source;
  if (!kernelspec::oneDnnMemoryStorageMapped(type)) return false;
  return !kernelspec::elementTypeInfo(type).isFloat() ||
         kernelspec::oneDnnIsaComputes(type, kernelspec::OneDnnTypeCheck::DATA_TYPE);
}
bool castSourceAdmitted(DataType type) { return castElementAdmitted(type, true); }
bool castResultAdmitted(DataType type) { return castElementAdmitted(type, false); }

// "" when a reorder serves the (from, to) cast, otherwise why not. This is the ONE rule for which pairs
// the primitive takes: onednnOps.cpp registers a CAST row for exactly the candidate pairs
// OneDnnCastPrimitive::capability admits (it asks with a call that carries no operands, which
// capability answers from this rule alone), and capability holds every executing call to it again, so
// a registered row is never one the primitive declines.
//
// Both sides must be elements the reorder serves (castElementAdmitted), and the pair must be either
//   * exact -- kernelspec::conversionIsExact(from, to): every source value is a value of the
//     destination, so any correct conversion returns native's bits, with no rounding, saturation or
//     NaN case to reconcile. Native's cast (ops/declarable/generic/datatypes/cast.cpp:58-84 ->
//     helpers::assign, helpers/cpu/assign.cpp:34-77 -> loops/type_conversions.h:68-78 and
//     types/saturating_cast.h:155-169) is a plain static_cast for every pair outside float -> integer.
//     These are BOOL / UINT8 / INT8 into a wider integer or a float that holds them, and HALF /
//     BFLOAT16 into FLOAT32. oneDNN's reorder performs them with the JIT kernel's widening to f32
//     (vpmovzxwd + vpslld for bf16, vcvtph2ps for f16, vpmovsxbd / vpmovzxbd + vcvtdq2ps for s8 / u8:
//     jit_uni_reorder.cpp:287-331 and 598-624) and its s32 and u8 / s8 destinations (:388-395, :436-
//     460; a BOOL value of 0 or 1 is untouched by the s8 clamp at :448), all exact; or
//   * a float narrowing that rounds ONCE, to nearest even, on both sides. Native widens the source to
//     f32 (exact: conversionIsExact(from, FLOAT32)) and rounds once into the destination:
//     cpu_float2ihalf_rn for HALF (types/float16.h:138-205 -- IEEE overflow to infinity from
//     0x477ff000, a signed zero up to 2^-25, ties to even) and the 0x7fff + lsb bias add for
//     BFLOAT16 (types/bfloat16.h:219-243); HALF <-> BFLOAT16 is the same widen-then-round
//     (types/types_impl.h:29-35). The reorder widens identically (cvt2ps, jit_uni_reorder.cpp:
//     287-331) and rounds once with vcvtps2ph under the MXCSR mode, nearest even by default
//     (:385 and :679; oneDNN doc data_types.md:108), or vcvtneps2bf16 (:359-365 and :652-659), the
//     bf16 instruction oneDnnIsaComputes(BFLOAT16) requires. Where an f32 subnormal survives as a bf16
//     subnormal (FLOAT32 into BFLOAT16 shares the exponent field), oneDNN's conversion may flush it to
//     zero (src/common/bfloat16.cpp:27-33) where native keeps it (types/bfloat16.h:238-242): the
//     vendor's convention, a reported difference, never a decline (user ruling 2026-11-25); or
//   * an integer f32 does not hold (INT32) into a float. The reorder converts it to f32 first
//     (vcvtdq2ps, nearest even at 24 bits) and then f32 into the destination.
//       - Into FLOAT32 that is the cast's one rounding, the same as native's static_cast.
//       - Into HALF the second rounding is unobservable: the only integers f32 rounds are above 2^24,
//         far past HALF's range, so both steps overflow alike. Native's float16(int) is the same
//         static_cast<float> followed by one rounding (types/float16.h:289-303).
//       - Into BFLOAT16 the two sides differ. bfloat16 shares f32's range, so an integer above 2^24 is
//         in range. Native rounds it ONCE: to odd into f32, then to nearest even into bfloat16
//         (floatForNarrowing, types/round_to_odd.h:75-89; bfloat16(int), types/bfloat16.h:117-132). The
//         reorder rounds it TWICE to nearest even (vcvtdq2ps, then vcvtneps2bf16 at 8 bits), which
//         lands on the neighbouring bfloat16 value whenever the first rounding produces a bfloat16
//         midpoint: 2^25 + 2^17 + 1 is 0x4c01 natively and 0x4c00 through the reorder. That is one
//         bfloat16 step for a source magnitude of at least 2^24 and nothing below it: the vendor's
//         convention, declared on the row's mapping (onednnOps.cpp, oneDnnInt32ToBf16CastEdges) under
//         the vendor-op ruling of 2026-11-28, a reported difference, never a decline.
// Every other pair is declined: those conversions are different functions, not one function with a
// different edge. A float into an integer: native truncates toward zero, maps NaN to 0 and clamps
// (types/saturating_cast.h:24-28) where the reorder rounds to nearest and saturates (vcvtps2dq and the
// saturating pack, jit_uni_reorder.cpp:436-460). An integer that narrows or changes signedness:
// native's static_cast wraps, the reorder saturates.
std::string castPairRejection(DataType from, DataType to) {
  if (from == to) return "oneDNN reorder cast: an identity cast has no conversion to make";
  if (!castSourceAdmitted(from))
    return "oneDNN reorder cast: " + DataTypeUtils::asString(from) + " is not a source the CPU reorder converts here";
  if (!castResultAdmitted(to))
    return "oneDNN reorder cast: " + DataTypeUtils::asString(to) + " is not a result the CPU reorder converts here";
  if (kernelspec::conversionIsExact(from, to)) return "";
  // Into a float: a float narrowing, or an integer / BOOL the float does not hold exactly. Both sides round to
  // nearest even; INT32 into BFLOAT16 differs by the reorder's second rounding, which its mapping declares.
  if (kernelspec::elementTypeInfo(to).isFloat()) return "";
  return "oneDNN reorder cast: " + DataTypeUtils::asString(from) + " -> " + DataTypeUtils::asString(to) +
         " truncates or wraps natively where the reorder rounds or saturates";
}

CastArtifact buildCast(DataType from, DataType to, NDArray* x, NDArray* z, bool allowEmpty) {
  CastArtifact built;
  const dnnl::memory::dims shape = *x->getShapeAsFlatVector();
  built.xMd = dnnl::memory::desc(shape, castSourceElement(from), onednnUtils::getFormat(*x));
  onednnUtils::setBlockStrides(*x, built.xMd);
  built.zMd = dnnl::memory::desc(shape, onednnUtils::storageType(to), onednnUtils::getFormat(*z));
  onednnUtils::setBlockStrides(*z, built.zMd);
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  const dnnl::primitive_attr attr = kernelspec::oneDnnStrictAttr();
  built.pd = dnnl::reorder::primitive_desc(engine, built.xMd, engine, built.zMd, attr, allowEmpty);
  // A probe (allowEmpty) only reads which implementation the descriptor selected; the kernel is
  // generated once, when run() builds the primitive.
  if (!allowEmpty) built.primitive = dnnl::reorder(built.pd);
  return built;
}

bool canRunFastDenseCast_(DataType from, DataType to, NDArray* x, NDArray* z) {
  if (!idiomIsDenseC_(x) || !idiomIsDenseC_(z) || x->buffer() == z->buffer()) return false;
  if (to == DataType::FLOAT32) {
    return from == DataType::UINT8 || from == DataType::INT8 || from == DataType::BOOL ||
           from == DataType::INT32 || from == DataType::HALF || from == DataType::BFLOAT16;
  }
  if (to == DataType::INT32) {
    return from == DataType::UINT8 || from == DataType::INT8 || from == DataType::BOOL;
  }
  return false;
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static __attribute__((target("avx2"))) void idiomCastU8ToF32Avx2_(const uint8_t* src, float* dst, LongType s,
                                                                  LongType e) {
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)));
    _mm256_storeu_ps(dst + i + 8, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(b, 8))));
  }
  for (; i + 8 <= e; i += 8) {
    const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)));
  }
  for (; i < e; ++i) dst[i] = static_cast<float>(src[i]);
}

static __attribute__((target("avx2"))) void idiomCastI8ToF32Avx2_(const int8_t* src, float* dst, LongType s,
                                                                  LongType e) {
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)));
    _mm256_storeu_ps(dst + i + 8, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b, 8))));
  }
  for (; i + 8 <= e; i += 8) {
    const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)));
  }
  for (; i < e; ++i) dst[i] = static_cast<float>(src[i]);
}

static __attribute__((target("avx2"))) void idiomCastI32ToF32Avx2_(const int32_t* src, float* dst, LongType s,
                                                                   LongType e) {
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
    _mm256_storeu_ps(dst + i + 8,
                     _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 8))));
  }
  for (; i + 8 <= e; i += 8) {
    _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
  }
  for (; i < e; ++i) dst[i] = static_cast<float>(src[i]);
}

static __attribute__((target("avx2"))) void idiomCastBf16ToF32Avx2_(const uint16_t* src, float* dst, LongType s,
                                                                    LongType e) {
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8));
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h0), 16)));
    _mm256_storeu_ps(dst + i + 8, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h1), 16)));
  }
  for (; i + 8 <= e; i += 8) {
    const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h0), 16)));
  }
  for (; i < e; ++i) {
    const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
    std::memcpy(dst + i, &bits, sizeof(float));
  }
}

static __attribute__((target("avx2,f16c"))) void idiomCastHalfToF32Avx2F16c_(const uint16_t* src16,
                                                                             const float16* srcH, float* dst,
                                                                             LongType s, LongType e) {
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src16 + i));
    const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src16 + i + 8));
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h0));
    _mm256_storeu_ps(dst + i + 8, _mm256_cvtph_ps(h1));
  }
  for (; i + 8 <= e; i += 8) {
    const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src16 + i));
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h0));
  }
  for (; i < e; ++i) dst[i] = static_cast<float>(srcH[i]);
}

static __attribute__((target("avx2"))) void idiomCastU8ToI32Avx2_(const uint8_t* src, int32_t* dst, LongType s,
                                                                  LongType e) {
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_cvtepu8_epi32(b));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 8), _mm256_cvtepu8_epi32(_mm_srli_si128(b, 8)));
  }
  for (; i + 8 <= e; i += 8) {
    const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_cvtepu8_epi32(b));
  }
  for (; i < e; ++i) dst[i] = static_cast<int32_t>(src[i]);
}

static __attribute__((target("avx2"))) void idiomCastI8ToI32Avx2_(const int8_t* src, int32_t* dst, LongType s,
                                                                  LongType e) {
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_cvtepi8_epi32(b));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 8), _mm256_cvtepi8_epi32(_mm_srli_si128(b, 8)));
  }
  for (; i + 8 <= e; i += 8) {
    const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_cvtepi8_epi32(b));
  }
  for (; i < e; ++i) dst[i] = static_cast<int32_t>(src[i]);
}
#elif defined(__aarch64__)
static void idiomCastU8ToF32Neon_(const uint8_t* src, float* dst, LongType s, LongType e) {
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const uint8x16_t b = vld1q_u8(src + i);
    const uint16x8_t lo16 = vmovl_u8(vget_low_u8(b));
    const uint16x8_t hi16 = vmovl_u8(vget_high_u8(b));
    vst1q_f32(dst + i, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))));
    vst1q_f32(dst + i + 4, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))));
    vst1q_f32(dst + i + 8, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))));
    vst1q_f32(dst + i + 12, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))));
  }
  for (; i < e; ++i) dst[i] = static_cast<float>(src[i]);
}

static void idiomCastI8ToF32Neon_(const int8_t* src, float* dst, LongType s, LongType e) {
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const int8x16_t b = vld1q_s8(src + i);
    const int16x8_t lo16 = vmovl_s8(vget_low_s8(b));
    const int16x8_t hi16 = vmovl_s8(vget_high_s8(b));
    vst1q_f32(dst + i, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))));
    vst1q_f32(dst + i + 4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))));
    vst1q_f32(dst + i + 8, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))));
    vst1q_f32(dst + i + 12, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))));
  }
  for (; i < e; ++i) dst[i] = static_cast<float>(src[i]);
}

static void idiomCastI32ToF32Neon_(const int32_t* src, float* dst, LongType s, LongType e) {
  LongType i = s;
  for (; i + 8 <= e; i += 8) {
    vst1q_f32(dst + i, vcvtq_f32_s32(vld1q_s32(src + i)));
    vst1q_f32(dst + i + 4, vcvtq_f32_s32(vld1q_s32(src + i + 4)));
  }
  for (; i + 4 <= e; i += 4) vst1q_f32(dst + i, vcvtq_f32_s32(vld1q_s32(src + i)));
  for (; i < e; ++i) dst[i] = static_cast<float>(src[i]);
}

static void idiomCastBf16ToF32Neon_(const uint16_t* src, float* dst, LongType s, LongType e) {
  LongType i = s;
  for (; i + 8 <= e; i += 8) {
    const uint16x8_t h = vld1q_u16(src + i);
    vst1q_f32(dst + i, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h)), 16)));
    vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h)), 16)));
  }
  for (; i < e; ++i) {
    const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
    std::memcpy(dst + i, &bits, sizeof(float));
  }
}

static void idiomCastU8ToI32Neon_(const uint8_t* src, int32_t* dst, LongType s, LongType e) {
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const uint8x16_t b = vld1q_u8(src + i);
    const uint16x8_t lo16 = vmovl_u8(vget_low_u8(b));
    const uint16x8_t hi16 = vmovl_u8(vget_high_u8(b));
    vst1q_s32(dst + i, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo16))));
    vst1q_s32(dst + i + 4, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(lo16))));
    vst1q_s32(dst + i + 8, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi16))));
    vst1q_s32(dst + i + 12, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(hi16))));
  }
  for (; i < e; ++i) dst[i] = static_cast<int32_t>(src[i]);
}

static void idiomCastI8ToI32Neon_(const int8_t* src, int32_t* dst, LongType s, LongType e) {
  LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const int8x16_t b = vld1q_s8(src + i);
    const int16x8_t lo16 = vmovl_s8(vget_low_s8(b));
    const int16x8_t hi16 = vmovl_s8(vget_high_s8(b));
    vst1q_s32(dst + i, vmovl_s16(vget_low_s16(lo16)));
    vst1q_s32(dst + i + 4, vmovl_s16(vget_high_s16(lo16)));
    vst1q_s32(dst + i + 8, vmovl_s16(vget_low_s16(hi16)));
    vst1q_s32(dst + i + 12, vmovl_s16(vget_high_s16(hi16)));
  }
  for (; i < e; ++i) dst[i] = static_cast<int32_t>(src[i]);
}
#endif

bool tryRunFastDenseCast_(DataType from, DataType to, NDArray* x, NDArray* z) {
  if (!canRunFastDenseCast_(from, to, x, z)) return false;
  const LongType n = z->lengthOf();
  if (n <= 0) return true;
  if (to == DataType::FLOAT32) {
    float* dst = static_cast<float*>(z->buffer());
    switch (from) {
      case DataType::UINT8:
      case DataType::BOOL: {
        const auto* src = static_cast<const uint8_t*>(x->buffer());
        idiomRunSpinOrParallel_(n, n, [&](LongType s, LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          if (idiomHasAvx2_()) {
            idiomCastU8ToF32Avx2_(src, dst, s, e);
            return;
          }
#elif defined(__aarch64__)
          idiomCastU8ToF32Neon_(src, dst, s, e);
          return;
#endif
          PRAGMA_OMP_SIMD
          for (LongType i = s; i < e; ++i) dst[i] = static_cast<float>(src[i]);
        });
        return true;
      }
      case DataType::INT8: {
        const auto* src = static_cast<const int8_t*>(x->buffer());
        idiomRunSpinOrParallel_(n, n, [&](LongType s, LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          if (idiomHasAvx2_()) {
            idiomCastI8ToF32Avx2_(src, dst, s, e);
            return;
          }
#elif defined(__aarch64__)
          idiomCastI8ToF32Neon_(src, dst, s, e);
          return;
#endif
          PRAGMA_OMP_SIMD
          for (LongType i = s; i < e; ++i) dst[i] = static_cast<float>(src[i]);
        });
        return true;
      }
      case DataType::INT32: {
        const auto* src = static_cast<const int32_t*>(x->buffer());
        idiomRunSpinOrParallel_(n, n, [&](LongType s, LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          if (idiomHasAvx2_()) {
            idiomCastI32ToF32Avx2_(src, dst, s, e);
            return;
          }
#elif defined(__aarch64__)
          idiomCastI32ToF32Neon_(src, dst, s, e);
          return;
#endif
          PRAGMA_OMP_SIMD
          for (LongType i = s; i < e; ++i) dst[i] = static_cast<float>(src[i]);
        });
        return true;
      }
      case DataType::BFLOAT16: {
        const auto* src = static_cast<const uint16_t*>(x->buffer());
        idiomRunSpinOrParallel_(n, n, [&](LongType s, LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          if (idiomHasAvx2_()) {
            idiomCastBf16ToF32Avx2_(src, dst, s, e);
            return;
          }
#elif defined(__aarch64__)
          idiomCastBf16ToF32Neon_(src, dst, s, e);
          return;
#endif
          for (LongType i = s; i < e; ++i) {
            const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
            std::memcpy(dst + i, &bits, sizeof(float));
          }
        });
        return true;
      }
      case DataType::HALF: {
        const auto* src16 = static_cast<const uint16_t*>(x->buffer());
        const auto* srcH = static_cast<const float16*>(x->buffer());
        idiomRunSpinOrParallel_(n, n, [&](LongType s, LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          if (idiomHasAvx2F16c_()) {
            idiomCastHalfToF32Avx2F16c_(src16, srcH, dst, s, e);
            return;
          }
#elif defined(__aarch64__)
          LongType i = s;
          for (; i + 4 <= e; i += 4) {
            float16x4_t h4 = vreinterpret_f16_u16(vld1_u16(src16 + i));
            vst1q_f32(dst + i, vcvt_f32_f16(h4));
          }
          for (; i < e; ++i) dst[i] = static_cast<float>(srcH[i]);
          return;
#endif
          for (LongType i = s; i < e; ++i) dst[i] = static_cast<float>(srcH[i]);
        });
        return true;
      }
      default:
        return false;
    }
  }
  if (to == DataType::INT32) {
    int32_t* dst = static_cast<int32_t*>(z->buffer());
    if (from == DataType::UINT8 || from == DataType::BOOL) {
      const auto* src = static_cast<const uint8_t*>(x->buffer());
      idiomRunSpinOrParallel_(n, n, [&](LongType s, LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (idiomHasAvx2_()) {
          idiomCastU8ToI32Avx2_(src, dst, s, e);
          return;
        }
#elif defined(__aarch64__)
        idiomCastU8ToI32Neon_(src, dst, s, e);
        return;
#endif
        PRAGMA_OMP_SIMD
        for (LongType i = s; i < e; ++i) dst[i] = static_cast<int32_t>(src[i]);
      });
      return true;
    }
    if (from == DataType::INT8) {
      const auto* src = static_cast<const int8_t*>(x->buffer());
      idiomRunSpinOrParallel_(n, n, [&](LongType s, LongType e) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (idiomHasAvx2_()) {
          idiomCastI8ToI32Avx2_(src, dst, s, e);
          return;
        }
#elif defined(__aarch64__)
        idiomCastI8ToI32Neon_(src, dst, s, e);
        return;
#endif
        PRAGMA_OMP_SIMD
        for (LongType i = s; i < e; ++i) dst[i] = static_cast<int32_t>(src[i]);
      });
      return true;
    }
  }
  return false;
}

// The CAST/1 region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::CastRegionCall& castRegion(const ResolvedProgramCall& call, kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::CastRegionCall>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeCastRegion(c); });
}

class OneDnnCastPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDNN reorder (cast)"; }

  // The pair rule (castPairRejection) is asked first. onednnOps.cpp registers a CAST row for exactly the
  // pairs it admits by calling this with a call that carries no operands, which is answered from the
  // rule alone; an executing call is held to the same rule, then to the layout and implementation
  // checks only its operands can answer.
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::CastRegionCall& region = castRegion(call, state);
    if (!region.ok()) return region.reason;
    const std::string pairRejection = castPairRejection(region.from, region.to);
    if (!pairRejection.empty()) return pairRejection;
    if (inputs.empty() && outputs.empty()) return "";
    if (inputs.size() != 1 || outputs.size() != 1) return "oneDNN reorder cast needs one input and one output";
    NDArray* x = inputs[0];
    NDArray* z = outputs[0];
    if (x->dataType() != region.from || z->dataType() != region.to)
      return "oneDNN reorder cast: operand dtype disagrees with the resolved (from, to) pair";
    if (!x->isSameShape(z)) return "oneDNN reorder cast needs identical input/output shape";
    if (x->rankOf() < 1 || x->rankOf() > DNNL_MAX_NDIMS)
      return "oneDNN reorder cast takes rank 1 to DNNL_MAX_NDIMS (12)";
    // Two rules, one per side: a cast's source and result differ in type, and the source may be BOOL,
    // which the reorder only reads (castSourceAdmitted), so the common rule's one shared compute type
    // describes neither side. Both sides take any view setBlockStrides describes (STRIDED, no zero
    // stride -- the rules' defaults); the result's type is the pair's own, which castPairRejection
    // admitted above.
    kernelspec::VendorOperandRule source;
    source.vendor = "ONEDNN CAST source";
    source.storageMapped = &castSourceAdmitted;
    const std::string sourceRejection = kernelspec::vendorOperandRejection(source, {x});
    if (!sourceRejection.empty()) return sourceRejection;
    const std::string resultRejection = onednnUtils::operandRejection("ONEDNN CAST", {z}, 1, DNNL_MAX_NDIMS, {region.to});
    if (!resultRejection.empty()) return resultRejection;
    // Dense C-order exact/RNE widening pairs are served directly in run() and guaranteed
    // supported by oneDNN plain-to-plain reorder, so skip the per-call primitive_desc probe.
    if (canRunFastDenseCast_(region.from, region.to, x, z)) return "";
    // The library must have a reorder for this pair at these strides. Which implementation it selects (a JIT
    // kernel, or the reference "simple:any" reorder, whose -0 -> +0 and faithfully rounded 16-bit
    // conversions are the vendor's convention, a reported difference) is not an admission question.
    const CastArtifact probe = buildCast(region.from, region.to, x, z, /*allowEmpty=*/true);
    if (probe.pd.get(true) == nullptr) return "this oneDNN build has no reorder for this cast";
    return "";
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::CastRegionCall& region = castRegion(call, state);
    NDArray* x = inputs.at(0);
    NDArray* z = outputs.at(0);
    if (tryRunFastDenseCast_(region.from, region.to, x, z)) return Status::OK;
    CastArtifact& artifact = _artifacts.getOrBuild(
        call, "", [&]() { return buildCast(region.from, region.to, x, z, /*allowEmpty=*/false); });
    auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    dnnl::stream& stream = onednnUtils::threadStream();
    dnnl::memory xMemory(artifact.xMd, engine, x->buffer());
    dnnl::memory zMemory(artifact.zMd, engine, z->buffer());
    const onednnUtils::ElementwiseTeamScope team(z->lengthOf());
    artifact.primitive.execute(stream, xMemory, zMemory);
    stream.wait();
    return Status::OK;
  }

 private:
  kernelspec::DelegationArtifactCache<CastArtifact> _artifacts;
};

}  // namespace

kernelspec::VendorPrimitive& oneDnnBinaryArithmeticPrimitive() {
  static OneDnnBinaryArithmeticPrimitive primitive;
  return primitive;
}

kernelspec::VendorPrimitive& oneDnnCastPrimitive() {
  static OneDnnCastPrimitive primitive;
  return primitive;
}

kernelspec::VendorPrimitive& oneDnnPreluPrimitive() {
  static OneDnnPreluPrimitive primitive;
  return primitive;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
