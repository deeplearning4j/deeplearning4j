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
// @author Adam Gibson
//
// Flash Attention Helper - Optimized with workspace buffers to eliminate allocation overhead
// Key optimizations:
// 1. Workspace buffer pool - reuses memory across calls
// 2. Minimized permute/reshape operations
// 3. Direct output to user buffers where possible
//

#include <config.h>
#include <helpers/FlashAttentionHelper.h>
#include <helpers/AttentionForwardRoute.h>
#include <helpers/AttentionWorkspace.h>
#include <helpers/AttentionCacheWindow.h>
#include <execution/KernelStatusRecord.h>
#include <helpers/BlasHelper.h>
#include <helpers/MmulHelper.h>
#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
#include <dnnl.hpp>
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
#include <dnnl_threadpool.hpp>
#endif
#endif
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/declarable/helpers/dropout.h>
#include <ops/declarable/helpers/kv_cache_quantize.h>
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <system/Environment.h>
#include <system/env_functions.h>
#include <system/type_boilerplate.h>
#include <math/templatemath.h>
#include <ops/op_types.h>
#include <graph/DspDeviceDispatch.h>
#include <atomic>
#include <chrono>
#include <cstring>
#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <limits>
#if defined(__x86_64__) || defined(_M_X64)
#include <helpers/cpu/x86_cpu_features.h>
#include <immintrin.h>
#endif

namespace sd {

namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);

static thread_local uint64_t tl_flashAttnReadOnlyBiasEpoch = 0;
static std::atomic<uint64_t> g_flashAttnReadOnlyBiasEpochGen{1};

uint64_t beginFlashAttnReadOnlyBiasEpoch() {
  const uint64_t prev = tl_flashAttnReadOnlyBiasEpoch;
  tl_flashAttnReadOnlyBiasEpoch = g_flashAttnReadOnlyBiasEpochGen.fetch_add(1, std::memory_order_relaxed);
  return prev;
}

void endFlashAttnReadOnlyBiasEpoch(uint64_t prev) {
  tl_flashAttnReadOnlyBiasEpoch = prev;
}
}  // namespace detail

namespace {

template <typename Fn>
static void faRunSpinOrParallelTad_(LongType workItems, LongType totalElems, Fn&& fn) {
  if (workItems <= 1 || totalElems <= 4096) {
    if (workItems > 0) fn(0, workItems);
    return;
  }
  const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const LongType physMax = std::min<LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int tid, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = tid * base + (tid < rem ? tid : rem);
    const LongType en = st + base + (tid < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalElems <= 65536) {
    const int workers = static_cast<int>(std::min<LongType>({workItems, physMax, 8, std::max<LongType>(2, totalElems / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int workers = static_cast<int>(std::min<LongType>({workItems, physMax, std::max<LongType>(2, totalElems / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(func, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}

// Use the framework's storage-to-accumulator policy instead of a backend-local type list.
template <typename T>
struct HostAttentionAcc {
  using type = typename simdOps::AggregateType<T>::type;
};

// The host lane of graph/kernelspec/OnlineSoftmaxTemplates.h: AccT scalars with std::exp as the
// softmax exponential. The masked score, row max, weights and inverse mass below come from those
// templates, shared with the CUDA, Triton and Vulkan attention lanes.
template <typename AccT>
struct HostSoftmaxExp {
  AccT operator()(AccT x) const { return std::exp(x); }
};
template <>
struct HostSoftmaxExp<float> {
  float operator()(float x) const { return sd::math::sd_expf_raw(x); }
};
template <typename AccT>
using HostSoftmaxLane = kernelspec::ScalarSoftmaxLane<AccT, HostSoftmaxExp<AccT>>;

// The dtype the direct attention kernels read an additive bias in. A native float bias
// (SD_FLOAT_TYPES) is read in its own storage dtype and converted straight to AccT, as the
// compiled attention row programs read it (io.read in the bias's storage, widened to compute):
// a FLOAT bias on a HALF query is added at FLOAT precision, never rounded to HALF first. Any other
// bias (integer/bool masks, FP8) is converted to the query's accumulator dtype --
// HostAttentionAcc / FlashAccType: DOUBLE for a DOUBLE query, FLOAT32 otherwise -- never to the
// query's narrower storage dtype.
static DataType attentionBiasKernelType(DataType biasType, DataType queryType) {
  if (kernelspec::isNativeFloatStorage(biasType)) return biasType;
  return queryType == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
}

// Fixed-lane dot product q . k over headDim. q is the query row already converted to AccT
// (contiguous); k is a key row with element stride kStride. Each lane l sums the terms
// d = l (mod kDotLanes) in ascending d and the lanes are combined in one fixed tree, so the
// result does not depend on which loop below ran: a key row read from the contiguous current
// window and the same row read back from a strided cache produce bit-identical logits. That
// keeps a multi-row window bit-identical to the chained single-row decode. The lane loop is
// the vector body (8 FP32 lanes = one AVX2 register).
constexpr int kDotLanes = 8;

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
static bool flashCpuHasAvx2F16c_() {
  static const bool supported = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && cpuSupportsF16c();
  }();
  return supported;
}

template <typename B>
static SD_INLINE __attribute__((target("avx2,f16c"))) float loadBiasAsF32Avx2_(const B* biasRow, LongType idx) {
  if constexpr (std::is_same<B, float>::value) {
    return biasRow[idx];
  } else if constexpr (std::is_same<B, float16>::value) {
    uint16_t raw;
    std::memcpy(&raw, biasRow + idx, sizeof(raw));
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(raw))));
  } else if constexpr (std::is_same<B, bfloat16>::value) {
    uint16_t raw;
    std::memcpy(&raw, biasRow + idx, sizeof(raw));
    uint32_t bits = static_cast<uint32_t>(raw) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
  } else {
    return static_cast<float>(biasRow[idx]);
  }
}

// Explicitly NO "fma" target attribute: matches scalar IEEE-754 separate mul + add
// (part[l] += q[d + l] * static_cast<float>(k[d + l])) with 0-ULP bit-exact parity.
static __attribute__((target("avx2,f16c"))) float laneDotAvx2F32_(const float* q, const float* k, LongType n) {
  __m256 vPart = _mm256_setzero_ps();
  const LongType full = n - (n % 8);
  for (LongType d = 0; d < full; d += 8) {
    __m256 vq = _mm256_loadu_ps(q + d);
    __m256 vk = _mm256_loadu_ps(k + d);
    vPart = _mm256_add_ps(vPart, _mm256_mul_ps(vq, vk));
  }
  float part[8];
  _mm256_storeu_ps(part, vPart);
  for (LongType d = full; d < n; ++d) {
    part[d - full] += q[d] * k[d];
  }
  return ((part[0] + part[4]) + (part[1] + part[5])) + ((part[2] + part[6]) + (part[3] + part[7]));
}

static __attribute__((target("avx2,f16c"))) float laneDotAvx2F16_(const float* q, const uint16_t* k, LongType n) {
  __m256 vPart = _mm256_setzero_ps();
  const LongType full = n - (n % 8);
  for (LongType d = 0; d < full; d += 8) {
    __m256 vq = _mm256_loadu_ps(q + d);
    __m128i kh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(k + d));
    __m256 vk = _mm256_cvtph_ps(kh);
    vPart = _mm256_add_ps(vPart, _mm256_mul_ps(vq, vk));
  }
  float part[8];
  _mm256_storeu_ps(part, vPart);
  for (LongType d = full; d < n; ++d) {
    float kv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(k[d]))));
    part[d - full] += q[d] * kv;
  }
  return ((part[0] + part[4]) + (part[1] + part[5])) + ((part[2] + part[6]) + (part[3] + part[7]));
}

static __attribute__((target("avx2,f16c"))) float laneDotAvx2BF16_(const float* q, const uint16_t* k, LongType n) {
  __m256 vPart = _mm256_setzero_ps();
  const LongType full = n - (n % 8);
  for (LongType d = 0; d < full; d += 8) {
    __m256 vq = _mm256_loadu_ps(q + d);
    __m128i kb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(k + d));
    __m256 vk = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(kb), 16));
    vPart = _mm256_add_ps(vPart, _mm256_mul_ps(vq, vk));
  }
  float part[8];
  _mm256_storeu_ps(part, vPart);
  for (LongType d = full; d < n; ++d) {
    uint32_t bits = static_cast<uint32_t>(k[d]) << 16;
    float kv;
    std::memcpy(&kv, &bits, sizeof(kv));
    part[d - full] += q[d] * kv;
  }
  return ((part[0] + part[4]) + (part[1] + part[5])) + ((part[2] + part[6]) + (part[3] + part[7]));
}

static __attribute__((target("avx2,f16c"))) void axpyRowAvx2F32_(float* acc, float weight, const float* v, LongType n) {
  __m256 vw = _mm256_set1_ps(weight);
  const LongType full = n - (n % 8);
  for (LongType d = 0; d < full; d += 8) {
    __m256 va = _mm256_loadu_ps(acc + d);
    __m256 vv = _mm256_loadu_ps(v + d);
    _mm256_storeu_ps(acc + d, _mm256_add_ps(va, _mm256_mul_ps(vw, vv)));
  }
  for (LongType d = full; d < n; ++d) {
    acc[d] += weight * v[d];
  }
}

static __attribute__((target("avx2,f16c"))) void axpyRowAvx2F16_(float* acc, float weight, const uint16_t* v,
                                                                 LongType n) {
  __m256 vw = _mm256_set1_ps(weight);
  const LongType full = n - (n % 8);
  for (LongType d = 0; d < full; d += 8) {
    __m256 va = _mm256_loadu_ps(acc + d);
    __m128i vh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v + d));
    __m256 vv = _mm256_cvtph_ps(vh);
    _mm256_storeu_ps(acc + d, _mm256_add_ps(va, _mm256_mul_ps(vw, vv)));
  }
  for (LongType d = full; d < n; ++d) {
    float vv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(v[d]))));
    acc[d] += weight * vv;
  }
}

static __attribute__((target("avx2,f16c"))) void axpyRowAvx2BF16_(float* acc, float weight, const uint16_t* v,
                                                                  LongType n) {
  __m256 vw = _mm256_set1_ps(weight);
  const LongType full = n - (n % 8);
  for (LongType d = 0; d < full; d += 8) {
    __m256 va = _mm256_loadu_ps(acc + d);
    __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v + d));
    __m256 vv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(vb), 16));
    _mm256_storeu_ps(acc + d, _mm256_add_ps(va, _mm256_mul_ps(vw, vv)));
  }
  for (LongType d = full; d < n; ++d) {
    uint32_t bits = static_cast<uint32_t>(v[d]) << 16;
    float vv;
    std::memcpy(&vv, &bits, sizeof(vv));
    acc[d] += weight * vv;
  }
}

// Hoisted 0-ULP bit-exact AVX2 (no FMA) KV score range for FP32 contiguous keys (kS3 == 1),
// with optional bias (HasBias) and no logitsRow: keeps qa[0..63] in 8 YMM registers when
// headDim == 64 and eliminates per-key out-of-line function call overhead and stack reduction stores.
template <typename B, bool HasBias>
static __attribute__((target("avx2,f16c"))) float flashAttnScoreRangeAvx2F32_(
    const float* qa, const float* kBase, LongType kStride, LongType headDim,
    LongType tBegin, LongType tEnd, float scaleAcc, const B* biasRow, LongType biasS3,
    float* w, float maxLogit) {
  const HostSoftmaxLane<float> softmax{};
  const __m256 vZero = _mm256_setzero_ps();
  if (headDim == 64) {
    const __m256 q0 = _mm256_loadu_ps(qa + 0);
    const __m256 q1 = _mm256_loadu_ps(qa + 8);
    const __m256 q2 = _mm256_loadu_ps(qa + 16);
    const __m256 q3 = _mm256_loadu_ps(qa + 24);
    const __m256 q4 = _mm256_loadu_ps(qa + 32);
    const __m256 q5 = _mm256_loadu_ps(qa + 40);
    const __m256 q6 = _mm256_loadu_ps(qa + 48);
    const __m256 q7 = _mm256_loadu_ps(qa + 56);
    for (LongType t = tBegin; t < tEnd; ++t) {
      if (t + 6 < tEnd) {
        const char* pf = reinterpret_cast<const char*>(kBase + (t + 6) * kStride);
        _mm_prefetch(pf + 0, _MM_HINT_T0);
        _mm_prefetch(pf + 64, _MM_HINT_T0);
        _mm_prefetch(pf + 128, _MM_HINT_T0);
        _mm_prefetch(pf + 192, _MM_HINT_T0);
      }
      const float* k = kBase + t * kStride;
      __m256 vPart = _mm256_add_ps(vZero, _mm256_mul_ps(q0, _mm256_loadu_ps(k + 0)));
      vPart = _mm256_add_ps(vPart, _mm256_mul_ps(q1, _mm256_loadu_ps(k + 8)));
      vPart = _mm256_add_ps(vPart, _mm256_mul_ps(q2, _mm256_loadu_ps(k + 16)));
      vPart = _mm256_add_ps(vPart, _mm256_mul_ps(q3, _mm256_loadu_ps(k + 24)));
      vPart = _mm256_add_ps(vPart, _mm256_mul_ps(q4, _mm256_loadu_ps(k + 32)));
      vPart = _mm256_add_ps(vPart, _mm256_mul_ps(q5, _mm256_loadu_ps(k + 40)));
      vPart = _mm256_add_ps(vPart, _mm256_mul_ps(q6, _mm256_loadu_ps(k + 48)));
      vPart = _mm256_add_ps(vPart, _mm256_mul_ps(q7, _mm256_loadu_ps(k + 56)));
      const __m128 lo = _mm256_castps256_ps128(vPart);
      const __m128 hi = _mm256_extractf128_ps(vPart, 1);
      const __m128 s4 = _mm_add_ps(lo, hi);
      const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
      const float dot = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
      float logit = dot * scaleAcc;
      if constexpr (HasBias) {
        logit += loadBiasAsF32Avx2_(biasRow, t * biasS3);
      }
      w[t] = logit;
      maxLogit = kernelspec::softmaxRowMax(softmax, maxLogit, logit);
    }
    return maxLogit;
  }
  const LongType full = headDim - (headDim % 8);
  const LongType rowBytes = headDim * 4;
  for (LongType t = tBegin; t < tEnd; ++t) {
    if (t + 4 < tEnd) {
      const char* pf = reinterpret_cast<const char*>(kBase + (t + 4) * kStride);
      for (LongType off = 0; off < rowBytes && off < 512; off += 64) {
        _mm_prefetch(pf + off, _MM_HINT_T0);
      }
    }
    const float* k = kBase + t * kStride;
    __m256 vPart = vZero;
    for (LongType d = 0; d < full; d += 8) {
      vPart = _mm256_add_ps(vPart, _mm256_mul_ps(_mm256_loadu_ps(qa + d), _mm256_loadu_ps(k + d)));
    }
    float dot;
    if (full == headDim) {
      const __m128 lo = _mm256_castps256_ps128(vPart);
      const __m128 hi = _mm256_extractf128_ps(vPart, 1);
      const __m128 s4 = _mm_add_ps(lo, hi);
      const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
      dot = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
    } else {
      float part[8];
      _mm256_storeu_ps(part, vPart);
      for (LongType d = full; d < headDim; ++d) {
        part[d - full] += qa[d] * k[d];
      }
      dot = ((part[0] + part[4]) + (part[1] + part[5])) + ((part[2] + part[6]) + (part[3] + part[7]));
    }
    float logit = dot * scaleAcc;
    if constexpr (HasBias) {
      logit += loadBiasAsF32Avx2_(biasRow, t * biasS3);
    }
    w[t] = logit;
    maxLogit = kernelspec::softmaxRowMax(softmax, maxLogit, logit);
  }
  return maxLogit;
}

// Hoisted 0-ULP bit-exact AVX2 (no FMA) PV accumulation over [tBegin, tEnd) for FP32 contiguous V (vS3 == 1):
// keeps acc[0..63] in 8 YMM registers when valueDim == 64 (eliminating per-key acc[] L1 loads/stores).
static __attribute__((target("avx2,f16c"))) void flashAttnPvRangeAvx2F32_(
    float* acc, const float* w, const float* vBase, LongType vStride,
    LongType valueDim, LongType tBegin, LongType tEnd) {
  if (valueDim == 64) {
    __m256 a0 = _mm256_loadu_ps(acc + 0);
    __m256 a1 = _mm256_loadu_ps(acc + 8);
    __m256 a2 = _mm256_loadu_ps(acc + 16);
    __m256 a3 = _mm256_loadu_ps(acc + 24);
    __m256 a4 = _mm256_loadu_ps(acc + 32);
    __m256 a5 = _mm256_loadu_ps(acc + 40);
    __m256 a6 = _mm256_loadu_ps(acc + 48);
    __m256 a7 = _mm256_loadu_ps(acc + 56);
    for (LongType t = tBegin; t < tEnd; ++t) {
      if (t + 6 < tEnd) {
        const char* pf = reinterpret_cast<const char*>(vBase + (t + 6) * vStride);
        _mm_prefetch(pf + 0, _MM_HINT_T0);
        _mm_prefetch(pf + 64, _MM_HINT_T0);
        _mm_prefetch(pf + 128, _MM_HINT_T0);
        _mm_prefetch(pf + 192, _MM_HINT_T0);
      }
      const __m256 vw = _mm256_set1_ps(w[t]);
      const float* v = vBase + t * vStride;
      a0 = _mm256_add_ps(a0, _mm256_mul_ps(vw, _mm256_loadu_ps(v + 0)));
      a1 = _mm256_add_ps(a1, _mm256_mul_ps(vw, _mm256_loadu_ps(v + 8)));
      a2 = _mm256_add_ps(a2, _mm256_mul_ps(vw, _mm256_loadu_ps(v + 16)));
      a3 = _mm256_add_ps(a3, _mm256_mul_ps(vw, _mm256_loadu_ps(v + 24)));
      a4 = _mm256_add_ps(a4, _mm256_mul_ps(vw, _mm256_loadu_ps(v + 32)));
      a5 = _mm256_add_ps(a5, _mm256_mul_ps(vw, _mm256_loadu_ps(v + 40)));
      a6 = _mm256_add_ps(a6, _mm256_mul_ps(vw, _mm256_loadu_ps(v + 48)));
      a7 = _mm256_add_ps(a7, _mm256_mul_ps(vw, _mm256_loadu_ps(v + 56)));
    }
    _mm256_storeu_ps(acc + 0, a0);
    _mm256_storeu_ps(acc + 8, a1);
    _mm256_storeu_ps(acc + 16, a2);
    _mm256_storeu_ps(acc + 24, a3);
    _mm256_storeu_ps(acc + 32, a4);
    _mm256_storeu_ps(acc + 40, a5);
    _mm256_storeu_ps(acc + 48, a6);
    _mm256_storeu_ps(acc + 56, a7);
    return;
  }
  const LongType full = valueDim - (valueDim % 8);
  const LongType rowBytes = valueDim * 4;
  for (LongType t = tBegin; t < tEnd; ++t) {
    if (t + 4 < tEnd) {
      const char* pf = reinterpret_cast<const char*>(vBase + (t + 4) * vStride);
      for (LongType off = 0; off < rowBytes && off < 512; off += 64) {
        _mm_prefetch(pf + off, _MM_HINT_T0);
      }
    }
    const float wt = w[t];
    const __m256 vw = _mm256_set1_ps(wt);
    const float* v = vBase + t * vStride;
    for (LongType d = 0; d < full; d += 8) {
      __m256 va = _mm256_loadu_ps(acc + d);
      _mm256_storeu_ps(acc + d, _mm256_add_ps(va, _mm256_mul_ps(vw, _mm256_loadu_ps(v + d))));
    }
    for (LongType d = full; d < valueDim; ++d) {
      acc[d] += wt * v[d];
    }
  }
}

// Hoisted 0-ULP bit-exact AVX2+F16C (no FMA) KV score range for FP16/BF16 contiguous keys (kS3 == 1),
// with optional bias (HasBias) and no logitsRow: eliminates per-key out-of-line function calls and stack reductions.
template <bool IsBf16, typename B, bool HasBias>
static __attribute__((target("avx2,f16c"))) float flashAttnScoreRangeAvx2Lowp_(
    const float* qa, const uint16_t* kBase, LongType kStride, LongType headDim,
    LongType tBegin, LongType tEnd, float scaleAcc, const B* biasRow, LongType biasS3,
    float* w, float maxLogit) {
  const HostSoftmaxLane<float> softmax{};
  const __m256 vZero = _mm256_setzero_ps();
  const LongType full = headDim - (headDim % 8);
  const LongType rowBytes = headDim * 2;
  for (LongType t = tBegin; t < tEnd; ++t) {
    if (t + 4 < tEnd) {
      const char* pf = reinterpret_cast<const char*>(kBase + (t + 4) * kStride);
      for (LongType off = 0; off < rowBytes && off < 512; off += 128) {
        _mm_prefetch(pf + off, _MM_HINT_T0);
      }
    }
    const uint16_t* k = kBase + t * kStride;
    __m256 vPart = vZero;
    for (LongType d = 0; d < full; d += 8) {
      const __m256 vq = _mm256_loadu_ps(qa + d);
      const __m128i kr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(k + d));
      const __m256 vk = IsBf16
          ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(kr), 16))
          : _mm256_cvtph_ps(kr);
      vPart = _mm256_add_ps(vPart, _mm256_mul_ps(vq, vk));
    }
    float dot;
    if (full == headDim) {
      const __m128 lo = _mm256_castps256_ps128(vPart);
      const __m128 hi = _mm256_extractf128_ps(vPart, 1);
      const __m128 s4 = _mm_add_ps(lo, hi);
      const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
      dot = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
    } else {
      float part[8];
      _mm256_storeu_ps(part, vPart);
      for (LongType d = full; d < headDim; ++d) {
        float kv;
        if constexpr (IsBf16) {
          uint32_t bits = static_cast<uint32_t>(k[d]) << 16;
          std::memcpy(&kv, &bits, sizeof(kv));
        } else {
          kv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(k[d]))));
        }
        part[d - full] += qa[d] * kv;
      }
      dot = ((part[0] + part[4]) + (part[1] + part[5])) + ((part[2] + part[6]) + (part[3] + part[7]));
    }
    float logit = dot * scaleAcc;
    if constexpr (HasBias) {
      logit += loadBiasAsF32Avx2_(biasRow, t * biasS3);
    }
    w[t] = logit;
    maxLogit = kernelspec::softmaxRowMax(softmax, maxLogit, logit);
  }
  return maxLogit;
}

// Hoisted 0-ULP bit-exact AVX2+F16C (no FMA) PV accumulation over [tBegin, tEnd) for FP16/BF16 contiguous V.
template <bool IsBf16>
static __attribute__((target("avx2,f16c"))) void flashAttnPvRangeAvx2Lowp_(
    float* acc, const float* w, const uint16_t* vBase, LongType vStride,
    LongType valueDim, LongType tBegin, LongType tEnd) {
  const LongType full = valueDim - (valueDim % 8);
  const LongType rowBytes = valueDim * 2;
  for (LongType t = tBegin; t < tEnd; ++t) {
    if (t + 4 < tEnd) {
      const char* pf = reinterpret_cast<const char*>(vBase + (t + 4) * vStride);
      for (LongType off = 0; off < rowBytes && off < 512; off += 128) {
        _mm_prefetch(pf + off, _MM_HINT_T0);
      }
    }
    const float wt = w[t];
    const __m256 vw = _mm256_set1_ps(wt);
    const uint16_t* v = vBase + t * vStride;
    for (LongType d = 0; d < full; d += 8) {
      const __m256 va = _mm256_loadu_ps(acc + d);
      const __m128i vr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v + d));
      const __m256 vv = IsBf16
          ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(vr), 16))
          : _mm256_cvtph_ps(vr);
      _mm256_storeu_ps(acc + d, _mm256_add_ps(va, _mm256_mul_ps(vw, vv)));
    }
    for (LongType d = full; d < valueDim; ++d) {
      float vv;
      if constexpr (IsBf16) {
        uint32_t bits = static_cast<uint32_t>(v[d]) << 16;
        std::memcpy(&vv, &bits, sizeof(vv));
      } else {
        vv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(v[d]))));
      }
      acc[d] += wt * vv;
    }
  }
}

// GQA-grouped 0-ULP bit-exact AVX2 (no FMA) score pass: loads each K row once and dots against
// all G query heads in the KV group (G in {2, 3, 4}), preserving exact ascending d=0,8,... order
// and exact laneDot horizontal reduction order.
template <int G, typename B, bool HasBias>
static __attribute__((target("avx2,f16c"))) void flashAttnGqaScoreRangeAvx2F32_(
    const float* const qa[G], const float* kBase, LongType kStride, LongType headDim,
    LongType tBegin, LongType tEnd, float scaleAcc, const B* const biasRows[G], LongType biasS3,
    float* const w[G], float maxLogit[G]) {
  const HostSoftmaxLane<float> softmax{};
  const __m256 vZero = _mm256_setzero_ps();
  if (headDim == 64) {
    bool sharedContigBias = false;
    if constexpr (HasBias && std::is_same<B, float>::value) {
      sharedContigBias = (biasS3 == 1);
      for (int g = 1; g < G && sharedContigBias; ++g) {
        if (biasRows[g] != biasRows[0]) sharedContigBias = false;
      }
    }
    const float* sharedBiasPtr = nullptr;
    if constexpr (HasBias && std::is_same<B, float>::value) {
      sharedBiasPtr = biasRows[0];
    }
    for (LongType t = tBegin; t < tEnd; ++t) {
      if (t + 6 < tEnd) {
        const char* pf = reinterpret_cast<const char*>(kBase + (t + 6) * kStride);
        _mm_prefetch(pf + 0, _MM_HINT_T0);
        _mm_prefetch(pf + 64, _MM_HINT_T0);
        _mm_prefetch(pf + 128, _MM_HINT_T0);
        _mm_prefetch(pf + 192, _MM_HINT_T0);
      }
      const float* k = kBase + t * kStride;
      __m256 vPart[G];
      {
        const __m256 vk0 = _mm256_loadu_ps(k + 0);
        for (int g = 0; g < G; ++g) {
          vPart[g] = _mm256_add_ps(vZero, _mm256_mul_ps(_mm256_loadu_ps(qa[g] + 0), vk0));
        }
      }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 7
#endif
      for (int d = 8; d < 64; d += 8) {
        const __m256 vk = _mm256_loadu_ps(k + d);
        for (int g = 0; g < G; ++g) {
          vPart[g] = _mm256_add_ps(vPart[g], _mm256_mul_ps(_mm256_loadu_ps(qa[g] + d), vk));
        }
      }
      float sharedBv = 0.0f;
      if constexpr (HasBias && std::is_same<B, float>::value) {
        if (sharedContigBias) sharedBv = sharedBiasPtr[t];
      }
      for (int g = 0; g < G; ++g) {
        const __m128 lo = _mm256_castps256_ps128(vPart[g]);
        const __m128 hi = _mm256_extractf128_ps(vPart[g], 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
        float logit = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2))) * scaleAcc;
        if constexpr (HasBias) {
          if constexpr (std::is_same<B, float>::value) {
            logit += sharedContigBias ? sharedBv : biasRows[g][t * biasS3];
          } else {
            logit += loadBiasAsF32Avx2_(biasRows[g], t * biasS3);
          }
        }
        w[g][t] = logit;
        maxLogit[g] = kernelspec::softmaxRowMax(softmax, maxLogit[g], logit);
      }
    }
    return;
  }
  const LongType full = headDim - (headDim % 8);
  const LongType rowBytes = headDim * 4;
  for (LongType t = tBegin; t < tEnd; ++t) {
    if (t + 6 < tEnd) {
      const char* pf = reinterpret_cast<const char*>(kBase + (t + 6) * kStride);
      for (LongType off = 0; off < rowBytes && off < 512; off += 64) {
        _mm_prefetch(pf + off, _MM_HINT_T0);
      }
    }
    const float* k = kBase + t * kStride;
    __m256 vPart[G];
    for (int g = 0; g < G; ++g) vPart[g] = vZero;
    for (LongType d = 0; d < full; d += 8) {
      const __m256 vk = _mm256_loadu_ps(k + d);
      for (int g = 0; g < G; ++g) {
        vPart[g] = _mm256_add_ps(vPart[g], _mm256_mul_ps(_mm256_loadu_ps(qa[g] + d), vk));
      }
    }
    for (int g = 0; g < G; ++g) {
      float dot;
      if (full == headDim) {
        const __m128 lo = _mm256_castps256_ps128(vPart[g]);
        const __m128 hi = _mm256_extractf128_ps(vPart[g], 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
        dot = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
      } else {
        float part[8];
        _mm256_storeu_ps(part, vPart[g]);
        for (LongType d = full; d < headDim; ++d) {
          part[d - full] += qa[g][d] * k[d];
        }
        dot = ((part[0] + part[4]) + (part[1] + part[5])) + ((part[2] + part[6]) + (part[3] + part[7]));
      }
      float logit = dot * scaleAcc;
      if constexpr (HasBias) {
        logit += loadBiasAsF32Avx2_(biasRows[g], t * biasS3);
      }
      w[g][t] = logit;
      maxLogit[g] = kernelspec::softmaxRowMax(softmax, maxLogit[g], logit);
    }
  }
}

template <int G, bool IsBf16, typename B, bool HasBias>
static __attribute__((target("avx2,f16c"))) void flashAttnGqaScoreRangeAvx2Lowp_(
    const float* const qa[G], const uint16_t* kBase, LongType kStride, LongType headDim,
    LongType tBegin, LongType tEnd, float scaleAcc, const B* const biasRows[G], LongType biasS3,
    float* const w[G], float maxLogit[G]) {
  const HostSoftmaxLane<float> softmax{};
  const __m256 vZero = _mm256_setzero_ps();
  const LongType full = headDim - (headDim % 8);
  const LongType rowBytes = headDim * 2;
  for (LongType t = tBegin; t < tEnd; ++t) {
    if (t + 6 < tEnd) {
      const char* pf = reinterpret_cast<const char*>(kBase + (t + 6) * kStride);
      for (LongType off = 0; off < rowBytes && off < 512; off += 64) {
        _mm_prefetch(pf + off, _MM_HINT_T0);
      }
    }
    const uint16_t* k = kBase + t * kStride;
    __m256 vPart[G];
    for (int g = 0; g < G; ++g) vPart[g] = vZero;
    for (LongType d = 0; d < full; d += 8) {
      const __m128i kr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(k + d));
      const __m256 vk = IsBf16
          ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(kr), 16))
          : _mm256_cvtph_ps(kr);
      for (int g = 0; g < G; ++g) {
        vPart[g] = _mm256_add_ps(vPart[g], _mm256_mul_ps(_mm256_loadu_ps(qa[g] + d), vk));
      }
    }
    for (int g = 0; g < G; ++g) {
      float dot;
      if (full == headDim) {
        const __m128 lo = _mm256_castps256_ps128(vPart[g]);
        const __m128 hi = _mm256_extractf128_ps(vPart[g], 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
        dot = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
      } else {
        float part[8];
        _mm256_storeu_ps(part, vPart[g]);
        for (LongType d = full; d < headDim; ++d) {
          float kv;
          if constexpr (IsBf16) {
            uint32_t bits = static_cast<uint32_t>(k[d]) << 16;
            std::memcpy(&kv, &bits, sizeof(kv));
          } else {
            kv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(k[d]))));
          }
          part[d - full] += qa[g][d] * kv;
        }
        dot = ((part[0] + part[4]) + (part[1] + part[5])) + ((part[2] + part[6]) + (part[3] + part[7]));
      }
      float logit = dot * scaleAcc;
      if constexpr (HasBias) {
        logit += loadBiasAsF32Avx2_(biasRows[g], t * biasS3);
      }
      w[g][t] = logit;
      maxLogit[g] = kernelspec::softmaxRowMax(softmax, maxLogit[g], logit);
    }
  }
}

// GQA-grouped 0-ULP bit-exact AVX2 (no FMA) PV pass: blocks timesteps into L1d-resident chunks
// and holds G * kVecs YMM accumulators in registers (<= 12 YMMs, zero spills), streaming each V
// cache row once for all G query heads in exact ascending t order.
template <int G>
static __attribute__((target("avx2,f16c"))) void flashAttnGqaPvRangeAvx2F32_(
    float* const acc[G], const float* const w[G], const float* vBase, LongType vStride,
    LongType valueDim, LongType tBegin, LongType tEnd) {
  constexpr int kVecs = (G <= 3) ? 4 : 2;
  constexpr LongType kStrip = kVecs * 8;
  const LongType tBlock = (valueDim > 128) ? 32 : 64;
  const LongType rowBytes = valueDim * 4;
  for (LongType t0 = tBegin; t0 < tEnd; t0 += tBlock) {
    const LongType t1 = (t0 + tBlock < tEnd) ? (t0 + tBlock) : tEnd;
    LongType d = 0;
    for (; d + kStrip <= valueDim; d += kStrip) {
      __m256 a[G][kVecs];
      for (int g = 0; g < G; ++g) {
        for (int v = 0; v < kVecs; ++v) a[g][v] = _mm256_loadu_ps(acc[g] + d + v * 8);
      }
      for (LongType t = t0; t < t1; ++t) {
        if (d == 0 && t + 6 < t1) {
          const char* pf = reinterpret_cast<const char*>(vBase + (t + 6) * vStride);
          for (LongType off = 0; off < rowBytes && off < 512; off += 64) {
            _mm_prefetch(pf + off, _MM_HINT_T0);
          }
        }
        const float* vp = vBase + t * vStride + d;
        __m256 vv[kVecs];
        for (int v = 0; v < kVecs; ++v) vv[v] = _mm256_loadu_ps(vp + v * 8);
        for (int g = 0; g < G; ++g) {
          const __m256 vw = _mm256_set1_ps(w[g][t]);
          for (int v = 0; v < kVecs; ++v) {
            a[g][v] = _mm256_add_ps(a[g][v], _mm256_mul_ps(vw, vv[v]));
          }
        }
      }
      for (int g = 0; g < G; ++g) {
        for (int v = 0; v < kVecs; ++v) _mm256_storeu_ps(acc[g] + d + v * 8, a[g][v]);
      }
    }
    for (; d + 8 <= valueDim; d += 8) {
      __m256 a[G];
      for (int g = 0; g < G; ++g) a[g] = _mm256_loadu_ps(acc[g] + d);
      for (LongType t = t0; t < t1; ++t) {
        const __m256 vv = _mm256_loadu_ps(vBase + t * vStride + d);
        for (int g = 0; g < G; ++g) {
          a[g] = _mm256_add_ps(a[g], _mm256_mul_ps(_mm256_set1_ps(w[g][t]), vv));
        }
      }
      for (int g = 0; g < G; ++g) _mm256_storeu_ps(acc[g] + d, a[g]);
    }
    if (d < valueDim) {
      for (LongType t = t0; t < t1; ++t) {
        const float* vp = vBase + t * vStride;
        for (int g = 0; g < G; ++g) {
          const float wt = w[g][t];
          for (LongType dr = d; dr < valueDim; ++dr) {
            acc[g][dr] += wt * vp[dr];
          }
        }
      }
    }
  }
}

static __attribute__((target("avx2,fma"))) inline float flashAttnHsum256FmaF32_(__m256 v) {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  const __m128 s4 = _mm_add_ps(lo, hi);
  const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
  return _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
}

// Fast FMA GQA headDim==64 score pass for long-context Split-KV FlashDecoding (maxKV >= 256):
// loads each K[t] row once and accumulates 2 independent FMA chains per query head.
template <int G, typename B, bool HasBias>
static __attribute__((target("avx2,fma,f16c"))) void flashAttnGqaScore64FmaF32_(
    const float* const qa[G], const float* kBase, LongType kStride,
    LongType tBegin, LongType tEnd, float scaleAcc, const B* const biasRows[G], LongType biasS3,
    float* const w[G], float maxLogit[G]) {
  const HostSoftmaxLane<float> softmax{};
  bool sharedContigBias = false;
  if constexpr (HasBias && std::is_same<B, float>::value) {
    sharedContigBias = (biasS3 == 1);
    for (int g = 1; g < G && sharedContigBias; ++g) {
      if (biasRows[g] != biasRows[0]) sharedContigBias = false;
    }
  }
  const float* sharedBiasPtr = nullptr;
  if constexpr (HasBias && std::is_same<B, float>::value) {
    sharedBiasPtr = biasRows[0];
  }
  for (LongType t = tBegin; t < tEnd; ++t) {
    if (t + 6 < tEnd) {
      const char* pf = reinterpret_cast<const char*>(kBase + (t + 6) * kStride);
      _mm_prefetch(pf + 0, _MM_HINT_T0);
      _mm_prefetch(pf + 64, _MM_HINT_T0);
      _mm_prefetch(pf + 128, _MM_HINT_T0);
      _mm_prefetch(pf + 192, _MM_HINT_T0);
    }
    const float* k = kBase + t * kStride;
    const __m256 k0 = _mm256_loadu_ps(k + 0);
    const __m256 k1 = _mm256_loadu_ps(k + 8);
    const __m256 k2 = _mm256_loadu_ps(k + 16);
    const __m256 k3 = _mm256_loadu_ps(k + 24);
    const __m256 k4 = _mm256_loadu_ps(k + 32);
    const __m256 k5 = _mm256_loadu_ps(k + 40);
    const __m256 k6 = _mm256_loadu_ps(k + 48);
    const __m256 k7 = _mm256_loadu_ps(k + 56);
    float sharedBv = 0.0f;
    if constexpr (HasBias && std::is_same<B, float>::value) {
      if (sharedContigBias) sharedBv = sharedBiasPtr[t];
    }
    for (int g = 0; g < G; ++g) {
      const float* qg = qa[g];
      __m256 a = _mm256_mul_ps(_mm256_loadu_ps(qg + 0), k0);
      __m256 b = _mm256_mul_ps(_mm256_loadu_ps(qg + 32), k4);
      a = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 8), k1, a);
      b = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 40), k5, b);
      a = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 16), k2, a);
      b = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 48), k6, b);
      a = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 24), k3, a);
      b = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 56), k7, b);
      float logit = flashAttnHsum256FmaF32_(_mm256_add_ps(a, b)) * scaleAcc;
      if constexpr (HasBias) {
        if constexpr (std::is_same<B, float>::value) {
          logit += sharedContigBias ? sharedBv : biasRows[g][t * biasS3];
        } else {
          logit += loadBiasAsF32Avx2_(biasRows[g], t * biasS3);
        }
      }
      w[g][t] = logit;
      maxLogit[g] = kernelspec::softmaxRowMax(softmax, maxLogit[g], logit);
    }
  }
}

// Fast FMA GQA PV pass for long-context Split-KV FlashDecoding (maxKV >= 256):
// uses _mm256_fmadd_ps (half instruction count and latency vs separate mul+add).
template <int G>
static __attribute__((target("avx2,fma,f16c"))) void flashAttnGqaPvFmaF32_(
    float* const acc[G], const float* const w[G], const float* vBase, LongType vStride,
    LongType valueDim, LongType tBegin, LongType tEnd) {
  constexpr int kVecs = (G <= 3) ? 4 : 2;
  constexpr LongType kStrip = kVecs * 8;
  const LongType tBlock = (valueDim > 128) ? 32 : 64;
  const LongType rowBytes = valueDim * 4;
  for (LongType t0 = tBegin; t0 < tEnd; t0 += tBlock) {
    const LongType t1 = (t0 + tBlock < tEnd) ? (t0 + tBlock) : tEnd;
    LongType d = 0;
    for (; d + kStrip <= valueDim; d += kStrip) {
      __m256 a[G][kVecs];
      for (int g = 0; g < G; ++g) {
        for (int v = 0; v < kVecs; ++v) a[g][v] = _mm256_loadu_ps(acc[g] + d + v * 8);
      }
      for (LongType t = t0; t < t1; ++t) {
        if (d == 0 && t + 6 < t1) {
          const char* pf = reinterpret_cast<const char*>(vBase + (t + 6) * vStride);
          for (LongType off = 0; off < rowBytes && off < 512; off += 64) {
            _mm_prefetch(pf + off, _MM_HINT_T0);
          }
        }
        const float* vp = vBase + t * vStride + d;
        __m256 vw[G];
        for (int g = 0; g < G; ++g) vw[g] = _mm256_set1_ps(w[g][t]);
        // Load one V vector at a time and broadcast vw[0..G-1] once: keeps peak register pressure
        // at G*kVecs + G + 1 <= 16 YMMs (12+3+1=16 for G=3, kVecs=4) with zero YMM spills.
        for (int v = 0; v < kVecs; ++v) {
          const __m256 vv = _mm256_loadu_ps(vp + v * 8);
          for (int g = 0; g < G; ++g) {
            a[g][v] = _mm256_fmadd_ps(vw[g], vv, a[g][v]);
          }
        }
      }
      for (int g = 0; g < G; ++g) {
        for (int v = 0; v < kVecs; ++v) _mm256_storeu_ps(acc[g] + d + v * 8, a[g][v]);
      }
    }
    for (; d + 8 <= valueDim; d += 8) {
      __m256 a[G];
      for (int g = 0; g < G; ++g) a[g] = _mm256_loadu_ps(acc[g] + d);
      for (LongType t = t0; t < t1; ++t) {
        const __m256 vv = _mm256_loadu_ps(vBase + t * vStride + d);
        for (int g = 0; g < G; ++g) {
          a[g] = _mm256_fmadd_ps(_mm256_set1_ps(w[g][t]), vv, a[g]);
        }
      }
      for (int g = 0; g < G; ++g) _mm256_storeu_ps(acc[g] + d, a[g]);
    }
    if (d < valueDim) {
      for (LongType t = t0; t < t1; ++t) {
        const float* vp = vBase + t * vStride;
        for (int g = 0; g < G; ++g) {
          const float wt = w[g][t];
          for (LongType dr = d; dr < valueDim; ++dr) {
            acc[g][dr] += wt * vp[dr];
          }
        }
      }
    }
  }
}

template <int G, bool IsBf16>
static __attribute__((target("avx2,f16c"))) void flashAttnGqaPvRangeAvx2Lowp_(
    float* const acc[G], const float* const w[G], const uint16_t* vBase, LongType vStride,
    LongType valueDim, LongType tBegin, LongType tEnd) {
  constexpr int kVecs = (G <= 3) ? 4 : 2;
  constexpr LongType kStrip = kVecs * 8;
  const LongType tBlock = (valueDim > 128) ? 32 : 64;
  const LongType rowBytes = valueDim * 2;
  for (LongType t0 = tBegin; t0 < tEnd; t0 += tBlock) {
    const LongType t1 = (t0 + tBlock < tEnd) ? (t0 + tBlock) : tEnd;
    LongType d = 0;
    for (; d + kStrip <= valueDim; d += kStrip) {
      __m256 a[G][kVecs];
      for (int g = 0; g < G; ++g) {
        for (int v = 0; v < kVecs; ++v) a[g][v] = _mm256_loadu_ps(acc[g] + d + v * 8);
      }
      for (LongType t = t0; t < t1; ++t) {
        if (d == 0 && t + 6 < t1) {
          const char* pf = reinterpret_cast<const char*>(vBase + (t + 6) * vStride);
          for (LongType off = 0; off < rowBytes && off < 512; off += 64) {
            _mm_prefetch(pf + off, _MM_HINT_T0);
          }
        }
        const uint16_t* vp = vBase + t * vStride + d;
        __m256 vv[kVecs];
        for (int v = 0; v < kVecs; ++v) {
          const __m128i vr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vp + v * 8));
          vv[v] = IsBf16
              ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(vr), 16))
              : _mm256_cvtph_ps(vr);
        }
        for (int g = 0; g < G; ++g) {
          const __m256 vw = _mm256_set1_ps(w[g][t]);
          for (int v = 0; v < kVecs; ++v) {
            a[g][v] = _mm256_add_ps(a[g][v], _mm256_mul_ps(vw, vv[v]));
          }
        }
      }
      for (int g = 0; g < G; ++g) {
        for (int v = 0; v < kVecs; ++v) _mm256_storeu_ps(acc[g] + d + v * 8, a[g][v]);
      }
    }
    for (; d + 8 <= valueDim; d += 8) {
      __m256 a[G];
      for (int g = 0; g < G; ++g) a[g] = _mm256_loadu_ps(acc[g] + d);
      for (LongType t = t0; t < t1; ++t) {
        const __m128i vr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vBase + t * vStride + d));
        const __m256 vv = IsBf16
            ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(vr), 16))
            : _mm256_cvtph_ps(vr);
        for (int g = 0; g < G; ++g) {
          a[g] = _mm256_add_ps(a[g], _mm256_mul_ps(_mm256_set1_ps(w[g][t]), vv));
        }
      }
      for (int g = 0; g < G; ++g) _mm256_storeu_ps(acc[g] + d, a[g]);
    }
    if (d < valueDim) {
      for (LongType t = t0; t < t1; ++t) {
        const uint16_t* vp = vBase + t * vStride;
        for (LongType dr = d; dr < valueDim; ++dr) {
          float vv;
          if constexpr (IsBf16) {
            uint32_t bits = static_cast<uint32_t>(vp[dr]) << 16;
            std::memcpy(&vv, &bits, sizeof(vv));
          } else {
            vv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(vp[dr]))));
          }
          for (int g = 0; g < G; ++g) {
            acc[g][dr] += w[g][t] * vv;
          }
        }
      }
    }
  }
}

static __attribute__((target("avx2,f16c"))) void cvtF16ToF32Avx2_(float* dst, const uint16_t* src, LongType n) {
  const LongType full = n - (n % 8);
  for (LongType d = 0; d < full; d += 8) {
    __m128i sh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + d));
    _mm256_storeu_ps(dst + d, _mm256_cvtph_ps(sh));
  }
  for (LongType d = full; d < n; ++d) {
    dst[d] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(src[d]))));
  }
}

static __attribute__((target("avx2,f16c"))) void cvtF32ToF16Avx2_(uint16_t* dst, const float* src, LongType n) {
  const LongType full = n - (n % 8);
  for (LongType d = 0; d < full; d += 8) {
    __m256 sv = _mm256_loadu_ps(src + d);
    __m128i dh = _mm256_cvtps_ph(sv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + d), dh);
  }
  for (LongType d = full; d < n; ++d) {
    __m128 sv = _mm_set_ss(src[d]);
    __m128i dh = _mm_cvtps_ph(sv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    dst[d] = static_cast<uint16_t>(_mm_cvtsi128_si32(dh));
  }
}

static __attribute__((target("avx2,f16c"))) void cvtBF16ToF32Avx2_(float* dst, const uint16_t* src, LongType n) {
  const LongType full = n - (n % 8);
  for (LongType d = 0; d < full; d += 8) {
    __m128i sb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + d));
    _mm256_storeu_ps(dst + d, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(sb), 16)));
  }
  for (LongType d = full; d < n; ++d) {
    uint32_t bits = static_cast<uint32_t>(src[d]) << 16;
    std::memcpy(dst + d, &bits, sizeof(float));
  }
}

// 0-ULP bit-exact AVX2 row maximum over [minKV, maxKV) matching kernelspec::softmaxRowMax (a > b ? a : b).
// Falls back to exact scalar order only when a NaN is present in the row.
static __attribute__((target("avx2"))) float flashAttnRowMaxAvx2F32_(
    const float* x, LongType minKV, LongType maxKV, float initMax) {
  if (minKV >= maxKV) return initMax;
  const HostSoftmaxLane<float> softmax{};
  __m256 vMax0 = _mm256_set1_ps(initMax);
  __m256 vMax1 = vMax0;
  __m256 vMax2 = vMax0;
  __m256 vMax3 = vMax0;
  __m256 vUnord0 = _mm256_setzero_ps();
  __m256 vUnord1 = vUnord0;
  LongType t = minKV;
  for (; t + 32 <= maxKV; t += 32) {
    const __m256 x0 = _mm256_loadu_ps(x + t);
    const __m256 x1 = _mm256_loadu_ps(x + t + 8);
    const __m256 x2 = _mm256_loadu_ps(x + t + 16);
    const __m256 x3 = _mm256_loadu_ps(x + t + 24);
    vUnord0 = _mm256_or_ps(vUnord0, _mm256_or_ps(_mm256_cmp_ps(x0, x0, _CMP_UNORD_Q),
                                                 _mm256_cmp_ps(x1, x1, _CMP_UNORD_Q)));
    vUnord1 = _mm256_or_ps(vUnord1, _mm256_or_ps(_mm256_cmp_ps(x2, x2, _CMP_UNORD_Q),
                                                 _mm256_cmp_ps(x3, x3, _CMP_UNORD_Q)));
    vMax0 = _mm256_max_ps(vMax0, x0);
    vMax1 = _mm256_max_ps(vMax1, x1);
    vMax2 = _mm256_max_ps(vMax2, x2);
    vMax3 = _mm256_max_ps(vMax3, x3);
  }
  __m256 vMax = _mm256_max_ps(_mm256_max_ps(vMax0, vMax1), _mm256_max_ps(vMax2, vMax3));
  __m256 vUnord = _mm256_or_ps(vUnord0, vUnord1);
  for (; t + 8 <= maxKV; t += 8) {
    const __m256 vx = _mm256_loadu_ps(x + t);
    vUnord = _mm256_or_ps(vUnord, _mm256_cmp_ps(vx, vx, _CMP_UNORD_Q));
    vMax = _mm256_max_ps(vMax, vx);
  }
  if (__builtin_expect(_mm256_movemask_ps(vUnord) != 0, 0)) {
    float rowMax = initMax;
    for (LongType j = minKV; j < maxKV; ++j) {
      rowMax = kernelspec::softmaxRowMax(softmax, rowMax, x[j]);
    }
    return rowMax;
  }
  const __m128 lo = _mm256_castps256_ps128(vMax);
  const __m128 hi = _mm256_extractf128_ps(vMax, 1);
  __m128 m4 = _mm_max_ps(lo, hi);
  m4 = _mm_max_ps(m4, _mm_movehdup_ps(m4));
  float rowMax = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehl_ps(m4, m4)));
  for (; t < maxKV; ++t) {
    rowMax = kernelspec::softmaxRowMax(softmax, rowMax, x[t]);
  }
  return rowMax;
}

// 8-wide AVX2 binary32 exp(x) for inputs ALREADY guaranteed finite and strictly within
// [-88.0f, 0.0f] (e.g. softmax shifted logits after clamping shift < -kSoftmaxExpDomain to 0.0f).
// Implements the exact non-FMA operation sequence of ADR-0196 composeExpF32 (0-ULP bit-identical
// across [-88.0f, 0.0f], including subnormals via split s1*s2 and exact 1.0f at x == 0.0f),
// eliminating 17 dead special-case (NaN/overflow/underflow) vector instructions per 8 elements.
static SD_INLINE __attribute__((target("avx2"))) __m256 flashAttnExp8InRangeF32Avx2_(__m256 x) {
  const __m256 z = _mm256_mul_ps(x, _mm256_set1_ps(static_cast<float>(1.44269504088896340736)));
  const __m256 magic = _mm256_set1_ps(12582912.0f);
  const __m256 u = _mm256_add_ps(z, magic);
  const __m256i ki = _mm256_sub_epi32(_mm256_castps_si256(u), _mm256_set1_epi32(0x4b400000));
  const __m256 kf = _mm256_sub_ps(u, magic);

  const __m256 ln2_0 = _mm256_castsi256_ps(_mm256_set1_epi32(0x3f317000));
  const __m256 ln2_1 = _mm256_castsi256_ps(_mm256_set1_epi32(0x3805fc00));
  const __m256 ln2_2 = _mm256_set1_ps(static_cast<float>(1.820635998504146182e-9));
  const __m256 r = _mm256_sub_ps(
      _mm256_sub_ps(_mm256_sub_ps(x, _mm256_mul_ps(kf, ln2_0)), _mm256_mul_ps(kf, ln2_1)),
      _mm256_mul_ps(kf, ln2_2));

  const __m256 r2 = _mm256_mul_ps(r, r);
  __m256 q = _mm256_set1_ps(static_cast<float>(1.0 / 5040.0));
  q = _mm256_add_ps(_mm256_mul_ps(q, r), _mm256_set1_ps(static_cast<float>(1.0 / 720.0)));
  q = _mm256_add_ps(_mm256_mul_ps(q, r), _mm256_set1_ps(static_cast<float>(1.0 / 120.0)));
  q = _mm256_add_ps(_mm256_mul_ps(q, r), _mm256_set1_ps(static_cast<float>(1.0 / 24.0)));
  q = _mm256_add_ps(_mm256_mul_ps(q, r), _mm256_set1_ps(static_cast<float>(1.0 / 6.0)));
  q = _mm256_add_ps(_mm256_mul_ps(q, r), _mm256_set1_ps(0.5f));
  const __m256 p = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(r, _mm256_mul_ps(r2, q)));

  const __m256i k1 = _mm256_srai_epi32(ki, 1);
  const __m256i k2 = _mm256_sub_epi32(ki, k1);
  const __m256i bias127 = _mm256_set1_epi32(127);
  const __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k1, bias127), 23));
  const __m256 s2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k2, bias127), 23));
  return _mm256_mul_ps(_mm256_mul_ps(p, s1), s2);
}

// 0-ULP bit-exact 8-wide AVX2 softmax weight evaluation over w[minKV..maxKV) matching
// kernelspec::softmaxWeight (ADR-0196 sd_expf_raw) + strictly ascending IEEE-754 float sumExp accumulation.
static __attribute__((target("avx2"))) float flashAttnSoftmaxWeightsAvx2F32_(
    float* w, LongType minKV, LongType maxKV, float maxLogit) {
  if (minKV >= maxKV) return 0.0f;
  const HostSoftmaxLane<float> softmax{};
  if (!std::isfinite(maxLogit)) {
    float sumExp = 0.0f;
    for (LongType t = minKV; t < maxKV; ++t) {
      const float e = kernelspec::softmaxWeight(softmax, w[t], maxLogit);
      w[t] = e;
      sumExp += e;
    }
    return sumExp;
  }

  const __m256 vMax = _mm256_set1_ps(maxLogit);
  const __m256 vNeg88 = _mm256_set1_ps(-static_cast<float>(kernelspec::kSoftmaxExpDomain));
  const __m256 vZero = _mm256_setzero_ps();
  float sumExp = 0.0f;
  LongType t = minKV;

  for (; t + 8 <= maxKV; t += 8) {
    const __m256 s = _mm256_loadu_ps(w + t);
    if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(s, vMax, _CMP_NLE_UQ)) != 0, 0)) {
      for (LongType k = t; k < t + 8; ++k) {
        const float e = kernelspec::softmaxWeight(softmax, w[k], maxLogit);
        w[k] = e;
        sumExp += e;
      }
      continue;
    }
    const __m256 sh = _mm256_sub_ps(s, vMax);
    const __m256 van = _mm256_cmp_ps(sh, vNeg88, _CMP_LT_OQ);
    if (_mm256_movemask_ps(van) == 0xFF) {
      _mm256_storeu_ps(w + t, vZero);
      continue;
    }
    // Every lane of _mm256_andnot_ps(van, sh) is finite and in [-88.0f, 0.0f], and
    // flashAttnExp8InRangeF32Avx2_(0.0f) returns bit-exact 1.0f (0x3f800000).
    const __m256 e = flashAttnExp8InRangeF32Avx2_(_mm256_andnot_ps(van, sh));
    const __m256 r = _mm256_andnot_ps(van, e);
    _mm256_storeu_ps(w + t, r);
    const __m128 r0 = _mm256_castps256_ps128(r);
    const __m128 r1 = _mm256_extractf128_ps(r, 1);
    sumExp += _mm_cvtss_f32(r0);
    sumExp += _mm_cvtss_f32(_mm_movehdup_ps(r0));
    sumExp += _mm_cvtss_f32(_mm_movehl_ps(r0, r0));
    sumExp += _mm_cvtss_f32(_mm_shuffle_ps(r0, r0, _MM_SHUFFLE(3, 3, 3, 3)));
    sumExp += _mm_cvtss_f32(r1);
    sumExp += _mm_cvtss_f32(_mm_movehdup_ps(r1));
    sumExp += _mm_cvtss_f32(_mm_movehl_ps(r1, r1));
    sumExp += _mm_cvtss_f32(_mm_shuffle_ps(r1, r1, _MM_SHUFFLE(3, 3, 3, 3)));
  }

  for (; t < maxKV; ++t) {
    const float e = kernelspec::softmaxWeight(softmax, w[t], maxLogit);
    w[t] = e;
    sumExp += e;
  }
  return sumExp;
}

// Fast SIMD-accumulated 8-wide AVX2 softmax weight evaluation for long rows (>= 128 elems):
// computes identical bit-exact flashAttnExp8InRangeF32Avx2_ weights per element, but accumulates
// sumExp in an 8-wide YMM vector instead of 8 serial scalar addss chains (~3x faster on
// Vision 1024, Prefill 3072, and Decode 1200 rows).
static __attribute__((target("avx2"))) float flashAttnSoftmaxWeightsFastAvx2F32_(
    float* w, LongType minKV, LongType maxKV, float maxLogit) {
  if (minKV >= maxKV) return 0.0f;
  const HostSoftmaxLane<float> softmax{};
  if (!std::isfinite(maxLogit)) {
    float sumExp = 0.0f;
    for (LongType t = minKV; t < maxKV; ++t) {
      const float e = kernelspec::softmaxWeight(softmax, w[t], maxLogit);
      w[t] = e;
      sumExp += e;
    }
    return sumExp;
  }

  const __m256 vMax = _mm256_set1_ps(maxLogit);
  const __m256 vNeg88 = _mm256_set1_ps(-static_cast<float>(kernelspec::kSoftmaxExpDomain));
  const __m256 vZero = _mm256_setzero_ps();
  __m256 vSum = _mm256_setzero_ps();
  __m256 vSum1 = _mm256_setzero_ps();
  float scalarSum = 0.0f;
  LongType t = minKV;

  // 4x-unrolled 32-wide loop: interleaves 4 independent 8-wide exp polynomials to hide Zen 3's
  // 6-cycle vmulps+vaddps Horner chain latency across both 256-bit FP pipes (Vision 1024, Prefill 3072).
  for (; t + 32 <= maxKV; t += 32) {
    const __m256 s0 = _mm256_loadu_ps(w + t);
    const __m256 s1 = _mm256_loadu_ps(w + t + 8);
    const __m256 s2 = _mm256_loadu_ps(w + t + 16);
    const __m256 s3 = _mm256_loadu_ps(w + t + 24);
    const __m256 bad01 = _mm256_or_ps(_mm256_cmp_ps(s0, vMax, _CMP_NLE_UQ), _mm256_cmp_ps(s1, vMax, _CMP_NLE_UQ));
    const __m256 bad23 = _mm256_or_ps(_mm256_cmp_ps(s2, vMax, _CMP_NLE_UQ), _mm256_cmp_ps(s3, vMax, _CMP_NLE_UQ));
    if (__builtin_expect(_mm256_movemask_ps(_mm256_or_ps(bad01, bad23)) != 0, 0)) {
      for (LongType k = t; k < t + 32; ++k) {
        const float e = kernelspec::softmaxWeight(softmax, w[k], maxLogit);
        w[k] = e;
        scalarSum += e;
      }
      continue;
    }
    const __m256 sh0 = _mm256_sub_ps(s0, vMax);
    const __m256 sh1 = _mm256_sub_ps(s1, vMax);
    const __m256 sh2 = _mm256_sub_ps(s2, vMax);
    const __m256 sh3 = _mm256_sub_ps(s3, vMax);
    const __m256 van0 = _mm256_cmp_ps(sh0, vNeg88, _CMP_LT_OQ);
    const __m256 van1 = _mm256_cmp_ps(sh1, vNeg88, _CMP_LT_OQ);
    const __m256 van2 = _mm256_cmp_ps(sh2, vNeg88, _CMP_LT_OQ);
    const __m256 van3 = _mm256_cmp_ps(sh3, vNeg88, _CMP_LT_OQ);
    const int vm0 = _mm256_movemask_ps(van0);
    const int vm1 = _mm256_movemask_ps(van1);
    const int vm2 = _mm256_movemask_ps(van2);
    const int vm3 = _mm256_movemask_ps(van3);
    if ((vm0 & vm1 & vm2 & vm3) == 0xFF) {
      _mm256_storeu_ps(w + t, vZero);
      _mm256_storeu_ps(w + t + 8, vZero);
      _mm256_storeu_ps(w + t + 16, vZero);
      _mm256_storeu_ps(w + t + 24, vZero);
      continue;
    }
    __m256 r0 = vZero;
    __m256 r1 = vZero;
    __m256 r2 = vZero;
    __m256 r3 = vZero;
    if (vm0 != 0xFF && vm1 != 0xFF && vm2 != 0xFF && vm3 != 0xFF) {
      const __m256 e0 = flashAttnExp8InRangeF32Avx2_(_mm256_andnot_ps(van0, sh0));
      const __m256 e1 = flashAttnExp8InRangeF32Avx2_(_mm256_andnot_ps(van1, sh1));
      const __m256 e2 = flashAttnExp8InRangeF32Avx2_(_mm256_andnot_ps(van2, sh2));
      const __m256 e3 = flashAttnExp8InRangeF32Avx2_(_mm256_andnot_ps(van3, sh3));
      r0 = _mm256_andnot_ps(van0, e0);
      r1 = _mm256_andnot_ps(van1, e1);
      r2 = _mm256_andnot_ps(van2, e2);
      r3 = _mm256_andnot_ps(van3, e3);
    } else {
      if (vm0 != 0xFF) r0 = _mm256_andnot_ps(van0, flashAttnExp8InRangeF32Avx2_(_mm256_andnot_ps(van0, sh0)));
      if (vm1 != 0xFF) r1 = _mm256_andnot_ps(van1, flashAttnExp8InRangeF32Avx2_(_mm256_andnot_ps(van1, sh1)));
      if (vm2 != 0xFF) r2 = _mm256_andnot_ps(van2, flashAttnExp8InRangeF32Avx2_(_mm256_andnot_ps(van2, sh2)));
      if (vm3 != 0xFF) r3 = _mm256_andnot_ps(van3, flashAttnExp8InRangeF32Avx2_(_mm256_andnot_ps(van3, sh3)));
    }
    _mm256_storeu_ps(w + t, r0);
    _mm256_storeu_ps(w + t + 8, r1);
    _mm256_storeu_ps(w + t + 16, r2);
    _mm256_storeu_ps(w + t + 24, r3);
    vSum = _mm256_add_ps(_mm256_add_ps(vSum, r0), r1);
    vSum1 = _mm256_add_ps(_mm256_add_ps(vSum1, r2), r3);
  }
  vSum = _mm256_add_ps(vSum, vSum1);

  // 2x-unrolled 16-wide tail:
  for (; t + 16 <= maxKV; t += 16) {
    const __m256 s0 = _mm256_loadu_ps(w + t);
    const __m256 s1 = _mm256_loadu_ps(w + t + 8);
    const __m256 bad0 = _mm256_cmp_ps(s0, vMax, _CMP_NLE_UQ);
    const __m256 bad1 = _mm256_cmp_ps(s1, vMax, _CMP_NLE_UQ);
    if (__builtin_expect(_mm256_movemask_ps(_mm256_or_ps(bad0, bad1)) != 0, 0)) {
      for (LongType k = t; k < t + 16; ++k) {
        const float e = kernelspec::softmaxWeight(softmax, w[k], maxLogit);
        w[k] = e;
        scalarSum += e;
      }
      continue;
    }
    const __m256 sh0 = _mm256_sub_ps(s0, vMax);
    const __m256 sh1 = _mm256_sub_ps(s1, vMax);
    const __m256 van0 = _mm256_cmp_ps(sh0, vNeg88, _CMP_LT_OQ);
    const __m256 van1 = _mm256_cmp_ps(sh1, vNeg88, _CMP_LT_OQ);
    const int vanMask0 = _mm256_movemask_ps(van0);
    const int vanMask1 = _mm256_movemask_ps(van1);
    if (vanMask0 == 0xFF && vanMask1 == 0xFF) {
      _mm256_storeu_ps(w + t, vZero);
      _mm256_storeu_ps(w + t + 8, vZero);
      continue;
    }
    __m256 r0 = vZero;
    __m256 r1 = vZero;
    if (vanMask0 != 0xFF && vanMask1 != 0xFF) {
      const __m256 e0 = flashAttnExp8InRangeF32Avx2_(_mm256_andnot_ps(van0, sh0));
      const __m256 e1 = flashAttnExp8InRangeF32Avx2_(_mm256_andnot_ps(van1, sh1));
      r0 = _mm256_andnot_ps(van0, e0);
      r1 = _mm256_andnot_ps(van1, e1);
    } else if (vanMask0 != 0xFF) {
      r0 = _mm256_andnot_ps(van0, flashAttnExp8InRangeF32Avx2_(_mm256_andnot_ps(van0, sh0)));
    } else {
      r1 = _mm256_andnot_ps(van1, flashAttnExp8InRangeF32Avx2_(_mm256_andnot_ps(van1, sh1)));
    }
    _mm256_storeu_ps(w + t, r0);
    _mm256_storeu_ps(w + t + 8, r1);
    vSum = _mm256_add_ps(_mm256_add_ps(vSum, r0), r1);
  }

  for (; t + 8 <= maxKV; t += 8) {
    const __m256 s = _mm256_loadu_ps(w + t);
    if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(s, vMax, _CMP_NLE_UQ)) != 0, 0)) {
      for (LongType k = t; k < t + 8; ++k) {
        const float e = kernelspec::softmaxWeight(softmax, w[k], maxLogit);
        w[k] = e;
        scalarSum += e;
      }
      continue;
    }
    const __m256 sh = _mm256_sub_ps(s, vMax);
    const __m256 van = _mm256_cmp_ps(sh, vNeg88, _CMP_LT_OQ);
    if (_mm256_movemask_ps(van) == 0xFF) {
      _mm256_storeu_ps(w + t, vZero);
      continue;
    }
    const __m256 e = flashAttnExp8InRangeF32Avx2_(_mm256_andnot_ps(van, sh));
    const __m256 r = _mm256_andnot_ps(van, e);
    _mm256_storeu_ps(w + t, r);
    vSum = _mm256_add_ps(vSum, r);
  }

  const __m128 lo = _mm256_castps256_ps128(vSum);
  const __m128 hi = _mm256_extractf128_ps(vSum, 1);
  const __m128 s4 = _mm_add_ps(lo, hi);
  const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
  float sumExp = scalarSum + _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));

  for (; t < maxKV; ++t) {
    const float e = kernelspec::softmaxWeight(softmax, w[t], maxLogit);
    w[t] = e;
    sumExp += e;
  }
  return sumExp;
}

static inline float flashAttnSoftmaxWeightsAvx2DispatchF32_(float* w, LongType minKV, LongType maxKV, float maxLogit) {
  if (maxKV - minKV >= 128 && sd::env_helpersAllowed() && !BlasHelper::getInstance().delegationOff()) {
    return flashAttnSoftmaxWeightsFastAvx2F32_(w, minKV, maxKV, maxLogit);
  }
  return flashAttnSoftmaxWeightsAvx2F32_(w, minKV, maxKV, maxLogit);
}

static __attribute__((target("avx2"))) void addRowF32Avx2_(float* dst, const float* src, LongType n) {
  LongType j = 0;
  for (; j + 32 <= n; j += 32) {
    _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_loadu_ps(src + j)));
    _mm256_storeu_ps(dst + j + 8, _mm256_add_ps(_mm256_loadu_ps(dst + j + 8), _mm256_loadu_ps(src + j + 8)));
    _mm256_storeu_ps(dst + j + 16, _mm256_add_ps(_mm256_loadu_ps(dst + j + 16), _mm256_loadu_ps(src + j + 16)));
    _mm256_storeu_ps(dst + j + 24, _mm256_add_ps(_mm256_loadu_ps(dst + j + 24), _mm256_loadu_ps(src + j + 24)));
  }
  for (; j + 8 <= n; j += 8) {
    _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_loadu_ps(src + j)));
  }
  for (; j < n; ++j) {
    dst[j] += src[j];
  }
}

static __attribute__((target("avx2"))) void addScalarRowF32Avx2_(float* dst, float s, LongType n) {
  const __m256 vs = _mm256_set1_ps(s);
  LongType j = 0;
  for (; j + 32 <= n; j += 32) {
    _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), vs));
    _mm256_storeu_ps(dst + j + 8, _mm256_add_ps(_mm256_loadu_ps(dst + j + 8), vs));
    _mm256_storeu_ps(dst + j + 16, _mm256_add_ps(_mm256_loadu_ps(dst + j + 16), vs));
    _mm256_storeu_ps(dst + j + 24, _mm256_add_ps(_mm256_loadu_ps(dst + j + 24), vs));
  }
  for (; j + 8 <= n; j += 8) {
    _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), vs));
  }
  for (; j < n; ++j) {
    dst[j] += s;
  }
}

// 0-ULP bit-exact fused bias-add + row-max over dst[0..n) += src[0..n).
// Falls back to exact scalar softmaxRowMax ordering only if any sum is NaN.
static __attribute__((target("avx2"))) float addRowAndMaxF32Avx2_(
    float* dst, const float* src, LongType n, float initMax) {
  if (n <= 0) return initMax;
  const HostSoftmaxLane<float> softmax{};
  __m256 vMax0 = _mm256_set1_ps(initMax);
  __m256 vMax1 = vMax0;
  __m256 vMax2 = vMax0;
  __m256 vMax3 = vMax0;
  __m256 vUnord0 = _mm256_setzero_ps();
  __m256 vUnord1 = vUnord0;
  LongType j = 0;
  for (; j + 32 <= n; j += 32) {
    const __m256 s0 = _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_loadu_ps(src + j));
    const __m256 s1 = _mm256_add_ps(_mm256_loadu_ps(dst + j + 8), _mm256_loadu_ps(src + j + 8));
    const __m256 s2 = _mm256_add_ps(_mm256_loadu_ps(dst + j + 16), _mm256_loadu_ps(src + j + 16));
    const __m256 s3 = _mm256_add_ps(_mm256_loadu_ps(dst + j + 24), _mm256_loadu_ps(src + j + 24));
    _mm256_storeu_ps(dst + j, s0);
    _mm256_storeu_ps(dst + j + 8, s1);
    _mm256_storeu_ps(dst + j + 16, s2);
    _mm256_storeu_ps(dst + j + 24, s3);
    vUnord0 = _mm256_or_ps(vUnord0, _mm256_or_ps(_mm256_cmp_ps(s0, s0, _CMP_UNORD_Q),
                                                 _mm256_cmp_ps(s1, s1, _CMP_UNORD_Q)));
    vUnord1 = _mm256_or_ps(vUnord1, _mm256_or_ps(_mm256_cmp_ps(s2, s2, _CMP_UNORD_Q),
                                                 _mm256_cmp_ps(s3, s3, _CMP_UNORD_Q)));
    vMax0 = _mm256_max_ps(vMax0, s0);
    vMax1 = _mm256_max_ps(vMax1, s1);
    vMax2 = _mm256_max_ps(vMax2, s2);
    vMax3 = _mm256_max_ps(vMax3, s3);
  }
  __m256 vMax = _mm256_max_ps(_mm256_max_ps(vMax0, vMax1), _mm256_max_ps(vMax2, vMax3));
  __m256 vUnord = _mm256_or_ps(vUnord0, vUnord1);
  for (; j + 8 <= n; j += 8) {
    const __m256 sum = _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_loadu_ps(src + j));
    _mm256_storeu_ps(dst + j, sum);
    vUnord = _mm256_or_ps(vUnord, _mm256_cmp_ps(sum, sum, _CMP_UNORD_Q));
    vMax = _mm256_max_ps(vMax, sum);
  }
  for (LongType k = j; k < n; ++k) {
    dst[k] += src[k];
  }
  if (__builtin_expect(_mm256_movemask_ps(vUnord) != 0, 0)) {
    float rowMax = initMax;
    for (LongType k = 0; k < n; ++k) {
      rowMax = kernelspec::softmaxRowMax(softmax, rowMax, dst[k]);
    }
    return rowMax;
  }
  const __m128 lo = _mm256_castps256_ps128(vMax);
  const __m128 hi = _mm256_extractf128_ps(vMax, 1);
  __m128 m4 = _mm_max_ps(lo, hi);
  m4 = _mm_max_ps(m4, _mm_movehdup_ps(m4));
  float rowMax = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehl_ps(m4, m4)));
  for (; j < n; ++j) {
    rowMax = kernelspec::softmaxRowMax(softmax, rowMax, dst[j]);
  }
  return rowMax;
}

// True iff every element in p[0..n) is finite and |p[i]| <= maxAbs.
static __attribute__((target("avx2"))) bool checkAbsLeAvx2F32_(const float* p, LongType n, float maxAbs) {
  const __m256 vSign = _mm256_set1_ps(-0.0f);
  const __m256 vLim = _mm256_set1_ps(maxAbs);
  LongType i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256 m0 = _mm256_cmp_ps(_mm256_andnot_ps(vSign, _mm256_loadu_ps(p + i)), vLim, _CMP_LE_OQ);
    const __m256 m1 = _mm256_cmp_ps(_mm256_andnot_ps(vSign, _mm256_loadu_ps(p + i + 8)), vLim, _CMP_LE_OQ);
    const __m256 m2 = _mm256_cmp_ps(_mm256_andnot_ps(vSign, _mm256_loadu_ps(p + i + 16)), vLim, _CMP_LE_OQ);
    const __m256 m3 = _mm256_cmp_ps(_mm256_andnot_ps(vSign, _mm256_loadu_ps(p + i + 24)), vLim, _CMP_LE_OQ);
    const __m256 allOk = _mm256_and_ps(_mm256_and_ps(m0, m1), _mm256_and_ps(m2, m3));
    if (_mm256_movemask_ps(allOk) != 0xFF) return false;
  }
  for (; i + 8 <= n; i += 8) {
    const __m256 a = _mm256_andnot_ps(vSign, _mm256_loadu_ps(p + i));
    if (_mm256_movemask_ps(_mm256_cmp_ps(a, vLim, _CMP_LE_OQ)) != 0xFF) return false;
  }
  for (; i < n; ++i) {
    const float v = std::fabs(p[i]);
    if (!(v <= maxAbs)) return false;
  }
  return true;
}

// True iff every element in p[0..n) is IEEE-754 finite (neither Inf nor NaN).
static __attribute__((target("avx2"))) bool checkFiniteAvx2F32_(const float* p, LongType n) {
  const __m256i vExpMask = _mm256_set1_epi32(0x7f800000);
  LongType i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i n0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i)), vExpMask), vExpMask);
    const __m256i n1 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 8)), vExpMask), vExpMask);
    const __m256i n2 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 16)), vExpMask), vExpMask);
    const __m256i n3 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 24)), vExpMask), vExpMask);
    const __m256i anyBad = _mm256_or_si256(_mm256_or_si256(n0, n1), _mm256_or_si256(n2, n3));
    if (!_mm256_testz_si256(anyBad, anyBad)) return false;
  }
  for (; i + 8 <= n; i += 8) {
    const __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i nonFin = _mm256_cmpeq_epi32(_mm256_and_si256(bits, vExpMask), vExpMask);
    if (!_mm256_testz_si256(nonFin, nonFin)) return false;
  }
  for (; i < n; ++i) {
    if (!std::isfinite(p[i])) return false;
  }
  return true;
}

// Returns true iff every ptr[i] for i in [0, n) satisfies ptr[i] <= thresh (ordered, so NaN returns false).
// Strictly forward sequential loads maximize Zen 3 L1/L2 hardware stream prefetching on large bias matrices.
static __attribute__((target("avx2"))) bool checkAllLeThresholdAvx2F32_(
    const float* ptr, LongType n, float thresh) {
  const __m256 vThresh = _mm256_set1_ps(thresh);
  LongType i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256 m0 = _mm256_cmp_ps(_mm256_loadu_ps(ptr + i), vThresh, _CMP_LE_OQ);
    const __m256 m1 = _mm256_cmp_ps(_mm256_loadu_ps(ptr + i + 8), vThresh, _CMP_LE_OQ);
    const __m256 m2 = _mm256_cmp_ps(_mm256_loadu_ps(ptr + i + 16), vThresh, _CMP_LE_OQ);
    const __m256 m3 = _mm256_cmp_ps(_mm256_loadu_ps(ptr + i + 24), vThresh, _CMP_LE_OQ);
    const __m256 allMask = _mm256_and_ps(_mm256_and_ps(m0, m1), _mm256_and_ps(m2, m3));
    if (_mm256_movemask_ps(allMask) != 0xFF) return false;
  }
  for (; i + 8 <= n; i += 8) {
    if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(ptr + i), vThresh, _CMP_LE_OQ)) != 0xFF) return false;
  }
  for (; i < n; ++i) {
    if (!(ptr[i] <= thresh)) return false;
  }
  return true;
}

// Returns the smallest end in [rMin, rMax] such that every biasRow[j] for j in [end, rMax)
// satisfies biasRow[j] <= -5e8f (ordered, so NaN stops the scan immediately).
static __attribute__((target("avx2"))) LongType trimBiasTailAvx2F32_(
    const float* biasRow, LongType rMin, LongType rMax) {
  const __m256 vThresh = _mm256_set1_ps(-5.0e8f);
  LongType j = rMax;
  while (j - 32 >= rMin) {
    const __m256 m0 = _mm256_cmp_ps(_mm256_loadu_ps(biasRow + j - 8), vThresh, _CMP_LE_OQ);
    const __m256 m1 = _mm256_cmp_ps(_mm256_loadu_ps(biasRow + j - 16), vThresh, _CMP_LE_OQ);
    const __m256 m2 = _mm256_cmp_ps(_mm256_loadu_ps(biasRow + j - 24), vThresh, _CMP_LE_OQ);
    const __m256 m3 = _mm256_cmp_ps(_mm256_loadu_ps(biasRow + j - 32), vThresh, _CMP_LE_OQ);
    const __m256 allMask = _mm256_and_ps(_mm256_and_ps(m0, m1), _mm256_and_ps(m2, m3));
    if (_mm256_movemask_ps(allMask) != 0xFF) break;
    j -= 32;
  }
  while (j - 8 >= rMin) {
    const __m256 vb = _mm256_loadu_ps(biasRow + j - 8);
    if (_mm256_movemask_ps(_mm256_cmp_ps(vb, vThresh, _CMP_LE_OQ)) != 0xFF) break;
    j -= 8;
  }
  while (j > rMin && biasRow[j - 1] <= -5.0e8f) {
    --j;
  }
  return j;
}
#endif

template <typename AccT, typename T>
static inline AccT laneDot(const AccT* q, const T* k, LongType kStride, LongType n) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  if (kStride == 1 && flashCpuHasAvx2F16c_()) {
    if constexpr (std::is_same<AccT, float>::value && std::is_same<T, float>::value) {
      return laneDotAvx2F32_(q, k, n);
    } else if constexpr (std::is_same<AccT, float>::value && std::is_same<T, float16>::value) {
      return laneDotAvx2F16_(q, reinterpret_cast<const uint16_t*>(k), n);
    } else if constexpr (std::is_same<AccT, float>::value && std::is_same<T, bfloat16>::value) {
      return laneDotAvx2BF16_(q, reinterpret_cast<const uint16_t*>(k), n);
    }
  }
#endif
  AccT part[kDotLanes];
  for (int l = 0; l < kDotLanes; ++l) part[l] = static_cast<AccT>(0);
  const LongType full = n - n % kDotLanes;
  if (kStride == 1) {
    for (LongType d = 0; d < full; d += kDotLanes) {
      PRAGMA_OMP_SIMD
      for (int l = 0; l < kDotLanes; ++l) {
        part[l] += q[d + l] * static_cast<AccT>(k[d + l]);
      }
    }
  } else {
    for (LongType d = 0; d < full; d += kDotLanes) {
      PRAGMA_OMP_SIMD
      for (int l = 0; l < kDotLanes; ++l) {
        part[l] += q[d + l] * static_cast<AccT>(k[(d + l) * kStride]);
      }
    }
  }
  for (LongType d = full; d < n; ++d) {
    part[d - full] += q[d] * static_cast<AccT>(k[d * kStride]);
  }
  return ((part[0] + part[4]) + (part[1] + part[5])) + ((part[2] + part[6]) + (part[3] + part[7]));
}

// acc[d] += weight * v[d * vStride]. Every acc element keeps its own ascending-t sum, so
// vectorizing over d never reorders a sum: the contiguous and strided loops give identical bits.
template <typename AccT, typename T>
static inline void axpyRow(AccT* acc, AccT weight, const T* v, LongType vStride, LongType n) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  if (vStride == 1 && flashCpuHasAvx2F16c_()) {
    if constexpr (std::is_same<AccT, float>::value && std::is_same<T, float>::value) {
      axpyRowAvx2F32_(acc, weight, v, n);
      return;
    } else if constexpr (std::is_same<AccT, float>::value && std::is_same<T, float16>::value) {
      axpyRowAvx2F16_(acc, weight, reinterpret_cast<const uint16_t*>(v), n);
      return;
    } else if constexpr (std::is_same<AccT, float>::value && std::is_same<T, bfloat16>::value) {
      axpyRowAvx2BF16_(acc, weight, reinterpret_cast<const uint16_t*>(v), n);
      return;
    }
  }
#endif
  if (vStride == 1) {
    PRAGMA_OMP_SIMD
    for (LongType d = 0; d < n; ++d) acc[d] += weight * static_cast<AccT>(v[d]);
  } else {
    PRAGMA_OMP_SIMD
    for (LongType d = 0; d < n; ++d) acc[d] += weight * static_cast<AccT>(v[d * vStride]);
  }
}

// Unified GQA-grouped single-pass KV streaming helpers parameterized by AccT (HostAttentionAcc<T>::type):
// Dispatch to AVX2/F16C kernels on x86_64 when AccT == float and supported, and run portable
// PRAGMA_OMP_SIMD single-pass K/V row streaming for all SD_FLOAT_TYPES (including DOUBLE/AccT=double)
// and on ARM64 / non-AVX2 CPUs.
template <typename AccT, typename T>
static inline void flashGqaConvertQ_(AccT* dst, const T* src, LongType n) {
  if constexpr (std::is_same<T, AccT>::value) {
    std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(AccT));
  } else {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if constexpr (std::is_same<AccT, float>::value) {
      if (flashCpuHasAvx2F16c_()) {
#if defined(HAS_FLOAT16)
        if constexpr (std::is_same<T, float16>::value) {
          cvtF16ToF32Avx2_(dst, reinterpret_cast<const uint16_t*>(src), n);
          return;
        }
#endif
#if defined(HAS_BFLOAT16)
        if constexpr (std::is_same<T, bfloat16>::value) {
          cvtBF16ToF32Avx2_(dst, reinterpret_cast<const uint16_t*>(src), n);
          return;
        }
#endif
      }
    }
#endif
    PRAGMA_OMP_SIMD
    for (LongType d = 0; d < n; ++d) dst[d] = static_cast<AccT>(src[d]);
  }
}

template <typename T, typename AccT>
static inline void flashGqaConvertOut_(T* dst, const AccT* src, LongType n) {
  if constexpr (std::is_same<T, AccT>::value) {
    std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(T));
  } else {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && defined(HAS_FLOAT16)
    if constexpr (std::is_same<AccT, float>::value && std::is_same<T, float16>::value) {
      if (flashCpuHasAvx2F16c_()) {
        cvtF32ToF16Avx2_(reinterpret_cast<uint16_t*>(dst), src, n);
        return;
      }
    }
#endif
    PRAGMA_OMP_SIMD
    for (LongType d = 0; d < n; ++d) dst[d] = static_cast<T>(src[d]);
  }
}

template <typename AccT>
static inline AccT flashGqaSoftmaxWeights_(AccT* w, LongType minKV, LongType maxKV, AccT maxLogit) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  if constexpr (std::is_same<AccT, float>::value) {
    if (flashCpuHasAvx2F16c_()) {
      return flashAttnSoftmaxWeightsAvx2DispatchF32_(w, minKV, maxKV, maxLogit);
    }
  }
#endif
  const HostSoftmaxLane<AccT> softmax{};
  AccT sumExp = static_cast<AccT>(0);
  for (LongType t = minKV; t < maxKV; ++t) {
    const AccT wt = kernelspec::softmaxWeight(softmax, w[t], maxLogit);
    w[t] = wt;
    sumExp += wt;
  }
  return sumExp;
}

template <int G, typename AccT, typename T, typename B, bool HasBias>
static inline void flashGqaScoreRange_(const AccT* const qa[G], const T* kBase, LongType kStride,
                                       LongType headDim, LongType tBegin, LongType tEnd,
                                       AccT scaleAcc, const B* const biasRows[G], LongType biasS3,
                                       AccT* const wOut[G], AccT maxLogit[G]) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  if constexpr (std::is_same<AccT, float>::value) {
    if (flashCpuHasAvx2F16c_()) {
      if constexpr (std::is_same<T, float>::value) {
        flashAttnGqaScoreRangeAvx2F32_<G, B, HasBias>(qa, kBase, kStride, headDim, tBegin, tEnd,
                                                     scaleAcc, biasRows, HasBias ? biasS3 : 0, wOut, maxLogit);
        return;
      }
#if defined(HAS_FLOAT16)
      if constexpr (std::is_same<T, float16>::value) {
        flashAttnGqaScoreRangeAvx2Lowp_<G, false, B, HasBias>(
            qa, reinterpret_cast<const uint16_t*>(kBase), kStride, headDim, tBegin, tEnd,
            scaleAcc, biasRows, HasBias ? biasS3 : 0, wOut, maxLogit);
        return;
      }
#endif
#if defined(HAS_BFLOAT16)
      if constexpr (std::is_same<T, bfloat16>::value) {
        flashAttnGqaScoreRangeAvx2Lowp_<G, true, B, HasBias>(
            qa, reinterpret_cast<const uint16_t*>(kBase), kStride, headDim, tBegin, tEnd,
            scaleAcc, biasRows, HasBias ? biasS3 : 0, wOut, maxLogit);
        return;
      }
#endif
    }
  }
#endif
  const HostSoftmaxLane<AccT> softmax{};
  AccT kTmpStack[256];
  std::vector<AccT> kTmpHeap;
  AccT* kTmp = kTmpStack;
  if constexpr (!std::is_same<T, AccT>::value) {
    if (headDim > 256) {
      kTmpHeap.resize(static_cast<size_t>(headDim));
      kTmp = kTmpHeap.data();
    }
  }
  for (LongType t = tBegin; t < tEnd; ++t) {
    const T* kRow = kBase + t * kStride;
    const AccT* kAcc = nullptr;
    if constexpr (std::is_same<T, AccT>::value) {
      kAcc = kRow;
    } else {
      PRAGMA_OMP_SIMD
      for (LongType d = 0; d < headDim; ++d) kTmp[d] = static_cast<AccT>(kRow[d]);
      kAcc = kTmp;
    }
    for (int g = 0; g < G; ++g) {
      const AccT* qg = qa[g];
      AccT dot = static_cast<AccT>(0);
      PRAGMA_OMP_SIMD
      for (LongType d = 0; d < headDim; ++d) dot += qg[d] * kAcc[d];
      AccT logit = dot * scaleAcc;
      if constexpr (HasBias) {
        if (biasRows[g] != nullptr) logit += static_cast<AccT>(biasRows[g][t * biasS3]);
      }
      wOut[g][t] = logit;
      maxLogit[g] = kernelspec::softmaxRowMax(softmax, maxLogit[g], logit);
    }
  }
}

template <int G, typename AccT, typename T>
static inline void flashGqaPvRange_(AccT* const aPtrs[G], const AccT* const wIn[G],
                                    const T* vBase, LongType vStride, LongType valueDim,
                                    LongType tBegin, LongType tEnd) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  if constexpr (std::is_same<AccT, float>::value) {
    if (flashCpuHasAvx2F16c_()) {
      if constexpr (std::is_same<T, float>::value) {
        flashAttnGqaPvRangeAvx2F32_<G>(aPtrs, wIn, vBase, vStride, valueDim, tBegin, tEnd);
        return;
      }
#if defined(HAS_FLOAT16)
      if constexpr (std::is_same<T, float16>::value) {
        flashAttnGqaPvRangeAvx2Lowp_<G, false>(
            aPtrs, wIn, reinterpret_cast<const uint16_t*>(vBase), vStride, valueDim, tBegin, tEnd);
        return;
      }
#endif
#if defined(HAS_BFLOAT16)
      if constexpr (std::is_same<T, bfloat16>::value) {
        flashAttnGqaPvRangeAvx2Lowp_<G, true>(
            aPtrs, wIn, reinterpret_cast<const uint16_t*>(vBase), vStride, valueDim, tBegin, tEnd);
        return;
      }
#endif
    }
  }
#endif
  AccT vTmpStack[256];
  std::vector<AccT> vTmpHeap;
  AccT* vTmp = vTmpStack;
  if constexpr (!std::is_same<T, AccT>::value) {
    if (valueDim > 256) {
      vTmpHeap.resize(static_cast<size_t>(valueDim));
      vTmp = vTmpHeap.data();
    }
  }
  for (LongType t = tBegin; t < tEnd; ++t) {
    bool anyNonZero = false;
    for (int g = 0; g < G; ++g) {
      if (wIn[g][t] != static_cast<AccT>(0)) {
        anyNonZero = true;
        break;
      }
    }
    if (!anyNonZero) continue;
    const T* vRow = vBase + t * vStride;
    const AccT* vAcc = nullptr;
    if constexpr (std::is_same<T, AccT>::value) {
      vAcc = vRow;
    } else {
      PRAGMA_OMP_SIMD
      for (LongType d = 0; d < valueDim; ++d) vTmp[d] = static_cast<AccT>(vRow[d]);
      vAcc = vTmp;
    }
    for (int g = 0; g < G; ++g) {
      const AccT wt = wIn[g][t];
      if (wt == static_cast<AccT>(0)) continue;
      AccT* ag = aPtrs[g];
      PRAGMA_OMP_SIMD
      for (LongType d = 0; d < valueDim; ++d) ag[d] += wt * vAcc[d];
    }
  }
}

// Per-row BSHD attention on the host: one (batch, query row, head) per work item. Mirrors the
// CUDA fusedGQADecodeKernel / fusedGQAAttentionWithScores4DKernel contract row for row, so a
// multi-row target window and the chained single-token decode share one reduction path (window
// row qi computes exactly what the decode at cache_position + qi computes). With an admitted
// current window (currentKeyWindow/currentValueWindow [batch, currentSeq, kvHeads, headDim] plus
// the cache_position scalar) query row qi sits at cache row currentStart + qi, rows
// [currentStart, currentStart + currentSeq) are read from the window, and only the written
// prefix [0, min(currentStart + currentSeq, seqKV)) is attended (further capped at
// currentStart + qi + 1 when causal), whatever the bias holds. A window without rows (currentSeq 0) adds no
// key: only the prefix [0, cache_position) is attended, the query rows right-aligned to it
// (AttentionCacheWindow.h, the rule every kernel here shares). Without a window the query rows
// are right-aligned to the end of the cache and the bias alone masks. The bias (B, its own native
// float storage dtype, converted straight to AccT as the CUDA kernels and the compiled row
// programs read it) is read through fusedGQADecodeCuda's broadcast-safe [batch, head, query, key] strides: rank 0-4,
// size-1 dims read with stride zero. Logits, softmax state and the output accumulator use the
// CUDA kernels' AccT; an excluded logit (-inf, from the bound or the bias) weighs exactly 0, so
// a fully excluded row yields zero scores and a zero output, like the CUDA kernels.
template <typename T, typename B>
static void cpuDecode4D_(NDArray* query, NDArray* key, NDArray* value,
                         NDArray* output, double scale, bool isCausal,
                         NDArray* attentionBias,
                         NDArray* attentionScores,
                         NDArray* attentionLogits,
                         NDArray* currentKeyWindow,
                         NDArray* currentValueWindow,
                         const void* currentKvPosition,
                         int windowSize,
                         NDArray* sparseBlockIndices = nullptr,
                         int sparseBlockSize = 0,
                         LongType currentKvPositionBatchStride = 0) {
  using AccT = typename HostAttentionAcc<T>::type;
  const LongType batch = query->sizeAt(0);
  const LongType seqQ = query->sizeAt(1);
  const LongType numHeads = query->sizeAt(2);
  const LongType headDim = query->sizeAt(3);
  const LongType valueDim = value->sizeAt(3);
  const LongType seqLenKV = key->sizeAt(1);
  const LongType numKvHeads = key->sizeAt(2);
  const LongType headsPerKvHead = numHeads / numKvHeads;

  // Host builds hand the op's INT64 cache_position host buffer through dspBufferConst.
  const LongType currentSeq =
      currentKeyWindow != nullptr ? currentKeyWindow->sizeAt(1) : 0;
  const LongType* kvPosPtr =
      (currentKeyWindow != nullptr && currentValueWindow != nullptr)
          ? reinterpret_cast<const LongType*>(currentKvPosition)
          : nullptr;
  const LongType checkCount = (kvPosPtr != nullptr && currentKvPositionBatchStride != 0) ? batch : 1;
  LongType maxWrittenKV = 0;
  bool anyValidCurrentWindow = false;
  for (LongType bb = 0; bb < checkCount; ++bb) {
    const AttentionCacheWindow cw = attentionCacheWindowForBatch(
        kvPosPtr, currentKvPositionBatchStride, bb, currentSeq, seqLenKV, seqQ);
    if (cw.positionOutOfRange) {
      throwKernelStatus(KernelStatusReport{KERNEL_STATUS_ATTENTION_WINDOW, cw.requestedStart, cw.startLimit});
    }
    if (cw.writtenKV > maxWrittenKV) maxWrittenKV = cw.writtenKV;
    if (cw.readsWindow) anyValidCurrentWindow = true;
  }
  const AttentionCacheWindow cacheWindow = attentionCacheWindowForBatch(
      kvPosPtr, currentKvPositionBatchStride, 0, currentSeq, seqLenKV, seqQ);
  const LongType currentStart = cacheWindow.start;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  const T* curKBuf = anyValidCurrentWindow ? currentKeyWindow->bufferAsT<T>() : nullptr;
  const T* curVBuf = anyValidCurrentWindow ? currentValueWindow->bufferAsT<T>() : nullptr;
  const LongType cK0 = anyValidCurrentWindow ? currentKeyWindow->strideAt(0) : 0;
  const LongType cK1 = anyValidCurrentWindow ? currentKeyWindow->strideAt(1) : 0;
  const LongType cK2 = anyValidCurrentWindow ? currentKeyWindow->strideAt(2) : 0;
  const LongType cK3 = anyValidCurrentWindow ? currentKeyWindow->strideAt(3) : 0;
  const LongType cV0 = anyValidCurrentWindow ? currentValueWindow->strideAt(0) : 0;
  const LongType cV1 = anyValidCurrentWindow ? currentValueWindow->strideAt(1) : 0;
  const LongType cV2 = anyValidCurrentWindow ? currentValueWindow->strideAt(2) : 0;
  const LongType cV3 = anyValidCurrentWindow ? currentValueWindow->strideAt(3) : 0;

  const LongType writtenKV = maxWrittenKV;

  const T* qBuf = query->bufferAsT<T>();
  const T* kBuf = key->bufferAsT<T>();
  const T* vBuf = value->bufferAsT<T>();
  T* outBuf = output->bufferAsT<T>();

  // The caller admits only query-dtype scores/logits, and a native float bias of any width
  // (forward4D converts any other bias dtype to the accumulator dtype first).
  T* scoresBuf = (attentionScores != nullptr && !attentionScores->isEmpty())
                     ? attentionScores->bufferAsT<T>() : nullptr;
  T* logitsBuf = (attentionLogits != nullptr && !attentionLogits->isEmpty())
                     ? attentionLogits->bufferAsT<T>() : nullptr;
  const B* biasBuf = (attentionBias != nullptr && !attentionBias->isEmpty())
                       ? attentionBias->bufferAsT<B>() : nullptr;

  const LongType qS0 = query->strideAt(0);
  const LongType qS1 = query->strideAt(1);
  const LongType qS2 = query->strideAt(2);
  const LongType qS3 = query->strideAt(3);
  const LongType kS0 = key->strideAt(0);
  const LongType kS1 = key->strideAt(1);
  const LongType kS2 = key->strideAt(2);
  const LongType kS3 = key->strideAt(3);
  const LongType vS0 = value->strideAt(0);
  const LongType vS1 = value->strideAt(1);
  const LongType vS2 = value->strideAt(2);
  const LongType vS3 = value->strideAt(3);
  const LongType oS0 = output->strideAt(0);
  const LongType oS1 = output->strideAt(1);
  const LongType oS2 = output->strideAt(2);
  const LongType oS3 = output->strideAt(3);

  // Scores/logits are [batch, numHeads, seqQ, seqKV].
  LongType scoreS0 = 0, scoreS1 = 0, scoreS2 = 0, scoreS3 = 0;
  if (scoresBuf != nullptr) {
    scoreS0 = attentionScores->strideAt(0);
    scoreS1 = attentionScores->strideAt(1);
    scoreS2 = attentionScores->strideAt(2);
    scoreS3 = attentionScores->strideAt(3);
  }
  LongType logitsS0 = 0, logitsS1 = 0, logitsS2 = 0, logitsS3 = 0;
  if (logitsBuf != nullptr) {
    logitsS0 = attentionLogits->strideAt(0);
    logitsS1 = attentionLogits->strideAt(1);
    logitsS2 = attentionLogits->strideAt(2);
    logitsS3 = attentionLogits->strideAt(3);
  }

  // fusedGQADecodeCuda's bias normalization: logical [batch, head, query, key] strides, zero on
  // size-1 dims, so a broadcast bias never reads past its storage.
  LongType biasS0 = 0, biasS1 = 0, biasS2 = 0, biasS3 = 0;
  if (biasBuf != nullptr) {
    const int biasRank = attentionBias->rankOf();
    if (biasRank == 4) {
      biasS0 = attentionBias->sizeAt(0) > 1 ? attentionBias->strideAt(0) : 0;
      biasS1 = attentionBias->sizeAt(1) > 1 ? attentionBias->strideAt(1) : 0;
      biasS2 = attentionBias->sizeAt(2) > 1 ? attentionBias->strideAt(2) : 0;
      biasS3 = attentionBias->sizeAt(3) > 1 ? attentionBias->strideAt(3) : 0;
    } else if (biasRank == 3) {
      biasS0 = attentionBias->sizeAt(0) > 1 ? attentionBias->strideAt(0) : 0;
      biasS2 = attentionBias->sizeAt(1) > 1 ? attentionBias->strideAt(1) : 0;
      biasS3 = attentionBias->sizeAt(2) > 1 ? attentionBias->strideAt(2) : 0;
    } else if (biasRank == 2) {
      biasS2 = attentionBias->sizeAt(0) > 1 ? attentionBias->strideAt(0) : 0;
      biasS3 = attentionBias->sizeAt(1) > 1 ? attentionBias->strideAt(1) : 0;
    } else {
      biasS3 = attentionBias->lengthOf() > 1 ? attentionBias->strideAt(0) : 0;
    }
  }

  const HostSoftmaxLane<AccT> softmax{};
  const AccT masked = kernelspec::softmaxMaskedScore(softmax);
  const AccT scaleAcc = static_cast<AccT>(scale);
  const LongType rowsPerBatch = seqQ * numHeads;
  int numeratorExponent = 0;
  std::frexp(static_cast<AccT>(seqLenKV), &numeratorExponent);
  const AccT numeratorScale = std::ldexp(static_cast<AccT>(1), -numeratorExponent);

  // GQA-grouped single-pass KV cache streaming for seqQ == 1 decode:
  // Parallelizes over (batch, kvHead) across all SD_FLOAT_TYPES using AccT (HostAttentionAcc<T>::type)
  // so each K/V cache row is streamed ONCE for all headsPerKvHead in {2, 3, 4, 8} query heads.
  {
    const bool supportedGqaGroup =
        headsPerKvHead == 2 || headsPerKvHead == 3 || headsPerKvHead == 4 || headsPerKvHead == 8;
    if (currentKvPositionBatchStride == 0 && sparseBlockIndices == nullptr && seqQ == 1 && supportedGqaGroup &&
        kS3 == 1 && vS3 == 1) {
      const LongType queryPosition = cacheWindow.queryPosition(0);
      LongType boundKV = writtenKV;
      if (isCausal) {
        boundKV = sd::math::sd_min<LongType>(queryPosition + 1, boundKV);
      } else if (windowSize > 0) {
        boundKV = sd::math::sd_min<LongType>(queryPosition + static_cast<LongType>(windowSize), boundKV);
      }
      const LongType maxKV = boundKV > 0 ? boundKV : 0;
      const LongType rawMinKV = windowSize > 0
          ? queryPosition - static_cast<LongType>(windowSize) + 1
          : static_cast<LongType>(0);
      const LongType minKV = rawMinKV > 0 ? sd::math::sd_min<LongType>(rawMinKV, maxKV) : static_cast<LongType>(0);
      const LongType winBegin =
          validCurrentWindow ? sd::math::sd_max<LongType>(minKV, sd::math::sd_min<LongType>(maxKV, currentStart))
                             : maxKV;
      const LongType winEnd =
          validCurrentWindow
              ? sd::math::sd_max<LongType>(winBegin, sd::math::sd_min<LongType>(maxKV, currentStart + currentSeq))
              : maxKV;

      auto dispatchGqa = [&](auto gTag) {
        using GTag = decltype(gTag);
        const LongType totalGroups = batch * numKvHeads;
        auto gqaFunc = PRAGMA_THREADS_FOR {
          constexpr int G = GTag::value;
          constexpr LongType kStackWeights = 4096;
          AccT weightsStack[G * kStackWeights];
          AccT accStack[G * 256];
          AccT qRowStack[G * 256];
          std::vector<AccT> weightsHeap;
          std::vector<AccT> accHeap;
          std::vector<AccT> qRowHeap;
          AccT* wBase = weightsStack;
          if (maxKV > kStackWeights) {
            weightsHeap.resize(static_cast<size_t>(G) * static_cast<size_t>(maxKV));
            wBase = weightsHeap.data();
          }
          AccT* aBase = accStack;
          if (valueDim > 256) {
            accHeap.resize(static_cast<size_t>(G) * static_cast<size_t>(valueDim));
            aBase = accHeap.data();
          }
          AccT* qBase = qRowStack;
          if (headDim > 256) {
            qRowHeap.resize(static_cast<size_t>(G) * static_cast<size_t>(headDim));
            qBase = qRowHeap.data();
          }
          const LongType wStride = maxKV > kStackWeights ? maxKV : kStackWeights;
          const LongType aStride = valueDim > 256 ? valueDim : 256;
          const LongType qStride = headDim > 256 ? headDim : 256;
          AccT* wPtrs[G];
          AccT* aPtrs[G];
          AccT* qaPtrs[G];
          for (int g = 0; g < G; ++g) {
            wPtrs[g] = wBase + static_cast<LongType>(g) * wStride;
            aPtrs[g] = aBase + static_cast<LongType>(g) * aStride;
            qaPtrs[g] = qBase + static_cast<LongType>(g) * qStride;
          }

          for (auto grp = start; grp < stop; grp += increment) {
            const LongType b = grp / numKvHeads;
            const LongType kvHead = grp % numKvHeads;
            const LongType h0 = kvHead * G;
            const B* biasRows[G];
            AccT maxLogit[G];
            for (int g = 0; g < G; ++g) {
              const LongType h = h0 + g;
              const T* q = qBuf + b * qS0 + h * qS2;
              if (qS3 == 1) {
                flashGqaConvertQ_<AccT, T>(qaPtrs[g], q, headDim);
              } else {
                for (LongType d = 0; d < headDim; ++d) qaPtrs[g][d] = static_cast<AccT>(q[d * qS3]);
              }
              biasRows[g] = biasBuf != nullptr ? (biasBuf + b * biasS0 + h * biasS1) : nullptr;
              maxLogit[g] = masked;
            }
            const AccT* qaConst[G];
            for (int g = 0; g < G; ++g) qaConst[g] = qaPtrs[g];
            const T* kHeadBase = kBuf + b * kS0 + kvHead * kS2;
            const T* curKHeadBase = validCurrentWindow ? (curKBuf + b * cK0 + kvHead * cK2) : nullptr;

            auto runScore = [&](const T* base, LongType stride, LongType tBegin, LongType tEnd,
                                const B* const* bRows, AccT* const* wOut) {
              if (biasBuf != nullptr) {
                flashGqaScoreRange_<GTag::value, AccT, T, B, true>(qaConst, base, stride, headDim, tBegin, tEnd,
                                                                   scaleAcc, bRows, biasS3, wOut, maxLogit);
              } else {
                flashGqaScoreRange_<GTag::value, AccT, T, B, false>(qaConst, base, stride, headDim, tBegin, tEnd,
                                                                    scaleAcc, bRows, 0, wOut, maxLogit);
              }
            };

            if (minKV < winBegin) {
              runScore(kHeadBase, kS1, minKV, winBegin, biasRows, wPtrs);
            }
            if (winBegin < winEnd) {
              if (cK3 == 1) {
                const B* winBiasRows[G];
                AccT* wWin[G];
                for (int g = 0; g < G; ++g) {
                  winBiasRows[g] = biasRows[g] != nullptr ? (biasRows[g] + winBegin * biasS3) : nullptr;
                  wWin[g] = wPtrs[g] + winBegin;
                }
                runScore(curKHeadBase + (winBegin - currentStart) * cK1, cK1, 0, winEnd - winBegin,
                         winBiasRows, wWin);
              } else {
                for (LongType t = winBegin; t < winEnd; ++t) {
                  const T* k = curKHeadBase + (t - currentStart) * cK1;
                  for (int g = 0; g < G; ++g) {
                    AccT logit = laneDot<AccT, T>(qaPtrs[g], k, cK3, headDim) * scaleAcc;
                    if (biasRows[g] != nullptr) logit += static_cast<AccT>(biasRows[g][t * biasS3]);
                    wPtrs[g][t] = logit;
                    maxLogit[g] = kernelspec::softmaxRowMax(softmax, maxLogit[g], logit);
                  }
                }
              }
            }
            if (winEnd < maxKV) {
              runScore(kHeadBase, kS1, winEnd, maxKV, biasRows, wPtrs);
            }

            if (logitsBuf != nullptr) {
              for (int g = 0; g < G; ++g) {
                T* logitsRow = logitsBuf + b * logitsS0 + (h0 + g) * logitsS1;
                for (LongType t = 0; t < minKV; ++t) logitsRow[t * logitsS3] = static_cast<T>(masked);
                for (LongType t = minKV; t < maxKV; ++t) logitsRow[t * logitsS3] = static_cast<T>(wPtrs[g][t]);
                for (LongType t = maxKV; t < seqLenKV; ++t) logitsRow[t * logitsS3] = static_cast<T>(masked);
              }
            }

            AccT invSum[G];
            for (int g = 0; g < G; ++g) {
              const AccT sumExp = flashGqaSoftmaxWeights_<AccT>(wPtrs[g], minKV, maxKV, maxLogit[g]);
              invSum[g] = kernelspec::softmaxInverseMass(softmax, sumExp);
              if (scoresBuf != nullptr) {
                T* scoresRow = scoresBuf + b * scoreS0 + (h0 + g) * scoreS1;
                const AccT invS = invSum[g];
                for (LongType t = 0; t < minKV; ++t) scoresRow[t * scoreS3] = static_cast<T>(0);
                for (LongType t = minKV; t < maxKV; ++t) scoresRow[t * scoreS3] = static_cast<T>(wPtrs[g][t] * invS);
                for (LongType t = maxKV; t < seqLenKV; ++t) scoresRow[t * scoreS3] = static_cast<T>(0);
              }
              std::memset(aPtrs[g], 0, static_cast<size_t>(valueDim) * sizeof(AccT));
            }

            const AccT* wConst[G];
            for (int g = 0; g < G; ++g) wConst[g] = wPtrs[g];
            const T* vHeadBase = vBuf + b * vS0 + kvHead * vS2;
            const T* curVHeadBase = validCurrentWindow ? (curVBuf + b * cV0 + kvHead * cV2) : nullptr;

            auto runPv = [&](const AccT* const* wIn, const T* base, LongType stride,
                             LongType tBegin, LongType tEnd) {
              flashGqaPvRange_<GTag::value, AccT, T>(aPtrs, wIn, base, stride, valueDim, tBegin, tEnd);
            };

            if (minKV < winBegin) {
              runPv(wConst, vHeadBase, vS1, minKV, winBegin);
            }
            if (winBegin < winEnd) {
              if (cV3 == 1) {
                const AccT* wWin[G];
                for (int g = 0; g < G; ++g) wWin[g] = wPtrs[g] + winBegin;
                runPv(wWin, curVHeadBase + (winBegin - currentStart) * cV1, cV1, 0, winEnd - winBegin);
              } else {
                for (LongType t = winBegin; t < winEnd; ++t) {
                  const T* vp = curVHeadBase + (t - currentStart) * cV1;
                  for (int g = 0; g < G; ++g) {
                    axpyRow<AccT, T>(aPtrs[g], wPtrs[g][t], vp, cV3, valueDim);
                  }
                }
              }
            }
            if (winEnd < maxKV) {
              runPv(wConst, vHeadBase, vS1, winEnd, maxKV);
            }

            for (int g = 0; g < G; ++g) {
              AccT* ag = aPtrs[g];
              const AccT invS = invSum[g];
              for (LongType d = 0; d < valueDim; ++d) {
                if (std::isfinite(ag[d])) {
                  ag[d] *= invS;
                  continue;
                }
                AccT scaled = static_cast<AccT>(0);
                for (LongType t = minKV; t < maxKV; ++t) {
                  const LongType currentIndex = t - currentStart;
                  const bool useCurrent =
                      validCurrentWindow && currentIndex >= 0 && currentIndex < currentSeq;
                  const T* v = useCurrent ? curVBuf + b * cV0 + currentIndex * cV1 + kvHead * cV2
                                          : vBuf + b * vS0 + t * vS1 + kvHead * vS2;
                  scaled += (wPtrs[g][t] * numeratorScale) * static_cast<AccT>(v[d * (useCurrent ? cV3 : vS3)]);
                }
                ag[d] = scaled * std::ldexp(invS, numeratorExponent);
              }
              T* out = outBuf + b * oS0 + (h0 + g) * oS2;
              if (oS3 == 1) {
                flashGqaConvertOut_<T, AccT>(out, ag, valueDim);
              } else {
                for (LongType d = 0; d < valueDim; ++d) out[d * oS3] = static_cast<T>(ag[d]);
              }
            }
          }
        };
        if (totalGroups <= 1) {
          gqaFunc(0, 0, totalGroups, 1);
        } else {
          const int workers = static_cast<int>(std::min<LongType>(totalGroups, 8));
          struct GqaCtx {
            decltype(&gqaFunc) fn;
            LongType total;
            int workers;
          } gctx{&gqaFunc, totalGroups, workers};
          auto runGroupTask = +[](int taskId, void* raw) {
            const auto* c = static_cast<const GqaCtx*>(raw);
            const LongType base = c->total / c->workers;
            const LongType rem = c->total % c->workers;
            const LongType r0 = taskId * base + (taskId < rem ? taskId : rem);
            const LongType r1 = r0 + base + (taskId < rem ? 1 : 0);
            if (r0 < r1) (*c->fn)(static_cast<uint64_t>(taskId), static_cast<int64_t>(r0), static_cast<int64_t>(r1), 1);
          };
          if (!detail::tryRunCpuDecodeSpinTasks(workers, runGroupTask, &gctx)) {
            const LongType physMax = std::min<LongType>(
                16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
            samediff::Threads::parallel_tad(gqaFunc, 0, totalGroups, 1, std::min<LongType>(totalGroups, physMax));
          }
        }
      };

      if (headsPerKvHead == 2) {
        dispatchGqa(std::integral_constant<int, 2>{});
      } else if (headsPerKvHead == 3) {
        dispatchGqa(std::integral_constant<int, 3>{});
      } else if (headsPerKvHead == 4) {
        dispatchGqa(std::integral_constant<int, 4>{});
      } else {
        dispatchGqa(std::integral_constant<int, 8>{});
      }
      output->tickWriteHost();
      if (attentionScores != nullptr && !attentionScores->isEmpty()) attentionScores->tickWriteHost();
      if (attentionLogits != nullptr && !attentionLogits->isEmpty()) attentionLogits->tickWriteHost();
      return;
    }
  }

  // One (batch, query row, head) per iteration; every row writes disjoint output/score/logit rows.
  auto func = PRAGMA_THREADS_FOR {
    constexpr LongType kScalarStackWeights = 4096;
    AccT weightsStack[kScalarStackWeights];
    AccT accStack[256];
    AccT qRowStack[256];
    std::vector<AccT> weightsHeap;
    std::vector<AccT> accHeap;
    std::vector<AccT> qRowHeap;
    AccT* w = weightsStack;
    if (writtenKV > kScalarStackWeights) {
      weightsHeap.resize(static_cast<size_t>(writtenKV));
      w = weightsHeap.data();
    }
    AccT* a = accStack;
    if (valueDim > 256) {
      accHeap.resize(static_cast<size_t>(valueDim));
      a = accHeap.data();
    }
    AccT* qa = qRowStack;
    if (headDim > 256) {
      qRowHeap.resize(static_cast<size_t>(headDim));
      qa = qRowHeap.data();
    }
    for (auto row = start; row < stop; row += increment) {
      const LongType b = row / rowsPerBatch;
      const LongType qi = (row % rowsPerBatch) / numHeads;
      const LongType h = row % numHeads;
      const LongType kvHead = h / headsPerKvHead;
      const AttentionCacheWindow rowWindow = (currentKvPositionBatchStride != 0 && kvPosPtr != nullptr)
          ? attentionCacheWindowForBatch(kvPosPtr, currentKvPositionBatchStride, b, currentSeq, seqLenKV, seqQ)
          : cacheWindow;
      const LongType currentStart = rowWindow.start;
      const bool validCurrentWindow = rowWindow.readsWindow;
      const LongType queryPosition = rowWindow.queryPosition(qi);
      LongType boundKV = rowWindow.writtenKV;
      if (isCausal) {
        boundKV = sd::math::sd_min<LongType>(queryPosition + 1, boundKV);
      } else if (windowSize > 0) {
        boundKV = sd::math::sd_min<LongType>(queryPosition + static_cast<LongType>(windowSize), boundKV);
      }
      const LongType maxKV = boundKV > 0 ? boundKV : 0;
      // windowSize > 0 excludes keys outside the sliding window: [queryPosition - windowSize + 1, queryPosition]
      // when isCausal, or the symmetric band [queryPosition - windowSize + 1, queryPosition + windowSize - 1]
      // when !isCausal (matching flashWindowKeyExcluded so explicit causal masks work identically).
      const LongType rawMinKV = windowSize > 0
          ? queryPosition - static_cast<LongType>(windowSize) + 1
          : static_cast<LongType>(0);
      const LongType minKV = rawMinKV > 0 ? sd::math::sd_min<LongType>(rawMinKV, maxKV) : static_cast<LongType>(0);
      const T* q = qBuf + b * qS0 + qi * qS1 + h * qS2;
      T* logitsRow = logitsBuf != nullptr
          ? logitsBuf + b * logitsS0 + h * logitsS1 + qi * logitsS2 : nullptr;
      T* scoresRow = scoresBuf != nullptr
          ? scoresBuf + b * scoreS0 + h * scoreS1 + qi * scoreS2 : nullptr;
      const B* biasRow = biasBuf != nullptr
          ? biasBuf + b * biasS0 + h * biasS1 + qi * biasS2 : nullptr;

      // The query row is converted to AccT once per row instead of once per key.
      if (qS3 == 1) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        if (flashCpuHasAvx2F16c_()) {
          if constexpr (std::is_same<AccT, float>::value && std::is_same<T, float>::value) {
            std::memcpy(qa, q, static_cast<size_t>(headDim) * sizeof(float));
          } else if constexpr (std::is_same<AccT, float>::value && std::is_same<T, float16>::value) {
            cvtF16ToF32Avx2_(qa, reinterpret_cast<const uint16_t*>(q), headDim);
          } else if constexpr (std::is_same<AccT, float>::value && std::is_same<T, bfloat16>::value) {
            cvtBF16ToF32Avx2_(qa, reinterpret_cast<const uint16_t*>(q), headDim);
          } else {
            PRAGMA_OMP_SIMD
            for (LongType d = 0; d < headDim; ++d) qa[d] = static_cast<AccT>(q[d]);
          }
        } else
#endif
        {
          PRAGMA_OMP_SIMD
          for (LongType d = 0; d < headDim; ++d) qa[d] = static_cast<AccT>(q[d]);
        }
      } else {
        PRAGMA_OMP_SIMD
        for (LongType d = 0; d < headDim; ++d) qa[d] = static_cast<AccT>(q[d * qS3]);
      }

      const LongType winBegin =
          validCurrentWindow ? sd::math::sd_max<LongType>(minKV, sd::math::sd_min<LongType>(maxKV, currentStart))
                             : maxKV;
      const LongType winEnd =
          validCurrentWindow
              ? sd::math::sd_max<LongType>(winBegin, sd::math::sd_min<LongType>(maxKV, currentStart + currentSeq))
              : maxKV;
      const T* kHeadBase = kBuf + b * kS0 + kvHead * kS2;
      const T* curKHeadBase = validCurrentWindow ? (curKBuf + b * cK0 + kvHead * cK2) : nullptr;

      AccT maxLogit = masked;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
      if constexpr (std::is_same<AccT, float>::value &&
                    (std::is_same<T, float>::value || std::is_same<T, float16>::value ||
                     std::is_same<T, bfloat16>::value)) {
        const bool canFastScore =
            flashCpuHasAvx2F16c_() && kS3 == 1 &&
            (biasRow == nullptr || std::is_same<B, float>::value || std::is_same<B, float16>::value ||
             std::is_same<B, bfloat16>::value);
        if (canFastScore) {
          auto runScoreRange = [&](const T* base, LongType stride, LongType tBegin, LongType tEnd,
                                   const B* bPtr, float* wOut, float curMax) -> float {
            if (bPtr != nullptr) {
              if constexpr (std::is_same<T, float>::value) {
                return flashAttnScoreRangeAvx2F32_<B, true>(qa, base, stride, headDim, tBegin, tEnd, scaleAcc, bPtr,
                                                            biasS3, wOut, curMax);
              } else {
                return flashAttnScoreRangeAvx2Lowp_<std::is_same<T, bfloat16>::value, B, true>(
                    qa, reinterpret_cast<const uint16_t*>(base), stride, headDim, tBegin, tEnd, scaleAcc, bPtr, biasS3,
                    wOut, curMax);
              }
            } else {
              if constexpr (std::is_same<T, float>::value) {
                return flashAttnScoreRangeAvx2F32_<B, false>(qa, base, stride, headDim, tBegin, tEnd, scaleAcc, nullptr,
                                                             0, wOut, curMax);
              } else {
                return flashAttnScoreRangeAvx2Lowp_<std::is_same<T, bfloat16>::value, B, false>(
                    qa, reinterpret_cast<const uint16_t*>(base), stride, headDim, tBegin, tEnd, scaleAcc, nullptr, 0,
                    wOut, curMax);
              }
            }
          };
          if (minKV < winBegin) {
            maxLogit = runScoreRange(kHeadBase, kS1, minKV, winBegin, biasRow, w, maxLogit);
          }
          if (winBegin < winEnd) {
            if (cK3 == 1) {
              const B* winBias = biasRow != nullptr ? (biasRow + winBegin * biasS3) : nullptr;
              maxLogit = runScoreRange(curKHeadBase + (winBegin - currentStart) * cK1, cK1, 0, winEnd - winBegin,
                                       winBias, w + winBegin, maxLogit);
            } else {
              for (LongType t = winBegin; t < winEnd; ++t) {
                const T* k = curKHeadBase + (t - currentStart) * cK1;
                AccT logit = laneDot<AccT, T>(qa, k, cK3, headDim) * scaleAcc;
                if (biasRow != nullptr) logit += static_cast<AccT>(biasRow[t * biasS3]);
                w[t] = logit;
                maxLogit = kernelspec::softmaxRowMax(softmax, maxLogit, logit);
              }
            }
          }
          if (winEnd < maxKV) {
            maxLogit = runScoreRange(kHeadBase, kS1, winEnd, maxKV, biasRow, w, maxLogit);
          }
          if (logitsRow != nullptr) {
            for (LongType t = minKV; t < maxKV; ++t) logitsRow[t * logitsS3] = static_cast<T>(w[t]);
          }
        } else {
          for (LongType t = minKV; t < winBegin; ++t) {
            if (t + 4 < winBegin) {
              _mm_prefetch(reinterpret_cast<const char*>(kHeadBase + (t + 4) * kS1), _MM_HINT_T0);
            }
            const T* k = kHeadBase + t * kS1;
            AccT logit = laneDot<AccT, T>(qa, k, kS3, headDim) * scaleAcc;
            if (biasRow != nullptr) logit += static_cast<AccT>(biasRow[t * biasS3]);
            w[t] = logit;
            if (logitsRow != nullptr) logitsRow[t * logitsS3] = static_cast<T>(logit);
            maxLogit = kernelspec::softmaxRowMax(softmax, maxLogit, logit);
          }
          for (LongType t = winBegin; t < winEnd; ++t) {
            const T* k = curKHeadBase + (t - currentStart) * cK1;
            AccT logit = laneDot<AccT, T>(qa, k, cK3, headDim) * scaleAcc;
            if (biasRow != nullptr) logit += static_cast<AccT>(biasRow[t * biasS3]);
            w[t] = logit;
            if (logitsRow != nullptr) logitsRow[t * logitsS3] = static_cast<T>(logit);
            maxLogit = kernelspec::softmaxRowMax(softmax, maxLogit, logit);
          }
          for (LongType t = winEnd; t < maxKV; ++t) {
            const T* k = kHeadBase + t * kS1;
            AccT logit = laneDot<AccT, T>(qa, k, kS3, headDim) * scaleAcc;
            if (biasRow != nullptr) logit += static_cast<AccT>(biasRow[t * biasS3]);
            w[t] = logit;
            if (logitsRow != nullptr) logitsRow[t * logitsS3] = static_cast<T>(logit);
            maxLogit = kernelspec::softmaxRowMax(softmax, maxLogit, logit);
          }
        }
      } else
#endif
      {
        for (LongType t = minKV; t < winBegin; ++t) {
#if defined(__x86_64__) || defined(_M_X64)
          if (t + 4 < winBegin) {
            _mm_prefetch(reinterpret_cast<const char*>(kHeadBase + (t + 4) * kS1), _MM_HINT_T0);
          }
#endif
          const T* k = kHeadBase + t * kS1;
          AccT logit = laneDot<AccT, T>(qa, k, kS3, headDim) * scaleAcc;
          if (biasRow != nullptr) logit += static_cast<AccT>(biasRow[t * biasS3]);
          w[t] = logit;
          if (logitsRow != nullptr) logitsRow[t * logitsS3] = static_cast<T>(logit);
          maxLogit = kernelspec::softmaxRowMax(softmax, maxLogit, logit);
        }
        for (LongType t = winBegin; t < winEnd; ++t) {
          const T* k = curKHeadBase + (t - currentStart) * cK1;
          AccT logit = laneDot<AccT, T>(qa, k, cK3, headDim) * scaleAcc;
          if (biasRow != nullptr) logit += static_cast<AccT>(biasRow[t * biasS3]);
          w[t] = logit;
          if (logitsRow != nullptr) logitsRow[t * logitsS3] = static_cast<T>(logit);
          maxLogit = kernelspec::softmaxRowMax(softmax, maxLogit, logit);
        }
        for (LongType t = winEnd; t < maxKV; ++t) {
          const T* k = kHeadBase + t * kS1;
          AccT logit = laneDot<AccT, T>(qa, k, kS3, headDim) * scaleAcc;
          if (biasRow != nullptr) logit += static_cast<AccT>(biasRow[t * biasS3]);
          w[t] = logit;
          if (logitsRow != nullptr) logitsRow[t * logitsS3] = static_cast<T>(logit);
          maxLogit = kernelspec::softmaxRowMax(softmax, maxLogit, logit);
        }
      }

      // Round 185: Apply compact QSA sparse block filter before softmax when active.
      if (sparseBlockIndices != nullptr && !sparseBlockIndices->isEmpty() &&
          sparseBlockIndices->dataType() == DataType::INT32 && sparseBlockIndices->rankOf() == 3 &&
          sparseBlockSize > 0) {
        const LongType spTopK = sparseBlockIndices->sizeAt(2);
        const int32_t* spRow = static_cast<const int32_t*>(sparseBlockIndices->buffer()) + (b * seqQ + qi) * spTopK;
        if (spTopK > 0 && spRow[0] != -2) {
          const LongType spTailStart = (queryPosition >= 0)
              ? (((queryPosition + 1) / sparseBlockSize) * sparseBlockSize)
              : static_cast<LongType>(0);
          LongType spCursor = 0;
          maxLogit = masked;
          for (LongType t = minKV; t < maxKV; ++t) {
            bool keep = (t >= spTailStart && t <= queryPosition);
            if (!keep) {
              const LongType blk = t / sparseBlockSize;
              while (spCursor < spTopK && spRow[spCursor] >= 0 && static_cast<LongType>(spRow[spCursor]) < blk) {
                ++spCursor;
              }
              keep = (spCursor < spTopK && spRow[spCursor] >= 0 && static_cast<LongType>(spRow[spCursor]) == blk);
            }
            if (!keep) {
              w[t] = masked;
              if (logitsRow != nullptr) logitsRow[t * logitsS3] = static_cast<T>(masked);
            } else {
              maxLogit = kernelspec::softmaxRowMax(softmax, maxLogit, w[t]);
            }
          }
        }
      }

      // An excluded (-inf) logit has zero weight, so a fully excluded row yields zeros rather
      // than exp(-inf - -inf) = NaN. Short-circuit -inf, underflow (< -kSoftmaxExpDomain), and
      // row-max (== 1) before calling std::exp so masked/underflow keys skip libm calls while
      // keeping 0-ULP bit-exact parity with CPU_MLIR / TRITON (which call libm expf directly).
      AccT sumExp = static_cast<AccT>(0);
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
      if constexpr (std::is_same<AccT, float>::value) {
        if (flashCpuHasAvx2F16c_()) {
          sumExp = flashAttnSoftmaxWeightsAvx2DispatchF32_(w, minKV, maxKV, maxLogit);
        } else {
          const AccT negExpDomain = -static_cast<AccT>(kernelspec::kSoftmaxExpDomain);
          for (LongType t = minKV; t < maxKV; ++t) {
            const AccT score = w[t];
            const AccT shift = score - maxLogit;
            AccT e;
            if (score == masked || shift < negExpDomain) {
              e = static_cast<AccT>(0);
            } else if (score == maxLogit) {
              e = static_cast<AccT>(1);
            } else {
              e = sd::math::sd_expf_raw(shift);
            }
            w[t] = e;
            sumExp += e;
          }
        }
      } else
#endif
      {
        const AccT negExpDomain = -static_cast<AccT>(kernelspec::kSoftmaxExpDomain);
        for (LongType t = minKV; t < maxKV; ++t) {
          const AccT score = w[t];
          const AccT shift = score - maxLogit;
          AccT e;
          if (score == masked || shift < negExpDomain) {
            e = static_cast<AccT>(0);
          } else if (score == maxLogit) {
            e = static_cast<AccT>(1);
          } else {
            if constexpr (std::is_same<AccT, float>::value) {
              e = sd::math::sd_expf_raw(shift);
            } else {
              e = std::exp(shift);
            }
          }
          w[t] = e;
          sumExp += e;
        }
      }
      const AccT invSum = kernelspec::softmaxInverseMass(softmax, sumExp);

      // Context normalization must not depend on whether auxiliary outputs were requested.
      // Only the public scores are normalized here; PV keeps the unnormalized exponential weights
      // (the row max weighs exactly 1) and normalizes once at the end.
      if (scoresRow != nullptr) {
        for (LongType t = minKV; t < maxKV; ++t) scoresRow[t * scoreS3] = static_cast<T>(w[t] * invSum);
      }
      // Rows past the attended prefix get the masked logit and a zero score.
      for (LongType t = maxKV; t < seqLenKV; ++t) {
        if (logitsRow != nullptr) logitsRow[t * logitsS3] = static_cast<T>(masked);
        if (scoresRow != nullptr) scoresRow[t * scoreS3] = static_cast<T>(0);
      }
      // Keys excluded by the sliding window's lower bound get the same masked logit/zero score
      // treatment as keys excluded by the causal upper bound above.
      for (LongType t = 0; t < minKV; ++t) {
        if (logitsRow != nullptr) logitsRow[t * logitsS3] = static_cast<T>(masked);
        if (scoresRow != nullptr) scoresRow[t * scoreS3] = static_cast<T>(0);
      }

      // Row-major over V: each output dim sums its terms in ascending t order.
      for (LongType d = 0; d < valueDim; ++d) a[d] = static_cast<AccT>(0);
      const T* vHeadBase = vBuf + b * vS0 + kvHead * vS2;
      const T* curVHeadBase = validCurrentWindow ? (curVBuf + b * cV0 + kvHead * cV2) : nullptr;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
      if constexpr (std::is_same<AccT, float>::value &&
                    (std::is_same<T, float>::value || std::is_same<T, float16>::value ||
                     std::is_same<T, bfloat16>::value)) {
        if (flashCpuHasAvx2F16c_() && vS3 == 1) {
          if (minKV < winBegin) {
            if constexpr (std::is_same<T, float>::value) {
              flashAttnPvRangeAvx2F32_(a, w, vHeadBase, vS1, valueDim, minKV, winBegin);
            } else {
              flashAttnPvRangeAvx2Lowp_<std::is_same<T, bfloat16>::value>(
                  a, w, reinterpret_cast<const uint16_t*>(vHeadBase), vS1, valueDim, minKV, winBegin);
            }
          }
          if (winBegin < winEnd) {
            if (cV3 == 1) {
              if constexpr (std::is_same<T, float>::value) {
                flashAttnPvRangeAvx2F32_(a, w + winBegin, curVHeadBase + (winBegin - currentStart) * cV1, cV1,
                                         valueDim, 0, winEnd - winBegin);
              } else {
                flashAttnPvRangeAvx2Lowp_<std::is_same<T, bfloat16>::value>(
                    a, w + winBegin, reinterpret_cast<const uint16_t*>(curVHeadBase + (winBegin - currentStart) * cV1),
                    cV1, valueDim, 0, winEnd - winBegin);
              }
            } else {
              for (LongType t = winBegin; t < winEnd; ++t) {
                axpyRow<AccT, T>(a, w[t], curVHeadBase + (t - currentStart) * cV1, cV3, valueDim);
              }
            }
          }
          if (winEnd < maxKV) {
            if constexpr (std::is_same<T, float>::value) {
              flashAttnPvRangeAvx2F32_(a, w, vHeadBase, vS1, valueDim, winEnd, maxKV);
            } else {
              flashAttnPvRangeAvx2Lowp_<std::is_same<T, bfloat16>::value>(
                  a, w, reinterpret_cast<const uint16_t*>(vHeadBase), vS1, valueDim, winEnd, maxKV);
            }
          }
        } else {
          for (LongType t = minKV; t < winBegin; ++t) {
            if (t + 4 < winBegin) {
              _mm_prefetch(reinterpret_cast<const char*>(vHeadBase + (t + 4) * vS1), _MM_HINT_T0);
            }
            axpyRow<AccT, T>(a, w[t], vHeadBase + t * vS1, vS3, valueDim);
          }
          for (LongType t = winBegin; t < winEnd; ++t) {
            axpyRow<AccT, T>(a, w[t], curVHeadBase + (t - currentStart) * cV1, cV3, valueDim);
          }
          for (LongType t = winEnd; t < maxKV; ++t) {
            axpyRow<AccT, T>(a, w[t], vHeadBase + t * vS1, vS3, valueDim);
          }
        }
      } else
#endif
      {
        for (LongType t = minKV; t < winBegin; ++t) {
#if defined(__x86_64__) || defined(_M_X64)
          if (t + 4 < winBegin) {
            _mm_prefetch(reinterpret_cast<const char*>(vHeadBase + (t + 4) * vS1), _MM_HINT_T0);
          }
#endif
          axpyRow<AccT, T>(a, w[t], vHeadBase + t * vS1, vS3, valueDim);
        }
        for (LongType t = winBegin; t < winEnd; ++t) {
          axpyRow<AccT, T>(a, w[t], curVHeadBase + (t - currentStart) * cV1, cV3, valueDim);
        }
        for (LongType t = winEnd; t < maxKV; ++t) {
          axpyRow<AccT, T>(a, w[t], vHeadBase + t * vS1, vS3, valueDim);
        }
      }
      // Binary scaling is exact away from the range limits, so the unscaled numerator equals the
      // 2^-e scaled one times 2^e except where scaling would flush a subnormal term (unscaled is
      // exact there) or where the unscaled sum overflows. Only a non-finite unscaled sum is
      // recomputed with the 2^-e keyCount bound, in the same ascending-t order.
      for (LongType d = 0; d < valueDim; ++d) {
        if (std::isfinite(a[d])) {
          a[d] *= invSum;
          continue;
        }
        AccT scaled = static_cast<AccT>(0);
        for (LongType t = minKV; t < maxKV; ++t) {
          const LongType currentIndex = t - currentStart;
          const bool useCurrent =
              validCurrentWindow && currentIndex >= 0 && currentIndex < currentSeq;
          const T* v = useCurrent ? curVBuf + b * cV0 + currentIndex * cV1 + kvHead * cV2
                                  : vBuf + b * vS0 + t * vS1 + kvHead * vS2;
          scaled += (w[t] * numeratorScale) * static_cast<AccT>(v[d * (useCurrent ? cV3 : vS3)]);
        }
        a[d] = scaled * std::ldexp(invSum, numeratorExponent);
      }
      T* out = outBuf + b * oS0 + qi * oS1 + h * oS2;
      if (oS3 == 1) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        if (flashCpuHasAvx2F16c_()) {
          if constexpr (std::is_same<AccT, float>::value && std::is_same<T, float>::value) {
            std::memcpy(out, a, static_cast<size_t>(valueDim) * sizeof(float));
          } else if constexpr (std::is_same<AccT, float>::value && std::is_same<T, float16>::value) {
            cvtF32ToF16Avx2_(reinterpret_cast<uint16_t*>(out), a, valueDim);
          } else {
            PRAGMA_OMP_SIMD
            for (LongType d = 0; d < valueDim; ++d) out[d] = static_cast<T>(a[d]);
          }
        } else
#endif
        {
          PRAGMA_OMP_SIMD
          for (LongType d = 0; d < valueDim; ++d) out[d] = static_cast<T>(a[d]);
        }
      } else {
        for (LongType d = 0; d < valueDim; ++d) out[d * oS3] = static_cast<T>(a[d]);
      }
    }
  };
  const LongType totalRows = batch * seqQ * numHeads;
  if (totalRows <= 1) {
    func(0, 0, totalRows, 1);
  } else {
    bool ranSpin = false;
    const LongType maxThreads = static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads());
    if (seqQ <= 8 && totalRows <= 64 && maxThreads >= 2) {
      const int numTasks = static_cast<int>(std::min<LongType>(std::min<LongType>(8, maxThreads), totalRows));
      struct RowSpinCtx {
        decltype(&func) fn;
        LongType totalRows;
        int numTasks;
      };
      RowSpinCtx rctx{&func, totalRows, numTasks};
      auto runRowTask = +[](int taskId, void* raw) {
        const auto* c = static_cast<const RowSpinCtx*>(raw);
        const LongType base = c->totalRows / c->numTasks;
        const LongType rem = c->totalRows % c->numTasks;
        const LongType r0 = taskId * base + (taskId < rem ? taskId : rem);
        const LongType r1 = r0 + base + (taskId < rem ? 1 : 0);
        if (r0 < r1) {
          (*c->fn)(static_cast<uint64_t>(taskId), static_cast<int64_t>(r0), static_cast<int64_t>(r1), 1);
        }
      };
      ranSpin = detail::tryRunCpuDecodeSpinTasks(numTasks, runRowTask, &rctx);
    }
    if (!ranSpin) {
      faRunSpinOrParallelTad_(totalRows, totalRows * std::max<LongType>(1, writtenKV) * std::max<LongType>(1, headDim),
                              [&](LongType r0, LongType r1) { func(0, static_cast<int64_t>(r0), static_cast<int64_t>(r1), 1); });
    }
  }

  output->tickWriteHost();
  if (attentionScores != nullptr && !attentionScores->isEmpty()) attentionScores->tickWriteHost();
  if (attentionLogits != nullptr && !attentionLogits->isEmpty()) attentionLogits->tickWriteHost();
}

// Row softmax for the host workspace fallback. work is [rows..., seqQ, seqKV] (rank 3 or 4)
// holding scaled logits plus bias; query row qi is right-aligned to key qi + (seqKV - seqQ),
// exactly like fusedCausalMaskSoftmaxKernel. Causally excluded keys get the -inf logit (never a
// finite -1e9 stand-in), every -inf logit weighs exactly 0, and a fully excluded row yields zero
// scores - the CUDA kernels' result. logitsOut (same logical shape as work, may be null)
// receives the masked logits. Softmax state is AccT, so HALF/BFLOAT16 never exponentiate in
// their own range.
template <typename T>
static void cpuMaskedRowSoftmax_(NDArray* work, NDArray* logitsOut, bool isCausal,
                                 NDArray* weights = nullptr, NDArray* inverseSums = nullptr,
                                 int windowSize = 0) {
  using AccT = typename HostAttentionAcc<T>::type;
  const int rank = work->rankOf();
  const LongType seqQ = work->sizeAt(rank - 2);
  const LongType seqKV = work->sizeAt(rank - 1);
  const LongType rows = seqKV > 0 ? work->lengthOf() / seqKV : 0;
  if (rows == 0 || seqQ == 0) return;
  const LongType causalOffset = seqKV > seqQ ? seqKV - seqQ : 0;

  std::vector<LongType> rowShape(static_cast<size_t>(rank - 1));
  std::vector<LongType> workStrides(static_cast<size_t>(rank - 1));
  std::vector<LongType> logitStrides(static_cast<size_t>(rank - 1), 0);
  std::vector<LongType> weightStrides(static_cast<size_t>(rank - 1), 0);
  std::vector<LongType> inverseStrides(static_cast<size_t>(rank - 1), 0);
  for (int d = 0; d < rank - 1; ++d) {
    rowShape[static_cast<size_t>(d)] = work->sizeAt(d);
    workStrides[static_cast<size_t>(d)] = work->strideAt(d);
    if (logitsOut != nullptr) logitStrides[static_cast<size_t>(d)] = logitsOut->strideAt(d);
    if (weights != nullptr) weightStrides[static_cast<size_t>(d)] = weights->strideAt(d);
    if (inverseSums != nullptr) inverseStrides[static_cast<size_t>(d)] = inverseSums->strideAt(d);
  }
  const LongType workKeyStride = work->strideAt(rank - 1);
  const LongType logitKeyStride = logitsOut != nullptr ? logitsOut->strideAt(rank - 1) : 0;
  work->syncToHost();
  T* workBuf = work->bufferAsT<T>();
  T* logitBuf = logitsOut != nullptr ? logitsOut->bufferAsT<T>() : nullptr;
  AccT* weightBuf = weights != nullptr ? weights->bufferAsT<AccT>() : nullptr;
  AccT* inverseBuf = inverseSums != nullptr ? inverseSums->bufferAsT<AccT>() : nullptr;
  const LongType weightKeyStride = weights != nullptr ? weights->strideAt(rank - 1) : 0;
  const HostSoftmaxLane<AccT> softmax{};
  const AccT masked = kernelspec::softmaxMaskedScore(softmax);
  DSP_DIAG(BACKEND, "CPU_ATTENTION_ROW_MATH storage=%d rows=%lld keys=%lld scaledPv=%d logits=%d",
           static_cast<int>(work->dataType()), static_cast<long long>(rows),
           static_cast<long long>(seqKV), weights != nullptr ? 1 : 0, logitsOut != nullptr ? 1 : 0);

  auto func = PRAGMA_THREADS_FOR {
    std::vector<AccT> vals;
    const bool inPlaceAvx2F32 =
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        std::is_same<T, float>::value && std::is_same<AccT, float>::value && flashCpuHasAvx2F16c_() &&
        workKeyStride == 1 && logitBuf == nullptr && weights == work && weightKeyStride == 1;
#else
        false;
#endif
    if (!inPlaceAvx2F32) {
      vals.resize(static_cast<size_t>(seqKV));
    }
    for (auto row = start; row < stop; row += increment) {
      LongType rem = row;
      LongType workOffset = 0, logitOffset = 0, weightOffset = 0, inverseOffset = 0;
      for (int d = rank - 2; d >= 0; --d) {
        const LongType coord = rem % rowShape[static_cast<size_t>(d)];
        rem /= rowShape[static_cast<size_t>(d)];
        workOffset += coord * workStrides[static_cast<size_t>(d)];
        logitOffset += coord * logitStrides[static_cast<size_t>(d)];
        weightOffset += coord * weightStrides[static_cast<size_t>(d)];
        inverseOffset += coord * inverseStrides[static_cast<size_t>(d)];
      }
      const LongType queryIdx = row % seqQ;
      const LongType queryPos = queryIdx + causalOffset;
      T* x = workBuf + workOffset;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
      if constexpr (std::is_same<T, float>::value && std::is_same<AccT, float>::value) {
        if (inPlaceAvx2F32) {
          LongType minKV = 0;
          LongType maxKV = seqKV;
          if (isCausal) {
            maxKV = queryPos + 1 < seqKV ? (queryPos + 1 > 0 ? queryPos + 1 : 0) : seqKV;
            if (windowSize > 0) {
              const LongType lo = queryPos - windowSize + 1;
              minKV = lo > 0 ? (lo < maxKV ? lo : maxKV) : 0;
            }
          } else if (windowSize > 0) {
            const LongType lo = queryPos - windowSize + 1;
            const LongType hi = queryPos + windowSize;
            minKV = lo > 0 ? (lo < seqKV ? lo : seqKV) : 0;
            maxKV = hi > minKV ? (hi < seqKV ? hi : seqKV) : minKV;
          }
          const float rowMax = flashAttnRowMaxAvx2F32_(x, minKV, maxKV, masked);
          if (minKV > 0) {
            std::memset(x, 0, static_cast<size_t>(minKV) * sizeof(float));
          }
          const float sum = flashAttnSoftmaxWeightsAvx2DispatchF32_(x, minKV, maxKV, rowMax);
          if (maxKV < seqKV) {
            std::memset(x + maxKV, 0, static_cast<size_t>(seqKV - maxKV) * sizeof(float));
          }
          const float invSum = kernelspec::softmaxInverseMass(softmax, sum);
          if (inverseBuf != nullptr) inverseBuf[inverseOffset] = invSum;
          if (row == 0) {
            DSP_DIAG(VERIFY, "CPU_ATTENTION_ROW_STATE storage=%d max=%.17g sum=%.17g inv=%.17g scoreCast=%.17g",
                     static_cast<int>(work->dataType()), static_cast<double>(rowMax),
                     static_cast<double>(sum), static_cast<double>(invSum),
                     static_cast<double>(static_cast<T>(invSum)));
          }
          continue;
        }
      }
#endif
      AccT* v = vals.data();
      AccT rowMax = masked;
      for (LongType j = 0; j < seqKV; ++j) {
        const AccT val = flashWindowKeyExcluded(queryPos, j, isCausal, windowSize)
            ? masked : static_cast<AccT>(x[j * workKeyStride]);
        v[j] = val;
        rowMax = kernelspec::softmaxRowMax(softmax, rowMax, val);
      }
      if (logitBuf != nullptr) {
        T* l = logitBuf + logitOffset;
        for (LongType j = 0; j < seqKV; ++j) l[j * logitKeyStride] = static_cast<T>(v[j]);
      }
      AccT sum = static_cast<AccT>(0);
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
      if constexpr (std::is_same<AccT, float>::value) {
        if (flashCpuHasAvx2F16c_()) {
          sum = flashAttnSoftmaxWeightsAvx2DispatchF32_(v, 0, seqKV, rowMax);
        } else {
          for (LongType j = 0; j < seqKV; ++j) {
            const AccT e = kernelspec::softmaxWeight(softmax, v[j], rowMax);
            v[j] = e;
            sum += e;
          }
        }
      } else
#endif
      {
        for (LongType j = 0; j < seqKV; ++j) {
          const AccT e = kernelspec::softmaxWeight(softmax, v[j], rowMax);
          v[j] = e;
          sum += e;
        }
      }
      const AccT invSum = kernelspec::softmaxInverseMass(softmax, sum);
      if (inverseBuf != nullptr) inverseBuf[inverseOffset] = invSum;
      if (row == 0) {
        DSP_DIAG(VERIFY, "CPU_ATTENTION_ROW_STATE storage=%d max=%.17g sum=%.17g inv=%.17g scoreCast=%.17g",
                 static_cast<int>(work->dataType()), static_cast<double>(rowMax),
                 static_cast<double>(sum), static_cast<double>(invSum),
                 static_cast<double>(static_cast<T>(invSum)));
      }
      for (LongType j = 0; j < seqKV; ++j) {
        if (weightBuf != nullptr) weightBuf[weightOffset + j * weightKeyStride] = v[j];
        // A separate score output retains its normalized storage contract. Output-only
        // attention can reuse work for the unnormalized numerator when T is already AccT.
        if (weights != work) x[j * workKeyStride] = static_cast<T>(v[j] * invSum);
      }
    }
  };
  faRunSpinOrParallelTad_(rows, rows * seqKV, [&](LongType start, LongType stop) {
    func(0, start, stop, 1);
  });
  work->tickWriteHost();
  if (logitsOut != nullptr) logitsOut->tickWriteHost();
  if (weights != nullptr && weights != work) weights->tickWriteHost();
  if (inverseSums != nullptr) inverseSums->tickWriteHost();
}
BUILD_SINGLE_TEMPLATE(void cpuMaskedRowSoftmax_,
                      (NDArray*, NDArray*, bool, NDArray*, NDArray*, int), SD_FLOAT_TYPES);

static bool cpuPermute0213Dense_(NDArray* src, NDArray* dst) {
  if (sd::graph::dspHasDeviceMemory()) return false;
  if (src == nullptr || dst == nullptr || src->isEmpty() || dst->isEmpty()) return false;
  if (src->dataType() != dst->dataType() || src->rankOf() != 4 || dst->rankOf() != 4) return false;
  if (src->ordering() != 'c' || dst->ordering() != 'c') return false;
  const LongType d0 = src->sizeAt(0);
  const LongType d1 = src->sizeAt(1);
  const LongType d2 = src->sizeAt(2);
  const LongType d3 = src->sizeAt(3);
  if (dst->sizeAt(0) != d0 || dst->sizeAt(1) != d2 || dst->sizeAt(2) != d1 || dst->sizeAt(3) != d3) return false;
  if (d0 <= 0 || d1 <= 0 || d2 <= 0 || d3 <= 0) return false;
  auto isDense4dC = [](NDArray* a, LongType s0, LongType s1, LongType s2, LongType s3) {
    return (s3 == 1 || a->strideAt(3) == 1) && (s2 == 1 || a->strideAt(2) == s3) &&
           (s1 == 1 || a->strideAt(1) == s2 * s3) && (s0 == 1 || a->strideAt(0) == s1 * s2 * s3);
  };
  if (!isDense4dC(src, d0, d1, d2, d3) || !isDense4dC(dst, d0, d2, d1, d3)) return false;
  const auto* srcBytes = static_cast<const uint8_t*>(src->buffer());
  auto* dstBytes = static_cast<uint8_t*>(dst->buffer());
  if (srcBytes == nullptr || dstBytes == nullptr || srcBytes == dstBytes) return false;

  const size_t rowBytes = static_cast<size_t>(d3) * src->sizeOfT();
  const size_t srcStride1 = static_cast<size_t>(d2) * rowBytes;
  const size_t srcStride0 = static_cast<size_t>(d1) * srcStride1;
  const size_t dstStride1 = static_cast<size_t>(d1) * rowBytes;
  const size_t dstStride0 = static_cast<size_t>(d2) * dstStride1;
  const LongType totalOuter = d0 * d2;
  const size_t totalBytes = static_cast<size_t>(d0) * srcStride0;

  auto copyRange = [&](LongType start, LongType stop) {
    for (LongType bd2 = start; bd2 < stop; ++bd2) {
      const LongType b = bd2 / d2;
      const LongType j = bd2 % d2;
      const uint8_t* sBase = srcBytes + static_cast<size_t>(b) * srcStride0 + static_cast<size_t>(j) * rowBytes;
      uint8_t* dBase = dstBytes + static_cast<size_t>(b) * dstStride0 + static_cast<size_t>(j) * dstStride1;
      for (LongType i = 0; i < d1; ++i) {
        std::memcpy(dBase + static_cast<size_t>(i) * rowBytes, sBase + static_cast<size_t>(i) * srcStride1, rowBytes);
      }
    }
  };
  if (totalBytes <= 65536 || totalOuter <= 1) {
    copyRange(0, totalOuter);
  } else {
    faRunSpinOrParallelTad_(totalOuter, static_cast<LongType>(totalBytes / 4), copyRange);
  }
  return true;
}

// Fast 0-ULP parallel AVX2 broadcast bias add for dense 4D C-order FP32 scores on CPU:
// replaces generic 4D INDEX2COORDS applyTrueBroadcast(Add) across large prefill/vision score matrices.
static bool cpuAddBroadcastBias4dF32_(NDArray* work, NDArray* bias) {
  if (sd::graph::dspHasDeviceMemory()) return false;
  if (work == nullptr || bias == nullptr || work->isEmpty() || bias->isEmpty()) return false;
  if (work->dataType() != DataType::FLOAT32 || bias->dataType() != DataType::FLOAT32) return false;
  if (work->rankOf() != 4 || work->ordering() != 'c' || !shape::strideDescendingCAscendingF(work->shapeInfo())) {
    return false;
  }
  const int bRank = bias->rankOf();
  if (bRank < 1 || bRank > 4) return false;

  const LongType B = work->sizeAt(0);
  const LongType H = work->sizeAt(1);
  const LongType S = work->sizeAt(2);
  const LongType K = work->sizeAt(3);
  if (B <= 0 || H <= 0 || S <= 0 || K <= 0) return false;

  LongType bDim[4] = {1, 1, 1, 1};
  LongType bStr[4] = {0, 0, 0, 0};
  const int shift = 4 - bRank;
  for (int i = 0; i < bRank; ++i) {
    const LongType d = bias->sizeAt(i);
    bDim[shift + i] = d;
    bStr[shift + i] = (d > 1) ? bias->strideAt(i) : 0;
  }
  if ((bDim[0] != 1 && bDim[0] != B) || (bDim[1] != 1 && bDim[1] != H) ||
      (bDim[2] != 1 && bDim[2] != S) || (bDim[3] != 1 && bDim[3] != K)) {
    return false;
  }
  const bool rowContig = (bDim[3] == K && bStr[3] == 1);
  const bool rowScalar = (bDim[3] == 1);
  if (!rowContig && !rowScalar) return false;

  NDArray::preparePrimaryUse({work}, {work, bias});
  float* wBuf = work->bufferAsT<float>();
  const float* bBuf = bias->bufferAsT<float>();
  if (wBuf == nullptr || bBuf == nullptr || wBuf == bBuf) return false;

  const LongType totalRows = B * H * S;
  const LongType HS = H * S;
  const LongType bS0 = bStr[0];
  const LongType bS1 = bStr[1];
  const LongType bS2 = bStr[2];
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  const bool useAvx2 = flashCpuHasAvx2F16c_();
#else
  const bool useAvx2 = false;
#endif
  auto addRows = [&](LongType rStart, LongType rStop) {
    for (LongType r = rStart; r < rStop; ++r) {
      const LongType b = r / HS;
      const LongType rem = r - b * HS;
      const LongType h = rem / S;
      const LongType q = rem - h * S;
      float* dst = wBuf + r * K;
      const float* src = bBuf + b * bS0 + h * bS1 + q * bS2;
      if (rowContig) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        if (useAvx2) {
          addRowF32Avx2_(dst, src, K);
        } else
#endif
        {
          for (LongType j = 0; j < K; ++j) dst[j] += src[j];
        }
      } else {
        const float sv = *src;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        if (useAvx2) {
          addScalarRowF32Avx2_(dst, sv, K);
        } else
#endif
        {
          for (LongType j = 0; j < K; ++j) dst[j] += sv;
        }
      }
    }
  };
  if (totalRows * K <= 16384 || totalRows <= 1) {
    addRows(0, totalRows);
  } else {
    faRunSpinOrParallelTad_(totalRows, totalRows * K, addRows);
  }
  NDArray::registerPrimaryUse({work}, {work, bias});
  return true;
}

// Keep exp/log-sum state and the PV numerator in the framework accumulator type until
// final row normalization. The numerator uses the unnormalized exponential weights, so no
// subnormal term is flushed; only elements whose numerator overflows AccT are recomputed with
// the weights binary-scaled below 1/keyCount, without prematurely rounding 1/sum.
// All scratch is plan-scoped reusable workspace, and the ordinary GEMM path is retained.
#if defined(HAVE_ONEDNN) && HAVE_ONEDNN && (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
static __attribute__((target("avx2"))) bool flashAttnScaleStoreCheckFiniteAvx2F32_(
    const float* src, float* dst, LongType len, float inv) {
  const __m256 vInv = _mm256_set1_ps(inv);
  const __m256 vAbsMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256 vMaxFin = _mm256_set1_ps(std::numeric_limits<float>::max());
  __m256 allFin0 = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
  __m256 allFin1 = allFin0;
  LongType c = 0;
  for (; c + 32 <= len; c += 32) {
    const __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(src + c), vInv);
    const __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(src + c + 8), vInv);
    const __m256 v2 = _mm256_mul_ps(_mm256_loadu_ps(src + c + 16), vInv);
    const __m256 v3 = _mm256_mul_ps(_mm256_loadu_ps(src + c + 24), vInv);
    _mm256_storeu_ps(dst + c, v0);
    _mm256_storeu_ps(dst + c + 8, v1);
    _mm256_storeu_ps(dst + c + 16, v2);
    _mm256_storeu_ps(dst + c + 24, v3);
    const __m256 f0 = _mm256_cmp_ps(_mm256_and_ps(v0, vAbsMask), vMaxFin, _CMP_LE_OQ);
    const __m256 f1 = _mm256_cmp_ps(_mm256_and_ps(v1, vAbsMask), vMaxFin, _CMP_LE_OQ);
    const __m256 f2 = _mm256_cmp_ps(_mm256_and_ps(v2, vAbsMask), vMaxFin, _CMP_LE_OQ);
    const __m256 f3 = _mm256_cmp_ps(_mm256_and_ps(v3, vAbsMask), vMaxFin, _CMP_LE_OQ);
    allFin0 = _mm256_and_ps(allFin0, _mm256_and_ps(f0, f1));
    allFin1 = _mm256_and_ps(allFin1, _mm256_and_ps(f2, f3));
  }
  __m256 allFin = _mm256_and_ps(allFin0, allFin1);
  for (; c + 8 <= len; c += 8) {
    const __m256 val = _mm256_mul_ps(_mm256_loadu_ps(src + c), vInv);
    _mm256_storeu_ps(dst + c, val);
    const __m256 absVal = _mm256_and_ps(val, vAbsMask);
    const __m256 fin = _mm256_cmp_ps(absVal, vMaxFin, _CMP_LE_OQ);
    allFin = _mm256_and_ps(allFin, fin);
  }
  bool nonFinite = (_mm256_movemask_ps(allFin) != 0xFF);
  for (; c < len; ++c) {
    const float val = src[c] * inv;
    dst[c] = val;
    if (!std::isfinite(val)) nonFinite = true;
  }
  return nonFinite;
}
#endif

static bool cpuTiledFlashAttention4dF32_(NDArray* query, NDArray* key, NDArray* value, NDArray* output,
                                         LongType batch, LongType numHeads, LongType numKvHeads,
                                         LongType seqLenQ, LongType seqLenKV, LongType headDim, LongType valueDim,
                                         float scale, bool isCausal, int windowSize,
                                         NDArray* bias = nullptr,
                                         NDArray* currentKeyWindow = nullptr,
                                         NDArray* currentValueWindow = nullptr,
                                         const void* currentKvPosition = nullptr) {
#if defined(HAVE_ONEDNN) && HAVE_ONEDNN && (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  if (!sd::env_helpersAllowed() || BlasHelper::getInstance().delegationOff() || !flashCpuHasAvx2F16c_()) return false;
  if (!std::isfinite(scale) || headDim <= 0 || valueDim <= 0 || seqLenQ <= 0 || seqLenKV <= 0) return false;

  const bool hasWindowArgs =
      (currentKeyWindow != nullptr && currentValueWindow != nullptr && currentKvPosition != nullptr);
  const LongType currentSeq = hasWindowArgs ? currentKeyWindow->sizeAt(1) : 0;
  const AttentionCacheWindow cacheWindow = attentionCacheWindow(
      hasWindowArgs ? reinterpret_cast<const LongType*>(currentKvPosition) : nullptr,
      currentSeq, seqLenKV, seqLenQ);
  if (cacheWindow.positionOutOfRange || cacheWindow.writtenKV <= 0) return false;
  const LongType writtenKV = cacheWindow.writtenKV;
  const bool validCurrentWindow = cacheWindow.readsWindow;
  const LongType currentStart = cacheWindow.start;

  if (seqLenQ < 16 || writtenKV < 32) return false;
  if (bias != nullptr && !bias->isEmpty() && bias->dataType() != DataType::FLOAT32) return false;

  const LongType qS0 = query->strideAt(0), qS1 = query->strideAt(1), qS2 = query->strideAt(2), qS3 = query->strideAt(3);
  const LongType kS0 = key->strideAt(0), kS1 = key->strideAt(1), kS2 = key->strideAt(2), kS3 = key->strideAt(3);
  const LongType vS0 = value->strideAt(0), vS1 = value->strideAt(1), vS2 = value->strideAt(2), vS3 = value->strideAt(3);
  const LongType oS0 = output->strideAt(0), oS1 = output->strideAt(1), oS2 = output->strideAt(2), oS3 = output->strideAt(3);
  if (qS3 != 1 || oS3 != 1 || qS1 < headDim) return false;

  const bool readsPastKV = (!validCurrentWindow || currentStart > 0 || currentStart + currentSeq < writtenKV);
  if (readsPastKV) {
    if (kS3 != 1 || vS3 != 1 || kS1 < headDim || vS1 < valueDim) return false;
  }
  LongType cK0 = 0, cK1 = 0, cK2 = 0, cK3 = 0;
  LongType cV0 = 0, cV1 = 0, cV2 = 0, cV3 = 0;
  if (validCurrentWindow) {
    cK0 = currentKeyWindow->strideAt(0);
    cK1 = currentKeyWindow->strideAt(1);
    cK2 = currentKeyWindow->strideAt(2);
    cK3 = currentKeyWindow->strideAt(3);
    cV0 = currentValueWindow->strideAt(0);
    cV1 = currentValueWindow->strideAt(1);
    cV2 = currentValueWindow->strideAt(2);
    cV3 = currentValueWindow->strideAt(3);
    if (cK3 != 1 || cV3 != 1 || cK1 < headDim || cV1 < valueDim) return false;
  }

  LongType biasS0 = 0, biasS1 = 0, biasS2 = 0, biasS3 = 0;
  const bool hasBias = (bias != nullptr && !bias->isEmpty());
  if (hasBias) {
    const int biasRank = bias->rankOf();
    if (biasRank == 4) {
      biasS0 = bias->sizeAt(0) > 1 ? bias->strideAt(0) : 0;
      biasS1 = bias->sizeAt(1) > 1 ? bias->strideAt(1) : 0;
      biasS2 = bias->sizeAt(2) > 1 ? bias->strideAt(2) : 0;
      biasS3 = bias->sizeAt(3) > 1 ? bias->strideAt(3) : 0;
    } else if (biasRank == 3) {
      biasS0 = bias->sizeAt(0) > 1 ? bias->strideAt(0) : 0;
      biasS2 = bias->sizeAt(1) > 1 ? bias->strideAt(1) : 0;
      biasS3 = bias->sizeAt(2) > 1 ? bias->strideAt(2) : 0;
    } else if (biasRank == 2) {
      biasS2 = bias->sizeAt(0) > 1 ? bias->strideAt(0) : 0;
      biasS3 = bias->sizeAt(1) > 1 ? bias->strideAt(1) : 0;
    } else if (biasRank == 1) {
      biasS3 = bias->lengthOf() > 1 ? bias->strideAt(0) : 0;
    }
  }

#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
  class SingleThreadDnnlPool final : public dnnl::threadpool_interop::threadpool_iface {
   public:
    int get_num_threads() const override { return 1; }
    bool get_in_parallel() const override { return true; }
    uint64_t get_flags() const override { return 0; }
    void parallel_for(int n, const std::function<void(int, int)>& fn) override {
      for (int i = 0; i < n; ++i) fn(i, n);
    }
  };
  static SingleThreadDnnlPool s_singlePool;
  auto sgemm1T = [](char ta, char tb, LongType M, LongType N, LongType K, float alpha,
                    const float* A, LongType lda, const float* B, LongType ldb,
                    float beta, float* C, LongType ldc) {
    return dnnl::threadpool_interop::sgemm(
        ta, tb, static_cast<dnnl_dim_t>(M), static_cast<dnnl_dim_t>(N), static_cast<dnnl_dim_t>(K),
        alpha, A, static_cast<dnnl_dim_t>(lda), B, static_cast<dnnl_dim_t>(ldb),
        beta, C, static_cast<dnnl_dim_t>(ldc), &s_singlePool) == dnnl::status::success;
  };
#else
  auto sgemm1T = [](char ta, char tb, LongType M, LongType N, LongType K, float alpha,
                    const float* A, LongType lda, const float* B, LongType ldb,
                    float beta, float* C, LongType ldc) {
    return dnnl_sgemm(
        ta, tb, static_cast<dnnl_dim_t>(M), static_cast<dnnl_dim_t>(N), static_cast<dnnl_dim_t>(K),
        alpha, A, static_cast<dnnl_dim_t>(lda), B, static_cast<dnnl_dim_t>(ldb),
        beta, C, static_cast<dnnl_dim_t>(ldc)) == dnnl_success;
  };
#endif

  std::vector<NDArray*> readInputs;
  readInputs.reserve(6);
  readInputs.push_back(query);
  if (readsPastKV) {
    readInputs.push_back(key);
    readInputs.push_back(value);
  }
  if (validCurrentWindow) {
    readInputs.push_back(currentKeyWindow);
    readInputs.push_back(currentValueWindow);
  }
  if (hasBias) {
    readInputs.push_back(bias);
  }
  NDArray::preparePrimaryUse({output}, readInputs);
  const float* qBuf = query->bufferAsT<float>();
  const float* kBuf = readsPastKV ? key->bufferAsT<float>() : nullptr;
  const float* vBuf = readsPastKV ? value->bufferAsT<float>() : nullptr;
  const float* curKBuf = validCurrentWindow ? currentKeyWindow->bufferAsT<float>() : nullptr;
  const float* curVBuf = validCurrentWindow ? currentValueWindow->bufferAsT<float>() : nullptr;
  const float* biasBuf = hasBias ? bias->bufferAsT<float>() : nullptr;
  float* outBuf = output->bufferAsT<float>();
  if (qBuf == nullptr || outBuf == nullptr) return false;
  if (readsPastKV && (kBuf == nullptr || vBuf == nullptr)) return false;
  if (validCurrentWindow && (curKBuf == nullptr || curVBuf == nullptr)) return false;
  if (hasBias && biasBuf == nullptr) return false;

  const LongType headsPerKvHead = numHeads / numKvHeads;
  const LongType maxThreads = static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads());
  const LongType physThreads = maxThreads > 16 ? 16 : std::max<LongType>(1, maxThreads);
  const LongType totalHeads = batch * numHeads;
  LongType Br = 64;
  if (writtenKV > 1536) {
    Br = 32;
  } else if (writtenKV <= 512 && totalHeads * ((seqLenQ + 127) / 128) >= physThreads) {
    Br = 128;
  } else if (totalHeads * ((seqLenQ + 63) / 64) < physThreads && seqLenQ >= 32) {
    Br = 32;
  }
  LongType numQTiles = (seqLenQ + Br - 1) / Br;
  LongType totalTiles = totalHeads * numQTiles;
  const HostSoftmaxLane<float> softmax{};
  const float masked = kernelspec::softmaxMaskedScore(softmax);

  LongType numThreads = std::min<LongType>(physThreads, totalTiles);
  const LongType totalKvHeads = batch * numKvHeads;

  // Pre-pack strided BSHD K/V (or split past+window K/V) once per (b, kvH) into contiguous
  // [writtenKV, headDim] / [writtenKV, valueDim] buffers when reused across >= 4 Q-tiles/heads.
  // Eliminates 3x-12x row-stride cache/TLB waste in every tile's QK^T and PV sgemm1T calls and
  // keeps each head's packed K/V (256-300 KB) L2-friendly while preserving 0-ULP bit identity.
  const LongType totalPackedKElems = totalKvHeads * writtenKV * headDim;
  const LongType totalPackedVElems = totalKvHeads * writtenKV * valueDim;
  const bool kvStridedOrSplit =
      (validCurrentWindow && readsPastKV) ||
      (validCurrentWindow && !readsPastKV && (cK1 > headDim || cV1 > valueDim)) ||
      (!validCurrentWindow && readsPastKV && (kS1 > headDim || vS1 > valueDim));
  const bool usePackedKV = kvStridedOrSplit &&
      (numQTiles * headsPerKvHead >= 4) &&
      (totalPackedKElems + totalPackedVElems) > 0 &&
      (totalPackedKElems + totalPackedVElems) <= (8LL * 1024LL * 1024LL);
  thread_local std::vector<float> tlPackedK;
  thread_local std::vector<float> tlPackedV;
  float* packedKBase = nullptr;
  float* packedVBase = nullptr;
  const LongType packedKHeadStride = writtenKV * headDim;
  const LongType packedVHeadStride = writtenKV * valueDim;
  // Exact 0-ULP trailing masked-column trim for additive bias masks (e.g. padded causal prefill masks
  // filled with -1e9f or -inf): when |Q|, |K| <= 256 (so |Q*K^T*scale| <= 1e7), V is finite, and every
  // row in a tile has at least one finite unmasked witness bias >= -1e6f, any trailing column with
  // bias <= -5e8f is mathematically guaranteed to have (score + bias) - rowMax <= -4.79e8 < -88.72,
  // producing bit-exact 0.0f softmax weight and 0.0f PV contribution.
  const bool canTrimBias = hasBias && biasS3 == 1 && writtenKV >= 128 &&
      (static_cast<double>(headDim) * 65536.0 * std::abs(static_cast<double>(scale)) <= 1.0e7);
  std::vector<uint8_t> kvSafeForBiasTrim;
  if (canTrimBias) {
    kvSafeForBiasTrim.assign(static_cast<size_t>(totalKvHeads), 1);
  }

  auto rowBounds = [&](LongType queryPos, LongType& minKV, LongType& maxKV) {
    minKV = 0;
    maxKV = writtenKV;
    if (isCausal) {
      maxKV = queryPos + 1 < writtenKV ? (queryPos + 1 > 0 ? queryPos + 1 : 0) : writtenKV;
      if (windowSize > 0) {
        const LongType lo = queryPos - windowSize + 1;
        minKV = lo > 0 ? (lo < maxKV ? lo : maxKV) : 0;
      }
    } else if (windowSize > 0) {
      const LongType lo = queryPos - windowSize + 1;
      const LongType hi = queryPos + windowSize;
      minKV = lo > 0 ? (lo < writtenKV ? lo : writtenKV) : 0;
      maxKV = hi > minKV ? (hi < writtenKV ? hi : writtenKV) : minKV;
    }
  };

  auto runTiledWideSpinOrTad = [&](LongType totalItems, LongType nThreads, auto& itemFn) {
    if (nThreads <= 1 || totalItems <= 1) {
      for (LongType i = 0; i < totalItems; ++i) itemFn(i);
      return;
    }
    const int nW = static_cast<int>(std::min<LongType>(nThreads, totalItems));
    if (nW >= 2 && nW <= sd::detail::cpuWideSpinPoolMaxThreads()) {
      struct ItemSpinCtx {
        decltype(&itemFn) fn;
        LongType total;
        int workers;
      } sctx{&itemFn, totalItems, nW};
      auto spinTask = +[](int tid, void* raw) {
        auto* c = static_cast<ItemSpinCtx*>(raw);
        const LongType i0 = (static_cast<LongType>(tid) * c->total) / c->workers;
        const LongType i1 = (static_cast<LongType>(tid + 1) * c->total) / c->workers;
        for (LongType i = i0; i < i1; ++i) (*c->fn)(i);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nW, spinTask, &sctx)) return;
    }
    auto tadFunc = PRAGMA_THREADS_FOR {
      for (auto i = start; i < stop; i += increment) itemFn(i);
    };
    samediff::Threads::parallel_tad(tadFunc, 0, totalItems, 1, nThreads);
  };

  // When additive bias is shared across all heads (biasS1 == 0, e.g. [B, 1, Q, KV] causal prefill
  // masks), precompute each (b, qt) tile's 0-ULP active KV end BEFORE packing K/V so packTask can
  // avoid copying the trimmed padding tail [maxSharedActiveKV, writtenKV) unless validation fails.
  const bool useSharedBiasTileTrim = canTrimBias && biasS1 == 0 && numHeads > 1;
  std::vector<LongType> sharedTileBiasMax;
  LongType maxSharedActiveKV = writtenKV;
  if (useSharedBiasTileTrim) {
    const LongType totalSharedTiles = batch * numQTiles;
    struct SharedBiasTrimCacheKey_ {
      uint64_t epoch = 0;
      const void* dataBuffer = nullptr;
      uint64_t contentGen = 0;
      LongType writeTick = 0;
      const float* biasBuf = nullptr;
      LongType batch = 0;
      LongType seqLenQ = 0;
      LongType writtenKV = 0;
      LongType Br = 0;
      int windowSize = 0;
      LongType queryOffset = 0;
      LongType biasS0 = 0;
      LongType biasS2 = 0;
      bool isCausal = false;
      bool operator==(const SharedBiasTrimCacheKey_& o) const {
        return epoch == o.epoch && dataBuffer == o.dataBuffer && contentGen == o.contentGen &&
               writeTick == o.writeTick && biasBuf == o.biasBuf && batch == o.batch &&
               seqLenQ == o.seqLenQ && writtenKV == o.writtenKV && Br == o.Br &&
               windowSize == o.windowSize && queryOffset == o.queryOffset &&
               biasS0 == o.biasS0 && biasS2 == o.biasS2 && isCausal == o.isCausal;
      }
    };
    struct SharedBiasTrimCacheEntry_ {
      SharedBiasTrimCacheKey_ key;
      std::vector<LongType> tileMax;
      LongType maxActiveKV = 0;
    };
    static thread_local SharedBiasTrimCacheEntry_ tl_sharedBiasTrimCache[2];
    static thread_local uint32_t tl_sharedBiasTrimNextSlot = 0;
    const uint64_t execEpoch = sd::detail::tl_flashAttnReadOnlyBiasEpoch;
    const bool canUseBiasTrimCache = (execEpoch != 0 && bias != nullptr && bias->dataBuffer() != nullptr);
    SharedBiasTrimCacheKey_ cacheKey;
    bool biasTrimCacheHit = false;
    if (canUseBiasTrimCache) {
      cacheKey.epoch = execEpoch;
      cacheKey.dataBuffer = bias->dataBuffer();
      cacheKey.contentGen = bias->dataBuffer()->contentGeneration();
      cacheKey.writeTick = bias->dataBuffer()->lastWriteTick();
      cacheKey.biasBuf = biasBuf;
      cacheKey.batch = batch;
      cacheKey.seqLenQ = seqLenQ;
      cacheKey.writtenKV = writtenKV;
      cacheKey.Br = Br;
      cacheKey.windowSize = windowSize;
      cacheKey.queryOffset = cacheWindow.queryOffset;
      cacheKey.biasS0 = biasS0;
      cacheKey.biasS2 = biasS2;
      cacheKey.isCausal = isCausal;
      for (int c = 0; c < 2; ++c) {
        if (tl_sharedBiasTrimCache[c].key == cacheKey &&
            tl_sharedBiasTrimCache[c].tileMax.size() == static_cast<size_t>(totalSharedTiles)) {
          sharedTileBiasMax = tl_sharedBiasTrimCache[c].tileMax;
          maxSharedActiveKV = tl_sharedBiasTrimCache[c].maxActiveKV;
          biasTrimCacheHit = true;
          break;
        }
      }
    }
    if (!biasTrimCacheHit) {
    sharedTileBiasMax.assign(static_cast<size_t>(totalSharedTiles), writtenKV);
    auto computeSharedTile = [&](LongType st) {
      const LongType b = st / numQTiles;
      const LongType qt = st % numQTiles;
      const LongType qStart = qt * Br;
      const LongType qRows = std::min<LongType>(Br, seqLenQ - qStart);
      LongType tMin = writtenKV;
      LongType tMax = 0;
      for (LongType r = 0; r < qRows; ++r) {
        LongType rMin = 0, rMax = 0;
        rowBounds(cacheWindow.queryPosition(qStart + r), rMin, rMax);
        if (rMin < rMax) {
          if (rMin < tMin) tMin = rMin;
          if (rMax > tMax) tMax = rMax;
        }
      }
      if (tMin >= tMax) {
        sharedTileBiasMax[static_cast<size_t>(st)] = tMax;
        return;
      }
      LongType activeMax = tMin;
      // Establish tile's active tail from the last row first (for causal masks, row qRows-1 has the
      // widest active span), then sweep rows [0, qRows-1) strictly FORWARD in memory using forward
      // AVX2 ordered-LE checks so 99%+ of the bias matrix streams linearly with hardware prefetching.
      auto processBiasRow = [&](LongType r, bool preferForwardCheck) -> bool {
        LongType rMin = 0, rMax = 0;
        rowBounds(cacheWindow.queryPosition(qStart + r), rMin, rMax);
        if (rMin < tMin) rMin = tMin;
        if (rMax > tMax) rMax = tMax;
        if (rMin >= rMax) return true;
        const float* biasRow = biasBuf + b * biasS0 + (qStart + r) * biasS2;
        const LongType scanFloor = (activeMax > rMin) ? activeMax : rMin;
        LongType rTrimEnd = scanFloor;
        bool witnessKnown = false;
        if (scanFloor < rMax) {
          if (preferForwardCheck) {
            if (checkAllLeThresholdAvx2F32_(biasRow + scanFloor, rMax - scanFloor, -5.0e8f)) {
              rTrimEnd = scanFloor;
            } else {
              rTrimEnd = trimBiasTailAvx2F32_(biasRow, scanFloor, rMax);
            }
          } else if (rMax - scanFloor >= 64 && scanFloor == rMin &&
                     biasRow[rMax - 1] <= -5.0e8f && biasRow[rMin + 1] <= -5.0e8f &&
                     std::isfinite(biasRow[rMin]) && biasRow[rMin] >= -1.0e6f &&
                     checkAllLeThresholdAvx2F32_(biasRow + rMin + 1, rMax - (rMin + 1), -5.0e8f)) {
            rTrimEnd = rMin + 1;
            witnessKnown = true;
          } else {
            rTrimEnd = trimBiasTailAvx2F32_(biasRow, scanFloor, rMax);
          }
        }
        if (rTrimEnd < rMax) {
          bool hasWitness = witnessKnown;
          if (!hasWitness) {
            for (LongType w = rMin; w < rTrimEnd; ++w) {
              const float bv = biasRow[w];
              if (std::isfinite(bv) && bv >= -1.0e6f) {
                hasWitness = true;
                break;
              }
            }
          }
          if (!hasWitness) {
            activeMax = tMax;
            return false;
          }
          if (rTrimEnd > activeMax) activeMax = rTrimEnd;
        } else {
          if (rMax > activeMax) activeMax = rMax;
          if (activeMax >= tMax) return false;
        }
        return true;
      };
      if (processBiasRow(qRows - 1, false)) {
        for (LongType r = 0; r < qRows - 1; ++r) {
          if (!processBiasRow(r, true)) break;
        }
      }
      sharedTileBiasMax[static_cast<size_t>(st)] = (activeMax > tMin && activeMax < tMax) ? activeMax : tMax;
    };
    if (totalSharedTiles > 1) {
      runTiledWideSpinOrTad(totalSharedTiles, std::min<LongType>(physThreads, totalSharedTiles), computeSharedTile);
    } else {
      for (LongType st = 0; st < totalSharedTiles; ++st) computeSharedTile(st);
    }
    maxSharedActiveKV = 0;
    for (LongType v : sharedTileBiasMax) {
      if (v > maxSharedActiveKV) maxSharedActiveKV = v;
    }
    if (canUseBiasTrimCache) {
      auto& slot = tl_sharedBiasTrimCache[tl_sharedBiasTrimNextSlot & 1u];
      ++tl_sharedBiasTrimNextSlot;
      slot.key = cacheKey;
      slot.tileMax = sharedTileBiasMax;
      slot.maxActiveKV = maxSharedActiveKV;
    }
    }
    if (Br == 32 && seqLenQ >= 64) {
      const LongType mergedNumQTiles = (seqLenQ + 63) / 64;
      if (maxSharedActiveKV <= 1536 && totalHeads * mergedNumQTiles >= physThreads) {
        std::vector<LongType> mergedBiasMax(static_cast<size_t>(batch * mergedNumQTiles), writtenKV);
        for (LongType bIdx = 0; bIdx < batch; ++bIdx) {
          for (LongType mq = 0; mq < mergedNumQTiles; ++mq) {
            const LongType q0 = 2 * mq;
            const LongType q1 = q0 + 1;
            LongType mVal = sharedTileBiasMax[static_cast<size_t>(bIdx * numQTiles + q0)];
            if (q1 < numQTiles) {
              const LongType v1 = sharedTileBiasMax[static_cast<size_t>(bIdx * numQTiles + q1)];
              if (v1 > mVal) mVal = v1;
            }
            mergedBiasMax[static_cast<size_t>(bIdx * mergedNumQTiles + mq)] = mVal;
          }
        }
        Br = 64;
        numQTiles = mergedNumQTiles;
        totalTiles = totalHeads * numQTiles;
        numThreads = std::min<LongType>(physThreads, totalTiles);
        sharedTileBiasMax = std::move(mergedBiasMax);
      }
    }
  }

  if (usePackedKV) {
    if (tlPackedK.size() < static_cast<size_t>(totalPackedKElems)) {
      tlPackedK.resize(static_cast<size_t>(totalPackedKElems));
    }
    if (tlPackedV.size() < static_cast<size_t>(totalPackedVElems)) {
      tlPackedV.resize(static_cast<size_t>(totalPackedVElems));
    }
    packedKBase = tlPackedK.data();
    packedVBase = tlPackedV.data();
    const LongType fullWinBegin = validCurrentWindow
        ? std::max<LongType>(static_cast<LongType>(0), std::min<LongType>(writtenKV, currentStart))
        : writtenKV;
    const LongType fullWinEnd = validCurrentWindow
        ? std::max<LongType>(fullWinBegin, std::min<LongType>(writtenKV, currentStart + currentSeq))
        : writtenKV;
    const LongType packCopyEnd =
        (useSharedBiasTileTrim && maxSharedActiveKV > 0 && maxSharedActiveKV < writtenKV) ? maxSharedActiveKV : writtenKV;
    const LongType rowChunk = (totalKvHeads >= physThreads) ? writtenKV : 256;
    const LongType chunksPerHead = (writtenKV + rowChunk - 1) / rowChunk;
    const LongType totalPackTasks = totalKvHeads * chunksPerHead;
    // Per-task safety flags so packTask validates K/V bounds while each 256-row chunk is hot in
    // L1d across all physical cores, avoiding copying the trimmed [packCopyEnd, writtenKV) tail
    // into packedK/packedV unless validation fails on a non-finite/large-magnitude edge case.
    std::vector<uint8_t> packChunkOk;
    if (canTrimBias) {
      packChunkOk.assign(static_cast<size_t>(totalPackTasks), 1);
    }
    auto packTask = [&](LongType taskIdx) {
      const LongType kvIdx = taskIdx / chunksPerHead;
      const LongType chunkIdx = taskIdx % chunksPerHead;
      const LongType tBegin = chunkIdx * rowChunk;
      const LongType tEnd = std::min<LongType>(writtenKV, tBegin + rowChunk);
      const LongType copyEnd = std::min<LongType>(tEnd, packCopyEnd);
      const LongType b = kvIdx / numKvHeads;
      const LongType kvH = kvIdx % numKvHeads;
      const float* kBase = readsPastKV ? (kBuf + b * kS0 + kvH * kS2) : nullptr;
      const float* vBase = readsPastKV ? (vBuf + b * vS0 + kvH * vS2) : nullptr;
      const float* ckBase = validCurrentWindow ? (curKBuf + b * cK0 + kvH * cK2) : nullptr;
      const float* cvBase = validCurrentWindow ? (curVBuf + b * cV0 + kvH * cV2) : nullptr;
      float* kDst = packedKBase + kvIdx * packedKHeadStride;
      float* vDst = packedVBase + kvIdx * packedVHeadStride;
      const size_t kRowBytes = static_cast<size_t>(headDim) * sizeof(float);
      const size_t vRowBytes = static_cast<size_t>(valueDim) * sizeof(float);
      if (tBegin < copyEnd) {
        const LongType w0 = std::max<LongType>(tBegin, std::min<LongType>(copyEnd, fullWinBegin));
        const LongType w1 = std::max<LongType>(w0, std::min<LongType>(copyEnd, fullWinEnd));
        for (LongType t = tBegin; t < w0; ++t) {
          std::memcpy(kDst + t * headDim, kBase + t * kS1, kRowBytes);
          std::memcpy(vDst + t * valueDim, vBase + t * vS1, vRowBytes);
        }
        for (LongType t = w0; t < w1; ++t) {
          std::memcpy(kDst + t * headDim, ckBase + (t - currentStart) * cK1, kRowBytes);
          std::memcpy(vDst + t * valueDim, cvBase + (t - currentStart) * cV1, vRowBytes);
        }
        for (LongType t = w1; t < copyEnd; ++t) {
          std::memcpy(kDst + t * headDim, kBase + t * kS1, kRowBytes);
          std::memcpy(vDst + t * valueDim, vBase + t * vS1, vRowBytes);
        }
      }
      if (canTrimBias) {
        bool ok = true;
        if (tBegin < copyEnd) {
          const LongType rows = copyEnd - tBegin;
          ok = checkAbsLeAvx2F32_(kDst + tBegin * headDim, rows * headDim, 256.0f) &&
               checkFiniteAvx2F32_(vDst + tBegin * valueDim, rows * valueDim);
        }
        if (ok && copyEnd < tEnd) {
          const LongType tailBegin = std::max<LongType>(tBegin, copyEnd);
          const LongType tw0 = std::max<LongType>(tailBegin, std::min<LongType>(tEnd, fullWinBegin));
          const LongType tw1 = std::max<LongType>(tw0, std::min<LongType>(tEnd, fullWinEnd));
          auto checkTailSeg = [&](const float* kp, LongType ks, const float* vp, LongType vs, LongType count) {
            if (ks == headDim && vs == valueDim) {
              if (!checkAbsLeAvx2F32_(kp, count * headDim, 256.0f) ||
                  !checkFiniteAvx2F32_(vp, count * valueDim)) {
                ok = false;
              }
              return;
            }
            for (LongType t = 0; t < count; ++t) {
              if (!checkAbsLeAvx2F32_(kp + t * ks, headDim, 256.0f) ||
                  !checkFiniteAvx2F32_(vp + t * vs, valueDim)) {
                ok = false;
                return;
              }
            }
          };
          if (ok && tailBegin < tw0) checkTailSeg(kBase + tailBegin * kS1, kS1, vBase + tailBegin * vS1, vS1, tw0 - tailBegin);
          if (ok && tw0 < tw1) {
            checkTailSeg(ckBase + (tw0 - currentStart) * cK1, cK1, cvBase + (tw0 - currentStart) * cV1, cV1, tw1 - tw0);
          }
          if (ok && tw1 < tEnd) checkTailSeg(kBase + tw1 * kS1, kS1, vBase + tw1 * vS1, vS1, tEnd - tw1);
        }
        packChunkOk[static_cast<size_t>(taskIdx)] = ok ? 1 : 0;
      }
    };
    if (totalPackTasks > 1 && (totalPackedKElems + totalPackedVElems) >= 32768) {
      runTiledWideSpinOrTad(totalPackTasks, std::min<LongType>(physThreads, totalPackTasks), packTask);
    } else {
      for (LongType ti = 0; ti < totalPackTasks; ++ti) packTask(ti);
    }
    if (canTrimBias) {
      for (LongType kvIdx = 0; kvIdx < totalKvHeads; ++kvIdx) {
        uint8_t ok = 1;
        for (LongType c = 0; c < chunksPerHead; ++c) {
          if (packChunkOk[static_cast<size_t>(kvIdx * chunksPerHead + c)] == 0) {
            ok = 0;
            break;
          }
        }
        kvSafeForBiasTrim[static_cast<size_t>(kvIdx)] = ok;
        // Cold fallback: if a head failed trim validation, materialize the skipped [packCopyEnd, writtenKV) tail.
        if (ok == 0 && packCopyEnd < writtenKV) {
          const LongType b = kvIdx / numKvHeads;
          const LongType kvH = kvIdx % numKvHeads;
          const float* kBase = readsPastKV ? (kBuf + b * kS0 + kvH * kS2) : nullptr;
          const float* vBase = readsPastKV ? (vBuf + b * vS0 + kvH * vS2) : nullptr;
          const float* ckBase = validCurrentWindow ? (curKBuf + b * cK0 + kvH * cK2) : nullptr;
          const float* cvBase = validCurrentWindow ? (curVBuf + b * cV0 + kvH * cV2) : nullptr;
          float* kDst = packedKBase + kvIdx * packedKHeadStride;
          float* vDst = packedVBase + kvIdx * packedVHeadStride;
          const size_t kRowBytes = static_cast<size_t>(headDim) * sizeof(float);
          const size_t vRowBytes = static_cast<size_t>(valueDim) * sizeof(float);
          const LongType tw0 = std::max<LongType>(packCopyEnd, std::min<LongType>(writtenKV, fullWinBegin));
          const LongType tw1 = std::max<LongType>(tw0, std::min<LongType>(writtenKV, fullWinEnd));
          for (LongType t = packCopyEnd; t < tw0; ++t) {
            std::memcpy(kDst + t * headDim, kBase + t * kS1, kRowBytes);
            std::memcpy(vDst + t * valueDim, vBase + t * vS1, vRowBytes);
          }
          for (LongType t = tw0; t < tw1; ++t) {
            std::memcpy(kDst + t * headDim, ckBase + (t - currentStart) * cK1, kRowBytes);
            std::memcpy(vDst + t * valueDim, cvBase + (t - currentStart) * cV1, vRowBytes);
          }
          for (LongType t = tw1; t < writtenKV; ++t) {
            std::memcpy(kDst + t * headDim, kBase + t * kS1, kRowBytes);
            std::memcpy(vDst + t * valueDim, vBase + t * vS1, vRowBytes);
          }
        }
      }
    }
  }

  if (canTrimBias && !usePackedKV) {
    kvSafeForBiasTrim.assign(static_cast<size_t>(totalKvHeads), 0);
    const LongType fullWinBegin = validCurrentWindow
        ? std::max<LongType>(static_cast<LongType>(0), std::min<LongType>(writtenKV, currentStart))
        : writtenKV;
    const LongType fullWinEnd = validCurrentWindow
        ? std::max<LongType>(fullWinBegin, std::min<LongType>(writtenKV, currentStart + currentSeq))
        : writtenKV;
    const LongType checkChunksPerHead = (totalKvHeads < physThreads && writtenKV >= 512)
        ? std::min<LongType>(writtenKV / 256, std::max<LongType>(1, (physThreads + totalKvHeads - 1) / totalKvHeads))
        : 1;
    const LongType totalCheckTasks = totalKvHeads * checkChunksPerHead;
    std::vector<uint8_t> checkChunkOk(static_cast<size_t>(totalCheckTasks), 0);
    auto checkKvChunk = [&](LongType taskIdx) {
      const LongType kvIdx = taskIdx / checkChunksPerHead;
      const LongType chunkIdx = taskIdx % checkChunksPerHead;
      const LongType tBegin = (writtenKV * chunkIdx) / checkChunksPerHead;
      const LongType tEnd = (writtenKV * (chunkIdx + 1)) / checkChunksPerHead;
      const LongType b = kvIdx / numKvHeads;
      const LongType kvH = kvIdx % numKvHeads;
      const float* kBase = readsPastKV ? (kBuf + b * kS0 + kvH * kS2) : nullptr;
      const float* vBase = readsPastKV ? (vBuf + b * vS0 + kvH * vS2) : nullptr;
      const float* ckBase = validCurrentWindow ? (curKBuf + b * cK0 + kvH * cK2) : nullptr;
      const float* cvBase = validCurrentWindow ? (curVBuf + b * cV0 + kvH * cV2) : nullptr;
      bool ok = true;
      auto checkSeg = [&](const float* kp, LongType ks, const float* vp, LongType vs, LongType count) {
        if (ks == headDim && vs == valueDim) {
          if (!checkAbsLeAvx2F32_(kp, count * headDim, 256.0f) ||
              !checkFiniteAvx2F32_(vp, count * valueDim)) {
            ok = false;
          }
          return;
        }
        for (LongType t = 0; t < count; ++t) {
          if (!checkAbsLeAvx2F32_(kp + t * ks, headDim, 256.0f) ||
              !checkFiniteAvx2F32_(vp + t * vs, valueDim)) {
            ok = false;
            return;
          }
        }
      };
      const LongType tw0 = std::max<LongType>(tBegin, std::min<LongType>(tEnd, fullWinBegin));
      const LongType tw1 = std::max<LongType>(tw0, std::min<LongType>(tEnd, fullWinEnd));
      if (ok && tBegin < tw0) checkSeg(kBase + tBegin * kS1, kS1, vBase + tBegin * vS1, vS1, tw0 - tBegin);
      if (ok && tw0 < tw1) {
        checkSeg(ckBase + (tw0 - currentStart) * cK1, cK1,
                 cvBase + (tw0 - currentStart) * cV1, cV1, tw1 - tw0);
      }
      if (ok && tw1 < tEnd) {
        checkSeg(kBase + tw1 * kS1, kS1, vBase + tw1 * vS1, vS1, tEnd - tw1);
      }
      checkChunkOk[static_cast<size_t>(taskIdx)] = ok ? 1 : 0;
    };
    if (totalCheckTasks > 1 && totalKvHeads * writtenKV * (headDim + valueDim) >= 65536) {
      runTiledWideSpinOrTad(totalCheckTasks, std::min<LongType>(physThreads, totalCheckTasks), checkKvChunk);
    } else {
      for (LongType ti = 0; ti < totalCheckTasks; ++ti) checkKvChunk(ti);
    }
    for (LongType kvIdx = 0; kvIdx < totalKvHeads; ++kvIdx) {
      uint8_t ok = 1;
      for (LongType c = 0; c < checkChunksPerHead; ++c) {
        if (checkChunkOk[static_cast<size_t>(kvIdx * checkChunksPerHead + c)] == 0) {
          ok = 0;
          break;
        }
      }
      kvSafeForBiasTrim[static_cast<size_t>(kvIdx)] = ok;
    }
  }

  // Longest-Processing-Time-First (LPT) tile ordering when shared bias trim reveals uneven
  // per-Q-tile KV extents (e.g. padded causal prefill where real rows have quadratic work and
  // padded tail rows hit the O(1) single-key shortcut). Combined with dynamic work-stealing below,
  // this eliminates static-partition stragglers where a few cores get all heavy tiles while others
  // finish empty padded tiles immediately. Every (bh, qt) tile executes bit-identically (0 ULP).
  std::vector<LongType> sharedTileOrder;
  if (useSharedBiasTileTrim && numThreads > 1) {
    const LongType totalSharedTiles = batch * numQTiles;
    sharedTileOrder.resize(static_cast<size_t>(totalSharedTiles));
    for (LongType st = 0; st < totalSharedTiles; ++st) sharedTileOrder[static_cast<size_t>(st)] = st;
    std::sort(sharedTileOrder.begin(), sharedTileOrder.end(), [&](LongType a, LongType bIdx) {
      const LongType wa = sharedTileBiasMax[static_cast<size_t>(a)];
      const LongType wb = sharedTileBiasMax[static_cast<size_t>(bIdx)];
      return (wa != wb) ? (wa > wb) : (a < bIdx);
    });
  }

  std::atomic<bool> failed{false};
  std::atomic<LongType> nextWorkTile{0};
  const bool useDynamicSteal = (numThreads > 1);
  auto func = PRAGMA_THREADS_FOR {
    thread_local std::vector<float> tlScores;
    thread_local std::vector<float> tlOut;
    thread_local std::vector<float> tlScaledOut;
    thread_local std::vector<float> tlInv;
    const size_t needScoresLen = static_cast<size_t>(Br) * static_cast<size_t>(writtenKV + 16);
    const size_t needOutLen = static_cast<size_t>(Br) * static_cast<size_t>(valueDim);
    if (tlScores.size() < needScoresLen) tlScores.resize(needScoresLen);
    if (tlOut.size() < needOutLen) tlOut.resize(needOutLen);
    if (tlInv.size() < static_cast<size_t>(Br)) tlInv.resize(static_cast<size_t>(Br));
    float* scoresTile = tlScores.data();
    float* outTile = tlOut.data();
    float* invSums = tlInv.data();

    LongType staticTile = start;
    for (;;) {
      LongType tile = 0;
      if (useDynamicSteal) {
        tile = nextWorkTile.fetch_add(1, std::memory_order_relaxed);
        if (tile >= totalTiles) break;
      } else {
        if (staticTile >= stop) break;
        tile = staticTile;
        staticTile += increment;
      }
      if (failed.load(std::memory_order_relaxed)) return;
      LongType bh = 0;
      LongType qt = 0;
      if (!sharedTileOrder.empty()) {
        const LongType stPos = tile / numHeads;
        const LongType hIdx = tile % numHeads;
        const LongType st = sharedTileOrder[static_cast<size_t>(stPos)];
        const LongType bIdx = st / numQTiles;
        qt = st % numQTiles;
        bh = bIdx * numHeads + hIdx;
      } else if (isCausal) {
        // Schedule heaviest causal Q-tiles first (LPT) across heads for optimal dynamic work-stealing.
        const LongType qtRaw = tile / totalHeads;
        bh = tile % totalHeads;
        qt = numQTiles - 1 - qtRaw;
      } else if (headsPerKvHead > 1) {
        // Group GQA query heads sharing one (b, kvH, qt) consecutively for K/V cache reuse.
        const LongType g = tile % headsPerKvHead;
        const LongType kvTile = tile / headsPerKvHead;
        const LongType bKv = kvTile / numQTiles;
        const LongType qtRaw = kvTile % numQTiles;
        qt = hasBias ? (numQTiles - 1 - qtRaw) : qtRaw;
        bh = bKv * headsPerKvHead + g;
      } else {
        bh = tile / numQTiles;
        const LongType qtRaw = tile % numQTiles;
        qt = hasBias ? (numQTiles - 1 - qtRaw) : qtRaw;
      }
      const LongType b = bh / numHeads;
      const LongType h = bh % numHeads;
      const LongType kvH = h / headsPerKvHead;
      const LongType qStart = qt * Br;
      const LongType qRows = std::min<LongType>(Br, seqLenQ - qStart);

      LongType tileMinKV = writtenKV;
      LongType tileMaxKV = 0;
      for (LongType r = 0; r < qRows; ++r) {
        LongType rMin = 0, rMax = 0;
        rowBounds(cacheWindow.queryPosition(qStart + r), rMin, rMax);
        if (rMin < rMax) {
          if (rMin < tileMinKV) tileMinKV = rMin;
          if (rMax > tileMaxKV) tileMaxKV = rMax;
        }
      }
      if (tileMinKV >= tileMaxKV) {
        for (LongType r = 0; r < qRows; ++r) {
          float* dstRow = outBuf + b * oS0 + (qStart + r) * oS1 + h * oS2;
          std::memset(dstRow, 0, static_cast<size_t>(valueDim) * sizeof(float));
        }
        continue;
      }

      const float* qPtr = qBuf + b * qS0 + qStart * qS1 + h * qS2;
      bool tileProvenFiniteTrim = false;
      if (canTrimBias && kvSafeForBiasTrim[static_cast<size_t>(b * numKvHeads + kvH)] != 0) {
        bool qSafe = true;
        for (LongType r = 0; r < qRows; ++r) {
          if (!checkAbsLeAvx2F32_(qPtr + r * qS1, headDim, 256.0f)) {
            qSafe = false;
            break;
          }
        }
        if (qSafe) {
          tileProvenFiniteTrim = true;
          if (useSharedBiasTileTrim) {
            const LongType sharedMax = sharedTileBiasMax[static_cast<size_t>(b * numQTiles + qt)];
            if (sharedMax > tileMinKV && sharedMax < tileMaxKV) {
              tileMaxKV = sharedMax;
            }
          } else {
            LongType biasActiveMax = tileMinKV;
            for (LongType r = 0; r < qRows; ++r) {
              LongType rMin = 0, rMax = 0;
              rowBounds(cacheWindow.queryPosition(qStart + r), rMin, rMax);
              if (rMin < tileMinKV) rMin = tileMinKV;
              if (rMax > tileMaxKV) rMax = tileMaxKV;
              if (rMin >= rMax) continue;
              const float* biasRow = biasBuf + b * biasS0 + h * biasS1 + (qStart + r) * biasS2;
              const LongType rTrimEnd = trimBiasTailAvx2F32_(biasRow, rMin, rMax);
              if (rTrimEnd < rMax) {
                // Require at least one finite witness >= -1e6f in [rMin, rTrimEnd) so an all-masked
                // finite row (e.g. all -1e9f) never trims away its valid uniform softmax weights.
                bool hasWitness = false;
                for (LongType w = rMin; w < rTrimEnd; ++w) {
                  const float bv = biasRow[w];
                  if (std::isfinite(bv) && bv >= -1.0e6f) {
                    hasWitness = true;
                    break;
                  }
                }
                if (!hasWitness) {
                  biasActiveMax = tileMaxKV;
                  break;
                }
                if (rTrimEnd > biasActiveMax) biasActiveMax = rTrimEnd;
              } else {
                if (rMax > biasActiveMax) biasActiveMax = rMax;
                if (biasActiveMax >= tileMaxKV) break;
              }
            }
            if (biasActiveMax > tileMinKV && biasActiveMax < tileMaxKV) {
              tileMaxKV = biasActiveMax;
            }
          }
        }
      }

      const LongType tileKV = tileMaxKV - tileMinKV;
      // 0-ULP bit-exact single-key shortcut (e.g. padded prefill query rows whose causal mask leaves
      // only key 0 unmasked): when |Q|,|K| <= 256, V is finite, and bias[r, tileMinKV] is finite,
      // logit is finite -> softmax([logit]) = [1.0f] -> out[r] = V[tileMinKV] bit-for-bit (incl. -0.0f).
      if (tileKV == 1 && tileProvenFiniteTrim) {
        const LongType kvIdx = b * numKvHeads + kvH;
        const float* vKeyRow = nullptr;
        if (usePackedKV) {
          vKeyRow = packedVBase + kvIdx * packedVHeadStride + tileMinKV * valueDim;
        } else if (validCurrentWindow && tileMinKV >= currentStart && tileMinKV < currentStart + currentSeq) {
          vKeyRow = curVBuf + b * cV0 + (tileMinKV - currentStart) * cV1 + kvH * cV2;
        } else {
          vKeyRow = vBuf + b * vS0 + tileMinKV * vS1 + kvH * vS2;
        }
        bool singleKeyValid = true;
        for (LongType r = 0; r < qRows; ++r) {
          LongType rMin = 0, rMax = 0;
          rowBounds(cacheWindow.queryPosition(qStart + r), rMin, rMax);
          if (rMin < tileMinKV) rMin = tileMinKV;
          if (rMax > tileMaxKV) rMax = tileMaxKV;
          if (rMin < rMax) {
            const float bv = biasBuf[b * biasS0 + h * biasS1 + (qStart + r) * biasS2 + tileMinKV];
            if (!std::isfinite(bv)) {
              singleKeyValid = false;
              break;
            }
          }
        }
        if (singleKeyValid) {
          const size_t vRowBytes = static_cast<size_t>(valueDim) * sizeof(float);
          for (LongType r = 0; r < qRows; ++r) {
            LongType rMin = 0, rMax = 0;
            rowBounds(cacheWindow.queryPosition(qStart + r), rMin, rMax);
            if (rMin < tileMinKV) rMin = tileMinKV;
            if (rMax > tileMaxKV) rMax = tileMaxKV;
            float* dstRow = outBuf + b * oS0 + (qStart + r) * oS1 + h * oS2;
            if (rMin < rMax) {
              std::memcpy(dstRow, vKeyRow, vRowBytes);
            } else {
              std::memset(dstRow, 0, vRowBytes);
            }
          }
          continue;
        }
      }
      const LongType scoreLd = ((tileKV & 15) == 0 && tileKV >= 256) ? (tileKV + 16) : tileKV;
      const LongType winBegin = validCurrentWindow
          ? std::max<LongType>(tileMinKV, std::min<LongType>(tileMaxKV, currentStart))
          : tileMaxKV;
      const LongType winEnd = validCurrentWindow
          ? std::max<LongType>(winBegin, std::min<LongType>(tileMaxKV, currentStart + currentSeq))
          : tileMaxKV;

      const LongType kvIdx = b * numKvHeads + kvH;
      const float* kHeadBase = usePackedKV ? (packedKBase + kvIdx * packedKHeadStride)
                                           : (readsPastKV ? (kBuf + b * kS0 + kvH * kS2) : nullptr);
      const float* vHeadBase = usePackedKV ? (packedVBase + kvIdx * packedVHeadStride)
                                           : (readsPastKV ? (vBuf + b * vS0 + kvH * vS2) : nullptr);
      const float* curKHeadBase = (!usePackedKV && validCurrentWindow) ? (curKBuf + b * cK0 + kvH * cK2) : nullptr;
      const float* curVHeadBase = (!usePackedKV && validCurrentWindow) ? (curVBuf + b * cV0 + kvH * cV2) : nullptr;
      const LongType effKS1 = usePackedKV ? headDim : kS1;
      const LongType effVS1 = usePackedKV ? valueDim : vS1;

      if (usePackedKV) {
        if (!sgemm1T('N', 'T', qRows, tileKV, headDim, scale, qPtr, qS1,
                     kHeadBase + tileMinKV * effKS1, effKS1, 0.0f, scoresTile, scoreLd)) {
          failed.store(true, std::memory_order_relaxed);
          return;
        }
      } else {
        if (tileMinKV < winBegin) {
          const LongType segLen = winBegin - tileMinKV;
          if (!sgemm1T('N', 'T', qRows, segLen, headDim, scale, qPtr, qS1,
                       kHeadBase + tileMinKV * effKS1, effKS1, 0.0f, scoresTile, scoreLd)) {
            failed.store(true, std::memory_order_relaxed);
            return;
          }
        }
        if (winBegin < winEnd) {
          const LongType segLen = winEnd - winBegin;
          if (!sgemm1T('N', 'T', qRows, segLen, headDim, scale, qPtr, qS1,
                       curKHeadBase + (winBegin - currentStart) * cK1, cK1, 0.0f,
                       scoresTile + (winBegin - tileMinKV), scoreLd)) {
            failed.store(true, std::memory_order_relaxed);
            return;
          }
        }
        if (winEnd < tileMaxKV) {
          const LongType segLen = tileMaxKV - winEnd;
          if (!sgemm1T('N', 'T', qRows, segLen, headDim, scale, qPtr, qS1,
                       kHeadBase + winEnd * effKS1, effKS1, 0.0f,
                       scoresTile + (winEnd - tileMinKV), scoreLd)) {
            failed.store(true, std::memory_order_relaxed);
            return;
          }
        }
      }

      for (LongType r = 0; r < qRows; ++r) {
        LongType minKV = 0, maxKV = 0;
        rowBounds(cacheWindow.queryPosition(qStart + r), minKV, maxKV);
        const LongType lo = minKV > tileMinKV ? (minKV < tileMaxKV ? minKV - tileMinKV : tileKV) : 0;
        const LongType hi = maxKV > tileMinKV ? (maxKV < tileMaxKV ? maxKV - tileMinKV : tileKV) : 0;
        float* row = scoresTile + r * scoreLd;
        float rowMax = masked;
        if (hasBias && lo < hi) {
          const float* biasRow = biasBuf + b * biasS0 + h * biasS1 + (qStart + r) * biasS2;
          const LongType nCols = hi - lo;
          if (biasS3 == 1) {
            rowMax = addRowAndMaxF32Avx2_(row + lo, biasRow + (tileMinKV + lo), nCols, masked);
          } else {
            if (biasS3 == 0) {
              addScalarRowF32Avx2_(row + lo, *biasRow, nCols);
            } else {
              for (LongType j = lo; j < hi; ++j) {
                row[j] += biasRow[(tileMinKV + j) * biasS3];
              }
            }
            rowMax = flashAttnRowMaxAvx2F32_(row, lo, hi, masked);
          }
        } else {
          rowMax = flashAttnRowMaxAvx2F32_(row, lo, hi, masked);
        }
        if (lo > 0) std::memset(row, 0, static_cast<size_t>(lo) * sizeof(float));
        const float sum = flashAttnSoftmaxWeightsAvx2DispatchF32_(row, lo, hi, rowMax);
        if (hi < tileKV) std::memset(row + hi, 0, static_cast<size_t>(tileKV - hi) * sizeof(float));
        invSums[r] = kernelspec::softmaxInverseMass(softmax, sum);
      }

      auto runPvSegments = [&](float* dstOut) -> bool {
        if (usePackedKV) {
          return sgemm1T('N', 'N', qRows, valueDim, tileKV, 1.0f, scoresTile, scoreLd,
                         vHeadBase + tileMinKV * effVS1, effVS1, 0.0f, dstOut, valueDim);
        }
        float beta = 0.0f;
        if (tileMinKV < winBegin) {
          const LongType segLen = winBegin - tileMinKV;
          if (!sgemm1T('N', 'N', qRows, valueDim, segLen, 1.0f, scoresTile, scoreLd,
                       vHeadBase + tileMinKV * effVS1, effVS1, beta, dstOut, valueDim)) {
            return false;
          }
          beta = 1.0f;
        }
        if (winBegin < winEnd) {
          const LongType segLen = winEnd - winBegin;
          if (!sgemm1T('N', 'N', qRows, valueDim, segLen, 1.0f,
                       scoresTile + (winBegin - tileMinKV), scoreLd,
                       curVHeadBase + (winBegin - currentStart) * cV1, cV1, beta, dstOut, valueDim)) {
            return false;
          }
          beta = 1.0f;
        }
        if (winEnd < tileMaxKV) {
          const LongType segLen = tileMaxKV - winEnd;
          if (!sgemm1T('N', 'N', qRows, valueDim, segLen, 1.0f,
                       scoresTile + (winEnd - tileMinKV), scoreLd,
                       vHeadBase + winEnd * effVS1, effVS1, beta, dstOut, valueDim)) {
            return false;
          }
        }
        return true;
      };

      if (!runPvSegments(outTile)) {
        failed.store(true, std::memory_order_relaxed);
        return;
      }

      bool tileNonFinite = false;
      for (LongType r = 0; r < qRows; ++r) {
        const float* srcRow = outTile + r * valueDim;
        float* dstRow = outBuf + b * oS0 + (qStart + r) * oS1 + h * oS2;
        if (flashAttnScaleStoreCheckFiniteAvx2F32_(srcRow, dstRow, valueDim, invSums[r])) {
          tileNonFinite = true;
        }
      }
      if (__builtin_expect(tileNonFinite, 0)) {
        int numeratorExponent = 0;
        std::frexp(static_cast<float>(writtenKV), &numeratorExponent);
        const float downScale = std::ldexp(1.0f, -numeratorExponent);
        for (LongType r = 0; r < qRows; ++r) {
          float* row = scoresTile + r * scoreLd;
          for (LongType j = 0; j < tileKV; ++j) row[j] *= downScale;
        }
        if (tlScaledOut.size() < needOutLen) tlScaledOut.resize(needOutLen);
        float* scaledOut = tlScaledOut.data();
        if (!runPvSegments(scaledOut)) {
          failed.store(true, std::memory_order_relaxed);
          return;
        }
        for (LongType r = 0; r < qRows; ++r) {
          const float invScaled = std::ldexp(invSums[r], numeratorExponent);
          const float* sRow = scaledOut + r * valueDim;
          float* dstRow = outBuf + b * oS0 + (qStart + r) * oS1 + h * oS2;
          for (LongType c = 0; c < valueDim; ++c) {
            if (!std::isfinite(dstRow[c])) dstRow[c] = sRow[c] * invScaled;
          }
        }
      }
    }
  };
  if (numThreads <= 1) {
    func(0, 0, totalTiles, 1);
  } else {
    const int nW = static_cast<int>(numThreads);
    bool ranSpin = false;
    if (nW <= sd::detail::cpuWideSpinPoolMaxThreads()) {
      struct TileSpinCtx {
        decltype(&func) fn;
      } sctx{&func};
      auto spinTask = +[](int tid, void* raw) {
        auto* c = static_cast<TileSpinCtx*>(raw);
        (*c->fn)(static_cast<uint64_t>(tid), 0, 0, 1);
      };
      ranSpin = sd::detail::tryRunCpuWideSpinTasks(nW, spinTask, &sctx);
    }
    if (!ranSpin) {
      samediff::Threads::parallel_tad(func, 0, numThreads, 1, numThreads);
    }
  }
  NDArray::registerPrimaryUse({output}, readInputs);
  output->tickWriteHost();
  return !failed.load(std::memory_order_relaxed);
#else
  (void)query; (void)key; (void)value; (void)output; (void)batch; (void)numHeads; (void)numKvHeads;
  (void)seqLenQ; (void)seqLenKV; (void)headDim; (void)valueDim; (void)scale; (void)isCausal; (void)windowSize;
  (void)bias; (void)currentKeyWindow; (void)currentValueWindow; (void)currentKvPosition;
  return false;
#endif
}

template <typename T>
static void cpuAttentionFromLogits_(NDArray* work, NDArray* values, NDArray*& result,
                                    NDArray* logitsOut, bool isCausal, bool wantScores,
                                    AttentionWorkspace* workspace, LaunchContext* context,
                                    int windowSize = 0) {
  using AccT = typename HostAttentionAcc<T>::type;
  const auto accType = DataTypeUtils::fromT<AccT>();
  const std::vector<LongType> scoresShape(work->shapeOf(), work->shapeOf() + work->rankOf());
  std::vector<LongType> rowShape = scoresShape;
  rowShape.back() = 1;
  std::vector<LongType> outShape = scoresShape;
  outShape.back() = values->sizeAt(-1);
  result = workspace->getBuffer("forward4d_outAcc", outShape, accType, context);
  if (work->isEmpty()) {
    result->nullify();
    return;
  }

  NDArray* weights = !wantScores && work->dataType() == accType ? work
      : workspace->getBuffer("forward4d_expWeights", scoresShape, accType, context);
  NDArray* inverseSums = workspace->getBuffer("forward4d_inverseSums", rowShape, accType, context);
  cpuMaskedRowSoftmax_<T>(work, logitsOut, isCausal, weights, inverseSums, windowSize);

  NDArray* valuesAcc = values;
  if (values->dataType() != accType) {
    std::vector<LongType> valueShape(values->shapeOf(), values->shapeOf() + values->rankOf());
    valuesAcc = workspace->getBuffer("forward4d_valuesAcc", valueShape, accType, context);
    valuesAcc->assign(values);
  }
  MmulHelper::matmul(weights, valuesAcc, result, false, false, 1.0, 0.0);

  // The unnormalized weights (row max weighs exactly 1) keep every finite numerator exact,
  // subnormal terms included; binary scaling is exact away from the range limits, so a 2^-e
  // keyCount-bounded numerator differs only where the unscaled one overflows. Those elements
  // alone are recomputed from a 2^-e scaled GEMM and normalized by invSum * 2^e.
  if (!shape::strideDescendingCAscendingF(result->shapeInfo())
      || !shape::strideDescendingCAscendingF(inverseSums->shapeInfo())) {
    THROW_EXCEPTION("FlashAttentionHelper: attention numerator workspace buffers must be dense");
  }
  const LongType valueDim = outShape.back();
  const LongType outLength = result->lengthOf();
  const LongType numRows = valueDim > 0 ? (outLength / valueDim) : 0;
  NDArray::preparePrimaryUse({result}, {result, inverseSums});
  AccT* out = result->bufferAsT<AccT>();
  const AccT* inv = inverseSums->bufferAsT<AccT>();
  std::atomic<bool> anyNonFiniteAtomic(false);
  if (numRows > 0 && valueDim > 0) {
    auto scaleAndCheck = [&](LongType rStart, LongType rStop) {
      bool localNonFinite = false;
      for (LongType r = rStart; r < rStop; ++r) {
        const AccT s = inv[r];
        AccT* row = out + r * valueDim;
        for (LongType c = 0; c < valueDim; ++c) {
          const AccT v = row[c] * s;
          row[c] = v;
          if (!std::isfinite(v)) localNonFinite = true;
        }
      }
      if (localNonFinite) anyNonFiniteAtomic.store(true, std::memory_order_relaxed);
    };
    if (outLength <= 16384 || numRows <= 1) {
      scaleAndCheck(0, numRows);
    } else {
      faRunSpinOrParallelTad_(numRows, outLength, scaleAndCheck);
    }
  }
  NDArray::registerPrimaryUse({result}, {result, inverseSums});
  if (!anyNonFiniteAtomic.load(std::memory_order_relaxed)) return;

  int numeratorExponent = 0;
  std::frexp(static_cast<AccT>(scoresShape.back()), &numeratorExponent);
  weights->applyScalar(scalar::Multiply, std::ldexp(1.0, -numeratorExponent), weights);
  NDArray* scaledResult = workspace->getBuffer("forward4d_outAccScaled", outShape, accType, context);
  MmulHelper::matmul(weights, valuesAcc, scaledResult, false, false, 1.0, 0.0);
  if (!shape::strideDescendingCAscendingF(scaledResult->shapeInfo())) {
    THROW_EXCEPTION("FlashAttentionHelper: attention numerator workspace buffers must be dense");
  }
  NDArray::preparePrimaryUse({result}, {result, scaledResult, inverseSums});
  const AccT* scaled = scaledResult->bufferAsT<AccT>();
  const AccT* inverse = inverseSums->bufferAsT<AccT>();
  for (LongType i = 0; i < outLength; ++i) {
    if (!std::isfinite(out[i])) out[i] = scaled[i] * std::ldexp(inverse[i / valueDim], numeratorExponent);
  }
  NDArray::registerPrimaryUse({result}, {result, scaledResult, inverseSums});
}
BUILD_SINGLE_TEMPLATE(void cpuAttentionFromLogits_,
                      (NDArray*, NDArray*, NDArray*&, NDArray*, bool, bool,
                       AttentionWorkspace*, LaunchContext*, int), SD_FLOAT_TYPES);

// A view of src with a unit axis inserted at `axis` (rank 3 -> rank 4). Inserting a size-1
// axis never needs a copy; the check keeps an output from silently landing in a temporary.
static NDArray* unitAxisView(NDArray* src, int axis) {
  std::vector<LongType> shape(src->shapeOf(), src->shapeOf() + src->rankOf());
  shape.insert(shape.begin() + axis, 1);
  NDArray* view = src->reshape(src->ordering(), shape, false);
  if (view->getDataBuffer() != src->getDataBuffer()) {
    delete view;
    THROW_EXCEPTION("FlashAttentionHelper: inserting a unit axis produced a copy instead of a view");
  }
  return view;
}

// Host twin of attentionMaskExclusionBiasCuda: in place on a query-dtype key mask of ANY layout,
// kept (non-zero) -> 0, masked (zero) -> -inf. bufferAsT() already carries the array offset.
// Only a buffer PROVEN gap-free by shape::strideDescendingCAscendingF (never ews()) is walked
// linearly - the map is per element, so storage order does not matter; every other layout
// (views, permutes, zero/broadcast or padded strides) goes linear -> coords -> strided offset.
template <typename T>
static void cpuMaskExclusionBias_(NDArray* buffer) {
  const LongType length = buffer->lengthOf();
  T* x = buffer->bufferAsT<T>();
  const T kept = static_cast<T>(0);
  // A true -inf on every float storage, HALF/BFLOAT16 included. Every attention softmax lane
  // weighs an excluded (-inf) logit exactly 0 and yields a zero row when every key is excluded;
  // the finite token-sampler sentinel (maskSentinelOrMax: -max for HALF/BFLOAT16) would instead
  // leave a fully excluded HALF/BFLOAT16 row a softmax over finite logits, unlike FLOAT32/DOUBLE.
  const T excluded = -DataTypeUtils::infinityOrMax<T>();
  if (shape::strideDescendingCAscendingF(buffer->shapeInfo())) {
    faRunSpinOrParallelTad_(length, length, [&](LongType start, LongType stop) {
      for (LongType linear = start; linear < stop; ++linear) {
        x[linear] = x[linear] != kept ? kept : excluded;
      }
    });
  } else {
    const int rank = buffer->rankOf();
    const LongType* shapeOf = buffer->shapeOf();
    const LongType* strides = buffer->stridesOf();
    faRunSpinOrParallelTad_(length, length, [&](LongType start, LongType stop) {
      LongType coords[SD_MAX_RANK];
      for (LongType linear = start; linear < stop; ++linear) {
        LongType offset;
        INDEX2COORDS(linear, rank, shapeOf, coords);
        COORDS2INDEX(rank, strides, coords, offset);
        x[offset] = x[offset] != kept ? kept : excluded;
      }
    });
  }
  buffer->tickWriteHost();
}

// A view of a persistent (c-contiguous) workspace buffer with another shape of the same length.
// The view object is owned by `views`; it never owns storage, so dropping it cannot free memory
// a captured kernel still addresses.
static NDArray* workspaceView(NDArray* contiguous, const std::vector<LongType>& shape,
                              std::vector<std::unique_ptr<NDArray>>& views) {
  std::vector<LongType> viewShape(shape);
  NDArray* view = contiguous->reshape('c', viewShape, false);
  if (view->getDataBuffer() != contiguous->getDataBuffer()) {
    delete view;
    THROW_EXCEPTION("FlashAttentionHelper: reshaping a workspace buffer produced a copy instead of a view");
  }
  views.emplace_back(view);
  return view;
}

// Value (key) mask -> additive exclusion bias in `qType`, the one definition shared by the masked
// forward (which passes its bias kernel dtype, attentionBiasKernelType) and the backward recompute
// (which passes the query dtype its logits are held in). Zero = masked key (-inf), anything else = kept
// (0). The bias lives in the persistent workspace buffer `bufferKey` and is returned as a
// [batch, head, query, key] view: rank 1 [key] -> [1, 1, 1, key], rank 2 [batch, key] ->
// [batch, 1, 1, key], rank 3 [batch, query, key] -> [batch, 1, query, key], rank 4 as is.
static NDArray* keyMaskExclusionBias4D(NDArray* valueMask, LongType seqKV, DataType qType, const char* bufferKey,
                                       LaunchContext* context, std::vector<std::unique_ptr<NDArray>>& views) {
  const int maskRank = valueMask->rankOf();
  REQUIRE_TRUE(maskRank >= 1 && maskRank <= 4 && valueMask->sizeAt(maskRank - 1) == seqKV, 0,
               "FlashAttentionHelper: the value mask (rank %i) must be rank 1-4 and end in the key length %lld",
               maskRank, (long long)seqKV);
  std::vector<LongType> shape(valueMask->shapeOf(), valueMask->shapeOf() + maskRank);
  NDArray* keyBias = AttentionWorkspace::getInstance()->getBuffer(bufferKey, shape, qType, context);
  keyBias->assign(valueMask);
  if (sd::graph::dspIsCudaBuild()) {
    attentionMaskExclusionBiasCuda(keyBias, context);
  } else {
    // Host execution; a non-host device build (Vulkan) syncs the host copy, as runHostRows does.
    NDArray::preparePrimaryUse({keyBias}, {keyBias});
    BUILD_SINGLE_SELECTOR(qType, cpuMaskExclusionBias_, (keyBias), SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({keyBias}, {keyBias});
  }
  if (maskRank == 4) return keyBias;
  std::vector<LongType> s4 = {1, 1, 1, seqKV};
  if (maskRank == 3) s4 = {keyBias->sizeAt(0), 1, keyBias->sizeAt(1), seqKV};
  if (maskRank == 2) s4 = {keyBias->sizeAt(0), 1, 1, seqKV};
  return workspaceView(keyBias, s4, views);
}

// Inverted-dropout factor of a kept weight for DROP probability p: 1 / (1 - p); p >= 1 drops
// everything, so the factor is 0 (never 1 / 0).
static inline double keptWeightScale(double dropProbability) {
  return dropProbability < 1.0 ? 1.0 / (1.0 - dropProbability) : 0.0;
}

// Host twin of boundedWeightedValueSumCuda: output [batch, seqQ, heads, headDim] =
// weights [batch, heads, seqQ, seqKV] @ V over exactly cpuDecode4D_'s bound (written prefix,
// causal cap, window rows from the current V window). Rows past the bound are never read.
// ownRowOnly (the quantised caches' route): query row qi reads only ITS OWN window row currentStart + qi from the
// float window; every other row of `value` (here the dequantized cache, window rows included) is read as it is, exactly
// as fusedGQADecodeQuantisedCpu reads the rows of the same bound. false: every window row comes from the window.
template <typename T>
static void cpuBoundedWeightedValueSum4D_(NDArray* weights, NDArray* value, NDArray* output, bool isCausal,
                                          NDArray* currentValueWindow, const void* currentKvPosition,
                                          bool ownRowOnly, LongType currentKvPositionBatchStride = 0) {
  using AccT = typename HostAttentionAcc<T>::type;
  const LongType batch = output->sizeAt(0);
  const LongType seqQ = output->sizeAt(1);
  const LongType numHeads = output->sizeAt(2);
  const LongType headDim = output->sizeAt(3);
  const LongType seqLenKV = value->sizeAt(1);
  const LongType numKvHeads = value->sizeAt(2);
  const LongType headsPerKvHead = numHeads / numKvHeads;

  const LongType currentSeq = currentValueWindow != nullptr ? currentValueWindow->sizeAt(1) : 0;
  const LongType* kvPosPtr =
      currentValueWindow != nullptr ? reinterpret_cast<const LongType*>(currentKvPosition) : nullptr;
  const LongType checkCount = (kvPosPtr != nullptr && currentKvPositionBatchStride != 0) ? batch : 1;
  LongType maxWrittenKV = 0;
  bool anyValidCurrentWindow = false;
  for (LongType bb = 0; bb < checkCount; ++bb) {
    const AttentionCacheWindow cw = attentionCacheWindowForBatch(
        kvPosPtr, currentKvPositionBatchStride, bb, currentSeq, seqLenKV, seqQ);
    if (cw.positionOutOfRange) {
      throwKernelStatus(KernelStatusReport{KERNEL_STATUS_ATTENTION_WINDOW_VALUE_SUM, cw.requestedStart,
                                           cw.startLimit});
    }
    if (cw.writtenKV > maxWrittenKV) maxWrittenKV = cw.writtenKV;
    if (cw.readsWindow) anyValidCurrentWindow = true;
  }
  const AttentionCacheWindow cacheWindow = attentionCacheWindowForBatch(
      kvPosPtr, currentKvPositionBatchStride, 0, currentSeq, seqLenKV, seqQ);
  const LongType writtenKV = maxWrittenKV;

  const T* wBuf = weights->bufferAsT<T>();
  const T* vBuf = value->bufferAsT<T>();
  const T* curVBuf = anyValidCurrentWindow ? currentValueWindow->bufferAsT<T>() : nullptr;
  T* outBuf = output->bufferAsT<T>();
  const LongType w0 = weights->strideAt(0), w1 = weights->strideAt(1), w2 = weights->strideAt(2),
                 w3 = weights->strideAt(3);
  const LongType vS0 = value->strideAt(0), vS1 = value->strideAt(1), vS2 = value->strideAt(2),
                 vS3 = value->strideAt(3);
  const LongType cV0 = anyValidCurrentWindow ? currentValueWindow->strideAt(0) : 0;
  const LongType cV1 = anyValidCurrentWindow ? currentValueWindow->strideAt(1) : 0;
  const LongType cV2 = anyValidCurrentWindow ? currentValueWindow->strideAt(2) : 0;
  const LongType cV3 = anyValidCurrentWindow ? currentValueWindow->strideAt(3) : 0;
  const LongType oS0 = output->strideAt(0), oS1 = output->strideAt(1), oS2 = output->strideAt(2),
                 oS3 = output->strideAt(3);
  const LongType rowsPerBatch = seqQ * numHeads;

  auto func = PRAGMA_THREADS_FOR {
    std::vector<AccT> acc(static_cast<size_t>(headDim > 0 ? headDim : 0));
    for (auto row = start; row < stop; row += increment) {
      const LongType b = row / rowsPerBatch;
      const LongType qi = (row % rowsPerBatch) / numHeads;
      const LongType h = row % numHeads;
      const LongType kvHead = h / headsPerKvHead;
      const AttentionCacheWindow rowWindow = (currentKvPositionBatchStride != 0 && kvPosPtr != nullptr)
          ? attentionCacheWindowForBatch(kvPosPtr, currentKvPositionBatchStride, b, currentSeq, seqLenKV, seqQ)
          : cacheWindow;
      const LongType rowCurrentStart = rowWindow.start;
      const bool rowValidCurrentWindow = rowWindow.readsWindow;
      const LongType queryPosition = rowWindow.queryPosition(qi);
      const LongType boundKV = isCausal ? sd::math::sd_min<LongType>(queryPosition + 1, rowWindow.writtenKV)
                                        : rowWindow.writtenKV;
      const LongType maxKV = boundKV > 0 ? boundKV : 0;
      const LongType ownRow = rowValidCurrentWindow && qi < currentSeq ? rowCurrentStart + qi : -1;
      const T* wRow = wBuf + b * w0 + h * w1 + qi * w2;
      AccT* a = acc.data();
      for (LongType d = 0; d < headDim; ++d) a[d] = static_cast<AccT>(0);
      for (LongType t = 0; t < maxKV; ++t) {
        // The window row of key t: its own row for ownRowOnly (index qi), any window row otherwise.
        const LongType currentIndex = ownRowOnly ? (t == ownRow ? qi : -1) : t - rowCurrentStart;
        const bool useCurrent = rowValidCurrentWindow && currentIndex >= 0 && currentIndex < currentSeq;
        const T* v = useCurrent ? curVBuf + b * cV0 + currentIndex * cV1 + kvHead * cV2
                                : vBuf + b * vS0 + t * vS1 + kvHead * vS2;
        axpyRow<AccT, T>(a, static_cast<AccT>(wRow[t * w3]), v, useCurrent ? cV3 : vS3, headDim);
      }
      T* out = outBuf + b * oS0 + qi * oS1 + h * oS2;
      for (LongType d = 0; d < headDim; ++d) out[d * oS3] = static_cast<T>(a[d]);
    }
  };
  const LongType totalWeightRows = batch * seqQ * numHeads;
  faRunSpinOrParallelTad_(totalWeightRows, totalWeightRows * std::max<LongType>(1, writtenKV) * std::max<LongType>(1, headDim),
                          [&](LongType r0, LongType r1) { func(0, static_cast<int64_t>(r0), static_cast<int64_t>(r1), 1); });
  output->tickWriteHost();
}

}  // namespace

//////////////////////////////////////////////////////////////////////////////
// KVCache Implementation
//////////////////////////////////////////////////////////////////////////////

KVCache::KVCache(LongType maxSeqLen, LongType numKvHeads, LongType headDim,
                 LongType batchSize, DataType dtype)
    : maxSeqLen_(maxSeqLen), numKvHeads_(numKvHeads), headDim_(headDim),
      batchSize_(batchSize), currentLength_(0), dtype_(dtype) {

  std::vector<LongType> cacheShape = {batchSize, maxSeqLen, numKvHeads, headDim};
  keyCache_ = new NDArray('c', cacheShape, dtype);
  valueCache_ = new NDArray('c', cacheShape, dtype);
  keyCache_->nullify();
  valueCache_->nullify();
}

KVCache::~KVCache() {
  delete keyCache_;
  delete valueCache_;
}

void KVCache::update(NDArray* newKeys, NDArray* newValues, LongType position) {
  auto newSeqLen = newKeys->sizeAt(1);
  if (position + newSeqLen > maxSeqLen_) {
    THROW_EXCEPTION("KVCache: Cannot update beyond maximum sequence length");
  }

  auto keyCacheSlice = (*keyCache_)({0, batchSize_, position, position + newSeqLen, 0, numKvHeads_, 0, headDim_});
  auto valueCacheSlice = (*valueCache_)({0, batchSize_, position, position + newSeqLen, 0, numKvHeads_, 0, headDim_});
  keyCacheSlice->assign(newKeys);
  valueCacheSlice->assign(newValues);
  delete keyCacheSlice;
  delete valueCacheSlice;

  currentLength_ = std::max(currentLength_, position + newSeqLen);
}

NDArray* KVCache::getKeys(LongType seqLen) {
  if (seqLen == 0 || seqLen > currentLength_) seqLen = currentLength_;
  if (seqLen == maxSeqLen_) return keyCache_;
  return (*keyCache_)({0, batchSize_, 0, seqLen, 0, numKvHeads_, 0, headDim_});
}

NDArray* KVCache::getValues(LongType seqLen) {
  if (seqLen == 0 || seqLen > currentLength_) seqLen = currentLength_;
  if (seqLen == maxSeqLen_) return valueCache_;
  return (*valueCache_)({0, batchSize_, 0, seqLen, 0, numKvHeads_, 0, headDim_});
}

void KVCache::clear() {
  keyCache_->nullify();
  valueCache_->nullify();
  currentLength_ = 0;
}

void KVCache::reset() { clear(); }

//////////////////////////////////////////////////////////////////////////////
// Flash Attention Forward - Supports both 3D and 4D inputs
// 3D: [batch, seqLen, dim] - single head attention
// 4D: [batch, seqLen, numHeads, headDim] - multi-head attention
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::applyOutputGate(NDArray* output, NDArray* outputGate, LaunchContext* context) {
  if (output == nullptr || outputGate == nullptr || outputGate->isEmpty() || outputGate->rankOf() == 0) {
    return;
  }
  std::vector<LongType> outShape(output->rankOf());
  for (int i = 0; i < output->rankOf(); ++i) outShape[i] = output->sizeAt(i);
  NDArray* gateView = outputGate;
  NDArray* reshapedGate = nullptr;
  if (outputGate->rankOf() != output->rankOf()) {
    reshapedGate = outputGate->reshape('c', outShape, false);
    gateView = reshapedGate;
  }
  NDArray* sig = NDArrayFactory::create_(output->ordering(), outShape, output->dataType(), context);
  NDArray* gateCast = nullptr;
  if (gateView->dataType() != output->dataType()) {
    gateCast = gateView->cast(output->dataType());
    gateCast->applyTransform(transform::Sigmoid, sig);
  } else {
    gateView->applyTransform(transform::Sigmoid, sig);
  }
  *output *= *sig;
  MmulHelper::deleteTemporary(sig);
  if (gateCast != nullptr) {
    MmulHelper::deleteTemporary(gateCast);
  }
  if (reshapedGate != nullptr) {
    MmulHelper::deleteTemporary(reshapedGate);
  }
}

void FlashAttentionHelper::forward(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, const Config& config,
    NDArray* softmaxLse, NDArray* attentionScores,
    NDArray* attentionLogits, LaunchContext* context,
    NDArray* attentionBias) {

  auto rank = query->rankOf();
  REQUIRE_TRUE(rank == 3 || rank == 4, 0,
               "FlashAttentionHelper::forward: query rank must be 3 or 4, got %i", rank);
  REQUIRE_TRUE(key->rankOf() == rank && value->rankOf() == rank, 0,
               "FlashAttentionHelper::forward: query, key, value must have same rank");

  if (rank == 3) {
    forward3D(query, key, value, output, config, softmaxLse, attentionScores, attentionLogits, context,
              attentionBias);
    if (config.outputGate != nullptr) {
      applyOutputGate(output, config.outputGate, context);
    }
  } else {
    forward4D(query, key, value, output, config, softmaxLse, attentionScores, attentionLogits, context,
              attentionBias);
  }
}

//////////////////////////////////////////////////////////////////////////////
// Attention with a key mask, a query mask, an additive bias and/or dropout, with or without an
// in-place KV cache. See the header for the contract. Every step runs the same buffers through
// the CUDA kernels or their host twins, so CPU and CUDA share one definition:
//   1. key mask -> additive exclusion bias (0 kept / -inf masked), added to the user bias;
//   2. forward4D: logits = scale * Q K^T + bias, causal (right-aligned) and in-place prefix
//      exclusion, row softmax with a fully excluded row giving P = 0;
//   3. training dropout with DROP probability p: binary keep mask M (keep probability 1 - p),
//      Pd = P * M / (1 - p), output = Pd @ V over the same bound; otherwise M = 1;
//   4. the query mask multiplies the output (Keras); the returned weights are not query-masked.
// The INT8 in-place KV route (forwardMaskedQuantised) runs the very same steps for a window of
// W >= 1 query rows; only step 2's kernel is the fused quantised decode and step 3 re-sums over the
// dequantized value cache, each query row reading its own window row from the float window.
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::forwardMasked(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, const Config& config,
    NDArray* queryMask, NDArray* valueMask,
    double dropout, bool training, graph::RandomGenerator& dropoutRng,
    NDArray* attentionScores, NDArray* attentionLogits,
    NDArray* dropoutMask, LaunchContext* context,
    NDArray* attentionBias) {
  forwardMaskedImpl(query, key, value, output, config, queryMask, valueMask, dropout, training, dropoutRng,
                    attentionScores, attentionLogits, dropoutMask, context, attentionBias, nullptr);
}

void FlashAttentionHelper::forwardMaskedQuantised(
    NDArray* query, const QuantisedKv& kv,
    NDArray* output, const Config& config,
    NDArray* queryMask, NDArray* valueMask,
    double dropout, bool training, graph::RandomGenerator& dropoutRng,
    NDArray* attentionScores, NDArray* attentionLogits,
    NDArray* dropoutMask, LaunchContext* context,
    NDArray* attentionBias) {
  REQUIRE_TRUE(kv.keyCache != nullptr && kv.valueCache != nullptr, 0,
               "FlashAttentionHelper::forwardMaskedQuantised: both INT8 caches are required");
  REQUIRE_TRUE(kv.keyCache->dataType() == DataType::INT8 && kv.valueCache->dataType() == DataType::INT8, 0,
               "FlashAttentionHelper::forwardMaskedQuantised: the key/value caches must be INT8, got %i and %i",
               static_cast<int>(kv.keyCache->dataType()), static_cast<int>(kv.valueCache->dataType()));
  // The cache bytes are INT8 codes, FP8 (E4M3 / E5M2) codes or packed INT4 nibbles; an unknown format is
  // rejected here instead of being decoded as INT8 by the fused read or the value dequantize below.
  ops::helpers::kvResolveFp8Format(kv.quantFormat, "FlashAttentionHelper::forwardMaskedQuantised");
  REQUIRE_TRUE((kv.keyScaleCache == nullptr) == (kv.valueScaleCache == nullptr), 0,
               "FlashAttentionHelper::forwardMaskedQuantised: the key and value scale caches must both be set "
               "(separate scales) or both be null (row-inline)");
  // The quantised caches are rank-4 BSHD; the query is the window of W >= 1 decode rows [batch, W, heads, headDim].
  REQUIRE_TRUE(query->rankOf() == 4, 0,
               "FlashAttentionHelper::forwardMaskedQuantised: the INT8 KV cache is rank-4 BSHD "
               "([batch, W, heads, headDim] query), got rank %i",
               query->rankOf());
  forwardMaskedImpl(query, kv.keyCache, kv.valueCache, output, config, queryMask, valueMask, dropout, training,
                    dropoutRng, attentionScores, attentionLogits, dropoutMask, context, attentionBias, &kv);
}

void FlashAttentionHelper::forwardMaskedImpl(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, const Config& config,
    NDArray* queryMask, NDArray* valueMask,
    double dropout, bool training, graph::RandomGenerator& dropoutRng,
    NDArray* attentionScores, NDArray* attentionLogits,
    NDArray* dropoutMask, LaunchContext* context,
    NDArray* attentionBias, const QuantisedKv* quantised) {
  const int rank = query->rankOf();
  REQUIRE_TRUE(rank == 3 || rank == 4, 0,
               "FlashAttentionHelper::forwardMasked: query rank must be 3 or 4, got %i", rank);
  REQUIRE_TRUE(key->rankOf() == rank && value->rankOf() == rank && output->rankOf() == rank, 0,
               "FlashAttentionHelper::forwardMasked: query, key, value and output must all be rank %i", rank);
  REQUIRE_TRUE(dropout >= 0.0 && dropout <= 1.0, 0,
               "FlashAttentionHelper::forwardMasked: the dropout (drop) probability must be in [0, 1], got %f",
               dropout);
  const bool hasWindow = config.currentKeyWindow != nullptr || config.currentValueWindow != nullptr
                         || config.currentKvPosition != nullptr;
  REQUIRE_TRUE(!hasWindow
                   || (config.currentKeyWindow != nullptr && config.currentValueWindow != nullptr
                       && config.currentKvPosition != nullptr && config.currentKeyWindow->rankOf() == rank
                       && config.currentValueWindow->rankOf() == rank),
               0, "FlashAttentionHelper::forwardMasked: an in-place KV call needs both current K/V windows (rank %i) "
                  "and cache_position",
               rank);
  const DataType qType = query->dataType();
  REQUIRE_TRUE(output->dataType() == qType, 0,
               "FlashAttentionHelper::forwardMasked: output dtype %i must equal the query dtype %i",
               static_cast<int>(output->dataType()), static_cast<int>(qType));
  const bool cudaBuild = sd::graph::dspIsCudaBuild();
  auto* workspace = AttentionWorkspace::getInstance();
  auto present = [](NDArray* a) { return a != nullptr && !a->isEmpty(); };
  // Every intermediate is a persistent workspace buffer (capture safety); the view objects in
  // `views` never own storage, so freeing them cannot race a kernel.
  std::vector<std::unique_ptr<NDArray>> views;
  auto own = [&](NDArray* view) -> NDArray* {
    views.emplace_back(view);
    return view;
  };
  auto inQueryType = [&](NDArray* src, const char* bufferKey) -> NDArray* {
    std::vector<LongType> shape(src->shapeOf(), src->shapeOf() + src->rankOf());
    if (shape.empty()) shape.push_back(1);
    NDArray* buf = workspace->getBuffer(bufferKey, shape, qType, context);
    buf->assign(src);
    return buf;
  };

  // 0. Rank 3 [batch, seq, features] is single-head attention: [batch, seq, 1, features] views of
  //    the inputs/outputs and [batch, 1, seqQ, seqKV] views of the auxiliary outputs, so rank 3
  //    and rank 4 run the very same kernels.
  NDArray* q4 = query;
  NDArray* k4 = key;
  NDArray* v4 = value;
  NDArray* out4 = output;
  Config config4 = config;
  if (rank == 3) {
    q4 = own(unitAxisView(query, 2));
    k4 = own(unitAxisView(key, 2));
    v4 = own(unitAxisView(value, 2));
    out4 = own(unitAxisView(output, 2));
    if (hasWindow) {
      config4.currentKeyWindow = own(unitAxisView(config.currentKeyWindow, 2));
      config4.currentValueWindow = own(unitAxisView(config.currentValueWindow, 2));
    }
  }
  const LongType batch = q4->sizeAt(0);
  const LongType seqQ = q4->sizeAt(1);
  const LongType numHeads = q4->sizeAt(2);
  const LongType seqKV = k4->sizeAt(1);
  const std::vector<LongType> auxShape = {batch, numHeads, seqQ, seqKV};
  const LongType auxLength = batch * numHeads * seqQ * seqKV;
  auto auxView = [&](NDArray* aux, const char* what) -> NDArray* {
    if (!present(aux)) return nullptr;
    REQUIRE_TRUE(aux->lengthOf() == auxLength, 0,
                 "FlashAttentionHelper::forwardMasked: %s has %lld elements, expected [batch, heads, seqQ, seqKV] = "
                 "%lld",
                 what, (long long)aux->lengthOf(), (long long)auxLength);
    if (aux->rankOf() == 3 && rank == 3) return own(unitAxisView(aux, 1));
    return aux;
  };
  NDArray* scores4 = auxView(attentionScores, "attentionScores");
  NDArray* logits4 = auxView(attentionLogits, "attentionLogits");
  NDArray* mask4 = auxView(dropoutMask, "dropoutMask");
  // Copy a [batch, heads, seqQ, seqKV] workspace result into a caller array of the same length
  // (a stride-aware, converting assign).
  auto writeTo = [&](NDArray* dst, NDArray* staged) {
    if (dst->isSameShape(staged)) {
      dst->assign(staged);
      return;
    }
    std::vector<LongType> dstShape(dst->shapeOf(), dst->shapeOf() + dst->rankOf());
    dst->assign(workspaceView(staged, dstShape, views));
  };

  // 1. Key mask -> additive exclusion bias on [batch, head, query, key]; a user bias (rank 2 =
  //    [query, key], rank 3 = [batch, query, key], ONNX [..., key, query] flipped first) is added
  //    to it, so the mask applies on top of the bias, before the causal exclusion and softmax.
  NDArray* bias = present(attentionBias) ? attentionBias : nullptr;
  if (present(valueMask)) {
    // The combined bias is built in the dtype the kernels read the user bias in
    // (attentionBiasKernelType: its own native float dtype, never narrowed to the query's); the
    // key-mask exclusion values 0 and -inf are exact in every float dtype, and execBroadcast adds
    // same-dtype operands, so the exclusion bias is built in that dtype too.
    const DataType biasKernelType = bias != nullptr ? attentionBiasKernelType(bias->dataType(), qType) : qType;
    NDArray* keyBias4 =
        keyMaskExclusionBias4D(valueMask, seqKV, biasKernelType, "masked_keyMaskBias", context, views);
    if (bias == nullptr) {
      bias = keyBias4;
    } else {
      std::unique_ptr<NDArray> swapped;
      NDArray* userBias = bias;
      const int br = userBias->rankOf();
      REQUIRE_TRUE(br <= 4, 0, "FlashAttentionHelper::forwardMasked: attention bias rank %i > 4", br);
      if (br >= 2 && seqQ != seqKV && userBias->sizeAt(br - 2) == seqKV && userBias->sizeAt(br - 1) == seqQ) {
        std::vector<LongType> perm(static_cast<size_t>(br));
        for (int i = 0; i < br; i++) perm[static_cast<size_t>(i)] = i;
        std::swap(perm[perm.size() - 2], perm[perm.size() - 1]);
        swapped.reset(userBias->permute(perm, false, false));
        userBias = swapped.get();
      }
      // forward4D reads only the leading seqKV key entries of a wider bias: combine exactly those.
      std::unique_ptr<NDArray> keyPrefix;
      if (br >= 1 && userBias->sizeAt(br - 1) > seqKV) {
        std::vector<LongType> sliceIdx;
        for (int d = 0; d < br - 1; d++) {
          sliceIdx.push_back(0);
          sliceIdx.push_back(userBias->sizeAt(d));
        }
        sliceIdx.push_back(0);
        sliceIdx.push_back(seqKV);
        keyPrefix.reset((*userBias)(sliceIdx, true));
        userBias = keyPrefix.get();
      }
      // A persistent contiguous copy (workspaceView needs one) in the kernel bias dtype.
      std::vector<LongType> userShape(userBias->shapeOf(), userBias->shapeOf() + userBias->rankOf());
      if (userShape.empty()) userShape.push_back(1);
      NDArray* userBiasQ = workspace->getBuffer("masked_userBias", userShape, biasKernelType, context);
      userBiasQ->assign(userBias);
      std::vector<LongType> s4 = {1, 1, 1, 1};
      if (br == 4) {
        s4 = {userBias->sizeAt(0), userBias->sizeAt(1), userBias->sizeAt(2), userBias->sizeAt(3)};
      } else if (br == 3) {
        s4 = {userBias->sizeAt(0), 1, userBias->sizeAt(1), userBias->sizeAt(2)};
      } else if (br == 2) {
        s4 = {1, 1, userBias->sizeAt(0), userBias->sizeAt(1)};
      } else if (br == 1) {
        s4 = {1, 1, 1, userBias->sizeAt(0)};
      }
      NDArray* userBias4 = workspaceView(userBiasQ, s4, views);
      std::vector<LongType> combinedShape(4);
      for (int d = 0; d < 4; d++) {
        const LongType a = userBias4->sizeAt(d);
        const LongType b = keyBias4->sizeAt(d);
        REQUIRE_TRUE(a == b || a == 1 || b == 1, 0,
                     "FlashAttentionHelper::forwardMasked: attention bias dim %i (%lld) does not broadcast with the "
                     "value mask (%lld)",
                     d, (long long)a, (long long)b);
        combinedShape[static_cast<size_t>(d)] = a > b ? a : b;
      }
      NDArray* combined = workspace->getBuffer("masked_combinedBias", combinedShape, biasKernelType, context);
      userBias4->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), keyBias4, combined, false);
      bias = combined;
    }
  }

  // 1b. INT8 caches: the fused quantised decode reads the bias through its strides as
  //     [batch|1, heads|1, 1, key] in its own native float dtype. A user bias without a key mask has
  //     not been through step 1, so the ONNX [..., key, query] form is flipped here by a permuted view
  //     (no copy), and a bias of any other dtype is converted (attentionBiasKernelType) into a
  //     persistent workspace buffer.
  std::unique_ptr<NDArray> quantBiasFlip;
  if (quantised != nullptr && bias != nullptr && bias == attentionBias) {
    const int br = bias->rankOf();
    if (br >= 2 && seqQ != seqKV && bias->sizeAt(br - 2) == seqKV && bias->sizeAt(br - 1) == seqQ) {
      std::vector<LongType> perm(static_cast<size_t>(br));
      for (int i = 0; i < br; i++) perm[static_cast<size_t>(i)] = i;
      std::swap(perm[perm.size() - 2], perm[perm.size() - 1]);
      quantBiasFlip.reset(bias->permute(perm, false, false));
      bias = quantBiasFlip.get();
    }
    const DataType quantBiasType = attentionBiasKernelType(bias->dataType(), qType);
    if (bias->dataType() != quantBiasType) {
      std::vector<LongType> shape(bias->shapeOf(), bias->shapeOf() + bias->rankOf());
      if (shape.empty()) shape.push_back(1);
      NDArray* buf = workspace->getBuffer("masked_quantBias", shape, quantBiasType, context);
      buf->assign(bias);
      bias = buf;
    }
  }

  // 2. Attention through the shared 4D kernels. With training dropout the undropped weights land
  //    in a workspace buffer; the caller's scores receive the dropped weights in step 3.
  const bool applyDropout = training && dropout > 0.0;
  NDArray* kernelScores = scores4;
  if (applyDropout) kernelScores = workspace->getBuffer("masked_undropped", auxShape, qType, context);
  if (quantised == nullptr) {
    Config innerConfig = config4;
    innerConfig.outputGate = nullptr;
    forward4D(q4, k4, v4, out4, innerConfig, nullptr, kernelScores, logits4, context, bias);
  } else {
    // The fused quantised decode: logits = scale * Q dequant(K)^T + bias (a masked key's -inf
    // bias weighs exactly 0, a fully masked row gives zero weights and a zero output), bounded to
    // the written prefix by the current window and, when config.isCausal, to each query row's own position
    // (a verify window never attends its later rows), writing the output, the weights and the logits.
    // The scale follows forward4D's rule: config.scale, else 1/sqrt(headDim) in double.
    const double quantScale = config.scale > 0.0
        ? config.scale
        : 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(q4->sizeAt(3)));
#if !(NOT_EXCLUDED(OP_kv_cache_quantize) || NOT_EXCLUDED(OP_kv_cache_dequantize) || \
      NOT_EXCLUDED(OP_dot_product_attention_v2))
    THROW_EXCEPTION("FlashAttentionHelper::forwardMaskedQuantised: the INT8 KV cache helpers are excluded from this build");
#elif defined(__CUDACC__) || defined(SD_CUDA)
    fusedGQADecodeQuantisedCuda(q4, quantised->keyCache, quantised->keyScaleCache, quantised->valueCache,
                                quantised->valueScaleCache, out4, quantScale, context, bias,
                                config4.currentKeyWindow, config4.currentValueWindow, config.currentKvPosition,
                                kernelScores, logits4, quantised->quantFormat, config.isCausal, config.windowSize,
                                config.sparseBlockIndices, config.sparseBlockSize, config.currentKvPositionBatchStride);
#else
    // Host execution; a non-host device build (Vulkan) syncs the host copies first.
    const std::vector<NDArray*> writes = {out4, kernelScores, logits4};
    const std::vector<NDArray*> reads = {q4, quantised->keyCache, quantised->keyScaleCache, quantised->valueCache,
                                         quantised->valueScaleCache, bias, config4.currentKeyWindow,
                                         config4.currentValueWindow};
    NDArray::preparePrimaryUse(writes, reads);
    ops::helpers::fusedGQADecodeQuantisedCpu(q4, quantised->keyCache, quantised->keyScaleCache,
                                             quantised->valueCache, quantised->valueScaleCache, out4, quantScale,
                                             bias, context, config4.currentKeyWindow, config4.currentValueWindow,
                                             config.currentKvPosition, kernelScores, logits4,
                                             quantised->quantFormat, config.isCausal, config.windowSize,
                                             config.sparseBlockIndices, config.sparseBlockSize,
                                             config.currentKvPositionBatchStride);
    NDArray::registerPrimaryUse(writes, reads);
#endif
  }

  // 3. Inverted dropout on the weights: keep probability 1 - p, kept weights scaled by 1 / (1 - p)
  //    (an excluded weight is 0 and stays 0), then the output re-summed from the dropped weights
  //    over exactly the forward's bound. The dropout helper fully writes a binary mask and an
  //    UNSCALED output (helpers/dropout.h contract) into these separate workspace buffers. Seed 0
  //    draws the stream of the context generator's node state (read on the device under CUDA, so a
  //    captured launch does not freeze the mask) and then advances the generator by one step per
  //    draw (auxLength), which is what the Vulkan recorder's random-state binding replays.
  if (applyDropout) {
    NDArray* dropped = workspace->getBuffer("masked_dropped", auxShape, qType, context);
    NDArray* keepMask = workspace->getBuffer("masked_keepMask", auxShape, qType, context);
    const ops::helpers::DropoutNoiseShape noNoiseShape = {};
    ops::helpers::dropOutFunctor(context, kernelScores, dropped, keepMask, noNoiseShape, 0, dropoutRng,
                                 1.0 - dropout);
    dropped->applyScalar(scalar::Multiply, keptWeightScale(dropout), dropped);

    NDArray* v = nullptr;
    if (quantised == nullptr) {
      v = v4->dataType() == qType ? v4 : inQueryType(v4, "masked_valueCast");
    } else {
      // INT8 / FP8 / INT4 value cache -> query dtype through the kv_cache_dequantize helper in the cache's own
      // format (separate FLOAT32 scales or row-inline rows, kvQuantizedRowWidth wide), so the re-sum reads the same
      // dequantized rows the fused kernel used; each query row's own window row comes from curV as in the kernel.
      // The dequantized row length is the OUTPUT's head dim: an INT4 row (ceil(headDim / 2) bytes) does not
      // determine it, and the value cache has the key cache's head dim, which is the output's.
      const LongType valueDim = out4->sizeAt(3);
      const std::vector<LongType> valueShape = {v4->sizeAt(0), v4->sizeAt(1), v4->sizeAt(2), valueDim};
      v = workspace->getBuffer("masked_quantValue", valueShape, qType, context);
#if !(NOT_EXCLUDED(OP_kv_cache_quantize) || NOT_EXCLUDED(OP_kv_cache_dequantize) || \
      NOT_EXCLUDED(OP_dot_product_attention_v2))
      THROW_EXCEPTION("FlashAttentionHelper::forwardMaskedQuantised: the INT8 KV cache helpers are excluded from this build");
#elif defined(__CUDACC__) || defined(SD_CUDA)
      ops::helpers::kvCacheDequantize(quantised->valueCache, quantised->valueScaleCache, v,
                                      quantised->quantFormat, context);
#else
      NDArray::preparePrimaryUse({v}, {quantised->valueCache, quantised->valueScaleCache});
      ops::helpers::kvCacheDequantize(quantised->valueCache, quantised->valueScaleCache, v,
                                      quantised->quantFormat, context);
      NDArray::registerPrimaryUse({v}, {quantised->valueCache, quantised->valueScaleCache});
#endif
    }
    NDArray* curV = nullptr;
    const void* position = nullptr;
    if (hasWindow) {
      curV = config4.currentValueWindow->dataType() == qType
          ? config4.currentValueWindow : inQueryType(config4.currentValueWindow, "masked_curVCast");
      position = config.currentKvPosition;
    }
    // The fused quantised decode and the float kernels share one bound: the written prefix, capped at each query
    // row's own position when config.isCausal. The quantised route reads only a query row's OWN window row from the
    // float window (ownRowOnly): every other row, window rows included, is the dequantized cache row the fused kernel
    // read, so the dropout re-sum weighs the very rows the undropped weights were computed over.
    const bool boundCausal = config.isCausal;
    const bool ownRowOnly = quantised != nullptr;
    if (cudaBuild) {
      boundedWeightedValueSumCuda(dropped, v, out4, boundCausal, context, curV, position, ownRowOnly,
                                  config.currentKvPositionBatchStride);
    } else {
      std::vector<NDArray*> reads = {dropped, v};
      if (curV != nullptr) reads.push_back(curV);
      NDArray::preparePrimaryUse({out4}, reads);
      BUILD_SINGLE_SELECTOR(qType, cpuBoundedWeightedValueSum4D_,
                            (dropped, v, out4, boundCausal, curV, position, ownRowOnly,
                             config.currentKvPositionBatchStride), SD_FLOAT_TYPES);
      NDArray::registerPrimaryUse({out4}, reads);
    }
    if (scores4 != nullptr) writeTo(scores4, dropped);
    if (mask4 != nullptr) writeTo(mask4, keepMask);
  } else if (mask4 != nullptr) {
    // Inference (or p == 0): every weight is kept, so the keep mask is the identity.
    double one = 1.0;
    mask4->assign(one);
  }

  // 4. Query mask, as Keras applies it: output *= mask over the queries, after the dropout re-sum.
  //    The returned weights stay unmasked, so a masked query's row reads zero while the weights it
  //    attended with stay visible. Accepted: [batch, seqQ], [seqQ] or a scalar, with extra unit
  //    dims outside them.
  if (present(queryMask)) {
    NDArray* qm = inQueryType(queryMask, "masked_queryMask");
    std::vector<LongType> s(qm->shapeOf(), qm->shapeOf() + qm->rankOf());
    while (s.size() > 2 && s.back() == 1) s.pop_back();
    while (s.size() > 2 && s.front() == 1) s.erase(s.begin());
    REQUIRE_TRUE(s.size() <= 2, 0,
                 "FlashAttentionHelper::forwardMasked: the query mask (rank %i) must be [batch, seqQ], [seqQ] or a "
                 "scalar",
                 queryMask->rankOf());
    // out4 is [batch, seqQ, heads, dim]: the mask broadcasts over the heads and the features.
    std::vector<LongType> qShape4 = {1, 1, 1, 1};
    if (s.size() == 2) {
      qShape4 = {s[0], s[1], 1, 1};
    } else if (s.size() == 1) {
      qShape4 = {1, s[0], 1, 1};
    }
    REQUIRE_TRUE((qShape4[0] == 1 || qShape4[0] == batch) && (qShape4[1] == 1 || qShape4[1] == seqQ), 0,
                 "FlashAttentionHelper::forwardMasked: the query mask [%lld, %lld] does not broadcast to [batch %lld, "
                 "seqQ %lld]",
                 (long long)qShape4[0], (long long)qShape4[1], (long long)batch, (long long)seqQ);
    NDArray* qmView = workspaceView(qm, qShape4, views);
    out4->applyTrueBroadcast(sd::BroadcastOpsTuple::Multiply(), qmView, out4, false);
  }
  if (config.outputGate != nullptr) {
    applyOutputGate(out4, config.outputGate, context);
  }
}

//////////////////////////////////////////////////////////////////////////////
// 3D Forward Implementation - [batch, seq, dim]
// OPTIMIZED: Uses workspace buffers, minimal allocations
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::forward3D(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, const Config& config,
    NDArray* softmaxLse, NDArray* attentionScores,
    NDArray* attentionLogits, LaunchContext* context,
    NDArray* attentionBias) {

  // The one routing authority (helpers/AttentionForwardRoute.h), which the whole-tensor attention composition reads
  // too: every branch below is taken by it.
  const kernelspec::AttentionForwardRoute route = kernelspec::attentionForwardRoute(
      query->rankOf(),
      config.currentKeyWindow != nullptr || config.currentValueWindow != nullptr || config.currentKvPosition != nullptr,
      sd::graph::dspIsCudaBuild());

  // An in-place KV cache call (current window + cache_position) is single-head BSHD attention:
  // run it through forward4D on [batch, seq, 1, dim] views so the written-prefix/causal/window
  // contract is applied by the same kernels as rank 4. The rank-3 scores/logits
  // [batch, seqQ, seqKV] are the [batch, 1, seqQ, seqKV] head view; a rank-3 bias already reads
  // as [batch, query, key] there.
  if (route == kernelspec::AttentionForwardRoute::FORWARD4D) {
    REQUIRE_TRUE(config.currentKeyWindow != nullptr && config.currentValueWindow != nullptr
                     && config.currentKvPosition != nullptr
                     && config.currentKeyWindow->rankOf() == 3 && config.currentValueWindow->rankOf() == 3,
                 0, "FlashAttentionHelper::forward3D: an in-place KV call needs rank-3 current K/V windows "
                    "and cache_position");
    std::unique_ptr<NDArray> q4(unitAxisView(query, 2));
    std::unique_ptr<NDArray> k4(unitAxisView(key, 2));
    std::unique_ptr<NDArray> v4(unitAxisView(value, 2));
    std::unique_ptr<NDArray> out4(unitAxisView(output, 2));
    std::unique_ptr<NDArray> curK4(unitAxisView(config.currentKeyWindow, 2));
    std::unique_ptr<NDArray> curV4(unitAxisView(config.currentValueWindow, 2));
    auto auxView = [](NDArray* aux) -> NDArray* {
      if (aux == nullptr || aux->isEmpty()) return nullptr;
      return aux->rankOf() == 3 ? unitAxisView(aux, 1) : nullptr;
    };
    std::unique_ptr<NDArray> scores4(auxView(attentionScores));
    std::unique_ptr<NDArray> logits4(auxView(attentionLogits));
    REQUIRE_TRUE((attentionScores == nullptr || attentionScores->isEmpty() || scores4 != nullptr)
                     && (attentionLogits == nullptr || attentionLogits->isEmpty() || logits4 != nullptr),
                 0, "FlashAttentionHelper::forward3D: in-place KV scores/logits must be rank 3 [batch, seqQ, seqKV]");
    Config config4 = config;
    config4.currentKeyWindow = curK4.get();
    config4.currentValueWindow = curV4.get();
    forward4D(q4.get(), k4.get(), v4.get(), out4.get(), config4, softmaxLse, scores4.get(), logits4.get(),
              context, attentionBias);
    return;
  }

  auto batch = query->sizeAt(0);
  auto seqLenQ = query->sizeAt(1);
  auto dim = query->sizeAt(2);
  auto seqLenKV = key->sizeAt(1);

  // Compute scale in double to avoid float32 truncation of 1/sqrt(dim).
  // This is critical for DOUBLE inputs: 1/sqrt(3) in float32 loses ~1e-8 relative error.
  // The kernel receives scale as double and applies it as static_cast<T>(scale) inside.
  double scale = config.scale > 0.0 ? config.scale : 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(dim));

  if (route == kernelspec::AttentionForwardRoute::FORWARD3D_DEVICE) {
    // Use fused CUDA kernel - now supports attention bias!
    // cuBLAS matmuls are only faster when we need intermediate score results
    // BFLOAT16 is admitted alongside HALF, matching forward4D's floatQuery gate
    // (FlashAttentionHelper.cpp forward4D): fusedAttention3DLauncher is
    // instantiated for every SD_FLOAT_TYPES query x bias pair (BUILD_DOUBLE_TEMPLATE in
    // FlashAttentionHelper.cu), and fusedAttention3DKernel reads
    // FlashNormalizeBeforePv<T>::value generically (FlashAttentionHelper.cu:380) -- BF16 gets
    // the same online-normalize default as FLOAT32/DOUBLE, so there is no numeric gap, only a
    // missing admission here that was previously sending BF16 to the slower cuBLAS + fused
    // softmax fallback below.
    bool supportedType = (query->dataType() == DataType::FLOAT32 ||
                          query->dataType() == DataType::DOUBLE ||
                          query->dataType() == DataType::HALF ||
                          query->dataType() == DataType::BFLOAT16);
    bool needScores = (attentionScores != nullptr && !attentionScores->isEmpty());
    bool needLogits = (attentionLogits != nullptr && !attentionLogits->isEmpty());

    if (supportedType && !needScores && !needLogits) {
      const LongType valueDim = value->sizeAt(2);
      const DataType qType = query->dataType();
      // Route long/low-precision rank-3 prefill/encoder attention through the Q-tiled
      // FlashAttention-2 / Tensor Core prefill kernels via zero-copy [B, S, 1, D] views
      // instead of fusedAttention3DKernel (single-query 512-thread blocks with uncoalesced K loads).
      const bool direct3dPrefill =
          seqLenQ >= 32 && dim > 0 && dim <= 256 && valueDim > 0 && valueDim <= 256 &&
          batch > 0 && batch <= 65535 && seqLenKV > 0 &&
          qType != DataType::DOUBLE &&
          key->dataType() == qType && value->dataType() == qType && output->dataType() == qType &&
          (seqLenKV > 256 || qType == DataType::HALF || qType == DataType::BFLOAT16) &&
          (attentionBias == nullptr || attentionBias->isEmpty()) &&
          shape::strideDescendingCAscendingF(query->shapeInfo()) &&
          shape::strideDescendingCAscendingF(key->shapeInfo()) &&
          shape::strideDescendingCAscendingF(value->shapeInfo()) &&
          shape::strideDescendingCAscendingF(output->shapeInfo());
      if (direct3dPrefill) {
        NDArray* q4 = unitAxisView(query, 2);
        NDArray* k4 = unitAxisView(key, 2);
        NDArray* v4 = unitAxisView(value, 2);
        NDArray* out4 = unitAxisView(output, 2);
        fusedGQADecodeCuda(q4, k4, v4, out4, scale, config.isCausal, context, nullptr,
                           nullptr, nullptr, nullptr, config.windowSize);
        delete out4;
        delete v4;
        delete k4;
        delete q4;
        if (softmaxLse != nullptr) {
          softmaxLse->nullify();
        }
        return;
      }
      // Use fast fused kernel - handles attention bias internally
      fusedAttentionCuda(query, key, value, output, scale, config.isCausal, context, attentionBias,
                          config.windowSize);
      if (softmaxLse != nullptr) {
        softmaxLse->nullify();
      }
      return;
    }
    // Fall through to cuBLAS path when scores are needed
  }

  // Get workspace for scores buffer - REUSED across calls
  auto workspace = AttentionWorkspace::getInstance();
  std::vector<LongType> scoresShape = {batch, seqLenQ, seqLenKV};

  // Determine which array to use for computation
  NDArray* logitsBuffer = nullptr;
  NDArray* workBuffer = nullptr;

  if (attentionLogits != nullptr && !attentionLogits->isEmpty()) {
    logitsBuffer = attentionLogits;
  }

  // The caller's scores array is the Q@K^T matmul destination only when it is PROVEN to be a
  // gap-free c-ordered [batch, seqQ, seqKV] buffer of the query type (never ews()): MmulHelper
  // writes a non-contiguous destination into a private temporary, which would leave the
  // caller's scores unwritten. Any other layout/dtype runs in the reusable workspace buffer and
  // is copied out with a stride-aware assign after the softmax.
  const bool wantScores = attentionScores != nullptr && !attentionScores->isEmpty();
  const bool scoresDirect = wantScores && attentionScores->ordering() == 'c'
      && shape::strideDescendingCAscendingF(attentionScores->shapeInfo())
      && attentionScores->dataType() == query->dataType()
      && attentionScores->rankOf() == 3 && attentionScores->sizeAt(0) == batch
      && attentionScores->sizeAt(1) == seqLenQ && attentionScores->sizeAt(2) == seqLenKV;
  if (scoresDirect) {
    workBuffer = attentionScores;
  } else {
    // Get reusable buffer from workspace - NO ALLOCATION if shape matches previous call
    workBuffer = workspace->getBuffer("forward3d_scores", scoresShape, query->dataType(), context);
  }

  // Batched matmul: Q @ K^T with scale -> [batch, seqQ, seqKV]
  MmulHelper::matmul(query, key, workBuffer, false, true, scale, 0.0);

  if (attentionBias != nullptr && !attentionBias->isEmpty()) {
    NDArray* biasForAdd = attentionBias;
    std::unique_ptr<NDArray> biasPermutedOwner;
    std::unique_ptr<NDArray> biasReshapedOwner;

    // Some ONNX exports provide additive attention bias as [..., seqKV, seqQ]
    // (source,target) instead of [..., seqQ, seqKV]. Normalize by swapping the
    // trailing dimensions when needed.
    if (seqLenQ != seqLenKV &&
        biasForAdd->rankOf() >= 2 &&
        biasForAdd->sizeAt(biasForAdd->rankOf() - 2) == seqLenKV &&
        biasForAdd->sizeAt(biasForAdd->rankOf() - 1) == seqLenQ) {
      std::vector<LongType> perm(static_cast<size_t>(biasForAdd->rankOf()));
      for (int i = 0; i < biasForAdd->rankOf(); i++) perm[static_cast<size_t>(i)] = i;
      std::swap(perm[perm.size() - 2], perm[perm.size() - 1]);
      biasPermutedOwner.reset(biasForAdd->permute(perm, false, false));
      biasForAdd = biasPermutedOwner.get();
    }

    // Common ONNX case for 3D attention bias: [batch,1,seqQ,seqKV] -> [batch,seqQ,seqKV]
    // MUST be a no-copy VIEW: this helper's kernels are captured into CUDA graphs and
    // replayed without re-running this host code. A reshape COPY freezes the bias at
    // capture-time content in a buffer that is freed after this call — replays keep
    // reading it while per-step mask updates land in the original buffer, silently
    // diverging decode from the first replayed step.
    if (biasForAdd->rankOf() == 4 && biasForAdd->sizeAt(1) == 1) {
      std::vector<LongType> biasShape3d = {biasForAdd->sizeAt(0), biasForAdd->sizeAt(2), biasForAdd->sizeAt(3)};
      biasReshapedOwner.reset(biasForAdd->reshape('c', biasShape3d, false));
      biasForAdd = biasReshapedOwner.get();
    }

    // A cache-sized key axis (wider than seqKV) is read through its leading seqKV entries, as
    // every other route does; the broadcast below needs the exact key extent. A sub-array VIEW
    // (no copy), for the capture-safety reason above.
    std::unique_ptr<NDArray> biasKeyPrefixOwner;
    const int addRank = biasForAdd->rankOf();
    if (addRank >= 1 && biasForAdd->sizeAt(addRank - 1) > seqLenKV) {
      std::vector<LongType> keyPrefix;
      for (int d = 0; d < addRank - 1; d++) {
        keyPrefix.push_back(0);
        keyPrefix.push_back(biasForAdd->sizeAt(d));
      }
      keyPrefix.push_back(0);
      keyPrefix.push_back(seqLenKV);
      biasKeyPrefixOwner.reset((*biasForAdd)(keyPrefix, true));
      biasForAdd = biasKeyPrefixOwner.get();
    }

    // This fallback's logits live in the query storage dtype (MmulHelper's output) and
    // execBroadcast adds same-dtype operands only, so a bias of another dtype is added in the query
    // dtype here (the fused kernel above reads it in its own dtype), through a persistent workspace
    // copy whose device assign replays with the graph (capture safety, as above).
    if (biasForAdd->dataType() != workBuffer->dataType()) {
      std::vector<LongType> biasShape(biasForAdd->shapeOf(), biasForAdd->shapeOf() + biasForAdd->rankOf());
      NDArray* biasCast = workspace->getBuffer("forward3d_biasAddCast", biasShape, workBuffer->dataType(), context);
      biasCast->assign(biasForAdd);
      biasForAdd = biasCast;
    }

    workBuffer->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), biasForAdd, workBuffer, false);
  }

  // Both row-softmax kernels address every array through its own strides, so the caller's
  // logits are written in place when they share the scores' shape and type; otherwise they are
  // staged in the workspace and assigned (a converting, stride-aware copy).
  const bool stageLogits = logitsBuffer != nullptr
      && (logitsBuffer->dataType() != workBuffer->dataType() || !logitsBuffer->isSameShape(workBuffer));
  NDArray* rowLogits = stageLogits
      ? workspace->getBuffer("forward3d_logits", scoresShape, workBuffer->dataType(), context)
      : logitsBuffer;
  if (route == kernelspec::AttentionForwardRoute::FORWARD3D_DEVICE) {
    // Fused causal mask + softmax (single kernel instead of mask + softmax)
    fusedCausalMaskSoftmaxCuda(workBuffer, workBuffer, rowLogits, config.isCausal, context,
                                config.windowSize);
  } else {
    // FORWARD3D_HOST_WORKSPACE. Host: causal exclusion (-inf, never a finite -1e9), masked logits and the row softmax in
    // one pass with the CUDA kernels' semantics - a fully excluded row gives zero scores.
    BUILD_SINGLE_SELECTOR(workBuffer->dataType(), cpuMaskedRowSoftmax_,
                          (workBuffer, rowLogits, config.isCausal, nullptr, nullptr,
                           config.windowSize), SD_FLOAT_TYPES);
  }
  if (stageLogits) logitsBuffer->assign(rowLogits);
  if (wantScores && !scoresDirect) attentionScores->assign(workBuffer);

  // Batched matmul: scores @ V -> [batch, seqQ, dim]
  // IMPORTANT: Do NOT write directly to `output`. When the DSP allocator produces
  // a non-contiguous output buffer (e.g. a 1D oversized buffer reshaped in-place),
  // MmulHelper detects the non-contiguous stride layout and silently allocates a
  // fresh temporary array for the result, leaving the actual `output` buffer all-zeros.
  // Use a workspace buffer for the matmul and then assign back to guarantee that the
  // result always lands in the real output buffer regardless of its stride layout.
  // (Same fix pattern as onnx_multi_head_attention.cpp lines 360-383.)
  // The output's feature axis is V's (its width is independent of Q/K's `dim`).
  std::vector<LongType> outShape3d = {batch, seqLenQ, value->sizeAt(2)};
  NDArray* outBuffer3d = workspace->getBuffer("forward3d_out", outShape3d, query->dataType(), context);
  MmulHelper::matmul(workBuffer, value, outBuffer3d, false, false, 1.0, 0.0);
  output->assign(outBuffer3d);

  if (softmaxLse != nullptr) {
    softmaxLse->nullify();
  }
}

//////////////////////////////////////////////////////////////////////////////
// 4D Forward Implementation - [batch, seq, numHeads, headDim]
// OPTIMIZED: Uses workspace buffers, minimizes permute/reshape
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::forward4D(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, const Config& config,
    NDArray* softmaxLse, NDArray* attentionScores,
    NDArray* attentionLogits, LaunchContext* context,
    NDArray* attentionBias) {

  auto batch = query->sizeAt(0);
  auto seqLenQ = query->sizeAt(1);
  auto numHeads = query->sizeAt(2);
  auto headDim = query->sizeAt(3);
  auto seqLenKV = key->sizeAt(1);
  auto numKvHeads = key->sizeAt(2);
  const auto valueDim = value->sizeAt(3);

  // Use double for scale computation — critical for DOUBLE inputs.
  double scale = config.scale > 0.0 ? config.scale : 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(headDim));
  bool validGqaLayout = numKvHeads > 0 && numHeads % numKvHeads == 0;
  REQUIRE_TRUE(validGqaLayout && key->sizeAt(0) == batch && key->sizeAt(3) == headDim &&
                   value->sizeAt(0) == batch && value->sizeAt(1) == seqLenKV && value->sizeAt(2) == numKvHeads &&
                   output->sizeAt(0) == batch && output->sizeAt(1) == seqLenQ &&
                   output->sizeAt(2) == numHeads && output->sizeAt(3) == valueDim,
               0, "FlashAttentionHelper::forward4D: Q/K feature extents must match; V/output share their own extent");
  int headsPerKvHead = validGqaLayout
      ? static_cast<int>(numHeads / numKvHeads)
      : 0;

  auto workspace = AttentionWorkspace::getInstance();
  const DataType qType = query->dataType();
  const bool cudaBuild = sd::graph::dspIsCudaBuild();

  bool outputGateAppliedInKernel = false;
  struct OutputGateFallbackGuard {
    NDArray* out;
    NDArray* gate;
    LaunchContext* ctx;
    bool* applied;
    ~OutputGateFallbackGuard() {
      if (gate != nullptr && !(*applied)) {
        FlashAttentionHelper::applyOutputGate(out, gate, ctx);
      }
    }
  } outputGateFallbackGuard{output, config.outputGate, context, &outputGateAppliedInKernel};
  const bool floatQuery = qType == DataType::FLOAT32 || qType == DataType::DOUBLE
                          || qType == DataType::HALF || qType == DataType::BFLOAT16;
  const bool needScores = attentionScores != nullptr && !attentionScores->isEmpty();
  const bool needLogits = attentionLogits != nullptr && !attentionLogits->isEmpty();
  const bool directKernelTypes =
      output->dataType() == qType && key->dataType() == qType && value->dataType() == qType;

  // Query-dtype copies for the direct kernels, which are templated on the query dtype. On CUDA
  // they live in the persistent AttentionWorkspace (CAPTURE SAFETY: a replayed graph keeps
  // reading/writing the address captured here, so a call-local temporary would be freed under
  // it); host copies are call-local because the host path runs eagerly.
  std::vector<std::unique_ptr<NDArray>> hostOwned;
  auto inQueryType = [&](NDArray* arr, const char* workspaceKey) -> NDArray* {
    if (arr == nullptr || arr->dataType() == qType) return arr;
    if (cudaBuild) {
      std::vector<LongType> shape(arr->shapeOf(), arr->shapeOf() + arr->rankOf());
      NDArray* buf = workspace->getBuffer(workspaceKey, shape, qType, context);
      buf->assign(arr);
      return buf;
    }
    hostOwned.emplace_back(arr->cast(qType));
    return hostOwned.back().get();
  };
  // A bias in the dtype the direct kernels read it (attentionBiasKernelType): a native float bias
  // as it is, any other bias converted once (same workspace/host-copy rule as inQueryType).
  auto inBiasKernelType = [&](NDArray* arr, const char* workspaceKey) -> NDArray* {
    if (arr == nullptr) return arr;
    const DataType target = attentionBiasKernelType(arr->dataType(), qType);
    if (arr->dataType() == target) return arr;
    if (cudaBuild) {
      std::vector<LongType> shape(arr->shapeOf(), arr->shapeOf() + arr->rankOf());
      NDArray* buf = workspace->getBuffer(workspaceKey, shape, target, context);
      buf->assign(arr);
      return buf;
    }
    hostOwned.emplace_back(arr->cast(target));
    return hostOwned.back().get();
  };
  auto stagingBuffer = [&](const char* workspaceKey, std::vector<LongType> shape) -> NDArray* {
    if (cudaBuild) return workspace->getBuffer(workspaceKey, shape, qType, context);
    hostOwned.emplace_back(new NDArray('c', shape, qType, context));
    return hostOwned.back().get();
  };
  // Copy a staged result into the caller's array (a no-op when the kernel wrote it directly).
  // Like the workspace fallback, an auxiliary array of a different element count is left alone.
  auto writeBack = [](NDArray* dst, NDArray* staged) {
    if (dst == nullptr || staged == nullptr || dst == staged) return;
    if (dst->lengthOf() != staged->lengthOf()) return;
    if (dst->isSameShape(staged)) {
      dst->assign(staged);
      return;
    }
    std::vector<LongType> dstShape(dst->shapeOf(), dst->shapeOf() + dst->rankOf());
    std::unique_ptr<NDArray> stagedView(staged->reshape('c', dstShape, false));
    dst->assign(stagedView.get());
  };

  // Additive bias, normalized once for every direct kernel (CUDA decode / with-scores and the
  // host row kernel): the ONNX [..., seqKV, seqQ] ordering is flipped to [..., seqQ, seqKV]
  // through a permuted view (as the workspace fallback does), and the kernels read it through
  // the broadcast-safe [batch, head, query, key] mapping of fusedGQADecodeCuda (rank 0-4, size-1
  // dims at stride 0, the leading seqKV key entries). directBiasReadable says whether that
  // mapping covers this bias; directBiasInKernelType() hands it over in the dtype the kernels read
  // (its own native float dtype, else converted to the accumulator dtype) on first use.
  NDArray* normBias = (attentionBias != nullptr && !attentionBias->isEmpty()) ? attentionBias : nullptr;
  std::unique_ptr<NDArray> normBiasPermuted;
  if (normBias != nullptr && seqLenQ != seqLenKV && normBias->rankOf() >= 2
      && normBias->sizeAt(normBias->rankOf() - 2) == seqLenKV
      && normBias->sizeAt(normBias->rankOf() - 1) == seqLenQ) {
    std::vector<LongType> perm(static_cast<size_t>(normBias->rankOf()));
    for (int i = 0; i < normBias->rankOf(); i++) perm[static_cast<size_t>(i)] = i;
    std::swap(perm[perm.size() - 2], perm[perm.size() - 1]);
    normBiasPermuted.reset(normBias->permute(perm, false, false));
    normBias = normBiasPermuted.get();
  }
  bool directBiasReadable = true;
  if (normBias != nullptr) {
    const int biasRank = normBias->rankOf();
    auto fits = [](LongType size, LongType full) { return size == 1 || size == full; };
    const LongType keyDim = biasRank >= 1 ? normBias->sizeAt(biasRank - 1) : 1;
    const bool keyFits = keyDim == 1 || keyDim >= seqLenKV;
    if (biasRank == 4) {
      directBiasReadable = fits(normBias->sizeAt(0), batch) && fits(normBias->sizeAt(1), numHeads)
                           && fits(normBias->sizeAt(2), seqLenQ) && keyFits;
    } else if (biasRank == 3) {
      directBiasReadable = fits(normBias->sizeAt(0), batch) && fits(normBias->sizeAt(1), seqLenQ) && keyFits;
    } else if (biasRank == 2) {
      directBiasReadable = fits(normBias->sizeAt(0), seqLenQ) && keyFits;
    } else if (biasRank == 1) {
      directBiasReadable = keyFits;
    } else {
      directBiasReadable = normBias->lengthOf() == 1;
    }
  }
  NDArray* directBias = nullptr;
  bool directBiasCast = false;
  auto directBiasInKernelType = [&]() -> NDArray* {
    if (!directBiasCast) {
      directBias = inBiasKernelType(normBias, "forward4d_directBiasCast");
      directBiasCast = true;
    }
    return directBias;
  };

  // The bias as the broadcast routes (the CUDA fused no-GQA path and the workspace fallback)
  // consume it: normBias read through its leading seqKV key entries (a cache-sized key axis
  // cannot broadcast against [.., seqKV]) and, for rank 3 [b|1, seqQ|1, key], with the unit
  // heads axis inserted so the trailing-aligned broadcast never reads its batch axis as heads
  // (a [batch, 1, seqKV] bias would otherwise land on the heads). A bias needing either is
  // materialized once into the persistent "forward4d_biasRead" buffer in the dtype the kernels
  // read it (attentionBiasKernelType: its own native float dtype, never narrowed to the query's)
  // (CAPTURE SAFETY: never a call-local temporary); any other bias is returned as is.
  std::vector<std::unique_ptr<NDArray>> broadcastBiasViews;
  NDArray* broadcastBias = nullptr;
  bool broadcastBiasReady = false;
  auto broadcastBiasInput = [&]() -> NDArray* {
    if (broadcastBiasReady) return broadcastBias;
    broadcastBiasReady = true;
    broadcastBias = normBias;
    if (normBias == nullptr) return nullptr;
    const int biasRank = normBias->rankOf();
    const bool sliceKey = biasRank >= 1 && normBias->sizeAt(biasRank - 1) > seqLenKV;
    if (!sliceKey && biasRank != 3) return broadcastBias;
    NDArray* logical = normBias;
    if (sliceKey) {
      std::vector<LongType> keyPrefix;
      for (int d = 0; d < biasRank - 1; d++) {
        keyPrefix.push_back(0);
        keyPrefix.push_back(normBias->sizeAt(d));
      }
      keyPrefix.push_back(0);
      keyPrefix.push_back(seqLenKV);
      broadcastBiasViews.emplace_back((*normBias)(keyPrefix, true));
      logical = broadcastBiasViews.back().get();
    }
    std::vector<LongType> logicalShape(logical->shapeOf(), logical->shapeOf() + logical->rankOf());
    NDArray* readBuf = workspace->getBuffer("forward4d_biasRead", logicalShape,
                                            attentionBiasKernelType(logical->dataType(), qType), context);
    readBuf->assign(logical);
    if (biasRank == 3) {
      std::vector<LongType> withHeads = {logicalShape[0], 1, logicalShape[1], logicalShape[2]};
      broadcastBias = workspaceView(readBuf, withHeads, broadcastBiasViews);
    } else {
      broadcastBias = readBuf;
    }
    return broadcastBias;
  };

  // Host execution of the row kernel; a non-host device build (Vulkan) syncs the host copies.
  auto runHostRows = [&](NDArray* q, NDArray* k, NDArray* v, NDArray* out, NDArray* bias,
                         NDArray* scores, NDArray* logits, NDArray* curK, NDArray* curV,
                         const void* position) {
#if defined(SD_CUDA) || defined(SD_VULKAN)
    std::vector<NDArray*> writes = {out};
    if (scores != nullptr) writes.push_back(scores);
    if (logits != nullptr) writes.push_back(logits);
    std::vector<NDArray*> reads = {q, k, v};
    if (bias != nullptr) reads.push_back(bias);
    if (curK != nullptr) reads.push_back(curK);
    if (curV != nullptr) reads.push_back(curV);
    if (config.sparseBlockIndices != nullptr) reads.push_back(config.sparseBlockIndices);
    NDArray::preparePrimaryUse(writes, reads);
#endif
    const void* hostPosition = position;
#if defined(SD_CUDA)
    std::vector<LongType> hostPosBuf;
    if (position != nullptr) {
      const LongType stride = config.currentKvPositionBatchStride;
      const LongType posCount = (stride > 0 && batch > 1) ? ((batch - 1) * stride + 1) : 1;
      hostPosBuf.resize(static_cast<size_t>(posCount));
      copyDeviceLongsToHostCuda(position, hostPosBuf.data(), posCount, context);
      hostPosition = hostPosBuf.data();
    }
#endif
    // No bias: the bias dtype parameter is the query's (the kernel never reads it).
    const DataType biasType = bias != nullptr && !bias->isEmpty() ? bias->dataType() : qType;
    BUILD_DOUBLE_SELECTOR(qType, biasType, cpuDecode4D_,
                          (q, k, v, out, scale, config.isCausal, bias, scores, logits, curK, curV, hostPosition,
                           config.windowSize, config.sparseBlockIndices, config.sparseBlockSize,
                           config.currentKvPositionBatchStride),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
#if defined(SD_CUDA) || defined(SD_VULKAN)
    NDArray::registerPrimaryUse(writes, reads);
#endif
  };

  // In-place KV cache call: the op wrote this step's K/V rows into the caches at the
  // device-resident cache_position and hands the producer rows as the current window. Every such
  // call - decode or multi-row, GQA or not, with or without scores/logits - runs on the direct
  // kernels, which attend only the written prefix [0, min(cache_position + currentSeq, seqKV))
  // (capped at cache_position + row + 1 when causal) and read the window rows from the window.
  // A window without rows (the call adds no key) attends only [0, cache_position), its query rows
  // right-aligned to that prefix (AttentionCacheWindow.h).
  // No other route applies that bound, so nothing here falls through to the workspace path.
  const bool hasCurrentWindow =
      config.currentKeyWindow != nullptr || config.currentValueWindow != nullptr
      || config.currentKvPosition != nullptr;
  if (hasCurrentWindow) {
    NDArray* curK = config.currentKeyWindow;
    NDArray* curV = config.currentValueWindow;
    const bool windowLayout =
        curK != nullptr && curV != nullptr && config.currentKvPosition != nullptr
        && curK->rankOf() == 4 && curV->rankOf() == 4
        && curK->sizeAt(0) == batch && curK->sizeAt(1) >= 0
        && curK->sizeAt(2) == numKvHeads && curK->sizeAt(3) == headDim
        && curV->sizeAt(0) == batch && curV->sizeAt(1) == curK->sizeAt(1)
        && curV->sizeAt(2) == numKvHeads && curV->sizeAt(3) == valueDim;
    REQUIRE_TRUE(windowLayout, 0,
                 "FlashAttentionHelper::forward4D: an in-place KV call needs both current K/V windows "
                 "[batch, currentSeq, kvHeads, headDim] and cache_position");
    REQUIRE_TRUE(validGqaLayout && floatQuery, 0,
                 "FlashAttentionHelper::forward4D: in-place KV attention needs a floating-point query and "
                 "numHeads %lld divisible by kvHeads %lld",
                 (long long)numHeads, (long long)numKvHeads);
    REQUIRE_TRUE(directBiasReadable, 0,
                 "FlashAttentionHelper::forward4D: in-place KV attention bias of rank %i does not broadcast to "
                 "[batch, heads, %lld, %lld]",
                 normBias != nullptr ? normBias->rankOf() : -1, (long long)seqLenQ, (long long)seqLenKV);

    // Window rows of another dtype are cast on the device (workspace) so the kernels read them in
    // the query dtype, like the cache they were scattered into.
    // On CUDA output-only paths (no aux scores/logits), fusedGQADecodeCuda natively reads
    // HALF/BFLOAT16 KV caches with FLOAT32 queries without materializing full maxKvLen casts.
    const bool nativeMixedKvCuda =
        cudaBuild && !needScores && !needLogits && qType == DataType::FLOAT32 &&
        key->dataType() == value->dataType() &&
        (key->dataType() == DataType::HALF || key->dataType() == DataType::BFLOAT16);
    NDArray* k = nativeMixedKvCuda ? key : inQueryType(key, "forward4d_windowKeyCast");
    NDArray* v = nativeMixedKvCuda ? value : inQueryType(value, "forward4d_windowValueCast");
    // A window without rows has no row to read, so nothing to cast.
    if (!curK->isEmpty()) curK = inQueryType(curK, "forward4d_curKCast");
    if (!curV->isEmpty()) curV = inQueryType(curV, "forward4d_curVCast");
    NDArray* bias = directBiasInKernelType();
    std::vector<LongType> outShape(output->shapeOf(), output->shapeOf() + output->rankOf());
    NDArray* out = output->dataType() == qType ? output : stagingBuffer("forward4d_windowOut", outShape);
    std::vector<LongType> auxShape = {batch, numHeads, seqLenQ, seqLenKV};
    auto directAux = [&](NDArray* aux) {
      return aux->rankOf() == 4 && aux->dataType() == qType && aux->isSameShape(auxShape);
    };
    NDArray* scores = needScores
        ? (directAux(attentionScores) ? attentionScores : stagingBuffer("forward4d_windowScores", auxShape))
        : nullptr;
    NDArray* logits = needLogits
        ? (directAux(attentionLogits) ? attentionLogits : stagingBuffer("forward4d_windowLogits", auxShape))
        : nullptr;

    if (DSP_DIAG_ENABLED(KV_CACHE)) {
      DSP_DIAG(KV_CACHE,
               "fa4d_window qSeq=%lld kvSeq=%lld curSeq=%lld qHeads=%lld kvHeads=%lld hpk=%d scores=%d logits=%d "
               "bias=%d cuda=%d",
               (long long)seqLenQ, (long long)seqLenKV, (long long)curK->sizeAt(1),
               (long long)numHeads, (long long)numKvHeads, headsPerKvHead,
               needScores ? 1 : 0, needLogits ? 1 : 0, bias != nullptr ? 1 : 0, cudaBuild ? 1 : 0);
    }

    if (cudaBuild) {
      if (scores != nullptr || logits != nullptr) {
        REQUIRE_TRUE(config.writeCurrentToCacheCode == 0, 0,
                     "FlashAttentionHelper::forward4D: fused KV cache write requires output-only path");
        if (config.sparseBlockIndices != nullptr) {
          runHostRows(query, k, v, out, bias, scores, logits, curK, curV, config.currentKvPosition);
        } else {
          // The with-scores kernel skips an unrequested (null) aux output on a uniform flag: no
          // scratch rows, no extra launch.
          fusedGQAAttentionCudaWithScores(query, k, v, out, logits, scores, scale, config.isCausal,
                                          context, bias, curK, curV, config.currentKvPosition,
                                          config.windowSize, config.currentKvPositionBatchStride);
        }
      } else {
        if (config.writeCurrentToCacheCode != 0) {
          REQUIRE_TRUE(k == key && v == value && seqLenQ >= 1 && seqLenQ < 32 &&
                           !curK->isEmpty() && !curV->isEmpty(),
                       0,
                       "FlashAttentionHelper::forward4D: fused KV cache write requires direct CUDA decode/verify path");
        }
        fusedGQADecodeCuda(query, k, v, out, scale, config.isCausal, context, bias, curK, curV,
                           config.currentKvPosition, config.windowSize, config.writeCurrentToCacheCode,
                           config.ropeCos, config.ropeSin, config.ropeType, config.outputGate,
                           config.sparseBlockIndices, config.sparseBlockSize, config.currentKvPositionBatchStride);
        outputGateAppliedInKernel = true;
      }
    } else {
      const bool tiledHandled =
          config.currentKvPositionBatchStride == 0 &&
          config.sparseBlockIndices == nullptr &&
          sd::graph::dspIsHostBuild() && scores == nullptr && logits == nullptr &&
          qType == DataType::FLOAT32 &&
          cpuTiledFlashAttention4dF32_(query, k, v, out,
                                       batch, numHeads, numKvHeads, seqLenQ, seqLenKV, headDim, valueDim,
                                       static_cast<float>(scale), config.isCausal, config.windowSize,
                                       bias, curK, curV, config.currentKvPosition);
      if (!tiledHandled) {
        runHostRows(query, k, v, out, bias, scores, logits, curK, curV, config.currentKvPosition);
      }
    }
    writeBack(output, out);
    if (needScores) writeBack(attentionScores, scores);
    if (needLogits) writeBack(attentionLogits, logits);
    if (softmaxLse != nullptr) softmaxLse->nullify();
    return;
  }

  if (cudaBuild) {
    // Use fused CUDA kernel - supports attention bias in the kernel itself
    // BFLOAT16 (sd::DataType code 17) is admitted alongside HALF: the fused GQA
    // kernels and fusedCausalMaskSoftmax are instantiated for every SD_FLOAT_TYPES
    // member (BUILD_SINGLE_TEMPLATE in FlashAttentionHelper.cu), FlashAccType
    // promotes BF16 to FP32 in-register, and the GQA readers use the declared
    // strides only.
    bool supportedType = floatQuery;
    bool noGQA = (headsPerKvHead == 1);
    bool hasAttentionBias = normBias != nullptr;

    // Rank-4 GQA prefill fast path with requested auxiliary outputs: the kernel writes them
    // directly and keeps Q/K/V in BSHD. Either one may be absent (the kernel skips it on a
    // uniform flag, no scratch), so a scores-only or logits-only call stays on this path.
    // Unusual auxiliary or bias layouts fall through to the general workspace path.
    auto directAuxShape = [&](NDArray* aux) {
      return aux->rankOf() == 4 && aux->sizeAt(0) == batch && aux->sizeAt(1) == numHeads
             && aux->sizeAt(2) == seqLenQ && aux->sizeAt(3) == seqLenKV && aux->dataType() == qType;
    };
    bool directAuxLayout =
        (needScores || needLogits)
        && (!needScores || directAuxShape(attentionScores))
        && (!needLogits || directAuxShape(attentionLogits))
        && directKernelTypes;

    if (DSP_DIAG_ENABLED(KV_CACHE)) {
      DSP_DIAG(KV_CACHE,
               "fa4d_gqa_path qSeq=%lld kvSeq=%lld qHeads=%lld kvHeads=%lld hpk=%d "
               "supported=%d scores=%d logits=%d aux=%d bias=%d kernelTypes=%d",
               (long long)seqLenQ, (long long)seqLenKV,
               (long long)numHeads, (long long)numKvHeads, headsPerKvHead,
               supportedType ? 1 : 0, needScores ? 1 : 0, needLogits ? 1 : 0,
               directAuxLayout ? 1 : 0, directBiasReadable ? 1 : 0, directKernelTypes ? 1 : 0);
    }

    // Keep scalar decode and multi-row target verification on one reduction path.
    // A distinct scalar fallback introduces small per-layer deltas that can amplify
    // across a deep recurrent decode and violate speculative losslessness.
    if (supportedType && validGqaLayout && headsPerKvHead > 1
        && directAuxLayout && directBiasReadable) {
      fusedGQAAttentionCudaWithScores(
          query, key, value, output, needLogits ? attentionLogits : nullptr,
          needScores ? attentionScores : nullptr, scale, config.isCausal, context, directBiasInKernelType(),
          nullptr, nullptr, nullptr, config.windowSize);
      if (softmaxLse != nullptr) softmaxLse->nullify();
      return;
    }

    // Direct online-softmax path: one block per (batch, q-head, query-row).
    // Decode remains on its output-only kernel, while multi-row GQA uses the same
    // reduction order without materializing repeated K/V heads. The kernel reads K/V
    // as the query dtype and the bias through the normalized broadcast mapping, so
    // both are required here (the bias is cast; a transposed bias was flipped above).
    bool isDecode = (seqLenQ == 1);
    bool directGqaRows = seqLenQ > 1 && headsPerKvHead > 1;
    // Route multi-row MHA (headsPerKvHead == 1) prefill/vision-encoder attention directly
    // to fusedGQADecodeCuda (Q-tiled FlashAttention-2 / Tensor Core MMA kernels) in-place on
    // BSHD tensors, avoiding 4 full 4D permute copies and the single-query fusedAttention3DKernel.
    bool directMhaPrefill =
        seqLenQ >= 32 && headsPerKvHead == 1 &&
        headDim > 0 && headDim <= 256 && valueDim > 0 && valueDim <= 256 &&
        batch > 0 && batch <= 65535 && numHeads > 0 && numHeads <= 65535 &&
        qType != DataType::DOUBLE &&
        (seqLenKV > 256 || qType == DataType::HALF || qType == DataType::BFLOAT16);
    bool nativeMixedKvDirect =
        qType == DataType::FLOAT32 && output->dataType() == DataType::FLOAT32 &&
        key->dataType() == value->dataType() &&
        (key->dataType() == DataType::HALF || key->dataType() == DataType::BFLOAT16);
    if (supportedType && validGqaLayout && (directKernelTypes || nativeMixedKvDirect) && directBiasReadable
        && (isDecode || directGqaRows || directMhaPrefill || (nativeMixedKvDirect && seqLenQ >= 32)) &&
        !needScores && !needLogits) {
      fusedGQADecodeCuda(
          query, key, value, output, scale, config.isCausal,
          context, directBiasInKernelType(), nullptr, nullptr, nullptr, config.windowSize,
          0, nullptr, nullptr, 0, config.outputGate);
      outputGateAppliedInKernel = true;
      if (softmaxLse != nullptr) softmaxLse->nullify();
      return;
    }

    // Use fused kernel when no scores needed - cuBLAS is only faster when we need intermediate results
    // The fused kernel now handles attention bias internally for maximum performance.
    // fusedAttentionCuda reads K/V as the query dtype, so it needs query-dtype K/V.
    if (supportedType && noGQA && directKernelTypes && !needScores && !needLogits) {
      // Use workspace for permuted arrays -  this eliminates malloc/free per call
      std::vector<LongType> qPermShape = {batch, numHeads, seqLenQ, headDim};
      std::vector<LongType> kvPermShape = {batch, numKvHeads, seqLenKV, headDim};
      std::vector<LongType> vPermShape = {batch, numKvHeads, seqLenKV, valueDim};
      std::vector<LongType> permOrder = {0, 2, 1, 3};

      NDArray* qPermBuffer = workspace->getBuffer("forward4d_qPerm", qPermShape, query->dataType(), context);
      NDArray* kPermBuffer = workspace->getBuffer("forward4d_kPerm", kvPermShape, key->dataType(), context);
      NDArray* vPermBuffer = workspace->getBuffer("forward4d_vPerm", vPermShape, value->dataType(), context);

      // Permute into workspace buffers using permute() which returns a view
      auto qPerm = query->permute(permOrder, false, false);
      auto kPerm = key->permute(permOrder, false, false);
      auto vPerm = value->permute(permOrder, false, false);
      qPermBuffer->assign(qPerm);
      kPermBuffer->assign(kPerm);
      vPermBuffer->assign(vPerm);
      delete qPerm;
      delete kPerm;
      delete vPerm;

      // Reshape to 3D: [batch*heads, seq, dim]
      std::vector<LongType> shape3D_Q = {batch * numHeads, seqLenQ, headDim};
      std::vector<LongType> shape3D_KV = {batch * numKvHeads, seqLenKV, headDim};
      std::vector<LongType> shape3D_V = {batch * numKvHeads, seqLenKV, valueDim};
      std::vector<LongType> shape3D_Out = {batch * numHeads, seqLenQ, valueDim};

      qPermBuffer->reshapei(shape3D_Q);
      kPermBuffer->reshapei(shape3D_KV);
      vPermBuffer->reshapei(shape3D_V);

      // Get output buffer from workspace and zero it — the fused kernel may not write
      // all positions (e.g., causal mask), and stale data from a previous call would leak.
      NDArray* outFlat = workspace->getBuffer("forward4d_outFlat", shape3D_Out, query->dataType(), context);
      outFlat->nullify();

      // Prepare attention bias if present - broadcast+reshape to [batch*heads, seqQ, seqKV]
      //  The fused CUDA kernel templates on query dtype (float32/float64/half).
      // If the bias is a different dtype (e.g. LONG from ONNX mask), we MUST cast it
      // to match the query type, otherwise the kernel reads raw bytes as wrong type.
      //
      // CAPTURE SAFETY: the cast/broadcast intermediates MUST live in the persistent
      // AttentionWorkspace, never in call-local temporaries. This helper's kernels are
      // captured into CUDA graphs during warmup and replayed every decode step WITHOUT
      // re-running this host code — a call-local temp is freed after capture while the
      // captured broadcast + attention kernels keep reading/writing its address on every
      // replay. As the freed block gets reused, the effective bias decays to garbage and
      // masked columns leak into attention (progressive logits corruption from the first
      // replayed step). Workspace buffers keep a stable address across steps by design.
      NDArray* biasFlat = nullptr;
      std::unique_ptr<NDArray> biasReshapedOwner;
      if (hasAttentionBias) {
        // Key prefix + unit heads axis for rank 3 (broadcastBiasInput, already materialized in
        // the query dtype when it needed either).
        NDArray* biasToUse = broadcastBiasInput();

        // A bias the kernel cannot read in its own dtype (LONG ONNX masks, FP8) is converted to
        // the accumulator dtype (attentionBiasKernelType); a native float bias keeps its own dtype.
        // A flipped ONNX [..., seqKV, seqQ] bias is a permuted view: materialize it the same
        // way, so the reshapes below stay views of a persistent buffer.
        const DataType biasKernelType = attentionBiasKernelType(biasToUse->dataType(), qType);
        if (biasToUse->dataType() != biasKernelType || biasToUse == normBiasPermuted.get()) {
          std::vector<LongType> biasShapeVec(
              biasToUse->shapeOf(), biasToUse->shapeOf() + biasToUse->rankOf());
          NDArray* biasCastBuf = workspace->getBuffer(
              "forward4d_biasCast", biasShapeVec, biasKernelType, context);
          biasCastBuf->assign(biasToUse);
          biasToUse = biasCastBuf;
        }

        auto biasElements = biasToUse->lengthOf();
        auto targetElements = batch * numHeads * seqLenQ * seqLenKV;

        // fusedAttentionCuda flattens (batch, head) into one block index and gives size-1
        // bias dims a zero stride, so a bias shared by every batch and head (all dims before
        // the trailing [seqQ, seqKV] pair are 1) is read in place. Materializing it instead
        // costs batch*numHeads*seqQ*seqKV elements - 3 GB per device for a 32-head
        // 4608x5120 SmolVLM prefill.
        const int biasRank = biasToUse->rankOf();
        bool biasSharedByBatchAndHeads = biasRank >= 1 && biasRank <= 4;
        for (int d = 0; biasSharedByBatchAndHeads && d < biasRank - 2; d++) {
          biasSharedByBatchAndHeads = biasToUse->sizeAt(d) == 1;
        }
        if (biasSharedByBatchAndHeads) {
          const LongType biasRows = biasRank >= 2 ? biasToUse->sizeAt(biasRank - 2) : 1;
          const LongType biasCols = biasToUse->sizeAt(biasRank - 1);
          biasSharedByBatchAndHeads = (biasRows == 1 || biasRows == seqLenQ)
                                      && (biasCols == 1 || biasCols == seqLenKV);
        }

        if (biasElements == targetElements) {
          // Direct reshape: [batch, numHeads, seqQ, seqKV] -> [batch*numHeads, seqQ, seqKV]
          // (view of the live bias buffer — the view object is call-local but the
          // captured kernels hold the underlying buffer address, which stays live)
          std::vector<LongType> biasShape3D = {batch * numHeads, seqLenQ, seqLenKV};
          biasReshapedOwner.reset(biasToUse->reshape('c', biasShape3D, false));
          biasFlat = biasReshapedOwner.get();
        } else if (biasSharedByBatchAndHeads) {
          // The live bias (op input or the persistent cast buffer) is capture-safe as-is.
          biasFlat = biasToUse;
        } else {
          // The bias varies along batch or heads (e.g. [batch,1,seqQ,seqKV] or
          // [1,numHeads,1,seqKV]), which one block-index stride cannot express.
          std::vector<LongType> targetShape4D = {batch, numHeads, seqLenQ, seqLenKV};
          NDArray* biasBcastBuf = workspace->getBuffer(
              "forward4d_biasBcast", targetShape4D, biasToUse->dataType(), context);
          // A rank-3 bias already carries the unit heads axis (broadcastBiasInput), so the
          // trailing-aligned broadcast cannot read its batch axis as heads.
          NDArray* biasSource = biasToUse;
          // CopyPws yields its second operand, so the destination is `this` and the bias is
          // the broadcast operand. The reversed call copied the buffer onto itself and left
          // the bias all zeros, silently dropping every attention mask on this path.
          biasBcastBuf->applyTrueBroadcast(BroadcastOpsTuple::Assign(), biasSource,
                                           biasBcastBuf, false);
          std::vector<LongType> biasShape3D = {batch * numHeads, seqLenQ, seqLenKV};
          biasReshapedOwner.reset(biasBcastBuf->reshape('c', biasShape3D, false));
          biasFlat = biasReshapedOwner.get();
        }
      }

      // Fast path: fused kernel with optional bias
      fusedAttentionCuda(qPermBuffer, kPermBuffer, vPermBuffer, outFlat, scale, config.isCausal, context, biasFlat,
                          config.windowSize);

      // Reshape back to 4D: [batch, heads, seq, dim]
      std::vector<LongType> shape4D = {batch, numHeads, seqLenQ, valueDim};
      outFlat->reshapei(shape4D);

      // Permute back and assign to output: [batch, heads, seq, dim] -> [batch, seq, heads, dim]
      auto outPerm = outFlat->permute(permOrder, false, false);
      output->assign(outPerm);
      delete outPerm;

      // Restore workspace buffer shapes for next call.
      // Keeping the original shape avoids workspace reallocation for the same key
      // in later attention ops captured into the same CUDA graph segment.
      outFlat->reshapei(shape3D_Out);
      qPermBuffer->reshapei(qPermShape);
      kPermBuffer->reshapei(kvPermShape);
      vPermBuffer->reshapei(vPermShape);

      if (softmaxLse != nullptr) softmaxLse->nullify();
      return;
    }
  }

  // Host per-row decode: scalar decode takes the same row kernel as every in-place KV call
  // above, with the bias normalized and cast exactly as for the CUDA direct kernels. Calls it
  // cannot read directly (mismatched K/V/output dtypes, non-BHQK aux outputs,
  // non-broadcastable bias) keep the workspace fallback below.
  if (sd::graph::dspIsHostBuild() && validGqaLayout) {
    auto auxReadable = [&](NDArray* aux) {
      return aux == nullptr || aux->isEmpty()
             || (aux->rankOf() == 4 && aux->dataType() == qType
                 && aux->sizeAt(0) == batch && aux->sizeAt(1) == numHeads
                 && aux->sizeAt(2) == seqLenQ && aux->sizeAt(3) == seqLenKV);
    };
    const bool hostRowPath =
        seqLenQ == 1 && floatQuery && directKernelTypes
        && auxReadable(attentionScores) && auxReadable(attentionLogits) && directBiasReadable;
    if (hostRowPath) {
      runHostRows(query, key, value, output, directBiasInKernelType(),
                  needScores ? attentionScores : nullptr, needLogits ? attentionLogits : nullptr,
                  nullptr, nullptr, nullptr);
      if (softmaxLse != nullptr) softmaxLse->nullify();
      return;
    }
  }

  // Fast zero-permute L2-tiled oneDNN FlashAttention path for large host FP32 multi-head attention
  // (e.g. ViT / SigLIP / LLM prefill): consumes BSHD query/key/value directly via BLAS lda/ldb/ldv
  // without allocating or copying qPerm/kPerm/vPerm workspace buffers, keeps the score tile
  // L2-resident per physical core, and avoids materializing the full [B*H, seqQ, seqKV] matrix.
  if (sd::graph::dspIsHostBuild() && !needScores && !needLogits &&
      qType == DataType::FLOAT32 && directKernelTypes && validGqaLayout &&
      (normBias == nullptr || directBiasReadable) &&
      cpuTiledFlashAttention4dF32_(query, key, value, output,
                                   batch, numHeads, numKvHeads, seqLenQ, seqLenKV, headDim, valueDim,
                                   static_cast<float>(scale), config.isCausal, config.windowSize,
                                   normBias != nullptr ? directBiasInKernelType() : nullptr)) {
    if (softmaxLse != nullptr) softmaxLse->nullify();
    return;
  }

  // Host CPU direct row kernel (cpuDecode4D_) for HALF/BFLOAT16 (which have no fast CPU FP16/BF16
  // BLAS GEMM in the workspace fallback) and short-sequence FLOAT32 calls below the tiled SGEMM
  // threshold: executes directly on BSHD with AVX2+F16C, zero permute/tile workspace allocations,
  // and exact float32 online-softmax accumulation matching the in-place KV window path.
  if (sd::graph::dspIsHostBuild() && sd::env_helpersAllowed() && !BlasHelper::getInstance().delegationOff() &&
      !needScores && !needLogits &&
      directKernelTypes && validGqaLayout &&
      (normBias == nullptr || directBiasReadable) &&
      (qType == DataType::HALF || qType == DataType::BFLOAT16 ||
       (qType == DataType::FLOAT32 && (seqLenQ < 16 || seqLenKV < 32)))) {
    runHostRows(query, key, value, output,
                normBias != nullptr ? directBiasInKernelType() : nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr);
    if (softmaxLse != nullptr) softmaxLse->nullify();
    return;
  }

  // Fallback path with workspace optimization
  std::vector<LongType> permOrder = {0, 2, 1, 3};

  // Workspace buffers for permuted tensors
  std::vector<LongType> qPermShape = {batch, numHeads, seqLenQ, headDim};
  std::vector<LongType> kvPermShape = {batch, numKvHeads, seqLenKV, headDim};
  std::vector<LongType> vPermShape = {batch, numKvHeads, seqLenKV, valueDim};

  NDArray* qPermBuffer = workspace->getBuffer("forward4d_qPerm", qPermShape, query->dataType(), context);
  NDArray* kPermBuffer = workspace->getBuffer("forward4d_kPerm", kvPermShape, key->dataType(), context);
  NDArray* vPermBuffer = workspace->getBuffer("forward4d_vPerm", vPermShape, value->dataType(), context);

  // Permute Q, K, V into workspace
  auto permuteInto = [&](NDArray* src, NDArray* dst) {
    if (cpuPermute0213Dense_(src, dst)) return;
    auto view = src->permute(permOrder, false, false);
    dst->assign(view);
    delete view;
  };
  permuteInto(query, qPermBuffer);
  permuteInto(key, kPermBuffer);
  permuteInto(value, vPermBuffer);

  // Handle GQA: expand KV heads if needed
  NDArray* kExpanded = kPermBuffer;
  NDArray* vExpanded = vPermBuffer;

  std::vector<LongType> tiledShape;
  std::vector<LongType> vTiledShape;
  if (headsPerKvHead > 1) {
    // Tile KV heads using workspace buffer
    std::vector<LongType> expandedShape = {batch, numHeads, seqLenKV, headDim};
    std::vector<LongType> vExpandedShape = {batch, numHeads, seqLenKV, valueDim};
    // Get workspace buffers with tiled shape for direct write
    tiledShape = {batch, numKvHeads, static_cast<LongType>(headsPerKvHead), seqLenKV, headDim};
    NDArray* kTiledBuf = workspace->getBuffer("forward4d_kTiled", tiledShape, key->dataType(), context);
    vTiledShape = {batch, numKvHeads, static_cast<LongType>(headsPerKvHead), seqLenKV, valueDim};
    NDArray* vTiledBuf = workspace->getBuffer("forward4d_vTiled", vTiledShape, value->dataType(), context);

    // Reshape for tiling: [batch, numKvHeads, 1, seq, dim]
    std::vector<LongType> reshapeForTile = {batch, numKvHeads, 1, seqLenKV, headDim};
    std::vector<LongType> vReshapeForTile = {batch, numKvHeads, 1, seqLenKV, valueDim};
    kPermBuffer->reshapei(reshapeForTile);
    vPermBuffer->reshapei(vReshapeForTile);

    // Tile directly into workspace buffers (no allocation)
    std::vector<LongType> reps = {1, 1, static_cast<LongType>(headsPerKvHead), 1, 1};
    kPermBuffer->tile(reps, *kTiledBuf);
    vPermBuffer->tile(reps, *vTiledBuf);

    // Reshape tiled buffers to expanded shape
    kTiledBuf->reshapei(expandedShape);
    vTiledBuf->reshapei(vExpandedShape);

    kExpanded = kTiledBuf;
    vExpanded = vTiledBuf;

    // Restore kPermBuffer shape
    kPermBuffer->reshapei(kvPermShape);
    vPermBuffer->reshapei(vPermShape);
  }

  // Reshape for batched matmul: [batch * numHeads, seq, dim]
  std::vector<LongType> qShape = {batch * numHeads, seqLenQ, headDim};
  std::vector<LongType> kvShape = {batch * numHeads, seqLenKV, headDim};
  std::vector<LongType> vShape = {batch * numHeads, seqLenKV, valueDim};
  std::vector<LongType> scoresShape = {batch * numHeads, seqLenQ, seqLenKV};

  qPermBuffer->reshapei(qShape);
  kExpanded->reshapei(kvShape);
  vExpanded->reshapei(vShape);

  // Use persistent workspace buffers for intermediates.
  // CUDA graph replay captures raw buffer addresses; stack-local NDArrays are
  // destroyed after capture and leave stale addresses for replay.
  NDArray* workBuffer = workspace->getBuffer("forward4d_scores", scoresShape, query->dataType(), context);

  // Batched matmul: Q @ K^T with scale
  MmulHelper::matmul(qPermBuffer, kExpanded, workBuffer, false, true, scale, 0.0);

  if (normBias != nullptr) {
    // ONNX [..., seqKV, seqQ] already flipped (normBias); the key prefix and a rank-3 bias's
    // unit heads axis come from broadcastBiasInput, the same bias the CUDA fused path reads.
    // This fallback's logits live in the query storage dtype (MmulHelper's output buffer) and
    // execBroadcast adds same-dtype operands only, so here the bias is added in the query dtype
    // (inQueryType); the direct kernels above read it in its own dtype (attentionBiasKernelType).
    NDArray* biasForAdd = inQueryType(broadcastBiasInput(), "forward4d_biasAddCast");
    std::vector<LongType> scores4dShape = {batch, numHeads, seqLenQ, seqLenKV};

    workBuffer->reshapei(scores4dShape);
    if (!cpuAddBroadcastBias4dF32_(workBuffer, biasForAdd)) {
      workBuffer->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), biasForAdd, workBuffer, false);
    }
    workBuffer->reshapei(scoresShape);
  }

  // Logits buffer for pre-softmax scores
  NDArray* logitsBuffer = nullptr;
  bool wantLogits = (attentionLogits != nullptr && !attentionLogits->isEmpty());
  if (wantLogits) {
    logitsBuffer = workspace->getBuffer("forward4d_logits", scoresShape, query->dataType(), context);
  }

  std::vector<LongType> outShape = {batch * numHeads, seqLenQ, valueDim};
  NDArray* outReshaped = nullptr;
  if (sd::graph::dspIsCudaBuild()) {
    fusedCausalMaskSoftmaxCuda(workBuffer, workBuffer, logitsBuffer, config.isCausal, context,
                                config.windowSize);
    outReshaped = workspace->getBuffer("forward4d_outReshaped", outShape, query->dataType(), context);
    MmulHelper::matmul(workBuffer, vExpanded, outReshaped, false, false, 1.0, 0.0);
  } else {
    BUILD_SINGLE_SELECTOR(workBuffer->dataType(), cpuAttentionFromLogits_,
                          (workBuffer, vExpanded, outReshaped, logitsBuffer, config.isCausal,
                           needScores, workspace, context, config.windowSize), SD_FLOAT_TYPES);
  }

  // Reshape and permute back to output
  std::vector<LongType> outPermShape = {batch, numHeads, seqLenQ, valueDim};
  outReshaped->reshapei(outPermShape);
  if (!cpuPermute0213Dense_(outReshaped, output)) {
    auto outPerm = outReshaped->permute(permOrder, false, false);
    output->assign(outPerm);
    delete outPerm;
  }

  // Copy results to output buffers (4D shape expected by caller)
  std::vector<LongType> scores4dShape = {batch, numHeads, seqLenQ, seqLenKV};
  if (attentionScores != nullptr && !attentionScores->isEmpty() &&
      attentionScores->lengthOf() == batch * numHeads * seqLenQ * seqLenKV) {
    workBuffer->reshapei(scores4dShape);
    attentionScores->assign(workBuffer);
    workBuffer->reshapei(scoresShape);
  }
  if (wantLogits && logitsBuffer != nullptr &&
      attentionLogits->lengthOf() == batch * numHeads * seqLenQ * seqLenKV) {
    logitsBuffer->reshapei(scores4dShape);
    attentionLogits->assign(logitsBuffer);
    logitsBuffer->reshapei(scoresShape);
  }

  // Restore output intermediate shape for workspace reuse
  outReshaped->reshapei(outShape);

  // Restore workspace buffer shapes for next call (qPerm/kPerm/vPerm only)
  qPermBuffer->reshapei(qPermShape);
  if (headsPerKvHead == 1) {
    kExpanded->reshapei(kvPermShape);
    vExpanded->reshapei(vPermShape);
  } else {
    // Restore tiled workspace buffers to requested shape for deterministic reuse
    // across multiple attention ops in captured CUDA graph segments.
    kExpanded->reshapei(tiledShape);
    vExpanded->reshapei(vTiledShape);
  }

  if (softmaxLse != nullptr) {
    softmaxLse->nullify();
  }
}

//////////////////////////////////////////////////////////////////////////////
// Decode-Optimized Forward Path (seqQ=1) - Uses cuBLAS Batched GEMV
//////////////////////////////////////////////////////////////////////////////
void FlashAttentionHelper::forward4DDecode(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, float scale, bool isCausal,
    LaunchContext* context, NDArray* attentionBias,
    NDArray* softmaxLse) {
  // Decode phase: seqQ=1, using cuBLAS batched GEMV for TensorCore utilization.
  // Q: [batch,1,numHeads,headDim], K: [batch,seqKV,numKvHeads,headDim]; V has its own valueDim.
  // For M=1, Q@K^T is a GEMV: [1,dim] × [seqKV,dim]^T → [1,seqKV] per head
  
  auto batch = query->sizeAt(0);
  auto numHeads = query->sizeAt(2);
  auto headDim = query->sizeAt(3);
  auto seqKV = key->sizeAt(1);
  auto numKvHeads = key->sizeAt(2);
  const auto valueDim = value->sizeAt(3);
  int headsPerKvHead = numHeads / numKvHeads;
  
  auto workspace = AttentionWorkspace::getInstance();
  
  if (sd::graph::dspIsCudaBuild()) {
    // Permute Q, K, V to [batch*heads, seq, dim] layout for cuBLAS
    std::vector<LongType> permOrder = {0, 2, 1, 3};
    std::vector<LongType> qShape = {batch * numHeads, 1, headDim};
    std::vector<LongType> kvShape = {batch * numKvHeads, seqKV, headDim};
    std::vector<LongType> vShape = {batch * numKvHeads, seqKV, valueDim};
    std::vector<LongType> outShape = {batch * numHeads, 1, valueDim};
    std::vector<LongType> scoresShape = {batch * numHeads, 1, seqKV};

    NDArray* qPerm = workspace->getBuffer("decode_qPerm", qShape, query->dataType(), context);
    NDArray* kPerm = workspace->getBuffer("decode_kPerm", kvShape, key->dataType(), context);
    NDArray* vPerm = workspace->getBuffer("decode_vPerm", vShape, value->dataType(), context);

    // Permute and assign
    auto qView = query->permute(permOrder, false, false);
    auto kView = key->permute(permOrder, false, false);
    auto vView = value->permute(permOrder, false, false);
    qPerm->assign(qView);
    kPerm->assign(kView);
    vPerm->assign(vView);
    delete qView;
    delete kView;
    delete vView;

    // Handle GQA: expand KV heads if needed
    NDArray* kExpanded = kPerm;
    NDArray* vExpanded = vPerm;

    if (headsPerKvHead > 1) {
      std::vector<LongType> expandedShape = {batch * numHeads, seqKV, headDim};
      std::vector<LongType> vExpandedShape = {batch * numHeads, seqKV, valueDim};
      NDArray* kExpBuf = workspace->getBuffer("decode_kExp", expandedShape, key->dataType(), context);
      NDArray* vExpBuf = workspace->getBuffer("decode_vExp", vExpandedShape, value->dataType(), context);

      // Tile KV heads
      std::vector<LongType> tileShape = {batch, numKvHeads, 1, seqKV, headDim};
      std::vector<LongType> vTileShape = {batch, numKvHeads, 1, seqKV, valueDim};
      kPerm->reshapei(tileShape);
      vPerm->reshapei(vTileShape);
      std::vector<LongType> reps = {1, 1, static_cast<LongType>(headsPerKvHead), 1, 1};
      kPerm->tile(reps, *kExpBuf);
      vPerm->tile(reps, *vExpBuf);
      kPerm->reshapei(kvShape);
      vPerm->reshapei(vShape);

      kExpBuf->reshapei(expandedShape);
      vExpBuf->reshapei(vExpandedShape);
      kExpanded = kExpBuf;
      vExpanded = vExpBuf;
    }

    // Workspace for scores [batch*heads, 1, seqKV]
    NDArray* scores = workspace->getBuffer("decode_scores", scoresShape, query->dataType(), context);

    // Q @ K^T: [batch*heads, 1, dim] × [batch*heads, dim, seqKV] → [batch*heads, 1, seqKV]
    // For seqQ=1, this is batched GEMV, not GEMM
    MmulHelper::matmul(qPerm, kExpanded, scores, false, true, scale, 0.0);

    // Add attention bias if present
    if (attentionBias != nullptr && !attentionBias->isEmpty()) {
      // The scores live in the query storage dtype (MmulHelper's output) and execBroadcast adds
      // same-dtype operands only, so a bias of another dtype is added in the query dtype here,
      // through a persistent workspace copy (capture safety).
      if (attentionBias->dataType() != scores->dataType()) {
        std::vector<LongType> biasShape(attentionBias->shapeOf(), attentionBias->shapeOf() + attentionBias->rankOf());
        NDArray* biasCast = workspace->getBuffer("decode_biasAddCast", biasShape, scores->dataType(), context);
        biasCast->assign(attentionBias);
        attentionBias = biasCast;
      }
      // Bias shape: [batch, seqQ, seqKV] or [batch, numHeads, seqQ, seqKV]
      if (attentionBias->rankOf() == 3) {
        // [batch, 1, seqKV]: add it through a [batch,numHeads,1,seqKV] view of scores with a
        // unit heads axis on the bias, so the trailing-aligned broadcast cannot read its
        // batch axis as the flattened batch*heads axis.
        std::vector<LongType> scores4D = {batch, numHeads, 1, seqKV};
        std::vector<LongType> bias4D = {attentionBias->sizeAt(0), 1, attentionBias->sizeAt(1),
                                        attentionBias->sizeAt(2)};
        NDArray* scoresView = scores->reshape('c', scores4D, false);
        NDArray* biasView = attentionBias->reshape('c', bias4D, false);
        scoresView->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), biasView, scoresView, false);
        delete biasView;
        delete scoresView;
      } else if (attentionBias->rankOf() == 4) {
        // Bias may be [batch, numHeads, seqQ, seqKV] (full) or broadcastable
        // (e.g. [1, 1, 1, seqKV]). Broadcast to full shape first, then reshape.
        auto biasElements = attentionBias->lengthOf();
        auto targetElements = batch * numHeads * 1 * seqKV;
        std::vector<LongType> biasShape3D = {batch * numHeads, 1, seqKV};
        if (biasElements == targetElements) {
          NDArray* biasFlat = attentionBias->reshape('c', biasShape3D, false);
          scores->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), biasFlat, scores, false);
          delete biasFlat;
        } else {
          // Broadcastable bias (e.g. [1,1,1,seqKV]): add it through a [batch,numHeads,1,seqKV]
          // view of scores. The former call-local full-size copy was filled by a reversed
          // Assign broadcast (a self-copy), so the bias was dropped.
          std::vector<LongType> scores4D = {batch, numHeads, 1, seqKV};
          NDArray* scoresView = scores->reshape('c', scores4D, false);
          scoresView->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), attentionBias, scoresView, false);
          delete scoresView;
        }
      }
    }

    // NOTE: Causal mask is NOT needed for decode (seqQ=1).
    // During decode, we attend to all past tokens (positions 0..cachePos),
    // and there are no "future" positions to mask out.
    // Causal masking only applies during prefill (seqQ > 1).

    // Fused softmax with warp-shuffle reductions — more efficient than generic softmax
    // for decode shape [batch*numHeads, 1, seqKV]. isCausal=false since seqQ=1 has nothing to mask.
    fusedCausalMaskSoftmaxCuda(scores, scores, nullptr, false, context);

    // attn @ V: [batch*heads, 1, seqKV] × [batch*heads, seqKV, dim] → [batch*heads, 1, dim]
    NDArray* outFlat = workspace->getBuffer("decode_out", outShape, query->dataType(), context);
    MmulHelper::matmul(scores, vExpanded, outFlat, false, false, 1.0, 0.0);

    // Permute back to [batch, 1, numHeads, dim] -> [batch, 1, numHeads, dim]
    outFlat->reshapei({batch, numHeads, 1, valueDim});
    auto outPerm = outFlat->permute(permOrder, false, false);
    output->assign(outPerm);
    delete outPerm;

    // Restore workspace shapes
    qPerm->reshapei(qShape);
    kPerm->reshapei(kvShape);
    if (headsPerKvHead > 1) {
      kExpanded->reshapei({batch * numHeads, seqKV, headDim});
    }
  } else {
    // CPU fallback - use standard forward4D path
    Config config;
    config.scale = scale;
    config.isCausal = isCausal;
    forward4D(query, key, value, output, config, softmaxLse, nullptr, nullptr, context, attentionBias);
  }
}

//////////////////////////////////////////////////////////////////////////////
// Flash Attention Backward - Supports both 3D and 4D inputs
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::backward(
    NDArray* gradOutput, NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, NDArray* softmaxLse,
    NDArray* gradQuery, NDArray* gradKey, NDArray* gradValue,
    const Config& config, LaunchContext* context,
    NDArray* forwardLogits, NDArray* dropoutKeepMask, NDArray* valueMask,
    NDArray* attentionBias, NDArray* gradBias) {

  auto rank = query->rankOf();
  REQUIRE_TRUE(rank == 3 || rank == 4, 0,
               "FlashAttentionHelper::backward: query rank must be 3 or 4, got %i", rank);
  REQUIRE_TRUE(key->rankOf() == rank && value->rankOf() == rank && gradOutput->rankOf() == rank
                   && gradQuery->rankOf() == rank && gradKey->rankOf() == rank && gradValue->rankOf() == rank,
               0, "FlashAttentionHelper::backward: query, key, value, gradOutput and the gradients must all be rank %i",
               rank);
  REQUIRE_TRUE(config.dropout >= 0.0 && config.dropout <= 1.0, 0,
               "FlashAttentionHelper::backward: the dropout (drop) probability must be in [0, 1], got %f",
               config.dropout);

  if (rank == 3) {
    backward3D(gradOutput, query, key, value, output, softmaxLse,
               gradQuery, gradKey, gradValue, config, context, forwardLogits, dropoutKeepMask, valueMask,
               attentionBias, gradBias);
  } else {
    backward4D(gradOutput, query, key, value, output, softmaxLse,
               gradQuery, gradKey, gradValue, config, context, forwardLogits, dropoutKeepMask, valueMask,
               attentionBias, gradBias);
  }
}

//////////////////////////////////////////////////////////////////////////////
// 3D Backward - [batch, seq, dim] is single-head attention: [batch, seq, 1, dim] views of every
// tensor and [batch, 1, seqQ, seqKV] views of the forward logits / keep mask run through
// backward4D, so rank 3 and rank 4 share one gradient definition (as forwardMasked does).
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::backward3D(
    NDArray* gradOutput, NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, NDArray* softmaxLse,
    NDArray* gradQuery, NDArray* gradKey, NDArray* gradValue,
    const Config& config, LaunchContext* context,
    NDArray* forwardLogits, NDArray* dropoutKeepMask, NDArray* valueMask,
    NDArray* attentionBias, NDArray* gradBias) {
  std::unique_ptr<NDArray> go4(unitAxisView(gradOutput, 2));
  std::unique_ptr<NDArray> q4(unitAxisView(query, 2));
  std::unique_ptr<NDArray> k4(unitAxisView(key, 2));
  std::unique_ptr<NDArray> v4(unitAxisView(value, 2));
  std::unique_ptr<NDArray> gq4(unitAxisView(gradQuery, 2));
  std::unique_ptr<NDArray> gk4(unitAxisView(gradKey, 2));
  std::unique_ptr<NDArray> gv4(unitAxisView(gradValue, 2));
  auto auxView = [](NDArray* aux) -> NDArray* {
    if (aux == nullptr || aux->isEmpty()) return nullptr;
    return aux->rankOf() == 3 ? unitAxisView(aux, 1) : nullptr;
  };
  std::unique_ptr<NDArray> logits4(auxView(forwardLogits));
  std::unique_ptr<NDArray> keep4(auxView(dropoutKeepMask));
  // Rank-3 logits/mask are [batch, seqQ, seqKV]; any other rank keeps its own layout and is
  // matched to [batch, 1, seqQ, seqKV] by element count in backward4D.
  NDArray* logitsArg = logits4 != nullptr ? logits4.get() : forwardLogits;
  NDArray* keepArg = keep4 != nullptr ? keep4.get() : dropoutKeepMask;
  Config config4 = config;
  config4.numHeads = 1;
  config4.numKvHeads = 1;
  // The bias and its gradient keep their own shapes: backward4D reads rank 3 [batch, seqQ, seqKV]
  // as [batch, 1, seqQ, seqKV] and rank 2 [seqQ, seqKV] as [1, 1, seqQ, seqKV], the single head.
  backward4D(go4.get(), q4.get(), k4.get(), v4.get(), nullptr, softmaxLse, gq4.get(), gk4.get(), gv4.get(),
             config4, context, logitsArg, keepArg, valueMask, attentionBias, gradBias);
}

//////////////////////////////////////////////////////////////////////////////
// 4D Backward Implementation - [batch, seq, numHeads, headDim]
// OPTIMIZED: Uses workspace buffers
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::backward4D(
    NDArray* gradOutput, NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, NDArray* softmaxLse,
    NDArray* gradQuery, NDArray* gradKey, NDArray* gradValue,
    const Config& config, LaunchContext* context,
    NDArray* forwardLogits, NDArray* dropoutKeepMask, NDArray* valueMask,
    NDArray* attentionBias, NDArray* gradBias) {

  const LongType batch = query->sizeAt(0);
  const LongType seqLenQ = query->sizeAt(1);
  const LongType numHeads = query->sizeAt(2);
  const LongType headDim = query->sizeAt(3);
  const LongType seqLenKV = key->sizeAt(1);
  const LongType numKvHeads = key->sizeAt(2);
  const LongType valueDim = value->sizeAt(3);
  const DataType qType = query->dataType();
  REQUIRE_TRUE(DataTypeUtils::isR(qType), 0, "FlashAttentionHelper::backward: the query must be floating point");
  REQUIRE_TRUE(numKvHeads > 0 && numHeads % numKvHeads == 0, 0,
               "FlashAttentionHelper::backward: numHeads %lld must be a multiple of kvHeads %lld",
               (long long)numHeads, (long long)numKvHeads);
  REQUIRE_TRUE(key->sizeAt(0) == batch && key->sizeAt(3) == headDim && value->sizeAt(0) == batch
                   && value->sizeAt(1) == seqLenKV && value->sizeAt(2) == numKvHeads,
               0, "FlashAttentionHelper::backward: key/value must be [batch, seqKV, kvHeads, dim] matching the query");
  REQUIRE_TRUE(gradOutput->sizeAt(0) == batch && gradOutput->sizeAt(1) == seqLenQ
                   && gradOutput->sizeAt(2) == numHeads && gradOutput->sizeAt(3) == valueDim,
               0, "FlashAttentionHelper::backward: gradOutput must be [batch, seqQ, heads, valueDim]");

  // Scale in double, exactly as the forward computes it (a float 1/sqrt(dim) is off by ~1e-8
  // relative, visible in DOUBLE gradient checks).
  const double scale = config.scale > 0.0
      ? config.scale
      : 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(headDim));
  const LongType headsPerKvHead = numHeads / numKvHeads;
  const double dropProbability = config.dropout;
  const bool hasDropout = dropProbability > 0.0;
  const LongType rows = batch * numHeads;
  const LongType auxLength = rows * seqLenQ * seqLenKV;
  auto present = [](NDArray* a) { return a != nullptr && !a->isEmpty(); };

  auto workspace = AttentionWorkspace::getInstance();
  const bool cudaBuild = sd::graph::dspIsCudaBuild();
  std::vector<LongType> permOrder = {0, 2, 1, 3};
  // Views of persistent (contiguous) workspace buffers only; MmulHelper never sees a caller
  // array (a non-contiguous destination would be written into a private temporary), and every
  // caller gradient is written with one stride-aware assign at the end.
  std::vector<std::unique_ptr<NDArray>> views;
  auto own = [&](NDArray* view) -> NDArray* {
    views.emplace_back(view);
    return view;
  };
  // [batch, seq, heads, dim] -> contiguous [batch, heads, seq, dim] workspace copy in the query
  // dtype (assign converts), the head-major layout the batched matmuls read.
  auto headMajor = [&](NDArray* src, const char* bufferKey) -> NDArray* {
    std::vector<LongType> shape = {src->sizeAt(0), src->sizeAt(2), src->sizeAt(1), src->sizeAt(3)};
    NDArray* buf = workspace->getBuffer(bufferKey, shape, qType, context);
    std::unique_ptr<NDArray> permuted(src->permute(permOrder, false, false));
    buf->assign(permuted.get());
    return buf;
  };
  NDArray* qPerm = headMajor(query, "backward4d_qPerm");      // [b, h, sq, d]
  NDArray* kPerm = headMajor(key, "backward4d_kPerm");        // [b, kvh, skv, d]
  NDArray* vPerm = headMajor(value, "backward4d_vPerm");      // [b, kvh, skv, dv]
  NDArray* goPerm = headMajor(gradOutput, "backward4d_goPerm");  // [b, h, sq, dv]

  // GQA: every query head reads its kv head, so K/V are tiled to [b, kvh, hpk, skv, dim]
  // (= [b, h, skv, dim] in head order h = kvh * hpk + j).
  NDArray* kExpanded = kPerm;
  NDArray* vExpanded = vPerm;
  if (headsPerKvHead > 1) {
    const std::vector<LongType> reps = {1, 1, headsPerKvHead, 1, 1};
    NDArray* kTiled = workspace->getBuffer("backward4d_kTiled", {batch, numKvHeads, headsPerKvHead, seqLenKV, headDim},
                                           qType, context);
    NDArray* vTiled = workspace->getBuffer("backward4d_vTiled", {batch, numKvHeads, headsPerKvHead, seqLenKV, valueDim},
                                           qType, context);
    workspaceView(kPerm, {batch, numKvHeads, 1, seqLenKV, headDim}, views)->tile(reps, *kTiled);
    workspaceView(vPerm, {batch, numKvHeads, 1, seqLenKV, valueDim}, views)->tile(reps, *vTiled);
    kExpanded = kTiled;
    vExpanded = vTiled;
  }
  NDArray* q3 = workspaceView(qPerm, {rows, seqLenQ, headDim}, views);
  NDArray* k3 = workspaceView(kExpanded, {rows, seqLenKV, headDim}, views);
  NDArray* v3 = workspaceView(vExpanded, {rows, seqLenKV, valueDim}, views);
  NDArray* go3 = workspaceView(goPerm, {rows, seqLenQ, valueDim}, views);

  // Logits -> P. With the forward's logits (scale, bias, key mask and causal/prefix exclusion
  // already applied as -inf) P is softmax(logits) exactly as the forward computed it, so the
  // softmax adds no causal exclusion of its own. Without them the logits are recomputed as
  // scale * Q K^T + exclusion(valueMask) and the softmax applies the right-aligned causal mask.
  const std::vector<LongType> scoresShape = {rows, seqLenQ, seqLenKV};
  const std::vector<LongType> scores4Shape = {batch, numHeads, seqLenQ, seqLenKV};
  NDArray* scores = workspace->getBuffer("backward4d_scores", scoresShape, qType, context);
  NDArray* scores4 = workspaceView(scores, scores4Shape, views);
  // A [batch, heads, seqQ, seqKV] workspace view in the caller array's own shape (same length).
  auto asCallerShape = [&](NDArray* contiguous, NDArray* caller) -> NDArray* {
    std::vector<LongType> shape(caller->shapeOf(), caller->shapeOf() + caller->rankOf());
    return workspaceView(contiguous, shape, views);
  };

  // Additive bias, read exactly as the forward's kernels read it (forward4D's normalized bias):
  // the ONNX [..., seqKV, seqQ] form is flipped to [..., seqQ, seqKV] by a permuted view; rank 4
  // is [batch|1, heads|1, seqQ|1, key], rank 3 [batch|1, seqQ|1, key], rank 2 [seqQ|1, key],
  // rank 1 [key], rank 0 a scalar; key is 1 or >= seqKV (only the leading seqKV entries are
  // read). biasShape4 is its [batch, heads, seqQ, seqKV] broadcast shape, biasReadShape the
  // flipped bias shape restricted to the entries the forward reads.
  NDArray* biasArg = present(attentionBias) ? attentionBias : nullptr;
  const bool wantBiasGrad = present(gradBias);
  REQUIRE_TRUE(!wantBiasGrad || biasArg != nullptr, 0,
               "FlashAttentionHelper::backward: the bias gradient needs the forward's attention bias");
  std::unique_ptr<NDArray> biasFlipped;
  std::unique_ptr<NDArray> biasRead;
  std::vector<LongType> biasPerm;
  std::vector<LongType> biasShape4 = {1, 1, 1, 1};
  std::vector<LongType> biasReadShape;
  bool biasWider = false;
  if (biasArg != nullptr) {
    NDArray* logicalBias = biasArg;
    const int br = biasArg->rankOf();
    REQUIRE_TRUE(br <= 4, 0, "FlashAttentionHelper::backward: attention bias rank %i > 4", br);
    if (br >= 2 && seqLenQ != seqLenKV && biasArg->sizeAt(br - 2) == seqLenKV && biasArg->sizeAt(br - 1) == seqLenQ) {
      biasPerm.resize(static_cast<size_t>(br));
      for (int i = 0; i < br; i++) biasPerm[static_cast<size_t>(i)] = i;
      std::swap(biasPerm[biasPerm.size() - 2], biasPerm[biasPerm.size() - 1]);
      biasFlipped.reset(biasArg->permute(biasPerm, false, false));
      logicalBias = biasFlipped.get();
    }
    biasReadShape.assign(logicalBias->shapeOf(), logicalBias->shapeOf() + br);
    if (br >= 1) {
      const LongType keyDim = biasReadShape.back();
      REQUIRE_TRUE(keyDim == 1 || keyDim >= seqLenKV, 0,
                   "FlashAttentionHelper::backward: the attention bias key dim %lld must be 1 or >= seqKV %lld",
                   (long long)keyDim, (long long)seqLenKV);
      if (keyDim > seqLenKV) {
        biasWider = true;
        biasReadShape.back() = seqLenKV;
        std::vector<LongType> sliceIdx;
        for (int d = 0; d < br - 1; d++) {
          sliceIdx.push_back(0);
          sliceIdx.push_back(biasReadShape[static_cast<size_t>(d)]);
        }
        sliceIdx.push_back(0);
        sliceIdx.push_back(seqLenKV);
        biasRead.reset((*logicalBias)(sliceIdx, true));
        logicalBias = biasRead.get();
      }
    }
    if (br == 4) {
      biasShape4 = biasReadShape;
    } else if (br == 3) {
      biasShape4 = {biasReadShape[0], 1, biasReadShape[1], biasReadShape[2]};
    } else if (br == 2) {
      biasShape4 = {1, 1, biasReadShape[0], biasReadShape[1]};
    } else if (br == 1) {
      biasShape4 = {1, 1, 1, biasReadShape[0]};
    }
    for (int d = 0; d < 4; d++) {
      REQUIRE_TRUE(biasShape4[static_cast<size_t>(d)] == 1 || biasShape4[static_cast<size_t>(d)] == scores4Shape[static_cast<size_t>(d)],
                   0,
                   "FlashAttentionHelper::backward: attention bias dim %i (%lld) does not broadcast to [batch, heads, "
                   "seqQ, seqKV] (%lld)",
                   d, (long long)biasShape4[static_cast<size_t>(d)], (long long)scores4Shape[static_cast<size_t>(d)]);
    }
    if (!present(forwardLogits)) {
      // The recompute path adds it; the forward logits already carry it.
      NDArray* biasQ = workspace->getBuffer("backward4d_bias", br > 0 ? biasReadShape : biasShape4, qType, context);
      if (br > 0) {
        biasQ->assign(logicalBias);
      } else {
        double biasValue = biasArg->e<double>(0);
        biasQ->assign(biasValue);
      }
      biasArg = workspaceView(biasQ, biasShape4, views);
    }
  }

  bool softmaxCausal = config.isCausal;
  int softmaxWindow = config.windowSize;
  if (present(forwardLogits)) {
    REQUIRE_TRUE(forwardLogits->lengthOf() == auxLength, 0,
                 "FlashAttentionHelper::backward: the forward logits have %lld elements, expected [batch, heads, seqQ, "
                 "seqKV] = %lld",
                 (long long)forwardLogits->lengthOf(), (long long)auxLength);
    asCallerShape(scores, forwardLogits)->assign(forwardLogits);
    softmaxCausal = false;
    softmaxWindow = 0;
  } else {
    MmulHelper::matmul(q3, k3, scores, false, true, scale, 0.0);
    if (biasArg != nullptr) scores4->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), biasArg, scores4, false);
    if (present(valueMask)) {
      NDArray* keyBias4 = keyMaskExclusionBias4D(valueMask, seqLenKV, qType, "backward4d_keyMaskBias", context, views);
      scores4->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), keyBias4, scores4, false);
    }
  }

  // Masked row softmax (the forward's kernels): an excluded key weighs exactly 0 and a fully
  // excluded row has P = 0, so dS = P * (dP - rowsum(dP * P)) = 0 there - no gradient, no NaN.
  // CUDA writes a separate weights buffer (the kernel's pointers are restrict); the host softmax
  // runs in place on the logits it no longer needs.
  NDArray* attnWeights = scores;
  if (cudaBuild) {
    attnWeights = workspace->getBuffer("backward4d_attnWeights", scoresShape, qType, context);
    fusedCausalMaskSoftmaxCuda(scores, attnWeights, nullptr, softmaxCausal, context, softmaxWindow);
  } else {
    NDArray::preparePrimaryUse({scores}, {scores});
    BUILD_SINGLE_SELECTOR(qType, cpuMaskedRowSoftmax_, (scores, nullptr, softmaxCausal, nullptr, nullptr, softmaxWindow),
                          SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({scores}, {scores});
  }

  // Dropout: the forward used Pd = P * M / (1 - p) with the binary keep mask M, so
  // dV = Pd^T dO and dP = (dO V^T) * M / (1 - p) - the forward's mask, the forward's scale
  // (0 for p = 1, where every weight was dropped).
  NDArray* keepScaled = nullptr;
  NDArray* droppedWeights = attnWeights;
  if (hasDropout) {
    REQUIRE_TRUE(present(dropoutKeepMask) && dropoutKeepMask->lengthOf() == auxLength, 0,
                 "FlashAttentionHelper::backward: dropout p = %f needs the forward's keep mask with [batch, heads, "
                 "seqQ, seqKV] = %lld elements",
                 dropProbability, (long long)auxLength);
    keepScaled = workspace->getBuffer("backward4d_keepScaled", scoresShape, qType, context);
    asCallerShape(keepScaled, dropoutKeepMask)->assign(dropoutKeepMask);
    keepScaled->applyScalar(scalar::Multiply, keptWeightScale(dropProbability), keepScaled);
    droppedWeights = workspace->getBuffer("backward4d_droppedWeights", scoresShape, qType, context);
    attnWeights->applyPairwiseTransform(pairwise::Multiply, keepScaled, droppedWeights);
  }

  // dV (per query head) = Pd^T @ dO -> [b*h, skv, dv]
  NDArray* gvHeads = workspace->getBuffer("backward4d_gvHeads", {rows, seqLenKV, valueDim}, qType, context);
  MmulHelper::matmul(droppedWeights, go3, gvHeads, true, false, 1.0, 0.0);

  // dP = dO @ V^T (times the scaled keep mask under dropout)
  NDArray* dAttn = workspace->getBuffer("backward4d_dAttn", scoresShape, qType, context);
  MmulHelper::matmul(go3, v3, dAttn, false, true, 1.0, 0.0);
  if (hasDropout) dAttn->applyPairwiseTransform(pairwise::Multiply, keepScaled, dAttn);

  // Softmax backward: dS = P * (dP - rowsum(dP * P)) * scale
  NDArray* dAttnTimesP = workspace->getBuffer("backward4d_dAttnTimesP", scoresShape, qType, context);
  dAttn->applyPairwiseTransform(pairwise::Multiply, attnWeights, dAttnTimesP);
  std::vector<LongType> sumDims = {2};
  NDArray* rowSums = workspace->getBuffer("backward4d_rowSums", {rows, seqLenQ, 1}, qType, context);
  dAttnTimesP->reduceAlongDimension(reduce::Sum, rowSums, &sumDims, true);
  dAttn->applyTrueBroadcast(sd::BroadcastOpsTuple::Subtract(), rowSums, dAttn, false);
  dAttn->applyPairwiseTransform(pairwise::Multiply, attnWeights, dAttn);

  // dL/dBias: the bias is added to the logits unscaled, so its gradient is dL/dlogits =
  // P * (dP - rowsum(dP * P)) (dS before the scale), summed over the dims the bias broadcasts
  // along, written back through the flip into the caller's layout. Entries past seqKV of a wider
  // bias are never read by the forward: zero gradient.
  if (wantBiasGrad) {
    REQUIRE_TRUE(gradBias->isSameShape(attentionBias), 0,
                 "FlashAttentionHelper::backward: the bias gradient must have the attention bias's shape");
    NDArray* dLogits4 = workspaceView(dAttn, scores4Shape, views);
    std::vector<LongType> biasReduceDims;
    for (int d = 0; d < 4; d++) {
      if (biasShape4[static_cast<size_t>(d)] == 1 && scores4Shape[static_cast<size_t>(d)] != 1) biasReduceDims.push_back(d);
    }
    NDArray* reduced = dLogits4;
    if (!biasReduceDims.empty()) {
      reduced = workspace->getBuffer("backward4d_biasGrad", biasShape4, qType, context);
      dLogits4->reduceAlongDimension(reduce::Sum, reduced, &biasReduceDims, true);
    }
    if (attentionBias->rankOf() == 0) {
      double gradValue = reduced->e<double>(0);
      gradBias->assign(gradValue);
    } else {
      std::unique_ptr<NDArray> gradFlipped;
      std::unique_ptr<NDArray> gradRead;
      NDArray* target = gradBias;
      if (!biasPerm.empty()) {
        gradFlipped.reset(gradBias->permute(biasPerm, false, false));
        target = gradFlipped.get();
      }
      if (biasWider) {
        gradBias->nullify();
        std::vector<LongType> sliceIdx;
        for (size_t d = 0; d < biasReadShape.size(); d++) {
          sliceIdx.push_back(0);
          sliceIdx.push_back(biasReadShape[d]);
        }
        gradRead.reset((*target)(sliceIdx, true));
        target = gradRead.get();
      }
      target->assign(workspaceView(reduced, biasReadShape, views));
    }
  }

  dAttn->applyScalar(scalar::Multiply, scale, dAttn);

  // dQ = dS @ K -> [b*h, sq, d]; dK (per query head) = dS^T @ Q -> [b*h, skv, d]
  NDArray* gqHeads = workspace->getBuffer("backward4d_gqHeads", {rows, seqLenQ, headDim}, qType, context);
  MmulHelper::matmul(dAttn, k3, gqHeads, false, false, 1.0, 0.0);
  NDArray* gkHeads = workspace->getBuffer("backward4d_gkHeads", {rows, seqLenKV, headDim}, qType, context);
  MmulHelper::matmul(dAttn, q3, gkHeads, true, false, 1.0, 0.0);

  // Back to [batch, seq, heads, dim]; GQA sums the query heads that share a kv head.
  auto writeBSHD = [&](NDArray* headMajorContiguous, std::vector<LongType> bhsd, NDArray* dst) {
    NDArray* view = workspaceView(headMajorContiguous, bhsd, views);
    std::unique_ptr<NDArray> permuted(view->permute(permOrder, false, false));
    dst->assign(permuted.get());
  };
  writeBSHD(gqHeads, {batch, numHeads, seqLenQ, headDim}, gradQuery);
  if (headsPerKvHead > 1) {
    std::vector<LongType> reduceDims = {2};
    NDArray* gkReduced = workspace->getBuffer("backward4d_gkReduced", {batch, numKvHeads, seqLenKV, headDim}, qType,
                                              context);
    NDArray* gvReduced = workspace->getBuffer("backward4d_gvReduced", {batch, numKvHeads, seqLenKV, valueDim}, qType,
                                              context);
    workspaceView(gkHeads, {batch, numKvHeads, headsPerKvHead, seqLenKV, headDim}, views)
        ->reduceAlongDimension(reduce::Sum, gkReduced, &reduceDims, false);
    workspaceView(gvHeads, {batch, numKvHeads, headsPerKvHead, seqLenKV, valueDim}, views)
        ->reduceAlongDimension(reduce::Sum, gvReduced, &reduceDims, false);
    writeBSHD(gkReduced, {batch, numKvHeads, seqLenKV, headDim}, gradKey);
    writeBSHD(gvReduced, {batch, numKvHeads, seqLenKV, valueDim}, gradValue);
  } else {
    writeBSHD(gkHeads, {batch, numKvHeads, seqLenKV, headDim}, gradKey);
    writeBSHD(gvHeads, {batch, numKvHeads, seqLenKV, valueDim}, gradValue);
  }
}

//////////////////////////////////////////////////////////////////////////////
// Utility functions
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::standardAttention(
    NDArray* query, NDArray* key, NDArray* value,
    NDArray* output, const Config& config,
    NDArray* attentionWeights, LaunchContext* context) {
  forward(query, key, value, output, config, nullptr, attentionWeights, nullptr, context);
}

void FlashAttentionHelper::repeatKVHeads(NDArray* kv, int numHeads, NDArray* output) {
  auto batch = kv->sizeAt(0);
  auto seqLen = kv->sizeAt(1);
  auto numKvHeads = kv->sizeAt(2);
  auto headDim = kv->sizeAt(3);
  int headsPerKvHead = numHeads / numKvHeads;

  if (headsPerKvHead == 1) {
    output->assign(kv);
    return;
  }

  // Use workspace buffers for intermediates
  auto workspace = AttentionWorkspace::getInstance();
  std::vector<LongType> reshapeForTile = {batch, seqLen, numKvHeads, 1, headDim};
  NDArray* kvReshaped = workspace->getBuffer("repeatKV_reshaped", reshapeForTile, kv->dataType());

  kvReshaped->assign(kv);
  kvReshaped->reshapei(reshapeForTile);

  // Tile directly into workspace buffer (no allocation)
  std::vector<LongType> reps = {1, 1, 1, static_cast<LongType>(headsPerKvHead), 1};
  std::vector<LongType> tiledShape = {batch, seqLen, numKvHeads, static_cast<LongType>(headsPerKvHead), headDim};
  NDArray* kvTiledBuf = workspace->getBuffer("repeatKV_tiled", tiledShape, kv->dataType());
  kvReshaped->tile(reps, *kvTiledBuf);

  std::vector<LongType> outShape = {batch, seqLen, static_cast<LongType>(numHeads), headDim};
  kvTiledBuf->reshapei(outShape);
  output->assign(kvTiledBuf);

  // Restore shapes for next call
  kvReshaped->reshapei({batch, seqLen, numKvHeads, headDim});
  kvTiledBuf->reshapei(tiledShape);
}

void FlashAttentionHelper::forwardWithKVCache(
    NDArray* query, KVCache* kvCache,
    NDArray* newKey, NDArray* newValue,
    NDArray* output, LongType position,
    const Config& config, LaunchContext* context) {

  kvCache->update(newKey, newValue, position);
  auto cachedKeys = kvCache->getKeys();
  auto cachedValues = kvCache->getValues();
  forward(query, cachedKeys, cachedValues, output, config, nullptr, nullptr, nullptr, context);
  if (cachedKeys != kvCache->getKeyCache()) delete cachedKeys;
  if (cachedValues != kvCache->getValueCache()) delete cachedValues;
}

//////////////////////////////////////////////////////////////////////////////
// Tiled Flash Attention Forward
//////////////////////////////////////////////////////////////////////////////

void FlashAttentionHelper::forwardTiled(NDArray* query, NDArray* key, NDArray* value,
                                         NDArray* output, const Config& config,
                                         NDArray* softmaxLse,
                                         LaunchContext* context) {
  auto rank = query->rankOf();
  if (rank == 3) {
    forward3D(query, key, value, output, config, softmaxLse, nullptr, nullptr, context, nullptr);
  } else {
    forward4D(query, key, value, output, config, softmaxLse, nullptr, nullptr, context, nullptr);
  }
}

void FlashAttentionHelper::forwardBatched(NDArray* query, NDArray* key, NDArray* value,
                                           NDArray* output, const Config& config,
                                           NDArray* softmaxLse,
                                           LaunchContext* context) {
  forward(query, key, value, output, config, softmaxLse, nullptr, nullptr, context);
}

#if !defined(SD_CUDA) && !defined(SD_VULKAN)
namespace {

template <typename T, typename B, int G>
static void cpuOnnxMhaInPlaceGqaImpl_(NDArray* query, NDArray* key, NDArray* value,
                                      NDArray* pastKey, NDArray* pastValue,
                                      NDArray* output, NDArray* attnBias,
                                      LongType pos, LongType numKvHeads,
                                      LongType headDim, LongType valueDim,
                                      double scale) {
  const LongType batch = query->sizeAt(0);
  const LongType seqLenKV = pastKey->sizeAt(2);
  const LongType maxKV = pos + 1;

  const T* qBuf = query->bufferAsT<T>();
  const T* kCurBuf = key->bufferAsT<T>();
  const T* vCurBuf = value->bufferAsT<T>();
  T* kPastBuf = pastKey->bufferAsT<T>();
  T* vPastBuf = pastValue->bufferAsT<T>();
  T* outBuf = output->bufferAsT<T>();

  const LongType qS0 = batch > 1 ? query->strideAt(0) : 0;
  const LongType kCS0 = batch > 1 ? key->strideAt(0) : 0;
  const LongType vCS0 = batch > 1 ? value->strideAt(0) : 0;
  const LongType oS0 = batch > 1 ? output->strideAt(0) : 0;

  // pastKey / pastValue are BHSD: [batch, numKvHeads, maxSeqLen, dim]
  const LongType kP0 = pastKey->strideAt(0);
  const LongType kP1 = pastKey->strideAt(1);
  const LongType kP2 = pastKey->strideAt(2);
  const LongType vP0 = pastValue->strideAt(0);
  const LongType vP1 = pastValue->strideAt(1);
  const LongType vP2 = pastValue->strideAt(2);

  // Direct in-place KV write into persistent BHSD cache at `pos` (exact bit copy, same dtype T).
  for (LongType b = 0; b < batch; ++b) {
    for (LongType kv = 0; kv < numKvHeads; ++kv) {
      std::memcpy(kPastBuf + b * kP0 + kv * kP1 + pos * kP2,
                  kCurBuf + b * kCS0 + kv * headDim,
                  static_cast<size_t>(headDim) * sizeof(T));
      std::memcpy(vPastBuf + b * vP0 + kv * vP1 + pos * vP2,
                  vCurBuf + b * vCS0 + kv * valueDim,
                  static_cast<size_t>(valueDim) * sizeof(T));
    }
  }
  pastKey->tickWriteHost();
  pastValue->tickWriteHost();

  const B* biasBuf = (attnBias != nullptr && !attnBias->isEmpty()) ? attnBias->bufferAsT<B>() : nullptr;
  const LongType biasS0 = (biasBuf != nullptr && attnBias->sizeAt(0) > 1) ? attnBias->strideAt(0) : 0;
  const LongType biasS1 = (biasBuf != nullptr && attnBias->sizeAt(1) > 1) ? attnBias->strideAt(1) : 0;
  const LongType biasS3 = (biasBuf != nullptr && attnBias->sizeAt(3) > 1) ? attnBias->strideAt(3) : 0;

  using AccT = typename HostAttentionAcc<T>::type;
  const HostSoftmaxLane<AccT> softmax{};
  const AccT masked = kernelspec::softmaxMaskedScore(softmax);
  const AccT scaleAcc = static_cast<AccT>(scale);
  int numeratorExponent = 0;
  std::frexp(static_cast<AccT>(seqLenKV), &numeratorExponent);
  const AccT numeratorScale = std::ldexp(static_cast<AccT>(1), -numeratorExponent);

  const LongType totalGroups = batch * numKvHeads;
  auto gqaFunc = PRAGMA_THREADS_FOR {
    constexpr LongType kStackWeights = 4096;
    AccT weightsStack[G * kStackWeights];
    AccT accStack[G * 256];
    AccT qRowStack[G * 256];
    std::vector<AccT> weightsHeap;
    std::vector<AccT> accHeap;
    std::vector<AccT> qRowHeap;
    AccT* wBase = weightsStack;
    if (maxKV > kStackWeights) {
      weightsHeap.resize(static_cast<size_t>(G) * static_cast<size_t>(maxKV));
      wBase = weightsHeap.data();
    }
    AccT* aBase = accStack;
    if (valueDim > 256) {
      accHeap.resize(static_cast<size_t>(G) * static_cast<size_t>(valueDim));
      aBase = accHeap.data();
    }
    AccT* qBase = qRowStack;
    if (headDim > 256) {
      qRowHeap.resize(static_cast<size_t>(G) * static_cast<size_t>(headDim));
      qBase = qRowHeap.data();
    }
    const LongType wStride = maxKV > kStackWeights ? maxKV : kStackWeights;
    const LongType aStride = valueDim > 256 ? valueDim : 256;
    const LongType qStride = headDim > 256 ? headDim : 256;
    AccT* wPtrs[G];
    AccT* aPtrs[G];
    AccT* qaPtrs[G];
    const AccT* qaConst[G];
    const AccT* wConst[G];
    for (int g = 0; g < G; ++g) {
      wPtrs[g] = wBase + static_cast<LongType>(g) * wStride;
      wConst[g] = wPtrs[g];
      aPtrs[g] = aBase + static_cast<LongType>(g) * aStride;
      qaPtrs[g] = qBase + static_cast<LongType>(g) * qStride;
      qaConst[g] = qaPtrs[g];
    }

    for (auto grp = start; grp < stop; grp += increment) {
      const LongType b = grp / numKvHeads;
      const LongType kvHead = grp % numKvHeads;
      const LongType h0 = kvHead * G;
      const B* biasRows[G];
      AccT maxLogit[G];
      for (int g = 0; g < G; ++g) {
        const LongType h = h0 + g;
        const T* q = qBuf + b * qS0 + h * headDim;
        flashGqaConvertQ_<AccT, T>(qaPtrs[g], q, headDim);
        biasRows[g] = biasBuf != nullptr ? (biasBuf + b * biasS0 + h * biasS1) : nullptr;
        maxLogit[g] = masked;
      }

      const T* kHeadBase = kPastBuf + b * kP0 + kvHead * kP1;
      if (biasBuf != nullptr) {
        flashGqaScoreRange_<G, AccT, T, B, true>(qaConst, kHeadBase, kP2, headDim, 0, maxKV,
                                                 scaleAcc, biasRows, biasS3, wPtrs, maxLogit);
      } else {
        flashGqaScoreRange_<G, AccT, T, B, false>(qaConst, kHeadBase, kP2, headDim, 0, maxKV,
                                                  scaleAcc, biasRows, 0, wPtrs, maxLogit);
      }

      AccT invSum[G];
      for (int g = 0; g < G; ++g) {
        const AccT sumExp = flashGqaSoftmaxWeights_<AccT>(wPtrs[g], 0, maxKV, maxLogit[g]);
        invSum[g] = kernelspec::softmaxInverseMass(softmax, sumExp);
        std::memset(aPtrs[g], 0, static_cast<size_t>(valueDim) * sizeof(AccT));
      }

      const T* vHeadBase = vPastBuf + b * vP0 + kvHead * vP1;
      flashGqaPvRange_<G, AccT, T>(aPtrs, wConst, vHeadBase, vP2, valueDim, 0, maxKV);

      for (int g = 0; g < G; ++g) {
        AccT* ag = aPtrs[g];
        const AccT invS = invSum[g];
        for (LongType d = 0; d < valueDim; ++d) {
          if (std::isfinite(ag[d])) {
            ag[d] *= invS;
            continue;
          }
          AccT scaled = static_cast<AccT>(0);
          for (LongType t = 0; t < maxKV; ++t) {
            const T* v = vHeadBase + t * vP2;
            scaled += (wPtrs[g][t] * numeratorScale) * static_cast<AccT>(v[d]);
          }
          ag[d] = scaled * std::ldexp(invS, numeratorExponent);
        }
        T* out = outBuf + b * oS0 + (h0 + g) * valueDim;
        flashGqaConvertOut_<T, AccT>(out, ag, valueDim);
      }
    }
  };

  // 1-barrier multi-way Split-KV FlashDecoding on the shared cross-CCD spin pool:
  // splits each KV head across up to 5 contiguous [t0, t0+len) chunks (up to 16 tasks total)
  // so 3 KV heads run across 12-15 physical cores spanning both CCDs with L2-resident K/V chunks,
  // zero duplicate K/V DRAM reads, and a <0.5us post-barrier log-sum-exp merge.
  const LongType maxPoolTasks = std::min<LongType>(16, std::max<LongType>(1, sd::Environment::getInstance().maxMasterThreads()));
  const LongType numSplits = (totalGroups >= 1 && totalGroups <= 8 && maxKV >= 256)
      ? std::min<LongType>(5, std::min<LongType>(maxPoolTasks / totalGroups, maxKV / 128))
      : 1;
  if constexpr (G <= 4) {
  if (sd::env_helpersAllowed() && !BlasHelper::getInstance().delegationOff() &&
      numSplits >= 2 && totalGroups * numSplits <= 16 &&
      maxKV <= 8192 && headDim <= 256 && valueDim <= 256) {
    struct alignas(64) SplitOut {
      AccT maxLogit[G];
      AccT sumExp[G];
      AccT acc[G][256];
    };
    SplitOut splitOut[16];
    const LongType chunkLen = ((maxKV + numSplits - 1) / numSplits + 7) & ~static_cast<LongType>(7);
    struct SplitCtx {
      const T* qBuf;
      const T* kPastBuf;
      const T* vPastBuf;
      const B* biasBuf;
      LongType numKvHeads, headDim, valueDim, maxKV, numSplits, chunkLen;
      LongType qS0, kP0, kP1, kP2, vP0, vP1, vP2, biasS0, biasS1, biasS3;
      AccT scaleAcc, masked;
      SplitOut* splitOut;
    };
    SplitCtx sctx{qBuf, kPastBuf, vPastBuf, biasBuf,
                  numKvHeads, headDim, valueDim, maxKV, numSplits, chunkLen,
                  qS0, kP0, kP1, kP2, vP0, vP1, vP2, biasS0, biasS1, biasS3,
                  scaleAcc, masked, splitOut};
    auto runSplitTask = +[](int taskId, void* raw) {
      const auto* c = static_cast<const SplitCtx*>(raw);
      const LongType grp = static_cast<LongType>(taskId) / c->numSplits;
      const LongType sp = static_cast<LongType>(taskId) % c->numSplits;
      const LongType b = grp / c->numKvHeads;
      const LongType kvHead = grp % c->numKvHeads;
      const LongType h0 = kvHead * G;
      const LongType t0 = std::min<LongType>(c->maxKV, sp * c->chunkLen);
      const LongType t1 = (sp + 1 == c->numSplits) ? c->maxKV : std::min<LongType>(c->maxKV, t0 + c->chunkLen);
      const LongType len = t1 - t0;
      SplitOut& so = c->splitOut[taskId];
      if (len <= 0) {
        for (int g = 0; g < G; ++g) {
          so.maxLogit[g] = c->masked;
          so.sumExp[g] = static_cast<AccT>(0);
          std::memset(so.acc[g], 0, static_cast<size_t>(c->valueDim) * sizeof(AccT));
        }
        return;
      }

      // Non-aliasing compact stride (avoids 16 KB L1d set-aliasing between wPtrs[0..G-1]).
      // Keep the common decode chunk (len <= 1024, e.g. SmolDocling chunkLen=240) in an L1d-sized
      // stack frame instead of probing 49.5 KB of stack per worker task.
      const LongType wStride = ((len + 15) & ~static_cast<LongType>(15)) + 16;
      constexpr LongType kSplitStackCap = 1056;
      AccT wStack[G * kSplitStackCap];
      std::vector<AccT> wHeap;
      AccT* wBase = wStack;
      if (wStride > kSplitStackCap) {
        wHeap.resize(static_cast<size_t>(G) * static_cast<size_t>(wStride));
        wBase = wHeap.data();
      }
      AccT qStack[G * 256];
      AccT* wPtrs[G];
      const AccT* wConst[G];
      AccT* qaPtrs[G];
      const AccT* qaConst[G];
      const B* biasRows[G];
      AccT maxLogit[G];
      AccT* aPtrs[G];
      for (int g = 0; g < G; ++g) {
        wPtrs[g] = wBase + static_cast<LongType>(g) * wStride;
        wConst[g] = wPtrs[g];
        qaPtrs[g] = qStack + static_cast<LongType>(g) * 256;
        qaConst[g] = qaPtrs[g];
        aPtrs[g] = so.acc[g];
        const LongType h = h0 + g;
        const T* q = c->qBuf + b * c->qS0 + h * c->headDim;
        flashGqaConvertQ_<AccT, T>(qaPtrs[g], q, c->headDim);
        biasRows[g] = (c->biasBuf != nullptr)
                          ? (c->biasBuf + b * c->biasS0 + h * c->biasS1 + t0 * c->biasS3)
                          : nullptr;
        maxLogit[g] = c->masked;
      }

      const T* kHeadBase = c->kPastBuf + b * c->kP0 + kvHead * c->kP1 + t0 * c->kP2;
      bool scoredFma64 = false;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
      if constexpr (std::is_same<AccT, float>::value && std::is_same<T, float>::value) {
        static const bool hasFma = __builtin_cpu_supports("fma");
        if (hasFma && flashCpuHasAvx2F16c_() && c->headDim == 64) {
          if (c->biasBuf != nullptr) {
            flashAttnGqaScore64FmaF32_<G, B, true>(qaConst, kHeadBase, c->kP2, 0, len,
                                                   c->scaleAcc, biasRows, c->biasS3, wPtrs, maxLogit);
          } else {
            flashAttnGqaScore64FmaF32_<G, B, false>(qaConst, kHeadBase, c->kP2, 0, len,
                                                    c->scaleAcc, biasRows, 0, wPtrs, maxLogit);
          }
          scoredFma64 = true;
        }
      }
#endif
      if (!scoredFma64) {
        if (c->biasBuf != nullptr) {
          flashGqaScoreRange_<G, AccT, T, B, true>(qaConst, kHeadBase, c->kP2, c->headDim, 0, len,
                                                   c->scaleAcc, biasRows, c->biasS3, wPtrs, maxLogit);
        } else {
          flashGqaScoreRange_<G, AccT, T, B, false>(qaConst, kHeadBase, c->kP2, c->headDim, 0, len,
                                                    c->scaleAcc, biasRows, 0, wPtrs, maxLogit);
        }
      }

      for (int g = 0; g < G; ++g) {
        so.maxLogit[g] = maxLogit[g];
        so.sumExp[g] = flashGqaSoftmaxWeights_<AccT>(wPtrs[g], 0, len, maxLogit[g]);
        std::memset(aPtrs[g], 0, static_cast<size_t>(c->valueDim) * sizeof(AccT));
      }

      const T* vHeadBase = c->vPastBuf + b * c->vP0 + kvHead * c->vP1 + t0 * c->vP2;
      bool pvFma = false;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
      if constexpr (std::is_same<AccT, float>::value && std::is_same<T, float>::value) {
        static const bool hasFma = __builtin_cpu_supports("fma");
        if (hasFma && flashCpuHasAvx2F16c_()) {
          flashAttnGqaPvFmaF32_<G>(aPtrs, wConst, vHeadBase, c->vP2, c->valueDim, 0, len);
          pvFma = true;
        }
      }
#endif
      if (!pvFma) {
        flashGqaPvRange_<G, AccT, T>(aPtrs, wConst, vHeadBase, c->vP2, c->valueDim, 0, len);
      }
    };
    if (detail::tryRunCpuDecodeSpinTasks(static_cast<int>(totalGroups * numSplits), runSplitTask, &sctx)) {
      AccT merged[256];
      AccT weights[5];
      for (LongType grp = 0; grp < totalGroups; ++grp) {
        const SplitOut* gSplits = splitOut + grp * numSplits;
        bool groupFinite = true;
        for (LongType sp = 0; sp < numSplits && groupFinite; ++sp) {
          for (int g = 0; g < G; ++g) {
            if (!std::isfinite(gSplits[sp].sumExp[g])) {
              groupFinite = false;
              break;
            }
          }
        }
        if (!groupFinite) {
          gqaFunc(0, grp, grp + 1, 1);
          continue;
        }
        const LongType b = grp / numKvHeads;
        const LongType kvHead = grp % numKvHeads;
        const LongType h0 = kvHead * G;
        for (int g = 0; g < G; ++g) {
          AccT m = gSplits[0].maxLogit[g];
          for (LongType sp = 1; sp < numSplits; ++sp) {
            if (gSplits[sp].maxLogit[g] > m) m = gSplits[sp].maxLogit[g];
          }
          AccT totalSum = static_cast<AccT>(0);
          for (LongType sp = 0; sp < numSplits; ++sp) {
            const AccT a = (gSplits[sp].sumExp[g] > static_cast<AccT>(0))
                ? kernelspec::softmaxWeight(softmax, gSplits[sp].maxLogit[g], m)
                : static_cast<AccT>(0);
            weights[sp] = a;
            totalSum += gSplits[sp].sumExp[g] * a;
          }
          const AccT invS = kernelspec::softmaxInverseMass(softmax, totalSum);
          bool headFinite = std::isfinite(invS);
          for (LongType sp = 0; sp < numSplits && headFinite; ++sp) {
            weights[sp] *= invS;
            if (!std::isfinite(weights[sp])) headFinite = false;
          }
          if (headFinite) {
            for (LongType d = 0; d < valueDim; ++d) {
              AccT v = gSplits[0].acc[g][d] * weights[0];
              for (LongType sp = 1; sp < numSplits; ++sp) {
                v += gSplits[sp].acc[g][d] * weights[sp];
              }
              if (!std::isfinite(v)) {
                headFinite = false;
                break;
              }
              merged[d] = v;
            }
          }
          if (!headFinite) {
            gqaFunc(0, grp, grp + 1, 1);
            break;
          }
          T* out = outBuf + b * oS0 + (h0 + g) * valueDim;
          flashGqaConvertOut_<T, AccT>(out, merged, valueDim);
        }
      }
      output->tickWriteHost();
      return;
    }
  }
  }

  if (totalGroups <= 1) {
    gqaFunc(0, 0, totalGroups, 1);
  } else {
    const int workers = static_cast<int>(std::min<LongType>(totalGroups, 8));
    struct GqaCtx2 {
      decltype(&gqaFunc) fn;
      LongType total;
      int workers;
    } gctx{&gqaFunc, totalGroups, workers};
    auto runGroupTask = +[](int taskId, void* raw) {
      const auto* c = static_cast<const GqaCtx2*>(raw);
      const LongType base = c->total / c->workers;
      const LongType rem = c->total % c->workers;
      const LongType r0 = taskId * base + (taskId < rem ? taskId : rem);
      const LongType r1 = r0 + base + (taskId < rem ? 1 : 0);
      if (r0 < r1) (*c->fn)(static_cast<uint64_t>(taskId), static_cast<int64_t>(r0), static_cast<int64_t>(r1), 1);
    };
    if (!detail::tryRunCpuDecodeSpinTasks(workers, runGroupTask, &gctx)) {
      const LongType physMax = std::min<LongType>(
          16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
      samediff::Threads::parallel_tad(gqaFunc, 0, totalGroups, 1, std::min<LongType>(totalGroups, physMax));
    }
  }
  output->tickWriteHost();
}

template <typename T, typename B>
static void cpuOnnxMhaInPlaceGqaDispatchG_(NDArray* query, NDArray* key, NDArray* value,
                                           NDArray* pastKey, NDArray* pastValue,
                                           NDArray* output, NDArray* attnBias,
                                           LongType pos, LongType numKvHeads,
                                           LongType headsPerKvHead, LongType headDim,
                                           LongType valueDim, double scale) {
  if (headsPerKvHead == 2) {
    cpuOnnxMhaInPlaceGqaImpl_<T, B, 2>(query, key, value, pastKey, pastValue, output, attnBias,
                                       pos, numKvHeads, headDim, valueDim, scale);
  } else if (headsPerKvHead == 3) {
    cpuOnnxMhaInPlaceGqaImpl_<T, B, 3>(query, key, value, pastKey, pastValue, output, attnBias,
                                       pos, numKvHeads, headDim, valueDim, scale);
  } else if (headsPerKvHead == 4) {
    cpuOnnxMhaInPlaceGqaImpl_<T, B, 4>(query, key, value, pastKey, pastValue, output, attnBias,
                                       pos, numKvHeads, headDim, valueDim, scale);
  } else {
    cpuOnnxMhaInPlaceGqaImpl_<T, B, 8>(query, key, value, pastKey, pastValue, output, attnBias,
                                       pos, numKvHeads, headDim, valueDim, scale);
  }
}

}  // namespace

namespace detail {
bool tryCpuOnnxMhaInPlaceDecode(NDArray* query, NDArray* key, NDArray* value,
                                NDArray* pastKey, NDArray* pastValue,
                                NDArray* output, NDArray* attnBias,
                                const void* cachePosPtr,
                                LongType numHeads, LongType numKvHeads,
                                LongType headDim, LongType valueDim,
                                double scale) {
  if (query == nullptr || key == nullptr || value == nullptr ||
      pastKey == nullptr || pastValue == nullptr || output == nullptr || cachePosPtr == nullptr) {
    return false;
  }
  const DataType qType = query->dataType();
  if (!DataTypeUtils::isR(qType)) return false;
  if (key->dataType() != qType || value->dataType() != qType ||
      pastKey->dataType() != qType || pastValue->dataType() != qType || output->dataType() != qType) {
    return false;
  }
  if (query->rankOf() != 3 || key->rankOf() != 3 || value->rankOf() != 3 || output->rankOf() != 3 ||
      pastKey->rankOf() != 4 || pastValue->rankOf() != 4) {
    return false;
  }
  const LongType batch = query->sizeAt(0);
  const LongType seqLenKV = pastKey->sizeAt(2);
  if (batch < 1 || query->sizeAt(1) != 1 || key->sizeAt(1) != 1 || value->sizeAt(1) != 1 || output->sizeAt(1) != 1) {
    return false;
  }
  if (key->sizeAt(0) != batch || value->sizeAt(0) != batch || output->sizeAt(0) != batch ||
      pastKey->sizeAt(0) != batch || pastValue->sizeAt(0) != batch) {
    return false;
  }
  if (pastKey->sizeAt(1) != numKvHeads || pastValue->sizeAt(1) != numKvHeads ||
      pastValue->sizeAt(2) != seqLenKV || pastKey->sizeAt(3) != headDim || pastValue->sizeAt(3) != valueDim) {
    return false;
  }
  if (query->sizeAt(2) != numHeads * headDim || key->sizeAt(2) != numKvHeads * headDim ||
      value->sizeAt(2) != numKvHeads * valueDim || output->sizeAt(2) != numHeads * valueDim) {
    return false;
  }
  if (numKvHeads <= 0 || numHeads <= 0 || (numHeads % numKvHeads) != 0) return false;
  const LongType headsPerKvHead = numHeads / numKvHeads;
  if (headsPerKvHead != 2 && headsPerKvHead != 3 && headsPerKvHead != 4 && headsPerKvHead != 8) return false;
  if ((query->sizeAt(2) > 1 && query->strideAt(2) != 1) ||
      (key->sizeAt(2) > 1 && key->strideAt(2) != 1) ||
      (value->sizeAt(2) > 1 && value->strideAt(2) != 1) ||
      (output->sizeAt(2) > 1 && output->strideAt(2) != 1) ||
      (headDim > 1 && pastKey->strideAt(3) != 1) ||
      (valueDim > 1 && pastValue->strideAt(3) != 1)) {
    return false;
  }
  if (query->buffer() == nullptr || key->buffer() == nullptr || value->buffer() == nullptr ||
      pastKey->buffer() == nullptr || pastValue->buffer() == nullptr || output->buffer() == nullptr) {
    return false;
  }
  if (query->buffer() == output->buffer() || key->buffer() == pastKey->buffer() ||
      value->buffer() == pastValue->buffer() || pastKey->buffer() == output->buffer() ||
      pastValue->buffer() == output->buffer()) {
    return false;
  }
  const LongType pos = *reinterpret_cast<const LongType*>(cachePosPtr);
  if (pos < 0 || pos >= seqLenKV) return false;
  const LongType maxKV = pos + 1;
  DataType bType = qType;
  if (attnBias != nullptr && !attnBias->isEmpty()) {
    bType = attnBias->dataType();
    if (!DataTypeUtils::isR(bType)) return false;
    if (attnBias->rankOf() != 4) return false;
    if ((attnBias->sizeAt(0) != 1 && attnBias->sizeAt(0) != batch) ||
        (attnBias->sizeAt(1) != 1 && attnBias->sizeAt(1) != numHeads) ||
        attnBias->sizeAt(2) != 1 ||
        (attnBias->sizeAt(3) != 1 && attnBias->sizeAt(3) < maxKV)) {
      return false;
    }
    if (attnBias->buffer() == nullptr) return false;
  }

  BUILD_DOUBLE_SELECTOR(qType, bType, cpuOnnxMhaInPlaceGqaDispatchG_,
                        (query, key, value, pastKey, pastValue, output, attnBias,
                         pos, numKvHeads, headsPerKvHead, headDim, valueDim, scale),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  return true;
}
}  // namespace detail
#else
namespace detail {
bool tryCpuOnnxMhaInPlaceDecode(NDArray*, NDArray*, NDArray*, NDArray*, NDArray*, NDArray*, NDArray*,
                                const void*, LongType, LongType, LongType, LongType, double) {
  return false;
}
}  // namespace detail
#endif

#if !defined(SD_CUDA)
bool FlashAttentionHelper::supportsCudaFusedRopeDecode(NDArray*, NDArray*,
                                                       NDArray*, NDArray*,
                                                       NDArray*, int) {
  return false;
}
#endif

}  // namespace sd
