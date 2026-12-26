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

#include <ops/declarable/helpers/onnx_quant.h>

#include <execution/Threads.h>
#include <helpers/ShapeUtils.h>
#include <helpers/shape.h>
#include <system/Environment.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace sd {
namespace ops {
namespace helpers {

namespace {

static SD_INLINE int effectiveQuantThreads(LongType workUnits, LongType minWorkPerThread) {
  int maxT = Environment::getInstance().maxMasterThreads();
  if (maxT <= 1 || workUnits <= minWorkPerThread) return 1;
  LongType desired = (workUnits + minWorkPerThread - 1) / minWorkPerThread;
  int t = static_cast<int>(std::min<LongType>(static_cast<LongType>(maxT), desired));
  return std::max(1, t);
}

static SD_INLINE bool isContiguousCOrder(NDArray* arr) {
  if (arr == nullptr) return false;
  if (arr->rankOf() == 0 || arr->lengthOf() <= 1) return true;
  if (arr->ordering() != 'c') return false;
  return shape::strideDescendingCAscendingF(arr->shapeInfo()) &&
         arr->strideAt(arr->rankOf() - 1) == 1;
}

static SD_INLINE float readScalarAsFloat(NDArray* arr, LongType idx = 0) {
  if (arr == nullptr || arr->isEmpty() || arr->lengthOf() == 0) return 0.0f;
  const LongType clamped = (arr->lengthOf() == 1) ? 0 : std::min<LongType>(idx, arr->lengthOf() - 1);
  return arr->e<float>(clamped);
}

static SD_INLINE LongType logicalIndex(NDArray* arr, const std::vector<LongType>& coords) {
  LongType lin = 0;
  const int rank = arr->rankOf();
  for (int d = 0; d < rank; ++d) {
    lin = lin * arr->sizeAt(d) + coords[static_cast<size_t>(d)];
  }
  return lin;
}

static SD_INLINE int32_t readScalarAsInt32(NDArray* arr, LongType idx = 0) {
  if (arr == nullptr || arr->isEmpty() || arr->lengthOf() == 0) return 0;
  const LongType clamped = (arr->lengthOf() == 1) ? 0 : std::min<LongType>(idx, arr->lengthOf() - 1);
  return static_cast<int32_t>(arr->e<int64_t>(clamped));
}

// ============================================================================
// Constant packed INT8 weight cache (1 byte/weight — zero 4x FP32 expansion)
// Layout: N-panels of width NR=4, K-blocked in 16-byte chunks:
//   [numPanels, kBlocks, NR=4, kPackK=16] int8_t (64 B = 1 cache line / block).
// Zero-padded from K to K_pad = kBlocks * 16 so inner loops have zero tail
// branches and execute pure 16-byte SIMD dot products (ARM64 NEON vmull_s8 +
// vpadalq_s16 = 8 MACs/cycle/core on Cortex-A72; vdotq_s32 on dotprod CPUs;
// SSE2/AVX2 _mm_madd_epi16 on x86_64).
// Also precomputes colSumB[j] = sum_{k=0..K-1} B_s8[k, j].
// Thread-safe via intrusive atomic refcount (no shared_ptr).
// ============================================================================

constexpr int kPanelNR = 4;
constexpr int kPackK = 16;
constexpr LongType kConvTileM = 64;

static SD_INLINE LongType roundUpK(LongType K) {
  return (K <= 0) ? 0 : ((K + kPackK - 1) / kPackK) * kPackK;
}

struct PackedInt8Weight {
  std::atomic<int> refs{1};
  LongType K = 0;
  LongType Kpad = 0;
  LongType kBlocks = 0;
  LongType N = 0;
  LongType numPanels = 0;
  std::vector<int8_t> packed;   // [numPanels * Kpad * kPanelNR]
  std::vector<int32_t> colSum;  // [N]

  void retain() { refs.fetch_add(1, std::memory_order_relaxed); }
  void release() {
    if (refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      delete this;
    }
  }
};

struct WeightCacheKey {
  const void* ptr;
  LongType K;
  LongType N;
  int dtype;
  int layout;  // 0 = [K, N] (matmul), 1 = [N, K] (conv OIK)
  uint64_t sig;

  bool operator==(const WeightCacheKey& o) const {
    return ptr == o.ptr && K == o.K && N == o.N && dtype == o.dtype && layout == o.layout && sig == o.sig;
  }
};

struct WeightCacheKeyHash {
  size_t operator()(const WeightCacheKey& k) const {
    size_t h = std::hash<const void*>{}(k.ptr);
    h ^= std::hash<LongType>{}(k.K) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<LongType>{}(k.N) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint64_t>{}(k.sig) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>((k.dtype << 2) | k.layout);
    return h;
  }
};

static uint64_t computeBufferSig(const uint8_t* bytes, LongType count) {
  uint64_t h = static_cast<uint64_t>(count) * 0x9e3779b97f4a7c15ULL;
  if (bytes == nullptr || count <= 0) return h;
  auto mixAt = [&](LongType pos) {
    uint64_t v = 0;
    const LongType n = std::min<LongType>(8, count - pos);
    std::memcpy(&v, bytes + pos, static_cast<size_t>(n));
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  };
  mixAt(0);
  if (count > 16) mixAt(count / 2);
  if (count > 8) mixAt(count - std::min<LongType>(8, count));
  return h;
}

static std::mutex gWeightCacheMutex;
static std::unordered_map<WeightCacheKey, PackedInt8Weight*, WeightCacheKeyHash> gWeightCache;
constexpr size_t kMaxCachedWeights = 512;

static PackedInt8Weight* packBMatrixKN(const uint8_t* raw, LongType K, LongType N,
                                       bool isUint8, LongType strideK, LongType strideN) {
  auto* w = new PackedInt8Weight();
  w->K = K;
  w->Kpad = roundUpK(K);
  w->kBlocks = w->Kpad / kPackK;
  w->N = N;
  w->numPanels = (N + kPanelNR - 1) / kPanelNR;
  w->packed.assign(static_cast<size_t>(w->numPanels * w->Kpad * kPanelNR), 0);
  w->colSum.assign(static_cast<size_t>(N), 0);

  const uint8_t xorMask = isUint8 ? 0x80u : 0x00u;
  for (LongType p = 0; p < w->numPanels; ++p) {
    const LongType j0 = p * kPanelNR;
    const LongType jEnd = std::min<LongType>(j0 + kPanelNR, N);
    const LongType panelCols = jEnd - j0;
    int8_t* dstPanel = w->packed.data() + p * w->Kpad * kPanelNR;
    int32_t sums[kPanelNR] = {0, 0, 0, 0};

    for (LongType kb = 0; kb < w->kBlocks; ++kb) {
      const LongType k0 = kb * kPackK;
      const LongType kEnd = std::min<LongType>(k0 + kPackK, K);
      const LongType kLen = kEnd - k0;
      int8_t* dstBlock = dstPanel + kb * (kPanelNR * kPackK);
      if (strideN == 1) {
        for (LongType kk = 0; kk < kLen; ++kk) {
          const uint8_t* row = raw + (k0 + kk) * strideK + j0;
          for (LongType c = 0; c < panelCols; ++c) {
            const int8_t v = static_cast<int8_t>(row[c] ^ xorMask);
            dstBlock[c * kPackK + kk] = v;
            sums[c] += static_cast<int32_t>(v);
          }
        }
      } else {
        for (LongType kk = 0; kk < kLen; ++kk) {
          for (LongType c = 0; c < panelCols; ++c) {
            const int8_t v = static_cast<int8_t>(raw[(k0 + kk) * strideK + (j0 + c) * strideN] ^ xorMask);
            dstBlock[c * kPackK + kk] = v;
            sums[c] += static_cast<int32_t>(v);
          }
        }
      }
    }
    for (LongType c = 0; c < panelCols; ++c) {
      w->colSum[static_cast<size_t>(j0 + c)] = sums[c];
    }
  }
  return w;
}

static PackedInt8Weight* packWMatrixNK(const uint8_t* raw, LongType N, LongType K, bool isUint8) {
  // raw is [N, K] contiguous row-major; pack directly in contiguous 16-byte K-chunks into
  // [numPanels, kBlocks, NR=4, 16] with zero-padded K tail.
  auto* w = new PackedInt8Weight();
  w->K = K;
  w->Kpad = roundUpK(K);
  w->kBlocks = w->Kpad / kPackK;
  w->N = N;
  w->numPanels = (N + kPanelNR - 1) / kPanelNR;
  w->packed.assign(static_cast<size_t>(w->numPanels * w->Kpad * kPanelNR), 0);
  w->colSum.assign(static_cast<size_t>(N), 0);

  const uint8_t xorMask = isUint8 ? 0x80u : 0x00u;
  for (LongType p = 0; p < w->numPanels; ++p) {
    const LongType j0 = p * kPanelNR;
    const LongType jEnd = std::min<LongType>(j0 + kPanelNR, N);
    const LongType panelCols = jEnd - j0;
    int8_t* dstPanel = w->packed.data() + p * w->Kpad * kPanelNR;
    for (LongType c = 0; c < panelCols; ++c) {
      const uint8_t* srcRow = raw + (j0 + c) * K;
      int32_t sum = 0;
      for (LongType kb = 0; kb < w->kBlocks; ++kb) {
        const LongType k0 = kb * kPackK;
        const LongType kLen = std::min<LongType>(kPackK, K - k0);
        int8_t* dst = dstPanel + kb * (kPanelNR * kPackK) + c * kPackK;
        if (!isUint8 && kLen == kPackK) {
          std::memcpy(dst, srcRow + k0, kPackK);
          for (LongType kk = 0; kk < kPackK; ++kk) sum += static_cast<int32_t>(dst[kk]);
        } else {
          for (LongType kk = 0; kk < kLen; ++kk) {
            const int8_t v = static_cast<int8_t>(srcRow[k0 + kk] ^ xorMask);
            dst[kk] = v;
            sum += static_cast<int32_t>(v);
          }
        }
      }
      w->colSum[static_cast<size_t>(j0 + c)] = sum;
    }
  }
  return w;
}

static PackedInt8Weight* getOrPackConstantWeight(const uint8_t* raw, LongType K, LongType N,
                                                 DataType dt, int layout, bool cacheable,
                                                 LongType strideK, LongType strideN) {
  const bool isUint8 = (dt == DataType::UINT8);
  if (!cacheable) {
    return (layout == 0) ? packBMatrixKN(raw, K, N, isUint8, strideK, strideN)
                         : packWMatrixNK(raw, N, K, isUint8);
  }
  const WeightCacheKey key{raw, K, N, static_cast<int>(dt), layout, computeBufferSig(raw, K * N)};
  {
    std::lock_guard<std::mutex> lock(gWeightCacheMutex);
    auto it = gWeightCache.find(key);
    if (it != gWeightCache.end()) {
      it->second->retain();
      return it->second;
    }
  }
  PackedInt8Weight* built = (layout == 0) ? packBMatrixKN(raw, K, N, isUint8, strideK, strideN)
                                          : packWMatrixNK(raw, N, K, isUint8);
  {
    std::lock_guard<std::mutex> lock(gWeightCacheMutex);
    if (gWeightCache.size() >= kMaxCachedWeights) {
      for (auto& kv : gWeightCache) {
        kv.second->release();
      }
      gWeightCache.clear();
    }
    auto ins = gWeightCache.emplace(key, built);
    if (!ins.second) {
      built->release();
      ins.first->second->retain();
      return ins.first->second;
    }
    built->retain();  // caller ref + cache ref
  }
  return built;
}

// ============================================================================
// Core s8 x s8 -> s32 GEMM microkernel (4x4 panel, K_pad=16*kBlocks) + optional FP32 epilogue
//
// Computes for each (i in 0..M-1, j in 0..N-1):
//   acc = sum_{k=0..K-1} A_s8[i, k] * B_s8[k, j]
//       - azpEff[i] * colSumB[j] - bzpEff[j] * rowSumA[i] + K * azpEff[i] * bzpEff[j]
// Output layout:
//   rowMajorOut == true  -> out[i * outColStride + j]
//   rowMajorOut == false -> out[j * outColStride + i]  (direct NCW/NCHW [Cout, outPos] write!)
// ============================================================================

struct GemmEpilogue {
  bool fusedFloat = false;
  bool rowMajorOut = true;
  LongType outColStride = 0;        // N when rowMajorOut==true, full M when rowMajorOut==false
  int32_t* outI32 = nullptr;
  float* outF32 = nullptr;
  const int32_t* azpRow = nullptr;  // length M or null (use azpScalar)
  int32_t azpScalar = 0;
  const int32_t* bzpCol = nullptr;  // length N or null (use bzpScalar)
  int32_t bzpScalar = 0;
  const int32_t* rowSumA = nullptr; // length M (only non-null when any bzp != 0)
  const float* aScaleRow = nullptr; // length M or null (use aScaleScalar)
  float aScaleScalar = 1.0f;
  const float* bScaleCol = nullptr; // length N or null (use bScaleScalar)
  float bScaleScalar = 1.0f;
  const float* biasCol = nullptr;   // length N or null
  float biasScalar = 0.0f;
  bool hasBiasScalar = false;
};

static SD_INLINE void storeCell(const GemmEpilogue& ep, LongType K,
                                LongType i, LongType j, int32_t dot, int32_t colSumBj) {
  const int32_t azp = ep.azpRow ? ep.azpRow[i] : ep.azpScalar;
  const int32_t bzp = ep.bzpCol ? ep.bzpCol[j] : ep.bzpScalar;
  int32_t val = dot - azp * colSumBj;
  if (bzp != 0) {
    val -= bzp * ep.rowSumA[i] - static_cast<int32_t>(K) * azp * bzp;
  }
  const LongType outIdx = ep.rowMajorOut ? (i * ep.outColStride + j) : (j * ep.outColStride + i);
  if (ep.fusedFloat) {
    const float scA = ep.aScaleRow ? ep.aScaleRow[i] : ep.aScaleScalar;
    const float scB = ep.bScaleCol ? ep.bScaleCol[j] : ep.bScaleScalar;
    float f = static_cast<float>(val) * (scA * scB);
    if (ep.biasCol != nullptr) {
      f += ep.biasCol[j];
    } else if (ep.hasBiasScalar) {
      f += ep.biasScalar;
    }
    ep.outF32[outIdx] = f;
  } else {
    ep.outI32[outIdx] = val;
  }
}

#if defined(__SSE2__) && !defined(__aarch64__)
static SD_INLINE int32_t hsum128_epi32(__m128i v) {
  __m128i hi = _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2));
  __m128i s = _mm_add_epi32(v, hi);
  __m128i s2 = _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1));
  return _mm_cvtsi128_si32(_mm_add_epi32(s, s2));
}

static SD_INLINE __m128i dot16_s8_sse2(__m128i a, __m128i b, __m128i vZero) {
  const __m128i aSign = _mm_cmpgt_epi8(vZero, a);
  const __m128i bSign = _mm_cmpgt_epi8(vZero, b);
  const __m128i aLo = _mm_unpacklo_epi8(a, aSign);
  const __m128i aHi = _mm_unpackhi_epi8(a, aSign);
  const __m128i bLo = _mm_unpacklo_epi8(b, bSign);
  const __m128i bHi = _mm_unpackhi_epi8(b, bSign);
  return _mm_add_epi32(_mm_madd_epi16(aLo, bLo), _mm_madd_epi16(aHi, bHi));
}
#endif

static void gemmPanelS8S8S32(const int8_t* A, LongType M, LongType K, LongType Kpad,
                             const PackedInt8Weight* W,
                             LongType panelBegin, LongType panelEnd,
                             const GemmEpilogue& ep) {
  const LongType N = W->N;
  const LongType kBlocks = W->kBlocks;
  const int8_t* packedBase = W->packed.data();
  const int32_t* colSum = W->colSum.data();

  // Block M in MC=64 chunks so A[iBlock..iBlock+64, 0..Kpad] stays hot in L2 cache across all N-panels.
  constexpr LongType kBlockMC = 64;
  for (LongType iBlock = 0; iBlock < M; iBlock += kBlockMC) {
    const LongType iBlockEnd = std::min<LongType>(iBlock + kBlockMC, M);

    for (LongType p = panelBegin; p < panelEnd; ++p) {
      const LongType j0 = p * kPanelNR;
      const LongType jEnd = std::min<LongType>(j0 + kPanelNR, N);
      const LongType cols = jEnd - j0;
      const int8_t* Bpanel = packedBase + p * Kpad * kPanelNR;

      LongType i = iBlock;
      for (; i + 4 <= iBlockEnd; i += 4) {
        const int8_t* a0 = A + (i + 0) * Kpad;
        const int8_t* a1 = A + (i + 1) * Kpad;
        const int8_t* a2 = A + (i + 2) * Kpad;
        const int8_t* a3 = A + (i + 3) * Kpad;
        int32_t acc[4][kPanelNR];

#if defined(__aarch64__)
        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
        int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
        int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
        int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);

        const int8_t* bp = Bpanel;
        for (LongType kb = 0; kb < kBlocks; ++kb, bp += 64) {
          const LongType kOff = kb * kPackK;
          const int8x16_t va0 = vld1q_s8(a0 + kOff);
          const int8x16_t va1 = vld1q_s8(a1 + kOff);
          const int8x16_t va2 = vld1q_s8(a2 + kOff);
          const int8x16_t va3 = vld1q_s8(a3 + kOff);
          const int8x16_t vb0 = vld1q_s8(bp + 0);
          const int8x16_t vb1 = vld1q_s8(bp + 16);
          const int8x16_t vb2 = vld1q_s8(bp + 32);
          const int8x16_t vb3 = vld1q_s8(bp + 48);

#if defined(__ARM_FEATURE_DOTPROD)
          c00 = vdotq_s32(c00, va0, vb0); c01 = vdotq_s32(c01, va0, vb1);
          c02 = vdotq_s32(c02, va0, vb2); c03 = vdotq_s32(c03, va0, vb3);
          c10 = vdotq_s32(c10, va1, vb0); c11 = vdotq_s32(c11, va1, vb1);
          c12 = vdotq_s32(c12, va1, vb2); c13 = vdotq_s32(c13, va1, vb3);
          c20 = vdotq_s32(c20, va2, vb0); c21 = vdotq_s32(c21, va2, vb1);
          c22 = vdotq_s32(c22, va2, vb2); c23 = vdotq_s32(c23, va2, vb3);
          c30 = vdotq_s32(c30, va3, vb0); c31 = vdotq_s32(c31, va3, vb1);
          c32 = vdotq_s32(c32, va3, vb2); c33 = vdotq_s32(c33, va3, vb3);
#else
          // Exact s8*s8 -> s16 (max +-16384, zero overflow) + pairwise widen-add into s32
          // Dual-issues smull (F1) + sadalp (F0) on Cortex-A72 = 8 MACs/cycle/core (2.5x vs vmlal_lane_s16).
          const int8x8_t va0l = vget_low_s8(va0);
          const int8x8_t va1l = vget_low_s8(va1);
          const int8x8_t va2l = vget_low_s8(va2);
          const int8x8_t va3l = vget_low_s8(va3);
          const int8x8_t vb0l = vget_low_s8(vb0);
          const int8x8_t vb1l = vget_low_s8(vb1);
          const int8x8_t vb2l = vget_low_s8(vb2);
          const int8x8_t vb3l = vget_low_s8(vb3);

#define ONNX_Q_S8_ACC16(C, VA, VAL, VB, VBL) do { \
            (C) = vpadalq_s16((C), vmull_s8((VAL), (VBL))); \
            (C) = vpadalq_s16((C), vmull_high_s8((VA), (VB))); \
          } while (0)

          ONNX_Q_S8_ACC16(c00, va0, va0l, vb0, vb0l);
          ONNX_Q_S8_ACC16(c01, va0, va0l, vb1, vb1l);
          ONNX_Q_S8_ACC16(c02, va0, va0l, vb2, vb2l);
          ONNX_Q_S8_ACC16(c03, va0, va0l, vb3, vb3l);

          ONNX_Q_S8_ACC16(c10, va1, va1l, vb0, vb0l);
          ONNX_Q_S8_ACC16(c11, va1, va1l, vb1, vb1l);
          ONNX_Q_S8_ACC16(c12, va1, va1l, vb2, vb2l);
          ONNX_Q_S8_ACC16(c13, va1, va1l, vb3, vb3l);

          ONNX_Q_S8_ACC16(c20, va2, va2l, vb0, vb0l);
          ONNX_Q_S8_ACC16(c21, va2, va2l, vb1, vb1l);
          ONNX_Q_S8_ACC16(c22, va2, va2l, vb2, vb2l);
          ONNX_Q_S8_ACC16(c23, va2, va2l, vb3, vb3l);

          ONNX_Q_S8_ACC16(c30, va3, va3l, vb0, vb0l);
          ONNX_Q_S8_ACC16(c31, va3, va3l, vb1, vb1l);
          ONNX_Q_S8_ACC16(c32, va3, va3l, vb2, vb2l);
          ONNX_Q_S8_ACC16(c33, va3, va3l, vb3, vb3l);
#undef ONNX_Q_S8_ACC16
#endif
        }

        vst1q_s32(&acc[0][0], vpaddq_s32(vpaddq_s32(c00, c01), vpaddq_s32(c02, c03)));
        vst1q_s32(&acc[1][0], vpaddq_s32(vpaddq_s32(c10, c11), vpaddq_s32(c12, c13)));
        vst1q_s32(&acc[2][0], vpaddq_s32(vpaddq_s32(c20, c21), vpaddq_s32(c22, c23)));
        vst1q_s32(&acc[3][0], vpaddq_s32(vpaddq_s32(c30, c31), vpaddq_s32(c32, c33)));
#elif defined(__SSE2__)
        __m128i c00 = _mm_setzero_si128(), c01 = _mm_setzero_si128(), c02 = _mm_setzero_si128(), c03 = _mm_setzero_si128();
        __m128i c10 = _mm_setzero_si128(), c11 = _mm_setzero_si128(), c12 = _mm_setzero_si128(), c13 = _mm_setzero_si128();
        __m128i c20 = _mm_setzero_si128(), c21 = _mm_setzero_si128(), c22 = _mm_setzero_si128(), c23 = _mm_setzero_si128();
        __m128i c30 = _mm_setzero_si128(), c31 = _mm_setzero_si128(), c32 = _mm_setzero_si128(), c33 = _mm_setzero_si128();
        const __m128i vZero = _mm_setzero_si128();
        const int8_t* bp = Bpanel;
        for (LongType kb = 0; kb < kBlocks; ++kb, bp += 64) {
          const LongType kOff = kb * kPackK;
          const __m128i va0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a0 + kOff));
          const __m128i va1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a1 + kOff));
          const __m128i va2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a2 + kOff));
          const __m128i va3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a3 + kOff));
          const __m128i vb0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 0));
          const __m128i vb1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 16));
          const __m128i vb2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 32));
          const __m128i vb3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 48));

          c00 = _mm_add_epi32(c00, dot16_s8_sse2(va0, vb0, vZero));
          c01 = _mm_add_epi32(c01, dot16_s8_sse2(va0, vb1, vZero));
          c02 = _mm_add_epi32(c02, dot16_s8_sse2(va0, vb2, vZero));
          c03 = _mm_add_epi32(c03, dot16_s8_sse2(va0, vb3, vZero));

          c10 = _mm_add_epi32(c10, dot16_s8_sse2(va1, vb0, vZero));
          c11 = _mm_add_epi32(c11, dot16_s8_sse2(va1, vb1, vZero));
          c12 = _mm_add_epi32(c12, dot16_s8_sse2(va1, vb2, vZero));
          c13 = _mm_add_epi32(c13, dot16_s8_sse2(va1, vb3, vZero));

          c20 = _mm_add_epi32(c20, dot16_s8_sse2(va2, vb0, vZero));
          c21 = _mm_add_epi32(c21, dot16_s8_sse2(va2, vb1, vZero));
          c22 = _mm_add_epi32(c22, dot16_s8_sse2(va2, vb2, vZero));
          c23 = _mm_add_epi32(c23, dot16_s8_sse2(va2, vb3, vZero));

          c30 = _mm_add_epi32(c30, dot16_s8_sse2(va3, vb0, vZero));
          c31 = _mm_add_epi32(c31, dot16_s8_sse2(va3, vb1, vZero));
          c32 = _mm_add_epi32(c32, dot16_s8_sse2(va3, vb2, vZero));
          c33 = _mm_add_epi32(c33, dot16_s8_sse2(va3, vb3, vZero));
        }
        acc[0][0] = hsum128_epi32(c00); acc[0][1] = hsum128_epi32(c01);
        acc[0][2] = hsum128_epi32(c02); acc[0][3] = hsum128_epi32(c03);
        acc[1][0] = hsum128_epi32(c10); acc[1][1] = hsum128_epi32(c11);
        acc[1][2] = hsum128_epi32(c12); acc[1][3] = hsum128_epi32(c13);
        acc[2][0] = hsum128_epi32(c20); acc[2][1] = hsum128_epi32(c21);
        acc[2][2] = hsum128_epi32(c22); acc[2][3] = hsum128_epi32(c23);
        acc[3][0] = hsum128_epi32(c30); acc[3][1] = hsum128_epi32(c31);
        acc[3][2] = hsum128_epi32(c32); acc[3][3] = hsum128_epi32(c33);
#else
        std::memset(acc, 0, sizeof(acc));
        const int8_t* bp = Bpanel;
        for (LongType kb = 0; kb < kBlocks; ++kb, bp += 64) {
          const LongType kOff = kb * kPackK;
          for (int c = 0; c < kPanelNR; ++c) {
            const int8_t* bRow = bp + c * kPackK;
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int kk = 0; kk < kPackK; ++kk) {
              const int32_t bv = static_cast<int32_t>(bRow[kk]);
              s0 += static_cast<int32_t>(a0[kOff + kk]) * bv;
              s1 += static_cast<int32_t>(a1[kOff + kk]) * bv;
              s2 += static_cast<int32_t>(a2[kOff + kk]) * bv;
              s3 += static_cast<int32_t>(a3[kOff + kk]) * bv;
            }
            acc[0][c] += s0;
            acc[1][c] += s1;
            acc[2][c] += s2;
            acc[3][c] += s3;
          }
        }
#endif
        if (ep.rowMajorOut) {
          for (int r = 0; r < 4; ++r) {
            for (LongType c = 0; c < cols; ++c) {
              storeCell(ep, K, i + r, j0 + c, acc[r][c], colSum[j0 + c]);
            }
          }
        } else {
          // Contiguous 4-element store per output channel for NCW/NCHW conv output
          for (LongType c = 0; c < cols; ++c) {
            const LongType j = j0 + c;
            const int32_t cs = colSum[j];
            for (int r = 0; r < 4; ++r) {
              storeCell(ep, K, i + r, j, acc[r][c], cs);
            }
          }
        }
      }

      for (; i < iBlockEnd; ++i) {
        const int8_t* a0 = A + i * Kpad;
        int32_t acc[kPanelNR];
#if defined(__aarch64__)
        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
        const int8_t* bp = Bpanel;
        for (LongType kb = 0; kb < kBlocks; ++kb, bp += 64) {
          const int8x16_t va0 = vld1q_s8(a0 + kb * kPackK);
          const int8x16_t vb0 = vld1q_s8(bp + 0);
          const int8x16_t vb1 = vld1q_s8(bp + 16);
          const int8x16_t vb2 = vld1q_s8(bp + 32);
          const int8x16_t vb3 = vld1q_s8(bp + 48);
#if defined(__ARM_FEATURE_DOTPROD)
          c00 = vdotq_s32(c00, va0, vb0);
          c01 = vdotq_s32(c01, va0, vb1);
          c02 = vdotq_s32(c02, va0, vb2);
          c03 = vdotq_s32(c03, va0, vb3);
#else
          const int8x8_t va0l = vget_low_s8(va0);
          c00 = vpadalq_s16(c00, vmull_s8(va0l, vget_low_s8(vb0)));
          c00 = vpadalq_s16(c00, vmull_high_s8(va0, vb0));
          c01 = vpadalq_s16(c01, vmull_s8(va0l, vget_low_s8(vb1)));
          c01 = vpadalq_s16(c01, vmull_high_s8(va0, vb1));
          c02 = vpadalq_s16(c02, vmull_s8(va0l, vget_low_s8(vb2)));
          c02 = vpadalq_s16(c02, vmull_high_s8(va0, vb2));
          c03 = vpadalq_s16(c03, vmull_s8(va0l, vget_low_s8(vb3)));
          c03 = vpadalq_s16(c03, vmull_high_s8(va0, vb3));
#endif
        }
        vst1q_s32(&acc[0], vpaddq_s32(vpaddq_s32(c00, c01), vpaddq_s32(c02, c03)));
#elif defined(__SSE2__)
        __m128i c00 = _mm_setzero_si128(), c01 = _mm_setzero_si128(), c02 = _mm_setzero_si128(), c03 = _mm_setzero_si128();
        const __m128i vZero = _mm_setzero_si128();
        const int8_t* bp = Bpanel;
        for (LongType kb = 0; kb < kBlocks; ++kb, bp += 64) {
          const __m128i va0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a0 + kb * kPackK));
          c00 = _mm_add_epi32(c00, dot16_s8_sse2(va0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 0)), vZero));
          c01 = _mm_add_epi32(c01, dot16_s8_sse2(va0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 16)), vZero));
          c02 = _mm_add_epi32(c02, dot16_s8_sse2(va0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 32)), vZero));
          c03 = _mm_add_epi32(c03, dot16_s8_sse2(va0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 48)), vZero));
        }
        acc[0] = hsum128_epi32(c00);
        acc[1] = hsum128_epi32(c01);
        acc[2] = hsum128_epi32(c02);
        acc[3] = hsum128_epi32(c03);
#else
        std::memset(acc, 0, sizeof(acc));
        const int8_t* bp = Bpanel;
        for (LongType kb = 0; kb < kBlocks; ++kb, bp += 64) {
          const LongType kOff = kb * kPackK;
          for (int c = 0; c < kPanelNR; ++c) {
            const int8_t* bRow = bp + c * kPackK;
            int32_t s0 = 0;
            for (int kk = 0; kk < kPackK; ++kk) {
              s0 += static_cast<int32_t>(a0[kOff + kk]) * static_cast<int32_t>(bRow[kk]);
            }
            acc[c] += s0;
          }
        }
#endif
        for (LongType c = 0; c < cols; ++c) {
          storeCell(ep, K, i, j0 + c, acc[c], colSum[j0 + c]);
        }
      }
    }
  }
}

static void runGemmS8S8S32(const int8_t* A, LongType M, LongType K, LongType Kpad,
                           const PackedInt8Weight* W, const GemmEpilogue& ep) {
  const LongType numPanels = W->numPanels;
  if (M <= 0 || W->N <= 0 || numPanels <= 0) return;

  const LongType macs = M * W->N * std::max<LongType>(K, 1);
  const int nThreads = effectiveQuantThreads(macs, 65536);
  if (nThreads <= 1) {
    gemmPanelS8S8S32(A, M, K, Kpad, W, 0, numPanels, ep);
    return;
  }

  // Use Threads::parallel_tad (NOT parallel_for!) so small iteration counts like numPanels=64
  // are never throttled to 1 thread by ThreadsHelper::numberOfThreads (delta / 1024).
  const LongType numMTiles = (M + kConvTileM - 1) / kConvTileM;
  if (numPanels >= nThreads) {
    const int actualThreads = static_cast<int>(std::min<LongType>(nThreads, numPanels));
    samediff::Threads::parallel_tad(
        [&](uint64_t /*tid*/, int64_t start, int64_t stop, int64_t /*inc*/) {
          gemmPanelS8S8S32(A, M, K, Kpad, W, static_cast<LongType>(start), static_cast<LongType>(stop), ep);
        },
        0, numPanels, 1, actualThreads);
  } else if (numMTiles >= 2) {
    const int actualThreads = static_cast<int>(std::min<LongType>(nThreads, numMTiles));
    samediff::Threads::parallel_tad(
        [&](uint64_t /*tid*/, int64_t startTile, int64_t stopTile, int64_t /*inc*/) {
          const LongType mBegin = static_cast<LongType>(startTile) * kConvTileM;
          const LongType mEnd = std::min<LongType>(static_cast<LongType>(stopTile) * kConvTileM, M);
          const LongType mLen = mEnd - mBegin;
          if (mLen <= 0) return;
          GemmEpilogue sub = ep;
          if (ep.rowMajorOut) {
            sub.outI32 = ep.outI32 ? (ep.outI32 + mBegin * ep.outColStride) : nullptr;
            sub.outF32 = ep.outF32 ? (ep.outF32 + mBegin * ep.outColStride) : nullptr;
          } else {
            sub.outI32 = ep.outI32 ? (ep.outI32 + mBegin) : nullptr;
            sub.outF32 = ep.outF32 ? (ep.outF32 + mBegin) : nullptr;
          }
          if (ep.azpRow != nullptr) sub.azpRow = ep.azpRow + mBegin;
          if (ep.rowSumA != nullptr) sub.rowSumA = ep.rowSumA + mBegin;
          if (ep.aScaleRow != nullptr) sub.aScaleRow = ep.aScaleRow + mBegin;
          gemmPanelS8S8S32(A + mBegin * Kpad, mLen, K, Kpad, W, 0, numPanels, sub);
        },
        0, numMTiles, 1, actualThreads);
  } else {
    gemmPanelS8S8S32(A, M, K, Kpad, W, 0, numPanels, ep);
  }
}

static void computeRowSumsS8(const int8_t* A, LongType M, LongType K, LongType Kpad, std::vector<int32_t>& rowSums) {
  rowSums.resize(static_cast<size_t>(M));
  for (LongType i = 0; i < M; ++i) {
    const int8_t* row = A + i * Kpad;
    int32_t sum = 0;
    LongType k = 0;
#if defined(__aarch64__)
    int32x4_t acc = vdupq_n_s32(0);
    for (; k + 16 <= Kpad; k += 16) {
      const int8x16_t v = vld1q_s8(row + k);
      const int16x8_t s16 = vpaddlq_s8(v);
      acc = vpadalq_s16(acc, s16);
    }
    sum = vaddvq_s32(acc);
#else
    for (; k < K; ++k) sum += static_cast<int32_t>(row[k]);
#endif
    rowSums[static_cast<size_t>(i)] = sum;
  }
}

static SD_INLINE void copyRowToS8Padded(const uint8_t* src, int8_t* dst, LongType K, LongType Kpad, bool srcIsUint8) {
  LongType k = 0;
  if (srcIsUint8) {
#if defined(__aarch64__)
    const uint8x16_t mask = vdupq_n_u8(0x80u);
    for (; k + 16 <= K; k += 16) {
      vst1q_s8(dst + k, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(src + k), mask)));
    }
#elif defined(__SSE2__)
    const __m128i mask = _mm_set1_epi8(static_cast<char>(0x80));
    for (; k + 16 <= K; k += 16) {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + k),
                       _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k)), mask));
    }
#endif
    for (; k < K; ++k) dst[k] = static_cast<int8_t>(src[k] ^ 0x80u);
  } else {
    if (K > 0) std::memcpy(dst, src, static_cast<size_t>(K));
  }
  if (Kpad > K) {
    std::memset(dst + K, 0, static_cast<size_t>(Kpad - K));
  }
}

static void buildConvIm2ColTileS8(const uint8_t* xGroup,
                                  int spatialDims,
                                  LongType cInPerGroup,
                                  LongType inH, LongType inW,
                                  LongType outH, LongType outW,
                                  LongType kH, LongType kW,
                                  LongType sH, LongType sW,
                                  LongType pTop, LongType pLeft,
                                  LongType dH, LongType dW,
                                  LongType mBegin, LongType mEnd,
                                  LongType K, LongType Kpad,
                                  int8_t padS8, bool xIsUint8,
                                  int8_t* tileDst) {
  const uint8_t xorMask = xIsUint8 ? 0x80u : 0x00u;
  const LongType tailZero = Kpad - K;

  if (spatialDims == 1) {
    if (kW == 1 && sW == 1 && pLeft == 0 && dW == 1 && inW == outW) {
      for (LongType ow = mBegin; ow < mEnd; ++ow) {
        int8_t* dst = tileDst + (ow - mBegin) * Kpad;
        for (LongType ic = 0; ic < cInPerGroup; ++ic) {
          dst[ic] = static_cast<int8_t>(xGroup[ic * inW + ow] ^ xorMask);
        }
        if (tailZero > 0) std::memset(dst + K, 0, static_cast<size_t>(tailZero));
      }
    } else if (dW == 1) {
      for (LongType ow = mBegin; ow < mEnd; ++ow) {
        int8_t* dst = tileDst + (ow - mBegin) * Kpad;
        const LongType iwBase = ow * sW - pLeft;
        const bool inside = (iwBase >= 0 && iwBase + kW <= inW);
        if (inside) {
          if (!xIsUint8) {
            for (LongType ic = 0; ic < cInPerGroup; ++ic) {
              std::memcpy(dst + ic * kW, xGroup + ic * inW + iwBase, static_cast<size_t>(kW));
            }
          } else {
            for (LongType ic = 0; ic < cInPerGroup; ++ic) {
              const uint8_t* xCh = xGroup + ic * inW + iwBase;
              int8_t* dstCh = dst + ic * kW;
              for (LongType kw = 0; kw < kW; ++kw) {
                dstCh[kw] = static_cast<int8_t>(xCh[kw] ^ 0x80u);
              }
            }
          }
        } else {
          for (LongType ic = 0; ic < cInPerGroup; ++ic) {
            const uint8_t* xCh = xGroup + ic * inW;
            int8_t* dstCh = dst + ic * kW;
            for (LongType kw = 0; kw < kW; ++kw) {
              const LongType iw = iwBase + kw;
              dstCh[kw] = (iw >= 0 && iw < inW) ? static_cast<int8_t>(xCh[iw] ^ xorMask) : padS8;
            }
          }
        }
        if (tailZero > 0) std::memset(dst + K, 0, static_cast<size_t>(tailZero));
      }
    } else {
      for (LongType ow = mBegin; ow < mEnd; ++ow) {
        int8_t* dst = tileDst + (ow - mBegin) * Kpad;
        const LongType iwBase = ow * sW - pLeft;
        for (LongType ic = 0; ic < cInPerGroup; ++ic) {
          const uint8_t* xCh = xGroup + ic * inW;
          int8_t* dstCh = dst + ic * kW;
          for (LongType kw = 0; kw < kW; ++kw) {
            const LongType iw = iwBase + kw * dW;
            dstCh[kw] = (iw >= 0 && iw < inW) ? static_cast<int8_t>(xCh[iw] ^ xorMask) : padS8;
          }
        }
        if (tailZero > 0) std::memset(dst + K, 0, static_cast<size_t>(tailZero));
      }
    }
  } else {
    for (LongType m = mBegin; m < mEnd; ++m) {
      const LongType oh = m / outW;
      const LongType ow = m % outW;
      const LongType ihBase = oh * sH - pTop;
      const LongType iwBase = ow * sW - pLeft;
      int8_t* dst = tileDst + (m - mBegin) * Kpad;
      for (LongType ic = 0; ic < cInPerGroup; ++ic) {
        const uint8_t* xCh = xGroup + ic * inH * inW;
        int8_t* dstCh = dst + ic * kH * kW;
        for (LongType kh = 0; kh < kH; ++kh) {
          const LongType ih = ihBase + kh * dH;
          if (ih < 0 || ih >= inH) {
            std::memset(dstCh + kh * kW, static_cast<unsigned char>(padS8), static_cast<size_t>(kW));
          } else {
            const uint8_t* xRow = xCh + ih * inW;
            for (LongType kw = 0; kw < kW; ++kw) {
              const LongType iw = iwBase + kw * dW;
              dstCh[kh * kW + kw] = (iw >= 0 && iw < inW) ? static_cast<int8_t>(xRow[iw] ^ xorMask) : padS8;
            }
          }
        }
      }
      if (tailZero > 0) std::memset(dst + K, 0, static_cast<size_t>(tailZero));
    }
  }
}

}  // namespace

// ============================================================================
// 1. DynamicQuantizeLinear (multi-threaded 2-pass ARM64 NEON via parallel_tad)
// ============================================================================

void dynamicQuantizeLinear(LaunchContext* /*context*/,
                           NDArray* x,
                           NDArray* y,
                           NDArray* yScale,
                           NDArray* yZeroPoint) {
  x->syncToHost();
  const LongType len = x->lengthOf();
  if (len == 0) {
    yScale->p(0, 0.0f);
    yZeroPoint->p(0, static_cast<uint8_t>(0));
    y->tickWriteHost();
    yScale->tickWriteHost();
    yZeroPoint->tickWriteHost();
    return;
  }

  const bool fastF32 = (x->dataType() == DataType::FLOAT32) &&
                       (y->dataType() == DataType::UINT8) &&
                       isContiguousCOrder(x) && isContiguousCOrder(y);

  std::vector<float> tmpF32;
  const float* xPtr = nullptr;
  if (fastF32) {
    xPtr = static_cast<const float*>(x->buffer());
  } else {
    tmpF32.resize(static_cast<size_t>(len));
    for (LongType i = 0; i < len; ++i) {
      tmpF32[static_cast<size_t>(i)] = x->e<float>(i);
    }
    xPtr = tmpF32.data();
  }

  const int nThreads = effectiveQuantThreads(len, 32768);

  // Pass 1: find min and max (clamped to include 0 per ONNX spec)
  auto minMaxRange = [&](LongType begin, LongType end, float& outMin, float& outMax) {
    float lMin = 0.0f;
    float lMax = 0.0f;
    LongType i = begin;
#if defined(__aarch64__)
    float32x4_t vmin0 = vdupq_n_f32(0.0f), vmin1 = vdupq_n_f32(0.0f);
    float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= end; i += 8) {
      const float32x4_t v0 = vld1q_f32(xPtr + i);
      const float32x4_t v1 = vld1q_f32(xPtr + i + 4);
      vmin0 = vminq_f32(vmin0, v0);
      vmin1 = vminq_f32(vmin1, v1);
      vmax0 = vmaxq_f32(vmax0, v0);
      vmax1 = vmaxq_f32(vmax1, v1);
    }
    lMin = vminvq_f32(vminq_f32(vmin0, vmin1));
    lMax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
#endif
    for (; i < end; ++i) {
      const float v = xPtr[i];
      if (v < lMin) lMin = v;
      if (v > lMax) lMax = v;
    }
    outMin = lMin;
    outMax = lMax;
  };

  float xMin = 0.0f;
  float xMax = 0.0f;
  if (nThreads <= 1) {
    minMaxRange(0, len, xMin, xMax);
  } else {
    std::vector<float> mins(static_cast<size_t>(nThreads), 0.0f);
    std::vector<float> maxs(static_cast<size_t>(nThreads), 0.0f);
    samediff::Threads::parallel_tad(
        [&](uint64_t /*tid*/, int64_t start, int64_t stop, int64_t /*inc*/) {
          for (int64_t t = start; t < stop; ++t) {
            const LongType b = (len * t) / nThreads;
            const LongType e = (len * (t + 1)) / nThreads;
            minMaxRange(b, e, mins[static_cast<size_t>(t)], maxs[static_cast<size_t>(t)]);
          }
        },
        0, nThreads, 1, nThreads);
    for (int t = 0; t < nThreads; ++t) {
      if (mins[static_cast<size_t>(t)] < xMin) xMin = mins[static_cast<size_t>(t)];
      if (maxs[static_cast<size_t>(t)] > xMax) xMax = maxs[static_cast<size_t>(t)];
    }
  }

  const float qMin = std::min(xMin, 0.0f);
  const float qMax = std::max(xMax, 0.0f);
  const float scale = (qMax - qMin) / 255.0f;

  uint8_t* yPtr = (y->dataType() == DataType::UINT8 && isContiguousCOrder(y))
                      ? static_cast<uint8_t*>(y->buffer())
                      : nullptr;

  if (scale == 0.0f || !std::isfinite(scale)) {
    yScale->p(0, 0.0f);
    yZeroPoint->p(0, static_cast<uint8_t>(0));
    if (yPtr != nullptr) {
      std::memset(yPtr, 0, static_cast<size_t>(len));
    } else {
      for (LongType k = 0; k < len; ++k) y->p(k, static_cast<uint8_t>(0));
    }
    y->tickWriteHost();
    yScale->tickWriteHost();
    yZeroPoint->tickWriteHost();
    return;
  }

  const float invScale = 1.0f / scale;
  const float zpFloat = std::min(255.0f, std::max(0.0f, std::nearbyint(-qMin / scale)));
  const uint8_t zpU8 = static_cast<uint8_t>(zpFloat);

  yScale->p(0, scale);
  yZeroPoint->p(0, zpU8);

  // Pass 2: quantize to uint8
  auto quantizeRange = [&](LongType begin, LongType end) {
    LongType k = begin;
    if (yPtr != nullptr) {
#if defined(__aarch64__)
      const float32x4_t vInv = vdupq_n_f32(invScale);
      const float32x4_t vZp = vdupq_n_f32(zpFloat);
      const float32x4_t vZero = vdupq_n_f32(0.0f);
      const float32x4_t v255 = vdupq_n_f32(255.0f);
      for (; k + 16 <= end; k += 16) {
        const float32x4_t q0 = vminq_f32(v255, vmaxq_f32(vZero, vaddq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(xPtr + k + 0), vInv)), vZp)));
        const float32x4_t q1 = vminq_f32(v255, vmaxq_f32(vZero, vaddq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(xPtr + k + 4), vInv)), vZp)));
        const float32x4_t q2 = vminq_f32(v255, vmaxq_f32(vZero, vaddq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(xPtr + k + 8), vInv)), vZp)));
        const float32x4_t q3 = vminq_f32(v255, vmaxq_f32(vZero, vaddq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(xPtr + k + 12), vInv)), vZp)));
        const uint16x8_t u01 = vcombine_u16(vqmovn_u32(vcvtq_u32_f32(q0)), vqmovn_u32(vcvtq_u32_f32(q1)));
        const uint16x8_t u23 = vcombine_u16(vqmovn_u32(vcvtq_u32_f32(q2)), vqmovn_u32(vcvtq_u32_f32(q3)));
        vst1q_u8(yPtr + k, vcombine_u8(vqmovn_u16(u01), vqmovn_u16(u23)));
      }
#endif
      for (; k < end; ++k) {
        const float q = std::min(255.0f, std::max(0.0f, std::nearbyint(xPtr[k] * invScale) + zpFloat));
        yPtr[k] = static_cast<uint8_t>(q);
      }
    } else {
      for (; k < end; ++k) {
        const float q = std::min(255.0f, std::max(0.0f, std::nearbyint(xPtr[k] * invScale) + zpFloat));
        y->p(k, static_cast<uint8_t>(q));
      }
    }
  };

  if (nThreads <= 1) {
    quantizeRange(0, len);
  } else {
    samediff::Threads::parallel_tad(
        [&](uint64_t /*tid*/, int64_t start, int64_t stop, int64_t /*inc*/) {
          for (int64_t t = start; t < stop; ++t) {
            const LongType b = (len * t) / nThreads;
            const LongType e = (len * (t + 1)) / nThreads;
            quantizeRange(b, e);
          }
        },
        0, nThreads, 1, nThreads);
  }

  y->tickWriteHost();
  yScale->tickWriteHost();
  yZeroPoint->tickWriteHost();
}

// ============================================================================
// 2. MatMulInteger (standard INT32 + optional fused FP32 dequantize & bias)
// ============================================================================

void matmulInteger(LaunchContext* /*context*/,
                   NDArray* a,
                   NDArray* b,
                   NDArray* aZp,
                   NDArray* bZp,
                   NDArray* aScale,
                   NDArray* bScale,
                   NDArray* bias,
                   NDArray* output) {
  a->syncToHost();
  b->syncToHost();
  if (aZp != nullptr) aZp->syncToHost();
  if (bZp != nullptr) bZp->syncToHost();
  if (aScale != nullptr) aScale->syncToHost();
  if (bScale != nullptr) bScale->syncToHost();
  if (bias != nullptr) bias->syncToHost();

  const int rankA = a->rankOf();
  const int rankB = b->rankOf();
  const int rankOut = output->rankOf();
  const LongType M = (rankA >= 2) ? a->sizeAt(rankA - 2) : 1;
  const LongType K = a->sizeAt(rankA - 1);
  const LongType Kpad = roundUpK(K);
  const LongType N = (rankB >= 2) ? b->sizeAt(rankB - 1) : 1;

  if (output->lengthOf() == 0) {
    output->tickWriteHost();
    return;
  }

  const bool fusedFloat = (aScale != nullptr && bScale != nullptr);
  const bool aIsUint8 = (a->dataType() == DataType::UINT8);
  const bool bIsUint8 = (b->dataType() == DataType::UINT8);
  const int32_t aShift = aIsUint8 ? -128 : 0;
  const int32_t bShift = bIsUint8 ? -128 : 0;

  // Compute batch dims
  const int numBatchDims = std::max(0, rankOut - 2);
  std::vector<LongType> outBatchDims(static_cast<size_t>(numBatchDims), 1);
  LongType batchTotal = 1;
  for (int d = 0; d < numBatchDims; ++d) {
    outBatchDims[static_cast<size_t>(d)] = output->sizeAt(d);
    batchTotal *= output->sizeAt(d);
  }

  // Extract bZp (scalar or length-N)
  std::vector<int32_t> bzpVec;
  int32_t bzpScalar = bShift;
  bool anyBzpNonZero = false;
  if (bZp != nullptr && !bZp->isEmpty() && bZp->lengthOf() > 0) {
    if (bZp->lengthOf() == 1) {
      bzpScalar = readScalarAsInt32(bZp, 0) + bShift;
      anyBzpNonZero = (bzpScalar != 0);
    } else {
      bzpVec.resize(static_cast<size_t>(N));
      for (LongType j = 0; j < N; ++j) {
        const int32_t v = readScalarAsInt32(bZp, j % bZp->lengthOf()) + bShift;
        bzpVec[static_cast<size_t>(j)] = v;
        if (v != 0) anyBzpNonZero = true;
      }
    }
  } else {
    anyBzpNonZero = (bzpScalar != 0);
  }

  // Extract bScale (scalar or length-N) and bias (scalar or length-N)
  std::vector<float> bScaleVec;
  float bScaleScalar = 1.0f;
  if (fusedFloat && bScale != nullptr && !bScale->isEmpty() && bScale->lengthOf() > 0) {
    if (bScale->lengthOf() == 1) {
      bScaleScalar = readScalarAsFloat(bScale, 0);
    } else {
      bScaleVec.resize(static_cast<size_t>(N));
      for (LongType j = 0; j < N; ++j) {
        bScaleVec[static_cast<size_t>(j)] = readScalarAsFloat(bScale, j % bScale->lengthOf());
      }
    }
  }

  std::vector<float> biasVec;
  float biasScalar = 0.0f;
  bool hasBiasScalar = false;
  if (fusedFloat && bias != nullptr && !bias->isEmpty() && bias->lengthOf() > 0) {
    if (bias->lengthOf() == 1) {
      biasScalar = readScalarAsFloat(bias, 0);
      hasBiasScalar = true;
    } else {
      biasVec.resize(static_cast<size_t>(N));
      for (LongType j = 0; j < N; ++j) {
        biasVec[static_cast<size_t>(j)] = readScalarAsFloat(bias, j % bias->lengthOf());
      }
    }
  }

  const bool aZpIsScalar = (aZp == nullptr || aZp->isEmpty() || aZp->lengthOf() <= 1);
  const int32_t aZpScalarVal = (aZp != nullptr && !aZp->isEmpty() && aZp->lengthOf() > 0)
                                   ? (readScalarAsInt32(aZp, 0) + aShift)
                                   : aShift;
  const bool aScaleIsScalar = (!fusedFloat || aScale == nullptr || aScale->isEmpty() || aScale->lengthOf() <= 1);
  const float aScaleScalarVal = (fusedFloat && aScale != nullptr && !aScale->isEmpty() && aScale->lengthOf() > 0)
                                    ? readScalarAsFloat(aScale, 0)
                                    : 1.0f;

  // Output host buffer
  const bool outContig = isContiguousCOrder(output) &&
                         (fusedFloat ? (output->dataType() == DataType::FLOAT32)
                                     : (output->dataType() == DataType::INT32));
  std::vector<int32_t> tmpOutI32;
  std::vector<float> tmpOutF32;
  int32_t* outI32Base = nullptr;
  float* outF32Base = nullptr;
  if (fusedFloat) {
    if (outContig) {
      outF32Base = static_cast<float*>(output->buffer());
    } else {
      tmpOutF32.resize(static_cast<size_t>(output->lengthOf()));
      outF32Base = tmpOutF32.data();
    }
  } else {
    if (outContig) {
      outI32Base = static_cast<int32_t*>(output->buffer());
    } else {
      tmpOutI32.resize(static_cast<size_t>(output->lengthOf()));
      outI32Base = tmpOutI32.data();
    }
  }

  // Fast path: 2D weight B [K, N] broadcast across all batch dims of A, scalar aZp & scalar aScale
  const bool bIs2D = (rankB == 2);
  const bool aContigByte = isContiguousCOrder(a) &&
                           (a->dataType() == DataType::UINT8 || a->dataType() == DataType::INT8);
  const bool bContigByte = isContiguousCOrder(b) &&
                           (b->dataType() == DataType::UINT8 || b->dataType() == DataType::INT8);

  if (bIs2D && bContigByte && aZpIsScalar && aScaleIsScalar) {
    const bool canCacheB = (b->dataBuffer() != nullptr && b->dataBuffer()->isConstant);
    PackedInt8Weight* packedB = getOrPackConstantWeight(
        static_cast<const uint8_t*>(b->buffer()), K, N, b->dataType(), 0, canCacheB, N, 1);

    const LongType totalM = batchTotal * M;
    const bool aMatchesBatch = (a->lengthOf() == totalM * K);

    thread_local std::vector<int8_t> aBuf;
    const int8_t* aS8Ptr = nullptr;
    if (aContigByte && aMatchesBatch && !aIsUint8 && K == Kpad) {
      aS8Ptr = static_cast<const int8_t*>(a->buffer());
    } else {
      aBuf.resize(static_cast<size_t>(totalM * Kpad));
      if (aContigByte && aMatchesBatch) {
        const uint8_t* src = static_cast<const uint8_t*>(a->buffer());
        for (LongType row = 0; row < totalM; ++row) {
          copyRowToS8Padded(src + row * K, aBuf.data() + row * Kpad, K, Kpad, aIsUint8);
        }
      } else {
        std::vector<LongType> aCoords(static_cast<size_t>(rankA), 0);
        for (LongType bi = 0; bi < batchTotal; ++bi) {
          LongType rem = bi;
          for (int d = numBatchDims - 1; d >= 0; --d) {
            const LongType c = rem % outBatchDims[static_cast<size_t>(d)];
            rem /= outBatchDims[static_cast<size_t>(d)];
            const int ad = d - (numBatchDims - (rankA - 2));
            if (ad >= 0) {
              aCoords[static_cast<size_t>(ad)] = (a->sizeAt(ad) == 1) ? 0 : c;
            }
          }
          for (LongType mi = 0; mi < M; ++mi) {
            if (rankA >= 2) aCoords[static_cast<size_t>(rankA - 2)] = mi;
            int8_t* dstRow = aBuf.data() + (bi * M + mi) * Kpad;
            for (LongType ki = 0; ki < K; ++ki) {
              aCoords[static_cast<size_t>(rankA - 1)] = ki;
              const LongType off = logicalIndex(a, aCoords);
              const int32_t v = static_cast<int32_t>(a->e<int64_t>(off)) + aShift;
              dstRow[ki] = static_cast<int8_t>(v);
            }
            if (Kpad > K) std::memset(dstRow + K, 0, static_cast<size_t>(Kpad - K));
          }
        }
      }
      aS8Ptr = aBuf.data();
    }

    std::vector<int32_t> rowSums;
    if (anyBzpNonZero) {
      computeRowSumsS8(aS8Ptr, totalM, K, Kpad, rowSums);
    }

    GemmEpilogue ep;
    ep.fusedFloat = fusedFloat;
    ep.rowMajorOut = true;
    ep.outColStride = N;
    ep.outI32 = outI32Base;
    ep.outF32 = outF32Base;
    ep.azpScalar = aZpScalarVal;
    ep.bzpCol = bzpVec.empty() ? nullptr : bzpVec.data();
    ep.bzpScalar = bzpScalar;
    ep.rowSumA = rowSums.empty() ? nullptr : rowSums.data();
    ep.aScaleScalar = aScaleScalarVal;
    ep.bScaleCol = bScaleVec.empty() ? nullptr : bScaleVec.data();
    ep.bScaleScalar = bScaleScalar;
    ep.biasCol = biasVec.empty() ? nullptr : biasVec.data();
    ep.biasScalar = biasScalar;
    ep.hasBiasScalar = hasBiasScalar;

    runGemmS8S8S32(aS8Ptr, totalM, K, Kpad, packedB, ep);
    packedB->release();
  } else {
    // General batched / per-row aZp / per-row aScale / non-contiguous B path
    std::vector<int8_t> aSlice(static_cast<size_t>(M * Kpad));
    std::vector<uint8_t> bSlice(static_cast<size_t>(K * N));
    std::vector<int32_t> rowSums;
    std::vector<int32_t> azpRow;
    std::vector<float> aScaleRow;
    std::vector<LongType> aCoords(static_cast<size_t>(rankA), 0);
    std::vector<LongType> bCoords(static_cast<size_t>(rankB), 0);

    PackedInt8Weight* sharedB = nullptr;
    if (rankB == 2 && bContigByte) {
      const bool canCacheB = (b->dataBuffer() != nullptr && b->dataBuffer()->isConstant);
      sharedB = getOrPackConstantWeight(static_cast<const uint8_t*>(b->buffer()), K, N,
                                        b->dataType(), 0, canCacheB, N, 1);
    }

    for (LongType bi = 0; bi < batchTotal; ++bi) {
      LongType rem = bi;
      for (int d = numBatchDims - 1; d >= 0; --d) {
        const LongType c = rem % outBatchDims[static_cast<size_t>(d)];
        rem /= outBatchDims[static_cast<size_t>(d)];
        const int ad = d - (numBatchDims - std::max(0, rankA - 2));
        if (ad >= 0 && ad < rankA - 2) aCoords[static_cast<size_t>(ad)] = (a->sizeAt(ad) == 1) ? 0 : c;
        const int bd = d - (numBatchDims - std::max(0, rankB - 2));
        if (bd >= 0 && bd < rankB - 2) bCoords[static_cast<size_t>(bd)] = (b->sizeAt(bd) == 1) ? 0 : c;
      }

      for (LongType mi = 0; mi < M; ++mi) {
        if (rankA >= 2) aCoords[static_cast<size_t>(rankA - 2)] = mi;
        int8_t* dstRow = aSlice.data() + mi * Kpad;
        for (LongType ki = 0; ki < K; ++ki) {
          aCoords[static_cast<size_t>(rankA - 1)] = ki;
          const LongType off = logicalIndex(a, aCoords);
          dstRow[ki] = static_cast<int8_t>(static_cast<int32_t>(a->e<int64_t>(off)) + aShift);
        }
        if (Kpad > K) std::memset(dstRow + K, 0, static_cast<size_t>(Kpad - K));
      }

      PackedInt8Weight* curB = sharedB;
      if (curB == nullptr) {
        for (LongType ki = 0; ki < K; ++ki) {
          if (rankB >= 2) bCoords[static_cast<size_t>(rankB - 2)] = ki;
          for (LongType ni = 0; ni < N; ++ni) {
            bCoords[static_cast<size_t>(rankB - 1)] = ni;
            const LongType off = logicalIndex(b, bCoords);
            bSlice[static_cast<size_t>(ki * N + ni)] = static_cast<uint8_t>(b->e<int64_t>(off));
          }
        }
        curB = packBMatrixKN(bSlice.data(), K, N, bIsUint8, N, 1);
      }

      if (!aZpIsScalar) {
        azpRow.resize(static_cast<size_t>(M));
        for (LongType mi = 0; mi < M; ++mi) {
          const LongType idx = (bi * M + mi) % aZp->lengthOf();
          azpRow[static_cast<size_t>(mi)] = readScalarAsInt32(aZp, idx) + aShift;
        }
      }
      if (fusedFloat && !aScaleIsScalar) {
        aScaleRow.resize(static_cast<size_t>(M));
        for (LongType mi = 0; mi < M; ++mi) {
          const LongType idx = (bi * M + mi) % aScale->lengthOf();
          aScaleRow[static_cast<size_t>(mi)] = readScalarAsFloat(aScale, idx);
        }
      }
      if (anyBzpNonZero) {
        computeRowSumsS8(aSlice.data(), M, K, Kpad, rowSums);
      }

      GemmEpilogue ep;
      ep.fusedFloat = fusedFloat;
      ep.rowMajorOut = true;
      ep.outColStride = N;
      ep.outI32 = outI32Base ? (outI32Base + bi * M * N) : nullptr;
      ep.outF32 = outF32Base ? (outF32Base + bi * M * N) : nullptr;
      ep.azpRow = aZpIsScalar ? nullptr : azpRow.data();
      ep.azpScalar = aZpScalarVal;
      ep.bzpCol = bzpVec.empty() ? nullptr : bzpVec.data();
      ep.bzpScalar = bzpScalar;
      ep.rowSumA = rowSums.empty() ? nullptr : rowSums.data();
      ep.aScaleRow = (!fusedFloat || aScaleIsScalar) ? nullptr : aScaleRow.data();
      ep.aScaleScalar = aScaleScalarVal;
      ep.bScaleCol = bScaleVec.empty() ? nullptr : bScaleVec.data();
      ep.bScaleScalar = bScaleScalar;
      ep.biasCol = biasVec.empty() ? nullptr : biasVec.data();
      ep.biasScalar = biasScalar;
      ep.hasBiasScalar = hasBiasScalar;

      runGemmS8S8S32(aSlice.data(), M, K, Kpad, curB, ep);
      if (curB != sharedB) curB->release();
    }
    if (sharedB != nullptr) sharedB->release();
  }

  if (!outContig) {
    const LongType total = output->lengthOf();
    if (fusedFloat) {
      for (LongType idx = 0; idx < total; ++idx) output->p(idx, tmpOutF32[static_cast<size_t>(idx)]);
    } else {
      for (LongType idx = 0; idx < total; ++idx) output->p(idx, tmpOutI32[static_cast<size_t>(idx)]);
    }
  }
  output->tickWriteHost();
}

// ============================================================================
// 3. ConvInteger (1D NCW / 2D NCHW + cache-tiled parallel im2col+GEMM + epilogue)
// ============================================================================

void convInteger(LaunchContext* /*context*/,
                 NDArray* x,
                 NDArray* w,
                 NDArray* xZp,
                 NDArray* wZp,
                 NDArray* xScale,
                 NDArray* wScale,
                 NDArray* bias,
                 NDArray* output,
                 int spatialDims,
                 LongType kH, LongType kW,
                 LongType sH, LongType sW,
                 LongType pTop, LongType pLeft,
                 LongType pBottom, LongType pRight,
                 LongType dH, LongType dW,
                 LongType group) {
  (void)pBottom;
  (void)pRight;
  x->syncToHost();
  w->syncToHost();
  if (xZp != nullptr) xZp->syncToHost();
  if (wZp != nullptr) wZp->syncToHost();
  if (xScale != nullptr) xScale->syncToHost();
  if (wScale != nullptr) wScale->syncToHost();
  if (bias != nullptr) bias->syncToHost();

  if (output->lengthOf() == 0) {
    output->tickWriteHost();
    return;
  }

  const LongType batch = x->sizeAt(0);
  const LongType cIn = x->sizeAt(1);
  const LongType inH = (spatialDims == 2) ? x->sizeAt(2) : 1;
  const LongType inW = (spatialDims == 2) ? x->sizeAt(3) : x->sizeAt(2);
  const LongType cOut = w->sizeAt(0);
  const LongType cInPerGroup = cIn / group;
  const LongType cOutPerGroup = cOut / group;
  const LongType outH = (spatialDims == 2) ? output->sizeAt(2) : 1;
  const LongType outW = (spatialDims == 2) ? output->sizeAt(3) : output->sizeAt(2);
  const LongType M = outH * outW;
  const LongType K = cInPerGroup * kH * kW;
  const LongType Kpad = roundUpK(K);

  const bool fusedFloat = (xScale != nullptr && wScale != nullptr);
  const bool xIsUint8 = (x->dataType() == DataType::UINT8);
  const bool wIsUint8 = (w->dataType() == DataType::UINT8);
  const int32_t xShift = xIsUint8 ? -128 : 0;
  const int32_t wShift = wIsUint8 ? -128 : 0;

  const int32_t xZpEff = readScalarAsInt32(xZp, 0) + xShift;
  const int8_t padS8 = static_cast<int8_t>(std::max<int32_t>(-128, std::min<int32_t>(127, xZpEff)));

  // Extract wZp (scalar or [cOut])
  std::vector<int32_t> wzpVec(static_cast<size_t>(cOut), wShift);
  bool anyWzpNonZero = false;
  if (wZp != nullptr && !wZp->isEmpty() && wZp->lengthOf() > 0) {
    for (LongType oc = 0; oc < cOut; ++oc) {
      const int32_t v = readScalarAsInt32(wZp, (wZp->lengthOf() == 1) ? 0 : (oc % wZp->lengthOf())) + wShift;
      wzpVec[static_cast<size_t>(oc)] = v;
      if (v != 0) anyWzpNonZero = true;
    }
  } else {
    anyWzpNonZero = (wShift != 0);
  }

  // Extract scales & bias
  const float xScaleVal = fusedFloat ? readScalarAsFloat(xScale, 0) : 1.0f;
  std::vector<float> wScaleVec;
  if (fusedFloat) {
    wScaleVec.resize(static_cast<size_t>(cOut));
    for (LongType oc = 0; oc < cOut; ++oc) {
      wScaleVec[static_cast<size_t>(oc)] =
          readScalarAsFloat(wScale, (wScale->lengthOf() == 1) ? 0 : (oc % wScale->lengthOf()));
    }
  }
  std::vector<float> biasVec;
  if (fusedFloat && bias != nullptr && !bias->isEmpty() && bias->lengthOf() > 0) {
    biasVec.resize(static_cast<size_t>(cOut));
    for (LongType oc = 0; oc < cOut; ++oc) {
      biasVec[static_cast<size_t>(oc)] =
          readScalarAsFloat(bias, (bias->lengthOf() == 1) ? 0 : (oc % bias->lengthOf()));
    }
  }

  // Contiguous host access for X (raw bytes — XOR 0x80 fused into per-tile im2col!) and W
  std::vector<uint8_t> xCopy;
  const uint8_t* xBase = nullptr;
  bool xBufIsUint8 = xIsUint8;
  if (isContiguousCOrder(x) && (x->dataType() == DataType::UINT8 || x->dataType() == DataType::INT8)) {
    xBase = static_cast<const uint8_t*>(x->buffer());
  } else {
    xCopy.resize(static_cast<size_t>(x->lengthOf()));
    for (LongType i = 0; i < x->lengthOf(); ++i) {
      xCopy[static_cast<size_t>(i)] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int32_t>(x->e<int64_t>(i)) + xShift));
    }
    xBase = xCopy.data();
    xBufIsUint8 = false;
  }

  std::vector<uint8_t> wCopy;
  const uint8_t* wBase = nullptr;
  const bool wContigByte = isContiguousCOrder(w) &&
                           (w->dataType() == DataType::UINT8 || w->dataType() == DataType::INT8);
  if (wContigByte) {
    wBase = static_cast<const uint8_t*>(w->buffer());
  } else {
    wCopy.resize(static_cast<size_t>(w->lengthOf()));
    for (LongType i = 0; i < w->lengthOf(); ++i) {
      wCopy[static_cast<size_t>(i)] = static_cast<uint8_t>(w->e<int64_t>(i));
    }
    wBase = wCopy.data();
  }
  const bool canCacheW = wContigByte && (w->dataBuffer() != nullptr && w->dataBuffer()->isConstant);

  const bool outContig = isContiguousCOrder(output) &&
                         (fusedFloat ? (output->dataType() == DataType::FLOAT32)
                                     : (output->dataType() == DataType::INT32));
  std::vector<int32_t> tmpOutI32;
  std::vector<float> tmpOutF32;
  int32_t* outI32Base = nullptr;
  float* outF32Base = nullptr;
  if (fusedFloat) {
    if (outContig) {
      outF32Base = static_cast<float*>(output->buffer());
    } else {
      tmpOutF32.resize(static_cast<size_t>(output->lengthOf()));
      outF32Base = tmpOutF32.data();
    }
  } else {
    if (outContig) {
      outI32Base = static_cast<int32_t*>(output->buffer());
    } else {
      tmpOutI32.resize(static_cast<size_t>(output->lengthOf()));
      outI32Base = tmpOutI32.data();
    }
  }

  const LongType numMTiles = (M + kConvTileM - 1) / kConvTileM;
  const LongType macsPerGroup = M * cOutPerGroup * std::max<LongType>(K, 1);
  const int nThreads = effectiveQuantThreads(macsPerGroup, 65536);

  for (LongType g = 0; g < group; ++g) {
    const uint8_t* wGroupPtr = wBase + g * cOutPerGroup * K;
    PackedInt8Weight* packedW = getOrPackConstantWeight(
        wGroupPtr, K, cOutPerGroup, w->dataType(), 1, canCacheW, K, 1);

    for (LongType n = 0; n < batch; ++n) {
      const uint8_t* xGroup = xBase + (n * cIn + g * cInPerGroup) * inH * inW;
      const LongType outGroupOffset = (n * cOut + g * cOutPerGroup) * M;

      GemmEpilogue baseEp;
      baseEp.fusedFloat = fusedFloat;
      baseEp.rowMajorOut = false;  // direct write to [cOutPerGroup, M] == NCW / NCHW!
      baseEp.outColStride = M;
      baseEp.outI32 = outI32Base ? (outI32Base + outGroupOffset) : nullptr;
      baseEp.outF32 = outF32Base ? (outF32Base + outGroupOffset) : nullptr;
      baseEp.azpScalar = xZpEff;
      baseEp.bzpCol = wzpVec.data() + g * cOutPerGroup;
      baseEp.bzpScalar = 0;
      baseEp.aScaleScalar = xScaleVal;
      baseEp.bScaleCol = wScaleVec.empty() ? nullptr : (wScaleVec.data() + g * cOutPerGroup);
      baseEp.bScaleScalar = 1.0f;
      baseEp.biasCol = biasVec.empty() ? nullptr : (biasVec.data() + g * cOutPerGroup);
      baseEp.biasScalar = 0.0f;
      baseEp.hasBiasScalar = false;

      if (nThreads > 1 && numMTiles >= nThreads) {
        // Large-M path (Kokoro decoder/generator Conv1D M=200..40,000):
        // Parallelize across MC=64 M-tiles via Threads::parallel_tad!
        // Each thread builds ONLY a tiny L2-hot tileCol[<=64 * Kpad] (~360 KB max — zero 225 MB alloc!)
        // and immediately executes all N-panels while tileCol stays resident in L2 cache.
        const int actualThreads = static_cast<int>(std::min<LongType>(nThreads, numMTiles));
        samediff::Threads::parallel_tad(
            [&](uint64_t /*tid*/, int64_t tileStart, int64_t tileStop, int64_t /*inc*/) {
              thread_local std::vector<int8_t> tileCol;
              thread_local std::vector<int32_t> tileRowSums;
              for (int64_t ti = tileStart; ti < tileStop; ++ti) {
                const LongType mBegin = static_cast<LongType>(ti) * kConvTileM;
                const LongType mEnd = std::min<LongType>(mBegin + kConvTileM, M);
                const LongType tileM = mEnd - mBegin;
                if (tileM <= 0) continue;
                tileCol.resize(static_cast<size_t>(tileM * Kpad));
                buildConvIm2ColTileS8(xGroup, spatialDims, cInPerGroup, inH, inW, outH, outW,
                                      kH, kW, sH, sW, pTop, pLeft, dH, dW,
                                      mBegin, mEnd, K, Kpad, padS8, xBufIsUint8, tileCol.data());
                GemmEpilogue ep = baseEp;
                ep.outI32 = baseEp.outI32 ? (baseEp.outI32 + mBegin) : nullptr;
                ep.outF32 = baseEp.outF32 ? (baseEp.outF32 + mBegin) : nullptr;
                if (anyWzpNonZero) {
                  computeRowSumsS8(tileCol.data(), tileM, K, Kpad, tileRowSums);
                  ep.rowSumA = tileRowSums.data();
                } else {
                  ep.rowSumA = nullptr;
                }
                gemmPanelS8S8S32(tileCol.data(), tileM, K, Kpad, packedW, 0, packedW->numPanels, ep);
              }
            },
            0, numMTiles, 1, actualThreads);
      } else if (nThreads > 1 && packedW->numPanels >= 2) {
        // Small-M path (e.g. text encoder M=44): build single compact tileCol[M * Kpad] once,
        // then parallelize across N-panels via Threads::parallel_tad.
        thread_local std::vector<int8_t> smallCol;
        thread_local std::vector<int32_t> smallRowSums;
        smallCol.resize(static_cast<size_t>(M * Kpad));
        buildConvIm2ColTileS8(xGroup, spatialDims, cInPerGroup, inH, inW, outH, outW,
                              kH, kW, sH, sW, pTop, pLeft, dH, dW,
                              0, M, K, Kpad, padS8, xBufIsUint8, smallCol.data());
        GemmEpilogue ep = baseEp;
        if (anyWzpNonZero) {
          computeRowSumsS8(smallCol.data(), M, K, Kpad, smallRowSums);
          ep.rowSumA = smallRowSums.data();
        }
        const int8_t* smallColPtr = smallCol.data();
        const int actualThreads = static_cast<int>(std::min<LongType>(nThreads, packedW->numPanels));
        samediff::Threads::parallel_tad(
            [&](uint64_t /*tid*/, int64_t pStart, int64_t pStop, int64_t /*inc*/) {
              gemmPanelS8S8S32(smallColPtr, M, K, Kpad, packedW,
                               static_cast<LongType>(pStart), static_cast<LongType>(pStop), ep);
            },
            0, packedW->numPanels, 1, actualThreads);
      } else {
        // Serial cache-tiled path (still MC=64 L2-tiled, zero large im2col alloc!)
        thread_local std::vector<int8_t> tileCol;
        thread_local std::vector<int32_t> tileRowSums;
        for (LongType ti = 0; ti < numMTiles; ++ti) {
          const LongType mBegin = ti * kConvTileM;
          const LongType mEnd = std::min<LongType>(mBegin + kConvTileM, M);
          const LongType tileM = mEnd - mBegin;
          tileCol.resize(static_cast<size_t>(tileM * Kpad));
          buildConvIm2ColTileS8(xGroup, spatialDims, cInPerGroup, inH, inW, outH, outW,
                                kH, kW, sH, sW, pTop, pLeft, dH, dW,
                                mBegin, mEnd, K, Kpad, padS8, xBufIsUint8, tileCol.data());
          GemmEpilogue ep = baseEp;
          ep.outI32 = baseEp.outI32 ? (baseEp.outI32 + mBegin) : nullptr;
          ep.outF32 = baseEp.outF32 ? (baseEp.outF32 + mBegin) : nullptr;
          if (anyWzpNonZero) {
            computeRowSumsS8(tileCol.data(), tileM, K, Kpad, tileRowSums);
            ep.rowSumA = tileRowSums.data();
          }
          gemmPanelS8S8S32(tileCol.data(), tileM, K, Kpad, packedW, 0, packedW->numPanels, ep);
        }
      }
    }

    packedW->release();
  }

  if (!outContig) {
    const LongType total = output->lengthOf();
    if (fusedFloat) {
      for (LongType idx = 0; idx < total; ++idx) output->p(idx, tmpOutF32[static_cast<size_t>(idx)]);
    } else {
      for (LongType idx = 0; idx < total; ++idx) output->p(idx, tmpOutI32[static_cast<size_t>(idx)]);
    }
  }
  output->tickWriteHost();
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
