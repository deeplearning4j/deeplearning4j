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
// Layout: N-panels of width NR=8, each panel is [K, 8] int8_t row-major.
// Also precomputes colSumB[j] = sum_{k=0..K-1} B_s8[k, j].
// Thread-safe via intrusive atomic refcount (no shared_ptr).
// ============================================================================

constexpr int kPanelNR = 8;

struct PackedInt8Weight {
  std::atomic<int> refs{1};
  LongType K = 0;
  LongType N = 0;
  LongType numPanels = 0;
  std::vector<int8_t> packed;   // [numPanels * K * kPanelNR]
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
  w->N = N;
  w->numPanels = (N + kPanelNR - 1) / kPanelNR;
  w->packed.assign(static_cast<size_t>(w->numPanels * K * kPanelNR), 0);
  w->colSum.assign(static_cast<size_t>(N), 0);

  const uint8_t xorMask = isUint8 ? 0x80u : 0x00u;
  for (LongType p = 0; p < w->numPanels; ++p) {
    const LongType j0 = p * kPanelNR;
    const LongType jEnd = std::min<LongType>(j0 + kPanelNR, N);
    const LongType panelCols = jEnd - j0;
    int8_t* dst = w->packed.data() + p * K * kPanelNR;
    int32_t sums[kPanelNR] = {0, 0, 0, 0, 0, 0, 0, 0};

    if (strideN == 1) {
      for (LongType k = 0; k < K; ++k) {
        const uint8_t* row = raw + k * strideK + j0;
        int8_t* dp = dst + k * kPanelNR;
        for (LongType c = 0; c < panelCols; ++c) {
          const int8_t v = static_cast<int8_t>(row[c] ^ xorMask);
          dp[c] = v;
          sums[c] += static_cast<int32_t>(v);
        }
      }
    } else {
      for (LongType k = 0; k < K; ++k) {
        int8_t* dp = dst + k * kPanelNR;
        for (LongType c = 0; c < panelCols; ++c) {
          const int8_t v = static_cast<int8_t>(raw[k * strideK + (j0 + c) * strideN] ^ xorMask);
          dp[c] = v;
          sums[c] += static_cast<int32_t>(v);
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
  // raw is [N, K] contiguous row-major; transpose-pack into [numPanels, K, kPanelNR]
  auto* w = new PackedInt8Weight();
  w->K = K;
  w->N = N;
  w->numPanels = (N + kPanelNR - 1) / kPanelNR;
  w->packed.assign(static_cast<size_t>(w->numPanels * K * kPanelNR), 0);
  w->colSum.assign(static_cast<size_t>(N), 0);

  const uint8_t xorMask = isUint8 ? 0x80u : 0x00u;
  for (LongType p = 0; p < w->numPanels; ++p) {
    const LongType j0 = p * kPanelNR;
    const LongType jEnd = std::min<LongType>(j0 + kPanelNR, N);
    const LongType panelCols = jEnd - j0;
    int8_t* dst = w->packed.data() + p * K * kPanelNR;
    for (LongType c = 0; c < panelCols; ++c) {
      const uint8_t* srcRow = raw + (j0 + c) * K;
      int32_t sum = 0;
      for (LongType k = 0; k < K; ++k) {
        const int8_t v = static_cast<int8_t>(srcRow[k] ^ xorMask);
        dst[k * kPanelNR + c] = v;
        sum += static_cast<int32_t>(v);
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
// Core u8 x s8 -> s32 GEMM microkernel (4x8 panel) + optional FP32 epilogue
//
// Computes for each (i in 0..M-1, j in 0..N-1):
//   acc = sum_{k=0..K-1} A_u8[i, k] * B_s8[k, j]
//       - azp[i] * colSumB[j] - bzp[j] * rowSumA[i] + K * azp[i] * bzp[j]
// Output layout:
//   rowMajorOut == true  -> out[i * N + j]
//   rowMajorOut == false -> out[j * M + i]  (direct NCW/NCHW [Cout, outPos] write!)
// ============================================================================

struct GemmEpilogue {
  bool fusedFloat = false;
  bool rowMajorOut = true;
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

static SD_INLINE void storeCell(const GemmEpilogue& ep, LongType M, LongType N, LongType K,
                                LongType i, LongType j, int32_t dot, int32_t colSumBj) {
  const int32_t azp = ep.azpRow ? ep.azpRow[i] : ep.azpScalar;
  const int32_t bzp = ep.bzpCol ? ep.bzpCol[j] : ep.bzpScalar;
  int32_t val = dot - azp * colSumBj;
  if (bzp != 0) {
    val -= bzp * ep.rowSumA[i] - static_cast<int32_t>(K) * azp * bzp;
  }
  const LongType outIdx = ep.rowMajorOut ? (i * N + j) : (j * M + i);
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

static void gemmPanelU8S8S32(const uint8_t* A, LongType M, LongType K,
                             const PackedInt8Weight* W,
                             LongType panelBegin, LongType panelEnd,
                             const GemmEpilogue& ep) {
  const LongType N = W->N;
  const int8_t* packedBase = W->packed.data();
  const int32_t* colSum = W->colSum.data();

  // Block M in MC=64 chunks so A[iBlock..iBlock+64, 0..K] stays hot in L2 cache across all N-panels
  // (critical on Raspberry Pi 4B's 1 MB L2 when Conv1D M=1000, K=3584, 64 N-panels).
  constexpr LongType kBlockMC = 64;
  for (LongType iBlock = 0; iBlock < M; iBlock += kBlockMC) {
    const LongType iBlockEnd = std::min<LongType>(iBlock + kBlockMC, M);

  for (LongType p = panelBegin; p < panelEnd; ++p) {
    const LongType j0 = p * kPanelNR;
    const LongType jEnd = std::min<LongType>(j0 + kPanelNR, N);
    const LongType cols = jEnd - j0;
    const int8_t* Bpanel = packedBase + p * K * kPanelNR;

    LongType i = iBlock;
    for (; i + 4 <= iBlockEnd; i += 4) {
      const uint8_t* a0 = A + (i + 0) * K;
      const uint8_t* a1 = A + (i + 1) * K;
      const uint8_t* a2 = A + (i + 2) * K;
      const uint8_t* a3 = A + (i + 3) * K;
      int32_t acc[4][kPanelNR];

#if defined(__aarch64__)
      int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0);
      int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0);
      int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0);
      int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0);

      LongType k = 0;
      const int8_t* bp = Bpanel;
      // Pure-NEON 8-step K unroll: load 8 bytes of each A row into NEON regs once (ZERO GP-to-NEON transfers!)
      // and accumulate directly into int32x4 via vmlal_lane_s16 (exact, zero 16-bit saturation).
      for (; k + 8 <= K; k += 8) {
        const int16x8_t a0v = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(a0 + k)));
        const int16x8_t a1v = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(a1 + k)));
        const int16x8_t a2v = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(a2 + k)));
        const int16x8_t a3v = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(a3 + k)));
        const int16x4_t a0l = vget_low_s16(a0v), a0h = vget_high_s16(a0v);
        const int16x4_t a1l = vget_low_s16(a1v), a1h = vget_high_s16(a1v);
        const int16x4_t a2l = vget_low_s16(a2v), a2h = vget_high_s16(a2v);
        const int16x4_t a3l = vget_low_s16(a3v), a3h = vget_high_s16(a3v);

#define ONNX_Q_MAC_LANE(OFF, A0R, A1R, A2R, A3R, LANE) do { \
          const int16x8_t b16 = vmovl_s8(vld1_s8(bp + (OFF) * kPanelNR)); \
          const int16x4_t bLo = vget_low_s16(b16); \
          const int16x4_t bHi = vget_high_s16(b16); \
          c00 = vmlal_lane_s16(c00, bLo, (A0R), (LANE)); \
          c01 = vmlal_lane_s16(c01, bHi, (A0R), (LANE)); \
          c10 = vmlal_lane_s16(c10, bLo, (A1R), (LANE)); \
          c11 = vmlal_lane_s16(c11, bHi, (A1R), (LANE)); \
          c20 = vmlal_lane_s16(c20, bLo, (A2R), (LANE)); \
          c21 = vmlal_lane_s16(c21, bHi, (A2R), (LANE)); \
          c30 = vmlal_lane_s16(c30, bLo, (A3R), (LANE)); \
          c31 = vmlal_lane_s16(c31, bHi, (A3R), (LANE)); \
        } while (0)

        ONNX_Q_MAC_LANE(0, a0l, a1l, a2l, a3l, 0);
        ONNX_Q_MAC_LANE(1, a0l, a1l, a2l, a3l, 1);
        ONNX_Q_MAC_LANE(2, a0l, a1l, a2l, a3l, 2);
        ONNX_Q_MAC_LANE(3, a0l, a1l, a2l, a3l, 3);
        ONNX_Q_MAC_LANE(4, a0h, a1h, a2h, a3h, 0);
        ONNX_Q_MAC_LANE(5, a0h, a1h, a2h, a3h, 1);
        ONNX_Q_MAC_LANE(6, a0h, a1h, a2h, a3h, 2);
        ONNX_Q_MAC_LANE(7, a0h, a1h, a2h, a3h, 3);
#undef ONNX_Q_MAC_LANE
        bp += 8 * kPanelNR;
      }
      for (; k < K; ++k, bp += kPanelNR) {
        const int16x8_t b16 = vmovl_s8(vld1_s8(bp));
        const int16x4_t bLo = vget_low_s16(b16);
        const int16x4_t bHi = vget_high_s16(b16);
        const int16_t v0 = static_cast<int16_t>(a0[k]);
        const int16_t v1 = static_cast<int16_t>(a1[k]);
        const int16_t v2 = static_cast<int16_t>(a2[k]);
        const int16_t v3 = static_cast<int16_t>(a3[k]);
        c00 = vmlal_n_s16(c00, bLo, v0);
        c01 = vmlal_n_s16(c01, bHi, v0);
        c10 = vmlal_n_s16(c10, bLo, v1);
        c11 = vmlal_n_s16(c11, bHi, v1);
        c20 = vmlal_n_s16(c20, bLo, v2);
        c21 = vmlal_n_s16(c21, bHi, v2);
        c30 = vmlal_n_s16(c30, bLo, v3);
        c31 = vmlal_n_s16(c31, bHi, v3);
      }
      vst1q_s32(&acc[0][0], c00); vst1q_s32(&acc[0][4], c01);
      vst1q_s32(&acc[1][0], c10); vst1q_s32(&acc[1][4], c11);
      vst1q_s32(&acc[2][0], c20); vst1q_s32(&acc[2][4], c21);
      vst1q_s32(&acc[3][0], c30); vst1q_s32(&acc[3][4], c31);
#elif defined(__AVX2__)
      __m256i c0 = _mm256_setzero_si256();
      __m256i c1 = _mm256_setzero_si256();
      __m256i c2 = _mm256_setzero_si256();
      __m256i c3 = _mm256_setzero_si256();
      const int8_t* bp = Bpanel;
      for (LongType k = 0; k < K; ++k, bp += kPanelNR) {
        const __m256i b32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp)));
        c0 = _mm256_add_epi32(c0, _mm256_mullo_epi32(b32, _mm256_set1_epi32(static_cast<int32_t>(a0[k]))));
        c1 = _mm256_add_epi32(c1, _mm256_mullo_epi32(b32, _mm256_set1_epi32(static_cast<int32_t>(a1[k]))));
        c2 = _mm256_add_epi32(c2, _mm256_mullo_epi32(b32, _mm256_set1_epi32(static_cast<int32_t>(a2[k]))));
        c3 = _mm256_add_epi32(c3, _mm256_mullo_epi32(b32, _mm256_set1_epi32(static_cast<int32_t>(a3[k]))));
      }
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc[0][0]), c0);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc[1][0]), c1);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc[2][0]), c2);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc[3][0]), c3);
#elif defined(__SSE2__)
      __m128i c00 = _mm_setzero_si128(), c01 = _mm_setzero_si128();
      __m128i c10 = _mm_setzero_si128(), c11 = _mm_setzero_si128();
      __m128i c20 = _mm_setzero_si128(), c21 = _mm_setzero_si128();
      __m128i c30 = _mm_setzero_si128(), c31 = _mm_setzero_si128();
      const __m128i vZero = _mm_setzero_si128();
      const int8_t* bp = Bpanel;
      // Exact u8 [0..255] * s8 [-128..127] = [-32640, 32385] fits 100% in signed int16 with zero overflow!
      for (LongType k = 0; k < K; ++k, bp += kPanelNR) {
        const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp));
        const __m128i b16 = _mm_unpacklo_epi8(raw8, _mm_cmpgt_epi8(vZero, raw8));
        const __m128i p0 = _mm_mullo_epi16(b16, _mm_set1_epi16(static_cast<int16_t>(a0[k])));
        const __m128i p1 = _mm_mullo_epi16(b16, _mm_set1_epi16(static_cast<int16_t>(a1[k])));
        const __m128i p2 = _mm_mullo_epi16(b16, _mm_set1_epi16(static_cast<int16_t>(a2[k])));
        const __m128i p3 = _mm_mullo_epi16(b16, _mm_set1_epi16(static_cast<int16_t>(a3[k])));
        const __m128i s0 = _mm_srai_epi16(p0, 15);
        const __m128i s1 = _mm_srai_epi16(p1, 15);
        const __m128i s2 = _mm_srai_epi16(p2, 15);
        const __m128i s3 = _mm_srai_epi16(p3, 15);
        c00 = _mm_add_epi32(c00, _mm_unpacklo_epi16(p0, s0));
        c01 = _mm_add_epi32(c01, _mm_unpackhi_epi16(p0, s0));
        c10 = _mm_add_epi32(c10, _mm_unpacklo_epi16(p1, s1));
        c11 = _mm_add_epi32(c11, _mm_unpackhi_epi16(p1, s1));
        c20 = _mm_add_epi32(c20, _mm_unpacklo_epi16(p2, s2));
        c21 = _mm_add_epi32(c21, _mm_unpackhi_epi16(p2, s2));
        c30 = _mm_add_epi32(c30, _mm_unpacklo_epi16(p3, s3));
        c31 = _mm_add_epi32(c31, _mm_unpackhi_epi16(p3, s3));
      }
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&acc[0][0]), c00);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&acc[0][4]), c01);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&acc[1][0]), c10);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&acc[1][4]), c11);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&acc[2][0]), c20);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&acc[2][4]), c21);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&acc[3][0]), c30);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&acc[3][4]), c31);
#else
      std::memset(acc, 0, sizeof(acc));
      const int8_t* bp = Bpanel;
      for (LongType k = 0; k < K; ++k, bp += kPanelNR) {
        const int32_t v0 = static_cast<int32_t>(a0[k]);
        const int32_t v1 = static_cast<int32_t>(a1[k]);
        const int32_t v2 = static_cast<int32_t>(a2[k]);
        const int32_t v3 = static_cast<int32_t>(a3[k]);
        for (int c = 0; c < kPanelNR; ++c) {
          const int32_t bv = static_cast<int32_t>(bp[c]);
          acc[0][c] += v0 * bv;
          acc[1][c] += v1 * bv;
          acc[2][c] += v2 * bv;
          acc[3][c] += v3 * bv;
        }
      }
#endif
      for (int r = 0; r < 4; ++r) {
        for (LongType c = 0; c < cols; ++c) {
          storeCell(ep, M, N, K, i + r, j0 + c, acc[r][c], colSum[j0 + c]);
        }
      }
    }

    for (; i < iBlockEnd; ++i) {
      const uint8_t* a0 = A + i * K;
      int32_t acc[kPanelNR];
#if defined(__aarch64__)
      int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0);
      const int8_t* bp = Bpanel;
      for (LongType k = 0; k < K; ++k, bp += kPanelNR) {
        const int16x8_t b16 = vmovl_s8(vld1_s8(bp));
        const int16_t v0 = static_cast<int16_t>(a0[k]);
        c00 = vmlal_n_s16(c00, vget_low_s16(b16), v0);
        c01 = vmlal_n_s16(c01, vget_high_s16(b16), v0);
      }
      vst1q_s32(&acc[0], c00);
      vst1q_s32(&acc[4], c01);
#elif defined(__SSE2__)
      __m128i c00 = _mm_setzero_si128(), c01 = _mm_setzero_si128();
      const __m128i vZero = _mm_setzero_si128();
      const int8_t* bp = Bpanel;
      for (LongType k = 0; k < K; ++k, bp += kPanelNR) {
        const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp));
        const __m128i b16 = _mm_unpacklo_epi8(raw8, _mm_cmpgt_epi8(vZero, raw8));
        const __m128i p0 = _mm_mullo_epi16(b16, _mm_set1_epi16(static_cast<int16_t>(a0[k])));
        const __m128i s0 = _mm_srai_epi16(p0, 15);
        c00 = _mm_add_epi32(c00, _mm_unpacklo_epi16(p0, s0));
        c01 = _mm_add_epi32(c01, _mm_unpackhi_epi16(p0, s0));
      }
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&acc[0]), c00);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&acc[4]), c01);
#else
      std::memset(acc, 0, sizeof(acc));
      const int8_t* bp = Bpanel;
      for (LongType k = 0; k < K; ++k, bp += kPanelNR) {
        const int32_t v0 = static_cast<int32_t>(a0[k]);
        for (int c = 0; c < kPanelNR; ++c) {
          acc[c] += v0 * static_cast<int32_t>(bp[c]);
        }
      }
#endif
      for (LongType c = 0; c < cols; ++c) {
        storeCell(ep, M, N, K, i, j0 + c, acc[c], colSum[j0 + c]);
      }
    }
  }
  }
}

static void runGemmU8S8S32(const uint8_t* A, LongType M, LongType K,
                           const PackedInt8Weight* W, const GemmEpilogue& ep) {
  const LongType numPanels = W->numPanels;
  if (M <= 0 || W->N <= 0 || numPanels <= 0) return;

  const LongType macs = M * W->N * std::max<LongType>(K, 1);
  const int nThreads = effectiveQuantThreads(macs, 131072);
  if (nThreads <= 1 || numPanels < 2) {
    gemmPanelU8S8S32(A, M, K, W, 0, numPanels, ep);
    return;
  }

  const int actualThreads = static_cast<int>(std::min<LongType>(nThreads, numPanels));
  samediff::Threads::parallel_for(
      [&](uint64_t /*thread_id*/, int64_t start, int64_t stop, int64_t /*inc*/) {
        gemmPanelU8S8S32(A, M, K, W, static_cast<LongType>(start), static_cast<LongType>(stop), ep);
      },
      0, numPanels, 1, actualThreads);
}

static void computeRowSumsU8(const uint8_t* A, LongType M, LongType K, std::vector<int32_t>& rowSums) {
  rowSums.resize(static_cast<size_t>(M));
  for (LongType i = 0; i < M; ++i) {
    const uint8_t* row = A + i * K;
    int32_t sum = 0;
    LongType k = 0;
#if defined(__aarch64__)
    uint32x4_t acc = vdupq_n_u32(0);
    for (; k + 16 <= K; k += 16) {
      const uint8x16_t v = vld1q_u8(row + k);
      const uint16x8_t s16 = vpaddlq_u8(v);
      acc = vpadalq_u16(acc, s16);
    }
    sum = static_cast<int32_t>(vaddvq_u32(acc));
#endif
    for (; k < K; ++k) sum += static_cast<int32_t>(row[k]);
    rowSums[static_cast<size_t>(i)] = sum;
  }
}

}  // namespace

// ============================================================================
// 1. DynamicQuantizeLinear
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

  // Pass 1: find min and max (clamped to include 0 per ONNX spec)
  float xMin = 0.0f;
  float xMax = 0.0f;
  LongType i = 0;
#if defined(__aarch64__)
  float32x4_t vmin0 = vdupq_n_f32(0.0f), vmin1 = vdupq_n_f32(0.0f);
  float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
  for (; i + 8 <= len; i += 8) {
    const float32x4_t v0 = vld1q_f32(xPtr + i);
    const float32x4_t v1 = vld1q_f32(xPtr + i + 4);
    vmin0 = vminq_f32(vmin0, v0);
    vmin1 = vminq_f32(vmin1, v1);
    vmax0 = vmaxq_f32(vmax0, v0);
    vmax1 = vmaxq_f32(vmax1, v1);
  }
  xMin = vminvq_f32(vminq_f32(vmin0, vmin1));
  xMax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
#endif
  for (; i < len; ++i) {
    const float v = xPtr[i];
    if (v < xMin) xMin = v;
    if (v > xMax) xMax = v;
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

  const int nThreads = effectiveQuantThreads(len, 65536);
  if (nThreads <= 1) {
    quantizeRange(0, len);
  } else {
    samediff::Threads::parallel_for(
        [&](uint64_t /*tid*/, int64_t start, int64_t stop, int64_t /*inc*/) {
          quantizeRange(static_cast<LongType>(start), static_cast<LongType>(stop));
        },
        0, len, 1, nThreads);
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
  const LongType N = (rankB >= 2) ? b->sizeAt(rankB - 1) : 1;

  if (output->lengthOf() == 0) {
    output->tickWriteHost();
    return;
  }

  const bool fusedFloat = (aScale != nullptr && bScale != nullptr);
  const bool aIsInt8 = (a->dataType() == DataType::INT8);
  const bool bIsUint8 = (b->dataType() == DataType::UINT8);
  const int32_t aShift = aIsInt8 ? 128 : 0;
  const int32_t bShift = bIsUint8 ? -128 : 0;

  // Compute batch dimensions (broadcasting leading dims)
  LongType batchTotal = 1;
  std::vector<LongType> outBatchDims;
  for (int d = 0; d < rankOut - 2; ++d) {
    outBatchDims.push_back(output->sizeAt(d));
    batchTotal *= output->sizeAt(d);
  }
  const int numBatchDims = static_cast<int>(outBatchDims.size());

  // Fast path: 2D B constant weight shared across all batch slices
  const bool aContigByte = isContiguousCOrder(a) &&
                           (a->dataType() == DataType::UINT8 || a->dataType() == DataType::INT8);
  const bool bContigByte = isContiguousCOrder(b) &&
                           (b->dataType() == DataType::UINT8 || b->dataType() == DataType::INT8);
  const bool outContig = isContiguousCOrder(output) &&
                         (fusedFloat ? (output->dataType() == DataType::FLOAT32)
                                     : (output->dataType() == DataType::INT32));

  // If output isn't contiguous or is non-standard dtype (e.g. HALF/DOUBLE in fused mode), use staging buffer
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

  // Extract bZp (scalar or [N])
  std::vector<int32_t> bzpVec;
  int32_t bzpScalar = bShift;
  bool anyBzpNonZero = (bzpScalar != 0);
  if (bZp != nullptr && !bZp->isEmpty() && bZp->lengthOf() > 0) {
    if (bZp->lengthOf() == 1) {
      bzpScalar = readScalarAsInt32(bZp, 0) + bShift;
      anyBzpNonZero = (bzpScalar != 0);
    } else {
      bzpVec.resize(static_cast<size_t>(N));
      anyBzpNonZero = false;
      for (LongType j = 0; j < N; ++j) {
        const int32_t v = readScalarAsInt32(bZp, j % bZp->lengthOf()) + bShift;
        bzpVec[static_cast<size_t>(j)] = v;
        if (v != 0) anyBzpNonZero = true;
      }
    }
  }

  // Extract bScale (scalar or [N]) and bias (scalar or [N])
  std::vector<float> bScaleVec;
  float bScaleScalar = 1.0f;
  if (fusedFloat) {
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

  // Extract aZp and aScale helpers
  const bool aZpIsScalar = (aZp == nullptr || aZp->isEmpty() || aZp->lengthOf() <= 1);
  const int32_t aZpScalarVal = aZpIsScalar ? (readScalarAsInt32(aZp, 0) + aShift) : aShift;
  const bool aScaleIsScalar = (!fusedFloat || aScale->lengthOf() <= 1);
  const float aScaleScalarVal = fusedFloat && aScaleIsScalar ? readScalarAsFloat(aScale, 0) : 1.0f;

  // Fast path: rankB == 2 and contiguous byte B (covers 100% of Kokoro/ALBERT/LLM MatMulInteger layers!)
  // When aZp and aScale are scalar and A is contiguous [..., M, K], collapse ALL batch dims into M_total = batchTotal * M!
  if (rankB == 2 && bContigByte && aZpIsScalar && aScaleIsScalar) {
    const LongType totalM = batchTotal * M;
    const bool canCacheB = (b->dataBuffer() != nullptr && b->dataBuffer()->isConstant);
    PackedInt8Weight* packedB = getOrPackConstantWeight(
        static_cast<const uint8_t*>(b->buffer()), K, N, b->dataType(), 0, canCacheB, N, 1);

    std::vector<uint8_t> aBuf;
    const uint8_t* aU8Ptr = nullptr;
    if (aContigByte && !aIsInt8 && a->lengthOf() == totalM * K) {
      aU8Ptr = static_cast<const uint8_t*>(a->buffer());
    } else {
      aBuf.resize(static_cast<size_t>(totalM * K));
      if (aContigByte && aIsInt8 && a->lengthOf() == totalM * K) {
        const uint8_t* src = static_cast<const uint8_t*>(a->buffer());
        for (LongType idx = 0; idx < totalM * K; ++idx) {
          aBuf[static_cast<size_t>(idx)] = src[idx] ^ 0x80u;
        }
      } else {
        // General broadcast / non-contiguous A extraction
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
            uint8_t* dstRow = aBuf.data() + (bi * M + mi) * K;
            for (LongType ki = 0; ki < K; ++ki) {
              aCoords[static_cast<size_t>(rankA - 1)] = ki;
              const LongType off = logicalIndex(a, aCoords);
              const int32_t v = static_cast<int32_t>(a->e<int64_t>(off)) + aShift;
              dstRow[ki] = static_cast<uint8_t>(v);
            }
          }
        }
      }
      aU8Ptr = aBuf.data();
    }

    std::vector<int32_t> rowSums;
    if (anyBzpNonZero) {
      computeRowSumsU8(aU8Ptr, totalM, K, rowSums);
    }

    GemmEpilogue ep;
    ep.fusedFloat = fusedFloat;
    ep.rowMajorOut = true;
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

    runGemmU8S8S32(aU8Ptr, totalM, K, packedB, ep);
    packedB->release();
  } else {
    // General batched / per-row aZp / per-row aScale / non-contiguous B path
    std::vector<uint8_t> aSlice(static_cast<size_t>(M * K));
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
        for (LongType ki = 0; ki < K; ++ki) {
          aCoords[static_cast<size_t>(rankA - 1)] = ki;
          const LongType off = logicalIndex(a, aCoords);
          aSlice[static_cast<size_t>(mi * K + ki)] =
              static_cast<uint8_t>(static_cast<int32_t>(a->e<int64_t>(off)) + aShift);
        }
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
        computeRowSumsU8(aSlice.data(), M, K, rowSums);
      }

      GemmEpilogue ep;
      ep.fusedFloat = fusedFloat;
      ep.rowMajorOut = true;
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

      runGemmU8S8S32(aSlice.data(), M, K, curB, ep);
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
// 3. ConvInteger (1D NCW / 2D NCHW + optional fused FP32 dequantize & bias)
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

  const bool fusedFloat = (xScale != nullptr && wScale != nullptr);
  const bool xIsInt8 = (x->dataType() == DataType::INT8);
  const bool wIsUint8 = (w->dataType() == DataType::UINT8);
  const int32_t xShift = xIsInt8 ? 128 : 0;
  const int32_t wShift = wIsUint8 ? -128 : 0;

  const int32_t xZpEff = readScalarAsInt32(xZp, 0) + xShift;
  const uint8_t padByte = static_cast<uint8_t>(std::max<int32_t>(0, std::min<int32_t>(255, xZpEff)));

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

  // Contiguous host access for X and W
  std::vector<uint8_t> xCopy;
  const uint8_t* xBase = nullptr;
  if (isContiguousCOrder(x) && (x->dataType() == DataType::UINT8 || x->dataType() == DataType::INT8)) {
    if (!xIsInt8) {
      xBase = static_cast<const uint8_t*>(x->buffer());
    } else {
      xCopy.resize(static_cast<size_t>(x->lengthOf()));
      const uint8_t* src = static_cast<const uint8_t*>(x->buffer());
      for (LongType i = 0; i < x->lengthOf(); ++i) xCopy[static_cast<size_t>(i)] = src[i] ^ 0x80u;
      xBase = xCopy.data();
    }
  } else {
    xCopy.resize(static_cast<size_t>(x->lengthOf()));
    for (LongType i = 0; i < x->lengthOf(); ++i) {
      xCopy[static_cast<size_t>(i)] = static_cast<uint8_t>(static_cast<int32_t>(x->e<int64_t>(i)) + xShift);
    }
    xBase = xCopy.data();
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

  // Compact 1-byte thread-local im2col buffer [M, K] (4x smaller than FP32 im2col, zero per-call malloc!)
  thread_local std::vector<uint8_t> colBuf;
  colBuf.resize(static_cast<size_t>(M * K));
  thread_local std::vector<int32_t> rowSums;

  for (LongType g = 0; g < group; ++g) {
    const uint8_t* wGroupPtr = wBase + g * cOutPerGroup * K;
    PackedInt8Weight* packedW = getOrPackConstantWeight(
        wGroupPtr, K, cOutPerGroup, w->dataType(), 1, canCacheW, K, 1);

    for (LongType n = 0; n < batch; ++n) {
      const uint8_t* xGroup = xBase + (n * cIn + g * cInPerGroup) * inH * inW;

      // Build 1-byte im2col [M, K] where col[pos, (ic*kH + kh)*kW + kw] = x[ic, ih, iw] or padByte
      if (spatialDims == 1) {
        if (kW == 1 && sW == 1 && pLeft == 0 && dW == 1 && inW == outW) {
          // Fast pointwise 1x1 transpose [cInPerGroup, M] -> [M, cInPerGroup]
          for (LongType ow = 0; ow < outW; ++ow) {
            uint8_t* dst = colBuf.data() + ow * cInPerGroup;
            for (LongType ic = 0; ic < cInPerGroup; ++ic) {
              dst[ic] = xGroup[ic * inW + ow];
            }
          }
        } else {
          for (LongType ow = 0; ow < outW; ++ow) {
            uint8_t* dst = colBuf.data() + ow * K;
            const LongType iwBase = ow * sW - pLeft;
            for (LongType ic = 0; ic < cInPerGroup; ++ic) {
              const uint8_t* xCh = xGroup + ic * inW;
              uint8_t* dstCh = dst + ic * kW;
              for (LongType kw = 0; kw < kW; ++kw) {
                const LongType iw = iwBase + kw * dW;
                dstCh[kw] = (iw >= 0 && iw < inW) ? xCh[iw] : padByte;
              }
            }
          }
        }
      } else {
        for (LongType oh = 0; oh < outH; ++oh) {
          const LongType ihBase = oh * sH - pTop;
          for (LongType ow = 0; ow < outW; ++ow) {
            const LongType iwBase = ow * sW - pLeft;
            uint8_t* dst = colBuf.data() + (oh * outW + ow) * K;
            for (LongType ic = 0; ic < cInPerGroup; ++ic) {
              const uint8_t* xCh = xGroup + ic * inH * inW;
              uint8_t* dstCh = dst + ic * kH * kW;
              for (LongType kh = 0; kh < kH; ++kh) {
                const LongType ih = ihBase + kh * dH;
                if (ih < 0 || ih >= inH) {
                  std::memset(dstCh + kh * kW, padByte, static_cast<size_t>(kW));
                } else {
                  const uint8_t* xRow = xCh + ih * inW;
                  for (LongType kw = 0; kw < kW; ++kw) {
                    const LongType iw = iwBase + kw * dW;
                    dstCh[kh * kW + kw] = (iw >= 0 && iw < inW) ? xRow[iw] : padByte;
                  }
                }
              }
            }
          }
        }
      }

      if (anyWzpNonZero) {
        computeRowSumsU8(colBuf.data(), M, K, rowSums);
      }

      const LongType outGroupOffset = (n * cOut + g * cOutPerGroup) * M;
      GemmEpilogue ep;
      ep.fusedFloat = fusedFloat;
      ep.rowMajorOut = false;  // direct write to [cOutPerGroup, M] == NCW / NCHW!
      ep.outI32 = outI32Base ? (outI32Base + outGroupOffset) : nullptr;
      ep.outF32 = outF32Base ? (outF32Base + outGroupOffset) : nullptr;
      ep.azpScalar = xZpEff;
      ep.bzpCol = wzpVec.data() + g * cOutPerGroup;
      ep.bzpScalar = 0;
      ep.rowSumA = rowSums.empty() ? nullptr : rowSums.data();
      ep.aScaleScalar = xScaleVal;
      ep.bScaleCol = wScaleVec.empty() ? nullptr : (wScaleVec.data() + g * cOutPerGroup);
      ep.bScaleScalar = 1.0f;
      ep.biasCol = biasVec.empty() ? nullptr : (biasVec.data() + g * cOutPerGroup);
      ep.biasScalar = 0.0f;
      ep.hasBiasScalar = false;

      runGemmU8S8S32(colBuf.data(), M, K, packedW, ep);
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
