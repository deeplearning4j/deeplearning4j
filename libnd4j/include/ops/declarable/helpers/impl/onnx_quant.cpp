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
constexpr LongType kWeightBlockKB = 32;  // 32 * 16 = 512 bytes (matches GEMM KC block!)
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
  bool noMinInt8 = true;        // true when every packed weight byte >= -127 (enables exact int16 pair-MAC)
  std::vector<int8_t> packed;   // [kb0_group, numPanels, kbLen, NR=4, 16] (sequential across panels!)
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
  bool allAboveMin = true;
  for (LongType p = 0; p < w->numPanels; ++p) {
    const LongType j0 = p * kPanelNR;
    const LongType jEnd = std::min<LongType>(j0 + kPanelNR, N);
    const LongType panelCols = jEnd - j0;
    int32_t sums[kPanelNR] = {0, 0, 0, 0};

    for (LongType kb0 = 0; kb0 < w->kBlocks; kb0 += kWeightBlockKB) {
      const LongType kbLen = std::min<LongType>(kWeightBlockKB, w->kBlocks - kb0);
      int8_t* dstPanelSlice = w->packed.data() + (kb0 * w->numPanels + p * kbLen) * (kPanelNR * kPackK);
      for (LongType kbLocal = 0; kbLocal < kbLen; ++kbLocal) {
        const LongType kb = kb0 + kbLocal;
        const LongType k0 = kb * kPackK;
        const LongType kEnd = std::min<LongType>(k0 + kPackK, K);
        const LongType kLen = kEnd - k0;
        int8_t* dstBlock = dstPanelSlice + kbLocal * (kPanelNR * kPackK);
        if (strideN == 1) {
          for (LongType kk = 0; kk < kLen; ++kk) {
            const uint8_t* row = raw + (k0 + kk) * strideK + j0;
            for (LongType c = 0; c < panelCols; ++c) {
              const int8_t v = static_cast<int8_t>(row[c] ^ xorMask);
              if (v == -128) allAboveMin = false;
              dstBlock[c * kPackK + kk] = v;
              sums[c] += static_cast<int32_t>(v);
            }
          }
        } else {
          for (LongType kk = 0; kk < kLen; ++kk) {
            for (LongType c = 0; c < panelCols; ++c) {
              const int8_t v = static_cast<int8_t>(raw[(k0 + kk) * strideK + (j0 + c) * strideN] ^ xorMask);
              if (v == -128) allAboveMin = false;
              dstBlock[c * kPackK + kk] = v;
              sums[c] += static_cast<int32_t>(v);
            }
          }
        }
      }
    }
    for (LongType c = 0; c < panelCols; ++c) {
      w->colSum[static_cast<size_t>(j0 + c)] = sums[c];
    }
  }
  w->noMinInt8 = allAboveMin;
  return w;
}

static PackedInt8Weight* packWMatrixNK(const uint8_t* raw, LongType N, LongType K, bool isUint8) {
  // raw is [N, K] contiguous row-major; pack in KC-blocked sequential-panel order
  // [kb0_group, numPanels, kbLen, NR=4, 16] with zero-padded K tail so Cortex-A72 streams B linearly.
  auto* w = new PackedInt8Weight();
  w->K = K;
  w->Kpad = roundUpK(K);
  w->kBlocks = w->Kpad / kPackK;
  w->N = N;
  w->numPanels = (N + kPanelNR - 1) / kPanelNR;
  w->packed.assign(static_cast<size_t>(w->numPanels * w->Kpad * kPanelNR), 0);
  w->colSum.assign(static_cast<size_t>(N), 0);

  const uint8_t xorMask = isUint8 ? 0x80u : 0x00u;
  bool allAboveMin = true;
  for (LongType p = 0; p < w->numPanels; ++p) {
    const LongType j0 = p * kPanelNR;
    const LongType jEnd = std::min<LongType>(j0 + kPanelNR, N);
    const LongType panelCols = jEnd - j0;
    for (LongType c = 0; c < panelCols; ++c) {
      const uint8_t* srcRow = raw + (j0 + c) * K;
      int32_t sum = 0;
      for (LongType kb0 = 0; kb0 < w->kBlocks; kb0 += kWeightBlockKB) {
        const LongType kbLen = std::min<LongType>(kWeightBlockKB, w->kBlocks - kb0);
        int8_t* dstPanelSlice = w->packed.data() + (kb0 * w->numPanels + p * kbLen) * (kPanelNR * kPackK);
        for (LongType kbLocal = 0; kbLocal < kbLen; ++kbLocal) {
          const LongType kb = kb0 + kbLocal;
          const LongType k0 = kb * kPackK;
          const LongType kLen = std::min<LongType>(kPackK, K - k0);
          int8_t* dst = dstPanelSlice + kbLocal * (kPanelNR * kPackK) + c * kPackK;
          if (!isUint8 && kLen == kPackK) {
            std::memcpy(dst, srcRow + k0, kPackK);
            for (LongType kk = 0; kk < kPackK; ++kk) {
              if (dst[kk] == -128) allAboveMin = false;
              sum += static_cast<int32_t>(dst[kk]);
            }
          } else {
            for (LongType kk = 0; kk < kLen; ++kk) {
              const int8_t v = static_cast<int8_t>(srcRow[k0 + kk] ^ xorMask);
              if (v == -128) allAboveMin = false;
              dst[kk] = v;
              sum += static_cast<int32_t>(v);
            }
          }
        }
      }
      w->colSum[static_cast<size_t>(j0 + c)] = sum;
    }
  }
  w->noMinInt8 = allAboveMin;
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
  const float* residualF32 = nullptr; // optional same-shape FP32 residual (same layout as outF32)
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
    if (ep.residualF32 != nullptr) {
      f += ep.residualF32[outIdx];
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
  const LongType numPanels = W->numPanels;
  const int8_t* packedBase = W->packed.data();
  const int32_t* colSum = W->colSum.data();

  // L1/L2 cache-blocked micro-tiled GEMM tuned for ARM64 Cortex-A72 (32 KB 2-way L1D, 1 MB shared L2)
  // and general CPUs:
  //   MC = 16, NC = 64 (16 panels of NR=4), KC = 512 (32 kBlocks of 16 bytes)
  //   Working set per micro-tile: aPack[16*512] = 8 KB + cTile[64*16*4] = 4 KB + Bpanel[4*512] = 2 KB = 14 KB < 32 KB L1D.
  //   B is packed in [kb0_group, numPanels, kbLen, 4, 16] order so panels p..p+15 stream sequentially (32 KB contiguous!).
  constexpr LongType kBlockMC = 16;
  constexpr LongType kBlockNCPanels = 16;
  constexpr LongType kBlockKB = kWeightBlockKB;  // 32 * 16 = 512 bytes
  constexpr LongType kMaxBlockCols = kBlockNCPanels * kPanelNR;

  alignas(64) int8_t aPack[kBlockMC * (kBlockKB * kPackK)];
  alignas(64) int32_t cTile[kMaxBlockCols * kBlockMC];  // [localCol * mLen + r] (contiguous in r for NCW epilogue!)

  const bool fastNcwF32Ep = !ep.rowMajorOut && ep.fusedFloat && ep.azpRow == nullptr && ep.aScaleRow == nullptr;

  for (LongType iBlock = 0; iBlock < M; iBlock += kBlockMC) {
    const LongType mLen = std::min<LongType>(kBlockMC, M - iBlock);

    for (LongType pBlock = panelBegin; pBlock < panelEnd; pBlock += kBlockNCPanels) {
      const LongType pBlockEnd = std::min<LongType>(pBlock + kBlockNCPanels, panelEnd);
      const LongType blockPanels = pBlockEnd - pBlock;
      const LongType jBlock0 = pBlock * kPanelNR;
      const LongType blockCols = std::min<LongType>(blockPanels * kPanelNR, N - jBlock0);
      // Only pack A into contiguous aPack when Kpad is a 4 KB multiple (guards 2-way L1D set aliasing
      // on Cortex-A72); for non-aliasing strides (e.g. K=768, 1536, 2816, 3584, 5632) read A directly
      // with zero memcpy overhead while still keeping the 16x512=8 KB working set resident in L1D.
      const bool useAPack = (blockPanels >= 4) && (Kpad >= 4096) && ((Kpad & 4095) == 0);

      for (LongType kb0 = 0; kb0 < kBlocks; kb0 += kBlockKB) {
        const LongType kbLen = std::min<LongType>(kBlockKB, kBlocks - kb0);
        const LongType kcBytes = kbLen * kPackK;
        const bool firstK = (kb0 == 0);

        const int8_t* aSrc = nullptr;
        LongType aStride = 0;
        if (useAPack) {
          for (LongType r = 0; r < mLen; ++r) {
            std::memcpy(aPack + r * kcBytes,
                        A + (iBlock + r) * Kpad + kb0 * kPackK,
                        static_cast<size_t>(kcBytes));
          }
          aSrc = aPack;
          aStride = kcBytes;
        } else {
          aSrc = A + iBlock * Kpad + kb0 * kPackK;
          aStride = Kpad;
        }

        const int8_t* packedKbGroup = packedBase + kb0 * numPanels * (kPanelNR * kPackK);
        const LongType panelSliceBytes = kbLen * (kPanelNR * kPackK);
        for (LongType p = pBlock; p < pBlockEnd; ++p) {
          const LongType localCol0 = (p - pBlock) * kPanelNR;
          const LongType cols = std::min<LongType>(static_cast<LongType>(kPanelNR), blockCols - localCol0);
          const int8_t* Bpanel = packedKbGroup + p * panelSliceBytes;

          LongType r0 = 0;
          for (; r0 + 4 <= mLen; r0 += 4) {
            const int8_t* a0 = aSrc + (r0 + 0) * aStride;
            const int8_t* a1 = aSrc + (r0 + 1) * aStride;
            const int8_t* a2 = aSrc + (r0 + 2) * aStride;
            const int8_t* a3 = aSrc + (r0 + 3) * aStride;
            int32_t acc[4][kPanelNR];

#if defined(__aarch64__)
            int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
            int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
            int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
            int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);

            const int8_t* bp = Bpanel;
#if !defined(__ARM_FEATURE_DOTPROD)
            if (W->noMinInt8) {
              // Exact int16 pair-MAC: every packed weight byte >= -127 so |a*b| <= 128*127 = 16256 and
              // sum of two products <= 32512 <= 32767 (mathematically zero overflow). Cuts sadalp count
              // in half (48 vs 64 insns per 256 MACs) and frees Cortex-A72 F0 for loads/loop control.
              for (LongType kb = 0; kb < kbLen; ++kb, bp += 64) {
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(bp + 256, 0, 0);
#endif
                const LongType kOff = kb * kPackK;
                const int8x16_t va0 = vld1q_s8(a0 + kOff);
                const int8x16_t va1 = vld1q_s8(a1 + kOff);
                const int8x16_t va2 = vld1q_s8(a2 + kOff);
                const int8x16_t va3 = vld1q_s8(a3 + kOff);
                const int8x16_t vb0 = vld1q_s8(bp + 0);
                const int8x16_t vb1 = vld1q_s8(bp + 16);
                const int8x16_t vb2 = vld1q_s8(bp + 32);
                const int8x16_t vb3 = vld1q_s8(bp + 48);
                const int8x8_t va0l = vget_low_s8(va0), va1l = vget_low_s8(va1);
                const int8x8_t va2l = vget_low_s8(va2), va3l = vget_low_s8(va3);
                const int8x8_t vb0l = vget_low_s8(vb0), vb1l = vget_low_s8(vb1);
                const int8x8_t vb2l = vget_low_s8(vb2), vb3l = vget_low_s8(vb3);

                int16x8_t p0 = vmull_s8(va0l, vb0l), p1 = vmull_s8(va0l, vb1l);
                int16x8_t p2 = vmull_s8(va0l, vb2l), p3 = vmull_s8(va0l, vb3l);
                p0 = vmlal_high_s8(p0, va0, vb0); p1 = vmlal_high_s8(p1, va0, vb1);
                p2 = vmlal_high_s8(p2, va0, vb2); p3 = vmlal_high_s8(p3, va0, vb3);
                c00 = vpadalq_s16(c00, p0); c01 = vpadalq_s16(c01, p1);
                c02 = vpadalq_s16(c02, p2); c03 = vpadalq_s16(c03, p3);

                p0 = vmull_s8(va1l, vb0l); p1 = vmull_s8(va1l, vb1l);
                p2 = vmull_s8(va1l, vb2l); p3 = vmull_s8(va1l, vb3l);
                p0 = vmlal_high_s8(p0, va1, vb0); p1 = vmlal_high_s8(p1, va1, vb1);
                p2 = vmlal_high_s8(p2, va1, vb2); p3 = vmlal_high_s8(p3, va1, vb3);
                c10 = vpadalq_s16(c10, p0); c11 = vpadalq_s16(c11, p1);
                c12 = vpadalq_s16(c12, p2); c13 = vpadalq_s16(c13, p3);

                p0 = vmull_s8(va2l, vb0l); p1 = vmull_s8(va2l, vb1l);
                p2 = vmull_s8(va2l, vb2l); p3 = vmull_s8(va2l, vb3l);
                p0 = vmlal_high_s8(p0, va2, vb0); p1 = vmlal_high_s8(p1, va2, vb1);
                p2 = vmlal_high_s8(p2, va2, vb2); p3 = vmlal_high_s8(p3, va2, vb3);
                c20 = vpadalq_s16(c20, p0); c21 = vpadalq_s16(c21, p1);
                c22 = vpadalq_s16(c22, p2); c23 = vpadalq_s16(c23, p3);

                p0 = vmull_s8(va3l, vb0l); p1 = vmull_s8(va3l, vb1l);
                p2 = vmull_s8(va3l, vb2l); p3 = vmull_s8(va3l, vb3l);
                p0 = vmlal_high_s8(p0, va3, vb0); p1 = vmlal_high_s8(p1, va3, vb1);
                p2 = vmlal_high_s8(p2, va3, vb2); p3 = vmlal_high_s8(p3, va3, vb3);
                c30 = vpadalq_s16(c30, p0); c31 = vpadalq_s16(c31, p1);
                c32 = vpadalq_s16(c32, p2); c33 = vpadalq_s16(c33, p3);
              }
            } else
#endif
            for (LongType kb = 0; kb < kbLen; ++kb, bp += 64) {
#if defined(__GNUC__) || defined(__clang__)
              __builtin_prefetch(bp + 256, 0, 0);
#endif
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
              // Exact s8*s8 -> s16 (max +-16384, zero overflow) + pairwise widen-add into s32.
              // Split low-half pass across all 16 accumulators before high-half pass so Cortex-A72's
              // 3-cycle sadalp latency never stalls back-to-back updates to the same accumulator.
              const int8x8_t va0l = vget_low_s8(va0);
              const int8x8_t va1l = vget_low_s8(va1);
              const int8x8_t va2l = vget_low_s8(va2);
              const int8x8_t va3l = vget_low_s8(va3);
              const int8x8_t vb0l = vget_low_s8(vb0);
              const int8x8_t vb1l = vget_low_s8(vb1);
              const int8x8_t vb2l = vget_low_s8(vb2);
              const int8x8_t vb3l = vget_low_s8(vb3);

              c00 = vpadalq_s16(c00, vmull_s8(va0l, vb0l));
              c01 = vpadalq_s16(c01, vmull_s8(va0l, vb1l));
              c02 = vpadalq_s16(c02, vmull_s8(va0l, vb2l));
              c03 = vpadalq_s16(c03, vmull_s8(va0l, vb3l));
              c10 = vpadalq_s16(c10, vmull_s8(va1l, vb0l));
              c11 = vpadalq_s16(c11, vmull_s8(va1l, vb1l));
              c12 = vpadalq_s16(c12, vmull_s8(va1l, vb2l));
              c13 = vpadalq_s16(c13, vmull_s8(va1l, vb3l));
              c20 = vpadalq_s16(c20, vmull_s8(va2l, vb0l));
              c21 = vpadalq_s16(c21, vmull_s8(va2l, vb1l));
              c22 = vpadalq_s16(c22, vmull_s8(va2l, vb2l));
              c23 = vpadalq_s16(c23, vmull_s8(va2l, vb3l));
              c30 = vpadalq_s16(c30, vmull_s8(va3l, vb0l));
              c31 = vpadalq_s16(c31, vmull_s8(va3l, vb1l));
              c32 = vpadalq_s16(c32, vmull_s8(va3l, vb2l));
              c33 = vpadalq_s16(c33, vmull_s8(va3l, vb3l));

              c00 = vpadalq_s16(c00, vmull_high_s8(va0, vb0));
              c01 = vpadalq_s16(c01, vmull_high_s8(va0, vb1));
              c02 = vpadalq_s16(c02, vmull_high_s8(va0, vb2));
              c03 = vpadalq_s16(c03, vmull_high_s8(va0, vb3));
              c10 = vpadalq_s16(c10, vmull_high_s8(va1, vb0));
              c11 = vpadalq_s16(c11, vmull_high_s8(va1, vb1));
              c12 = vpadalq_s16(c12, vmull_high_s8(va1, vb2));
              c13 = vpadalq_s16(c13, vmull_high_s8(va1, vb3));
              c20 = vpadalq_s16(c20, vmull_high_s8(va2, vb0));
              c21 = vpadalq_s16(c21, vmull_high_s8(va2, vb1));
              c22 = vpadalq_s16(c22, vmull_high_s8(va2, vb2));
              c23 = vpadalq_s16(c23, vmull_high_s8(va2, vb3));
              c30 = vpadalq_s16(c30, vmull_high_s8(va3, vb0));
              c31 = vpadalq_s16(c31, vmull_high_s8(va3, vb1));
              c32 = vpadalq_s16(c32, vmull_high_s8(va3, vb2));
              c33 = vpadalq_s16(c33, vmull_high_s8(va3, vb3));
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
            for (LongType kb = 0; kb < kbLen; ++kb, bp += 64) {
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
            for (LongType kb = 0; kb < kbLen; ++kb, bp += 64) {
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
            if (firstK) {
              for (LongType c = 0; c < cols; ++c) {
                int32_t* ct = cTile + (localCol0 + c) * mLen + r0;
                ct[0] = acc[0][c];
                ct[1] = acc[1][c];
                ct[2] = acc[2][c];
                ct[3] = acc[3][c];
              }
            } else {
              for (LongType c = 0; c < cols; ++c) {
                int32_t* ct = cTile + (localCol0 + c) * mLen + r0;
                ct[0] += acc[0][c];
                ct[1] += acc[1][c];
                ct[2] += acc[2][c];
                ct[3] += acc[3][c];
              }
            }
          }

          for (; r0 < mLen; ++r0) {
            const int8_t* a0 = aSrc + r0 * aStride;
            int32_t acc[kPanelNR];
#if defined(__aarch64__)
            int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
            const int8_t* bp = Bpanel;
            for (LongType kb = 0; kb < kbLen; ++kb, bp += 64) {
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
              c01 = vpadalq_s16(c01, vmull_s8(va0l, vget_low_s8(vb1)));
              c02 = vpadalq_s16(c02, vmull_s8(va0l, vget_low_s8(vb2)));
              c03 = vpadalq_s16(c03, vmull_s8(va0l, vget_low_s8(vb3)));
              c00 = vpadalq_s16(c00, vmull_high_s8(va0, vb0));
              c01 = vpadalq_s16(c01, vmull_high_s8(va0, vb1));
              c02 = vpadalq_s16(c02, vmull_high_s8(va0, vb2));
              c03 = vpadalq_s16(c03, vmull_high_s8(va0, vb3));
#endif
            }
            vst1q_s32(&acc[0], vpaddq_s32(vpaddq_s32(c00, c01), vpaddq_s32(c02, c03)));
#elif defined(__SSE2__)
            __m128i c00 = _mm_setzero_si128(), c01 = _mm_setzero_si128(), c02 = _mm_setzero_si128(), c03 = _mm_setzero_si128();
            const __m128i vZero = _mm_setzero_si128();
            const int8_t* bp = Bpanel;
            for (LongType kb = 0; kb < kbLen; ++kb, bp += 64) {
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
            for (LongType kb = 0; kb < kbLen; ++kb, bp += 64) {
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
            if (firstK) {
              for (LongType c = 0; c < cols; ++c) {
                cTile[(localCol0 + c) * mLen + r0] = acc[c];
              }
            } else {
              for (LongType c = 0; c < cols; ++c) {
                cTile[(localCol0 + c) * mLen + r0] += acc[c];
              }
            }
          }
        }
      }

      // Flush L1-resident cTile[blockCols, mLen] through vectorized / hoisted epilogue (+ optional fused residual add)
      if (fastNcwF32Ep) {
        const int32_t azp = ep.azpScalar;
        const float scA = ep.aScaleScalar;
        const bool hasRes = (ep.residualF32 != nullptr);
        for (LongType lc = 0; lc < blockCols; ++lc) {
          const LongType j = jBlock0 + lc;
          const int32_t* cRow = cTile + lc * mLen;
          float* outCh = ep.outF32 + j * ep.outColStride + iBlock;
          const float* resCh = hasRes ? (ep.residualF32 + j * ep.outColStride + iBlock) : nullptr;
          const int32_t azpCol = azp * colSum[j];
          const int32_t bzp = ep.bzpCol ? ep.bzpCol[j] : ep.bzpScalar;
          const float combScale = scA * (ep.bScaleCol ? ep.bScaleCol[j] : ep.bScaleScalar);
          const float biasVal = ep.biasCol ? ep.biasCol[j] : (ep.hasBiasScalar ? ep.biasScalar : 0.0f);
          LongType r = 0;
          if (bzp == 0) {
            if (!hasRes) {
#if defined(__aarch64__)
              const int32x4_t vAzpCol = vdupq_n_s32(azpCol);
              const float32x4_t vBias = vdupq_n_f32(biasVal);
              for (; r + 4 <= mLen; r += 4) {
                const int32x4_t v = vsubq_s32(vld1q_s32(cRow + r), vAzpCol);
                vst1q_f32(outCh + r, vfmaq_n_f32(vBias, vcvtq_f32_s32(v), combScale));
              }
#endif
              for (; r < mLen; ++r) {
                outCh[r] = static_cast<float>(cRow[r] - azpCol) * combScale + biasVal;
              }
            } else {
#if defined(__aarch64__)
              const int32x4_t vAzpCol = vdupq_n_s32(azpCol);
              const float32x4_t vBias = vdupq_n_f32(biasVal);
              for (; r + 4 <= mLen; r += 4) {
                const int32x4_t v = vsubq_s32(vld1q_s32(cRow + r), vAzpCol);
                vst1q_f32(outCh + r, vaddq_f32(vfmaq_n_f32(vBias, vcvtq_f32_s32(v), combScale), vld1q_f32(resCh + r)));
              }
#endif
              for (; r < mLen; ++r) {
                outCh[r] = static_cast<float>(cRow[r] - azpCol) * combScale + biasVal + resCh[r];
              }
            }
          } else {
            const int32_t baseOff = azpCol - static_cast<int32_t>(K) * azp * bzp;
            const int32_t* rs = ep.rowSumA + iBlock;
            if (!hasRes) {
#if defined(__aarch64__)
              const int32x4_t vBaseOff = vdupq_n_s32(baseOff);
              const float32x4_t vBias = vdupq_n_f32(biasVal);
              for (; r + 4 <= mLen; r += 4) {
                const int32x4_t v = vsubq_s32(vsubq_s32(vld1q_s32(cRow + r), vBaseOff),
                                              vmulq_n_s32(vld1q_s32(rs + r), bzp));
                vst1q_f32(outCh + r, vfmaq_n_f32(vBias, vcvtq_f32_s32(v), combScale));
              }
#endif
              for (; r < mLen; ++r) {
                outCh[r] = static_cast<float>(cRow[r] - baseOff - bzp * rs[r]) * combScale + biasVal;
              }
            } else {
#if defined(__aarch64__)
              const int32x4_t vBaseOff = vdupq_n_s32(baseOff);
              const float32x4_t vBias = vdupq_n_f32(biasVal);
              for (; r + 4 <= mLen; r += 4) {
                const int32x4_t v = vsubq_s32(vsubq_s32(vld1q_s32(cRow + r), vBaseOff),
                                              vmulq_n_s32(vld1q_s32(rs + r), bzp));
                vst1q_f32(outCh + r, vaddq_f32(vfmaq_n_f32(vBias, vcvtq_f32_s32(v), combScale), vld1q_f32(resCh + r)));
              }
#endif
              for (; r < mLen; ++r) {
                outCh[r] = static_cast<float>(cRow[r] - baseOff - bzp * rs[r]) * combScale + biasVal + resCh[r];
              }
            }
          }
        }
      } else if (ep.rowMajorOut) {
        for (LongType r = 0; r < mLen; ++r) {
          for (LongType lc = 0; lc < blockCols; ++lc) {
            const LongType j = jBlock0 + lc;
            storeCell(ep, K, iBlock + r, j, cTile[lc * mLen + r], colSum[j]);
          }
        }
      } else {
        for (LongType lc = 0; lc < blockCols; ++lc) {
          const LongType j = jBlock0 + lc;
          const int32_t cs = colSum[j];
          const int32_t* cRow = cTile + lc * mLen;
          for (LongType r = 0; r < mLen; ++r) {
            storeCell(ep, K, iBlock + r, j, cRow[r], cs);
          }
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
  const LongType tileM = mEnd - mBegin;
  if (tileM <= 0) return;

  if (spatialDims == 1) {
    if (tailZero > 0) {
      for (LongType r = 0; r < tileM; ++r) {
        std::memset(tileDst + r * Kpad + K, 0, static_cast<size_t>(tailZero));
      }
    }

    if (kW == 1 && sW == 1 && pLeft == 0 && dW == 1 && inW == outW) {
      LongType ic = 0;
#if defined(__aarch64__)
      const uint8x8_t vMask8 = vdup_n_u8(xorMask);
      for (; ic + 8 <= cInPerGroup; ic += 8) {
        const uint8_t* c0 = xGroup + (ic + 0) * inW + mBegin;
        const uint8_t* c1 = xGroup + (ic + 1) * inW + mBegin;
        const uint8_t* c2 = xGroup + (ic + 2) * inW + mBegin;
        const uint8_t* c3 = xGroup + (ic + 3) * inW + mBegin;
        const uint8_t* c4 = xGroup + (ic + 4) * inW + mBegin;
        const uint8_t* c5 = xGroup + (ic + 5) * inW + mBegin;
        const uint8_t* c6 = xGroup + (ic + 6) * inW + mBegin;
        const uint8_t* c7 = xGroup + (ic + 7) * inW + mBegin;
        LongType r = 0;
        for (; r + 8 <= tileM; r += 8) {
          uint8x8_t r0 = vld1_u8(c0 + r);
          uint8x8_t r1 = vld1_u8(c1 + r);
          uint8x8_t r2 = vld1_u8(c2 + r);
          uint8x8_t r3 = vld1_u8(c3 + r);
          uint8x8_t r4 = vld1_u8(c4 + r);
          uint8x8_t r5 = vld1_u8(c5 + r);
          uint8x8_t r6 = vld1_u8(c6 + r);
          uint8x8_t r7 = vld1_u8(c7 + r);
          if (xIsUint8) {
            r0 = veor_u8(r0, vMask8); r1 = veor_u8(r1, vMask8);
            r2 = veor_u8(r2, vMask8); r3 = veor_u8(r3, vMask8);
            r4 = veor_u8(r4, vMask8); r5 = veor_u8(r5, vMask8);
            r6 = veor_u8(r6, vMask8); r7 = veor_u8(r7, vMask8);
          }
          const uint16x4_t t0 = vreinterpret_u16_u8(vtrn1_u8(r0, r1));
          const uint16x4_t t1 = vreinterpret_u16_u8(vtrn2_u8(r0, r1));
          const uint16x4_t t2 = vreinterpret_u16_u8(vtrn1_u8(r2, r3));
          const uint16x4_t t3 = vreinterpret_u16_u8(vtrn2_u8(r2, r3));
          const uint16x4_t t4 = vreinterpret_u16_u8(vtrn1_u8(r4, r5));
          const uint16x4_t t5 = vreinterpret_u16_u8(vtrn2_u8(r4, r5));
          const uint16x4_t t6 = vreinterpret_u16_u8(vtrn1_u8(r6, r7));
          const uint16x4_t t7 = vreinterpret_u16_u8(vtrn2_u8(r6, r7));

          const uint32x2_t u0 = vreinterpret_u32_u16(vtrn1_u16(t0, t2));
          const uint32x2_t u1 = vreinterpret_u32_u16(vtrn2_u16(t0, t2));
          const uint32x2_t u2 = vreinterpret_u32_u16(vtrn1_u16(t1, t3));
          const uint32x2_t u3 = vreinterpret_u32_u16(vtrn2_u16(t1, t3));
          const uint32x2_t u4 = vreinterpret_u32_u16(vtrn1_u16(t4, t6));
          const uint32x2_t u5 = vreinterpret_u32_u16(vtrn2_u16(t4, t6));
          const uint32x2_t u6 = vreinterpret_u32_u16(vtrn1_u16(t5, t7));
          const uint32x2_t u7 = vreinterpret_u32_u16(vtrn2_u16(t5, t7));

          vst1_s8(tileDst + (r + 0) * Kpad + ic, vreinterpret_s8_u32(vtrn1_u32(u0, u4)));
          vst1_s8(tileDst + (r + 1) * Kpad + ic, vreinterpret_s8_u32(vtrn1_u32(u2, u6)));
          vst1_s8(tileDst + (r + 2) * Kpad + ic, vreinterpret_s8_u32(vtrn1_u32(u1, u5)));
          vst1_s8(tileDst + (r + 3) * Kpad + ic, vreinterpret_s8_u32(vtrn1_u32(u3, u7)));
          vst1_s8(tileDst + (r + 4) * Kpad + ic, vreinterpret_s8_u32(vtrn2_u32(u0, u4)));
          vst1_s8(tileDst + (r + 5) * Kpad + ic, vreinterpret_s8_u32(vtrn2_u32(u2, u6)));
          vst1_s8(tileDst + (r + 6) * Kpad + ic, vreinterpret_s8_u32(vtrn2_u32(u1, u5)));
          vst1_s8(tileDst + (r + 7) * Kpad + ic, vreinterpret_s8_u32(vtrn2_u32(u3, u7)));
        }
        for (; r < tileM; ++r) {
          int8_t* dst = tileDst + r * Kpad + ic;
          dst[0] = static_cast<int8_t>(c0[r] ^ xorMask);
          dst[1] = static_cast<int8_t>(c1[r] ^ xorMask);
          dst[2] = static_cast<int8_t>(c2[r] ^ xorMask);
          dst[3] = static_cast<int8_t>(c3[r] ^ xorMask);
          dst[4] = static_cast<int8_t>(c4[r] ^ xorMask);
          dst[5] = static_cast<int8_t>(c5[r] ^ xorMask);
          dst[6] = static_cast<int8_t>(c6[r] ^ xorMask);
          dst[7] = static_cast<int8_t>(c7[r] ^ xorMask);
        }
      }
#endif
      for (; ic < cInPerGroup; ++ic) {
        const uint8_t* xCh = xGroup + ic * inW + mBegin;
        for (LongType r = 0; r < tileM; ++r) {
          tileDst[r * Kpad + ic] = static_cast<int8_t>(xCh[r] ^ xorMask);
        }
      }
      return;
    }

    // Channel-outer im2col into an L1-resident contiguous channel slice (eliminates 40 KB/ch TLB thrash
    // on Cortex-A72 and hoists all boundary checks and uint8->int8 XOR out of the inner ow loop).
    const LongType iwMin = mBegin * sW - pLeft;
    const LongType iwMax = (mEnd - 1) * sW - pLeft + (kW - 1) * dW + 1;
    const LongType span = iwMax - iwMin;
    constexpr LongType kStackChBufBytes = 2048;

    if (span > 0 && span <= kStackChBufBytes) {
      alignas(16) int8_t chBuf[kStackChBufBytes];
      const LongType validBegin = std::max<LongType>(0, iwMin);
      const LongType validEnd = std::min<LongType>(inW, iwMax);
      const LongType validLen = std::max<LongType>(0, validEnd - validBegin);
      const LongType leftPad = (validLen > 0) ? (validBegin - iwMin) : span;
      const LongType rightPad = (validLen > 0) ? (span - leftPad - validLen) : 0;

      for (LongType ic = 0; ic < cInPerGroup; ++ic) {
        if (leftPad > 0) {
          std::memset(chBuf, static_cast<unsigned char>(padS8), static_cast<size_t>(leftPad));
        }
        if (validLen > 0) {
          const uint8_t* src = xGroup + ic * inW + validBegin;
          int8_t* dst = chBuf + leftPad;
          if (!xIsUint8) {
            std::memcpy(dst, src, static_cast<size_t>(validLen));
          } else {
            LongType idx = 0;
#if defined(__aarch64__)
            const uint8x16_t vMask = vdupq_n_u8(0x80u);
            for (; idx + 16 <= validLen; idx += 16) {
              vst1q_s8(dst + idx, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(src + idx), vMask)));
            }
#elif defined(__SSE2__)
            const __m128i vMask = _mm_set1_epi8(static_cast<char>(0x80));
            for (; idx + 16 <= validLen; idx += 16) {
              _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + idx),
                               _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + idx)), vMask));
            }
#endif
            for (; idx < validLen; ++idx) {
              dst[idx] = static_cast<int8_t>(src[idx] ^ 0x80u);
            }
          }
        }
        if (rightPad > 0) {
          std::memset(chBuf + leftPad + validLen, static_cast<unsigned char>(padS8), static_cast<size_t>(rightPad));
        }

        int8_t* dstBase = tileDst + ic * kW;
        if (dW == 1) {
          if (kW == 1) {
            for (LongType r = 0; r < tileM; ++r) {
              dstBase[r * Kpad] = chBuf[r * sW];
            }
          } else if (kW == 3) {
            for (LongType r = 0; r < tileM; ++r) {
              std::memcpy(dstBase + r * Kpad, chBuf + r * sW, 3);
            }
          } else if (kW == 7) {
            for (LongType r = 0; r < tileM; ++r) {
              std::memcpy(dstBase + r * Kpad, chBuf + r * sW, 7);
            }
          } else if (kW == 11) {
            for (LongType r = 0; r < tileM; ++r) {
              std::memcpy(dstBase + r * Kpad, chBuf + r * sW, 11);
            }
          } else {
            for (LongType r = 0; r < tileM; ++r) {
              std::memcpy(dstBase + r * Kpad, chBuf + r * sW, static_cast<size_t>(kW));
            }
          }
        } else {
          for (LongType r = 0; r < tileM; ++r) {
            int8_t* dstRow = dstBase + r * Kpad;
            const int8_t* srcRow = chBuf + r * sW;
            for (LongType kw = 0; kw < kW; ++kw) {
              dstRow[kw] = srcRow[kw * dW];
            }
          }
        }
      }
      return;
    }

    // Fallback when span > kStackChBufBytes (extreme stride/dilation)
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

  const bool xIsF32 = (x->dataType() == DataType::FLOAT32) && (x->buffer() != nullptr);
  const bool yContigU8 = (y->dataType() == DataType::UINT8) && isContiguousCOrder(y) && (y->buffer() != nullptr);
  uint8_t* yPtr = yContigU8 ? static_cast<uint8_t*>(y->buffer()) : nullptr;

  // Collapse singleton and contiguous adjacent dimensions for strided FLOAT32 views
  // (e.g. image_resize -> permute -> squeeze produces [1, C, L] with strides [C*L, 1, C]).
  LongType effDims[SD_MAX_RANK];
  LongType effStrides[SD_MAX_RANK];
  int effRank = 0;
  bool xContigF32 = false;
  bool xTranspose2dF32 = false;
  const float* xBaseF32 = nullptr;

  if (xIsF32) {
    xBaseF32 = static_cast<const float*>(x->buffer());
    if (isContiguousCOrder(x)) {
      xContigF32 = true;
    } else {
      const int rank = x->rankOf();
      for (int d = 0; d < rank; ++d) {
        const LongType sz = x->sizeAt(d);
        if (sz <= 1) continue;
        const LongType st = x->strideAt(d);
        if (effRank > 0 && effStrides[effRank - 1] == sz * st) {
          effDims[effRank - 1] *= sz;
          effStrides[effRank - 1] = st;
        } else {
          effDims[effRank] = sz;
          effStrides[effRank] = st;
          ++effRank;
        }
      }
      if (effRank == 0 || (effRank == 1 && effStrides[0] == 1)) {
        xContigF32 = true;
      } else if (effRank == 2 && effStrides[0] == 1 && effStrides[1] == effDims[0]) {
        xTranspose2dF32 = true;
      }
    }
  }

  std::vector<float> tmpF32;
  const float* xPtr = nullptr;
  if (xContigF32) {
    xPtr = xBaseF32;
  } else if (!xIsF32) {
    tmpF32.resize(static_cast<size_t>(len));
    for (LongType i = 0; i < len; ++i) {
      tmpF32[static_cast<size_t>(i)] = x->e<float>(i);
    }
    xPtr = tmpF32.data();
  }

  const int nThreads = effectiveQuantThreads(len, 32768);

  // Pass 1: find min and max (clamped to include 0 per ONNX spec)
  auto minMaxFlat = [](const float* ptr, LongType begin, LongType end, float& outMin, float& outMax) {
    float lMin = 0.0f;
    float lMax = 0.0f;
    LongType i = begin;
#if defined(__aarch64__)
    float32x4_t vmin0 = vdupq_n_f32(0.0f), vmin1 = vdupq_n_f32(0.0f);
    float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= end; i += 8) {
      const float32x4_t v0 = vld1q_f32(ptr + i);
      const float32x4_t v1 = vld1q_f32(ptr + i + 4);
      vmin0 = vminq_f32(vmin0, v0);
      vmin1 = vminq_f32(vmin1, v1);
      vmax0 = vmaxq_f32(vmax0, v0);
      vmax1 = vmaxq_f32(vmax1, v1);
    }
    lMin = vminvq_f32(vminq_f32(vmin0, vmin1));
    lMax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
#endif
    for (; i < end; ++i) {
      const float v = ptr[i];
      if (v < lMin) lMin = v;
      if (v > lMax) lMax = v;
    }
    outMin = lMin;
    outMax = lMax;
  };

  // Both contiguous and 2D-transposed [D0, D1] views (strides [1, D0]) cover [0..len) densely,
  // so Pass 1 min/max scans the flat buffer directly at full memory bandwidth!
  const float* flatMinMaxPtr = (xPtr != nullptr) ? xPtr : (xTranspose2dF32 ? xBaseF32 : nullptr);

  float xMin = 0.0f;
  float xMax = 0.0f;
  if (flatMinMaxPtr != nullptr) {
    if (nThreads <= 1) {
      minMaxFlat(flatMinMaxPtr, 0, len, xMin, xMax);
    } else {
      std::vector<float> mins(static_cast<size_t>(nThreads), 0.0f);
      std::vector<float> maxs(static_cast<size_t>(nThreads), 0.0f);
      samediff::Threads::parallel_tad(
          [&](uint64_t /*tid*/, int64_t start, int64_t stop, int64_t /*inc*/) {
            for (int64_t t = start; t < stop; ++t) {
              const LongType b = (len * t) / nThreads;
              const LongType e = (len * (t + 1)) / nThreads;
              minMaxFlat(flatMinMaxPtr, b, e, mins[static_cast<size_t>(t)], maxs[static_cast<size_t>(t)]);
            }
          },
          0, nThreads, 1, nThreads);
      for (int t = 0; t < nThreads; ++t) {
        if (mins[static_cast<size_t>(t)] < xMin) xMin = mins[static_cast<size_t>(t)];
        if (maxs[static_cast<size_t>(t)] > xMax) xMax = maxs[static_cast<size_t>(t)];
      }
    }
  } else {
    // General strided FLOAT32 view (zero tmpF32 copy, zero x->e<float>(i) calls)
    const LongType innerLen = effDims[effRank - 1];
    const LongType innerStride = effStrides[effRank - 1];
    const LongType outerCount = len / innerLen;
    auto minMaxStridedRows = [&](LongType oBegin, LongType oEnd, float& outMin, float& outMax) {
      float lMin = 0.0f;
      float lMax = 0.0f;
      for (LongType o = oBegin; o < oEnd; ++o) {
        LongType rem = o;
        LongType off = 0;
        for (int d = effRank - 2; d >= 0; --d) {
          const LongType idx = rem % effDims[d];
          rem /= effDims[d];
          off += idx * effStrides[d];
        }
        const float* row = xBaseF32 + off;
        if (innerStride == 1) {
          float rMin = 0.0f, rMax = 0.0f;
          minMaxFlat(row, 0, innerLen, rMin, rMax);
          if (rMin < lMin) lMin = rMin;
          if (rMax > lMax) lMax = rMax;
        } else {
          for (LongType j = 0; j < innerLen; ++j) {
            const float v = row[j * innerStride];
            if (v < lMin) lMin = v;
            if (v > lMax) lMax = v;
          }
        }
      }
      outMin = lMin;
      outMax = lMax;
    };
    const int stridedThreads = std::min<int>(nThreads, static_cast<int>(std::max<LongType>(1, outerCount)));
    if (stridedThreads <= 1) {
      minMaxStridedRows(0, outerCount, xMin, xMax);
    } else {
      std::vector<float> mins(static_cast<size_t>(stridedThreads), 0.0f);
      std::vector<float> maxs(static_cast<size_t>(stridedThreads), 0.0f);
      samediff::Threads::parallel_tad(
          [&](uint64_t /*tid*/, int64_t start, int64_t stop, int64_t /*inc*/) {
            for (int64_t t = start; t < stop; ++t) {
              const LongType ob = (outerCount * t) / stridedThreads;
              const LongType oe = (outerCount * (t + 1)) / stridedThreads;
              minMaxStridedRows(ob, oe, mins[static_cast<size_t>(t)], maxs[static_cast<size_t>(t)]);
            }
          },
          0, stridedThreads, 1, stridedThreads);
      for (int t = 0; t < stridedThreads; ++t) {
        if (mins[static_cast<size_t>(t)] < xMin) xMin = mins[static_cast<size_t>(t)];
        if (maxs[static_cast<size_t>(t)] > xMax) xMax = maxs[static_cast<size_t>(t)];
      }
    }
  }

  const float qMin = std::min(xMin, 0.0f);
  const float qMax = std::max(xMax, 0.0f);
  const float scale = (qMax - qMin) / 255.0f;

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
  const bool finiteBounds = std::isfinite(xMin) && std::isfinite(xMax);

  yScale->p(0, scale);
  yZeroPoint->p(0, zpU8);

#if defined(__aarch64__)
  auto quant16Neon = [&](float32x4_t x0, float32x4_t x1, float32x4_t x2, float32x4_t x3,
                         float32x4_t vInv, int32x4_t vZpI32) -> uint8x16_t {
    const int32x4_t q0 = vaddq_s32(vcvtnq_s32_f32(vmulq_f32(x0, vInv)), vZpI32);
    const int32x4_t q1 = vaddq_s32(vcvtnq_s32_f32(vmulq_f32(x1, vInv)), vZpI32);
    const int32x4_t q2 = vaddq_s32(vcvtnq_s32_f32(vmulq_f32(x2, vInv)), vZpI32);
    const int32x4_t q3 = vaddq_s32(vcvtnq_s32_f32(vmulq_f32(x3, vInv)), vZpI32);
    const uint16x8_t u01 = vcombine_u16(vqmovun_s32(q0), vqmovun_s32(q1));
    const uint16x8_t u23 = vcombine_u16(vqmovun_s32(q2), vqmovun_s32(q3));
    return vcombine_u8(vqmovn_u16(u01), vqmovn_u16(u23));
  };
#endif

  // Pass 2: quantize to uint8
  if (xPtr != nullptr) {
    auto quantizeRange = [&](LongType begin, LongType end) {
      LongType k = begin;
      if (yPtr != nullptr) {
#if defined(__aarch64__)
        if (finiteBounds) {
          const float32x4_t vInv = vdupq_n_f32(invScale);
          const int32x4_t vZpI32 = vdupq_n_s32(static_cast<int32_t>(zpU8));
          for (; k + 16 <= end; k += 16) {
            vst1q_u8(yPtr + k, quant16Neon(vld1q_f32(xPtr + k + 0), vld1q_f32(xPtr + k + 4),
                                           vld1q_f32(xPtr + k + 8), vld1q_f32(xPtr + k + 12),
                                           vInv, vZpI32));
          }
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
  } else if (xTranspose2dF32 && yPtr != nullptr) {
    // Specialized fused transpose + quantize for [D0, D1] view of [D1, D0] (strides [1, D0]):
    // eliminates the 10-23 ms x->e<float>(i) bottleneck on Kokoro image_resize->permute->squeeze->DQL!
    const LongType D0 = effDims[0];
    const LongType D1 = effDims[1];
    auto quantizeTransposeRows = [&](LongType rBegin, LongType rEnd) {
      constexpr LongType kTileC = 64;
#if defined(__aarch64__)
      const float32x4_t vInv = vdupq_n_f32(invScale);
      const int32x4_t vZpI32 = vdupq_n_s32(static_cast<int32_t>(zpU8));
#endif
      for (LongType c0 = 0; c0 < D1; c0 += kTileC) {
        const LongType cEnd = std::min<LongType>(c0 + kTileC, D1);
        LongType r = rBegin;
#if defined(__aarch64__)
        if (finiteBounds) {
          for (; r + 4 <= rEnd; r += 4) {
            uint8_t* y0 = yPtr + (r + 0) * D1;
            uint8_t* y1 = yPtr + (r + 1) * D1;
            uint8_t* y2 = yPtr + (r + 2) * D1;
            uint8_t* y3 = yPtr + (r + 3) * D1;
            LongType c = c0;
            for (; c + 16 <= cEnd; c += 16) {
              float32x4_t outRow[4][4];
              for (int g = 0; g < 4; ++g) {
                const LongType cg = c + g * 4;
                const float32x4_t v0 = vld1q_f32(xBaseF32 + (cg + 0) * D0 + r);
                const float32x4_t v1 = vld1q_f32(xBaseF32 + (cg + 1) * D0 + r);
                const float32x4_t v2 = vld1q_f32(xBaseF32 + (cg + 2) * D0 + r);
                const float32x4_t v3 = vld1q_f32(xBaseF32 + (cg + 3) * D0 + r);
                const float32x4_t t0 = vtrn1q_f32(v0, v1);
                const float32x4_t t1 = vtrn2q_f32(v0, v1);
                const float32x4_t t2 = vtrn1q_f32(v2, v3);
                const float32x4_t t3 = vtrn2q_f32(v2, v3);
                outRow[0][g] = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
                outRow[1][g] = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
                outRow[2][g] = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
                outRow[3][g] = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
              }
              vst1q_u8(y0 + c, quant16Neon(outRow[0][0], outRow[0][1], outRow[0][2], outRow[0][3], vInv, vZpI32));
              vst1q_u8(y1 + c, quant16Neon(outRow[1][0], outRow[1][1], outRow[1][2], outRow[1][3], vInv, vZpI32));
              vst1q_u8(y2 + c, quant16Neon(outRow[2][0], outRow[2][1], outRow[2][2], outRow[2][3], vInv, vZpI32));
              vst1q_u8(y3 + c, quant16Neon(outRow[3][0], outRow[3][1], outRow[3][2], outRow[3][3], vInv, vZpI32));
            }
            for (; c < cEnd; ++c) {
              const float* col = xBaseF32 + c * D0 + r;
              y0[c] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::nearbyint(col[0] * invScale) + zpFloat)));
              y1[c] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::nearbyint(col[1] * invScale) + zpFloat)));
              y2[c] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::nearbyint(col[2] * invScale) + zpFloat)));
              y3[c] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::nearbyint(col[3] * invScale) + zpFloat)));
            }
          }
        }
#endif
        for (; r < rEnd; ++r) {
          uint8_t* yRow = yPtr + r * D1;
          for (LongType c = c0; c < cEnd; ++c) {
            const float q = std::min(255.0f, std::max(0.0f, std::nearbyint(xBaseF32[c * D0 + r] * invScale) + zpFloat));
            yRow[c] = static_cast<uint8_t>(q);
          }
        }
      }
    };
    const int tThreads = std::min<int>(nThreads, static_cast<int>(std::max<LongType>(1, D0 / 4)));
    if (tThreads <= 1) {
      quantizeTransposeRows(0, D0);
    } else {
      samediff::Threads::parallel_tad(
          [&](uint64_t /*tid*/, int64_t start, int64_t stop, int64_t /*inc*/) {
            for (int64_t t = start; t < stop; ++t) {
              const LongType rb = ((D0 * t) / tThreads) & ~static_cast<LongType>(3);
              const LongType re = (t + 1 == tThreads) ? D0 : (((D0 * (t + 1)) / tThreads) & ~static_cast<LongType>(3));
              if (rb < re) quantizeTransposeRows(rb, re);
            }
          },
          0, tThreads, 1, tThreads);
    }
  } else {
    // General strided FLOAT32 view quantize (multi-threaded, zero tmpF32 copy)
    const LongType innerLen = effDims[effRank - 1];
    const LongType innerStride = effStrides[effRank - 1];
    const LongType outerCount = len / innerLen;
    auto quantizeStridedRows = [&](LongType oBegin, LongType oEnd) {
#if defined(__aarch64__)
      const float32x4_t vInv = vdupq_n_f32(invScale);
      const int32x4_t vZpI32 = vdupq_n_s32(static_cast<int32_t>(zpU8));
#endif
      for (LongType o = oBegin; o < oEnd; ++o) {
        LongType rem = o;
        LongType off = 0;
        for (int d = effRank - 2; d >= 0; --d) {
          const LongType idx = rem % effDims[d];
          rem /= effDims[d];
          off += idx * effStrides[d];
        }
        const float* row = xBaseF32 + off;
        const LongType dstBase = o * innerLen;
        if (yPtr != nullptr) {
          uint8_t* yRow = yPtr + dstBase;
          LongType j = 0;
          if (innerStride == 1) {
#if defined(__aarch64__)
            if (finiteBounds) {
              for (; j + 16 <= innerLen; j += 16) {
                vst1q_u8(yRow + j, quant16Neon(vld1q_f32(row + j + 0), vld1q_f32(row + j + 4),
                                               vld1q_f32(row + j + 8), vld1q_f32(row + j + 12),
                                               vInv, vZpI32));
              }
            }
#endif
            for (; j < innerLen; ++j) {
              const float q = std::min(255.0f, std::max(0.0f, std::nearbyint(row[j] * invScale) + zpFloat));
              yRow[j] = static_cast<uint8_t>(q);
            }
          } else {
            for (; j < innerLen; ++j) {
              const float q = std::min(255.0f, std::max(0.0f, std::nearbyint(row[j * innerStride] * invScale) + zpFloat));
              yRow[j] = static_cast<uint8_t>(q);
            }
          }
        } else {
          for (LongType j = 0; j < innerLen; ++j) {
            const float q = std::min(255.0f, std::max(0.0f, std::nearbyint(row[j * innerStride] * invScale) + zpFloat));
            y->p(dstBase + j, static_cast<uint8_t>(q));
          }
        }
      }
    };
    const int stridedThreads = std::min<int>(nThreads, static_cast<int>(std::max<LongType>(1, outerCount)));
    if (stridedThreads <= 1) {
      quantizeStridedRows(0, outerCount);
    } else {
      samediff::Threads::parallel_tad(
          [&](uint64_t /*tid*/, int64_t start, int64_t stop, int64_t /*inc*/) {
            for (int64_t t = start; t < stop; ++t) {
              const LongType ob = (outerCount * t) / stridedThreads;
              const LongType oe = (outerCount * (t + 1)) / stridedThreads;
              quantizeStridedRows(ob, oe);
            }
          },
          0, stridedThreads, 1, stridedThreads);
    }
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
                 LongType group,
                 NDArray* residual) {
  (void)pBottom;
  (void)pRight;
  x->syncToHost();
  w->syncToHost();
  if (xZp != nullptr) xZp->syncToHost();
  if (wZp != nullptr) wZp->syncToHost();
  if (xScale != nullptr) xScale->syncToHost();
  if (wScale != nullptr) wScale->syncToHost();
  if (bias != nullptr) bias->syncToHost();
  if (residual != nullptr) residual->syncToHost();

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

  std::vector<float> tmpResF32;
  const float* resF32Base = nullptr;
  if (fusedFloat && residual != nullptr) {
    if (isContiguousCOrder(residual) && residual->dataType() == DataType::FLOAT32 &&
        residual->isSameShape(output) && residual->buffer() != nullptr) {
      resF32Base = static_cast<const float*>(residual->buffer());
    } else {
      const LongType total = output->lengthOf();
      tmpResF32.resize(static_cast<size_t>(total));
      for (LongType idx = 0; idx < total; ++idx) {
        tmpResF32[static_cast<size_t>(idx)] = residual->e<float>(idx);
      }
      resF32Base = tmpResF32.data();
    }
  }

  // Keep 4 threads' per-tile im2col buffers comfortably inside Pi 4B's 1 MB shared L2 cache
  // (e.g. for Kpad=5632: 4 * 16 * 5632 = 360 KB vs 1.44 MB at tileM=64, leaving 664 KB for packedW).
#if defined(__aarch64__)
  const LongType convTileM = (Kpad > 2048) ? 16 : 32;
#else
  const LongType convTileM = (Kpad > 2048) ? 32 : kConvTileM;
#endif
  const LongType numMTiles = (M + convTileM - 1) / convTileM;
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
      baseEp.residualF32 = resF32Base ? (resF32Base + outGroupOffset) : nullptr;

      const bool preferMTileParallel =
          (numMTiles >= 2 * static_cast<LongType>(nThreads)) ||
          (M * Kpad > 4LL * 1024LL * 1024LL) ||
          (packedW->numPanels < nThreads);
      if (nThreads > 1 && numMTiles >= nThreads && preferMTileParallel) {
        // Large-M path (Kokoro decoder/generator Conv1D M=200..40,000):
        // Partition [0, M) evenly across threads (4-row aligned) to prevent tail-tile load imbalance,
        // and within each thread process L2-hot tileCol[<=convTileM * Kpad] chunks!
        const int actualThreads = static_cast<int>(std::min<LongType>(nThreads, numMTiles));
        samediff::Threads::parallel_tad(
            [&](uint64_t /*tid*/, int64_t tStart, int64_t tStop, int64_t /*inc*/) {
              thread_local std::vector<int8_t> tileCol;
              thread_local std::vector<int32_t> tileRowSums;
              for (int64_t t = tStart; t < tStop; ++t) {
                const LongType tMBegin = ((M * t) / actualThreads) & ~static_cast<LongType>(3);
                const LongType tMEnd = (t + 1 == actualThreads)
                                           ? M
                                           : (((M * (t + 1)) / actualThreads) & ~static_cast<LongType>(3));
                for (LongType mBegin = tMBegin; mBegin < tMEnd; mBegin += convTileM) {
                  const LongType mEnd = std::min<LongType>(mBegin + convTileM, tMEnd);
                  const LongType tileM = mEnd - mBegin;
                  if (tileM <= 0) continue;
                  tileCol.resize(static_cast<size_t>(tileM * Kpad));
                  buildConvIm2ColTileS8(xGroup, spatialDims, cInPerGroup, inH, inW, outH, outW,
                                        kH, kW, sH, sW, pTop, pLeft, dH, dW,
                                        mBegin, mEnd, K, Kpad, padS8, xBufIsUint8, tileCol.data());
                  GemmEpilogue ep = baseEp;
                  ep.outI32 = baseEp.outI32 ? (baseEp.outI32 + mBegin) : nullptr;
                  ep.outF32 = baseEp.outF32 ? (baseEp.outF32 + mBegin) : nullptr;
                  ep.residualF32 = baseEp.residualF32 ? (baseEp.residualF32 + mBegin) : nullptr;
                  if (anyWzpNonZero) {
                    computeRowSumsS8(tileCol.data(), tileM, K, Kpad, tileRowSums);
                    ep.rowSumA = tileRowSums.data();
                  } else {
                    ep.rowSumA = nullptr;
                  }
                  gemmPanelS8S8S32(tileCol.data(), tileM, K, Kpad, packedW, 0, packedW->numPanels, ep);
                }
              }
            },
            0, actualThreads, 1, actualThreads);
      } else if (nThreads > 1 && packedW->numPanels >= 2) {
        // Small/medium-M path: build shared compact smallCol[M * Kpad] once (multi-threaded when large),
        // then parallelize across N-panels via Threads::parallel_tad so each thread reads only 1/nThreads of packedW.
        thread_local std::vector<int8_t> smallCol;
        thread_local std::vector<int32_t> smallRowSums;
        smallCol.resize(static_cast<size_t>(M * Kpad));
        int8_t* smallColData = smallCol.data();
        if (M >= 4 * static_cast<LongType>(nThreads) && M * Kpad >= 262144) {
          samediff::Threads::parallel_tad(
              [&](uint64_t /*tid*/, int64_t tStart, int64_t tStop, int64_t /*inc*/) {
                for (int64_t t = tStart; t < tStop; ++t) {
                  const LongType mb = (M * t) / nThreads;
                  const LongType me = (M * (t + 1)) / nThreads;
                  if (mb < me) {
                    buildConvIm2ColTileS8(xGroup, spatialDims, cInPerGroup, inH, inW, outH, outW,
                                          kH, kW, sH, sW, pTop, pLeft, dH, dW,
                                          mb, me, K, Kpad, padS8, xBufIsUint8, smallColData + mb * Kpad);
                  }
                }
              },
              0, nThreads, 1, nThreads);
        } else {
          buildConvIm2ColTileS8(xGroup, spatialDims, cInPerGroup, inH, inW, outH, outW,
                                kH, kW, sH, sW, pTop, pLeft, dH, dW,
                                0, M, K, Kpad, padS8, xBufIsUint8, smallColData);
        }
        GemmEpilogue ep = baseEp;
        if (anyWzpNonZero) {
          computeRowSumsS8(smallColData, M, K, Kpad, smallRowSums);
          ep.rowSumA = smallRowSums.data();
        }
        const int8_t* smallColPtr = smallColData;
        const int actualThreads = static_cast<int>(std::min<LongType>(nThreads, packedW->numPanels));
        samediff::Threads::parallel_tad(
            [&](uint64_t /*tid*/, int64_t pStart, int64_t pStop, int64_t /*inc*/) {
              gemmPanelS8S8S32(smallColPtr, M, K, Kpad, packedW,
                               static_cast<LongType>(pStart), static_cast<LongType>(pStop), ep);
            },
            0, packedW->numPanels, 1, actualThreads);
      } else {
        // Serial cache-tiled path (L2-tiled, zero large im2col alloc!)
        thread_local std::vector<int8_t> tileCol;
        thread_local std::vector<int32_t> tileRowSums;
        for (LongType ti = 0; ti < numMTiles; ++ti) {
          const LongType mBegin = ti * convTileM;
          const LongType mEnd = std::min<LongType>(mBegin + convTileM, M);
          const LongType tileM = mEnd - mBegin;
          tileCol.resize(static_cast<size_t>(tileM * Kpad));
          buildConvIm2ColTileS8(xGroup, spatialDims, cInPerGroup, inH, inW, outH, outW,
                                kH, kW, sH, sW, pTop, pLeft, dH, dW,
                                mBegin, mEnd, K, Kpad, padS8, xBufIsUint8, tileCol.data());
          GemmEpilogue ep = baseEp;
          ep.outI32 = baseEp.outI32 ? (baseEp.outI32 + mBegin) : nullptr;
          ep.outF32 = baseEp.outF32 ? (baseEp.outF32 + mBegin) : nullptr;
          ep.residualF32 = baseEp.residualF32 ? (baseEp.residualF32 + mBegin) : nullptr;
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
