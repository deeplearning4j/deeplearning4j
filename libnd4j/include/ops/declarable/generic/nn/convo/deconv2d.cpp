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
// @author raver119@gmail.com
// @author Yurii Shyrma
//

#include <config.h>
#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#include <graph/kernelspec/ConvolutionWeightAxes.h>
#if NOT_EXCLUDED(OP_deconv2d)

#include <execution/Threads.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/FrozenConstantBufferRegistry.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/convo.h>
#include <ops/declarable/helpers/addBias.h>
#include <ops/declarable/helpers/col2im.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/convolution_compute_target.h>
#include <ops/declarable/helpers/convolution_output_type.h>
#include <ops/declarable/helpers/convolutions_quantized.h>
#include <graph/kernelspec/QuantizedConvolutionContract.h>
#include <ops/declarable/helpers/im2col.h>
#include <ops/declarable/helpers/matmul.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <list>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#if !defined(__CUDACC__) && defined(__aarch64__)
#include <arm_neon.h>
#endif
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU) && \
    defined(__aarch64__) && !(defined(HAVE_ONEDNN) && HAVE_ONEDNN)
namespace sd {
namespace ops {
namespace platforms {
bool tryRunOneDnnFast1dDeconvWithLeakyOutF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* z,
                                             NDArray* leakyZ, float leakyAlpha,
                                             LongType kW, LongType sW, LongType pW, LongType dW,
                                             LongType iW, LongType oW, int weightLayout);
}  // namespace platforms
}  // namespace ops
}  // namespace sd
#endif

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
size_t cpuConv1dTileColBytes();
}  // namespace detail
namespace ops {

namespace {

struct Deconv2dThreadScratchPool_ {
  static constexpr size_t kMaxRetainedBytes = 16ULL * 1024ULL * 1024ULL;
  struct Slot {
    NDArray* storage = nullptr;
    size_t capBytes = 0;
    DataType dtype = DataType::FLOAT32;
    ~Slot() { delete storage; }
    DataBuffer* acquire(size_t needBytes, DataType dt, LaunchContext* ctx) {
      if (storage != nullptr && dtype == dt && capBytes >= needBytes) {
        return storage->dataBuffer();
      }
      const size_t elemBytes = std::max<size_t>(1, DataTypeUtils::sizeOf(dt));
      const size_t targetBytes = std::min(kMaxRetainedBytes, std::max(needBytes, capBytes));
      const LongType allocElems = static_cast<LongType>((targetBytes + elemBytes - 1) / elemBytes);
      delete storage;
      std::vector<LongType> allocShape = {allocElems};
      storage = new NDArray('c', allocShape, dt, ctx);
      capBytes = static_cast<size_t>(allocElems) * elemBytes;
      dtype = dt;
      return storage->dataBuffer();
    }
  };
  Slot col;
  Slot inTile;
};

Deconv2dThreadScratchPool_& deconv2dThreadScratch_() {
  thread_local Deconv2dThreadScratchPool_ pool;
  return pool;
}

template <typename Fn>
void deconv2dRunSpinOrParallel_(LongType totalRows, LongType totalWork, Fn&& fn) {
  if (totalRows <= 0) return;
#if defined(__aarch64__)
  constexpr LongType kInlineThreshold = 65536;
#else
  constexpr LongType kInlineThreshold = 8192;
#endif
  if (totalRows <= 1 || totalWork <= kInlineThreshold) {
    fn(0, totalRows);
    return;
  }
  const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  LongType physMax = std::min<LongType>(16, envMax);
#if defined(__aarch64__) && !HAVE_ONEDNN
  // On <=4-core ARM64 with OpenBLAS (whose workers spin between GEMMs), cap memory-bandwidth
  // inPack/col2im loops to 2 threads so 7 runnable threads never fight over 4 cores.
  static const bool kSmallArmOpenBlas = (std::thread::hardware_concurrency() <= 4);
  if (kSmallArmOpenBlas) {
    physMax = std::min<LongType>(physMax, 2);
  }
#endif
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

bool deconvIsDenseC_(NDArray* arr) {
  if (arr == nullptr || arr->ordering() != 'c') return false;
  LongType expected = 1;
  for (int d = arr->rankOf() - 1; d >= 0; --d) {
    const LongType sz = arr->sizeAt(d);
    if (sz > 1 && arr->strideAt(d) != expected) return false;
    expected *= sz;
  }
  return true;
}

uint64_t deconv1dFastHash64_(const void* data, size_t bytes) {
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

static inline void deconv1dWidenHalfRowToF32_(const uint16_t* __restrict src, float* __restrict dst, LongType n) {
  LongType i = 0;
#if !defined(__CUDACC__) && defined(__F16C__) && defined(__AVX2__)
  for (; i + 8 <= n; i += 8) {
    __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h8));
  }
#elif !defined(__CUDACC__) && defined(__aarch64__)
  for (; i + 4 <= n; i += 4) {
    float16x4_t h4 = vreinterpret_f16_u16(vld1_u16(src + i));
    vst1q_f32(dst + i, vcvt_f32_f16(h4));
  }
#endif
  const auto* hPtr = reinterpret_cast<const float16*>(src);
  for (; i < n; ++i) {
    dst[i] = static_cast<float>(hPtr[i]);
  }
}

static inline void deconv1dWidenBf16RowToF32_(const uint16_t* __restrict src, float* __restrict dst, LongType n) {
  for (LongType i = 0; i < n; ++i) {
    const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
    std::memcpy(dst + i, &bits, sizeof(float));
  }
}

class Deconv1dWidenedWeightCache_ {
 public:
  static constexpr size_t kMaxBytes = 32ULL * 1024ULL * 1024ULL;
  static constexpr size_t kMaxEntries = 16;

  Deconv1dWidenedWeightCache_() {
    _purgeEpoch = sd::graph::weightCachePurgeEpoch();
    sd::graph::ThreadLocalWeightCacheHooks hooks;
    hooks.ctx = this;
    hooks.clearAll = &clearAllThunk;
    sd::graph::registerThreadLocalWeightCache(hooks);
  }

  ~Deconv1dWidenedWeightCache_() {
    sd::graph::unregisterThreadLocalWeightCache(this);
  }

  void clear() {
    _lru.clear();
    _byPtr.clear();
    _totalBytes = 0;
    _purgeEpoch = sd::graph::weightCachePurgeEpoch();
  }

  struct Entry {
    const void* weightPtr = nullptr;
    const DataBuffer* weightBuf = nullptr;
    DataType srcType = DataType::HALF;
    LongType iC = 0;
    LongType oC = 0;
    LongType kW = 0;
    LongType sIc = 0;
    LongType sOc = 0;
    LongType sKw = 0;
    bool asTransposed = false;  // true => [iC, oC * kW], false => [oC * kW, iC]
    bool isConstant = false;
    uint64_t contentGen = 0;
    size_t userBytes = 0;
    uint64_t userHash = 0;
    std::vector<float> packed;
  };

  float* getOrPackStrided(const void* wPtr, const DataBuffer* wBuf, DataType srcType, LongType iC, LongType oC,
                          LongType kW, LongType sIc, LongType sOc, LongType sKw, bool asTransposed) {
    const uint64_t curEpoch = sd::graph::weightCachePurgeEpoch();
    if (_purgeEpoch != curEpoch) {
      clear();
      _purgeEpoch = curEpoch;
    }
    const size_t elems = static_cast<size_t>(iC) * static_cast<size_t>(oC) * static_cast<size_t>(kW);
    const size_t srcElemBytes = (srcType == DataType::FLOAT32) ? sizeof(float) : sizeof(uint16_t);
    const size_t userBytes = elems * srcElemBytes;
    const size_t packedBytes = elems * sizeof(float);
    const uint64_t contentGen = (wBuf != nullptr) ? wBuf->contentGeneration() : 0ULL;
    bool isSealedFrozen = false;
    const bool isConst =
        (wBuf != nullptr &&
         (wBuf->isConstant ||
          (isSealedFrozen = sd::graph::isSealedFrozenConstantBuffer(wBuf, contentGen))));
    auto mapIt = _byPtr.find(wPtr);
    if (mapIt != _byPtr.end()) {
      for (auto it : mapIt->second) {
        if (it->srcType == srcType && it->iC == iC && it->oC == oC && it->kW == kW && it->sIc == sIc &&
            it->sOc == sOc && it->sKw == sKw && it->asTransposed == asTransposed) {
          if (it != _lru.begin()) _lru.splice(_lru.begin(), _lru, it);
          if (isConst && (it->isConstant || isSealedFrozen) && it->weightBuf == wBuf &&
              it->contentGen == contentGen && it->userBytes == userBytes) {
            it->isConstant = true;
            return it->packed.data();
          }
          const uint64_t userHash = deconv1dFastHash64_(wPtr, userBytes);
          if (it->userBytes != userBytes || it->userHash != userHash) {
            packAndWidenStrided(wPtr, srcType, iC, oC, kW, sIc, sOc, sKw, asTransposed, it->packed);
            it->userBytes = userBytes;
            it->userHash = userHash;
          }
          it->weightBuf = wBuf;
          it->isConstant = isConst;
          it->contentGen = contentGen;
          return it->packed.data();
        }
      }
    }
    const uint64_t userHash = isConst ? 0ULL : deconv1dFastHash64_(wPtr, userBytes);
    std::vector<float> packed(elems);
    packAndWidenStrided(wPtr, srcType, iC, oC, kW, sIc, sOc, sKw, asTransposed, packed);
    while (!_lru.empty() && (_totalBytes + packedBytes > kMaxBytes || _lru.size() >= kMaxEntries)) {
      evictBack();
    }
    _lru.push_front(Entry{wPtr, wBuf, srcType, iC, oC, kW, sIc, sOc, sKw, asTransposed, isConst, contentGen,
                          userBytes, userHash, std::move(packed)});
    _byPtr[wPtr].push_back(_lru.begin());
    _totalBytes += packedBytes;
    return _lru.front().packed.data();
  }

  static void packAndWidenStrided(const void* wPtr, DataType srcType, LongType iC, LongType oC, LongType kW,
                                  LongType sIc, LongType sOc, LongType sKw, bool asTransposed,
                                  std::vector<float>& dst) {
    const LongType totalElems = iC * oC * kW;
    if (srcType == DataType::FLOAT32) {
      const auto* srcF = static_cast<const float*>(wPtr);
      if (asTransposed) {
        std::memcpy(dst.data(), srcF, static_cast<size_t>(totalElems) * sizeof(float));
      } else if (sIc == 1) {
        const LongType totalRows = oC * kW;
        const size_t rowBytes = static_cast<size_t>(iC) * sizeof(float);
        deconv2dRunSpinOrParallel_(totalRows, totalElems * 2, [&](LongType start, LongType stop) {
          for (LongType row = start; row < stop; ++row) {
            const LongType oc = row / kW;
            const LongType kw = row % kW;
            std::memcpy(dst.data() + row * iC, srcF + oc * sOc + kw * sKw, rowBytes);
          }
        });
      } else {
        const LongType totalRows = oC * kW;
        deconv2dRunSpinOrParallel_(totalRows, totalElems * 2, [&](LongType start, LongType stop) {
          for (LongType row = start; row < stop; ++row) {
            const LongType oc = row / kW;
            const LongType kw = row % kW;
            const LongType base = oc * sOc + kw * sKw;
            float* dRow = dst.data() + row * iC;
            for (LongType ic = 0; ic < iC; ++ic) {
              dRow[ic] = srcF[base + ic * sIc];
            }
          }
        });
      }
      return;
    }
    const auto* src16 = static_cast<const uint16_t*>(wPtr);
    const bool isHalf = (srcType == DataType::HALF);
    if (asTransposed) {
      // Backing buffer is contiguous [iC, oC * kW] (dense wFormat==1 OR ONNX ConvTranspose_weightsPerm
      // permuted view): pure parallel SIMD widen with zero permute!
      const LongType rowLen = oC * kW;
      deconv2dRunSpinOrParallel_(iC, totalElems * 2, [&](LongType start, LongType stop) {
        for (LongType ic = start; ic < stop; ++ic) {
          if (isHalf) {
            deconv1dWidenHalfRowToF32_(src16 + ic * rowLen, dst.data() + ic * rowLen, rowLen);
          } else {
            deconv1dWidenBf16RowToF32_(src16 + ic * rowLen, dst.data() + ic * rowLen, rowLen);
          }
        }
      });
    } else if (sIc == 1) {
      // iC is contiguous: parallel fused permute + SIMD row widen into [oC * kW, iC].
      const LongType totalRows = oC * kW;
      deconv2dRunSpinOrParallel_(totalRows, totalElems * 2, [&](LongType start, LongType stop) {
        for (LongType row = start; row < stop; ++row) {
          const LongType oc = row / kW;
          const LongType kw = row % kW;
          const uint16_t* sRow = src16 + oc * sOc + kw * sKw;
          float* dRow = dst.data() + row * iC;
          if (isHalf) {
            deconv1dWidenHalfRowToF32_(sRow, dRow, iC);
          } else {
            deconv1dWidenBf16RowToF32_(sRow, dRow, iC);
          }
        }
      });
    } else {
      // General strided gather + widen into [oC * kW, iC].
      const LongType totalRows = oC * kW;
      const auto* hPtr = reinterpret_cast<const float16*>(src16);
      deconv2dRunSpinOrParallel_(totalRows, totalElems * 2, [&](LongType start, LongType stop) {
        for (LongType row = start; row < stop; ++row) {
          const LongType oc = row / kW;
          const LongType kw = row % kW;
          const LongType base = oc * sOc + kw * sKw;
          float* dRow = dst.data() + row * iC;
          if (isHalf) {
            for (LongType ic = 0; ic < iC; ++ic) {
              dRow[ic] = static_cast<float>(hPtr[base + ic * sIc]);
            }
          } else {
            for (LongType ic = 0; ic < iC; ++ic) {
              const uint32_t bits = static_cast<uint32_t>(src16[base + ic * sIc]) << 16;
              std::memcpy(dRow + ic, &bits, sizeof(float));
            }
          }
        }
      });
    }
  }

 private:
  static void clearAllThunk(void* ctx) {
    static_cast<Deconv1dWidenedWeightCache_*>(ctx)->clear();
  }

  void evictBack() {
    auto lastIt = std::prev(_lru.end());
    _totalBytes -= lastIt->packed.size() * sizeof(float);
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

Deconv1dWidenedWeightCache_& deconv1dWidenedWeightCache_() {
  static thread_local Deconv1dWidenedWeightCache_ cache;
  return cache;
}

#if !defined(__CUDACC__) && (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool deconvCpuHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static __attribute__((target("avx2"))) void deconv1dWriteInteriorR2Avx2_(
    float* __restrict outRow, const float* __restrict colCh, LongType tw, LongType iw0, LongType sW, LongType pW,
    LongType jBegin, LongType jEnd, bool fuseBias, float bVal) {
  LongType j = jBegin;
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vBias = _mm256_set1_ps(bVal);
  auto storePair64 = [](float* dst, __m128 v, bool hiHalf) {
    const __m128i vi = _mm_castps_si128(v);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), hiHalf ? _mm_srli_si128(vi, 8) : vi);
  };
  if (sW == 2) {
    for (; j + 8 <= jEnd; j += 8) {
      __m256 a0 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 0 * tw + j)),
                                _mm256_loadu_ps(colCh + 2 * tw + j - 1));
      __m256 a1 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 1 * tw + j)),
                                _mm256_loadu_ps(colCh + 3 * tw + j - 1));
      if (fuseBias) {
        a0 = _mm256_add_ps(a0, vBias);
        a1 = _mm256_add_ps(a1, vBias);
      }
      const __m256 u0 = _mm256_unpacklo_ps(a0, a1);
      const __m256 u1 = _mm256_unpackhi_ps(a0, a1);
      float* dst = outRow + (iw0 + j) * 2 - pW;
      _mm256_storeu_ps(dst + 0, _mm256_permute2f128_ps(u0, u1, 0x20));
      _mm256_storeu_ps(dst + 8, _mm256_permute2f128_ps(u0, u1, 0x31));
    }
  } else if (sW == 4) {
    for (; j + 8 <= jEnd; j += 8) {
      __m256 a0 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 0 * tw + j)),
                                _mm256_loadu_ps(colCh + 4 * tw + j - 1));
      __m256 a1 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 1 * tw + j)),
                                _mm256_loadu_ps(colCh + 5 * tw + j - 1));
      __m256 a2 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 2 * tw + j)),
                                _mm256_loadu_ps(colCh + 6 * tw + j - 1));
      __m256 a3 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 3 * tw + j)),
                                _mm256_loadu_ps(colCh + 7 * tw + j - 1));
      if (fuseBias) {
        a0 = _mm256_add_ps(a0, vBias);
        a1 = _mm256_add_ps(a1, vBias);
        a2 = _mm256_add_ps(a2, vBias);
        a3 = _mm256_add_ps(a3, vBias);
      }
      const __m256 t0 = _mm256_unpacklo_ps(a0, a1);
      const __m256 t1 = _mm256_unpackhi_ps(a0, a1);
      const __m256 t2 = _mm256_unpacklo_ps(a2, a3);
      const __m256 t3 = _mm256_unpackhi_ps(a2, a3);
      const __m256 r0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 r1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 r2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 r3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
      float* dst = outRow + (iw0 + j) * 4 - pW;
      _mm256_storeu_ps(dst + 0, _mm256_permute2f128_ps(r0, r1, 0x20));
      _mm256_storeu_ps(dst + 8, _mm256_permute2f128_ps(r2, r3, 0x20));
      _mm256_storeu_ps(dst + 16, _mm256_permute2f128_ps(r0, r1, 0x31));
      _mm256_storeu_ps(dst + 24, _mm256_permute2f128_ps(r2, r3, 0x31));
    }
  } else if (sW == 6) {
    for (; j + 8 <= jEnd; j += 8) {
      __m256 a0 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 0 * tw + j)),
                                _mm256_loadu_ps(colCh + 6 * tw + j - 1));
      __m256 a1 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 1 * tw + j)),
                                _mm256_loadu_ps(colCh + 7 * tw + j - 1));
      __m256 a2 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 2 * tw + j)),
                                _mm256_loadu_ps(colCh + 8 * tw + j - 1));
      __m256 a3 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 3 * tw + j)),
                                _mm256_loadu_ps(colCh + 9 * tw + j - 1));
      __m256 a4 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 4 * tw + j)),
                                _mm256_loadu_ps(colCh + 10 * tw + j - 1));
      __m256 a5 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 5 * tw + j)),
                                _mm256_loadu_ps(colCh + 11 * tw + j - 1));
      if (fuseBias) {
        a0 = _mm256_add_ps(a0, vBias);
        a1 = _mm256_add_ps(a1, vBias);
        a2 = _mm256_add_ps(a2, vBias);
        a3 = _mm256_add_ps(a3, vBias);
        a4 = _mm256_add_ps(a4, vBias);
        a5 = _mm256_add_ps(a5, vBias);
      }
      const __m256 t0 = _mm256_unpacklo_ps(a0, a1);
      const __m256 t1 = _mm256_unpackhi_ps(a0, a1);
      const __m256 t2 = _mm256_unpacklo_ps(a2, a3);
      const __m256 t3 = _mm256_unpackhi_ps(a2, a3);
      const __m256 r0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 r1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 r2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 r3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 p0 = _mm256_unpacklo_ps(a4, a5);
      const __m256 p1 = _mm256_unpackhi_ps(a4, a5);
      const __m128 p0lo = _mm256_castps256_ps128(p0);
      const __m128 p1lo = _mm256_castps256_ps128(p1);
      const __m128 p0hi = _mm256_extractf128_ps(p0, 1);
      const __m128 p1hi = _mm256_extractf128_ps(p1, 1);
      float* dst = outRow + (iw0 + j) * 6 - pW;
      _mm_storeu_ps(dst + 0, _mm256_castps256_ps128(r0));
      storePair64(dst + 4, p0lo, false);
      _mm_storeu_ps(dst + 6, _mm256_castps256_ps128(r1));
      storePair64(dst + 10, p0lo, true);
      _mm_storeu_ps(dst + 12, _mm256_castps256_ps128(r2));
      storePair64(dst + 16, p1lo, false);
      _mm_storeu_ps(dst + 18, _mm256_castps256_ps128(r3));
      storePair64(dst + 22, p1lo, true);
      _mm_storeu_ps(dst + 24, _mm256_extractf128_ps(r0, 1));
      storePair64(dst + 28, p0hi, false);
      _mm_storeu_ps(dst + 30, _mm256_extractf128_ps(r1, 1));
      storePair64(dst + 34, p0hi, true);
      _mm_storeu_ps(dst + 36, _mm256_extractf128_ps(r2, 1));
      storePair64(dst + 40, p1hi, false);
      _mm_storeu_ps(dst + 42, _mm256_extractf128_ps(r3, 1));
      storePair64(dst + 46, p1hi, true);
    }
  } else if (sW == 8) {
    for (; j + 8 <= jEnd; j += 8) {
      __m256 a0 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 0 * tw + j)),
                                _mm256_loadu_ps(colCh + 8 * tw + j - 1));
      __m256 a1 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 1 * tw + j)),
                                _mm256_loadu_ps(colCh + 9 * tw + j - 1));
      __m256 a2 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 2 * tw + j)),
                                _mm256_loadu_ps(colCh + 10 * tw + j - 1));
      __m256 a3 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 3 * tw + j)),
                                _mm256_loadu_ps(colCh + 11 * tw + j - 1));
      __m256 a4 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 4 * tw + j)),
                                _mm256_loadu_ps(colCh + 12 * tw + j - 1));
      __m256 a5 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 5 * tw + j)),
                                _mm256_loadu_ps(colCh + 13 * tw + j - 1));
      __m256 a6 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 6 * tw + j)),
                                _mm256_loadu_ps(colCh + 14 * tw + j - 1));
      __m256 a7 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 7 * tw + j)),
                                _mm256_loadu_ps(colCh + 15 * tw + j - 1));
      if (fuseBias) {
        a0 = _mm256_add_ps(a0, vBias);
        a1 = _mm256_add_ps(a1, vBias);
        a2 = _mm256_add_ps(a2, vBias);
        a3 = _mm256_add_ps(a3, vBias);
        a4 = _mm256_add_ps(a4, vBias);
        a5 = _mm256_add_ps(a5, vBias);
        a6 = _mm256_add_ps(a6, vBias);
        a7 = _mm256_add_ps(a7, vBias);
      }
      const __m256 lt0 = _mm256_unpacklo_ps(a0, a1);
      const __m256 lt1 = _mm256_unpackhi_ps(a0, a1);
      const __m256 lt2 = _mm256_unpacklo_ps(a2, a3);
      const __m256 lt3 = _mm256_unpackhi_ps(a2, a3);
      const __m256 lr0 = _mm256_shuffle_ps(lt0, lt2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 lr1 = _mm256_shuffle_ps(lt0, lt2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 lr2 = _mm256_shuffle_ps(lt1, lt3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 lr3 = _mm256_shuffle_ps(lt1, lt3, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 ht0 = _mm256_unpacklo_ps(a4, a5);
      const __m256 ht1 = _mm256_unpackhi_ps(a4, a5);
      const __m256 ht2 = _mm256_unpacklo_ps(a6, a7);
      const __m256 ht3 = _mm256_unpackhi_ps(a6, a7);
      const __m256 hr0 = _mm256_shuffle_ps(ht0, ht2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 hr1 = _mm256_shuffle_ps(ht0, ht2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 hr2 = _mm256_shuffle_ps(ht1, ht3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 hr3 = _mm256_shuffle_ps(ht1, ht3, _MM_SHUFFLE(3, 2, 3, 2));
      float* dst = outRow + (iw0 + j) * 8 - pW;
      _mm256_storeu_ps(dst + 0, _mm256_permute2f128_ps(lr0, hr0, 0x20));
      _mm256_storeu_ps(dst + 8, _mm256_permute2f128_ps(lr1, hr1, 0x20));
      _mm256_storeu_ps(dst + 16, _mm256_permute2f128_ps(lr2, hr2, 0x20));
      _mm256_storeu_ps(dst + 24, _mm256_permute2f128_ps(lr3, hr3, 0x20));
      _mm256_storeu_ps(dst + 32, _mm256_permute2f128_ps(lr0, hr0, 0x31));
      _mm256_storeu_ps(dst + 40, _mm256_permute2f128_ps(lr1, hr1, 0x31));
      _mm256_storeu_ps(dst + 48, _mm256_permute2f128_ps(lr2, hr2, 0x31));
      _mm256_storeu_ps(dst + 56, _mm256_permute2f128_ps(lr3, hr3, 0x31));
    }
  } else if (sW == 10) {
    for (; j + 8 <= jEnd; j += 8) {
      __m256 a0 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 0 * tw + j)),
                                _mm256_loadu_ps(colCh + 10 * tw + j - 1));
      __m256 a1 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 1 * tw + j)),
                                _mm256_loadu_ps(colCh + 11 * tw + j - 1));
      __m256 a2 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 2 * tw + j)),
                                _mm256_loadu_ps(colCh + 12 * tw + j - 1));
      __m256 a3 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 3 * tw + j)),
                                _mm256_loadu_ps(colCh + 13 * tw + j - 1));
      __m256 a4 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 4 * tw + j)),
                                _mm256_loadu_ps(colCh + 14 * tw + j - 1));
      __m256 a5 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 5 * tw + j)),
                                _mm256_loadu_ps(colCh + 15 * tw + j - 1));
      __m256 a6 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 6 * tw + j)),
                                _mm256_loadu_ps(colCh + 16 * tw + j - 1));
      __m256 a7 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 7 * tw + j)),
                                _mm256_loadu_ps(colCh + 17 * tw + j - 1));
      __m256 a8 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 8 * tw + j)),
                                _mm256_loadu_ps(colCh + 18 * tw + j - 1));
      __m256 a9 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 9 * tw + j)),
                                _mm256_loadu_ps(colCh + 19 * tw + j - 1));
      if (fuseBias) {
        a0 = _mm256_add_ps(a0, vBias);
        a1 = _mm256_add_ps(a1, vBias);
        a2 = _mm256_add_ps(a2, vBias);
        a3 = _mm256_add_ps(a3, vBias);
        a4 = _mm256_add_ps(a4, vBias);
        a5 = _mm256_add_ps(a5, vBias);
        a6 = _mm256_add_ps(a6, vBias);
        a7 = _mm256_add_ps(a7, vBias);
        a8 = _mm256_add_ps(a8, vBias);
        a9 = _mm256_add_ps(a9, vBias);
      }
      const __m256 lt0 = _mm256_unpacklo_ps(a0, a1);
      const __m256 lt1 = _mm256_unpackhi_ps(a0, a1);
      const __m256 lt2 = _mm256_unpacklo_ps(a2, a3);
      const __m256 lt3 = _mm256_unpackhi_ps(a2, a3);
      const __m256 lr0 = _mm256_shuffle_ps(lt0, lt2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 lr1 = _mm256_shuffle_ps(lt0, lt2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 lr2 = _mm256_shuffle_ps(lt1, lt3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 lr3 = _mm256_shuffle_ps(lt1, lt3, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 ht0 = _mm256_unpacklo_ps(a4, a5);
      const __m256 ht1 = _mm256_unpackhi_ps(a4, a5);
      const __m256 ht2 = _mm256_unpacklo_ps(a6, a7);
      const __m256 ht3 = _mm256_unpackhi_ps(a6, a7);
      const __m256 hr0 = _mm256_shuffle_ps(ht0, ht2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 hr1 = _mm256_shuffle_ps(ht0, ht2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 hr2 = _mm256_shuffle_ps(ht1, ht3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 hr3 = _mm256_shuffle_ps(ht1, ht3, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 p0 = _mm256_unpacklo_ps(a8, a9);
      const __m256 p1 = _mm256_unpackhi_ps(a8, a9);
      const __m128 p0lo = _mm256_castps256_ps128(p0);
      const __m128 p1lo = _mm256_castps256_ps128(p1);
      const __m128 p0hi = _mm256_extractf128_ps(p0, 1);
      const __m128 p1hi = _mm256_extractf128_ps(p1, 1);
      float* dst = outRow + (iw0 + j) * 10 - pW;
      _mm256_storeu_ps(dst + 0, _mm256_permute2f128_ps(lr0, hr0, 0x20));
      storePair64(dst + 8, p0lo, false);
      _mm256_storeu_ps(dst + 10, _mm256_permute2f128_ps(lr1, hr1, 0x20));
      storePair64(dst + 18, p0lo, true);
      _mm256_storeu_ps(dst + 20, _mm256_permute2f128_ps(lr2, hr2, 0x20));
      storePair64(dst + 28, p1lo, false);
      _mm256_storeu_ps(dst + 30, _mm256_permute2f128_ps(lr3, hr3, 0x20));
      storePair64(dst + 38, p1lo, true);
      _mm256_storeu_ps(dst + 40, _mm256_permute2f128_ps(lr0, hr0, 0x31));
      storePair64(dst + 48, p0hi, false);
      _mm256_storeu_ps(dst + 50, _mm256_permute2f128_ps(lr1, hr1, 0x31));
      storePair64(dst + 58, p0hi, true);
      _mm256_storeu_ps(dst + 60, _mm256_permute2f128_ps(lr2, hr2, 0x31));
      storePair64(dst + 68, p1hi, false);
      _mm256_storeu_ps(dst + 70, _mm256_permute2f128_ps(lr3, hr3, 0x31));
      storePair64(dst + 78, p1hi, true);
    }
  }
  for (; j < jEnd; ++j) {
    float* dst = outRow + (iw0 + j) * sW - pW;
    if (fuseBias) {
      for (LongType r = 0; r < sW; ++r) {
        dst[r] = ((0.0f + colCh[r * tw + j]) + colCh[(r + sW) * tw + (j - 1)]) + bVal;
      }
    } else {
      for (LongType r = 0; r < sW; ++r) {
        dst[r] = (0.0f + colCh[r * tw + j]) + colCh[(r + sW) * tw + (j - 1)];
      }
    }
  }
}
#endif

template <typename T>
static inline void deconv1dWriteInteriorR2_(T* __restrict outRow, const T* __restrict colCh, LongType tw,
                                            LongType iw0, LongType sW, LongType pW, LongType jBegin, LongType jEnd,
                                            bool fuseBias, T bVal) {
#if !defined(__CUDACC__) && (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if constexpr (std::is_same<T, float>::value) {
    if ((sW == 2 || sW == 4 || sW == 6 || sW == 8 || sW == 10) && (jEnd - jBegin) >= 8 && deconvCpuHasAvx2_()) {
      deconv1dWriteInteriorR2Avx2_(outRow, colCh, tw, iw0, sW, pW, jBegin, jEnd, fuseBias, bVal);
      return;
    }
  }
#endif
  LongType j = jBegin;
#if !defined(__CUDACC__) && defined(__aarch64__)
  if constexpr (std::is_same<T, float>::value) {
    if (sW == 2 || sW == 4 || sW == 6 || sW == 8 || sW == 10) {
      const float32x4_t vZero = vdupq_n_f32(0.0f);
      const float32x4_t vBias = vdupq_n_f32(bVal);
      auto transpose4x4 = [](float32x4_t r0, float32x4_t r1, float32x4_t r2, float32x4_t r3,
                             float32x4_t& c0, float32x4_t& c1, float32x4_t& c2, float32x4_t& c3) {
        const float32x4_t t0 = vtrn1q_f32(r0, r1);
        const float32x4_t t1 = vtrn2q_f32(r0, r1);
        const float32x4_t t2 = vtrn1q_f32(r2, r3);
        const float32x4_t t3 = vtrn2q_f32(r2, r3);
        c0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
        c1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
        c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
        c3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
      };
      if (sW == 2) {
        for (; j + 4 <= jEnd; j += 4) {
          float32x4_t a0 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 0 * tw + j)), vld1q_f32(colCh + 2 * tw + j - 1));
          float32x4_t a1 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 1 * tw + j)), vld1q_f32(colCh + 3 * tw + j - 1));
          if (fuseBias) {
            a0 = vaddq_f32(a0, vBias);
            a1 = vaddq_f32(a1, vBias);
          }
          float32x4x2_t pair = {{a0, a1}};
          vst2q_f32(outRow + (iw0 + j) * 2 - pW, pair);
        }
      } else if (sW == 4) {
        const float* p0 = colCh + 0 * tw;
        const float* p1 = colCh + 1 * tw;
        const float* p2 = colCh + 2 * tw;
        const float* p3 = colCh + 3 * tw;
        const float* q0 = colCh + 4 * tw;
        const float* q1 = colCh + 5 * tw;
        const float* q2 = colCh + 6 * tw;
        const float* q3 = colCh + 7 * tw;
        for (; j + 4 <= jEnd; j += 4) {
          float32x4_t a0 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(p0 + j)), vld1q_f32(q0 + j - 1));
          float32x4_t a1 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(p1 + j)), vld1q_f32(q1 + j - 1));
          float32x4_t a2 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(p2 + j)), vld1q_f32(q2 + j - 1));
          float32x4_t a3 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(p3 + j)), vld1q_f32(q3 + j - 1));
          if (fuseBias) {
            a0 = vaddq_f32(a0, vBias);
            a1 = vaddq_f32(a1, vBias);
            a2 = vaddq_f32(a2, vBias);
            a3 = vaddq_f32(a3, vBias);
          }
          float32x4_t o0, o1, o2, o3;
          transpose4x4(a0, a1, a2, a3, o0, o1, o2, o3);
          float* dst = outRow + (iw0 + j) * 4 - pW;
          vst1q_f32(dst + 0, o0);
          vst1q_f32(dst + 4, o1);
          vst1q_f32(dst + 8, o2);
          vst1q_f32(dst + 12, o3);
        }
      } else if (sW == 6) {
        for (; j + 4 <= jEnd; j += 4) {
          float32x4_t a0 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 0 * tw + j)), vld1q_f32(colCh + 6 * tw + j - 1));
          float32x4_t a1 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 1 * tw + j)), vld1q_f32(colCh + 7 * tw + j - 1));
          float32x4_t a2 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 2 * tw + j)), vld1q_f32(colCh + 8 * tw + j - 1));
          float32x4_t a3 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 3 * tw + j)), vld1q_f32(colCh + 9 * tw + j - 1));
          float32x4_t a4 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 4 * tw + j)), vld1q_f32(colCh + 10 * tw + j - 1));
          float32x4_t a5 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 5 * tw + j)), vld1q_f32(colCh + 11 * tw + j - 1));
          if (fuseBias) {
            a0 = vaddq_f32(a0, vBias);
            a1 = vaddq_f32(a1, vBias);
            a2 = vaddq_f32(a2, vBias);
            a3 = vaddq_f32(a3, vBias);
            a4 = vaddq_f32(a4, vBias);
            a5 = vaddq_f32(a5, vBias);
          }
          float32x4_t o0, o1, o2, o3;
          transpose4x4(a0, a1, a2, a3, o0, o1, o2, o3);
          const float32x4_t p0 = vzip1q_f32(a4, a5);
          const float32x4_t p1 = vzip2q_f32(a4, a5);
          float* dst = outRow + (iw0 + j) * 6 - pW;
          vst1q_f32(dst + 0, o0);
          vst1_f32(dst + 4, vget_low_f32(p0));
          vst1q_f32(dst + 6, o1);
          vst1_f32(dst + 10, vget_high_f32(p0));
          vst1q_f32(dst + 12, o2);
          vst1_f32(dst + 16, vget_low_f32(p1));
          vst1q_f32(dst + 18, o3);
          vst1_f32(dst + 22, vget_high_f32(p1));
        }
      } else if (sW == 8) {
        const float* p0 = colCh + 0 * tw;
        const float* p1 = colCh + 1 * tw;
        const float* p2 = colCh + 2 * tw;
        const float* p3 = colCh + 3 * tw;
        const float* p4 = colCh + 4 * tw;
        const float* p5 = colCh + 5 * tw;
        const float* p6 = colCh + 6 * tw;
        const float* p7 = colCh + 7 * tw;
        const float* q0 = colCh + 8 * tw;
        const float* q1 = colCh + 9 * tw;
        const float* q2 = colCh + 10 * tw;
        const float* q3 = colCh + 11 * tw;
        const float* q4 = colCh + 12 * tw;
        const float* q5 = colCh + 13 * tw;
        const float* q6 = colCh + 14 * tw;
        const float* q7 = colCh + 15 * tw;
        for (; j + 4 <= jEnd; j += 4) {
          float32x4_t a0 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(p0 + j)), vld1q_f32(q0 + j - 1));
          float32x4_t a1 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(p1 + j)), vld1q_f32(q1 + j - 1));
          float32x4_t a2 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(p2 + j)), vld1q_f32(q2 + j - 1));
          float32x4_t a3 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(p3 + j)), vld1q_f32(q3 + j - 1));
          float32x4_t a4 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(p4 + j)), vld1q_f32(q4 + j - 1));
          float32x4_t a5 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(p5 + j)), vld1q_f32(q5 + j - 1));
          float32x4_t a6 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(p6 + j)), vld1q_f32(q6 + j - 1));
          float32x4_t a7 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(p7 + j)), vld1q_f32(q7 + j - 1));
          if (fuseBias) {
            a0 = vaddq_f32(a0, vBias);
            a1 = vaddq_f32(a1, vBias);
            a2 = vaddq_f32(a2, vBias);
            a3 = vaddq_f32(a3, vBias);
            a4 = vaddq_f32(a4, vBias);
            a5 = vaddq_f32(a5, vBias);
            a6 = vaddq_f32(a6, vBias);
            a7 = vaddq_f32(a7, vBias);
          }
          float32x4_t lo0, lo1, lo2, lo3;
          float32x4_t hi0, hi1, hi2, hi3;
          transpose4x4(a0, a1, a2, a3, lo0, lo1, lo2, lo3);
          transpose4x4(a4, a5, a6, a7, hi0, hi1, hi2, hi3);
          float* dst = outRow + (iw0 + j) * 8 - pW;
          vst1q_f32(dst + 0, lo0);
          vst1q_f32(dst + 4, hi0);
          vst1q_f32(dst + 8, lo1);
          vst1q_f32(dst + 12, hi1);
          vst1q_f32(dst + 16, lo2);
          vst1q_f32(dst + 20, hi2);
          vst1q_f32(dst + 24, lo3);
          vst1q_f32(dst + 28, hi3);
        }
      } else {
        for (; j + 4 <= jEnd; j += 4) {
          float32x4_t a0 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 0 * tw + j)), vld1q_f32(colCh + 10 * tw + j - 1));
          float32x4_t a1 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 1 * tw + j)), vld1q_f32(colCh + 11 * tw + j - 1));
          float32x4_t a2 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 2 * tw + j)), vld1q_f32(colCh + 12 * tw + j - 1));
          float32x4_t a3 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 3 * tw + j)), vld1q_f32(colCh + 13 * tw + j - 1));
          float32x4_t a4 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 4 * tw + j)), vld1q_f32(colCh + 14 * tw + j - 1));
          float32x4_t a5 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 5 * tw + j)), vld1q_f32(colCh + 15 * tw + j - 1));
          float32x4_t a6 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 6 * tw + j)), vld1q_f32(colCh + 16 * tw + j - 1));
          float32x4_t a7 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 7 * tw + j)), vld1q_f32(colCh + 17 * tw + j - 1));
          float32x4_t a8 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 8 * tw + j)), vld1q_f32(colCh + 18 * tw + j - 1));
          float32x4_t a9 = vaddq_f32(vaddq_f32(vZero, vld1q_f32(colCh + 9 * tw + j)), vld1q_f32(colCh + 19 * tw + j - 1));
          if (fuseBias) {
            a0 = vaddq_f32(a0, vBias);
            a1 = vaddq_f32(a1, vBias);
            a2 = vaddq_f32(a2, vBias);
            a3 = vaddq_f32(a3, vBias);
            a4 = vaddq_f32(a4, vBias);
            a5 = vaddq_f32(a5, vBias);
            a6 = vaddq_f32(a6, vBias);
            a7 = vaddq_f32(a7, vBias);
            a8 = vaddq_f32(a8, vBias);
            a9 = vaddq_f32(a9, vBias);
          }
          float32x4_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
          transpose4x4(a0, a1, a2, a3, lo0, lo1, lo2, lo3);
          transpose4x4(a4, a5, a6, a7, hi0, hi1, hi2, hi3);
          const float32x4_t p0 = vzip1q_f32(a8, a9);
          const float32x4_t p1 = vzip2q_f32(a8, a9);
          float* dst = outRow + (iw0 + j) * 10 - pW;
          vst1q_f32(dst + 0, lo0);
          vst1q_f32(dst + 4, hi0);
          vst1_f32(dst + 8, vget_low_f32(p0));
          vst1q_f32(dst + 10, lo1);
          vst1q_f32(dst + 14, hi1);
          vst1_f32(dst + 18, vget_high_f32(p0));
          vst1q_f32(dst + 20, lo2);
          vst1q_f32(dst + 24, hi2);
          vst1_f32(dst + 28, vget_low_f32(p1));
          vst1q_f32(dst + 30, lo3);
          vst1q_f32(dst + 34, hi3);
          vst1_f32(dst + 38, vget_high_f32(p1));
        }
      }
    }
  }
#endif
  const T zeroT = static_cast<T>(0);
  for (; j < jEnd; ++j) {
    T* dst = outRow + (iw0 + j) * sW - pW;
    if (fuseBias) {
      for (LongType r = 0; r < sW; ++r) {
        dst[r] = ((zeroT + colCh[r * tw + j]) + colCh[(r + sW) * tw + (j - 1)]) + bVal;
      }
    } else {
      for (LongType r = 0; r < sW; ++r) {
        dst[r] = (zeroT + colCh[r * tw + j]) + colCh[(r + sW) * tw + (j - 1)];
      }
    }
  }
}

template <typename T>
void deconv1dCpuTiledNchw_(NDArray* input, NDArray* weights, NDArray* output, const T* biasPtr, int wFormat,
                           LongType bS, LongType iC, LongType iW, LongType oC, LongType oW,
                           LongType kW, LongType sW, LongType pW, LongType dW) {
  auto* ctx = input->getContext();
  const LongType colRows = oC * kW;

  // Prepare weights for direct GEMM: [oC*kW, iC] * [iC, tw] -> [oC*kW, tw].
  // For ONNX wFormat==1 ([iC, oC, 1, kW]), weights is already contiguous [iC, oC*kW] so
  // transX=true avoids copying/transposing weights altogether. When weights are stored in
  // HALF/BFLOAT16 (e.g. .sdz FP16 weight quantization), fuse SIMD widen + layout pack once
  // into the content-hash-verified thread-local cache (eliminating ~38ms scalar cast+dup).
  NDArray* weightsCast = nullptr;
  NDArray* weightsCopy = nullptr;
  NDArray* w2d = nullptr;
  bool transW = false;
  std::vector<LongType> w2dTransShape = {iC, colRows};
  std::vector<LongType> w2dDirectShape = {colRows, iC};
  bool usedFastWiden = false;
  std::vector<float> transientWidenedW;
  if constexpr (std::is_same<T, float>::value) {
    const DataType wDt = weights->dataType();
    if ((wDt == DataType::FLOAT32 || wDt == DataType::HALF || wDt == DataType::BFLOAT16) &&
        !weights->hasPaddedBuffer() && weights->rankOf() == 4 && weights->lengthOf() == iC * oC * kW &&
        (wFormat == 0 || wFormat == 1 || wFormat == 2)) {
      int axKw = 1, axOc = 2, axIc = 3;
      if (wFormat == 1) {
        axIc = 0; axOc = 1; axKw = 3;
      } else if (wFormat == 2) {
        axIc = 0; axKw = 2; axOc = 3;
      }
      if (weights->sizeAt(axKw) == kW && weights->sizeAt(axOc) == oC && weights->sizeAt(axIc) == iC) {
        const LongType sKw = weights->strideAt(axKw);
        const LongType sOc = weights->strideAt(axOc);
        const LongType sIc = weights->strideAt(axIc);
        if (sKw >= 0 && sOc >= 0 && sIc >= 0) {
          const bool isContigIcOcKw = (kW == 1 || sKw == 1) && (oC == 1 || sOc == kW) && (iC == 1 || sIc == oC * kW);
          const bool isContigOcKwIc = (iC == 1 || sIc == 1) && (kW == 1 || sKw == iC) && (oC == 1 || sOc == kW * iC);
          const LongType maxOff = (iC - 1) * sIc + (oC - 1) * sOc + (kW - 1) * sKw;
          const LongType totalElems = iC * oC * kW;
          const void* wBase = weights->bufferWithOffset(0);
          if (wDt == DataType::FLOAT32 && isContigOcKwIc) {
            w2d = new NDArray(const_cast<void*>(wBase), 'c', w2dDirectShape, DataType::FLOAT32, ctx, false);
            transW = false;
            usedFastWiden = true;
          } else if (wDt == DataType::FLOAT32 && isContigIcOcKw) {
            w2d = new NDArray(const_cast<void*>(wBase), 'c', w2dTransShape, DataType::FLOAT32, ctx, false);
            transW = true;
            usedFastWiden = true;
          } else {
            const bool packTrans = (wDt != DataType::FLOAT32) && isContigIcOcKw;
            float* packedPtr = nullptr;
            if (maxOff == totalElems - 1 &&
                static_cast<size_t>(totalElems) * sizeof(float) <= Deconv1dWidenedWeightCache_::kMaxBytes) {
              packedPtr = deconv1dWidenedWeightCache_().getOrPackStrided(wBase, weights->dataBuffer(), wDt, iC, oC, kW,
                                                                         sIc, sOc, sKw, packTrans);
            } else {
              transientWidenedW.resize(static_cast<size_t>(totalElems));
              Deconv1dWidenedWeightCache_::packAndWidenStrided(wBase, wDt, iC, oC, kW, sIc, sOc, sKw, packTrans,
                                                               transientWidenedW);
              packedPtr = transientWidenedW.data();
            }
            if (packTrans) {
              w2d = new NDArray(packedPtr, 'c', w2dTransShape, DataType::FLOAT32, ctx, false);
              transW = true;
            } else {
              w2d = new NDArray(packedPtr, 'c', w2dDirectShape, DataType::FLOAT32, ctx, false);
              transW = false;
            }
            usedFastWiden = true;
          }
        }
      }
    }
  }
  if (!usedFastWiden) {
    weightsCast = (weights->dataType() != output->dataType()) ? weights->cast(output->dataType()) : nullptr;
    NDArray* wSrc = weightsCast != nullptr ? weightsCast : weights;
    if (wFormat == 1 && deconvIsDenseC_(wSrc)) {
      w2d = wSrc->reshape('c', w2dTransShape, false);
      transW = true;
    } else if (wFormat == 1) {
      weightsCopy = wSrc->dup('c');
      w2d = weightsCopy->reshape('c', w2dTransShape, false);
      transW = true;
    } else if (wFormat == 0) {
      // [1, kW, oC, iC] -> [oC, 1, kW, iC]
      std::vector<LongType> perm0 = {2, 0, 1, 3};
      NDArray* wp = wSrc->permute(perm0, false, false);
      weightsCopy = wp->dup('c');
      delete wp;
      w2d = weightsCopy->reshape('c', w2dDirectShape, false);
      transW = false;
    } else {
      // [iC, 1, kW, oC] -> [oC, 1, kW, iC]
      std::vector<LongType> perm2 = {3, 1, 2, 0};
      NDArray* wp = wSrc->permute(perm2, false, false);
      weightsCopy = wp->dup('c');
      delete wp;
      w2d = weightsCopy->reshape('c', w2dDirectShape, false);
      transW = false;
    }
  }

  const size_t maxTileColBytes = sd::detail::cpuConv1dTileColBytes();
  const size_t colRowBytes = static_cast<size_t>(colRows) * sizeof(T);
  const LongType maxTileW = std::max<LongType>(
      1, static_cast<LongType>(maxTileColBytes / std::max<size_t>(1, colRowBytes)));
  const LongType tileW = std::min<LongType>(iW, maxTileW);

  const size_t colTileBytes = static_cast<size_t>(colRows) * static_cast<size_t>(tileW) * sizeof(T);
  const bool usePooledCol = colTileBytes <= Deconv2dThreadScratchPool_::kMaxRetainedBytes;
  NDArray* ownedColTile = nullptr;
  DataBuffer* colBuf = nullptr;
  if (usePooledCol) {
    colBuf = deconv2dThreadScratch_().col.acquire(colTileBytes, output->dataType(), ctx);
  } else {
    std::vector<LongType> colTileShape = {colRows, tileW};
    ownedColTile = new NDArray('c', colTileShape, output->dataType(), ctx);
    colBuf = ownedColTile->dataBuffer();
  }

  const bool needInPack = (tileW < iW);
  const size_t inTileBytes = static_cast<size_t>(iC) * static_cast<size_t>(tileW) * sizeof(T);
  const bool usePooledIn = needInPack && inTileBytes <= Deconv2dThreadScratchPool_::kMaxRetainedBytes;
  NDArray* ownedInTile = nullptr;
  DataBuffer* inPackBuf = nullptr;
  if (needInPack) {
    if (usePooledIn) {
      inPackBuf = deconv2dThreadScratch_().inTile.acquire(inTileBytes, input->dataType(), ctx);
    } else {
      std::vector<LongType> inTileShape = {iC, tileW};
      ownedInTile = new NDArray('c', inTileShape, input->dataType(), ctx);
      inPackBuf = ownedInTile->dataBuffer();
    }
  }

  const T* inBase = static_cast<const T*>(input->buffer());
  T* outBase = static_cast<T*>(output->buffer());
  const LongType inBatchStride = iC * iW;
  const LongType outBatchStride = oC * oW;
  const bool fuseBias = (biasPtr != nullptr);

  // Fast write-only col2im + fused bias for dW == 1, pW >= 0, kW >= sW, kW % sW == 0
  // (covers 100% of HiFi-GAN/VITS upsampling deconvs: (16,8), (8,4), (4,2)).
  // Each tile owns a disjoint interior output range [oIntBegin, oIntEnd) written ONCE
  // contiguously without memset or kW-pass stride-sW read-modify-write; only tiny seams
  // (~sW floats per tile boundary) are zeroed, scatter-accumulated, and bias-added.
  const bool useWriteOnlyCol2im = (dW == 1 && pW >= 0 && sW >= 1 && kW >= sW && (kW % sW) == 0);
  const LongType R = useWriteOnlyCol2im ? (kW / sW) : 0;
  struct TileBounds_ {
    LongType iw0;
    LongType tw;
    LongType jIntBegin;
    LongType jIntEnd;
    LongType oIntBegin;
    LongType oIntEnd;
  };
  std::vector<TileBounds_> tiles;
  std::vector<std::pair<LongType, LongType>> seams;
  if (useWriteOnlyCol2im) {
    const LongType gMinNonNeg = (pW + sW - 1) / sW;
    const LongType gMaxEnd = (oW + pW) / sW;
    LongType coveredEnd = 0;
    for (LongType iw0 = 0; iw0 < iW; iw0 += tileW) {
      const LongType tw = std::min<LongType>(tileW, iW - iw0);
      LongType jB = std::max<LongType>(R - 1, gMinNonNeg - iw0);
      LongType jE = std::min<LongType>(tw, gMaxEnd - iw0);
      if (jB > tw) jB = tw;
      if (jE < jB) jE = jB;
      const LongType oB = (jB < jE) ? ((iw0 + jB) * sW - pW) : 0;
      const LongType oE = (jB < jE) ? ((iw0 + jE) * sW - pW) : 0;
      tiles.push_back(TileBounds_{iw0, tw, jB, jE, oB, oE});
      if (jB < jE) {
        if (oB > coveredEnd) {
          seams.push_back({coveredEnd, oB});
        }
        coveredEnd = oE;
      }
    }
    if (coveredEnd < oW) {
      seams.push_back({coveredEnd, oW});
    }
  }

  for (LongType b = 0; b < bS; ++b) {
    const T* inBatch = inBase + b * inBatchStride;
    T* outBatch = outBase + b * outBatchStride;
    if (!useWriteOnlyCol2im) {
      std::memset(outBatch, 0, static_cast<size_t>(outBatchStride) * sizeof(T));
    } else if (!seams.empty()) {
      for (LongType oc = 0; oc < oC; ++oc) {
        T* outRow = outBatch + oc * oW;
        for (const auto& s : seams) {
          std::memset(outRow + s.first, 0, static_cast<size_t>(s.second - s.first) * sizeof(T));
        }
      }
    }

    size_t tileIdx = 0;
    for (LongType iw0 = 0; iw0 < iW; iw0 += tileW, ++tileIdx) {
      const LongType tw = std::min<LongType>(tileW, iW - iw0);
      auto* colShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(output->dataType(), 'c', {colRows, tw});
      NDArray colSlice(colBuf, colShapeInfo, ctx, 0, false);

      if (!needInPack) {
        auto* inShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(input->dataType(), 'c', {iC, iW});
        NDArray inSlice(input->dataBuffer(), inShapeInfo, ctx, input->offset() + b * inBatchStride, false);
        MmulHelper::matmul(w2d, &inSlice, &colSlice, transW, false, 1.0, 0.0);
      } else {
        auto* inShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(input->dataType(), 'c', {iC, tw});
        NDArray inSlice(inPackBuf, inShapeInfo, ctx, 0, false);
        T* inPackPtr = static_cast<T*>(inSlice.buffer());
        const size_t copyBytes = static_cast<size_t>(tw) * sizeof(T);
        deconv2dRunSpinOrParallel_(iC, iC * tw, [&](LongType cStart, LongType cEnd) {
          for (LongType c = cStart; c < cEnd; ++c) {
            std::memcpy(inPackPtr + c * tw, inBatch + c * iW + iw0, copyBytes);
          }
        });
        MmulHelper::matmul(w2d, &inSlice, &colSlice, transW, false, 1.0, 0.0);
      }

      const T* colPtr = static_cast<const T*>(colSlice.buffer());
      const LongType totalWork = oC * kW * tw;
      if (useWriteOnlyCol2im) {
        const TileBounds_& tb = tiles[tileIdx];
        const bool hasInterior = (tb.jIntBegin < tb.jIntEnd);
        const T zeroT = static_cast<T>(0);
        auto writeInteriorRange = [&](T* outRow, const T* colCh, T bVal, LongType jStart, LongType jStop) {
          if (R == 2) {
            deconv1dWriteInteriorR2_<T>(outRow, colCh, tw, iw0, sW, pW, jStart, jStop, fuseBias, bVal);
          } else {
            for (LongType j = jStart; j < jStop; ++j) {
              T* dst = outRow + (iw0 + j) * sW - pW;
              for (LongType r = 0; r < sW; ++r) {
                T acc = zeroT;
                for (LongType m = 0; m < R; ++m) {
                  acc += colCh[(r + m * sW) * tw + (j - m)];
                }
                if (fuseBias) acc += bVal;
                dst[r] = acc;
              }
            }
          }
        };
        auto writeSeams = [&](T* outRow, const T* colCh) {
          for (LongType kw = 0; kw < kW; ++kw) {
            const T* colRow = colCh + kw * tw;
            const LongType baseO = kw - pW + iw0 * sW;
            LongType jStart = baseO >= 0 ? 0 : (-baseO + sW - 1) / sW;
            LongType jEnd = (oW - 1 - baseO) < 0 ? 0 : (oW - 1 - baseO) / sW + 1;
            if (jStart < 0) jStart = 0;
            if (jStart > tw) jStart = tw;
            if (jEnd < jStart) jEnd = jStart;
            if (jEnd > tw) jEnd = tw;
            if (!hasInterior) {
              for (LongType j = jStart; j < jEnd; ++j) outRow[baseO + j * sW] += colRow[j];
            } else {
              // Skip the interior range [oIntBegin, oIntEnd) in O(1): only visit the <= R edge indices.
              LongType jSkipBegin = (tb.oIntBegin <= baseO) ? 0 : (tb.oIntBegin - baseO + sW - 1) / sW;
              LongType jSkipEnd = (tb.oIntEnd <= baseO) ? 0 : (tb.oIntEnd - baseO + sW - 1) / sW;
              if (jSkipBegin < jStart) jSkipBegin = jStart;
              if (jSkipBegin > jEnd) jSkipBegin = jEnd;
              if (jSkipEnd < jSkipBegin) jSkipEnd = jSkipBegin;
              if (jSkipEnd > jEnd) jSkipEnd = jEnd;
              for (LongType j = jStart; j < jSkipBegin; ++j) outRow[baseO + j * sW] += colRow[j];
              for (LongType j = jSkipEnd; j < jEnd; ++j) outRow[baseO + j * sW] += colRow[j];
            }
          }
        };
        if (oC >= 8) {
          deconv2dRunSpinOrParallel_(oC, totalWork, [&](LongType ocStart, LongType ocEnd) {
            for (LongType oc = ocStart; oc < ocEnd; ++oc) {
              T* outRow = outBatch + oc * oW;
              const T* colCh = colPtr + oc * kW * tw;
              const T bVal = fuseBias ? biasPtr[oc] : zeroT;
              if (hasInterior) writeInteriorRange(outRow, colCh, bVal, tb.jIntBegin, tb.jIntEnd);
              writeSeams(outRow, colCh);
            }
          });
        } else {
          const LongType jLen = hasInterior ? (tb.jIntEnd - tb.jIntBegin) : 0;
          for (LongType oc = 0; oc < oC; ++oc) {
            T* outRow = outBatch + oc * oW;
            const T* colCh = colPtr + oc * kW * tw;
            const T bVal = fuseBias ? biasPtr[oc] : zeroT;
            if (hasInterior) {
              deconv2dRunSpinOrParallel_(jLen, jLen * kW * 2, [&](LongType offStart, LongType offEnd) {
                writeInteriorRange(outRow, colCh, bVal, tb.jIntBegin + offStart, tb.jIntBegin + offEnd);
              });
            }
            writeSeams(outRow, colCh);
          }
        }
      } else {
        deconv2dRunSpinOrParallel_(oC, totalWork, [&](LongType ocStart, LongType ocEnd) {
          for (LongType oc = ocStart; oc < ocEnd; ++oc) {
            T* outRow = outBatch + oc * oW;
            const T* colCh = colPtr + oc * kW * tw;
            for (LongType kw = 0; kw < kW; ++kw) {
              const T* colRow = colCh + kw * tw;
              const LongType baseO = kw * dW - pW + iw0 * sW;
              LongType jStart = baseO >= 0 ? 0 : (-baseO + sW - 1) / sW;
              LongType jEnd = (oW - 1 - baseO) < 0 ? 0 : (oW - 1 - baseO) / sW + 1;
              if (jStart < 0) jStart = 0;
              if (jStart > tw) jStart = tw;
              if (jEnd < jStart) jEnd = jStart;
              if (jEnd > tw) jEnd = tw;
              if (sW == 1) {
                for (LongType j = jStart; j < jEnd; ++j) outRow[baseO + j] += colRow[j];
              } else {
                for (LongType j = jStart; j < jEnd; ++j) outRow[baseO + j * sW] += colRow[j];
              }
            }
          }
        });
      }
    }

    if (fuseBias) {
      if (useWriteOnlyCol2im) {
        if (!seams.empty()) {
          for (LongType oc = 0; oc < oC; ++oc) {
            T* outRow = outBatch + oc * oW;
            const T bVal = biasPtr[oc];
            for (const auto& s : seams) {
              for (LongType o = s.first; o < s.second; ++o) {
                outRow[o] += bVal;
              }
            }
          }
        }
      } else {
        deconv2dRunSpinOrParallel_(oC, outBatchStride, [&](LongType ocStart, LongType ocEnd) {
          for (LongType oc = ocStart; oc < ocEnd; ++oc) {
            T* outRow = outBatch + oc * oW;
            const T bVal = biasPtr[oc];
            PRAGMA_OMP_SIMD
            for (LongType o = 0; o < oW; ++o) {
              outRow[o] += bVal;
            }
          }
        });
      }
    }
  }

  delete ownedInTile;
  delete ownedColTile;
  delete w2d;
  delete weightsCopy;
  delete weightsCast;
}

}  // namespace

CUSTOM_OP_IMPL(deconv2d, 2, 1, false, 0, 9) {
  auto input = INPUT_VARIABLE(0);                               // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  auto weights = INPUT_VARIABLE(1);                             // [kH, kW, oC, iC], [iC, oC, kH, kW], [iC, kH, kW, oC]
  auto bias = block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;  // [oC]

  auto output = OUTPUT_NULLIFIED(0);  // [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCHW)

  REQUIRE_TRUE(input->rankOf() == 4, 0,
               "CUSTOM DECONV2D OP: rank of input array must be equal to 4, but got %i instead !", input->rankOf());
  REQUIRE_TRUE(weights->rankOf() == 4, 0,
               "CUSTOM DECONV2D OP: rank of weights array must be equal to 4, but got %i instead !", weights->rankOf());

  LongType sH = INT_ARG(2);                                                          // strides height
  LongType sW = INT_ARG(3);                                                          // strides width
  sd::LongType pH = INT_ARG(4);                                                          // paddings height
  sd::LongType  pW = INT_ARG(5);                                                          // paddings width
  LongType dH = INT_ARG(6);                                                          // dilations height
  LongType dW = INT_ARG(7);                                                          // dilations width
  int isSameMode = INT_ARG(8);                                                  // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;             // INT_ARG(9): 0-NCHW,  1-NHWC
  int wFormat = block.getIArguments()->size() > 10
                ? INT_ARG(10)
                : 0;  // 0 - [kH, kW, oC, iC], 1 - [iC, oC, kH, kW], 2 - [iC, kH, kW, oC]
  // A non-positive kernel iArg is read from the weights' own kernel axes in wFormat order
  // (kernelspec::convolutionWeightKernelAxis, shared with every conv op and the central contract).
  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0)
                               : weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 0));  // kernel height
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1)
                               : weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 1));  // kernel width

  LongType bS, iC, iH, iW, oC, oH,
      oW;  // batch size, input channels, input height/width, output channels, output height/width;
  LongType indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *output, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWoC, indWiC, indWkH, indOoH);

  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, oC, iC);
  REQUIRE_TRUE(weights->isSameShape(expectedWeightsShape), 0,
               "CUSTOM DECONV2D OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(), ShapeUtils::shapeAsString(weights).c_str());
  if (bias)
  REQUIRE_TRUE(bias->rankOf() <= 2 && oC == bias->lengthOf(), 0,
               "CUSTOM DECONV2D OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got %i, %i "
               "instead !",
               oC, bias->rankOf(), bias->lengthOf());

  std::vector<LongType> outputPermute = {0,3,1,2};
  if (!isNCHW) output = output->permute(outputPermute, false, false);  // [bS, oH, oW, oC] -> [bS, oC, oH, oW]

  if (isSameMode)  // Use deconv-specific padding calculation for SAME mode
    ConvolutionUtils::calcPaddingDeconv2D(pH, pW, oH, oW, iH, iW, kH, kW, sH, sW, dH, dW);

  // UINT8/INT8 data x INT8 weights: the quantized contract (int32 accumulation, FLOAT32 output) oneDNN's int8
  // deconvolution implements; the floating tensorDot + col2im path below has no integer kernel. `output` is the
  // [bS, oC, oH, oW] view here (permuted above for NHWC).
  if (helpers::isQuantizedConvolutionInput(input->dataType(), weights->dataType())) {
    const helpers::QuantizedConvGeometry geometry = helpers::deconv2dQuantizedGeometry(
        input, weights, bias, output, kH, kW, sH, sW, pH, pW, dH, dW, isNCHW, wFormat);
    helpers::deconv2dQuantized(block.launchContext(), input, weights, bias, output, geometry);
    if (!isNCHW) delete output;
    return sd::Status::OK;
  }

  std::vector<sd::LongType> colShape = {bS, oC, kH, kW, iH, iW};
  // MmulHelper::tensorDot below contracts weights against input and assigns the product into columns,
  // which is caller-supplied (not re-allocated by tensorDot/mmul), so columns' own dtype is what the
  // product is finally stored as. col2im reads columns and writes its image in one type, so both have the compute
  // type (convolution_compute_target.h): the output's type (helpers::convolutionOutputType, this op's DECLARE_SHAPE_FN)
  // joined with the data, the weights and the bias. A FLOAT input paired with HALF/BFLOAT16 weights keeps its FLOAT
  // precision through columns, a bias wider than the output is added at its own precision, and the result is rounded
  // into `output` once.
  helpers::ConvolutionComputeTarget target(
      output, helpers::convolutionComputeType(output->dataType(), {input, weights, bias}));

  // CPU 1D NCHW tiled fast path (HiFi-GAN / vocoder upsampling): avoids untiled 100+ MiB
  // [bS, oC, 1, kW, 1, iW] columns allocation, avoids MmulHelper::tensorDot permute/copy overhead,
  // reuses bounded thread-local <= 8 MiB tile scratch, and runs direct BLAS SGEMM + parallel scatter.
  const DataType computeDt = target.get()->dataType();
  const bool canCpuTiled1D =
      !sd::graph::dspHasDeviceMemory() && isNCHW != 0 &&
      iH == 1 && oH == 1 && kH == 1 && pH == 0 && sH == 1 && dH == 1 &&
      sW > 0 && dW > 0 && bS > 0 && iC > 0 && iW > 0 && oC > 0 && oW > 0 && kW > 0 &&
      (computeDt == DataType::FLOAT32 || computeDt == DataType::DOUBLE) &&
      input->dataType() == computeDt && DataTypeUtils::isR(weights->dataType()) &&
      deconvIsDenseC_(input) && deconvIsDenseC_(target.get()) &&
      target.get()->dataBuffer() != input->dataBuffer() &&
      target.get()->dataBuffer() != weights->dataBuffer() &&
      (bias == nullptr || target.get()->dataBuffer() != bias->dataBuffer());
  if (canCpuTiled1D) {
    const bool fuseBias =
        bias != nullptr && bias->dataType() == computeDt && bias->lengthOf() == oC &&
        shape::isDenseRowMajor(bias->shapeInfo());
    if (fuseBias) {
      NDArray::preparePrimaryUse({target.get()}, {input, weights, bias});
    } else {
      NDArray::preparePrimaryUse({target.get()}, {input, weights});
    }
    if (computeDt == DataType::FLOAT32) {
      bool ranFastArm64Deconv = false;
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU) && \
    defined(__aarch64__) && !(defined(HAVE_ONEDNN) && HAVE_ONEDNN)
      if (weights->dataType() == DataType::FLOAT32 && dW == 1 && sW > 1 && pW >= 0 &&
          wFormat >= 0 && wFormat <= 2) {
        ranFastArm64Deconv = sd::ops::platforms::tryRunOneDnnFast1dDeconvWithLeakyOutF32(
            input, weights, fuseBias ? bias : nullptr, target.get(),
            /*leakyZ=*/nullptr, 0.0f, kW, sW, pW, dW, iW, oW, static_cast<int>(wFormat));
      }
#endif
      if (!ranFastArm64Deconv) {
        const float* biasF32 = fuseBias ? static_cast<const float*>(bias->buffer()) : nullptr;
        deconv1dCpuTiledNchw_<float>(input, weights, target.get(), biasF32, wFormat, bS, iC, iW, oC, oW, kW, sW, pW, dW);
      }
    } else {
      const double* biasF64 = fuseBias ? static_cast<const double*>(bias->buffer()) : nullptr;
      deconv1dCpuTiledNchw_<double>(input, weights, target.get(), biasF64, wFormat, bS, iC, iW, oC, oW, kW, sW, pW, dW);
    }
    if (fuseBias) {
      NDArray::registerPrimaryUse({target.get()}, {input, weights, bias});
    } else {
      NDArray::registerPrimaryUse({target.get()}, {input, weights});
      helpers::addConvolutionBias(block, *target.get(), bias, true);
    }
    target.roundIntoOutput();
    if (!isNCHW) {
      delete output;
    }
    return sd::Status::OK;
  }

  NDArray columns(input->ordering(), colShape, target.get()->dataType(), block.launchContext());

  //----- calculation of output -----//
  // Contract weights[indWiC] with input[indIOioC]. MmulHelper::tensorDot produces
  // [non-contracted weight axes in their own ascending original-axis order..., non-contracted input
  // axes...]; the weights' two non-contracted roles are its channel axis (indWoC) and its two kernel
  // axes (indWkH, indWkH + 1 -- kernelspec::convolutionWeightKernelAxis always keeps them adjacent),
  // wherever wFormat places them. `columns` is laid out as [bS, oC, kH, kW, iH, iW], so permuting it
  // into that same ascending-axis order and letting tensorDot write straight through the permuted
  // view (permutForC) gives the right result for every wFormat -- the identical pattern deconv2d_bp
  // already uses for gradW (see gradWAxes below), generalized here instead of hardcoding the
  // wFormat=0 axis order ([kH,kW,oC,...]) that silently mismatches wFormat=1's true order
  // ([oC,kH,kW,...]).
  std::vector<LongType> axes_a = {indWiC};
  std::vector<LongType> axes_b = {indIOioC};
  std::vector<std::pair<LongType, LongType>> freeWeightAxes = {
      {indWkH, 2},      // kH lives at columns axis 2
      {indWkH + 1, 3},  // kW lives at columns axis 3
      {indWoC, 1}};     // the weights' channel axis lives at columns axis 1 (oC)
  std::sort(freeWeightAxes.begin(), freeWeightAxes.end());
  std::vector<LongType> permutForC = {freeWeightAxes[0].second, freeWeightAxes[1].second,
                                      freeWeightAxes[2].second, 0, 4, 5};

  sd::MmulHelper::tensorDot(weights, input, &columns, axes_a, axes_b, permutForC);

  LaunchContext* ctx = block.launchContext();
  helpers::col2im(*ctx, &columns, target.get(), sH, sW, pH, pW, oH, oW, dH,
                  dW);  // [bS, oC, kH, kW, iH, iW] is de-convoluted to [bS, oC, oH, oW]

  //----- add biases if required, in the compute type, then the one rounding into output -----//
  helpers::addConvolutionBias(block, *target.get(), bias, true);
  target.roundIntoOutput();

  if (!isNCHW) {
    delete output;
  }

  return sd::Status::OK;
}
DECLARE_TYPES(deconv2d) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  // The output has helpers::matmulOutputType(input, weights) (the shape function), conv2d's rule: floating, or one
  // integer type for an integer pair. The body's MmulHelper::tensorDot, col2im (SD_COMMON_TYPES) and addBias each have
  // their integer instantiations, so an integer pair runs in that type, as conv2d's integer path does.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS});
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(deconv2d) {
  auto inputShapeInfo = inputShape->at(0);    // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  auto weightsShapeInfo = inputShape->at(1);  // [kH, kW, oC, iC], [iC, oC, kH, kW], [iC, kH, kW, oC]
  auto biasShapeInfo = block.width() > 2 ? inputShape->at(2) : nullptr;  // [oC]

  const int rank = 4;
  REQUIRE_TRUE(shape::rank(inputShapeInfo) == rank, 0,
               "CUSTOM DECONV2D OP: rank of input array must be equal to %i, but got %i instead !", rank,
               shape::rank(inputShapeInfo));
  REQUIRE_TRUE(shape::rank(weightsShapeInfo) == rank, 0,
               "CUSTOM DECONV2D OP: rank of weights array must be equal to %i, but got %i instead !", rank,
               shape::rank(weightsShapeInfo));

  LongType sH = INT_ARG(2);                                                                          // strides height
  LongType sW = INT_ARG(3);                                                                          // strides width
  LongType pH = INT_ARG(4);                                                                          // paddings height
  LongType pW = INT_ARG(5);                                                                          // paddings width
  LongType dH = INT_ARG(6);                                                                          // dilations height
  LongType dW = INT_ARG(7);                                                                          // dilations width
  int isSameMode = INT_ARG(8);                                                                  // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;  // INT_ARG(9): 1-NHWC, 0-NCHW
  int wFormat = block.getIArguments()->size() > 10
                ? INT_ARG(10)
                : 0;  // 0 - [kH, kW, oC, iC], 1 - [iC, oC, kH, kW], 2 - [iC, kH, kW, oC]
  // Same kernel resolution as the op body: non-positive iArg -> the weights' kernel axis in wFormat order.
  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0)
                               : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                     kernelspec::convolutionWeightKernelAxis(wFormat, 0)));
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1)
                               : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                     kernelspec::convolutionWeightKernelAxis(wFormat, 1)));

  LongType indIOioC, indIiH, indWoC(0 == wFormat ? 2 : (1 == wFormat ? 1 : 3));
  if (!isNCHW) {
    indIOioC = 3;
    indIiH = 1;
  } else {
    indIOioC = 1;
    indIiH = 2;
  }

  const LongType bS = inputShapeInfo[1];             // batch size
  const LongType iH = inputShapeInfo[indIiH + 1];    // input height
  const LongType iW = inputShapeInfo[indIiH + 2];    // input width
  const LongType iC = inputShapeInfo[indIOioC + 1];  // input channels
  const LongType oC = weightsShapeInfo[indWoC + 1];  // output channels

  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, oC, iC);
  REQUIRE_TRUE(shape::shapeEquals(4, expectedWeightsShape.data(), shape::rank(weightsShapeInfo),
                                  shape::shapeOf(weightsShapeInfo)),
               0, "CUSTOM DECONV2D OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(),
               ShapeUtils::shapeAsString(weightsShapeInfo).c_str());
  if (biasShapeInfo)
  REQUIRE_TRUE(shape::rank(biasShapeInfo) <= 2 && oC == shape::length(biasShapeInfo), 0,
               "CUSTOM DECONV2D OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got %i, %i "
               "instead !",
               oC, biasShapeInfo[0], shape::length(biasShapeInfo));

  LongType oH, oW;  // output height, width
  ConvolutionUtils::calcOutSizeDeconv2D(oH, oW, kH, kW, sH, sW, pH, pW, dH, dW, iH, iW, isSameMode);

  sd::LongType outputShape[4];

  outputShape[0] = bS;
  if (isNCHW) {
    outputShape[1] = oC;
    outputShape[2] = oH;
    outputShape[3] = oW;
  } else {
    outputShape[1] = oH;
    outputShape[2] = oW;
    outputShape[3] = oC;
  }

  // A quantized (UINT8/INT8 x INT8) call dequantizes its int32 accumulator into FLOAT32. Every other
  // call keeps helpers::matmulOutputType(input, weights) (helpers/matmul.h) -- the same authority
  // MmulHelper uses for its own output allocation -- rather than hardcoding the weights' type, so a
  // FLOAT input paired with HALF/BFLOAT16 weights is widened, not narrowed.
  // A floating product is the output type; a non-floating one joins the bias (convolution_output_type.h). A bias wider
  // than a floating output is added at its own precision and rounded into it once (convolution_compute_target.h).
  const DataType outputType = helpers::convolutionOutputType(*inputShape, true);
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outputType, shape::order(inputShapeInfo), 4, outputShape));
}

DECLARE_TYPES(deconv2d_bp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(deconv2d_bp, 3, 2, false, 0, 9) {
  auto input = INPUT_VARIABLE(0);                               // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCDHW)
  auto weights = INPUT_VARIABLE(1);                             // [kH, kW, oC, iC], [iC, oC, kH, kW], [iC, kH, kW, oC]
  auto bias = block.width() > 3 ? INPUT_VARIABLE(2) : nullptr;  // [oC]
  auto gradO = block.width() > 3
               ? INPUT_VARIABLE(3)
               : INPUT_VARIABLE(2);  // [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCDHW), epsilon_next
  // Widen only (widened_gradient_operands.h): a floating gradO types every gradient and the call computes on its
  // operands as given, as before; an integer or bool gradO gives every gradient the operands' joined floating type,
  // and each non-floating operand is converted to it.
  helpers::WidenedGradientOperands operands(*this->getOpDescriptor(), {input, weights, bias, gradO}, !gradO->isR(),
                                            block.launchContext());
  input = operands[0];
  weights = operands[1];
  bias = operands[2];
  gradO = operands[3];

  auto gradI = OUTPUT_VARIABLE(0);  // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCDHW), gradI
  auto gradW = OUTPUT_VARIABLE(1);  // [kH, kW, oC, iC], [iC, oC, kH, kW], [iC, kH, kW, oC]
  auto gradB = block.width() > 3 ? OUTPUT_VARIABLE(2) : nullptr;  // [oC]

  REQUIRE_TRUE(input->rankOf() == 4, 0,
               "CUSTOM DECONV2D_BP OP: rank of input array must be equal to 4, but got %i instead !", input->rankOf());
  REQUIRE_TRUE(weights->rankOf() == 4, 0,
               "CUSTOM DECONV2D_BP OP: rank of weights array must be equal to 4 , but got %i instead !",
               weights->rankOf());
  REQUIRE_TRUE(
      gradO->rankOf() == 4, 0,
      "CUSTOM DECONV2D_BP OP: rank of output gradients (next epsilon) array must be equal to 4, but got %i instead !",
      gradO->rankOf());

  LongType sH = INT_ARG(2);                                                          // strides height
  LongType sW = INT_ARG(3);                                                          // strides width
  sd::LongType pH = INT_ARG(4);                                                          // paddings height
  sd::LongType pW = INT_ARG(5);                                                          // paddings width
  LongType dH = INT_ARG(6);                                                          // dilations height
  LongType dW = INT_ARG(7);                                                          // dilations width
  int isSameMode = INT_ARG(8);                                                  // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;             // INT_ARG(9): 1-NHWC, 0-NCHW
  int wFormat = block.getIArguments()->size() > 10
                ? INT_ARG(10)
                : 0;  // 0 - [kH, kW, oC, iC], 1 - [iC, oC, kH, kW], 2 - [iC, kH, kW, oC]
  // Non-positive kernel iArg -> the weights' kernel axis in wFormat order (kernelspec::convolutionWeightKernelAxis).
  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0)
                               : weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 0));  // kernel height
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1)
                               : weights->sizeAt(kernelspec::convolutionWeightKernelAxis(wFormat, 1));  // kernel width

  LongType bS, iC, iH, iW, oC, oH,
      oW;  // batch size, input channels, input height/width, output channels, output height/width;
  LongType indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *gradO, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWoC, indWiC, indWkH, indOoH);

  LongType trueoH, trueoW;  // true output height, width
  ConvolutionUtils::calcOutSizeDeconv2D(trueoH, trueoW, kH, kW, sH, sW, pH, pW, dH, dW, iH, iW, isSameMode);

  std::vector<sd::LongType> expectedGradOShape =
      ShapeUtils::composeShapeUsingDimsAndIdx({bS, oC, trueoH, trueoW, 0, indIOioC, indOoH, indOoH + 1});
  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, oC, iC);
  REQUIRE_TRUE(gradO->isSameShape(expectedGradOShape), 0,
               "CUSTOM DECONV2D_BP OP: wrong shape of output gradients (next epsilon) array, expected is %s, but got "
               "%s instead !",
               ShapeUtils::shapeAsString(expectedGradOShape).c_str(), ShapeUtils::shapeAsString(gradO).c_str());
  REQUIRE_TRUE(weights->isSameShape(expectedWeightsShape), 0,
               "CUSTOM DECONV2D_BP OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(), ShapeUtils::shapeAsString(weights).c_str());
  if (bias)
  REQUIRE_TRUE(bias->rankOf() <= 2 && oC == bias->lengthOf(), 0,
               "CUSTOM DECONV2D_BP OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got %i, "
               "%i instead !",
               oC, bias->rankOf(), bias->lengthOf());

  if (isSameMode) {  // SAME - use deconv-specific padding calculation
    ConvolutionUtils::calcPaddingDeconv2D(pH, pW, oH, oW, iH, iW, kH, kW, sH, sW, dH, dW);
  }

  // ----- calculation of gradI -> pass it through conv2d_ff ----- //
  sd::ops::conv2d conv2d;

  const sd::Status status =
      conv2d.execute({gradO, weights}, {gradI}, {}, {kH, kW, sH, sW, pH, pW, dH, dW, isSameMode, !isNCHW, wFormat}, {});
  if (status != sd::Status::OK) return status;

  // -----prepare permutation arrays and axes for dot product ----- //
  std::vector<LongType> inputAxes;

  if (!isNCHW) {
    std::vector<LongType> permuteDims = {0,3,1,2};
    gradO = gradO->permute(permuteDims, false, false);  // [bS, oH, oW, oC] -> [bS, oC, oH, oW]
    inputAxes = {0, 1, 2};                              // bS, iH, iW
  } else
    inputAxes = {0, 2, 3};  // bS, iH, iW

  std::vector<LongType> gradWAxes;  // empty for wFormat = 1
  if (0 == wFormat)
    gradWAxes = {3, 2, 0, 1};
  else if (2 == wFormat)
    gradWAxes = {0, 3, 1, 2};
  std::vector<sd::LongType> colShape = {bS, oC, kH, kW, iH, iW};

  // ----- calculation of gradW ----- //
  // The columns are gradO's own (im2col reads and writes one type), so they take gradO's type. The data's type is
  // the data's alone: an integer or bool input does not share it with its gradient.
  NDArray columns(input->ordering(), colShape, gradO->dataType(), block.launchContext());

  LaunchContext* ctx = block.launchContext();
  NDArray *zero = NDArrayFactory::create(0.f, input->getContext());
  helpers::im2col(
      *ctx, *gradO, columns, kH, kW, sH, sW, pH, pW, dH, dW,
     *zero );  // [bS, oC, oH, oW] is convoluted to [bS, oC, kH, kW, iH, iW]
  std::vector<LongType> mulDims = {0,4,5};
  MmulHelper::tensorDot(input, &columns, gradW, inputAxes, mulDims,
                        gradWAxes);  // [bS, iC, iH, iW]/[bS, iH, iW, iC] x [bS, oC, kH, kW, iH, iW] = [iC, oC, kH, kW]

  // ----- calculation of gradB ----- //
  if (gradB) {
    std::vector<LongType> bShape = {gradB->lengthOf()};
    if (gradB->rankOf() == 2) gradB = gradB->reshape(gradB->ordering(), bShape, false);
    std::vector<sd::LongType> axesForReduction = {0, 2, 3};  // bS, oH, oW
    gradO->reduceAlongDimension(reduce::Sum, gradB, &axesForReduction);  // sum over bS, oH, oW
    if (gradB != OUTPUT_VARIABLE(2)) delete gradB;
  }

  if (!isNCHW) delete gradO;

  delete zero;
  return sd::Status::OK;
}

DECLARE_SHAPE_FN(deconv2d_bp) {
  auto inputShapeInfo = inputShape->at(0);    // [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCDHW)
  auto weightsShapeInfo = inputShape->at(1);  // [kH, kW, oC, iC], [iC, oC, kH, kW], [iC, kH, kW, oC]
  sd::LongType const* biasShapeInfo = block.width() > 3 ? inputShape->at(2) : nullptr;  // [oC]
  auto gradOShapeInfo = block.width() > 3
                        ? inputShape->at(3)
                        : inputShape->at(2);  // [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCDHW), epsilon_next
  // Widen only (widened_gradient_operands.h): every gradient has gradO's type, as before, when it is floating, and the
  // operands' joined floating type for an integer or bool gradO (the body then converts the non-floating operands).
  const DataType gradientType = helpers::widenedGradientType(
      ArrayOptions::dataType(gradOShapeInfo), joinedFloatingOutputType(*this->getOpDescriptor(), *inputShape));

  const int rank = 4;
  REQUIRE_TRUE(shape::rank(inputShapeInfo) == rank, 0,
               "CUSTOM DECONV2D_BP OP: rank of input array must be equal to %i, but got %i instead !", rank,
               shape::rank(inputShapeInfo));
  REQUIRE_TRUE(shape::rank(weightsShapeInfo) == rank, 0,
               "CUSTOM DECONV2D_BP OP: rank of weights array must be equal to %i , but got %i instead !", rank,
               shape::rank(weightsShapeInfo));
  REQUIRE_TRUE(
      shape::rank(gradOShapeInfo) == rank, 0,
      "CUSTOM DECONV2D_BP OP: rank of output gradients (next epsilon) array must be equal to %i, but got %i instead !",
      rank, shape::rank(gradOShapeInfo));

  LongType sH = INT_ARG(2);                                                                          // strides height
  LongType sW = INT_ARG(3);                                                                          // strides width
  LongType pH = INT_ARG(4);                                                                          // paddings height
  LongType pW = INT_ARG(5);                                                                          // paddings width
  LongType dH = INT_ARG(6);                                                                          // dilations height
  LongType dW = INT_ARG(7);                                                                          // dilations width
  int isSameMode = INT_ARG(8);                                                                  // 0-VALID, 1-SAME
  int isNCHW = block.getIArguments()->size() > 9 ? !INT_ARG(9) : 1;  // INT_ARG(9): 1-NHWC, 0-NCHW
  int wFormat = block.getIArguments()->size() > 10
                ? INT_ARG(10)
                : 0;  // 0 - [kH, kW, oC, iC], 1 - [iC, oC, kH, kW], 2 - [iC, kH, kW, oC]
  // Same kernel resolution as the op body: non-positive iArg -> the weights' kernel axis in wFormat order.
  LongType kH = INT_ARG(0) > 0 ? INT_ARG(0)
                               : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                     kernelspec::convolutionWeightKernelAxis(wFormat, 0)));
  LongType kW = INT_ARG(1) > 0 ? INT_ARG(1)
                               : shape::sizeAt(weightsShapeInfo, static_cast<sd::LongType>(
                                                                     kernelspec::convolutionWeightKernelAxis(wFormat, 1)));

  LongType indIOioC, indIiH, indOoH, indWoC(0 == wFormat ? 2 : (1 == wFormat ? 1 : 3));
  if (!isNCHW) {
    indIOioC = 3;
    indIiH = 1;
    indOoH = 1;
  } else {
    indIOioC = 1;
    indIiH = 2;
    indOoH = 2;
  }

  const LongType bS = inputShapeInfo[1];             // batch size
  const LongType iH = inputShapeInfo[indIiH + 1];    // input height
  const LongType iW = inputShapeInfo[indIiH + 2];    // input width
  const LongType iC = inputShapeInfo[indIOioC + 1];  // input channels
  const LongType oC = weightsShapeInfo[indWoC + 1];  // output channels

  LongType trueoH, trueoW;  // true output height, width
  ConvolutionUtils::calcOutSizeDeconv2D(trueoH, trueoW, kH, kW, sH, sW, pH, pW, dH, dW, iH, iW, isSameMode);

  std::vector<sd::LongType> expectedGradOShape =
      ShapeUtils::composeShapeUsingDimsAndIdx({bS, oC, trueoH, trueoW, 0, indIOioC, indOoH, indOoH + 1});
  std::vector<sd::LongType> expectedWeightsShape = ConvolutionUtils::expectWeightsShape(wFormat, kH, kW, oC, iC);
  REQUIRE_TRUE(
      shape::shapeEquals(4, expectedGradOShape.data(), shape::rank(gradOShapeInfo), shape::shapeOf(gradOShapeInfo)), 0,
      "CUSTOM DECONV2D_BP OP: wrong shape of output gradients next epsilon) array, expected is %s, but got %s instead "
      "!",
      ShapeUtils::shapeAsString(expectedGradOShape).c_str(), ShapeUtils::shapeAsString(gradOShapeInfo).c_str());
  REQUIRE_TRUE(shape::shapeEquals(4, expectedWeightsShape.data(), shape::rank(weightsShapeInfo),
                                  shape::shapeOf(weightsShapeInfo)),
               0, "CUSTOM DECONV2D_BP OP: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedWeightsShape).c_str(),
               ShapeUtils::shapeAsString(weightsShapeInfo).c_str());
  if (biasShapeInfo)
  REQUIRE_TRUE(biasShapeInfo[0] <= 2 && oC == shape::length(biasShapeInfo), 0,
               "CUSTOM DECONV2D_BP OP: wrong shape of array with biases, expected rank, length: <=2, %i, but got %i, "
               "%i instead !",
               oC, biasShapeInfo[0], shape::length(biasShapeInfo));

  auto gradIShapeInfo =
      ShapeBuilders::copyShapeInfoAndType(inputShapeInfo, gradientType, false, block.getWorkspace());
  auto gradWShapeInfo =
      ShapeBuilders::copyShapeInfoAndType(weightsShapeInfo, gradientType, false, block.getWorkspace());

  auto gradIResult = CONSTANT(gradIShapeInfo);
  auto gradWResult = CONSTANT(gradWShapeInfo);
  delete[] gradIShapeInfo;
  delete[] gradWShapeInfo;

  auto shapes = SHAPELIST(gradIResult, gradWResult);

  if (biasShapeInfo != nullptr) {
    auto gradBShapeInfo =
        ShapeBuilders::copyShapeInfoAndType(biasShapeInfo, gradientType, false, block.getWorkspace());
    auto gradBResult = CONSTANT(gradBShapeInfo);
    delete[] gradBShapeInfo;
    shapes->push_back(gradBResult);
  }

  return shapes;
}

}  // namespace ops
}  // namespace sd

#endif
