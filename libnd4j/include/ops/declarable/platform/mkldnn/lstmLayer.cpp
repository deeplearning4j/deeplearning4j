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
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <config.h>
#include <array/NDArray.h>
#include <graph/DspDiagnostics.h>
#include <graph/FrozenConstantBufferRegistry.h>
#include <helpers/reshapeCopy.h>
#include <system/Environment.h>
#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/DenseRecurrenceRegionMapping.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/OneDnnNumerics.h>
#include <graph/kernelspec/RecurrentLayerContract.h>
#include <ops/declarable/OpRegistrator.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
#include "mkldnnUtils.h"
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
#include <dnnl_threadpool.hpp>
#endif
#include "onednnDenseRecurrencePrimitives.h"
#endif
#include "OneDnnFastSgemm.h"

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
using namespace dnnl;
#endif

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
}  // namespace detail
namespace ops {
namespace platforms {

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
using kernelspec::ResolvedProgramCall;
using kernelspec::VendorPrimitive;
#endif

namespace {

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
// Returns true when `arr` occupies the exact contiguous byte span
// [arr->buffer(), arr->buffer() + arr->lengthOf() * arr->sizeOfT()) in any
// axis permutation (e.g. dense row-major OR ONNX LSTM.kt transposed col-major
// views `sd.permute(wReordered, 1, 0)` with strides [1, nIn]).
static bool lstmIsContiguousSpan(NDArray* arr) {
  if (arr == nullptr || arr->hasPaddedBuffer()) return false;
  if (shape::isDenseRowMajor(arr->shapeInfo())) return true;
  const int rank = arr->rankOf();
  if (rank <= 0) return true;
  if (rank > SD_MAX_RANK) return false;
  std::pair<LongType, LongType> dims[SD_MAX_RANK];
  int active = 0;
  for (int d = 0; d < rank; ++d) {
    const LongType sz = arr->sizeAt(d);
    if (sz <= 1) continue;
    const LongType st = arr->strideAt(d);
    if (st <= 0) return false;
    dims[active++] = {st, sz};
  }
  std::sort(dims, dims + active,
            [](const std::pair<LongType, LongType>& a, const std::pair<LongType, LongType>& b) {
              return a.first < b.first;
            });
  LongType expected = 1;
  for (int i = 0; i < active; ++i) {
    if (dims[i].first != expected) return false;
    expected *= dims[i].second;
  }
  return expected == arr->lengthOf();
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool lstmHashHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static __attribute__((target("avx2"))) uint64_t lstmFastHash64Avx2_(const uint8_t* p, size_t bytes) {
  __m256i v0 = _mm256_set1_epi64x(static_cast<long long>(0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(bytes)));
  __m256i v1 = _mm256_set1_epi64x(static_cast<long long>(0xbf58476d1ce4e5b9ULL));
  __m256i v2 = _mm256_set1_epi64x(static_cast<long long>(0x94d049bb133111ebULL));
  __m256i v3 = _mm256_set1_epi64x(static_cast<long long>(0x517cc1b727220a95ULL));
  const __m256i kMul0 = _mm256_set1_epi32(static_cast<int>(0x85ebca6bU));
  const __m256i kMul1 = _mm256_set1_epi32(static_cast<int>(0xc2b2ae35U));
  size_t i = 0;
  for (; i + 128 <= bytes; i += 128) {
    v0 = _mm256_xor_si256(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i)));
    v1 = _mm256_xor_si256(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 32)));
    v2 = _mm256_xor_si256(v2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 64)));
    v3 = _mm256_xor_si256(v3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 96)));
    v0 = _mm256_add_epi64(_mm256_mul_epu32(v0, kMul0), _mm256_srli_epi64(v0, 29));
    v1 = _mm256_add_epi64(_mm256_mul_epu32(v1, kMul1), _mm256_srli_epi64(v1, 29));
    v2 = _mm256_add_epi64(_mm256_mul_epu32(v2, kMul0), _mm256_srli_epi64(v2, 31));
    v3 = _mm256_add_epi64(_mm256_mul_epu32(v3, kMul1), _mm256_srli_epi64(v3, 31));
  }
  __m256i acc = _mm256_xor_si256(_mm256_xor_si256(v0, v1), _mm256_xor_si256(v2, v3));
  alignas(32) uint64_t lanes[4];
  _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
  uint64_t h = lanes[0] ^ (lanes[1] * 0x94d049bb133111ebULL) ^ (lanes[2] * 0xbf58476d1ce4e5b9ULL) ^
               (lanes[3] * 0x517cc1b727220a95ULL);
  for (; i + 8 <= bytes; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = (h ^ w) * 0x9e3779b185ebca87ULL;
  }
  for (; i < bytes; ++i) {
    h = (h ^ static_cast<uint64_t>(p[i])) * 0xc2b2ae3d27d4eb4fULL;
  }
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  h ^= h >> 31;
  return h;
}
#endif

static uint64_t lstmFastHash64(const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (bytes >= 256 && lstmHashHasAvx2_()) {
    return lstmFastHash64Avx2_(p, bytes);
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

struct LstmScratchBuffer {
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

struct LstmThreadScratch {
  LstmScratchBuffer x;
  LstmScratchBuffer nonDenseWx;
  LstmScratchBuffer nonDenseWr;
  LstmScratchBuffer b;
  LstmScratchBuffer hI;
  LstmScratchBuffer cI;
  LstmScratchBuffer h;
  LstmScratchBuffer hL;
  LstmScratchBuffer cL;
  LstmScratchBuffer scratchpad;
};

static LstmThreadScratch& lstmThreadScratch() {
  static thread_local LstmThreadScratch scratch;
  return scratch;
}
#endif  // defined(HAVE_ONEDNN) && HAVE_ONEDNN

static bool lstmIsDenseC(NDArray* arr) {
  if (arr == nullptr || arr->lengthOf() == 0) return true;
  const sd::LongType* si = arr->shapeInfo();
  const int r = shape::rank(si);
  const sd::LongType* shp = shape::shapeOf(si);
  const sd::LongType* str = shape::stride(si);
  sd::LongType expected = 1;
  for (int d = r - 1; d >= 0; --d) {
    if (shp[d] > 1) {
      if (str[d] != expected) return false;
      expected *= shp[d];
    }
  }
  return true;
}

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
static bool canUseDirectLstmWeight(NDArray* W, int dirDim, sd::LongType dimIn, sd::LongType nOut) {
  if (W == nullptr || dimIn <= 0 || nOut <= 0 || W->lengthOf() <= 0) return false;
  const sd::LongType* str = W->stridesOf();
  if (dirDim == 1) {
    if (W->rankOf() != 2) return false;
    if (str[1] <= 0) return false;
    if (dimIn > 1 && str[0] <= 0) return false;
    return true;
  }
  if (W->rankOf() != 3) return false;
  if (str[0] <= 0 || str[2] <= 0) return false;
  if (dimIn > 1 && str[1] <= 0) return false;
  return true;
}

static bool buildLstmWeightUserDesc(NDArray* W, int dirDim, sd::LongType dimIn, sd::LongType nOut,
                                    dnnl::memory::data_type wType, dnnl::memory::desc& outDesc) {
  if (!canUseDirectLstmWeight(W, dirDim, dimIn, nOut)) return false;
  const sd::LongType* str = W->stridesOf();
  if (dirDim == 1) {
    const sd::LongType s1 = str[1];
    const sd::LongType s0 = (dimIn > 1) ? str[0] : std::max<sd::LongType>(1, 4 * nOut * s1);
    const sd::LongType span = (dimIn - 1) * s0 + (4 * nOut - 1) * s1 + 1;
    outDesc = dnnl::memory::desc({1, 1, dimIn, 4, nOut}, wType, {span, span, s0, nOut * s1, s1});
    return true;
  }
  const sd::LongType sd0 = str[0];
  const sd::LongType s1 = str[2];
  const sd::LongType s0 = (dimIn > 1) ? str[1] : std::max<sd::LongType>(1, 4 * nOut * s1);
  const sd::LongType span = (dirDim - 1) * sd0 + (dimIn - 1) * s0 + (4 * nOut - 1) * s1 + 1;
  outDesc = dnnl::memory::desc({1, dirDim, dimIn, 4, nOut}, wType, {span, sd0, s0, nOut * s1, s1});
  return true;
}

class OneDnnLstmWeightCache {
 public:
  static constexpr size_t kMaxBytes = 128ULL * 1024ULL * 1024ULL;
  static constexpr size_t kMaxEntries = 128;

  OneDnnLstmWeightCache() {
    _purgeEpoch = sd::graph::weightCachePurgeEpoch();
    sd::graph::ThreadLocalWeightCacheHooks hooks;
    hooks.ctx = this;
    hooks.clearAll = &clearAllThunk;
    sd::graph::registerThreadLocalWeightCache(hooks);
  }

  ~OneDnnLstmWeightCache() {
    sd::graph::unregisterThreadLocalWeightCache(this);
  }

  struct Entry {
    const void* weightPtr = nullptr;
    dnnl::memory::desc userDesc;
    dnnl::memory::desc targetDesc;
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

  dnnl::memory& getOrPack(const void* weightPtr, const DataBuffer* weightBuf, const dnnl::memory::desc& userDesc,
                          const dnnl::memory::desc& targetDesc, size_t userBytes, const dnnl::engine& engine,
                          const dnnl::stream& stream, dnnl::memory& userMem, const dnnl::reorder& wReorder) {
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
        if (it->targetDesc == targetDesc && it->userDesc == userDesc) {
          if (it != _lru.begin()) _lru.splice(_lru.begin(), _lru, it);
          if (isConst && (it->isConstant || isSealedFrozen) && it->contentGen == gen && it->userBytes == userBytes) {
            it->isConstant = true;
            return it->packedMem;
          }
          const uint64_t userHash = lstmFastHash64(weightPtr, userBytes);
          if (!it->hasHash || it->userBytes != userBytes || it->userHash != userHash) {
            const dnnl_exec_arg_t wArgs[2] = {
                {DNNL_ARG_FROM, userMem.get()},
                {DNNL_ARG_TO, it->packedMem.get()},
            };
            const dnnl_status_t st = dnnl_primitive_execute(wReorder.get(), stream.get(), 2, wArgs);
            if (st != dnnl_success) throw dnnl::error(st, "could not reorder lstm weights");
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
    const size_t packedBytes = targetDesc.get_size();
    dnnl::memory packedMem(targetDesc, engine);
    const dnnl_exec_arg_t wArgs[2] = {
        {DNNL_ARG_FROM, userMem.get()},
        {DNNL_ARG_TO, packedMem.get()},
    };
    const dnnl_status_t st = dnnl_primitive_execute(wReorder.get(), stream.get(), 2, wArgs);
    if (st != dnnl_success) throw dnnl::error(st, "could not reorder lstm weights");
    const bool hasHash = !isConst;
    const uint64_t userHash = hasHash ? lstmFastHash64(weightPtr, userBytes) : 0ULL;

    while (!_lru.empty() && (_totalBytes + packedBytes > kMaxBytes || _lru.size() >= kMaxEntries)) {
      evictBack();
    }
    _lru.push_front(Entry{weightPtr, userDesc, targetDesc, userBytes, userHash, hasHash, isConst, gen, packedBytes,
                          std::move(packedMem)});
    _byPtr[weightPtr].push_back(_lru.begin());
    _totalBytes += packedBytes;
    return _lru.front().packedMem;
  }

 private:
  static void clearAllThunk(void* ctx) {
    static_cast<OneDnnLstmWeightCache*>(ctx)->clear();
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

static OneDnnLstmWeightCache& lstmWeightCache() {
  static thread_local OneDnnLstmWeightCache cache;
  return cache;
}

struct LstmPrimKey {
  int sL = 0;
  int bS = 0;
  int nIn = 0;
  int nOut = 0;
  int directionMode = 0;
  dnnl::memory::data_type xType = dnnl::memory::data_type::undef;
  dnnl::memory::data_type wType = dnnl::memory::data_type::undef;
  dnnl::memory::data_type bType = dnnl::memory::data_type::undef;
  dnnl::memory::data_type hType = dnnl::memory::data_type::undef;
  bool hasB = false;
  bool hasHI = false;
  bool hasCI = false;
  bool hasHL = false;
  bool hasCL = false;
  dnnl::memory::desc xUser, wxUser, wrUser, hUser;
  dnnl::memory::desc bUser, hIUser, cIUser, hLUser, cLUser;

  bool operator==(const LstmPrimKey& o) const {
    if (sL != o.sL || bS != o.bS || nIn != o.nIn || nOut != o.nOut || directionMode != o.directionMode ||
        xType != o.xType || wType != o.wType || bType != o.bType || hType != o.hType || hasB != o.hasB ||
        hasHI != o.hasHI || hasCI != o.hasCI || hasHL != o.hasHL || hasCL != o.hasCL) {
      return false;
    }
    if (xUser != o.xUser || wxUser != o.wxUser || wrUser != o.wrUser || hUser != o.hUser) return false;
    if (hasB && bUser != o.bUser) return false;
    if (hasHI && hIUser != o.hIUser) return false;
    if (hasCI && cIUser != o.cIUser) return false;
    if (hasHL && hLUser != o.hLUser) return false;
    if (hasCL && cLUser != o.cLUser) return false;
    return true;
  }
};

struct LstmPrimKeyHash {
  size_t operator()(const LstmPrimKey& k) const noexcept {
    uint64_t h = static_cast<uint64_t>(k.sL) * 0x9e3779b185ebca87ULL;
    h ^= static_cast<uint64_t>(k.bS) * 0xc2b2ae3d27d4eb4fULL;
    h ^= static_cast<uint64_t>(k.nIn) * 0x165667b19e3779f9ULL;
    h ^= static_cast<uint64_t>(k.nOut) * 0x85ebca77c2b2ae63ULL;
    const uint64_t meta = (static_cast<uint64_t>(k.directionMode) & 0x7ULL) |
                          ((static_cast<uint64_t>(k.xType) & 0x1fULL) << 3) |
                          ((static_cast<uint64_t>(k.wType) & 0x1fULL) << 8) |
                          ((static_cast<uint64_t>(k.bType) & 0x1fULL) << 13) |
                          ((static_cast<uint64_t>(k.hType) & 0x1fULL) << 18) |
                          (k.hasB ? (1ULL << 24) : 0ULL) | (k.hasHI ? (1ULL << 25) : 0ULL) |
                          (k.hasCI ? (1ULL << 26) : 0ULL) | (k.hasHL ? (1ULL << 27) : 0ULL) |
                          (k.hasCL ? (1ULL << 28) : 0ULL);
    h ^= meta * 0x94d049bb133111ebULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return static_cast<size_t>(h);
  }
};

struct LstmArtifact {
  lstm_forward::primitive_desc pd;
  lstm_forward primitive;

  dnnl::memory::desc wxUserDesc, wrUserDesc;
  dnnl::memory::desc wxTargetDesc, wrTargetDesc;
  dnnl::memory::desc hTargetDesc, hLTargetDesc, cLTargetDesc;

  size_t spBytes = 0;
  dnnl::memory spMem;

  dnnl::memory xUserMem, wxUserMem, wrUserMem, bUserMem, hIUserMem, cIUserMem;
  dnnl::memory hUserMem, hLUserMem, cLUserMem;

  bool needXReorder = false;
  size_t xScratchBytes = 0;
  dnnl::memory xScratchMem;
  dnnl::reorder xReorder;

  bool needWxReorder = false;
  size_t wxScratchBytes = 0;
  dnnl::memory wxScratchMem;
  dnnl::reorder wxReorder;

  bool needWrReorder = false;
  size_t wrScratchBytes = 0;
  dnnl::memory wrScratchMem;
  dnnl::reorder wrReorder;

  bool needBReorder = false;
  size_t bScratchBytes = 0;
  dnnl::memory bScratchMem;
  dnnl::reorder bReorder;

  bool needHIReorder = false;
  size_t hIScratchBytes = 0;
  dnnl::memory hIScratchMem;
  dnnl::reorder hIReorder;

  bool needCIReorder = false;
  size_t cIScratchBytes = 0;
  dnnl::memory cIScratchMem;
  dnnl::reorder cIReorder;

  bool needHReorder = false;
  size_t hScratchBytes = 0;
  dnnl::memory hScratchMem;
  dnnl::reorder hReorder;

  bool needHLReorder = false;
  size_t hLScratchBytes = 0;
  dnnl::memory hLScratchMem;
  dnnl::reorder hLReorder;

  bool needCLReorder = false;
  size_t cLScratchBytes = 0;
  dnnl::memory cLScratchMem;
  dnnl::reorder cLReorder;
};

class OneDnnLstmPrimCache {
 public:
  static constexpr size_t kMaxEntries = 64;

  template <typename Builder>
  LstmArtifact& getOrBuild(const LstmPrimKey& key, Builder&& build) {
    auto it = _index.find(key);
    if (it != _index.end()) {
      if (it->second != _lru.begin()) _lru.splice(_lru.begin(), _lru, it->second);
      return it->second->second;
    }
    LstmArtifact built = build();
    if (_lru.size() >= kMaxEntries) {
      auto lastIt = std::prev(_lru.end());
      _index.erase(lastIt->first);
      _lru.erase(lastIt);
    }
    _lru.emplace_front(key, std::move(built));
    _index.emplace(_lru.front().first, _lru.begin());
    return _lru.front().second;
  }

 private:
  using ListNode = std::pair<LstmPrimKey, LstmArtifact>;
  std::list<ListNode> _lru;
  std::unordered_map<LstmPrimKey, std::list<ListNode>::iterator, LstmPrimKeyHash> _index;
};

static OneDnnLstmPrimCache& lstmPrimCache() {
  static thread_local OneDnnLstmPrimCache cache;
  return cache;
}

static void execReorder2(const dnnl::reorder& r, const dnnl::stream& stream, dnnl_memory_t from, dnnl_memory_t to,
                         const char* errMsg) {
  const dnnl_exec_arg_t rArgs[2] = {
      {DNNL_ARG_FROM, from},
      {DNNL_ARG_TO, to},
  };
  const dnnl_status_t st = dnnl_primitive_execute(r.get(), stream.get(), 2, rArgs);
  if (st != dnnl_success) throw dnnl::error(st, errMsg);
}
#endif  // defined(HAVE_ONEDNN) && HAVE_ONEDNN

static bool lstmBufferAliasesInputs(NDArray* out, NDArray* x, NDArray* Wx, NDArray* Wr, NDArray* b, NDArray* hI,
                                    NDArray* cI) {
  if (out == nullptr) return false;
  const DataBuffer* db = out->dataBuffer();
  if (db == nullptr) return false;
  return (x != nullptr && x->dataBuffer() == db) || (Wx != nullptr && Wx->dataBuffer() == db) ||
         (Wr != nullptr && Wr->dataBuffer() == db) || (b != nullptr && b->dataBuffer() == db) ||
         (hI != nullptr && hI->dataBuffer() == db) || (cI != nullptr && cI->dataBuffer() == db);
}

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN && (DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL)
class OneDnnLstmSingleThreadPool final : public dnnl::threadpool_interop::threadpool_iface {
 public:
  int get_num_threads() const override { return 1; }
  bool get_in_parallel() const override { return true; }
  uint64_t get_flags() const override { return 0; }
  void parallel_for(int n, const std::function<void(int, int)>& fn) override {
    for (int i = 0; i < n; ++i) fn(i, n);
  }
};
#endif

static bool classifyDirectLstmWeight2D(NDArray* W, int dirDim, sd::LongType dimIn, sd::LongType nOut,
                                       bool& outTrans, sd::LongType& outDirStride) {
  if (W == nullptr || dimIn <= 0 || nOut <= 0 || W->lengthOf() <= 0 || W->hasPaddedBuffer()) return false;
  const sd::LongType fourOut = 4 * nOut;
  const sd::LongType* str = W->stridesOf();
  sd::LongType s0 = 0;
  sd::LongType s1 = 0;
  if (dirDim == 1) {
    if (W->rankOf() != 2 || W->sizeAt(0) != dimIn || W->sizeAt(1) != fourOut) return false;
    outDirStride = 0;
    s0 = str[0];
    s1 = str[1];
  } else {
    if (W->rankOf() != 3 || W->sizeAt(0) != dirDim || W->sizeAt(1) != dimIn || W->sizeAt(2) != fourOut) return false;
    outDirStride = str[0];
    s0 = str[1];
    s1 = str[2];
  }
  if (s1 == 1 && (dimIn == 1 || s0 == fourOut)) {
    outTrans = false;
    return true;
  }
  if (s0 == 1 && (fourOut == 1 || s1 == dimIn)) {
    outTrans = true;
    return true;
  }
  return false;
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool lstmDirectHasAvx2Fma_() {
  static const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return supported;
}

static __attribute__((target("avx2,fma"))) inline float lstmAvx2Hsum_(__m256 v) {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

static __attribute__((target("avx2,fma"))) void lstmGemvTransRangeAvx2_(
    const float* __restrict x, const float* __restrict w, float* __restrict y,
    sd::LongType K, sd::LongType rBegin, sd::LongType rEnd) {
  sd::LongType r = rBegin;
  for (; r + 4 <= rEnd; r += 4) {
    const float* w0 = w + (r + 0) * K;
    const float* w1 = w + (r + 1) * K;
    const float* w2 = w + (r + 2) * K;
    const float* w3 = w + (r + 3) * K;
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k + 8 <= K; k += 8) {
      const __m256 vx = _mm256_loadu_ps(x + k);
      a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w0 + k), a0);
      a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w1 + k), a1);
      a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w2 + k), a2);
      a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w3 + k), a3);
    }
    float s0 = lstmAvx2Hsum_(a0), s1 = lstmAvx2Hsum_(a1), s2 = lstmAvx2Hsum_(a2), s3 = lstmAvx2Hsum_(a3);
    for (; k < K; ++k) {
      const float xk = x[k];
      s0 += xk * w0[k];
      s1 += xk * w1[k];
      s2 += xk * w2[k];
      s3 += xk * w3[k];
    }
    y[r + 0] = s0;
    y[r + 1] = s1;
    y[r + 2] = s2;
    y[r + 3] = s3;
  }
  for (; r < rEnd; ++r) {
    const float* wr = w + r * K;
    __m256 acc = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k + 8 <= K; k += 8) {
      acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + k), _mm256_loadu_ps(wr + k), acc);
    }
    float sum = lstmAvx2Hsum_(acc);
    for (; k < K; ++k) sum += x[k] * wr[k];
    y[r] = sum;
  }
}

static __attribute__((target("avx2,fma"))) void lstmGemvNoTransRangeAvx2_(
    const float* __restrict x, const float* __restrict w, float* __restrict y,
    sd::LongType K, sd::LongType N, sd::LongType cBegin, sd::LongType cEnd) {
  sd::LongType c = cBegin;
  for (; c + 64 <= cEnd; c += 64) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps();
    __m256 a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps();
    __m256 a7 = _mm256_setzero_ps();
    const float* wp = w + c;
    for (sd::LongType k = 0; k < K; ++k, wp += N) {
      const __m256 vx = _mm256_set1_ps(x[k]);
      a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 0), a0);
      a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 8), a1);
      a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 16), a2);
      a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 24), a3);
      a4 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 32), a4);
      a5 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 40), a5);
      a6 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 48), a6);
      a7 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 56), a7);
    }
    _mm256_storeu_ps(y + c + 0, a0);
    _mm256_storeu_ps(y + c + 8, a1);
    _mm256_storeu_ps(y + c + 16, a2);
    _mm256_storeu_ps(y + c + 24, a3);
    _mm256_storeu_ps(y + c + 32, a4);
    _mm256_storeu_ps(y + c + 40, a5);
    _mm256_storeu_ps(y + c + 48, a6);
    _mm256_storeu_ps(y + c + 56, a7);
  }
  for (; c + 32 <= cEnd; c += 32) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    const float* wp = w + c;
    for (sd::LongType k = 0; k < K; ++k, wp += N) {
      const __m256 vx = _mm256_set1_ps(x[k]);
      a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 0), a0);
      a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 8), a1);
      a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 16), a2);
      a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 24), a3);
    }
    _mm256_storeu_ps(y + c + 0, a0);
    _mm256_storeu_ps(y + c + 8, a1);
    _mm256_storeu_ps(y + c + 16, a2);
    _mm256_storeu_ps(y + c + 24, a3);
  }
  for (; c + 8 <= cEnd; c += 8) {
    __m256 a0 = _mm256_setzero_ps();
    const float* wp = w + c;
    for (sd::LongType k = 0; k < K; ++k, wp += N) {
      a0 = _mm256_fmadd_ps(_mm256_set1_ps(x[k]), _mm256_loadu_ps(wp), a0);
    }
    _mm256_storeu_ps(y + c, a0);
  }
  for (; c < cEnd; ++c) {
    float acc = 0.0f;
    const float* wp = w + c;
    for (sd::LongType k = 0; k < K; ++k, wp += N) acc += x[k] * (*wp);
    y[c] = acc;
  }
}

static __attribute__((target("avx2,fma"))) void lstmGemvPackedTiles64Avx2_(
    const float* __restrict x, const float* __restrict wPacked, float* __restrict y,
    sd::LongType K, sd::LongType tileBegin, sd::LongType tileEnd) {
  const sd::LongType tileStride = K * 64;
  for (sd::LongType t = tileBegin; t < tileEnd; ++t) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps();
    __m256 a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps();
    __m256 a7 = _mm256_setzero_ps();
    const float* wp = wPacked + t * tileStride;
    for (sd::LongType k = 0; k < K; ++k, wp += 64) {
      const __m256 vx = _mm256_set1_ps(x[k]);
      a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 0), a0);
      a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 8), a1);
      a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 16), a2);
      a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 24), a3);
      a4 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 32), a4);
      a5 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 40), a5);
      a6 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 48), a6);
      a7 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 56), a7);
    }
    float* yt = y + t * 64;
    _mm256_storeu_ps(yt + 0, a0);
    _mm256_storeu_ps(yt + 8, a1);
    _mm256_storeu_ps(yt + 16, a2);
    _mm256_storeu_ps(yt + 24, a3);
    _mm256_storeu_ps(yt + 32, a4);
    _mm256_storeu_ps(yt + 40, a5);
    _mm256_storeu_ps(yt + 48, a6);
    _mm256_storeu_ps(yt + 56, a7);
  }
}

// Wave 132 CPU: Paired 32-col packed recurrent GEMV (computes 2 gate tiles, e.g. i+f or c+o, in one K pass:
// 8 YMM accumulators + 1 broadcast vx = 9 YMM regs, zero spills, 2x fewer x[k] loads, halves L2 footprint per
// core to 128 KB so 8 workers/dir = 16 threads saturate both CCXs on wide-pool BiLSTM recurrence).
static __attribute__((target("avx2,fma"))) void lstmGemvPackedTilePair32Avx2_(
    const float* __restrict x, const float* __restrict wpA, const float* __restrict wpB,
    float* __restrict yA, float* __restrict yB, sd::LongType K) {
  __m256 a0 = _mm256_setzero_ps();
  __m256 a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps();
  __m256 a3 = _mm256_setzero_ps();
  __m256 b0 = _mm256_setzero_ps();
  __m256 b1 = _mm256_setzero_ps();
  __m256 b2 = _mm256_setzero_ps();
  __m256 b3 = _mm256_setzero_ps();
  for (sd::LongType k = 0; k < K; ++k, wpA += 32, wpB += 32) {
    const __m256 vx = _mm256_set1_ps(x[k]);
    a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wpA + 0), a0);
    a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wpA + 8), a1);
    a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wpA + 16), a2);
    a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wpA + 24), a3);
    b0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wpB + 0), b0);
    b1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wpB + 8), b1);
    b2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wpB + 16), b2);
    b3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wpB + 24), b3);
  }
  _mm256_storeu_ps(yA + 0, a0);
  _mm256_storeu_ps(yA + 8, a1);
  _mm256_storeu_ps(yA + 16, a2);
  _mm256_storeu_ps(yA + 24, a3);
  _mm256_storeu_ps(yB + 0, b0);
  _mm256_storeu_ps(yB + 8, b1);
  _mm256_storeu_ps(yB + 16, b2);
  _mm256_storeu_ps(yB + 24, b3);
}

static __attribute__((target("avx2,fma"))) void lstmGemvPackedTiles32Avx2_(
    const float* __restrict x, const float* __restrict wPacked, float* __restrict y,
    sd::LongType K, sd::LongType tileBegin, sd::LongType tileEnd) {
  const sd::LongType tileStride = K * 32;
  sd::LongType t = tileBegin;
  for (; t + 1 < tileEnd; t += 2) {
    lstmGemvPackedTilePair32Avx2_(x, wPacked + t * tileStride, wPacked + (t + 1) * tileStride,
                                  y + t * 32, y + (t + 1) * 32, K);
  }
  for (; t < tileEnd; ++t) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    const float* wp = wPacked + t * tileStride;
    for (sd::LongType k = 0; k < K; ++k, wp += 32) {
      const __m256 vx = _mm256_set1_ps(x[k]);
      a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 0), a0);
      a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 8), a1);
      a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 16), a2);
      a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 24), a3);
    }
    float* yt = y + t * 32;
    _mm256_storeu_ps(yt + 0, a0);
    _mm256_storeu_ps(yt + 8, a1);
    _mm256_storeu_ps(yt + 16, a2);
    _mm256_storeu_ps(yt + 24, a3);
  }
}

template <int MR>
static SD_INLINE __attribute__((target("avx2,fma"))) void lstmSmallMNNKernelMRx16Avx2Fma_(
    const float* __restrict aBase, sd::LongType lda,
    const float* __restrict bStrip, sd::LongType ldb,
    float* __restrict bBlk, bool packFromB,
    float* __restrict cBlk, sd::LongType kc, bool firstK) {
  __m256 c0[MR];
  __m256 c1[MR];
  if (firstK) {
    for (int r = 0; r < MR; ++r) {
      c0[r] = _mm256_setzero_ps();
      c1[r] = _mm256_setzero_ps();
    }
  } else {
    for (int r = 0; r < MR; ++r) {
      c0[r] = _mm256_load_ps(cBlk + r * 16);
      c1[r] = _mm256_load_ps(cBlk + r * 16 + 8);
    }
  }
  if (packFromB) {
    for (sd::LongType kk = 0; kk < kc; ++kk) {
      const float* bRow = bStrip + kk * ldb;
      if (kk + 4 < kc) {
        _mm_prefetch(reinterpret_cast<const char*>(bRow + 4 * ldb), _MM_HINT_T0);
      }
      const __m256 b0 = _mm256_loadu_ps(bRow);
      const __m256 b1 = _mm256_loadu_ps(bRow + 8);
      if (bBlk != nullptr) {
        _mm256_store_ps(bBlk + kk * 16, b0);
        _mm256_store_ps(bBlk + kk * 16 + 8, b1);
      }
      for (int r = 0; r < MR; ++r) {
        const __m256 ar = _mm256_broadcast_ss(aBase + r * lda + kk);
        c0[r] = _mm256_fmadd_ps(ar, b0, c0[r]);
        c1[r] = _mm256_fmadd_ps(ar, b1, c1[r]);
      }
    }
  } else {
    for (sd::LongType kk = 0; kk < kc; ++kk) {
      const __m256 b0 = _mm256_load_ps(bBlk + kk * 16);
      const __m256 b1 = _mm256_load_ps(bBlk + kk * 16 + 8);
      for (int r = 0; r < MR; ++r) {
        const __m256 ar = _mm256_broadcast_ss(aBase + r * lda + kk);
        c0[r] = _mm256_fmadd_ps(ar, b0, c0[r]);
        c1[r] = _mm256_fmadd_ps(ar, b1, c1[r]);
      }
    }
  }
  for (int r = 0; r < MR; ++r) {
    _mm256_store_ps(cBlk + r * 16, c0[r]);
    _mm256_store_ps(cBlk + r * 16 + 8, c1[r]);
  }
}

// Wave 111 CPU: L1-tiled AVX2+FMA 6x16 small-M row-major NN Wx projection + fused bias.
// Eliminates 4 KB L1D aliasing on power-of-2 ldWx=4*nOut (e.g. 1024 floats = 4096 B) and
// eliminates oneDNN sgemm B-packing + the separate bias pass over gatesDir.
// Wave 130 CPU: Multi-strip k0-outer row-by-row L1-tiled AVX2+FMA 6x16 small-M Wx projection + fused bias.
// Packs 4 contiguous 16-col strips (256 B = 4 cache lines) per k-row into an 8 KB L1D-resident bBlk (kKC=32)
// and paces next-k0 prefetches in 16-line bursts inside the FMA compute passes so DRAM/L3 latency overlaps
// 100% with compute without overflowing Zen 3's 20 LFBs, cutting 4KB-strided (ldWx=1024) TLB walks by 4x.
static __attribute__((target("avx2,fma"))) void lstmSmallMNNTile16StripsBiasAvx2FmaF32_(
    const float* __restrict aBase, sd::LongType lda,
    const float* __restrict bTile, sd::LongType ldb,
    const float* __restrict biasTile,
    float* __restrict cBase, sd::LongType ldc,
    sd::LongType totalM, sd::LongType nFull16, sd::LongType K) {
  constexpr sd::LongType kKC = 32;
  constexpr sd::LongType kMC = 64;
  constexpr sd::LongType kMaxStrips = 4;
  alignas(64) float bBlk[kMaxStrips * kKC * 16];
  alignas(64) float cBlk[kMaxStrips * kMC * 16];
  const sd::LongType totalStrips = nFull16 / 16;

  for (sd::LongType m0 = 0; m0 < totalM; m0 += kMC) {
    const sd::LongType mLen = std::min<sd::LongType>(kMC, totalM - m0);
    const float* aTile = aBase + m0 * lda;
    float* cTile = cBase + m0 * ldc;

    for (sd::LongType s0 = 0; s0 < totalStrips; s0 += kMaxStrips) {
      const sd::LongType nStrips = std::min<sd::LongType>(kMaxStrips, totalStrips - s0);
      const sd::LongType jChunk = s0 * 16;
      const bool directSingleStrip = (nStrips == 1 && mLen <= 6);

      for (sd::LongType k0 = 0; k0 < K; k0 += kKC) {
        const sd::LongType kc = std::min<sd::LongType>(kKC, K - k0);
        const bool firstK = (k0 == 0);
        if (directSingleStrip) {
          const float* bStrip = bTile + k0 * ldb + jChunk;
          switch (mLen) {
            case 6:
              lstmSmallMNNKernelMRx16Avx2Fma_<6>(aTile + k0, lda, bStrip, ldb, nullptr, true, cBlk, kc, firstK);
              break;
            case 5:
              lstmSmallMNNKernelMRx16Avx2Fma_<5>(aTile + k0, lda, bStrip, ldb, nullptr, true, cBlk, kc, firstK);
              break;
            case 4:
              lstmSmallMNNKernelMRx16Avx2Fma_<4>(aTile + k0, lda, bStrip, ldb, nullptr, true, cBlk, kc, firstK);
              break;
            case 3:
              lstmSmallMNNKernelMRx16Avx2Fma_<3>(aTile + k0, lda, bStrip, ldb, nullptr, true, cBlk, kc, firstK);
              break;
            case 2:
              lstmSmallMNNKernelMRx16Avx2Fma_<2>(aTile + k0, lda, bStrip, ldb, nullptr, true, cBlk, kc, firstK);
              break;
            default:
              lstmSmallMNNKernelMRx16Avx2Fma_<1>(aTile + k0, lda, bStrip, ldb, nullptr, true, cBlk, kc, firstK);
              break;
          }
          continue;
        }

        if (firstK) {
          constexpr sd::LongType kPfDist = 4;
          for (sd::LongType kk = 0; kk < kc; ++kk) {
            if (kk + kPfDist < kc) {
              const float* pfRow = bTile + (k0 + kk + kPfDist) * ldb + jChunk;
              for (sd::LongType s = 0; s < nStrips; ++s) {
                _mm_prefetch(reinterpret_cast<const char*>(pfRow + s * 16), _MM_HINT_T0);
              }
            }
            const float* srcRow = bTile + (k0 + kk) * ldb + jChunk;
            for (sd::LongType s = 0; s < nStrips; ++s) {
              const __m256 v0 = _mm256_loadu_ps(srcRow + s * 16);
              const __m256 v1 = _mm256_loadu_ps(srcRow + s * 16 + 8);
              float* dst = bBlk + (s * kKC + kk) * 16;
              _mm256_store_ps(dst, v0);
              _mm256_store_ps(dst + 8, v1);
            }
          }
        } else {
          for (sd::LongType kk = 0; kk < kc; ++kk) {
            const float* srcRow = bTile + (k0 + kk) * ldb + jChunk;
            for (sd::LongType s = 0; s < nStrips; ++s) {
              const __m256 v0 = _mm256_loadu_ps(srcRow + s * 16);
              const __m256 v1 = _mm256_loadu_ps(srcRow + s * 16 + 8);
              float* dst = bBlk + (s * kKC + kk) * 16;
              _mm256_store_ps(dst, v0);
              _mm256_store_ps(dst + 8, v1);
            }
          }
        }

        const sd::LongType nextK0 = k0 + kKC;
        const sd::LongType nextKc = (nextK0 < K) ? std::min<sd::LongType>(kKC, K - nextK0) : 0;
        const sd::LongType halfNextKc = (nextKc + 1) / 2;
        for (sd::LongType s = 0; s < nStrips; ++s) {
          float* bStripBlk = bBlk + s * kKC * 16;
          float* cStripBlk = cBlk + s * mLen * 16;
          const float* pfNextStrip = (nextKc > 0) ? (bTile + nextK0 * ldb + jChunk + s * 16) : nullptr;
          sd::LongType m = 0;
          int passIdx = 0;
          while (m < mLen) {
            if (pfNextStrip != nullptr) {
              if (passIdx == 0) {
                for (sd::LongType pkk = 0; pkk < halfNextKc; ++pkk) {
                  _mm_prefetch(reinterpret_cast<const char*>(pfNextStrip + pkk * ldb), _MM_HINT_T1);
                }
              } else if (passIdx == 1) {
                for (sd::LongType pkk = halfNextKc; pkk < nextKc; ++pkk) {
                  _mm_prefetch(reinterpret_cast<const char*>(pfNextStrip + pkk * ldb), _MM_HINT_T1);
                }
              }
            }
            const sd::LongType rem = mLen - m;
            sd::LongType mr = rem;
            if (rem == 15) {
              mr = 5;
            } else if (rem >= 10 || rem == 6) {
              mr = 6;
            } else if (rem == 9) {
              mr = 5;
            } else if (rem >= 7) {
              mr = 4;
            }
            switch (mr) {
              case 6:
                lstmSmallMNNKernelMRx16Avx2Fma_<6>(aTile + m * lda + k0, lda, nullptr, 0, bStripBlk, false,
                                                   cStripBlk + m * 16, kc, firstK);
                break;
              case 5:
                lstmSmallMNNKernelMRx16Avx2Fma_<5>(aTile + m * lda + k0, lda, nullptr, 0, bStripBlk, false,
                                                   cStripBlk + m * 16, kc, firstK);
                break;
              case 4:
                lstmSmallMNNKernelMRx16Avx2Fma_<4>(aTile + m * lda + k0, lda, nullptr, 0, bStripBlk, false,
                                                   cStripBlk + m * 16, kc, firstK);
                break;
              case 3:
                lstmSmallMNNKernelMRx16Avx2Fma_<3>(aTile + m * lda + k0, lda, nullptr, 0, bStripBlk, false,
                                                   cStripBlk + m * 16, kc, firstK);
                break;
              case 2:
                lstmSmallMNNKernelMRx16Avx2Fma_<2>(aTile + m * lda + k0, lda, nullptr, 0, bStripBlk, false,
                                                   cStripBlk + m * 16, kc, firstK);
                break;
              default:
                lstmSmallMNNKernelMRx16Avx2Fma_<1>(aTile + m * lda + k0, lda, nullptr, 0, bStripBlk, false,
                                                   cStripBlk + m * 16, kc, firstK);
                break;
            }
            m += mr;
            ++passIdx;
          }
          if (pfNextStrip != nullptr && passIdx == 1) {
            for (sd::LongType pkk = halfNextKc; pkk < nextKc; ++pkk) {
              _mm_prefetch(reinterpret_cast<const char*>(pfNextStrip + pkk * ldb), _MM_HINT_T1);
            }
          }
        }
      }

      for (sd::LongType s = 0; s < nStrips; ++s) {
        const sd::LongType j0 = jChunk + s * 16;
        const float* cStripBlk = cBlk + s * mLen * 16;
        if (biasTile != nullptr) {
          const __m256 b0 = _mm256_loadu_ps(biasTile + j0);
          const __m256 b1 = _mm256_loadu_ps(biasTile + j0 + 8);
          for (sd::LongType m = 0; m < mLen; ++m) {
            float* cRow = cTile + m * ldc + j0;
            _mm256_storeu_ps(cRow, _mm256_add_ps(_mm256_load_ps(cStripBlk + m * 16), b0));
            _mm256_storeu_ps(cRow + 8, _mm256_add_ps(_mm256_load_ps(cStripBlk + m * 16 + 8), b1));
          }
        } else {
          for (sd::LongType m = 0; m < mLen; ++m) {
            float* cRow = cTile + m * ldc + j0;
            _mm256_storeu_ps(cRow, _mm256_load_ps(cStripBlk + m * 16));
            _mm256_storeu_ps(cRow + 8, _mm256_load_ps(cStripBlk + m * 16 + 8));
          }
        }
      }
    }
  }
}
#elif defined(__aarch64__)
static void lstmGemvTransRangeNeon_(
    const float* __restrict x, const float* __restrict w, float* __restrict y,
    sd::LongType K, sd::LongType rBegin, sd::LongType rEnd) {
  sd::LongType r = rBegin;
  for (; r + 4 <= rEnd; r += 4) {
    const float* w0 = w + (r + 0) * K;
    const float* w1 = w + (r + 1) * K;
    const float* w2 = w + (r + 2) * K;
    const float* w3 = w + (r + 3) * K;
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    sd::LongType k = 0;
    for (; k + 4 <= K; k += 4) {
      const float32x4_t vx = vld1q_f32(x + k);
      a0 = vfmaq_f32(a0, vx, vld1q_f32(w0 + k));
      a1 = vfmaq_f32(a1, vx, vld1q_f32(w1 + k));
      a2 = vfmaq_f32(a2, vx, vld1q_f32(w2 + k));
      a3 = vfmaq_f32(a3, vx, vld1q_f32(w3 + k));
    }
    float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
    for (; k < K; ++k) {
      const float xk = x[k];
      s0 += xk * w0[k];
      s1 += xk * w1[k];
      s2 += xk * w2[k];
      s3 += xk * w3[k];
    }
    y[r + 0] = s0;
    y[r + 1] = s1;
    y[r + 2] = s2;
    y[r + 3] = s3;
  }
  for (; r < rEnd; ++r) {
    const float* wr = w + r * K;
    float32x4_t acc = vdupq_n_f32(0.0f);
    sd::LongType k = 0;
    for (; k + 4 <= K; k += 4) acc = vfmaq_f32(acc, vld1q_f32(x + k), vld1q_f32(wr + k));
    float sum = vaddvq_f32(acc);
    for (; k < K; ++k) sum += x[k] * wr[k];
    y[r] = sum;
  }
}

static void lstmGemvNoTransRangeNeon_(
    const float* __restrict x, const float* __restrict w, float* __restrict y,
    sd::LongType K, sd::LongType N, sd::LongType cBegin, sd::LongType cEnd) {
  sd::LongType c = cBegin;
  for (; c + 32 <= cEnd; c += 32) {
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    float32x4_t a4 = vdupq_n_f32(0.0f);
    float32x4_t a5 = vdupq_n_f32(0.0f);
    float32x4_t a6 = vdupq_n_f32(0.0f);
    float32x4_t a7 = vdupq_n_f32(0.0f);
    const float* wp = w + c;
    for (sd::LongType k = 0; k < K; ++k, wp += N) {
      const float32x4_t vx = vdupq_n_f32(x[k]);
      a0 = vfmaq_f32(a0, vx, vld1q_f32(wp + 0));
      a1 = vfmaq_f32(a1, vx, vld1q_f32(wp + 4));
      a2 = vfmaq_f32(a2, vx, vld1q_f32(wp + 8));
      a3 = vfmaq_f32(a3, vx, vld1q_f32(wp + 12));
      a4 = vfmaq_f32(a4, vx, vld1q_f32(wp + 16));
      a5 = vfmaq_f32(a5, vx, vld1q_f32(wp + 20));
      a6 = vfmaq_f32(a6, vx, vld1q_f32(wp + 24));
      a7 = vfmaq_f32(a7, vx, vld1q_f32(wp + 28));
    }
    vst1q_f32(y + c + 0, a0);
    vst1q_f32(y + c + 4, a1);
    vst1q_f32(y + c + 8, a2);
    vst1q_f32(y + c + 12, a3);
    vst1q_f32(y + c + 16, a4);
    vst1q_f32(y + c + 20, a5);
    vst1q_f32(y + c + 24, a6);
    vst1q_f32(y + c + 28, a7);
  }
  for (; c + 16 <= cEnd; c += 16) {
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    const float* wp = w + c;
    for (sd::LongType k = 0; k < K; ++k, wp += N) {
      const float32x4_t vx = vdupq_n_f32(x[k]);
      a0 = vfmaq_f32(a0, vx, vld1q_f32(wp + 0));
      a1 = vfmaq_f32(a1, vx, vld1q_f32(wp + 4));
      a2 = vfmaq_f32(a2, vx, vld1q_f32(wp + 8));
      a3 = vfmaq_f32(a3, vx, vld1q_f32(wp + 12));
    }
    vst1q_f32(y + c + 0, a0);
    vst1q_f32(y + c + 4, a1);
    vst1q_f32(y + c + 8, a2);
    vst1q_f32(y + c + 12, a3);
  }
  for (; c + 4 <= cEnd; c += 4) {
    float32x4_t a0 = vdupq_n_f32(0.0f);
    const float* wp = w + c;
    for (sd::LongType k = 0; k < K; ++k, wp += N) {
      a0 = vfmaq_f32(a0, vdupq_n_f32(x[k]), vld1q_f32(wp));
    }
    vst1q_f32(y + c, a0);
  }
  for (; c < cEnd; ++c) {
    float acc = 0.0f;
    const float* wp = w + c;
    for (sd::LongType k = 0; k < K; ++k, wp += N) acc += x[k] * (*wp);
    y[c] = acc;
  }
}

static void lstmGemvPackedTiles32Neon_(
    const float* __restrict x, const float* __restrict wPacked, float* __restrict y,
    sd::LongType K, sd::LongType tileBegin, sd::LongType tileEnd) {
  const sd::LongType tileStride = K * 32;
  for (sd::LongType t = tileBegin; t < tileEnd; ++t) {
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    float32x4_t a4 = vdupq_n_f32(0.0f);
    float32x4_t a5 = vdupq_n_f32(0.0f);
    float32x4_t a6 = vdupq_n_f32(0.0f);
    float32x4_t a7 = vdupq_n_f32(0.0f);
    const float* wp = wPacked + t * tileStride;
    for (sd::LongType k = 0; k < K; ++k, wp += 32) {
      const float32x4_t vx = vdupq_n_f32(x[k]);
      a0 = vfmaq_f32(a0, vx, vld1q_f32(wp + 0));
      a1 = vfmaq_f32(a1, vx, vld1q_f32(wp + 4));
      a2 = vfmaq_f32(a2, vx, vld1q_f32(wp + 8));
      a3 = vfmaq_f32(a3, vx, vld1q_f32(wp + 12));
      a4 = vfmaq_f32(a4, vx, vld1q_f32(wp + 16));
      a5 = vfmaq_f32(a5, vx, vld1q_f32(wp + 20));
      a6 = vfmaq_f32(a6, vx, vld1q_f32(wp + 24));
      a7 = vfmaq_f32(a7, vx, vld1q_f32(wp + 28));
    }
    float* yt = y + t * 32;
    vst1q_f32(yt + 0, a0);
    vst1q_f32(yt + 4, a1);
    vst1q_f32(yt + 8, a2);
    vst1q_f32(yt + 12, a3);
    vst1q_f32(yt + 16, a4);
    vst1q_f32(yt + 20, a5);
    vst1q_f32(yt + 24, a6);
    vst1q_f32(yt + 28, a7);
  }
}

template <int MR>
static SD_INLINE void lstmSmallMNNKernelMRx8Neon_(
    const float* __restrict aBase, sd::LongType lda,
    const float* __restrict bStrip, sd::LongType ldb,
    float* __restrict bBlk, bool packFromB,
    float* __restrict cBlk, sd::LongType kc, bool firstK) {
  float32x4_t c0[MR];
  float32x4_t c1[MR];
  if (firstK) {
    for (int r = 0; r < MR; ++r) {
      c0[r] = vdupq_n_f32(0.0f);
      c1[r] = vdupq_n_f32(0.0f);
    }
  } else {
    for (int r = 0; r < MR; ++r) {
      c0[r] = vld1q_f32(cBlk + r * 8);
      c1[r] = vld1q_f32(cBlk + r * 8 + 4);
    }
  }
  if (packFromB) {
    for (sd::LongType kk = 0; kk < kc; ++kk) {
      const float* bRow = bStrip + kk * ldb;
      if (kk + 4 < kc) {
        __builtin_prefetch(bRow + 4 * ldb, 0, 3);
      }
      const float32x4_t b0 = vld1q_f32(bRow);
      const float32x4_t b1 = vld1q_f32(bRow + 4);
      if (bBlk != nullptr) {
        vst1q_f32(bBlk + kk * 8, b0);
        vst1q_f32(bBlk + kk * 8 + 4, b1);
      }
      for (int r = 0; r < MR; ++r) {
        const float32x4_t ar = vdupq_n_f32(aBase[r * lda + kk]);
        c0[r] = vfmaq_f32(c0[r], ar, b0);
        c1[r] = vfmaq_f32(c1[r], ar, b1);
      }
    }
  } else {
    for (sd::LongType kk = 0; kk < kc; ++kk) {
      const float32x4_t b0 = vld1q_f32(bBlk + kk * 8);
      const float32x4_t b1 = vld1q_f32(bBlk + kk * 8 + 4);
      for (int r = 0; r < MR; ++r) {
        const float32x4_t ar = vdupq_n_f32(aBase[r * lda + kk]);
        c0[r] = vfmaq_f32(c0[r], ar, b0);
        c1[r] = vfmaq_f32(c1[r], ar, b1);
      }
    }
  }
  for (int r = 0; r < MR; ++r) {
    vst1q_f32(cBlk + r * 8, c0[r]);
    vst1q_f32(cBlk + r * 8 + 4, c1[r]);
  }
}

// Wave 130 ARM64: Multi-strip k0-outer row-by-row L1-tiled NEON 4x8 small-M Wx projection + fused bias.
static void lstmSmallMNNTile8StripsBiasNeonF32_(
    const float* __restrict aBase, sd::LongType lda,
    const float* __restrict bTile, sd::LongType ldb,
    const float* __restrict biasTile,
    float* __restrict cBase, sd::LongType ldc,
    sd::LongType totalM, sd::LongType nFull8, sd::LongType K) {
  constexpr sd::LongType kKC = 32;
  constexpr sd::LongType kMC = 64;
  constexpr sd::LongType kMaxStrips = 4;
  alignas(64) float bBlk[kMaxStrips * kKC * 8];
  alignas(64) float cBlk[kMaxStrips * kMC * 8];
  const sd::LongType totalStrips = nFull8 / 8;

  for (sd::LongType m0 = 0; m0 < totalM; m0 += kMC) {
    const sd::LongType mLen = std::min<sd::LongType>(kMC, totalM - m0);
    const float* aTile = aBase + m0 * lda;
    float* cTile = cBase + m0 * ldc;

    for (sd::LongType s0 = 0; s0 < totalStrips; s0 += kMaxStrips) {
      const sd::LongType nStrips = std::min<sd::LongType>(kMaxStrips, totalStrips - s0);
      const sd::LongType jChunk = s0 * 8;
      const bool directSingleStrip = (nStrips == 1 && mLen <= 4);

      for (sd::LongType k0 = 0; k0 < K; k0 += kKC) {
        const sd::LongType kc = std::min<sd::LongType>(kKC, K - k0);
        const bool firstK = (k0 == 0);
        if (directSingleStrip) {
          const float* bStrip = bTile + k0 * ldb + jChunk;
          switch (mLen) {
            case 4:
              lstmSmallMNNKernelMRx8Neon_<4>(aTile + k0, lda, bStrip, ldb, nullptr, true, cBlk, kc, firstK);
              break;
            case 3:
              lstmSmallMNNKernelMRx8Neon_<3>(aTile + k0, lda, bStrip, ldb, nullptr, true, cBlk, kc, firstK);
              break;
            case 2:
              lstmSmallMNNKernelMRx8Neon_<2>(aTile + k0, lda, bStrip, ldb, nullptr, true, cBlk, kc, firstK);
              break;
            default:
              lstmSmallMNNKernelMRx8Neon_<1>(aTile + k0, lda, bStrip, ldb, nullptr, true, cBlk, kc, firstK);
              break;
          }
          continue;
        }

        if (firstK) {
          constexpr sd::LongType kPfDist = 4;
          for (sd::LongType kk = 0; kk < kc; ++kk) {
            if (kk + kPfDist < kc) {
              const float* pfRow = bTile + (k0 + kk + kPfDist) * ldb + jChunk;
              for (sd::LongType s = 0; s < nStrips; s += 2) {
                __builtin_prefetch(pfRow + s * 8, 0, 1);
              }
            }
            const float* srcRow = bTile + (k0 + kk) * ldb + jChunk;
            for (sd::LongType s = 0; s < nStrips; ++s) {
              const float* sp = srcRow + s * 8;
              const float32x4_t v0 = vld1q_f32(sp);
              const float32x4_t v1 = vld1q_f32(sp + 4);
              float* dst = bBlk + (s * kKC + kk) * 8;
              vst1q_f32(dst, v0);
              vst1q_f32(dst + 4, v1);
            }
          }
        } else {
          for (sd::LongType kk = 0; kk < kc; ++kk) {
            const float* srcRow = bTile + (k0 + kk) * ldb + jChunk;
            for (sd::LongType s = 0; s < nStrips; ++s) {
              const float* sp = srcRow + s * 8;
              const float32x4_t v0 = vld1q_f32(sp);
              const float32x4_t v1 = vld1q_f32(sp + 4);
              float* dst = bBlk + (s * kKC + kk) * 8;
              vst1q_f32(dst, v0);
              vst1q_f32(dst + 4, v1);
            }
          }
        }

        const sd::LongType nextK0 = k0 + kKC;
        const sd::LongType nextKc = (nextK0 < K) ? std::min<sd::LongType>(kKC, K - nextK0) : 0;
        const sd::LongType halfNextKc = (nextKc + 1) / 2;
        for (sd::LongType s = 0; s < nStrips; ++s) {
          float* bStripBlk = bBlk + s * kKC * 8;
          float* cStripBlk = cBlk + s * mLen * 8;
          const float* pfNextStrip = ((s & 1) == 0 && nextKc > 0) ? (bTile + nextK0 * ldb + jChunk + s * 8) : nullptr;
          sd::LongType m = 0;
          int passIdx = 0;
          while (m < mLen) {
            if (pfNextStrip != nullptr) {
              if (passIdx == 0) {
                for (sd::LongType pkk = 0; pkk < halfNextKc; ++pkk) {
                  __builtin_prefetch(pfNextStrip + pkk * ldb, 0, 1);
                }
              } else if (passIdx == 1) {
                for (sd::LongType pkk = halfNextKc; pkk < nextKc; ++pkk) {
                  __builtin_prefetch(pfNextStrip + pkk * ldb, 0, 1);
                }
              }
            }
            const sd::LongType rem = mLen - m;
            sd::LongType mr = rem;
            if (rem >= 7 || rem == 4) {
              mr = 4;
            } else if (rem >= 5) {
              mr = 3;
            }
            switch (mr) {
              case 4:
                lstmSmallMNNKernelMRx8Neon_<4>(aTile + m * lda + k0, lda, nullptr, 0, bStripBlk, false,
                                               cStripBlk + m * 8, kc, firstK);
                break;
              case 3:
                lstmSmallMNNKernelMRx8Neon_<3>(aTile + m * lda + k0, lda, nullptr, 0, bStripBlk, false,
                                               cStripBlk + m * 8, kc, firstK);
                break;
              case 2:
                lstmSmallMNNKernelMRx8Neon_<2>(aTile + m * lda + k0, lda, nullptr, 0, bStripBlk, false,
                                               cStripBlk + m * 8, kc, firstK);
                break;
              default:
                lstmSmallMNNKernelMRx8Neon_<1>(aTile + m * lda + k0, lda, nullptr, 0, bStripBlk, false,
                                               cStripBlk + m * 8, kc, firstK);
                break;
            }
            m += mr;
            ++passIdx;
          }
          if (pfNextStrip != nullptr && passIdx == 1) {
            for (sd::LongType pkk = halfNextKc; pkk < nextKc; ++pkk) {
              __builtin_prefetch(pfNextStrip + pkk * ldb, 0, 1);
            }
          }
        }
      }

      for (sd::LongType s = 0; s < nStrips; ++s) {
        const sd::LongType j0 = jChunk + s * 8;
        const float* cStripBlk = cBlk + s * mLen * 8;
        if (biasTile != nullptr) {
          const float32x4_t b0 = vld1q_f32(biasTile + j0);
          const float32x4_t b1 = vld1q_f32(biasTile + j0 + 4);
          for (sd::LongType m = 0; m < mLen; ++m) {
            float* cRow = cTile + m * ldc + j0;
            const float* cSrc = cStripBlk + m * 8;
            vst1q_f32(cRow, vaddq_f32(vld1q_f32(cSrc), b0));
            vst1q_f32(cRow + 4, vaddq_f32(vld1q_f32(cSrc + 4), b1));
          }
        } else {
          for (sd::LongType m = 0; m < mLen; ++m) {
            float* cRow = cTile + m * ldc + j0;
            const float* cSrc = cStripBlk + m * 8;
            vst1q_f32(cRow, vld1q_f32(cSrc));
            vst1q_f32(cRow + 4, vld1q_f32(cSrc + 4));
          }
        }
      }
    }
  }
}
#endif

static void lstmPackWrTiles_(
    const float* __restrict w, float* __restrict wPacked,
    sd::LongType K, sd::LongType N, sd::LongType tileBegin, sd::LongType tileEnd, sd::LongType tileC) {
  const size_t rowBytes = static_cast<size_t>(tileC) * sizeof(float);
  const sd::LongType tileStride = K * tileC;
  for (sd::LongType t = tileBegin; t < tileEnd; ++t) {
    float* dst = wPacked + t * tileStride;
    const float* src = w + t * tileC;
    for (sd::LongType k = 0; k < K; ++k, dst += tileC, src += N) {
      std::memcpy(dst, src, rowBytes);
    }
  }
}

static void lstmGemvTransRangePortable_(
    const float* __restrict x, const float* __restrict w, float* __restrict y,
    sd::LongType K, sd::LongType rBegin, sd::LongType rEnd) {
  for (sd::LongType r = rBegin; r < rEnd; ++r) {
    const float* wr = w + r * K;
    float sum = 0.0f;
    for (sd::LongType k = 0; k < K; ++k) sum += x[k] * wr[k];
    y[r] = sum;
  }
}

static void lstmGemvNoTransRangePortable_(
    const float* __restrict x, const float* __restrict w, float* __restrict y,
    sd::LongType K, sd::LongType N, sd::LongType cBegin, sd::LongType cEnd) {
  std::memset(y + cBegin, 0, static_cast<size_t>(cEnd - cBegin) * sizeof(float));
  for (sd::LongType k = 0; k < K; ++k) {
    const float xk = x[k];
    const float* wk = w + k * N;
    for (sd::LongType c = cBegin; c < cEnd; ++c) y[c] += xk * wk[c];
  }
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static __attribute__((target("avx2,fma"))) inline __m256 lstmAvx2ExpF32_(__m256 x) {
  const __m256 lo = _mm256_set1_ps(-88.3762626647949f);
  const __m256 hi = _mm256_set1_ps(88.3762626647949f);
  x = _mm256_max_ps(_mm256_min_ps(x, hi), lo);
  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2Hi = _mm256_set1_ps(0.693359375f);
  const __m256 ln2Lo = _mm256_set1_ps(-2.12194440e-4f);
  const __m256 z = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(z, ln2Hi, x);
  r = _mm256_fnmadd_ps(z, ln2Lo, r);
  __m256 p = _mm256_set1_ps(1.9875691500e-4f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
  p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
  const __m256i emm0 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(z), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
}

static __attribute__((target("avx2,fma"))) inline __m256 lstmAvx2SigmoidF32_(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 negX = _mm256_xor_ps(x, _mm256_set1_ps(-0.0f));
  return _mm256_div_ps(one, _mm256_add_ps(one, lstmAvx2ExpF32_(negX)));
}

static __attribute__((target("avx2,fma"))) inline __m256 lstmAvx2TanhF32_(__m256 x) {
  const __m256 signMask = _mm256_set1_ps(-0.0f);
  const __m256 signBit = _mm256_and_ps(x, signMask);
  const __m256 ax = _mm256_andnot_ps(signMask, x);
  const __m256 one = _mm256_set1_ps(1.0f);
  // For |x| >= 10, tanh(|x|) == 1.0f in FP32.
  const __m256 e = lstmAvx2ExpF32_(_mm256_mul_ps(ax, _mm256_set1_ps(-2.0f)));
  const __m256 magLarge = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
  // For small |x| < 0.0625, avoid cancellation in 1 - e via x * (1 - x^2*(1/3 - 2/15*x^2)).
  const __m256 x2 = _mm256_mul_ps(ax, ax);
  const __m256 poly = _mm256_fnmadd_ps(x2, _mm256_set1_ps(0.1333333333f), _mm256_set1_ps(0.3333333333f));
  const __m256 magSmall = _mm256_mul_ps(ax, _mm256_fnmadd_ps(x2, poly, one));
  const __m256 isSmall = _mm256_cmp_ps(ax, _mm256_set1_ps(0.0625f), _CMP_LT_OQ);
  const __m256 mag = _mm256_blendv_ps(magLarge, magSmall, isSmall);
  return _mm256_or_ps(mag, signBit);
}

static __attribute__((target("avx2,fma"))) void lstmUpdateGatesRangeAvx2_(
    const float* __restrict giRow, const float* __restrict gfRow, const float* __restrict gcRow,
    const float* __restrict goRow, const float* __restrict riRow, const float* __restrict rfRow,
    const float* __restrict rcRow, const float* __restrict roRow, float* __restrict cCur, float* __restrict hCur,
    float* __restrict hOutRow, sd::LongType jBegin, sd::LongType jEnd, bool skipRec, bool accumulateOut) {
  sd::LongType j = jBegin;
  for (; j + 16 <= jEnd; j += 16) {
    __m256 gi0 = _mm256_loadu_ps(giRow + j);
    __m256 gi1 = _mm256_loadu_ps(giRow + j + 8);
    __m256 gf0 = _mm256_loadu_ps(gfRow + j);
    __m256 gf1 = _mm256_loadu_ps(gfRow + j + 8);
    __m256 gc0 = _mm256_loadu_ps(gcRow + j);
    __m256 gc1 = _mm256_loadu_ps(gcRow + j + 8);
    __m256 go0 = _mm256_loadu_ps(goRow + j);
    __m256 go1 = _mm256_loadu_ps(goRow + j + 8);
    if (!skipRec) {
      gi0 = _mm256_add_ps(gi0, _mm256_loadu_ps(riRow + j));
      gi1 = _mm256_add_ps(gi1, _mm256_loadu_ps(riRow + j + 8));
      gf0 = _mm256_add_ps(gf0, _mm256_loadu_ps(rfRow + j));
      gf1 = _mm256_add_ps(gf1, _mm256_loadu_ps(rfRow + j + 8));
      gc0 = _mm256_add_ps(gc0, _mm256_loadu_ps(rcRow + j));
      gc1 = _mm256_add_ps(gc1, _mm256_loadu_ps(rcRow + j + 8));
      go0 = _mm256_add_ps(go0, _mm256_loadu_ps(roRow + j));
      go1 = _mm256_add_ps(go1, _mm256_loadu_ps(roRow + j + 8));
    }
    const __m256 it0 = lstmAvx2SigmoidF32_(gi0);
    const __m256 it1 = lstmAvx2SigmoidF32_(gi1);
    const __m256 ft0 = lstmAvx2SigmoidF32_(gf0);
    const __m256 ft1 = lstmAvx2SigmoidF32_(gf1);
    const __m256 ct0 = lstmAvx2TanhF32_(gc0);
    const __m256 ct1 = lstmAvx2TanhF32_(gc1);
    const __m256 ot0 = lstmAvx2SigmoidF32_(go0);
    const __m256 ot1 = lstmAvx2SigmoidF32_(go1);
    const __m256 cn0 = _mm256_fmadd_ps(it0, ct0, _mm256_mul_ps(ft0, _mm256_loadu_ps(cCur + j)));
    const __m256 cn1 = _mm256_fmadd_ps(it1, ct1, _mm256_mul_ps(ft1, _mm256_loadu_ps(cCur + j + 8)));
    const __m256 hn0 = _mm256_mul_ps(ot0, lstmAvx2TanhF32_(cn0));
    const __m256 hn1 = _mm256_mul_ps(ot1, lstmAvx2TanhF32_(cn1));
    _mm256_storeu_ps(cCur + j, cn0);
    _mm256_storeu_ps(cCur + j + 8, cn1);
    _mm256_storeu_ps(hCur + j, hn0);
    _mm256_storeu_ps(hCur + j + 8, hn1);
    if (accumulateOut) {
      _mm256_storeu_ps(hOutRow + j, _mm256_add_ps(_mm256_loadu_ps(hOutRow + j), hn0));
      _mm256_storeu_ps(hOutRow + j + 8, _mm256_add_ps(_mm256_loadu_ps(hOutRow + j + 8), hn1));
    } else {
      _mm256_storeu_ps(hOutRow + j, hn0);
      _mm256_storeu_ps(hOutRow + j + 8, hn1);
    }
  }
  for (; j + 8 <= jEnd; j += 8) {
    __m256 gi = _mm256_loadu_ps(giRow + j);
    __m256 gf = _mm256_loadu_ps(gfRow + j);
    __m256 gc = _mm256_loadu_ps(gcRow + j);
    __m256 go = _mm256_loadu_ps(goRow + j);
    if (!skipRec) {
      gi = _mm256_add_ps(gi, _mm256_loadu_ps(riRow + j));
      gf = _mm256_add_ps(gf, _mm256_loadu_ps(rfRow + j));
      gc = _mm256_add_ps(gc, _mm256_loadu_ps(rcRow + j));
      go = _mm256_add_ps(go, _mm256_loadu_ps(roRow + j));
    }
    const __m256 it = lstmAvx2SigmoidF32_(gi);
    const __m256 ft = lstmAvx2SigmoidF32_(gf);
    const __m256 ct = lstmAvx2TanhF32_(gc);
    const __m256 ot = lstmAvx2SigmoidF32_(go);
    const __m256 cn = _mm256_fmadd_ps(it, ct, _mm256_mul_ps(ft, _mm256_loadu_ps(cCur + j)));
    const __m256 hn = _mm256_mul_ps(ot, lstmAvx2TanhF32_(cn));
    _mm256_storeu_ps(cCur + j, cn);
    _mm256_storeu_ps(hCur + j, hn);
    if (accumulateOut) {
      _mm256_storeu_ps(hOutRow + j, _mm256_add_ps(_mm256_loadu_ps(hOutRow + j), hn));
    } else {
      _mm256_storeu_ps(hOutRow + j, hn);
    }
  }
  for (; j < jEnd; ++j) {
    const float gi = skipRec ? giRow[j] : (giRow[j] + riRow[j]);
    const float gf = skipRec ? gfRow[j] : (gfRow[j] + rfRow[j]);
    const float gc = skipRec ? gcRow[j] : (gcRow[j] + rcRow[j]);
    const float go = skipRec ? goRow[j] : (goRow[j] + roRow[j]);
    const float it = 1.0f / (1.0f + std::exp(-gi));
    const float ft = 1.0f / (1.0f + std::exp(-gf));
    const float ct = std::tanh(gc);
    const float ot = 1.0f / (1.0f + std::exp(-go));
    const float cn = ft * cCur[j] + it * ct;
    const float hn = ot * std::tanh(cn);
    cCur[j] = cn;
    hCur[j] = hn;
    if (accumulateOut) hOutRow[j] += hn;
    else hOutRow[j] = hn;
  }
}
#elif defined(__aarch64__)
static inline float32x4_t lstmNeonExpF32_(float32x4_t x) {
  x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.3762626647949f)), vdupq_n_f32(-88.3762626647949f));
  const int32x4_t qi = vcvtnq_s32_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
  const float32x4_t qf = vcvtq_f32_s32(qi);
  float32x4_t r = vfmsq_f32(x, qf, vdupq_n_f32(0.693359375f));
  r = vfmsq_f32(r, qf, vdupq_n_f32(-2.12194440e-4f));
  float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
  p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
  p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
  p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), p, vmulq_f32(r, r));
  const int32x4_t emm0 = vshlq_n_s32(vaddq_s32(qi, vdupq_n_s32(127)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(emm0));
}

static inline float32x4_t lstmNeonSigmoidF32_(float32x4_t x) {
  const float32x4_t one = vdupq_n_f32(1.0f);
  return vdivq_f32(one, vaddq_f32(one, lstmNeonExpF32_(vnegq_f32(x))));
}

static inline float32x4_t lstmNeonTanhF32_(float32x4_t x) {
  const uint32x4_t signMask = vdupq_n_u32(0x80000000U);
  const uint32x4_t signBit = vandq_u32(vreinterpretq_u32_f32(x), signMask);
  const float32x4_t ax = vabsq_f32(x);
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t e = lstmNeonExpF32_(vmulq_f32(ax, vdupq_n_f32(-2.0f)));
  const float32x4_t magLarge = vdivq_f32(vsubq_f32(one, e), vaddq_f32(one, e));
  const float32x4_t x2 = vmulq_f32(ax, ax);
  const float32x4_t poly = vfmsq_f32(vdupq_n_f32(0.3333333333f), x2, vdupq_n_f32(0.1333333333f));
  const float32x4_t magSmall = vmulq_f32(ax, vfmsq_f32(one, x2, poly));
  const uint32x4_t isSmall = vcltq_f32(ax, vdupq_n_f32(0.0625f));
  const float32x4_t mag = vbslq_f32(isSmall, magSmall, magLarge);
  return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(mag), signBit));
}

static void lstmUpdateGatesRangeNeon_(
    const float* __restrict giRow, const float* __restrict gfRow, const float* __restrict gcRow,
    const float* __restrict goRow, const float* __restrict riRow, const float* __restrict rfRow,
    const float* __restrict rcRow, const float* __restrict roRow, float* __restrict cCur, float* __restrict hCur,
    float* __restrict hOutRow, sd::LongType jBegin, sd::LongType jEnd, bool skipRec, bool accumulateOut) {
  sd::LongType j = jBegin;
  for (; j + 4 <= jEnd; j += 4) {
    float32x4_t gi = vld1q_f32(giRow + j);
    float32x4_t gf = vld1q_f32(gfRow + j);
    float32x4_t gc = vld1q_f32(gcRow + j);
    float32x4_t go = vld1q_f32(goRow + j);
    if (!skipRec) {
      gi = vaddq_f32(gi, vld1q_f32(riRow + j));
      gf = vaddq_f32(gf, vld1q_f32(rfRow + j));
      gc = vaddq_f32(gc, vld1q_f32(rcRow + j));
      go = vaddq_f32(go, vld1q_f32(roRow + j));
    }
    const float32x4_t it = lstmNeonSigmoidF32_(gi);
    const float32x4_t ft = lstmNeonSigmoidF32_(gf);
    const float32x4_t ct = lstmNeonTanhF32_(gc);
    const float32x4_t ot = lstmNeonSigmoidF32_(go);
    const float32x4_t cn = vfmaq_f32(vmulq_f32(ft, vld1q_f32(cCur + j)), it, ct);
    const float32x4_t hn = vmulq_f32(ot, lstmNeonTanhF32_(cn));
    vst1q_f32(cCur + j, cn);
    vst1q_f32(hCur + j, hn);
    if (accumulateOut) vst1q_f32(hOutRow + j, vaddq_f32(vld1q_f32(hOutRow + j), hn));
    else vst1q_f32(hOutRow + j, hn);
  }
  for (; j < jEnd; ++j) {
    const float gi = skipRec ? giRow[j] : (giRow[j] + riRow[j]);
    const float gf = skipRec ? gfRow[j] : (gfRow[j] + rfRow[j]);
    const float gc = skipRec ? gcRow[j] : (gcRow[j] + rcRow[j]);
    const float go = skipRec ? goRow[j] : (goRow[j] + roRow[j]);
    const float it = 1.0f / (1.0f + std::exp(-gi));
    const float ft = 1.0f / (1.0f + std::exp(-gf));
    const float ct = std::tanh(gc);
    const float ot = 1.0f / (1.0f + std::exp(-go));
    const float cn = ft * cCur[j] + it * ct;
    const float hn = ot * std::tanh(cn);
    cCur[j] = cn;
    hCur[j] = hn;
    if (accumulateOut) hOutRow[j] += hn;
    else hOutRow[j] = hn;
  }
}
#endif

// Direct zero-reorder FP32 bS=1 LSTM fast path.
// Eliminates per-sentence-length oneDNN primitive builds (300-400us) and weight reorders
// (150-350us) on dynamic TTS sequence lengths by computing all sL input projections in ONE
// spin-pool SGEMM and running recurrent h@Wr steps directly on row-major or ONNX-transposed
// col-major Wr via 4-row unrolled AVX2+FMA / NEON+FMA GEMV on the decode spin pool.
static bool tryRunDirectF32LstmB1(NDArray* x, NDArray* Wx, NDArray* Wr, NDArray* b, NDArray* hI, NDArray* cI,
                                  int directionMode, NDArray* h, NDArray* hL, NDArray* cL, bool diagLstm,
                                  int dataFormat = 0) {
  if (x == nullptr || Wx == nullptr || Wr == nullptr || h == nullptr) return false;
  const bool validFormatDir =
      ((dataFormat == 0 || dataFormat == 1) && directionMode >= 0 && directionMode <= 3) ||
      (dataFormat == 3 && directionMode == 4);
  if (!validFormatDir) return false;
  if (x->dataType() != DataType::FLOAT32 || Wx->dataType() != DataType::FLOAT32 ||
      Wr->dataType() != DataType::FLOAT32 || h->dataType() != DataType::FLOAT32) {
    return false;
  }
  if ((b != nullptr && b->dataType() != DataType::FLOAT32) ||
      (hI != nullptr && hI->dataType() != DataType::FLOAT32) ||
      (cI != nullptr && cI->dataType() != DataType::FLOAT32) ||
      (hL != nullptr && hL->dataType() != DataType::FLOAT32) ||
      (cL != nullptr && cL->dataType() != DataType::FLOAT32)) {
    return false;
  }
  const sd::LongType sL = (dataFormat == 1) ? x->sizeAt(1) : x->sizeAt(0);
  const sd::LongType bS = (dataFormat == 1) ? x->sizeAt(0) : x->sizeAt(1);
  const sd::LongType nIn = x->sizeAt(-1);
  const sd::LongType nOut = Wx->sizeAt(-1) / 4;
  if (bS != 1 || sL <= 0 || nIn <= 0 || nOut <= 0) return false;
  const bool xDenseC = lstmIsDenseC(x);
  // Zero-copy transposed 2D view support for bS==1 (e.g. Kokoro conv1d [1, C, sL] -> permute(0, 2, 1)
  // -> [1, sL, C] with strides [C*sL, 1, sL]): avoids per-call new NDArray + writeReshapedElements + delete.
  bool xTrans = false;
  if (!xDenseC && x->rankOf() == 3 && !x->hasPaddedBuffer()) {
    const int seqAxis = (dataFormat == 1) ? 1 : 0;
    const sd::LongType sSeq = x->strideAt(seqAxis);
    const sd::LongType sFeat = x->strideAt(2);
    xTrans = (sL == 1 || sSeq == 1) && (nIn == 1 || sFeat == sL);
  }
  if ((!xDenseC && !xTrans) || !lstmIsDenseC(h) ||
      (b != nullptr && !lstmIsDenseC(b)) ||
      (hI != nullptr && !lstmIsDenseC(hI)) ||
      (cI != nullptr && !lstmIsDenseC(cI)) ||
      (hL != nullptr && !lstmIsDenseC(hL)) ||
      (cL != nullptr && !lstmIsDenseC(cL))) {
    return false;
  }
  if (lstmBufferAliasesInputs(h, x, Wx, Wr, b, hI, cI) ||
      lstmBufferAliasesInputs(hL, x, Wx, Wr, b, hI, cI) ||
      lstmBufferAliasesInputs(cL, x, Wx, Wr, b, hI, cI)) {
    return false;
  }
  if ((hL != nullptr && hL->dataBuffer() == h->dataBuffer()) ||
      (cL != nullptr && cL->dataBuffer() == h->dataBuffer()) ||
      (hL != nullptr && cL != nullptr && hL->dataBuffer() == cL->dataBuffer())) {
    return false;
  }

  const int dirDim = (directionMode < 2) ? 1 : 2;
  bool wxTrans = false;
  bool wrTrans = false;
  sd::LongType wxDirStride = 0;
  sd::LongType wrDirStride = 0;
  if (!classifyDirectLstmWeight2D(Wx, dirDim, nIn, nOut, wxTrans, wxDirStride) ||
      !classifyDirectLstmWeight2D(Wr, dirDim, nOut, nOut, wrTrans, wrDirStride)) {
    return false;
  }

  const auto t0 = diagLstm ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const sd::LongType fourOut = 4 * nOut;
  const float* xPtr = static_cast<const float*>(x->buffer());
  const float* wxBase = static_cast<const float*>(Wx->buffer());
  const float* wrBase = static_cast<const float*>(Wr->buffer());
  const float* bBase = b != nullptr ? static_cast<const float*>(b->buffer()) : nullptr;
  const float* hIBase = hI != nullptr ? static_cast<const float*>(hI->buffer()) : nullptr;
  const float* cIBase = cI != nullptr ? static_cast<const float*>(cI->buffer()) : nullptr;
  float* hBase = static_cast<float*>(h->buffer());
  float* hLBase = hL != nullptr ? static_cast<float*>(hL->buffer()) : nullptr;
  float* cLBase = cL != nullptr ? static_cast<float*>(cL->buffer()) : nullptr;

  static thread_local std::vector<float> s_gates;
  static thread_local std::vector<float> s_rec;
  static thread_local std::vector<float> s_hCur;
  static thread_local std::vector<float> s_cCur;
  static thread_local std::vector<float> s_wrPacked;
  static thread_local std::vector<float> s_xContig;
  const size_t gatesDirStride = static_cast<size_t>(sL) * static_cast<size_t>(fourOut);
  const size_t gatesNeed = static_cast<size_t>(dirDim) * gatesDirStride;
  if (s_gates.size() < gatesNeed) s_gates.resize(gatesNeed);
  if (s_rec.size() < static_cast<size_t>(dirDim) * static_cast<size_t>(fourOut)) {
    s_rec.resize(static_cast<size_t>(dirDim) * static_cast<size_t>(fourOut));
  }
  if (s_hCur.size() < 2u * static_cast<size_t>(dirDim) * static_cast<size_t>(nOut)) {
    s_hCur.resize(2u * static_cast<size_t>(dirDim) * static_cast<size_t>(nOut));
  }
  if (s_cCur.size() < static_cast<size_t>(dirDim) * static_cast<size_t>(nOut)) {
    s_cCur.resize(static_cast<size_t>(dirDim) * static_cast<size_t>(nOut));
  }
  float* gatesBase = s_gates.data();
  float* recBase = s_rec.data();
  float* hCurBase = s_hCur.data();
  float* hCurBaseAlt = s_hCur.data() + static_cast<size_t>(dirDim) * static_cast<size_t>(nOut);
  float* cCurBase = s_cCur.data();

  const int maxThreads = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
  const int envMaxThreads = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int widePoolCap = std::min(maxThreads, envMaxThreads);
  const char transXChar = xTrans ? 'T' : 'N';
  const sd::LongType ldX = xTrans ? sL : nIn;
  const char transWxChar = wxTrans ? 'T' : 'N';
  const sd::LongType ldWx = wxTrans ? nIn : fourOut;
  double wxUs = 0.0;
  double recUs = 0.0;

  const bool runBiParallel = (dirDim == 2 && (directionMode == 3 || directionMode == 4));
  const sd::LongType recOps = fourOut * nOut;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  const bool useAvx2Fma = lstmDirectHasAvx2Fma_();
  const bool useWideTile32Avx2 =
      useAvx2Fma && runBiParallel && widePoolCap >= 16 && nOut >= 256 && (nOut % 32 == 0) && recOps >= 131072;
  const sd::LongType tileC = useAvx2Fma ? (useWideTile32Avx2 ? 32 : 64) : 0;
#elif defined(__aarch64__)
  const sd::LongType tileC = 32;
#else
  const sd::LongType tileC = 0;
#endif

  // Step 1: Batched input projection + fused bias add across all directions in one parallel wave.
  {
    const auto tw0 = diagLstm ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const float* effXPtr = xPtr;
    sd::LongType effLdX = ldX;
    bool effXTrans = xTrans;
    char effTransXChar = transXChar;
    // Wave 111 CPU: When x is a transposed [nIn, sL] view (e.g. Kokoro conv1d [1,C,sL] -> permute(0,2,1))
    // and Wx is row-major [nIn, 4*nOut] with sL <= 64 (single-pass Wx streaming, avoiding DRAM re-reads
    // when sL > kMC=64), materialize contiguous [sL, nIn] once (38-160 KB, <2 us) so all workers execute
    // the L1-tiled zero-pack AVX2/NEON NN+bias microkernel instead of 16x oneDNN B-packing.
    if (xTrans && !wxTrans && sL <= 64 && tileC > 0 && fourOut >= 16 &&
        static_cast<size_t>(sL) * static_cast<size_t>(nIn) <= 1048576u) {
      const size_t xElems = static_cast<size_t>(sL) * static_cast<size_t>(nIn);
      if (s_xContig.size() < xElems) s_xContig.resize(xElems);
      float* xDst = s_xContig.data();
      constexpr sd::LongType kTB = 16;
      for (sd::LongType k0 = 0; k0 < nIn; k0 += kTB) {
        const sd::LongType k1 = std::min<sd::LongType>(k0 + kTB, nIn);
        for (sd::LongType t0 = 0; t0 < sL; t0 += kTB) {
          const sd::LongType t1 = std::min<sd::LongType>(t0 + kTB, sL);
          for (sd::LongType k = k0; k < k1; ++k) {
            const float* srcRow = xPtr + k * sL;
            for (sd::LongType t = t0; t < t1; ++t) {
              xDst[t * nIn + k] = srcRow[t];
            }
          }
        }
      }
      effXPtr = xDst;
      effLdX = nIn;
      effXTrans = false;
      effTransXChar = 'N';
    }
    const sd::LongType wxOpsTotal = static_cast<sd::LongType>(dirDim) * sL * fourOut * nIn;
    const bool useWideWxPool = (wxOpsTotal >= 4194304);
    const int wxPoolCap = useWideWxPool ? maxThreads : std::min(maxThreads, 8);
    const int tasksPerDir = (wxOpsTotal >= 65536 && fourOut >= 64)
                                ? std::max(1, std::min(std::max(1, wxPoolCap / dirDim), static_cast<int>(fourOut / 32)))
                                : 1;
    const int totalWxTasks = dirDim * tasksPerDir;
    std::atomic<bool> failed{false};
    auto runWxSlice = [&](int d, sd::LongType gBegin, sd::LongType gEnd) {
      const sd::LongType gLen = gEnd - gBegin;
      if (gLen <= 0) return;
      const float* wxPtr = wxBase + static_cast<sd::LongType>(d) * wxDirStride;
      const float* bPtr = bBase != nullptr ? (bBase + static_cast<sd::LongType>(d) * fourOut) : nullptr;
      float* gatesDir = gatesBase + static_cast<size_t>(d) * gatesDirStride;
      const float* wxSlice = wxTrans ? (wxPtr + gBegin * nIn) : (wxPtr + gBegin);
      sd::LongType doneCols = 0;
      if (!effXTrans && !wxTrans && sL <= 64) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (useAvx2Fma && gLen >= 16) {
          const sd::LongType nFull16 = gLen & ~static_cast<sd::LongType>(15);
          lstmSmallMNNTile16StripsBiasAvx2FmaF32_(effXPtr, effLdX, wxSlice, ldWx, bPtr ? (bPtr + gBegin) : nullptr,
                                                  gatesDir + gBegin, fourOut, sL, nFull16, nIn);
          doneCols = nFull16;
        }
#elif defined(__aarch64__)
        if (gLen >= 8) {
          const sd::LongType nFull8 = gLen & ~static_cast<sd::LongType>(7);
          lstmSmallMNNTile8StripsBiasNeonF32_(effXPtr, effLdX, wxSlice, ldWx, bPtr ? (bPtr + gBegin) : nullptr,
                                              gatesDir + gBegin, fourOut, sL, nFull8, nIn);
          doneCols = nFull8;
        }
#endif
      }
      const sd::LongType remCols = gLen - doneCols;
      if (remCols <= 0) return;
      const sd::LongType colOff = gBegin + doneCols;
      const float* wxRem = wxTrans ? (wxPtr + colOff * nIn) : (wxPtr + colOff);
      if (!sd::detail::fastSingleThreadSgemmF32(effTransXChar, transWxChar, sL, remCols, nIn, 1.0f, effXPtr, effLdX,
                                                wxRem, ldWx, 0.0f, gatesDir + colOff, fourOut)) {
        failed.store(true, std::memory_order_relaxed);
        return;
      }
      if (bPtr != nullptr) {
        const float* bSlice = bPtr + colOff;
        for (sd::LongType t = 0; t < sL; ++t) {
          float* row = gatesDir + t * fourOut + colOff;
          PRAGMA_OMP_SIMD
          for (sd::LongType g = 0; g < remCols; ++g) row[g] += bSlice[g];
        }
      }
    };
    bool ranPar = false;
    if (totalWxTasks > 1 && wxOpsTotal >= 65536) {
      struct WxCtx {
        decltype(runWxSlice)* fn;
        sd::LongType fourOut;
        int tasksPerDir;
      } ctx{&runWxSlice, fourOut, tasksPerDir};
      auto taskFn = [](int tid, void* raw) {
        const auto* c = static_cast<const WxCtx*>(raw);
        const int d = tid / c->tasksPerDir;
        const int lt = tid % c->tasksPerDir;
        const sd::LongType g0 = (c->fourOut * lt) / c->tasksPerDir;
        const sd::LongType g1 = (c->fourOut * (lt + 1)) / c->tasksPerDir;
        if (g0 < g1) (*c->fn)(d, g0, g1);
      };
      ranPar = useWideWxPool
                   ? sd::detail::tryRunCpuWideSpinTasks(totalWxTasks, taskFn, &ctx)
                   : sd::detail::tryRunCpuDecodeSpinTasks(totalWxTasks, taskFn, &ctx);
    }
    if (!ranPar) {
      for (int d = 0; d < dirDim; ++d) runWxSlice(d, 0, fourOut);
    }
    if (failed.load(std::memory_order_relaxed)) return false;
    const auto tw1 = diagLstm ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (diagLstm) wxUs += std::chrono::duration<double, std::micro>(tw1 - tw0).count();
  }

  for (int d = 0; d < dirDim; ++d) {
    float* hCur = hCurBase + static_cast<sd::LongType>(d) * nOut;
    float* cCur = cCurBase + static_cast<sd::LongType>(d) * nOut;
    if (hIBase != nullptr) {
      std::memcpy(hCur, hIBase + static_cast<sd::LongType>(d) * nOut, static_cast<size_t>(nOut) * sizeof(float));
    } else {
      std::memset(hCur, 0, static_cast<size_t>(nOut) * sizeof(float));
    }
    if (cIBase != nullptr) {
      std::memcpy(cCur, cIBase + static_cast<sd::LongType>(d) * nOut, static_cast<size_t>(nOut) * sizeof(float));
    } else {
      std::memset(cCur, 0, static_cast<size_t>(nOut) * sizeof(float));
    }
  }

  // Step 2: Cache-tiled recurrent GEMV + gate updates.
  // For non-transposed Wr[nOut, 4*nOut] with sL >= 4, pack Wr into contiguous [tile][nOut][tileC]
  // panels once in parallel using the exact same worker-to-slice mapping as the recurrent GEMV,
  // eliminating 4 KB L1d set-associative conflict aliasing (e.g. N=1024 floats = 4096 B) and
  // keeping each worker's slice hot in its private L2 cache across all sL steps.
  const auto tr0 = diagLstm ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const sd::LongType numTiles = (tileC > 0) ? (fourOut / tileC) : 0;
  const sd::LongType packedCols = numTiles * tileC;
  const bool usePackedWr =
      (!wrTrans && tileC > 0 && numTiles > 0 && sL >= 4 && nOut * fourOut <= 2 * 1024 * 1024);
  const size_t packedDirStride =
      usePackedWr ? (static_cast<size_t>(numTiles) * static_cast<size_t>(nOut) * static_cast<size_t>(tileC)) : 0;
  const size_t packedNeed = static_cast<size_t>(dirDim) * packedDirStride;
  float* wrPackedBase = nullptr;
  bool needPackWr = false;
  if (usePackedWr) {
    const bool wrIsConst =
        (Wr->dataBuffer() != nullptr &&
         (Wr->dataBuffer()->isConstant ||
          sd::graph::isSealedFrozenConstantBuffer(Wr->dataBuffer(), Wr->dataBuffer()->contentGeneration())));
    if (wrIsConst) {
      struct LstmPackedWrCacheKey_ {
        const float* ptr;
        const void* db;
        int dirDim;
        sd::LongType nOut;
        sd::LongType fourOut;
        sd::LongType tileC;
        uint32_t fp0, fp1, fp2, fp3;
        bool operator==(const LstmPackedWrCacheKey_& o) const {
          return ptr == o.ptr && db == o.db && dirDim == o.dirDim && nOut == o.nOut && fourOut == o.fourOut &&
                 tileC == o.tileC && fp0 == o.fp0 && fp1 == o.fp1 && fp2 == o.fp2 && fp3 == o.fp3;
        }
      };
      struct LstmPackedWrCacheEntry_ {
        LstmPackedWrCacheKey_ key;
        std::vector<float> data;
      };
      auto bitsOf = [](float v) -> uint32_t {
        uint32_t b = 0;
        std::memcpy(&b, &v, sizeof(b));
        return b;
      };
      const sd::LongType totalWrElems = static_cast<sd::LongType>(dirDim) * nOut * fourOut;
      const LstmPackedWrCacheKey_ key{
          wrBase, Wr->dataBuffer(), dirDim, nOut, fourOut, tileC,
          bitsOf(wrBase[0]),
          bitsOf(wrBase[totalWrElems / 3]),
          bitsOf(wrBase[(2 * totalWrElems) / 3]),
          bitsOf(wrBase[totalWrElems - 1])};
      static thread_local std::vector<LstmPackedWrCacheEntry_> tlWrCache;
      static thread_local uint64_t tlWrCacheEpoch = 0;
      const uint64_t curWrEpoch = sd::graph::weightCachePurgeEpoch();
      if (tlWrCacheEpoch != curWrEpoch) {
        std::vector<LstmPackedWrCacheEntry_>().swap(tlWrCache);
        tlWrCacheEpoch = curWrEpoch;
      }
      bool hit = false;
      for (auto& e : tlWrCache) {
        if (e.key == key && e.data.size() >= packedNeed) {
          wrPackedBase = e.data.data();
          hit = true;
          break;
        }
      }
      if (!hit) {
        if (tlWrCache.size() >= 32) tlWrCache.erase(tlWrCache.begin());
        tlWrCache.push_back(LstmPackedWrCacheEntry_{key, std::vector<float>(packedNeed)});
        wrPackedBase = tlWrCache.back().data.data();
        needPackWr = true;
      }
    } else {
      if (s_wrPacked.size() < packedNeed) s_wrPacked.resize(packedNeed);
      wrPackedBase = s_wrPacked.data();
      needPackWr = true;
    }
  }

  auto runGateUpdateDirRange = [&](int d, sd::LongType step, bool skipRec, sd::LongType jBegin, sd::LongType jEnd,
                                   float* hWriteBase) {
    if (jBegin >= jEnd) return;
    const bool reverse = (directionMode == 1) || (directionMode >= 2 && d == 1);
    const sd::LongType t = reverse ? (sL - 1 - step) : step;
    const float* gRow = gatesBase + static_cast<size_t>(d) * gatesDirStride + t * fourOut;
    const float* recPtr = recBase + static_cast<sd::LongType>(d) * fourOut;
    float* hCur = hWriteBase + static_cast<sd::LongType>(d) * nOut;
    float* cCur = cCurBase + static_cast<sd::LongType>(d) * nOut;
    const float* giRow = gRow;
    const float* gfRow = gRow + nOut;
    const float* gcRow = gRow + 2 * nOut;
    const float* goRow = gRow + 3 * nOut;
    const float* riRow = recPtr;
    const float* rfRow = recPtr + nOut;
    const float* rcRow = recPtr + 2 * nOut;
    const float* roRow = recPtr + 3 * nOut;
    float* hOutRow = (directionMode == 3 || directionMode == 4)
                         ? (hBase + t * 2 * nOut + static_cast<sd::LongType>(d) * nOut)
                         : (hBase + t * nOut);
    const bool accumulateOut = (directionMode == 2 && d == 1);
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2Fma) {
      lstmUpdateGatesRangeAvx2_(giRow, gfRow, gcRow, goRow, riRow, rfRow, rcRow, roRow, cCur, hCur, hOutRow, jBegin,
                                jEnd, skipRec, accumulateOut);
      return;
    }
#elif defined(__aarch64__)
    lstmUpdateGatesRangeNeon_(giRow, gfRow, gcRow, goRow, riRow, rfRow, rcRow, roRow, cCur, hCur, hOutRow, jBegin,
                              jEnd, skipRec, accumulateOut);
    return;
#endif
    if (skipRec) {
      for (sd::LongType j = jBegin; j < jEnd; ++j) {
        const float it = 1.0f / (1.0f + std::exp(-giRow[j]));
        const float ft = 1.0f / (1.0f + std::exp(-gfRow[j]));
        const float ctCand = std::tanh(gcRow[j]);
        const float ot = 1.0f / (1.0f + std::exp(-goRow[j]));
        const float cn = ft * cCur[j] + it * ctCand;
        const float hn = ot * std::tanh(cn);
        cCur[j] = cn;
        hCur[j] = hn;
        if (accumulateOut) hOutRow[j] += hn;
        else hOutRow[j] = hn;
      }
    } else {
      for (sd::LongType j = jBegin; j < jEnd; ++j) {
        const float it = 1.0f / (1.0f + std::exp(-(giRow[j] + riRow[j])));
        const float ft = 1.0f / (1.0f + std::exp(-(gfRow[j] + rfRow[j])));
        const float ctCand = std::tanh(gcRow[j] + rcRow[j]);
        const float ot = 1.0f / (1.0f + std::exp(-(goRow[j] + roRow[j])));
        const float cn = ft * cCur[j] + it * ctCand;
        const float hn = ot * std::tanh(cn);
        cCur[j] = cn;
        hCur[j] = hn;
        if (accumulateOut) hOutRow[j] += hn;
        else hOutRow[j] = hn;
      }
    }
  };
  auto runGateUpdateDir = [&](int d, sd::LongType step, bool skipRec) {
    runGateUpdateDirRange(d, step, skipRec, 0, nOut, hCurBase);
  };

  struct alignas(64) LstmDirBarrier {
    std::atomic<int> arrived{0};
    std::atomic<int> epoch{0};
    inline void wait(int nThreads, int& localEpoch) {
      if (nThreads <= 1) return;
      const int next = localEpoch + 1;
      if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == nThreads) {
        arrived.store(0, std::memory_order_relaxed);
        epoch.store(next, std::memory_order_release);
      } else {
        uint32_t spins = 0;
        while (epoch.load(std::memory_order_acquire) != next) {
          if (++spins >= 65536u && (spins & 1023u) == 0u) {
            std::this_thread::yield();
          } else {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
            _mm_pause();
#elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
          }
        }
      }
      localEpoch = next;
    }
  };

  struct RecWaveCtx {
    float* hCurBase;
    float* hCurBaseAlt;
    const float* wrBase;
    float* wrPackedBase;
    float* recBase;
    sd::LongType nOut;
    sd::LongType fourOut;
    sd::LongType wrDirStride;
    size_t packedDirStride;
    sd::LongType numTiles;
    sd::LongType tilesPerGate;
    sd::LongType packedCols;
    sd::LongType tileC;
    int workersPerDir;
    int dirOffset;
    bool wrTrans;
    bool usePackedWr;
    bool gateAligned;
    bool useAvx2Fma;
  };

  auto packWaveFn = [](int tid, void* raw) {
    const auto* c = static_cast<const RecWaveCtx*>(raw);
    const int d = c->dirOffset + (tid / c->workersPerDir);
    const int lt = tid % c->workersPerDir;
    const float* wrDir = c->wrBase + static_cast<sd::LongType>(d) * c->wrDirStride;
    float* wpDir = c->wrPackedBase + static_cast<size_t>(d) * c->packedDirStride;
    if (c->gateAligned) {
      const sd::LongType gt0 = (c->tilesPerGate * lt) / c->workersPerDir;
      const sd::LongType gt1 = (c->tilesPerGate * (lt + 1)) / c->workersPerDir;
      if (gt0 >= gt1) return;
      for (sd::LongType g = 0; g < 4; ++g) {
        const sd::LongType baseT = g * c->tilesPerGate;
        lstmPackWrTiles_(wrDir, wpDir, c->nOut, c->fourOut, baseT + gt0, baseT + gt1, c->tileC);
      }
      return;
    }
    const sd::LongType t0 = (c->numTiles * lt) / c->workersPerDir;
    const sd::LongType t1 = (c->numTiles * (lt + 1)) / c->workersPerDir;
    if (t0 >= t1) return;
    lstmPackWrTiles_(wrDir, wpDir, c->nOut, c->fourOut, t0, t1, c->tileC);
  };

  auto recWaveFn = [](int tid, void* raw, const float* hReadBase) {
    const auto* c = static_cast<const RecWaveCtx*>(raw);
    const int d = c->dirOffset + (tid / c->workersPerDir);
    const int lt = tid % c->workersPerDir;
    const float* hCur = hReadBase + static_cast<sd::LongType>(d) * c->nOut;
    const float* wrDir = c->wrBase + static_cast<sd::LongType>(d) * c->wrDirStride;
    float* recDir = c->recBase + static_cast<sd::LongType>(d) * c->fourOut;
    if (c->usePackedWr) {
      const float* wpDir = c->wrPackedBase + static_cast<size_t>(d) * c->packedDirStride;
      if (c->gateAligned) {
        const sd::LongType gt0 = (c->tilesPerGate * lt) / c->workersPerDir;
        const sd::LongType gt1 = (c->tilesPerGate * (lt + 1)) / c->workersPerDir;
        if (gt0 >= gt1) return;
        const sd::LongType tpg = c->tilesPerGate;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (c->tileC == 32) {
          const sd::LongType tileStride = c->nOut * 32;
          for (sd::LongType gt = gt0; gt < gt1; ++gt) {
            const sd::LongType tI = 0 * tpg + gt;
            const sd::LongType tF = 1 * tpg + gt;
            const sd::LongType tC = 2 * tpg + gt;
            const sd::LongType tO = 3 * tpg + gt;
            lstmGemvPackedTilePair32Avx2_(hCur, wpDir + tI * tileStride, wpDir + tF * tileStride,
                                          recDir + tI * 32, recDir + tF * 32, c->nOut);
            lstmGemvPackedTilePair32Avx2_(hCur, wpDir + tC * tileStride, wpDir + tO * tileStride,
                                          recDir + tC * 32, recDir + tO * 32, c->nOut);
          }
        } else {
          for (sd::LongType g = 0; g < 4; ++g) {
            const sd::LongType baseT = g * tpg;
            lstmGemvPackedTiles64Avx2_(hCur, wpDir, recDir, c->nOut, baseT + gt0, baseT + gt1);
          }
        }
#elif defined(__aarch64__)
        for (sd::LongType g = 0; g < 4; ++g) {
          const sd::LongType baseT = g * tpg;
          lstmGemvPackedTiles32Neon_(hCur, wpDir, recDir, c->nOut, baseT + gt0, baseT + gt1);
        }
#endif
        return;
      }
      const sd::LongType t0 = (c->numTiles * lt) / c->workersPerDir;
      const sd::LongType t1 = (c->numTiles * (lt + 1)) / c->workersPerDir;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
      if (t0 < t1) {
        if (c->tileC == 32) {
          lstmGemvPackedTiles32Avx2_(hCur, wpDir, recDir, c->nOut, t0, t1);
        } else {
          lstmGemvPackedTiles64Avx2_(hCur, wpDir, recDir, c->nOut, t0, t1);
        }
      }
      if (lt == c->workersPerDir - 1 && c->packedCols < c->fourOut) {
        lstmGemvNoTransRangeAvx2_(hCur, wrDir, recDir, c->nOut, c->fourOut, c->packedCols, c->fourOut);
      }
#elif defined(__aarch64__)
      if (t0 < t1) lstmGemvPackedTiles32Neon_(hCur, wpDir, recDir, c->nOut, t0, t1);
      if (lt == c->workersPerDir - 1 && c->packedCols < c->fourOut) {
        lstmGemvNoTransRangeNeon_(hCur, wrDir, recDir, c->nOut, c->fourOut, c->packedCols, c->fourOut);
      }
#endif
      return;
    }
    const sd::LongType g0 = (c->fourOut * lt) / c->workersPerDir;
    const sd::LongType g1 = (c->fourOut * (lt + 1)) / c->workersPerDir;
    if (g0 >= g1) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (c->useAvx2Fma) {
      if (c->wrTrans) {
        lstmGemvTransRangeAvx2_(hCur, wrDir, recDir, c->nOut, g0, g1);
      } else {
        lstmGemvNoTransRangeAvx2_(hCur, wrDir, recDir, c->nOut, c->fourOut, g0, g1);
      }
      return;
    }
#elif defined(__aarch64__)
    if (c->wrTrans) {
      lstmGemvTransRangeNeon_(hCur, wrDir, recDir, c->nOut, g0, g1);
    } else {
      lstmGemvNoTransRangeNeon_(hCur, wrDir, recDir, c->nOut, c->fourOut, g0, g1);
    }
    return;
#endif
    if (c->wrTrans) {
      lstmGemvTransRangePortable_(hCur, wrDir, recDir, c->nOut, g0, g1);
    } else {
      lstmGemvNoTransRangePortable_(hCur, wrDir, recDir, c->nOut, c->fourOut, g0, g1);
    }
  };

  const int poolDecodeMax = std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads());
  const int decodeCap = std::max(1, std::min({widePoolCap, poolDecodeMax, 8}));
  const bool gateAligned = usePackedWr && (tileC > 0) && ((nOut % tileC) == 0);
  const sd::LongType tilesPerGate = gateAligned ? (nOut / tileC) : 0;
  const int maxColsSplit = gateAligned
                               ? static_cast<int>(tilesPerGate)
                               : (usePackedWr ? static_cast<int>(numTiles) : std::max(1, static_cast<int>(fourOut / 32)));

  // Wave 107 + Wave 132 CPU: Persistent single-launch spin-wave recurrence with independent per-direction
  // sense-reversing barriers. When gateAligned (nOut % tileC == 0), each worker owns disjoint gate-element
  // slice [j0..j1) across all 4 gates (i, f, c, o) and ping-pongs hCurBase/hCurBaseAlt, eliminating Barrier #1
  // and all cross-core recDir coherence traffic (halving spin barriers from 2*sL to sL-1) while scaling to
  // 8 workers/dir (16T on cpuWideSpinPool, zero pool switch from Wx) with 128 KB private L2 Wr per core.
  struct PersistentLstmCtx {
    const RecWaveCtx* rec;
    decltype(packWaveFn)* packFn;
    decltype(recWaveFn)* recFn;
    decltype(runGateUpdateDirRange)* gateFn;
    LstmDirBarrier* dirBars;
    sd::LongType sL;
    bool hasHI;
    bool needPackWr;
  };
  auto persistentWaveFn = [](int tid, void* raw) {
    auto* p = static_cast<PersistentLstmCtx*>(raw);
    const RecWaveCtx* c = p->rec;
    const int dirLocal = tid / c->workersPerDir;
    const int d = c->dirOffset + dirLocal;
    const int lt = tid % c->workersPerDir;
    const int nW = c->workersPerDir;
    LstmDirBarrier& bar = p->dirBars[dirLocal];
    int ep = 0;
    if (p->needPackWr) {
      (*p->packFn)(tid, const_cast<RecWaveCtx*>(c));
      if (!c->gateAligned) {
        bar.wait(nW, ep);
      }
    }
    if (c->gateAligned) {
      const sd::LongType gt0 = (c->tilesPerGate * lt) / nW;
      const sd::LongType gt1 = (c->tilesPerGate * (lt + 1)) / nW;
      const sd::LongType j0 = gt0 * c->tileC;
      const sd::LongType j1 = gt1 * c->tileC;
      for (sd::LongType step = 0; step < p->sL; ++step) {
        const bool skipRec = (step == 0 && !p->hasHI);
        const float* hReadBase = ((step & 1) == 0) ? c->hCurBase : c->hCurBaseAlt;
        float* hWriteBase = ((step & 1) == 0) ? c->hCurBaseAlt : c->hCurBase;
        if (!skipRec) {
          (*p->recFn)(tid, const_cast<RecWaveCtx*>(c), hReadBase);
        }
        (*p->gateFn)(d, step, skipRec, j0, j1, hWriteBase);
        if (step + 1 < p->sL) {
          bar.wait(nW, ep);
        }
      }
      return;
    }
    const sd::LongType nVec8 = (c->nOut + 7) / 8;
    const sd::LongType v0 = (nVec8 * lt) / nW;
    const sd::LongType v1 = (nVec8 * (lt + 1)) / nW;
    const sd::LongType j0 = std::min<sd::LongType>(c->nOut, v0 * 8);
    const sd::LongType j1 = std::min<sd::LongType>(c->nOut, v1 * 8);
    for (sd::LongType step = 0; step < p->sL; ++step) {
      const bool skipRec = (step == 0 && !p->hasHI);
      if (!skipRec) {
        (*p->recFn)(tid, const_cast<RecWaveCtx*>(c), c->hCurBase);
        bar.wait(nW, ep);
      }
      (*p->gateFn)(d, step, skipRec, j0, j1, c->hCurBase);
      if (step + 1 < p->sL) {
        bar.wait(nW, ep);
      }
    }
  };

  const float* hFinalBase = hCurBase;
  if (runBiParallel) {
    const bool useWideRecPool =
        gateAligned && (widePoolCap >= 16) && (maxColsSplit >= 8) && (recOps >= 131072);
    const int recCap = useWideRecPool ? widePoolCap : decodeCap;
    const int maxPerDir = useWideRecPool ? 8 : 4;
    const int workersPerDir = (recOps >= 32768 && maxColsSplit >= 1 && recCap >= 2)
                                  ? std::max(1, std::min({recCap / 2, maxPerDir, maxColsSplit}))
                                  : 1;
    const int totalWorkers = (recOps >= 16384 && recCap >= 2) ? (2 * workersPerDir) : 1;
    RecWaveCtx rctx{hCurBase, hCurBaseAlt, wrBase, wrPackedBase, recBase, nOut, fourOut, wrDirStride, packedDirStride,
                    numTiles, tilesPerGate, packedCols, tileC, workersPerDir, /*dirOffset=*/0, wrTrans, usePackedWr,
                    gateAligned,
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
                    useAvx2Fma
#else
                    false
#endif
    };
    bool ranPersistent = false;
    if (totalWorkers > 1 && totalWorkers <= recCap && sL >= 2) {
      LstmDirBarrier dirBars[2];
      PersistentLstmCtx pctx{&rctx, &packWaveFn, &recWaveFn, &runGateUpdateDirRange, dirBars, sL,
                             hIBase != nullptr, needPackWr};
      ranPersistent = useWideRecPool
                          ? sd::detail::tryRunCpuWideSpinTasks(totalWorkers, persistentWaveFn, &pctx)
                          : sd::detail::tryRunCpuDecodeSpinTasks(totalWorkers, persistentWaveFn, &pctx);
    }
    if (ranPersistent) {
      if (gateAligned) {
        hFinalBase = ((sL & 1) == 0) ? hCurBase : hCurBaseAlt;
      }
    } else {
      if (needPackWr) {
        RecWaveCtx sctx = rctx;
        sctx.workersPerDir = 1;
        for (int d = 0; d < 2; ++d) {
          sctx.dirOffset = d;
          packWaveFn(0, &sctx);
        }
      }
      for (sd::LongType step = 0; step < sL; ++step) {
        const bool skipRec = (step == 0 && hIBase == nullptr);
        if (!skipRec) {
          RecWaveCtx sctx = rctx;
          sctx.workersPerDir = 1;
          for (int d = 0; d < 2; ++d) {
            sctx.dirOffset = d;
            recWaveFn(0, &sctx, hCurBase);
          }
        }
        runGateUpdateDir(0, step, skipRec);
        runGateUpdateDir(1, step, skipRec);
      }
    }
  } else {
    const int workersPerDir = (recOps >= 32768 && maxColsSplit >= 2)
                                  ? std::max(1, std::min({decodeCap, maxColsSplit}))
                                  : 1;
    bool allRanGateAligned = (dirDim > 0);
    for (int d = 0; d < dirDim; ++d) {
      RecWaveCtx rctx{hCurBase, hCurBaseAlt, wrBase, wrPackedBase, recBase, nOut, fourOut, wrDirStride, packedDirStride,
                      numTiles, tilesPerGate, packedCols, tileC, workersPerDir, /*dirOffset=*/d, wrTrans, usePackedWr,
                      gateAligned,
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
                      useAvx2Fma
#else
                      false
#endif
      };
      bool ranPersistent = false;
      if (workersPerDir > 1 && workersPerDir <= decodeCap && sL >= 2) {
        LstmDirBarrier dirBars[1];
        PersistentLstmCtx pctx{&rctx, &packWaveFn, &recWaveFn, &runGateUpdateDirRange, dirBars, sL,
                               hIBase != nullptr, needPackWr};
        ranPersistent = sd::detail::tryRunCpuDecodeSpinTasks(workersPerDir, persistentWaveFn, &pctx);
      }
      if (!ranPersistent) {
        allRanGateAligned = false;
        if (needPackWr) {
          RecWaveCtx sctx = rctx;
          sctx.workersPerDir = 1;
          packWaveFn(0, &sctx);
        }
        for (sd::LongType step = 0; step < sL; ++step) {
          const bool skipRec = (step == 0 && hIBase == nullptr);
          if (!skipRec) {
            RecWaveCtx sctx = rctx;
            sctx.workersPerDir = 1;
            recWaveFn(0, &sctx, hCurBase);
          }
          runGateUpdateDir(d, step, skipRec);
        }
      } else if (gateAligned && ((sL & 1) != 0)) {
        // Normalize per-direction final h back into hCurBase so mixed/multi-dir callers see uniform hFinalBase.
        std::memcpy(hCurBase + static_cast<sd::LongType>(d) * nOut,
                    hCurBaseAlt + static_cast<sd::LongType>(d) * nOut, static_cast<size_t>(nOut) * sizeof(float));
      }
    }
    (void)allRanGateAligned;
  }
  const auto tr1 = diagLstm ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (diagLstm) recUs += std::chrono::duration<double, std::micro>(tr1 - tr0).count();

  for (int d = 0; d < dirDim; ++d) {
    const float* hCur = hFinalBase + static_cast<sd::LongType>(d) * nOut;
    const float* cCur = cCurBase + static_cast<sd::LongType>(d) * nOut;
    if (hLBase != nullptr) {
      std::memcpy(hLBase + static_cast<sd::LongType>(d) * nOut, hCur, static_cast<size_t>(nOut) * sizeof(float));
    }
    if (cLBase != nullptr) {
      std::memcpy(cLBase + static_cast<sd::LongType>(d) * nOut, cCur, static_cast<size_t>(nOut) * sizeof(float));
    }
  }

  if (diagLstm) {
    const auto tEnd = std::chrono::steady_clock::now();
    const double totalUs = std::chrono::duration<double, std::micro>(tEnd - t0).count();
    DSP_DIAG(TIMING,
             "onednn_lstm_detail sL=%lld bS=%lld nIn=%lld nOut=%lld dir=%d impl=direct_f32_b1 trans=(%d,%d) xT=%d "
             "total_us=%.1f (wx=%.1f rec=%.1f)",
             static_cast<long long>(sL), static_cast<long long>(bS), static_cast<long long>(nIn),
             static_cast<long long>(nOut), directionMode, wxTrans ? 1 : 0, wrTrans ? 1 : 0, xTrans ? 1 : 0, totalUs,
             wxUs, recUs);
  }
  return true;
}

}  // namespace

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
static void lstmLayerMKLDNN(NDArray* x, NDArray* Wx, NDArray* Wr, NDArray* b, NDArray* hI,
                            NDArray* cI, const std::vector<double>& params, NDArray* h, NDArray* hL, NDArray* cL) {
  // equations (no peephole connections)
  // it  = σ(Wxi * xt  +  Wri * ht-1  +  bi)
  // ft  = σ(Wxf * xt  +  Wrf * ht-1  +  bf)
  // c't = tanh(Wxc * xt  +  Wrc * ht-1  +  bc)
  // ct  = ft ◦ ct-1 + it ◦ c't
  // ot  = σ(Wxo * xt  +  Wro * ht-1  +  bo)
  // ht  = ot ◦ tanh(ct)

  // params = {dataFormat, directionMode, cellClip, gateAct, gateAlpha, gateBeta, cellAct, cellAlpha, cellBeta, outAct,
  // outAlpha, outBeta};

  // dataFormat:  0 = [sL, bS, nIn]
  // directionMode:  0 = forward, 1 = backward, 2 = bidirectional sum, 3 = bidirectional concat

  const int directionMode = static_cast<int>(params[1]);
  const bool diagLstmEarly =
      sd::graph::DspDiagnostics::getInstance().isEnabled(sd::graph::DSP_DIAG_TIMING) &&
      sd::graph::DspDiagnostics::getInstance().getLevel() >= sd::graph::DSP_LEVEL_FULL;
  if (tryRunDirectF32LstmB1(x, Wx, Wr, b, hI, cI, directionMode, h, hL, cL, diagLstmEarly)) {
    return;
  }

  const int sL = x->sizeAt(0);
  const int bS = x->sizeAt(1);
  const int nIn = x->sizeAt(-1);
  const int nOut = static_cast<int>(Wx->sizeAt(-1) / 4);

  const int dirDim = directionMode < 2 ? 1 : 2;
  const int hDirDim = directionMode <= 2 ? 1 : 2;

  rnn_direction direction;
  switch (directionMode) {
    case 0:
      direction = rnn_direction::unidirectional_left2right;
      break;
    case 1:
      direction = rnn_direction::unidirectional_right2left;
      break;
    case 2:
      direction = rnn_direction::bidirectional_sum;
      break;
    default:
      direction = rnn_direction::bidirectional_concat;
  }

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());

  // input type
  dnnl::memory::data_type xType;
  if (x->dataType() == DataType::FLOAT32)
    xType = dnnl::memory::data_type::f32;
  else if (x->dataType() == DataType::HALF)
    xType = dnnl::memory::data_type::f16;
  else
    xType = dnnl::memory::data_type::u8;

  // weights type
  dnnl::memory::data_type wType = xType;
  if (xType == dnnl::memory::data_type::u8) wType = dnnl::memory::data_type::s8;

  // bias type
  dnnl::memory::data_type bType = xType;
  if (xType == dnnl::memory::data_type::u8) bType = dnnl::memory::data_type::f32;

  // output type
  dnnl::memory::data_type hType;
  if (h->dataType() == DataType::FLOAT32)
    hType = dnnl::memory::data_type::f32;
  else if (h->dataType() == DataType::HALF)
    hType = dnnl::memory::data_type::f16;
  else
    hType = dnnl::memory::data_type::u8;

  LstmPrimKey key;
  key.sL = sL;
  key.bS = bS;
  key.nIn = nIn;
  key.nOut = nOut;
  key.directionMode = directionMode;
  key.xType = xType;
  key.wType = wType;
  key.bType = bType;
  key.hType = hType;
  key.hasB = (b != nullptr);
  key.hasHI = (hI != nullptr);
  key.hasCI = (cI != nullptr);
  key.hasHL = (hL != nullptr);
  key.hasCL = (cL != nullptr);

  key.xUser = dnnl::memory::desc({sL, bS, nIn}, xType, dnnl::memory::format_tag::tnc);
  if (!lstmIsDenseC(x)) onednnUtils::setBlockStrides(*x, key.xUser);

  if (!buildLstmWeightUserDesc(Wx, dirDim, nIn, nOut, wType, key.wxUser)) {
    key.wxUser = dnnl::memory::desc({1, dirDim, nIn, 4, nOut}, wType, dnnl::memory::format_tag::ldigo);
    onednnUtils::setBlockStrides(*Wx, key.wxUser);
  }

  if (!buildLstmWeightUserDesc(Wr, dirDim, nOut, nOut, wType, key.wrUser)) {
    key.wrUser = dnnl::memory::desc({1, dirDim, nOut, 4, nOut}, wType, dnnl::memory::format_tag::ldigo);
    onednnUtils::setBlockStrides(*Wr, key.wrUser);
  }

  key.hUser = dnnl::memory::desc({sL, bS, hDirDim * nOut}, hType, dnnl::memory::format_tag::tnc);
  if (!lstmIsDenseC(h)) onednnUtils::setBlockStrides(*h, key.hUser);

  if (b != nullptr) {
    key.bUser = dnnl::memory::desc({1, dirDim, 4, nOut}, bType, dnnl::memory::format_tag::ldgo);
    onednnUtils::setBlockStrides(*b, key.bUser);
  }
  if (hI != nullptr) {
    key.hIUser = dnnl::memory::desc({1, dirDim, bS, nOut}, xType, dnnl::memory::format_tag::ldnc);
    onednnUtils::setBlockStrides(*hI, key.hIUser);
  }
  if (cI != nullptr) {
    key.cIUser = dnnl::memory::desc({1, dirDim, bS, nOut}, xType, dnnl::memory::format_tag::ldnc);
    onednnUtils::setBlockStrides(*cI, key.cIUser);
  }
  if (hL != nullptr) {
    key.hLUser = dnnl::memory::desc({1, dirDim, bS, nOut}, hType, dnnl::memory::format_tag::ldnc);
    onednnUtils::setBlockStrides(*hL, key.hLUser);
  }
  if (cL != nullptr) {
    key.cLUser = dnnl::memory::desc({1, dirDim, bS, nOut}, hType, dnnl::memory::format_tag::ldnc);
    onednnUtils::setBlockStrides(*cL, key.cLUser);
  }

  const bool diagLstm =
      sd::graph::DspDiagnostics::getInstance().isEnabled(sd::graph::DSP_DIAG_TIMING) &&
      sd::graph::DspDiagnostics::getInstance().getLevel() >= sd::graph::DSP_LEVEL_FULL;
  const auto tLstm0 = diagLstm ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

  LstmArtifact& artifact = lstmPrimCache().getOrBuild(key, [&]() {
    LstmArtifact built;
    dnnl::memory::desc x_lstm_md({sL, bS, nIn}, xType, dnnl::memory::format_tag::any);
    dnnl::memory::desc wx_lstm_md({1, dirDim, nIn, 4, nOut}, wType, dnnl::memory::format_tag::any);
    dnnl::memory::desc wr_lstm_md({1, dirDim, nOut, 4, nOut}, wType, dnnl::memory::format_tag::any);
    dnnl::memory::desc h_lstm_md({sL, bS, hDirDim * nOut}, hType, dnnl::memory::format_tag::any);
    dnnl::memory::desc b_lstm_md, hI_lstm_md, cI_lstm_md, hL_lstm_md, cL_lstm_md;
    if (key.hasB) b_lstm_md = dnnl::memory::desc({1, dirDim, 4, nOut}, bType, dnnl::memory::format_tag::any);
    if (key.hasHI) hI_lstm_md = dnnl::memory::desc({1, dirDim, bS, nOut}, xType, dnnl::memory::format_tag::any);
    if (key.hasCI) cI_lstm_md = dnnl::memory::desc({1, dirDim, bS, nOut}, xType, dnnl::memory::format_tag::any);
    if (key.hasHL) hL_lstm_md = dnnl::memory::desc({1, dirDim, bS, nOut}, hType, dnnl::memory::format_tag::any);
    if (key.hasCL) cL_lstm_md = dnnl::memory::desc({1, dirDim, bS, nOut}, hType, dnnl::memory::format_tag::ldnc);

    dnnl::primitive_attr attr = kernelspec::oneDnnStrictAttr();
    attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

    built.pd = lstm_forward::primitive_desc(engine, prop_kind::forward_inference, direction, x_lstm_md, hI_lstm_md,
                                            cI_lstm_md, wx_lstm_md, wr_lstm_md, b_lstm_md, h_lstm_md, hL_lstm_md,
                                            cL_lstm_md, attr);
    built.primitive = lstm_forward(built.pd);

    const auto spDesc = built.pd.scratchpad_desc();
    built.spBytes = spDesc.get_size();
    if (built.spBytes > 0) built.spMem = dnnl::memory(spDesc, engine, DNNL_MEMORY_NONE);

    built.wxUserDesc = key.wxUser;
    built.wrUserDesc = key.wrUser;
    built.wxTargetDesc = built.pd.weights_layer_desc();
    built.wrTargetDesc = built.pd.weights_iter_desc();
    built.hTargetDesc = built.pd.dst_layer_desc();

    built.xUserMem = dnnl::memory(key.xUser, engine, DNNL_MEMORY_NONE);
    built.wxUserMem = dnnl::memory(key.wxUser, engine, DNNL_MEMORY_NONE);
    built.wrUserMem = dnnl::memory(key.wrUser, engine, DNNL_MEMORY_NONE);
    built.hUserMem = dnnl::memory(key.hUser, engine, DNNL_MEMORY_NONE);

    auto setupInputReorder = [&](const dnnl::memory::desc& userMd, const dnnl::memory::desc& targetMd, bool& need,
                                 size_t& scratchBytes, dnnl::memory& scratchMem, dnnl::reorder& rPrim) {
      need = (targetMd != userMd);
      if (need) {
        scratchBytes = targetMd.get_size();
        scratchMem = dnnl::memory(targetMd, engine, DNNL_MEMORY_NONE);
        rPrim = dnnl::reorder(
            dnnl::reorder::primitive_desc(engine, userMd, engine, targetMd, kernelspec::oneDnnStrictAttr()));
      }
    };

    auto setupOutputReorder = [&](const dnnl::memory::desc& targetMd, const dnnl::memory::desc& userMd, bool& need,
                                  size_t& scratchBytes, dnnl::memory& scratchMem, dnnl::reorder& rPrim) {
      need = (targetMd != userMd);
      if (need) {
        scratchBytes = targetMd.get_size();
        scratchMem = dnnl::memory(targetMd, engine, DNNL_MEMORY_NONE);
        rPrim = dnnl::reorder(
            dnnl::reorder::primitive_desc(engine, targetMd, engine, userMd, kernelspec::oneDnnStrictAttr()));
      }
    };

    setupInputReorder(key.xUser, built.pd.src_layer_desc(), built.needXReorder, built.xScratchBytes, built.xScratchMem,
                      built.xReorder);
    setupInputReorder(key.wxUser, built.wxTargetDesc, built.needWxReorder, built.wxScratchBytes, built.wxScratchMem,
                      built.wxReorder);
    setupInputReorder(key.wrUser, built.wrTargetDesc, built.needWrReorder, built.wrScratchBytes, built.wrScratchMem,
                      built.wrReorder);
    setupOutputReorder(built.hTargetDesc, key.hUser, built.needHReorder, built.hScratchBytes, built.hScratchMem,
                       built.hReorder);

    if (key.hasB) {
      built.bUserMem = dnnl::memory(key.bUser, engine, DNNL_MEMORY_NONE);
      setupInputReorder(key.bUser, built.pd.bias_desc(), built.needBReorder, built.bScratchBytes, built.bScratchMem,
                        built.bReorder);
    }
    if (key.hasHI) {
      built.hIUserMem = dnnl::memory(key.hIUser, engine, DNNL_MEMORY_NONE);
      setupInputReorder(key.hIUser, built.pd.src_iter_desc(), built.needHIReorder, built.hIScratchBytes,
                        built.hIScratchMem, built.hIReorder);
    }
    if (key.hasCI) {
      built.cIUserMem = dnnl::memory(key.cIUser, engine, DNNL_MEMORY_NONE);
      setupInputReorder(key.cIUser, built.pd.src_iter_c_desc(), built.needCIReorder, built.cIScratchBytes,
                        built.cIScratchMem, built.cIReorder);
    }
    if (key.hasHL) {
      built.hLTargetDesc = built.pd.dst_iter_desc();
      built.hLUserMem = dnnl::memory(key.hLUser, engine, DNNL_MEMORY_NONE);
      setupOutputReorder(built.hLTargetDesc, key.hLUser, built.needHLReorder, built.hLScratchBytes, built.hLScratchMem,
                         built.hLReorder);
    }
    if (key.hasCL) {
      built.cLTargetDesc = built.pd.dst_iter_c_desc();
      built.cLUserMem = dnnl::memory(key.cLUser, engine, DNNL_MEMORY_NONE);
      setupOutputReorder(built.cLTargetDesc, key.cLUser, built.needCLReorder, built.cLScratchBytes, built.cLScratchMem,
                         built.cLReorder);
    }
    return built;
  });

  const auto tAfterBuild = diagLstm ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  dnnl::stream& stream = onednnUtils::threadStream();
  auto& scratch = lstmThreadScratch();
  std::vector<uint8_t> transientX, transientWx, transientWr, transientB, transientHI, transientCI;
  std::vector<uint8_t> transientH, transientHL, transientCL, transientSp;

  artifact.xUserMem.set_data_handle(x->buffer());
  dnnl_memory_t xHandle = artifact.xUserMem.get();
  if (artifact.needXReorder) {
    artifact.xScratchMem.set_data_handle(scratch.x.acquire(artifact.xScratchBytes, transientX));
    execReorder2(artifact.xReorder, stream, artifact.xUserMem.get(), artifact.xScratchMem.get(),
                 "could not reorder lstm src_layer");
    xHandle = artifact.xScratchMem.get();
  }
  const auto tAfterX = diagLstm ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

  artifact.wxUserMem.set_data_handle(Wx->buffer());
  dnnl_memory_t wxHandle = artifact.wxUserMem.get();
  const bool wxContig = lstmIsContiguousSpan(Wx);
  if (artifact.needWxReorder) {
    if (wxContig) {
      const size_t wxBytes = static_cast<size_t>(Wx->lengthOf()) * Wx->sizeOfT();
      dnnl::memory& packed =
          lstmWeightCache().getOrPack(Wx->buffer(), Wx->dataBuffer(), artifact.wxUserDesc, artifact.wxTargetDesc,
                                      wxBytes, engine, stream, artifact.wxUserMem, artifact.wxReorder);
      wxHandle = packed.get();
    } else {
      artifact.wxScratchMem.set_data_handle(scratch.nonDenseWx.acquire(artifact.wxScratchBytes, transientWx));
      execReorder2(artifact.wxReorder, stream, artifact.wxUserMem.get(), artifact.wxScratchMem.get(),
                   "could not reorder lstm weights_layer");
      wxHandle = artifact.wxScratchMem.get();
    }
  }
  const auto tAfterWx = diagLstm ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

  artifact.wrUserMem.set_data_handle(Wr->buffer());
  dnnl_memory_t wrHandle = artifact.wrUserMem.get();
  const bool wrContig = lstmIsContiguousSpan(Wr);
  if (artifact.needWrReorder) {
    if (wrContig) {
      const size_t wrBytes = static_cast<size_t>(Wr->lengthOf()) * Wr->sizeOfT();
      dnnl::memory& packed =
          lstmWeightCache().getOrPack(Wr->buffer(), Wr->dataBuffer(), artifact.wrUserDesc, artifact.wrTargetDesc,
                                      wrBytes, engine, stream, artifact.wrUserMem, artifact.wrReorder);
      wrHandle = packed.get();
    } else {
      artifact.wrScratchMem.set_data_handle(scratch.nonDenseWr.acquire(artifact.wrScratchBytes, transientWr));
      execReorder2(artifact.wrReorder, stream, artifact.wrUserMem.get(), artifact.wrScratchMem.get(),
                   "could not reorder lstm weights_iter");
      wrHandle = artifact.wrScratchMem.get();
    }
  }
  const auto tAfterWr = diagLstm ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

  dnnl_exec_arg_t execArgs[10];
  int nArgs = 0;
  execArgs[nArgs++] = {DNNL_ARG_SRC_LAYER, xHandle};
  execArgs[nArgs++] = {DNNL_ARG_WEIGHTS_LAYER, wxHandle};
  execArgs[nArgs++] = {DNNL_ARG_WEIGHTS_ITER, wrHandle};

  if (b != nullptr) {
    artifact.bUserMem.set_data_handle(b->buffer());
    dnnl_memory_t bHandle = artifact.bUserMem.get();
    if (artifact.needBReorder) {
      artifact.bScratchMem.set_data_handle(scratch.b.acquire(artifact.bScratchBytes, transientB));
      execReorder2(artifact.bReorder, stream, artifact.bUserMem.get(), artifact.bScratchMem.get(),
                   "could not reorder lstm bias");
      bHandle = artifact.bScratchMem.get();
    }
    execArgs[nArgs++] = {DNNL_ARG_BIAS, bHandle};
  }

  if (hI != nullptr) {
    artifact.hIUserMem.set_data_handle(hI->buffer());
    dnnl_memory_t hIHandle = artifact.hIUserMem.get();
    if (artifact.needHIReorder) {
      artifact.hIScratchMem.set_data_handle(scratch.hI.acquire(artifact.hIScratchBytes, transientHI));
      execReorder2(artifact.hIReorder, stream, artifact.hIUserMem.get(), artifact.hIScratchMem.get(),
                   "could not reorder lstm src_iter");
      hIHandle = artifact.hIScratchMem.get();
    }
    execArgs[nArgs++] = {DNNL_ARG_SRC_ITER, hIHandle};
  }

  if (cI != nullptr) {
    artifact.cIUserMem.set_data_handle(cI->buffer());
    dnnl_memory_t cIHandle = artifact.cIUserMem.get();
    if (artifact.needCIReorder) {
      artifact.cIScratchMem.set_data_handle(scratch.cI.acquire(artifact.cIScratchBytes, transientCI));
      execReorder2(artifact.cIReorder, stream, artifact.cIUserMem.get(), artifact.cIScratchMem.get(),
                   "could not reorder lstm src_iter_c");
      cIHandle = artifact.cIScratchMem.get();
    }
    execArgs[nArgs++] = {DNNL_ARG_SRC_ITER_C, cIHandle};
  }

  artifact.hUserMem.set_data_handle(h->buffer());
  const bool hAlias = !artifact.needHReorder && lstmBufferAliasesInputs(h, x, Wx, Wr, b, hI, cI);
  dnnl::memory hAliasMem;
  dnnl_memory_t hHandle = artifact.hUserMem.get();
  if (artifact.needHReorder) {
    artifact.hScratchMem.set_data_handle(scratch.h.acquire(artifact.hScratchBytes, transientH));
    hHandle = artifact.hScratchMem.get();
  } else if (hAlias) {
    hAliasMem = dnnl::memory(artifact.hTargetDesc, engine);
    hHandle = hAliasMem.get();
  }
  execArgs[nArgs++] = {DNNL_ARG_DST_LAYER, hHandle};

  const bool hLAlias = (hL != nullptr) && !artifact.needHLReorder && lstmBufferAliasesInputs(hL, x, Wx, Wr, b, hI, cI);
  dnnl::memory hLAliasMem;
  if (hL != nullptr) {
    artifact.hLUserMem.set_data_handle(hL->buffer());
    dnnl_memory_t hLHandle = artifact.hLUserMem.get();
    if (artifact.needHLReorder) {
      artifact.hLScratchMem.set_data_handle(scratch.hL.acquire(artifact.hLScratchBytes, transientHL));
      hLHandle = artifact.hLScratchMem.get();
    } else if (hLAlias) {
      hLAliasMem = dnnl::memory(artifact.hLTargetDesc, engine);
      hLHandle = hLAliasMem.get();
    }
    execArgs[nArgs++] = {DNNL_ARG_DST_ITER, hLHandle};
  }

  const bool cLAlias = (cL != nullptr) && !artifact.needCLReorder && lstmBufferAliasesInputs(cL, x, Wx, Wr, b, hI, cI);
  dnnl::memory cLAliasMem;
  if (cL != nullptr) {
    artifact.cLUserMem.set_data_handle(cL->buffer());
    dnnl_memory_t cLHandle = artifact.cLUserMem.get();
    if (artifact.needCLReorder) {
      artifact.cLScratchMem.set_data_handle(scratch.cL.acquire(artifact.cLScratchBytes, transientCL));
      cLHandle = artifact.cLScratchMem.get();
    } else if (cLAlias) {
      cLAliasMem = dnnl::memory(artifact.cLTargetDesc, engine);
      cLHandle = cLAliasMem.get();
    }
    execArgs[nArgs++] = {DNNL_ARG_DST_ITER_C, cLHandle};
  }

  if (artifact.spBytes > 0) {
    artifact.spMem.set_data_handle(scratch.scratchpad.acquire(artifact.spBytes, transientSp));
    execArgs[nArgs++] = {DNNL_ARG_SCRATCHPAD, artifact.spMem.get()};
  }

  const auto tBeforeExec = diagLstm ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const dnnl_status_t execSt = dnnl_primitive_execute(artifact.primitive.get(), stream.get(), nArgs, execArgs);
  if (execSt != dnnl_success) throw dnnl::error(execSt, "could not execute lstm_forward primitive");
  const auto tAfterExec = diagLstm ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

  if (artifact.needHReorder) {
    execReorder2(artifact.hReorder, stream, artifact.hScratchMem.get(), artifact.hUserMem.get(),
                 "could not reorder lstm dst_layer");
  } else if (hAlias) {
    reorder(hAliasMem, artifact.hUserMem, kernelspec::oneDnnStrictAttr()).execute(stream, hAliasMem, artifact.hUserMem);
  }
  if (hL != nullptr) {
    if (artifact.needHLReorder) {
      execReorder2(artifact.hLReorder, stream, artifact.hLScratchMem.get(), artifact.hLUserMem.get(),
                   "could not reorder lstm dst_iter");
    } else if (hLAlias) {
      reorder(hLAliasMem, artifact.hLUserMem, kernelspec::oneDnnStrictAttr())
          .execute(stream, hLAliasMem, artifact.hLUserMem);
    }
  }
  if (cL != nullptr) {
    if (artifact.needCLReorder) {
      execReorder2(artifact.cLReorder, stream, artifact.cLScratchMem.get(), artifact.cLUserMem.get(),
                   "could not reorder lstm dst_iter_c");
    } else if (cLAlias) {
      reorder(cLAliasMem, artifact.cLUserMem, kernelspec::oneDnnStrictAttr())
          .execute(stream, cLAliasMem, artifact.cLUserMem);
    }
  }

  stream.wait();
  if (diagLstm) {
    const auto tEnd = std::chrono::steady_clock::now();
    const auto us = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
    DSP_DIAG(TIMING,
             "onednn_lstm_detail sL=%lld bS=%lld nIn=%lld nOut=%lld dir=%d contig=(%d,%d) const=(%d,%d) needR=(%d,%d,%d,%d) "
             "total_us=%.1f (build=%.1f xR=%.1f wxPack=%.1f wrPack=%.1f exec=%.1f post=%.1f)",
             static_cast<long long>(sL), static_cast<long long>(bS), static_cast<long long>(nIn),
             static_cast<long long>(nOut), directionMode, wxContig ? 1 : 0, wrContig ? 1 : 0,
             (Wx->dataBuffer() != nullptr &&
              (Wx->dataBuffer()->isConstant ||
               sd::graph::isSealedFrozenConstantBuffer(Wx->dataBuffer(), Wx->dataBuffer()->contentGeneration())))
                 ? 1
                 : 0,
             (Wr->dataBuffer() != nullptr &&
              (Wr->dataBuffer()->isConstant ||
               sd::graph::isSealedFrozenConstantBuffer(Wr->dataBuffer(), Wr->dataBuffer()->contentGeneration())))
                 ? 1
                 : 0,
             artifact.needXReorder ? 1 : 0, artifact.needWxReorder ? 1 : 0, artifact.needWrReorder ? 1 : 0,
             artifact.needHReorder ? 1 : 0, us(tLstm0, tEnd), us(tLstm0, tAfterBuild), us(tAfterBuild, tAfterX),
             us(tAfterX, tAfterWx), us(tAfterWx, tAfterWr), us(tBeforeExec, tAfterExec), us(tAfterExec, tEnd));
  }
}

//////////////////////////////////////////////////////////////////////////
// ADR-0159 item E: derived delegation. The vendor-call body
// (lstmLayerMKLDNN above) is unchanged; only the parameter-extraction glue below is new --
// operand/output roles and activation/layout facts come from decodeDenseRecurrenceRegion(call)
// (DenseRecurrenceRegionMapping.h), never from a local INT_ARG/T_ARG/B_ARG decode or a
// graph::Context. capability() is this file's old PLATFORM_CHECK, decline-for-decline;
// run()'s shape validation is the old PLATFORM_IMPL's REQUIRE_TRUE set, preserved as
// THROW_EXCEPTION (a malformed shape that slipped past capability() is a genuine defect, not a
// reason to silently fall back to native).
// The dense-recurrence region of `call`, decoded once per call through its DelegationCallState.
static const kernelspec::DenseRecurrenceRegion& lstmLayerRegion(const ResolvedProgramCall& call,
                                                                kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::DenseRecurrenceRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeDenseRecurrenceRegion(c); });
}

class OneDnnLstmLayerPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDnnLstmLayer"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping&) const override {
    return kernelspec::denseRecurrenceAttributeReads();
  }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::DenseRecurrenceRegion& region = lstmLayerRegion(call, state);
    if (!region.ok()) return region.reason;
    if (region.op != kernelspec::DenseRecurrenceOpKind::LSTM_LAYER) return "not an lstmLayer region";

    // oneDNN's LSTM cell is fixed: sigmoid gates, tanh cell and output activations.
    if (region.gateAct != kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::SIGMOID) ||
        region.cellAct != kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::TANH) ||
        region.outAct != kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::TANH))
      return "oneDNN LSTM requires sigmoid gate and tanh cell/output activations";
    // The vendored oneDNN C API's LSTM primitive-desc creator
    // (dnnl_lstm_forward_primitive_desc_create, dnnl.h:2879-2893) takes no clip parameter at any
    // level (flags/attr included); native's cellClip clamps the cell state inside every timestep,
    // which has no C-API equivalent at any oneDNN version this repo vendors.
    if (region.clipValue != 0.0) return "oneDNN LSTM has no cell-clip parameter";
    if (region.hOutput < 0) return "oneDNN LSTM requires the full-sequence output to always be returned";
    if (region.wpInput >= 0) return "oneDNN LSTM doesn't support peephole connections";
    if (region.seqLenInput >= 0)
      return "oneDNN LSTM doesn't support an array specifying max time step per batch example";
    const int dataFormat = static_cast<int>(region.dataFormat);
    const int directionMode = static_cast<int>(region.direction);
    NDArray* const xCap = inputs.at(static_cast<size_t>(region.xInput));
    const bool extraDimB1 = (dataFormat == 3 && directionMode == 4 && xCap->rankOf() == 3 && xCap->sizeAt(0) > 0 &&
                             xCap->sizeAt(1) == 1);
    if (!extraDimB1) {
      if (dataFormat >= 2) return "oneDNN LSTM only supports TNC and NTC data formats";
      if (directionMode >= 4) return "oneDNN LSTM doesn't support the bidirectional-extra-output-dimension mode";
    }
    if ((region.hLOutput >= 0) != (region.cLOutput >= 0))
      return "oneDNN LSTM requires returning both or neither of last-H and last-C";
    if ((region.hIInput >= 0) != (region.cIInput >= 0))
      return "oneDNN LSTM requires both or neither of initial H and initial C";

    NDArray* x = inputs.at(static_cast<size_t>(region.xInput));
    NDArray* Wx = inputs.at(static_cast<size_t>(region.wxInput));
    NDArray* Wr = inputs.at(static_cast<size_t>(region.whInput));
    NDArray* b = region.bInput >= 0 ? inputs.at(static_cast<size_t>(region.bInput)) : nullptr;
    NDArray* hI = region.hIInput >= 0 ? inputs.at(static_cast<size_t>(region.hIInput)) : nullptr;
    NDArray* cI = region.cIInput >= 0 ? inputs.at(static_cast<size_t>(region.cIInput)) : nullptr;
    NDArray* h = outputs.at(static_cast<size_t>(region.hOutput));
    NDArray* hL = region.hLOutput >= 0 ? outputs.at(static_cast<size_t>(region.hLOutput)) : nullptr;
    NDArray* cL = region.cLOutput >= 0 ? outputs.at(static_cast<size_t>(region.cLOutput)) : nullptr;

    const DataType xType = x->dataType();
    const DataType WxType = Wx->dataType();
    const DataType WrType = Wr->dataType();
    const DataType bType = b != nullptr ? b->dataType() : (xType == DataType::HALF ? xType : DataType::FLOAT32);
    const DataType hIType = hI != nullptr ? hI->dataType() : xType;
    const DataType cIType = cI != nullptr ? cI->dataType() : xType;
    const DataType hType = h->dataType();
    const DataType hLType = hL != nullptr ? hL->dataType() : xType;
    const DataType cLType = cL != nullptr ? cL->dataType() : xType;
    // HALF needs oneDNN's forward-RNN f16 admission (rnn/rnn_utils.hpp:707-715: has_data_type_support
    // and avx512_core_fp16 || avx2_vnni_2), the central fact.
    if (xType == DataType::HALF && !kernelspec::oneDnnIsaComputes(DataType::HALF, kernelspec::OneDnnTypeCheck::DATA_TYPE))
      return "oneDNN LSTM HALF compute needs oneDNN's f16 data-type support (avx512_core_fp16 or avx2_vnni_2)";
    const bool allFloat32 = xType == kOneDnnDenseRecurrenceUniformStorage && WxType == xType &&
                            WrType == xType && bType == xType &&
                            hIType == xType && cIType == xType &&
                            hType == xType && hLType == xType && cLType == xType;
    const bool allHalf = xType == DataType::HALF && WxType == DataType::HALF && WrType == DataType::HALF &&
                         bType == DataType::HALF && hIType == DataType::HALF && cIType == DataType::HALF &&
                         hType == DataType::HALF && hLType == DataType::HALF && cLType == DataType::HALF;
    const bool quantized = xType == DataType::UINT8 && WxType == DataType::INT8 && WrType == DataType::INT8 &&
                           bType == DataType::FLOAT32 && hIType == DataType::UINT8 && cIType == DataType::UINT8 &&
                           ((hType == DataType::FLOAT32 && hLType == DataType::FLOAT32 && cLType == DataType::FLOAT32) ||
                            (hType == DataType::UINT8 && hLType == DataType::UINT8 && cLType == DataType::UINT8));
    if (!allFloat32 && !allHalf && !quantized) return "oneDNN LSTM requires a supported dtype combination";
    return "";
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::DenseRecurrenceRegion& region = lstmLayerRegion(call, state);

    NDArray* const x = inputs.at(static_cast<size_t>(region.xInput));
    NDArray* const Wx = inputs.at(static_cast<size_t>(region.wxInput));
    NDArray* const Wr = inputs.at(static_cast<size_t>(region.whInput));
    NDArray* const b = region.bInput >= 0 ? inputs.at(static_cast<size_t>(region.bInput)) : nullptr;
    NDArray* const hI = region.hIInput >= 0 ? inputs.at(static_cast<size_t>(region.hIInput)) : nullptr;
    NDArray* const cI = region.cIInput >= 0 ? inputs.at(static_cast<size_t>(region.cIInput)) : nullptr;
    auto h = outputs.at(static_cast<size_t>(region.hOutput));
    auto hL = region.hLOutput >= 0 ? outputs.at(static_cast<size_t>(region.hLOutput)) : nullptr;
    auto cL = region.cLOutput >= 0 ? outputs.at(static_cast<size_t>(region.cLOutput)) : nullptr;

    const int dataFormat = static_cast<int>(region.dataFormat);        // 0 = [sL, bS, nIn], 1 = [bS, sL, nIn]
    const int directionMode = static_cast<int>(region.direction);
    const double cellClip = region.clipValue;  // 0 here, always (capability() declined otherwise)

    // evaluate dimensions
    const sd::LongType sL = (dataFormat == 1) ? x->sizeAt(1) : x->sizeAt(0);
    const sd::LongType bS = (dataFormat == 1) ? x->sizeAt(0) : x->sizeAt(1);
    const sd::LongType nIn = x->sizeAt(2);
    const sd::LongType nOut = Wx->sizeAt(-1) / 4;

    // inputs validations -- a shape that slips past capability()'s dtype/flag admission into a
    // genuinely malformed rank/extent is a defect, not a fallback case: throw, matching the old
    // PLATFORM_IMPL's REQUIRE_TRUE(false, ...) behavior exactly.
    if (directionMode < 2) {  // no bidirectional
      if (Wx->rankOf() != 2 || Wx->sizeAt(0) != nIn)
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of input weights, expected is " +
                         ShapeUtils::shapeAsString({nIn, 4 * nOut}) + ", but got " + ShapeUtils::shapeAsString(Wx) +
                         " instead !")
                            .c_str());
      if (Wr->rankOf() != 2 || Wr->sizeAt(0) != nOut || Wr->sizeAt(1) != 4 * nOut)
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of recurrent weights, expected is " +
                         ShapeUtils::shapeAsString({nOut, 4 * nOut}) + ", but got " + ShapeUtils::shapeAsString(Wr) +
                         " instead !")
                            .c_str());
      if (b != nullptr && (b->rankOf() != 1 || b->sizeAt(0) != 4 * nOut))
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of biases, expected is " +
                         ShapeUtils::shapeAsString({4 * nOut}) + ", but got " + ShapeUtils::shapeAsString(b) +
                         " instead !")
                            .c_str());
      if (hI != nullptr && (hI->rankOf() != 2 || hI->sizeAt(0) != bS || hI->sizeAt(1) != nOut))
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of initial output, expected is " +
                         ShapeUtils::shapeAsString({bS, nOut}) + ", but got " + ShapeUtils::shapeAsString(hI) +
                         " instead !")
                            .c_str());
      if (cI != nullptr && (cI->rankOf() != 2 || cI->sizeAt(0) != bS || cI->sizeAt(1) != nOut))
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of initial cell state, expected is " +
                         ShapeUtils::shapeAsString({bS, nOut}) + ", but got " + ShapeUtils::shapeAsString(cI) +
                         " instead !")
                            .c_str());
    } else {  // bidirectional
      if (Wx->rankOf() != 3 || Wx->sizeAt(0) != 2 || Wx->sizeAt(1) != nIn)
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of input weights, expected is " +
                         ShapeUtils::shapeAsString({2, nIn, 4 * nOut}) + ", but got " + ShapeUtils::shapeAsString(Wx) +
                         " instead !")
                            .c_str());
      if (Wr->rankOf() != 3 || Wr->sizeAt(0) != 2 || Wr->sizeAt(1) != nOut || Wr->sizeAt(2) != 4 * nOut)
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of recurrent weights, expected is " +
                         ShapeUtils::shapeAsString({2, nOut, 4 * nOut}) + ", but got " + ShapeUtils::shapeAsString(Wr) +
                         " instead !")
                            .c_str());
      if (b != nullptr && (b->rankOf() != 2 || b->sizeAt(0) != 2 || b->sizeAt(1) != 4 * nOut))
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of biases, expected is " +
                         ShapeUtils::shapeAsString({2, 4 * nOut}) + ", but got " + ShapeUtils::shapeAsString(b) +
                         " instead !")
                            .c_str());
      if (hI != nullptr && (hI->rankOf() != 3 || hI->sizeAt(0) != 2 || hI->sizeAt(1) != bS || hI->sizeAt(2) != nOut))
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of initial output, expected is " +
                         ShapeUtils::shapeAsString({2, bS, nOut}) + ", but got " + ShapeUtils::shapeAsString(hI) +
                         " instead !")
                            .c_str());
      if (cI != nullptr && (cI->rankOf() != 3 || cI->sizeAt(0) != 2 || cI->sizeAt(1) != bS || cI->sizeAt(2) != nOut))
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of initial cell state, expected is " +
                         ShapeUtils::shapeAsString({2, bS, nOut}) + ", but got " + ShapeUtils::shapeAsString(cI) +
                         " instead !")
                            .c_str());
    }

    // Zero-overhead bS==1 FP32 direct entry: for bS==1, [1, sL, C] (dataFormat==1), [sL, 1, C]
    // (dataFormat==0), and [sL, 2, 1, nOut] (dataFormat==3, directionMode==4) have the exact same
    // contiguous linear byte layout, so skipping x/h permutes, b/hI/cI/hL/cL 5D reshapes, and scalar
    // assign() eliminates 150-350 us/call on Kokoro's LSTMs.
    if (bS == 1 && (dataFormat == 0 || dataFormat == 1 || (dataFormat == 3 && directionMode == 4)) &&
        cellClip == 0.0 &&
        x->dataType() == DataType::FLOAT32 && Wx->dataType() == DataType::FLOAT32 &&
        Wr->dataType() == DataType::FLOAT32 && h->dataType() == DataType::FLOAT32 &&
        lstmIsDenseC(h) && (hL == nullptr || lstmIsDenseC(hL)) && (cL == nullptr || lstmIsDenseC(cL))) {
      NDArray* xOwnedDirect = nullptr;
      NDArray* xDirect = const_cast<NDArray*>(x);
      const bool xDirectTrans2D = !lstmIsDenseC(xDirect) && xDirect->rankOf() == 3 && !xDirect->hasPaddedBuffer() &&
                                  (sL == 1 || xDirect->strideAt(dataFormat == 1 ? 1 : 0) == 1) &&
                                  (nIn == 1 || xDirect->strideAt(2) == sL);
      if (!lstmIsDenseC(xDirect) && !xDirectTrans2D) {
        std::vector<sd::LongType> xShp(xDirect->shapeOf(), xDirect->shapeOf() + xDirect->rankOf());
        xOwnedDirect = new NDArray('c', xShp, DataType::FLOAT32, xDirect->getContext());
        sd::ops::helpers::writeReshapedElements(xDirect, xOwnedDirect, 'c');
        xDirect = xOwnedDirect;
      }
      const bool diagLstmDirect =
          sd::graph::DspDiagnostics::getInstance().isEnabled(sd::graph::DSP_DIAG_TIMING) &&
          sd::graph::DspDiagnostics::getInstance().getLevel() >= sd::graph::DSP_LEVEL_FULL;
      const bool ranDirect =
          tryRunDirectF32LstmB1(xDirect, Wx, Wr, b, hI, cI, directionMode, h, hL, cL, diagLstmDirect, dataFormat);
      delete xOwnedDirect;
      if (ranDirect) {
        return Status::OK;
      }
    }

    const bool extraDimB1 = (dataFormat == 3 && directionMode == 4 && bS == 1);
    std::vector<double> params = {static_cast<double>(extraDimB1 ? 0 : dataFormat),
                                 static_cast<double>(extraDimB1 ? 3 : directionMode),
                                 static_cast<double>(cellClip)};

    const int dirDim = directionMode < 2 ? 1 : 2;  // number of dimensions, 1 unidirectional, 2 for bidirectional

    // permute x and h to tnc format if they have ntc format
    NDArray *xP(const_cast<NDArray*>(x)), *hP(h);
    if (dataFormat == 1) {
      std::vector<sd::LongType> permute = {1, 0, 2};
      xP = x->permute(permute.data(), 3, false, false);
      hP = h->permute(permute.data(), 3, false, false);
    }

    // Materialize dense C-order staging buffers only when required; Wx/Wr with
    // positive strides (including ONNX transposed col-major views [nIn, 4*nOut]
    // with strides [1, nIn]) are passed zero-copy to lstmLayerMKLDNN via
    // explicit 5D oneDNN strides so weight packing caches hit directly without
    // per-call allocation or transpose copies.
    NDArray *xDenseOwned(nullptr), *wxDenseOwned(nullptr), *wrDenseOwned(nullptr), *bDenseOwned(nullptr);
    NDArray *hIDenseOwned(nullptr), *cIDenseOwned(nullptr);
    NDArray *hDenseOwned(nullptr), *hLDenseOwned(nullptr), *cLDenseOwned(nullptr);

    auto materializeInputC = [&](NDArray* src, NDArray*& owned) -> NDArray* {
      if (src == nullptr || lstmIsDenseC(src)) return src;
      std::vector<sd::LongType> shp(src->shapeOf(), src->shapeOf() + src->rankOf());
      owned = new NDArray('c', shp, src->dataType(), src->getContext());
      sd::ops::helpers::writeReshapedElements(src, owned, 'c');
      return owned;
    };
    auto stageOutputC = [&](NDArray* dst, NDArray*& owned) -> NDArray* {
      if (dst == nullptr || lstmIsDenseC(dst)) return dst;
      std::vector<sd::LongType> shp(dst->shapeOf(), dst->shapeOf() + dst->rankOf());
      owned = new NDArray('c', shp, dst->dataType(), dst->getContext());
      return owned;
    };

    NDArray* xIn = materializeInputC(xP, xDenseOwned);
    NDArray* wxIn = canUseDirectLstmWeight(Wx, dirDim, nIn, nOut) ? Wx : materializeInputC(Wx, wxDenseOwned);
    NDArray* wrIn = canUseDirectLstmWeight(Wr, dirDim, nOut, nOut) ? Wr : materializeInputC(Wr, wrDenseOwned);
    NDArray* bIn = materializeInputC(b, bDenseOwned);
    NDArray* hIIn = materializeInputC(hI, hIDenseOwned);
    NDArray* cIIn = materializeInputC(cI, cIDenseOwned);

    NDArray* hOut = stageOutputC(hP, hDenseOwned);
    NDArray* hLOut = stageOutputC(hL, hLDenseOwned);
    NDArray* cLOut = stageOutputC(cL, cLDenseOwned);

    // reshape dense C-order auxiliary arrays in accordance to mkl allowed formats
    NDArray *bR(nullptr), *hIR(nullptr), *cIR(nullptr), *hLR(nullptr), *cLR(nullptr), *hR(nullptr);

    std::vector<sd::LongType> shapeTwo = {1, dirDim, 4, nOut};
    if (bIn)
      bR = bIn->reshape('c', shapeTwo, false);
    else
      bR = new NDArray('c', shapeTwo, x->dataType(), x->getContext());  // already nullified

    std::vector<sd::LongType> shapeThree = {1, dirDim, bS, nOut};
    if (hIIn) hIR = hIIn->reshape('c', shapeThree, false);
    if (cIIn) cIR = cIIn->reshape('c', shapeThree, false);
    if (hLOut) hLR = hLOut->reshape('c', shapeThree, false);
    if (cLOut) cLR = cLOut->reshape('c', shapeThree, false);
    if (extraDimB1 && hOut != nullptr) {
      std::vector<sd::LongType> shapeH = {sL, 1, 2 * nOut};
      hR = hOut->reshape('c', shapeH, false);
    }

    lstmLayerMKLDNN(xIn, wxIn, wrIn, bR, hIR, cIR, params, hR != nullptr ? hR : hOut, hLR, cLR);

    delete hR;
    delete bR;
    delete hIR;
    delete cIR;
    delete hLR;
    delete cLR;

    if (hDenseOwned != nullptr) {
      hP->assign(hDenseOwned);
      delete hDenseOwned;
    }
    if (hLDenseOwned != nullptr) {
      hL->assign(hLDenseOwned);
      delete hLDenseOwned;
    }
    if (cLDenseOwned != nullptr) {
      cL->assign(cLDenseOwned);
      delete cLDenseOwned;
    }

    delete xDenseOwned;
    delete wxDenseOwned;
    delete wrDenseOwned;
    delete bDenseOwned;
    delete hIDenseOwned;
    delete cIDenseOwned;

    if (dataFormat == 1) {
      delete xP;
      delete hP;
    }

    return sd::Status::OK;
  }
};

kernelspec::VendorPrimitive& oneDnnLstmLayerPrimitive() {
  static OneDnnLstmLayerPrimitive primitive;
  return primitive;
}
#endif  // defined(HAVE_ONEDNN) && HAVE_ONEDNN

SD_LIB_HIDDEN bool tryRunCpuDirectF32LstmB1(
    NDArray* x, NDArray* Wx, NDArray* Wr, NDArray* b, NDArray* hI, NDArray* cI,
    int directionMode, NDArray* h, NDArray* hL, NDArray* cL, int dataFormat) {
  if (x == nullptr || Wx == nullptr || Wr == nullptr || h == nullptr) return false;
  const bool validFormatDir =
      ((dataFormat == 0 || dataFormat == 1) && directionMode >= 0 && directionMode <= 3) ||
      (dataFormat == 3 && directionMode == 4);
  if (!validFormatDir) return false;
  if (x->rankOf() != 3 || x->dataType() != DataType::FLOAT32 || Wx->dataType() != DataType::FLOAT32 ||
      Wr->dataType() != DataType::FLOAT32 || h->dataType() != DataType::FLOAT32) {
    return false;
  }
  const sd::LongType sL = (dataFormat == 1) ? x->sizeAt(1) : x->sizeAt(0);
  const sd::LongType bS = (dataFormat == 1) ? x->sizeAt(0) : x->sizeAt(1);
  const sd::LongType nIn = x->sizeAt(2);
  if (bS != 1 || sL <= 0 || nIn <= 0) return false;
  auto isDenseC = [](NDArray* arr) -> bool {
    return arr != nullptr && !arr->isEmpty() && !arr->hasPaddedBuffer() &&
           arr->dataBuffer() != nullptr && arr->dataBuffer()->primary() != nullptr &&
           (arr->rankOf() <= 1 || arr->ordering() == 'c') &&
           shape::isDenseRowMajor(arr->shapeInfo());
  };
  if (!isDenseC(h) || (hL != nullptr && !isDenseC(hL)) || (cL != nullptr && !isDenseC(cL))) return false;
  NDArray* xOwnedDirect = nullptr;
  NDArray* xDirect = x;
  const bool xDirectTrans2D = !isDenseC(xDirect) && xDirect->rankOf() == 3 && !xDirect->hasPaddedBuffer() &&
                              xDirect->dataBuffer() != nullptr && xDirect->dataBuffer()->primary() != nullptr &&
                              (sL == 1 || xDirect->strideAt(dataFormat == 1 ? 1 : 0) == 1) &&
                              (nIn == 1 || xDirect->strideAt(2) == sL);
  if (!isDenseC(xDirect) && !xDirectTrans2D) {
    std::vector<sd::LongType> xShp(xDirect->shapeOf(), xDirect->shapeOf() + xDirect->rankOf());
    xOwnedDirect = new NDArray('c', xShp, DataType::FLOAT32, xDirect->getContext());
    sd::ops::helpers::writeReshapedElements(xDirect, xOwnedDirect, 'c');
    xDirect = xOwnedDirect;
  }
  const bool diagLstmDirect =
      sd::graph::DspDiagnostics::getInstance().isEnabled(sd::graph::DSP_DIAG_TIMING) &&
      sd::graph::DspDiagnostics::getInstance().getLevel() >= sd::graph::DSP_LEVEL_FULL;
  const bool ran = tryRunDirectF32LstmB1(
      xDirect, Wx, Wr, b, hI, cI, directionMode, h, hL, cL, diagLstmDirect, dataFormat);
  delete xOwnedDirect;
  return ran;
}
}  // namespace platforms
}  // namespace ops
}  // namespace sd
