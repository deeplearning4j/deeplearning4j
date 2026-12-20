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
#include <graph/DspDiagnostics.h>
#include <graph/FrozenConstantBufferRegistry.h>
#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/DenseRecurrenceRegionMapping.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/OneDnnNumerics.h>
#include <graph/kernelspec/RecurrentLayerContract.h>
#include <ops/declarable/OpRegistrator.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

#include "mkldnnUtils.h"
#include "onednnDenseRecurrencePrimitives.h"

using namespace dnnl;

namespace sd {
namespace ops {
namespace platforms {

using kernelspec::ResolvedProgramCall;
using kernelspec::VendorPrimitive;

namespace {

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

  dnnl::memory& getOrPack(const void* weightPtr, const DataBuffer* weightBuf, const dnnl::memory::desc& userDesc,
                          const dnnl::memory::desc& targetDesc, size_t userBytes, const dnnl::engine& engine,
                          const dnnl::stream& stream, dnnl::memory& userMem, const dnnl::reorder& wReorder) {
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

static bool lstmBufferAliasesInputs(NDArray* out, NDArray* x, NDArray* Wx, NDArray* Wr, NDArray* b, NDArray* hI,
                                    NDArray* cI) {
  if (out == nullptr) return false;
  const DataBuffer* db = out->dataBuffer();
  if (db == nullptr) return false;
  return (x != nullptr && x->dataBuffer() == db) || (Wx != nullptr && Wx->dataBuffer() == db) ||
         (Wr != nullptr && Wr->dataBuffer() == db) || (b != nullptr && b->dataBuffer() == db) ||
         (hI != nullptr && hI->dataBuffer() == db) || (cI != nullptr && cI->dataBuffer() == db);
}

}  // namespace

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
    if (dataFormat >= 2) return "oneDNN LSTM only supports TNC and NTC data formats";
    const int directionMode = static_cast<int>(region.direction);
    if (directionMode >= 4) return "oneDNN LSTM doesn't support the bidirectional-extra-output-dimension mode";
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
    const sd::LongType sL = x->sizeAt(dataFormat);
    const sd::LongType bS = dataFormat == 0 ? x->sizeAt(1) : x->sizeAt(0);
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

    std::vector<double> params = {static_cast<double>(dataFormat), static_cast<double>(directionMode),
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
      owned->assign(src);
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
    NDArray *bR(nullptr), *hIR(nullptr), *cIR(nullptr), *hLR(nullptr), *cLR(nullptr);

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

    lstmLayerMKLDNN(xIn, wxIn, wrIn, bR, hIR, cIR, params, hOut, hLR, cLR);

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

}  // namespace platforms
}  // namespace ops
}  // namespace sd
