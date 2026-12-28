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

// The emission-oracle tape and its thread binding (RuntimeOracles.h). Value code only: no oracle is evaluated here.

#include <graph/kernelspec/RuntimeOracles.h>
#include <graph/kernelspec/ValueText.h>
#include <helpers/ContentDigest.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <tuple>

namespace sd {
namespace kernelspec {

namespace {

// eot2: a slot's epilogue record carries clampLowCompare / clampHighCompare (ValueText).
// eot3: native.rowSampleOutputType's query carries the row's iArg defaults and the native call its sample made
// (RuntimeOracleLive.h's NativeSampleCallIdentity); a tape never holds two answers to one question.
// eot4: native.dtypeMask's query names what the mask was derived from (RuntimeOracleLive.h's
// NativeDtypeMaskQuestion), not the asked row's name.
// eot5: an FP8 call of an op with a per-call legalization policy is admitted on the mode op.fp8CallMode answers for
// the native call (Fp8LegalizedCall.h slotFp8CallMode); an eot4 tape never asked it, so its admission is stale.
constexpr const char* kTapeVersion = "eot5";

// Count of threads currently holding a non-null EmissionOracleScope. When zero,
// boundEmissionOracleTape() and recordEmissionOracle() avoid touching thread-local
// storage (__emutls_get_address on Android).
std::atomic<int> g_activeOracleScopeCount{0};

inline uint64_t hashBytesMix(uint64_t h, const char* data, size_t len) {
  constexpr uint64_t kMul = 0x9e3779b97f4a7c15ULL;
  size_t i = 0;
  for (; i + 8u <= len; i += 8u) {
    uint64_t word = 0;
    std::memcpy(&word, data + i, sizeof(word));
    h ^= word;
    h *= kMul;
    h ^= (h >> 29);
  }
  if (i < len) {
    uint64_t tail = 0;
    std::memcpy(&tail, data + i, len - i);
    h ^= tail ^ (static_cast<uint64_t>(len - i) << 56);
    h *= kMul;
  }
  return h;
}

inline uint64_t hashOracleQuery(const std::string& oracle, const std::string& query) {
  uint64_t h = 14695981039346656037ULL ^ (static_cast<uint64_t>(oracle.size()) << 32) ^
               static_cast<uint64_t>(query.size());
  h = hashBytesMix(h, oracle.data(), oracle.size());
  h ^= 0xff51afd7ed558ccdULL;
  h = hashBytesMix(h, query.data(), query.size());
  h ^= (h >> 33);
  h *= 0xff51afd7ed558ccdULL;
  h ^= (h >> 33);
  return h;
}

// Open-addressed O(1) index for the process-wide catalogEmissionOracleTape(),
// guarded by catalogEmissionOracleTape()'s own _mutex inside record().
// Stores a 32-bit hash tag alongside each record index so rehashes avoid
// re-hashing strings and probes reject mismatches without chasing cold string
// buffers. Avoids O(N^2) linear scans without changing EmissionOracleTape's ABI.
struct CatalogOracleHashIndex {
  struct Slot {
    uint32_t hash32 = 0u;
    uint32_t idxPlus1 = 0u;  // 0 = empty, else (recordIdx + 1)
  };
  std::vector<Slot> slots;
  size_t count = 0;

  void rehash(size_t newCap) {
    std::vector<Slot> next(newCap);
    const size_t mask = newCap - 1u;
    for (const Slot& s : slots) {
      if (s.idxPlus1 == 0u) continue;
      size_t pos = static_cast<size_t>(s.hash32) & mask;
      while (next[pos].idxPlus1 != 0u) pos = (pos + 1u) & mask;
      next[pos] = s;
    }
    slots.swap(next);
  }

  // Returns index into records if found, else SIZE_MAX.
  size_t find(const std::vector<EmissionOracleRecord>& records, uint64_t hash, const std::string& oracle,
              const std::string& query) const {
    if (slots.empty()) return static_cast<size_t>(-1);
    const uint32_t h32 = static_cast<uint32_t>(hash);
    const size_t mask = slots.size() - 1u;
    size_t pos = static_cast<size_t>(h32) & mask;
    while (true) {
      const Slot entry = slots[pos];
      if (entry.idxPlus1 == 0u) return static_cast<size_t>(-1);
      if (entry.hash32 == h32) {
        const size_t idx = static_cast<size_t>(entry.idxPlus1 - 1u);
        const EmissionOracleRecord& rec = records[idx];
        if (rec.oracle == oracle && rec.query == query) return idx;
      }
      pos = (pos + 1u) & mask;
    }
  }

  void insert(uint64_t hash, size_t newIdx) {
    if (slots.empty()) {
      slots.resize(8192u);
    } else if ((count + 1u) * 2u > slots.size()) {
      rehash(slots.size() * 2u);
    }
    const uint32_t h32 = static_cast<uint32_t>(hash);
    const size_t mask = slots.size() - 1u;
    size_t pos = static_cast<size_t>(h32) & mask;
    while (slots[pos].idxPlus1 != 0u) pos = (pos + 1u) & mask;
    slots[pos] = Slot{h32, static_cast<uint32_t>(newIdx + 1u)};
    ++count;
  }
};

CatalogOracleHashIndex& catalogOracleIndex() {
  static CatalogOracleHashIndex index;
  return index;
}

struct OracleTapeTls {
  EmissionOracleTape* tape = nullptr;
  std::string oracleScratch;
};

OracleTapeTls& oracleTapeTls() {
  static thread_local OracleTapeTls tls;
  return tls;
}

bool recordLess(const EmissionOracleRecord& a, const EmissionOracleRecord& b) {
  return std::tie(a.oracle, a.query, a.answer) < std::tie(b.oracle, b.query, b.answer);
}

std::string encodeRecords(const std::vector<EmissionOracleRecord>& records) {
  ValueTextWriter out;
  out.integer(static_cast<long long>(records.size()));
  for (const EmissionOracleRecord& record : records) {
    out.text(record.oracle);
    out.text(record.query);
    out.text(record.answer);
  }
  return std::string(kTapeVersion) + " " + out.str();
}

}  // namespace

void EmissionOracleTape::record(const std::string& oracle, const std::string& query, const std::string& answer) {
  const bool isCatalog = (this == &catalogEmissionOracleTape());
  const uint64_t hash = isCatalog ? hashOracleQuery(oracle, query) : 0ULL;
  std::lock_guard<std::mutex> lock(_mutex);
  if (isCatalog) {
    CatalogOracleHashIndex& idx = catalogOracleIndex();
    const size_t existingIdx = idx.find(_records, hash, oracle, query);
    if (existingIdx != static_cast<size_t>(-1)) {
      const EmissionOracleRecord& existing = _records[existingIdx];
      if (existing.answer == answer) return;
      const std::string message = "emission-oracle tape: oracle '" + oracle + "' answered query '" + query +
                                  "' with '" + existing.answer + "', then with '" + answer + "'";
      THROW_EXCEPTION(message.c_str());
    }
    if (_records.empty() && _records.capacity() < 4096u) {
      _records.reserve(4096u);
    }
    const size_t newIdx = _records.size();
    _records.push_back(EmissionOracleRecord{oracle, query, answer});
    idx.insert(hash, newIdx);
    return;
  }
  for (const EmissionOracleRecord& existing : _records) {
    if (existing.oracle != oracle || existing.query != query) continue;
    if (existing.answer == answer) return;
    // One question, two answers: whatever was built from them read two values of one fact, and no artifact, replay or
    // digest could say which one it holds. Either the query does not name everything its answer depends on, or the
    // answer moved while it was being read; both are defects of the oracle's caller, never a state to record.
    const std::string message = "emission-oracle tape: oracle '" + oracle + "' answered query '" + query + "' with '" +
                                existing.answer + "', then with '" + answer + "'";
    THROW_EXCEPTION(message.c_str());
  }
  _records.push_back(EmissionOracleRecord{oracle, query, answer});
}

std::vector<EmissionOracleRecord> EmissionOracleTape::records() const {
  std::lock_guard<std::mutex> lock(_mutex);
  return _records;
}

std::string EmissionOracleTape::encode() const {
  std::lock_guard<std::mutex> lock(_mutex);
  return encodeRecords(_records);
}

bool EmissionOracleTape::decode(const std::string& text, std::vector<EmissionOracleRecord>& records,
                                std::string& why) {
  records.clear();
  ValueTextReader in(text);
  const std::string version = in.token();
  if (!in.failed() && version != kTapeVersion) {
    why = "emission-oracle tape version '" + version + "' is not " + kTapeVersion;
    return false;
  }
  const size_t count = in.count();
  if (!in.failed()) records.reserve(count);
  for (size_t i = 0; i < count && !in.failed(); ++i) {
    EmissionOracleRecord record;
    record.oracle = in.text();
    record.query = in.text();
    record.answer = in.text();
    records.push_back(std::move(record));
  }
  if (in.failed()) {
    why = "emission-oracle tape " + in.why();
    records.clear();
    return false;
  }
  if (!in.atEnd()) {
    why = "emission-oracle tape holds trailing tokens";
    records.clear();
    return false;
  }
  return true;
}

std::string EmissionOracleTape::digest() const {
  std::vector<EmissionOracleRecord> sorted;
  const bool isCatalog = (this == &catalogEmissionOracleTape());
  static std::mutex catalogDigestMutex;
  static size_t cachedCatalogCount = static_cast<size_t>(-1);
  static std::string cachedCatalogDigest;
  {
    std::lock_guard<std::mutex> lock(_mutex);
    if (isCatalog) {
      std::lock_guard<std::mutex> cacheLock(catalogDigestMutex);
      if (cachedCatalogCount == _records.size() && !cachedCatalogDigest.empty()) {
        return cachedCatalogDigest;
      }
    }
    sorted = _records;
  }
  const size_t snapshotCount = sorted.size();
  if (!std::is_sorted(sorted.begin(), sorted.end(), recordLess)) {
    std::sort(sorted.begin(), sorted.end(), recordLess);
  }
  const std::string text = encodeRecords(sorted);
  std::string result = sha256Hex(text.data(), text.size());
  if (isCatalog) {
    std::lock_guard<std::mutex> cacheLock(catalogDigestMutex);
    if (cachedCatalogCount == static_cast<size_t>(-1) || snapshotCount >= cachedCatalogCount) {
      cachedCatalogCount = snapshotCount;
      cachedCatalogDigest = result;
    }
  }
  return result;
}

EmissionOracleScope::EmissionOracleScope(EmissionOracleTape* tape) : _previous(oracleTapeTls().tape) {
  if (tape != nullptr) g_activeOracleScopeCount.fetch_add(1, std::memory_order_release);
  oracleTapeTls().tape = tape;
}

EmissionOracleScope::~EmissionOracleScope() {
  auto& tls = oracleTapeTls();
  if (tls.tape != nullptr) g_activeOracleScopeCount.fetch_sub(1, std::memory_order_acq_rel);
  tls.tape = _previous;
}

EmissionOracleTape* boundEmissionOracleTape() {
  if (g_activeOracleScopeCount.load(std::memory_order_acquire) == 0) return nullptr;
  return oracleTapeTls().tape;
}

void recordEmissionOracle(const char* oracle, const std::string& query, const std::string& answer) {
  if (g_activeOracleScopeCount.load(std::memory_order_acquire) == 0) return;
  auto& tls = oracleTapeTls();
  if (tls.tape != nullptr) {
    tls.oracleScratch.assign(oracle);
    tls.tape->record(tls.oracleScratch, query, answer);
  }
}

EmissionOracleTape& catalogEmissionOracleTape() {
  static EmissionOracleTape tape;
  return tape;
}

}  // namespace kernelspec
}  // namespace sd
