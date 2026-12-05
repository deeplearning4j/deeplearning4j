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

EmissionOracleTape*& threadTape() {
  static thread_local EmissionOracleTape* tape = nullptr;
  return tape;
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
  std::lock_guard<std::mutex> lock(_mutex);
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
  std::sort(sorted.begin(), sorted.end(), recordLess);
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

EmissionOracleScope::EmissionOracleScope(EmissionOracleTape* tape) : _previous(threadTape()) { threadTape() = tape; }

EmissionOracleScope::~EmissionOracleScope() { threadTape() = _previous; }

EmissionOracleTape* boundEmissionOracleTape() { return threadTape(); }

void recordEmissionOracle(const char* oracle, const std::string& query, const std::string& answer) {
  EmissionOracleTape* tape = threadTape();
  if (tape != nullptr) tape->record(oracle, query, answer);
}

EmissionOracleTape& catalogEmissionOracleTape() {
  static EmissionOracleTape tape;
  return tape;
}

}  // namespace kernelspec
}  // namespace sd
