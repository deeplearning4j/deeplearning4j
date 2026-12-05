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

#include <graph/dispatch/OpCoverageLedger.h>

// Shared identity/dtype key construction (ADR-0151 section 3): the one place
// this file calls into for "what does the census call this cell", so a
// recorded key can never drift from the census's own enumeration.
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/kernelspec/LegacyIdentityKeys.h>
#include <graph/LegacyOpTypeCodes.h>
// buildInfoFingerprint() is the SAME authority OpBackendCoverageCensusTest.java stamps onto
// every census (via NativeOps.buildInfoFingerprint() -> this same function through JNI): the
// one place a build identity is computed, never a second independent fingerprint. Every drained
// ledger cell is stamped with it below so op_coverage.py can refuse to merge a ledger whose
// build disagrees with the census it would otherwise be joined against (ADR-0151 section 3).
#include <build_info.h>

#include <ops/declarable/DeclarableOp.h>
#include <ops/declarable/LegacyOp.h>
#include <ops/declarable/LegacyBroadcastBoolOp.h>
#include <ops/declarable/LegacyBroadcastOp.h>
#include <ops/declarable/LegacyIndexReduceOp.h>
#include <ops/declarable/LegacyPairwiseTransformBoolOp.h>
#include <ops/declarable/LegacyPairwiseTransformOp.h>
#include <ops/declarable/LegacyRandomOp.h>
#include <ops/declarable/LegacyReduce3Op.h>
#include <ops/declarable/LegacyReduceBoolOp.h>
#include <ops/declarable/LegacyReduceFloatOp.h>
#include <ops/declarable/LegacyReduceLongOp.h>
#include <ops/declarable/LegacyReduceSameOp.h>
#include <ops/declarable/LegacyScalarBoolOp.h>
#include <ops/declarable/LegacyScalarOp.h>
#include <ops/declarable/LegacyStatsOp.h>
#include <ops/declarable/LegacyTransformAnyOp.h>
#include <ops/declarable/LegacyTransformBoolOp.h>
#include <ops/declarable/LegacyTransformFloatOp.h>
#include <ops/declarable/LegacyTransformSameOp.h>
#include <ops/declarable/LegacyTransformStrictOp.h>

#include <atomic>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace sd {
namespace coverage {

const char* const kModeEmit = "EMIT";
const char* const kModeSupply = "SUPPLY";
const char* const kModeNative = "NATIVE";
const char* const kNativeLane = "native";

namespace {

std::atomic<bool> g_ledgerEnabled{false};
std::mutex g_ledgerMutex;

struct LedgerCell {
  std::string lane;
  std::string identity;
  std::string dtype;
  std::string mode;
  long long executed = 0;
  long long failed = 0;
  std::string failure;
};

// Keyed by the joined (lane, identity, dtype, mode) tuple -- the exact cell
// identity op_coverage.py joins a ledger record against a census cell with.
std::unordered_map<std::string, LedgerCell>& ledgerTable() {
  static std::unordered_map<std::string, LedgerCell> table;
  return table;
}

std::string joinKey(const std::string& lane, const std::string& identity, const std::string& dtype,
                     const std::string& mode) {
  // 0x1f (unit separator) never appears in a lane/identity/dtype/mode string.
  return lane + '\x1f' + identity + '\x1f' + dtype + '\x1f' + mode;
}

void recordCellLocked(const std::string& lane, const std::string& identity, const std::string& dtype,
                       const std::string& mode, bool failed, const char* failureMessage) {
  std::lock_guard<std::mutex> lock(g_ledgerMutex);
  LedgerCell& cell = ledgerTable()[joinKey(lane, identity, dtype, mode)];
  if (cell.lane.empty()) {
    cell.lane = lane;
    cell.identity = identity;
    cell.dtype = dtype;
    cell.mode = mode;
  }
  if (failed) {
    cell.failed++;
    cell.failure = (failureMessage != nullptr && failureMessage[0] != '\0') ? failureMessage
                                                                             : "unknown failure";
  } else {
    cell.executed++;
  }
}

std::string jsonEscape(const std::string& text) {
  std::string out;
  out.reserve(text.size() + 2);
  out += '"';
  for (unsigned char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  out += '"';
  return out;
}

// Which LegacyOp family wraps `op`, by concrete C++ type -- the DSP wire
// protocol's LegacyOpTypeCode has no runtime storage on the base LegacyOp
// class itself (only Vulkan's eager executor needs the family at that level;
// everywhere else it is implicit in which LegacyXxxOp subclass was
// constructed). Three families share one C++ class with their "non-INT"
// sibling (Broadcast/BroadcastInt, PairwiseTransform/PairwiseInt,
// Scalar/ScalarInt): `altCode` carries the alternate family so the caller can
// disambiguate by which (family, opNum) pair the census actually enumerates.
int legacyFamilyCodeFor(sd::ops::DeclarableOp* op, int* altCode) {
  using namespace sd::ops;
  using namespace sd::graph;
  *altCode = LEGACY_NOT_SET;
  if (dynamic_cast<LegacyTransformSameOp*>(op)) return LEGACY_TRANSFORM_SAME;
  if (dynamic_cast<LegacyTransformStrictOp*>(op)) return LEGACY_TRANSFORM_STRICT;
  if (dynamic_cast<LegacyTransformFloatOp*>(op)) return LEGACY_TRANSFORM_FLOAT;
  if (dynamic_cast<LegacyTransformBoolOp*>(op)) return LEGACY_TRANSFORM_BOOL;
  if (dynamic_cast<LegacyTransformAnyOp*>(op)) return LEGACY_TRANSFORM_ANY;
  if (dynamic_cast<LegacyScalarBoolOp*>(op)) return LEGACY_SCALAR_BOOL;
  if (dynamic_cast<LegacyScalarOp*>(op)) {
    *altCode = LEGACY_SCALAR_INT;
    return LEGACY_SCALAR;
  }
  if (dynamic_cast<LegacyPairwiseTransformBoolOp*>(op)) return LEGACY_PAIRWISE_BOOL;
  if (dynamic_cast<LegacyPairwiseTransformOp*>(op)) {
    *altCode = LEGACY_PAIRWISE_INT;
    return LEGACY_PAIRWISE_TRANSFORM;
  }
  if (dynamic_cast<LegacyBroadcastBoolOp*>(op)) return LEGACY_BROADCAST_BOOL;
  if (dynamic_cast<LegacyBroadcastOp*>(op)) {
    *altCode = LEGACY_BROADCAST_INT;
    return LEGACY_BROADCAST;
  }
  if (dynamic_cast<LegacyReduceSameOp*>(op)) return LEGACY_REDUCE_SAME;
  if (dynamic_cast<LegacyReduceFloatOp*>(op)) return LEGACY_REDUCE_FLOAT;
  if (dynamic_cast<LegacyReduceBoolOp*>(op)) return LEGACY_REDUCE_BOOL;
  if (dynamic_cast<LegacyReduceLongOp*>(op)) return LEGACY_REDUCE_LONG;
  if (dynamic_cast<LegacyReduce3Op*>(op)) return LEGACY_REDUCE3;
  if (dynamic_cast<LegacyIndexReduceOp*>(op)) return LEGACY_INDEX_REDUCE;
  if (dynamic_cast<LegacyStatsOp*>(op)) return LEGACY_STATS;
  if (dynamic_cast<LegacyRandomOp*>(op)) return LEGACY_RANDOM;
  return LEGACY_NOT_SET;
}

// Shared by recordOpExecution() (family resolved via dynamic_cast + opNum())
// and recordLegacyOpExecution() (family handed in directly by the caller):
// looks a (familyCode, opNum) pair up in the one census-sourced index, trying
// `altCode` (if not LEGACY_NOT_SET) when the primary code misses, so a legacy
// family that shares one C++ class with its "_INT" sibling still resolves.
// Empty string means the census enumerates no identity for this pair.
std::string legacyIdentityFor(int familyCode, int altCode, int opNum) {
  const auto& index = sd::kernelspec::nativeCoverageLegacyKeyIndex();
  auto found = index.find(std::make_pair(familyCode, opNum));
  if (found == index.end() && altCode != sd::graph::LEGACY_NOT_SET) {
    found = index.find(std::make_pair(altCode, opNum));
  }
  return found == index.end() ? std::string() : found->second;
}

}  // namespace

bool ledgerEnabled() { return g_ledgerEnabled.load(std::memory_order_relaxed); }

void setLedgerEnabled(bool enabled) {
  // A keyed row's record names its (input, output) pair (nativeCoverageCellKey). Whether a row is keyed
  // is asked of native's shape function, so it is resolved for every row now, before any execution is
  // recorded: never inside an op execution (a DSP slot under CUDA graph capture among them).
  if (enabled) sd::kernelspec::nativeCoverageWarmKeyedRows();
  g_ledgerEnabled.store(enabled, std::memory_order_relaxed);
}

void clearLedger() {
  std::lock_guard<std::mutex> lock(g_ledgerMutex);
  ledgerTable().clear();
}

void recordOpExecution(sd::ops::DeclarableOp* op, sd::DataType probeDtype, sd::DataType outputDtype, bool failed,
                        const char* failureMessage) {
  if (!ledgerEnabled() || op == nullptr) return;

  std::string identity;
  // The row the census keys this identity's cells over (nativeCoverageIdentities: the descriptor-hash
  // row of a declarable). A LegacyOp's descriptor is the shared "LegacyOp" one, so it names no row of
  // its own; the census refuses a legacy identity whose row is keyed (identityCoverageKeys), so its
  // plain key is the census's key.
  const sd::kernelspec::KernelSpec* row = nullptr;
  if (auto* legacy = dynamic_cast<sd::ops::LegacyOp*>(op)) {
    int altCode = sd::graph::LEGACY_NOT_SET;
    const int code = legacyFamilyCodeFor(op, &altCode);
    // Not a recognized LegacyOp family subclass: the census enumerates legacy
    // identities by (family, opNum), and there is no family to key this by.
    if (code == sd::graph::LEGACY_NOT_SET) return;
    // The census enumerates no identity for this (family, opNum): do not
    // invent an UNLISTED cell the census was never asked about.
    identity = legacyIdentityFor(code, altCode, legacy->opNum());
    if (identity.empty()) return;
  } else {
    const std::string* name = op->getOpName();
    if (name == nullptr || name->empty()) return;
    identity = sd::kernelspec::nativeCoverageDeclarableKey(*name);
    if (op->getOpDescriptor() != nullptr)
      row = sd::kernelspec::KernelSpecRegistry::getInstance().find(op->getOpDescriptor()->getHash());
  }

  const std::string dtype = sd::kernelspec::nativeCoverageCellKey(row, probeDtype, outputDtype);
  recordCellLocked(kNativeLane, identity, dtype, kModeNative, failed, failureMessage);
}

void recordLegacyOpExecution(int familyCode, int opNum, int dtypeValue, bool failed,
                              const char* failureMessage) {
  if (!ledgerEnabled()) return;
  // Vulkan's eager-execution-only families (LEGACY_BROADCAST_INT/PAIRWISE_INT/
  // SCALAR_INT) are negative and never handed in from the Java Op.Type bridge
  // (Java only resolves the non-negative wire codes); legacyIdentityFor still
  // tries altCode == LEGACY_NOT_SET harmlessly in that case.
  const std::string identity = legacyIdentityFor(familyCode, sd::graph::LEGACY_NOT_SET, opNum);
  if (identity.empty()) return;
  const std::string dtype = sd::kernelspec::nativeCoverageDtypeName(static_cast<sd::DataType>(dtypeValue));
  recordCellLocked(kNativeLane, identity, dtype, kModeNative, failed, failureMessage);
}

bool legacyOpTimingIdentity(sd::ops::DeclarableOp* op, int blockOpNum, const std::string*& label,
                            sd::LongType& hash) {
  auto* legacy = dynamic_cast<sd::ops::LegacyOp*>(op);
  if (legacy == nullptr) return false;
  int altCode = sd::graph::LEGACY_NOT_SET;
  const int code = legacyFamilyCodeFor(op, &altCode);
  // Not a recognized LegacyOp family subclass: there is no family to name the op by.
  if (code == sd::graph::LEGACY_NOT_SET) return false;
  // The number the wrapper's own body runs (every validateAndExecute reads `block.opNum() < 0 ? _opNum :
  // block.opNum()`): a graph node's wrapper may carry its number only in the Context.
  const int opNum = blockOpNum < 0 ? legacy->opNum() : blockOpNum;
  // legacyIdentityFor's rule: the wrapper's own family first, the "_INT" sibling that shares its class when the
  // census enumerates no such opNum in the primary family.
  int family = code;
  const std::string* found = sd::kernelspec::nativeCoverageLegacyLabelFor(family, opNum);
  if (found == nullptr && altCode != sd::graph::LEGACY_NOT_SET) {
    family = altCode;
    found = sd::kernelspec::nativeCoverageLegacyLabelFor(family, opNum);
  }
  // The census enumerates no identity for this (family, opNum): keep the descriptor's own name and hash rather
  // than invent a row the census was never asked about.
  if (found == nullptr) return false;
  label = found;
  hash = static_cast<sd::LongType>(sd::graph::legacyOpIdentityHash(family, opNum));
  return true;
}

void recordLaneCell(const char* lane, const char* identity, const char* dtype, const char* mode,
                     bool failed, const char* failureMessage) {
  if (!ledgerEnabled()) return;
  if (lane == nullptr || lane[0] == '\0' || identity == nullptr || identity[0] == '\0' ||
      dtype == nullptr || dtype[0] == '\0' || mode == nullptr || mode[0] == '\0') {
    return;
  }
  recordCellLocked(lane, identity, dtype, mode, failed, failureMessage);
}

const char* drainLedgerJson() {
  static thread_local std::string result;
  // buildInfoFingerprint() is lazily cached (static std::string) by build_info.cpp and never
  // changes for the lifetime of this process, so one call covers the whole drain.
  const std::string fingerprint = buildInfoFingerprint();
  std::unordered_map<std::string, LedgerCell> drained;
  {
    std::lock_guard<std::mutex> lock(g_ledgerMutex);
    drained.swap(ledgerTable());
  }
  std::ostringstream out;
  out << '[';
  bool first = true;
  for (const auto& entry : drained) {
    const LedgerCell& cell = entry.second;
    if (cell.executed + cell.failed <= 0) continue;  // defensive; never built this way
    if (!first) out << ',';
    first = false;
    out << "{\"lane\":" << jsonEscape(cell.lane) << ",\"identity\":" << jsonEscape(cell.identity)
        << ",\"dtype\":" << jsonEscape(cell.dtype) << ",\"mode\":" << jsonEscape(cell.mode)
        << ",\"executed\":" << cell.executed << ",\"failed\":" << cell.failed
        << ",\"failure\":" << jsonEscape(cell.failure)
        // Same field name/value op_coverage.py's load_census() already reads off the census
        // ("buildFingerprint"); op_coverage.py's load_ledger() treats a ledger cell missing
        // this field as pre-fingerprint/legacy evidence (UNSTAMPED_LEDGER), and a cell whose
        // value disagrees with its artifact's census as cross-build evidence (STALE_LEDGER) --
        // in both cases excluded from merge rather than silently joined or silently dropped.
        << ",\"buildFingerprint\":" << jsonEscape(fingerprint) << '}';
  }
  out << ']';
  result = out.str();
  return result.c_str();
}

}  // namespace coverage
}  // namespace sd
