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

#include <graph/kernelspec/KernelTuningRegistry.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <iomanip>
#include <mutex>
#include <sstream>

namespace sd {
namespace kernelspec {

namespace {

std::atomic<bool> gHasActiveTunings{false};
std::atomic<uint64_t> gTuningsGeneration{0};

struct TuningState {
  std::mutex mutex;
  std::vector<KernelTuningRule> rules;
  std::string digest;
};

TuningState& tuningState() {
  static TuningState state;
  return state;
}

std::string toLowerAscii(const std::string& s) {
  std::string out = s;
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

std::string canonicalDtypeToken(const std::string& raw) {
  const std::string l = toLowerAscii(raw);
  if (l == "f32" || l == "float" || l == "float32") return "f32";
  if (l == "f64" || l == "double" || l == "float64") return "f64";
  if (l == "f16" || l == "half" || l == "float16") return "f16";
  if (l == "bf16" || l == "bfloat16") return "bf16";
  if (l == "f8" || l == "float8" || l == "float8_e4m3fn") return "f8";
  if (l == "f8_e5m2" || l == "float8_e5m2") return "f8_e5m2";
  if (l == "i8" || l == "int8" || l == "byte") return "i8";
  if (l == "u8" || l == "uint8" || l == "ubyte") return "u8";
  if (l == "i16" || l == "int16" || l == "short") return "i16";
  if (l == "u16" || l == "uint16") return "u16";
  if (l == "i32" || l == "int32" || l == "int") return "i32";
  if (l == "u32" || l == "uint32") return "u32";
  if (l == "i64" || l == "int64" || l == "long") return "i64";
  if (l == "u64" || l == "uint64") return "u64";
  if (l == "bool" || l == "boolean") return "bool";
  return l;
}

std::string canonicalBackendToken(const std::string& raw) {
  const std::string l = toLowerAscii(raw);
  if (l.empty() || l == "*" || l == "any") return "*";
  if (l == "nd4j-native" || l == "native_cpu" || l == "host") return "cpu";
  if (l == "nd4j-cuda" || l == "nd4j-cuda-12.9" || l == "gpu") return "cuda";
  if (l == "nd4j-vulkan" || l == "spirv") return "vulkan";
  if (l == "nvrtc_jit") return "nvrtc";
  if (l == "ptx_jit") return "ptx";
  if (l == "onednn_graph") return "onednn";
  if (l == "level_zero") return "levelzero";
  return l;
}

bool isPowerOfTwoPositive(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

// Case-insensitive glob matcher supporting '*' and '?'.
bool globMatchInsensitive(const std::string& pattern, const std::string& text) {
  if (pattern.empty() || pattern == "*") return true;
  const std::string p = toLowerAscii(pattern);
  const std::string t = toLowerAscii(text);
  size_t pi = 0;
  size_t ti = 0;
  size_t starIdx = std::string::npos;
  size_t matchIdx = 0;
  while (ti < t.size()) {
    if (pi < p.size() && (p[pi] == '?' || p[pi] == t[ti])) {
      ++pi;
      ++ti;
    } else if (pi < p.size() && p[pi] == '*') {
      starIdx = pi++;
      matchIdx = ti;
    } else if (starIdx != std::string::npos) {
      pi = starIdx + 1;
      ti = ++matchIdx;
    } else {
      return false;
    }
  }
  while (pi < p.size() && p[pi] == '*') ++pi;
  return pi == p.size();
}

bool backendMatches(const std::string& ruleBackend, const std::string& queryBackend) {
  const std::string rb = canonicalBackendToken(ruleBackend);
  if (rb == "*") return true;
  const std::string qb = canonicalBackendToken(queryBackend);
  if (qb == "*") return true;
  if (rb == qb) return true;
  // A broad backend rule ("cuda" or "cpu") also matches its specific lanes ("triton"/"nvrtc"/"ptx" or "openvino"/"onednn").
  if (rb == "cuda" && (qb == "triton" || qb == "nvrtc" || qb == "ptx")) return true;
  if (rb == "cpu" && (qb == "openvino" || qb == "onednn" || qb == "mlx" || qb == "triton_cpu" || qb == "mlir_cpu"))
    return true;
  return false;
}

bool rangeMatches(int64_t minVal, int64_t maxVal, int64_t actual) {
  if (minVal < 0 && maxVal < 0) return true;
  if (actual < 0) return false;
  if (minVal >= 0 && actual < minVal) return false;
  if (maxVal >= 0 && actual > maxVal) return false;
  return true;
}

std::string stripHexPrefix(const std::string& raw) {
  std::string s = toLowerAscii(raw);
  if (s.size() > 2 && s[0] == '0' && s[1] == 'x') {
    s = s.substr(2);
  }
  while (s.size() > 1 && s[0] == '0') s.erase(s.begin());
  return s;
}

std::vector<std::string> splitColon(const std::string& s) {
  std::vector<std::string> parts;
  size_t start = 0;
  while (start <= s.size()) {
    size_t pos = s.find(':', start);
    if (pos == std::string::npos) {
      parts.push_back(s.substr(start));
      break;
    }
    parts.push_back(s.substr(start, pos - start));
    start = pos + 1;
  }
  return parts;
}

bool parseSmNumber(const std::string& token, int* outSm) {
  const std::string l = toLowerAscii(token);
  size_t pos = l.find("sm_");
  if (pos == std::string::npos) return false;
  pos += 3;
  if (pos >= l.size() || !std::isdigit(static_cast<unsigned char>(l[pos]))) return false;
  int val = 0;
  while (pos < l.size() && std::isdigit(static_cast<unsigned char>(l[pos]))) {
    val = val * 10 + (l[pos] - '0');
    ++pos;
  }
  *outSm = val;
  return val > 0;
}

bool vendorIdMatches(const std::string& ruleVendor, const std::string& queryDeviceId,
                     const std::string& queryDeviceName) {
  if (ruleVendor.empty() || ruleVendor == "*") return true;
  const std::string rv = toLowerAscii(ruleVendor);
  const std::string rvNorm = stripHexPrefix(rv);
  if (!queryDeviceId.empty()) {
    const auto parts = splitColon(toLowerAscii(queryDeviceId));
    // Structured Vulkan deviceId: "vulkan:<vendor>:<device>:<driver>"
    if (parts.size() >= 2 && (parts[0] == "vulkan" || parts[0] == "levelzero" || parts[0] == "opencl")) {
      if (stripHexPrefix(parts[1]) == rvNorm || globMatchInsensitive(rv, parts[1])) return true;
    }
    if (globMatchInsensitive("*" + rv + "*", queryDeviceId)) return true;
  }
  if (!queryDeviceName.empty() && globMatchInsensitive("*" + rv + "*", queryDeviceName)) return true;
  return false;
}

bool structuredDeviceIdMatches(const std::string& ruleDeviceId, const std::string& queryDeviceId) {
  if (ruleDeviceId.empty() || ruleDeviceId == "*") return true;
  if (queryDeviceId.empty()) return false;
  if (globMatchInsensitive(ruleDeviceId, queryDeviceId)) return true;
  const auto parts = splitColon(toLowerAscii(queryDeviceId));
  if (parts.size() >= 3 && (parts[0] == "vulkan" || parts[0] == "levelzero" || parts[0] == "opencl")) {
    const std::string rdNorm = stripHexPrefix(ruleDeviceId);
    if (stripHexPrefix(parts[2]) == rdNorm || globMatchInsensitive(ruleDeviceId, parts[2])) return true;
  }
  return false;
}

bool computeCapMatches(const std::string& ruleCap, const std::string& queryDeviceId) {
  if (ruleCap.empty() || ruleCap == "*") return true;
  int actualSm = 0;
  if (!parseSmNumber(queryDeviceId, &actualSm)) return false;
  const std::string rc = toLowerAscii(ruleCap);
  const size_t dash = rc.find('-');
  if (dash != std::string::npos) {
    int lo = 0, hi = 0;
    if (!parseSmNumber(rc.substr(0, dash), &lo) || !parseSmNumber(rc.substr(dash + 1), &hi)) return false;
    return actualSm >= lo && actualSm <= hi;
  }
  int targetSm = 0;
  if (!parseSmNumber(rc, &targetSm)) return false;
  if (!rc.empty() && rc.back() == '+') return actualSm >= targetSm;
  return actualSm == targetSm;
}

bool ruleMatches(const KernelTuningRule& rule, const KernelTuningQuery& q, int* specificityOut) {
  const auto& m = rule.match;
  if (!backendMatches(m.backend, q.backend)) return false;
  if (!m.devicePattern.empty() && m.devicePattern != "*") {
    const bool nameHit = !q.deviceName.empty() && globMatchInsensitive(m.devicePattern, q.deviceName);
    const bool idHit = !q.deviceId.empty() && globMatchInsensitive(m.devicePattern, q.deviceId);
    if (!nameHit && !idHit) return false;
  }
  if (!vendorIdMatches(m.vendorId, q.deviceId, q.deviceName)) return false;
  if (!structuredDeviceIdMatches(m.deviceId, q.deviceId)) return false;
  if (!computeCapMatches(m.computeCap, q.deviceId)) return false;
  if (m.minSubgroupSize > 0 && (q.subgroupSize <= 0 || q.subgroupSize < m.minSubgroupSize)) return false;
  if (m.maxSubgroupSize > 0 && (q.subgroupSize <= 0 || q.subgroupSize > m.maxSubgroupSize)) return false;
  if (!m.op.empty() && m.op != "*") {
    if (toLowerAscii(m.op) != toLowerAscii(q.opName)) return false;
  }
  if (!m.category.empty() && m.category != "*") {
    if (toLowerAscii(m.category) != toLowerAscii(q.category)) return false;
  }
  if (!m.dtypes.empty()) {
    const std::string qd = canonicalDtypeToken(q.dtype);
    bool hit = false;
    for (const auto& dt : m.dtypes) {
      if (canonicalDtypeToken(dt) == qd) {
        hit = true;
        break;
      }
    }
    if (!hit) return false;
  }
  if (!m.quantFormat.empty() && m.quantFormat != "*") {
    if (toLowerAscii(m.quantFormat) != toLowerAscii(q.quantFormat)) return false;
  }
  if (!rangeMatches(m.minNumel, m.maxNumel, q.numel)) return false;
  if (!rangeMatches(m.minRows, m.maxRows, q.rows)) return false;
  if (!rangeMatches(m.minCols, m.maxCols, q.cols)) return false;

  int spec = rule.priority * 1000;
  if (!m.op.empty() && m.op != "*") spec += 200;
  if (!m.category.empty() && m.category != "*") spec += 40;
  if (!m.devicePattern.empty() && m.devicePattern != "*") {
    const bool hasWildcard = m.devicePattern.find('*') != std::string::npos || m.devicePattern.find('?') != std::string::npos;
    spec += hasWildcard ? 50 : 100;
  }
  if (!m.vendorId.empty() && m.vendorId != "*") spec += 60;
  if (!m.deviceId.empty() && m.deviceId != "*") spec += 120;
  if (!m.computeCap.empty() && m.computeCap != "*") spec += 90;
  if (m.minSubgroupSize > 0 || m.maxSubgroupSize > 0) spec += 45;
  const std::string rb = canonicalBackendToken(m.backend);
  if (rb != "*") {
    spec += (rb == canonicalBackendToken(q.backend)) ? 30 : 15;
  }
  if (!m.dtypes.empty()) spec += 16;
  if (!m.quantFormat.empty() && m.quantFormat != "*") spec += 24;
  if (m.minNumel >= 0 || m.maxNumel >= 0) spec += 8;
  if (m.minRows >= 0 || m.maxRows >= 0) spec += 8;
  if (m.minCols >= 0 || m.maxCols >= 0) spec += 8;
  *specificityOut = spec;
  return true;
}

void mergeConfig(KernelTuningConfig& dst, const KernelTuningConfig& src) {
  if (!src.lanes.empty()) dst.lanes = src.lanes;
  if (src.preferredWorkgroupSize > 0) dst.preferredWorkgroupSize = src.preferredWorkgroupSize;
  if (src.maxWorkgroupSize > 0) dst.maxWorkgroupSize = src.maxWorkgroupSize;
  if (src.positionsPerProgram > 0) dst.positionsPerProgram = src.positionsPerProgram;
  if (src.minTileAxis > 0) dst.minTileAxis = src.minTileAxis;
  if (src.tileM > 0) dst.tileM = src.tileM;
  if (src.tileN > 0) dst.tileN = src.tileN;
  if (src.tileK > 0) dst.tileK = src.tileK;
  if (src.numWarps > 0) dst.numWarps = src.numWarps;
  if (src.numStages > 0) dst.numStages = src.numStages;
  if (src.splitK > 0) dst.splitK = src.splitK;
  if (!src.launchDimsKey.empty()) dst.launchDimsKey = src.launchDimsKey;
  if (src.launchX > 0) dst.launchX = src.launchX;
  if (src.launchY > 0) dst.launchY = src.launchY;
  if (src.launchZ > 0) dst.launchZ = src.launchZ;
  if (src.maxFusedOps > 0) dst.maxFusedOps = src.maxFusedOps;
  if (src.maxFusedExprWeight > 0) dst.maxFusedExprWeight = src.maxFusedExprWeight;
  if (src.vecWidth > 0) dst.vecWidth = src.vecWidth;
  if (src.subgroupPerRow >= 0) dst.subgroupPerRow = src.subgroupPerRow;
  if (src.tiledGemmMinTiles >= 0) dst.tiledGemmMinTiles = src.tiledGemmMinTiles;
  if (src.convTileTier >= 0) dst.convTileTier = src.convTileTier;
  if (src.convWPack >= 0) dst.convWPack = src.convWPack;
  if (src.reduceThreads > 0) dst.reduceThreads = src.reduceThreads;
  if (src.reduceMaxBlocks > 0) dst.reduceMaxBlocks = src.reduceMaxBlocks;
  if (src.scanThreads > 0) dst.scanThreads = src.scanThreads;
  if (src.scanSharedBytesBudget > 0) dst.scanSharedBytesBudget = src.scanSharedBytesBudget;
  if (src.allowGraphCapture >= 0) dst.allowGraphCapture = src.allowGraphCapture;
  if (src.forceComputePrecision > 0) dst.forceComputePrecision = src.forceComputePrecision;
  if (src.workspaceBudgetBytes > 0) dst.workspaceBudgetBytes = src.workspaceBudgetBytes;
  if (!src.deviceProfileOverride.empty()) dst.deviceProfileOverride = src.deviceProfileOverride;
}

uint64_t fnv1a64(const std::string& data) {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : data) {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

std::string computeDigestLocked(const std::vector<KernelTuningRule>& rules) {
  if (rules.empty()) return "";
  std::ostringstream os;
  for (const auto& r : rules) {
    os << r.bundleId << '|' << r.id << '|' << r.priority << '|'
       << r.match.backend << '|' << r.match.devicePattern << '|'
       << r.match.vendorId << '|' << r.match.deviceId << '|' << r.match.computeCap << '|'
       << r.match.minSubgroupSize << ':' << r.match.maxSubgroupSize << '|'
       << r.match.op << '|' << r.match.category << '|' << r.match.quantFormat << '|'
       << r.match.minNumel << ':' << r.match.maxNumel << '|'
       << r.match.minRows << ':' << r.match.maxRows << '|'
       << r.match.minCols << ':' << r.match.maxCols << '|';
    for (const auto& dt : r.match.dtypes) os << dt << ',';
    os << '|';
    for (const auto& ln : r.config.lanes) os << ln << ',';
    os << '|' << r.config.preferredWorkgroupSize << ',' << r.config.maxWorkgroupSize << ','
       << r.config.positionsPerProgram << ',' << r.config.minTileAxis << ','
       << r.config.tileM << ',' << r.config.tileN << ',' << r.config.tileK << ','
       << r.config.numWarps << ',' << r.config.numStages << ',' << r.config.splitK << ','
       << r.config.launchDimsKey << ':' << r.config.launchX << ',' << r.config.launchY << ',' << r.config.launchZ << ','
       << r.config.maxFusedOps << ',' << r.config.maxFusedExprWeight << ',' << r.config.vecWidth << ','
       << r.config.subgroupPerRow << ',' << r.config.tiledGemmMinTiles << ','
       << r.config.convTileTier << ',' << r.config.convWPack << ','
       << r.config.reduceThreads << ',' << r.config.reduceMaxBlocks << ','
       << r.config.scanThreads << ',' << r.config.scanSharedBytesBudget << ','
       << r.config.allowGraphCapture << ',' << r.config.forceComputePrecision << ','
       << r.config.workspaceBudgetBytes << ','
       << r.config.deviceProfileOverride << '\n';
  }
  std::ostringstream hex;
  hex << std::hex << std::setw(16) << std::setfill('0') << fnv1a64(os.str());
  return hex.str();
}

}  // namespace

bool hasActiveKernelTunings() noexcept { return gHasActiveTunings.load(std::memory_order_acquire); }

uint64_t kernelTuningsGeneration() noexcept { return gTuningsGeneration.load(std::memory_order_acquire); }

std::string kernelTuningsDigest() {
  if (!hasActiveKernelTunings()) return "";
  auto& st = tuningState();
  std::lock_guard<std::mutex> lock(st.mutex);
  return st.digest;
}

std::string describeKernelTunings() {
  auto& st = tuningState();
  std::lock_guard<std::mutex> lock(st.mutex);
  if (st.rules.empty()) return "tunings=0";
  std::ostringstream os;
  os << "tunings=" << st.rules.size() << " digest=" << st.digest << " [";
  for (size_t i = 0; i < st.rules.size(); ++i) {
    if (i > 0) os << "; ";
    const auto& r = st.rules[i];
    os << r.id << "(bundle=" << r.bundleId
       << ", backend=" << (r.match.backend.empty() ? "*" : r.match.backend)
       << ", op=" << (r.match.op.empty() ? "*" : r.match.op);
    if (!r.config.lanes.empty()) {
      os << ", lanes=";
      for (size_t j = 0; j < r.config.lanes.size(); ++j) {
        if (j > 0) os << ',';
        os << r.config.lanes[j];
      }
    }
    if (r.config.preferredWorkgroupSize > 0) os << ", wg=" << r.config.preferredWorkgroupSize;
    if (r.config.positionsPerProgram > 0) os << ", ppp=" << r.config.positionsPerProgram;
    if (r.config.numWarps > 0) os << ", warps=" << r.config.numWarps;
    if (r.config.numStages > 0) os << ", stages=" << r.config.numStages;
    if (r.config.maxFusedOps > 0) os << ", maxFusedOps=" << r.config.maxFusedOps;
    if (r.config.maxFusedExprWeight > 0) os << ", maxFusedWeight=" << r.config.maxFusedExprWeight;
    if (r.config.reduceThreads > 0) os << ", reduceThreads=" << r.config.reduceThreads;
    if (r.config.scanThreads > 0) os << ", scanThreads=" << r.config.scanThreads;
    if (!r.config.launchDimsKey.empty()) {
      os << ", launchDims=" << r.config.launchDimsKey << "(" << r.config.launchX << "," << r.config.launchY << ","
         << r.config.launchZ << ")";
    }
    os << ")";
  }
  os << "]";
  return os.str();
}

std::string validateKernelTuningRule(const KernelTuningRule& rule) {
  if (rule.id.empty()) return "tuning rule requires a non-empty 'id'";
  const auto& m = rule.match;
  if (m.minSubgroupSize < 0 || m.maxSubgroupSize < 0)
    return "tuning '" + rule.id + "': minSubgroupSize/maxSubgroupSize must be non-negative";
  if (m.minSubgroupSize > 0 && m.maxSubgroupSize > 0 && m.minSubgroupSize > m.maxSubgroupSize)
    return "tuning '" + rule.id + "': minSubgroupSize > maxSubgroupSize";
  if (m.minNumel >= 0 && m.maxNumel >= 0 && m.minNumel > m.maxNumel)
    return "tuning '" + rule.id + "': minNumel > maxNumel";
  if (m.minRows >= 0 && m.maxRows >= 0 && m.minRows > m.maxRows)
    return "tuning '" + rule.id + "': minRows > maxRows";
  if (m.minCols >= 0 && m.maxCols >= 0 && m.minCols > m.maxCols)
    return "tuning '" + rule.id + "': minCols > maxCols";

  const auto& c = rule.config;
  if (c.preferredWorkgroupSize < 0 ||
      (c.preferredWorkgroupSize > 0 && (!isPowerOfTwoPositive(c.preferredWorkgroupSize) || c.preferredWorkgroupSize > 1024)))
    return "tuning '" + rule.id + "': preferredWorkgroupSize must be a power of two in [1, 1024]";
  if (c.maxWorkgroupSize < 0 ||
      (c.maxWorkgroupSize > 0 && (!isPowerOfTwoPositive(c.maxWorkgroupSize) || c.maxWorkgroupSize > 1024)))
    return "tuning '" + rule.id + "': maxWorkgroupSize must be a power of two in [1, 1024]";
  if (c.preferredWorkgroupSize > 0 && c.maxWorkgroupSize > 0 && c.preferredWorkgroupSize > c.maxWorkgroupSize)
    return "tuning '" + rule.id + "': preferredWorkgroupSize exceeds maxWorkgroupSize";
  if (c.positionsPerProgram < 0 ||
      (c.positionsPerProgram > 0 && (!isPowerOfTwoPositive(c.positionsPerProgram) || c.positionsPerProgram > 65536)))
    return "tuning '" + rule.id + "': positionsPerProgram must be a power of two in [1, 65536]";
  if (c.minTileAxis < 0 || (c.minTileAxis > 0 && (!isPowerOfTwoPositive(c.minTileAxis) || c.minTileAxis > 256)))
    return "tuning '" + rule.id + "': minTileAxis must be a power of two in [1, 256]";
  if (c.tileM < 0 || (c.tileM > 0 && !isPowerOfTwoPositive(c.tileM)))
    return "tuning '" + rule.id + "': tileM must be a positive power of two";
  if (c.tileN < 0 || (c.tileN > 0 && !isPowerOfTwoPositive(c.tileN)))
    return "tuning '" + rule.id + "': tileN must be a positive power of two";
  if (c.tileK < 0 || (c.tileK > 0 && !isPowerOfTwoPositive(c.tileK)))
    return "tuning '" + rule.id + "': tileK must be a positive power of two";
  if (c.numWarps < 0 || (c.numWarps > 0 && (!isPowerOfTwoPositive(c.numWarps) || c.numWarps > 32)))
    return "tuning '" + rule.id + "': numWarps must be a power of two in [1, 32]";
  if (c.numStages < 0 || c.numStages > 8)
    return "tuning '" + rule.id + "': numStages must be in [1, 8]";
  if (c.splitK < 0 || c.splitK > 64)
    return "tuning '" + rule.id + "': splitK must be in [1, 64]";
  if (c.maxFusedOps < 0 || c.maxFusedOps > 256)
    return "tuning '" + rule.id + "': maxFusedOps must be in [1, 256]";
  if (c.maxFusedExprWeight < 0 || c.maxFusedExprWeight > 1024)
    return "tuning '" + rule.id + "': maxFusedExprWeight must be in [1, 1024]";
  if (c.vecWidth != 0 && c.vecWidth != 1 && c.vecWidth != 2 && c.vecWidth != 4)
    return "tuning '" + rule.id + "': vecWidth must be 1, 2, or 4";
  if (c.subgroupPerRow < -1 || c.subgroupPerRow > 1)
    return "tuning '" + rule.id + "': subgroupPerRow must be boolean";
  if (c.convTileTier < -1 || c.convTileTier > 3)
    return "tuning '" + rule.id + "': convTileTier must be in [0, 3]";
  if (c.convWPack < -1 || c.convWPack > 1)
    return "tuning '" + rule.id + "': convWPack must be boolean";
  if (c.reduceThreads < 0 || c.reduceThreads > 1024)
    return "tuning '" + rule.id + "': reduceThreads must be in [1, 1024]";
  if (c.reduceMaxBlocks < 0 || c.reduceMaxBlocks > 65535)
    return "tuning '" + rule.id + "': reduceMaxBlocks must be in [1, 65535]";
  if (c.scanThreads < 0 || (c.scanThreads > 0 && (c.scanThreads > 1024 || c.scanThreads % 32 != 0)))
    return "tuning '" + rule.id + "': scanThreads must be a multiple of 32 in [32, 1024]";
  if (c.scanSharedBytesBudget < 0)
    return "tuning '" + rule.id + "': scanSharedBytesBudget must be positive";
  if (c.allowGraphCapture < -1 || c.allowGraphCapture > 1)
    return "tuning '" + rule.id + "': allowGraphCapture must be boolean";
  if (c.forceComputePrecision < 0 || c.forceComputePrecision > 1)
    return "tuning '" + rule.id + "': forceComputePrecision must be 0 (auto) or 1 (FP32)";
  if (c.workspaceBudgetBytes < 0)
    return "tuning '" + rule.id + "': workspaceBudgetBytes must be non-negative";
  return "";
}

bool registerKernelTuningBundle(const std::string& bundleId, const std::vector<KernelTuningRule>& rules,
                                std::string* error) {
  for (const auto& rule : rules) {
    const std::string err = validateKernelTuningRule(rule);
    if (!err.empty()) {
      if (error != nullptr) *error = err;
      return false;
    }
  }
  auto& st = tuningState();
  std::lock_guard<std::mutex> lock(st.mutex);
  st.rules.erase(std::remove_if(st.rules.begin(), st.rules.end(),
                                [&](const KernelTuningRule& r) { return r.bundleId == bundleId; }),
                 st.rules.end());
  for (auto rule : rules) {
    rule.bundleId = bundleId;
    st.rules.push_back(std::move(rule));
  }
  st.digest = computeDigestLocked(st.rules);
  gHasActiveTunings.store(!st.rules.empty(), std::memory_order_release);
  gTuningsGeneration.fetch_add(1, std::memory_order_acq_rel);
  return true;
}

bool unregisterKernelTuningBundle(const std::string& bundleId) {
  auto& st = tuningState();
  std::lock_guard<std::mutex> lock(st.mutex);
  const size_t before = st.rules.size();
  st.rules.erase(std::remove_if(st.rules.begin(), st.rules.end(),
                                [&](const KernelTuningRule& r) { return r.bundleId == bundleId; }),
                 st.rules.end());
  if (st.rules.size() == before) return false;
  st.digest = computeDigestLocked(st.rules);
  gHasActiveTunings.store(!st.rules.empty(), std::memory_order_release);
  gTuningsGeneration.fetch_add(1, std::memory_order_acq_rel);
  return true;
}

void resetKernelTunings() {
  auto& st = tuningState();
  std::lock_guard<std::mutex> lock(st.mutex);
  if (st.rules.empty()) return;
  st.rules.clear();
  st.digest.clear();
  gHasActiveTunings.store(false, std::memory_order_release);
  gTuningsGeneration.fetch_add(1, std::memory_order_acq_rel);
}

ResolvedKernelTuning resolveKernelTuning(const KernelTuningQuery& query) {
  ResolvedKernelTuning result;
  if (!hasActiveKernelTunings()) return result;

  struct ScoredRule {
    int specificity = 0;
    size_t order = 0;
    KernelTuningRule rule;
  };
  std::vector<ScoredRule> matches;
  {
    auto& st = tuningState();
    std::lock_guard<std::mutex> lock(st.mutex);
    for (size_t i = 0; i < st.rules.size(); ++i) {
      int spec = 0;
      if (ruleMatches(st.rules[i], query, &spec)) {
        matches.push_back(ScoredRule{spec, i, st.rules[i]});
      }
    }
  }
  if (matches.empty()) return result;

  // Sort ascending by (specificity, load order) so most-specific / newest overrides last.
  std::stable_sort(matches.begin(), matches.end(), [](const ScoredRule& a, const ScoredRule& b) {
    if (a.specificity != b.specificity) return a.specificity < b.specificity;
    return a.order < b.order;
  });

  result.matched = true;
  for (const auto& m : matches) {
    result.matchedRuleIds.push_back(m.rule.id);
    mergeConfig(result.config, m.rule.config);
  }
  return result;
}

bool resolveLaunchDimsTuning(const std::string& launchKey, const std::string& deviceName, unsigned int* x,
                             unsigned int* y, unsigned int* z) {
  if (!hasActiveKernelTunings() || launchKey.empty()) return false;
  const std::string lk = toLowerAscii(launchKey);
  bool matched = false;
  int bestSpec = -1000000;
  unsigned int bestX = 0;
  unsigned int bestY = 0;
  unsigned int bestZ = 0;
  {
    auto& st = tuningState();
    std::lock_guard<std::mutex> lock(st.mutex);
    for (const auto& r : st.rules) {
      if (r.config.launchDimsKey.empty() || toLowerAscii(r.config.launchDimsKey) != lk) continue;
      if (!backendMatches(r.match.backend, "cuda")) continue;
      if (!r.match.devicePattern.empty() && r.match.devicePattern != "*") {
        if (deviceName.empty() || !globMatchInsensitive(r.match.devicePattern, deviceName)) continue;
      }
      int spec = r.priority * 1000;
      if (!r.match.devicePattern.empty() && r.match.devicePattern != "*") {
        spec += (r.match.devicePattern.find('*') != std::string::npos) ? 50 : 100;
      }
      if (!matched || spec >= bestSpec) {
        matched = true;
        bestSpec = spec;
        if (r.config.launchX > 0) bestX = r.config.launchX;
        if (r.config.launchY > 0) bestY = r.config.launchY;
        if (r.config.launchZ > 0) bestZ = r.config.launchZ;
      }
    }
  }
  if (!matched) return false;
  if (x != nullptr && bestX > 0) *x = bestX;
  if (y != nullptr && bestY > 0) *y = bestY;
  if (z != nullptr && bestZ > 0) *z = bestZ;
  return true;
}

}  // namespace kernelspec
}  // namespace sd
