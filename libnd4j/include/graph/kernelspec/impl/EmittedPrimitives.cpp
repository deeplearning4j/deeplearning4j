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

// The emitter-side primitive record: KernelExpr.h's noteEmitted* recorder and
// EmissionEvidence.h's per-(dispatch, stage) slots of it (ADR-0192). Observation
// only; nothing emitted reads it back.

#include <graph/DspDiagnosticsCore.h>
#include <graph/kernelspec/EmissionEvidence.h>
#include <graph/kernelspec/EmissionProbe.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <system/common.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {
// KernelExpr.h's noteEmitted*: one record per emitting thread, cleared when each
// stage of a dispatch begins and filed into that stage's slot
// (rememberEmittedStage) when the stage ends.
// One TensorOp the kernel reached: the same two bits as an ExprOp's, and how many times it was reached
// (emittedCountsText, INC-831c17766a23's node-count witness). The count is observation only: nothing
// emitted, compiled or cached reads it, and it is never part of an artifact or cache identity.
struct EmittedTensorRecord {
  std::string name;
  uint8_t how = 0;
  uint64_t count = 0;
};
struct EmittedPrimitives {
  // Per ExprOp: bit 0 emitted by the lane's own statement, bit 1 reached
  // through a shared composition. Fixed inline arrays avoid per-clear/suspend
  // heap allocations.
  std::array<uint8_t, static_cast<size_t>(kExprOpCount)> expr{};
  // Per ExprOp: how many times it was reached (INC-831c17766a23 / INC-18b184531d33 node-count witness).
  std::array<uint64_t, static_cast<size_t>(kExprOpCount)> exprCount{};
  // TensorOp name -> the same two bits and the application count, in first-reached order.
  std::vector<EmittedTensorRecord> tensor;
};
// Single TLS block for EmittedPrimitives recording + witness depth: collapses 3
// separate __emutls_get_address lookups on Android (minSdk=28) into one anchor.
struct EmittedPrimitivesTls {
  EmittedPrimitives current;
  // The records of the emissions a nested one interrupted on this thread, innermost last.
  std::vector<EmittedPrimitives> suspended;
  // LaneEmittedWitnessScopes open on this thread.
  int laneWitnessDepth = 0;
};
std::atomic<int> g_activeLaneWitnessCount{0};
EmittedPrimitivesTls& emittedPrimitivesTls() {
  static thread_local EmittedPrimitivesTls tls;
  return tls;
}

void appendEmitted(std::string& text, const char* name, uint8_t how) {
  if (!text.empty() && text.back() != '[') text += ",";
  text += name;
  if (how == 2) text += "~expanded";
  else if (how == 3) text += "~both";
}

// "expr=[add,min~expanded] tensor=[WIDEN,READ~expanded]"
std::string primitivesTextOf(const EmittedPrimitives& record) {
  std::string text = "expr=[";
  for (size_t op = 0; op < record.expr.size(); ++op)
    if (record.expr[op] != 0) appendEmitted(text, exprOpName(static_cast<ExprOp>(op)), record.expr[op]);
  text += "] tensor=[";
  for (const auto& entry : record.tensor) appendEmitted(text, entry.name.c_str(), entry.how);
  text += "]";
  return text;
}

// "expr=[add:40,max:2] tensor=[RESHAPE:3,HALVES:12]": every ExprOp the kernel reached and how many times, in
// ExprOp order, then every TensorOp, in first-reached order.
std::string countsTextOf(const EmittedPrimitives& record) {
  std::string text = "expr=[";
  bool first = true;
  for (size_t op = 0; op < record.exprCount.size(); ++op) {
    if (record.exprCount[op] == 0) continue;
    if (!first) text += ",";
    first = false;
    text += exprOpName(static_cast<ExprOp>(op));
    text += ":";
    text += std::to_string(record.exprCount[op]);
  }
  text += "] tensor=[";
  first = true;
  for (const auto& entry : record.tensor) {
    if (!first) text += ",";
    first = false;
    text += entry.name;
    text += ":";
    text += std::to_string(entry.count);
  }
  text += "]";
  return text;
}

// One ExprOp a filed stage reached: its ordinal, its two bits and its count.
struct EmittedExprRecord {
  size_t op = 0;
  uint8_t how = 0;
  uint64_t count = 0;
};
// One stage's filed record, sparse: only what the stage reached, so a slot costs what its stage emitted.
struct EmittedStageRecord {
  std::vector<EmittedExprRecord> expr;  // ExprOp order
  std::vector<EmittedTensorRecord> tensor;  // first-reached order
};

EmittedStageRecord stageRecordOf(const EmittedPrimitives& record) {
  EmittedStageRecord stage;
  for (size_t op = 0; op < record.expr.size() && op < record.exprCount.size(); ++op) {
    if (record.expr[op] == 0 && record.exprCount[op] == 0) continue;
    EmittedExprRecord entry;
    entry.op = op;
    entry.how = record.expr[op];
    entry.count = record.exprCount[op];
    stage.expr.push_back(entry);
  }
  stage.tensor = record.tensor;
  return stage;
}

// The union rule (80b555f5 msg 50903432): expr bits OR'd and exprCount summed per ordinal; tensor bits OR'd and
// counts summed per name, a name new to `into` appended, so names keep first-reached order with stage 0 first.
void mergeStage(EmittedPrimitives& into, const EmittedStageRecord& stage) {
  for (const EmittedExprRecord& entry : stage.expr) {
    if (entry.op >= into.expr.size() || entry.op >= into.exprCount.size()) continue;
    into.expr[entry.op] |= entry.how;
    into.exprCount[entry.op] += entry.count;
  }
  for (const EmittedTensorRecord& entry : stage.tensor) {
    bool merged = false;
    for (auto& existing : into.tensor) {
      if (existing.name != entry.name) continue;
      existing.how |= entry.how;
      existing.count += entry.count;
      merged = true;
      break;
    }
    if (!merged) into.tensor.push_back(entry);
  }
}
}  // namespace

void noteEmittedExprOp(ExprOp op, bool expanded) {
  const size_t at = static_cast<size_t>(op);
  auto& cur = emittedPrimitivesTls().current;
  if (at >= cur.expr.size()) return;
  cur.expr[at] |= expanded ? 2 : 1;
  ++cur.exprCount[at];
}

// Every application counts: TensorLaneTable::apply notes each token it dispatches, and every central expansion notes
// the token it composes, so one hook counts every lane's emission alike.
void noteEmittedTensorOp(const char* name, bool expanded) {
  const uint8_t how = expanded ? 2 : 1;
  auto& cur = emittedPrimitivesTls().current;
  for (auto& entry : cur.tensor) {
    if (entry.name != name) continue;
    entry.how |= how;
    ++entry.count;
    return;
  }
  EmittedTensorRecord record;
  record.name = name;
  record.how = how;
  record.count = 1;
  cur.tensor.push_back(std::move(record));
}

void clearEmittedPrimitives() {
  auto& cur = emittedPrimitivesTls().current;
  cur.expr.fill(0);
  cur.exprCount.fill(0);
  cur.tensor.clear();
}

void suspendEmittedPrimitives() {
  auto& tls = emittedPrimitivesTls();
  tls.suspended.push_back(std::move(tls.current));
  tls.current.expr.fill(0);
  tls.current.exprCount.fill(0);
  tls.current.tensor.clear();
}

void resumeEmittedPrimitives() {
  auto& tls = emittedPrimitivesTls();
  if (tls.suspended.empty()) return;
  tls.current = std::move(tls.suspended.back());
  tls.suspended.pop_back();
}

// The emitting thread's record of the stage being emitted (since its entry), in the proof line's text form.
std::string emittedPrimitivesText() { return primitivesTextOf(emittedPrimitivesTls().current); }

std::string emittedCountsText() { return countsTextOf(emittedPrimitivesTls().current); }

namespace {
inline void appendI64Dec(std::string& dst, long long v) {
  char buf[24];
  const int n = std::snprintf(buf, sizeof(buf), "%lld", v);
  if (n > 0) dst.append(buf, static_cast<size_t>(n));
}

// A dispatch's identity in the slot store: the same native identity and bound storage signature on every path that
// emits or reuses its stages, so a reuse finds the slots its emission filed.
std::string emittedPrimitivesKey(const std::string& engine, const RowDispatch& dispatch) {
  const KernelSpec* spec = dispatch.programSpec != nullptr ? dispatch.programSpec : dispatch.row;
  std::string key;
  key.reserve(192);
  key.append(engine);
  key.push_back('|');
  if (spec != nullptr) key.append(spec->name);
  key.push_back('|');
  appendI64Dec(key, static_cast<long long>(dispatch.slot.opHash));
  key.push_back('|');
  appendI64Dec(key, static_cast<long long>(static_cast<int>(dispatch.slot.legacyFamily)));
  key.push_back(':');
  appendI64Dec(key, static_cast<long long>(dispatch.slot.legacyOpNum));
  key.push_back('|');
  appendI64Dec(key, static_cast<long long>(static_cast<int>(dispatch.compute)));
  for (const auto* operands : {&dispatch.slot.inputs, &dispatch.slot.outputs}) {
    key.push_back('|');
    for (const auto& operand : *operands) {
      appendI64Dec(key, static_cast<long long>(static_cast<int>(operand.type)));
      key.push_back('[');
      for (LongType dim : operand.shape) {
        appendI64Dec(key, static_cast<long long>(dim));
        key.push_back(',');
      }
      key.push_back(']');
    }
  }
  return key;
}

// RowDispatchTemplates.h's row_dispatch::memberName, the op naming every proof line uses.
std::string witnessMemberName(const RowDispatch& dispatch) {
  if (!dispatch.slot.opName.empty()) return dispatch.slot.opName;
  return dispatch.row != nullptr ? dispatch.row->name : std::string("the op");
}

// One dispatch's slots: the program they belong to and one filed record per stage.
struct EmittedProgramSlots {
  std::string program;
  std::vector<EmittedStageRecord> stages;
  std::vector<uint8_t> filed;
};
struct RememberedPrimitives {
  std::mutex mutex;
  std::unordered_map<std::string, EmittedProgramSlots> byDispatch;
};
RememberedPrimitives& rememberedPrimitives() {
  static RememberedPrimitives store;
  return store;
}
}  // namespace

std::string emittedRangeProgram(const std::string& engine, const std::vector<RowDispatch>& members) {
  std::string program = "range";
  for (const RowDispatch& member : members) {
    program += '#';
    program += emittedPrimitivesKey(engine, member);
  }
  return program;
}

void rememberEmittedStage(const std::string& engine, const RowDispatch& dispatch, const std::string& program,
                          size_t stage, size_t stageCount) {
  if (stage >= stageCount) THROW_EXCEPTION("rememberEmittedStage: the stage is not one of the program's");
  EmittedStageRecord record = stageRecordOf(emittedPrimitivesTls().current);
  // The restated-leaf witness (ruling 0795b8ba): every INPUT_EXTENT / ARG_PARAM of the dispatch's row reaches the lanes
  // as SCALAR_INTEGRAL (RowDispatchSelect.cpp's resolveCallScalars; RowDispatch::integralScalarSources is the restated
  // list, one source per slot). A stage that read a SCALAR_INTEGRAL therefore reached each restated leaf through that
  // expansion, which its record states as the leaf's own op with the expanded bit -- as composeExprGraphWith notes a
  // composed op where it rewrites it. Added to this dispatch's filed record only: one thread record serves every member
  // of a range program, and a member never takes another member's sources.
  if (!dispatch.integralScalarSources.empty()) {
    bool readScalar = false;
    for (const EmittedExprRecord& entry : record.expr)
      readScalar = readScalar || entry.op == static_cast<size_t>(ExprOp::SCALAR_INTEGRAL);
    if (readScalar) {
      for (const RowDispatch::IntegralScalarSource& source : dispatch.integralScalarSources) {
        const size_t op = static_cast<size_t>(source.op);
        bool merged = false;
        for (EmittedExprRecord& entry : record.expr) {
          if (entry.op != op) continue;
          entry.how |= 2;
          ++entry.count;
          merged = true;
          break;
        }
        if (merged) continue;
        EmittedExprRecord entry;
        entry.op = op;
        entry.how = 2;
        entry.count = 1;
        record.expr.push_back(entry);
      }
    }
  }
  std::string key = emittedPrimitivesKey(engine, dispatch);
  auto& store = rememberedPrimitives();
  std::lock_guard<std::mutex> lock(store.mutex);
  EmittedProgramSlots& slots = store.byDispatch[std::move(key)];
  if (slots.program != program || slots.stages.size() != stageCount) {
    slots.program = program;
    slots.stages.assign(stageCount, EmittedStageRecord());
    slots.filed.assign(stageCount, 0);
  }
  // Replaces only this stage's slot: a looped stage keeps its last emission (one stage, one body).
  slots.stages[stage] = std::move(record);
  slots.filed[stage] = 1;
}

EmittedWitness emittedWitness(const std::string& engine, const RowDispatch& dispatch, const std::string& program,
                              size_t stageCount) {
  EmittedWitness witness;
  witness.program = program;
  witness.stageCount = stageCount;
  const std::string key = emittedPrimitivesKey(engine, dispatch);
  EmittedPrimitives merged;
  {
    auto& store = rememberedPrimitives();
    std::lock_guard<std::mutex> lock(store.mutex);
    const auto found = store.byDispatch.find(key);
    const bool matches = found != store.byDispatch.end() &&
                         (program.empty() ||
                          (found->second.program == program && found->second.stages.size() == stageCount));
    if (matches) {
      const EmittedProgramSlots& slots = found->second;
      witness.known = true;
      witness.program = slots.program;
      witness.stageCount = slots.stages.size();
      for (size_t s = 0; s < slots.stages.size(); ++s) {
        if (slots.filed[s] == 0) witness.unwitnessed.push_back(s);
        else mergeStage(merged, slots.stages[s]);
      }
    } else {
      for (size_t s = 0; s < stageCount; ++s) witness.unwitnessed.push_back(s);
    }
  }
  if (witness.complete()) {
    witness.primitives = primitivesTextOf(merged);
    witness.counts = countsTextOf(merged);
  }
  return witness;
}

void logEmittedWitness(const char* laneName, const RowDispatch& dispatch, const std::string& program,
                       size_t stageCount, const std::vector<std::string>& stageTiers, bool cached) {
  if (!DSP_DIAG_ENABLED(COMPILE)) return;
  const std::string member = witnessMemberName(dispatch);
  // A caller that names no lane filed no slot under one: a caller bug, published typed, never dropped.
  if (laneName == nullptr) {
    DSP_DIAG(COMPILE, "<unnamed lane>: %s emitted primitives UNWITNESSED (no lane name)", member.c_str());
    return;
  }
  const EmittedWitness witness = emittedWitness(laneName, dispatch, program, stageCount);
  if (witness.complete()) {
    const char* suffix = cached ? " (cached)" : "";
    DSP_DIAG(COMPILE, "%s: %s emitted primitives %s%s", laneName, member.c_str(), witness.primitives.c_str(), suffix);
    // How many times each of those primitives was reached (INC-831c17766a23's node-count witness), on its own line so
    // the proof line above and every reader of it are unchanged.
    DSP_DIAG(COMPILE, "%s: %s EMITTED_COUNTS %s%s", laneName, member.c_str(), witness.counts.c_str(), suffix);
    return;
  }
  for (size_t stage : witness.unwitnessed) {
    const char* tier = stage < stageTiers.size() && !stageTiers[stage].empty() ? stageTiers[stage].c_str()
                                                                               : "a lane cache";
    DSP_DIAG(COMPILE, "%s: %s emitted primitives UNWITNESSED stage %zu (reused from %s, not emitted in this process)",
             laneName, member.c_str(), stage, tier);
  }
}

void forgetEmittedPrimitiveSlots() {
  auto& store = rememberedPrimitives();
  std::lock_guard<std::mutex> lock(store.mutex);
  store.byDispatch.clear();
}

void beginLaneEmittedWitness() {
  g_activeLaneWitnessCount.fetch_add(1, std::memory_order_relaxed);
  ++emittedPrimitivesTls().laneWitnessDepth;
}

void endLaneEmittedWitness() {
  auto& depth = emittedPrimitivesTls().laneWitnessDepth;
  if (depth > 0) {
    --depth;
    g_activeLaneWitnessCount.fetch_sub(1, std::memory_order_relaxed);
  }
}

// A dry-run probe nested inside the scope (EmissionProbe.h's probeDepth) publishes its own lines, as everywhere else.
bool laneEmittedWitnessOpen() {
  return g_activeLaneWitnessCount.load(std::memory_order_relaxed) > 0 &&
         emittedPrimitivesTls().laneWitnessDepth > 0 && probeDepth() == 0;
}

namespace {

constexpr uint32_t kProbeDiskCacheMagic = 0x4B535043u;  // "KSPC"
constexpr uint32_t kProbeDiskCacheVersion = 1u;
constexpr size_t kProbeDiskCacheMaxEntries = 8192;

struct ProbeDigest128 {
  uint64_t lo = 0;
  uint64_t hi = 0;
  bool operator==(const ProbeDigest128& o) const { return lo == o.lo && hi == o.hi; }
};

struct ProbeDigest128Hash {
  size_t operator()(const ProbeDigest128& d) const {
    return static_cast<size_t>(d.lo ^ (d.hi * 0x9e3779b97f4a7c15ULL));
  }
};

struct ProbeDiskHasher {
  uint64_t h1 = 14695981039346656037ULL;  // FNV-1a 64-bit offset basis
  uint64_t h2 = 0x6a09e667f3bcc909ULL;    // SHA-256 H0 independent lane

  void feedBytes(const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
      h1 ^= static_cast<uint64_t>(p[i]);
      h1 *= 1099511628211ULL;
      h2 ^= static_cast<uint64_t>(p[i]) + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2);
      h2 *= 0xbf58476d1ce4e5b9ULL;
      h2 ^= (h2 >> 31);
    }
  }
  template <typename T>
  void feedPod(const T& v) {
    feedBytes(&v, sizeof(T));
  }
  void feedStr(const std::string& s) {
    const uint64_t len = static_cast<uint64_t>(s.size());
    feedPod(len);
    if (!s.empty()) feedBytes(s.data(), s.size());
  }
  ProbeDigest128 finish() const { return {h1, h2}; }
};

std::string probeDiskBuildStamp() {
#ifdef LIBND4J_BUILD_STAMP
  return std::string(LIBND4J_BUILD_STAMP);
#else
  return std::string("dev");
#endif
}

ProbeDigest128 digestProbeKey(const ProbeKey& key) {
  ProbeDiskHasher h;
  h.feedStr(key.row);
  h.feedPod(static_cast<int32_t>(key.kind));
  h.feedStr(key.lane);
  h.feedStr(key.device);
  h.feedPod(static_cast<uint64_t>(key.dtypes.size()));
  for (DataType dt : key.dtypes) h.feedPod(static_cast<int32_t>(dt));
  h.feedPod(static_cast<uint64_t>(key.rankBuckets.size()));
  for (int r : key.rankBuckets) h.feedPod(static_cast<int32_t>(r));
  h.feedPod(static_cast<uint64_t>(key.runtimeState.size()));
  for (int s : key.runtimeState) h.feedPod(static_cast<int32_t>(s));
  h.feedPod(static_cast<uint8_t>(key.wholeSpace ? 1 : 0));
  h.feedPod(static_cast<uint8_t>(key.hasEmptyOperand ? 1 : 0));
  h.feedPod(static_cast<uint64_t>(key.iArgs.size()));
  for (LongType v : key.iArgs) h.feedPod(v);
  h.feedPod(static_cast<uint64_t>(key.tArgs.size()));
  for (double v : key.tArgs) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    h.feedPod(bits);
  }
  h.feedPod(static_cast<uint64_t>(key.bArgs.size()));
  if (!key.bArgs.empty()) h.feedBytes(key.bArgs.data(), key.bArgs.size());
  h.feedPod(static_cast<uint64_t>(key.dArgs.size()));
  for (DataType dt : key.dArgs) h.feedPod(static_cast<int32_t>(dt));
  h.feedPod(static_cast<uint64_t>(key.sArgs.size()));
  for (const std::string& s : key.sArgs) h.feedStr(s);
  h.feedPod(static_cast<uint8_t>(key.runtimeCompilationAllowed ? 1 : 0));
  h.feedStr(key.runtimeArtifactDirectory);
  h.feedStr(key.artifactOutputDirectory);
  return h.finish();
}

struct DirProbeDiskCache {
  bool loaded = false;
  bool headerWritten = false;
  std::string filePath;
  std::unordered_set<ProbeDigest128, ProbeDigest128Hash> admitted;
};

struct ProbeDiskCacheRegistry {
  std::mutex mutex;
  std::string configuredBuildStamp;
  std::unordered_map<std::string, std::string> configuredDirByLane;
  std::unordered_map<std::string, DirProbeDiskCache> byDir;
};

ProbeDiskCacheRegistry& probeDiskCacheRegistry() {
  static auto* reg = new ProbeDiskCacheRegistry();
  return *reg;
}

std::string effectiveProbeDiskBuildStampLocked(const ProbeDiskCacheRegistry& reg) {
  if (!reg.configuredBuildStamp.empty()) return reg.configuredBuildStamp;
  return probeDiskBuildStamp();
}

std::string resolveProbeDiskCacheDirLocked(const ProbeDiskCacheRegistry& reg, const ProbeKey& key) {
  if (probeCacheCapacity() == 0 || kernelSpecCensusAbsorbsDefect() ||
      boundEmissionOracleTape() != nullptr || !key.artifactOutputDirectory.empty()) {
    return {};
  }
  auto it = reg.configuredDirByLane.find(key.lane);
  if (it != reg.configuredDirByLane.end() && !it->second.empty()) {
    return it->second;
  }
  if (!key.runtimeArtifactDirectory.empty()) {
    return key.runtimeArtifactDirectory;
  }
  return {};
}

DirProbeDiskCache& ensureDirProbeCacheLoaded(ProbeDiskCacheRegistry& reg, const std::string& dir) {
  DirProbeDiskCache& entry = reg.byDir[dir];
  if (entry.loaded) return entry;
  entry.loaded = true;
  std::error_code ec;
  entry.filePath = (std::filesystem::path(dir) / "emission_probe_admit_v1.bin").string();
  std::ifstream in(entry.filePath, std::ios::binary);
  if (!in.is_open()) return entry;
  uint32_t magic = 0;
  uint32_t ver = 0;
  uint32_t stampLen = 0;
  if (!in.read(reinterpret_cast<char*>(&magic), sizeof(magic)) ||
      !in.read(reinterpret_cast<char*>(&ver), sizeof(ver)) ||
      !in.read(reinterpret_cast<char*>(&stampLen), sizeof(stampLen)) ||
      magic != kProbeDiskCacheMagic || ver != kProbeDiskCacheVersion || stampLen > 512) {
    return entry;
  }
  std::string fileStamp(stampLen, '\0');
  if (stampLen > 0 && !in.read(&fileStamp[0], static_cast<std::streamsize>(stampLen))) {
    return entry;
  }
  if (fileStamp != effectiveProbeDiskBuildStampLocked(reg)) {
    return entry;
  }
  entry.headerWritten = true;
  ProbeDigest128 d{};
  while (entry.admitted.size() < kProbeDiskCacheMaxEntries &&
         in.read(reinterpret_cast<char*>(&d), sizeof(d))) {
    entry.admitted.insert(d);
  }
  return entry;
}

}  // namespace

void configureProbeDiskCache(const std::string& lane, const std::string& directory,
                             const std::string& buildStamp) {
  auto& reg = probeDiskCacheRegistry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  if (!buildStamp.empty() && reg.configuredBuildStamp != buildStamp) {
    reg.configuredBuildStamp = buildStamp;
    reg.byDir.clear();
  }
  if (!lane.empty()) {
    if (directory.empty()) {
      reg.configuredDirByLane.erase(lane);
    } else {
      reg.configuredDirByLane[lane] = directory;
    }
  }
}

bool lookupDiskProbeAdmit(const ProbeKey& key) {
  auto& reg = probeDiskCacheRegistry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  const std::string dir = resolveProbeDiskCacheDirLocked(reg, key);
  if (dir.empty()) return false;
  const ProbeDigest128 digest = digestProbeKey(key);
  DirProbeDiskCache& entry = ensureDirProbeCacheLoaded(reg, dir);
  return entry.admitted.find(digest) != entry.admitted.end();
}

void storeDiskProbeAdmit(const ProbeKey& key) {
  auto& reg = probeDiskCacheRegistry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  const std::string dir = resolveProbeDiskCacheDirLocked(reg, key);
  if (dir.empty()) return;
  const ProbeDigest128 digest = digestProbeKey(key);
  DirProbeDiskCache& entry = ensureDirProbeCacheLoaded(reg, dir);
  if (entry.admitted.size() >= kProbeDiskCacheMaxEntries) return;
  if (!entry.admitted.insert(digest).second) return;
  std::error_code ec;
  std::filesystem::create_directories(std::filesystem::path(dir), ec);
  if (!entry.headerWritten) {
    std::ofstream out(entry.filePath, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return;
    const uint32_t magic = kProbeDiskCacheMagic;
    const uint32_t ver = kProbeDiskCacheVersion;
    const std::string stamp = effectiveProbeDiskBuildStampLocked(reg);
    const uint32_t stampLen = static_cast<uint32_t>(stamp.size());
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    out.write(reinterpret_cast<const char*>(&stampLen), sizeof(stampLen));
    if (stampLen > 0) out.write(stamp.data(), static_cast<std::streamsize>(stampLen));
    for (const ProbeDigest128& existing : entry.admitted) {
      out.write(reinterpret_cast<const char*>(&existing), sizeof(existing));
    }
    if (out.good()) entry.headerWritten = true;
    return;
  }
  std::ofstream out(entry.filePath, std::ios::binary | std::ios::app);
  if (out.is_open()) {
    out.write(reinterpret_cast<const char*>(&digest), sizeof(digest));
  }
}

}  // namespace kernelspec
}  // namespace sd
