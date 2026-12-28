/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <exceptions/ErrorContextProbeGuard.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/NativeSlotRegion.h>
#include <graph/RoutingPolicySegmentHelpers.h>
#include <graph/kernelspec/EmissionProbe.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <array/ArrayByteOverlap.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace sd {
namespace kernelspec {
SD_LIB_EXPORT uint64_t emissionOracleStamp();
void beginBuildSegmentsShapeMemo(const graph::NativeSlot* slots);
void endBuildSegmentsShapeMemo();
void clearBuildSegmentsShapeMemoResolved();
}  // namespace kernelspec

namespace graph {
const kernelspec::SlotDescriptor* describeLaneSlotConstPtr_(
    const kernelspec::DeviceProfile& device, const GraphBackendRequest& request, NativeSlot* slots,
    int slotIndex, int totalSlots, kernelspec::SlotDescriptor& ownedOut);

namespace {

bool slotHasAnyLiveOutputSlot_(const NativeSlot* slots, int slotIndex, int totalSlots,
                               NDArray* const* liveOutputSlots, int numLiveOutputSlots);

// Scoped per-thread admission memo active ONLY for the duration of one
// NativeDynamicShapePlan::buildSegments() call (immutable slots/shapes within
// that call). Eliminates O(N^2) repeated slot dispatch + vendor probe calls
// when buildSegments extends a range [start, i] slot by slot.
struct BuildSegmentsSlotMemoEntry {
  kernelspec::RowDispatch member;
  bool nativeRegion = false;
  std::string rejection;
};

struct SlotDescAdmitValue {
  std::string rejection;
  bool nativeRegion = false;
  bool isRawBufferCopy = false;
};

struct BuildSegmentsPrefixFailEntry {
  int firstRejectSlot = -1;
  std::string rejection;
};

struct BuildSegmentsHeldType {
  DataType type = DataType::UNKNOWN;
  DataType liveType = DataType::UNKNOWN;
  size_t member = 0;
  bool output = false;
};

// Incremental O(1)-per-slot prefix state for DELEGATION and
// rangeCompiledOutsideDispatchKernel lanes (Triton CPU/GPU, OpenVINO, OneDNN,
// MLX, StableHLO, Hexagon) when buildSegments extends [start, i-1] -> [start, i].
// Avoids O(N^2) RowDispatch copies and redundant admitDispatch re-verification
// across all prefix members.
struct BuildSegmentsPrefixState {
  int lastValidatedEnd = -1;
  bool laneComputesMember = false;
  kernelspec::RowProgramKind firstMemberKind{};
  bool hasShapeTable = false;
  size_t firstShapeTableMember = 0;
  std::string firstShapeTableName;
  uint64_t workingSetBytes = 0;
  std::unordered_map<LongType, BuildSegmentsHeldType> heldTypes;
  std::string retypeRejection;
  int firstRejectEnd = -1;
  std::string rejection;
};

struct BuildSegmentsMixedRangeEntry {
  int checkedEnd = -1;
  int admittedSlot = -1;
  std::string firstRejection;
};

struct LaneMemberMemoValue {
  std::string rejection;
  bool nativeRegion = false;
};

struct BuildSegmentsDescribedSlotKey {
  int slotIndex = -1;
  int totalSlots = 0;
  bool recordsKernelStatus = false;
  bool runtimeCompilationAllowed = true;
  std::string runtimeArtifactDirectory;
  const NDArray* const* liveOutputSlots = nullptr;
  int numLiveOutputSlots = 0;
  const LongType* const* externalInputShapeInfos = nullptr;
  int numExternalInputShapeInfos = 0;
  const LongType* externalInputOffsets = nullptr;
  const double* const* externalInputValues = nullptr;
  const LongType* externalInputValueCounts = nullptr;

  bool operator==(const BuildSegmentsDescribedSlotKey& o) const {
    return slotIndex == o.slotIndex && totalSlots == o.totalSlots &&
           recordsKernelStatus == o.recordsKernelStatus &&
           runtimeCompilationAllowed == o.runtimeCompilationAllowed &&
           runtimeArtifactDirectory == o.runtimeArtifactDirectory &&
           liveOutputSlots == o.liveOutputSlots && numLiveOutputSlots == o.numLiveOutputSlots &&
           externalInputShapeInfos == o.externalInputShapeInfos &&
           numExternalInputShapeInfos == o.numExternalInputShapeInfos &&
           externalInputOffsets == o.externalInputOffsets &&
           externalInputValues == o.externalInputValues &&
           externalInputValueCounts == o.externalInputValueCounts;
  }
};

struct BuildSegmentsDescribedSlotKeyHash {
  size_t operator()(const BuildSegmentsDescribedSlotKey& k) const {
    size_t h = static_cast<size_t>(k.slotIndex) * 2654435761ULL;
    h ^= static_cast<size_t>(k.totalSlots) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
    h ^= (static_cast<size_t>(k.recordsKernelStatus ? 1 : 0) |
          (static_cast<size_t>(k.runtimeCompilationAllowed ? 2 : 0))) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
    if (!k.runtimeArtifactDirectory.empty()) {
      h ^= std::hash<std::string>{}(k.runtimeArtifactDirectory) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
    }
    h ^= reinterpret_cast<uintptr_t>(k.liveOutputSlots) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
    h ^= reinterpret_cast<uintptr_t>(k.externalInputShapeInfos) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
    h ^= reinterpret_cast<uintptr_t>(k.externalInputValues) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
    return h;
  }
};

struct BuildSegmentsMissingShapeKey {
  int slotIndex = -1;
  int totalSlots = 0;
  bool recordsKernelStatus = false;
  const NDArray* const* liveOutputSlots = nullptr;
  int numLiveOutputSlots = 0;
  const LongType* const* externalInputShapeInfos = nullptr;
  int numExternalInputShapeInfos = 0;

  bool operator==(const BuildSegmentsMissingShapeKey& o) const {
    return slotIndex == o.slotIndex && totalSlots == o.totalSlots &&
           recordsKernelStatus == o.recordsKernelStatus &&
           liveOutputSlots == o.liveOutputSlots && numLiveOutputSlots == o.numLiveOutputSlots &&
           externalInputShapeInfos == o.externalInputShapeInfos &&
           numExternalInputShapeInfos == o.numExternalInputShapeInfos;
  }
};

struct BuildSegmentsMissingShapeKeyHash {
  size_t operator()(const BuildSegmentsMissingShapeKey& k) const {
    size_t h = static_cast<size_t>(k.slotIndex) * 2654435761ULL;
    h ^= static_cast<size_t>(k.totalSlots) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(k.recordsKernelStatus ? 1 : 0) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
    h ^= reinterpret_cast<uintptr_t>(k.liveOutputSlots) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
    h ^= reinterpret_cast<uintptr_t>(k.externalInputShapeInfos) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
    return h;
  }
};

struct BuildSegmentsDeviceProfileEntry {
  std::string engine;
  int slotDeviceId = -1;
  bool found = false;
  kernelspec::DeviceProfile profile;
  std::string profileKey;
  std::string error;
};

struct BuildSegmentsPrefixDef {
  std::string engine;
  int ordinal = -1;
  const kernelspec::DeviceProfile* cachedProfilePtr = nullptr;
  std::string profileKey;
  int executionMode = 0;
  bool runtimeCompilationAllowed = false;
  std::string runtimeArtifactDirectory;
  bool hasLiveOutputs = false;
  bool explicitSegmentOverride = false;
  int readableTotal = 0;
  uint32_t structuralId = 0;
  std::string compactPrefix;
};

struct BuildSegmentsInputShapeReachability {
  bool valid = false;
  int nSlots = 0;
  const LongType* const* externalInputShapeInfos = nullptr;
  int numExternalInputShapeInfos = 0;
  NDArray* const* liveOutputSlots = nullptr;
  int numLiveOutputSlots = 0;
  std::vector<uint8_t> slotInputsShaped;
  std::vector<std::pair<int, int>> slotFirstUnshapedInput;
};

struct BuildSegmentsAdmissionMemo {
  const NativeSlot* slots = nullptr;
  int depth = 0;
  uint64_t epoch = 1;
  // Compact 64-bit keys: (uint64_t(prefixId) << 32) | uint32_t(slotIndex).
  // Eliminates ~540-byte heap string construction & hashing on every buildSegments lookup.
  std::unordered_map<uint64_t, BuildSegmentsSlotMemoEntry> slotEntries;
  std::unordered_map<uint64_t, SlotDescAdmitValue> slotRejectionEntries;
  std::unordered_map<uint64_t, BuildSegmentsPrefixFailEntry> prefixFails;
  std::unordered_map<uint64_t, BuildSegmentsPrefixState> prefixStates;
  std::unordered_map<uint64_t, BuildSegmentsMixedRangeEntry> mixedRanges;
  // Stable-address deque of resolved DeviceProfiles + profileKey strings for this
  // buildSegments() epoch: avoids findDeviceProfile mutex + ~16-alloc copies per call.
  std::deque<BuildSegmentsDeviceProfileEntry> deviceProfiles;
  // Interned prefix table (typically 3-6 entries per buildSegments epoch).
  // Deliberately omits capabilityOnly: slot/range admission, mixedRanges, prefixFails,
  // and prefixStates are 100% independent of capabilityOnly (profitability is checked
  // dynamically after memo lookup), so place_ms/merge_ms/lpRange share main_ms entries.
  std::deque<BuildSegmentsPrefixDef> prefixDefs;
  // Backends whose display-name -> lane-engine mapping was already recorded in this epoch.
  std::vector<const GraphBackend*> recordedBackendNames;
  // Cross-engine cache for device-independent SlotDescriptor construction during
  // buildSegments()/precompile: avoids running describeSlot 3x per slot across
  // Triton/NVRTC/PTX when only device metadata differs.
  std::unordered_map<BuildSegmentsDescribedSlotKey, kernelspec::SlotDescriptor,
                     BuildSegmentsDescribedSlotKeyHash> describedSlots;
  // Cross-engine cache for device-independent missing-shape rejections across
  // both provisional and pre-warmup buildSegments().
  std::unordered_map<BuildSegmentsMissingShapeKey, std::string,
                     BuildSegmentsMissingShapeKeyHash> missingShapeRejections;
  // Exact O(N) forward input-shape reachability for the active (slots, externalInputShapeInfos,
  // liveOutputSlots) snapshot. Shared by Triton mixed-segment placement and delegation lanes
  // (oneDNN Graph, OpenVINO) so unshaped downstream slots fail fast in O(1) without invoking
  // describeSlot/dispatchSlot on every slot during provisional or post-prepass place_ms.
  BuildSegmentsInputShapeReachability inputShapeReachability;
  // Scoped structural memos for Pass-1/Pass-2 admission and slot dispatch across
  // identical slots/layers within a single buildSegments / coloring / precompile pass.
  // Keyed by (4-byte compactPrefix + content descriptor key).
  std::unordered_map<std::string, LaneMemberMemoValue> pass1StructuralEntries;
  std::unordered_map<std::string, LaneMemberMemoValue> probeStructuralEntries;
  std::unordered_map<std::string, std::shared_ptr<const kernelspec::RowDispatch>> dispatchStructuralEntries;
  // O(1) flat slot-admitted fast table for GraphBackend::laneSlotRejection during
  // O(N^2) segment extension scans (e.g. Vulkan canResolveSegment calling slotRejection
  // 264k+ times across a 727-slot segment). Populated when kernelLaneSlotRejection
  // returns "" for a clean (no artifactOutputDirectory, no override) slot.
  bool fastSlotActive = false;
  const GraphBackend* fastBackend = nullptr;
  const char* fastEngine = nullptr;
  int fastDeviceOrdinal = -1;
  int fastSlotCount = 0;
  int fastTotalSlots = 0;
  const LongType* const* fastExtShapeInfos = nullptr;
  int fastNumExtShapeInfos = 0;
  NDArray* const* fastLiveOutputSlots = nullptr;
  int fastNumLiveOutputSlots = 0;
  bool fastRuntimeCompileAllowed = false;
  std::string fastRuntimeArtifactDir;
  std::vector<int8_t> fastSlotAdmitted;
  // Reusable scratch buffers + RowDispatch + persistent TLS caches owned by the
  // single file-level TLS block so Android API-28 emutls pays 1 TLS key instead
  // of 12 separate __emutls_get_address globals.
  std::string scratchDescKeyBuf;
  std::string scratchPDescKeyBuf;
  std::string scratchProbeKeyBuf;
  std::string scratchPersistentDispatchKeyBuf;
  std::string scratchPersistentKeyBuf;
  std::string scratchNonMemoDescKeyBuf;
  std::string scratchNonMemoPDescKeyBuf;
  std::string scratchLocalKeyBuf;
  kernelspec::RowDispatch scratchDispatch;
  struct ThreadCachedProfileKey {
    bool valid = false;
    kernelspec::DeviceProfile profile;
    std::string key;
  };
  ThreadCachedProfileKey profileKeyCache;
};

std::atomic<int> g_activeBuildSegmentsMemoDepth{0};
thread_local BuildSegmentsAdmissionMemo gBuildSegmentsMemo;

inline uint64_t packBuildSegmentsIntKey(uint32_t prefixId, int slotIndex) {
  return (static_cast<uint64_t>(prefixId) << 32) | static_cast<uint32_t>(slotIndex);
}

const BuildSegmentsDeviceProfileEntry* resolveBuildSegmentsDeviceProfileEntryFromMemo_(
    BuildSegmentsAdmissionMemo& memo, const NativeSlot* slots, const char* engine, int slotDeviceId) {
  if (memo.depth <= 0 || memo.slots != slots) {
    return nullptr;
  }
  for (const auto& entry : memo.deviceProfiles) {
    if (entry.slotDeviceId == slotDeviceId && entry.engine == engine) {
      return &entry;
    }
  }
  memo.deviceProfiles.emplace_back();
  BuildSegmentsDeviceProfileEntry& added = memo.deviceProfiles.back();
  added.engine = engine;
  added.slotDeviceId = slotDeviceId;
  added.error = kernelspec::findDeviceProfile(engine, slotDeviceId, added.profile);
  added.found = added.error.empty();
  if (added.found) {
    added.profileKey = added.profile.profileKey();
  }
  return &added;
}

const BuildSegmentsDeviceProfileEntry* resolveBuildSegmentsDeviceProfileEntry_(const NativeSlot* slots,
                                                                               const char* engine, int slotDeviceId) {
  if (g_activeBuildSegmentsMemoDepth.load(std::memory_order_relaxed) == 0 ||
      engine == nullptr || *engine == '\0') {
    return nullptr;
  }
  return resolveBuildSegmentsDeviceProfileEntryFromMemo_(gBuildSegmentsMemo, slots, engine, slotDeviceId);
}

void recordLaneBackendNameOnceFromMemo_(BuildSegmentsAdmissionMemo& memo, const GraphBackend* backend,
                                        const char* engine) {
  if (backend == nullptr || engine == nullptr || *engine == '\0') return;
  if (memo.depth > 0) {
    for (const GraphBackend* seen : memo.recordedBackendNames) {
      if (seen == backend) return;
    }
    memo.recordedBackendNames.push_back(backend);
  }
  kernelspec::recordLaneBackendName(backend->name(), engine);
}

void recordLaneBackendNameOnceInBuildSegments_(const GraphBackend* backend, const char* engine) {
  if (backend == nullptr || engine == nullptr || *engine == '\0') return;
  if (g_activeBuildSegmentsMemoDepth.load(std::memory_order_relaxed) > 0) {
    recordLaneBackendNameOnceFromMemo_(gBuildSegmentsMemo, backend, engine);
    return;
  }
  kernelspec::recordLaneBackendName(backend->name(), engine);
}

uint32_t internBuildSegmentsPrefixId(const char* engine, const kernelspec::DeviceProfile& device,
                                     const GraphBackendRequest& request, int readableTotal,
                                     const std::string** compactPrefixOut = nullptr,
                                     bool forceNoLiveOutputs = false) {
  const int execMode = static_cast<int>(request.executionMode);
  const bool runtimeAllowed = request.runtimeCompilationAllowed;
  const bool hasLive = !forceNoLiveOutputs && request.liveOutputSlots != nullptr;
  const bool explicitOv = request.explicitSegmentOverride;
  const char* eng = engine != nullptr ? engine : "";
  // Ultra-fast pointer-identity scan when `device` comes from gBuildSegmentsMemo.deviceProfiles.
  for (size_t i = 0; i < gBuildSegmentsMemo.prefixDefs.size(); ++i) {
    const BuildSegmentsPrefixDef& def = gBuildSegmentsMemo.prefixDefs[i];
    if (def.cachedProfilePtr == &device && def.executionMode == execMode &&
        def.runtimeCompilationAllowed == runtimeAllowed &&
        def.runtimeArtifactDirectory == request.runtimeArtifactDirectory &&
        def.hasLiveOutputs == hasLive &&
        def.explicitSegmentOverride == explicitOv && def.readableTotal == readableTotal && def.engine == eng) {
      if (compactPrefixOut != nullptr) *compactPrefixOut = &def.compactPrefix;
      return static_cast<uint32_t>(i);
    }
  }
  // Check if `device` matches a cached deviceProfiles entry by pointer so we skip device.profileKey().
  const std::string* cachedPkey = nullptr;
  for (const auto& dp : gBuildSegmentsMemo.deviceProfiles) {
    if (dp.found && &dp.profile == &device) {
      cachedPkey = &dp.profileKey;
      break;
    }
  }
  std::string computedPkey;
  const std::string& pkey = cachedPkey != nullptr ? *cachedPkey : (computedPkey = device.profileKey());
  for (size_t i = 0; i < gBuildSegmentsMemo.prefixDefs.size(); ++i) {
    const BuildSegmentsPrefixDef& def = gBuildSegmentsMemo.prefixDefs[i];
    if (def.ordinal == device.ordinal && def.executionMode == execMode &&
        def.runtimeCompilationAllowed == runtimeAllowed &&
        def.runtimeArtifactDirectory == request.runtimeArtifactDirectory &&
        def.hasLiveOutputs == hasLive &&
        def.explicitSegmentOverride == explicitOv && def.readableTotal == readableTotal && def.engine == eng &&
        def.profileKey == pkey) {
      if (compactPrefixOut != nullptr) *compactPrefixOut = &def.compactPrefix;
      return static_cast<uint32_t>(i);
    }
  }
  uint32_t structuralId = static_cast<uint32_t>(gBuildSegmentsMemo.prefixDefs.size());
  for (const BuildSegmentsPrefixDef& existing : gBuildSegmentsMemo.prefixDefs) {
    if (existing.ordinal == device.ordinal &&
        existing.runtimeCompilationAllowed == runtimeAllowed &&
        existing.runtimeArtifactDirectory == request.runtimeArtifactDirectory &&
        existing.engine == eng &&
        existing.profileKey == pkey) {
      structuralId = existing.structuralId;
      break;
    }
  }
  const uint32_t newId = static_cast<uint32_t>(gBuildSegmentsMemo.prefixDefs.size());
  gBuildSegmentsMemo.prefixDefs.emplace_back();
  BuildSegmentsPrefixDef& added = gBuildSegmentsMemo.prefixDefs.back();
  added.engine = eng;
  added.ordinal = device.ordinal;
  added.cachedProfilePtr = cachedPkey != nullptr ? &device : nullptr;
  added.profileKey = pkey;
  added.executionMode = execMode;
  added.runtimeCompilationAllowed = runtimeAllowed;
  added.runtimeArtifactDirectory = request.runtimeArtifactDirectory;
  added.hasLiveOutputs = hasLive;
  added.explicitSegmentOverride = explicitOv;
  added.readableTotal = readableTotal;
  added.structuralId = structuralId;
  // Content-keyed structural memos (dispatchStructuralEntries, pass1StructuralEntries,
  // probeStructuralEntries) depend only on (engine, device, runtimeCompilationAllowed)
  // plus the SlotDescriptor/RowDispatch content key, never on hasLiveOutputs/explicitOv/
  // executionMode/readableTotal. Sharing structuralId lets place_ms/merge_ms/lpSlot_ms
  // reuse main_ms's structural dispatch & admission verdicts when liveOutputSlots flips.
  added.compactPrefix.resize(sizeof(uint32_t));
  std::memcpy(&added.compactPrefix[0], &structuralId, sizeof(uint32_t));
  if (compactPrefixOut != nullptr) *compactPrefixOut = &added.compactPrefix;
  return newId;
}

// Alpha-renamed structural key for single-member lane admission (admitMemberOnLane)
// during Pass-1 predicate scanning of multi-slot ranges. Excludes fused_elementwise_chain
// and non-NONE compaction ops. Because admitMemberOnLane depends only on (entry, member)
// and never inspects NativeSlot directly (nativeSlotRegionRejection runs separately on
// live NativeSlot when region==true), caching (admissionText, region) is 100% exact.
bool buildLaneSingleAdmitKey(const kernelspec::RowDispatch& d, std::string& keyOut) {
  const kernelspec::SlotDescriptor& sl = d.slot;
  if (sl.opName == "fused_elementwise_chain" ||
      d.compaction.kind != kernelspec::KernelSpec::CompactionKind::NONE) {
    return false;
  }
  keyOut.clear();
  auto appendBytes = [&](const void* ptr, size_t n) { keyOut.append(static_cast<const char*>(ptr), n); };
  auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
  auto appendDouble = [&](double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    appendPod(bits);
  };
  auto appendStr = [&](const std::string& str) {
    const size_t n = str.size();
    appendPod(n);
    if (n > 0) keyOut.append(str.data(), n);
  };
  LongType seenIds[64];
  int numSeen = 0;
  auto internId = [&](LongType id) -> int {
    for (int i = 0; i < numSeen; ++i)
      if (seenIds[i] == id) return i;
    if (numSeen >= 64) return -1;
    seenIds[numSeen] = id;
    return numSeen++;
  };
  auto appendOperand = [&](const kernelspec::SlotOperand& op) -> bool {
    const int cid = internId(op.id);
    if (cid < 0) return false;
    appendPod(cid);
    appendPod(op.role);
    appendPod(op.inputRole);
    appendPod(op.type);
    appendPod(op.liveType);
    appendPod(op.order);
    appendPod(op.quantFormat);
    appendPod(op.flaggedEmpty);
    const size_t nShape = op.shape.size();
    appendPod(nShape);
    if (nShape > 0) appendBytes(op.shape.data(), nShape * sizeof(LongType));
    const size_t nStrides = op.strides.size();
    appendPod(nStrides);
    if (nStrides > 0) appendBytes(op.strides.data(), nStrides * sizeof(LongType));
    appendPod(op.valuesKnown);
    appendPod(op.valuesKeyed);
    appendPod(op.valuesPending);
    const size_t nVals = op.values.size();
    appendPod(nVals);
    for (double v : op.values) appendDouble(v);
    appendPod(op.keyedRangeKnown);
    if (op.keyedRangeKnown) {
      appendDouble(op.keyedMin);
      appendDouble(op.keyedMax);
    }
    return true;
  };
  appendPod(d.row);
  appendPod(d.programSpec);
  appendPod(d.kind);
  appendPod(d.compute);
  appendPod(d.storage);
  appendPod(d.randomDrawCount);
  const size_t nRs = d.runtimeState.size();
  appendPod(nRs);
  for (const kernelspec::SlotOperand& st : d.runtimeState) {
    appendPod(st.role);
    appendPod(st.type);
    const size_t nStShape = st.shape.size();
    appendPod(nStShape);
    if (nStShape > 0) appendBytes(st.shape.data(), nStShape * sizeof(LongType));
    const size_t nStStrides = st.strides.size();
    appendPod(nStStrides);
    if (nStStrides > 0) appendBytes(st.strides.data(), nStStrides * sizeof(LongType));
  }
  appendPod(d.mapReadsShapeTableExtents);
  const size_t nStIArgs = d.shapeTableIArgs.size();
  appendPod(nStIArgs);
  if (nStIArgs > 0) appendBytes(d.shapeTableIArgs.data(), nStIArgs * sizeof(int));
  const size_t nIntSrc = d.integralScalarSources.size();
  appendPod(nIntSrc);
  for (const auto& src : d.integralScalarSources) {
    appendPod(src.op);
    appendPod(src.ordinal);
    appendPod(src.selector);
    appendPod(src.hasDefault);
    appendPod(src.defaultValue);
    appendPod(src.valueOnly);
    appendPod(src.part);
  }
  appendPod(sl.opHash);
  appendPod(sl.legacyFamily);
  appendPod(sl.legacyOpNum);
  appendPod(sl.opTraits);
  appendStr(sl.opName);
  appendPod(sl.flags.isCustomOp);
  appendPod(sl.flags.inPlaceFused);
  appendPod(sl.flags.inPlaceFusedInputIdx);
  appendPod(sl.flags.ltEpilogueType);
  appendPod(sl.flags.ltEpilogueMember);
  appendPod(sl.flags.priorOutputInputs);
  appendPod(sl.flags.structuralIArgCount);
  const size_t nOpt = sl.optionalOutputs.size();
  appendPod(nOpt);
  if (nOpt > 0) appendBytes(sl.optionalOutputs.data(), nOpt);
  const size_t nSame = sl.sameInputViews.size();
  appendPod(nSame);
  for (const auto& p : sl.sameInputViews) {
    appendPod(p.first);
    appendPod(p.second);
  }
  const size_t nI = sl.iArgs.size();
  appendPod(nI);
  if (nI > 0) appendBytes(sl.iArgs.data(), nI * sizeof(LongType));
  const size_t nT = sl.tArgs.size();
  appendPod(nT);
  for (double tv : sl.tArgs) appendDouble(tv);
  const size_t nB = sl.bArgs.size();
  appendPod(nB);
  if (nB > 0) appendBytes(sl.bArgs.data(), nB);
  const size_t nD = sl.dArgs.size();
  appendPod(nD);
  if (nD > 0) appendBytes(sl.dArgs.data(), nD * sizeof(DataType));
  const size_t nS = sl.sArgs.size();
  appendPod(nS);
  for (const std::string& sv : sl.sArgs) appendStr(sv);
  const size_t nIn = sl.inputs.size();
  appendPod(nIn);
  for (const kernelspec::SlotOperand& inOp : sl.inputs)
    if (!appendOperand(inOp)) return false;
  appendStr(sl.rejection);
  appendPod(sl.compilation.runtimeCompilationAllowed);
  appendStr(sl.compilation.runtimeArtifactDirectory);
  appendStr(sl.compilation.artifactOutputDirectory);
  const size_t nOut = sl.outputs.size();
  appendPod(nOut);
  for (const kernelspec::SlotOperand& outOp : sl.outputs)
    if (!appendOperand(outOp)) return false;
  return true;
}

// Alpha-renamed structural key over SlotDescriptor (excluding live operand IDs,
// preserving self-aliasing) so kernelspec::dispatchSlot can be memoized across
// repeated transformer layers during Pass 1 range scans.
bool buildLaneSlotDescKey(const kernelspec::SlotDescriptor& sl, std::string& keyOut) {
  if (sl.opName == "fused_elementwise_chain" || sl.flags.ltEpilogueType != 0 ||
      sl.flags.ltEpilogueMember != 0 || !sl.rejection.empty()) {
    return false;
  }
  // Stage all ~60-100 small POD/shape/stride appends into a stack buffer so typical slots
  // perform ONE keyOut.assign() instead of ~90 out-of-line std::string::append calls.
  char stackBuf[2048];
  size_t stackPos = 0;
  bool flushed = false;
  auto flushBuf = [&]() {
    if (stackPos > 0) {
      if (!flushed) {
        keyOut.assign(stackBuf, stackPos);
        flushed = true;
      } else {
        keyOut.append(stackBuf, stackPos);
      }
      stackPos = 0;
    }
  };
  auto appendBytes = [&](const void* ptr, size_t n) {
    if (n == 0) return;
    if (stackPos + n <= sizeof(stackBuf)) {
      std::memcpy(stackBuf + stackPos, ptr, n);
      stackPos += n;
      return;
    }
    flushBuf();
    if (n <= sizeof(stackBuf)) {
      std::memcpy(stackBuf, ptr, n);
      stackPos = n;
    } else if (!flushed) {
      keyOut.assign(static_cast<const char*>(ptr), n);
      flushed = true;
    } else {
      keyOut.append(static_cast<const char*>(ptr), n);
    }
  };
  auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
  auto appendDouble = [&](double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    appendPod(bits);
  };
  auto appendStr = [&](const std::string& str) {
    const size_t n = str.size();
    appendPod(n);
    if (n > 0) appendBytes(str.data(), n);
  };
  LongType seenIds[64];
  int numSeen = 0;
  auto internId = [&](LongType id) -> int {
    for (int i = 0; i < numSeen; ++i)
      if (seenIds[i] == id) return i;
    if (numSeen >= 64) return -1;
    seenIds[numSeen] = id;
    return numSeen++;
  };
  auto appendOperand = [&](const kernelspec::SlotOperand& op) -> bool {
    const int cid = internId(op.id);
    if (cid < 0) return false;
    appendPod(cid);
    appendPod(op.role);
    appendPod(op.inputRole);
    appendPod(op.type);
    appendPod(op.liveType);
    appendPod(op.order);
    appendPod(op.quantFormat);
    appendPod(op.flaggedEmpty);
    const size_t nShape = op.shape.size();
    appendPod(nShape);
    if (nShape > 0) appendBytes(op.shape.data(), nShape * sizeof(LongType));
    const size_t nStrides = op.strides.size();
    appendPod(nStrides);
    if (nStrides > 0) appendBytes(op.strides.data(), nStrides * sizeof(LongType));
    appendPod(op.valuesKnown);
    appendPod(op.valuesKeyed);
    appendPod(op.valuesPending);
    const size_t nVals = op.values.size();
    appendPod(nVals);
    for (double v : op.values) appendDouble(v);
    appendPod(op.keyedRangeKnown);
    if (op.keyedRangeKnown) {
      appendDouble(op.keyedMin);
      appendDouble(op.keyedMax);
    }
    return true;
  };
  appendPod(sl.opHash);
  appendPod(sl.legacyFamily);
  appendPod(sl.legacyOpNum);
  appendPod(sl.resolvedRow);
  appendPod(sl.opTraits);
  appendStr(sl.opName);
  appendPod(sl.flags.isCustomOp);
  appendPod(sl.flags.inPlaceFused);
  appendPod(sl.flags.inPlaceFusedInputIdx);
  appendPod(sl.flags.ltEpilogueType);
  appendPod(sl.flags.ltEpilogueMember);
  appendPod(sl.flags.priorOutputInputs);
  appendPod(sl.flags.structuralIArgCount);
  const size_t nOpt = sl.optionalOutputs.size();
  appendPod(nOpt);
  if (nOpt > 0) appendBytes(sl.optionalOutputs.data(), nOpt);
  const size_t nSame = sl.sameInputViews.size();
  appendPod(nSame);
  for (const auto& p : sl.sameInputViews) {
    appendPod(p.first);
    appendPod(p.second);
  }
  const size_t nI = sl.iArgs.size();
  appendPod(nI);
  if (nI > 0) appendBytes(sl.iArgs.data(), nI * sizeof(LongType));
  const size_t nT = sl.tArgs.size();
  appendPod(nT);
  for (double tv : sl.tArgs) appendDouble(tv);
  const size_t nB = sl.bArgs.size();
  appendPod(nB);
  if (nB > 0) appendBytes(sl.bArgs.data(), nB);
  const size_t nD = sl.dArgs.size();
  appendPod(nD);
  if (nD > 0) appendBytes(sl.dArgs.data(), nD * sizeof(DataType));
  const size_t nS = sl.sArgs.size();
  appendPod(nS);
  for (const std::string& sv : sl.sArgs) appendStr(sv);
  const size_t nIn = sl.inputs.size();
  appendPod(nIn);
  for (const kernelspec::SlotOperand& inOp : sl.inputs)
    if (!appendOperand(inOp)) return false;
  const size_t nOut = sl.outputs.size();
  appendPod(nOut);
  for (const kernelspec::SlotOperand& outOp : sl.outputs)
    if (!appendOperand(outOp)) return false;
  appendPod(sl.compilation.runtimeCompilationAllowed);
  appendStr(sl.compilation.runtimeArtifactDirectory);
  appendStr(sl.compilation.artifactOutputDirectory);
  flushBuf();
  if (!flushed) keyOut.clear();
  return true;
}

void copyActiveRowDispatchRuns_(const kernelspec::RowDispatch& src, kernelspec::RowDispatch& dst) {
  const bool fastKind =
      src.kind == kernelspec::RowProgramKind::CAST || src.kind == kernelspec::RowProgramKind::MAP ||
      src.kind == kernelspec::RowProgramKind::REDUCE || src.kind == kernelspec::RowProgramKind::NORM ||
      src.kind == kernelspec::RowProgramKind::LAYOUT || src.kind == kernelspec::RowProgramKind::ROTATION ||
      src.kind == kernelspec::RowProgramKind::ATTENTION || src.kind == kernelspec::RowProgramKind::KV_CACHE_UPDATE ||
      src.kind == kernelspec::RowProgramKind::KV_SCATTER ||
      src.kind == kernelspec::RowProgramKind::KV_SCATTER_DYNAMIC || src.kind == kernelspec::RowProgramKind::FILL ||
      src.kind == kernelspec::RowProgramKind::SCALAR_FILL ||
      src.kind == kernelspec::RowProgramKind::ARITHMETIC_SEQUENCE ||
      src.kind == kernelspec::RowProgramKind::SHAPE_METADATA ||
      src.kind == kernelspec::RowProgramKind::POSITION_BIAS ||
      src.kind == kernelspec::RowProgramKind::CONVOLUTION ||
      src.kind == kernelspec::RowProgramKind::DENSE_RECURRENCE ||
      src.kind == kernelspec::RowProgramKind::RECURRENT_SCAN ||
      src.kind == kernelspec::RowProgramKind::SCAN ||
      src.kind == kernelspec::RowProgramKind::ORDER ||
      src.kind == kernelspec::RowProgramKind::TOKEN_SAMPLER ||
      src.kind == kernelspec::RowProgramKind::TOKEN_FILTER ||
      src.kind == kernelspec::RowProgramKind::ROW_GRAPH ||
      (src.kind == kernelspec::RowProgramKind::MATMUL && !src.matmul.arguments.operandLists);
  const bool fastEligible =
      dst.row == nullptr && dst.kind == kernelspec::RowProgramKind::NATIVE && src.hasProgram() &&
      src.declinedFamily == kernelspec::RowProgramKind::NATIVE &&
      src.compaction.kind == kernelspec::KernelSpec::CompactionKind::NONE && fastKind;
  if (!fastEligible) {
    dst = src;
    return;
  }
  dst.slot = src.slot;
  dst.row = src.row;
  dst.kind = src.kind;
  dst.movementOverride = src.movementOverride;
  dst.programSpec = src.programSpec;
  if (!src.shiftedReads.empty()) dst.shiftedReads = src.shiftedReads;
  if (!src.nativeReason.empty()) dst.nativeReason = src.nativeReason;
  dst.declinedFamily = src.declinedFamily;
  dst.compute = src.compute;
  dst.storage = src.storage;
  if (!src.scalars.empty()) dst.scalars = src.scalars;
  if (!src.integralScalars.empty()) dst.integralScalars = src.integralScalars;
  if (!src.integralScalarSources.empty()) dst.integralScalarSources = src.integralScalarSources;
  if (!src.runtimeState.empty()) dst.runtimeState = src.runtimeState;
  if (!src.runtimeStateContents.empty()) dst.runtimeStateContents = src.runtimeStateContents;
  dst.kernelStatus = src.kernelStatus;
  dst.kernelStatusCode = src.kernelStatusCode;
  if (!src.shapeTableIArgs.empty()) dst.shapeTableIArgs = src.shapeTableIArgs;
  dst.mapReadsShapeTableExtents = src.mapReadsShapeTableExtents;
  dst.randomDrawCount = src.randomDrawCount;
  dst.randomStateSource = src.randomStateSource;
  dst.randomSeedArgument = src.randomSeedArgument;
  dst.randomStreamSource = src.randomStreamSource;
  dst.randomSeedValue = src.randomSeedValue;
  dst.partOutputScratch = src.partOutputScratch;
  if (!src.partMoreResultSinks.empty()) dst.partMoreResultSinks = src.partMoreResultSinks;
  if (!src.partInputRoles.empty()) dst.partInputRoles = src.partInputRoles;
  dst.partArgumentBase = src.partArgumentBase;
  auto copyStagedMatmulFields = [&]() {
    if (!src.matmulParts.empty()) {
      dst.matmulParts.resize(src.matmulParts.size());
      for (size_t pi = 0; pi < src.matmulParts.size(); ++pi) {
        copyActiveRowDispatchRuns_(src.matmulParts[pi], dst.matmulParts[pi]);
      }
    }
    if (!src.matmulCombines.empty()) dst.matmulCombines = src.matmulCombines;
    if (!src.matmulScratchElements.empty()) dst.matmulScratchElements = src.matmulScratchElements;
    if (!src.matmulScratchTypes.empty()) dst.matmulScratchTypes = src.matmulScratchTypes;
    if (!src.matmulSequence.empty()) dst.matmulSequence = src.matmulSequence;
    if (!src.matmulLoops.empty()) dst.matmulLoops = src.matmulLoops;
  };
  switch (src.kind) {
    case kernelspec::RowProgramKind::CAST:
      dst.castPairs = src.castPairs;
      dst.layout = src.layout;
      break;
    case kernelspec::RowProgramKind::MAP:
      dst.map = src.map;
      break;
    case kernelspec::RowProgramKind::REDUCE:
      dst.reduce = src.reduce;
      dst.reduceOutputs = src.reduceOutputs;
      dst.reduceProgram = src.reduceProgram;
      break;
    case kernelspec::RowProgramKind::NORM:
      dst.norm = src.norm;
      dst.normProgram = src.normProgram;
      break;
    case kernelspec::RowProgramKind::LAYOUT:
      dst.layout = src.layout;
      break;
    case kernelspec::RowProgramKind::ROTATION:
      dst.rotation = src.rotation;
      break;
    case kernelspec::RowProgramKind::ATTENTION:
      dst.attention = src.attention;
      break;
    case kernelspec::RowProgramKind::KV_CACHE_UPDATE:
      dst.kvCacheUpdate = src.kvCacheUpdate;
      break;
    case kernelspec::RowProgramKind::KV_SCATTER:
      dst.kvScatter = src.kvScatter;
      break;
    case kernelspec::RowProgramKind::KV_SCATTER_DYNAMIC:
      dst.kvScatterDynamic = src.kvScatterDynamic;
      break;
    case kernelspec::RowProgramKind::FILL:
      dst.fill = src.fill;
      break;
    case kernelspec::RowProgramKind::SCALAR_FILL:
      dst.scalarFill = src.scalarFill;
      break;
    case kernelspec::RowProgramKind::ARITHMETIC_SEQUENCE:
      dst.arithmeticSequence = src.arithmeticSequence;
      break;
    case kernelspec::RowProgramKind::SHAPE_METADATA:
      dst.shapeMetadata = src.shapeMetadata;
      break;
    case kernelspec::RowProgramKind::POSITION_BIAS:
      dst.positionBias = src.positionBias;
      break;
    case kernelspec::RowProgramKind::CONVOLUTION:
      dst.convolution = src.convolution;
      break;
    case kernelspec::RowProgramKind::DENSE_RECURRENCE:
      dst.denseRecurrence = src.denseRecurrence;
      break;
    case kernelspec::RowProgramKind::RECURRENT_SCAN:
      dst.recurrentScan = src.recurrentScan;
      break;
    case kernelspec::RowProgramKind::SCAN:
      dst.scan = src.scan;
      break;
    case kernelspec::RowProgramKind::ORDER:
      dst.order = src.order;
      break;
    case kernelspec::RowProgramKind::TOKEN_SAMPLER:
      dst.tokenSampler = src.tokenSampler;
      break;
    case kernelspec::RowProgramKind::TOKEN_FILTER:
      dst.tokenFilter = src.tokenFilter;
      break;
    case kernelspec::RowProgramKind::ROW_GRAPH:
      copyStagedMatmulFields();
      break;
    case kernelspec::RowProgramKind::MATMUL:
      dst.matmul = src.matmul;
      dst.matmulProgram = src.matmulProgram;
      dst.matmulStrides = src.matmulStrides;
      dst.matmulMatrix = src.matmulMatrix;
      dst.matmulContraction = src.matmulContraction;
      dst.matmulAddressing = src.matmulAddressing;
      copyStagedMatmulFields();
      break;
    default:
      dst = src;
      break;
  }
}

constexpr size_t kMaxPersistentRowDispatchCacheEntries = 512;
constexpr size_t kMaxPersistentRowDispatchCacheBytes = 4 * 1024 * 1024;

struct PersistentRowDispatchCache {
  std::mutex mutex;
  uint64_t oracleStamp = 0;
  size_t totalKeyBytes = 0;
  std::unordered_map<std::string, std::shared_ptr<const kernelspec::RowDispatch>> entries;
};

PersistentRowDispatchCache& persistentRowDispatchCache() {
  static auto* cache = new PersistentRowDispatchCache();
  return *cache;
}

bool deviceProfileEqual_(const kernelspec::DeviceProfile& a, const kernelspec::DeviceProfile& b) {
  if (&a == &b) return true;
  if (a.ordinal != b.ordinal ||
      a.fp16 != b.fp16 || a.bf16 != b.bf16 || a.fp8 != b.fp8 || a.fp64 != b.fp64 ||
      a.int64 != b.int64 || a.int8 != b.int8 || a.storage16 != b.storage16 ||
      a.storage8 != b.storage8 || a.int8Dot != b.int8Dot || a.subgroups != b.subgroups ||
      a.atomics != b.atomics || a.hostMemory != b.hostMemory ||
      a.mapExtentsFromShapeTable != b.mapExtentsFromShapeTable ||
      a.subgroupSize != b.subgroupSize || a.maxWorkgroupSize != b.maxWorkgroupSize ||
      a.maxGroupCountX != b.maxGroupCountX || a.sharedMemoryBytes != b.sharedMemoryBytes ||
      a.fusedWorkingSetBytes != b.fusedWorkingSetBytes || a.registerFileBytes != b.registerFileBytes ||
      a.maxScanTileWidth != b.maxScanTileWidth ||
      a.floatEnvironment.arithmeticPreservesSubnormals != b.floatEnvironment.arithmeticPreservesSubnormals ||
      a.floatEnvironment.comparisonsPreserveSubnormals != b.floatEnvironment.comparisonsPreserveSubnormals ||
      a.floatEnvironment.conversionsPreserveSubnormals != b.floatEnvironment.conversionsPreserveSubnormals ||
      a.floatEnvironment.halfConversionsPreserveSubnormals != b.floatEnvironment.halfConversionsPreserveSubnormals ||
      a.floatEnvironment.bfloat16ConversionsPreserveSubnormals != b.floatEnvironment.bfloat16ConversionsPreserveSubnormals ||
      a.floatEnvironment.preservesSignedZero != b.floatEnvironment.preservesSignedZero ||
      a.floatEnvironment.preservesInfNan != b.floatEnvironment.preservesInfNan ||
      a.engine != b.engine || a.deviceId != b.deviceId || a.acceleratorName != b.acceleratorName ||
      a.storageTypes != b.storageTypes || a.computeTypes != b.computeTypes ||
      a.matrixUnitTypes != b.matrixUnitTypes || a.atomicTypes != b.atomicTypes ||
      a.quantizedFormats != b.quantizedFormats || a.apis.size() != b.apis.size()) {
    return false;
  }
  for (size_t i = 0; i < a.apis.size(); ++i) {
    if (a.apis[i].revision != b.apis[i].revision || a.apis[i].name != b.apis[i].name) return false;
  }
  return true;
}

const std::string& cachedDeviceProfileKey_(const kernelspec::DeviceProfile& dev) {
  auto& cache = gBuildSegmentsMemo.profileKeyCache;
  if (!cache.valid || !deviceProfileEqual_(dev, cache.profile)) {
    cache.profile = dev;
    cache.key = dev.profileKey();
    cache.valid = true;
  }
  return cache.key;
}

inline bool isDefaultFusedChainFast_(const FusedChain& c) {
  return !c.isFusedChainHead && !c.isFusedChainTail && !c.fusedChainHasClip && c.fusedChainLength == 0;
}

void buildPersistentRowDispatchKeyInto(const kernelspec::DeviceProfile& dev, const char* rawData,
                                       size_t rawLen, std::string& out) {
  const std::string& devKey = cachedDeviceProfileKey_(dev);
  const uint8_t recStatus = kernelspec::dispatchRecordsKernelStatus(dev) ? 1 : 0;
  const size_t devLen = devKey.size();
  out.clear();
  out.reserve(sizeof(devLen) + devLen + sizeof(recStatus) + rawLen);
  out.append(reinterpret_cast<const char*>(&devLen), sizeof(devLen));
  out.append(devKey.data(), devLen);
  out.append(reinterpret_cast<const char*>(&recStatus), sizeof(recStatus));
  out.append(rawData, rawLen);
}

void remapCachedRowDispatchIds_(const kernelspec::SlotDescriptor& described,
                                kernelspec::RowDispatch& dst) {
  std::pair<LongType, LongType> idMap[32];
  size_t idMapCount = 0;
  auto recordIdMap = [&](LongType oldId, LongType newId) {
    if (oldId == newId) return;
    for (size_t k = 0; k < idMapCount; ++k) {
      if (idMap[k].first == oldId) return;
    }
    if (idMapCount < 32) {
      idMap[idMapCount++] = {oldId, newId};
    }
  };
  for (size_t i = 0; i < described.inputs.size(); ++i) {
    recordIdMap(dst.slot.inputs[i].id, described.inputs[i].id);
    dst.slot.inputs[i].id = described.inputs[i].id;
  }
  for (size_t o = 0; o < described.outputs.size(); ++o) {
    recordIdMap(dst.slot.outputs[o].id, described.outputs[o].id);
    dst.slot.outputs[o].id = described.outputs[o].id;
  }
  if (idMapCount > 0 && !dst.matmulParts.empty()) {
    auto remapSlotIds = [&](auto&& self, kernelspec::RowDispatch& part) -> void {
      for (kernelspec::SlotOperand& inOp : part.slot.inputs) {
        for (size_t k = 0; k < idMapCount; ++k) {
          if (inOp.id == idMap[k].first) {
            inOp.id = idMap[k].second;
            break;
          }
        }
      }
      for (kernelspec::SlotOperand& outOp : part.slot.outputs) {
        for (size_t k = 0; k < idMapCount; ++k) {
          if (outOp.id == idMap[k].first) {
            outOp.id = idMap[k].second;
            break;
          }
        }
      }
      for (kernelspec::RowDispatch& sub : part.matmulParts) {
        self(self, sub);
      }
    };
    for (kernelspec::RowDispatch& part : dst.matmulParts) {
      remapSlotIds(remapSlotIds, part);
    }
  }
  if (!isDefaultFusedChainFast_(described.fusedChain) || !isDefaultFusedChainFast_(dst.slot.fusedChain)) {
    dst.slot.fusedChain = described.fusedChain;
  }
  if (!deviceProfileEqual_(dst.slot.device, described.device)) {
    dst.slot.device = described.device;
  }
}

void remapCachedRowDispatchFromIdLists_(const LongType* inIds, size_t inCount,
                                        const LongType* outIds, size_t outCount,
                                        kernelspec::RowDispatch& dst) {
  std::pair<LongType, LongType> idMap[32];
  size_t idMapCount = 0;
  auto recordIdMap = [&](LongType oldId, LongType newId) {
    if (oldId == newId) return;
    for (size_t k = 0; k < idMapCount; ++k) {
      if (idMap[k].first == oldId) return;
    }
    if (idMapCount < 32) {
      idMap[idMapCount++] = {oldId, newId};
    }
  };
  for (size_t i = 0; i < inCount; ++i) {
    recordIdMap(dst.slot.inputs[i].id, inIds[i]);
    dst.slot.inputs[i].id = inIds[i];
  }
  for (size_t o = 0; o < outCount; ++o) {
    recordIdMap(dst.slot.outputs[o].id, outIds[o]);
    dst.slot.outputs[o].id = outIds[o];
  }
  if (idMapCount > 0 && !dst.matmulParts.empty()) {
    auto remapSlotIds = [&](auto&& self, kernelspec::RowDispatch& part) -> void {
      for (kernelspec::SlotOperand& inOp : part.slot.inputs) {
        for (size_t k = 0; k < idMapCount; ++k) {
          if (inOp.id == idMap[k].first) {
            inOp.id = idMap[k].second;
            break;
          }
        }
      }
      for (kernelspec::SlotOperand& outOp : part.slot.outputs) {
        for (size_t k = 0; k < idMapCount; ++k) {
          if (outOp.id == idMap[k].first) {
            outOp.id = idMap[k].second;
            break;
          }
        }
      }
      for (kernelspec::RowDispatch& sub : part.matmulParts) {
        self(self, sub);
      }
    };
    for (kernelspec::RowDispatch& part : dst.matmulParts) {
      remapSlotIds(remapSlotIds, part);
    }
  }
}

using RowDispatchMemoMap = std::unordered_map<std::string, std::shared_ptr<const kernelspec::RowDispatch>>;

void dispatchDescribedSlotMemoizedInto(
    const kernelspec::SlotDescriptor& described,
    RowDispatchMemoMap& dispatchMemo,
    std::string& keyBuf, bool eligible, const std::string* keyPrefix,
    kernelspec::RowDispatch& dst, bool populateLocalMemo = true);

// Zero-copy lookup returning a const pointer into `dispatchMemo` or a thread-safe
// shared_ptr from `persistentRowDispatchCache` for single-slot admission checks that
// do not depend on per-slot operand IDs (e.g. kernelLaneSlotRejection).
// Falls back to `ownedOut` via dispatchDescribedSlotMemoizedInto when not eligible
// or when fusedChain is non-default.
const kernelspec::RowDispatch* dispatchDescribedSlotMemoizedConstPtr_(
    const kernelspec::SlotDescriptor& described,
    RowDispatchMemoMap& dispatchMemo,
    std::string& keyBuf, bool eligible, const std::string* keyPrefix,
    kernelspec::RowDispatch& ownedOut,
    std::shared_ptr<const kernelspec::RowDispatch>& borrowedOut) {
  if (eligible && isDefaultFusedChainFast_(described.fusedChain)) {
    const size_t prefixLen = (keyPrefix != nullptr) ? keyPrefix->size() : 0;
    if (prefixLen > 0) {
      keyBuf.insert(0, *keyPrefix);
    }
    auto it = dispatchMemo.find(keyBuf);
    if (it != dispatchMemo.end() && it->second != nullptr &&
        isDefaultFusedChainFast_(it->second->slot.fusedChain) &&
        deviceProfileEqual_(it->second->slot.device, described.device)) {
      borrowedOut = it->second;
      return borrowedOut.get();
    }
    const bool usePersistent =
        described.resolvedRow == nullptr && kernelspec::probeDepth() == 0 &&
        !kernelspec::kernelSpecCensusAbsorbsDefect() &&
        kernelspec::boundEmissionOracleTape() == nullptr &&
        described.compilation.artifactOutputDirectory.empty();
    std::string& persistentDispatchKeyBuf = gBuildSegmentsMemo.scratchPersistentDispatchKeyBuf;
    uint64_t stamp = 0;
    if (usePersistent) {
      buildPersistentRowDispatchKeyInto(described.device, keyBuf.data() + prefixLen,
                                        keyBuf.size() - prefixLen, persistentDispatchKeyBuf);
      stamp = kernelspec::emissionOracleStamp();
      auto& pcache = persistentRowDispatchCache();
      std::lock_guard<std::mutex> lock(pcache.mutex);
      if (pcache.oracleStamp != stamp) {
        pcache.entries.clear();
        pcache.totalKeyBytes = 0;
        pcache.oracleStamp = stamp;
      } else {
        auto pit = pcache.entries.find(persistentDispatchKeyBuf);
        if (pit != pcache.entries.end() && pit->second != nullptr &&
            isDefaultFusedChainFast_(pit->second->slot.fusedChain) &&
            deviceProfileEqual_(pit->second->slot.device, described.device)) {
          borrowedOut = pit->second;
          dispatchMemo.emplace(keyBuf, borrowedOut);
          return borrowedOut.get();
        }
      }
    }
    // Strip prefix before delegating so dispatchDescribedSlotMemoizedInto does not double-insert it.
    if (prefixLen > 0) {
      keyBuf.erase(0, prefixLen);
    }
  }
  dispatchDescribedSlotMemoizedInto(described, dispatchMemo, keyBuf, eligible, keyPrefix, ownedOut);
  return &ownedOut;
}

bool hasPureRuntimeStateForPersistentCache_(const kernelspec::RowDispatch& rd) {
  for (size_t rs = 0; rs < rd.runtimeState.size(); ++rs) {
    const auto content = kernelspec::runtimeStateContent(rd, rs);
    if (content != kernelspec::RuntimeStateContent::SHAPE_TABLE &&
        content != kernelspec::RuntimeStateContent::BOUND_WORDS) {
      return false;
    }
  }
  for (const kernelspec::RowDispatch& part : rd.matmulParts) {
    if (!hasPureRuntimeStateForPersistentCache_(part)) return false;
  }
  return true;
}

void dispatchLaneSlotSharedPtr_(
    const kernelspec::DeviceProfile& device, const GraphBackendRequest& request, NativeSlot* slots,
    int slotIndex, int totalSlots,
    RowDispatchMemoMap& dispatchMemo,
    std::string& keyBuf, std::shared_ptr<const kernelspec::RowDispatch>& outShared,
    bool& outNeedsRemap,
    std::vector<LongType>* savedIdsOut = nullptr,
    uint32_t* savedIdOffsetOut = nullptr,
    uint32_t* savedInCountOut = nullptr,
    uint32_t* savedOutCountOut = nullptr,
    const std::string* keyPrefix = nullptr) {
  outNeedsRemap = false;
  // Zero-alloc TLS dispatchMemo + persistentRowDispatchCache lookup before
  // describeLaneSlotConstPtr_: skips SlotDescriptor + DeviceProfile + shape/stride
  // vector heap copies (and avoids pcache.mutex on TLS hits) for ~95% of repeated
  // transformer layer slots.
  if (slots != nullptr && slotIndex >= 0 && slotIndex < totalSlots &&
      isDefaultFusedChainFast_(slots[slotIndex].fusedChain) &&
      kernelspec::probeDepth() == 0 &&
      !kernelspec::kernelSpecCensusAbsorbsDefect() &&
      kernelspec::boundEmissionOracleTape() == nullptr &&
      request.artifactOutputDirectory.empty() &&
      kernelspec::buildSlotDescKeyFast(device, slots, slotIndex, totalSlots,
                                       request.externalInputShapeInfos,
                                       request.numExternalInputShapeInfos,
                                       request.runtimeCompilationAllowed,
                                       request.runtimeArtifactDirectory,
                                       request.artifactOutputDirectory, keyBuf,
                                       request.liveOutputSlots,
                                       request.numLiveOutputSlots,
                                       request.externalInputOffsets)) {
    auto finishFastHit = [&](const std::shared_ptr<const kernelspec::RowDispatch>& hitPtr) {
      outShared = hitPtr;
      outNeedsRemap = true;
      const auto& w = slots[slotIndex].wiring;
      if (savedIdsOut != nullptr && savedIdOffsetOut != nullptr &&
          savedInCountOut != nullptr && savedOutCountOut != nullptr &&
          hitPtr->slot.inputs.size() == static_cast<size_t>(w.numInputs) &&
          hitPtr->slot.outputs.size() == static_cast<size_t>(w.numOutputs)) {
        *savedIdOffsetOut = static_cast<uint32_t>(savedIdsOut->size());
        *savedInCountOut = static_cast<uint32_t>(w.numInputs);
        *savedOutCountOut = static_cast<uint32_t>(w.numOutputs);
        for (int i = 0; i < w.numInputs; ++i) {
          savedIdsOut->push_back(static_cast<LongType>(w.inputSourceIndices != nullptr ? w.inputSourceIndices[i] : 0));
        }
        for (int k = 0; k < w.numOutputs; ++k) {
          savedIdsOut->push_back(static_cast<LongType>(w.outputSlotIndices != nullptr ? w.outputSlotIndices[k] : -1));
        }
      }
    };
    const size_t prefixLen = (keyPrefix != nullptr) ? keyPrefix->size() : 0;
    std::string* tlsLookupKey = nullptr;
    if (prefixLen > 0) {
      std::string& prefixedKey = gBuildSegmentsMemo.scratchLocalKeyBuf;
      prefixedKey.clear();
      prefixedKey.reserve(prefixLen + keyBuf.size());
      prefixedKey.append(*keyPrefix);
      prefixedKey.append(keyBuf);
      tlsLookupKey = &prefixedKey;
    } else {
      tlsLookupKey = &keyBuf;
    }
    if (!dispatchMemo.empty()) {
      auto dit = dispatchMemo.find(*tlsLookupKey);
      if (dit != dispatchMemo.end() && dit->second != nullptr &&
          isDefaultFusedChainFast_(dit->second->slot.fusedChain) &&
          deviceProfileEqual_(dit->second->slot.device, device)) {
        finishFastHit(dit->second);
        return;
      }
    }
    std::string& persistentDispatchKeyBuf = gBuildSegmentsMemo.scratchPersistentDispatchKeyBuf;
    buildPersistentRowDispatchKeyInto(device, keyBuf.data(), keyBuf.size(), persistentDispatchKeyBuf);
    const uint64_t stamp = kernelspec::emissionOracleStamp();
    auto& pcache = persistentRowDispatchCache();
    std::shared_ptr<const kernelspec::RowDispatch> pcacheHit;
    {
      std::lock_guard<std::mutex> lock(pcache.mutex);
      if (pcache.oracleStamp == stamp) {
        auto pit = pcache.entries.find(persistentDispatchKeyBuf);
        if (pit != pcache.entries.end() && pit->second != nullptr &&
            isDefaultFusedChainFast_(pit->second->slot.fusedChain) &&
            deviceProfileEqual_(pit->second->slot.device, device)) {
          pcacheHit = pit->second;
        }
      }
    }
    if (pcacheHit != nullptr) {
      if (prefixLen > 0) {
        dispatchMemo.emplace(*tlsLookupKey, pcacheHit);
      }
      finishFastHit(pcacheHit);
      return;
    }
  }
  kernelspec::SlotDescriptor describedOwned;
  const kernelspec::SlotDescriptor& described =
      *describeLaneSlotConstPtr_(device, request, slots, slotIndex, totalSlots, describedOwned);
  const bool eligible = buildLaneSlotDescKey(described, keyBuf);
  const bool usePersistent =
      eligible && isDefaultFusedChainFast_(described.fusedChain) &&
      described.resolvedRow == nullptr && kernelspec::probeDepth() == 0 &&
      !kernelspec::kernelSpecCensusAbsorbsDefect() &&
      kernelspec::boundEmissionOracleTape() == nullptr &&
      described.compilation.artifactOutputDirectory.empty();
  std::string& persistentDispatchKeyBuf = gBuildSegmentsMemo.scratchPersistentDispatchKeyBuf;
  uint64_t stamp = 0;
  if (usePersistent) {
    const size_t prefixLen = (keyPrefix != nullptr) ? keyPrefix->size() : 0;
    std::string* tlsLookupKey = nullptr;
    if (prefixLen > 0) {
      std::string& prefixedKey = gBuildSegmentsMemo.scratchLocalKeyBuf;
      prefixedKey.clear();
      prefixedKey.reserve(prefixLen + keyBuf.size());
      prefixedKey.append(*keyPrefix);
      prefixedKey.append(keyBuf);
      tlsLookupKey = &prefixedKey;
    } else {
      tlsLookupKey = &keyBuf;
    }
    auto finishDescribedHit = [&](const std::shared_ptr<const kernelspec::RowDispatch>& hitPtr) {
      outShared = hitPtr;
      outNeedsRemap = true;
      if (savedIdsOut != nullptr && savedIdOffsetOut != nullptr &&
          savedInCountOut != nullptr && savedOutCountOut != nullptr &&
          hitPtr->slot.inputs.size() == described.inputs.size() &&
          hitPtr->slot.outputs.size() == described.outputs.size()) {
        *savedIdOffsetOut = static_cast<uint32_t>(savedIdsOut->size());
        *savedInCountOut = static_cast<uint32_t>(described.inputs.size());
        *savedOutCountOut = static_cast<uint32_t>(described.outputs.size());
        for (const auto& inOp : described.inputs) savedIdsOut->push_back(inOp.id);
        for (const auto& outOp : described.outputs) savedIdsOut->push_back(outOp.id);
      }
    };
    if (!dispatchMemo.empty()) {
      auto dit = dispatchMemo.find(*tlsLookupKey);
      if (dit != dispatchMemo.end() && dit->second != nullptr &&
          isDefaultFusedChainFast_(dit->second->slot.fusedChain) &&
          deviceProfileEqual_(dit->second->slot.device, described.device)) {
        finishDescribedHit(dit->second);
        return;
      }
    }
    buildPersistentRowDispatchKeyInto(described.device, keyBuf.data(), keyBuf.size(),
                                      persistentDispatchKeyBuf);
    stamp = kernelspec::emissionOracleStamp();
    auto& pcache = persistentRowDispatchCache();
    std::shared_ptr<const kernelspec::RowDispatch> pcacheHit;
    {
      std::lock_guard<std::mutex> lock(pcache.mutex);
      if (pcache.oracleStamp != stamp) {
        pcache.entries.clear();
        pcache.totalKeyBytes = 0;
        pcache.oracleStamp = stamp;
      } else {
        auto pit = pcache.entries.find(persistentDispatchKeyBuf);
        if (pit != pcache.entries.end() && pit->second != nullptr &&
            isDefaultFusedChainFast_(pit->second->slot.fusedChain) &&
            deviceProfileEqual_(pit->second->slot.device, described.device)) {
          pcacheHit = pit->second;
        }
      }
    }
    if (pcacheHit != nullptr) {
      if (prefixLen > 0) {
        dispatchMemo.emplace(*tlsLookupKey, pcacheHit);
      }
      finishDescribedHit(pcacheHit);
      return;
    }
    auto computed = std::make_shared<kernelspec::RowDispatch>(kernelspec::dispatchSlot(described));
    if (computed->compaction.kind == kernelspec::KernelSpec::CompactionKind::NONE &&
        computed->slot.inputs.size() == described.inputs.size() &&
        computed->slot.outputs.size() == described.outputs.size() &&
        hasPureRuntimeStateForPersistentCache_(*computed) &&
        !persistentDispatchKeyBuf.empty() &&
        persistentDispatchKeyBuf.size() <= kMaxPersistentRowDispatchCacheBytes) {
      {
        std::lock_guard<std::mutex> lock(pcache.mutex);
        if (pcache.oracleStamp == stamp) {
          if (pcache.entries.size() >= kMaxPersistentRowDispatchCacheEntries ||
              pcache.totalKeyBytes + persistentDispatchKeyBuf.size() > kMaxPersistentRowDispatchCacheBytes) {
            pcache.entries.clear();
            pcache.totalKeyBytes = 0;
          }
          auto [pins, pinserted] = pcache.entries.emplace(persistentDispatchKeyBuf, computed);
          if (pinserted) {
            pcache.totalKeyBytes += persistentDispatchKeyBuf.size();
          }
        }
      }
      if (prefixLen > 0) {
        dispatchMemo.emplace(*tlsLookupKey, computed);
      }
    }
    outShared = std::move(computed);
    return;
  }
  auto owned = std::make_shared<kernelspec::RowDispatch>();
  dispatchDescribedSlotMemoizedInto(described, dispatchMemo, keyBuf, eligible, keyPrefix, *owned, false);
  outShared = std::move(owned);
}

void dispatchDescribedSlotMemoizedInto(
    const kernelspec::SlotDescriptor& described,
    RowDispatchMemoMap& dispatchMemo,
    std::string& keyBuf, bool eligible, const std::string* keyPrefix,
    kernelspec::RowDispatch& dst, bool populateLocalMemo) {
  const size_t prefixLen = (keyPrefix != nullptr) ? keyPrefix->size() : 0;
  if (eligible) {
    if (prefixLen > 0) {
      keyBuf.insert(0, *keyPrefix);
    }
    if (populateLocalMemo || !dispatchMemo.empty()) {
      auto it = dispatchMemo.find(keyBuf);
      if (it != dispatchMemo.end() && it->second != nullptr) {
        copyActiveRowDispatchRuns_(*it->second, dst);
        remapCachedRowDispatchIds_(described, dst);
        return;
      }
    }
  }

  const bool usePersistent =
      eligible && described.resolvedRow == nullptr && kernelspec::probeDepth() == 0 &&
      !kernelspec::kernelSpecCensusAbsorbsDefect() &&
      kernelspec::boundEmissionOracleTape() == nullptr &&
      described.compilation.artifactOutputDirectory.empty();
  std::string& persistentDispatchKeyBuf = gBuildSegmentsMemo.scratchPersistentDispatchKeyBuf;
  uint64_t stamp = 0;
  if (usePersistent) {
    buildPersistentRowDispatchKeyInto(described.device, keyBuf.data() + prefixLen,
                                      keyBuf.size() - prefixLen, persistentDispatchKeyBuf);
    stamp = kernelspec::emissionOracleStamp();
    auto& pcache = persistentRowDispatchCache();
    std::shared_ptr<const kernelspec::RowDispatch> pcacheHit;
    {
      std::lock_guard<std::mutex> lock(pcache.mutex);
      if (pcache.oracleStamp != stamp) {
        pcache.entries.clear();
        pcache.totalKeyBytes = 0;
        pcache.oracleStamp = stamp;
      } else {
        auto pit = pcache.entries.find(persistentDispatchKeyBuf);
        if (pit != pcache.entries.end() && pit->second != nullptr) {
          pcacheHit = pit->second;
        }
      }
    }
    if (pcacheHit != nullptr) {
      if (populateLocalMemo) {
        dispatchMemo.emplace(keyBuf, pcacheHit);
      }
      copyActiveRowDispatchRuns_(*pcacheHit, dst);
      remapCachedRowDispatchIds_(described, dst);
      return;
    }
  }

  dst = kernelspec::dispatchSlot(described);
  if (eligible && dst.compaction.kind == kernelspec::KernelSpec::CompactionKind::NONE &&
      dst.slot.inputs.size() == described.inputs.size() &&
      dst.slot.outputs.size() == described.outputs.size()) {
    if (hasPureRuntimeStateForPersistentCache_(dst)) {
      std::shared_ptr<const kernelspec::RowDispatch> sharedVal;
      auto ensureSharedVal = [&]() -> const std::shared_ptr<const kernelspec::RowDispatch>& {
        if (sharedVal == nullptr) {
          auto ownedVal = std::make_shared<kernelspec::RowDispatch>();
          copyActiveRowDispatchRuns_(dst, *ownedVal);
          sharedVal = std::move(ownedVal);
        }
        return sharedVal;
      };
      if (usePersistent && !persistentDispatchKeyBuf.empty()) {
        auto& pcache = persistentRowDispatchCache();
        std::lock_guard<std::mutex> lock(pcache.mutex);
        if (pcache.oracleStamp == stamp) {
          if (pcache.entries.size() >= kMaxPersistentRowDispatchCacheEntries ||
              pcache.totalKeyBytes + persistentDispatchKeyBuf.size() > kMaxPersistentRowDispatchCacheBytes) {
            pcache.entries.clear();
            pcache.totalKeyBytes = 0;
          }
          if (persistentDispatchKeyBuf.size() <= kMaxPersistentRowDispatchCacheBytes) {
            auto [pins, pinserted] = pcache.entries.emplace(persistentDispatchKeyBuf, nullptr);
            if (pinserted) {
              pins->second = ensureSharedVal();
              pcache.totalKeyBytes += persistentDispatchKeyBuf.size();
            } else if (pins->second != nullptr) {
              sharedVal = pins->second;
            }
          }
        }
      }
      if (populateLocalMemo) {
        dispatchMemo.emplace(keyBuf, ensureSharedVal());
      }
    }
  }
}

kernelspec::RowDispatch dispatchDescribedSlotMemoized(
    const kernelspec::SlotDescriptor& described,
    RowDispatchMemoMap& dispatchMemo,
    std::string& keyBuf, bool eligible, const std::string* keyPrefix = nullptr) {
  kernelspec::RowDispatch out;
  dispatchDescribedSlotMemoizedInto(described, dispatchMemo, keyBuf, eligible, keyPrefix, out);
  return out;
}

void dispatchLaneSlotMemoizedInto(
    const kernelspec::DeviceProfile& device, const GraphBackendRequest& request, NativeSlot* slots,
    int slotIndex, int totalSlots, RowDispatchMemoMap& dispatchMemo,
    std::string& keyBuf, const std::string* keyPrefix, kernelspec::RowDispatch& dst,
    bool populateLocalMemo = true) {
  kernelspec::SlotDescriptor describedOwned;
  const kernelspec::SlotDescriptor& described =
      *describeLaneSlotConstPtr_(device, request, slots, slotIndex, totalSlots, describedOwned);
  const bool eligible = buildLaneSlotDescKey(described, keyBuf);
  dispatchDescribedSlotMemoizedInto(described, dispatchMemo, keyBuf, eligible, keyPrefix, dst,
                                    populateLocalMemo);
}

kernelspec::RowDispatch dispatchLaneSlotMemoized(
    const kernelspec::DeviceProfile& device, const GraphBackendRequest& request, NativeSlot* slots,
    int slotIndex, int totalSlots, RowDispatchMemoMap& dispatchMemo,
    std::string& keyBuf, const std::string* keyPrefix = nullptr) {
  kernelspec::RowDispatch out;
  dispatchLaneSlotMemoizedInto(device, request, slots, slotIndex, totalSlots, dispatchMemo, keyBuf, keyPrefix, out);
  return out;
}

// Small per-thread fail-fast witness table remembering the most recent rejected
// slot for a (slots, engine) pair, plus a per-engine op-identity hint for fresh
// plans (e.g. decode after prefill). Never trusted blindly: every candidate slot
// is ALWAYS re-dispatched and re-admitted live against the current request/shapes.
// When the same segment or a fresh plan is checked on an engine that cannot lower
// an op in the range (e.g. OpenVINO on causal_conv1d_with_prefix), probing the
// witness first rejects in O(1) (~20 us) instead of scanning 1,500+ prefix slots
// (~10 ms) every time.
struct LastRejectWitnessEntry {
  const NativeSlot* slots = nullptr;
  std::string engine;
  int slot = -1;
  bool needsProbe = false;
};
constexpr size_t kLastRejectWitnessCap = 8;

// Per-range reject witness ring so multi-segment plans (e.g. 100+ segments in a
// vision encoder) do not clobber each other's single (slots, engine) slot.
// Every candidate is ALWAYS re-dispatched and re-admitted live against the
// current request/shapes (never trusted blindly).
struct LastRangeRejectWitnessEntry {
  const NativeSlot* slots = nullptr;
  std::string engine;
  int start = -1;
  int end = -1;
  int slot = -1;
  bool needsProbe = false;
  bool rangeChainOnly = false;
};
constexpr size_t kLastRangeRejectWitnessCap = 64;

struct LastRejectOpHintEntry {
  std::string engine;
  LongType opHash = 0;
  std::string opName;
  bool needsProbe = false;
};
constexpr size_t kLastRejectOpHintCap = 8;

struct RejectWitnessTls {
  LastRejectWitnessEntry lastRejectWitness[kLastRejectWitnessCap];
  size_t lastRejectWitnessCursor = 0;
  LastRangeRejectWitnessEntry lastRangeRejectWitness[kLastRangeRejectWitnessCap];
  size_t lastRangeRejectWitnessCursor = 0;
  LastRejectOpHintEntry lastRejectOpHints[kLastRejectOpHintCap];
  size_t lastRejectOpHintCursor = 0;
};
thread_local RejectWitnessTls gRejectWitnessTls;

int lookupLastRangeRejectWitness(const NativeSlot* slots, const char* engine, int start, int end,
                                 bool allowRangeChainOnly, bool& needsProbeOut) {
  needsProbeOut = false;
  if (slots == nullptr || engine == nullptr || start < 0 || end < start) return -1;
  const auto& ring = gRejectWitnessTls.lastRangeRejectWitness;
  for (size_t i = 0; i < kLastRangeRejectWitnessCap; ++i) {
    const auto& e = ring[i];
    if (e.slots == slots && e.start == start && e.end == end && e.engine == engine) {
      if (e.rangeChainOnly && !allowRangeChainOnly) return -1;
      needsProbeOut = e.needsProbe;
      return e.slot;
    }
  }
  return -1;
}

void recordLastRangeRejectWitness(const NativeSlot* slots, const char* engine, int start, int end, int slot,
                                  bool needsProbe, bool rangeChainOnly) {
  if (slots == nullptr || engine == nullptr || start < 0 || end < start || slot < start || slot > end) return;
  auto& wt = gRejectWitnessTls;
  for (size_t i = 0; i < kLastRangeRejectWitnessCap; ++i) {
    auto& e = wt.lastRangeRejectWitness[i];
    if (e.slots == slots && e.start == start && e.end == end && e.engine == engine) {
      e.slot = slot;
      e.needsProbe = needsProbe;
      e.rangeChainOnly = rangeChainOnly;
      return;
    }
  }
  auto& e = wt.lastRangeRejectWitness[wt.lastRangeRejectWitnessCursor % kLastRangeRejectWitnessCap];
  ++wt.lastRangeRejectWitnessCursor;
  e.slots = slots;
  e.engine = engine;
  e.start = start;
  e.end = end;
  e.slot = slot;
  e.needsProbe = needsProbe;
  e.rangeChainOnly = rangeChainOnly;
}

int lookupLastRejectWitness(const NativeSlot* slots, const char* engine, bool& needsProbeOut) {
  needsProbeOut = false;
  if (slots == nullptr || engine == nullptr) return -1;
  const auto& ring = gRejectWitnessTls.lastRejectWitness;
  for (size_t i = 0; i < kLastRejectWitnessCap; ++i) {
    if (ring[i].slots == slots && ring[i].engine == engine) {
      needsProbeOut = ring[i].needsProbe;
      return ring[i].slot;
    }
  }
  return -1;
}

bool lookupLastRejectOpHint(const char* engine, LongType& opHashOut, std::string& opNameOut, bool& needsProbeOut) {
  if (engine == nullptr) return false;
  const auto& hints = gRejectWitnessTls.lastRejectOpHints;
  for (size_t i = 0; i < kLastRejectOpHintCap; ++i) {
    if (hints[i].engine == engine && !hints[i].opName.empty()) {
      opHashOut = hints[i].opHash;
      opNameOut = hints[i].opName;
      needsProbeOut = hints[i].needsProbe;
      return true;
    }
  }
  return false;
}

void recordLastRejectWitness(const NativeSlot* slots, const char* engine, int slot, bool needsProbe = false,
                             int rangeStart = -1, int rangeEnd = -1) {
  if (slots == nullptr || engine == nullptr || slot < 0) return;
  if (rangeStart >= 0 && rangeEnd >= rangeStart) {
    recordLastRangeRejectWitness(slots, engine, rangeStart, rangeEnd, slot, needsProbe, false);
  }
  auto& wt = gRejectWitnessTls;
  bool updated = false;
  for (size_t i = 0; i < kLastRejectWitnessCap; ++i) {
    if (wt.lastRejectWitness[i].slots == slots && wt.lastRejectWitness[i].engine == engine) {
      wt.lastRejectWitness[i].slot = slot;
      wt.lastRejectWitness[i].needsProbe = needsProbe;
      updated = true;
      break;
    }
  }
  if (!updated) {
    auto& e = wt.lastRejectWitness[wt.lastRejectWitnessCursor % kLastRejectWitnessCap];
    ++wt.lastRejectWitnessCursor;
    e.slots = slots;
    e.engine = engine;
    e.slot = slot;
    e.needsProbe = needsProbe;
  }
  const std::string& opName = slots[slot].ident.opName;
  if (!opName.empty()) {
    const LongType opHash = slots[slot].ident.opHash;
    for (size_t i = 0; i < kLastRejectOpHintCap; ++i) {
      if (wt.lastRejectOpHints[i].engine == engine) {
        wt.lastRejectOpHints[i].opHash = opHash;
        wt.lastRejectOpHints[i].opName = opName;
        wt.lastRejectOpHints[i].needsProbe = needsProbe;
        return;
      }
    }
    auto& h = wt.lastRejectOpHints[wt.lastRejectOpHintCursor % kLastRejectOpHintCap];
    ++wt.lastRejectOpHintCursor;
    h.engine = engine;
    h.opHash = opHash;
    h.opName = opName;
    h.needsProbe = needsProbe;
  }
}

int findRejectWitnessCandidate(const NativeSlot* slots, const char* engine, int firstToCheck, int end,
                               bool& needsProbeOut, int rangeStart = -1) {
  if (rangeStart >= 0) {
    const int ranged = lookupLastRangeRejectWitness(slots, engine, rangeStart, end, false, needsProbeOut);
    if (ranged >= firstToCheck && ranged <= end) return ranged;
  }
  const int direct = lookupLastRejectWitness(slots, engine, needsProbeOut);
  if (direct > firstToCheck && direct <= end) return direct;
  LongType hintHash = 0;
  std::string hintName;
  bool hintProbe = false;
  if (lookupLastRejectOpHint(engine, hintHash, hintName, hintProbe)) {
    for (int s = firstToCheck; s <= end; ++s) {
      if (slots[s].ident.opHash == hintHash && slots[s].ident.opName == hintName) {
        needsProbeOut = hintProbe;
        return s;
      }
    }
  }
  return -1;
}

// Mirror of RowDispatchRange.cpp's structural preconditions for planDispatchRange()
// so kernel lanes that must lower a multi-slot range into a single DispatchRangePlan
// (NVRTC, PTX, CPU-MLIR, Vulkan, Hexagon) reject incompatible ranges in O(1) slots
// instead of dispatching and copying 100-300+ RowDispatch objects before calling
// laneRangeAdmissionRejection().
bool isFastChainableCast_(const kernelspec::RowDispatch& d) {
  return d.kind == kernelspec::RowProgramKind::CAST &&
         d.layout.storageAction == kernelspec::LayoutStorageAction::LOGICAL &&
         d.castPairs.size() == 1 && d.slot.inputs.size() == 1 && d.slot.outputs.size() == 1 &&
         d.castPairs[0].source == 0 && d.slot.inputs[0].shape == d.slot.outputs[0].shape &&
         d.slot.outputs[0].elements() > 0;
}

bool exprGraphAddressesMemberInputsDirectly_(const kernelspec::ExprGraph& graph) {
  const auto& nodes = graph.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    const kernelspec::ExprOp op = nodes[i].op;
    if (op == kernelspec::ExprOp::INPUT_GATHER || op == kernelspec::ExprOp::INPUT_LAST_AXIS_AT ||
        op == kernelspec::ExprOp::INPUT_EXTENT) {
      return true;
    }
    if (op == kernelspec::ExprOp::BOUNDED_LOOP &&
        exprGraphAddressesMemberInputsDirectly_(graph.loopBody(static_cast<int32_t>(i)).body)) {
      return true;
    }
  }
  return false;
}

std::string checkPlanDispatchRangeHead_(const kernelspec::RowDispatch& first, std::vector<LongType>& chainSpaceOut) {
  if (!first.hasProgram()) {
    return first.nativeReason.empty() ? "a range member has no program" : first.nativeReason;
  }
  if (kernelspec::dispatchDrawsRuntimeState(first)) {
    return "a stateful draw needs its own ordered dispatch";
  }
  if (first.kernelStatusCode != 0) {
    return "a member that claims the kernel status record runs as its own dispatch";
  }
  if (first.kind == kernelspec::RowProgramKind::MAP && first.map.invocation.spec != nullptr &&
      exprGraphAddressesMemberInputsDirectly_(first.map.invocation.spec->body)) {
    return "a MAP reading member-local inputs via INPUT_GATHER/INPUT_EXTENT runs as its own dispatch";
  }
  if (first.kind == kernelspec::RowProgramKind::REDUCE || kernelspec::stagesAsMatmul(first.kind)) {
    if (first.slot.outputs.size() != 1) {
      return "a staged producer needs one output for a MAP epilogue";
    }
    chainSpaceOut = first.slot.outputs.front().shape;
    return "";
  }
  if (isFastChainableCast_(first)) {
    chainSpaceOut = first.slot.outputs.front().shape;
    return "";
  }
  if (first.kind == kernelspec::RowProgramKind::MAP) {
    for (const auto& output : first.map.outputs) {
      if ((output.summed && !output.sumAxes.empty()) || output.shape != first.map.space) {
        return "a chained MAP must write its whole index space without a fold";
      }
    }
    chainSpaceOut = first.map.space;
    return "";
  }
  return "the range starts with neither a positions MAP nor a REDUCE/CONTRACT producer";
}

std::string checkPlanDispatchRangeMember_(const kernelspec::RowDispatch& d, int firstDeviceOrdinal,
                                          const std::vector<LongType>& chainSpace) {
  if (!d.hasProgram()) {
    return d.nativeReason.empty() ? "a range member has no program" : d.nativeReason;
  }
  if (kernelspec::dispatchDrawsRuntimeState(d)) {
    return "a stateful draw needs its own ordered dispatch";
  }
  if (d.kernelStatusCode != 0) {
    return "a member that claims the kernel status record runs as its own dispatch";
  }
  if (d.kind == kernelspec::RowProgramKind::MAP && d.map.invocation.spec != nullptr &&
      exprGraphAddressesMemberInputsDirectly_(d.map.invocation.spec->body)) {
    return "a MAP reading member-local inputs via INPUT_GATHER/INPUT_EXTENT runs as its own dispatch";
  }
  if (d.slot.device.ordinal != firstDeviceOrdinal) {
    return "range members have different device profiles";
  }
  if (isFastChainableCast_(d)) {
    if (d.slot.outputs.front().shape != chainSpace) {
      return "every chained member must be a MAP over the producer's output space";
    }
    return "";
  }
  if (d.kind != kernelspec::RowProgramKind::MAP || d.map.space != chainSpace) {
    return "every chained member must be a MAP over the producer's output space";
  }
  for (const auto& output : d.map.outputs) {
    if ((output.summed && !output.sumAxes.empty()) || output.shape != chainSpace) {
      return "a chained MAP must write its whole index space without a fold";
    }
  }
  return "";
}

std::string checkShapeTableRangeRejection_(const kernelspec::RowDispatch& d, size_t memberIdx, const char* engine) {
  for (size_t state = 0; state < d.runtimeState.size(); ++state) {
    if (kernelspec::runtimeStateContent(d, state) == kernelspec::RuntimeStateContent::SHAPE_TABLE) {
      const std::string name = d.slot.opName.empty() ? "op" : d.slot.opName;
      return "member " + std::to_string(memberIdx) + " (" + name + ") carries a SHAPE_TABLE, which " +
             std::string(engine) + " binds only per dispatch (LaneTableTraits::bindsRangeShapeTable, ADR-0194 R1)";
    }
  }
  return "";
}

std::string checkIncrementalWorkingSet_(const kernelspec::RowDispatch& d, const kernelspec::DeviceProfile& device,
                                        uint64_t& workingSetBytes) {
  if (device.fusedWorkingSetBytes <= 0) return "";
  const uint64_t limit = static_cast<uint64_t>(device.fusedWorkingSetBytes);
  for (const kernelspec::SlotOperand& output : d.slot.outputs) {
    uint64_t elements = 1;
    for (LongType dim : output.shape) {
      if (dim < 0) return "working-set shape has a negative extent";
      if (dim != 0 && elements > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(dim)) {
        return "working-set element count overflows";
      }
      elements *= static_cast<uint64_t>(dim);
    }
    const uint64_t width = DataTypeUtils::sizeOfElement(output.type);
    if (width == 0 ||
        (elements != 0 && width > (std::numeric_limits<uint64_t>::max() - workingSetBytes) / elements)) {
      return "working-set byte count overflows or has an unknown storage width";
    }
    workingSetBytes += elements * width;
  }
  if (workingSetBytes > limit) {
    return "the estimated working set of " + std::to_string(workingSetBytes / 1024) + "KB exceeds the " +
           std::to_string(limit / 1024) + "KB " + device.deviceId + " capacity";
  }
  return "";
}

// Fast O(N) prescreen for provisional whole-range admission: when a slot in
// [first, end] reads an external input (src < 0) that has no recorded shape in
// request.externalInputShapeInfos, describeSlot (which runs with externalInputs=nullptr)
// is guaranteed to fail with "has no recorded shape". Rejecting before walking
// 100+ static-shape constant prefix slots cuts provisional multi-engine admission
// from ~27 ms to <0.02 ms.
const BuildSegmentsInputShapeReachability* ensureBuildSegmentsInputShapeReachability_(
    const NativeSlot* slots, int nSlots, const GraphBackendRequest& request) {
  if (gBuildSegmentsMemo.depth <= 0 || gBuildSegmentsMemo.slots != slots || slots == nullptr || nSlots <= 0 ||
      !request.artifactOutputDirectory.empty()) {
    return nullptr;
  }
  auto& reach = gBuildSegmentsMemo.inputShapeReachability;
  if (reach.valid && reach.nSlots == nSlots &&
      reach.externalInputShapeInfos == request.externalInputShapeInfos &&
      reach.numExternalInputShapeInfos == request.numExternalInputShapeInfos &&
      reach.liveOutputSlots == request.liveOutputSlots &&
      reach.numLiveOutputSlots == request.numLiveOutputSlots &&
      reach.slotInputsShaped.size() == static_cast<size_t>(nSlots)) {
    return &reach;
  }
  int maxOutSlot = -1;
  for (int s = 0; s < nSlots; ++s) {
    const auto& w = slots[s].wiring;
    if (w.outputSlotIndices == nullptr) continue;
    for (int o = 0; o < w.numOutputs; ++o) {
      if (w.outputSlotIndices[o] > maxOutSlot) maxOutSlot = w.outputSlotIndices[o];
    }
  }
  std::vector<uint8_t> outHasShape(static_cast<size_t>(maxOutSlot + 1), 0);
  std::vector<int> outProducer(static_cast<size_t>(maxOutSlot + 1), -1);
  for (int s = 0; s < nSlots; ++s) {
    const auto& w = slots[s].wiring;
    if (w.outputSlotIndices == nullptr) continue;
    for (int o = 0; o < w.numOutputs; ++o) {
      const int outId = w.outputSlotIndices[o];
      if (outId >= 0 && outId <= maxOutSlot && s > outProducer[static_cast<size_t>(outId)]) {
        outProducer[static_cast<size_t>(outId)] = s;
      }
    }
  }
  if (request.liveOutputSlots != nullptr && request.numLiveOutputSlots > 0) {
    const int lim = std::min(maxOutSlot + 1, request.numLiveOutputSlots);
    for (int outId = 0; outId < lim; ++outId) {
      NDArray* arr = request.liveOutputSlots[outId];
      if (arr != nullptr && arr->hasValidShapeInfo()) {
        outHasShape[static_cast<size_t>(outId)] = 1;
      }
    }
  }
  reach.slotInputsShaped.assign(static_cast<size_t>(nSlots), 0);
  reach.slotFirstUnshapedInput.assign(static_cast<size_t>(nSlots), {-1, 0});
  for (int s = 0; s < nSlots; ++s) {
    const NativeSlot& sl = slots[s];
    bool allIn = true;
    int badIn = -1;
    int badSrc = 0;
    for (int i = 0; i < sl.wiring.numInputs; ++i) {
      const int src = sl.wiring.inputSourceIndices != nullptr ? sl.wiring.inputSourceIndices[i] : 0;
      bool shaped = false;
      if (src < 0) {
        const int extIdx = -(src + 1);
        shaped = request.externalInputShapeInfos != nullptr && extIdx >= 0 &&
                 extIdx < request.numExternalInputShapeInfos &&
                 request.externalInputShapeInfos[extIdx] != nullptr;
      } else if (request.liveOutputSlots != nullptr && src < request.numLiveOutputSlots &&
                 request.liveOutputSlots[src] != nullptr && request.liveOutputSlots[src]->hasValidShapeInfo()) {
        shaped = true;
      } else if (src <= maxOutSlot) {
        // Sound over-approximation for non-topological/loop back-edges: if any producer has
        // index >= s, treat as shaped so we never falsely skip a slot whose shape resolves.
        shaped = outHasShape[static_cast<size_t>(src)] != 0 || outProducer[static_cast<size_t>(src)] >= s;
      }
      if (!shaped) {
        allIn = false;
        badIn = i;
        badSrc = src;
        break;
      }
    }
    reach.slotInputsShaped[static_cast<size_t>(s)] = allIn ? 1 : 0;
    reach.slotFirstUnshapedInput[static_cast<size_t>(s)] = {badIn, badSrc};
    if (sl.wiring.outputSlotIndices != nullptr) {
      const bool hasStaticAll =
          sl.shapeCache.staticOutputShapeInfos.size() >= static_cast<size_t>(sl.wiring.numOutputs);
      const bool canInfer = allIn && sl.ident.op != nullptr && !sl.hasValueDependentShape();
      for (int o = 0; o < sl.wiring.numOutputs; ++o) {
        const int outId = sl.wiring.outputSlotIndices[o];
        if (outId < 0 || outId > maxOutSlot || outHasShape[static_cast<size_t>(outId)] != 0) continue;
        const bool hasCached = static_cast<size_t>(o) < sl.shapeCache.cachedOutputShapes.size() &&
                               sl.shapeCache.cachedOutputShapes[static_cast<size_t>(o)] != nullptr;
        const bool hasStatic = hasStaticAll && !sl.shapeCache.staticOutputShapeInfos[static_cast<size_t>(o)].empty();
        if (hasCached || hasStatic || canInfer) outHasShape[static_cast<size_t>(outId)] = 1;
      }
    }
  }
  reach.nSlots = nSlots;
  reach.externalInputShapeInfos = request.externalInputShapeInfos;
  reach.numExternalInputShapeInfos = request.numExternalInputShapeInfos;
  reach.liveOutputSlots = request.liveOutputSlots;
  reach.numLiveOutputSlots = request.numLiveOutputSlots;
  reach.valid = true;
  return &reach;
}

std::string firstUnrecordedExternalInputRejection(const GraphBackendRequest& request,
                                                  const kernelspec::DeviceProfile& device,
                                                  const NativeSlot* slots, int first, int end,
                                                  int& outRejectSlot) {
  outRejectSlot = -1;
  const int nSlots = request.totalSlots > 0 ? request.totalSlots : (end + 1);
  const BuildSegmentsInputShapeReachability* reach =
      ensureBuildSegmentsInputShapeReachability_(slots, nSlots, request);
  for (int s = first; s <= end; ++s) {
    if (slots[s].targetDeviceId >= 0 && slots[s].targetDeviceId != device.ordinal) {
      outRejectSlot = s;
      return "slot " + std::to_string(s) + " is placed on another device";
    }
    if (reach != nullptr && static_cast<size_t>(s) < reach->slotInputsShaped.size()) {
      if (!reach->slotInputsShaped[static_cast<size_t>(s)]) {
        const auto bad = reach->slotFirstUnshapedInput[static_cast<size_t>(s)];
        outRejectSlot = s;
        return "slot " + std::to_string(s) + ": input " + std::to_string(bad.first) + " (source " +
               std::to_string(bad.second) + ") has no recorded shape";
      }
      continue;
    }
    const auto& w = slots[s].wiring;
    if (w.inputSourceIndices == nullptr) continue;
    for (int i = 0; i < w.numInputs; ++i) {
      const int src = w.inputSourceIndices[i];
      if (src >= 0) continue;
      const int extIdx = -(src + 1);
      if (request.externalInputShapeInfos == nullptr || extIdx < 0 ||
          extIdx >= request.numExternalInputShapeInfos ||
          request.externalInputShapeInfos[extIdx] == nullptr) {
        outRejectSlot = s;
        return "slot " + std::to_string(s) + ": input " + std::to_string(i) + " (source " +
               std::to_string(src) + ") has no recorded shape";
      }
    }
  }
  return "";
}

constexpr size_t kMaxPersistentLaneAdmitCacheEntries = 4096;
constexpr size_t kMaxPersistentLaneAdmitCacheBytes = 8 * 1024 * 1024;

struct PersistentLaneAdmitCache {
  std::mutex mutex;
  uint64_t oracleStamp = 0;
  size_t totalKeyBytes = 0;
  std::unordered_map<std::string, LaneMemberMemoValue> entries;
};

PersistentLaneAdmitCache& persistentLaneAdmitCache() {
  static auto* cache = new PersistentLaneAdmitCache();
  return *cache;
}

struct PersistentSlotDescAdmitCache {
  std::mutex mutex;
  uint64_t oracleStamp = 0;
  size_t totalKeyBytes = 0;
  std::unordered_map<std::string, SlotDescAdmitValue> entries;
};

PersistentSlotDescAdmitCache& persistentSlotDescAdmitCache() {
  static auto* cache = new PersistentSlotDescAdmitCache();
  return *cache;
}

void buildPersistentKeyInto(const void* accessorKey, const std::string& devKey, const char* rawData, size_t rawLen,
                            std::string& out) {
  out.clear();
  out.reserve(sizeof(accessorKey) + sizeof(size_t) + devKey.size() + rawLen);
  out.append(reinterpret_cast<const char*>(&accessorKey), sizeof(accessorKey));
  const size_t devLen = devKey.size();
  out.append(reinterpret_cast<const char*>(&devLen), sizeof(devLen));
  out.append(devKey);
  if (rawLen > 0) out.append(rawData, rawLen);
}

std::string admitSlotMemberOnLaneMemoized(
    const kernelspec::RegisteredLaneTables& entry, const kernelspec::RowDispatch& member, const NativeSlot& slot,
    bool* nativeRegion, std::unordered_map<std::string, LaneMemberMemoValue>& memo, std::string& keyBuf,
    const std::string* keyPrefix = nullptr, bool* slotSpecificRejectionOut = nullptr) {
  if (nativeRegion != nullptr) *nativeRegion = false;
  if (slotSpecificRejectionOut != nullptr) *slotSpecificRejectionOut = false;
  const bool memoEligible = buildLaneSingleAdmitKey(member, keyBuf);
  bool region = false;
  std::string admWhy;
  if (memoEligible) {
    const size_t prefixLen = (keyPrefix != nullptr) ? keyPrefix->size() : 0;
    if (prefixLen > 0) {
      keyBuf.insert(0, *keyPrefix);
    }
    auto it = memo.find(keyBuf);
    if (it != memo.end()) {
      admWhy = it->second.rejection;
      region = it->second.nativeRegion;
    } else {
      const bool usePersistent = kernelspec::probeDepth() == 0 && !kernelspec::kernelSpecCensusAbsorbsDefect() &&
                                 kernelspec::boundEmissionOracleTape() == nullptr &&
                                 member.slot.compilation.artifactOutputDirectory.empty();
      bool persistentHit = false;
      std::string& persistentKeyBuf = gBuildSegmentsMemo.scratchPersistentKeyBuf;
      uint64_t stamp = 0;
      if (usePersistent) {
        const kernelspec::DeviceProfile* active = kernelspec::activeAdmissionDevice();
        const std::string& devKey = cachedDeviceProfileKey_(active != nullptr ? *active : member.slot.device);
        buildPersistentKeyInto(reinterpret_cast<const void*>(entry.accessor), devKey,
                               keyBuf.data() + prefixLen, keyBuf.size() - prefixLen, persistentKeyBuf);
        stamp = kernelspec::emissionOracleStamp();
        auto& pcache = persistentLaneAdmitCache();
        std::lock_guard<std::mutex> lock(pcache.mutex);
        if (pcache.oracleStamp != stamp) {
          pcache.entries.clear();
          pcache.totalKeyBytes = 0;
          pcache.oracleStamp = stamp;
        } else {
          auto pit = pcache.entries.find(persistentKeyBuf);
          if (pit != pcache.entries.end()) {
            admWhy = pit->second.rejection;
            region = pit->second.nativeRegion;
            persistentHit = true;
          }
        }
      }
      if (!persistentHit) {
        std::string supply;
        admWhy = kernelspec::admitMemberOnLane(entry, member, &region, &supply).text();
        if (usePersistent) {
          auto& pcache = persistentLaneAdmitCache();
          std::lock_guard<std::mutex> lock(pcache.mutex);
          if (pcache.oracleStamp == stamp) {
            if (pcache.entries.size() >= kMaxPersistentLaneAdmitCacheEntries ||
                pcache.totalKeyBytes + persistentKeyBuf.size() > kMaxPersistentLaneAdmitCacheBytes) {
              pcache.entries.clear();
              pcache.totalKeyBytes = 0;
            }
            if (persistentKeyBuf.size() <= kMaxPersistentLaneAdmitCacheBytes) {
              if (pcache.entries.emplace(persistentKeyBuf, LaneMemberMemoValue{admWhy, region}).second) {
                pcache.totalKeyBytes += persistentKeyBuf.size();
              }
            }
          }
        }
      }
      memo.emplace(keyBuf, LaneMemberMemoValue{admWhy, region});
    }
  } else {
    std::string supply;
    admWhy = kernelspec::admitMemberOnLane(entry, member, &region, &supply).text();
  }
  if (!admWhy.empty() || !region) return admWhy;
  const std::string unbuildable =
      nativeSlotRegionRejection(slot, entry.traits(entry.accessor).bindsNativeRegionRandomGenerator);
  if (!unbuildable.empty()) {
    if (slotSpecificRejectionOut != nullptr) *slotSpecificRejectionOut = true;
    return unbuildable;
  }
  if (nativeRegion != nullptr) *nativeRegion = true;
  return "";
}

std::string rangeBounds(const GraphBackendRequest& request, NativeSlot* slots, int start, int end, int totalSlots) {
  if (slots == nullptr) return "the plan has no slots";
  if (start < 0 || end < start || end == std::numeric_limits<int>::max()) return "invalid slot range";
  if (totalSlots < 0 || request.totalSlots < 0) return "negative plan slot count";
  if ((totalSlots > 0 && end >= totalSlots) || (request.totalSlots > 0 && end >= request.totalSlots))
    return "slot range is outside the plan";
  if (totalSlots > 0 && request.totalSlots > 0 && totalSlots != request.totalSlots)
    return "range and request disagree on the plan slot count";
  return "";
}

std::string placementRejection(const char* engine, const kernelspec::DeviceProfile& device,
                               NativeSlot* slots, int start, int end) {
  if (engine == nullptr || *engine == '\0') return "the backend names no KernelLane engine";
  if (device.engine != engine || device.ordinal < 0) return "the lane has no enumerated device profile";
  for (int s = start; s <= end; ++s)
    if (slots[s].targetDeviceId >= 0 && slots[s].targetDeviceId != device.ordinal)
      return "slot " + std::to_string(s) + " is placed on another device";
  return "";
}

// The ids a range ending at `end` publishes. Unknown consumers (knownTotal 0)
// imply no eliminable output: every member output. Otherwise every requested
// output and every output a slot after the range reads; terminal range outputs
// are retained by planDispatchRange itself.
std::string rangePublishedOutputs(const GraphBackendRequest& request, NativeSlot* slots, int end, int knownTotal,
                                  const std::vector<kernelspec::RowDispatch>& members,
                                  std::vector<LongType>& outputs) {
  outputs.clear();
  if (knownTotal == 0) {
    for (const auto& member : members)
      for (const auto& output : member.slot.outputs) outputs.push_back(output.id);
    return "";
  }
  if (request.numRequestedOutputs < 0 ||
      (request.numRequestedOutputs > 0 && request.requestedOutputSlotIndices == nullptr))
    return "invalid requested-output table";
  for (int i = 0; i < request.numRequestedOutputs; ++i) outputs.push_back(request.requestedOutputSlotIndices[i]);
  for (int s = end + 1; s < knownTotal; ++s) {
    const SlotWiring& wiring = slots[s].wiring;
    if (wiring.numInputs > 0 && wiring.inputSourceIndices == nullptr) return "a later slot has no input wiring";
    for (int i = 0; i < wiring.numInputs; ++i)
      if (wiring.inputSourceIndices[i] >= 0) outputs.push_back(wiring.inputSourceIndices[i]);
  }
  return "";
}

// The range-level half of the lane's admission over members it already
// admitted one by one: the central range admission on the lane's registered
// tables, then placement, asked once and last -- the ADR-0142 floor, and a
// range holding only native regions (laneComputesMember false), which has
// nothing of the lane in it.
std::string laneRangeAdmissionRejection(const char* engine, const GraphBackendRequest& request, int start, int end,
                                        const std::vector<kernelspec::RowDispatch>& members,
                                        const std::vector<LongType>& outputs, bool laneComputesMember) {
  std::string why = kernelspec::admitRangeOnRegisteredLane(engine, members, outputs).text();
  if (!why.empty()) return why;
  kernelspec::RegisteredLaneTables tables;
  if (!kernelspec::findLaneTables(engine, tables)) return "the lane registered no tables";
  why = kernelspec::dispatchProfitabilityRejection(members, tables.traits(tables.accessor), request.capabilityOnly,
                                                   laneComputesMember);
  if (!why.empty())
    why = std::string(engine) + " range [" + std::to_string(start) + "-" + std::to_string(end) + "]: " + why;
  return why;
}

bool slotHasAnyLiveOutputSlot_(const NativeSlot* slots, int slotIndex, int totalSlots,
                               NDArray* const* liveOutputSlots, int numLiveOutputSlots);

// kernelLaneSegmentRejection's body, recording the members it dispatched and
// the outputs it published into `admission` (rejection included).
void admitLaneRange(const char* engine, const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                    NativeSlot* slots, int start, int end, int totalSlots, LaneSegmentAdmission& admission) {
  auto& members = admission.members;
  auto& outputs = admission.published;
  std::string& why = admission.rejection;
  why = rangeBounds(request, slots, start, end, totalSlots);
  if (!why.empty()) return;
  why = placementRejection(engine, device, slots, start, end);
  if (!why.empty()) return;
  try {
    // The catch below turns a lane exception into this range's decline and the
    // caller goes on to the next candidate, so THROW_EXCEPTION's error context
    // must not outlive the trial (ErrorContextProbeGuard.h): the next unrelated
    // native call would otherwise report this lane's decline as its own error.
    const ErrorContextProbeGuard callerError;
    const int knownTotal = totalSlots > 0 ? totalSlots : request.totalSlots;
    const int readableTotal = knownTotal > 0 ? knownTotal : end + 1;
    const bool useMemo = gBuildSegmentsMemo.depth > 0 && gBuildSegmentsMemo.slots == slots &&
                         request.artifactOutputDirectory.empty();
    uint32_t prefixId = 0;
    const std::string* compactPrefix = nullptr;
    uint64_t prefixKey = 0;
    if (useMemo) {
      prefixId = internBuildSegmentsPrefixId(engine, device, request, readableTotal, &compactPrefix);
      prefixKey = packBuildSegmentsIntKey(prefixId, start);
      const auto pIt = gBuildSegmentsMemo.prefixFails.find(prefixKey);
      if (pIt != gBuildSegmentsMemo.prefixFails.end() && pIt->second.firstRejectSlot <= end) {
        why = pIt->second.rejection;
        return;
      }
    }
    const bool recordsKernelStatusForMemo = useMemo ? kernelspec::dispatchRecordsKernelStatus(device) : false;
    auto makeMissingShapeKey = [&](int s) -> BuildSegmentsMissingShapeKey {
      BuildSegmentsMissingShapeKey k;
      k.slotIndex = s;
      k.totalSlots = readableTotal;
      k.recordsKernelStatus = recordsKernelStatusForMemo;
      k.liveOutputSlots = request.liveOutputSlots;
      k.numLiveOutputSlots = request.numLiveOutputSlots;
      k.externalInputShapeInfos = request.externalInputShapeInfos;
      k.numExternalInputShapeInfos = request.numExternalInputShapeInfos;
      return k;
    };
    bool laneComputesMember = false;
    kernelspec::RegisteredLaneTables laneTables;
    const bool hasLaneTables = kernelspec::findLaneTables(engine, laneTables);
    const bool twoPassProbe = end > start && !request.explicitSegmentOverride &&
                              !kernelspec::kernelSpecCensusAbsorbsDefect() &&
                              hasLaneTables && laneTables.hasProbeEmission;
    if (end > start && !request.explicitSegmentOverride && !kernelspec::kernelSpecCensusAbsorbsDefect()) {
      int missingSlot = -1;
      const std::string missingWhy =
          firstUnrecordedExternalInputRejection(request, device, slots, start, end, missingSlot);
      if (!missingWhy.empty()) {
        why = missingWhy;
        if (useMemo && missingSlot >= 0) {
          gBuildSegmentsMemo.prefixFails[prefixKey] = BuildSegmentsPrefixFailEntry{missingSlot, why};
        }
        return;
      }
      if (hasLaneTables) {
        bool witnessNeedsProbe = false;
        const int witness = findRejectWitnessCandidate(slots, engine, start, end, witnessNeedsProbe, start);
        if (witness >= start && witness <= end) {
          bool witnessResolvedFromMemo = false;
          std::string witnessWhy;
          if (useMemo) {
            auto msIt = gBuildSegmentsMemo.missingShapeRejections.find(makeMissingShapeKey(witness));
            if (msIt != gBuildSegmentsMemo.missingShapeRejections.end()) {
              witnessWhy = msIt->second;
              witnessResolvedFromMemo = true;
            } else {
              auto sIt = gBuildSegmentsMemo.slotEntries.find(packBuildSegmentsIntKey(prefixId, witness));
              if (sIt != gBuildSegmentsMemo.slotEntries.end()) {
                witnessWhy = sIt->second.rejection;
                witnessResolvedFromMemo = true;
              }
            }
          }
          if (!witnessResolvedFromMemo) {
            const kernelspec::RowDispatch witnessMember = dispatchLaneSlot(device, request, slots, witness, readableTotal);
            bool witnessNative = false;
            if (!witnessNeedsProbe) {
              const kernelspec::ProbeDepthScope skipProbe;
              witnessWhy = admitSlotMemberOnLane(laneTables, witnessMember, slots[witness], &witnessNative).text();
            } else {
              witnessWhy = admitSlotMemberOnLane(laneTables, witnessMember, slots[witness], &witnessNative).text();
            }
            if (useMemo && !witnessMember.slot.rejection.empty() &&
                witnessMember.slot.rejection.find("has no recorded shape") != std::string::npos) {
              gBuildSegmentsMemo.missingShapeRejections.emplace(makeMissingShapeKey(witness), witnessWhy);
            }
          }
          if (!witnessWhy.empty()) {
            recordLastRejectWitness(slots, engine, witness, witnessNeedsProbe, start, end);
            why = "slot " + std::to_string(witness) + ": " + witnessWhy;
            if (useMemo) {
              gBuildSegmentsMemo.prefixFails[prefixKey] = BuildSegmentsPrefixFailEntry{witness, why};
            }
            return;
          }
        }
      }
    }
    uint32_t noLivePrefixId = prefixId;
    if (useMemo && request.liveOutputSlots != nullptr) {
      noLivePrefixId = internBuildSegmentsPrefixId(engine, device, request, readableTotal, nullptr, true);
    }
    auto makeSlotKey = [&](int s) -> uint64_t {
      const uint32_t slotPrefix =
          (request.liveOutputSlots != nullptr &&
           !slotHasAnyLiveOutputSlot_(slots, s, readableTotal, request.liveOutputSlots, request.numLiveOutputSlots))
              ? noLivePrefixId
              : prefixId;
      return packBuildSegmentsIntKey(slotPrefix, s);
    };
    if (twoPassProbe) {
      const size_t rangeCount = static_cast<size_t>(end - start + 1);
      std::vector<char> slotAlreadyProbed(rangeCount, 0);
      std::vector<char> slotNativeRegion(rangeCount, 0);
      members.reserve(std::min<size_t>(rangeCount, 16));
      {
        // Pass 1 (cheap predicates only, zero probeEmission): reject the entire range
        // immediately if any slot fails table/predicate/type admission, avoiding wasted
        // vendor model-emission probes on earlier slots (e.g. OpenVINO probing slots 455..493
        // before hitting dot_product_attention_v2 at slot 494).
        const kernelspec::ProbeDepthScope skipProbe;
        const bool useStructuralMemo = useMemo || rangeCount >= 8;
        std::unordered_map<std::string, LaneMemberMemoValue> localPass1Memo;
        RowDispatchMemoMap localPass1DispatchMemo;
        std::string pass1KeyBuf;
        std::string pass1DescKeyBuf;
        if (useStructuralMemo) {
          if (!useMemo) {
            localPass1Memo.reserve(64);
            localPass1DispatchMemo.reserve(64);
          }
          pass1KeyBuf.reserve(512);
          pass1DescKeyBuf.reserve(512);
        }
        auto& pass1MemoRef = useMemo ? gBuildSegmentsMemo.pass1StructuralEntries : localPass1Memo;
        auto& pass1DispatchMemoRef = useMemo ? gBuildSegmentsMemo.dispatchStructuralEntries : localPass1DispatchMemo;
        const std::string* pass1Prefix = useMemo ? compactPrefix : nullptr;
        for (int s = start; s <= end; ++s) {
          const size_t idx = static_cast<size_t>(s - start);
          if (useMemo) {
            const uint64_t slotKey = makeSlotKey(s);
            const auto it = gBuildSegmentsMemo.slotEntries.find(slotKey);
            if (it != gBuildSegmentsMemo.slotEntries.end()) {
              members.emplace_back();
              copyActiveRowDispatchRuns_(it->second.member, members.back());
              if (!it->second.rejection.empty()) {
                recordLastRejectWitness(slots, engine, s, false);
                why = "slot " + std::to_string(s) + ": " + it->second.rejection;
                gBuildSegmentsMemo.prefixFails[prefixKey] = BuildSegmentsPrefixFailEntry{s, why};
                return;
              }
              slotAlreadyProbed[idx] = 1;
              slotNativeRegion[idx] = it->second.nativeRegion ? 1 : 0;
              continue;
            }
          }
          members.emplace_back();
          if (useStructuralMemo) {
            dispatchLaneSlotMemoizedInto(device, request, slots, s, readableTotal, pass1DispatchMemoRef,
                                         pass1DescKeyBuf, pass1Prefix, members.back());
          } else {
            members.back() = dispatchLaneSlot(device, request, slots, s, readableTotal);
          }
          bool predNativeRegion = false;
          const std::string predWhy =
              useStructuralMemo
                  ? admitSlotMemberOnLaneMemoized(laneTables, members.back(), slots[s], &predNativeRegion,
                                                  pass1MemoRef, pass1KeyBuf, pass1Prefix)
                  : admitSlotMemberOnLane(laneTables, members.back(), slots[s], &predNativeRegion).text();
          if (!predWhy.empty()) {
            recordLastRejectWitness(slots, engine, s, false);
            why = "slot " + std::to_string(s) + ": " + predWhy;
            if (useMemo) {
              auto [insIt, inserted] = gBuildSegmentsMemo.slotEntries.try_emplace(makeSlotKey(s));
              if (inserted) {
                copyActiveRowDispatchRuns_(members.back(), insIt->second.member);
                insIt->second.nativeRegion = predNativeRegion;
                insIt->second.rejection = predWhy;
              }
              gBuildSegmentsMemo.prefixFails[prefixKey] = BuildSegmentsPrefixFailEntry{s, why};
            }
            return;
          }
        }
      }
      // Pass 2: every slot passed predicate admission; run full probeEmission verification
      // reusing the already-dispatched members. Structurally identical slots (e.g. across
      // repeated transformer layers or repeated matmuls/norms within one layer) share the
      // deterministic probe verdict within this memo scope.
      const bool useProbeMemo = !kernelspec::kernelSpecCensusAbsorbsDefect() &&
                                (useMemo || rangeCount >= 4);
      std::unordered_map<std::string, LaneMemberMemoValue> localPass2Memo;
      std::string pass2KeyBuf;
      if (useProbeMemo) {
        if (!useMemo) localPass2Memo.reserve(32);
        pass2KeyBuf.reserve(512);
      }
      for (int s = start; s <= end; ++s) {
        const size_t idx = static_cast<size_t>(s - start);
        if (slotAlreadyProbed[idx]) {
          laneComputesMember = laneComputesMember || !slotNativeRegion[idx];
          continue;
        }
        bool nativeRegion = false;
        const std::string slotWhy =
            useProbeMemo
                ? admitSlotMemberOnLaneMemoized(
                      laneTables, members[idx], slots[s], &nativeRegion,
                      useMemo ? gBuildSegmentsMemo.probeStructuralEntries : localPass2Memo, pass2KeyBuf,
                      useMemo ? compactPrefix : nullptr)
                : admitSlotMemberOnLane(laneTables, members[idx], slots[s], &nativeRegion).text();
        if (useMemo) {
          auto [insIt, inserted] = gBuildSegmentsMemo.slotEntries.try_emplace(makeSlotKey(s));
          if (inserted) {
            copyActiveRowDispatchRuns_(members[idx], insIt->second.member);
            insIt->second.nativeRegion = nativeRegion;
            insIt->second.rejection = slotWhy;
          }
        }
        if (!slotWhy.empty()) {
          recordLastRejectWitness(slots, engine, s, true);
          why = "slot " + std::to_string(s) + ": " + slotWhy;
          if (useMemo) gBuildSegmentsMemo.prefixFails[prefixKey] = BuildSegmentsPrefixFailEntry{s, why};
          return;
        }
        laneComputesMember = laneComputesMember || !nativeRegion;
      }
    } else {
      const bool incrementalRangeCheck = end > start && !request.explicitSegmentOverride &&
                                         !kernelspec::kernelSpecCensusAbsorbsDefect() && hasLaneTables;
      bool requiresPlanRange = false;
      bool checkShapeTable = false;
      if (incrementalRangeCheck) {
        const kernelspec::LaneTableTraits rangeTraits = laneTables.traits(laneTables.accessor);
        requiresPlanRange = rangeTraits.kind != kernelspec::LaneKind::DELEGATION &&
                            !rangeTraits.rangeCompiledOutsideDispatchKernel;
        checkShapeTable = !rangeTraits.bindsRangeShapeTable;
      }
      std::vector<LongType> chainSpace;
      int firstDeviceOrdinal = -1;
      uint64_t workingSetBytes = 0;
      const bool useElseStructuralMemo =
          useMemo && hasLaneTables && !kernelspec::kernelSpecCensusAbsorbsDefect();
      std::string elseDescKeyBuf;
      std::string elseAdmitKeyBuf;
      if (useElseStructuralMemo) {
        elseDescKeyBuf.reserve(512);
        elseAdmitKeyBuf.reserve(512);
      }
      members.reserve(std::min<size_t>(static_cast<size_t>(end - start + 1), 8));
      for (int s = start; s <= end; ++s) {
        if (useMemo) {
          const BuildSegmentsMissingShapeKey shapeMissKey = makeMissingShapeKey(s);
          auto msIt = gBuildSegmentsMemo.missingShapeRejections.find(shapeMissKey);
          if (msIt != gBuildSegmentsMemo.missingShapeRejections.end()) {
            recordLastRejectWitness(slots, engine, s, false, start, end);
            why = "slot " + std::to_string(s) + ": " + msIt->second;
            gBuildSegmentsMemo.prefixFails[prefixKey] = BuildSegmentsPrefixFailEntry{s, why};
            return;
          }
          const uint64_t slotKey = makeSlotKey(s);
          auto it = gBuildSegmentsMemo.slotEntries.find(slotKey);
          if (it == gBuildSegmentsMemo.slotEntries.end()) {
            auto [insIt, inserted] = gBuildSegmentsMemo.slotEntries.try_emplace(slotKey);
            bool committed = !inserted;
            struct SlotEntryRollback {
              std::unordered_map<uint64_t, BuildSegmentsSlotMemoEntry>& map;
              decltype(insIt) pos;
              bool& committed;
              ~SlotEntryRollback() {
                if (!committed) map.erase(pos);
              }
            } rollback{gBuildSegmentsMemo.slotEntries, insIt, committed};
            if (inserted) {
              BuildSegmentsSlotMemoEntry& entry = insIt->second;
              if (useElseStructuralMemo) {
                dispatchLaneSlotMemoizedInto(device, request, slots, s, readableTotal,
                                             gBuildSegmentsMemo.dispatchStructuralEntries, elseDescKeyBuf,
                                             compactPrefix, entry.member);
              } else {
                entry.member = dispatchLaneSlot(device, request, slots, s, readableTotal);
              }
              entry.rejection = useElseStructuralMemo
                                    ? admitSlotMemberOnLaneMemoized(laneTables, entry.member, slots[s],
                                                                    &entry.nativeRegion,
                                                                    gBuildSegmentsMemo.probeStructuralEntries,
                                                                    elseAdmitKeyBuf, compactPrefix)
                                    : (hasLaneTables
                                           ? admitSlotMemberOnLane(laneTables, entry.member, slots[s],
                                                                   &entry.nativeRegion)
                                                 .text()
                                           : admitSlotMemberOnRegisteredLane(engine, entry.member, slots[s],
                                                                             &entry.nativeRegion)
                                                 .text());
              if (!entry.member.slot.rejection.empty() &&
                  entry.member.slot.rejection.find("has no recorded shape") != std::string::npos) {
                gBuildSegmentsMemo.missingShapeRejections.emplace(shapeMissKey, entry.rejection);
              }
              committed = true;
            }
            it = insIt;
          }
          if (!it->second.rejection.empty()) {
            recordLastRejectWitness(slots, engine, s, false, start, end);
            why = "slot " + std::to_string(s) + ": " + it->second.rejection;
            gBuildSegmentsMemo.prefixFails[prefixKey] = BuildSegmentsPrefixFailEntry{s, why};
            return;
          }
          members.emplace_back();
          copyActiveRowDispatchRuns_(it->second.member, members.back());
          laneComputesMember = laneComputesMember || !it->second.nativeRegion;
        } else {
          members.push_back(dispatchLaneSlot(device, request, slots, s, readableTotal));
          bool nativeRegion = false;
          why = hasLaneTables
                    ? admitSlotMemberOnLane(laneTables, members.back(), slots[s], &nativeRegion).text()
                    : admitSlotMemberOnRegisteredLane(engine, members.back(), slots[s], &nativeRegion).text();
          if (!why.empty()) {
            recordLastRejectWitness(slots, engine, s, false, start, end);
            why = "slot " + std::to_string(s) + ": " + why;
            return;
          }
          laneComputesMember = laneComputesMember || !nativeRegion;
        }
        if (incrementalRangeCheck) {
          const kernelspec::RowDispatch& cur = members.back();
          if (checkShapeTable) {
            why = checkShapeTableRangeRejection_(cur, static_cast<size_t>(s - start), engine);
            if (!why.empty()) {
              if (s > start) recordLastRangeRejectWitness(slots, engine, start, end, s, false, true);
              if (useMemo) {
                gBuildSegmentsMemo.prefixFails[prefixKey] = BuildSegmentsPrefixFailEntry{std::max(s, start + 1), why};
              }
              return;
            }
          }
          if (device.fusedWorkingSetBytes > 0) {
            why = checkIncrementalWorkingSet_(cur, device, workingSetBytes);
            if (!why.empty()) {
              if (useMemo) {
                gBuildSegmentsMemo.prefixFails[prefixKey] = BuildSegmentsPrefixFailEntry{std::max(s, start + 1), why};
              }
              return;
            }
          }
          if (requiresPlanRange) {
            if (s == start) {
              firstDeviceOrdinal = cur.slot.device.ordinal;
              why = checkPlanDispatchRangeHead_(cur, chainSpace);
              if (!why.empty()) {
                if (useMemo) {
                  gBuildSegmentsMemo.prefixFails[prefixKey] = BuildSegmentsPrefixFailEntry{start + 1, why};
                }
                return;
              }
              // Fail fast in O(1) (2 slots total) if a previously witnessed slot in
              // this range fails member admission or cannot chain with this head.
              if (!useMemo) {
                bool chainWitnessProbe = false;
                const int cw = lookupLastRangeRejectWitness(slots, engine, start, end, true, chainWitnessProbe);
                if (cw > start && cw <= end) {
                  const kernelspec::RowDispatch cwMember = dispatchLaneSlot(device, request, slots, cw, readableTotal);
                  bool cwNative = false;
                  std::string cwWhy = admitSlotMemberOnLane(laneTables, cwMember, slots[cw], &cwNative).text();
                  if (!cwWhy.empty()) {
                    recordLastRejectWitness(slots, engine, cw, false, start, end);
                    why = "slot " + std::to_string(cw) + ": " + cwWhy;
                    return;
                  }
                  if (checkShapeTable) {
                    cwWhy = checkShapeTableRangeRejection_(cwMember, static_cast<size_t>(cw - start), engine);
                    if (!cwWhy.empty()) {
                      recordLastRangeRejectWitness(slots, engine, start, end, cw, false, true);
                      why = cwWhy;
                      return;
                    }
                  }
                  cwWhy = checkPlanDispatchRangeMember_(cwMember, firstDeviceOrdinal, chainSpace);
                  if (!cwWhy.empty()) {
                    recordLastRangeRejectWitness(slots, engine, start, end, cw, false, true);
                    why = cwWhy;
                    return;
                  }
                }
              }
            } else {
              why = checkPlanDispatchRangeMember_(cur, firstDeviceOrdinal, chainSpace);
              if (!why.empty()) {
                recordLastRangeRejectWitness(slots, engine, start, end, s, false, true);
                if (useMemo) {
                  gBuildSegmentsMemo.prefixFails[prefixKey] = BuildSegmentsPrefixFailEntry{s, why};
                }
                return;
              }
            }
          }
        }
      }
    }
    why = rangePublishedOutputs(request, slots, end, knownTotal, members, outputs);
    if (!why.empty()) return;
    why = laneRangeAdmissionRejection(engine, request, start, end, members, outputs, laneComputesMember);
  } catch (const std::exception& e) {
    // An exception escaping slot description or admission is a defect, never this range's decline: rethrown in
    // production, the census's answer inside a KernelSpecCensusProbeScope (CensusProbeScope.h).
    if (!kernelspec::kernelSpecCensusAbsorbsDefect()) throw;
    why = std::string(engine) + " range admission failed: " + e.what();
  }
}

// The byte span an array addresses in its lane's address space: the element
// reach is kernelspec::stridedSpanOf (ADR-0141's StridedSpan), the same
// checked per-axis sum every lane's addressing reads. False when there is
// nothing to compare (null, empty, or storage the lane does not address). An
// unresolvable reach answers the widest span, so the overlap test always
// reports a hazard against it rather than reading "nothing to check".
struct StorageSpan {
  const void* space = nullptr;
  intptr_t lo = 0;
  intptr_t hi = 0;
  bool dense = false;
};

// The address space of the lanes whose programs read and write HOST memory (hostStorageOrigin: CPU-MLIR,
// Hexagon). It is the one space the byte-level classifier (array/ArrayByteOverlap.h) also compares in --
// the buffers' primary pointers -- so a verdict it gives there is about the lane's own addresses. A
// device-pointer lane must not answer this: Triton on CUDA/HIP answers a null space over a DEVICE base
// (TritonSegmentPlanner.cpp), Vulkan answers the DataBuffer itself, and for those the host addresses the
// classifier reads are not the addresses the program stores to. Its own address is a unique non-null value
// no lane can produce by accident.
const void* const kHostAddressSpace = &kHostAddressSpace;

bool storageSpanOf(NDArray* array, const StorageOriginOf& originOf, StorageSpan& span) {
  if (array == nullptr || !array->hasValidShapeInfo() || array->isEmpty()) return false;
  DataBuffer* buffer = array->getDataBuffer();
  if (buffer == nullptr) return false;
  StorageOrigin origin;
  if (!originOf || !originOf(buffer, origin)) return false;
  const size_t elementBytes = array->sizeOfT();
  if (elementBytes == 0) return false;
  span.space = origin.space;
  const int rank = array->rankOf();
  const LongType* shapeOf = array->shapeOf();
  const LongType* stridesOf = array->stridesOf();
  const std::vector<LongType> shapeVec(shapeOf, shapeOf + rank);
  const std::vector<LongType> stridesVec(stridesOf, stridesOf + rank);
  const kernelspec::StridedSpan reach = kernelspec::stridedSpanOf(shapeVec, stridesVec);
  if (!reach.valid || reach.high == std::numeric_limits<LongType>::max()) {
    span.lo = std::numeric_limits<intptr_t>::min();
    span.hi = std::numeric_limits<intptr_t>::max();
    span.dense = false;
    return true;
  }
  // Dense in SOME axis order (C, F or any permutation): the non-unit axes, ordered by stride, have strides equal to
  // the running product of their extents. Then the address map is one-to-one over exactly [reach.low, reach.high],
  // which is all the exact-alias exemption below relies on; a zero, repeated or gapped stride is not dense.
  std::vector<std::pair<LongType, LongType>> strideExtents;
  for (int d = 0; d < rank; d++) {
    const LongType size = shapeVec[static_cast<size_t>(d)];
    if (size > 1) strideExtents.emplace_back(stridesVec[static_cast<size_t>(d)], size);
  }
  std::sort(strideExtents.begin(), strideExtents.end());
  LongType denseStride = 1;
  bool dense = true;
  for (const auto& axis : strideExtents) {
    if (axis.first != denseStride) dense = false;
    denseStride *= axis.second;
  }
  const intptr_t bytes = static_cast<intptr_t>(elementBytes);
  const intptr_t base = origin.base + static_cast<intptr_t>(array->offset()) * bytes;
  span.lo = base + static_cast<intptr_t>(reach.low) * bytes;
  span.hi = base + static_cast<intptr_t>(reach.high + 1) * bytes;
  span.dense = dense;
  return true;
}

bool sameLayout(const kernelspec::SlotOperand& a, const kernelspec::SlotOperand& b) {
  return a.type == b.type && a.shape == b.shape && a.strides == b.strides;
}

// The members [first, last] of `members` (indices into it).
std::vector<kernelspec::RowDispatch> memberSpan(const std::vector<kernelspec::RowDispatch>& members, int first,
                                                int last) {
  return std::vector<kernelspec::RowDispatch>(members.begin() + first, members.begin() + last + 1);
}

bool slotHasAnyLiveOutputSlot_(const NativeSlot* slots, int slotIndex, int totalSlots,
                               NDArray* const* liveOutputSlots, int numLiveOutputSlots) {
  if (liveOutputSlots == nullptr || numLiveOutputSlots <= 0 || slots == nullptr ||
      slotIndex < 0 || slotIndex >= totalSlots) {
    return false;
  }
  const auto& w = slots[slotIndex].wiring;
  if (w.inputSourceIndices != nullptr) {
    for (int i = 0; i < w.numInputs; ++i) {
      const int src = w.inputSourceIndices[i];
      if (src >= 0 && src < numLiveOutputSlots && liveOutputSlots[src] != nullptr) {
        return true;
      }
    }
  }
  if (w.outputSlotIndices != nullptr) {
    for (int k = 0; k < w.numOutputs; ++k) {
      const int flat = w.outputSlotIndices[k];
      if (flat >= 0 && flat < numLiveOutputSlots && liveOutputSlots[flat] != nullptr) {
        return true;
      }
    }
  }
  return false;
}

kernelspec::SlotDescriptor buildLaneSlotDescriptorRaw_(
    const kernelspec::DeviceProfile& device, const GraphBackendRequest& request, NativeSlot* slots,
    int slotIndex, int totalSlots, NDArray** resolvedOutputSlots, int resolvedTotalOutputSlots,
    NDArray** externalInputs, int numExternalInputs) {
  kernelspec::SlotDescriptor described =
      kernelspec::describeSlot(device, slots, slotIndex, totalSlots, resolvedOutputSlots, resolvedTotalOutputSlots,
                               externalInputs, numExternalInputs,
                               request.externalInputShapeInfos, request.numExternalInputShapeInfos);
  // The plan's artifact policy reaches every admission described here, the emission probe included.
  described.compilation = request.compilationPolicy();
  if (request.externalInputOffsets != nullptr) {
    for (kernelspec::SlotOperand& operand : described.inputs) {
      if (operand.id < 0) {
        const LongType ext = -(operand.id + 1);
        if (ext < request.numExternalInputShapeInfos) operand.offset = request.externalInputOffsets[ext];
      }
    }
  }
  if (request.externalInputValues == nullptr || request.externalInputValueCounts == nullptr) {
    return described;
  }
  // A keyed external operand takes the plan's record of the call before any array
  // describeSlot read. The record was taken at execute entry, while the caller's host
  // copy was current (for an external shape control it is also what the segment's
  // identity hashes, NativeDynamicShapePlan::computeSegmentShapeKey); an array handed to
  // a compile after the freeze has staged the call's inputs may no longer hold a
  // current host copy, so the array alone describes the operand differently than
  // admission did. A record whose element count is not the operand's does not describe
  // it, and the description describeSlot built stands.
  for (kernelspec::SlotOperand& operand : described.inputs) {
    if (!operand.valuesKeyed || operand.id >= 0) continue;
    const LongType ext = -(operand.id + 1);
    if (ext >= request.numExternalInputShapeInfos) continue;
    const double* values = request.externalInputValues[ext];
    const LongType count = request.externalInputValueCounts[ext];
    const LongType expected = operand.empty() ? 0 : operand.elements();
    if (count < 0 || count != expected || (count > 0 && values == nullptr)) continue;
    if (count > 0)
      operand.values.assign(values, values + count);
    else
      operand.values.clear();
    operand.valuesKnown = true;
    operand.valuesPending = false;
    if (DataTypeUtils::isZ(operand.type)) {
      operand.keyedRangeKnown = true;
      if (count > 0) {
        operand.keyedMin = *std::min_element(values, values + count);
        operand.keyedMax = *std::max_element(values, values + count);
      }
    }
  }
  return described;
}

}  // namespace

kernelspec::SlotDescriptor describeLaneSlot(const kernelspec::DeviceProfile& device,
                                            const GraphBackendRequest& request, NativeSlot* slots, int slotIndex,
                                            int totalSlots, NDArray** outputSlots, int totalOutputSlots,
                                            NDArray** externalInputs, int numExternalInputs) {
  NDArray** resolvedOutputSlots =
      outputSlots != nullptr ? outputSlots : const_cast<NDArray**>(request.liveOutputSlots);
  int resolvedTotalOutputSlots =
      outputSlots != nullptr ? totalOutputSlots : request.numLiveOutputSlots;
  // describeSlot only inspects resolvedOutputSlots[idx] for this slot's own direct
  // internal inputs and direct outputs. When every one of those entries is null
  // (e.g. during post-prepass place_ms where only bounded-control slots are populated),
  // normalize to nullptr so describedSlots hits main_ms's cached SlotDescriptor.
  if (resolvedOutputSlots != nullptr &&
      !slotHasAnyLiveOutputSlot_(slots, slotIndex, totalSlots, resolvedOutputSlots, resolvedTotalOutputSlots)) {
    resolvedOutputSlots = nullptr;
    resolvedTotalOutputSlots = 0;
  }
  const bool useDescribedMemo =
      gBuildSegmentsMemo.depth > 0 && gBuildSegmentsMemo.slots == slots &&
      externalInputs == nullptr && numExternalInputs == 0 &&
      request.artifactOutputDirectory.empty();
  BuildSegmentsDescribedSlotKey descKey;
  if (useDescribedMemo) {
    descKey.slotIndex = slotIndex;
    descKey.totalSlots = totalSlots;
    descKey.recordsKernelStatus = kernelspec::dispatchRecordsKernelStatus(device);
    descKey.runtimeCompilationAllowed = request.runtimeCompilationAllowed;
    descKey.runtimeArtifactDirectory = request.runtimeArtifactDirectory;
    descKey.liveOutputSlots = resolvedOutputSlots;
    descKey.numLiveOutputSlots = resolvedTotalOutputSlots;
    descKey.externalInputShapeInfos = request.externalInputShapeInfos;
    descKey.numExternalInputShapeInfos = request.numExternalInputShapeInfos;
    descKey.externalInputOffsets = request.externalInputOffsets;
    descKey.externalInputValues = request.externalInputValues;
    descKey.externalInputValueCounts = request.externalInputValueCounts;
    auto it = gBuildSegmentsMemo.describedSlots.find(descKey);
    if (it != gBuildSegmentsMemo.describedSlots.end()) {
      kernelspec::SlotDescriptor cached = it->second;
      cached.device = device;
      return cached;
    }
  }
  kernelspec::SlotDescriptor described = buildLaneSlotDescriptorRaw_(
      device, request, slots, slotIndex, totalSlots, resolvedOutputSlots, resolvedTotalOutputSlots,
      externalInputs, numExternalInputs);
  if (useDescribedMemo) {
    auto [insIt, _] = gBuildSegmentsMemo.describedSlots.emplace(descKey, std::move(described));
    return insIt->second;
  }
  return described;
}

const kernelspec::SlotDescriptor* describeLaneSlotConstPtr_(
    const kernelspec::DeviceProfile& device, const GraphBackendRequest& request, NativeSlot* slots,
    int slotIndex, int totalSlots, kernelspec::SlotDescriptor& ownedOut) {
  NDArray** resolvedOutputSlots = const_cast<NDArray**>(request.liveOutputSlots);
  int resolvedTotalOutputSlots = request.numLiveOutputSlots;
  if (resolvedOutputSlots != nullptr &&
      !slotHasAnyLiveOutputSlot_(slots, slotIndex, totalSlots, resolvedOutputSlots, resolvedTotalOutputSlots)) {
    resolvedOutputSlots = nullptr;
    resolvedTotalOutputSlots = 0;
  }
  BuildSegmentsAdmissionMemo& memo = gBuildSegmentsMemo;
  const bool useDescribedMemo =
      memo.depth > 0 && memo.slots == slots && request.artifactOutputDirectory.empty();
  if (useDescribedMemo) {
    BuildSegmentsDescribedSlotKey descKey;
    descKey.slotIndex = slotIndex;
    descKey.totalSlots = totalSlots;
    descKey.recordsKernelStatus = kernelspec::dispatchRecordsKernelStatus(device);
    descKey.runtimeCompilationAllowed = request.runtimeCompilationAllowed;
    descKey.runtimeArtifactDirectory = request.runtimeArtifactDirectory;
    descKey.liveOutputSlots = resolvedOutputSlots;
    descKey.numLiveOutputSlots = resolvedTotalOutputSlots;
    descKey.externalInputShapeInfos = request.externalInputShapeInfos;
    descKey.numExternalInputShapeInfos = request.numExternalInputShapeInfos;
    descKey.externalInputOffsets = request.externalInputOffsets;
    descKey.externalInputValues = request.externalInputValues;
    descKey.externalInputValueCounts = request.externalInputValueCounts;
    auto it = memo.describedSlots.find(descKey);
    if (it != memo.describedSlots.end()) {
      if (it->second.device.ordinal == device.ordinal &&
          it->second.device.profileKey() == device.profileKey()) {
        return &it->second;
      }
      ownedOut = it->second;
      ownedOut.device = device;
      return &ownedOut;
    }
    auto [insIt, _] = memo.describedSlots.emplace(
        std::move(descKey),
        buildLaneSlotDescriptorRaw_(device, request, slots, slotIndex, totalSlots,
                                    resolvedOutputSlots, resolvedTotalOutputSlots, nullptr, 0));
    return &insIt->second;
  }
  ownedOut = buildLaneSlotDescriptorRaw_(device, request, slots, slotIndex, totalSlots,
                                         resolvedOutputSlots, resolvedTotalOutputSlots, nullptr, 0);
  return &ownedOut;
}

kernelspec::RowDispatch dispatchLaneSlot(const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                                         NativeSlot* slots, int slotIndex, int totalSlots, NDArray** outputSlots,
                                         int totalOutputSlots, NDArray** externalInputs, int numExternalInputs) {
  if (externalInputs == nullptr && numExternalInputs == 0 &&
      (outputSlots == nullptr ||
       (outputSlots == request.liveOutputSlots && totalOutputSlots == request.numLiveOutputSlots))) {
    kernelspec::SlotDescriptor ownedSlot;
    const kernelspec::SlotDescriptor* slotPtr =
        describeLaneSlotConstPtr_(device, request, slots, slotIndex, totalSlots, ownedSlot);
    if (request.artifactOutputDirectory.empty()) {
      BuildSegmentsAdmissionMemo& memo = gBuildSegmentsMemo;
      const bool memoActive =
          g_activeBuildSegmentsMemoDepth.load(std::memory_order_relaxed) > 0 &&
          memo.depth > 0 && memo.slots == slots;
      std::string& keyBuf = memo.scratchDescKeyBuf;
      const bool eligible = buildLaneSlotDescKey(*slotPtr, keyBuf);
      kernelspec::RowDispatch out;
      dispatchDescribedSlotMemoizedInto(*slotPtr, memo.dispatchStructuralEntries, keyBuf, eligible, nullptr, out,
                                        memoActive);
      return out;
    }
    return kernelspec::dispatchSlot(*slotPtr);
  }
  return kernelspec::dispatchSlot(describeLaneSlot(device, request, slots, slotIndex, totalSlots, outputSlots,
                                                   totalOutputSlots, externalInputs, numExternalInputs));
}

kernelspec::RouteVerdict admitSlotMemberOnLane(const kernelspec::RegisteredLaneTables& entry,
                                               const kernelspec::RowDispatch& member, const NativeSlot& slot,
                                               bool* nativeRegion, std::string* supplied) {
  if (nativeRegion != nullptr) *nativeRegion = false;
  if (supplied != nullptr) supplied->clear();
  bool region = false;
  std::string supply;
  const kernelspec::RouteVerdict admission = kernelspec::admitMemberOnLane(entry, member, &region, &supply);
  if (!admission.empty() || !region) return admission;
  // The lane's own registration says whether it binds the live generator into the region at execution
  // (LaneTableTraits::bindsNativeRegionRandomGenerator, declared next to the code that performs the bind); a lane
  // that does not gets nativeSlotRegionRejection's decline for any slot that draws from it.
  const std::string unbuildable =
      nativeSlotRegionRejection(slot, entry.traits(entry.accessor).bindsNativeRegionRandomGenerator);
  if (!unbuildable.empty())
    return kernelspec::RouteVerdict::decline(kernelspec::RouteCause::CARRIED_REGION, unbuildable);
  if (nativeRegion != nullptr) *nativeRegion = true;
  if (supplied != nullptr) *supplied = supply;
  return admission;
}

kernelspec::RouteVerdict admitSlotMemberOnRegisteredLane(const std::string& engine,
                                                         const kernelspec::RowDispatch& member, const NativeSlot& slot,
                                                         bool* nativeRegion) {
  if (nativeRegion != nullptr) *nativeRegion = false;
  kernelspec::RegisteredLaneTables entry;
  if (!kernelspec::findLaneTables(engine, entry))
    return kernelspec::admitMemberOnRegisteredLane(engine, member, nativeRegion);
  return admitSlotMemberOnLane(entry, member, slot, nativeRegion);
}

namespace {
bool rangeInputIsUnread_(const std::vector<kernelspec::RowDispatch>& members,
                         const kernelspec::DispatchRangePlan& plan, size_t kernelInputIdx) {
  if (members.empty() || members.size() != plan.inputs.size()) return false;
  for (size_t m = 0; m < members.size(); ++m) {
    const kernelspec::RowDispatch& d = members[m];
    const size_t nSlotInputs = d.slot.inputs.size();
    for (size_t mi = 0; mi < nSlotInputs && mi < plan.inputs[m].size(); ++mi) {
      const kernelspec::RangeSource& src = plan.inputs[m][mi];
      if (src.internal() || src.argument != static_cast<int>(kernelInputIdx)) continue;
      if (d.kind != kernelspec::RowProgramKind::CAST) return false;
      for (const auto& pair : d.castPairs) {
        if (pair.source == static_cast<int>(mi)) return false;
      }
    }
  }
  return true;
}

bool rangeInputIsLaneLocal_(const std::vector<kernelspec::RowDispatch>& members,
                            const kernelspec::DispatchRangePlan& plan, size_t kernelInputIdx, size_t kernelOutputIdx) {
  if (plan.producer >= 0 || members.empty() || members.size() != plan.inputs.size()) return false;
  if (kernelOutputIdx >= plan.kernel.outputs.size()) return false;
  const std::vector<LongType>& outShape = plan.kernel.outputs[kernelOutputIdx].shape;
  for (size_t m = 0; m < members.size(); ++m) {
    const kernelspec::RowDispatch& d = members[m];
    if (d.kind == kernelspec::RowProgramKind::CAST) {
      if (d.layout.storageAction != kernelspec::LayoutStorageAction::LOGICAL || d.castPairs.size() != 1 ||
          d.slot.outputs.size() != 1 || d.slot.outputs[0].shape != outShape || d.slot.outputs[0].elements() <= 0) {
        return false;
      }
      const int castSource = d.castPairs[0].source;
      const size_t nSlotInputs = d.slot.inputs.size();
      if (castSource < 0 || static_cast<size_t>(castSource) >= nSlotInputs ||
          d.slot.inputs[static_cast<size_t>(castSource)].shape != outShape) {
        return false;
      }
      // Only inputs actually read by the CAST (castSource) participate in the lane-local check.
      // Two-input ops like assign(x, y) copy y (input 1) into output 0 and never read x (input 0),
      // so output 0 aliasing input 0 is not a storage hazard.
      for (size_t mi = 0; mi < nSlotInputs && mi < plan.inputs[m].size(); ++mi) {
        const kernelspec::RangeSource& src = plan.inputs[m][mi];
        if (src.internal() || src.argument != static_cast<int>(kernelInputIdx)) continue;
        if (static_cast<int>(mi) != castSource) continue;
        if (d.slot.inputs[mi].shape != outShape) return false;
      }
      continue;
    }
    if (d.kind == kernelspec::RowProgramKind::COMPACTION) {
      if (!(d.compaction.broadcastSelection || d.compaction.rowSelection) ||
          d.compaction.outputShapes.size() != 1 || d.compaction.outputShapes[0] != outShape) {
        return false;
      }
      const size_t nSlotInputs = d.slot.inputs.size();
      for (size_t mi = 0; mi < nSlotInputs && mi < plan.inputs[m].size(); ++mi) {
        const kernelspec::RangeSource& src = plan.inputs[m][mi];
        if (src.internal() || src.argument != static_cast<int>(kernelInputIdx)) continue;
        if (d.slot.inputs[mi].shape != outShape) return false;
        if (mi == 0 && d.compaction.rowSelection) return false;
      }
      continue;
    }
    if (d.kind != kernelspec::RowProgramKind::MAP || d.map.indexRead.present || d.map.space != outShape) {
      return false;
    }
    for (const auto& out : d.map.outputs) {
      if ((out.summed && !out.sumAxes.empty()) || out.shape != d.map.space) return false;
    }
    const size_t nSlotInputs = d.slot.inputs.size();
    for (size_t mi = 0; mi < nSlotInputs && mi < plan.inputs[m].size(); ++mi) {
      const kernelspec::RangeSource& src = plan.inputs[m][mi];
      if (src.internal() || src.argument != static_cast<int>(kernelInputIdx)) continue;
      for (const kernelspec::KernelExprMapInput& read : d.map.inputs) {
        if (read.bound) continue;
        int stream = read.stream;
        LongType shift = 0;
        if (stream >= static_cast<int>(nSlotInputs)) {
          const size_t shifted = static_cast<size_t>(stream) - nSlotInputs;
          if (shifted >= d.shiftedReads.size()) return false;
          stream = d.shiftedReads[shifted].first;
          shift = d.shiftedReads[shifted].second;
        }
        if (stream != static_cast<int>(mi)) continue;
        if (shift != 0) return false;
        if (!kernelspec::kernelExprReadIsIndex(d.slot.inputs[mi].shape, read.read, d.map.space)) return false;
      }
    }
  }
  return true;
}
}  // namespace

std::string rangeStorageHazard(const kernelspec::DispatchRangePlan& plan, NDArray** externalInputs,
                               int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                               const StorageOriginOf& originOf,
                               const std::vector<kernelspec::RowDispatch>* members) {
  auto spanOf = [&](const kernelspec::SlotOperand& operand, StorageSpan& span) {
    if (operand.role != kernelspec::OperandRole::DATA) return false;
    return storageSpanOf(planSourceArray(static_cast<int>(operand.id), externalInputs, numExternalInputs,
                                         outputSlots, totalOutputSlots),
                         originOf, span);
  };
  auto overlaps = [](const StorageSpan& a, const StorageSpan& b) {
    return a.space == b.space && a.lo < b.hi && b.lo < a.hi;
  };
  // `overlaps` compares BOUNDING spans. Two disjoint views of one allocation whose element positions
  // interleave -- a FLOAT buffer's even and odd columns -- have the same bounding span, so it
  // reports them as meeting. In the host address space the classifier (ArrayByteOverlap.h, the one
  // rule the native helpers' storage contract and every compiled lane's eager bind refusal ask)
  // answers the same question this function asks, at byte level: only a PROVEN disjoint pair (every
  // element of one starts in residues the other never holds) is not a hazard. IN_PLACE and
  // MAY_OVERLAP stay hazards below, exactly as before, so a written input and a stored output that
  // do share a byte are still refused. Any other space keeps the bounding-span verdict unchanged.
  // Operands are resolved by central id, so the pair is the same one after readChecked re-packs
  // the outputs (resolvedViewRangeStorageHazard). A missing operand is never proven disjoint: the
  // classifier answers DISJOINT for a null or empty array, so both sides must be present before its
  // verdict is consulted.
  auto provablyDisjointInHostSpace = [&](const StorageSpan& a, const StorageSpan& b,
                                        const kernelspec::SlotOperand& aOperand,
                                        const kernelspec::SlotOperand& bOperand) {
    if (a.space != kHostAddressSpace || b.space != kHostAddressSpace) return false;
    NDArray* arrayA = planSourceArray(static_cast<int>(aOperand.id), externalInputs, numExternalInputs,
                                      outputSlots, totalOutputSlots);
    NDArray* arrayB = planSourceArray(static_cast<int>(bOperand.id), externalInputs, numExternalInputs,
                                      outputSlots, totalOutputSlots);
    if (arrayA == nullptr || arrayB == nullptr || arrayA->isEmpty() || arrayB->isEmpty()) return false;
    return classifyArrayByteOverlap(arrayA, arrayB) == ArrayByteOverlap::DISJOINT;
  };
  const auto& outputs = plan.kernel.outputs;
  const auto& inputs = plan.kernel.inputs;
  const size_t nOut = outputs.size();
  const size_t nIn = inputs.size();
  std::vector<StorageSpan> outSpans(nOut);
  std::vector<uint8_t> outValid(nOut, 0);
  for (size_t k = 0; k < nOut; ++k) {
    if (spanOf(outputs[k], outSpans[k])) outValid[k] = 1;
  }
  std::vector<StorageSpan> inSpans(nIn);
  std::vector<uint8_t> inValid(nIn, 0);
  for (size_t i = 0; i < nIn; ++i) {
    if (spanOf(inputs[i], inSpans[i])) inValid[i] = 1;
  }
  for (size_t k = 0; k < nOut; ++k) {
    if (!outValid[k]) continue;
    const StorageSpan& stored = outSpans[k];
    for (size_t j = k + 1; j < nOut; ++j) {
      if (outValid[j] && overlaps(stored, outSpans[j]))
        return "chained outputs " + std::to_string(k) + " and " + std::to_string(j) + " share storage";
    }
    for (size_t i = 0; i < nIn; ++i) {
      if (!inValid[i] || !overlaps(stored, inSpans[i])) continue;
      if (provablyDisjointInHostSpace(stored, inSpans[i], outputs[k], inputs[i])) continue;
      if (members != nullptr && rangeInputIsUnread_(*members, plan, i)) continue;
      const bool laneLocal = plan.producer < 0 && stored.dense && inSpans[i].dense && stored.lo == inSpans[i].lo &&
                             stored.hi == inSpans[i].hi && sameLayout(outputs[k], inputs[i]) &&
                             (members == nullptr || rangeInputIsLaneLocal_(*members, plan, i, k));
      if (!laneLocal)
        return "chained output " + std::to_string(k) + " shares storage with input " + std::to_string(i);
    }
  }
  return "";
}

StorageOriginOf hostStorageOrigin() {
  return [](DataBuffer* buffer, StorageOrigin& origin) {
    void* host = buffer != nullptr ? buffer->primary() : nullptr;
    if (host == nullptr) return false;
    // Names the host address space (kHostAddressSpace), which is what makes rangeStorageHazard's
    // byte-level exemption apply to this lane and to no device-pointer lane.
    origin.space = kHostAddressSpace;
    origin.base = reinterpret_cast<intptr_t>(host);
    return true;
  };
}

std::string resolvedViewRangeStorageHazard(const kernelspec::DispatchRangePlan& plan, NativeSlot* slots,
                                           int startSlot, NDArray** externalInputs, int numExternalInputs,
                                           NDArray** outputSlots, int totalOutputSlots,
                                           const StorageOriginOf& originOf,
                                           const std::vector<kernelspec::RowDispatch>* members) {
  // Stored outputs against each other: never exempt.
  kernelspec::DispatchRangePlan storedOnly = plan;
  storedOnly.kernel.inputs.clear();
  std::string hazard =
      rangeStorageHazard(storedOnly, externalInputs, numExternalInputs, outputSlots, totalOutputSlots, originOf, members);
  if (!hazard.empty()) return hazard;

  auto arrayOf = [&](const kernelspec::SlotOperand& operand) {
    return planSourceArray(static_cast<int>(operand.id), externalInputs, numExternalInputs, outputSlots,
                           totalOutputSlots);
  };
  // One allocation in the lane's address space: the same DataBuffer, or two
  // DataBuffers the lane addresses at the same origin.
  auto sameAllocation = [&](DataBuffer* a, DataBuffer* b) {
    if (a == nullptr || b == nullptr) return false;
    if (a == b) return true;
    StorageOrigin first, second;
    return originOf(a, first) && originOf(b, second) && first.space == second.space && first.base == second.base;
  };
  std::vector<char> resolvedView(plan.kernel.outputs.size(), 0);
  bool anyResolvedView = false;
  for (size_t member = 0; member < plan.outputs.size() && member < plan.inputs.size(); ++member) {
    if (slotRecordsDeviceWork(slots[startSlot + static_cast<int>(member)]) || plan.inputs[member].empty()) continue;
    const kernelspec::RangeSource& source = plan.inputs[member].front();
    if (source.internal() || source.argument < 0 ||
        static_cast<size_t>(source.argument) >= plan.kernel.inputs.size())
      continue;
    const kernelspec::SlotOperand& read = plan.kernel.inputs[static_cast<size_t>(source.argument)];
    if (read.role != kernelspec::OperandRole::DATA) continue;
    NDArray* input = arrayOf(read);
    if (input == nullptr) continue;
    for (const int output : plan.outputs[member]) {
      if (output < 0 || static_cast<size_t>(output) >= plan.kernel.outputs.size()) continue;
      const kernelspec::SlotOperand& stored = plan.kernel.outputs[static_cast<size_t>(output)];
      NDArray* view = arrayOf(stored);
      if (view == nullptr || !sameAllocation(view->dataBuffer(), input->dataBuffer()) ||
          view->dataType() != input->dataType() || stored.type != read.type)
        continue;
      resolvedView[static_cast<size_t>(output)] = 1;
      anyResolvedView = true;
    }
  }
  if (!anyResolvedView)
    return rangeStorageHazard(plan, externalInputs, numExternalInputs, outputSlots, totalOutputSlots, originOf, members);
  // Every other output keeps every central pair.
  kernelspec::DispatchRangePlan readChecked = plan;
  readChecked.kernel.outputs.clear();
  for (size_t output = 0; output < plan.kernel.outputs.size(); ++output)
    if (!resolvedView[output]) readChecked.kernel.outputs.push_back(plan.kernel.outputs[output]);
  return rangeStorageHazard(readChecked, externalInputs, numExternalInputs, outputSlots, totalOutputSlots, originOf, members);
}

namespace {
bool isFastChainableCastDispatch_(const kernelspec::RowDispatch& d) {
  return d.kind == kernelspec::RowProgramKind::CAST &&
         d.layout.storageAction == kernelspec::LayoutStorageAction::LOGICAL &&
         d.castPairs.size() == 1 && d.slot.inputs.size() == 1 && d.slot.outputs.size() == 1 &&
         d.castPairs[0].source == 0 && d.slot.inputs[0].shape == d.slot.outputs[0].shape &&
         d.slot.outputs[0].elements() > 0;
}

bool mapHasFoldOrMismatchedOutput_(const kernelspec::RowDispatch& d, const std::vector<LongType>& space) {
  for (const auto& output : d.map.outputs) {
    if (!output.sumAxes.empty() || output.shape != space) return true;
  }
  return false;
}

bool canStructurallyFuseWholeRange_(const std::vector<kernelspec::RowDispatch>& members) {
  if (members.size() <= 1) return true;
  const kernelspec::RowDispatch& head = members.front();
  const bool headProducer =
      head.kind == kernelspec::RowProgramKind::REDUCE || kernelspec::stagesAsMatmul(head.kind);
  const bool headCast = !headProducer && isFastChainableCastDispatch_(head);
  const bool headCanChain =
      head.hasProgram() && !kernelspec::dispatchDrawsRuntimeState(head) && head.kernelStatusCode == 0 &&
      ((headProducer && head.slot.outputs.size() == 1) || headCast ||
       (head.kind == kernelspec::RowProgramKind::MAP &&
        (head.map.invocation.spec == nullptr ||
         !exprGraphAddressesMemberInputsDirectly_(head.map.invocation.spec->body)) &&
        !mapHasFoldOrMismatchedOutput_(head, head.map.space)));
  if (!headCanChain) return false;
  const std::vector<LongType>& headSpace =
      (headProducer || headCast) ? head.slot.outputs.front().shape : head.map.space;
  for (size_t i = 1; i < members.size(); ++i) {
    const kernelspec::RowDispatch& m = members[i];
    if (!m.hasProgram() || m.kernelStatusCode != 0 || m.slot.device.ordinal != head.slot.device.ordinal ||
        kernelspec::dispatchDrawsRuntimeState(m)) {
      return false;
    }
    if (isFastChainableCastDispatch_(m)) {
      if (m.slot.outputs.front().shape != headSpace) return false;
    } else if (m.kind != kernelspec::RowProgramKind::MAP || m.map.space != headSpace ||
               (m.map.invocation.spec != nullptr &&
                exprGraphAddressesMemberInputsDirectly_(m.map.invocation.spec->body)) ||
               mapHasFoldOrMismatchedOutput_(m, headSpace)) {
      return false;
    }
  }
  return true;
}

using AfterPlanMutFn = std::function<std::string(
    std::vector<kernelspec::RowDispatch>&, std::vector<LongType>&,
    const kernelspec::DispatchRangePlan&, int, int, int)>;

std::vector<DispatchRun> planDispatchRunsImpl_(const std::vector<kernelspec::RowDispatch>& dispatches,
                                               const std::vector<std::string>& rejections,
                                               const DispatchRunPolicy& policy,
                                               bool populateSingleMemberDispatches,
                                               std::vector<kernelspec::RowDispatch>* movableDispatches = nullptr,
                                               const AfterPlanMutFn* afterPlanMut = nullptr) {
  std::vector<DispatchRun> runs;
  const int count = static_cast<int>(dispatches.size());
  runs.reserve(static_cast<size_t>(count));
  if (rejections.size() != dispatches.size())
    THROW_EXCEPTION("planDispatchRuns: the rejection list does not parallel the dispatch list");
  auto visibleFor = [&](int first, int last) {
    return policy.visibleOutputs ? policy.visibleOutputs(first, last) : std::vector<LongType>{};
  };
  auto finish = [&](DispatchRun&& run) {
    runs.push_back(std::move(run));
    if (policy.emitted) policy.emitted(runs.back());
  };
  for (int at = 0; at < count;) {
    if (!rejections[static_cast<size_t>(at)].empty()) {
      DispatchRun run;
      run.first = at;
      run.last = at;
      while (run.last + 1 < count && !rejections[static_cast<size_t>(run.last + 1)].empty()) run.last++;
      at = run.last + 1;
      finish(std::move(run));
      continue;
    }
    DispatchRun run;
    run.first = at;
    run.last = at;
    run.compiled = true;
    // Borrow head from the immutable dispatches vector before any move into run.members.
    const kernelspec::RowDispatch& headInit = dispatches[static_cast<size_t>(at)];
    const int headDeviceOrdinal = headInit.slot.device.ordinal;
    const bool headProducer =
        headInit.kind == kernelspec::RowProgramKind::REDUCE || kernelspec::stagesAsMatmul(headInit.kind);
    const bool headCast = !headProducer && isFastChainableCastDispatch_(headInit);
    const bool headCanChain =
        headInit.hasProgram() && !kernelspec::dispatchDrawsRuntimeState(headInit) && headInit.kernelStatusCode == 0 &&
        ((headProducer && headInit.slot.outputs.size() == 1) || headCast ||
         headInit.kind == kernelspec::RowProgramKind::MAP);
    auto currentHeadSpace = [&]() -> const std::vector<LongType>* {
      if (!headCanChain) return nullptr;
      const kernelspec::RowDispatch& h =
          run.members.empty() ? dispatches[static_cast<size_t>(at)] : run.members.front();
      return &((headProducer || headCast) ? h.slot.outputs.front().shape : h.map.space);
    };
    const std::vector<LongType>* headSpaceInit = currentHeadSpace();
    size_t reserveCount = 1;
    if (policy.fuse && headCanChain) {
      const int maxCap = (policy.maxMembers > 0) ? policy.maxMembers : 16;
      const int maxLook = std::min(count - at, std::min(maxCap, 16));
      while (static_cast<int>(reserveCount) < maxLook &&
             rejections[static_cast<size_t>(at + static_cast<int>(reserveCount))].empty()) {
        const kernelspec::RowDispatch& look = dispatches[static_cast<size_t>(at + static_cast<int>(reserveCount))];
        if (!look.hasProgram() || look.kernelStatusCode != 0 || look.slot.device.ordinal != headDeviceOrdinal) {
          break;
        }
        if (!kernelspec::dispatchDrawsRuntimeState(look)) {
          const bool lookCast = isFastChainableCastDispatch_(look);
          if (lookCast) {
            if (look.slot.outputs.front().shape != *headSpaceInit) break;
          } else if (look.kind != kernelspec::RowProgramKind::MAP || look.map.space != *headSpaceInit) {
            break;
          }
        }
        ++reserveCount;
      }
    }
    if (populateSingleMemberDispatches) {
      run.members.reserve(reserveCount);
      if (movableDispatches != nullptr) {
        run.members.push_back(std::move((*movableDispatches)[static_cast<size_t>(at)]));
      } else {
        run.members.emplace_back();
        copyActiveRowDispatchRuns_(dispatches[static_cast<size_t>(at)], run.members.back());
      }
    }
    bool hasVisible = false;
    while (policy.fuse && run.last + 1 < count &&
           (policy.maxMembers <= 0 || run.last + 1 - run.first + 1 <= policy.maxMembers) &&
           rejections[static_cast<size_t>(run.last + 1)].empty()) {
      const int next = run.last + 1;
      const kernelspec::RowDispatch& cand = dispatches[static_cast<size_t>(next)];
      // O(1) structural pre-filter mirroring planDispatchRange's head/member checks BEFORE
      // moving/copying RowDispatch into run.members or computing visibleFor(run.first, next).
      if (!headCanChain || !cand.hasProgram() || cand.kernelStatusCode != 0 ||
          cand.slot.device.ordinal != headDeviceOrdinal) {
        if (!policy.beforePlan || !DSP_DIAG_ENABLED(FUSION)) break;
      } else if (!kernelspec::dispatchDrawsRuntimeState(cand)) {
        const std::vector<LongType>* headSpace = currentHeadSpace();
        const bool candCast = isFastChainableCastDispatch_(cand);
        if (candCast) {
          if (cand.slot.outputs.front().shape != *headSpace) {
            run.stopReason = "every chained member must be a MAP over the producer's output space";
            break;
          }
        } else if (cand.kind != kernelspec::RowProgramKind::MAP || cand.map.space != *headSpace) {
          run.stopReason = "every chained member must be a MAP over the producer's output space";
          break;
        }
      }
      if (run.members.empty()) {
        run.members.reserve(std::max<size_t>(reserveCount, 2));
        if (movableDispatches != nullptr) {
          run.members.push_back(std::move((*movableDispatches)[static_cast<size_t>(at)]));
        } else {
          run.members.emplace_back();
          copyActiveRowDispatchRuns_(dispatches[static_cast<size_t>(at)], run.members.back());
        }
      }
      if (movableDispatches != nullptr) {
        run.members.push_back(std::move((*movableDispatches)[static_cast<size_t>(next)]));
      } else {
        run.members.emplace_back();
        copyActiveRowDispatchRuns_(cand, run.members.back());
      }
      auto rejectNext = [&]() {
        if (movableDispatches != nullptr) {
          (*movableDispatches)[static_cast<size_t>(next)] = std::move(run.members.back());
        }
        run.members.pop_back();
      };
      std::vector<LongType> visible = visibleFor(run.first, next);
      if (policy.beforePlan) {
        run.stopReason = policy.beforePlan(run.members, visible, run.first, run.last, next);
        if (!run.stopReason.empty()) {
          rejectNext();
          break;
        }
      }
      const kernelspec::DispatchRangePlan plan = kernelspec::planDispatchRange(run.members, visible);
      if (!plan.ok()) {
        run.stopReason = plan.rejection;
        rejectNext();
        break;
      }
      if (afterPlanMut != nullptr && *afterPlanMut) {
        run.stopReason = (*afterPlanMut)(run.members, visible, plan, run.first, run.last, next);
        if (!run.stopReason.empty()) {
          rejectNext();
          break;
        }
      } else if (policy.afterPlan) {
        run.stopReason = policy.afterPlan(run.members, visible, plan, run.first, run.last, next);
        if (!run.stopReason.empty()) {
          rejectNext();
          break;
        }
      }
      run.visible = std::move(visible);
      hasVisible = true;
      run.last = next;
    }
    if (!hasVisible && (populateSingleMemberDispatches || run.last > run.first)) {
      run.visible = visibleFor(run.first, run.last);
    }
    at = run.last + 1;
    finish(std::move(run));
  }
  return runs;
}
}  // namespace

std::vector<DispatchRun> planDispatchRuns(const std::vector<kernelspec::RowDispatch>& dispatches,
                                          const std::vector<std::string>& rejections,
                                          const DispatchRunPolicy& policy) {
  return planDispatchRunsImpl_(dispatches, rejections, policy, /*populateSingleMemberDispatches=*/true);
}

std::string kernelLaneSlotRejection(const char* engine, const kernelspec::DeviceProfile& device,
                                    const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) {
  std::string why = rangeBounds(request, slots, slotIndex, slotIndex, request.totalSlots);
  if (!why.empty()) return why;
  why = placementRejection(engine, device, slots, slotIndex, slotIndex);
  if (!why.empty()) return why;
  try {
    const int total = request.totalSlots > 0 ? request.totalSlots : slotIndex + 1;
    if (g_activeBuildSegmentsMemoDepth.load(std::memory_order_relaxed) > 0 &&
        request.artifactOutputDirectory.empty()) {
      BuildSegmentsAdmissionMemo& memo = gBuildSegmentsMemo;
      if (memo.depth > 0 && memo.slots == slots) {
        if (!request.explicitSegmentOverride && !kernelspec::kernelSpecCensusAbsorbsDefect()) {
          const BuildSegmentsInputShapeReachability* reach =
              ensureBuildSegmentsInputShapeReachability_(slots, total, request);
          if (reach != nullptr && static_cast<size_t>(slotIndex) < reach->slotInputsShaped.size() &&
              !reach->slotInputsShaped[static_cast<size_t>(slotIndex)]) {
            const auto bad = reach->slotFirstUnshapedInput[static_cast<size_t>(slotIndex)];
            return "input " + std::to_string(bad.first) + " (source " + std::to_string(bad.second) +
                   ") has no recorded shape";
          }
        }
        const bool slotHasLive = slotHasAnyLiveOutputSlot_(
            slots, slotIndex, total, request.liveOutputSlots, request.numLiveOutputSlots);
        const bool forceNoLive = !slotHasLive && request.liveOutputSlots != nullptr;
        BuildSegmentsMissingShapeKey shapeMissKey;
        shapeMissKey.slotIndex = slotIndex;
        shapeMissKey.totalSlots = total;
        shapeMissKey.recordsKernelStatus = kernelspec::dispatchRecordsKernelStatus(device);
        shapeMissKey.liveOutputSlots = forceNoLive ? nullptr : request.liveOutputSlots;
        shapeMissKey.numLiveOutputSlots = forceNoLive ? 0 : request.numLiveOutputSlots;
        shapeMissKey.externalInputShapeInfos = request.externalInputShapeInfos;
        shapeMissKey.numExternalInputShapeInfos = request.numExternalInputShapeInfos;
        {
          auto msIt = memo.missingShapeRejections.find(shapeMissKey);
          if (msIt != memo.missingShapeRejections.end()) return msIt->second;
        }
        const std::string* compactPrefix = nullptr;
        const uint32_t prefixId = internBuildSegmentsPrefixId(engine, device, request, total, &compactPrefix, forceNoLive);
        const uint64_t slotKey = packBuildSegmentsIntKey(prefixId, slotIndex);
        if (auto rIt = memo.slotRejectionEntries.find(slotKey);
            rIt != memo.slotRejectionEntries.end()) {
          return rIt->second.rejection;
        }
        auto it = memo.slotEntries.find(slotKey);
        if (it != memo.slotEntries.end()) {
          return it->second.rejection;
        }
        // Same contract as admitLaneRange: guard caller error context only when actually
        // running description/dispatch/admission (skipped on O(1) memo hits above).
        // First probe persistentSlotDescAdmitCache via zero-alloc buildSlotDescKeyFast
        // (avoids 700+ SlotDescriptor + DeviceProfile + vector heap copies per model).
        kernelspec::RegisteredLaneTables slotTables;
        const bool hasTables =
            !kernelspec::kernelSpecCensusAbsorbsDefect() && kernelspec::findLaneTables(engine, slotTables);
        std::string& descKeyBuf = memo.scratchDescKeyBuf;
        std::string& pDescKeyBuf = memo.scratchPDescKeyBuf;
        if (hasTables && kernelspec::probeDepth() == 0 &&
            kernelspec::boundEmissionOracleTape() == nullptr &&
            request.artifactOutputDirectory.empty() &&
            kernelspec::buildSlotDescKeyFast(device, slots, slotIndex, total,
                                             request.externalInputShapeInfos,
                                             request.numExternalInputShapeInfos,
                                             request.runtimeCompilationAllowed,
                                             request.runtimeArtifactDirectory,
                                             request.artifactOutputDirectory, descKeyBuf,
                                             forceNoLive ? nullptr : request.liveOutputSlots,
                                             forceNoLive ? 0 : request.numLiveOutputSlots,
                                             request.externalInputOffsets)) {
          const kernelspec::DeviceProfile* active = kernelspec::activeAdmissionDevice();
          const std::string& devKey = cachedDeviceProfileKey_(active != nullptr ? *active : device);
          pDescKeyBuf.clear();
          buildPersistentKeyInto(reinterpret_cast<const void*>(slotTables.accessor), devKey,
                                 descKeyBuf.data(), descKeyBuf.size(), pDescKeyBuf);
          const uint64_t descStamp = kernelspec::emissionOracleStamp();
          auto& dcache = persistentSlotDescAdmitCache();
          std::lock_guard<std::mutex> lock(dcache.mutex);
          if (dcache.oracleStamp == descStamp) {
            auto dit = dcache.entries.find(pDescKeyBuf);
            if (dit != dcache.entries.end()) {
              std::string finalWhy = dit->second.rejection;
              bool finalRegion = dit->second.nativeRegion;
              const bool isRaw = dit->second.isRawBufferCopy;
              if (finalWhy.empty() && finalRegion) {
                const std::string unbuildable = nativeSlotRegionRejection(
                    slots[slotIndex], slotTables.traits(slotTables.accessor).bindsNativeRegionRandomGenerator);
                if (!unbuildable.empty()) {
                  finalWhy = unbuildable;
                  finalRegion = false;
                }
              }
              memo.slotRejectionEntries.emplace(
                  slotKey, SlotDescAdmitValue{finalWhy, finalRegion, isRaw});
              return finalWhy;
            }
          }
        }
        const ErrorContextProbeGuard callerError;
        kernelspec::SlotDescriptor describedOwned;
        const kernelspec::SlotDescriptor& described =
            *describeLaneSlotConstPtr_(device, request, slots, slotIndex, total, describedOwned);
        if (!described.rejection.empty() &&
            described.rejection.find("has no recorded shape") != std::string::npos) {
          memo.missingShapeRejections.emplace(shapeMissKey, described.rejection);
          memo.slotRejectionEntries.emplace(
              slotKey, SlotDescAdmitValue{described.rejection, false, false});
          return described.rejection;
        }
        const bool descEligible = buildLaneSlotDescKey(described, descKeyBuf);
        const bool usePersistentDesc = descEligible && hasTables && kernelspec::probeDepth() == 0 &&
                                       kernelspec::boundEmissionOracleTape() == nullptr &&
                                       described.compilation.artifactOutputDirectory.empty();
        pDescKeyBuf.clear();
        uint64_t descStamp = 0;
        if (usePersistentDesc) {
          const kernelspec::DeviceProfile* active = kernelspec::activeAdmissionDevice();
          const std::string& devKey = cachedDeviceProfileKey_(active != nullptr ? *active : described.device);
          buildPersistentKeyInto(reinterpret_cast<const void*>(slotTables.accessor), devKey,
                                 descKeyBuf.data(), descKeyBuf.size(), pDescKeyBuf);
          descStamp = kernelspec::emissionOracleStamp();
          auto& dcache = persistentSlotDescAdmitCache();
          std::lock_guard<std::mutex> lock(dcache.mutex);
          if (dcache.oracleStamp != descStamp) {
            dcache.entries.clear();
            dcache.totalKeyBytes = 0;
            dcache.oracleStamp = descStamp;
          } else {
            auto dit = dcache.entries.find(pDescKeyBuf);
            if (dit != dcache.entries.end()) {
              std::string finalWhy = dit->second.rejection;
              bool finalRegion = dit->second.nativeRegion;
              const bool isRaw = dit->second.isRawBufferCopy;
              if (finalWhy.empty() && finalRegion) {
                const std::string unbuildable = nativeSlotRegionRejection(
                    slots[slotIndex], slotTables.traits(slotTables.accessor).bindsNativeRegionRandomGenerator);
                if (!unbuildable.empty()) {
                  finalWhy = unbuildable;
                  finalRegion = false;
                }
              }
              memo.slotRejectionEntries.emplace(
                  slotKey, SlotDescAdmitValue{finalWhy, finalRegion, isRaw});
              return finalWhy;
            }
          }
        }
        std::shared_ptr<const kernelspec::RowDispatch> borrowedDispatch;
        const kernelspec::RowDispatch& dispatched = *dispatchDescribedSlotMemoizedConstPtr_(
            described, memo.dispatchStructuralEntries, descKeyBuf, descEligible, compactPrefix,
            memo.scratchDispatch, borrowedDispatch);
        const bool isRaw = dispatched.hasProgram() && dispatched.kind == kernelspec::RowProgramKind::LAYOUT &&
                           dispatched.layout.storageAction == kernelspec::LayoutStorageAction::BUFFER_BYTES;
        bool nativeRegion = false;
        bool slotSpecificRejection = false;
        std::string rejection;
        if (hasTables) {
          rejection = admitSlotMemberOnLaneMemoized(
              slotTables, dispatched, slots[slotIndex], &nativeRegion,
              memo.probeStructuralEntries, memo.scratchProbeKeyBuf, compactPrefix, &slotSpecificRejection);
        } else {
          rejection =
              admitSlotMemberOnRegisteredLane(engine, dispatched, slots[slotIndex], &nativeRegion).text();
        }
        if (!dispatched.slot.rejection.empty() &&
            dispatched.slot.rejection.find("has no recorded shape") != std::string::npos) {
          memo.missingShapeRejections.emplace(shapeMissKey, rejection);
        }
        if (usePersistentDesc && !pDescKeyBuf.empty()) {
          const SlotDescAdmitValue cachedVal =
              slotSpecificRejection ? SlotDescAdmitValue{"", true, isRaw}
                                    : SlotDescAdmitValue{rejection, nativeRegion, isRaw};
          auto& dcache = persistentSlotDescAdmitCache();
          std::lock_guard<std::mutex> lock(dcache.mutex);
          if (dcache.oracleStamp == descStamp) {
            if (dcache.entries.size() >= kMaxPersistentLaneAdmitCacheEntries ||
                dcache.totalKeyBytes + pDescKeyBuf.size() > kMaxPersistentLaneAdmitCacheBytes) {
              dcache.entries.clear();
              dcache.totalKeyBytes = 0;
            }
            if (pDescKeyBuf.size() <= kMaxPersistentLaneAdmitCacheBytes) {
              if (dcache.entries.emplace(pDescKeyBuf, cachedVal).second) {
                dcache.totalKeyBytes += pDescKeyBuf.size();
              }
            }
          }
        }
        memo.slotRejectionEntries.emplace(
            slotKey, SlotDescAdmitValue{rejection, nativeRegion, isRaw});
        return rejection;
      }
    }
    kernelspec::RegisteredLaneTables slotTables;
    const bool hasTables =
        !kernelspec::kernelSpecCensusAbsorbsDefect() && request.artifactOutputDirectory.empty() &&
        kernelspec::findLaneTables(engine, slotTables);
    if (hasTables && kernelspec::probeDepth() == 0 &&
        kernelspec::boundEmissionOracleTape() == nullptr) {
      auto& memoScratch = gBuildSegmentsMemo;
      std::string& nonMemoDescKeyBuf = memoScratch.scratchNonMemoDescKeyBuf;
      std::string& nonMemoPDescKeyBuf = memoScratch.scratchNonMemoPDescKeyBuf;
      if (kernelspec::buildSlotDescKeyFast(device, slots, slotIndex, total,
                                           request.externalInputShapeInfos,
                                           request.numExternalInputShapeInfos,
                                           request.runtimeCompilationAllowed,
                                           request.runtimeArtifactDirectory,
                                           request.artifactOutputDirectory, nonMemoDescKeyBuf,
                                           request.liveOutputSlots,
                                           request.numLiveOutputSlots,
                                           request.externalInputOffsets)) {
        const kernelspec::DeviceProfile* active = kernelspec::activeAdmissionDevice();
        const std::string& devKey = cachedDeviceProfileKey_(active != nullptr ? *active : device);
        nonMemoPDescKeyBuf.clear();
        buildPersistentKeyInto(reinterpret_cast<const void*>(slotTables.accessor), devKey,
                               nonMemoDescKeyBuf.data(), nonMemoDescKeyBuf.size(), nonMemoPDescKeyBuf);
        const uint64_t descStamp = kernelspec::emissionOracleStamp();
        auto& dcache = persistentSlotDescAdmitCache();
        std::lock_guard<std::mutex> lock(dcache.mutex);
        if (dcache.oracleStamp == descStamp) {
          auto dit = dcache.entries.find(nonMemoPDescKeyBuf);
          if (dit != dcache.entries.end()) {
            std::string finalWhy = dit->second.rejection;
            if (finalWhy.empty() && dit->second.nativeRegion) {
              const std::string unbuildable = nativeSlotRegionRejection(
                  slots[slotIndex], slotTables.traits(slotTables.accessor).bindsNativeRegionRandomGenerator);
              if (!unbuildable.empty()) finalWhy = unbuildable;
            }
            return finalWhy;
          }
        }
      }
    }
    const ErrorContextProbeGuard callerError;
    kernelspec::RowDispatch dispatched = dispatchLaneSlot(device, request, slots, slotIndex, total);
    if (hasTables) {
      std::unordered_map<std::string, LaneMemberMemoValue> localMemo;
      std::string& keyBuf = gBuildSegmentsMemo.scratchLocalKeyBuf;
      return admitSlotMemberOnLaneMemoized(slotTables, dispatched, slots[slotIndex], nullptr, localMemo, keyBuf);
    }
    return admitSlotMemberOnRegisteredLane(engine, dispatched, slots[slotIndex]).text();
  } catch (const std::exception& e) {
    if (!kernelspec::kernelSpecCensusAbsorbsDefect()) throw;
    return std::string(engine) + " slot admission failed: " + e.what();
  }
}

std::string kernelLaneSegmentRejection(const char* engine, const kernelspec::DeviceProfile& device,
                                       const GraphBackendRequest& request, NativeSlot* slots,
                                       int start, int end, int totalSlots) {
  struct LaneSegTimingGuard {
    const bool enabled;
    const char* eng;
    int s0, s1;
    bool memo;
    std::chrono::steady_clock::time_point t0;
    LaneSegTimingGuard(const char* e, int a, int b, bool m)
        : enabled(DSP_DIAG_ENABLED(TIMING)), eng(e), s0(a), s1(b), memo(m),
          t0(enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    ~LaneSegTimingGuard() {
      if (!enabled) return;
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (ms >= 1.0) {
        DSP_DIAG(TIMING, "lane_seg_reject engine=%s seg=[%d-%d] memo=%d ms=%.2f",
                 eng != nullptr ? eng : "?", s0, s1, memo ? 1 : 0, ms);
      }
    }
  };
  const bool useMemo = gBuildSegmentsMemo.depth > 0 && gBuildSegmentsMemo.slots == slots &&
                       request.artifactOutputDirectory.empty();
  const LaneSegTimingGuard timingGuard(engine, start, end, useMemo);
  if (useMemo) {
    std::string why = rangeBounds(request, slots, start, end, totalSlots);
    if (!why.empty()) return why;
    if (engine == nullptr || *engine == '\0') return "the backend names no KernelLane engine";
    if (device.engine != engine || device.ordinal < 0) return "the lane has no enumerated device profile";
    kernelspec::RegisteredLaneTables tables;
    if (!kernelspec::findLaneTables(engine, tables)) return "the lane registered no tables";
    const kernelspec::LaneTableTraits& traits = tables.traits(tables.accessor);
    if (traits.kind == kernelspec::LaneKind::DELEGATION || traits.rangeCompiledOutsideDispatchKernel) {
      const int knownTotal = totalSlots > 0 ? totalSlots : request.totalSlots;
      const int readableTotal = knownTotal > 0 ? knownTotal : end + 1;
      const std::string* compactPrefix = nullptr;
      const uint32_t prefixId = internBuildSegmentsPrefixId(engine, device, request, readableTotal, &compactPrefix);
      const uint64_t prefixKey = packBuildSegmentsIntKey(prefixId, start);
      auto& st = gBuildSegmentsMemo.prefixStates[prefixKey];
      if (st.firstRejectEnd >= 0 && st.firstRejectEnd <= end) {
        return st.rejection;
      }
      if (st.lastValidatedEnd < start || end >= st.lastValidatedEnd) {
        try {
          const ErrorContextProbeGuard callerError;
          const int firstToCheck = st.lastValidatedEnd < start ? start : (st.lastValidatedEnd + 1);
          if (end >= firstToCheck && !request.explicitSegmentOverride &&
              !kernelspec::kernelSpecCensusAbsorbsDefect()) {
            int missingSlot = -1;
            const std::string missingWhy =
                firstUnrecordedExternalInputRejection(request, device, slots, firstToCheck, end, missingSlot);
            if (!missingWhy.empty()) {
              st.firstRejectEnd = missingSlot;
              st.rejection = missingWhy;
              return st.rejection;
            }
          }
          if (end > firstToCheck && !request.explicitSegmentOverride &&
              !kernelspec::kernelSpecCensusAbsorbsDefect()) {
            bool witnessNeedsProbe = false;
            const int witness = findRejectWitnessCandidate(slots, engine, firstToCheck, end, witnessNeedsProbe);
            if (witness >= firstToCheck && witness <= end) {
              std::string witnessWhy;
              bool witnessFromMemo = false;
              auto sIt = gBuildSegmentsMemo.slotEntries.find(packBuildSegmentsIntKey(prefixId, witness));
              if (sIt != gBuildSegmentsMemo.slotEntries.end()) {
                witnessWhy = sIt->second.rejection;
                witnessFromMemo = true;
              }
              if (!witnessFromMemo) {
                const kernelspec::RowDispatch witnessMember =
                    dispatchLaneSlot(device, request, slots, witness, readableTotal);
                bool witnessNative = false;
                if (!witnessNeedsProbe) {
                  const kernelspec::ProbeDepthScope skipProbe;
                  witnessWhy = admitSlotMemberOnLane(tables, witnessMember, slots[witness], &witnessNative).text();
                } else {
                  witnessWhy = admitSlotMemberOnLane(tables, witnessMember, slots[witness], &witnessNative).text();
                }
              }
              if (!witnessWhy.empty()) {
                recordLastRejectWitness(slots, engine, witness, witnessNeedsProbe);
                st.firstRejectEnd = witness;
                st.rejection = "slot " + std::to_string(witness) + ": " + witnessWhy;
                return st.rejection;
              }
            }
          }
          const auto typeName = [](DataType type, DataType liveType) {
            return liveType == DataType::UNKNOWN ? DataTypeUtils::asString(type)
                                                 : DataTypeUtils::asString(type) + " (the storage view of a " +
                                                       DataTypeUtils::asString(liveType) + " array)";
          };
          uint32_t noLivePrefixId = prefixId;
          if (request.liveOutputSlots != nullptr) {
            noLivePrefixId = internBuildSegmentsPrefixId(engine, device, request, readableTotal, nullptr, true);
          }
          auto makeSlotKey = [&](int s) -> uint64_t {
            const uint32_t slotPrefix =
                (request.liveOutputSlots != nullptr &&
                 !slotHasAnyLiveOutputSlot_(slots, s, readableTotal, request.liveOutputSlots, request.numLiveOutputSlots))
                    ? noLivePrefixId
                    : prefixId;
            return packBuildSegmentsIntKey(slotPrefix, s);
          };
          std::vector<kernelspec::RowDispatch> preDispatched;
          std::vector<int> preDispatchedPos;
          if (tables.hasProbeEmission && end > firstToCheck && !request.explicitSegmentOverride &&
              !kernelspec::kernelSpecCensusAbsorbsDefect()) {
            const size_t span = static_cast<size_t>(end - firstToCheck + 1);
            // Lazily append into preDispatched instead of eager preDispatched.resize(span):
            // an early Pass-1 rejection (e.g. slot 0-7 on OpenVINO) avoids a ~16 MB mmap +
            // page-fault storm for 800+ never-visited RowDispatch objects.
            preDispatched.reserve(std::min<size_t>(span, 16));
            preDispatchedPos.assign(span, -1);
            const kernelspec::ProbeDepthScope skipProbe;
            std::string pass1KeyBuf;
            std::string pass1DescKeyBuf;
            pass1KeyBuf.reserve(512);
            pass1DescKeyBuf.reserve(512);
            for (int s = firstToCheck; s <= end; ++s) {
              if (slots[s].targetDeviceId >= 0 && slots[s].targetDeviceId != device.ordinal) {
                st.firstRejectEnd = s;
                st.rejection = "slot " + std::to_string(s) + " is placed on another device";
                return st.rejection;
              }
              const uint64_t slotKey = makeSlotKey(s);
              const auto it = gBuildSegmentsMemo.slotEntries.find(slotKey);
              if (it != gBuildSegmentsMemo.slotEntries.end()) {
                if (!it->second.rejection.empty()) {
                  recordLastRejectWitness(slots, engine, s, false);
                  st.firstRejectEnd = s;
                  st.rejection = "slot " + std::to_string(s) + ": " + it->second.rejection;
                  return st.rejection;
                }
                continue;
              }
              const size_t idx = static_cast<size_t>(s - firstToCheck);
              preDispatched.emplace_back();
              kernelspec::RowDispatch& dispatchedSlot = preDispatched.back();
              dispatchLaneSlotMemoizedInto(
                  device, request, slots, s, readableTotal, gBuildSegmentsMemo.dispatchStructuralEntries,
                  pass1DescKeyBuf, compactPrefix, dispatchedSlot);
              bool predNativeRegion = false;
              const std::string predWhy = admitSlotMemberOnLaneMemoized(
                  tables, dispatchedSlot, slots[s], &predNativeRegion, gBuildSegmentsMemo.pass1StructuralEntries,
                  pass1KeyBuf, compactPrefix);
              if (!predWhy.empty()) {
                recordLastRejectWitness(slots, engine, s, false);
                auto [insIt, inserted] = gBuildSegmentsMemo.slotEntries.try_emplace(slotKey);
                if (inserted) {
                  insIt->second.member = std::move(dispatchedSlot);
                  insIt->second.nativeRegion = predNativeRegion;
                  insIt->second.rejection = predWhy;
                }
                preDispatched.pop_back();
                st.firstRejectEnd = s;
                st.rejection = "slot " + std::to_string(s) + ": " + predWhy;
                return st.rejection;
              }
              preDispatchedPos[idx] = static_cast<int>(preDispatched.size() - 1u);
            }
          }
          const bool useProbeMemo = !kernelspec::kernelSpecCensusAbsorbsDefect();
          std::string pass2KeyBuf;
          std::string pass2DescKeyBuf;
          if (useProbeMemo) pass2KeyBuf.reserve(512);
          pass2DescKeyBuf.reserve(512);
          for (int s = firstToCheck; s <= end; ++s) {
            if (slots[s].targetDeviceId >= 0 && slots[s].targetDeviceId != device.ordinal) {
              st.firstRejectEnd = s;
              st.rejection = "slot " + std::to_string(s) + " is placed on another device";
              return st.rejection;
            }
            const uint64_t slotKey = makeSlotKey(s);
            auto it = gBuildSegmentsMemo.slotEntries.find(slotKey);
            if (it == gBuildSegmentsMemo.slotEntries.end()) {
              auto [insIt, inserted] = gBuildSegmentsMemo.slotEntries.try_emplace(slotKey);
              bool committed = !inserted;
              struct SlotEntryRollback {
                std::unordered_map<uint64_t, BuildSegmentsSlotMemoEntry>& map;
                decltype(insIt) pos;
                bool& committed;
                ~SlotEntryRollback() {
                  if (!committed) map.erase(pos);
                }
              } rollback{gBuildSegmentsMemo.slotEntries, insIt, committed};
              if (inserted) {
                BuildSegmentsSlotMemoEntry& entry = insIt->second;
                const size_t idx = static_cast<size_t>(s - firstToCheck);
                const int prePos = (!preDispatchedPos.empty() && idx < preDispatchedPos.size())
                                       ? preDispatchedPos[idx]
                                       : -1;
                if (prePos >= 0) {
                  entry.member = std::move(preDispatched[static_cast<size_t>(prePos)]);
                } else {
                  dispatchLaneSlotMemoizedInto(device, request, slots, s, readableTotal,
                                               gBuildSegmentsMemo.dispatchStructuralEntries, pass2DescKeyBuf,
                                               compactPrefix, entry.member);
                }
                entry.rejection =
                    useProbeMemo
                        ? admitSlotMemberOnLaneMemoized(tables, entry.member, slots[s], &entry.nativeRegion,
                                                        gBuildSegmentsMemo.probeStructuralEntries, pass2KeyBuf,
                                                        compactPrefix)
                        : admitSlotMemberOnLane(tables, entry.member, slots[s], &entry.nativeRegion).text();
                committed = true;
              }
              it = insIt;
            }
            const BuildSegmentsSlotMemoEntry& entry = it->second;
            if (!entry.rejection.empty()) {
              recordLastRejectWitness(slots, engine, s, tables.hasProbeEmission);
              st.firstRejectEnd = s;
              st.rejection = "slot " + std::to_string(s) + ": " + entry.rejection;
              return st.rejection;
            }
            const size_t memberIdx = static_cast<size_t>(s - start);
            if (s == start) st.firstMemberKind = entry.member.kind;
            st.laneComputesMember = st.laneComputesMember || !entry.nativeRegion;

            // Incremental dispatchWorkingSetRejection (matches RowDispatchStages.cpp:1328).
            if (device.fusedWorkingSetBytes > 0) {
              const uint64_t limit = static_cast<uint64_t>(device.fusedWorkingSetBytes);
              for (const kernelspec::SlotOperand& output : entry.member.slot.outputs) {
                uint64_t elements = 1;
                for (LongType dim : output.shape) {
                  if (dim < 0) {
                    st.firstRejectEnd = s;
                    st.rejection = "working-set shape has a negative extent";
                    return st.rejection;
                  }
                  if (dim != 0 && elements > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(dim)) {
                    st.firstRejectEnd = s;
                    st.rejection = "working-set element count overflows";
                    return st.rejection;
                  }
                  elements *= static_cast<uint64_t>(dim);
                }
                const uint64_t width = DataTypeUtils::sizeOfElement(output.type);
                if (width == 0 ||
                    (elements != 0 && width > (std::numeric_limits<uint64_t>::max() - st.workingSetBytes) / elements)) {
                  st.firstRejectEnd = s;
                  st.rejection = "working-set byte count overflows or has an unknown storage width";
                  return st.rejection;
                }
                st.workingSetBytes += elements * width;
              }
              if (st.workingSetBytes > limit) {
                st.firstRejectEnd = s;
                st.rejection = "the estimated working set of " + std::to_string(st.workingSetBytes / 1024) +
                               "KB exceeds the " + std::to_string(limit / 1024) + "KB " + device.deviceId +
                               " capacity";
                return st.rejection;
              }
            }

            // Incremental storageRetypeEdgeRejection (matches RowDispatchRange.cpp:201).
            if (!traits.retypesStorageViewsInRange && st.retypeRejection.empty()) {
              auto visit = [&](const kernelspec::SlotOperand& operand, bool isOutput) {
                if (operand.id == kernelspec::SlotOperand::kUnwiredOperand || !st.retypeRejection.empty()) return;
                const auto found = st.heldTypes.find(operand.id);
                if (found == st.heldTypes.end()) {
                  st.heldTypes.emplace(operand.id, BuildSegmentsHeldType{operand.type, operand.liveType, memberIdx, isOutput});
                  return;
                }
                const BuildSegmentsHeldType& first = found->second;
                if (first.type == operand.type && first.liveType == operand.liveType) return;
                if (first.liveType == DataType::UNKNOWN && operand.liveType == DataType::UNKNOWN) return;
                st.retypeRejection = "value " + std::to_string(operand.id) + " is " +
                                     (first.output ? "written" : "read") + " by member " +
                                     std::to_string(first.member) + " as " + typeName(first.type, first.liveType) +
                                     " and " + (isOutput ? "written" : "read") + " by member " +
                                     std::to_string(memberIdx) + " as " + typeName(operand.type, operand.liveType) +
                                     "; the lane declares no bit-exact retype inside one range "
                                     "(LaneTableTraits::retypesStorageViewsInRange), so the value crosses a segment "
                                     "cut through memory, bound at each side's own type";
              };
              for (const kernelspec::SlotOperand& operand : entry.member.slot.inputs) visit(operand, false);
              for (const kernelspec::SlotOperand& operand : entry.member.slot.outputs) visit(operand, true);
            }

            // Incremental SHAPE_TABLE check (matches RowDispatchTemplates.h:5640).
            if (!traits.bindsRangeShapeTable && !st.hasShapeTable) {
              for (size_t state = 0; state < entry.member.runtimeState.size(); ++state) {
                if (kernelspec::runtimeStateContent(entry.member, state) == kernelspec::RuntimeStateContent::SHAPE_TABLE) {
                  st.hasShapeTable = true;
                  st.firstShapeTableMember = memberIdx;
                  st.firstShapeTableName = entry.member.slot.opName.empty() ? "op" : entry.member.slot.opName;
                  break;
                }
              }
            }
            st.lastValidatedEnd = s;
          }
        } catch (const std::exception& e) {
          if (!kernelspec::kernelSpecCensusAbsorbsDefect()) throw;
          return std::string(engine) + " range admission failed: " + e.what();
        }

        if (end > start && !st.retypeRejection.empty()) return st.retypeRejection;
        if (end > start && !traits.bindsRangeShapeTable && st.hasShapeTable) {
          return "member " + std::to_string(st.firstShapeTableMember) + " (" + st.firstShapeTableName +
                 ") carries a SHAPE_TABLE, which " + std::string(engine) +
                 " binds only per dispatch (LaneTableTraits::bindsRangeShapeTable, ADR-0194 R1)";
        }
        if (knownTotal > 0) {
          if (request.numRequestedOutputs < 0 ||
              (request.numRequestedOutputs > 0 && request.requestedOutputSlotIndices == nullptr)) {
            return "invalid requested-output table";
          }
        }
        // Profitability check (matches RowDispatchStages.cpp:1362).
        if (!st.laneComputesMember && !request.capabilityOnly) {
          return std::string(engine) + " range [" + std::to_string(start) + "-" + std::to_string(end) +
                 "]: the lane computes no member of the range: every member is a native region";
        }
        if (traits.foldOrder == kernelspec::LaneFoldOrder::HOST_CHUNKS && !traits.loneRangesProfitable &&
            (end - start + 1) < 2 && !request.capabilityOnly &&
            st.firstMemberKind != kernelspec::RowProgramKind::RANDOM_GENERATION) {
          return std::string(engine) + " range [" + std::to_string(start) + "-" + std::to_string(end) +
                 "]: ADR-0142: a host lane needs at least two members unless explicitly selected";
        }
        return "";
      }
    }
  }
  LaneSegmentAdmission admission;
  admitLaneRange(engine, device, request, slots, start, end, totalSlots, admission);
  return admission.rejection;
}

std::string GraphBackend::slotDeviceProfile(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex,
                                           kernelspec::DeviceProfile& profile) const {
  const std::string why = rangeBounds(request, slots, slotIndex, slotIndex, request.totalSlots);
  if (!why.empty()) return why;
  const char* engine = kernelLaneEngine();
  if (engine == nullptr || *engine == '\0') return "the backend is not a KernelSpec lowering lane";
  if (const BuildSegmentsDeviceProfileEntry* cached =
          resolveBuildSegmentsDeviceProfileEntry_(slots, engine, slots[slotIndex].targetDeviceId)) {
    if (!cached->found) return cached->error;
    profile = cached->profile;
    return "";
  }
  return kernelspec::findDeviceProfile(engine, slots[slotIndex].targetDeviceId, profile);
}

std::string GraphBackend::laneSlotRejection(const GraphBackendRequest& request, NativeSlot* slots, int slotIndex) const {
  const char* engine = kernelLaneEngine();
  if (engine != nullptr && *engine != '\0' &&
      g_activeBuildSegmentsMemoDepth.load(std::memory_order_relaxed) > 0) {
    BuildSegmentsAdmissionMemo& memo = gBuildSegmentsMemo;
    if (memo.depth > 0 && memo.slots == slots && slots != nullptr && slotIndex >= 0 &&
        (request.totalSlots <= 0 || slotIndex < request.totalSlots)) {
      if (memo.fastSlotActive && memo.fastBackend == this && memo.fastEngine == engine &&
          slotIndex < memo.fastSlotCount &&
          slots[slotIndex].targetDeviceId == memo.fastDeviceOrdinal &&
          request.totalSlots == memo.fastTotalSlots &&
          request.externalInputShapeInfos == memo.fastExtShapeInfos &&
          request.numExternalInputShapeInfos == memo.fastNumExtShapeInfos &&
          request.liveOutputSlots == memo.fastLiveOutputSlots &&
          request.numLiveOutputSlots == memo.fastNumLiveOutputSlots &&
          request.runtimeCompilationAllowed == memo.fastRuntimeCompileAllowed &&
          request.artifactOutputDirectory.empty() && !request.explicitSegmentOverride &&
          request.runtimeArtifactDirectory == memo.fastRuntimeArtifactDir &&
          memo.fastSlotAdmitted[static_cast<size_t>(slotIndex)] == 1) {
        return std::string();
      }
      if (const BuildSegmentsDeviceProfileEntry* cached =
              resolveBuildSegmentsDeviceProfileEntryFromMemo_(memo, slots, engine, slots[slotIndex].targetDeviceId)) {
        const std::string boundsWhy = rangeBounds(request, slots, slotIndex, slotIndex, request.totalSlots);
        recordLaneBackendNameOnceFromMemo_(memo, this, engine);
        if (!boundsWhy.empty()) return boundsWhy;
        if (!cached->found) return cached->error;
        std::string rej = kernelLaneSlotRejection(engine, cached->profile, request, slots, slotIndex);
        if (rej.empty() && request.artifactOutputDirectory.empty() && !request.explicitSegmentOverride &&
            request.totalSlots > 0 && !kernelspec::kernelSpecCensusAbsorbsDefect()) {
          const int targetDev = slots[slotIndex].targetDeviceId;
          const bool sameFastTable =
              memo.fastSlotActive && memo.fastBackend == this && memo.fastEngine == engine &&
              memo.fastDeviceOrdinal == targetDev && memo.fastTotalSlots == request.totalSlots &&
              memo.fastExtShapeInfos == request.externalInputShapeInfos &&
              memo.fastNumExtShapeInfos == request.numExternalInputShapeInfos &&
              memo.fastLiveOutputSlots == request.liveOutputSlots &&
              memo.fastNumLiveOutputSlots == request.numLiveOutputSlots &&
              memo.fastRuntimeCompileAllowed == request.runtimeCompilationAllowed &&
              memo.fastRuntimeArtifactDir == request.runtimeArtifactDirectory;
          if (!sameFastTable) {
            memo.fastSlotActive = true;
            memo.fastBackend = this;
            memo.fastEngine = engine;
            memo.fastDeviceOrdinal = targetDev;
            memo.fastSlotCount = request.totalSlots;
            memo.fastTotalSlots = request.totalSlots;
            memo.fastExtShapeInfos = request.externalInputShapeInfos;
            memo.fastNumExtShapeInfos = request.numExternalInputShapeInfos;
            memo.fastLiveOutputSlots = request.liveOutputSlots;
            memo.fastNumLiveOutputSlots = request.numLiveOutputSlots;
            memo.fastRuntimeCompileAllowed = request.runtimeCompilationAllowed;
            memo.fastRuntimeArtifactDir = request.runtimeArtifactDirectory;
            memo.fastSlotAdmitted.assign(static_cast<size_t>(request.totalSlots), 0);
          }
          if (slotIndex < memo.fastSlotCount) {
            memo.fastSlotAdmitted[static_cast<size_t>(slotIndex)] = 1;
          }
        }
        return rej;
      }
    }
  }
  kernelspec::DeviceProfile profile;
  const std::string why = slotDeviceProfile(request, slots, slotIndex, profile);
  // Record this backend's display name -> lane engine pairing so coverage
  // reporting (KernelLaneCoverage.h's recordLaneBackendName) can map a
  // compiled segment's GraphBackend::name() back to its kEngineXxx lane,
  // regardless of whether this particular slot admits.
  recordLaneBackendNameOnceInBuildSegments_(this, engine);
  return why.empty() ? kernelLaneSlotRejection(engine, profile, request, slots, slotIndex) : why;
}

LaneSegmentAdmission laneSegmentAdmission(const GraphBackend& backend, const GraphBackendRequest& request,
                                          NativeSlot* slots, int start, int end, int totalSlots) {
  LaneSegmentAdmission admission;
  std::string& why = admission.rejection;
  why = rangeBounds(request, slots, start, end, totalSlots);
  if (!why.empty()) return admission;
  kernelspec::DeviceProfile profile;
  why = backend.slotDeviceProfile(request, slots, start, profile);
  if (!why.empty()) return admission;
  // Resolve auto placement through the same registered-profile lookup, so
  // mixing an explicit placement with an auto slot cannot cross devices.
  const int startDevice = slots[start].targetDeviceId;
  for (int s = start + 1; s <= end; ++s) {
    if (slots[s].targetDeviceId == startDevice) continue;
    kernelspec::DeviceProfile member;
    why = backend.slotDeviceProfile(request, slots, s, member);
    if (!why.empty()) return admission;
    if (member.ordinal != profile.ordinal || member.profileKey() != profile.profileKey()) {
      why = "the range spans different device profiles";
      return admission;
    }
  }
  admission.device = profile;
  admitLaneRange(backend.kernelLaneEngine(), admission.device, request, slots, start, end, totalSlots, admission);
  return admission;
}

LaneSegmentAdmission laneSegmentAdmission(const char* engine, const kernelspec::DeviceProfile& device,
                                          const GraphBackendRequest& request, NativeSlot* slots, int start, int end,
                                          int totalSlots) {
  LaneSegmentAdmission admission;
  admission.device = device;
  admitLaneRange(engine, admission.device, request, slots, start, end, totalSlots, admission);
  return admission;
}

std::vector<LaneDispatchRun> laneDispatchRuns(const char* engine, const kernelspec::DeviceProfile& device,
                                              const GraphBackendRequest& request, NativeSlot* slots, int start,
                                              int end, int totalSlots, const LaneRangeCheck& check) {
  std::vector<LaneDispatchRun> runs;
  LaneDispatchRun whole;
  whole.first = start;
  whole.last = end;
  whole.admission.device = device;
  std::string& wholeWhy = whole.admission.rejection;
  wholeWhy = rangeBounds(request, slots, start, end, totalSlots);
  if (wholeWhy.empty()) wholeWhy = placementRejection(engine, device, slots, start, end);
  if (!wholeWhy.empty()) {
    runs.push_back(std::move(whole));
    return runs;
  }

  // Every member described and admitted once (admitLaneRange's member pass,
  // recording each refusal instead of stopping at the first).
  const int knownTotal = totalSlots > 0 ? totalSlots : request.totalSlots;
  const int readableTotal = knownTotal > 0 ? knownTotal : end + 1;
  const int count = end - start + 1;
  const bool useMemo = !kernelspec::kernelSpecCensusAbsorbsDefect() &&
                       g_activeBuildSegmentsMemoDepth.load(std::memory_order_relaxed) > 0 &&
                       gBuildSegmentsMemo.depth > 0 && gBuildSegmentsMemo.slots == slots &&
                       request.artifactOutputDirectory.empty();
  const bool useStructuralMemo = !kernelspec::kernelSpecCensusAbsorbsDefect() && (useMemo || count >= 4);
  kernelspec::RegisteredLaneTables laneTables;
  const bool haveLaneTables = useStructuralMemo && kernelspec::findLaneTables(engine, laneTables);
  const bool censusMode = kernelspec::kernelSpecCensusAbsorbsDefect();
  const bool useLazyBorrowed =
      count > 1 && useStructuralMemo && haveLaneTables && !censusMode &&
      request.artifactOutputDirectory.empty() && knownTotal > 0;
  const std::string* lazyPrefixNoLive = nullptr;
  const std::string* lazyPrefixWithLive = nullptr;
  if (useLazyBorrowed && useMemo) {
    internBuildSegmentsPrefixId(engine, device, request, readableTotal, &lazyPrefixNoLive,
                                request.liveOutputSlots != nullptr);
    if (request.liveOutputSlots != nullptr) {
      internBuildSegmentsPrefixId(engine, device, request, readableTotal, &lazyPrefixWithLive, false);
    } else {
      lazyPrefixWithLive = lazyPrefixNoLive;
    }
  }
  std::vector<kernelspec::RowDispatch> members(useLazyBorrowed ? 0 : static_cast<size_t>(count));
  std::vector<std::shared_ptr<const kernelspec::RowDispatch>> borrowedMembers(
      useLazyBorrowed ? static_cast<size_t>(count) : 0);
  std::vector<uint8_t> borrowedNeedsRemap(useLazyBorrowed ? static_cast<size_t>(count) : 0, 0);
  struct BorrowedIdRange {
    uint32_t offset = 0;
    uint32_t inCount = 0;
    uint32_t outCount = 0;
    uint8_t valid = 0;
  };
  std::vector<BorrowedIdRange> borrowedIdRanges(useLazyBorrowed ? static_cast<size_t>(count) : 0);
  std::vector<LongType> borrowedSlotIds;
  if (useLazyBorrowed) borrowedSlotIds.reserve(static_cast<size_t>(count) * 4);
  std::vector<std::string> rejections(static_cast<size_t>(count));
  std::vector<char> computes(static_cast<size_t>(count), 0);
  RowDispatchMemoMap localDispatchMemo;
  std::unordered_map<std::string, LaneMemberMemoValue> localProbeMemo;
  std::string localDescKeyBuf;
  std::string localProbeKeyBuf;
  if (useStructuralMemo && !useMemo) {
    if (!useLazyBorrowed) localDispatchMemo.reserve(64);
    localProbeMemo.reserve(64);
    localDescKeyBuf.reserve(512);
    localProbeKeyBuf.reserve(512);
  }
  auto& dispatchMemoRef = useMemo ? gBuildSegmentsMemo.dispatchStructuralEntries : localDispatchMemo;
  auto& probeMemoRef = useMemo ? gBuildSegmentsMemo.probeStructuralEntries : localProbeMemo;
  std::string& descKeyBuf = useMemo ? gBuildSegmentsMemo.scratchDescKeyBuf : localDescKeyBuf;
  std::string& probeKeyBuf = useMemo ? gBuildSegmentsMemo.scratchProbeKeyBuf : localProbeKeyBuf;
  bool everyMemberAdmitted = true;
  const ErrorContextProbeGuard outerErrorGuard;
  for (int i = 0; i < count; ++i) {
    const size_t at = static_cast<size_t>(i);
    const int s = start + i;
    try {
      if (useLazyBorrowed) {
        const std::string* lazyCompactPrefix = nullptr;
        if (useMemo) {
          const bool slotHasLive =
              request.liveOutputSlots != nullptr &&
              slotHasAnyLiveOutputSlot_(slots, s, readableTotal, request.liveOutputSlots, request.numLiveOutputSlots);
          lazyCompactPrefix = slotHasLive ? lazyPrefixWithLive : lazyPrefixNoLive;
        }
        bool needsRemap = false;
        BorrowedIdRange idRange;
        dispatchLaneSlotSharedPtr_(device, request, slots, s, readableTotal, dispatchMemoRef, descKeyBuf,
                                   borrowedMembers[at], needsRemap, &borrowedSlotIds,
                                   &idRange.offset, &idRange.inCount, &idRange.outCount, lazyCompactPrefix);
        borrowedNeedsRemap[at] = needsRemap ? 1 : 0;
        if (needsRemap && (idRange.inCount > 0 || idRange.outCount > 0)) {
          idRange.valid = 1;
          borrowedIdRanges[at] = idRange;
        }
        bool nativeRegion = false;
        rejections[at] = admitSlotMemberOnLaneMemoized(
            laneTables, *borrowedMembers[at], slots[s], &nativeRegion, probeMemoRef, probeKeyBuf, lazyCompactPrefix);
        computes[at] = nativeRegion ? 0 : 1;
      } else if (useMemo) {
        const bool slotHasLive = slotHasAnyLiveOutputSlot_(
            slots, s, readableTotal, request.liveOutputSlots, request.numLiveOutputSlots);
        const bool forceNoLive = !slotHasLive && request.liveOutputSlots != nullptr;
        const std::string* compactPrefix = nullptr;
        const uint32_t prefixId = internBuildSegmentsPrefixId(engine, device, request, readableTotal, &compactPrefix, forceNoLive);
        const uint64_t slotKey = packBuildSegmentsIntKey(prefixId, s);
        auto it = gBuildSegmentsMemo.slotEntries.find(slotKey);
        if (it != gBuildSegmentsMemo.slotEntries.end()) {
          copyActiveRowDispatchRuns_(it->second.member, members[at]);
          rejections[at] = it->second.rejection;
          computes[at] = it->second.nativeRegion ? 0 : 1;
        } else {
          auto [insIt, inserted] = gBuildSegmentsMemo.slotEntries.try_emplace(slotKey);
          bool committed = !inserted;
          struct SlotEntryRollback {
            std::unordered_map<uint64_t, BuildSegmentsSlotMemoEntry>& map;
            decltype(insIt) pos;
            bool& committed;
            ~SlotEntryRollback() {
              if (!committed) map.erase(pos);
            }
          } rollback{gBuildSegmentsMemo.slotEntries, insIt, committed};
          BuildSegmentsSlotMemoEntry& entry = insIt->second;
          if (inserted) {
            dispatchLaneSlotMemoizedInto(device, request, slots, s, readableTotal, dispatchMemoRef, descKeyBuf,
                                         compactPrefix, entry.member);
            if (haveLaneTables) {
              entry.rejection = admitSlotMemberOnLaneMemoized(
                  laneTables, entry.member, slots[s], &entry.nativeRegion, probeMemoRef, probeKeyBuf, compactPrefix);
            } else {
              entry.rejection =
                  admitSlotMemberOnRegisteredLane(engine, entry.member, slots[s], &entry.nativeRegion).text();
            }
            committed = true;
          }
          copyActiveRowDispatchRuns_(entry.member, members[at]);
          rejections[at] = entry.rejection;
          computes[at] = entry.nativeRegion ? 0 : 1;
        }
      } else if (useStructuralMemo && haveLaneTables) {
        const bool populateLocalDispatch =
            !(kernelspec::probeDepth() == 0 && !censusMode &&
              kernelspec::boundEmissionOracleTape() == nullptr &&
              request.artifactOutputDirectory.empty());
        dispatchLaneSlotMemoizedInto(device, request, slots, s, readableTotal, dispatchMemoRef, descKeyBuf, nullptr,
                                     members[at], populateLocalDispatch);
        bool nativeRegion = false;
        rejections[at] = admitSlotMemberOnLaneMemoized(
            laneTables, members[at], slots[s], &nativeRegion, probeMemoRef, probeKeyBuf, nullptr);
        computes[at] = nativeRegion ? 0 : 1;
      } else {
        members[at] = dispatchLaneSlot(device, request, slots, s, readableTotal);
        bool nativeRegion = false;
        rejections[at] = admitSlotMemberOnRegisteredLane(engine, members[at], slots[s], &nativeRegion).text();
        computes[at] = nativeRegion ? 0 : 1;
      }
    } catch (const std::exception& e) {
      if (!censusMode) throw;
      rejections[at] = std::string(engine) + " slot admission failed: " + e.what();
    }
    if (!rejections[at].empty()) {
      rejections[at] = "slot " + std::to_string(s) + ": " + rejections[at];
      everyMemberAdmitted = false;
    }
  }
  std::vector<LongType> published;
  wholeWhy = rangePublishedOutputs(request, slots, end, knownTotal, members, published);
  if (!wholeWhy.empty()) {
    // The plan's consumer tables are unreadable: no range of it can publish.
    runs.push_back(std::move(whole));
    return runs;
  }

  auto rangeRejection = [&](int first, int last, const std::vector<kernelspec::RowDispatch>& candidate,
                            const std::vector<LongType>& visible) -> std::string {
    bool laneComputesMember = false;
    for (int i = first; i <= last; ++i) laneComputesMember = laneComputesMember || computes[static_cast<size_t>(i)];
    try {
      const ErrorContextProbeGuard callerError;
      return laneRangeAdmissionRejection(engine, request, start + first, start + last, candidate, visible,
                                         laneComputesMember);
    } catch (const std::exception& e) {
      if (!kernelspec::kernelSpecCensusAbsorbsDefect()) throw;
      return std::string(engine) + " range admission failed: " + e.what();
    }
  };
  auto laneCheckMut = [&](std::vector<kernelspec::RowDispatch>& candidate, std::vector<LongType>& visible,
                          const kernelspec::DispatchRangePlan& plan) -> std::string {
    if (!check) return "";
    LaneSegmentAdmission admission;
    admission.device = device;
    struct ScopedAdmissionSwap {
      std::vector<kernelspec::RowDispatch>& dstM;
      std::vector<kernelspec::RowDispatch>& srcM;
      std::vector<LongType>& dstV;
      std::vector<LongType>& srcV;
      ScopedAdmissionSwap(std::vector<kernelspec::RowDispatch>& dm, std::vector<kernelspec::RowDispatch>& sm,
                          std::vector<LongType>& dv, std::vector<LongType>& sv)
          : dstM(dm), srcM(sm), dstV(dv), srcV(sv) {
        dstM.swap(srcM);
        dstV.swap(srcV);
      }
      ~ScopedAdmissionSwap() {
        dstM.swap(srcM);
        dstV.swap(srcV);
      }
    } swapGuard(admission.members, candidate, admission.published, visible);
    return check(admission, plan);
  };

  auto materializeBorrowedMember = [&](size_t idx, kernelspec::RowDispatch& dst) {
    copyActiveRowDispatchRuns_(*borrowedMembers[idx], dst);
    if (borrowedNeedsRemap[idx] != 0) {
      const BorrowedIdRange& idRange = borrowedIdRanges[idx];
      if (idRange.valid != 0 &&
          idRange.inCount == dst.slot.inputs.size() &&
          idRange.outCount == dst.slot.outputs.size()) {
        const LongType* base = borrowedSlotIds.data() + idRange.offset;
        remapCachedRowDispatchFromIdLists_(base, idRange.inCount, base + idRange.inCount, idRange.outCount, dst);
      } else {
        kernelspec::SlotDescriptor describedOwned;
        const kernelspec::SlotDescriptor& described = *describeLaneSlotConstPtr_(
            device, request, slots, start + static_cast<int>(idx), readableTotal, describedOwned);
        remapCachedRowDispatchIds_(described, dst);
      }
    }
  };
  auto materializeAllBorrowed = [&]() {
    if (!useLazyBorrowed || !members.empty()) return;
    members.resize(static_cast<size_t>(count));
    for (size_t idx = 0; idx < static_cast<size_t>(count); ++idx) {
      materializeBorrowedMember(idx, members[idx]);
    }
  };
  auto canStructurallyFuseBorrowedWhole = [&]() -> bool {
    if (borrowedMembers.size() <= 1) return true;
    const kernelspec::RowDispatch& head = *borrowedMembers.front();
    const bool headProducer =
        head.kind == kernelspec::RowProgramKind::REDUCE || kernelspec::stagesAsMatmul(head.kind);
    const bool headCast = !headProducer && isFastChainableCastDispatch_(head);
    const bool headCanChain =
        head.hasProgram() && !kernelspec::dispatchDrawsRuntimeState(head) && head.kernelStatusCode == 0 &&
        ((headProducer && head.slot.outputs.size() == 1) || headCast ||
         (head.kind == kernelspec::RowProgramKind::MAP &&
          (head.map.invocation.spec == nullptr ||
           !exprGraphAddressesMemberInputsDirectly_(head.map.invocation.spec->body)) &&
          !mapHasFoldOrMismatchedOutput_(head, head.map.space)));
    if (!headCanChain) return false;
    const std::vector<LongType>& headSpace =
        (headProducer || headCast) ? head.slot.outputs.front().shape : head.map.space;
    for (size_t i = 1; i < borrowedMembers.size(); ++i) {
      const kernelspec::RowDispatch& m = *borrowedMembers[i];
      if (!m.hasProgram() || m.kernelStatusCode != 0 || m.slot.device.ordinal != head.slot.device.ordinal ||
          kernelspec::dispatchDrawsRuntimeState(m)) {
        return false;
      }
      if (isFastChainableCastDispatch_(m)) {
        if (m.slot.outputs.front().shape != headSpace) return false;
      } else if (m.kind != kernelspec::RowProgramKind::MAP || m.map.space != headSpace ||
                 (m.map.invocation.spec != nullptr &&
                  exprGraphAddressesMemberInputsDirectly_(m.map.invocation.spec->body)) ||
                 mapHasFoldOrMismatchedOutput_(m, headSpace)) {
        return false;
      }
    }
    return true;
  };

  // The whole range first: exactly laneSegmentAdmission's decision, plus the
  // lane's own check against the plan.
  if (everyMemberAdmitted) {
    bool skipWholeRange = false;
    if (count > 1 && haveLaneTables && !censusMode && !DSP_DIAG_ENABLED(FUSION)) {
      const kernelspec::LaneTableTraits traits = laneTables.traits(laneTables.accessor);
      const bool structurallyFusable =
          useLazyBorrowed ? canStructurallyFuseBorrowedWhole() : canStructurallyFuseWholeRange_(members);
      if (traits.kind != kernelspec::LaneKind::DELEGATION && !traits.rangeCompiledOutsideDispatchKernel &&
          !structurallyFusable) {
        wholeWhy = "every chained member must be a MAP over the producer's output space";
        skipWholeRange = true;
      }
    }
    if (!skipWholeRange) {
      materializeAllBorrowed();
      wholeWhy = rangeRejection(0, count - 1, members, published);
      if (wholeWhy.empty()) {
        const kernelspec::DispatchRangePlan plan = kernelspec::planDispatchRange(members, published);
        wholeWhy = plan.ok() ? laneCheckMut(members, published, plan) : plan.rejection;
      }
    }
    if (wholeWhy.empty() || count == 1) {
      materializeAllBorrowed();
      whole.admission.members = std::move(members);
      whole.admission.published = std::move(published);
      runs.push_back(std::move(whole));
      return runs;
    }
  } else if (count == 1) {
    wholeWhy = rejections.front();
    runs.push_back(std::move(whole));
    return runs;
  }
  DSP_DIAG(FUSION, "laneDispatchRuns: %s range [%d-%d] does not fuse whole (%s); partitioning", engine, start, end,
           everyMemberAdmitted ? wholeWhy.c_str() : "a member is refused");

  // Lazy-materialized greedy partition over shared_ptr-borrowed RowDispatches:
  // ~85% of slots in large segments fail the O(1) structural chain pre-check with
  // their neighbor and are returned as single-member rejections without ever copying
  // or destroying a RowDispatch object.
  if (useLazyBorrowed && members.empty()) {
    const int maxMembers = device.maxFusedOps;
    // Precompute O(1) max consumer slot per output id so each candidate range
    // publishes only its own escaping member outputs (typically 1-3 ids instead
    // of re-scanning every remaining slot in the graph on every candidate pair).
    LongType maxPublishedId = -1;
    bool fastVisibleWiringOk =
        request.numRequestedOutputs >= 0 &&
        (request.numRequestedOutputs == 0 || request.requestedOutputSlotIndices != nullptr);
    if (fastVisibleWiringOk) {
      for (int i = 0; i < request.numRequestedOutputs; ++i) {
        if (request.requestedOutputSlotIndices[i] > maxPublishedId) {
          maxPublishedId = request.requestedOutputSlotIndices[i];
        }
      }
      for (int s = start + 1; s < knownTotal; ++s) {
        const SlotWiring& wiring = slots[s].wiring;
        if (wiring.numInputs > 0) {
          if (wiring.inputSourceIndices == nullptr) {
            fastVisibleWiringOk = false;
            break;
          }
          for (int i = 0; i < wiring.numInputs; ++i) {
            if (wiring.inputSourceIndices[i] > maxPublishedId) {
              maxPublishedId = wiring.inputSourceIndices[i];
            }
          }
        }
      }
    }
    std::vector<int> maxConsumerSlot;
    const bool useFastVisible = fastVisibleWiringOk && maxPublishedId >= 0 && maxPublishedId <= 262144;
    if (useFastVisible) {
      maxConsumerSlot.assign(static_cast<size_t>(maxPublishedId) + 1, -1);
      for (int s = start + 1; s < knownTotal; ++s) {
        const SlotWiring& wiring = slots[s].wiring;
        for (int i = 0; i < wiring.numInputs; ++i) {
          const LongType srcId = wiring.inputSourceIndices[i];
          if (srcId >= 0 && srcId <= maxPublishedId) {
            maxConsumerSlot[static_cast<size_t>(srcId)] = s;
          }
        }
      }
      for (int i = 0; i < request.numRequestedOutputs; ++i) {
        const LongType reqId = request.requestedOutputSlotIndices[i];
        if (reqId >= 0 && reqId <= maxPublishedId) {
          maxConsumerSlot[static_cast<size_t>(reqId)] = knownTotal;
        }
      }
    }
    std::vector<LongType> visible;
    visible.reserve(8);
    // Hoist runMembers/runVisible across iterations so rejected single-member pairs
    // retain their heap capacity instead of malloc/free'ing ~80-160 KB per slot,
    // and pre-reserve up to 8 slots to avoid RowDispatch move-reallocation on chains.
    std::vector<kernelspec::RowDispatch> runMembers;
    std::vector<LongType> runVisible;
    runVisible.reserve(8);
    const size_t runReserveCap =
        maxMembers > 0 ? std::min<size_t>(static_cast<size_t>(maxMembers), 8u) : 8u;
    runs.reserve(static_cast<size_t>(count));
    for (int at = 0; at < count;) {
      if (!rejections[static_cast<size_t>(at)].empty()) {
        LaneDispatchRun lane;
        lane.first = start + at;
        lane.last = start + at;
        while (lane.last - start + 1 < count &&
               !rejections[static_cast<size_t>(lane.last - start + 1)].empty()) {
          ++lane.last;
        }
        lane.admission.device = device;
        lane.admission.rejection = rejections[static_cast<size_t>(at)];
        at = (lane.last - start) + 1;
        runs.push_back(std::move(lane));
        continue;
      }
      int runLast = at;
      std::string stopReason;
      runMembers.clear();
      runVisible.clear();
      const kernelspec::RowDispatch& headInit = *borrowedMembers[static_cast<size_t>(at)];
      const int headDeviceOrdinal = headInit.slot.device.ordinal;
      const bool headProducer =
          headInit.kind == kernelspec::RowProgramKind::REDUCE || kernelspec::stagesAsMatmul(headInit.kind);
      const bool headCast = !headProducer && isFastChainableCastDispatch_(headInit);
      const bool headDirectInputMap =
          headInit.kind == kernelspec::RowProgramKind::MAP && headInit.map.invocation.spec != nullptr &&
          exprGraphAddressesMemberInputsDirectly_(headInit.map.invocation.spec->body);
      const bool headFoldMap =
          headInit.kind == kernelspec::RowProgramKind::MAP &&
          mapHasFoldOrMismatchedOutput_(headInit, headInit.map.space);
      const bool headCanChain =
          headInit.hasProgram() && !kernelspec::dispatchDrawsRuntimeState(headInit) &&
          headInit.kernelStatusCode == 0 &&
          ((headProducer && headInit.slot.outputs.size() == 1) || headCast ||
           (headInit.kind == kernelspec::RowProgramKind::MAP && !headDirectInputMap && !headFoldMap));
      const std::vector<LongType>* headSpace =
          headCanChain ? &((headProducer || headCast) ? headInit.slot.outputs.front().shape : headInit.map.space)
                       : nullptr;
      while (runLast + 1 < count &&
             (maxMembers <= 0 || runLast + 1 - at + 1 <= maxMembers) &&
             rejections[static_cast<size_t>(runLast + 1)].empty()) {
        const int next = runLast + 1;
        const kernelspec::RowDispatch& cand = *borrowedMembers[static_cast<size_t>(next)];
        if (!headCanChain || !cand.hasProgram() || cand.kernelStatusCode != 0 ||
            cand.slot.device.ordinal != headDeviceOrdinal) {
          if (headDirectInputMap) {
            stopReason = "a MAP reading member-local inputs via INPUT_GATHER/INPUT_EXTENT runs as its own dispatch";
            break;
          }
          if (headFoldMap) {
            stopReason = "a chained MAP must write its whole index space without a fold";
            break;
          }
          if (!DSP_DIAG_ENABLED(FUSION)) break;
        } else if (kernelspec::dispatchDrawsRuntimeState(cand)) {
          stopReason = "a stateful draw needs its own ordered dispatch";
          break;
        } else {
          const bool candCast = isFastChainableCastDispatch_(cand);
          if (candCast) {
            if (cand.slot.outputs.front().shape != *headSpace) {
              stopReason = "every chained member must be a MAP over the producer's output space";
              break;
            }
          } else if (cand.kind != kernelspec::RowProgramKind::MAP || cand.map.space != *headSpace) {
            stopReason = "every chained member must be a MAP over the producer's output space";
            break;
          } else if (cand.map.invocation.spec != nullptr &&
                     exprGraphAddressesMemberInputsDirectly_(cand.map.invocation.spec->body)) {
            stopReason = "a MAP reading member-local inputs via INPUT_GATHER/INPUT_EXTENT runs as its own dispatch";
            break;
          } else if (mapHasFoldOrMismatchedOutput_(cand, *headSpace)) {
            stopReason = "a chained MAP must write its whole index space without a fold";
            break;
          }
        }
        if (runMembers.empty()) {
          if (runMembers.capacity() < runReserveCap) runMembers.reserve(runReserveCap);
          runMembers.emplace_back();
          materializeBorrowedMember(static_cast<size_t>(at), runMembers.back());
        }
        runMembers.emplace_back();
        materializeBorrowedMember(static_cast<size_t>(next), runMembers.back());
        visible.clear();
        if (useFastVisible) {
          const int rangeEndSlot = start + next;
          for (const kernelspec::RowDispatch& rm : runMembers) {
            for (const kernelspec::SlotOperand& out : rm.slot.outputs) {
              if (out.id >= 0 && out.id <= maxPublishedId &&
                  maxConsumerSlot[static_cast<size_t>(out.id)] > rangeEndSlot) {
                visible.push_back(out.id);
              }
            }
          }
        } else {
          rangePublishedOutputs(request, slots, start + next, knownTotal, {}, visible);
        }
        stopReason = rangeRejection(at, next, runMembers, visible);
        if (!stopReason.empty()) {
          runMembers.pop_back();
          break;
        }
        const kernelspec::DispatchRangePlan plan = kernelspec::planDispatchRange(runMembers, visible);
        if (!plan.ok()) {
          stopReason = plan.rejection;
          runMembers.pop_back();
          break;
        }
        stopReason = laneCheckMut(runMembers, visible, plan);
        if (!stopReason.empty()) {
          runMembers.pop_back();
          break;
        }
        runVisible = visible;
        runLast = next;
      }
      LaneDispatchRun lane;
      lane.first = start + at;
      lane.last = start + runLast;
      lane.admission.device = device;
      if (runMembers.size() < 2) {
        lane.admission.rejection = stopReason.empty() ? "the run holds a single member" : stopReason;
      } else {
        lane.admission.members = std::move(runMembers);
        lane.admission.published = std::move(runVisible);
      }
      if (!stopReason.empty())
        DSP_DIAG(FUSION, "laneDispatchRuns: %s run [%d-%d] stops before slot %d: %s", engine, lane.first, lane.last,
                 lane.last + 1, stopReason.c_str());
      runs.push_back(std::move(lane));
      at = runLast + 1;
    }
    return runs;
  }

  // Otherwise the shared greedy partition over the same members.
  DispatchRunPolicy policy;
  policy.maxMembers = device.maxFusedOps;
  policy.visibleOutputs = [&](int first, int last) {
    std::vector<LongType> visible;
    rangePublishedOutputs(request, slots, start + last, knownTotal,
                          knownTotal == 0 ? memberSpan(members, first, last) : std::vector<kernelspec::RowDispatch>{},
                          visible);
    return visible;
  };
  policy.beforePlan = [&](const std::vector<kernelspec::RowDispatch>& candidate, const std::vector<LongType>& visible,
                          int first, int, int next) { return rangeRejection(first, next, candidate, visible); };
  AfterPlanMutFn afterPlanMut = [&](std::vector<kernelspec::RowDispatch>& candidate, std::vector<LongType>& visible,
                                    const kernelspec::DispatchRangePlan& plan, int, int, int) {
    return laneCheckMut(candidate, visible, plan);
  };
  std::vector<kernelspec::RowDispatch>* movableMembers = knownTotal > 0 ? &members : nullptr;
  for (DispatchRun& run : planDispatchRunsImpl_(members, rejections, policy, /*populateSingleMemberDispatches=*/false,
                                                movableMembers, &afterPlanMut)) {
    LaneDispatchRun lane;
    lane.first = start + run.first;
    lane.last = start + run.last;
    lane.admission.device = device;
    if (!run.compiled) {
      lane.admission.rejection = rejections[static_cast<size_t>(run.first)];
    } else {
      if (run.members.size() < 2) {
        lane.admission.rejection = run.stopReason.empty() ? "the run holds a single member" : run.stopReason;
      } else {
        lane.admission.members = std::move(run.members);
        lane.admission.published = std::move(run.visible);
      }
    }
    if (!run.stopReason.empty())
      DSP_DIAG(FUSION, "laneDispatchRuns: %s run [%d-%d] stops before slot %d: %s", engine, lane.first, lane.last,
               lane.last + 1, run.stopReason.c_str());
    runs.push_back(std::move(lane));
  }
  return runs;
}

std::string GraphBackend::laneSegmentRejection(const GraphBackendRequest& request, NativeSlot* slots,
                                              int start, int end, int totalSlots) const {
  const char* engine = kernelLaneEngine();
  recordLaneBackendNameOnceInBuildSegments_(this, engine);
  std::string why = rangeBounds(request, slots, start, end, totalSlots);
  if (!why.empty()) return why;
  if (const BuildSegmentsDeviceProfileEntry* startEntry =
          resolveBuildSegmentsDeviceProfileEntry_(slots, engine, slots[start].targetDeviceId)) {
    if (!startEntry->found) return startEntry->error;
    const int startDevice = slots[start].targetDeviceId;
    for (int s = start + 1; s <= end; ++s) {
      if (slots[s].targetDeviceId == startDevice) continue;
      const BuildSegmentsDeviceProfileEntry* memberEntry =
          resolveBuildSegmentsDeviceProfileEntry_(slots, engine, slots[s].targetDeviceId);
      if (memberEntry == nullptr || !memberEntry->found) {
        return memberEntry != nullptr ? memberEntry->error : "the backend is not a KernelSpec lowering lane";
      }
      if (memberEntry->profile.ordinal != startEntry->profile.ordinal ||
          memberEntry->profileKey != startEntry->profileKey) {
        return "the range spans different device profiles";
      }
    }
    return kernelLaneSegmentRejection(engine, startEntry->profile, request, slots, start, end, totalSlots);
  }
  kernelspec::DeviceProfile profile;
  why = slotDeviceProfile(request, slots, start, profile);
  if (!why.empty()) return why;
  const int startDevice = slots[start].targetDeviceId;
  for (int s = start + 1; s <= end; ++s) {
    if (slots[s].targetDeviceId == startDevice) continue;
    kernelspec::DeviceProfile member;
    why = slotDeviceProfile(request, slots, s, member);
    if (!why.empty()) return why;
    if (member.ordinal != profile.ordinal || member.profileKey() != profile.profileKey()) {
      return "the range spans different device profiles";
    }
  }
  return kernelLaneSegmentRejection(engine, profile, request, slots, start, end, totalSlots);
}

void beginBuildSegmentsAdmissionMemo(const NativeSlot* slots) {
  if (gBuildSegmentsMemo.depth == 0 || gBuildSegmentsMemo.slots != slots) {
    gBuildSegmentsMemo.slotEntries.clear();
    gBuildSegmentsMemo.slotRejectionEntries.clear();
    gBuildSegmentsMemo.fastSlotActive = false;
    gBuildSegmentsMemo.fastSlotAdmitted.clear();
    gBuildSegmentsMemo.prefixFails.clear();
    gBuildSegmentsMemo.prefixStates.clear();
    gBuildSegmentsMemo.mixedRanges.clear();
    gBuildSegmentsMemo.deviceProfiles.clear();
    gBuildSegmentsMemo.prefixDefs.clear();
    gBuildSegmentsMemo.recordedBackendNames.clear();
    gBuildSegmentsMemo.describedSlots.clear();
    gBuildSegmentsMemo.missingShapeRejections.clear();
    gBuildSegmentsMemo.inputShapeReachability.valid = false;
    gBuildSegmentsMemo.pass1StructuralEntries.clear();
    gBuildSegmentsMemo.probeStructuralEntries.clear();
    gBuildSegmentsMemo.dispatchStructuralEntries.clear();
    gBuildSegmentsMemo.slots = slots;
    ++gBuildSegmentsMemo.epoch;
  }
  ++gBuildSegmentsMemo.depth;
  g_activeBuildSegmentsMemoDepth.fetch_add(1, std::memory_order_relaxed);
  kernelspec::beginBuildSegmentsShapeMemo(slots);
}

void endBuildSegmentsAdmissionMemo() {
  kernelspec::endBuildSegmentsShapeMemo();
  if (gBuildSegmentsMemo.depth > 0) {
    --gBuildSegmentsMemo.depth;
    g_activeBuildSegmentsMemoDepth.fetch_sub(1, std::memory_order_relaxed);
    if (gBuildSegmentsMemo.depth == 0) {
      gBuildSegmentsMemo.slotEntries.clear();
      gBuildSegmentsMemo.slotRejectionEntries.clear();
      gBuildSegmentsMemo.fastSlotActive = false;
      gBuildSegmentsMemo.fastSlotAdmitted.clear();
      gBuildSegmentsMemo.prefixFails.clear();
      gBuildSegmentsMemo.prefixStates.clear();
      gBuildSegmentsMemo.mixedRanges.clear();
      gBuildSegmentsMemo.deviceProfiles.clear();
      gBuildSegmentsMemo.prefixDefs.clear();
      gBuildSegmentsMemo.recordedBackendNames.clear();
      gBuildSegmentsMemo.describedSlots.clear();
      gBuildSegmentsMemo.missingShapeRejections.clear();
      gBuildSegmentsMemo.inputShapeReachability.valid = false;
      gBuildSegmentsMemo.pass1StructuralEntries.clear();
      gBuildSegmentsMemo.probeStructuralEntries.clear();
      gBuildSegmentsMemo.dispatchStructuralEntries.clear();
      gBuildSegmentsMemo.slots = nullptr;
      ++gBuildSegmentsMemo.epoch;
    }
  }
}

void resetBuildSegmentsLiveMemoEntries() {
  if (gBuildSegmentsMemo.depth > 0) {
    gBuildSegmentsMemo.slotEntries.clear();
    gBuildSegmentsMemo.slotRejectionEntries.clear();
    gBuildSegmentsMemo.fastSlotActive = false;
    gBuildSegmentsMemo.fastSlotAdmitted.clear();
    gBuildSegmentsMemo.prefixFails.clear();
    gBuildSegmentsMemo.prefixStates.clear();
    gBuildSegmentsMemo.mixedRanges.clear();
    gBuildSegmentsMemo.describedSlots.clear();
    gBuildSegmentsMemo.missingShapeRejections.clear();
    gBuildSegmentsMemo.inputShapeReachability.valid = false;
    ++gBuildSegmentsMemo.epoch;
    // Preserve probeStructuralEntries (content-keyed on exact live SlotDescriptor),
    // deviceProfiles / prefixDefs / recordedBackendNames, and producerByOutSlot.
  }
  kernelspec::clearBuildSegmentsShapeMemoResolved();
}

uint64_t buildSegmentsAdmissionMemoEpoch() { return gBuildSegmentsMemo.epoch; }

bool lookupBuildSegmentsInputShapeReachability(const NativeSlot* slots, const GraphBackendRequest& request,
                                               int minSlots, const std::vector<uint8_t>*& slotInputsShapedOut,
                                               const std::vector<std::pair<int, int>>*& slotFirstUnshapedInputOut) {
  slotInputsShapedOut = nullptr;
  slotFirstUnshapedInputOut = nullptr;
  if (request.explicitSegmentOverride || kernelspec::kernelSpecCensusAbsorbsDefect()) return false;
  const int nSlots = request.totalSlots > 0 ? request.totalSlots : minSlots;
  const BuildSegmentsInputShapeReachability* reach =
      ensureBuildSegmentsInputShapeReachability_(slots, nSlots, request);
  if (reach == nullptr) return false;
  slotInputsShapedOut = &reach->slotInputsShaped;
  slotFirstUnshapedInputOut = &reach->slotFirstUnshapedInput;
  return true;
}

const kernelspec::DeviceProfile* resolveBuildSegmentsDeviceProfile(const NativeSlot* slots, const char* engine,
                                                                   int slotDeviceId, std::string& errorOut,
                                                                   const std::string** profileKeyOut) {
  errorOut.clear();
  if (profileKeyOut != nullptr) *profileKeyOut = nullptr;
  const BuildSegmentsDeviceProfileEntry* entry = resolveBuildSegmentsDeviceProfileEntry_(slots, engine, slotDeviceId);
  if (entry == nullptr) return nullptr;
  if (!entry->found) {
    errorOut = entry->error;
    return nullptr;
  }
  if (profileKeyOut != nullptr) *profileKeyOut = &entry->profileKey;
  return &entry->profile;
}

bool lookupBuildSegmentsRawBufferCopy(const NativeSlot* slots, const char* engine,
                                      const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                                      int slotIndex, bool& isRawOut) {
  isRawOut = false;
  if (gBuildSegmentsMemo.depth <= 0 || gBuildSegmentsMemo.slots != slots ||
      !request.artifactOutputDirectory.empty()) {
    return false;
  }
  const int readableTotal = request.totalSlots > 0 ? request.totalSlots : slotIndex + 1;
  const bool forceNoLive =
      request.liveOutputSlots != nullptr &&
      !slotHasAnyLiveOutputSlot_(slots, slotIndex, readableTotal, request.liveOutputSlots,
                                 request.numLiveOutputSlots);
  BuildSegmentsMissingShapeKey shapeMissKey;
  shapeMissKey.slotIndex = slotIndex;
  shapeMissKey.totalSlots = readableTotal;
  shapeMissKey.recordsKernelStatus = kernelspec::dispatchRecordsKernelStatus(device);
  shapeMissKey.liveOutputSlots = forceNoLive ? nullptr : request.liveOutputSlots;
  shapeMissKey.numLiveOutputSlots = forceNoLive ? 0 : request.numLiveOutputSlots;
  shapeMissKey.externalInputShapeInfos = request.externalInputShapeInfos;
  shapeMissKey.numExternalInputShapeInfos = request.numExternalInputShapeInfos;
  if (gBuildSegmentsMemo.missingShapeRejections.find(shapeMissKey) !=
      gBuildSegmentsMemo.missingShapeRejections.end()) {
    isRawOut = false;
    return true;
  }
  const uint32_t prefixId = internBuildSegmentsPrefixId(engine, device, request, readableTotal, nullptr, forceNoLive);
  const uint64_t slotKey = packBuildSegmentsIntKey(prefixId, slotIndex);
  if (auto rIt = gBuildSegmentsMemo.slotRejectionEntries.find(slotKey);
      rIt != gBuildSegmentsMemo.slotRejectionEntries.end()) {
    isRawOut = rIt->second.isRawBufferCopy;
    return true;
  }
  auto it = gBuildSegmentsMemo.slotEntries.find(slotKey);
  if (it == gBuildSegmentsMemo.slotEntries.end()) return false;
  const kernelspec::RowDispatch& dispatch = it->second.member;
  isRawOut = dispatch.hasProgram() && dispatch.kind == kernelspec::RowProgramKind::LAYOUT &&
             dispatch.layout.storageAction == kernelspec::LayoutStorageAction::BUFFER_BYTES;
  return true;
}

// O(1)-amortized prefix memo for tritonMixedSegmentRejection during buildSegments():
// avoids re-scanning slots [start..end-1] when buildSegments extends [start, i]
// slot by slot on provisional or unadmitted prefixes.
bool lookupBuildSegmentsMixedRange(const NativeSlot* slots, const char* engine,
                                   const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                                   int start, int end, bool& resolvedOut, bool& admittedOut, int& nextSlotOut,
                                   std::string& firstRejectionOut) {
  resolvedOut = false;
  admittedOut = false;
  nextSlotOut = start;
  if (gBuildSegmentsMemo.depth <= 0 || gBuildSegmentsMemo.slots != slots ||
      !request.artifactOutputDirectory.empty()) {
    return false;
  }
  const int readableTotal = request.totalSlots > 0 ? request.totalSlots : end + 1;
  const uint32_t prefixId = internBuildSegmentsPrefixId(engine, device, request, readableTotal);
  const uint64_t key = packBuildSegmentsIntKey(prefixId, start);
  auto it = gBuildSegmentsMemo.mixedRanges.find(key);
  if (it == gBuildSegmentsMemo.mixedRanges.end()) return true;
  const BuildSegmentsMixedRangeEntry& entry = it->second;
  if (entry.admittedSlot >= start && entry.admittedSlot <= end) {
    resolvedOut = true;
    admittedOut = true;
    return true;
  }
  if (entry.checkedEnd >= end) {
    resolvedOut = true;
    admittedOut = false;
    firstRejectionOut = entry.firstRejection;
    return true;
  }
  if (entry.checkedEnd >= start) {
    nextSlotOut = entry.checkedEnd + 1;
    firstRejectionOut = entry.firstRejection;
  }
  return true;
}

void recordBuildSegmentsMixedRange(const NativeSlot* slots, const char* engine,
                                   const kernelspec::DeviceProfile& device, const GraphBackendRequest& request,
                                   int start, int checkedEnd, int admittedSlot, const std::string& firstRejection) {
  if (gBuildSegmentsMemo.depth <= 0 || gBuildSegmentsMemo.slots != slots ||
      !request.artifactOutputDirectory.empty()) {
    return;
  }
  const int readableTotal = request.totalSlots > 0 ? request.totalSlots : checkedEnd + 1;
  const uint32_t prefixId = internBuildSegmentsPrefixId(engine, device, request, readableTotal);
  const uint64_t key = packBuildSegmentsIntKey(prefixId, start);
  auto& entry = gBuildSegmentsMemo.mixedRanges[key];
  if (checkedEnd > entry.checkedEnd) entry.checkedEnd = checkedEnd;
  if (admittedSlot >= start && (entry.admittedSlot < start || admittedSlot < entry.admittedSlot)) {
    entry.admittedSlot = admittedSlot;
  }
  if (entry.firstRejection.empty() && !firstRejection.empty()) {
    entry.firstRejection = firstRejection;
  }
}

}  // namespace graph
}  // namespace sd
