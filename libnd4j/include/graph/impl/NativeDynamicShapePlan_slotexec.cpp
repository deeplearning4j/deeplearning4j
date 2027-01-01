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

/**
 * NativeDynamicShapePlan — Slot Execution
 *
 * Contains per-op slot execution (executeSlot), shape key computation
 * (computeShapeKey), and frozen constant detection (detectFrozenConstants).
 * All methods are platform-neutral (no CUDA dependencies).
 */

#include <graph/NativeDynamicShapePlan.h>
#include <graph/ModeContract.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspPhaseUtils.h>
#include <graph/DspSegmentLifecycle.h>
#include <graph/DspSlotWork.h>
#include <graph/DspThreadState.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/gpu/DspCudaDispatch.h>
#include <graph/DspHashUtils.h>
#include <graph/FrozenConstantBufferRegistry.h>
#include <atomic>
#include <list>
#include <mutex>
#include <graph/DspVerifyUtils.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspSegmentOutputUtils.h>
#include <graph/FusionPass.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/NativeSlotRegion.h>
#include <graph/PlanExecutionContext.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/op_boilerplate.h>
#include <system/Environment.h>
#include <legacy/NativeOps.h>
#include <system/common.h>
#include <ops/declarable/helpers/fusedElementwiseChain.h>
#include <ops/declarable/helpers/ggml_qmatmul.h>
#include <ops/declarable/helpers/modelopt_linear.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/DenseOutputShape.h>
#include <helpers/ShapeBuilders.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/OwnedOutputShapes.h>
#include <graph/dispatch/ArithmeticSequenceContractSlot.h>
#include <graph/kernelspec/AttentionContract.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/EpilogueContracts.h>
#include <graph/profiling/OpTimingTracker.h>
#include <graph/dispatch/OpCoverageLedger.h>
#include <graph/kernelspec/MatmulEpilogueBinding.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/dispatch/MatmulContractSlot.h>
#include <graph/dispatch/MatmulGemmFlagsSlot.h>
#include <ops/declarable/helpers/transforms.h>

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace sd {
#ifdef SD_CUDA
void dspBatchSyncBuffersToPrimary(DataBuffer* const* bufs, size_t count);
#endif
namespace graph {

namespace {
struct FrozenConstantBufferEntry {
  const void* primaryPtr = nullptr;
  uint64_t contentGen = 0;
  uint32_t refCount = 0;
  bool conflict = false;
};

struct FrozenConstantBufferRegistryState {
  std::mutex mu;
  std::unordered_map<const sd::DataBuffer*, FrozenConstantBufferEntry> byBuffer;
  std::unordered_map<const void*, std::vector<const sd::DataBuffer*>> byOwner;
};

static std::atomic<size_t> g_sealedFrozenBufferCount{0};
static std::atomic<uint64_t> g_weightCachePurgeEpoch{0};

struct ThreadLocalWeightCacheRegistry {
  std::vector<ThreadLocalWeightCacheHooks> hooks;
  static thread_local bool tlDestroyed;
  ~ThreadLocalWeightCacheRegistry() { tlDestroyed = true; }
  static ThreadLocalWeightCacheRegistry* get() {
    if (tlDestroyed) return nullptr;
    static thread_local ThreadLocalWeightCacheRegistry reg;
    return &reg;
  }
};
thread_local bool ThreadLocalWeightCacheRegistry::tlDestroyed = false;

static void notifyThreadLocalWeightCachesEvict(const std::vector<const void*>& ptrs) {
  if (ptrs.empty()) return;
  auto* reg = ThreadLocalWeightCacheRegistry::get();
  if (reg == nullptr || reg->hooks.empty()) return;
  for (const auto& h : reg->hooks) {
    if (h.evictPtrs != nullptr && h.ctx != nullptr) {
      h.evictPtrs(h.ctx, ptrs.data(), ptrs.size());
    }
  }
}

static FrozenConstantBufferRegistryState& frozenConstantBufferRegistry() {
  static auto* state = new FrozenConstantBufferRegistryState();
  return *state;
}

static void clearOwnerLocked(FrozenConstantBufferRegistryState& reg, const void* planOwner,
                             std::vector<const void*>* retiredPtrsOut) {
  auto ownerIt = reg.byOwner.find(planOwner);
  if (ownerIt == reg.byOwner.end()) return;
  for (const sd::DataBuffer* db : ownerIt->second) {
    auto bufIt = reg.byBuffer.find(db);
    if (bufIt != reg.byBuffer.end()) {
      if (bufIt->second.refCount <= 1) {
        if (retiredPtrsOut != nullptr && bufIt->second.primaryPtr != nullptr) {
          retiredPtrsOut->push_back(bufIt->second.primaryPtr);
        }
        reg.byBuffer.erase(bufIt);
      } else {
        bufIt->second.refCount--;
      }
    }
  }
  reg.byOwner.erase(ownerIt);
  g_sealedFrozenBufferCount.store(reg.byBuffer.size(), std::memory_order_release);
}
}  // namespace

void registerThreadLocalWeightCache(const ThreadLocalWeightCacheHooks& hooks) {
  if (hooks.ctx == nullptr) return;
  auto* reg = ThreadLocalWeightCacheRegistry::get();
  if (reg == nullptr) return;
  for (auto& existing : reg->hooks) {
    if (existing.ctx == hooks.ctx) {
      existing = hooks;
      return;
    }
  }
  reg->hooks.push_back(hooks);
}

void unregisterThreadLocalWeightCache(void* ctx) {
  if (ctx == nullptr) return;
  auto* reg = ThreadLocalWeightCacheRegistry::get();
  if (reg == nullptr) return;
  auto& vec = reg->hooks;
  for (size_t i = 0; i < vec.size(); ++i) {
    if (vec[i].ctx == ctx) {
      vec[i] = vec.back();
      vec.pop_back();
      return;
    }
  }
}

void purgeThreadLocalWeightCaches() {
  g_weightCachePurgeEpoch.fetch_add(1, std::memory_order_acq_rel);
  auto* reg = ThreadLocalWeightCacheRegistry::get();
  if (reg == nullptr || reg->hooks.empty()) return;
  for (const auto& h : reg->hooks) {
    if (h.clearAll != nullptr && h.ctx != nullptr) {
      h.clearAll(h.ctx);
    }
  }
}

uint64_t weightCachePurgeEpoch() {
  return g_weightCachePurgeEpoch.load(std::memory_order_acquire);
}

void registerSealedFrozenConstantBuffers(
    const void* planOwner,
    const std::vector<std::pair<const sd::DataBuffer*, uint64_t>>& buffers) {
  if (planOwner == nullptr) return;
  std::vector<const void*> retiredPtrs;
  {
    auto& reg = frozenConstantBufferRegistry();
    std::lock_guard<std::mutex> lock(reg.mu);
    clearOwnerLocked(reg, planOwner, &retiredPtrs);
    if (!buffers.empty()) {
      std::unordered_map<const sd::DataBuffer*, uint64_t> uniqueBufs;
      uniqueBufs.reserve(buffers.size());
      for (const auto& entry : buffers) {
        if (entry.first != nullptr) {
          uniqueBufs[entry.first] = entry.second;
        }
      }
      if (!uniqueBufs.empty()) {
        std::vector<const sd::DataBuffer*> ownedList;
        ownedList.reserve(uniqueBufs.size());
        for (const auto& kv : uniqueBufs) {
          ownedList.push_back(kv.first);
          auto& slot = reg.byBuffer[kv.first];
          const void* dbPrimary = const_cast<sd::DataBuffer*>(kv.first)->primary();
          if (slot.refCount == 0) {
            slot.primaryPtr = dbPrimary;
            slot.contentGen = kv.second;
            slot.refCount = 1;
            slot.conflict = false;
          } else {
            if (slot.primaryPtr == nullptr) slot.primaryPtr = dbPrimary;
            if (slot.contentGen != kv.second) slot.conflict = true;
            slot.refCount++;
          }
        }
        reg.byOwner.emplace(planOwner, std::move(ownedList));
        g_sealedFrozenBufferCount.store(reg.byBuffer.size(), std::memory_order_release);
      }
    }
  }
  notifyThreadLocalWeightCachesEvict(std::vector<const void*>{});
}

void clearSealedFrozenConstantBuffers(const void* planOwner) {
  if (planOwner == nullptr || g_sealedFrozenBufferCount.load(std::memory_order_acquire) == 0) return;
  auto& reg = frozenConstantBufferRegistry();
  std::lock_guard<std::mutex> lock(reg.mu);
  clearOwnerLocked(reg, planOwner, nullptr);
}

bool isSealedFrozenConstantBuffer(const sd::DataBuffer* db, uint64_t contentGen) {
  if (db == nullptr || g_sealedFrozenBufferCount.load(std::memory_order_acquire) == 0) return false;
  auto& reg = frozenConstantBufferRegistry();
  std::lock_guard<std::mutex> lock(reg.mu);
  auto it = reg.byBuffer.find(db);
  return it != reg.byBuffer.end() && it->second.refCount > 0 && !it->second.conflict &&
         it->second.contentGen == contentGen;
}

// ── Cross-plan shared pure-constant output store (CPU) ─────────────────────
// Dynamic-shape models (e.g. Kokoro-82M INT8, Piper VITS) execute hundreds of
// shape-independent pure-constant ops (INT8/UINT8 weight dequantization,
// WeightNorm, LSTM weight packing) on exec=0 of EVERY new shape-bucket plan.
// Sharing the surviving boundary outputs across plans of the same
// (cacheOwner, planContentHash, outputSetHash) eliminates both the redundant
// weight preprocessing (~50ms+) and duplicate packed-weight cache misses
// (~25-40ms + ~150-300MB RAM) whenever sentence/bucket shapes change.
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
namespace {

struct PureConstExtRecord {
  int extIdx = -1;
  const sd::DataBuffer* db = nullptr;
  uint64_t contentGen = 0;
  const void* primary = nullptr;
  const void* special = nullptr;
  size_t lenInBytes = 0;
  LongType offset = 0;
  const LongType* shapeInfo = nullptr;
};

struct PureConstBoundaryEntry {
  int slotIdx = -1;
  int outOrdinal = -1;
  int outputSlotIdx = -1;
  NDArray* arr = nullptr;
};

struct SharedPureConstantSnapshot {
  const void* cacheOwner = nullptr;
  uint64_t planContentHash = 0;
  uint64_t outputSetHash = 0;
  int numSlots = 0;
  int totalOutputSlots = 0;
  size_t ownedBytes = 0;
  std::atomic<int> refCount{0};
  std::vector<uint8_t> canSkipSlot;
  std::vector<uint8_t> deadPureSlot;
  std::vector<PureConstExtRecord> extRecords;
  std::vector<PureConstBoundaryEntry> boundaries;
  std::vector<NDArray*> viewArrays;
  std::vector<NDArray*> ownedArrays;

  ~SharedPureConstantSnapshot() {
    clearSealedFrozenConstantBuffers(this);
    // Always delete view wrappers before owning arrays (mirrors ~NativeDynamicShapePlan).
    for (NDArray* v : viewArrays) {
      delete v;
    }
    for (NDArray* o : ownedArrays) {
      delete o;
    }
  }
};

struct PlanPureConstKey {
  const void* cacheOwner = nullptr;
  uint64_t planContentHash = 0;
  uint64_t outputSetHash = 0;
  bool operator==(const PlanPureConstKey& o) const {
    return cacheOwner == o.cacheOwner && planContentHash == o.planContentHash &&
           outputSetHash == o.outputSetHash;
  }
};

struct PlanPureConstKeyHash {
  size_t operator()(const PlanPureConstKey& k) const noexcept {
    size_t h = std::hash<const void*>{}(k.cacheOwner);
    h ^= std::hash<uint64_t>{}(k.planContentHash) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint64_t>{}(k.outputSetHash) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

struct PureConstPlanAttachment {
  SharedPureConstantSnapshot* snap = nullptr;
  bool seeded = false;  // true if this plan was seeded from snap (skip pure slots on exec=0)
};

struct SharedPureConstantStore {
  static constexpr size_t kMaxSnapshots = 8;
  static constexpr size_t kMaxBytes = 512ULL * 1024ULL * 1024ULL;

  std::mutex mu;
  std::unordered_map<const NativeDynamicShapePlan*, PlanPureConstKey> planKeys;
  std::unordered_map<const NativeDynamicShapePlan*, PureConstPlanAttachment> attachments;
  std::list<std::pair<PlanPureConstKey, SharedPureConstantSnapshot*>> lru;
  std::unordered_map<PlanPureConstKey,
                     std::list<std::pair<PlanPureConstKey, SharedPureConstantSnapshot*>>::iterator,
                     PlanPureConstKeyHash>
      byKey;
  size_t cachedBytes = 0;
};

SharedPureConstantStore& sharedPureConstantStore() {
  static SharedPureConstantStore* store = new SharedPureConstantStore();
  return *store;
}

std::atomic<size_t> g_seededPurePlanCount{0};

void releaseSnapshotRefOutsideLock(SharedPureConstantSnapshot* snap) {
  if (snap == nullptr) return;
  if (snap->refCount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    delete snap;
  }
}

void dropCacheSnapshotLocked(SharedPureConstantStore& st,
                             std::list<std::pair<PlanPureConstKey, SharedPureConstantSnapshot*>>::iterator it,
                             std::vector<SharedPureConstantSnapshot*>& toRelease) {
  SharedPureConstantSnapshot* snap = it->second;
  if (snap != nullptr) {
    if (st.cachedBytes >= snap->ownedBytes) {
      st.cachedBytes -= snap->ownedBytes;
    } else {
      st.cachedBytes = 0;
    }
    toRelease.push_back(snap);
  }
  st.byKey.erase(it->first);
  st.lru.erase(it);
}

void updateSeededCountLocked(const SharedPureConstantStore& st) {
  size_t cnt = 0;
  for (const auto& kv : st.attachments) {
    if (kv.second.seeded && kv.second.snap != nullptr) cnt++;
  }
  g_seededPurePlanCount.store(cnt, std::memory_order_release);
}

}  // namespace

void registerPlanPureConstantKey(const NativeDynamicShapePlan* plan, const void* cacheOwner,
                                 uint64_t planContentHash, uint64_t outputSetHash) {
  if (plan == nullptr || cacheOwner == nullptr || planContentHash == 0) return;
  auto& st = sharedPureConstantStore();
  std::lock_guard<std::mutex> lock(st.mu);
  st.planKeys[plan] = PlanPureConstKey{cacheOwner, planContentHash, outputSetHash};
}

void evictPureConstantSnapshotsForCache(const void* cacheOwner) {
  if (cacheOwner == nullptr) return;
  std::vector<SharedPureConstantSnapshot*> toRelease;
  {
    auto& st = sharedPureConstantStore();
    std::lock_guard<std::mutex> lock(st.mu);
    for (auto it = st.lru.begin(); it != st.lru.end();) {
      if (it->first.cacheOwner == cacheOwner) {
        auto cur = it++;
        dropCacheSnapshotLocked(st, cur, toRelease);
      } else {
        ++it;
      }
    }
  }
  for (auto* snap : toRelease) {
    releaseSnapshotRefOutsideLock(snap);
  }
}

bool isPlanPureConstantSeeded(const NativeDynamicShapePlan* plan) {
  if (plan == nullptr || g_seededPurePlanCount.load(std::memory_order_acquire) == 0) return false;
  auto& st = sharedPureConstantStore();
  std::lock_guard<std::mutex> lock(st.mu);
  auto it = st.attachments.find(plan);
  return it != st.attachments.end() && it->second.seeded && it->second.snap != nullptr;
}

bool isPlanSeededPureConstantSlot(const NativeDynamicShapePlan* plan, int slotIdx, bool* outIsDead) {
  if (outIsDead != nullptr) *outIsDead = false;
  if (plan == nullptr || slotIdx < 0 || g_seededPurePlanCount.load(std::memory_order_acquire) == 0) return false;
  auto& st = sharedPureConstantStore();
  std::lock_guard<std::mutex> lock(st.mu);
  auto it = st.attachments.find(plan);
  if (it == st.attachments.end() || !it->second.seeded || it->second.snap == nullptr) return false;
  const auto* snap = it->second.snap;
  if (slotIdx >= snap->numSlots) return false;
  if (!snap->canSkipSlot[static_cast<size_t>(slotIdx)]) return false;
  if (outIsDead != nullptr) *outIsDead = snap->deadPureSlot[static_cast<size_t>(slotIdx)] != 0;
  return true;
}

void detachPlanFromPureConstantStore(const NativeDynamicShapePlan* plan) {
  if (plan == nullptr) return;
  SharedPureConstantSnapshot* toRelease = nullptr;
  {
    auto& st = sharedPureConstantStore();
    std::lock_guard<std::mutex> lock(st.mu);
    st.planKeys.erase(plan);
    auto it = st.attachments.find(plan);
    if (it != st.attachments.end()) {
      toRelease = it->second.snap;
      st.attachments.erase(it);
      updateSeededCountLocked(st);
    }
  }
  releaseSnapshotRefOutsideLock(toRelease);
}

void unseedPlanPureConstants(const NativeDynamicShapePlan* plan, NativeSlot* slots, int numSlots,
                             NDArray** outputSlots, int totalOutputSlots, SlotBufferInfo* slotOwnership,
                             const std::unordered_set<NDArray*>& planOwnedArrays) {
  if (plan == nullptr) return;
  SharedPureConstantSnapshot* snap = nullptr;
  bool wasSeeded = false;
  {
    auto& st = sharedPureConstantStore();
    std::lock_guard<std::mutex> lock(st.mu);
    auto it = st.attachments.find(plan);
    if (it == st.attachments.end()) return;
    snap = it->second.snap;
    wasSeeded = it->second.seeded;
    st.attachments.erase(it);
    updateSeededCountLocked(st);
  }
  if (snap != nullptr) {
    if (slots != nullptr && numSlots == snap->numSlots) {
      for (int s = 0; s < numSlots; ++s) {
        if (snap->canSkipSlot[static_cast<size_t>(s)]) {
          if (wasSeeded) {
            slots[s].slotPhase.unseal();
            slots[s].deadFrozenIntermediate = false;
            slots[s].frozenOutputPtrs.clear();
          }
        }
      }
    }
    if (outputSlots != nullptr && totalOutputSlots == snap->totalOutputSlots) {
      for (const auto& b : snap->boundaries) {
        if (b.outputSlotIdx >= 0 && b.outputSlotIdx < totalOutputSlots &&
            outputSlots[b.outputSlotIdx] == b.arr &&
            planOwnedArrays.count(b.arr) == 0) {
          outputSlots[b.outputSlotIdx] = nullptr;
          if (slotOwnership != nullptr) {
            slotOwnership[b.outputSlotIdx].reset();
          }
        }
      }
    }
    releaseSnapshotRefOutsideLock(snap);
  }
}

bool invalidatePlanPureConstantsIfExtUsed(const NativeDynamicShapePlan* plan, int extIdx, NativeSlot* slots,
                                          int numSlots, NDArray** outputSlots, int totalOutputSlots,
                                          SlotBufferInfo* slotOwnership,
                                          const std::unordered_set<NDArray*>& planOwnedArrays) {
  if (plan == nullptr || extIdx < 0) return false;
  std::vector<SharedPureConstantSnapshot*> cacheReleases;
  bool needUnseed = false;
  {
    auto& st = sharedPureConstantStore();
    std::lock_guard<std::mutex> lock(st.mu);
    auto keyIt = st.planKeys.find(plan);
    if (keyIt != st.planKeys.end()) {
      auto mapIt = st.byKey.find(keyIt->second);
      if (mapIt != st.byKey.end() && mapIt->second->second != nullptr) {
        const auto* cSnap = mapIt->second->second;
        for (const auto& rec : cSnap->extRecords) {
          if (rec.extIdx == extIdx) {
            dropCacheSnapshotLocked(st, mapIt->second, cacheReleases);
            break;
          }
        }
      }
    }
    auto attIt = st.attachments.find(plan);
    if (attIt != st.attachments.end() && attIt->second.snap != nullptr) {
      for (const auto& rec : attIt->second.snap->extRecords) {
        if (rec.extIdx == extIdx) {
          needUnseed = true;
          break;
        }
      }
    }
  }
  for (auto* s : cacheReleases) {
    releaseSnapshotRefOutsideLock(s);
  }
  if (needUnseed) {
    unseedPlanPureConstants(plan, slots, numSlots, outputSlots, totalOutputSlots, slotOwnership, planOwnedArrays);
    return true;
  }
  return false;
}

bool seedPlanPureConstantsFromStore(const NativeDynamicShapePlan* plan, NativeSlot* slots, int numSlots,
                                    NDArray** outputSlots, int totalOutputSlots, SlotBufferInfo* slotOwnership,
                                    Context** contextPool, uint32_t* dirtySlotGenerations,
                                    uint32_t currentDirtyGeneration,
                                    const std::vector<bool>& externalInputIsVariable,
                                    const std::vector<bool>& externalInputWrittenInPlace,
                                    NDArray** externalInputs, int numExternalInputs) {
  if (plan == nullptr || slots == nullptr || outputSlots == nullptr || externalInputs == nullptr ||
      numSlots <= 0 || totalOutputSlots <= 0 || numExternalInputs <= 0) {
    return false;
  }
  SharedPureConstantSnapshot* snap = nullptr;
  {
    auto& st = sharedPureConstantStore();
    std::lock_guard<std::mutex> lock(st.mu);
    if (st.attachments.count(plan) != 0) return false;
    auto keyIt = st.planKeys.find(plan);
    if (keyIt == st.planKeys.end()) return false;
    auto mapIt = st.byKey.find(keyIt->second);
    if (mapIt == st.byKey.end()) return false;
    if (mapIt->second != st.lru.begin()) {
      st.lru.splice(st.lru.begin(), st.lru, mapIt->second);
    }
    snap = mapIt->second->second;
    if (snap == nullptr || snap->numSlots != numSlots || snap->totalOutputSlots != totalOutputSlots) {
      return false;
    }
    snap->refCount.fetch_add(1, std::memory_order_relaxed);
  }

  // Validate every constant external input used by the snapshot outside the mutex.
  bool allValid = !snap->extRecords.empty() && !snap->boundaries.empty();
  for (const auto& rec : snap->extRecords) {
    if (!allValid) break;
    if (rec.extIdx < 0 || rec.extIdx >= numExternalInputs) {
      allValid = false;
      break;
    }
    if ((rec.extIdx < static_cast<int>(externalInputIsVariable.size()) && externalInputIsVariable[rec.extIdx]) ||
        (rec.extIdx < static_cast<int>(externalInputWrittenInPlace.size()) &&
         externalInputWrittenInPlace[rec.extIdx])) {
      allValid = false;
      break;
    }
    NDArray* ext = externalInputs[rec.extIdx];
    if (ext == nullptr || ext->shapeInfo() == nullptr) {
      allValid = false;
      break;
    }
    DataBuffer* db = ext->dataBuffer();
    if (db == nullptr || db != rec.db || db->isClosed() || db->contentGeneration() != rec.contentGen ||
        db->primary() != rec.primary || db->special() != rec.special ||
        db->getLenInBytes() != rec.lenInBytes || ext->offset() != rec.offset ||
        !shape::equalsStrict(ext->shapeInfo(), rec.shapeInfo)) {
      allValid = false;
      break;
    }
  }

  // Also ensure every boundary array's buffer is still live.
  for (const auto& b : snap->boundaries) {
    if (!allValid) break;
    if (b.slotIdx < 0 || b.slotIdx >= numSlots || b.outputSlotIdx < 0 || b.outputSlotIdx >= totalOutputSlots ||
        b.arr == nullptr || b.arr->dataBuffer() == nullptr || b.arr->dataBuffer()->isClosed() ||
        b.arr->shapeInfo() == nullptr) {
      allValid = false;
      break;
    }
  }

  if (!allValid) {
    releaseSnapshotRefOutsideLock(snap);
    return false;
  }

  // Install snapshot boundaries and seal skipped pure-constant slots.
  int skippedCount = 0;
  for (int s = 0; s < numSlots; ++s) {
    if (!snap->canSkipSlot[static_cast<size_t>(s)]) continue;
    skippedCount++;
    auto& sl = slots[s];
    sl.slotPhase.seal(true);
    sl.deadFrozenIntermediate = snap->deadPureSlot[static_cast<size_t>(s)] != 0;
    if (!sl.deadFrozenIntermediate) {
      sl.shapeCache.cachedOutputShapes.assign(static_cast<size_t>(sl.wiring.numOutputs), nullptr);
      sl.frozenOutputPtrs.assign(static_cast<size_t>(sl.wiring.numOutputs), nullptr);
    }
  }
  for (const auto& b : snap->boundaries) {
    NDArray* arr = b.arr;
    auto& sl = slots[b.slotIdx];
    outputSlots[b.outputSlotIdx] = arr;
    if (slotOwnership != nullptr) {
      auto& info = slotOwnership[b.outputSlotIdx];
      info.ownership =
          ArrayOptions::isView(arr->shapeInfo()) ? BufferOwnership::VIEW_OF_WEIGHT : BufferOwnership::WEIGHT;
      info.parentSlotIdx = -1;
      info.viewRefCount = 0;
      info.dataBuffer = arr->dataBuffer();
      info.deviceId = arr->dataBuffer()->deviceId();
    }
    if (b.outOrdinal >= 0 && b.outOrdinal < static_cast<int>(sl.shapeCache.cachedOutputShapes.size())) {
      sl.shapeCache.cachedOutputShapes[static_cast<size_t>(b.outOrdinal)] = arr->shapeInfo();
    }
    if (b.outOrdinal >= 0 && b.outOrdinal < static_cast<int>(sl.frozenOutputPtrs.size())) {
      sl.frozenOutputPtrs[static_cast<size_t>(b.outOrdinal)] = arr->dataBuffer()->primary();
    }
    if (contextPool != nullptr && contextPool[b.slotIdx] != nullptr && b.outOrdinal >= 0) {
      contextPool[b.slotIdx]->setOutputArray(b.outOrdinal, arr);
    }
    if (dirtySlotGenerations != nullptr) {
      dirtySlotGenerations[b.outputSlotIdx] = currentDirtyGeneration;
    }
    sl.slotPhase.markShapeCached();
  }

  {
    auto& st = sharedPureConstantStore();
    std::lock_guard<std::mutex> lock(st.mu);
    st.attachments[plan] = PureConstPlanAttachment{snap, true};
    updateSeededCountLocked(st);
  }
  DSP_DIAG(MEMORY, "PURE_CONST_SEED: plan=%p skippedSlots=%d boundaryOutputs=%zu ownedMB=%.2f",
           (const void*)plan, skippedCount, snap->boundaries.size(),
           snap->ownedBytes / (1024.0 * 1024.0));
  return true;
}
#else
void registerPlanPureConstantKey(const NativeDynamicShapePlan*, const void*, uint64_t, uint64_t) {}
void evictPureConstantSnapshotsForCache(const void*) {}
bool isPlanPureConstantSeeded(const NativeDynamicShapePlan*) { return false; }
bool isPlanSeededPureConstantSlot(const NativeDynamicShapePlan*, int, bool* outIsDead) {
  if (outIsDead != nullptr) *outIsDead = false;
  return false;
}
void detachPlanFromPureConstantStore(const NativeDynamicShapePlan*) {}
void unseedPlanPureConstants(const NativeDynamicShapePlan*, NativeSlot*, int, NDArray**, int, SlotBufferInfo*,
                             const std::unordered_set<NDArray*>&) {}
bool invalidatePlanPureConstantsIfExtUsed(const NativeDynamicShapePlan*, int, NativeSlot*, int, NDArray**, int,
                                          SlotBufferInfo*, const std::unordered_set<NDArray*>&) {
  return false;
}
bool seedPlanPureConstantsFromStore(const NativeDynamicShapePlan*, NativeSlot*, int, NDArray**, int, SlotBufferInfo*,
                                    Context**, uint32_t*, uint32_t, const std::vector<bool>&,
                                    const std::vector<bool>&, NDArray**, int) {
  return false;
}
#endif

// Re-entrancy guard preventing mutual recursion between executeSlot's
// VALUE_SHAPE_CACHE_FAST dispatch and executeSlotGapFast's fallback to executeSlot.
static thread_local bool tl_inGapFastFallback = false;

namespace {
bool isKnownFullOverwriteDenseOp(const std::string& opName, int outputIdx) {
  if (opName == "onnx_multi_head_attention") return outputIdx == 0;
  if (opName == "causal_conv1d_with_prefix") return outputIdx == 0 || outputIdx == 1;
  if (opName == "layer_norm" || opName == "fused_layer_norm" ||
      opName == "rms_norm" || opName == "skip_rms_norm") {
    return outputIdx == 0;
  }
  return opName == "matmul" || opName == "xw_plus_b" || opName == "add" || opName == "subtract" ||
         opName == "multiply" || opName == "divide" || opName == "realdiv" || opName == "swish_mul" ||
         opName == "fused_rope" || opName == "softmax" || opName == "gelu" ||
         opName == "gelu_precise" || opName == "silu" || opName == "sigmoid" || opName == "tanh" ||
         opName == "relu" || opName == "cast" || opName == "concat" || opName == "gather" ||
         opName == "permute" || opName == "transpose" || opName == "stack" || opName == "slice" ||
         opName == "strided_slice" || opName == "tile" || opName == "broadcast_to" || opName == "conv2d" ||
         opName == "conv1d" || opName == "deconv2d" || opName == "depthwise_conv2d" ||
         opName == "leakyrelu" || opName == "exp" || opName == "pow" || opName == "pad" ||
         opName == "reduce_mean" || opName == "reduce_max" || opName == "erf" || opName == "neg" ||
         opName == "dot_product_attention_v2" || opName == "causal_conv1d" ||
         opName == "gated_delta_rule" || opName == "gated_delta_rule_with_prefix" ||
         opName == "split_v" || opName == "randomnormal" || opName == "zeroslike" ||
         opName == "oneslike" || opName == "zeros_as" || opName == "ones_as" ||
         opName == "gather_nd" || opName == "cumprod" || opName == "cumsum" || opName == "range" ||
         opName == "abs" || opName == "log" || opName == "ceil" || opName == "floor" ||
         opName == "clipbyvalue" || opName == "maximum" || opName == "minimum" ||
         opName == "floordiv" || opName == "floormod" || opName == "less" || opName == "greater" ||
         opName == "less_equal" || opName == "greater_equal" || opName == "not_equals" ||
         opName == "not" || opName == "boolean_and" || opName == "sin" || opName == "cos" ||
         opName == "sqrt" || opName == "rsqrt" || opName == "square" || opName == "atan" ||
         opName == "precise_gelu" ||
         opName == "reshape" || opName == "reduce_sum" || opName == "add_scalar" ||
         opName == "mul_scalar" || opName == "softplus" || opName == "size_at" ||
         opName == "stft" || opName == "image_resize" ||
         opName == "reduce_min" || opName == "round";
}
}  // namespace

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
bool isCpuSbsReusePoolActive();
NDArray* takeFromCpuSbsReusePool(const LongType* wantShape, DataType dt, bool zeroMemory);
void cpuZeroSingleOutputArray(NDArray* arr);

namespace {
bool isKnownFullOverwriteCpuOp(const std::string& opName, int outputIdx) {
  return isKnownFullOverwriteDenseOp(opName, outputIdx);
}
}  // namespace
#endif

// ── Per-invocation terminal outputAxis1SliceIndex fast path ─────────────────
// When Java's DynamicShapePlanExecutor has outputAxis1SliceIndices set (e.g.
// prefill lm_head where only row `actualPrefillLen - 1` of [1, paddedSeqLen, vocab]
// is read back), NativeOps_dsp pushes the tagged (outputSlotIdx, sliceRow) pairs
// onto this thread-local stack for the duration of plan->execute().
// A terminal matmul slot with zero internal consumers computes ONLY that single
// row via zero-copy [1, 1, K] -> [1, 1, N] views into the existing buffers —
// bit-exact on row `sliceRow`, zero wasted rows, zero extra page faults.
namespace {
constexpr LongType kOutputAxis1SliceMagic = 0x534C494345415831LL;
constexpr int kMaxOutputAxis1SlicesPerFrame = 8;
constexpr int kMaxOutputAxis1SliceDepth = 8;

struct OutputAxis1SliceFrame {
  int count = 0;
  int outputSlots[kMaxOutputAxis1SlicesPerFrame] = {};
  LongType sliceRows[kMaxOutputAxis1SlicesPerFrame] = {};
};

thread_local OutputAxis1SliceFrame tl_outputAxis1SliceStack[kMaxOutputAxis1SliceDepth];
thread_local int tl_outputAxis1SliceDepth = 0;
}  // namespace

void pushOutputAxis1Slices(const sd::LongType* iArgs, size_t count) {
  if (tl_outputAxis1SliceDepth >= kMaxOutputAxis1SliceDepth) {
    ++tl_outputAxis1SliceDepth;
    return;
  }
  OutputAxis1SliceFrame& frame = tl_outputAxis1SliceStack[tl_outputAxis1SliceDepth++];
  frame.count = 0;
  if (iArgs == nullptr || count < 2 || iArgs[0] != kOutputAxis1SliceMagic) {
    return;
  }
  const LongType numPairs = iArgs[1];
  if (numPairs <= 0 || static_cast<size_t>(2 + numPairs * 2) > count) {
    return;
  }
  const int limit = static_cast<int>(std::min<LongType>(numPairs, kMaxOutputAxis1SlicesPerFrame));
  for (int i = 0; i < limit; ++i) {
    const LongType slotIdx = iArgs[2 + i * 2];
    const LongType sliceRow = iArgs[2 + i * 2 + 1];
    if (slotIdx >= 0 && sliceRow >= 0) {
      frame.outputSlots[frame.count] = static_cast<int>(slotIdx);
      frame.sliceRows[frame.count] = sliceRow;
      ++frame.count;
    }
  }
}

void popOutputAxis1Slices() {
  if (tl_outputAxis1SliceDepth > 0) {
    --tl_outputAxis1SliceDepth;
  }
}

bool lookupOutputAxis1Slice(int outputSlotIdx, sd::LongType& outSliceRow) {
  if (tl_outputAxis1SliceDepth <= 0 || tl_outputAxis1SliceDepth > kMaxOutputAxis1SliceDepth) {
    return false;
  }
  const OutputAxis1SliceFrame& frame = tl_outputAxis1SliceStack[tl_outputAxis1SliceDepth - 1];
  for (int i = 0; i < frame.count; ++i) {
    if (frame.outputSlots[i] == outputSlotIdx) {
      outSliceRow = frame.sliceRows[i];
      return true;
    }
  }
  return false;
}

template <typename ExecFn>
static bool tryExecuteOutputAxis1SlicedMatmul_(const NativeSlot* slots, int numSlots, int stepIdx,
                                               const NativeSlot& slot, Context& ctx, Status& outStatus,
                                               ExecFn&& execFn) {
  if (tl_outputAxis1SliceDepth <= 0 || tl_outputAxis1SliceDepth > kMaxOutputAxis1SliceDepth ||
      tl_outputAxis1SliceStack[tl_outputAxis1SliceDepth - 1].count == 0) {
    return false;
  }
  // Never bake a dynamic per-invocation row index into a captured CUDA graph.
  if (tl_graphExecutionActive) return false;
  if (slot.ident.opName != "matmul" || slot.wiring.numOutputs != 1 ||
      slot.wiring.outputSlotIndices == nullptr || slot.flags.ltEpilogueType > 0) {
    return false;
  }
  const int outSi = slot.wiring.outputSlotIndices[0];
  LongType rawSliceRow = -1;
  if (outSi < 0 || !lookupOutputAxis1Slice(outSi, rawSliceRow)) {
    return false;
  }
  // Terminal check: no internal slot may read any row of this output slot.
  for (int s = 0; s < numSlots; ++s) {
    const int nIn = slots[s].wiring.numInputs;
    const int* inSrc = slots[s].wiring.inputSourceIndices;
    if (inSrc == nullptr) continue;
    for (int i = 0; i < nIn; ++i) {
      if (inSrc[i] == outSi) return false;
    }
  }
  if (!ctx.isFastPath() || ctx.fastpath_in().size() != 2 || ctx.fastpath_out().empty()) {
    return false;
  }
  NDArray* A = ctx.fastpath_in()[0];
  NDArray* B = ctx.fastpath_in()[1];
  NDArray* C = ctx.fastpath_out()[0];
  if (A == nullptr || B == nullptr || C == nullptr || A->isEmpty() || B->isEmpty() || C->isEmpty()) {
    return false;
  }
  if (A->dataBuffer() == nullptr || C->dataBuffer() == nullptr ||
      A->dataBuffer() == C->dataBuffer() || B->dataBuffer() == C->dataBuffer()) {
    return false;
  }
  const auto* iArgs = ctx.getIArguments();
  const LongType transA = (iArgs != nullptr && iArgs->size() > 0) ? (*iArgs)[0] : 0;
  const LongType transZ = (iArgs != nullptr && iArgs->size() > 2) ? (*iArgs)[2] : 0;
  if (transA != 0 || transZ != 0) return false;
  const auto* tArgs = ctx.getTArguments();
  const double beta = (tArgs != nullptr && tArgs->size() > 1) ? (*tArgs)[1] : 0.0;
  if (beta != 0.0) return false;

  if (A->rankOf() != 3 || C->rankOf() != 3 ||
      !(B->rankOf() == 2 || (B->rankOf() == 3 && B->sizeAt(0) == 1))) {
    return false;
  }
  const LongType M = A->sizeAt(1);
  const LongType K = A->sizeAt(2);
  const LongType N = C->sizeAt(2);
  if (A->sizeAt(0) != 1 || C->sizeAt(0) != 1 || C->sizeAt(1) != M || M <= 1 || K <= 0 || N <= 0) {
    return false;
  }
  if (A->ordering() != 'c' || C->ordering() != 'c' ||
      A->strideAt(2) != 1 || A->strideAt(1) != K ||
      C->strideAt(2) != 1 || C->strideAt(1) != N) {
    return false;
  }

  const LongType sliceRow = std::max<LongType>(0, std::min<LongType>(rawSliceRow, M - 1));
  LongType aRowDims[3] = {1, 1, K};
  LongType cRowDims[3] = {1, 1, N};
  LongType* aRowShape = ConstantShapeHelper::getInstance().createShapeInfo(A->dataType(), 'c', 3, aRowDims);
  LongType* cRowShape = ConstantShapeHelper::getInstance().createShapeInfo(C->dataType(), 'c', 3, cRowDims);
  if (aRowShape == nullptr || cRowShape == nullptr) return false;

  NDArray aRow(A->dataBuffer(), aRowShape, A->getContext(), A->offset() + sliceRow * K, false);
  NDArray cRow(C->dataBuffer(), cRowShape, C->getContext(), C->offset() + sliceRow * N, false);

  struct FastpathSwapGuard {
    Context& c;
    NDArray* origA;
    NDArray* origC;
    FastpathSwapGuard(Context& ctxRef, NDArray* newA, NDArray* newC)
        : c(ctxRef), origA(ctxRef.fastpath_in()[0]), origC(ctxRef.fastpath_out()[0]) {
      c.fastpath_in()[0] = newA;
      c.fastpath_out()[0] = newC;
    }
    ~FastpathSwapGuard() {
      c.fastpath_in()[0] = origA;
      c.fastpath_out()[0] = origC;
    }
  } swapGuard(ctx, &aRow, &cRow);

  DSP_DIAG(EXECUTE,
           "OUTPUT_AXIS1_SLICE_MATMUL: slot=%d outSi=%d row=%lld/%lld shape=[1,1,%lld]->[1,1,%lld]",
           stepIdx, outSi, (long long)sliceRow, (long long)M, (long long)K, (long long)N);
  outStatus = execFn(ctx);
  return true;
}

static bool slotRunsInCompiledProgram(const std::vector<GraphSegment>& segments, int slotIdx);

static bool tryDeferActMulForGgmlQMatMul_(const NativeSlot* slots, int numSlots,
                                          const std::vector<GraphSegment>& segments,
                                          const int* requestedOutputSlotIndices, int numRequestedOutputs,
                                          int stepIdx, const NativeSlot& slot, Context& ctx) {
#if defined(SD_CUDA) && NOT_EXCLUDED(OP_ggml_qmatmul)
  static const bool kDiagActMul = []() {
    const char* v = std::getenv("ND4J_GGML_ACTMUL_DIAG");
    return v != nullptr && v[0] == '1';
  }();
  auto diagReject = [&](const char* reason) -> bool {
    if (kDiagActMul && (slot.ident.opName == "silu_and_mul" || slot.ident.opName == "swish_mul" ||
                        slot.ident.opName == "gelu_and_mul")) {
      static int printed = 0;
      if (printed < 16) {
        ++printed;
        fprintf(stderr, "[ACTMUL_DIAG] step=%d op=%s reject=%s\n", stepIdx, slot.ident.opName.c_str(), reason);
      }
    }
    return false;
  };
  if (tl_graphExecutionActive) return diagReject("graph_active");
  if (sd::Environment::getInstance().isDebug() || sd::Environment::getInstance().isDebugAndVerbose()) {
    return diagReject("env_debug");
  }
  if (slots == nullptr || stepIdx < 0 || stepIdx + 1 >= numSlots) return diagReject("bounds");
  if (slot.wiring.numOutputs != 1 || slot.wiring.outputSlotIndices == nullptr || slot.flags.ltEpilogueType > 0) {
    return diagReject("outputs_or_epilogue");
  }
  ops::helpers::GgmlPendingActMulKind kind = ops::helpers::GgmlPendingActMulKind::NONE;
  if (slot.ident.opName == "silu_and_mul" || slot.ident.opName == "swish_mul") {
    kind = ops::helpers::GgmlPendingActMulKind::SILU_AND_MUL;
  } else if (slot.ident.opName == "gelu_and_mul") {
    const auto* iArgs = ctx.getIArguments();
    if (iArgs != nullptr && !iArgs->empty() && (*iArgs)[0] != 0) {
      kind = ops::helpers::GgmlPendingActMulKind::GELU_TANH_AND_MUL;
    }
  }
  if (kind == ops::helpers::GgmlPendingActMulKind::NONE) return false;

  const int outSi = slot.wiring.outputSlotIndices[0];
  if (outSi < 0) return diagReject("outSi<0");
  // Scan ahead up to 16 slots for the unique ggml_qmatmul consumer of outSi.
  // In SwiGLU architectures (EXAONE, LFM3, LLaMA), DSP topological scheduling
  // frequently places independent shape/metadata/next-layer prep slots between
  // swish_mul and its down_proj ggml_qmatmul. Intervening slots are kept safe by
  // checking non-compiled/non-conflicting op kind here AND runtime buffer-alias
  // checking in flushPendingGgmlActMulIfNeeded_ before each intervening slot runs.
  constexpr int kMaxActMulLookahead = 16;
  const int scanEnd = std::min(numSlots, stepIdx + 1 + kMaxActMulLookahead);
  int consumerIdx = -1;
  for (int s = stepIdx + 1; s < scanEnd; ++s) {
    const NativeSlot& cand = slots[s];
    if (cand.ident.opName == "ggml_qmatmul" && cand.wiring.numInputs >= 2 &&
        cand.wiring.inputSourceIndices != nullptr && cand.wiring.inputSourceIndices[0] == outSi) {
      consumerIdx = s;
      break;
    }
    if (slotRunsInCompiledProgram(segments, s) ||
        cand.ident.opName == "ggml_qmatmul" ||
        cand.ident.opName == "silu_and_mul" ||
        cand.ident.opName == "swish_mul" ||
        cand.ident.opName == "gelu_and_mul") {
      return diagReject("intervening_blocked");
    }
  }
  if (consumerIdx < 0) return diagReject("no_consumer");
  if (slotRunsInCompiledProgram(segments, consumerIdx)) return diagReject("consumer_compiled");

  if (requestedOutputSlotIndices != nullptr) {
    for (int r = 0; r < numRequestedOutputs; ++r) {
      if (requestedOutputSlotIndices[r] == outSi) return diagReject("requested_out");
    }
  }
  for (int s = 0; s < numSlots; ++s) {
    const int nIn = slots[s].wiring.numInputs;
    const int* inSrc = slots[s].wiring.inputSourceIndices;
    if (inSrc == nullptr) continue;
    for (int i = 0; i < nIn; ++i) {
      if (inSrc[i] == outSi && !(s == consumerIdx && i == 0)) return diagReject("multi_consumer");
    }
  }
  NDArray* gate = nullptr;
  NDArray* up = nullptr;
  NDArray* out = nullptr;
  if (ctx.isFastPath()) {
    if (ctx.fastpath_in().size() != 2 || ctx.fastpath_out().size() != 1) return diagReject("fp_arity");
    gate = ctx.fastpath_in()[0];
    up = ctx.fastpath_in()[1];
    out = ctx.fastpath_out()[0];
  } else {
    if (ctx.width() != 2 || ctx.outputWidth() != 1) return diagReject("ctx_arity");
    gate = ctx.array(0);
    up = ctx.array(1);
    out = ctx.outputArray(0);
  }
  if (!ops::helpers::ggmlCanOfferActMulMxfp8Prologue(ctx.launchContext(), gate, up, out, kind)) {
    return diagReject("can_offer_false");
  }
  ops::helpers::ggmlSetPendingActMulPrologue(ctx.launchContext(), gate, up, out, kind);
  return true;
#else
  (void)slots; (void)numSlots; (void)segments; (void)requestedOutputSlotIndices; (void)numRequestedOutputs;
  (void)stepIdx; (void)slot; (void)ctx;
  return false;
#endif
}

static inline void flushPendingGgmlActMulIfNeeded_(const NativeSlot& slot, Context& ctx) {
#if defined(SD_CUDA) && NOT_EXCLUDED(OP_ggml_qmatmul)
  if (!ops::helpers::ggmlHasPendingActMulPrologue()) return;
  if (slot.ident.opName == "ggml_qmatmul") return;
  if (slot.ident.opName == "silu_and_mul" || slot.ident.opName == "swish_mul" ||
      slot.ident.opName == "gelu_and_mul") {
    ops::helpers::ggmlFlushPendingActMulPrologue();
    return;
  }
  constexpr int kMaxCheck = 16;
  NDArray* inPtrs[kMaxCheck];
  NDArray* outPtrs[kMaxCheck];
  int nIn = 0;
  int nOut = 0;
  if (ctx.isFastPath()) {
    const auto& fpIn = ctx.fastpath_in();
    const auto& fpOut = ctx.fastpath_out();
    if (static_cast<int>(fpIn.size()) > kMaxCheck || static_cast<int>(fpOut.size()) > kMaxCheck) {
      ops::helpers::ggmlFlushPendingActMulPrologue();
      return;
    }
    nIn = static_cast<int>(fpIn.size());
    nOut = static_cast<int>(fpOut.size());
    for (int i = 0; i < nIn; ++i) inPtrs[i] = fpIn[i];
    for (int j = 0; j < nOut; ++j) outPtrs[j] = fpOut[j];
  } else {
    const int w = static_cast<int>(ctx.width());
    const int ow = static_cast<int>(ctx.outputWidth());
    if (w > kMaxCheck || ow > kMaxCheck) {
      ops::helpers::ggmlFlushPendingActMulPrologue();
      return;
    }
    nIn = w;
    nOut = ow;
    for (int i = 0; i < nIn; ++i) inPtrs[i] = ctx.array(i);
    for (int j = 0; j < nOut; ++j) outPtrs[j] = ctx.outputArray(j);
  }
  ops::helpers::ggmlFlushPendingActMulIfUnsafeForSlot(inPtrs, nIn, outPtrs, nOut);
#else
  (void)slot; (void)ctx;
#endif
}

static inline void flushPendingGgmlActMulAfterConsumer_(const NativeSlot& slot) {
#if defined(SD_CUDA) && NOT_EXCLUDED(OP_ggml_qmatmul)
  if (slot.ident.opName == "ggml_qmatmul") {
    ops::helpers::ggmlFlushPendingActMulPrologue();
  }
#else
  (void)slot;
#endif
}

static inline bool isShapeOnlyViewOpForAmax_(const std::string& name) {
  return name == "reshape" || name == "reshape_no_copy" || name == "squeeze" ||
         name == "expand_dims" || name == "flatten_2d";
}

static NDArray* tryArmModelOptPreAmax_(const NativeSlot* slots, int numSlots,
                                       const std::vector<GraphSegment>& segments,
                                       int stepIdx, const NativeSlot& slot, Context& ctx) {
#if defined(SD_CUDA) && (NOT_EXCLUDED(OP_modelopt_nvfp4_linear) || NOT_EXCLUDED(OP_modelopt_fp8_linear))
  if (tl_graphExecutionActive) return nullptr;
  if (sd::Environment::getInstance().isDebug() || sd::Environment::getInstance().isDebugAndVerbose()) {
    return nullptr;
  }
  if (slots == nullptr || stepIdx < 0 || stepIdx + 1 >= numSlots) return nullptr;
  if (slot.wiring.numOutputs < 1 || slot.wiring.outputSlotIndices == nullptr || slot.flags.ltEpilogueType > 0) {
    return nullptr;
  }
  const std::string& op = slot.ident.opName;
  if (op != "silu_and_mul" && op != "swish_mul" && op != "rms_norm" && op != "skip_rms_norm" &&
      op != "rms_norm_gated") {
    return nullptr;
  }
  const int outSi = slot.wiring.outputSlotIndices[0];
  if (outSi < 0) return nullptr;
  int curSi = outSi;
  bool feedsNvfp4 = false;
  const int limit = std::min(numSlots, stepIdx + 5);
  for (int s = stepIdx + 1; s < limit; ++s) {
    const NativeSlot& cand = slots[s];
    if (cand.wiring.numInputs >= 4 && cand.wiring.inputSourceIndices != nullptr &&
        cand.wiring.inputSourceIndices[0] == curSi &&
        cand.ident.opName == "modelopt_nvfp4_linear" &&
        !slotRunsInCompiledProgram(segments, s)) {
      feedsNvfp4 = true;
      break;
    }
    if (cand.wiring.numInputs >= 1 && cand.wiring.numOutputs == 1 &&
        cand.wiring.inputSourceIndices != nullptr && cand.wiring.outputSlotIndices != nullptr &&
        cand.wiring.inputSourceIndices[0] == curSi &&
        isShapeOnlyViewOpForAmax_(cand.ident.opName)) {
      curSi = cand.wiring.outputSlotIndices[0];
    }
  }
  if (!feedsNvfp4) return nullptr;
  NDArray* out = (ctx.isFastPath() && !ctx.fastpath_out().empty())
                     ? ctx.fastpath_out()[0]
                     : (ctx.outputWidth() > 0 ? ctx.outputArray(0) : nullptr);
  if (out == nullptr) return nullptr;
  if (!ops::helpers::modelOptArmPrecomputedAmax(ctx.launchContext(), out)) return nullptr;
  return out;
#else
  (void)slots; (void)numSlots; (void)segments; (void)stepIdx; (void)slot; (void)ctx;
  return nullptr;
#endif
}

static inline void finishModelOptPreAmax_(Context& ctx, NDArray* armedOut, Status status) {
#if defined(SD_CUDA) && (NOT_EXCLUDED(OP_modelopt_nvfp4_linear) || NOT_EXCLUDED(OP_modelopt_fp8_linear))
  if (armedOut == nullptr) return;
  if (status == Status::OK) {
    ops::helpers::modelOptFinalizePrecomputedAmax(ctx.launchContext(), armedOut);
  } else {
    ops::helpers::modelOptClearPrecomputedAmax();
  }
#else
  (void)ctx; (void)armedOut; (void)status;
#endif
}

// RAII companion declared IMMEDIATELY BEFORE SlotSyncGuard so C++ reverse destruction runs
// ~SlotSyncGuard() (NDArray::registerSpecialUse -> bumps contentGeneration/lastWriteTick) FIRST,
// and ~ModelOptPreAmaxGuard() SECOND — snapshotting the final post-registerSpecialUse tick so
// downstream modelopt_nvfp4_linear sees an exact match on both direct producers and zero-copy views.
struct ModelOptPreAmaxGuard {
  Context* ctx = nullptr;
  NDArray* armedOut = nullptr;
  NDArray* viewIn = nullptr;
  NDArray* viewOut = nullptr;
  Status status = Status::KERNEL_FAILURE;

  void arm(Context& c, NDArray* out) {
    if (out != nullptr) {
      ctx = &c;
      armedOut = out;
    }
  }

  void armViewPassthrough(Context& c, const NativeSlot& slot) {
#if defined(SD_CUDA) && (NOT_EXCLUDED(OP_modelopt_nvfp4_linear) || NOT_EXCLUDED(OP_modelopt_fp8_linear))
    if (armedOut != nullptr || !isShapeOnlyViewOpForAmax_(slot.ident.opName)) return;
    if (slot.wiring.numInputs < 1 || slot.wiring.numOutputs != 1) return;
    NDArray* in0 = (c.isFastPath() && !c.fastpath_in().empty())
                       ? c.fastpath_in()[0]
                       : (c.width() > 0 ? c.array(0) : nullptr);
    if (in0 != nullptr && ops::helpers::modelOptPrecomputedAmaxMatches(c.launchContext(), in0)) {
      ctx = &c;
      viewIn = in0;
    }
#else
    (void)c; (void)slot;
#endif
  }

  void finish(Status s) {
    status = s;
    if (viewIn != nullptr && ctx != nullptr && s == Status::OK) {
      viewOut = (ctx->isFastPath() && !ctx->fastpath_out().empty())
                    ? ctx->fastpath_out()[0]
                    : (ctx->outputWidth() > 0 ? ctx->outputArray(0) : nullptr);
    }
  }

  ~ModelOptPreAmaxGuard() {
#if defined(SD_CUDA) && (NOT_EXCLUDED(OP_modelopt_nvfp4_linear) || NOT_EXCLUDED(OP_modelopt_fp8_linear))
    if (armedOut != nullptr && ctx != nullptr) {
      finishModelOptPreAmax_(*ctx, armedOut, status);
    } else if (viewIn != nullptr && viewOut != nullptr && ctx != nullptr && status == Status::OK) {
      if (viewOut->dataBuffer() == viewIn->dataBuffer() &&
          viewOut->specialBuffer() == viewIn->specialBuffer() &&
          viewOut->offset() == viewIn->offset() &&
          viewOut->dataType() == viewIn->dataType() &&
          viewOut->lengthOf() == viewIn->lengthOf()) {
        ops::helpers::modelOptRefreshPrecomputedAmaxTick(ctx->launchContext(), viewOut);
      }
    }
#endif
  }
};

// ── Deferred activation completion (EpiloguePlanRecord::activationPending) ──
// FusionPass.cpp's resolveProducerEpilogue defers an activation member whose
// tArg-bound tensor inputs (LeakyReLU's alpha, CLAMP's bounds) need the
// producer's real output dtype to round to (KernelExprEmitter.h's
// roundToStorage) when that dtype is not known yet (detectFusions' ABI never
// inspects dtype; see the comment on FusionPass.cpp's retainedOutputType).
// `output` is the producer's own output array for this execution, so its
// dtype is exactly the fact detection was missing. Runs once per plan: on
// success (or a permanent decline) it clears activationPending so every
// later execution reads the cached, completed record instead of
// re-classifying (ADR-0141 §4). A member that was never marked by the
// original apply (the activation, and a trailing residual admitted here for
// the first time) is baked now with the same fields enableChainInPlace /
// FusionPass::applyFusions's `mark` lambda would have used had the dtype
// been known at detection time.
static void completePendingEpilogueActivation(NativeSlot* slots, int numSlots, int producerIdx, NDArray* output) {
  if (slots == nullptr || producerIdx < 0 || producerIdx >= numSlots || output == nullptr) return;
  NativeSlot& producerSlot = slots[producerIdx];
  // Only the producer completes its chain: a member slot (ltEpilogueMember > 0)
  // executing on its own must never re-mark itself as the producer.
  if (producerSlot.flags.ltEpilogueMember != 0) return;
  const kernelspec::EpiloguePlanRecord old = producerSlot.flags.ltEpilogue;
  if (!old.activationPending) return;
  const DataType storage = output->dataType();
  if (storage == DataType::UNKNOWN) return;  // still unknown; retry on a later execution

  const int memberIdx = old.activationPendingSlot;
  const int residualIdx = old.residualPendingSlot;
  const int residualOperand = old.residualPendingOperand;
  const int biasSourceIdx = producerSlot.flags.ltEpilogueBiasSourceIdx;
  const uint8_t producerKind = old.producer;

  if (memberIdx < 0 || memberIdx >= numSlots) {
    producerSlot.flags.ltEpilogue.activationPending = 0;  // nothing to complete; stop retrying
    return;
  }

  kernelspec::EpilogueDescriptor d = kernelspec::epilogueOfPlanRecord(old);
  if (!d.recognised()) {
    producerSlot.flags.ltEpilogue.activationPending = 0;
    return;
  }

  NativeSlot& member = slots[memberIdx];
  const kernelspec::EpilogueDescriptor a = kernelspec::classifyActivationRow(
      kernelspec::metaOpRow(member), member.args.tArgs, member.args.numTArgs, storage);
  if (!a.recognised() || a.activation == kernelspec::EpilogueActivation::NONE) {
    // Genuinely not representable even with the real dtype known (e.g. a
    // tArg-bound bounds check failing): decline permanently, same as
    // resolveProducerEpilogue's own DSP_DIAG decline would have.
    DSP_DIAG(FUSION, "producer epilogue [%d]: deferred activation slot %d not offered: %s", producerIdx, memberIdx,
             a.reason.c_str());
    producerSlot.flags.ltEpilogue.activationPending = 0;
    return;
  }
  d.activation = a.activation;
  d.activationScale = a.activationScale;
  d.activationAlpha = a.activationAlpha;
  d.clampLow = a.clampLow;
  d.clampHigh = a.clampHigh;
  d.clampLowCompare = a.clampLowCompare;
  d.clampHighCompare = a.clampHighCompare;
  d.clampNan = a.clampNan;
  d.activationNumerics = a.activationNumerics;
  d.activationPick = a.activationPick;

  int residualSourceIdx = producerSlot.flags.ltEpilogueResidualSourceIdx;
  bool residualAdmitted = false;
  if (residualIdx >= 0 && residualIdx < numSlots && d.residual == kernelspec::EpilogueResidual::NONE &&
      residualOperand != INT_MIN) {
    d.residual = kernelspec::EpilogueResidual::AFTER_ACTIVATION;
    d.residualNumerics = kernelspec::EPILOGUE_PRODUCT_STORED;
    residualSourceIdx = residualOperand;
    residualAdmitted = true;
  }

  const int newLtType = static_cast<int>(kernelspec::epilogueFamily(d));
  if (newLtType <= 0) {
    producerSlot.flags.ltEpilogue.activationPending = 0;
    return;
  }

  const int oldLtType = producerSlot.flags.ltEpilogueType;
  std::vector<int> prefixMembers;
  if (oldLtType > 0) {
    int chain = producerIdx;
    while (true) {
      const NativeSlot& chainSlot = slots[chain];
      int next = -1;
      for (int s = chain + 1; s < numSlots && next < 0; ++s) {
        const NativeSlot& candidate = slots[s];
        if (candidate.flags.ltEpilogueType != oldLtType || candidate.flags.ltEpilogueMember <= 0) continue;
        const int source = candidate.inPlaceSourceSlot();
        if (source < 0) continue;
        for (int o = 0; o < chainSlot.wiring.numOutputs; ++o) {
          if (chainSlot.wiring.outputSlotIndices[o] == source) {
            next = s;
            break;
          }
        }
      }
      if (next < 0) break;
      prefixMembers.push_back(next);
      chain = next;
    }
  }

  kernelspec::EpiloguePlanRecord record = kernelspec::epiloguePlanRecord(d);
  record.producer = producerKind;  // activationPending/*Slot fields stay at their defaults: this record is final.

  const auto mark = [&](NativeSlot& s, int memberOrdinal) {
    s.flags.ltEpilogueType = newLtType;
    s.flags.ltEpilogue = record;
    s.flags.ltEpilogueMember = memberOrdinal;
    s.flags.ltEpilogueBiasSourceIdx = biasSourceIdx;
    s.flags.ltEpilogueResidualSourceIdx = residualSourceIdx;
  };
  mark(producerSlot, 0);
  for (int prefixSlot : prefixMembers) mark(slots[prefixSlot], slots[prefixSlot].flags.ltEpilogueMember);
  mark(member, kernelspec::epilogueMemberOrdinal(d, kernelspec::EpilogueMember::ACTIVATION));
  if (residualAdmitted) mark(slots[residualIdx], kernelspec::epilogueMemberOrdinal(d, kernelspec::EpilogueMember::RESIDUAL));

  // Same wording as FusionPass::applyFusions' offer line: this is the chain's
  // final offer, the detection-time line only described its prefix.
  const char* label = producerKind == static_cast<uint8_t>(kernelspec::EpilogueProducer::CONVOLUTION)
                          ? "CONVOLUTION_BIAS_ACTIVATION"
                          : producerKind == static_cast<uint8_t>(kernelspec::EpilogueProducer::NORM)
                                ? "NORM_ACTIVATION"
                                : "MATMUL_BIAS_ACTIVATION";
  DSP_DIAG(FUSION, "applied %s epilogue offer family=%s %s (completed deferred activation slot %d%s), producer %d",
           label, kernelspec::epilogueFamilyName(static_cast<kernelspec::EpilogueFamily>(newLtType)),
           kernelspec::epilogueDescriptorText(d).c_str(), memberIdx,
           residualAdmitted ? " + trailing residual" : "", producerIdx);
}

// ── Producer epilogue offer (FusionCandidate::MATMUL_BIAS_ACTIVATION,
// CONVOLUTION_BIAS_ACTIVATION) ─────────────────────────────────────────────
// FusionPass carries the chain's full central epilogue (flags.ltEpilogue, an
// EpiloguePlanRecord: activation parameters, clamp bounds, residual stage,
// numerics, pick rule, producer kind) beside its family ordinal
// (flags.ltEpilogueType) on the producer and its members; the descriptor is
// rebuilt from the record exactly, never approximated from the ordinal. A
// record whose family is not the ordinal (a stale or foreign slot) offers
// nothing: every member then executes. Call completePendingEpilogueActivation
// first (same stepIdx, the slot's own about-to-run output array) so a
// dtype-deferred activation is baked in before this reads the record.
static bool producerEpilogueOfferOf(const NativeSlot& slot, kernelspec::EpilogueProducer& producer,
                                    kernelspec::EpilogueDescriptor& descriptor) {
  if (slot.flags.ltEpilogueType <= 0 || slot.flags.ltEpilogueMember != 0) return false;
  const uint8_t kind = slot.flags.ltEpilogue.producer;
  // Upper bound is the highest EpilogueProducer ordinal (MatmulEpilogueBinding.h); NORM is the
  // newest member, not just BIASED_MATMUL.
  if (kind > static_cast<uint8_t>(kernelspec::EpilogueProducer::NORM)) return false;
  producer = static_cast<kernelspec::EpilogueProducer>(kind);
  descriptor = kernelspec::epilogueOfPlanRecord(slot.flags.ltEpilogue);
  if (static_cast<int>(kernelspec::epilogueFamily(descriptor)) != slot.flags.ltEpilogueType) return false;
  return kernelspec::epilogueChainMembers(descriptor) > 0;
}

static NDArray* producerEpilogueOperand(int sourceIdx, NDArray** outputSlots, NDArray** externalArrays, int numExt) {
  if (sourceIdx == INT_MIN) return nullptr;
  if (sourceIdx >= 0) return outputSlots[sourceIdx];
  const int extIdx = -(sourceIdx + 1);
  return extIdx < numExt ? externalArrays[extIdx] : nullptr;
}

// The chain's bias operand (nullptr when the chain has none).
static NDArray* producerEpilogueBias(const NativeSlot& slot, const kernelspec::EpilogueDescriptor& descriptor,
                                     NDArray** outputSlots, NDArray** externalArrays, int numExt) {
  if (!descriptor.bias) return nullptr;
  return producerEpilogueOperand(slot.flags.ltEpilogueBiasSourceIdx, outputSlots, externalArrays, numExt);
}

// The chain's residual operand (nullptr when the chain has none).
static NDArray* producerEpilogueResidual(const NativeSlot& slot, const kernelspec::EpilogueDescriptor& descriptor,
                                         NDArray** outputSlots, NDArray** externalArrays, int numExt) {
  if (descriptor.residual == kernelspec::EpilogueResidual::NONE) return nullptr;
  return producerEpilogueOperand(slot.flags.ltEpilogueResidualSourceIdx, outputSlots, externalArrays, numExt);
}

// A chain member's 1-based position (kernelspec::epilogueMemberOrdinal),
// recorded by FusionPass from the role it detected.
static int producerEpilogueMemberOrdinal(const NativeSlot& slot) { return slot.flags.ltEpilogueMember; }

// Whether plan slot `slotIdx` executes inside a graph backend's compiled
// program instead of through executeSlot: the segment holding it lists it, in
// the backend's own per-slot compilation audit (copied onto the segment at
// compile time), as compiled and not native-handled. A slot outside every
// segment, or in a segment without such an entry (slot-by-slot, functional
// replay, a captured native range), runs through executeSlot. A lane that
// reports a natively run slot as compiled only costs the fusion: the offer is
// withheld and the member executes as the ordinary op.
static bool slotRunsInCompiledProgram(const std::vector<GraphSegment>& segments, int slotIdx) {
  for (const GraphSegment& seg : segments) {
    if (slotIdx < seg.def.startSlot || slotIdx > seg.def.endSlot) continue;
    for (const CompilationAuditEntry& entry : seg.compilationAudit)
      if (entry.slotIndex == slotIdx) return entry.wasCompiled && !entry.isNativeHandled;
    return false;
  }
  return false;
}

// Whether every member of the producer-epilogue chain headed by `producerIdx`
// executes through executeSlot, the only place a member can skip
// (EPILOGUE_ELIDED_SKIP) the bias/activation its producer's vendor primitive
// already applied. A member compiled by any graph backend (Triton, NVRTC, PTX,
// OpenVINO, oneDNN Graph, MLX, ...) recomputes its op from the producer's
// output, so offering the epilogue while one is compiled applies it twice (a
// matmul + bias add yields product + 2 * bias). Members are found the way they
// skip: each reuses the previous chain slot's output in place
// (NativeSlot::isInPlaceFused). A chain that cannot be followed to `members`
// members offers nothing either; every member then executes, which computes
// the epilogue exactly once.
static bool epilogueMembersRunNatively(const NativeSlot* slots, int numSlots,
                                       const std::vector<GraphSegment>& segments, int producerIdx, int members) {
  int chain = producerIdx;
  for (int found = 0; found < members; ++found) {
    const NativeSlot& chainSlot = slots[chain];
    int next = -1;
    for (int s = chain + 1; s < numSlots && next < 0; ++s) {
      const NativeSlot& candidate = slots[s];
      if (candidate.flags.ltEpilogueType != slots[producerIdx].flags.ltEpilogueType ||
          candidate.flags.ltEpilogueMember <= 0)
        continue;
      const int source = candidate.inPlaceSourceSlot();
      if (source < 0) continue;
      for (int o = 0; o < chainSlot.wiring.numOutputs; ++o) {
        if (chainSlot.wiring.outputSlotIndices[o] == source) {
          next = s;
          break;
        }
      }
    }
    if (next < 0) {
      DSP_DIAG(FUSION, "producer epilogue of slot %d withheld: chain member %d of %d not found after slot %d",
               producerIdx, found + 1, members, chain);
      return false;
    }
    if (slotRunsInCompiledProgram(segments, next)) {
      DSP_DIAG(FUSION, "producer epilogue of slot %d withheld: chain member slot %d (%s) runs in a compiled program",
               producerIdx, next, slots[next].ident.opName.c_str());
      return false;
    }
    chain = next;
  }
  return true;
}

// ── SlotSyncGuard: RAII wrapper for prepareSpecialUse / registerSpecialUse ───
// Consolidates the scattered needsSync() → prepare → execute → register pattern
// into a single guard. Construction prepares; destruction registers.
// ONE definition, used by all three slot execution paths (gap ops, frozen ctx,
// warmup). Anomaly detection for skipped sync is included in the destructor.
struct SlotSyncGuard {
  std::vector<NDArray*>& outputs;
  std::vector<NDArray*>& inputs;
  const bool doSync;
  const int stepIdx;
  const char* opName;
  const int execCount;

  SlotSyncGuard(bool sync, std::vector<NDArray*>& outs, std::vector<NDArray*>& ins,
                int step, const char* op, int exec)
      : outputs(outs), inputs(ins), doSync(sync), stepIdx(step), opName(op), execCount(exec) {
    // Record pre-prepare state for all inputs
    for (size_t ii = 0; ii < inputs.size(); ii++) {
      DSP_LIFECYCLE_EVENT(exec, step, doSync ? "PREPARE_IN" : "PREPARE_IN_SKIP", inputs[ii]);
    }
    for (size_t oi = 0; oi < outputs.size(); oi++) {
      DSP_LIFECYCLE_EVENT(exec, step, doSync ? "PREPARE_OUT" : "PREPARE_OUT_SKIP", outputs[oi]);
    }
    if (doSync) {
      NDArray::prepareSpecialUse(outputs, inputs);
      // Record post-prepare state
      for (size_t ii = 0; ii < inputs.size(); ii++) {
        DSP_LIFECYCLE_EVENT(exec, step, "POST_PREPARE_IN", inputs[ii]);
      }
      for (size_t oi = 0; oi < outputs.size(); oi++) {
        DSP_LIFECYCLE_EVENT(exec, step, "POST_PREPARE_OUT", outputs[oi]);
      }
    }
  }

  ~SlotSyncGuard() {
    if (doSync) {
      // Record pre-register state
      for (size_t oi = 0; oi < outputs.size(); oi++) {
        DSP_LIFECYCLE_EVENT(execCount, stepIdx, "PRE_REGISTER_OUT", outputs[oi]);
      }
      // Declarable ops whose implementation runs in C++ on the host (such as selective_scan /
      // ssm_scan) bracket their execution with NDArray::preparePrimaryUse / registerPrimaryUse,
      // leaving outputs with isPrimaryActual() && !isSpecialActual(). Unconditionally calling
      // registerSpecialUse(outputs, ...) here would tickWriteDevice() over that host write and
      // expose stale device memory to downstream GPU ops / Java readback. Sync host-written
      // buffers to device instead so both domains stay coherent.
      std::vector<NDArray*> deviceOutputs;
      std::vector<NDArray*> deviceInputs;
      deviceOutputs.reserve(outputs.size());
      deviceInputs.reserve(inputs.size());
      for (size_t oi = 0; oi < outputs.size(); oi++) {
        NDArray* out = outputs[oi];
        if (out == nullptr) continue;
        DataBuffer* db = out->dataBuffer();
        if (db != nullptr && !db->isClosed() && db->getLenInBytes() > 0 &&
            db->isPrimaryActual() && !db->isSpecialActual()) {
          out->syncToDevice();
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
        } else if (db != nullptr && !db->isClosed() && db->getLenInBytes() > 0 &&
                   db->isPrimaryActual() && db->isSpecialActual()) {
          // On Vulkan, every writing op in VulkanEagerExecutor already calls
          // markReplayOutputs() (writeSpecial()); both domains are only actual
          // together when an op explicitly mirrored exact values to host
          // (e.g. SHAPE_METADATA) or returned a coherent view/alias. Skipping
          // registerSpecialUse preserves host actuality so downstream
          // shape-value consumers avoid a GPU-to-CPU synchronize()+D2H stall.
          continue;
#endif
        } else {
          deviceOutputs.push_back(out);
        }
      }
      for (size_t ii = 0; ii < inputs.size(); ii++) {
        NDArray* in = inputs[ii];
        if (in == nullptr) continue;
        DataBuffer* db = in->dataBuffer();
        if (db != nullptr && !db->isClosed() && db->getLenInBytes() > 0 &&
            db->isPrimaryActual() && !db->isSpecialActual()) {
          in->syncToDevice();
        } else {
          deviceInputs.push_back(in);
        }
      }
      NDArray::registerSpecialUse(deviceOutputs, deviceInputs);
      // Record post-register state
      for (size_t oi = 0; oi < outputs.size(); oi++) {
        DSP_LIFECYCLE_EVENT(execCount, stepIdx, "POST_REGISTER_OUT", outputs[oi]);
      }
    } else if (DspDiagnostics::getInstance().isEnabled(DSP_DIAG_MEMORY)) {
      // Anomaly detection: if sync was skipped, verify outputs are device-actual.
      for (size_t oi = 0; oi < outputs.size(); oi++) {
        NDArray* a = outputs[oi];
        if (a == nullptr) continue;
        DataBuffer* db = a->dataBuffer();
        if (db == nullptr || db->isClosed() || db->getLenInBytes() == 0) continue;
        if (!db->isSpecialActual()) {
          DSP_DIAG(MEMORY,
                   "SYNC_SKIP_ANOMALY_OUT: slot=%d op=%s outIdx=%zu db=%p len=%lld "
                   "sAct=0 exec=%d — op did not tick device-write counter",
                   stepIdx, opName, oi, (void*)db,
                   (long long)db->getLenInBytes(), execCount);
        }
      }
      for (size_t ii = 0; ii < inputs.size(); ii++) {
        NDArray* a = inputs[ii];
        if (a == nullptr) continue;
        DataBuffer* db = a->dataBuffer();
        if (db == nullptr || db->isClosed() || db->getLenInBytes() == 0) continue;
        if (db->isPrimaryActual() && !db->isSpecialActual()) {
          DSP_DIAG(MEMORY,
                   "SYNC_SKIP_ANOMALY_IN: slot=%d op=%s inIdx=%zu db=%p len=%lld "
                   "pAct=1 sAct=0 exec=%d — host poisoned device-authoritative buffer",
                   stepIdx, opName, ii, (void*)db,
                   (long long)db->getLenInBytes(), execCount);
        }
      }
    }
  }
};

// A cached native plan can reinstall outputSlots_ wrappers that differ from the
// arrays retained by a previously frozen Context. Every direct slot-execution
// path must write through the currently installed wrapper; otherwise downstream
// slots and requested-output materialization read a buffer this execution never
// updated. This is the task-#54 invariant originally enforced by the ordinary
// frozen-context path and shared here with the steady-state gap fast path.
static void reconcileContextOutputsWithInstalledSlots(
    const NativeSlot& slot, Context& ctx, NDArray** outputSlots,
    int totalOutputSlots, int stepIdx, const char* path) {
  auto& contextOutputs = ctx.fastpath_out();
  for (int outputIdx = 0;
       outputIdx < slot.wiring.numOutputs &&
       outputIdx < static_cast<int>(contextOutputs.size());
       outputIdx++) {
    const int slotIdx = slot.wiring.outputSlotIndices[outputIdx];
    if (slotIdx < 0 || slotIdx >= totalOutputSlots) continue;

    NDArray* installed = outputSlots[slotIdx];
    NDArray* retained = contextOutputs[outputIdx];
    if (installed == nullptr || retained == nullptr) continue;
    if (installed->dataBuffer() == retained->dataBuffer()) continue;

    DSP_DIAG(FALLBACK,
             "CTX_OUTPUT_REBIND: path=%s slot=%d op=%s outIdx=%d "
             "retainedDb=%p installedDb=%p — rebinding direct execution to "
             "the currently installed slot wrapper",
             path != nullptr ? path : "unknown", stepIdx,
             slot.ident.opName.c_str(), outputIdx,
             static_cast<void*>(retained->dataBuffer()),
             static_cast<void*>(installed->dataBuffer()));
    ctx.setOutputArray(outputIdx, installed);
  }
}

// Verify helpers now in DspVerifyUtils.h (dspLogSlotOutput, dspDumpSlotValues, etc.)

/**
 * Ensure a shape to be cached does not carry UNKNOWN dtype.
 *
 * View ops (permute, reshape, squeeze, expand_dims) preserve their input's
 * dtype, so their output shape must carry a concrete type.  When a stale
 * or corrupted view leaks UNKNOWN into its shapeInfo extras, every
 * downstream consumer (refreshStaleViewWrappersInSegment, frozen fast path,
 * inline view re-creation, and matmul shape inference via max(dtypeX, dtypeY))
 * inherits the poison.
 *
 * Fix: if the shape has UNKNOWN dtype and the slot has a resolvable first
 * input, re-create the shape with the input's dtype via ConstantShapeHelper.
 * This keeps the cache clean so all consumers see valid dtypes.
 */
static const LongType* sanitizeCachedShapeDtype(
    const LongType* shape, const NativeSlot& slot,
    NDArray** outputSlots, int totalOutputSlots,
    NDArray** externalArrays = nullptr, int numExt = 0) {
  if (shape == nullptr) return nullptr;
  if (ArrayOptions::dataType(shape) != DataType::UNKNOWN) return shape;

  // Resolve the first input to derive the correct dtype.
  DataType fallbackDt = DataType::UNKNOWN;
  for (int ii = 0; ii < slot.wiring.numInputs && fallbackDt == DataType::UNKNOWN; ii++) {
    int srcIdx = slot.wiring.inputSourceIndices[ii];
    NDArray* resolved = nullptr;
    if (srcIdx >= 0 && srcIdx < totalOutputSlots) {
      resolved = outputSlots[srcIdx];
    } else if (srcIdx < 0 && externalArrays != nullptr) {
      int extIdx = -(srcIdx + 1);
      if (extIdx < numExt) resolved = externalArrays[extIdx];
    }
    if (resolved != nullptr) {
      fallbackDt = resolved->dataType();
    }
  }

  if (fallbackDt == DataType::UNKNOWN) return shape;  // nothing we can do

  // Re-create with correct dtype.  ConstantShapeHelper returns a
  // cache-managed pointer so the caller does not own it.
  return ConstantShapeHelper::getInstance().createShapeInfo(
      fallbackDt, shape::order(shape),
      static_cast<int>(shape::rank(shape)),
      shape::shapeOf(const_cast<LongType*>(shape)));
}

/**
 * Apply sanitizeCachedShapeDtype to every entry in a cachedOutputShapes
 * vector, fixing any UNKNOWN-dtype entries in place.
 */
static void sanitizeCachedOutputShapes(
    NativeSlot& slot, NDArray** outputSlots, int totalOutputSlots,
    NDArray** externalArrays = nullptr, int numExt = 0) {
  for (size_t i = 0; i < slot.shapeCache.cachedOutputShapes.size(); i++) {
    slot.shapeCache.cachedOutputShapes[i] = sanitizeCachedShapeDtype(
        slot.shapeCache.cachedOutputShapes[i], slot,
        outputSlots, totalOutputSlots, externalArrays, numExt);
  }
}

/**
 * Backfill cachedOutputShapes from the actual output arrays in outputSlots_.
 * Identity ops, view ops, and frozen constant paths may skip shape inference,
 * leaving cachedOutputShapes empty. Cross-segment Triton compilation needs
 * these shapes, so we backfill from the live output arrays after execution.
 */
static void backfillCachedOutputShapes(NativeSlot& slot, NDArray** outputSlots, int totalOutputSlots) {
  if (!slot.shapeCache.cachedOutputShapes.empty()) return;  // already populated
  if (slot.wiring.numOutputs <= 0) return;

  for (int o = 0; o < slot.wiring.numOutputs; o++) {
    int si = slot.wiring.outputSlotIndices[o];
    if (si >= 0 && si < totalOutputSlots && outputSlots[si] != nullptr) {
      auto* outArr = outputSlots[si];
      // Skip stale views whose shapeInfo was invalidated (e.g. view slot
      // whose source was closed between multi-frame executions).
      if (!outArr->hasValidShapeInfo()) continue;
      LongType* shapePtr = outArr->shapeInfo();
      auto& shapeHelper = ConstantShapeHelper::getInstance();
      // Preserve ARRAY_IS_VIEW for trait-declared view outputs: logical copy/dup
      // dispatch depends on it when strides are non-contiguous.
      auto cached = o == 0 && slot.isViewCapableOp()
                        ? shapeHelper.bufferForShapeInfoWithView(shapePtr)->primary()
                        : shapeHelper.createFromExisting(shapePtr);
      slot.shapeCache.cachedOutputShapes.push_back(cached);
    }
  }
  // Sanitize: ensure no UNKNOWN dtype leaked into the cache from stale views.
  sanitizeCachedOutputShapes(slot, outputSlots, totalOutputSlots);
  if (!slot.shapeCache.cachedOutputShapes.empty() && !slot.slotPhase.shapeCacheValid) {
    slot.slotPhase.markShapeCached();  // PRIMARY
  }
}

namespace {

// Delegate to shared utilities in DspAnalysisUtils.h
 int findProducingStepForOutputSlot(const NativeSlot* slots, int numSlots, int outputSlotIdx) {
  return dsp::findProducingStepForOutputSlot(slots, numSlots, outputSlotIdx);
}

static NDArray* resolveInputSourceArray(int srcIdx,
                                        NDArray** outputSlots,
                                        int totalOutputSlots,
                                        NDArray** externalArrays,
                                        int numExt) {
  return dsp::resolveInputSourceArray(srcIdx, outputSlots, totalOutputSlots, externalArrays, numExt);
}

#if NOT_EXCLUDED(OP_fused_elementwise_chain)
// Why a live binary-member operand cannot take the fused path, or nullptr.
// The fused kernel writes the chain value's shape, so the member's eager op
// must produce exactly that shape from this operand.
static const char* fusedOperandPolicyViolation(int8_t policy, NDArray* secondary, NDArray* chainValue) {
  switch (policy) {
    case FUSED_SECONDARY_SCALAR:
      return !secondary->isEmpty() && secondary->lengthOf() == 1 ? nullptr
                                                                 : "scalar operand is not a single element";
    case FUSED_SECONDARY_SAME_SHAPE:
      return secondary->isEmpty() == chainValue->isEmpty() &&
                     shape::shapeEquals(secondary->shapeInfo(), chainValue->shapeInfo())
                 ? nullptr
                 : "pairwise operand shape differs from the chain value";
    case FUSED_SECONDARY_BROADCAST: {
      // No length-1 exemption: a higher-rank operand raises the eager output's rank.
      const int secondaryRank = secondary->rankOf();
      const int chainRank = chainValue->rankOf();
      if (secondaryRank > chainRank) return "broadcast operand has a higher rank than the chain value";
      for (int d = 1; d <= secondaryRank; d++) {
        const LongType dim = secondary->sizeAt(secondaryRank - d);
        if (dim != 1 && dim != chainValue->sizeAt(chainRank - d))
          return "broadcast operand does not broadcast into the chain value";
      }
      return nullptr;
    }
    default:
      return "binary member has no operand policy";
  }
}
#endif

static bool outputWrapperMatchesExpectedShape(NDArray* array, const LongType* expectedShape) {
  if (array == nullptr || expectedShape == nullptr) {
    return false;
  }

  bool validShapeInfo = false;
  try {
    validShapeInfo = array->hasValidShapeInfo();
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    DSP_DIAG(MEMORY,
             "SAFE_SHAPE_CHECK_EXCEPTION: array=%p exception=%s",
             (void*)array, e.what());
    return false;
  } catch (...) {
    safeSetErrorContext(1, "DSP output wrapper: shape validation failed");
    DSP_DIAG(MEMORY,
             "SAFE_SHAPE_CHECK_EXCEPTION: array=%p unknown exception",
             (void*)array);
    return false;
  }

  if (!validShapeInfo) {
    return false;
  }

  const LongType* actualShape = array->shapeInfo();
  if (actualShape == nullptr) {
    return false;
  }

  return ArrayOptions::dataType(actualShape) == ArrayOptions::dataType(expectedShape) &&
         shape::shapeEquals(actualShape, expectedShape) &&
         shape::strideEquals(actualShape, expectedShape);
}

// View producers (permute, transpose, slice, cast-to-view...) legitimately emit an
// output wrapper whose STRIDES differ from the canonical (contiguous) strides the op's
// DECLARE_SHAPE_FN reports: e.g. permute's evalPermShapeInfo(setContigStrides=true)
// returns C-contiguous strides, but the runtime op produces a permuted-strides VIEW.
// For the view-producer install (Step 5) we must accept the op's actual output on
// dtype+shape match WITHOUT requiring strideEquals — the permuted strides ARE the
// correct result. Requiring strideEquals there rejected valid views and left the slot's
// unwritten (zero) pre-allocated array installed, zeroing GQA K/V across all 30 layers
// (decode garbage, firstToken=11126). The strideEquals gate is preserved for the
// frozen / refresh / cache-validity checks, which detect a STALE cached wrapper.
static bool outputWrapperShapeAndTypeMatch(NDArray* array, const LongType* expectedShape) {
  if (array == nullptr || expectedShape == nullptr) {
    return false;
  }
  bool validShapeInfo = false;
  try {
    validShapeInfo = array->hasValidShapeInfo();
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    DSP_DIAG(MEMORY,
             "SAFE_SHAPE_CHECK_EXCEPTION: array=%p exception=%s",
             (void*)array, e.what());
    return false;
  } catch (...) {
    safeSetErrorContext(1, "DSP output wrapper: shape validation failed");
    DSP_DIAG(MEMORY,
             "SAFE_SHAPE_CHECK_EXCEPTION: array=%p unknown exception",
             (void*)array);
    return false;
  }
  if (!validShapeInfo) {
    return false;
  }
  const LongType* actualShape = array->shapeInfo();
  if (actualShape == nullptr) {
    return false;
  }
  return ArrayOptions::dataType(actualShape) == ArrayOptions::dataType(expectedShape) &&
         shape::shapeEquals(actualShape, expectedShape);
}

static bool safeHasValidShapeInfo(NDArray* array) {
  if (array == nullptr) return false;
  try {
    return array->hasValidShapeInfo();
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    DSP_DIAG(MEMORY,
             "SAFE_SHAPE_CHECK_EXCEPTION: array=%p exception=%s",
             (void*)array, e.what());
    return false;
  } catch (...) {
    safeSetErrorContext(1, "DSP output wrapper: shape validation failed");
    DSP_DIAG(MEMORY,
             "SAFE_SHAPE_CHECK_EXCEPTION: array=%p unknown exception",
             (void*)array);
    return false;
  }
}

/**
 * Validate that an NDArray's _shapeInfoBuffer pointer is properly aligned.
 * Returns true if OK, false if corrupt. Emits a diagnostic with the tag
 * and slot so the first corruption site can be pinpointed.
 */
static bool validateSlotShapeBufferAlignment(
    NDArray* arr, int slotIdx, const char* tag, int execCount) {
  if (arr == nullptr) return true;
  auto* sib = arr->shapeInfoConstBuffer();
  if (sib == nullptr) return true;
  uintptr_t sibAddr = reinterpret_cast<uintptr_t>(sib);
  if (sibAddr % alignof(ConstantShapeBuffer) != 0) {
    DSP_DIAG(MEMORY,
             "CORRUPTION_PINPOINT: slot=%d tag=%s arr=%p "
             "_shapeInfoBuffer=%p alignOffset=%zu execCount=%d",
             slotIdx, tag, (void*)arr, (void*)sib,
             static_cast<size_t>(sibAddr % alignof(ConstantShapeBuffer)),
             execCount);
    return false;
  }
  // Also check the actual shape data for corruption (rank validity).
  // This catches cases where the ConstantShapeBuffer itself is fine but
  // the underlying shapeCopy data has been overwritten by float/garbage.
  auto* si = arr->shapeInfo();
  if (si != nullptr) {
    LongType rank = si[0];
    if (rank < 0 || rank > SD_MAX_RANK) {
      DSP_DIAG(MEMORY,
               "SHAPE_DATA_CORRUPTION: slot=%d tag=%s arr=%p shapeInfo=%p "
               "rank=%lld (0x%llx) execCount=%d",
               slotIdx, tag, (void*)arr, (void*)si,
               (long long)rank, (unsigned long long)rank, execCount);
      return false;
    }
  }
  return true;
}

/**
 * Scan ALL output slots for _shapeInfoBuffer alignment AND data corruption.
 * Emits the FIRST corrupt slot found with the given checkpoint tag.
 * Call at strategic points to bracket the corruption window.
 */
static void scanAllSlotsForCorruption(
    NDArray** outputSlots, int totalOutputSlots,
    const char* checkpoint, int execCount) {
  for (int i = 0; i < totalOutputSlots; i++) {
    if (outputSlots[i] == nullptr) continue;
    auto* sib = outputSlots[i]->shapeInfoConstBuffer();
    if (sib == nullptr) continue;
    uintptr_t sibAddr = reinterpret_cast<uintptr_t>(sib);
    if (sibAddr % alignof(ConstantShapeBuffer) != 0) {
      DSP_DIAG(MEMORY,
               "CORRUPTION_SCAN_HIT: checkpoint=%s slot=%d arr=%p "
               "_shapeInfoBuffer=%p alignOffset=%zu execCount=%d",
               checkpoint, i, (void*)outputSlots[i], (void*)sib,
               static_cast<size_t>(sibAddr % alignof(ConstantShapeBuffer)),
               execCount);
      return;  // report first hit only
    }
    // Check shape data integrity — catches float overwrite of shape buffer
    auto* si = outputSlots[i]->shapeInfo();
    if (si != nullptr) {
      LongType rank = si[0];
      if (rank < 0 || rank > SD_MAX_RANK) {
        DSP_DIAG(MEMORY,
                 "SHAPE_DATA_SCAN_HIT: checkpoint=%s slot=%d arr=%p "
                 "shapeInfo=%p rank=%lld (0x%llx) execCount=%d",
                 checkpoint, i, (void*)outputSlots[i], (void*)si,
                 (long long)rank, (unsigned long long)rank, execCount);
        return;  // report first hit only
      }
    }
  }
}

/**
 * Transitively check whether a slot has any isDynamicShape or
 * outputShapeDependsOnInputValues upstream. A simple one-hop check misses
 * chains like: rms_norm <- add <- concat where concat is dynamic but add
 * isn't directly flagged.
 *
 * IMPORTANT: external inputs (srcIdx < 0) are NOT treated as dynamic.
 * External inputs include both placeholders (whose shapes change between
 * prefill and decode) and constant weights/biases (whose shapes never
 * change). The shape key already captures external input shapes, so shape
 * drift from externals is handled by shape-key mismatch detection, not by
 * marking every transitive consumer as dynamic. Treating all externals as
 * dynamic caused nearly every slot to be isDynamicShape=true, preventing
 * frozen-state stabilization and causing massive allocation churn that led
 * to heap corruption (+1 byte _shapeInfoBuffer corruption).
 *
 * Uses iterative BFS with a fixed-size visited bitset (stack-allocated) to
 * avoid heap allocation on the hot path. Queue sized at 4096 to support
 * large VLM models where upstream chains can span 400+ slots.
 */
static bool hasTransitiveDynamicUpstream(
    const NativeSlot* slots, int numSlots, int startSlotIdx) {
  if (startSlotIdx < 0 || startSlotIdx >= numSlots) return false;

  const auto& startSlot = slots[startSlotIdx];
  if (startSlot.flags.isDynamicShape ||
      startSlot.flags.outputShapeDependsOnInputValues) {
    return true;
  }

  // BFS queue — stack-allocated. Must be large enough to hold all reachable
  // upstream slots. 256 was too small for VLM models with 420+ slots where
  // the upstream chain from a late slot (e.g. rms_norm at slot 420) back to
  // the SOURCE_PLACEHOLDER inputs exceeds 256 hops, causing the BFS to
  // silently truncate and return false when it should return true.
  constexpr int kMaxBfs = 4096;
  int queue[kMaxBfs];
  int qHead = 0, qTail = 0;

  // Visited bitset — covers up to 8192 slots (1 KB on stack)
  constexpr int kBitsetWords = 256; // 256 * 32 = 8192 bits
  uint32_t visited[kBitsetWords] = {};
  auto markVisited = [&](int idx) {
    if (idx >= 0 && idx < kBitsetWords * 32)
      visited[idx >> 5] |= (1u << (idx & 31));
  };
  auto isVisited = [&](int idx) -> bool {
    if (idx < 0 || idx >= kBitsetWords * 32) return false;
    return (visited[idx >> 5] & (1u << (idx & 31))) != 0;
  };

  // Seed with direct inputs of the start slot
  for (int i = 0; i < startSlot.wiring.numInputs; i++) {
    int srcIdx = startSlot.wiring.inputSourceIndices[i];
    if (srcIdx < 0) {
      // External placeholder inputs (e.g. KV cache) can change shape between
      // executions — treat them as dynamic. Constants/variables don't change.
      if (startSlot.wiring.inputSourceTypes[i] == SOURCE_PLACEHOLDER) {
        return true;
      }
      continue;
    }
    if (srcIdx < numSlots && !isVisited(srcIdx)) {
      if (qTail >= kMaxBfs) {
        // BFS queue overflow — conservatively assume dynamic to avoid
        // incorrectly classifying as non-dynamic (which causes stale reuse).
        return true;
      }
      markVisited(srcIdx);
      queue[qTail++] = srcIdx;
    }
  }

  // BFS
  while (qHead < qTail) {
    int cur = queue[qHead++];
    const auto& curSlot = slots[cur];
    if (curSlot.flags.isDynamicShape ||
        curSlot.flags.outputShapeDependsOnInputValues) {
      return true;
    }
    for (int i = 0; i < curSlot.wiring.numInputs; i++) {
      int srcIdx = curSlot.wiring.inputSourceIndices[i];
      if (srcIdx < 0) {
        if (curSlot.wiring.inputSourceTypes[i] == SOURCE_PLACEHOLDER) {
          return true;
        }
        continue;
      }
      if (srcIdx < numSlots && !isVisited(srcIdx)) {
        if (qTail >= kMaxBfs) {
          // BFS queue overflow — conservatively assume dynamic.
          return true;
        }
        markVisited(srcIdx);
        queue[qTail++] = srcIdx;
      }
    }
  }

  return false;
}

using dsp::isShapeValueControlInput;
using dsp::isSmallIntegralControlArray;

 void traceSmallControlSlotIO(const char* stage,
                                    int stepIdx,
                                    const NativeSlot& slot,
                                     NDArray* input0,
                                     NDArray* output0,
                                    int executeCount,
                                    const char* planPhaseName) {
  if (!DSP_DIAG_ENABLED(SHAPE)) return;
  if (!slot.flags.outputShapeDependsOnInputValues) return;
  if (!isSmallIntegralControlArray(input0) && !isSmallIntegralControlArray(output0)) return;

  const bool sharesBuffer =
      input0 != nullptr && output0 != nullptr &&
      input0->dataBuffer() != nullptr &&
      input0->dataBuffer() == output0->dataBuffer();

  DSP_DIAG(SHAPE,
           "CONTROL_SLOT_IO: stage=%s slot=%d (%s) state=%s exec=%d phase=%s "
           "input0=%s inputShape=%s output0=%s outputShape=%s sharesBuffer=%d",
           stage, stepIdx, slot.ident.opName.c_str(), slot.slotPhase.displayName(),
           executeCount, planPhaseName,
           input0 != nullptr ? dspDumpHostDeviceValues(const_cast<NDArray*>(input0), 16).c_str() : "null",
           input0 != nullptr ? dspShapeStr(const_cast<NDArray*>(input0)).c_str() : "null",
           output0 != nullptr ? dspDumpHostDeviceValues(const_cast<NDArray*>(output0), 16).c_str() : "null",
           output0 != nullptr ? dspShapeStr(const_cast<NDArray*>(output0)).c_str() : "null",
           sharesBuffer ? 1 : 0);
}

static void traceSmallControlSlotTensors(const char* stage,
                                         int stepIdx,
                                         const NativeSlot& slot,
                                         NDArray** inputs,
                                         int numInputs,
                                         NDArray** outputs,
                                         int numOutputs,
                                         int executeCount,
                                         const char* planPhaseName) {
  if (!DSP_DIAG_ENABLED(SHAPE)) return;
  if (!slot.flags.outputShapeDependsOnInputValues) return;

  bool anySmallTensor = false;
  std::string inputStr;
  for (int i = 0; i < numInputs; i++) {
    NDArray* arr = (inputs != nullptr && i < numInputs) ? inputs[i] : nullptr;
    if (!isSmallIntegralControlArray(arr)) continue;
    anySmallTensor = true;
    if (!inputStr.empty()) inputStr += " | ";
    inputStr += "input[";
    inputStr += std::to_string(i);
    inputStr += "]=";
    inputStr += dspDumpHostDeviceValues(arr, 16);
    inputStr += " shape=";
    inputStr += dspShapeStr(arr);
  }

  std::string outputStr;
  for (int i = 0; i < numOutputs; i++) {
    NDArray* arr = (outputs != nullptr && i < numOutputs) ? outputs[i] : nullptr;
    if (!isSmallIntegralControlArray(arr)) continue;
    anySmallTensor = true;
    if (!outputStr.empty()) outputStr += " | ";
    outputStr += "output[";
    outputStr += std::to_string(i);
    outputStr += "]=";
    outputStr += dspDumpHostDeviceValues(arr, 16);
    outputStr += " shape=";
    outputStr += dspShapeStr(arr);
  }

  if (!anySmallTensor) return;

  DSP_DIAG(SHAPE,
           "CONTROL_SLOT_TENSORS: stage=%s slot=%d (%s) state=%s exec=%d phase=%s inputs=[%s] outputs=[%s]",
           stage, stepIdx, slot.ident.opName.c_str(), slot.slotPhase.displayName(),
           executeCount, planPhaseName,
           inputStr.empty() ? "none" : inputStr.c_str(),
           outputStr.empty() ? "none" : outputStr.c_str());
}

// reconcileExecutedOutputActuality moved to platform dispatch:
// CUDA impl in _slotexec_cuda.cu, CPU stub in _cuda_stubs.cpp.
// Call sites now use platformReconcileOutputActuality() directly.

struct ProducerStepLookupCache {
  const NativeSlot* slotsPtr = nullptr;
  int numSlots = 0;
  int totalOutputSlots = 0;
  std::vector<int> producerStep;
  std::vector<int> producerOutIdx;

  void ensure(const NativeSlot* slots, int nSlots, int totOut) {
    if (slotsPtr == slots && numSlots == nSlots && totalOutputSlots == totOut &&
        static_cast<int>(producerStep.size()) == totOut) {
      return;
    }
    slotsPtr = slots;
    numSlots = nSlots;
    totalOutputSlots = totOut;
    producerStep.assign(static_cast<size_t>(std::max(0, totOut)), -1);
    producerOutIdx.assign(static_cast<size_t>(std::max(0, totOut)), -1);
    if (slots == nullptr || nSlots <= 0 || totOut <= 0) return;
    for (int s = 0; s < nSlots; ++s) {
      const auto& w = slots[s].wiring;
      for (int o = 0; o < w.numOutputs; ++o) {
        const int si = w.outputSlotIndices[o];
        if (si >= 0 && si < totOut && producerStep[static_cast<size_t>(si)] < 0) {
          producerStep[static_cast<size_t>(si)] = s;
          producerOutIdx[static_cast<size_t>(si)] = o;
        }
      }
    }
  }
};

static bool slotHasOnlyPlanInternalControlInputs(const NativeSlot& slot,
                                                 const NativeSlot* slots,
                                                 const ProducerStepLookupCache& prodCache,
                                                 NDArray** outputSlots,
                                                 int totalOutputSlots,
                                                 NDArray** externalArrays,
                                                 int numExt) {
  bool sawControlInput = false;
  for (int i = 0; i < slot.wiring.numInputs; i++) {
    const int srcIdx = slot.wiring.inputSourceIndices[i];
    NDArray* arr = resolveInputSourceArray(srcIdx, outputSlots,
                                           totalOutputSlots, externalArrays, numExt);
    bool isControl = isSmallIntegralControlArray(arr);
    if (!isControl && arr == nullptr && srcIdx >= 0 && srcIdx < totalOutputSlots &&
        slots != nullptr && srcIdx < static_cast<int>(prodCache.producerStep.size())) {
      // On CPU with dynamic intermediate pooling, an earlier plan-internal control tensor
      // may already have been reclaimed to nullptr; consult its producer's cached shape.
      const int pStep = prodCache.producerStep[static_cast<size_t>(srcIdx)];
      const int pOut = prodCache.producerOutIdx[static_cast<size_t>(srcIdx)];
      if (pStep >= 0 && pOut >= 0 &&
          pOut < static_cast<int>(slots[pStep].shapeCache.cachedOutputShapes.size())) {
        const LongType* cachedShape = slots[pStep].shapeCache.cachedOutputShapes[static_cast<size_t>(pOut)];
        if (cachedShape != nullptr && !shape::isEmpty(const_cast<LongType*>(cachedShape))) {
          isControl = sd::ops::OpDescriptor::isSmallIntegralControl(
              ArrayOptions::dataType(cachedShape), shape::length(cachedShape));
        }
      }
    }
    if (!isControl) continue;
    sawControlInput = true;
    if (srcIdx < 0) {
      return false;
    }
  }
  return sawControlInput;
}

static bool hasPlanInternalValueShapeAncestor(int stepIdx,
                                              const NativeSlot* slots,
                                              int numSlots,
                                              const ProducerStepLookupCache& prodCache,
                                              NDArray** outputSlots,
                                              int totalOutputSlots,
                                              NDArray** externalArrays,
                                              int numExt,
                                              std::vector<uint8_t>& visitedSteps) {
  if (slots == nullptr || stepIdx < 0 || stepIdx >= numSlots) return false;
  if (visitedSteps[static_cast<size_t>(stepIdx)] != 0) return false;
  visitedSteps[static_cast<size_t>(stepIdx)] = 1;

  const auto& slot = slots[stepIdx];
  if (slot.flags.outputShapeDependsOnInputValues &&
      slotHasOnlyPlanInternalControlInputs(slot, slots, prodCache, outputSlots, totalOutputSlots,
                                           externalArrays, numExt)) {
    return true;
  }

  for (int i = 0; i < slot.wiring.numInputs; i++) {
    const int srcIdx = slot.wiring.inputSourceIndices[i];
    if (srcIdx < 0 || srcIdx >= totalOutputSlots) continue;
    const int producerStep = prodCache.producerStep[static_cast<size_t>(srcIdx)];
    if (producerStep >= 0 &&
        hasPlanInternalValueShapeAncestor(producerStep, slots, numSlots, prodCache,
                                          outputSlots, totalOutputSlots,
                                          externalArrays, numExt, visitedSteps)) {
      return true;
    }
  }

  return false;
}

static bool allowFrozenShapeRestabilization(int stepIdx,
                                            const NativeSlot& slot,
                                            PlanPhase planPhase,
                                            const NativeSlot* slots,
                                            int numSlots,
                                            NDArray** outputSlots,
                                            int totalOutputSlots,
                                            NDArray** externalArrays,
                                            int numExt) {
  if (planPhase >= PlanPhase::REPLAYING) return false;

  thread_local ProducerStepLookupCache tlProdCache;
  tlProdCache.ensure(slots, numSlots, totalOutputSlots);

  if (slot.flags.outputShapeDependsOnInputValues &&
      slotHasOnlyPlanInternalControlInputs(slot, slots, tlProdCache, outputSlots, totalOutputSlots,
                                           externalArrays, numExt)) {
    return true;
  }

  thread_local std::vector<uint8_t> tlVisitedSteps;
  tlVisitedSteps.assign(static_cast<size_t>(std::max(0, numSlots)), 0);
  for (int i = 0; i < slot.wiring.numInputs; i++) {
    const int srcIdx = slot.wiring.inputSourceIndices[i];
    if (srcIdx < 0 || srcIdx >= totalOutputSlots) continue;
    const int producerStep = tlProdCache.producerStep[static_cast<size_t>(srcIdx)];
    if (producerStep >= 0 &&
        hasPlanInternalValueShapeAncestor(producerStep, slots, numSlots, tlProdCache,
                                          outputSlots, totalOutputSlots,
                                          externalArrays, numExt, tlVisitedSteps)) {
      return true;
    }
  }

  return false;
}

static void appendUpstreamControlTrace(std::string& out,
                                       int srcIdx,
                                       int depth,
                                       const NativeSlot* slots,
                                       int numSlots,
                                       NDArray** outputSlots,
                                       int totalOutputSlots,
                                       NDArray** externalArrays,
                                       int numExt,
                                       const std::vector<std::string>& externalInputNames,
                                       std::vector<int>& seenSlotSteps) {
  if (depth < 0) return;

  if (srcIdx < 0) {
    const int extIdx = -(srcIdx + 1);
    out += "ext[";
    out += std::to_string(extIdx);
    out += "]";
    if (extIdx >= 0 && extIdx < numExt) {
      if (extIdx < static_cast<int>(externalInputNames.size()) &&
          !externalInputNames[extIdx].empty()) {
        out += "=\"";
        out += externalInputNames[extIdx];
        out += "\"";
      }
      NDArray* ext = externalArrays != nullptr ? externalArrays[extIdx] : nullptr;
      out += " ";
      out += ext != nullptr ? dspDumpHostDeviceValues(ext, 8) : "null";
      if (ext != nullptr) {
        out += " shape=";
        out += dspShapeStr(ext);
      }
    } else {
      out += " OUT_OF_RANGE";
    }
    return;
  }

  const int producerStep = findProducingStepForOutputSlot(slots, numSlots, srcIdx);
  out += "slot[";
  out += std::to_string(srcIdx);
  out += "]";
  if (producerStep >= 0) {
    out += " step=";
    out += std::to_string(producerStep);
    out += " op=";
    out += slots[producerStep].ident.opName;
  }

  NDArray* arr = (outputSlots != nullptr && srcIdx < totalOutputSlots) ? outputSlots[srcIdx] : nullptr;
  out += " ";
  out += arr != nullptr ? dspDumpHostDeviceValues(arr, 8) : "null";
  if (arr != nullptr) {
    out += " shape=";
    out += dspShapeStr(arr);
  }

  if (producerStep < 0 || depth == 0) return;
  if (std::find(seenSlotSteps.begin(), seenSlotSteps.end(), producerStep) != seenSlotSteps.end()) {
    out += " <cycle>";
    return;
  }

  seenSlotSteps.push_back(producerStep);
  const auto& producer = slots[producerStep];
  if (producer.wiring.numInputs > 0) {
    out += " <= {";
    for (int i = 0; i < producer.wiring.numInputs; i++) {
      if (i > 0) out += "; ";
      appendUpstreamControlTrace(out, producer.wiring.inputSourceIndices[i], depth - 1,
                                 slots, numSlots, outputSlots, totalOutputSlots,
                                 externalArrays, numExt, externalInputNames,
                                 seenSlotSteps);
    }
    out += "}";
  }
  seenSlotSteps.pop_back();
}

/**
 * Result codes for tryCreateViewForSlot().
 */
enum ViewCreateResult {
  VIEW_NOT_POSSIBLE = 0,      // Copy required or incompatible storage — normal allocation
  VIEW_CREATED = 1,           // View successfully created and returned
  VIEW_OFFSET_FN_FAIL = -1,   // the op's own ViewOffsetFn reported no view is possible for this call
  VIEW_STALE_EMPTY_SHAPE = 2  // outLen == 0 but inLen > 0 — stale shape, needs re-inference
};

// Shape inference owns the alias layout. Validate its complete reachable span
// against the backing allocation through the shared view-span contract
// (ShapeUtils::viewSpanRejection, bytes of the view's dtype), not input
// C-contiguity or output length: F-order, stepped and negative-stride
// descriptors can all be valid views of a larger backing allocation. The alias
// keeps the input's dtype, and an empty descriptor is not a view.
static bool viewFitsBackingBuffer(NDArray* input, const LongType* descriptor, LongType offset) {
  if (input == nullptr || descriptor == nullptr || input->dataBuffer() == nullptr ||
      !input->dataBuffer()->isValid() || ArrayOptions::dataType(descriptor) != input->dataType())
    return false;
  if (shape::isEmptyConst(descriptor) || shape::length(descriptor) <= 0) return false;
  return ShapeUtils::viewSpanRejection(descriptor, offset,
                                       static_cast<LongType>(input->dataBuffer()->getLenInBytes()))
      .empty();
}

/**
 * Return true when an installed view already has exactly the wrapper metadata
 * tryCreateViewForSlot() would produce.  This check must run before constructing
 * a replacement wrapper: resolving a shape-info device constant in the NDArray
 * constructor is illegal while a CUDA stream is being captured.
 *
 * DataBuffer object identity alone is too strict. Multiple DataBuffer wrappers
 * may legitimately refer to the same primary/special allocation, so compare the
 * backing allocations as well as offset, dtype, shape, and strides.
 */
static bool isExactExistingViewForSlot(
    const NativeSlot& slot,
    NDArray* input0,
    const LongType* outShapeInfo,
    NDArray** allInputs,
    int numInputs,
    NDArray* existing,
    LongType* outAbsoluteOffset) {
  if (outAbsoluteOffset != nullptr) *outAbsoluteOffset = 0;
  if (input0 == nullptr || existing == nullptr || outShapeInfo == nullptr ||
      input0->dataBuffer() == nullptr || !input0->dataBuffer()->isValid() ||
      !existing->hasValidShapeInfo() || existing->dataBuffer() == nullptr ||
      !existing->dataBuffer()->isValid()) {
    return false;
  }
  // Shape inference is authoritative: matching dimensions/strides do not make
  // a copying reshape an alias of its input.
  if (ArrayOptions::needsCopy(outShapeInfo)) {
    return false;
  }

  // Op-owned view-offset channel (OpDescriptor::ViewOffsetFn). Generic for any
  // OP_TRAIT_VIEW_PRODUCING op -- every call site of this function already
  // gates on slot.isViewCapableOp() before calling it, so no further trait
  // check is needed here. A null function (the default) means "the view
  // always starts at input0's own offset".
  auto* opDescriptor = slot.ident.op != nullptr ? slot.ident.op->getOpDescriptor() : nullptr;
  sd::ops::ViewOffsetFn viewOffsetFn = opDescriptor != nullptr ? opDescriptor->getViewOffsetFn() : nullptr;
  LongType relativeOffset = 0;
  if (viewOffsetFn != nullptr) {
    relativeOffset = viewOffsetFn(slot, input0, allInputs, numInputs);
    if (relativeOffset < 0) return false;
  }
  const LongType absoluteOffset = input0->offset() + relativeOffset;
  if (outAbsoluteOffset != nullptr) *outAbsoluteOffset = absoluteOffset;

  const LongType outLen = shape::length(outShapeInfo);
  const LongType inLen = input0->lengthOf();
  // Any view-producing op may claim a subset view: reshape/permute/transpose/
  // squeeze/expand_dims/flatten_2d/reshape_as never produce outLen > inLen in
  // the first place, so this is not a relaxation for them -- it generalizes
  // the check that strided_slice/create_view genuinely need.
  const bool elementCountCompatible = outLen > 0 && outLen <= inLen;
  const bool fitsBackingBuffer = viewFitsBackingBuffer(input0, outShapeInfo, absoluteOffset);
  if (!elementCountCompatible || !fitsBackingBuffer) return false;

  auto* existingBuffer = existing->dataBuffer();
  auto* inputBuffer = input0->dataBuffer();
  const bool sameDataBuffer = existingBuffer == inputBuffer;
  const bool sameSpecialAllocation =
      existingBuffer->special() != nullptr &&
      existingBuffer->special() == inputBuffer->special();
  const bool samePrimaryAllocation =
      existingBuffer->primary() != nullptr &&
      existingBuffer->primary() == inputBuffer->primary();
  const bool sameBackingStorage =
      sameDataBuffer || sameSpecialAllocation || samePrimaryAllocation;

  return sameBackingStorage && existing->offset() == absoluteOffset &&
      existing->dataType() == input0->dataType() &&
      shape::shapeEquals(existing->shapeInfo(), outShapeInfo) &&
      shape::strideEquals(existing->shapeInfo(), outShapeInfo);
}

/**
 * Try to create a zero-copy view for a view-capable op (reshape, expand_dims,
 * squeeze, strided_slice, permute, create_view, ...).
 *
 * On success (VIEW_CREATED), sets *outView to the newly created NDArray view
 * and *outViewOffset to the byte-element offset used.
 *
 * On failure, *outView is nullptr and the result code indicates why:
 *   VIEW_NOT_POSSIBLE   — shape requires a copy or its view does not fit the input storage
 *   VIEW_OFFSET_FN_FAIL — the op's own OpDescriptor::ViewOffsetFn reported no view is
 *                         possible for this call (see OpDescriptor.h)
 *   VIEW_STALE_EMPTY_SHAPE  — cached output shape is empty but input is non-empty
 *
 * The caller is responsible for installing the view into outputSlots_,
 * outputSlots_, slots_[].slotPhase.isViewProducer, and context — this helper only
 * creates the NDArray wrapper.
 *
 * @param slot           The NativeSlot for this op
 * @param input0         The primary input array (must not be null)
 * @param outShapeInfo   The shape info to use for the output view
 * @param allInputs      All resolved inputs (needed by some ops' ViewOffsetFn, e.g. strided_slice)
 * @param numInputs      Number of entries in allInputs
 * @param outView        [out] The created view, or nullptr
 * @param outViewOffset  [out] The element offset into input0's buffer
 * @return ViewCreateResult code
 */
static ViewCreateResult tryCreateViewForSlot(
    int stepIdx,
    const NativeSlot& slot,
    NDArray* input0,
    const LongType* outShapeInfo,
    NDArray** allInputs,
    int numInputs,
    NDArray** outView,
    LongType* outViewOffset) {

  *outView = nullptr;
  *outViewOffset = 0;

  // A view-capable op can still require materialization for this invocation
  // (for example, changing reshape traversal from C to F).
  if (ArrayOptions::needsCopy(outShapeInfo)) return VIEW_NOT_POSSIBLE;

  const LongType outLen = shape::length(outShapeInfo);
  const LongType inLen = input0 != nullptr ? input0->lengthOf() : 0;
  const bool traceSmallControl =
      input0 != nullptr && isSmallIntegralControlArray(input0) && outLen > 0 && outLen <= 32;

  if (input0 == nullptr || input0->dataBuffer() == nullptr || !input0->dataBuffer()->isValid()) {
    if (traceSmallControl && DSP_DIAG_ENABLED(SHAPE)) {
      DSP_DIAG(SHAPE,
               "VIEW_TRACE_FAIL: slot %d (%s) input has no valid backing storage "
               "for zero-copy view: order=%c inShape=%s outShape=%s inLen=%lld outLen=%lld",
               stepIdx, slot.ident.opName.c_str(), input0->ordering(),
               ShapeUtils::shapeAsString(input0).c_str(),
               ShapeUtils::shapeAsString(outShapeInfo).c_str(),
               static_cast<long long>(inLen), static_cast<long long>(outLen));
    }
    return VIEW_NOT_POSSIBLE;
  }

  // View-producing ops describe their exact view layout in their shape
  // functions. The executor consumes that descriptor generically.

  // Op-owned view-offset channel (OpDescriptor::ViewOffsetFn). Generic for
  // any OP_TRAIT_VIEW_PRODUCING op -- every call site of this function
  // already gates on slot.isViewCapableOp() before calling it. A null
  // function (the default) means "the view always starts at input0's own
  // offset" (reshape/permute/transpose/squeeze/expand_dims/flatten_2d/
  // reshape_as/reshape_no_copy never register one). Ops whose view can start
  // elsewhere (strided_slice, create_view) register their own op-local
  // function via setViewOffsetFn, usually from their DECLARE_TYPES block.
  LongType viewOffset = 0;
  auto* opDescriptor = slot.ident.op != nullptr ? slot.ident.op->getOpDescriptor() : nullptr;
  sd::ops::ViewOffsetFn viewOffsetFn = opDescriptor != nullptr ? opDescriptor->getViewOffsetFn() : nullptr;
  if (viewOffsetFn != nullptr) {
    viewOffset = viewOffsetFn(slot, input0, allInputs, numInputs);
    if (viewOffset < 0) {
      return VIEW_OFFSET_FN_FAIL;
    }
  }
  *outViewOffset = viewOffset;

  LongType absoluteOffset = input0->offset() + viewOffset;
  // Guard against closed/invalid DataBuffer (use-after-free: Java GC zeroed the memory,
  // making _dataType = 0 = INHERIT) and storageless metadata-only shape-prepass
  // placeholders (primary == nullptr && special == nullptr on a non-empty array).
  if (!input0->dataBuffer()->isValid() ||
      (!input0->isEmpty() && input0->dataBuffer()->primary() == nullptr &&
       input0->dataBuffer()->special() == nullptr)) {
    return VIEW_NOT_POSSIBLE;
  }
  // Any view-producing op may claim a subset view: reshape/permute/etc. never
  // produce outLen > inLen in the first place, so this generalizes (rather
  // than relaxes) the check that strided_slice/create_view genuinely need.
  bool allowSubsetView = true;
  bool elementCountCompatible = outLen > 0 && outLen <= inLen;
  bool fitsBackingBuffer = viewFitsBackingBuffer(input0, outShapeInfo, absoluteOffset);

  if (elementCountCompatible && fitsBackingBuffer) {
    if (DSP_DIAG_ENABLED(MEMORY)) {
      auto* mintDb = input0->dataBuffer();
      DSP_DIAG_SLOT(MEMORY, stepIdx,
          "VIEW_MINT_SRC: slot=%d op=%s input0=%p db=%p dbValid=%d dbClosed=%d lenBytes=%zu",
          stepIdx, slot.ident.opName.c_str(), (void*)input0, (void*)mintDb,
          mintDb != nullptr && mintDb->isValid() ? 1 : 0,
          mintDb != nullptr && mintDb->isClosed() ? 1 : 0,
          mintDb != nullptr ? mintDb->getLenInBytes() : 0);
    }
    *outView = new NDArray(input0->dataBuffer(),
                           const_cast<LongType*>(outShapeInfo),
                           LaunchContext::defaultContext(),
                           absoluteOffset);
    *outViewOffset = absoluteOffset;
    if (DSP_DIAG_ENABLED(SHAPE)) {
      std::string viewStrides;
      const auto viewRank = (*outView)->rankOf();
      const auto* strides = shape::stride((*outView)->shapeInfo());
      for (int d = 0; d < viewRank; d++) {
        if (d > 0) viewStrides += ",";
        viewStrides += std::to_string(strides[d]);
      }
      DSP_DIAG_SLOT(SHAPE, stepIdx,
          "VIEW_LAYOUT: slot=%d op=%s inferredOrder=%c viewOrder=%c strides=[%s]",
          stepIdx, slot.ident.opName.c_str(), shape::order(outShapeInfo),
          (*outView)->ordering(), viewStrides.c_str());
    }
    if (traceSmallControl && DSP_DIAG_ENABLED(SHAPE)) {
      DSP_DIAG(SHAPE,
               "VIEW_TRACE_OK: slot %d (%s) zero-copy view created "
               "inShape=%s outShape=%s inLen=%lld outLen=%lld offset=%lld",
               stepIdx, slot.ident.opName.c_str(),
               ShapeUtils::shapeAsString(input0).c_str(),
               ShapeUtils::shapeAsString(outShapeInfo).c_str(),
               static_cast<long long>(inLen), static_cast<long long>(outLen),
               static_cast<long long>(absoluteOffset));
    }
    return VIEW_CREATED;
  } else if (outLen == 0 && inLen > 0) {
    if (traceSmallControl && DSP_DIAG_ENABLED(SHAPE)) {
      DSP_DIAG(SHAPE,
               "VIEW_TRACE_FAIL: slot %d (%s) stale empty cached shape "
               "inShape=%s outShape=%s inLen=%lld outLen=%lld",
               stepIdx, slot.ident.opName.c_str(),
               ShapeUtils::shapeAsString(input0).c_str(),
               ShapeUtils::shapeAsString(outShapeInfo).c_str(),
               static_cast<long long>(inLen), static_cast<long long>(outLen));
    }
    return VIEW_STALE_EMPTY_SHAPE;
  }

  if (traceSmallControl && DSP_DIAG_ENABLED(SHAPE)) {
    DSP_DIAG(SHAPE,
             "VIEW_TRACE_FAIL: slot %d (%s) element/buffer mismatch "
             "inShape=%s outShape=%s inLen=%lld outLen=%lld allowSubset=%d absoluteOffset=%lld "
             "sourceBufferElems=%lld fitsBackingBuffer=%d",
             stepIdx, slot.ident.opName.c_str(),
             ShapeUtils::shapeAsString(input0).c_str(),
             ShapeUtils::shapeAsString(outShapeInfo).c_str(),
             static_cast<long long>(inLen), static_cast<long long>(outLen),
             allowSubsetView ? 1 : 0,
             static_cast<long long>(absoluteOffset),
             static_cast<long long>(input0->dataBuffer()->getNumElements()),
             fitsBackingBuffer ? 1 : 0);
  }

  return VIEW_NOT_POSSIBLE;
}

}  // namespace

// ─── Stale view-producer wrapper refresh ────────────────────────────────────
// Walk the slots in a segment range and, for each view-producer slot whose
// cached output NDArray has a stale (freed/replaced) DataBuffer, re-create the
// view wrapper pointing at the current input's DataBuffer. This is the common
// case when a view op (squeeze/expand_dims/reshape/permute/strided_slice)
// directly wraps a placeholder: SameDiff replaces the placeholder's DataBuffer
// between calls, which invalidates the view wrapper held in outputSlots_.
//
// Unlike the slot-by-slot fallback, this does NOT invalidate the captured
// CUDA graph or reset executionCount. It only updates NDArray wrappers
// and triggers bumpArgGeneration() so refreshArgTablesForReplay picks up
// the new device-side addresses on the next replay.
//
// Iteration order [startSlot..endSlot] ensures a parent view-producer slot
// is refreshed before a child view that reads from it (e.g., squeeze(squeeze(x))).
int NativeDynamicShapePlan::refreshStaleViewWrappersInSegment(
    GraphSegment& seg, NDArray** externalArrays, int numExt) {
  if (outputSlots_ == nullptr) {
    return 0;
  }

  int refreshedCount = 0;
  // Cache the compact list of view-capable slots and their last verified
  // (input0, cached, extra inputs) identity tuple so steady-state replay
  // confirms unchanged views (including multi-input strided_slice with static
  // begin/end/strides tensors) in O(1) pointer+generation checks.
  struct VerifiedExtraInput {
    NDArray* arr = nullptr;
    const DataBuffer* db = nullptr;
    const LongType* shape = nullptr;
    LongType offset = 0;
    uint64_t contentGen = 0;
    LongType lastWriteTick = 0;
  };
  static constexpr int kMaxFastViewExtraInputs = 4;
  struct VerifiedViewIdentity {
    NDArray* input0 = nullptr;
    const DataBuffer* input0Db = nullptr;
    const LongType* input0Shape = nullptr;
    LongType input0Offset = 0;
    NDArray* cached = nullptr;
    const DataBuffer* cachedDb = nullptr;
    const LongType* cachedShape = nullptr;
    LongType cachedOffset = 0;
    const LongType* cachedOutShape = nullptr;
    int numExtraInputs = 0;
    VerifiedExtraInput extra[kMaxFastViewExtraInputs];
    bool valid = false;
  };
  struct FastViewMeta {
    int stepIdx = -1;
    int outSi0 = -1;
    int in0SrcIdx = -1;
    int targetDeviceId = -1;
    int numExtra = 0;
    int extraSrcIdx[kMaxFastViewExtraInputs] = {};
    uint8_t hasViewOffsetFn = 0;
    uint8_t needsExtraInputCheck = 0;
    uint8_t allowFastViewIdentity = 0;
  };
  struct VerifiedRootInput {
    int srcIdx = 0;
    NDArray* arr = nullptr;
    const DataBuffer* db = nullptr;
    const LongType* shape = nullptr;
    LongType offset = 0;
  };
  struct CachedViewSlotsEntry {
    const NativeDynamicShapePlan* plan = nullptr;
    const NativeSlot* slotsPtr = nullptr;
    int numSlots = 0;
    int startSlot = 0;
    int endSlot = 0;
    bool fastRootEligible = false;
    bool fastRootValid = false;
    int lastVerifiedExecCount = -1;
    int lastVerifiedSegExecCount = -1;
    LongType lastVerifiedGraphReplays = -1;
    std::vector<int> rootExtSrcIndices;
    std::vector<int> extraSrcIndices;
    std::vector<VerifiedRootInput> rootExtSnap;
    std::vector<VerifiedExtraInput> extraSnap;
    std::vector<FastViewMeta> viewMeta;
    std::vector<VerifiedViewIdentity> verified;
  };
  struct ViewSlotsKey {
    const NativeDynamicShapePlan* plan = nullptr;
    const NativeSlot* slotsPtr = nullptr;
    int numSlots = 0;
    int startSlot = 0;
    int endSlot = 0;
    bool operator==(const ViewSlotsKey& o) const {
      return plan == o.plan && slotsPtr == o.slotsPtr && numSlots == o.numSlots &&
             startSlot == o.startSlot && endSlot == o.endSlot;
    }
  };
  struct ViewSlotsKeyHash {
    size_t operator()(const ViewSlotsKey& k) const noexcept {
      size_t h = reinterpret_cast<uintptr_t>(k.plan);
      h ^= (reinterpret_cast<uintptr_t>(k.slotsPtr) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
      h ^= (static_cast<size_t>(k.numSlots) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
      h ^= ((static_cast<size_t>(static_cast<uint32_t>(k.startSlot)) << 32) |
            static_cast<size_t>(static_cast<uint32_t>(k.endSlot)));
      return h;
    }
  };
  static thread_local std::unordered_map<ViewSlotsKey, CachedViewSlotsEntry, ViewSlotsKeyHash>
      tl_viewSlotsCache;
  const ViewSlotsKey viewLookupKey{this, slots_, numSlots_, seg.def.startSlot, seg.def.endSlot};
  CachedViewSlotsEntry* viewEntry = nullptr;
  auto viewIt = tl_viewSlotsCache.find(viewLookupKey);
  if (viewIt != tl_viewSlotsCache.end()) {
    viewEntry = &viewIt->second;
  }
  if (viewEntry == nullptr) {
    CachedViewSlotsEntry entry;
    entry.plan = this;
    entry.slotsPtr = slots_;
    entry.numSlots = numSlots_;
    entry.startSlot = seg.def.startSlot;
    entry.endSlot = seg.def.endSlot;
    bool allAllowFast = (seg.def.startSlot == 0 && seg.def.endSlot == numSlots_ - 1);
    std::unordered_set<int> seenRootExt;
    std::unordered_set<int> seenExtra;
    for (int stepIdx = seg.def.startSlot;
         stepIdx <= seg.def.endSlot && stepIdx < numSlots_; stepIdx++) {
      const NativeSlot& s = slots_[stepIdx];
      if (s.isViewCapableOp() && s.wiring.numOutputs > 0) {
        FastViewMeta meta{};
        meta.stepIdx = stepIdx;
        meta.targetDeviceId = s.targetDeviceId;
        auto* opDesc = s.ident.op != nullptr ? s.ident.op->getOpDescriptor() : nullptr;
        const bool hasOffsetFn = (opDesc != nullptr && opDesc->getViewOffsetFn() != nullptr);
        meta.hasViewOffsetFn = hasOffsetFn ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
        const bool singleOut = (s.wiring.numOutputs == 1 && s.wiring.outputSlotIndices != nullptr);
        const bool hasIn = (s.wiring.numInputs >= 1 && s.wiring.inputSourceIndices != nullptr);
        if (singleOut) meta.outSi0 = s.wiring.outputSlotIndices[0];
        if (hasIn) meta.in0SrcIdx = s.wiring.inputSourceIndices[0];
        const bool needsExtra = s.hasValueDependentShape() && hasOffsetFn && s.wiring.numInputs > 1;
        meta.needsExtraInputCheck = needsExtra ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
        const bool allowFast = singleOut && hasIn &&
            (!needsExtra || (s.wiring.numInputs <= 1 + kMaxFastViewExtraInputs));
        meta.allowFastViewIdentity = allowFast ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
        if (!allowFast) allAllowFast = false;
        if (hasIn && meta.in0SrcIdx < 0 && seenRootExt.insert(meta.in0SrcIdx).second) {
          entry.rootExtSrcIndices.push_back(meta.in0SrcIdx);
        }
        if (needsExtra && allowFast) {
          meta.numExtra = s.wiring.numInputs - 1;
          for (int ei = 0; ei < meta.numExtra; ++ei) {
            const int eSrc = s.wiring.inputSourceIndices[ei + 1];
            meta.extraSrcIdx[ei] = eSrc;
            if (seenExtra.insert(eSrc).second) {
              entry.extraSrcIndices.push_back(eSrc);
            }
          }
        }
        entry.viewMeta.push_back(meta);
      }
    }
    entry.fastRootEligible = allAllowFast;
    entry.rootExtSnap.resize(entry.rootExtSrcIndices.size());
    entry.extraSnap.resize(entry.extraSrcIndices.size());
    entry.verified.resize(entry.viewMeta.size());
    if (tl_viewSlotsCache.size() >= 512) tl_viewSlotsCache.clear();
    auto inserted = tl_viewSlotsCache.emplace(viewLookupKey, std::move(entry));
    viewEntry = &inserted.first->second;
  }
  const bool hasMigrationBuffers = !migrationBuffers_.empty();
  NDArray** const resolvedExtTable =
      (stagingMaintainedThisExec_ && effectiveExternals_ != nullptr && numExternalInputs_ >= numExt)
          ? effectiveExternals_ : externalArrays;
  auto resolveFast = [&](int srcIdx) -> NDArray* {
    if (srcIdx >= 0) {
      return (srcIdx < totalOutputSlots_) ? outputSlots_[srcIdx] : nullptr;
    }
    const int extIdx = -(srcIdx + 1);
    return (resolvedExtTable != nullptr && extIdx < numExt) ? resolvedExtTable[extIdx] : nullptr;
  };

  // Steady-state root-input fast check:
  // Between two consecutive pure CUDA-graph replays of a single-segment plan
  // (executeCount_, seg.exec.executionCount, and totalGraphReplays_ all advanced
  // by exactly 1, pointersStable(), !needsArgRefresh(), no migration buffers),
  // no internal outputSlots_ entry can have been replaced or reallocated.
  // Verifying only the external root inputs that feed views plus any ViewOffsetFn
  // extra tensor inputs (with a periodic full audit every 64 replays) proves
  // zero views are stale without chasing ~900 scattered slot/NDArray/DataBuffer
  // pointers every decode step.
  if (viewEntry->fastRootEligible && viewEntry->fastRootValid &&
      !hasMigrationBuffers && planLifecycle_.isReplaying() &&
      planLifecycle_.pointersStable() && !seg.exec.needsArgRefresh() &&
      ((executeCount_ == viewEntry->lastVerifiedExecCount + 1 &&
        seg.exec.executionCount == viewEntry->lastVerifiedSegExecCount + 1 &&
        totalGraphReplays_ == viewEntry->lastVerifiedGraphReplays + 1) ||
       (executeCount_ == viewEntry->lastVerifiedExecCount &&
        seg.exec.executionCount == viewEntry->lastVerifiedSegExecCount &&
        totalGraphReplays_ == viewEntry->lastVerifiedGraphReplays)) &&
      (seg.exec.executionCount % 64) != 0) {
    bool allRootsMatch = true;
    for (size_t ri = 0; ri < viewEntry->rootExtSnap.size(); ++ri) {
      const auto& snap = viewEntry->rootExtSnap[ri];
      NDArray* cur = resolveFast(snap.srcIdx);
      if (cur != snap.arr || cur == nullptr) {
        allRootsMatch = false;
        break;
      }
      const DataBuffer* db = cur->dataBuffer();
      if (db != snap.db || db == nullptr || !db->isValid() ||
          cur->shapeInfo() != snap.shape || cur->offset() != snap.offset) {
        allRootsMatch = false;
        break;
      }
    }
    if (allRootsMatch) {
      for (size_t ei = 0; ei < viewEntry->extraSrcIndices.size(); ++ei) {
        const auto& snap = viewEntry->extraSnap[ei];
        NDArray* cur = resolveFast(viewEntry->extraSrcIndices[ei]);
        if (cur != snap.arr || cur == nullptr) {
          allRootsMatch = false;
          break;
        }
        const DataBuffer* db = cur->dataBuffer();
        if (db != snap.db || db == nullptr || !db->isValid() ||
            cur->shapeInfo() != snap.shape || cur->offset() != snap.offset ||
            db->contentGeneration() != snap.contentGen ||
            db->lastWriteTick() != snap.lastWriteTick) {
          allRootsMatch = false;
          break;
        }
      }
    }
    if (allRootsMatch) {
      viewEntry->lastVerifiedExecCount = executeCount_;
      viewEntry->lastVerifiedSegExecCount = seg.exec.executionCount;
      viewEntry->lastVerifiedGraphReplays = totalGraphReplays_;
      return 0;
    }
    viewEntry->fastRootValid = false;
  }

  const size_t nViewSlots = viewEntry->viewMeta.size();
  for (size_t viIdx = 0; viIdx < nViewSlots; ++viIdx) {
#if defined(__GNUC__) || defined(__clang__)
    if (viIdx + 2 < nViewSlots) {
      const auto& nextMeta = viewEntry->viewMeta[viIdx + 2];
      __builtin_prefetch(&slots_[nextMeta.stepIdx], 0, 1);
      if (nextMeta.outSi0 >= 0 && nextMeta.outSi0 < totalOutputSlots_) {
        NDArray* nextOut = outputSlots_[nextMeta.outSi0];
        if (nextOut != nullptr) __builtin_prefetch(nextOut, 0, 1);
      }
    }
#endif
    const FastViewMeta& meta = viewEntry->viewMeta[viIdx];
    const int stepIdx = meta.stepIdx;
    NativeSlot& slot = slots_[stepIdx];
    VerifiedViewIdentity& vIdent = viewEntry->verified[viIdx];
    if (!slot.slotPhase.isViewProducer) {
      vIdent.valid = false;
      continue;
    }
    // A sealed frozen constant view (e.g. strided_slice over a constant weight whose
    // upstream shape-control tensor was reclaimed after warmup) already holds its final
    // immutable output. Refreshing it against reclaimed control inputs would fail
    // tryCreateViewForSlot and falsely demote/clear the sealed frozen output.
    if (slot.frozenConstantSlot()) {
      if (slot.deadFrozenIntermediate) {
        vIdent.valid = false;
        continue;
      }
      bool frozenOutputsValid = (slot.wiring.numOutputs > 0);
      for (int fo = 0; fo < slot.wiring.numOutputs; ++fo) {
        const int fsi = slot.wiring.outputSlotIndices[fo];
        if (fsi < 0 || fsi >= totalOutputSlots_) continue;
        NDArray* fc = outputSlots_[fsi];
        if (fc == nullptr || !safeHasValidShapeInfo(fc)) {
          frozenOutputsValid = false;
          break;
        }
        DataBuffer* fdb = fc->dataBuffer();
        if (fdb == nullptr || !fdb->isValid() || fdb->isClosed()) {
          frozenOutputsValid = false;
          break;
        }
        if (fo < static_cast<int>(slot.frozenOutputPtrs.size()) &&
            slot.frozenOutputPtrs[fo] != nullptr &&
            fdb->primary() != slot.frozenOutputPtrs[fo]) {
          frozenOutputsValid = false;
          break;
        }
      }
      if (frozenOutputsValid && slot.wiring.numInputs >= 1 && slot.wiring.numOutputs == 1) {
        const int fsi0 = slot.wiring.outputSlotIndices[0];
        NDArray* fIn0 = resolveFast(slot.wiring.inputSourceIndices[0]);
        NDArray* fc0 = (fsi0 >= 0 && fsi0 < totalOutputSlots_) ? outputSlots_[fsi0] : nullptr;
        if (fIn0 != nullptr && fc0 != nullptr && fIn0->dataBuffer() != fc0->dataBuffer()) {
          frozenOutputsValid = false;
        }
      }
      if (frozenOutputsValid) {
        continue;
      }
    }
    const bool slotHasViewOffsetFn = meta.hasViewOffsetFn != 0;

    // Fast path for stable single-output view slots whose inputs have no migration
    // buffer override:
    //  - If the op has no ViewOffsetFn (reshape, permute, transpose) OR has only a
    //    single input (static-iArgs strided_slice), view validity depends ONLY on
    //    (input0, cached, cachedOutShape).
    //  - If the op has ViewOffsetFn with 2..5 inputs (e.g. strided_slice with tensor
    //    begin/end/strides), view validity depends on (input0, cached, cachedOutShape)
    //    PLUS exact unchanged (arr, db, shape, offset, contentGeneration, lastWriteTick)
    //    on extra inputs 1..numInputs-1.
    const bool input0HasMigration =
        hasMigrationBuffers && meta.in0SrcIdx >= 0 && meta.targetDeviceId >= 0 &&
        migrationBuffers_.find((static_cast<uint64_t>(meta.targetDeviceId) << 32) |
                               static_cast<uint32_t>(meta.in0SrcIdx)) != migrationBuffers_.end();
    const bool needsExtraInputCheck = meta.needsExtraInputCheck != 0;
    const bool allowFastViewIdentity = meta.allowFastViewIdentity != 0;
    if (!input0HasMigration && vIdent.valid && allowFastViewIdentity &&
        slot.slotPhase.isViewProducer) {
      const int outSi0 = meta.outSi0;
      const LongType* curCachedOutShape =
          (slot.shapeCacheValid() && !slot.shapeCache.cachedOutputShapes.empty())
              ? slot.shapeCache.cachedOutputShapes[0] : nullptr;
      if (outSi0 >= 0 && outSi0 < totalOutputSlots_ &&
          curCachedOutShape != nullptr && curCachedOutShape == vIdent.cachedOutShape) {
        NDArray* fastIn0 = resolveFast(meta.in0SrcIdx);
        NDArray* fastCached = outputSlots_[outSi0];
        if (fastIn0 == vIdent.input0 && fastCached == vIdent.cached &&
            fastIn0 != nullptr && fastCached != nullptr) {
          const DataBuffer* inDb = fastIn0->dataBuffer();
          const DataBuffer* cDb = fastCached->dataBuffer();
          if (inDb == vIdent.input0Db && cDb == vIdent.cachedDb &&
              inDb != nullptr && cDb != nullptr && inDb->isValid() && cDb->isValid() &&
              fastIn0->shapeInfo() == vIdent.input0Shape && fastIn0->offset() == vIdent.input0Offset &&
              fastCached->shapeInfo() == vIdent.cachedShape && fastCached->offset() == vIdent.cachedOffset) {
            bool extrasMatch = true;
            if (needsExtraInputCheck) {
              const int expectedExtra = meta.numExtra;
              if (vIdent.numExtraInputs != expectedExtra) {
                extrasMatch = false;
              } else {
                for (int ei = 0; ei < expectedExtra; ++ei) {
                  const int eSrcIdx = meta.extraSrcIdx[ei];
                  if (hasMigrationBuffers && eSrcIdx >= 0 && meta.targetDeviceId >= 0 &&
                      migrationBuffers_.find((static_cast<uint64_t>(meta.targetDeviceId) << 32) |
                                             static_cast<uint32_t>(eSrcIdx)) != migrationBuffers_.end()) {
                    extrasMatch = false;
                    break;
                  }
                  NDArray* curExtra = resolveFast(eSrcIdx);
                  const auto& ve = vIdent.extra[ei];
                  if (curExtra != ve.arr || curExtra == nullptr) {
                    extrasMatch = false;
                    break;
                  }
                  const DataBuffer* eDb = curExtra->dataBuffer();
                  if (eDb != ve.db || eDb == nullptr || !eDb->isValid() ||
                      curExtra->shapeInfo() != ve.shape || curExtra->offset() != ve.offset ||
                      eDb->contentGeneration() != ve.contentGen ||
                      eDb->lastWriteTick() != ve.lastWriteTick) {
                    extrasMatch = false;
                    break;
                  }
                }
              }
            }
            if (extrasMatch) {
              continue;
            }
          }
        }
      }
      vIdent.valid = false;
    }

    static thread_local std::vector<NDArray*> viewInputs;
    viewInputs.resize(slot.wiring.numInputs);
    NDArray* input0 = nullptr;
    for (int ii = 0; ii < slot.wiring.numInputs; ii++) {
      int srcIdx = slot.wiring.inputSourceIndices[ii];
      // Use resolveViewInput to prefer staging buffers for external inputs.
      // Views must alias the staging buffer (stable address) so that cuBLAS
      // kernels baked into the CUDA graph see consistent addresses on replay.
      NDArray* resolved = resolveViewInput(srcIdx, externalArrays, numExt);
      // Between segments outputSlots_ is restored to the producer's original
      // layout/device. The consumer view, however, aliases its retained dense
      // migration buffer. Resolve the same device/source binding used during
      // execution; refreshing against the original permute would falsely
      // demote a valid reshape before the frozen-slot validation boundary.
      if (hasMigrationBuffers && srcIdx >= 0 && slot.targetDeviceId >= 0) {
        const uint64_t migrationKey = (static_cast<uint64_t>(slot.targetDeviceId) << 32) |
                                      static_cast<uint32_t>(srcIdx);
        auto migrated = migrationBuffers_.find(migrationKey);
        if (migrated != migrationBuffers_.end() &&
            safeHasValidShapeInfo(resolved) && safeHasValidShapeInfo(migrated->second) &&
            migrated->second->dataBuffer() != nullptr &&
            migrated->second->dataBuffer()->isValid() &&
            migrated->second->dataBuffer()->deviceId() == slot.targetDeviceId &&
            migrated->second->dataType() == resolved->dataType() &&
            shape::shapeEquals(migrated->second->shapeInfo(), resolved->shapeInfo())) {
          resolved = migrated->second;
        }
      }
      // Probe BEFORE any deref: on a plan-cache reuse the previous borrower's
      // teardown can leave a destructed NDArray in outputSlots_ (internal
      // srcIdx) — reading ->dataBuffer() from it is the bench-250 SIGSEGV at
      // prepareBundledMtp's freeze-time refresh. A dead input nulls out here
      // and the existing refresh-input-invalid demote path repairs the slot.
      if (resolved != nullptr && !safeHasValidShapeInfo(resolved)) {
        DSP_DIAG_SLOT(MEMORY, stepIdx,
            "VIEW_REFRESH_INPUT_DEAD: step %d (%s) input[%d] srcIdx=%d arr=%p "
            "failed shape-info probe — treating as invalid input",
            stepIdx, slot.ident.opName.c_str(), ii, srcIdx, (void*)resolved);
        resolved = nullptr;
      }
      viewInputs[ii] = resolved;
      if (ii == 0) input0 = resolved;
    }

    for (int outIdx = 0; outIdx < slot.wiring.numOutputs; outIdx++) {
      int outSi = slot.wiring.outputSlotIndices[outIdx];
      if (outSi < 0 || outSi >= totalOutputSlots_) continue;
      if (!slot.slotPhase.isViewProducer) continue;

      NDArray* cached = outputSlots_[outSi];
      bool cachedValid = safeHasValidShapeInfo(cached);
      // A new borrower may deliberately invalidate an external-fed parent view
      // by nulling its output slot. Re-mint that null parent from the cached
      // shape so downstream views can be refreshed in topological order.
      if (cachedValid && cached->isEmpty()) continue;

      if (input0 == nullptr || input0->dataBuffer() == nullptr
          || !input0->dataBuffer()->isValid()) {
        // Input DataBuffer was freed (placeholder closed between calls).
        // demoteViewProducer inspects the slot and clears it if stale.
        demoteViewProducer(stepIdx, outSi, "refresh-input-invalid");
        refreshedCount++;
        continue;
      }

      const LongType* cachedOutShape = nullptr;
      if (slot.shapeCacheValid() &&
          outIdx < static_cast<int>(slot.shapeCache.cachedOutputShapes.size()) &&
          slot.shapeCache.cachedOutputShapes[outIdx] != nullptr) {
        cachedOutShape = slot.shapeCache.cachedOutputShapes[outIdx];
      } else if (cachedValid) {
        // Shape cache unavailable — EMULATED_REPLAY segments never freeze, so
        // shapeCache is never built for them; demoting here nulls the slot and
        // the REPLAYING-phase all-slots-populated visibility check then fails
        // (longViewChain/EMULATED_REPLAY frozen_replay_5). The stale
        // view's own shapeInfo is ConstantShapeHelper-owned and remains valid
        // even after its parent DataBuffer died — reuse it as the re-mint
        // target shape so the view is recreated over the CURRENT input instead
        // of being demoted to a null slot.
        cachedOutShape = cached->shapeInfo();
        DSP_DIAG_SLOT(SHAPE, stepIdx,
            "VIEW_REFRESH_NO_CACHE_FALLBACK: step %d (%s) outputSlot=%d — "
            "re-minting from the stale view's own shapeInfo (segment never froze)",
            stepIdx, slot.ident.opName.c_str(), outSi);
      }
      if (cachedOutShape == nullptr) {
        // No shape source at all — demoteViewProducer inspects + cleans up.
        demoteViewProducer(stepIdx, outSi, "refresh-no-shape-cache");
        refreshedCount++;
        continue;
      }

      // Validate cached shape dtype before creating a view from it.
      // View ops preserve input dtype, so a cached shape with UNKNOWN or INHERIT dtype
      // is corrupt — fix it from the input before it poisons downstream ops.
      if ((ArrayOptions::dataType(cachedOutShape) == DataType::UNKNOWN ||
           ArrayOptions::dataType(cachedOutShape) == DataType::INHERIT) && input0 != nullptr) {
        DataType inputDt = input0->dataType();
        if (inputDt != DataType::UNKNOWN && inputDt != DataType::INHERIT) {
          DSP_DIAG_SLOT(SHAPE, stepIdx,
              "VIEW_DTYPE_FIX: step %d (%s) cached shape had UNKNOWN dtype, "
              "correcting to %s from input",
              stepIdx, slot.ident.opName.c_str(),
              DataTypeUtils::asString(inputDt).c_str());
          cachedOutShape = ConstantShapeHelper::getInstance().createShapeInfo(
              inputDt, shape::order(cachedOutShape),
              static_cast<int>(shape::rank(cachedOutShape)),
              shape::shapeOf(const_cast<LongType*>(cachedOutShape)));
          // Write-back only when the cache entry actually exists — on the
          // no-cache fallback path (never-frozen EMULATED_REPLAY segments)
          // cachedOutputShapes may be empty and this index would be OOB.
          if (slot.shapeCacheValid() &&
              outIdx < static_cast<int>(slot.shapeCache.cachedOutputShapes.size())) {
            slot.shapeCache.cachedOutputShapes[outIdx] = cachedOutShape;
          }
        }
      }

      NDArray* newView = nullptr;
      LongType viewOffset = 0;
      if (cachedValid && isExactExistingViewForSlot(
              slot, input0, cachedOutShape, viewInputs.data(),
              slot.wiring.numInputs, cached, &viewOffset)) {
        if (!input0HasMigration && allowFastViewIdentity &&
            slot.wiring.numOutputs == 1 && outIdx == 0 &&
            input0 != nullptr && cached != nullptr && cachedOutShape != nullptr &&
            input0->dataBuffer() != nullptr && cached->dataBuffer() != nullptr) {
          bool extrasCacheable = true;
          int extraCount = 0;
          if (needsExtraInputCheck) {
            extraCount = slot.wiring.numInputs - 1;
            for (int ei = 0; ei < extraCount; ++ei) {
              const int eSrcIdx = slot.wiring.inputSourceIndices[ei + 1];
              if (hasMigrationBuffers && eSrcIdx >= 0 && slot.targetDeviceId >= 0 &&
                  migrationBuffers_.find((static_cast<uint64_t>(slot.targetDeviceId) << 32) |
                                         static_cast<uint32_t>(eSrcIdx)) != migrationBuffers_.end()) {
                extrasCacheable = false;
                break;
              }
              NDArray* eArr = viewInputs[ei + 1];
              const DataBuffer* eDb = eArr != nullptr ? eArr->dataBuffer() : nullptr;
              if (eArr == nullptr || eDb == nullptr || !eDb->isValid()) {
                extrasCacheable = false;
                break;
              }
              vIdent.extra[ei].arr = eArr;
              vIdent.extra[ei].db = eDb;
              vIdent.extra[ei].shape = eArr->shapeInfo();
              vIdent.extra[ei].offset = eArr->offset();
              vIdent.extra[ei].contentGen = eDb->contentGeneration();
              vIdent.extra[ei].lastWriteTick = eDb->lastWriteTick();
            }
          }
          if (extrasCacheable) {
            vIdent.input0 = input0;
            vIdent.input0Db = input0->dataBuffer();
            vIdent.input0Shape = input0->shapeInfo();
            vIdent.input0Offset = input0->offset();
            vIdent.cached = cached;
            vIdent.cachedDb = cached->dataBuffer();
            vIdent.cachedShape = cached->shapeInfo();
            vIdent.cachedOffset = cached->offset();
            vIdent.cachedOutShape = cachedOutShape;
            vIdent.numExtraInputs = extraCount;
            vIdent.valid = true;
          }
        }
        continue;
      }
      ViewCreateResult vcr = tryCreateViewForSlot(
          stepIdx, slot, input0, cachedOutShape,
          viewInputs.data(), slot.wiring.numInputs,
          &newView, &viewOffset);

      if (vcr != VIEW_CREATED || newView == nullptr) {
        if (newView != nullptr) deferredSlotDeletes_.push_back(newView);  // Defer: inline delete during loop causes heap corruption

        // VIEW_NOT_POSSIBLE means the input is no longer contiguous enough for a
        // zero-copy view (e.g., a permute upstream changed strides).  Demote this
        // slot: clear the view-producer flag so future refreshes skip it, and
        // null out the stale cached output so the normal slot-by-slot execution
        // path recomputes the output with its own allocation.  Without this, the
        // cached NDArray keeps wrapping a freed DataBuffer whose shape metadata
        // decays to UNKNOWN dtype, poisoning downstream ops.
        if (vcr == VIEW_NOT_POSSIBLE) {
          demoteViewProducer(stepIdx, outSi, "refresh-view-not-possible");
          refreshedCount++;
          continue;
        }

        // VIEW_STALE_EMPTY_SHAPE or VIEW_OFFSET_FN_FAIL
        demoteViewProducer(stepIdx, outSi, "refresh-view-create-fail");
        refreshedCount++;
        continue;
      }

      auto* cachedDb = cachedValid ? cached->dataBuffer() : nullptr;
      if (cachedValid && cachedDb != nullptr && cachedDb->isValid() &&
          safeHasValidShapeInfo(newView) &&
          newView->dataBuffer() == cachedDb &&
          newView->offset() == cached->offset() &&
          newView->dataType() == cached->dataType() &&
          shape::shapeEquals(newView->shapeInfo(), cached->shapeInfo()) &&
          shape::strideEquals(newView->shapeInfo(), cached->shapeInfo())) {
        deferredSlotDeletes_.push_back(newView);  // Defer: inline delete during loop causes heap corruption (freed chunk reused by next iteration's tryCreateViewForSlot)
        continue;
      }

      // Remove old cached array and defer its deletion until after the loop.
      // The old code deleted inline here, but in deep view chains (8+ sequential
      // permute/reshape ops) the freed memory from `delete cached` can be
      // immediately reused by the `new NDArray(...)` in tryCreateViewForSlot,
      // and heap metadata corruption can propagate to adjacent allocations.
      // Deferring all deletes until after all new views are installed prevents
      // this interleaving.
      outputSlots_[outSi] = nullptr;
      const bool cachedOwned = planOwnedArrays_.erase(cached) > 0;
      // A caller's wrapper published by an identity step is borrowed, never deleted.
      // Guard: only defer-delete if the DataBuffer is still live.
      // cachedValid checks only _shapeInfo validity (safeHasValidShapeInfo).
      // cachedDb->isValid() additionally checks the DataBuffer magic number and
      // closed flag. A GC-destroyed DataBuffer has MAGIC_DESTROYED magic, so
      // isValid()=false even when closed reads as false (garbage from freed memory).
      // Without this guard, a view with a destroyed DataBuffer would reach the
      // post-execution delete queue and corrupt the heap when its destructor
      // touches the already-destroyed DataBuffer.
      if ((cachedOwned || !isBorrowedExternalWrapper(cached)) &&
          cachedValid && cachedDb != nullptr && cachedDb->isValid()) {
        deferredSlotDeletes_.push_back(cached);
      }
      // If !cachedValid or DataBuffer is invalid/destroyed, skip delete —
      // the destructor would SIGSEGV reading corrupt _shapeInfo or DataBuffer.

      writeOutputSlot(outSi, newView, "ff-view-install");
      // writeOutputSlot handles slot assignment and plan-owned array tracking.

      // Post-install dtype guard: if the new view ended up with UNKNOWN or INHERIT dtype
      // (heap corruption from `delete cached`, stale ConstantShapeHelper entry,
      // or transient shapeInfo zero-init), fix it in-place from the input's dtype.
      // Without this, the UNKNOWN/INHERIT propagates down the view chain and eventually
      // reaches sizeOfElement() in mmul/matmul shape inference, causing a throw.
      if ((newView->dataType() == DataType::UNKNOWN || newView->dataType() == DataType::INHERIT) &&
          input0 != nullptr &&
          input0->dataType() != DataType::UNKNOWN && input0->dataType() != DataType::INHERIT) {
        const LongType* fixedShape = ConstantShapeHelper::getInstance().createShapeInfo(
            input0->dataType(), shape::order(newView->shapeInfo()),
            static_cast<int>(shape::rank(newView->shapeInfo())),
            shape::shapeOf(newView->shapeInfo()));
        newView->setShapeInfo(const_cast<LongType*>(fixedShape));
        // Also update the cached shape entry so future fast-path lookups see
        // the corrected dtype.
        if (outIdx < static_cast<int>(slot.shapeCache.cachedOutputShapes.size())) {
          slot.shapeCache.cachedOutputShapes[outIdx] = fixedShape;
        }
        DSP_DIAG_SLOT(SHAPE, stepIdx,
            "VIEW_POST_INSTALL_DTYPE_FIX: step %d (%s) outputSlot=%d had UNKNOWN dtype "
            "after view install — corrected to %s from input",
            stepIdx, slot.ident.opName.c_str(), outSi,
            DataTypeUtils::asString(input0->dataType()).c_str());
      }

      // Validate newView itself and neighboring slots for corruption
      // immediately after view swap — bracket the exact mutation.
      if (sd::Environment::getInstance().isDebug()) {
        if (!validateSlotShapeBufferAlignment(newView, outSi,
                "AFTER_ff-view-swap-newView", executeCount_)) {
          return -1;
        }
        // Check neighbors: if the delete of 'cached' caused heap metadata to
        // overwrite an adjacent NDArray, we catch it here.
        if (outSi > 0 && outputSlots_[outSi - 1] != nullptr) {
          validateSlotShapeBufferAlignment(outputSlots_[outSi - 1], outSi - 1,
              "AFTER_ff-view-swap-prevSlot", executeCount_);
        }
        if (outSi + 1 < totalOutputSlots_ && outputSlots_[outSi + 1] != nullptr) {
          validateSlotShapeBufferAlignment(outputSlots_[outSi + 1], outSi + 1,
              "AFTER_ff-view-swap-nextSlot", executeCount_);
        }
      }

      if (contextPool_ != nullptr && contextPool_[stepIdx] != nullptr) {
        auto& ctx = *contextPool_[stepIdx];
        ctx.setOutputArray(outIdx, newView);
        for (int ii = 0; ii < slot.wiring.numInputs; ii++) {
          ctx.setInputArray(ii, viewInputs[ii]);
        }
      }

      // Reclassify the refreshed view, including parent ref-count bookkeeping.
      // Updating only dataBuffer leaves stale parent/type metadata when a null
      // external-fed parent is re-minted for a new borrower.
      if (slotOwnership_ != nullptr) {
        classifyAndUpdateOwnership(
            slotOwnership_[outSi], newView, outSi,
            externalArrays, numExt,
            outputSlots_, totalOutputSlots_, slotOwnership_);
      }

      slot.bumpGeneration();
      dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
      // arg-generation bump consolidated into the end-of-function markArgsStale()
      // below (fires once when refreshedCount > 0, covering refresh AND demotion).

      DSP_DIAG_SLOT(MEMORY, stepIdx,
          "REFRESH_VIEW_OK: step %d (%s) outputSlot=%d view refreshed arr=%p db=%p offset=%lld",
          stepIdx, slot.ident.opName.c_str(), outSi,
          static_cast<void*>(newView),
          static_cast<void*>(newView->dataBuffer()),
          static_cast<long long>(viewOffset));

      refreshedCount++;
    }
  }

  // SELF-CONTAINED arg invalidation (single source of truth): if we refreshed or
  // demoted ANY view wrapper, the slot's device addresses changed, so the cached
  // arg table and any captured graph node arguments are stale. Mark args stale
  // HERE so EVERY caller re-refreshes correctly. Previously each of the four
  // callers had to remember the bump+reset triplet on a >0 return; two of them
  // (cuda.cu frozen fast path, NativeDynamicShapePlan.cpp execute path) silently
  // ignored it, risking a stale-address graph replay (CUDA error 700).
  if (refreshedCount > 0) {
    seg.exec.markArgsStale();
    viewEntry->fastRootValid = false;
  } else if (viewEntry->fastRootEligible && !hasMigrationBuffers &&
             planLifecycle_.isReplaying() && planLifecycle_.pointersStable() &&
             !seg.exec.needsArgRefresh()) {
    bool snapOk = true;
    for (size_t ri = 0; ri < viewEntry->rootExtSrcIndices.size(); ++ri) {
      const int srcIdx = viewEntry->rootExtSrcIndices[ri];
      NDArray* cur = resolveFast(srcIdx);
      const DataBuffer* db = cur != nullptr ? cur->dataBuffer() : nullptr;
      if (cur == nullptr || db == nullptr || !db->isValid()) {
        snapOk = false;
        break;
      }
      viewEntry->rootExtSnap[ri] = {srcIdx, cur, db, cur->shapeInfo(), cur->offset()};
    }
    if (snapOk) {
      for (size_t ei = 0; ei < viewEntry->extraSrcIndices.size(); ++ei) {
        const int srcIdx = viewEntry->extraSrcIndices[ei];
        NDArray* cur = resolveFast(srcIdx);
        const DataBuffer* db = cur != nullptr ? cur->dataBuffer() : nullptr;
        if (cur == nullptr || db == nullptr || !db->isValid()) {
          snapOk = false;
          break;
        }
        viewEntry->extraSnap[ei] = {
            cur, db, cur->shapeInfo(), cur->offset(),
            db->contentGeneration(), db->lastWriteTick()};
      }
    }
    if (snapOk) {
      viewEntry->lastVerifiedExecCount = executeCount_;
      viewEntry->lastVerifiedSegExecCount = seg.exec.executionCount;
      viewEntry->lastVerifiedGraphReplays = totalGraphReplays_;
      viewEntry->fastRootValid = true;
    } else {
      viewEntry->fastRootValid = false;
    }
  } else {
    viewEntry->fastRootValid = false;
  }

  return refreshedCount;
}

// ─── Frozen constant detection ──────────────────────────────────────────────
// After the warmup execution (executeCount_ just went from 0 to 1), identify
// Compute per-slot transitive variable dependency: a slot transitively depends
// on a variable ext input if it directly reads from one, or if any of its input
// slots transitively depend on one. Uses a single forward pass since slots are
// topologically ordered (downstream slots have higher indices).
//
// Called from NativePlanCompiler after externalInputIsVariable_ is populated,
// from deserialization, and from markExternalInputVariable() when the variable
// set changes at runtime.
void NativeDynamicShapePlan::computeSlotVariableDependency() {
  // Every builder (compiler, deserialization, markExternalInputVariable) passes
  // through here once the wiring is final; derive the in-place-written set with it.
  computeExternalInputsWrittenInPlace();
  slotDependsOnVariableExtInput_.assign(numSlots_, false);
  if (externalInputIsVariable_.empty()) return;

  // Build output-slot-index → step-index mapping for O(1) lookup.
  std::vector<int> outputSlotToStep(totalOutputSlots_, -1);
  for (int s = 0; s < numSlots_; s++) {
    auto& slot = slots_[s];
    for (int oi = 0; oi < slot.wiring.numOutputs; oi++) {
      int outIdx = slot.wiring.outputSlotIndices[oi];
      if (outIdx >= 0 && outIdx < totalOutputSlots_) {
        outputSlotToStep[outIdx] = s;
      }
    }
  }

  // Forward pass: slots are topologically ordered, so upstream deps are already computed.
  for (int s = 0; s < numSlots_; s++) {
    auto& slot = slots_[s];
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      int srcIdx = slot.wiring.inputSourceIndices[i];
      if (srcIdx < 0) {
        // Direct external input
        int extIdx = -(srcIdx + 1);
        if (extIdx < static_cast<int>(externalInputIsVariable_.size()) &&
            externalInputIsVariable_[extIdx]) {
          slotDependsOnVariableExtInput_[s] = true;
          break;
        }
      } else if (srcIdx < totalOutputSlots_) {
        // Input from another slot — propagate transitively via output-slot-to-step map.
        int producerStep = outputSlotToStep[srcIdx];
        if (producerStep >= 0 && slotDependsOnVariableExtInput_[producerStep]) {
          slotDependsOnVariableExtInput_[s] = true;
          break;
        }
      }
    }
  }
}

// External inputs whose storage some slot writes in place, from op metadata
// (OpDescriptor::mayWriteInput with the slot's wired input count), never
// from op names. A written operand reached through a view (OP_TRAIT_VIEW_PRODUCING
// producer) or through an op whose output aliases its in-place-written input 0
// (kv_scatter) resolves back to the external that owns the storage. A replayed
// graph that writes such an external must publish the device bytes (and, when
// the captured address drifted, write them back to the live buffer).
void NativeDynamicShapePlan::computeExternalInputsWrittenInPlace() {
  externalInputWrittenInPlace_.assign(numExternalInputs_ > 0 ? numExternalInputs_ : 0, false);
  externalInPlaceWriterSlots_.assign(numExternalInputs_ > 0 ? numExternalInputs_ : 0, std::vector<int>());
  externalStorageAccessorSlots_.assign(numExternalInputs_ > 0 ? numExternalInputs_ : 0, std::vector<int>());
  if (numExternalInputs_ <= 0 || numSlots_ <= 0 || slots_ == nullptr) return;

  std::vector<int> outputSlotToStep(totalOutputSlots_ > 0 ? totalOutputSlots_ : 0, -1);
  for (int s = 0; s < numSlots_; s++) {
    const auto& slot = slots_[s];
    for (int oi = 0; oi < slot.wiring.numOutputs; oi++) {
      const int outIdx = slot.wiring.outputSlotIndices[oi];
      if (outIdx >= 0 && outIdx < totalOutputSlots_) outputSlotToStep[outIdx] = s;
    }
  }

  // Resolves an input source to the external owning its storage, or -1.
  auto owningExternal = [&](int srcIdx) -> int {
    for (int hops = 0; hops <= numSlots_; hops++) {
      if (srcIdx < 0) {
        const int extIdx = -(srcIdx + 1);
        return extIdx < numExternalInputs_ ? extIdx : -1;
      }
      if (srcIdx >= totalOutputSlots_) return -1;
      const int producer = outputSlotToStep[srcIdx];
      if (producer < 0) return -1;
      const auto& p = slots_[producer];
      if (p.wiring.numInputs <= 0 || p.wiring.inputSourceIndices == nullptr) return -1;
      const bool viewOfInput0 = (p.opTraits() & sd::ops::OP_TRAIT_VIEW_PRODUCING) != 0;
      auto* producerDescriptor = p.ident.op != nullptr ? p.ident.op->getOpDescriptor() : nullptr;
      const bool aliasesInput0 =
          producerDescriptor != nullptr && producerDescriptor->writesInputInPlace(0, p.wiring.numInputs);
      if (!viewOfInput0 && !aliasesInput0) return -1;
      srcIdx = p.wiring.inputSourceIndices[0];
    }
    return -1;
  };

  int marked = 0;
  for (int s = 0; s < numSlots_; s++) {
    const auto& slot = slots_[s];
    if (slot.ident.op == nullptr || slot.wiring.inputSourceIndices == nullptr) continue;
    auto* descriptor = slot.ident.op->getOpDescriptor();
    if (descriptor == nullptr ||
        !descriptor->mayWriteAnyInput(slot.wiring.numInputs, slot.args.iArgs, slot.args.numIArgs))
      continue;
    for (int j = 0; j < slot.wiring.numInputs; j++) {
      if (!descriptor->mayWriteInput(j, slot.wiring.numInputs, slot.args.iArgs, slot.args.numIArgs)) continue;
      const int extIdx = owningExternal(slot.wiring.inputSourceIndices[j]);
      if (extIdx < 0) continue;
      auto& writers = externalInPlaceWriterSlots_[extIdx];
      if (writers.empty() || writers.back() != s) writers.push_back(s);
      if (externalInputWrittenInPlace_[extIdx]) continue;
      externalInputWrittenInPlace_[extIdx] = true;
      marked++;
    }
  }
  // Every slot that touches an in-place-written external's storage (any input
  // resolving to it). A drifted external's captured-copy writes are published
  // before such a slot runs eagerly against the live buffer.
  int accessors = 0;
  if (marked > 0) {
    for (int s = 0; s < numSlots_; s++) {
      const auto& slot = slots_[s];
      if (slot.wiring.inputSourceIndices == nullptr) continue;
      for (int j = 0; j < slot.wiring.numInputs; j++) {
        const int extIdx = owningExternal(slot.wiring.inputSourceIndices[j]);
        if (extIdx < 0 || !externalInputWrittenInPlace_[extIdx]) continue;
        auto& slotsOfExt = externalStorageAccessorSlots_[extIdx];
        if (slotsOfExt.empty() || slotsOfExt.back() != s) {
          slotsOfExt.push_back(s);
          accessors++;
        }
      }
    }
  }
  DSP_DIAG(EXECUTE, "IN_PLACE_WRITTEN_EXTERNALS: %d of %d externals written in place by slot metadata "
           "(%d storage accessor slots)",
           marked, numExternalInputs_, accessors);
}

// slots whose output never changes between decode steps. These slots are
// skipped entirely during subsequent executions (including graph capture),
// removing their kernels, memsets, and memcpys from the captured graph.

void NativeDynamicShapePlan::detectFrozenConstants() {
  // Allow re-detection at any executeCount_ >= 1 (not just == 1).
  // markExternalInputVariable() clears frozenConstantDetectionDone_ when a new
  // variable is registered (e.g. KV cache inputs from autoregressive_decode).
  // With the old executeCount_ != 1 guard, re-detection was blocked after
  // executeCount_ incremented past 1, leaving K/V-preprocessing slots (e.g.
  // RoPE on K, layer-norm on K) incorrectly sealed as FROZEN_CONSTANT.
  // On Triton composite replay, frozen-constant slots are skipped — so the
  // attention island read stale warmup-time K/V outputs and produced wrong
  // tokens starting at the first captured replay (decode step 2 / test step 4).
  // Fix: allow re-detection whenever the done flag was explicitly cleared by
  // markExternalInputVariable(), as long as at least one warmup execution has
  // run (executeCount_ >= 1 guarantees slot outputs are populated).
  if (planLifecycle_.isSlotBySlot() || executeCount_ < 1 || frozenConstantDetectionDone_) return;
  frozenConstantDetectionDone_ = true;

  std::vector<uint8_t> prevFrozenState(static_cast<size_t>(std::max(0, numSlots_)), 0);
  if (slots_ != nullptr) {
    for (int s = 0; s < numSlots_; s++) {
      prevFrozenState[static_cast<size_t>(s)] =
          static_cast<uint8_t>((slots_[s].frozenConstantSlot() ? 1u : 0u) |
                               (slots_[s].deadFrozenIntermediate ? 2u : 0u));
    }
  }
  bool unmaterializedSkipped = false;

  // dspFrozenConstantFolding() is read once per detection pass. Off, no slot is classified
  // FROZEN_CONSTANT: every segment keeps dispatching on every call, and a slot an earlier pass
  // sealed is unsealed by this pass's classification loop. The in-place protection pass at the end
  // of this function does not depend on freezing and runs either way.
  const bool foldingEnabled = Environment::getInstance().dspFrozenConstantFolding();

  // Ops whose output depends ONLY on input shapes, not input values.
  // When shapes are frozen, these produce identical output every step.
  // Classification now comes from OpDescriptor traits (OP_TRAIT_SHAPE_ONLY_OUTPUT).

  std::vector<bool> dependsOnExternal(totalOutputSlots_, false);
  std::vector<bool> isValueIndependentSlot(numSlots_, false);

  // Tracks a DIFFERENT property than dependsOnExternal: dependsOnExternal
  // tracks whether an output's VALUES can change across steps.
  // dynOutputSizeTainted tracks whether an output's SHAPE itself is
  // runtime-data-dependent because the slot IS, or is transitively
  // downstream of, a dynamic-output-size producer (e.g.
  // non_max_suppression's kept-box count). A SHAPE_ONLY_OUTPUT consumer
  // (e.g. size()) is safe to freeze when its input's shape is frozen even if
  // the input's VALUES are externally variable, but it is NOT safe to freeze
  // when its input's shape comes from such a producer, because that
  // producer's output shape genuinely differs every step.
  //
  // Computed once via computeDynamicOutputSizeTaintedSlots()
  // (DspAnalysisUtils.h) and shared with buildSegments()'s capture-range
  // exclusion, rather than duplicating the propagation here. Deliberately
  // seeded ONLY from hasDynamicOutputSize() — NOT the broader
  // requiresLiveHostExecution() (which also covers OP_TRAIT_HOST_READBACK /
  // OP_TRAIT_NATIVE_HOST_LOOP ops like ggml_dequantize, whose output SHAPE is
  // static even though the op reads device data on the host; seeding on
  // those would incorrectly keep constant-weight dequantize slots live
  // forever instead of letting them freeze into capture glue).
  const std::vector<bool> dynOutputSizeTainted =
      dsp::computeDynamicOutputSizeTaintedSlots(slots_, numSlots_, totalOutputSlots_);

  // Step 1: Identify output slots NOT produced by any op in the plan.
  // These are "Java-managed" slots — populated externally by Java before each
  // execution (constants, variables, placeholders). Any op reading from such a
  // slot must be treated as external-dependent because Java may change the data.
  //
  // This fixes the KV cache bug: static KV buffers are associated as variables
  // (srcIdx >= 0, SOURCE_VARIABLE) and mapped to output slots that no plan op
  // writes to. Without this, KV concat ops appeared to have only internal inputs
  // and were incorrectly frozen, leaving the KV cache unupdated.
  std::vector<int> outputProducerSlot(static_cast<size_t>(totalOutputSlots_), -1);
  for (int s = 0; s < numSlots_; s++) {
    auto& sl = slots_[s];
    for (int o = 0; o < sl.wiring.numOutputs; o++) {
      int si = sl.wiring.outputSlotIndices[o];
      if (si >= 0 && si < totalOutputSlots_) {
        outputProducerSlot[static_cast<size_t>(si)] = s;
      }
    }
  }

  // Mark all Java-managed (non-op-produced) output slots as external-dependent.
  // Constants with SOURCE_CONSTANT are truly immutable, but output slot indices
  // are not external input indices: recurrent state buffers such as KV/GDN/conv
  // state can be wired as positive SOURCE_VARIABLE slot references that no plan
  // op writes. If these slots are treated as constants, downstream update ops are
  // frozen and generation reuses stale state after the freeze transition.
  for (int si = 0; si < totalOutputSlots_; si++) {
    if (outputProducerSlot[static_cast<size_t>(si)] < 0) {
      dependsOnExternal[si] = true;
    }
  }

  // Precompute once whether externalInputIsVariable_ has any true entry so the
  // per-slot/per-input loop below does not rescan the entire vector O(slots * ext).
  bool hasAnyVariableExternal = false;
  for (bool v : externalInputIsVariable_) {
    if (v) {
      hasAnyVariableExternal = true;
      break;
    }
  }
  bool warnedNoVariableExternal = false;

  // Propagate runtime dependency through the graph (topological order).
  // Tensor-external dependencies and implicit mutable execution state both make
  // an output live. Value-independent shape ops remain constant when shapes freeze.
  int shapeOnlyCount = 0;
  for (int s = 0; s < numSlots_; s++) {
    auto& sl = slots_[s];

    const auto* descriptor = sl.ident.op != nullptr ? sl.ident.op->getOpDescriptor() : nullptr;

    // The slot trait, not the descriptor's: an argument-gated random op
    // (OpDescriptor::setRandomStateArgumentGate) is stateful only for the
    // argument values that draw (NativeSlot::resolveArgumentGatedRandomState).
    // Only OP_TRAIT_STATEFUL belongs here. requiresLiveHostExecution() must
    // NOT be folded in: it is true for every OP_TRAIT_HOST_READBACK op
    // (e.g. ggml_dequantize — see llm_ops.cpp DECLARE_TYPES comment,
    // "Constant-weight dequantize slots freeze and stay capture glue"), and
    // at this point in the pass frozenConstantSlot() is still false for
    // everything, so requiresLiveHostExecution() would be true for those ops
    // too — unconditionally marking them dependsOnExternal and permanently
    // preventing GGUF constant-weight dequantize slots from ever freezing
    // into capture glue. Dynamic-output-size producers (NMS, single-arg
    // Where, Unique, NonZero) are excluded from freezing separately below via
    // dynOutputSizeTainted, which is seeded only from hasDynamicOutputSize()
    // — never from the broader requiresLiveHostExecution().
    // An op that writes an input in place (OpDescriptor::mayWriteAnyInput: KV
    // caches, a committed recurrent state) updates state its next call reads,
    // so its outputs are live for the same reason.
    if (descriptor != nullptr &&
        (sl.hasOpTrait(sd::ops::OP_TRAIT_STATEFUL) ||
         descriptor->mayWriteAnyInput(sl.wiring.numInputs, sl.args.iArgs, sl.args.numIArgs))) {
      for (int o = 0; o < sl.wiring.numOutputs; o++) {
        int si = sl.wiring.outputSlotIndices[o];
        if (si >= 0 && si < totalOutputSlots_) {
          dependsOnExternal[si] = true;
        }
      }
      continue;
    }

    // SHAPE_ONLY_OUTPUT describes the result's role, not value independence:
    // metadata ops may read changing integer control values at fixed shapes.
    // Only proven value-independent shape outputs take the fast path, and only
    // when this slot is not itself tainted by a dynamic-output-size
    // producer (dynOutputSizeTainted, precomputed above) — otherwise this
    // op's own output shape is just as unstable (e.g. size() downstream of
    // non_max_suppression) and it must fall through to the normal
    // anyInputDependsOnExternal propagation below so it is never frozen.
    if (sl.isValueIndependentShapeOutput()) {
      if (!dynOutputSizeTainted[s] && !sl.flags.isDynamicShape) {
        isValueIndependentSlot[s] = true;
        shapeOnlyCount++;
        continue;
      }
      DSP_DIAG(SHAPE,
          "SHAPE_ONLY_OUTPUT_UNSTABLE_INPUT: slot %d (%s) reads shape from a "
          "runtime-data-dependent producer — skipping shape-only freeze "
          "fast path, falling through to normal dependency propagation",
          s, sl.ident.opName.c_str());
      // fall through to normal anyInputDependsOnExternal propagation below
    }

    bool anyInputDependsOnExternal = false;
    for (int i = 0; i < sl.wiring.numInputs; i++) {
      int srcIdx = sl.wiring.inputSourceIndices[i];
      if (srcIdx < 0) {
        // External input: only propagate dependency if it's a VARIABLE external
        // input (changes per step). Constants are immutable — reading from a
        // constant does NOT make this op's output externally-dependent. An
        // external some slot writes in place (computeExternalInputsWrittenInPlace)
        // is not immutable whatever its source kind.
        int extIdx = -(srcIdx + 1);
        if ((extIdx < (int)externalInputIsVariable_.size() && externalInputIsVariable_[extIdx]) ||
            (extIdx < (int)externalInputWrittenInPlace_.size() && externalInputWrittenInPlace_[extIdx])) {
          anyInputDependsOnExternal = true;
          break;
        }
        // If externalInputIsVariable_ is not yet populated (first execute before
        // markExternalInputVariable calls), fall back to conservative behavior.
        if (externalInputIsVariable_.empty()) {
          anyInputDependsOnExternal = true;
          break;
        }
        // Safety check: if externalInputIsVariable_ is non-empty but has ZERO true
        // entries, markExternalInputVariable() has not been called for any decode-step
        // inputs (input_ids, position_ids, attention_mask, etc.). This happens when
        // the Java side populates the vector but forgets to call markExternalInputVariable
        // before detectFrozenConstants() runs. Without this guard, every external-input
        // slot is treated as a constant and ALL 2419 slots get sealed as FROZEN_CONSTANT,
        // causing CUDA graph capture to see 0 nodes.
        if (!hasAnyVariableExternal) {
          if (!warnedNoVariableExternal) {
            warnedNoVariableExternal = true;
            sd_debug("DSP WARN: detectFrozenConstants: externalInputIsVariable_ has %d entries but NONE are true. "
                      "markExternalInputVariable() likely not called for decode inputs. "
                      "Falling back to conservative (all externals variable) to prevent incorrect freezing.\n",
                      (int)externalInputIsVariable_.size());
          }
          anyInputDependsOnExternal = true;
          break;
        }
        continue;
      }
      if (srcIdx >= 0 && srcIdx < totalOutputSlots_ && dependsOnExternal[srcIdx]) {
        anyInputDependsOnExternal = true;
        break;
      }
    }
    if (anyInputDependsOnExternal) {
      for (int o = 0; o < sl.wiring.numOutputs; o++) {
        int si = sl.wiring.outputSlotIndices[o];
        if (si >= 0 && si < totalOutputSlots_) {
          dependsOnExternal[si] = true;
        }
      }
    }
  }

  // Constant VALUES do not imply persistent STORAGE. Lifetime coloring/reuse
  // can assign distinct constant producers the same DataBuffer. At the end of
  // warmup it holds only the last producer's value; freezing every producer
  // would make earlier consumers read that value on replay (e.g. layer QKV casts).
  // Count materializing outputs, not metadata-only views of an input buffer.
  std::unordered_map<sd::DataBuffer*, int> firstWriter;
  firstWriter.reserve(static_cast<size_t>(totalOutputSlots_));
  std::unordered_set<sd::DataBuffer*> reusedBuffers;
  for (int s = 0; s < numSlots_; s++) {
    const auto& sl = slots_[s];
    for (int o = 0; o < sl.wiring.numOutputs; o++) {
      int si = sl.wiring.outputSlotIndices[o];
      if (si < 0 || si >= totalOutputSlots_) continue;
      NDArray* arr = outputSlots_[si];
      if (arr == nullptr || arr->dataBuffer() == nullptr) continue;
      auto* db = arr->dataBuffer();
      if (colorMap_.isApplied() && si < colorMap_.totalSlots()) {
        int color = colorMap_.colorOf(si);
        if (color >= 0 && colorMap_.colorMemberCount(color) > 1) reusedBuffers.insert(db);
      }
      bool inputView = false;
      if (!sl.isInPlaceFused()) {
        for (int i = 0; i < sl.wiring.numInputs; i++) {
          int src = sl.wiring.inputSourceIndices[i];
          if (src >= 0 && src < totalOutputSlots_ && outputSlots_[src] != nullptr &&
              outputSlots_[src]->dataBuffer() == db) {
            inputView = true;
            break;
          }
          if (src < 0) {
            int extIdx = -(src + 1);
            if (extIdx >= 0 && extIdx < static_cast<int>(lastExternalInputsCopy_.size()) &&
                lastExternalInputsCopy_[extIdx] != nullptr &&
                lastExternalInputsCopy_[extIdx]->dataBuffer() == db) {
              inputView = true;
              break;
            }
          }
        }
      }
      if (inputView) continue;
      auto inserted = firstWriter.emplace(db, si);
      if (!inserted.second && inserted.first->second != si) reusedBuffers.insert(db);
    }
  }
  // Keep storage eligibility separate from semantic variable dependencies.
  // Propagate through consumers too: a view of a recycled constant cannot retain
  // its value merely because the logical input is constant. No allocation/copy
  // here can recover the earlier values already overwritten during warmup.
  std::vector<bool> transientStorage(totalOutputSlots_, false);
  for (int si = 0; si < totalOutputSlots_; si++) {
    NDArray* arr = outputSlots_[si];
    transientStorage[si] = arr != nullptr && reusedBuffers.count(arr->dataBuffer()) != 0;
  }
  for (int s = 0; s < numSlots_; s++) {
    const auto& sl = slots_[s];
    bool transient = false;
    for (int o = 0; o < sl.wiring.numOutputs; o++) {
      int si = sl.wiring.outputSlotIndices[o];
      if (si >= 0 && si < totalOutputSlots_ && transientStorage[si]) transient = true;
    }
    // Value-independent shape ops (shape_of / size_at / rank) read only input
    // shape metadata, never input buffer bytes, so a recycled/colored input
    // buffer does not make their own dedicated output buffer transient.
    if (!isValueIndependentSlot[s]) {
      for (int i = 0; i < sl.wiring.numInputs; i++) {
        int src = sl.wiring.inputSourceIndices[i];
        if (src >= 0 && src < totalOutputSlots_ && transientStorage[src]) transient = true;
      }
    }
    if (!transient) continue;
    for (int o = 0; o < sl.wiring.numOutputs; o++) {
      int si = sl.wiring.outputSlotIndices[o];
      if (si >= 0 && si < totalOutputSlots_) transientStorage[si] = true;
    }
    DSP_DIAG(SHAPE, "FREEZE_SKIP_TRANSIENT_STORAGE: slot %d (%s)", s, sl.ident.opName.c_str());
  }

  // ── Slot classification ───────────────────────────────────────────────────
  //
  // Both value invariance and retained-storage safety are required. The safety
  // passes below can further unfreeze aliases and value-dependent shape inputs.
  //
  // Classification:
  //
  //   FROZEN_CONSTANT — dependsOnExternal is false for ALL of this slot's output
  //     indices AND the op is not dynamicShape. This means every transitive input
  //     is structurally stable: external constants, weights, shape-only ops, or
  //     other frozen constants. The dependsOnExternal propagation (above) already
  //     handled data-dependent ops correctly — if a concat reads a variable
  //     external (KV cache), dependsOnExternal propagates through it. If all its
  //     inputs are frozen constants, dependsOnExternal stays false and the concat
  //     IS safe to freeze (its inputs never change, so neither does its output).
  //
  //     Buffer invariants:
  //       - Populated once during warmup, read-only thereafter
  //       - In-place writes to this buffer are BANNED (enforced below)
  //       - Buffer must remain allocated for plan lifetime
  //
  //   LIVE — anything not frozen. Must execute every step.
  //     Buffer invariants:
  //       - May be overwritten each step
  //       - Sync per needsSync() policy
  //

  int frozenConstCount = 0;
  int valueIndepCount = 0;
  std::vector<uint8_t> frozenOutputMask(static_cast<size_t>(totalOutputSlots_), 0);

  // Fused elementwise chain warmup (FUSED_CHAIN_DISPATCH) writes ONLY the final
  // tail slot's output buffer and bypasses every intermediate chain member's own
  // outputSlot (including the head). A bypassed member's outputSlot holds stale
  // or zero-initialized bytes, never its mathematical result, so it must NEVER
  // be sealed as a frozen constant for backends (e.g. VulkanGraphBackend) to
  // elide while executing a non-frozen downstream tail.
  std::vector<bool> fusedChainBypassed(static_cast<size_t>(numSlots_), false);
  for (int s = 0; s < numSlots_; s++) {
    const auto& head = slots_[s];
    if (!head.fusedChain.isFusedChainHead || head.fusedChain.fusedChainLength <= 1) continue;
    for (int ci = 0; ci < head.fusedChain.fusedChainLength - 1; ++ci) {
      const int member = head.fusedChain.fusedChainSlots[ci];
      if (member >= 0 && member < numSlots_) {
        fusedChainBypassed[static_cast<size_t>(member)] = true;
      }
    }
  }

  for (int s = 0; s < numSlots_; s++) {
    auto& sl = slots_[s];

    // Preserve dead internal pure-constant slots seeded from a sibling shape plan:
    // their intermediate outputs were intentionally never materialized on this plan
    // because no non-pure-constant op reads them.
    {
      bool seededDead = false;
      if (foldingEnabled && isPlanSeededPureConstantSlot(this, s, &seededDead) && seededDead) {
        sl.slotPhase.seal(true);
        sl.deadFrozenIntermediate = true;
        frozenConstCount++;
        continue;
      }
    }

    // Check: do all output slot fingerprints prove stability?
    // dependsOnExternal[si] == true means a variable external is in the
    // transitive input chain (propagated topologically above). With folding
    // off no output is constant.
    bool allOutputsConstant = foldingEnabled && !fusedChainBypassed[static_cast<size_t>(s)];
    for (int o = 0; o < sl.wiring.numOutputs; o++) {
      int si = sl.wiring.outputSlotIndices[o];
      if (si >= 0 && si < totalOutputSlots_ &&
          (dependsOnExternal[si] || transientStorage[si])) {
        allOutputsConstant = false;
        break;
      }
    }

    if ((!allOutputsConstant || sl.flags.isDynamicShape || dynOutputSizeTainted[s]) &&
        sl.frozenConstantSlot()) {
      sl.slotPhase.unseal();
      sl.frozenOutputPtrs.clear();
      sl.deadFrozenIntermediate = false;
    }
    if (allOutputsConstant && !sl.flags.isDynamicShape && !dynOutputSizeTainted[s]) {
      // ── Pre-freeze validation ─────────────────────────────────────────
      // Every output slot MUST have a populated, valid buffer. Freezing a slot
      // with null/closed outputs means executeSlot will skip it and downstream
      // ops read garbage. Throw immediately — this is a lifecycle bug, not a
      // recoverable condition.
      bool outputsValid = true;
      for (int o = 0; o < sl.wiring.numOutputs; o++) {
        int si = sl.wiring.outputSlotIndices[o];
        if (si < 0 || si >= totalOutputSlots_) continue;
        NDArray* arr = outputSlots_[si];
        if (arr == nullptr) {
          DSP_DIAG(SHAPE,
              "FREEZE_SKIP_NULL_OUTPUT: slot %d (%s) output[%d] (outputSlot=%d) is null at "
              "freeze time (executeCount=%d). Slot will remain LIVE and re-execute each step.",
              s, sl.ident.opName.c_str(), o, si, executeCount_);
          outputsValid = false;
          break;
        }
        auto* db = arr->dataBuffer();
        const bool unmaterializedPlaceholder =
            db != nullptr && !db->isClosed() && !arr->isEmpty() &&
            db->primary() == nullptr && db->special() == nullptr;
        if (db == nullptr || db->isClosed() || unmaterializedPlaceholder) {
          DSP_DIAG(SHAPE,
              "FREEZE_SKIP_INVALID_BUFFER: slot %d (%s) output[%d] (outputSlot=%d) has %s "
              "DataBuffer at freeze time (executeCount=%d). Slot will remain LIVE and "
              "re-execute each step.",
              s, sl.ident.opName.c_str(), o, si,
              db == nullptr ? "null" : (db->isClosed() ? "closed" : "unmaterialized"),
              executeCount_);
          if (unmaterializedPlaceholder) {
            unmaterializedSkipped = true;
          }
          outputsValid = false;
          break;
        }
      }
      if (!outputsValid) continue;  // Skip freeze — slot stays LIVE

      sl.slotPhase.seal(true);
      frozenConstCount++;
      if (isValueIndependentSlot[s]) valueIndepCount++;

      // ── Snapshot primary buffer pointers at freeze time ────────────────
      // Stored in frozenOutputPtrs (one entry per output ordinal). On subsequent
      // executions, if a buffer's primary pointer changes (reallocation), the
      // frozen skip falls through to re-execute rather than returning stale data.
      // This handles ops like rank/size whose output buffer may be reallocated
      // between the warmup execution and later decode steps.
      sl.frozenOutputPtrs.resize(sl.wiring.numOutputs, nullptr);
      for (int o = 0; o < sl.wiring.numOutputs; o++) {
        int si = sl.wiring.outputSlotIndices[o];
        if (si >= 0 && si < totalOutputSlots_) {
          frozenOutputMask[static_cast<size_t>(si)] = 1;
          NDArray* arr = outputSlots_[si];
          if (arr != nullptr && arr->dataBuffer() != nullptr) {
            sl.frozenOutputPtrs[o] = arr->dataBuffer()->primary();
          }
        }
      }
    }
    // else: LIVE — slot state stays default (not sealed, not frozen)
  }

  // ── View-alias unfreezing ──────────────────────────────────────────────
  //
  // View ops (reshape, permute, expand_dims) share their input's DataBuffer.
  // If a frozen slot's output buffer is the SAME DataBuffer as a non-frozen
  // slot's output, the frozen skip becomes unsafe: the non-frozen slot writes
  // to the shared buffer every step, but the frozen slot never re-executes
  // to pick up the new data. This commonly happens with attention mask view
  // chains — the mask is variable (updated per step) but a reshape wrapping
  // it appears constant from the dependency graph (its shape inputs are fixed).
  //
  // Unfreeze any frozen slot whose DataBuffer is shared with a live slot.
  int viewAliasUnfrozen = 0;
  {
    // Collect DataBuffers from all non-frozen output slots
    std::unordered_set<void*> liveBuffers;
    liveBuffers.reserve(static_cast<size_t>(totalOutputSlots_));
    for (int si = 0; si < totalOutputSlots_; si++) {
      if (frozenOutputMask[static_cast<size_t>(si)] != 0) continue;
      NDArray* arr = outputSlots_[si];
      if (arr != nullptr && arr->dataBuffer() != nullptr) {
        liveBuffers.insert(static_cast<void*>(arr->dataBuffer()));
      }
    }

    // Check frozen slots for shared buffers with live slots
    for (int s = 0; s < numSlots_; s++) {
      auto& sl = slots_[s];
      if (!sl.frozenConstantSlot()) continue;

      bool sharedWithLive = false;
      for (int o = 0; o < sl.wiring.numOutputs; o++) {
        int si = sl.wiring.outputSlotIndices[o];
        if (si < 0 || si >= totalOutputSlots_) continue;
        NDArray* arr = outputSlots_[si];
        if (arr != nullptr && arr->dataBuffer() != nullptr &&
            liveBuffers.count(static_cast<void*>(arr->dataBuffer()))) {
          sharedWithLive = true;
          break;
        }
      }

      if (sharedWithLive) {
        sl.slotPhase.unseal();
        sl.frozenOutputPtrs.clear();  // No longer frozen — clear stale snapshot
        frozenConstCount--;
        viewAliasUnfrozen++;
        for (int o = 0; o < sl.wiring.numOutputs; o++) {
          int si = sl.wiring.outputSlotIndices[o];
          if (si >= 0 && si < totalOutputSlots_) {
            frozenOutputMask[static_cast<size_t>(si)] = 0;
          }
        }
        DSP_DIAG(SHAPE,
            "VIEW_ALIAS_UNFREEZE: slot %d (%s) shares DataBuffer with live slot — unfrozen",
            s, sl.ident.opName.c_str());
      }
    }
  }

  // ── Value-dep upstream unfreezing ──────────────────────────────────────
  //
  // Ops with outputShapeDependsOnInputValues read shape data from their
  // inputs (e.g. reshape_no_copy reads a shape tensor). If the shape tensor
  // comes from a frozen slot, and that frozen slot's cached output carries
  // stale or UNKNOWN dtype, the downstream op's calculateOutputShape will
  // produce wrong shapes or trigger KERNEL_FAILURE. Unfreeze frozen slots
  // that feed value-dep ops.
  int valueDepUnfrozen = 0;
  for (int s = 0; s < numSlots_; s++) {
    auto& sl = slots_[s];
    if (!sl.flags.outputShapeDependsOnInputValues) continue;

    for (int i = 0; i < sl.wiring.numInputs; i++) {
      int srcIdx = sl.wiring.inputSourceIndices[i];
      if (srcIdx < 0 || srcIdx >= totalOutputSlots_) continue;
      if (frozenOutputMask[static_cast<size_t>(srcIdx)] == 0) continue;

      // Only unfreeze when the cached shape-tensor output is missing, closed,
      // untyped, or not yet host-actual. A valid, typed, host-actual frozen
      // shape tensor (e.g. shape_of -> gather -> stack feeding reshape_no_copy)
      // retains its exact constant values across every frozen replay step.
      NDArray* srcArr = outputSlots_[srcIdx];
      if (srcArr != nullptr && srcArr->hasValidShapeInfo() &&
          srcArr->dataType() != DataType::UNKNOWN &&
          srcArr->dataBuffer() != nullptr && !srcArr->dataBuffer()->isClosed()) {
        if (!srcArr->isActualOnHostSide() && srcArr->isActualOnDeviceSide() &&
            srcArr->lengthOf() <= (LongType{1} << 16)) {
          srcArr->syncToHost();
        }
        if (srcArr->dataBuffer()->primary() != nullptr &&
            srcArr->isActualOnHostSide()) {
          continue;
        }
      }

      // Unfreeze the producing slot directly in O(1) via outputProducerSlot.
      const int ps = outputProducerSlot[static_cast<size_t>(srcIdx)];
      if (ps >= 0 && ps < numSlots_ && slots_[ps].frozenConstantSlot()) {
        auto& psl = slots_[ps];
        psl.slotPhase.unseal();
        psl.frozenOutputPtrs.clear();  // No longer frozen — clear stale snapshot
        frozenConstCount--;
        valueDepUnfrozen++;
        for (int o2 = 0; o2 < psl.wiring.numOutputs; o2++) {
          int si2 = psl.wiring.outputSlotIndices[o2];
          if (si2 >= 0 && si2 < totalOutputSlots_) {
            frozenOutputMask[static_cast<size_t>(si2)] = 0;
          }
        }
        DSP_DIAG(SHAPE,
            "VALUE_DEP_UNFREEZE: slot %d (%s) feeds value-dep slot %d (%s) — unfrozen",
            ps, psl.ident.opName.c_str(), s, sl.ident.opName.c_str());
      }
    }
  }

  // ── In-place protection (single pass) ────────────────────────────────────
  //
  // In-place fusion writes the op's output directly into its input buffer.
  // This MUST be disabled when the input buffer is protected:
  //
  //   1. Frozen constant buffer — must remain stable for frozen skip
  //   2. Value-dep op input — shape data must survive until the op reads it
  //   3. Multi-consumer buffer — other consumers haven't read it yet
  //
  // These three checks are computed inline. No separate "protected slots" set
  // needed — each check directly inspects the source slot's state.

  // Pre-compute: consumer count per output slot and value-dep input mask
  std::vector<int> slotConsumerCount(totalOutputSlots_, 0);
  std::vector<uint8_t> valueDepInputMask(static_cast<size_t>(totalOutputSlots_), 0);
  for (int s = 0; s < numSlots_; s++) {
    auto& sl = slots_[s];
    for (int i = 0; i < sl.wiring.numInputs; i++) {
      int srcIdx = sl.wiring.inputSourceIndices[i];
      if (srcIdx >= 0 && srcIdx < totalOutputSlots_) {
        slotConsumerCount[srcIdx]++;
        if (sl.flags.outputShapeDependsOnInputValues) {
          valueDepInputMask[static_cast<size_t>(srcIdx)] = 1;
        }
      }
    }
  }

  // Build requested output mask — in-place fusion must not overwrite a slot
  // whose value the caller explicitly asked for (e.g. sd.outputAll()).
  std::vector<uint8_t> requestedOutputMask(static_cast<size_t>(totalOutputSlots_), 0);
  if (requestedOutputSlotIndices_ != nullptr) {
    for (int i = 0; i < numRequestedOutputs_; i++) {
      int si = requestedOutputSlotIndices_[i];
      if (si >= 0 && si < totalOutputSlots_) {
        requestedOutputMask[static_cast<size_t>(si)] = 1;
      }
    }
  }

  int disabledInPlace = 0;
  for (int s = 0; s < numSlots_; s++) {
    auto& sl = slots_[s];
    int srcSlot = sl.inPlaceSourceSlot();
    if (srcSlot < 0 || srcSlot >= totalOutputSlots_) continue;

    bool mustDisable =
        frozenOutputMask[static_cast<size_t>(srcSlot)] != 0 ||   // frozen buffer: read-only
        valueDepInputMask[static_cast<size_t>(srcSlot)] != 0 ||  // value-dep input: must survive
        slotConsumerCount[srcSlot] > 1 ||                        // multi-consumer: others need it
        requestedOutputMask[static_cast<size_t>(srcSlot)] != 0;  // user-requested output: must preserve

    if (mustDisable) {
      sl.disableInPlaceFusion();
      disabledInPlace++;
    }
  }

  // ── Dead frozen-constant intermediate release ────────────────────────────
  // Multi-step constant chains (e.g., block-wise FP8 weight dequantization:
  // cast -> reshape -> mul -> reshape -> cast) seal every intermediate step as
  // frozenConstantSlot(). Intermediates consumed ONLY by other sealed
  // frozenConstantSlots are never read again during frozen replay, yet their
  // GPU/host buffers would otherwise stay pinned for the lifetime of the plan.
  // Release plan-owned, non-aliased, >= 1 MiB dead constant intermediates now.
  int deadFrozenReleased = 0;
  size_t deadFrozenBytesReleased = 0;
  if (frozenConstCount > 0 && slots_ != nullptr && outputSlots_ != nullptr) {
    // Identify every output slot consumed by any LIVE (non-frozen) slot.
    std::vector<bool> consumedByLive(static_cast<size_t>(totalOutputSlots_), false);
    for (int s = 0; s < numSlots_; s++) {
      if (slots_[s].frozenConstantSlot()) continue;
      for (int i = 0; i < slots_[s].wiring.numInputs; i++) {
        int src = slots_[s].wiring.inputSourceIndices[i];
        if (src >= 0 && src < totalOutputSlots_) {
          consumedByLive[static_cast<size_t>(src)] = true;
        }
      }
    }

    // Count how many distinct output slots / externals reference each DataBuffer
    // so we never delete storage aliased by a view, live slot, or external input.
    std::unordered_map<DataBuffer*, int> dbRefCount;
    dbRefCount.reserve(static_cast<size_t>(totalOutputSlots_) + lastExternalInputsCopy_.size());
    for (int si = 0; si < totalOutputSlots_; si++) {
      NDArray* arr = outputSlots_[si];
      if (arr != nullptr && arr->dataBuffer() != nullptr) {
        dbRefCount[arr->dataBuffer()]++;
      }
    }
    for (NDArray* ext : lastExternalInputsCopy_) {
      if (ext != nullptr && ext->dataBuffer() != nullptr) {
        dbRefCount[ext->dataBuffer()]++;
      }
    }

    constexpr size_t kMinReleaseBytes = 1u << 20;  // 1 MiB threshold; keep tiny shape/metadata constants
    for (int s = 0; s < numSlots_; s++) {
      auto& sl = slots_[s];
      if (!sl.frozenConstantSlot() || sl.wiring.numOutputs <= 0) continue;

      bool allOutputsDeadAndReleasable = true;
      for (int o = 0; o < sl.wiring.numOutputs; o++) {
        int si = sl.wiring.outputSlotIndices[o];
        if (si < 0 || si >= totalOutputSlots_) {
          allOutputsDeadAndReleasable = false;
          break;
        }
        if (consumedByLive[static_cast<size_t>(si)] ||
            requestedOutputMask[static_cast<size_t>(si)] != 0 ||
            valueDepInputMask[static_cast<size_t>(si)] != 0 ||
            slotConsumerCount[si] <= 0) {
          allOutputsDeadAndReleasable = false;
          break;
        }
        NDArray* arr = outputSlots_[si];
        if (arr == nullptr || arr->isView() || arr->isEmpty() ||
            planOwnedArrays_.count(arr) == 0) {
          allOutputsDeadAndReleasable = false;
          break;
        }
        DataBuffer* db = arr->dataBuffer();
        if (db == nullptr || db->isClosed() ||
            db->getLenInBytes() < kMinReleaseBytes ||
            protectedWeightBuffers_.count(db) > 0 ||
            dbRefCount[db] > 1 ||
            (colorMap_.isApplied() && si < colorMap_.totalSlots() && colorMap_.colorOf(si) >= 0)) {
          allOutputsDeadAndReleasable = false;
          break;
        }
      }
      if (!allOutputsDeadAndReleasable) continue;

      for (int o = 0; o < sl.wiring.numOutputs; o++) {
        int si = sl.wiring.outputSlotIndices[o];
        NDArray* arr = outputSlots_[si];
        if (arr != nullptr) {
          DataBuffer* db = arr->dataBuffer();
          if (db != nullptr) {
            deadFrozenBytesReleased += db->getLenInBytes();
            dbRefCount[db]--;
          }
          if (slotOwnership_ != nullptr && si >= 0 && si < totalOutputSlots_) {
            slotOwnership_[si].reset();
          }
          planOwnedArrays_.erase(arr);
          delete arr;
          outputSlots_[si] = nullptr;
        }
      }
      sl.frozenOutputPtrs.clear();
      sl.deadFrozenIntermediate = true;
      deadFrozenReleased++;
    }
    if (deadFrozenReleased > 0) {
      DSP_DIAG(MEMORY, "DEAD_FROZEN_CONST_RELEASED: %d slots, %.2f MB reclaimed",
               deadFrozenReleased, deadFrozenBytesReleased / (1024.0 * 1024.0));
    }
  }

  // Register surviving sealed frozen-constant output buffers so downstream
  // weight caches (oneDNN conv/LSTM/matmul) can treat them as immutable without
  // re-hashing tens of MB of derived constant weights (WeightNorm, ONNX LSTM)
  // on every replay. Unregistered on any invalidation, demotion, or teardown.
  {
    std::vector<std::pair<const sd::DataBuffer*, uint64_t>> sealedBuffers;
    if (frozenConstCount > 0 && slots_ != nullptr && outputSlots_ != nullptr) {
      for (int s = 0; s < numSlots_; s++) {
        const auto& sl = slots_[s];
        if (!sl.frozenConstantSlot() || sl.deadFrozenIntermediate) continue;
        for (int o = 0; o < sl.wiring.numOutputs; o++) {
          int si = sl.wiring.outputSlotIndices[o];
          if (si < 0 || si >= totalOutputSlots_) continue;
          NDArray* arr = outputSlots_[si];
          if (arr == nullptr || arr->isEmpty()) continue;
          DataBuffer* db = arr->dataBuffer();
          if (db == nullptr || db->isClosed() || db->isConstant) continue;
          sealedBuffers.emplace_back(db, db->contentGeneration());
        }
      }
    }
    registerSealedFrozenConstantBuffers(this, sealedBuffers);
  }

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
  // ── Publish cross-plan pure-constant snapshot (CPU) ─────────────────────
  // Any slot whose transitive inputs are strictly immutable non-variable
  // external constants (never placeholders/variables, never shape-of-variable)
  // produces bit-identical tensors across all shape buckets of the same plan.
  // Transfer surviving boundary outputs into a refcounted SharedPureConstantSnapshot
  // so sibling shape plans skip re-computing weight dequantization/packing AND
  // get O(1) hits in OneDnnConv1dTapWeightCache / weight caches on exec=0.
  if (foldingEnabled && frozenConstCount > 0 && !isPlanPureConstantSeeded(this) &&
      slots_ != nullptr && outputSlots_ != nullptr && numSlots_ > 0 && totalOutputSlots_ > 0 &&
      !externalInputIsVariable_.empty() && !lastExternalInputsCopy_.empty()) {
    bool hasAnyVarExt = false;
    for (bool v : externalInputIsVariable_) {
      if (v) {
        hasAnyVarExt = true;
        break;
      }
    }
    PlanPureConstKey planKey{};
    bool hasPlanKey = false;
    bool alreadyHasSnap = false;
    if (hasAnyVarExt) {
      auto& st = sharedPureConstantStore();
      std::lock_guard<std::mutex> lock(st.mu);
      auto keyIt = st.planKeys.find(this);
      if (keyIt != st.planKeys.end()) {
        planKey = keyIt->second;
        hasPlanKey = true;
        alreadyHasSnap = (st.byKey.find(planKey) != st.byKey.end()) || (st.attachments.count(this) != 0);
      }
    }
    if (hasAnyVarExt && hasPlanKey && !alreadyHasSnap) {
      // Pass 1 (forward): structural pure-constant dataflow (strictly no variable/placeholder
      // externals and no shape-only bypass over variable inputs).
      std::vector<uint8_t> canSkipSlot(static_cast<size_t>(numSlots_), 0);
      std::vector<uint8_t> pureOut(static_cast<size_t>(totalOutputSlots_), 0);
      for (int s = 0; s < numSlots_; ++s) {
        const auto& sl = slots_[s];
        const auto* desc = sl.ident.op != nullptr ? sl.ident.op->getOpDescriptor() : nullptr;
        if (sl.wiring.numOutputs <= 0 || sl.flags.isDynamicShape || dynOutputSizeTainted[s] ||
            sl.isListOp() || sl.cf.controlFlowType != CF_NONE ||
            (desc != nullptr &&
             (sl.hasOpTrait(sd::ops::OP_TRAIT_STATEFUL) ||
              desc->mayWriteAnyInput(sl.wiring.numInputs, sl.args.iArgs, sl.args.numIArgs)))) {
          continue;
        }
        bool allPure = (sl.wiring.numInputs > 0);
        for (int i = 0; allPure && i < sl.wiring.numInputs; ++i) {
          const int src = sl.wiring.inputSourceIndices[i];
          if (src < 0) {
            const int extIdx = -(src + 1);
            if (extIdx < 0 || extIdx >= static_cast<int>(externalInputIsVariable_.size()) ||
                externalInputIsVariable_[static_cast<size_t>(extIdx)] ||
                (extIdx < static_cast<int>(externalInputWrittenInPlace_.size()) &&
                 externalInputWrittenInPlace_[static_cast<size_t>(extIdx)]) ||
                extIdx >= static_cast<int>(lastExternalInputsCopy_.size())) {
              allPure = false;
              break;
            }
            NDArray* ext = lastExternalInputsCopy_[static_cast<size_t>(extIdx)];
            if (ext == nullptr || ext->shapeInfo() == nullptr || ext->dataBuffer() == nullptr ||
                ext->dataBuffer()->isClosed()) {
              allPure = false;
              break;
            }
          } else if (src >= totalOutputSlots_ || !pureOut[static_cast<size_t>(src)]) {
            allPure = false;
            break;
          }
        }
        if (allPure) {
          canSkipSlot[static_cast<size_t>(s)] = 1;
          for (int o = 0; o < sl.wiring.numOutputs; ++o) {
            const int si = sl.wiring.outputSlotIndices[o];
            if (si >= 0 && si < totalOutputSlots_) pureOut[static_cast<size_t>(si)] = 1;
          }
        }
      }

      // Precompute transferable buffer ownership maps.
      std::unordered_map<const DataBuffer*, int> extConstDbToIdx;
      for (int ei = 0; ei < static_cast<int>(lastExternalInputsCopy_.size()); ++ei) {
        if (ei < static_cast<int>(externalInputIsVariable_.size()) &&
            externalInputIsVariable_[static_cast<size_t>(ei)]) {
          continue;
        }
        if (ei < static_cast<int>(externalInputWrittenInPlace_.size()) &&
            externalInputWrittenInPlace_[static_cast<size_t>(ei)]) {
          continue;
        }
        NDArray* ext = lastExternalInputsCopy_[static_cast<size_t>(ei)];
        if (ext != nullptr && ext->dataBuffer() != nullptr && !ext->dataBuffer()->isClosed()) {
          extConstDbToIdx.emplace(ext->dataBuffer(), ei);
        }
      }
      std::unordered_map<const DataBuffer*, NDArray*> planOwnedOwnerByDb;
      for (NDArray* arr : planOwnedArrays_) {
        if (arr != nullptr && arr->shapeInfo() != nullptr && !ArrayOptions::isView(arr->shapeInfo()) &&
            arr->ownsDataBuffer() && arr->dataBuffer() != nullptr && !arr->dataBuffer()->isClosed()) {
          planOwnedOwnerByDb.emplace(arr->dataBuffer(), arr);
        }
      }

      // Pass 2 (reverse): exact maximal sound skippable prefix — any required boundary
      // output that is not snapshot-valid unmarks its producer and propagates upward.
      std::vector<uint8_t> neededByUnskipped = requestedOutputMask;
      auto isBoundaryOutputSnapshotValid = [&](const NativeSlot& sl, int si) -> bool {
        if (!sl.frozenConstantSlot() || sl.deadFrozenIntermediate) return false;
        if (si < 0 || si >= totalOutputSlots_) return false;
        NDArray* arr = outputSlots_[si];
        if (arr == nullptr || arr->shapeInfo() == nullptr || arr->dataBuffer() == nullptr ||
            arr->dataBuffer()->isClosed()) {
          return false;
        }
        DataBuffer* db = arr->dataBuffer();
        if (!arr->isEmpty() && db->primary() == nullptr && db->special() == nullptr) {
          return false;
        }
        if (transientStorage[static_cast<size_t>(si)] || reusedBuffers.count(db) != 0 ||
            (colorMap_.isApplied() && si < colorMap_.totalSlots() && colorMap_.colorOf(si) >= 0)) {
          return false;
        }
        if (requestedOutputMask[static_cast<size_t>(si)] != 0) {
          // Keep user-requested outputs under normal plan ownership.
          return false;
        }
        const bool isView = ArrayOptions::isView(arr->shapeInfo());
        const bool inOwned = planOwnedArrays_.count(arr) > 0;
        if (!isView) {
          if (inOwned && arr->ownsDataBuffer() && protectedWeightBuffers_.count(db) == 0) return true;
          // Direct identity alias of a constant external array.
          return !inOwned && extConstDbToIdx.count(db) > 0;
        }
        if (!inOwned) return false;
        return (planOwnedOwnerByDb.count(db) > 0 && protectedWeightBuffers_.count(db) == 0) ||
               extConstDbToIdx.count(db) > 0;
      };

      for (int s = numSlots_ - 1; s >= 0; --s) {
        const auto& sl = slots_[s];
        if (!canSkipSlot[static_cast<size_t>(s)]) {
          for (int i = 0; i < sl.wiring.numInputs; ++i) {
            const int src = sl.wiring.inputSourceIndices[i];
            if (src >= 0 && src < totalOutputSlots_) neededByUnskipped[static_cast<size_t>(src)] = 1;
          }
          continue;
        }
        bool anyNeeded = false;
        bool validBoundary = true;
        for (int o = 0; o < sl.wiring.numOutputs; ++o) {
          const int si = sl.wiring.outputSlotIndices[o];
          if (si >= 0 && si < totalOutputSlots_ && neededByUnskipped[static_cast<size_t>(si)]) {
            anyNeeded = true;
            if (!isBoundaryOutputSnapshotValid(sl, si)) {
              validBoundary = false;
              break;
            }
          }
        }
        if (anyNeeded && !validBoundary) {
          canSkipSlot[static_cast<size_t>(s)] = 0;
          for (int i = 0; i < sl.wiring.numInputs; ++i) {
            const int src = sl.wiring.inputSourceIndices[i];
            if (src >= 0 && src < totalOutputSlots_) neededByUnskipped[static_cast<size_t>(src)] = 1;
          }
        }
      }

      int skippedCount = 0;
      int boundaryCount = 0;
      for (int s = 0; s < numSlots_; ++s) {
        if (!canSkipSlot[static_cast<size_t>(s)]) continue;
        skippedCount++;
        const auto& sl = slots_[s];
        for (int o = 0; o < sl.wiring.numOutputs; ++o) {
          const int si = sl.wiring.outputSlotIndices[o];
          if (si >= 0 && si < totalOutputSlots_ && neededByUnskipped[static_cast<size_t>(si)]) {
            boundaryCount++;
          }
        }
      }

      if (skippedCount >= 4 && boundaryCount > 0) {
        auto* snap = new SharedPureConstantSnapshot();
        snap->cacheOwner = planKey.cacheOwner;
        snap->planContentHash = planKey.planContentHash;
        snap->outputSetHash = planKey.outputSetHash;
        snap->numSlots = numSlots_;
        snap->totalOutputSlots = totalOutputSlots_;
        snap->canSkipSlot = std::move(canSkipSlot);
        snap->deadPureSlot.assign(static_cast<size_t>(numSlots_), 0);

        std::unordered_set<int> usedExtSet;
        std::unordered_set<NDArray*> transferredSet;
        std::unordered_set<int> transferredBoundarySlots;
        std::unordered_set<const DataBuffer*> ownedDbsForSealing;
        std::vector<std::pair<const sd::DataBuffer*, uint64_t>> snapSealedBuffers;

        auto transferArrayToSnap = [&](NDArray* arr, bool asView) {
          if (arr == nullptr || !transferredSet.insert(arr).second) return;
          if (planOwnedArrays_.erase(arr) > 0) {
            deferredSlotDeletes_.erase(
                std::remove(deferredSlotDeletes_.begin(), deferredSlotDeletes_.end(), arr),
                deferredSlotDeletes_.end());
            if (asView) {
              snap->viewArrays.push_back(arr);
            } else {
              snap->ownedArrays.push_back(arr);
              if (arr->dataBuffer() != nullptr) {
                DataBuffer* ownedDb = arr->dataBuffer();
                snap->ownedBytes += ownedDb->getLenInBytes();
                if (!ownedDb->isConstant && ownedDbsForSealing.insert(ownedDb).second) {
                  snapSealedBuffers.emplace_back(ownedDb, ownedDb->contentGeneration());
                }
                // Release any plan-level frozenOutputRefBuffers_ pin held by Plan A on
                // this transferred buffer (snap now owns its lifetime while Plan A holds
                // a refcount on snap). Prevents PINNED_BUFFER_DESTROYED on teardown.
                if (!frozenOutputRefBuffers_.empty()) {
                  auto newEnd = std::remove(frozenOutputRefBuffers_.begin(), frozenOutputRefBuffers_.end(), ownedDb);
                  const auto removedCount = std::distance(newEnd, frozenOutputRefBuffers_.end());
                  if (removedCount > 0) {
                    frozenOutputRefBuffers_.erase(newEnd, frozenOutputRefBuffers_.end());
                    for (auto r = 0; r < removedCount; ++r) {
                      ownedDb->removeFrozenRef();
                    }
                  }
                }
              }
            }
          }
        };

        for (int s = 0; s < numSlots_; ++s) {
          if (!snap->canSkipSlot[static_cast<size_t>(s)]) continue;
          const auto& sl = slots_[s];
          for (int i = 0; i < sl.wiring.numInputs; ++i) {
            const int src = sl.wiring.inputSourceIndices[i];
            if (src < 0) usedExtSet.insert(-(src + 1));
          }
          bool hasBoundaryOut = false;
          for (int o = 0; o < sl.wiring.numOutputs; ++o) {
            const int si = sl.wiring.outputSlotIndices[o];
            if (si >= 0 && si < totalOutputSlots_ && neededByUnskipped[static_cast<size_t>(si)]) {
              hasBoundaryOut = true;
              NDArray* arr = outputSlots_[si];
              snap->boundaries.push_back(PureConstBoundaryEntry{s, o, si, arr});
              transferredBoundarySlots.insert(si);
              const bool isView = ArrayOptions::isView(arr->shapeInfo());
              if (isView) {
                transferArrayToSnap(arr, /*asView=*/true);
                auto ownerIt = planOwnedOwnerByDb.find(arr->dataBuffer());
                if (ownerIt != planOwnedOwnerByDb.end()) {
                  transferArrayToSnap(ownerIt->second, /*asView=*/false);
                } else {
                  auto extIt = extConstDbToIdx.find(arr->dataBuffer());
                  if (extIt != extConstDbToIdx.end()) usedExtSet.insert(extIt->second);
                }
              } else {
                if (planOwnedArrays_.count(arr) > 0) {
                  transferArrayToSnap(arr, /*asView=*/false);
                } else {
                  auto extIt = extConstDbToIdx.find(arr->dataBuffer());
                  if (extIt != extConstDbToIdx.end()) usedExtSet.insert(extIt->second);
                }
              }
            }
          }
          if (!hasBoundaryOut) {
            snap->deadPureSlot[static_cast<size_t>(s)] = 1;
          }
        }

        // Update Plan A's slotOwnership_ for every transferred owner/boundary slot so
        // validateOwnership() and releaseGpuIntermediates() see consistent WEIGHT / VIEW_OF_WEIGHT.
        if (slotOwnership_ != nullptr) {
          std::unordered_set<int> movedToWeightSlots;
          for (int si = 0; si < totalOutputSlots_; ++si) {
            NDArray* arr = outputSlots_[si];
            if (arr == nullptr) continue;
            if (transferredSet.count(arr) > 0 || transferredBoundarySlots.count(si) > 0) {
              const bool isView = ArrayOptions::isView(arr->shapeInfo());
              if (slotOwnership_[si].ownership == BufferOwnership::SLOT_OWNED) {
                movedToWeightSlots.insert(si);
              }
              slotOwnership_[si].ownership =
                  isView ? BufferOwnership::VIEW_OF_WEIGHT : BufferOwnership::WEIGHT;
              slotOwnership_[si].parentSlotIdx = -1;
              slotOwnership_[si].viewRefCount = 0;
              slotOwnership_[si].dataBuffer = arr->dataBuffer();
            }
          }
          if (!movedToWeightSlots.empty()) {
            for (int si = 0; si < totalOutputSlots_; ++si) {
              if (slotOwnership_[si].ownership == BufferOwnership::VIEW_OF_SLOT &&
                  movedToWeightSlots.count(slotOwnership_[si].parentSlotIdx) > 0) {
                slotOwnership_[si].ownership = BufferOwnership::VIEW_OF_WEIGHT;
                slotOwnership_[si].parentSlotIdx = -1;
              }
            }
          }
        }

        // Build deterministic sorted external-constant validation table.
        std::vector<int> sortedExt(usedExtSet.begin(), usedExtSet.end());
        std::sort(sortedExt.begin(), sortedExt.end());
        snap->extRecords.reserve(sortedExt.size());
        for (int ei : sortedExt) {
          NDArray* ext = lastExternalInputsCopy_[static_cast<size_t>(ei)];
          DataBuffer* db = ext->dataBuffer();
          snap->extRecords.push_back(PureConstExtRecord{
              ei, db, db->contentGeneration(), db->primary(), db->special(),
              db->getLenInBytes(), ext->offset(), ext->shapeInfo()});
        }

        if (!snapSealedBuffers.empty()) {
          registerSealedFrozenConstantBuffers(snap, snapSealedBuffers);
        }

        // Publish into store (refCount = 1 for cache + 1 for Plan A = 2).
        std::vector<SharedPureConstantSnapshot*> evicted;
        {
          auto& st = sharedPureConstantStore();
          std::lock_guard<std::mutex> lock(st.mu);
          auto existing = st.byKey.find(planKey);
          if (existing != st.byKey.end()) {
            dropCacheSnapshotLocked(st, existing->second, evicted);
          }
          while (!st.lru.empty() &&
                 (st.lru.size() >= SharedPureConstantStore::kMaxSnapshots ||
                  st.cachedBytes + snap->ownedBytes > SharedPureConstantStore::kMaxBytes)) {
            dropCacheSnapshotLocked(st, std::prev(st.lru.end()), evicted);
          }
          snap->refCount.store(2, std::memory_order_release);
          st.lru.emplace_front(planKey, snap);
          st.byKey[planKey] = st.lru.begin();
          st.cachedBytes += snap->ownedBytes;
          st.attachments[this] = PureConstPlanAttachment{snap, false};
        }
        for (auto* oldSnap : evicted) {
          releaseSnapshotRefOutsideLock(oldSnap);
        }
        DSP_DIAG(MEMORY,
                 "PURE_CONST_PUBLISH: plan=%p skippedSlots=%d boundaryOutputs=%d extDeps=%zu ownedMB=%.2f",
                 (const void*)this, skippedCount, boundaryCount, snap->extRecords.size(),
                 snap->ownedBytes / (1024.0 * 1024.0));
      }
    }
  }
#endif

  // Under backendShapeOnlyWarmup (e.g. Android NNAPI/ACL), detectFrozenConstants() runs
  // at the end of Pass 0 before any slot has actually executed, so constant slots still
  // hold storageless metadata-only placeholders. Leave frozenConstantDetectionDone_=false
  // while executeCount_ <= 1 so Pass 1 materializes them and Pass 2 seals them cleanly.
  if (unmaterializedSkipped && executeCount_ <= 1) {
    frozenConstantDetectionDone_ = false;
  }

  // If frozen/dead-frozen classification changed after an EMULATED_REPLAY segment
  // already captured a FunctionalReplayHandle (e.g. Pass 1 captured before Pass 2
  // materialized and froze constants), invalidate that capture so the next call
  // records a pointer snapshot consistent with the updated frozen-constant topology.
  if (slots_ != nullptr) {
    for (auto& seg : segments_) {
      if (seg.def.selectedBackend != SelectedBackend::EMULATED_REPLAY ||
          seg.exec.replayHandle == nullptr) {
        continue;
      }
      bool segFrozenChanged = false;
      for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
        const uint8_t curState =
            static_cast<uint8_t>((slots_[s].frozenConstantSlot() ? 1u : 0u) |
                                 (slots_[s].deadFrozenIntermediate ? 2u : 0u));
        if (curState != prevFrozenState[static_cast<size_t>(s)]) {
          segFrozenChanged = true;
          break;
        }
      }
      if (segFrozenChanged) {
        SegmentLifecycle::invalidateSegmentCaptures(this, seg, "frozen_constants_updated");
      }
    }
  }

  // ── Diagnostics ──────────────────────────────────────────────────────────
  int javaManagedCount = 0;
  for (int si = 0; si < totalOutputSlots_; si++) {
    if (outputProducerSlot[static_cast<size_t>(si)] < 0) javaManagedCount++;
  }

  DSP_DIAG(SHAPE, "frozen constant detection: %d/%d slots frozen "
            "(folding=%d, %d shape-only-trait, %d value-independent, "
            "%d view-alias-unfrozen, %d value-dep-unfrozen, "
            "%d in-place disabled, %d java-managed output slots)",
            frozenConstCount, numSlots_, foldingEnabled ? 1 : 0, shapeOnlyCount, valueIndepCount,
            viewAliasUnfrozen, valueDepUnfrozen,
            disabledInPlace, javaManagedCount);

  auto* execCtx = static_cast<PlanExecutionContext*>(activeExecutionContext());
  if (execCtx != nullptr) {
    execCtx->frozenConstCount = frozenConstCount;
    execCtx->shapeOnlyTraitCount = shapeOnlyCount;
    execCtx->valueIndepCount = valueIndepCount;
    execCtx->viewAliasUnfrozen = viewAliasUnfrozen;
    execCtx->javaManagedSlots = javaManagedCount;
    execCtx->recordFlow(PlanExecutionContext::FlowEventType::FROZEN_CONST_DETECT,
                         frozenConstCount, numSlots_);
  }

  // Log external-dependency summary for frozen constant debugging.
  if (DSP_DIAG_ENABLED(SHAPE)) {
    int extDepCount = 0;
    for (int si = 0; si < totalOutputSlots_; si++) {
      if (dependsOnExternal[si]) extDepCount++;
    }
    DSP_DIAG(SHAPE, "frozen constant detection: %d/%d output slots depend on external input "
             "(%d from java-managed slots)",
             extDepCount, totalOutputSlots_, javaManagedCount);

    // At FULL level, log per-slot details for the configured trace slot (if any).
    int ts = DspDiagnostics::getInstance().traceSlot();
    if (ts >= 0 && ts < totalOutputSlots_) {
      bool depExt = dependsOnExternal[ts];
      int producingStep = -1;
      bool isFrozenConst = false, isShapeStatic = false;
      bool found = false;
      for (int s = 0; s < numSlots_ && !found; s++) {
        for (int o = 0; o < slots_[s].wiring.numOutputs; o++) {
          if (slots_[s].wiring.outputSlotIndices[o] == ts) {
            producingStep = s;
            isFrozenConst = slots_[s].frozenConstantSlot();
            isShapeStatic = slots_[s].shapeCache.shapeStatic;
            found = true;
            break;
          }
        }
      }
      DSP_DIAG(SHAPE, "trace slot outSlot=%d dependsOnExternal=%d "
               "producingStep=%d frozenConst=%d shapeStatic=%d opName=%s",
               ts, depExt ? 1 : 0, producingStep,
               isFrozenConst ? 1 : 0, isShapeStatic ? 1 : 0,
               producingStep >= 0 ? slots_[producingStep].ident.opName.c_str() : "?");
    }
  }
}

// ─── Shape key computation ──────────────────────────────────────────────────

LongType NativeDynamicShapePlan::computeShapeKey(
    NativeSlot& slot, NDArray** inputs, int numInputs) {
  uint64_t key = dsp::FNV1A64_OFFSET_BASIS;
  auto mix = [&key](LongType val) {
    dsp::fnv1aMixValue(key, static_cast<uint64_t>(val));
  };

  // Mix op identity
  mix(slot.ident.opHash);

  // Mix input shapes, dtypes, and empty flag
  for (int i = 0; i < numInputs; i++) {
    if (inputs[i] == nullptr) continue;
    const LongType* si = inputs[i]->shapeInfo();
    LongType rank = shape::rank(si);
    mix(rank);
    for (int d = 0; d < rank; d++) {
      mix(si[d + 1]);
    }
    mix(static_cast<LongType>(inputs[i]->dataType()));
    // Include ARRAY_EMPTY flag — an input transitioning from empty to
    // non-empty with the same dimensions must produce a different key.
    mix(static_cast<LongType>(inputs[i]->isEmpty() ? 1 : 0));
    // View-capable ops (expand_dims, squeeze, reshape, permute, strided_slice, ...)
    // derive their output view strides/order directly from input[0]'s layout.
    // Mixing input[0]'s order and strides prevents a false shape-cache hit when an
    // upstream producer changes layout (e.g., F-order in shapePrePass -> C-order in
    // fusedElementwiseChain), which otherwise reinterprets the buffer with stale strides.
    if (i == 0 && slot.isViewCapableOp() && !inputs[i]->isEmpty()) {
      mix(static_cast<LongType>(shape::order(si)));
      const LongType* strides = shape::stride(si);
      for (int d = 0; d < rank; d++) {
        mix(strides[d]);
      }
    }
  }

  // Mix literal values ONLY for value-dependent slots (ops whose output
  // shape is a function of input VALUES, not just input shapes — e.g. Reshape
  // with a shape-tensor input, Gather where output rank depends on indices).
  //
  // For non-value-dep ops (the common case — Add, MatMul, Gather output of
  // fixed-shape tables, etc.) mixing values produces false-positive shape-key
  // changes: every decode step changes position indices / KV offsets, so the
  // key changes even though the output shape is identical. That triggers
  // POST_SEAL_SHAPE_CHANGE → mid-execution Triton compile, wrecking performance
  // and accuracy (outputs get reallocated every step).
  //
  // For value-dep ops the value mixing is required: if we skipped it, Step 2
  // with the same input SHAPE but different VALUE would get a cache hit on
  // stale cached output shapes. Line 2171 in executeSegmentSlotBySlot then
  // recomputes and verifies shapes match for the VALUE_DEP_KEY_UPDATE path.
  if (slot.flags.outputShapeDependsOnInputValues) {
    // Composite/direct replay suppresses generic D2H traffic because ordinary
    // frozen-shape ops only need cached shapes. Value-dependent shape functions
    // are the exception: their small integral control tensors may have just been
    // produced on the DSP stream, and calculateOutputShape reads their literal
    // values on the host. Temporarily lift replay suppression for only those
    // bounded controls; the normal graph-capture guard still forbids D2H while a
    // CUDA graph is actually being captured.
    DspReplayGuard valueShapeHostReadGuard(false);
    for (int i = 0; i < numInputs; i++) {
      if (inputs[i] == nullptr) continue;
      // Only mix inputs the op actually declares as shape controls (plus the
      // original integral/BOOL fallback for undeclared ops) -- see
      // isShapeValueControlInput() above. Mixing every small input
      // regardless of declaration would make tiny DATA inputs (not just
      // shape controls) change the key on every replay.
      if (!isShapeValueControlInput(slot, i, inputs[i])) continue;
      auto dt = inputs[i]->dataType();
      auto len = inputs[i]->lengthOf();
      std::vector<NDArray*> hostReads{inputs[i]};
      NDArray::preparePrimaryUse({}, hostReads);
      for (LongType j = 0; j < len; j++) {
        if (dt == BOOL) {
          mix(static_cast<LongType>(inputs[i]->e<bool>(j)));
        } else if (DataTypeUtils::isR(dt)) {
          // Mix the literal bit pattern (widened through double so
          // FLOAT32/HALF/BFLOAT16/DOUBLE all take the same path). Only the
          // bit pattern needs to change when the value changes -- hashing
          // +0.0 and -0.0 differently merely costs a spurious cache miss,
          // never a false cache hit, so no numeric-equality handling is
          // needed here. Skipping float here entirely was the original bug:
          // a value-dependent-shape slot fed entirely by FLOAT inputs (e.g.
          // range's FLOAT limit) never changed its shape key across frozen
          // replays, so the stale cachedOutputShapes extent from the first
          // execution kept being reused.
          const double floatVal = inputs[i]->e<double>(j);
          LongType bits = 0;
          std::memcpy(&bits, &floatVal, sizeof(bits));
          mix(bits);
        } else {
          mix(inputs[i]->e<LongType>(j));
        }
      }
      NDArray::registerPrimaryUse({}, hostReads);
    }
  }

  return key;
}

// ─── Unified pre-segment zero pass ─────────────────────────────────────────
//
// Delegates to platform-specific implementation:
//   CUDA: batched cudaMemsetAsync (in _slotexec_cuda.cu)
//   CPU:  individual nullify (in _cuda_stubs.cpp)
//
// Safe to call during CUDA graph capture: memsets get recorded into the graph.
void NativeDynamicShapePlan::prezeroSegmentOutputs(const GraphSegment& seg, void* stream) {
  if (DSP_DIAG_ENABLED(MEMORY)) {
    // Count and log which output slots will be zeroed
    int zeroCount = 0;
    for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
      const NativeSlot& sl = slots_[s];
      if (!sl.needsPrezero()) continue;
      for (int o = 0; o < sl.wiring.numOutputs; o++) {
        int si = sl.wiring.outputSlotIndices[o];
        if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] != nullptr) {
          zeroCount++;
        }
      }
    }
    DSP_DIAG(MEMORY,
        "PREZERO_SEGMENT: segStart=%d segEnd=%d zeroCount=%d executeCount=%d",
        seg.def.startSlot, seg.def.endSlot, zeroCount, executeCount_);
  }
  platformPrezeroSegmentOutputs(seg, stream);
}

// ── Slot exec error context helpers ──────────────────────────────────────
// Builds shape/arg context strings for error reporting. Shared between
// the exception handler and the status-check path in executeSlot.
static void dspFormatSlotExecContext(const NativeSlot& slot,
                                      NDArray** inputs, int numInputs,
                                      NDArray** outputs, int numOutputs,
                                      std::string& inputShapes,
                                      std::string& outputShapes,
                                      std::string& iArgs) {
  for (int i = 0; i < numInputs; i++) {
    if (i > 0) inputShapes += ", ";
    inputShapes += inputs[i] ? ShapeUtils::shapeAsString(inputs[i]) : "null";
  }
  for (int i = 0; i < numOutputs; i++) {
    if (i > 0) outputShapes += ", ";
    outputShapes += outputs[i] ? ShapeUtils::shapeAsString(outputs[i]) : "null";
  }
  for (int i = 0; i < slot.args.numIArgs; i++) {
    if (i > 0) iArgs += ",";
    iArgs += std::to_string(slot.args.iArgs[i]);
  }
}

static void dspPropagateSlotError(int stepIdx, const NativeSlot& slot,
                                   const char* detail,
                                   const std::string& inShapes,
                                   const std::string& outShapes,
                                   const std::string& iArgs) {
  char errBuf[4096];
  auto* errorReference =
      sd::LaunchContext::defaultContext()->errorReference();
  const char* existing = errorReference->errorMessage();
  if (existing != nullptr && existing[0] != '\0') {
    // Keep the originating backend/op detail first; the fixed-size error buffer
    // otherwise truncates it behind this slot-context wrapper.
    snprintf(errBuf, sizeof(errBuf),
             "%s [slot %d (%s): %s | inputs=[%s] outputs=[%s] iArgs=[%s]]",
             existing, stepIdx, slot.ident.opName.c_str(), detail,
             inShapes.c_str(), outShapes.c_str(), iArgs.c_str());
  } else {
    snprintf(errBuf, sizeof(errBuf),
             "slot %d (%s) %s | inputs=[%s] outputs=[%s] iArgs=[%s]",
             stepIdx, slot.ident.opName.c_str(), detail,
             inShapes.c_str(), outShapes.c_str(), iArgs.c_str());
  }
  errorReference->setErrorMessage(errBuf);
}

// ─── Per-slot execution ─────────────────────────────────────────────────────

Status NativeDynamicShapePlan::executeSlot(
    int stepIdx, NDArray** externalArrays, int numExt, void* stream) {
  NativeSlot& slot = slots_[stepIdx];
  if (executeCount_ == 0 && colorMap_.isIncremental()) {
    void* readStream = dspGetExecutionStream();
    if (readStream == nullptr) readStream = dspStreamPtrToValue(stream);
    for (int i = 0; i < slot.wiring.numInputs; ++i) {
      const int si = slot.wiring.inputSourceIndices[i];
      colorMap_.noteWarmupRead(si, (si >= 0 && si < totalOutputSlots_) ? outputSlots_[si] : nullptr,
                               dspGetCurrentDevice(), readStream);
    }
  }
  auto* execCtx = static_cast<PlanExecutionContext*>(activeExecutionContext());
  const bool frozenSlotBySlot =
      !planLifecycle_.isSlotBySlot() && execCtx != nullptr &&
      ModeContract::forMode(execCtx->graphExecutionMode).forcesSyncOnFrozen;
  auto prezeroThisSlot = [&]() {
    if (!slot.needsPrezero()) return;
    GraphSegment zeroSeg;
    zeroSeg.def.startSlot = stepIdx;
    zeroSeg.def.endSlot = stepIdx;
    prezeroSegmentOutputs(zeroSeg, stream);
  };

  // Trace slot entry during warmup or when sync override is active (post-markVariable).
  // The syncOverrideDepth_ > 0 check catches post-markVariable warmup where
  // executeCount_ is high but segment-level executionCount has been reset.
  if ((executeCount_ < 2 || syncOverrideDepth_ > 0) && DSP_DIAG_ENABLED(SHAPE)) {
    DSP_DIAG_SLOT(SHAPE, stepIdx,
        "EXEC_SLOT_ENTRY: slot %d (%s) state=%s frozenContextReady=%d shapeValid=%d "
        "isViewCapable=%d isDataDep=%d outputShapeDep=%d execCount=%d shapesFrozen=%d "
        "syncOverride=%d",
        stepIdx, slot.ident.opName.c_str(),
        slot.slotPhase.displayName(),
        slot.frozenContextReady() ? 1 : 0,
        slot.shapeCacheValid() ? 1 : 0,
        slot.isViewCapableOp() ? 1 : 0,
        slot.isDataDependent() ? 1 : 0,
        slot.flags.outputShapeDependsOnInputValues ? 1 : 0,
        executeCount_,
        planLifecycle_.isShapesFrozen() ? 1 : 0,
        syncOverrideDepth_);
  }

  // ── Horizontal Parallel MatMul member skip (TVM PRs #21313, #21407, #21408) ──
  // Member slots (other horizontal matmuls or an absorbed trailing concat) skip
  // execution ONLY when their headSlot successfully executed the combined GEMM
  // in this exact invocation (`invocationGeneration_`). Checked BEFORE input
  // validation so an absorbed trailing concat does not trigger SLOT_INPUT_INVALID
  // on intentionally unmaterialized elided branch placeholders.
  if (slot.flags.parallelMatmul.isMember) {
    const int headIdx = slot.flags.parallelMatmul.headSlot;
    auto it = parallelMatmulCache_.find(headIdx);
    if (it != parallelMatmulCache_.end() &&
        it->second.lastSucceeded &&
        invocationGeneration_ != 0 &&
        it->second.lastInvocation == invocationGeneration_) {
      DSP_DIAG(FUSION,
               "PARALLEL_MATMUL_MEMBER_SKIP: step=%d op=%s head=%d absorbedConcat=%d",
               stepIdx, slot.ident.opName.c_str(), headIdx,
               slot.flags.parallelMatmul.isAbsorbedConcat ? 1 : 0);
      slot.bumpGeneration();
      backfillCachedOutputShapes(slot, outputSlots_, totalOutputSlots_);
      return Status::OK;
    }
  }

  // ── Input validation ───────────────────────────────────────────────────────
  // Skip ALL input validation in frozen steady-state (executeCount >= 3):
  // by that point all slot inputs have been validated on prior executions
  // and buffers are stable. This eliminates ~7500 pointer checks + ~1500
  // validateSlotInputs calls per decode step.
  if (executeCount_ < 3 || planLifecycle_.isSlotBySlot()) {
    // Raw pointer sanity check: catch freed NDArrays before they crash.
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      int srcIdx = slot.wiring.inputSourceIndices[i];
      NDArray* inp = nullptr;
      if (srcIdx >= 0 && srcIdx < totalOutputSlots_) {
        inp = outputSlots_[srcIdx];
      } else if (srcIdx < 0) {
        int extIdx = -(srcIdx + 1);
        if (extIdx >= 0 && extIdx < numExt) inp = externalArrays[extIdx];
      }
      if (inp == nullptr) continue;
      uintptr_t addr = reinterpret_cast<uintptr_t>(inp);
      if (addr < 0x10000) {
        char msg[512];
        snprintf(msg, sizeof(msg),
                 "DSP LIFECYCLE ERROR: slot %d (%s) input[%d] is a stale/freed pointer "
                 "%p (srcIdx=%d). This indicates a plan lifecycle bug — an upstream slot's "
                 "output was freed but its outputSlot entry was not nulled. "
                 "execCount=%d shapesFrozen=%d planPhase=%s",
                 stepIdx, slot.ident.opName.c_str(), i, (void*)inp, srcIdx,
                 executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0, planLifecycle_.displayName());
        THROW_EXCEPTION(msg);
      }
      // Alignment check: detect +1 byte _shapeInfoBuffer corruption early
      auto* sib = inp->shapeInfoConstBuffer();
      if (sib != nullptr) {
        uintptr_t sibAddr = reinterpret_cast<uintptr_t>(sib);
        if (sibAddr % alignof(ConstantShapeBuffer) != 0) {
          char msg[512];
          snprintf(msg, sizeof(msg),
                   "DSP LIFECYCLE ERROR: slot %d (%s) input[%d] has misaligned "
                   "_shapeInfoBuffer=%p (offset %zu from %zu-byte alignment, srcIdx=%d). "
                   "This indicates heap corruption from an upstream op. "
                   "execCount=%d shapesFrozen=%d planPhase=%s",
                   stepIdx, slot.ident.opName.c_str(), i, (void*)sib,
                   static_cast<size_t>(sibAddr % alignof(ConstantShapeBuffer)),
                   alignof(ConstantShapeBuffer), srcIdx,
                   executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0, planLifecycle_.displayName());
          THROW_EXCEPTION(msg);
        }
      }
    }

    char slotErr[512] = {};
    int badInputs = validateSlotInputs(
        stepIdx, slot.ident.opName.c_str(),
        outputSlots_, totalOutputSlots_,
        externalArrays, numExt,
        slot.wiring.inputSourceIndices, slot.wiring.numInputs,
        executeCount_, planLifecycle_.toLegacyCode(),
        slotErr, sizeof(slotErr));
    if (badInputs > 0) {
      DSP_THROW(MEMORY,
               "SLOT_INPUT_INVALID: %d invalid input(s) detected BEFORE slot %d (%s) "
               "execution: %s",
               badInputs, stepIdx, slot.ident.opName.c_str(), slotErr);
    }
  }

  // ── Closed-buffer guard for slot-sourced (variable) inputs ───────────────
  // The full input validation above is skipped for executeCount_ >= 3 to
  // avoid ~7500 pointer checks per decode step. However, a weight variable
  // that is closed (freed) between replay calls produces a CLOSED DataBuffer
  // in outputSlots_[] — the frozen fast-path would read it and trigger CUDA
  // error 700 (illegal memory access) in the downstream kernel (e.g., CUTLASS
  // GEMM). Detect this here, outside both the skip gate and the frozen path,
  // so it fires on EVERY execution count for slot-sourced inputs only.
  // Cost: one null/isClosed() check per slot input per execute — negligible.
  for (int i = 0; i < slot.wiring.numInputs; i++) {
    int srcIdx = slot.wiring.inputSourceIndices[i];
    if (srcIdx >= 0 && srcIdx < totalOutputSlots_) {
      NDArray* slotArr = outputSlots_[srcIdx];
      if (slotArr != nullptr) {
        DataBuffer* db = slotArr->dataBuffer();
        if (db != nullptr && db->isClosed()) {
          const char* closedPhaseStr = "UNKNOWN";
          if (planLifecycle_.isSlotBySlot()) {
            closedPhaseStr = "SLOT_BY_SLOT";
          } else if (planLifecycle_.isShapesFrozen()) {
            closedPhaseStr = (executeCount_ == 0) ? "FROZEN_WARMUP" :
                             (executeCount_ < 3)  ? "FROZEN_CAPTURE" : "FROZEN_REPLAY";
          } else {
            closedPhaseStr = "UNFROZEN_WARMUP";
          }
          DSP_THROW(EXECUTE,
                   "NativeDynamicShapePlan: CLOSED_SLOT_BUFFER: slot %d (%s) input[%d] "
                   "from outputSlots_[%d] has a CLOSED DataBuffer during %s phase "
                   "(execCount=%d). The weight variable was freed between replay calls "
                   "without invalidating/recapturing the plan. "
                   "Use associateArrayWithVariable with a live replacement BEFORE closing "
                   "the prior weight array, and ensure C++ slot is updated before replay.",
                   stepIdx, slot.ident.opName.c_str(), i, srcIdx,
                   closedPhaseStr, executeCount_);
          return Status::BAD_INPUT;  // unreachable, but keeps return-type analysis clean
        }
      }
    } else if (srcIdx < 0 && externalArrays != nullptr) {
      // Also check external-input variable arrays for closed DataBuffers.
      // Weight variables arrive as external inputs (srcIdx < 0), not via outputSlots_.
      // Without this check, a weight closed between replay calls is silently forwarded
      // to the CUDA graph as a stale/freed device pointer → err700 → context poison.
      // The guard at srcIdx >= 0 above only covers slot-sourced inputs; this covers
      // variable external inputs (externalInputIsVariable_[extIdx] == true).
      int extIdx = -(srcIdx + 1);
      if (extIdx < numExt && extIdx < (int)externalInputIsVariable_.size()
          && externalInputIsVariable_[extIdx]) {
        NDArray* extArr = externalArrays[extIdx];
        if (extArr != nullptr) {
          DataBuffer* db = extArr->dataBuffer();
          if (db != nullptr && db->isClosed()) {
            const char* closedPhaseStr = "UNKNOWN";
            if (planLifecycle_.isSlotBySlot()) {
              closedPhaseStr = "SLOT_BY_SLOT";
            } else if (planLifecycle_.isShapesFrozen()) {
              closedPhaseStr = (executeCount_ == 0) ? "FROZEN_WARMUP" :
                               (executeCount_ < 3)  ? "FROZEN_CAPTURE" : "FROZEN_REPLAY";
            } else {
              closedPhaseStr = "UNFROZEN_WARMUP";
            }
            DSP_THROW(EXECUTE,
                     "NativeDynamicShapePlan: CLOSED_EXT_VARIABLE_BUFFER: slot %d (%s) input[%d] "
                     "from external variable extIdx=%d has a CLOSED DataBuffer during %s phase "
                     "(execCount=%d). A weight variable DataBuffer was freed between replay calls "
                     "while the frozen plan still references its GPU address. "
                     "Call associateArrayWithVariable with a live replacement BEFORE closing "
                     "the old weight array so the plan receives a valid pointer on next execute.",
                     stepIdx, slot.ident.opName.c_str(), i, extIdx,
                     closedPhaseStr, executeCount_);
            return Status::BAD_INPUT;  // unreachable, but keeps return-type analysis clean
          }
        }
      }
    }
  }

  // ── Epilogue-elided slot skip ─────────────────────────────────────────────
  // FusionCandidate::MATMUL_BIAS_ACTIVATION / CONVOLUTION_BIAS_ACTIVATION
  // (FusionPass.cpp) mark the producer's in-place bias-add / activation
  // members with the chain's epilogue family; the producer's execution offers
  // it to its vendor primitive (kernelspec/MatmulEpilogueBinding.h). A member
  // skips ONLY when the vendor
  // consumer that actually ran recorded applying it, in this plan's current
  // execution: recomputing then would apply it twice, so alias the input
  // that was going to be reused in place (the exact NativeSlot::
  // isInPlaceFused contract). Otherwise (no consumer claimed, a capture-time
  // Lt decline, a different GEMM path) the member executes as the ordinary
  // op on whichever path below -- never dropped. It runs ahead of every
  // execution path (fast-frozen, frozen-context, warmup) so the record is
  // consulted exactly once per member per execution. A producer slot (matmul,
  // convolution) is never itself isInPlaceFused(), so this fires only for the
  // members.
  if (slot.flags.ltEpilogueType > 0 && slot.isInPlaceFused() &&
      slot.inPlaceFusedInputIdx() >= 0 && slot.inPlaceFusedInputIdx() < slot.wiring.numInputs &&
      slot.wiring.numOutputs >= 1) {
    const int elidedSrcIdx = slot.wiring.inputSourceIndices[slot.inPlaceFusedInputIdx()];
    NDArray* elidedInput = nullptr;
    if (elidedSrcIdx >= 0) {
      elidedInput = outputSlots_[elidedSrcIdx];
    } else {
      const int extIdx = -(elidedSrcIdx + 1);
      if (extIdx < numExt) elidedInput = externalArrays[extIdx];
    }
    if (elidedInput != nullptr &&
        kernelspec::epilogueMemberApplied(elidedInput, producerEpilogueMemberOrdinal(slot), this, executeCount_)) {
      for (int i = 0; i < slot.wiring.numOutputs; i++) {
        const int si = slot.wiring.outputSlotIndices[i];
        if (si >= 0 && si < totalOutputSlots_) {
          writeOutputSlot(si, elidedInput, "epilogue-elided-alias");
          DSP_DIAG_SLOT_WRITE(si, slot.ident.opName.c_str(),
                              elidedInput->dataBuffer() != nullptr
                                  ? elidedInput->dataBuffer()->getLenInBytes()
                                  : 0,
                              stream, "epilogue-elided-alias");
        }
      }
      DSP_DIAG(FUSION, "EPILOGUE_ELIDED_SKIP: step=%d op=%s aliasing input[%d] (src=%d) — "
               "bias/activation already applied by the upstream producer's fused epilogue",
               stepIdx, slot.ident.opName.c_str(), slot.inPlaceFusedInputIdx(), elidedSrcIdx);
      slot.bumpGeneration();
      backfillCachedOutputShapes(slot, outputSlots_, totalOutputSlots_);
      return Status::OK;
    }
  }

  // ── Horizontal Parallel MatMul head execution (TVM PRs #21313, #21407, #21408) ──
  if (slot.flags.parallelMatmul.isHead) {
    Status pmStatus = Status::OK;
    if (tryExecuteParallelMatmulHead(stepIdx, externalArrays, numExt, pmStatus)) {
      return pmStatus;
    }
  }

  // ── FAST FROZEN PATH ─────────────────────────────────────────────────────
  // Once shapes are frozen and we've executed at least twice (past warmup +
  // capture), the context pool entry has valid output arrays with correct shapes
  // and allocated buffers. All we need is: refresh inputs → nullify if needed →
  // execute → write outputs. Skip shape calc, allocation, identity detection,
  // view creation, and all first-time-only setup.
  //
  // Excluded from this path (they have their own fast early returns):
  //   - Identity ops (simple alias, no execution needed)
  //   - Frozen constants (output never changes, skip execution entirely)
  //   - Fused chain heads/tails (complex multi-slot dispatch)
  // View-capable ops are handled inline: if the installed view still shares a
  // buffer with the current input, return immediately. If stale, attempt inline
  // re-creation via tryCreateViewForSlot (avoids the heavy frozen context path).
  // Only falls through to the heavy path when view creation is not possible.
  do {
    // Gate frozen fast-path at executeCount_ >= 4 to give 4 full execution
    // passes (prefill + 3 decode) before freezing. The BFS classifies
    // external non-placeholder inputs as NOT dynamic, so slots whose shapes
    // change only during prefill-to-decode aren't marked isDynamicShape.
    // With >= 2 the fast-path activates on the first step after warmup
    // closes, reusing cached outputs that may be prezero zeros. >= 4
    // matches executeSteadyState conservatism.
    //
    // CRITICAL: Skip frozen fast-path during composite replay gap execution.
    // Gap ops in compositeReplay are called via executeSlot, but their inputs
    // (embeddings, masks, positions) change every decode step. The frozen
    // fast-path reuses cached outputs from the previous execution — wrong for
    // variable inputs. tl_dspReplayActive is set by compositeReplay for gap units.
    // Triton islands handle this correctly via re-executed compiled kernels.
    if (!(!planLifecycle_.isSlotBySlot() && !frozenSlotBySlot && executeCount_ >= 4 &&
        !dspGetReplayActive() &&
        contextPool_[stepIdx] != nullptr && slot.frozenContextReady() &&
        !slot.isIdentityOp() &&
        !slot.frozenConstantSlot() &&
        !slot.fusedChain.isFusedChainHead &&
        !slot.fusedChain.isFusedChainTail &&
        !slot.flags.parallelMatmul.isHead &&
        !slot.flags.parallelMatmul.isMember &&
        !slot.flags.isDynamicShape)) {
      // Diagnostic: log why the frozen fast-path was not taken on first eligible execution
      if (DSP_DIAG_ENABLED(EXECUTE) && executeCount_ >= 4 && executeCount_ <= 5) {
        DSP_DIAG_SLOT(EXECUTE, stepIdx,
            "FF_FAST_PATH_SKIP: slot=%d op=%s frozenContextReady=%d "
            "frozenConst=%d isDynamic=%d isSlotBySlot=%d frozenSlotBySlot=%d "
            "isFusedHead=%d isFusedTail=%d isIdentity=%d executeCount=%d "
            "syncOverrideDepth=%d replayActive=%d",
            stepIdx, slot.ident.opName.c_str(),
            slot.frozenContextReady() ? 1 : 0,
            slot.frozenConstantSlot() ? 1 : 0,
            slot.flags.isDynamicShape ? 1 : 0,
            planLifecycle_.isSlotBySlot() ? 1 : 0,
            frozenSlotBySlot ? 1 : 0,
            slot.fusedChain.isFusedChainHead ? 1 : 0,
            slot.fusedChain.isFusedChainTail ? 1 : 0,
            slot.isIdentityOp() ? 1 : 0,
            executeCount_, syncOverrideDepth_,
            dspGetReplayActive() ? 1 : 0);
      }
      break;
    }

    // Log entry into super fast frozen path on first eligible execution
    if (DSP_DIAG_ENABLED(EXECUTE) && executeCount_ == 4) {
      DSP_DIAG_SLOT(EXECUTE, stepIdx,
          "FF_FAST_PATH_ENTER: slot=%d op=%s phase=%s frozenContextReady=%d "
          "executeCount=%d syncOverrideDepth=%d isViewCapable=%d",
          stepIdx, slot.ident.opName.c_str(),
          slot.slotPhase.displayName(),
          slot.frozenContextReady() ? 1 : 0,
          executeCount_, syncOverrideDepth_,
          slot.isViewCapableOp() ? 1 : 0);
    }

    if (slot.ident.opName == "assign" && slot.wiring.numInputs >= 2 &&
        slot.wiring.inputSourceIndices != nullptr && slot.wiring.inputSourceIndices[0] >= 0 &&
        slot.wiring.inputSourceIndices[0] < totalOutputSlots_ &&
        outputSlots_[slot.wiring.inputSourceIndices[0]] != nullptr &&
        outputSlots_[slot.wiring.inputSourceIndices[0]]->isView()) {
      break;
    }

    // Skip frozen fast-path for slots that DIRECTLY read from variable ext inputs.
    // Variable ext inputs (KV caches, embeddings, masks) change every decode step,
    // so the cached frozen output from the previous step is stale.
    //
    // NOTE: We check DIRECT ext input reads only, NOT transitive dependencies.
    // In composite replay, downstream slots get updated values through the slot chain
    // naturally (gap ops execute live, island replays use updated arg tables).
    // Transitive checking marks virtually ALL slots as variable-dependent in a
    // transformer model (everything is downstream of KV cache / mask), which
    // disables the frozen fast-path entirely and causes a 2.4x perf regression.
    {
      bool hasVariableExtInput = false;
      if (!externalInputIsVariable_.empty()) {
        for (int ii = 0; ii < slot.wiring.numInputs; ii++) {
          int srcIdx = slot.wiring.inputSourceIndices[ii];
          if (srcIdx < 0) {
            int extIdx = -(srcIdx + 1);
            if (extIdx < (int)externalInputIsVariable_.size() && externalInputIsVariable_[extIdx]) {
              hasVariableExtInput = true;
              break;
            }
          }
        }
      }
      if (hasVariableExtInput && !slot.isViewCapableOp()) {
        // Var-ext skip is about kernel-arg stability and does NOT apply to
        // view-capable slots: a view over a variable external MUST reach the
        // view-verify/re-mint section below every exec. Breaking out here left
        // the slot holding the PREVIOUS exec's view over a since-closed input
        // (test closes inputs per exec) — a dead view surviving into REPLAYING
        // that reads as length-0/"null slot" and feeds downstream consumers
        // stale memory (the [cast]-failure close-stress family).
        DSP_DIAG_SLOT(EXECUTE, stepIdx,
            "FF_FAST_PATH_SKIP_VAR_EXT: slot=%d op=%s has variable ext input — falling through to normal path executeCount=%d",
            stepIdx, slot.ident.opName.c_str(), executeCount_);
        break;
      }
    }

    // View-capable ops: verify the installed view still shares a buffer with
    // the current input. If the upstream gap op replaced the input array with
    // a new allocation, the view is stale and we must fall through.
    if (slot.isViewCapableOp() && slot.wiring.numInputs >= 1 && slot.wiring.numOutputs >= 1) {
      int outSi = slot.wiring.outputSlotIndices[0];
      if (outSi < 0 || outSi >= totalOutputSlots_) break;

      NDArray* currentOut = outputSlots_[outSi];
      // Resolve input0 via resolveViewInput — prefer staging buffer for
      // external inputs so views alias stable plan-owned addresses.
      int srcIdx = slot.wiring.inputSourceIndices[0];
      NDArray* input0 = resolveViewInput(srcIdx, externalArrays, numExt);
      // View is stale or missing — attempt inline re-creation using cached
      // output shapes, avoiding the heavy frozen context path below.
      //
      // IMPORTANT: sharing the same backing DataBuffer is not sufficient to
      // prove a view wrapper is still valid. reshape/permute/squeeze chains can
      // legitimately keep the same buffer while changing rank/strides/offset.
      // Recreate the expected wrapper and only reuse the existing one if it is
      // an exact duplicate of that wrapper.
      if (input0 != nullptr && slot.shapeCacheValid() &&
          !slot.shapeCache.cachedOutputShapes.empty()) {
        static thread_local std::vector<NDArray*> ffViewInputs;
        ffViewInputs.resize(slot.wiring.numInputs);
        ffViewInputs[0] = input0;
        for (int ii = 1; ii < slot.wiring.numInputs; ii++) {
          int iiSrc = slot.wiring.inputSourceIndices[ii];
          ffViewInputs[ii] = resolveViewInput(iiSrc, externalArrays, numExt);
        }

        // Fix UNKNOWN dtype in cached shape before view creation (frozen fast path)
        const LongType* ffCachedShape = slot.shapeCache.cachedOutputShapes[0];
        if (ffCachedShape != nullptr &&
            ArrayOptions::dataType(ffCachedShape) == DataType::UNKNOWN &&
            input0 != nullptr && input0->dataType() != DataType::UNKNOWN) {
          ffCachedShape = ConstantShapeHelper::getInstance().createShapeInfo(
              input0->dataType(), shape::order(ffCachedShape),
              static_cast<int>(shape::rank(ffCachedShape)),
              shape::shapeOf(const_cast<LongType*>(ffCachedShape)));
          slot.shapeCache.cachedOutputShapes[0] = ffCachedShape;
        }

        LongType ffViewOffset = 0;
        if (isExactExistingViewForSlot(
                slot, input0, ffCachedShape, ffViewInputs.data(), slot.wiring.numInputs,
                currentOut, &ffViewOffset)) {
          backfillCachedOutputShapes(slot, outputSlots_, totalOutputSlots_);
          return Status::OK;
        }

        NDArray* ffNewView = nullptr;
        ViewCreateResult ffVcr = tryCreateViewForSlot(
            stepIdx, slot, input0, ffCachedShape,
            ffViewInputs.data(), slot.wiring.numInputs,
            &ffNewView, &ffViewOffset);

        if (ffVcr == VIEW_CREATED) {
          if (currentOut != nullptr &&
              currentOut->hasValidShapeInfo() &&
              currentOut->dataBuffer() == input0->dataBuffer() &&
              currentOut->offset() == ffViewOffset &&
              ffNewView != nullptr &&
              currentOut->dataType() == ffNewView->dataType() &&
              shape::shapeEquals(currentOut->shapeInfo(), ffNewView->shapeInfo()) &&
              shape::strideEquals(currentOut->shapeInfo(), ffNewView->shapeInfo())) {
            deferredSlotDeletes_.push_back(ffNewView);  // Defer: inline delete during slot execution causes heap corruption
            backfillCachedOutputShapes(slot, outputSlots_, totalOutputSlots_);
            return Status::OK;
          }
          if (sd::Environment::getInstance().isDebug()) {
            char bffLabel[256];
            snprintf(bffLabel, sizeof(bffLabel),
                     "BEFORE_ffViewInstall_step%d_%s", stepIdx, slot.ident.opName.c_str());
            scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
                bffLabel, executeCount_);
          }
          writeOutputSlot(outSi, ffNewView, "ff-view-install");
          if (sd::Environment::getInstance().isDebug()) {
            char affLabel[256];
            snprintf(affLabel, sizeof(affLabel),
                     "AFTER_ffViewInstall_step%d_%s", stepIdx, slot.ident.opName.c_str());
            scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
                affLabel, executeCount_);
          }
          DSP_DIAG_SLOT_WRITE(outSi, slot.ident.opName.c_str(),
                              ffNewView != nullptr && ffNewView->dataBuffer() != nullptr
                                  ? ffNewView->dataBuffer()->getLenInBytes()
                                  : 0,
                              stream, "ff-view-install");
          markViewProducer(stepIdx, "ff-view-install");
          auto& ffViewCtx = *contextPool_[stepIdx];
          ffViewCtx.setOutputArray(0, ffNewView);
          ffViewCtx.setInputArray(0, input0);
          outputSlots_[outSi] = ffNewView;
          // Keep ownership metadata pointing at the new DataBuffer
          if (slotOwnership_ != nullptr) {
            slotOwnership_[outSi].dataBuffer = ffNewView->dataBuffer();
          }
          // Slot-write site: fast-frozen view install. Bump generation AFTER
          // the view has been wired into the slot array.
          slot.bumpGeneration();
          dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
          backfillCachedOutputShapes(slot, outputSlots_, totalOutputSlots_);
          return Status::OK;
        } else if (ffVcr == VIEW_OFFSET_FN_FAIL) {
          if (slot.slotPhase.isSealed()) {
            clearSealedFrozenConstantBuffers(this);
            slot.slotPhase.unseal(); slot.slotPhase.shapeCacheValid = true;  // PRIMARY: demote
          }
          break;  // fall through to normal path
        } else if (ffVcr == VIEW_STALE_EMPTY_SHAPE) {
          slot.slotPhase.reset();  // PRIMARY
          break;  // fall through to normal path
        }
        // VIEW_NOT_POSSIBLE — fall through
      }
      break;  // view-capable but couldn't handle — fall through
    }

    // Non-view-capable ops: refresh inputs → conditional nullify → execute → write outputs
    {
      auto& ffCtx = *contextPool_[stepIdx];

      // If any output slot was reclaimed into the CPU intermediate reuse pool between
      // invocations, fall through to normalExecution so exact output shapes are computed
      // (handling data-dependent shapes cleanly) and satisfied from CpuSbsReusePool.
      bool ffMissingOutput = false;
      {
        auto& ffOutsCheck = ffCtx.fastpath_out();
        for (int i = 0; i < slot.wiring.numOutputs; i++) {
          int outSi = slot.wiring.outputSlotIndices[i];
          if (outSi < 0 || outSi >= totalOutputSlots_ || outputSlots_[outSi] == nullptr ||
              i >= static_cast<int>(ffOutsCheck.size()) || ffOutsCheck[i] == nullptr) {
            ffMissingOutput = true;
            break;
          }
        }
      }
      if (ffMissingOutput) break;

      // ── Lifecycle assertion: validate context pool outputs ──
      // Only during early executions (< 4): by that point context pool outputs
      // have been validated repeatedly and are stable. This eliminates ~1000
      // pointer-check iterations per decode step in frozen steady-state.
      if (executeCount_ < 4) {
        auto& ffOuts = ffCtx.fastpath_out();
        for (int i = 0; i < slot.wiring.numOutputs && i < static_cast<int>(ffOuts.size()); i++) {
          NDArray* outArr = ffOuts[i];
          if (outArr == nullptr) continue;
          uintptr_t addr = reinterpret_cast<uintptr_t>(outArr);
          if (addr < 0x10000) {
            char msg[512];
            snprintf(msg, sizeof(msg),
                     "DSP LIFECYCLE ERROR: frozen fast-path slot %d (%s) has stale "
                     "context pool output[%d] = %p (freed NDArray). "
                     "execCount=%d shapesFrozen=%d",
                     stepIdx, slot.ident.opName.c_str(), i, (void*)outArr,
                     executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0);
            THROW_EXCEPTION(msg);
          }
          auto* sib = outArr->shapeInfoConstBuffer();
          if (sib != nullptr) {
            uintptr_t sibAddr = reinterpret_cast<uintptr_t>(sib);
            if (sibAddr < 0x10000 || sibAddr % alignof(ConstantShapeBuffer) != 0) {
              char msg[512];
              snprintf(msg, sizeof(msg),
                       "DSP LIFECYCLE ERROR: frozen fast-path slot %d (%s) context pool "
                       "output[%d] has corrupted shapeInfoConstBuffer = %p "
                       "(alignOffset=%zu). execCount=%d shapesFrozen=%d",
                       stepIdx, slot.ident.opName.c_str(), i, (void*)sib,
                       static_cast<size_t>(sibAddr % alignof(ConstantShapeBuffer)),
                       executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0);
              THROW_EXCEPTION(msg);
            }
          }
        }
      }

      bool ffClosedBuffer = false;
      for (int i = 0; i < slot.wiring.numInputs; i++) {
        int srcIdx = slot.wiring.inputSourceIndices[i];
        if (srcIdx < 0) {
          int extIdx = -(srcIdx + 1);
          if (extIdx < numExt && externalArrays[extIdx] != nullptr) {
            ffCtx.setInputArray(i, externalArrays[extIdx]);
          }
        } else if (srcIdx >= 0 && srcIdx < totalOutputSlots_) {
          if (outputSlots_[srcIdx] != nullptr) {
            NDArray* slotArr = outputSlots_[srcIdx];
            DataBuffer* db = slotArr->dataBuffer();
            // If this slot-sourced input's DataBuffer was closed (e.g., weight
            // rebound + freed between calls via associateArrayWithVariable +
            // close()), the frozen fast-path cannot be used safely — the cached
            // NDArray pointer carries a freed GPU buffer, which causes CUDA
            // error 700 (illegal memory access) in the downstream kernel.
            // Break out of the do-while to fall through to the normal execution
            // path, which will re-resolve inputs from fresh external arrays.
            if (db != nullptr && db->isClosed()) {
              DSP_DIAG_SLOT(EXECUTE, stepIdx,
                  "FF_FAST_PATH_CLOSED_BUFFER: slot=%d op=%s input[%d] "
                  "srcIdx=%d has CLOSED DataBuffer — weight freed between "
                  "replays; falling through to normal path. execCount=%d",
                  stepIdx, slot.ident.opName.c_str(), i, srcIdx, executeCount_);
              ffClosedBuffer = true;
              break;
            }
            ffCtx.setInputArray(i, slotArr);
          }
        }
      }
      if (ffClosedBuffer) break;  // exit do-while → fall through to normal path

      // Composite replay gap ops: graph replay writes device memory directly
      // without updating actuality flags (no registerSpecialUse in CUDA graph
      // replay). SlotSyncGuard handles prepare (here) + register (on scope exit).
      bool gapSync = needsSync();
      if ((executeCount_ <= 2 || executeCount_ == 4) && DSP_DIAG_ENABLED(STREAM_SYNC)) {
        DSP_DIAG_SLOT(STREAM_SYNC, stepIdx,
                      "FF_FAST_PATH_SYNC: slot=%d op=%s sync=%s reason=%s exec=%d overrideDepth=%d",
                      stepIdx, slot.ident.opName.c_str(),
                      gapSync ? "YES" : "NO", syncReason(),
                      executeCount_, syncOverrideDepth_);
      }
      ModelOptPreAmaxGuard ffPreAmaxGuard;
      SlotSyncGuard gapSyncGuard(gapSync, ffCtx.fastpath_out(), ffCtx.fastpath_in(),
                                  stepIdx, slot.ident.opName.c_str(), executeCount_);

      // Skip shape inference in frozen steady-state: outputs are already
      // allocated with correct shapes from warmup. calculateOutputShape +
      // prepareOutputs is the dominant per-op overhead (~50ms of the ~60ms
      // per-op cost on CPU). shapeFunctionOverride makes prepareOutputs
      // return immediately, bypassing shape inference and allocation.
      if (executeCount_ >= 3) {
        ffCtx.setShapeFunctionOverride(true);
      }

      // Pre-execute corruption scan: check this slot's outputs BEFORE op runs.
      if (sd::Environment::getInstance().isDebug()) {
        for (int i = 0; i < slot.wiring.numOutputs; i++) {
          int si = slot.wiring.outputSlotIndices[i];
          if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] != nullptr) {
            if (!validateSlotShapeBufferAlignment(outputSlots_[si], si,
                    "BEFORE_ff_op_execute", executeCount_)) {
              char msg[512];
              snprintf(msg, sizeof(msg),
                       "CORRUPTION_BEFORE_EXEC: slot %d (%s) output[%d] at outputSlot %d "
                       "already corrupt BEFORE op->execute. Corruption from prior op or "
                       "refreshStaleViewWrappers. execCount=%d",
                       stepIdx, slot.ident.opName.c_str(), i, si, executeCount_);
              THROW_EXCEPTION(msg);
            }
          }
        }
      }

      // Pre-execute UNKNOWN dtype guard: if any input has UNKNOWN dtype, fix it
      // from its source's cached shape. This catches residual UNKNOWN from heap
      // corruption in view refresh or stale ConstantShapeHelper entries. Without
      // this, sizeOfElement(UNKNOWN) throws inside op shape inference / prepareOutputs.
      for (int ii = 0; ii < slot.wiring.numInputs; ii++) {
        NDArray* inArr = (ii < static_cast<int>(ffCtx.fastpath_in().size()))
                             ? ffCtx.fastpath_in()[ii] : nullptr;
        if (inArr != nullptr && inArr->dataType() == DataType::UNKNOWN) {
          // Try to derive correct dtype from the slot's cached output shapes
          // of the PRODUCING slot for this input.
          int srcIdx = slot.wiring.inputSourceIndices[ii];
          DataType fixDt = DataType::FLOAT32;  // last-resort default
          if (srcIdx >= 0 && srcIdx < totalOutputSlots_) {
            // Find the producing slot for this output index
            int prodStep = dsp::findProducingStepForOutputSlot(slots_, numSlots_, srcIdx);
            if (prodStep >= 0 && !slots_[prodStep].shapeCache.cachedOutputShapes.empty()) {
              for (int oi = 0; oi < slots_[prodStep].wiring.numOutputs; oi++) {
                if (slots_[prodStep].wiring.outputSlotIndices[oi] == srcIdx &&
                    oi < static_cast<int>(slots_[prodStep].shapeCache.cachedOutputShapes.size())) {
                  auto dt = ArrayOptions::dataType(slots_[prodStep].shapeCache.cachedOutputShapes[oi]);
                  if (dt != DataType::UNKNOWN) { fixDt = dt; break; }
                }
              }
            }
          } else if (srcIdx < 0) {
            int extIdx = -(srcIdx + 1);
            if (extIdx < numExt && externalArrays[extIdx] != nullptr) {
              fixDt = externalArrays[extIdx]->dataType();
            }
          }
          const LongType* fixedSI = ConstantShapeHelper::getInstance().createShapeInfo(
              fixDt, shape::order(inArr->shapeInfo()),
              static_cast<int>(shape::rank(inArr->shapeInfo())),
              shape::shapeOf(inArr->shapeInfo()));
          inArr->setShapeInfo(const_cast<LongType*>(fixedSI));
          DSP_DIAG_SLOT(SHAPE, stepIdx,
              "INPUT_DTYPE_FIX: slot %d (%s) input[%d] had UNKNOWN dtype — corrected to %s",
              stepIdx, slot.ident.opName.c_str(), ii,
              DataTypeUtils::asString(fixDt).c_str());
        }
      }

      // Pre-execute INPUT corruption scan. The OUTPUT scan above only protects
      // this slot's outputs; an op that reads a freed/corrupt INPUT shapeInfo
      // (e.g. a prematurely-released external-input alias — see resize_nearest_neighbor)
      // otherwise faults DEEP inside the op kernel with a cryptic
      // "ConstantShapeBuffer::primary(): invalid magic" and no provenance.
      // Validate inputs at this clean DSP boundary so the producer is named.
      // Mirrors the output scan: gated on isDebug for steady-state perf, and uses
      // the crash-safe shape check so a corrupt input cannot crash the guard itself.
      if (sd::Environment::getInstance().isDebug()) {
        for (int ii = 0; ii < slot.wiring.numInputs &&
                         ii < static_cast<int>(ffCtx.fastpath_in().size()); ii++) {
          NDArray* inArr = ffCtx.fastpath_in()[ii];
          if (inArr != nullptr && !safeHasValidShapeInfo(inArr)) {
            const int srcIdx = slot.wiring.inputSourceIndices[ii];
            char msg[640];
            snprintf(msg, sizeof(msg),
                     "CORRUPTION_BEFORE_EXEC_INPUT: slot %d (%s) input[%d] has INVALID "
                     "shapeInfo BEFORE op->execute — its producer's output was freed/"
                     "corrupted before this consumer read it. arr=%p db=%s srcIdx=%d (%s) "
                     "execCount=%d",
                     stepIdx, slot.ident.opName.c_str(), ii, (void*)inArr,
                     inArr->dataBuffer() == nullptr ? "null" : "present",
                     srcIdx, srcIdx < 0 ? "EXTERNAL" : "slot-produced", executeCount_);
            THROW_EXCEPTION(msg);
          }
        }
      }

      Status ffStatus = Status::OK;
      if (shapeOnlyMode_) {
        DSP_DIAG(EXECUTE,
                 "SHAPE_ONLY: skipping op execution for slot %d (%s) [fast-frozen path]",
                 stepIdx, slot.ident.opName.c_str());
      } else {
        // Offer this producer's fused bias(+activation) epilogue to the
        // vendor primitive that executes it, exactly as the frozen-context
        // and warmup paths do.
        kernelspec::EpilogueOffer epilogueOffer;
        kernelspec::EpilogueProducer producer = kernelspec::EpilogueProducer::MATMUL;
        kernelspec::EpilogueDescriptor offered;
        NDArray* ffEpilogueOutput = ffCtx.fastpath_out().empty() ? nullptr : ffCtx.fastpath_out()[0];
        completePendingEpilogueActivation(slots_, numSlots_, stepIdx, ffEpilogueOutput);
        if (producerEpilogueOfferOf(slot, producer, offered) &&
            epilogueMembersRunNatively(slots_, numSlots_, segments_, stepIdx,
                                       kernelspec::epilogueChainMembers(offered))) {
          NDArray* ffBias = producerEpilogueBias(slot, offered, outputSlots_, externalArrays, numExt);
          NDArray* ffResidual = producerEpilogueResidual(slot, offered, outputSlots_, externalArrays, numExt);
          epilogueOffer.open(producer, offered, ffBias, ffEpilogueOutput, this, executeCount_, ffResidual);
        }
        flushPendingGgmlActMulIfNeeded_(slot, ffCtx);
        prezeroThisSlot();
        if (tryDeferActMulForGgmlQMatMul_(slots_, numSlots_, segments_,
                                          requestedOutputSlotIndices_, numRequestedOutputs_,
                                          stepIdx, slot, ffCtx)) {
          ffStatus = Status::OK;
        } else {
          NDArray* armedPreAmax = tryArmModelOptPreAmax_(slots_, numSlots_, segments_, stepIdx, slot, ffCtx);
          ffPreAmaxGuard.arm(ffCtx, armedPreAmax);
          ffPreAmaxGuard.armViewPassthrough(ffCtx, slot);
          if (!tryExecuteOutputAxis1SlicedMatmul_(slots_, numSlots_, stepIdx, slot, ffCtx, ffStatus,
                                                  [&](Context& c) { return platformExecuteSlot(slot, c); })) {
            ffStatus = platformExecuteSlot(slot, ffCtx);
          }
          ffPreAmaxGuard.finish(ffStatus);
        }
        flushPendingGgmlActMulAfterConsumer_(slot);
      }

      // Post-execute corruption scan: check this slot's outputs AFTER op runs.
      if (sd::Environment::getInstance().isDebug()) {
        for (int i = 0; i < slot.wiring.numOutputs; i++) {
          int si = slot.wiring.outputSlotIndices[i];
          if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] != nullptr) {
            if (!validateSlotShapeBufferAlignment(outputSlots_[si], si,
                    "AFTER_ff_op_execute", executeCount_)) {
              char msg[512];
              snprintf(msg, sizeof(msg),
                       "CORRUPTION_AFTER_EXEC: slot %d (%s) output[%d] at outputSlot %d "
                       "corrupted BY op->execute. This op caused the heap overrun. "
                       "execCount=%d",
                       stepIdx, slot.ident.opName.c_str(), i, si, executeCount_);
              THROW_EXCEPTION(msg);
            }
          }
        }
      }

      // Full slot scan after each op execute — catches cross-slot heap overruns.
      // Gated on isDebug() to avoid steady-state overhead.
      if (sd::Environment::getInstance().isDebug()) {
        char fsLabel[256];
        snprintf(fsLabel, sizeof(fsLabel),
                 "AFTER_ff_exec_step%d_%s", stepIdx, slot.ident.opName.c_str());
        scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
            fsLabel, executeCount_);
      }

      // registerSpecialUse handled by gapSyncGuard destructor

      auto& ffOuts = ffCtx.fastpath_out();

      // Targeted per-slot output fingerprint — active when debug+verbose
      // Only fingerprints at exec count >= 2 to avoid flooding during warmup
      if (executeCount_ >= 2 && Environment::getInstance().isDebugAndVerbose()) {
        for (int i = 0; i < slot.wiring.numOutputs && i < static_cast<int>(ffOuts.size()); i++) {
          if (ffOuts[i] != nullptr && !ffOuts[i]->isEmpty() && ffOuts[i]->lengthOf() > 0) {
            DSP_DIAG(VERIFY,
                     "DSP_FINGERPRINT exec=%d slot=%d out=%d op=%s shape=%s dtype=%s len=%lld asyncValues=true",
                     executeCount_, stepIdx, i, slot.ident.opName.c_str(),
                     ShapeUtils::shapeAsString(ffOuts[i]).c_str(),
                     DataTypeUtils::asString(ffOuts[i]->dataType()).c_str(),
                     (long long)ffOuts[i]->lengthOf());
          }
        }
      }

      for (int i = 0; i < slot.wiring.numOutputs && i < static_cast<int>(ffOuts.size()); i++) {
        if (ffOuts[i] != nullptr) {
          // Post-execution output integrity check: detect corruption from
          // the op that just ran (buffer overrun, type-size mismatch, etc.)
          if (sd::Environment::getInstance().isDebug()) {
            auto* postSib = ffOuts[i]->shapeInfoConstBuffer();
            if (postSib != nullptr) {
              uintptr_t postSibAddr = reinterpret_cast<uintptr_t>(postSib);
              if (postSibAddr % alignof(ConstantShapeBuffer) != 0) {
                char msg[512];
                snprintf(msg, sizeof(msg),
                         "DSP CORRUPTION DETECTED: slot %d (%s) output[%d] _shapeInfoBuffer=%p "
                         "is misaligned AFTER op execution (alignOffset=%zu). "
                         "The op itself corrupted this output's shape buffer. "
                         "execCount=%d shapesFrozen=%d",
                         stepIdx, slot.ident.opName.c_str(), i, (void*)postSib,
                         static_cast<size_t>(postSibAddr % alignof(ConstantShapeBuffer)),
                         executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0);
                THROW_EXCEPTION(msg);
              }
            }
          }
          int si = slot.wiring.outputSlotIndices[i];
          if (si >= 0 && si < totalOutputSlots_) {
            // In frozen steady-state, the context pool output IS the slot output —
            // same pointer every step. Skip reconcile/writeOutputSlot/diag overhead
            // when the pointer hasn't changed (the common case post-warmup).
            if (ffOuts[i] != outputSlots_[si]) {
              platformReconcileOutputActuality("fast-frozen", stepIdx, slot, ffOuts[i]);
              writeOutputSlot(si, ffOuts[i], "fast-frozen");
              DSP_DIAG_SLOT_WRITE(si, slot.ident.opName.c_str(),
                                  ffOuts[i]->dataBuffer() != nullptr
                                      ? ffOuts[i]->dataBuffer()->getLenInBytes()
                                      : 0,
                                  stream, "fast-frozen");
              outputSlots_[si] = ffOuts[i];
            }
          }
        }
      }

      if (ffStatus == Status::OK) {
        slot.bumpGeneration();
        for (int i = 0; i < slot.wiring.numOutputs; i++) {
          int si = slot.wiring.outputSlotIndices[i];
          if (si >= 0 && si < totalOutputSlots_) dirtySlotGenerations_[si] = currentDirtyGeneration_;
        }
        // Completion diagnostic for fast-frozen non-view path
        if (DSP_DIAG_ENABLED(EXECUTE) && executeCount_ == 4) {
          std::string outSlotStr;
          for (int i = 0; i < slot.wiring.numOutputs; i++) {
            if (i > 0) outSlotStr += ",";
            outSlotStr += std::to_string(slot.wiring.outputSlotIndices[i]);
          }
          DSP_DIAG_SLOT(EXECUTE, stepIdx,
              "FF_FAST_PATH_DONE: slot=%d op=%s status=OK outSlots=[%s] executeCount=%d",
              stepIdx, slot.ident.opName.c_str(), outSlotStr.c_str(), executeCount_);
        }
      } else {
        DSP_DIAG_SLOT(EXECUTE, stepIdx,
            "FF_FAST_PATH_FAIL: slot=%d op=%s status=%s (%d) executeCount=%d",
            stepIdx, slot.ident.opName.c_str(),
            dsp::dspStatusName(ffStatus), static_cast<int>(ffStatus), executeCount_);
        dspPropagateSlotError(
            stepIdx, slot,
            (std::string("fast frozen execution returned ") +
             dsp::dspStatusName(ffStatus) + " (" +
             std::to_string(static_cast<int>(ffStatus)) + ")").c_str(),
            "", "", "");
      }
      return ffStatus;
    }
  } while (false);

  // Diagnostic: normal (non-frozen-fast) execution path entry.
  // Only log during early executions to avoid per-step overhead at steady state.
  if (DSP_DIAG_ENABLED(EXECUTE) && executeCount_ <= 2) {
    DSP_DIAG_SLOT(EXECUTE, stepIdx,
        "NORMAL_EXEC_ENTRY: slot=%d op=%s phase=%s frozenContextReady=%d "
        "isIdentity=%d frozenConst=%d isDynamic=%d isViewCapable=%d "
        "executeCount=%d shapesFrozen=%d",
        stepIdx, slot.ident.opName.c_str(),
        slot.slotPhase.displayName(),
        slot.frozenContextReady() ? 1 : 0,
        slot.isIdentityOp() ? 1 : 0,
        slot.frozenConstantSlot() ? 1 : 0,
        slot.flags.isDynamicShape ? 1 : 0,
        slot.isViewCapableOp() ? 1 : 0,
        executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0);
  }

  auto discardCachedSlotArray = [&](int slotIdx, NDArray* cached, const char* tag) {
    if (cached == nullptr) return;

    // Clear the live slot before deleting to avoid a dangling pointer when
    // a shape transition forces inline replacement.
    if (outputSlots_ != nullptr &&
        slotIdx >= 0 && slotIdx < totalOutputSlots_ &&
        outputSlots_[slotIdx] == cached) {
      outputSlots_[slotIdx] = nullptr;
      if (slotOwnership_ != nullptr) {
        slotOwnership_[slotIdx].reset();
      }
    }

    // Check only exact NDArray* pointer aliasing across other live slots (matching
    // writeOutputSlot): if another slot holds the same NDArray* pointer, that slot
    // still owns the reference and will retire it when overwritten.
    // Do NOT block retirement on DataBuffer sharing (isSlotArrayShared): when a
    // data-dependent producer's shape changes on a new execution, downstream view
    // slots (reshape/squeeze/permute/slice) have not run yet and still point at the
    // previous execution's DataBuffer. Skipping deferred retirement here permanently
    // orphans the old owning NDArray in planOwnedArrays_ once those downstream views
    // update later in the same execution. Queueing into deferredSlotDeletes_ is safe
    // because flushDeferredSlotDeletes() runs at end-of-execution and retains any
    // owning array whose DataBuffer is still referenced by a live slot
    // (shouldRetainDeferredSlotArray).
    bool exactPointerShared = false;
    if (outputSlots_ != nullptr) {
      for (int j = 0; j < totalOutputSlots_; ++j) {
        if (j != slotIdx && outputSlots_[j] == cached) {
          exactPointerShared = true;
          break;
        }
      }
    }
    DataBuffer* cachedDb = cached->dataBuffer();
    const bool isProtectedWeight = cachedDb != nullptr && protectedWeightBuffers_.count(cachedDb) > 0;
    const bool dbUnsafe = cachedDb != nullptr && !cachedDb->isValid();

    if (!tl_graphExecutionActive && !exactPointerShared && !isProtectedWeight) {
      const bool owned = planOwnedArrays_.erase(cached) > 0;
      // Defer deletion until after executeSlot completes to prevent heap
      // corruption.  Inline delete here frees the NDArray memory, which the
      // allocator may immediately reuse for a subsequent op's output or
      // workspace allocation.  If the freed chunk is adjacent to a Workspace
      // object, the allocator's free-list metadata update corrupts the
      // Workspace, producing SIGSEGV in Workspace::allocateBytes with a
      // garbage `this` pointer full of ASCII string data.
      // A caller's wrapper published by an identity step is borrowed, never deleted.
      if (!dbUnsafe && (owned || !isBorrowedExternalWrapper(cached))) {
        void* oldSpecial = (cachedDb != nullptr && !cached->isView() && cachedDb->special() != nullptr)
                               ? cachedDb->special()
                               : nullptr;
        if (oldSpecial != nullptr) {
          int sealedSegStart = -1;
          for (const auto& seg : segments_) {
            const int producerOp = dsp::findSegmentOutputProducer(
                slots_, numSlots_, seg.def.startSlot, seg.def.endSlot, totalOutputSlots_, slotIdx);
            if (seg.exec.segPhase.isSealed() && producerOp >= 0) {
              sealedSegStart = seg.def.startSlot;
              break;
            }
          }
          if (sealedSegStart >= 0) {
            int dbDev = cachedDb->deviceId();
            platformPinGraphBakedAddress(oldSpecial, dbDev);
            graphPinnedAddrs_.push_back({oldSpecial, dbDev, sealedSegStart, /*externalOwned=*/false});
          }
        }
        deferredSlotDeletes_.push_back(cached);
        DSP_DIAG(MEMORY, "discardCachedSlotArray: slot=%d tag=%s deferred-delete=%p",
                 slotIdx, tag, (void*)cached);
      } else {
        DSP_DIAG(MEMORY, "discardCachedSlotArray: slot=%d tag=%s borrowedOrUnsafe=%p dbUnsafe=%d",
                 slotIdx, tag, (void*)cached, dbUnsafe ? 1 : 0);
      }
    } else {
      DSP_DIAG(MEMORY, "discardCachedSlotArray: slot=%d tag=%s preserved=%p capturing=%d exactShared=%d protected=%d",
               slotIdx, tag, (void*)cached,
               tl_graphExecutionActive ? 1 : 0, exactPointerShared ? 1 : 0, isProtectedWeight ? 1 : 0);
    }

    if (slotIdx >= 0 && slotIdx < totalOutputSlots_) {
      outputSlots_[slotIdx] = nullptr;
    }
  };

  auto validateReusableSlotArray = [&](int slotIdx, NDArray* cached,
                                       const char* tag) -> NDArray* {
    if (cached == nullptr) return nullptr;

    // Stale views (destructed NDArrays still referenced via dangling pointers)
    // have _shapeInfo == nullptr. Use safeHasValidShapeInfo to catch +1 byte
    // _shapeInfoBuffer corruption without crashing.
    if (!safeHasValidShapeInfo(cached)) return nullptr;
    auto* db = cached->dataBuffer();
    // An empty array has no elements to store, so it may have no buffer at all.
    bool invalid = db == nullptr ? !cached->isEmpty() : (db->isClosed() || !db->isValid());
    // A plan-owned shape pre-pass placeholder (metadata-only: neither primary nor special
    // storage) takes its payload in place on its slot's first execution, through the same lazy
    // contract the pre-pass's control materialization applies (phaseShapeInferenceOnly): the
    // wrapper, and so every pointer a frozen plan holds to it, stays the same. The platform check
    // below would reject it only during the plan's first executions, but a slot can first execute
    // later -- a Switch branch stays dead until its predicate flips -- and reusing the wrapper as
    // it is would install an output with no storage. Borrowed wrappers, views and offset arrays
    // never acquire fabricated storage. During the plan's first executions the placeholder is a
    // cache miss instead (the platform check rejects it), so the allocator replaces it: that is
    // where first-pass buffer coloring gives the slot shared storage (colorMap_.reuseWarmup /
    // recordWarmup), which a payload materialized here would pre-empt.
    if (!invalid && executeCount_ > 1 && db != nullptr && !cached->isEmpty() && db->primary() == nullptr &&
        db->special() == nullptr && planOwnedArrays_.count(cached) > 0 && !cached->isView() &&
        cached->offset() == 0) {
#if defined(SD_BACKEND_TYPE_CPU)
      db->allocatePrimary();
#else
      db->allocateSpecial();
      if (db->primary() == nullptr) db->allocatePrimary();
#endif
      DSP_DIAG_SLOT(MEMORY, stepIdx,
                    "PLACEHOLDER_PAYLOAD_MATERIALIZED: slot %d (%s) tag=%s arr=%p db=%p exec=%d",
                    slotIdx, slot.ident.opName.c_str(), tag, (void*)cached, (void*)db, executeCount_);
    }
    // A reusable CUDA output can be structurally valid yet belong to the
    // device used by an earlier segment. Check provenance during warmup/
    // first-decode, when a segment device transition is expected; later
    // executions keep the hot path free of per-slot cudaGetDevice calls.
    // During first-pass warmup (executeCount_ == 0), a payload-less metadata-only shape-prepass
    // placeholder for a warmup-color-eligible slot must miss cache so step 3 allocates/reuses
    // shared color storage via colorMap_.reuseWarmup / recordWarmup instead of materializing an
    // uncolored dedicated buffer inside CPU's platformValidateReusableSlotBuffer (matching CUDA
    // and Vulkan, whose platformValidateReusableSlotBuffer already returns false on null payload).
    bool platformInvalid = false;
    if (!invalid && executeCount_ == 0 &&
        (planLifecycle_.isSlotBySlot() || planLifecycle_.isShapesFrozen()) &&
        !tl_graphExecutionActive && !dspGetReplayActive() &&
        slotIdx >= 0 && slotIdx < totalOutputSlots_ && colorMap_.warmupEligible(slotIdx) &&
        db != nullptr && !cached->isEmpty() && db->primary() == nullptr && db->special() == nullptr &&
        planOwnedArrays_.count(cached) > 0 && !cached->isView() && cached->offset() == 0) {
      invalid = true;
      platformInvalid = true;
    }
    if (!invalid && executeCount_ <= 1 &&
        !platformValidateReusableSlotBuffer(cached)) {
      invalid = true;
      platformInvalid = true;
    }
    // Ext-fed view slots: the cached wrapper is only current while the
    // EXTERNAL it aliases is still the same DataBuffer OBJECT. When the
    // borrower closed + re-supplied that input (close-stress tests, decode
    // array churn), the cached view survives over the dead buffer — reading
    // as a stale/length-0 view in REPLAYING and feeding downstream consumers
    // freed memory. Compare object identity against the CURRENT external:
    // same object → reuse (stable weights/decode unchanged, zero cost);
    // different object → re-mint over the live input. Blanket re-mint is
    // WRONG (breaks frozen baked-address contracts — 9F/19E regression).
    if (!invalid && slot.isViewCapableOp() && slot.wiring.numInputs >= 1 &&
        slot.wiring.inputSourceIndices[0] < 0) {
      int viewExtIdx = -(slot.wiring.inputSourceIndices[0] + 1);
      if (viewExtIdx >= 0 && viewExtIdx < numExt &&
          externalArrays[viewExtIdx] != nullptr) {
        auto* curDb = externalArrays[viewExtIdx]->dataBuffer();
        if (curDb != nullptr && db != curDb) {
          invalid = true;
        }
      }
    }

    if (!invalid) return cached;

    // View-capable ops legitimately recreate their output wrapper on each
    // execution. When the upstream input buffer changes (fresh placeholder feed
    // or an earlier view in the chain being rebuilt), the previously cached
    // wrapper can point at a closed DataBuffer by the time Step 3 reaches it.
    // Treat that as a cache miss and let the view-install path below recreate
    // the wrapper from current inputs.
    //
    // CONST_GEN ops (min_max_datatype, shape_of, ones_as, etc.) produce
    // deterministic constant outputs. During executeCount_==0 (shape-only or
    // first warmup pass), the output NDArray may be allocated with shape info
    // but no DataBuffer (the op body wasn't executed, or the allocation took
    // the empty-scalar path). At executeCount_==1 the cached array has
    // db==nullptr — treat as cache miss so the op re-executes and populates
    // the buffer. This is safe because CONST_GEN outputs are input-independent.
    if (platformInvalid ||
        slot.isViewCapableOp() ||
        slot.flags.outputShapeDependsOnInputValues ||
        slot.hasOpTrait(sd::ops::OP_TRAIT_CONSTANT_GENERATION) ||
        executeCount_ == 0) {
      // View-capable ops recreate their output wrapper each step.
      // Value-dependent ops (Where, NonZero) produce variable-length output
      // that can be empty (null DataBuffer) one step and non-empty the next.
      // CONST_GEN ops may have null DataBuffer from shape-only warmup pass.
      // In all cases, a stale/empty cached output is a normal cache miss —
      // drop it and let the allocation path below create a fresh one.
      DSP_DIAG_SLOT(MEMORY, stepIdx,
          "STALE_REBUILD: slot %d (%s) dropping stale cached output tag=%s "
          "arr=%p db=%p valid=%d closed=%d exec=%d",
          slotIdx, slot.ident.opName.c_str(), tag,
          (void*)cached, (void*)db,
          db != nullptr && db->isValid() ? 1 : 0,
          db != nullptr && db->isClosed() ? 1 : 0,
          executeCount_);
      // The snapshot captured this slot's old address; the plan itself is
      // replacing the wrapper here, so the old entry must not later be
      // reported as cross-segment pointer drift.
      invalidateSnapshotForSlot(slotIdx);
      discardCachedSlotArray(slotIdx, cached, tag);
      return nullptr;
    }

    // An empty output owns no storage, so a null DataBuffer is its normal
    // state, not a freed one. The caller's shape check keeps it while the
    // output stays empty and replaces it once the output grows.
    if (db == nullptr && cached->lengthOf() == 0) return cached;

    // A freed/closed DataBuffer at a bound slot is an invariant violation.
    // Slots are immutable once bound; if the backing buffer was freed while
    // still referenced by a slot, that is a lifetime-management bug in the
    // plan or its owner — not something we should silently paper over by
    // discarding the cached array and allocating a replacement.
    DSP_THROW(MEMORY,
             "NativeDynamicShapePlan: stale/closed DataBuffer at bound slot %d (%s) tag=%s "
             "arr=%p db=%p valid=%d closed=%d len=%lld exec=%d. "
             "Slots are immutable once bound; a freed backing buffer indicates a "
             "lifetime-management bug — fix the owner of this DataBuffer.",
             slotIdx, slot.ident.opName.c_str(), tag, (void*)cached, (void*)db,
             db != nullptr && db->isValid() ? 1 : 0,
             db != nullptr && db->isClosed() ? 1 : 0,
             (long long)cached->lengthOf(), executeCount_);
    return nullptr;  // unreachable
  };

  // ── Fast path: identity ops ──────────────────────────────────────────────
  if (slot.isIdentityOp() && slot.wiring.numInputs == 1 && slot.wiring.numOutputs >= 1) {
    int srcIdx = slot.wiring.inputSourceIndices[0];
    NDArray* input = nullptr;
    if (srcIdx >= 0) {
      input = outputSlots_[srcIdx];
    } else {
      int extIdx = -(srcIdx + 1);
      if (extIdx < numExt) input = externalArrays[extIdx];
    }
    if (input != nullptr) {
      for (int i = 0; i < slot.wiring.numOutputs; i++) {
        int si = slot.wiring.outputSlotIndices[i];
        if (si >= 0 && si < totalOutputSlots_) {
          writeOutputSlot(si, input, "identity-alias");  // expected: alias, not new allocation
          DSP_DIAG_SLOT_WRITE(si, slot.ident.opName.c_str(),
                              input != nullptr && input->dataBuffer() != nullptr
                                  ? input->dataBuffer()->getLenInBytes()
                                  : 0,
                              stream, "identity-alias");
        }
      }
      platformLogSlotOutput(stepIdx, slot.ident.opName.c_str(), "IDENTITY",
                            slot.wiring.outputSlotIndices, slot.wiring.numOutputs);
      // Slot-write site: identity alias. Even though no kernel ran, the slot's
      // output NDArray pointer has just been (re)assigned, so any stale-read
      // check would need to see a fresh generation.
      slot.bumpGeneration();
      backfillCachedOutputShapes(slot, outputSlots_, totalOutputSlots_);
      return Status::OK;
    }
  }

  // ── Frozen constant optimization ──────────────────────────────────────────
  // Skip frozen constant slots from executeCount_ >= 1 onward (detectFrozenConstants()
  // runs at the end of warmup when executeCount_ becomes 1 and validates every frozen
  // slot's outputs), or on executeCount_ == 0 when pre-seeded from a sibling shape
  // plan's verified pure-constant snapshot. The allOutputsPopulated and
  // frozenOutputPtrs checks below ensure stale or reallocated buffers always fall
  // through to re-execute.
  if (slot.frozenConstantSlot() &&
      ((!planLifecycle_.isSlotBySlot() && executeCount_ >= 1) || isPlanPureConstantSeeded(this))) {
    if (slot.deadFrozenIntermediate) {
      DSP_DIAG(VERIFY, "SLOT_EXEC step=%d op=%s [SKIPPED:dead-frozen-intermediate]", stepIdx,
               slot.ident.opName.c_str());
      return Status::OK;
    }
    // Verify all outputs are populated before skipping. If outputSlots_[si]
    // is null (first execution), fall through to execute the slot so
    // downstream consumers get a valid array.
    bool allOutputsPopulated = true;
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      int si = slot.wiring.outputSlotIndices[o];
      if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] == nullptr) {
        allOutputsPopulated = false;
        break;
      }
    }
    if (allOutputsPopulated) {
      // ── Frozen buffer invariant check ─────────────────────────────────
      // A frozen constant's buffer was populated during warmup and must remain
      // valid for the entire plan lifetime. If ANY output has a null or closed
      // DataBuffer, the freeze classification was wrong or something
      // deallocated the buffer. Throw — no fallback.
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        int si = slot.wiring.outputSlotIndices[o];
        if (si < 0 || si >= totalOutputSlots_) continue;
        NDArray* arr = outputSlots_[si];
        if (arr == nullptr) continue;  // shouldn't happen (allOutputsPopulated), belt-and-suspenders
        auto* db = arr->dataBuffer();
        if (db == nullptr || db->isClosed()) {
          DSP_THROW(EXECUTE,
              "FROZEN_BUFFER_INVALID: step=%d (%s) outputSlot=%d has %s DataBuffer. "
              "Frozen constants must have valid buffers for the plan's lifetime. "
              "This means either: (1) something deallocated a frozen buffer, "
              "(2) the freeze classification was wrong, or "
              "(3) an in-place op overwrote the buffer despite protection. "
              "execCount=%d numSlots=%d",
              stepIdx, slot.ident.opName.c_str(), si,
              db == nullptr ? "null" : "closed",
              executeCount_, numSlots_);
        }
      }

      // ── Buffer reallocation detection ─────────────────────────────────
      // If any output's primary buffer pointer changed since freeze time, the
      // buffer was reallocated and the frozen value is gone. Fall through to
      // re-execute the slot so the output is repopulated with correct data.
      //
      // This fixes rank/size/size_at/shape_of returning 0 on CPU: these ops
      // are classified as frozen constants but their output buffers can be
      // reallocated between the warmup execution and subsequent decode steps.
      // Without this check the skip path returns Status::OK with a zeroed buffer.
      bool frozenPtrChanged = false;
      if (!slot.frozenOutputPtrs.empty()) {
        for (int o = 0; o < slot.wiring.numOutputs && o < (int)slot.frozenOutputPtrs.size(); o++) {
          int si = slot.wiring.outputSlotIndices[o];
          if (si < 0 || si >= totalOutputSlots_) continue;
          NDArray* arr = outputSlots_[si];
          if (arr == nullptr || arr->dataBuffer() == nullptr) continue;
          void* currentPtr = arr->dataBuffer()->primary();
          void* currentSpecial = arr->dataBuffer()->special();
          void* frozenPtr  = slot.frozenOutputPtrs[o];
          const bool unmaterialized =
              !arr->isEmpty() && currentPtr == nullptr && currentSpecial == nullptr;
          if (unmaterialized || (frozenPtr != nullptr && currentPtr != frozenPtr)) {
            DSP_DIAG(SHAPE,
                "FROZEN_PTR_CHANGED: step=%d (%s) output[%d] (outputSlot=%d) "
                "primary ptr changed: frozen=%p current=%p unmaterialized=%d — re-executing slot to repopulate. "
                "execCount=%d",
                stepIdx, slot.ident.opName.c_str(), o, si,
                frozenPtr, currentPtr, unmaterialized ? 1 : 0, executeCount_);
            frozenPtrChanged = true;
            break;
          }
        }
        if (frozenPtrChanged) {
          // Update the frozen pointer snapshot so subsequent steps use the new ptr
          for (int o = 0; o < slot.wiring.numOutputs && o < (int)slot.frozenOutputPtrs.size(); o++) {
            int si = slot.wiring.outputSlotIndices[o];
            if (si < 0 || si >= totalOutputSlots_) continue;
            NDArray* arr = outputSlots_[si];
            if (arr != nullptr && arr->dataBuffer() != nullptr) {
              slot.frozenOutputPtrs[o] = arr->dataBuffer()->primary();
            }
          }
          // Fall through to normal execution (do NOT return here)
        }
      }

      if (!frozenPtrChanged) {
        DSP_DIAG(VERIFY, "SLOT_EXEC step=%d op=%s [SKIPPED:frozen-const]", stepIdx, slot.ident.opName.c_str());
        backfillCachedOutputShapes(slot, outputSlots_, totalOutputSlots_);
        return Status::OK;
      }
    } else {
      // Frozen constant with null output — this should never happen post-warmup.
      // detectFrozenConstants runs at executeCount_==1, and warmup populates all
      // outputs. If we get here, the slot was incorrectly classified as frozen
      // before its outputs were populated.
      DSP_THROW(EXECUTE,
          "FROZEN_NULL_OUTPUT: step=%d (%s) is frozenConstantSlot but has null output "
          "at executeCount=%d. detectFrozenConstants must run AFTER warmup populates "
          "all outputs. This indicates a lifecycle ordering bug.",
          stepIdx, slot.ident.opName.c_str(), executeCount_);
    }
    // If we reach here: allOutputsPopulated && frozenPtrChanged — fall through
    // to normal slot execution below (buffer was reallocated, must re-execute).
  }

  // ── Fused chain tail skip ─────────────────────────────────────────────────
  if (slot.fusedChain.isFusedChainTail) {
    DSP_DIAG(EXECUTE, "FUSED_TAIL_SKIP: step=%d op=%s chainSlot0=%d chainLen=%d — returning OK without execution",
             stepIdx, slot.ident.opName.c_str(),
             slot.fusedChain.fusedChainSlots[0], slot.fusedChain.fusedChainLength);
    return Status::OK;
  }

  // (The epilogue-elided member skip runs ahead of the FAST FROZEN PATH.)

  // ── Fused chain head dispatch + frozen context block ───────────────────────
  // Wrapped in do/while(false) so break exits to normalExecution below.
  do {
#if NOT_EXCLUDED(OP_fused_elementwise_chain)
  if (slot.fusedChain.isFusedChainHead && slot.fusedChain.fusedChainLength >= 2) {
    const int chainLength = slot.fusedChain.fusedChainLength;
    if (chainLength > MAX_FUSED_CHAIN) {
      DSP_DIAG(EXECUTE, "fused chain at head step=%d has %d members; chain metadata holds at most %d",
               stepIdx, chainLength, MAX_FUSED_CHAIN);
      recordPlanFailureIfMissing(
          Status::BAD_INPUT,
          "fused chain at head slot " + std::to_string(stepIdx) + " (" + slot.ident.opName +
              ") has " + std::to_string(chainLength) + " members (max " + std::to_string(MAX_FUSED_CHAIN) + ")");
      return Status::BAD_INPUT;
    }
    for (int ci = 0; ci < chainLength; ci++) {
      const int chainSlotIdx = slot.fusedChain.fusedChainSlots[ci];
      if (chainSlotIdx < 0 || chainSlotIdx >= numSlots_ || slots_[chainSlotIdx].wiring.numOutputs < 1) {
        DSP_DIAG(EXECUTE, "invalid fused chain slot %d at member %d for head step=%d", chainSlotIdx, ci, stepIdx);
        recordPlanFailureIfMissing(
            Status::BAD_INPUT,
            "invalid fused chain slot " + std::to_string(chainSlotIdx) + " at member " + std::to_string(ci) +
                " for head slot " + std::to_string(stepIdx) + " (" + slot.ident.opName + ")");
        return Status::BAD_INPUT;
      }
    }
    // From here on the head and its tails execute as ordinary slots. Used when
    // the live operands fall outside what the fused kernel computes exactly
    // like the members' eager ops.
    auto defuseChain = [&](const char* reason) {
      DSP_DIAG(FUSION,
               "FUSED_CHAIN_DEFUSE step=%d op=%s chainLen=%d reason=%s — executing the members one by one",
               stepIdx, slot.ident.opName.c_str(), chainLength, reason);
      for (int ci = 0; ci < chainLength; ci++) {
        slots_[slot.fusedChain.fusedChainSlots[ci]].fusedChain.isFusedChainTail = false;
      }
      slot.fusedChain.clearHead();
    };

    // 1. The chain value enters at the head's input 0; FusionPass fuses no
    //    other head.
    const int primarySrcIdx = slot.wiring.numInputs > 0 ? slot.wiring.inputSourceIndices[0] : INT32_MIN;
    NDArray* primaryInput =
        resolveInputSourceArray(primarySrcIdx, outputSlots_, totalOutputSlots_, externalArrays, numExt);
    if (primaryInput == nullptr) {
      DSP_DIAG_SLOT(EXECUTE, stepIdx, "NULL fused head input for slot %d (%s), primarySrcIdx=%d",
                stepIdx, slot.ident.opName.c_str(), primarySrcIdx);
      recordPlanFailureIfMissing(
          Status::BAD_INPUT,
          "NULL fused chain primary input for slot " + std::to_string(stepIdx) + " (" +
              slot.ident.opName + "), primarySrcIdx=" + std::to_string(primarySrcIdx));
      return Status::BAD_INPUT;
    }

    // 2. Each binary member reads its operand from the source FusionPass
    //    recorded. The operand must leave the member's eager output in the chain
    //    value's shape, which is the only shape the fused kernel writes.
    sd::ops::helpers::FusedElemOp fusedOps[MAX_FUSED_CHAIN];
    NDArray* secondaryInputs[MAX_FUSED_CHAIN] = {};
    bool secondaryIsConstant[MAX_FUSED_CHAIN] = {};
    const char* operandViolation = nullptr;
    for (int ci = 0; ci < chainLength && operandViolation == nullptr; ci++) {
      fusedOps[ci] = static_cast<sd::ops::helpers::FusedElemOp>(slot.fusedChain.fusedChainOpCodes[ci]);
      if (!sd::ops::helpers::isBinaryFusedOp(fusedOps[ci])) continue;
      if (slot.fusedChain.fusedChainSecondaryPolicy[ci] == FUSED_SECONDARY_CONSTANT) {
        // No wired array: FusionPass's resolveFusedMember already captured
        // this member's secondary (e.g. relu6's threshold) as a per-member
        // constant at fuse time. Nothing to resolve or policy-check against
        // a live array.
        secondaryIsConstant[ci] = true;
        continue;
      }
      secondaryInputs[ci] = resolveInputSourceArray(slot.fusedChain.fusedChainSecondaryInputSources[ci],
                                                    outputSlots_, totalOutputSlots_, externalArrays, numExt);
      operandViolation = secondaryInputs[ci] == nullptr
                             ? "binary member operand is not available"
                             : fusedOperandPolicyViolation(slot.fusedChain.fusedChainSecondaryPolicy[ci],
                                                           secondaryInputs[ci], primaryInput);
    }
    if (operandViolation != nullptr) {
      defuseChain(operandViolation);
      break;  // → normalExecution
    }
    const double* clipMin = slot.fusedChain.fusedChainHasClip ? &slot.fusedChain.fusedChainClipMin : nullptr;
    const double* clipMax = slot.fusedChain.fusedChainHasClip ? &slot.fusedChain.fusedChainClipMax : nullptr;
    const double* secondaryConstants = slot.fusedChain.fusedChainSecondaryConstant;
    {
      // The output takes the chain value's shape and dtype, so the chain value
      // stands in for it until the output is resolved.
      const std::string unsupported = sd::ops::helpers::fusedChainUnsupportedReason(
          primaryInput, primaryInput, fusedOps, chainLength, secondaryInputs, clipMin, clipMax,
          secondaryIsConstant, secondaryConstants);
      if (!unsupported.empty()) {
        defuseChain(unsupported.c_str());
        break;  // → normalExecution
      }
    }

    // 3. Chain outputs are dense C-order in the chain value's shape and dtype.
    //    The chain value may be a strided view whose strides do not describe a
    //    fresh buffer of its length.
    const int lastSlotIdx = slot.fusedChain.fusedChainSlots[chainLength - 1];
    const int lastOutputSlotIdx = slots_[lastSlotIdx].wiring.outputSlotIndices[0];
    if (lastOutputSlotIdx < 0 || lastOutputSlotIdx >= totalOutputSlots_) {
      DSP_DIAG(EXECUTE, "invalid output slot index for fused chain tail slot %d", lastSlotIdx);
      recordPlanFailureIfMissing(
          Status::BAD_INPUT,
          "invalid output slot index " + std::to_string(lastOutputSlotIdx) +
              " for fused chain tail slot " + std::to_string(lastSlotIdx) + " (head " +
              std::to_string(stepIdx) + ")");
      return Status::BAD_INPUT;
    }
    const bool outputEmpty = primaryInput->isEmpty();
    const DataType primaryDt = primaryInput->dataType();
    const int primaryRank = primaryInput->rankOf();
    const LongType* primaryShape = primaryInput->shapeOf();
    LongType* outputShapeInfo = nullptr;
    if (!outputEmpty) {
      if (shape::isDenseRowMajor(primaryInput->shapeInfo()) && primaryInput->ordering() == 'c' &&
          !ArrayOptions::isView(primaryInput->shapeInfo())) {
        outputShapeInfo = const_cast<LongType*>(primaryInput->shapeInfo());
      } else if (!slots_[lastSlotIdx].shapeCache.cachedOutputShapes.empty()) {
        const LongType* cached = slots_[lastSlotIdx].shapeCache.cachedOutputShapes[0];
        if (cached != nullptr && !ArrayOptions::isView(cached) &&
            !shape::isEmpty(const_cast<LongType*>(cached)) &&
            ArrayOptions::dataType(cached) == primaryDt && shape::order(cached) == 'c' &&
            shape::rank(cached) == primaryRank && shape::isDenseRowMajor(cached)) {
          const LongType* cDims = shape::shapeOf(cached);
          bool dimsMatch = true;
          for (int d = 0; d < primaryRank; ++d) {
            if (cDims[d] != primaryShape[d]) { dimsMatch = false; break; }
          }
          if (dimsMatch) outputShapeInfo = const_cast<LongType*>(cached);
        }
      }
    }
    if (outputShapeInfo == nullptr) {
      if (outputEmpty) {
        std::vector<LongType> emptyDims(primaryShape, primaryShape + primaryRank);
        outputShapeInfo = ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(primaryDt, emptyDims);
      } else {
        outputShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(
            primaryDt, 'c', primaryRank, const_cast<LongType*>(primaryShape));
      }
    }
    if (outputShapeInfo != nullptr) {
      if (slots_[lastSlotIdx].shapeCache.cachedOutputShapes.empty()) {
        slots_[lastSlotIdx].shapeCache.cachedOutputShapes.push_back(outputShapeInfo);
      } else {
        slots_[lastSlotIdx].shapeCache.cachedOutputShapes[0] = outputShapeInfo;
      }
    }
    auto matchesChainOutput = [&](NDArray* array) {
      return array->isEmpty() == outputEmpty && shape::shapeEquals(array->shapeInfo(), outputShapeInfo) &&
             array->dataType() == primaryDt &&
             (outputEmpty || (array->ordering() == shape::order(outputShapeInfo) &&
                              shape::strideEquals(array->shapeInfo(), outputShapeInfo)));
    };

    // 4. Allocate/reuse output for the LAST chain slot

    NDArray* output = outputSlots_[lastOutputSlotIdx];
    if (output != nullptr && !output->isEmpty()) {
      // Same buffer checks as any reused slot output: a closed buffer is a
      // lifetime bug, and during warmup a buffer left on another segment's
      // device is replaced.
      output = validateReusableSlotArray(lastOutputSlotIdx, output, "fused-chain-output");
    }
    if (output != nullptr && !matchesChainOutput(output)) {
      // Transitively check the head slot AND all chain slots for any
      // external input or isDynamicShape upstream. The BFS helper walks
      // the full dependency graph so it catches chains like:
      //   fused_head <- intermediate <- ext[N]
      bool hasDynamicUpstream = hasTransitiveDynamicUpstream(
          slots_, numSlots_, stepIdx);
      for (int ci = 0; ci < chainLength && !hasDynamicUpstream; ci++) {
        hasDynamicUpstream = hasTransitiveDynamicUpstream(
            slots_, numSlots_, slot.fusedChain.fusedChainSlots[ci]);
      }

      if (executeCount_ <= 1 || hasDynamicUpstream || inShapeChangeWarmup_) {
        // Warmup (execCount 0 = prefill, 1 = first decode) or dynamic
        // upstream: shape drift expected. Reassign.
        DSP_DIAG_SLOT(SHAPE, lastSlotIdx,
            "fused-chain-reassign: slot %d shape changed "
            "(execCount=%d dynamicUpstream=%d shapeChangeWarmup=%d) — replacing",
            lastSlotIdx, executeCount_, hasDynamicUpstream ? 1 : 0,
            inShapeChangeWarmup_ ? 1 : 0);
        // Must use discardCachedSlotArray to erase from planOwnedArrays_
        // before deleting — raw delete leaves a ghost pointer that causes
        // heap corruption when malloc reuses the freed chunk.
        // Plan-managed replacement: retire the stale snapshot address.
        invalidateSnapshotForSlot(lastOutputSlotIdx);
        discardCachedSlotArray(lastOutputSlotIdx, output, "fused-chain-reassign");
        output = nullptr;
        if (sd::Environment::getInstance().isDebug()) {
          char fcDelLabel[256];
          snprintf(fcDelLabel, sizeof(fcDelLabel),
                   "AFTER_fusedChainDelete_slot%d", lastOutputSlotIdx);
          scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
              fcDelLabel, executeCount_);
        }
        auto& lastSlot = slots_[lastSlotIdx];
        lastSlot.slotPhase.reset();  // PRIMARY
        lastSlot.shapeCache.cachedOutputShapes.clear();
        // Only mark as permanently dynamic if genuinely dynamic upstream.
        if (hasDynamicUpstream) {
          const bool tailPromoted = lastSlot.markDynamicShape();
          const bool headPromoted = slot.markDynamicShape();
          if (tailPromoted || headPromoted) {
            refreshDynamicSegmentBoundaryAnalysis();
          }
        }
      } else {
        DSP_THROW(SHAPE,
                 "NativeDynamicShapePlan: fused-chain slot reassignment on shape drift "
                 "is forbidden post-warmup at slot %d (%s) — output shape changed but "
                 "chain has no dynamic upstream (execCount=%d hasDynamicUpstream=%d). "
                 "This indicates heap corruption or a missing isDynamicShape flag.",
                 lastSlotIdx, slot.ident.opName.c_str(), executeCount_,
                 hasDynamicUpstream ? 1 : 0);
      }
    }
    const bool ctorNullifyFused = sd::graph::dspHasDeviceMemory();
    if (output == nullptr) {
      const bool firstPassColorFused = executeCount_ == 0 &&
          (planLifecycle_.isSlotBySlot() || planLifecycle_.isShapesFrozen()) &&
          !tl_graphExecutionActive && !dspGetReplayActive() &&
          colorMap_.warmupEligible(lastOutputSlotIdx)
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
          && !isCpuSbsReusePoolActive()
#endif
          ;
      const int allocDeviceFused = firstPassColorFused ? dspGetCurrentDevice() : -1;
      void* allocStreamFused = firstPassColorFused ? dspGetExecutionStream() : nullptr;
      if (firstPassColorFused && allocStreamFused == nullptr) allocStreamFused = dspStreamPtrToValue(stream);
      if (firstPassColorFused) {
        for (int ci = 0; ci < chainLength; ++ci) {
          if (secondaryInputs[ci] == nullptr) continue;
          const int src = slot.fusedChain.fusedChainSecondaryInputSources[ci];
          colorMap_.noteWarmupRead(src, secondaryInputs[ci], allocDeviceFused, allocStreamFused);
        }
        output = colorMap_.reuseWarmup(lastOutputSlotIdx, stepIdx, outputShapeInfo,
                                       allocDeviceFused, allocStreamFused,
                                       warmupAncestors(stepIdx), outputSlots_);
      }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
      if (output == nullptr && !firstPassColorFused && !outputEmpty &&
          !DataTypeUtils::isS(primaryInput->dataType())) {
        output = takeFromCpuSbsReusePool(outputShapeInfo, primaryInput->dataType(), ctorNullifyFused);
      }
#endif
      if (output == nullptr) {
        // Published through writeOutputSlot so the plan owns (and later frees) it.
        output = new NDArray(outputShapeInfo, true, LaunchContext::defaultContext(), ctorNullifyFused);
        if (firstPassColorFused) {
          colorMap_.recordWarmup(lastOutputSlotIdx, output, allocDeviceFused, allocStreamFused);
        }
      }
      writeOutputSlot(lastOutputSlotIdx, output, "fused-chain-output-alloc");
    }

    // 5. Call fused kernel
    {
      // Dump fused chain dispatch details
      for (int ci = 0; ci < slot.fusedChain.fusedChainLength; ci++) {
        DSP_DIAG(EXECUTE, "FUSED_CHAIN_DISPATCH step=%d op=%s ci=%d fusedOp=%d secondary=%p inputLen=%lld",
                 stepIdx, slot.ident.opName.c_str(), ci, (int)fusedOps[ci],
                 (void*)secondaryInputs[ci], (long long)primaryInput->lengthOf());
      }
    }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU)
    // Pure CPU fusedElementwiseChain executes directly without compiling a per-call program,
    // so operandSourceTypes is ignored; avoid per-call constantSourceAdmissionReason graph walks.
    LaunchContext* lc = LaunchContext::defaultContext();
    sd::ops::helpers::fusedElementwiseChain(
        primaryInput, output, fusedOps, chainLength, secondaryInputs, clipMin, clipMax, lc,
        secondaryIsConstant, secondaryConstants, nullptr);
#else
    // Each operand's class as this plan states it everywhere else (the check
    // describeSlot keys a recorded segment's values by, and platformExecuteSlot
    // lends a slot-by-slot op): shared by every execution, or runtime data. The
    // secondary is classified at the member input FusionPass read it from.
    auto operandSource = [&](int slotIdx, int inputIdx) -> int8_t {
      return sd::kernelspec::constantSourceAdmissionReason(slots_, slotIdx, inputIdx).empty()
                 ? static_cast<int8_t>(SOURCE_CONSTANT)
                 : static_cast<int8_t>(SOURCE_PLACEHOLDER);
    };
    int8_t operandSources[1 + MAX_FUSED_CHAIN] = {};
    operandSources[0] = operandSource(stepIdx, 0);
    for (int ci = 0; ci < chainLength; ci++) {
      if (secondaryInputs[ci] == nullptr) continue;
      const int memberIdx = slot.fusedChain.fusedChainSlots[ci];
      const NativeSlot& member = slots_[memberIdx];
      const int src = slot.fusedChain.fusedChainSecondaryInputSources[ci];
      int memberInput = -1;
      for (int i = 0; i < member.wiring.numInputs && memberInput < 0; i++)
        if (member.wiring.inputSourceIndices[i] == src) memberInput = i;
      if (memberInput < 0)
        DSP_THROW(FUSION,
                  "fused chain head step=%d: member %d (slot %d) has no input reading its recorded secondary source %d",
                  stepIdx, ci, memberIdx, src);
      operandSources[1 + ci] = operandSource(memberIdx, memberInput);
    }
    LaunchContext* lc = LaunchContext::defaultContext();
    sd::ops::helpers::fusedElementwiseChain(
        primaryInput, output, fusedOps, chainLength, secondaryInputs, clipMin, clipMax, lc,
        secondaryIsConstant, secondaryConstants, operandSources);
#endif


    // 6. Register result at all chain slots' output indices
    writeOutputSlot(lastOutputSlotIdx, output, "fused-chain-head");
    DSP_DIAG_SLOT_WRITE(lastOutputSlotIdx, slot.ident.opName.c_str(),
                        output != nullptr && output->dataBuffer() != nullptr
                            ? output->dataBuffer()->getLenInBytes()
                            : 0,
                        stream, "fused-chain-head");
    // Populate intermediate chain slots with their OWN separate arrays only when
    // a compiled segment backend (OpenVINO/OneDNN/Triton/GPU) may still inspect
    // or re-execute the segment. On CPU with jitMode=off (3) or steady-state
    // functional_replay (executeCount_ >= 2), nothing reads intermediate member
    // slots, so skipping them avoids allocating and munmapping multi-MB unused
    // buffers on every fused chain execution (e.g. HiFi-GAN add+div+leakyrelu).
    const bool needFusedMemberBuffers =
        sd::graph::dspHasDeviceMemory() ||
        (static_cast<int>(jitMode_) != 3 && !getGraphBackendCandidates().empty() && executeCount_ < 2);
    if (needFusedMemberBuffers) {
    for (int ci = 0; ci < chainLength - 1; ci++) {
      const int chainSlotIdx = slot.fusedChain.fusedChainSlots[ci];
      const int chainOutputSlotIdx = slots_[chainSlotIdx].wiring.outputSlotIndices[0];
      if (chainOutputSlotIdx >= 0 && chainOutputSlotIdx < totalOutputSlots_) {
        NDArray* memberOut = outputSlots_[chainOutputSlotIdx];
        if (memberOut != nullptr && !memberOut->isEmpty()) {
          memberOut = validateReusableSlotArray(chainOutputSlotIdx, memberOut, "fused-chain-member");
        }
        if (memberOut != nullptr && !matchesChainOutput(memberOut)) {
          // Left by an earlier run of this member as an ordinary slot, in its
          // eager output shape. The chain value's shape replaces it.
          invalidateSnapshotForSlot(chainOutputSlotIdx);
          discardCachedSlotArray(chainOutputSlotIdx, memberOut, "fused-chain-member-reassign");
          slots_[chainSlotIdx].slotPhase.reset();
          slots_[chainSlotIdx].shapeCache.cachedOutputShapes.clear();
          memberOut = nullptr;
        }
        if (memberOut == nullptr) {
          const bool firstPassColorMember = executeCount_ == 0 &&
              (planLifecycle_.isSlotBySlot() || planLifecycle_.isShapesFrozen()) &&
              !tl_graphExecutionActive && !dspGetReplayActive() &&
              colorMap_.warmupEligible(chainOutputSlotIdx);
          const int allocDeviceMember = firstPassColorMember ? dspGetCurrentDevice() : -1;
          void* allocStreamMember = firstPassColorMember ? dspGetExecutionStream() : nullptr;
          if (firstPassColorMember && allocStreamMember == nullptr) allocStreamMember = dspStreamPtrToValue(stream);
          if (firstPassColorMember) {
            memberOut = colorMap_.reuseWarmup(chainOutputSlotIdx, stepIdx, outputShapeInfo,
                                              allocDeviceMember, allocStreamMember,
                                              warmupAncestors(stepIdx), outputSlots_);
          }
          if (memberOut == nullptr) {
            // Allocate a separate array for this intermediate slot
            memberOut = new NDArray(outputShapeInfo, true, LaunchContext::defaultContext(), ctorNullifyFused);
            NDArray::prepareSpecialUse({memberOut}, {});
            if (firstPassColorMember) {
              colorMap_.recordWarmup(chainOutputSlotIdx, memberOut, allocDeviceMember, allocStreamMember);
            }
          }
          writeOutputSlot(chainOutputSlotIdx, memberOut, "fused-chain-member-alloc");
        }
        // Shape-only prepass can install an existing wrapper without device
        // storage. It must satisfy the same storage contract as a newly allocated
        // chain member before later backend bindings/slot validation use it.
        // These private intermediates are not the fused kernel's result: do not
        // mark their contents current or alias them to the final output.
        NDArray::prepareSpecialUse({memberOut}, {});
        DSP_DIAG_SLOT_WRITE(chainOutputSlotIdx, slot.ident.opName.c_str(),
                            memberOut != nullptr && memberOut->dataBuffer() != nullptr
                                ? memberOut->dataBuffer()->getLenInBytes()
                                : 0,
                            stream, "fused-chain-member");
      }
    }
    }

    {
      int outIndices[1] = { lastOutputSlotIdx };
      platformLogSlotOutput(stepIdx, slot.ident.opName.c_str(), "FUSED_HEAD",
                            outIndices, 1);
    }

    // Slot-write site: fused chain. The fused kernel has written `output`;
    // the intermediate members keep their own buffers, which it does not
    // write and nothing outside the chain reads. Bump the head slot AND every
    // chain-member slot so the whole chain reads as executed.
    slot.bumpGeneration();
    for (int ci = 0; ci < slot.fusedChain.fusedChainLength; ci++) {
      int chainSlotIdx = slot.fusedChain.fusedChainSlots[ci];
      if (chainSlotIdx >= 0 && chainSlotIdx < numSlots_ && chainSlotIdx != stepIdx) {
        slots_[chainSlotIdx].bumpGeneration();
      }
    }

    // Mark all fused chain output slots as dirty.
    dirtySlotGenerations_[lastOutputSlotIdx] = currentDirtyGeneration_;
    for (int ci = 0; ci < slot.fusedChain.fusedChainLength - 1; ci++) {
      int chainSlotIdx = slot.fusedChain.fusedChainSlots[ci];
      int chainOutputSlotIdx = slots_[chainSlotIdx].wiring.outputSlotIndices[0];
      if (chainOutputSlotIdx >= 0 && chainOutputSlotIdx < totalOutputSlots_) {
        dirtySlotGenerations_[chainOutputSlotIdx] = currentDirtyGeneration_;
      }
    }

    // Backfill shapes for head AND all tail slots in the fused chain
    backfillCachedOutputShapes(slot, outputSlots_, totalOutputSlots_);
    for (int ci = 0; ci < slot.fusedChain.fusedChainLength; ci++) {
      int chainSlotIdx = slot.fusedChain.fusedChainSlots[ci];
      if (chainSlotIdx >= 0 && chainSlotIdx < numSlots_) {
        backfillCachedOutputShapes(slots_[chainSlotIdx], outputSlots_, totalOutputSlots_);
      }
    }

#ifdef SD_CUDA
    // BUF_FP_RING fused-chain output fingerprint. The fused path returns before
    // the common post-execute hook, so record its real tail output here on the
    // exact LaunchContext stream used by fusedElementwiseChain.
    if (fpRingEnabled_ && output != nullptr && DSP_BUF(output) != nullptr &&
        !output->isEmpty()) {
      auto* fpStreamPtr = lc != nullptr ? lc->getCudaStream() : nullptr;
      if (fpStreamPtr != nullptr) {
        const bool fpInCompositeRegion = tl_compositeCaptureStream != nullptr;
        int fpStep = execCtx != nullptr ? execCtx->fpStep : executeCount_;
        if (fpInCompositeRegion) fpStep += BUF_FP_POST_CAPTURE_STEP_OFFSET;
        int fpTrack = numExternalInputs_ + lastOutputSlotIdx;
        bool fpRequested = numRequestedOutputs_ > 0 && requestedOutputSlotIndices_ != nullptr &&
                           requestedOutputSlotIndices_[0] == lastOutputSlotIdx;
        if (fpRequested) {
          recordBufFingerprintPublic(*fpStreamPtr, fpStep, BUF_FP_REQUESTED_OUTPUT_TRACK,
                                     DSP_BUF(output), dspSafeByteCount(output));
          if (fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].tag[0] == '\0') {
            snprintf(fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].tag,
                     sizeof(fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].tag), "req.writer");
            fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].extIdx = -1;
            fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].groupIdx = -1;
            fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].whichAB = -1;
          }
        }
        if (fpTrack >= 0 && fpTrack < BUF_FP_TRACE_TRACK) {
          recordBufFingerprintPublic(*fpStreamPtr, fpStep, fpTrack,
                                     DSP_BUF(output), dspSafeByteCount(output));
          if (fpLabels_[fpTrack].tag[0] == '\0') {
            snprintf(fpLabels_[fpTrack].tag, sizeof(fpLabels_[fpTrack].tag),
                     "s%d", lastOutputSlotIdx);
            fpLabels_[fpTrack].extIdx = -1;
            fpLabels_[fpTrack].groupIdx = -1;
            fpLabels_[fpTrack].whichAB = -1;
          }
        }
        DSP_DIAG(MEMORY,
                 "BUF_FP_STREAM plan=%p step=%d slot=%d path=fused writer=%p api=%p dsp=%p lc=%p",
                 (void*)this, fpStep, lastOutputSlotIdx, (void*)*fpStreamPtr, stream,
                 execCtx != nullptr ? execCtx->dspStream : nullptr,
                 execCtx != nullptr ? execCtx->lcDefaultStream : nullptr);
      }
    }
#endif

    return Status::OK;
  }
#endif  // NOT_EXCLUDED(OP_fused_elementwise_chain)

  // ── Fast path: frozen context ────────────────────────────────────────────
  // Dynamic-shape slots normally bypass this path because their cached
  // shapes/buffers may be stale. During CUDA capture, however, a slot that was
  // actually sealed as a view producer must reuse the exact wrapper from
  // warmup. A merely view-capable op may have materialized an owned output
  // instead (for example, reshape_no_copy after a non-contiguous permute); that
  // case must execute normally so its copy kernel is recorded into the graph.
  const bool captureExactViewEligible =
      tl_graphExecutionActive && slot.isViewCapableOp() &&
      slot.slotPhase.isViewProducer;
  if (!frozenSlotBySlot && slot.frozenContextReady() &&
      (!slot.flags.isDynamicShape || captureExactViewEligible) &&
      (syncOverrideDepth_ <= 0 || captureExactViewEligible)) {

    // ── View-capable fast path (reshape/expand_dims/squeeze/strided_slice) ──
    // Capture-time wrapper reuse applies only to actual view producers.
    // Owned outputs must execute their copy kernel using the frozen context.
    if (slot.isViewCapableOp() &&
        (!tl_graphExecutionActive || slot.slotPhase.isViewProducer) &&
        slot.wiring.numInputs >= 1 && slot.wiring.numOutputs >= 1) {
      int si = slot.wiring.outputSlotIndices[0];
      if (si >= 0 && si < totalOutputSlots_) {
        // Resolve input0 from slot source indices.
        // Use resolveViewInput to prefer staging buffers for external inputs.
        // Views must alias the staging buffer (stable address) so that cuBLAS
        // kernels baked into the CUDA graph see consistent addresses on replay.
        int srcIdx = slot.wiring.inputSourceIndices[0];
        NDArray* input0 = resolveViewInput(srcIdx, externalArrays, numExt);

        if (input0 != nullptr && slot.shapeCacheValid() && !slot.shapeCache.cachedOutputShapes.empty()) {
          // Trace frozen view installation during warmup only.
          if (executeCount_ < 2 && DSP_DIAG_ENABLED(SHAPE)) {
            auto* db = input0->dataBuffer();
            DSP_DIAG_SLOT(SHAPE, stepIdx,
                "FROZEN-VIEW-TRACE: slot %d (%s) input0 len=%lld dtype=%d srcIdx=%d "
                "pAct=%d sAct=%d cachedShape=%s values=%s",
                stepIdx, slot.ident.opName.c_str(),
                (long long)input0->lengthOf(), (int)input0->dataType(), srcIdx,
                db ? db->isPrimaryActual() : -1,
                db ? db->isSpecialActual() : -1,
                ShapeUtils::shapeAsString(slot.shapeCache.cachedOutputShapes[0]).c_str(),
                dspDumpHostDeviceValues(input0, 16).c_str());
          }
          // Gather all inputs for strided_slice offset computation
          static thread_local std::vector<NDArray*> ssInputs;
          ssInputs.resize(slot.wiring.numInputs);
          ssInputs[0] = input0;
          for (int ii = 1; ii < slot.wiring.numInputs; ii++) {
            int iiSrc = slot.wiring.inputSourceIndices[ii];
            ssInputs[ii] = resolveViewInput(iiSrc, externalArrays, numExt);
          }

          NDArray* newView = nullptr;
          LongType viewOffset = 0;
          // For view ops (reshape/expand_dims/squeeze), the output type MUST
          // match the input type — the view shares the input's data buffer.
          // The cached output shape may have a stale type if the input source
          // changed between executions (e.g., attention mask growth changes
          // what ext input feeds into this slot).
          const LongType* frozenOutShape = slot.shapeCache.cachedOutputShapes[0];
          static thread_local LongType correctedShapeBuffer[SD_MAX_SHAPEINFOLENGTH];
          if (frozenOutShape != nullptr && input0 != nullptr &&
              ArrayOptions::dataType(frozenOutShape) != input0->dataType()) {
            int shapeLen = shape::shapeInfoLength(shape::rank(frozenOutShape));
            std::memcpy(correctedShapeBuffer, frozenOutShape, shapeLen * sizeof(LongType));
            ArrayOptions::setDataType(correctedShapeBuffer, input0->dataType());
            frozenOutShape = correctedShapeBuffer;
          }
          // Reuse an already-correct frozen view before constructing a duplicate wrapper.
          NDArray* currentOut = outputSlots_[si];
          LongType expectedAbsoluteOffset = 0;
          if (isExactExistingViewForSlot(
                  slot, input0, frozenOutShape, ssInputs.data(), slot.wiring.numInputs,
                  currentOut, &expectedAbsoluteOffset)) {
            if (tl_graphExecutionActive) {
              DSP_DIAG_SLOT(EXECUTE, stepIdx,
                  "CAPTURE_EXACT_FROZEN_VIEW_REUSE: slot=%d op=%s offset=%lld",
                  stepIdx, slot.ident.opName.c_str(),
                  static_cast<long long>(expectedAbsoluteOffset));
            }
            backfillCachedOutputShapes(slot, outputSlots_, totalOutputSlots_);
            return Status::OK;
          }
          if (tl_graphExecutionActive) {
            DSP_DIAG_SLOT(EXECUTE, stepIdx,
                "CAPTURE_FROZEN_VIEW_MISMATCH: slot=%d op=%s — refusing capture-time "
                "shape resolution or wrapper construction",
                stepIdx, slot.ident.opName.c_str());
            dspPropagateSlotError(
                stepIdx, slot,
                "capture-time frozen view shape/wrapper was not prepared during warmup",
                "", "", "");
            return Status::KERNEL_FAILURE;
          }

          ViewCreateResult vcr = tryCreateViewForSlot(
              stepIdx, slot, input0, frozenOutShape,
              ssInputs.data(), slot.wiring.numInputs,
              &newView, &viewOffset);

          if (vcr == VIEW_OFFSET_FN_FAIL) {
            // The op's own ViewOffsetFn reported no view is possible — fall through to normal execution
            if (slot.slotPhase.isSealed()) {
              clearSealedFrozenConstantBuffers(this);
              slot.slotPhase.unseal(); slot.slotPhase.shapeCacheValid = true;  // PRIMARY: demote
            }
            break;  // → normalExecution
          } else if (vcr == VIEW_STALE_EMPTY_SHAPE) {
            if (executeCount_ > 1) {
              DSP_DIAG_SLOT(VERIFY, stepIdx,
                  "BUG: Frozen output empty post-warmup at slot %d (%s) — persistence bug. executeCount=%d",
                  stepIdx, slot.ident.opName.c_str(), executeCount_);
            }
            // Stale empty shape from Step 0 — input is now non-empty.
            // Invalidate frozen state and fall through to normal path
            // for shape re-inference with actual input shapes.
            DSP_DIAG_SLOT(SHAPE, stepIdx,
                "view-capable slot %d (%s): frozen shape empty but input "
                "non-empty (len=%lld) — re-inferring via normal path (warmup)",
                stepIdx, slot.ident.opName.c_str(), input0->lengthOf());
            slot.slotPhase.reset();  // PRIMARY
            break;  // → normalExecution
          } else if (vcr == VIEW_CREATED) {
            // Check if existing view already matches — skip re-creation
            if (currentOut != nullptr &&
                currentOut->hasValidShapeInfo() &&
                newView != nullptr &&
                newView->hasValidShapeInfo() &&
                currentOut->dataBuffer() == newView->dataBuffer() &&
                currentOut->offset() == newView->offset() &&
                currentOut->dataType() == newView->dataType() &&
                shape::shapeEquals(currentOut->shapeInfo(), newView->shapeInfo()) &&
                shape::strideEquals(currentOut->shapeInfo(), newView->shapeInfo())) {
              // Trace only during warmup — in steady-state these iterate
              // inputs/outputs and format strings per step.
              if (executeCount_ < 2) {
                NDArray* tracedInputs[1] = {input0};
                NDArray* tracedOutputs[1] = {currentOut};
                traceSmallControlSlotIO("frozen-view-reuse", stepIdx, slot,
                                        input0, currentOut,
                                        executeCount_, planLifecycle_.displayName());
                traceSmallControlSlotTensors("frozen-view-reuse", stepIdx, slot,
                                             tracedInputs, 1, tracedOutputs, 1,
                                             executeCount_, planLifecycle_.displayName());
              }
              deferredSlotDeletes_.push_back(newView);  // Defer: inline delete during slot execution causes heap corruption
              backfillCachedOutputShapes(slot, outputSlots_, totalOutputSlots_);
              return Status::OK;
            }
            // Install the new view
            if (sd::Environment::getInstance().isDebug()) {
              char bvLabel[256];
              snprintf(bvLabel, sizeof(bvLabel),
                       "BEFORE_viewInstall_step%d_%s", stepIdx, slot.ident.opName.c_str());
              scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
                  bvLabel, executeCount_);
            }
            writeOutputSlot(si, newView, "view-install");
            if (sd::Environment::getInstance().isDebug()) {
              char avLabel[256];
              snprintf(avLabel, sizeof(avLabel),
                       "AFTER_viewInstall_step%d_%s", stepIdx, slot.ident.opName.c_str());
              scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
                  avLabel, executeCount_);
            }
            DSP_DIAG_SLOT_WRITE(si, slot.ident.opName.c_str(),
                                newView != nullptr && newView->dataBuffer() != nullptr
                                    ? newView->dataBuffer()->getLenInBytes()
                                    : 0,
                                stream, "view-install");
            markViewProducer(stepIdx, "view-install");
            auto& ctx2 = *contextPool_[stepIdx];
            ctx2.setOutputArray(0, newView);
            ctx2.setInputArray(0, input0);
            outputSlots_[si] = newView;
            // Keep ownership metadata pointing at the new DataBuffer so
            // validateLifecycleForPhase sees the refreshed buffer identity.
            if (slotOwnership_ != nullptr) {
              slotOwnership_[si].dataBuffer = newView->dataBuffer();
            }
            // Slot-write site: frozen view install. Output slot pointer has
            // been updated to the new view; bump generation so readers can
            // detect a fresh view rotation.
            slot.bumpGeneration();
            dirtySlotGenerations_[si] = currentDirtyGeneration_;
            // Trace only during warmup — steady-state skips string formatting
            if (executeCount_ < 2) {
              NDArray* tracedInputs[1] = {input0};
              NDArray* tracedOutputs[1] = {newView};
              traceSmallControlSlotIO("frozen-view-install", stepIdx, slot,
                                      input0, newView,
                                      executeCount_, planLifecycle_.displayName());
              traceSmallControlSlotTensors("frozen-view-install", stepIdx, slot,
                                           tracedInputs, 1, tracedOutputs, 1,
                                           executeCount_, planLifecycle_.displayName());
            }
            backfillCachedOutputShapes(slot, outputSlots_, totalOutputSlots_);
            return Status::OK;
          }
          // VIEW_NOT_POSSIBLE — fall through to frozen fallback / normal execution below
        }
      }
    }

    // Fallback: view-capable op in frozen path but view fast path didn't handle it.
    // If input is non-empty but cached outputs are empty, re-infer via normal path.
    if (slot.isViewCapableOp() && slot.wiring.numInputs >= 1) {
      int srcIdx0 = slot.wiring.inputSourceIndices[0];
      NDArray* inp0 = resolveViewInput(srcIdx0, externalArrays, numExt);
      if (inp0 != nullptr && inp0->hasValidShapeInfo() && !inp0->isEmpty() && inp0->lengthOf() > 0) {
        // Check if all frozen outputs are empty
        bool allEmpty = true;
        for (int oi = 0; oi < slot.wiring.numOutputs; oi++) {
          int si = slot.wiring.outputSlotIndices[oi];
          if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] != nullptr &&
              outputSlots_[si]->hasValidShapeInfo() && !outputSlots_[si]->isEmpty()) {
            allEmpty = false;
            break;
          }
        }
        if (allEmpty) {
          if (executeCount_ > 1) {
            DSP_DIAG_SLOT(VERIFY, stepIdx,
                "BUG: Frozen outputs empty post-warmup at slot %d (%s) — persistence bug. executeCount=%d",
                stepIdx, slot.ident.opName.c_str(), executeCount_);
          }
          DSP_DIAG_SLOT(SHAPE, stepIdx,
              "view-capable slot %d (%s): frozen outputs empty but input non-empty "
              "(len=%lld) — re-inferring via normal path (fallback, warmup)",
              stepIdx, slot.ident.opName.c_str(), inp0->lengthOf());
          slot.slotPhase.reset();  // PRIMARY
          break;  // → normalExecution
        }
      }
    }

    auto& ctx = *contextPool_[stepIdx];

    // If any output slot was reclaimed into the CPU intermediate reuse pool between
    // invocations, fall through to normalExecution so exact output shapes are computed
    // (handling data-dependent shapes cleanly) and satisfied from CpuSbsReusePool.
    {
      bool frozenMissingOutput = false;
      auto& ctxOutsCheck = ctx.fastpath_out();
      for (int i = 0; i < slot.wiring.numOutputs; i++) {
        int outSi = slot.wiring.outputSlotIndices[i];
        if (outSi < 0 || outSi >= totalOutputSlots_ || outputSlots_[outSi] == nullptr ||
            i >= static_cast<int>(ctxOutsCheck.size()) || ctxOutsCheck[i] == nullptr) {
          frozenMissingOutput = true;
          break;
        }
      }
      if (frozenMissingOutput) break;
    }

    // Refresh ALL inputs from current outputSlots_[].
    // Gap ops (shape_of, gather, matmul) re-execute each step and write new
    // arrays to outputSlots_[]. Without refreshing ALL slot-sourced inputs,
    // this frozen op's context retains stale pointers from warmup.
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      int srcIdx = slot.wiring.inputSourceIndices[i];
      if (srcIdx < 0) {
        int extIdx = -(srcIdx + 1);
        if (extIdx < numExt && externalArrays[extIdx] != nullptr) {
          ctx.setInputArray(i, externalArrays[extIdx]);
        }
      } else if (srcIdx >= 0 && srcIdx < totalOutputSlots_) {
        if (outputSlots_[srcIdx] != nullptr) {
          ctx.setInputArray(i, outputSlots_[srcIdx]);
          // Device-buffer identity of the slot a consumer actually reads. Pairs with
          // VIEW-INSTALL-DEV to confirm a view-producer's device buffer reaches its consumer.
          if (outputSlots_[srcIdx]->dataBuffer() != nullptr) {
            DSP_DIAG_SLOT(MEMORY, stepIdx,
                "INPUT-BIND-DEV: op=%s in=%d srcSlot=%d srcDev=%p len=%lld exec=%d",
                slot.ident.opName.c_str(), i, srcIdx,
                (void*)outputSlots_[srcIdx]->dataBuffer()->special(),
                (long long)outputSlots_[srcIdx]->lengthOf(), (int)executeCount_);
          }
        }
      }
    }

    // Log attention op inputs for frozen tracking / lineage debugging.
    // Only during warmup — in steady-state (executeCount_ >= 2), attention ops
    // execute with the same shapes every step. Per-step logging adds overhead
    // from getOpName(), strcmp, and per-input formatting.
    if (executeCount_ < 2 && DspDiagnostics::getInstance().isEnabled(DSP_DIAG_EXECUTE)) {
      const char* opName = slot.ident.op->getOpName()->c_str();
      if (strcmp(opName, "onnx_multi_head_attention") == 0 || strcmp(opName, "dot_product_attention_v2") == 0) {
        int nIn = (int)ctx.fastpath_in().size();
        DSP_DIAG(EXECUTE, "ATTN_OP_INPUTS: %s step=%d slot=%d numInputs=%d planInputs=%d",
                 opName, executeCount_, stepIdx, nIn, slot.wiring.numInputs);
        int detailLimit = std::min(nIn, sd::graph::DspDiagnostics::getInstance().diagDetailLimit());
        for (int ai = 0; ai < detailLimit; ai++) {
          NDArray* inp = ctx.fastpath_in()[ai];
          DSP_DIAG(EXECUTE, "ATTN_OP_INPUT[%d]: ptr=%p type=%d len=%lld",
                   ai, inp, inp ? (int)inp->dataType() : -1,
                   (inp && inp->lengthOf() > 0) ? (long long)inp->lengthOf() : -1);
        }
      }
    }

    // ── DSP debug: mirror standard path's isDebugAndVerbose output + slot info ──
    // Only during warmup — in frozen steady-state (executeCount_ >= 2), this block
    // calls syncToHost() + asString() + heap allocation for EVERY input of EVERY
    // frozen op per step. For a 2743-slot plan this is thousands of syncToHost
    // round-trips and string allocations per decode step, even when isDebugAndVerbose
    // is false (the branch still evaluates the condition).
    if (executeCount_ < 2 && Environment::getInstance().isDebugAndVerbose()) {
      DSP_DIAG_SLOT(EXECUTE, stepIdx,
                    "DSP_SLOT op=%s numInputs=%d numOutputs=%d",
                    slot.ident.opName.c_str(), slot.wiring.numInputs, slot.wiring.numOutputs);
      auto& ctxIns = ctx.fastpath_in();
      for (int i = 0; i < (int)ctxIns.size() && i < slot.wiring.numInputs; i++) {
        auto* array = ctxIns[i];
        int srcIdx = slot.wiring.inputSourceIndices[i];
        if (array != nullptr) {
          auto shape = ShapeUtils::shapeAsString(array);
          auto type = DataTypeUtils::asString(array->dataType());
          DSP_DIAG_SLOT(EXECUTE, stepIdx,
                        "  input[%d] shape=%s dtype=%s src=%d",
                        i, shape.c_str(), type.c_str(), srcIdx);
        } else {
          DSP_DIAG_SLOT(EXECUTE, stepIdx, "  input[%d] NULL src=%d", i, srcIdx);
        }
      }
    }

    reconcileContextOutputsWithInstalledSlots(
        slot, ctx, outputSlots_, totalOutputSlots_, stepIdx, "frozen-context");

    // Ensure CUDA host↔device coherency before op execution.
    // The standard path gets this via NativeOps entry points (prepareSpecialUse/registerSpecialUse).
    // DSP dispatches ops directly — without this, input arrays may have stale GPU data
    // and output actuality counters won't be ticked, causing compounding errors.
    //
    // PERFORMANCE: In frozen steady-state (executeCount_ >= 2), all data is already
    // device-resident and actuality flags are correct. Skipping these calls eliminates
    // ~5486 syncToDevice calls per decode step (2743 ops × 2 calls).
    //
    // Sync policy: computed from ModeContract + lifecycle + scoped overrides.
    // During warmup (count<2), slot-by-slot, or when contract requires it, sync runs.
    bool syncNeeded = needsSync();
    if (DSP_DIAG_ENABLED(STREAM_SYNC)) {
      DSP_DIAG_SLOT(STREAM_SYNC, stepIdx,
                    "frozenCtx sync=%s reason=%s exec=%d mode=%s frozen=%d overrideDepth=%d",
                    syncNeeded ? "YES" : "NO", syncReason(),
                    executeCount_, ModeContract::modeName(static_cast<int>(graphExecutionMode_)),
                    (int)planLifecycle_.isShapesFrozen(), syncOverrideDepth_);
    }
    // SlotSyncGuard: prepareSpecialUse now, registerSpecialUse on scope exit.
    ModelOptPreAmaxGuard frozenPreAmaxGuard;
    SlotSyncGuard frozenSyncGuard(syncNeeded, ctx.fastpath_out(), ctx.fastpath_in(),
                                   stepIdx, slot.ident.opName.c_str(), executeCount_);
    if (!syncNeeded) {
      // Assertion 4: Actuality flag consistency when sync is skipped.
      // Only meaningful when the backend tracks a distinct device-memory domain.
      // Host-only isSpecialActual() is false, so exclude it from this assertion.
      if (dspHasDeviceMemory() && executeCount_ < 5) {
        auto& fpin_assert = ctx.fastpath_in();
        for (size_t ii = 0; ii < fpin_assert.size(); ii++) {
          NDArray* a = fpin_assert[ii];
          if (a == nullptr) continue;
          DataBuffer* db = a->dataBuffer();
          if (db == nullptr || db->isClosed() || db->getLenInBytes() == 0) continue;
          bool sAct = db->isSpecialActual();
          if (!sAct) {
            DSP_DIAG(MEMORY,
                     "ACTUALITY_SYNC_SKIP_ERROR: slot=%d op=%s inIdx=%zu db=%p len=%lld "
                     "sAct=0 pAct=%d exec=%d — sync SKIPPED but device data is NOT actual; "
                     "op will read stale device values. Missing tickWriteDevice upstream?",
                     stepIdx, slot.ident.opName.c_str(), ii, (void*)db,
                     (long long)db->getLenInBytes(),
                     db->isPrimaryActual() ? 1 : 0, executeCount_);
            REQUIRE_TRUE(sAct, 0,
                         "ACTUALITY_SYNC_SKIP_ERROR: input not device-actual when sync skipped "
                         "for slot %d (%s).", stepIdx, slot.ident.opName.c_str());
          }
        }
      }
    }

    // Skip shape inference in frozen steady-state for the frozen context path.
    if (!planLifecycle_.isSlotBySlot() && executeCount_ >= 3) {
      ctx.setShapeFunctionOverride(true);
    }

    // ── Frozen context output dtype validation ─────────────────────────
    // Validate that the output arrays in this frozen context have dtypes
    // consistent with the CURRENT inputs.  The cachedOutputShapes may have
    // stale dtypes from a prior execution (e.g. FLOAT32 from matmul dtype
    // promotion when inputs temporarily had mixed types).
    //
    // This is diagnostic-only: segDispatchWarmup demotes FROZEN→WARMUP before
    // warmup execution, preventing stale frozen contexts from firing during
    // the critical warmup phase.  In steady-state replay, dtypes should be
    // stable.  Log mismatches as errors for debugging.
    if (executeCount_ < 2 && DSP_DIAG_ENABLED(SHAPE) &&
        slot.shapeCacheValid() && !slot.shapeCache.cachedOutputShapes.empty()) {
      DataType expectedDt = DataType::UNKNOWN;
      auto& fpIn = ctx.fastpath_in();
      for (int i = 0; i < static_cast<int>(fpIn.size()); i++) {
        if (fpIn[i] != nullptr) {
          expectedDt = fpIn[i]->dataType();
          break;
        }
      }
      if (expectedDt != DataType::UNKNOWN && DataTypeUtils::isR(expectedDt)) {
        auto& fpOut = ctx.fastpath_out();
        for (int i = 0; i < slot.wiring.numOutputs &&
                         i < static_cast<int>(slot.shapeCache.cachedOutputShapes.size()) &&
                         i < static_cast<int>(fpOut.size()); i++) {
          NDArray* outArr = fpOut[i];
          const LongType* cachedShape = slot.shapeCache.cachedOutputShapes[i];
          if (cachedShape == nullptr) continue;
          auto cachedDt = ArrayOptions::dataType(cachedShape);
          auto arrDt = (outArr != nullptr) ? outArr->dataType() : DataType::UNKNOWN;
          bool cachedBad = DataTypeUtils::isR(cachedDt) && cachedDt != expectedDt;
          bool outputBad = outArr != nullptr && DataTypeUtils::isR(arrDt) && arrDt != expectedDt;
          if (cachedBad || outputBad) {
            DSP_DIAG(SHAPE,
                "FROZEN_CTX_DTYPE_MISMATCH: slot %d (%s) output[%d] "
                "arrDtype=%s cachedDtype=%s inputDtype=%s (execCount=%d)",
                stepIdx, slot.ident.opName.c_str(), i,
                outArr ? DataTypeUtils::asString(arrDt).c_str() : "null",
                DataTypeUtils::asString(cachedDt).c_str(),
                DataTypeUtils::asString(expectedDt).c_str(), executeCount_);
          }
        }
      }
    }

    // Pre-execute corruption scan (frozen context path)
    if (sd::Environment::getInstance().isDebug()) {
      for (int i = 0; i < slot.wiring.numOutputs; i++) {
        int si = slot.wiring.outputSlotIndices[i];
        if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] != nullptr) {
          if (!validateSlotShapeBufferAlignment(outputSlots_[si], si,
                  "BEFORE_frozen_ctx_execute", executeCount_)) {
            char msg[512];
            snprintf(msg, sizeof(msg),
                     "CORRUPTION_BEFORE_EXEC_FC: slot %d (%s) output[%d] at outputSlot %d "
                     "already corrupt BEFORE frozen-ctx op->execute. execCount=%d",
                     stepIdx, slot.ident.opName.c_str(), i, si, executeCount_);
            THROW_EXCEPTION(msg);
          }
        }
      }
    }

    Status status = Status::OK;
    if (shapeOnlyMode_) {
      DSP_DIAG(EXECUTE,
               "SHAPE_ONLY: skipping op execution for slot %d (%s) [frozen context path]",
               stepIdx, slot.ident.opName.c_str());
    } else {
      // Offer this producer's fused bias(+activation) epilogue to the vendor
      // primitive that executes it (cuBLASLt / oneDNN matmul and convolution
      // / Vulkan xw_plus_b claim it against their own profiles). Gap ops
      // (matmul included, see the comment above this frozen-context block)
      // re-dispatch through platformExecuteSlot every step rather than being
      // baked into a captured graph segment, so this must run here too, not
      // only in the warmup/normal path below.
      kernelspec::EpilogueOffer epilogueOffer;
      {
        kernelspec::EpilogueProducer producer = kernelspec::EpilogueProducer::MATMUL;
        kernelspec::EpilogueDescriptor offered;
        NDArray* epilogueOutput = ctx.fastpath_out().empty() ? nullptr : ctx.fastpath_out()[0];
        completePendingEpilogueActivation(slots_, numSlots_, stepIdx, epilogueOutput);
        if (producerEpilogueOfferOf(slot, producer, offered) &&
            epilogueMembersRunNatively(slots_, numSlots_, segments_, stepIdx,
                                       kernelspec::epilogueChainMembers(offered))) {
          NDArray* epilogueBiasArray = producerEpilogueBias(slot, offered, outputSlots_, externalArrays, numExt);
          NDArray* epilogueResidual = producerEpilogueResidual(slot, offered, outputSlots_, externalArrays, numExt);
          epilogueOffer.open(producer, offered, epilogueBiasArray, epilogueOutput, this, executeCount_,
                             epilogueResidual);
          if (epilogueOffer.active())
            DSP_DIAG(FUSION, "offered producer epilogue %s bias=%p for slot %d (%s) [frozen-ctx]",
                     kernelspec::epilogueDescriptorText(offered).c_str(), (void*)epilogueBiasArray, stepIdx,
                     slot.ident.opName.c_str());
        }
      }
      flushPendingGgmlActMulIfNeeded_(slot, ctx);
      prezeroThisSlot();
      try {
        if (tryDeferActMulForGgmlQMatMul_(slots_, numSlots_, segments_,
                                          requestedOutputSlotIndices_, numRequestedOutputs_,
                                          stepIdx, slot, ctx)) {
          status = Status::OK;
        } else {
          NDArray* armedPreAmax = tryArmModelOptPreAmax_(slots_, numSlots_, segments_, stepIdx, slot, ctx);
          frozenPreAmaxGuard.arm(ctx, armedPreAmax);
          frozenPreAmaxGuard.armViewPassthrough(ctx, slot);
          if (!tryExecuteOutputAxis1SlicedMatmul_(slots_, numSlots_, stepIdx, slot, ctx, status,
                                                  [&](Context& c) { return platformExecuteSlot(slot, c); })) {
            status = platformExecuteSlot(slot, ctx);
          }
          frozenPreAmaxGuard.finish(status);
        }
        flushPendingGgmlActMulAfterConsumer_(slot);
      } catch (const std::exception& e) {
        // POLICY (device-shift react, frozen-context path): input sync failed
        // because the consumer's device is full and the input lives elsewhere.
        // Re-run this slot once on the device holding the biggest input.
        const std::string whatFrozen = e.what();
        const bool capacityFrozen = whatFrozen.find("exceeds device or DEVICE-group memory limits") != std::string::npos ||
                                    whatFrozen.find("requested target exceeds device") != std::string::npos;
        if (capacityFrozen) {
          int altDeviceFrozen = -1;
          size_t biggestBytesFrozen = 0;
          for (int i = 0; i < slot.wiring.numInputs; ++i) {
            NDArray* cand = i < static_cast<int>(ctx.fastpath_in().size())
                ? ctx.fastpath_in()[i] : nullptr;
            if (cand == nullptr || cand->dataBuffer() == nullptr) continue;
            const int candDev = cand->dataBuffer()->deviceId();
            if (candDev < 0 || candDev == dspGetCurrentDevice()) continue;
            const size_t candBytes = static_cast<size_t>(cand->lengthOf()) *
                                     static_cast<size_t>(cand->sizeOfT());
            if (candBytes > biggestBytesFrozen) {
              biggestBytesFrozen = candBytes;
              altDeviceFrozen = candDev;
            }
          }
          if (altDeviceFrozen >= 0) {
            DSP_DIAG(EXECUTE,
                     "CAPACITY_SHIFT_EXEC [frozen-ctx]: slot %d (%s) retrying on device %d "
                     "where its input resides (consumer device full — transparent shift, exec=%d)",
                     stepIdx, slot.ident.opName.c_str(), altDeviceFrozen, executeCount_);
            const int savedDevFrozen = dspGetCurrentDevice();
            // The failed attempt applied nothing the members may skip.
            epilogueOffer.reopen();
            try {
              dspSetCurrentDevice(altDeviceFrozen);
              status = platformExecuteSlot(slot, ctx);
            } catch (const std::exception& e2) {
              safeSetErrorContext(1, e2.what());
              DSP_DIAG(EXECUTE,
                       "CAPACITY_SHIFT_EXEC RETRY FAILED [frozen-ctx]: slot %d on device %d: %s",
                       stepIdx, altDeviceFrozen, e2.what());
              status = Status::KERNEL_FAILURE;
            }
            dspSetCurrentDevice(savedDevFrozen);
            if (status == Status::OK) {
              return Status::OK;
            }
          }
        }
        std::string inputShapes, outputShapesStr, iArgsStr;
        dspFormatSlotExecContext(slot, ctx.fastpath_in().data(), slot.wiring.numInputs,
                                 ctx.fastpath_out().data(), slot.wiring.numOutputs,
                                 inputShapes, outputShapesStr, iArgsStr);
        safeSetErrorContext(1, e.what());
        DSP_DIAG(EXECUTE,
                 "SLOT EXEC EXCEPTION [frozen-ctx]: slot %d (%s) exception='%s', "
                 "inputs=[%s] outputs=[%s] iArgs=[%s] execCount=%d",
                 stepIdx, slot.ident.opName.c_str(), e.what(),
                 inputShapes.c_str(), outputShapesStr.c_str(), iArgsStr.c_str(),
                 executeCount_);
        dspPropagateSlotError(stepIdx, slot,
                              (std::string("frozen-ctx exec exception: ") + e.what()).c_str(),
                              inputShapes, outputShapesStr, iArgsStr);
        return Status::KERNEL_FAILURE;
      }
    }

#ifdef SD_CUDA
    // BUF_FP_RING slot-output fingerprints (frozen-context path) — async on
    // the op's own stream. During an outer composite region, native gap outputs
    // use the post-capture step; the stream's actual capture state remains the
    // authoritative guard for graph-baked probes (recordBufFingerprintPublic).
    if (fpRingEnabled_ && status == Status::OK && !shapeOnlyMode_) {
      auto* fpLc = ctx.launchContext() != nullptr ? ctx.launchContext()
                                                  : LaunchContext::defaultContext();
      auto* fpStreamPtr = fpLc != nullptr ? fpLc->getCudaStream() : nullptr;
      if (fpStreamPtr != nullptr) {
        const bool fpInCompositeRegion = tl_compositeCaptureStream != nullptr;
        int fpStep = execCtx != nullptr ? execCtx->fpStep : executeCount_;
        if (fpInCompositeRegion) fpStep += BUF_FP_POST_CAPTURE_STEP_OFFSET;
        auto& fpCtxOut = ctx.fastpath_out();
        for (int i = 0; i < slot.wiring.numOutputs &&
                        i < static_cast<int>(fpCtxOut.size()); i++) {
          int fpSi = slot.wiring.outputSlotIndices[i];
          NDArray* fpOutArr = fpCtxOut[i];
          int fpTrack = numExternalInputs_ + fpSi;
          bool fpRequested = numRequestedOutputs_ > 0 && requestedOutputSlotIndices_ != nullptr &&
                             requestedOutputSlotIndices_[0] == fpSi;
          if (fpRequested && fpOutArr != nullptr && DSP_BUF(fpOutArr) != nullptr &&
              !fpOutArr->isEmpty()) {
            recordBufFingerprintPublic(*fpStreamPtr, fpStep, BUF_FP_REQUESTED_OUTPUT_TRACK,
                                       DSP_BUF(fpOutArr), dspSafeByteCount(fpOutArr));
            if (fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].tag[0] == '\0') {
              snprintf(fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].tag,
                       sizeof(fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].tag), "req.writer");
              fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].extIdx = -1;
              fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].groupIdx = -1;
              fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].whichAB = -1;
            }
            DSP_DIAG(MEMORY, "BUF_FP_STREAM plan=%p step=%d slot=%d path=frozen writer=%p dsp=%p lc=%p",
                     (void*)this, fpStep, fpSi, (void*)*fpStreamPtr,
                     execCtx != nullptr ? execCtx->dspStream : nullptr,
                     execCtx != nullptr ? execCtx->lcDefaultStream : nullptr);
          }
          if (fpOutArr != nullptr && fpSi >= 0 && fpTrack < BUF_FP_TRACE_TRACK &&
              DSP_BUF(fpOutArr) != nullptr && !fpOutArr->isEmpty()) {
            recordBufFingerprintPublic(*fpStreamPtr, fpStep, fpTrack,
                                       DSP_BUF(fpOutArr), dspSafeByteCount(fpOutArr));
            if (fpLabels_[fpTrack].tag[0] == '\0') {
              snprintf(fpLabels_[fpTrack].tag, sizeof(fpLabels_[fpTrack].tag), "s%d", fpSi);
              fpLabels_[fpTrack].extIdx = -1;
              fpLabels_[fpTrack].groupIdx = -1;
              fpLabels_[fpTrack].whichAB = -1;
            }
          }
        }
      }
    }
#endif

    // Post-execute corruption scan (frozen context path)
    if (sd::Environment::getInstance().isDebug()) {
      for (int i = 0; i < slot.wiring.numOutputs; i++) {
        int si = slot.wiring.outputSlotIndices[i];
        if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] != nullptr) {
          if (!validateSlotShapeBufferAlignment(outputSlots_[si], si,
                  "AFTER_frozen_ctx_execute", executeCount_)) {
            char msg[512];
            snprintf(msg, sizeof(msg),
                     "CORRUPTION_AFTER_EXEC_FC: slot %d (%s) output[%d] at outputSlot %d "
                     "corrupted BY frozen-ctx op->execute. execCount=%d",
                     stepIdx, slot.ident.opName.c_str(), i, si, executeCount_);
            THROW_EXCEPTION(msg);
          }
        }
      }
    }

    // Full slot scan after frozen-context execute — catch cross-slot heap overruns
    if (sd::Environment::getInstance().isDebug()) {
      char fcLabel[256];
      snprintf(fcLabel, sizeof(fcLabel),
               "AFTER_frozenctx_exec_step%d_%s", stepIdx, slot.ident.opName.c_str());
      scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
          fcLabel, executeCount_);
    }

    // registerSpecialUse + anomaly detection handled by frozenSyncGuard destructor

    auto& ctxOuts = ctx.fastpath_out();

    // Per-slot output fingerprint — active when debug+verbose at exec >= 2
    if (executeCount_ >= 2 && Environment::getInstance().isDebugAndVerbose()) {
      for (int i = 0; i < slot.wiring.numOutputs && i < (int)ctxOuts.size(); i++) {
        auto* array = ctxOuts[i];
        if (array != nullptr && !array->isEmpty() && array->lengthOf() > 0) {
          DSP_DIAG(VERIFY,
                   "DSP_FINGERPRINT exec=%d slot=%d out=%d op=%s shape=%s dtype=%s len=%lld asyncValues=true",
                   executeCount_, stepIdx, i, slot.ident.opName.c_str(),
                   ShapeUtils::shapeAsString(array).c_str(),
                   DataTypeUtils::asString(array->dataType()).c_str(),
                   (long long)array->lengthOf());
        }
      }
    }

    for (int i = 0; i < slot.wiring.numOutputs && i < static_cast<int>(ctxOuts.size()); i++) {
      if (ctxOuts[i] != nullptr) {
        // Post-execution output integrity check (normal path)
        auto* postSib = ctxOuts[i]->shapeInfoConstBuffer();
        if (postSib != nullptr) {
          uintptr_t postSibAddr = reinterpret_cast<uintptr_t>(postSib);
          if (postSibAddr % alignof(ConstantShapeBuffer) != 0) {
            char msg[512];
            snprintf(msg, sizeof(msg),
                     "DSP CORRUPTION DETECTED: slot %d (%s) output[%d] _shapeInfoBuffer=%p "
                     "is misaligned AFTER op execution (alignOffset=%zu). "
                     "The op itself corrupted this output's shape buffer. "
                     "execCount=%d shapesFrozen=%d",
                     stepIdx, slot.ident.opName.c_str(), i, (void*)postSib,
                     static_cast<size_t>(postSibAddr % alignof(ConstantShapeBuffer)),
                     executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0);
            THROW_EXCEPTION(msg);
          }
        }
        int si = slot.wiring.outputSlotIndices[i];
        if (si >= 0 && si < totalOutputSlots_) {
          NDArray* expectedOutput = outputSlots_[si];
          if (expectedOutput != nullptr && expectedOutput->hasValidShapeInfo() &&
              !outputWrapperMatchesExpectedShape(ctxOuts[i], expectedOutput->shapeInfo())) {
            DSP_DIAG(SHAPE,
                     "CTX_OUTPUT_REJECT(frozen): slot=%d op=%s outIdx=%d expected=%s actual=%s",
                     stepIdx, slot.ident.opName.c_str(), i,
                     ShapeUtils::shapeAsString(expectedOutput).c_str(),
                     ShapeUtils::shapeAsString(ctxOuts[i]).c_str());
            continue;
          }

          platformReconcileOutputActuality("frozen-op-exec", stepIdx, slot, ctxOuts[i]);
          writeOutputSlot(si, ctxOuts[i], "frozen-op-exec");
          DSP_DIAG_SLOT_WRITE(si, slot.ident.opName.c_str(),
                              ctxOuts[i]->dataBuffer() != nullptr
                                  ? ctxOuts[i]->dataBuffer()->getLenInBytes()
                                  : 0,
                              stream, "frozen-op-exec");
          outputSlots_[si] = ctxOuts[i];
        }
      }
    }

    platformLogSlotOutput(stepIdx, slot.ident.opName.c_str(), "OP_EXEC(frozen)",
                          slot.wiring.outputSlotIndices, slot.wiring.numOutputs);

    if (status == Status::OK) {
      // Slot-write site: frozen-op-exec heavy path. The kernel has finished
      // and all output slots have been updated. Bump generation so any later
      // reader can detect a stale snapshot taken before this execution.
      slot.bumpGeneration();
      // Trace only during warmup — in steady-state the fast frozen path handles
      // non-view ops and doesn't call these. The heavy path only runs for view
      // fallback ops in steady-state, which don't need per-step control tracing.
      if (executeCount_ < 2) {
        NDArray* tracedInput0 = slot.wiring.numInputs > 0 && !ctx.fastpath_in().empty()
                                    ? ctx.fastpath_in()[0]
                                    : nullptr;
        NDArray* tracedOutput0 = slot.wiring.numOutputs > 0 && !ctxOuts.empty()
                                     ? ctxOuts[0]
                                     : nullptr;
        traceSmallControlSlotIO("frozen-op-exec", stepIdx, slot,
                                tracedInput0, tracedOutput0,
                                executeCount_, planLifecycle_.displayName());
        traceSmallControlSlotTensors("frozen-op-exec", stepIdx, slot,
                                     ctx.fastpath_in().data(),
                                     static_cast<int>(ctx.fastpath_in().size()),
                                     ctxOuts.data(),
                                     static_cast<int>(ctxOuts.size()),
                                     executeCount_, planLifecycle_.displayName());
      }
      backfillCachedOutputShapes(slot, outputSlots_, totalOutputSlots_);
    }
    // The epilogue offer closed with its scope above; what a consumer applied
    // is recorded against this plan execution only, so nothing can leak into
    // a later step or another slot's dispatch.
    return status;
  }

  } while (false);  // end fused chain + frozen context block

  // ── Step 1: Gather inputs ────────────────────────────────────────────────
  static thread_local std::vector<NDArray*> inputs;
  inputs.resize(slot.wiring.numInputs);
  for (int i = 0; i < slot.wiring.numInputs; i++) {
    int srcIdx = slot.wiring.inputSourceIndices[i];
    if (srcIdx >= 0) {
      inputs[i] = outputSlots_[srcIdx];
      DSP_LIFECYCLE_EVENT(executeCount_, stepIdx, "SLOT_INPUT_FROM_SLOT", inputs[i]);
    } else {
      int extIdx = -(srcIdx + 1);
      if (extIdx < numExt) {
        inputs[i] = externalArrays[extIdx];
        DSP_LIFECYCLE_EVENT(executeCount_, stepIdx, "SLOT_INPUT_FROM_EXT", inputs[i]);
      } else {
        inputs[i] = nullptr;
      }
    }

    if (inputs[i] == nullptr) {
      // Phase-aware null input detection — a null input is ALWAYS a bug.
      // Identify the source for diagnostics then throw a hard exception.
      const char* srcOpName = "?";
      int srcStep = -1;
      bool isSelfRef = false;
      bool isForwardRef = false;
      bool isExternal = (srcIdx < 0);
      int extIdx = isExternal ? -(srcIdx + 1) : -1;
      if (srcIdx >= 0 && srcIdx < totalOutputSlots_) {
        for (int fs = 0; fs < numSlots_; fs++) {
          for (int fo = 0; fo < slots_[fs].wiring.numOutputs; fo++) {
            if (slots_[fs].wiring.outputSlotIndices[fo] == srcIdx) {
              srcStep = fs;
              srcOpName = slots_[fs].ident.opName.c_str();
              break;
            }
          }
          if (srcStep >= 0) break;
        }
        for (int o = 0; o < slot.wiring.numOutputs; o++) {
          if (slot.wiring.outputSlotIndices[o] == srcIdx) {
            isSelfRef = true;
            break;
          }
        }
        isForwardRef = (srcStep > stepIdx);
      }
      // Determine execution phase for the error message
      const char* phaseStr = "UNKNOWN";
      if (planLifecycle_.isSlotBySlot()) {
        phaseStr = "SLOT_BY_SLOT";
      } else if (planLifecycle_.isShapesFrozen()) {
        phaseStr = (executeCount_ == 0) ? "FROZEN_WARMUP" :
                   (executeCount_ < 3)  ? "FROZEN_CAPTURE" : "FROZEN_REPLAY";
      } else {
        phaseStr = "UNFROZEN_WARMUP";
      }
      DSP_THROW(EXECUTE,
               "NativeDynamicShapePlan: NULL input at slot %d (%s) input[%d] "
               "during %s phase (execCount=%d frozen=%d). "
               "srcIdx=%d %s extIdx=%d producerStep=%d producerOp=%s "
               "selfRef=%d forwardRef=%d effectiveExt=%p stagingBufs=%p "
               "planAddr=%p planFP=0x%016llx. "
               "A null input means the producer slot or external input was never populated. "
               "Fix the source — never work around by guarding the consumer.",
               stepIdx, slot.ident.opName.c_str(), i,
               phaseStr, executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0,
               slot.wiring.inputSourceIndices[i],
               isExternal ? "EXTERNAL" : "SLOT_OUTPUT",
               extIdx, srcStep, srcOpName,
               isSelfRef ? 1 : 0, isForwardRef ? 1 : 0,
               (void*)effectiveExternals_,
               (void*)placeholderStagingBuffers_,
               (void*)this, (unsigned long long)identityFingerprint_);
      return Status::BAD_INPUT;  // unreachable, but keeps return-type analysis clean
    }

    // Validate shapeInfo is present — an NDArray with nullptr _shapeInfo is
    // uninitialized or destroyed. Using it would crash inside op->execute().
    // This catches use-after-free and stale cache entries early.
    {
      if (!inputs[i]->hasValidShapeInfo()) {
        DSP_DIAG_SLOT(EXECUTE, stepIdx,
            "NULL shapeInfo for slot %d (%s) input %d, srcIdx=%d "
            "ptr=%p db=%p exec=%d",
            stepIdx, slot.ident.opName.c_str(), i, slot.wiring.inputSourceIndices[i],
            (void*)inputs[i], (void*)inputs[i]->dataBuffer(), executeCount_);
        // A null shapeInfo is an invariant violation: slots are immutable once bound.
        // Silently nulling the cache entry would hide use-after-free
        // or stale-pointer bugs in the caller.  Throw a hard error instead so the
        // root cause is visible immediately.
        DSP_THROW(EXECUTE,
                 "NativeDynamicShapePlan: null shapeInfo on bound input slot (slot=%d op=%s "
                 "input=%d srcIdx=%d ptr=%p db=%p exec=%d). "
                 "Slots are immutable once bound; a null shapeInfo indicates a use-after-free "
                 "or stale pointer — fix the producer of this slot rather than nulling the cache.",
                 stepIdx, slot.ident.opName.c_str(), i, slot.wiring.inputSourceIndices[i],
                 (void*)inputs[i], (void*)inputs[i]->dataBuffer(), executeCount_);
        return Status::BAD_INPUT;  // unreachable, but keeps return-type analysis clean
      }
    }

    // Validate GPU buffer is alive — detect freed DataBuffers that would cause
    // CUDA illegal memory access (error 700) downstream.
    auto* db = inputs[i]->dataBuffer();
    if (db != nullptr && db->isClosed()) {
      const char* closedPhaseStr = "UNKNOWN";
      if (planLifecycle_.isSlotBySlot()) {
        closedPhaseStr = "SLOT_BY_SLOT";
      } else if (planLifecycle_.isShapesFrozen()) {
        closedPhaseStr = (executeCount_ == 0) ? "FROZEN_WARMUP" :
                         (executeCount_ < 3)  ? "FROZEN_CAPTURE" : "FROZEN_REPLAY";
      } else {
        closedPhaseStr = "UNFROZEN_WARMUP";
      }
      DSP_THROW(EXECUTE,
               "NativeDynamicShapePlan: CLOSED DataBuffer at slot %d (%s) input[%d] "
               "during %s phase (execCount=%d frozen=%d). "
               "srcIdx=%d specialBuf=%p isConst=%d. "
               "The buffer was freed while the slot still references it — "
               "this is a lifecycle bug in the producer or caller.",
               stepIdx, slot.ident.opName.c_str(), i,
               closedPhaseStr, executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0,
               slot.wiring.inputSourceIndices[i],
               db->special(), db->isConstant ? 1 : 0);
      return Status::BAD_INPUT;  // unreachable, but keeps return-type analysis clean
    }
    // Validate platform buffer (GPU special buffer or CPU primary buffer)
    if (!platformValidateSlotInputBuffer(stepIdx, slot, i, inputs[i])) {
      const char* bufPhaseStr = "UNKNOWN";
      if (planLifecycle_.isSlotBySlot()) {
        bufPhaseStr = "SLOT_BY_SLOT";
      } else if (planLifecycle_.isShapesFrozen()) {
        bufPhaseStr = (executeCount_ == 0) ? "FROZEN_WARMUP" :
                      (executeCount_ < 3)  ? "FROZEN_CAPTURE" : "FROZEN_REPLAY";
      } else {
        bufPhaseStr = "UNFROZEN_WARMUP";
      }
      DSP_THROW(EXECUTE,
               "NativeDynamicShapePlan: invalid platform buffer at slot %d (%s) input[%d] "
               "during %s phase (execCount=%d frozen=%d). "
               "srcIdx=%d ptr=%p db=%p len=%lld. "
               "The slot's input has a null device/host buffer — "
               "this is a lifecycle bug in the producer or buffer allocation.",
               stepIdx, slot.ident.opName.c_str(), i,
               bufPhaseStr, executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0,
               slot.wiring.inputSourceIndices[i],
               (void*)inputs[i], (void*)inputs[i]->dataBuffer(),
               (long long)inputs[i]->lengthOf());
      return Status::BAD_INPUT;  // unreachable
    }
  }

  // ── Capture probe: after Step 1 (gather inputs) ──────────────────────────
  {
    bool _capInvalid = false;
    void* _capStream = dspGetExecutionStream();
    DSP_CAPTURE_PROBE(_capStream,
                      stepIdx, "AFTER_GATHER_INPUTS",
                      slot.ident.opName.c_str(), _capInvalid);
  }

  // Value-dependent shape functions run on the host, while CUDA replay uses
  // stable staging wrappers whose primary buffers may intentionally be stale
  // after an asynchronous D2D refresh. For small placeholder controls, use the
  // current call's host-authoritative wrapper for shape-key calculation and
  // calculateOutputShape only. Step 4 restores the stable staged inputs before
  // executing the op, so captured device pointers remain unchanged.
  NDArray** shapeValueInputs = inputs.data();
  static thread_local std::vector<NDArray*> hostShapeInputs;
  if (slot.flags.outputShapeDependsOnInputValues && lastExternalInputs_ != nullptr) {
    hostShapeInputs.assign(inputs.begin(), inputs.end());
    bool replacedShapeInput = false;
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      const int srcIdx = slot.wiring.inputSourceIndices[i];
      if (srcIdx >= 0) continue;

      const int extIdx = -(srcIdx + 1);
      if (extIdx < 0 || extIdx >= lastNumExternalInputs_ ||
          !isExternalInputPlaceholder(extIdx)) {
        continue;
      }

      NDArray* currentInput = lastExternalInputs_[extIdx];
      NDArray* stagedInput = inputs[i];
      if (currentInput == nullptr || stagedInput == nullptr ||
          currentInput == stagedInput ||
          // This substitution exists so computeShapeKey/calculateOutputShape
          // read the caller's current host-authoritative placeholder value
          // instead of a possibly-stale staged wrapper -- the same "is this
          // a shape control" question computeShapeKey asks, so it must use
          // the same declared-shape-value-input rule (see
          // isShapeValueControlInput above), not the integral-only predicate
          // alone. Otherwise a FLOAT shape-value placeholder (e.g. range's
          // limit) would keep reading the stale staged wrapper here even
          // after computeShapeKey itself was fixed to notice the new value.
          !isShapeValueControlInput(slot, i, currentInput) ||
          currentInput->dataType() != stagedInput->dataType() ||
          currentInput->lengthOf() != stagedInput->lengthOf()) {
        continue;
      }

      auto* currentBuffer = currentInput->dataBuffer();
      if (currentBuffer == nullptr || currentBuffer->isClosed() ||
          currentBuffer->primary() == nullptr || !currentBuffer->isPrimaryActual()) {
        continue;
      }

      hostShapeInputs[i] = currentInput;
      replacedShapeInput = true;
      DSP_DIAG_SLOT(SHAPE, stepIdx,
          "VALUE_SHAPE_ORIGINAL_EXT: slot=%d op=%s input=%d ext=%d "
          "staged=%p current=%p currentHost=%p dtype=%d len=%lld exec=%d",
          stepIdx, slot.ident.opName.c_str(), i, extIdx,
          (void*)stagedInput, (void*)currentInput, currentBuffer->primary(),
          (int)currentInput->dataType(), (long long)currentInput->lengthOf(),
          executeCount_);
    }
    if (replacedShapeInput) {
      shapeValueInputs = hostShapeInputs.data();
    }
  }

  // A value-dependent shape op can follow a captured segment whose control
  // output was produced asynchronously on the plan-owned stream. The subsequent
  // host D2H in computeShapeKey/calculateOutputShape must not race that producer.
  // Small structural controls use actuality counters to avoid unnecessary waits.
  // Runtime-sized outputs (Where/NonZero/Unique/NMS-class operations) inspect a
  // potentially large input tensor to determine their extent, so they require
  // producer ordering regardless of the bounded-control cutoff or current
  // actuality counters.
  // External host-authoritative controls and graph-capture execution do not need
  // (and during capture must not perform) this synchronization.
  // Capture is a property of a stream, not of a thread-local marker: ask the streams this
  // thread submits on, plus the composite-region stream. Inside a composite region's live
  // gap nothing is capturing, and the producer wait below is REQUIRED there
  // (INC-30effbd0a500), so neither tl_graphExecutionActive nor the region marker may skip it.
  const bool valueShapeCaptureActive =
      dspStreamIsCapturing(dspGetGraphCaptureStream()) ||
      dspStreamIsCapturing(dspGetGapStream()) ||
      dspStreamIsCapturing(dspGetExecutionStream()) ||
      dspStreamIsCapturing(tl_compositeCaptureStream);
  if (slot.flags.outputShapeDependsOnInputValues && !valueShapeCaptureActive) {
    const bool scansRuntimeTensorValues = slot.hasDynamicOutputSize();
    bool hasPendingInternalControl = false;
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      // Same declared-shape-value-input rule as computeShapeKey: a pending
      // internal producer only needs to be waited on when this input is
      // actually a shape control the shape function will read, not just any
      // small input (see isShapeValueControlInput above).
      if (slot.wiring.inputSourceIndices[i] < 0 ||
          (!scansRuntimeTensorValues &&
           !isShapeValueControlInput(slot, i, shapeValueInputs[i]))) {
        continue;
      }
      auto* controlBuffer = shapeValueInputs[i]->dataBuffer();
      if (controlBuffer != nullptr && !controlBuffer->isClosed() &&
          (scansRuntimeTensorValues ||
           (controlBuffer->isSpecialActual() && !controlBuffer->isPrimaryActual()))) {
        hasPendingInternalControl = true;
        break;
      }
    }
    if (hasPendingInternalControl) {
      void* executionStream = dspGetExecutionStream();
      if (executionStream != nullptr) noteHostWait();
      if (executionStream != nullptr && !dspSynchronizeStream(executionStream)) {
        DSP_DIAG_SLOT(STREAM_SYNC, stepIdx,
            "VALUE_SHAPE_PRODUCER_SYNC_FAILED: slot=%d op=%s stream=%p exec=%d",
            stepIdx, slot.ident.opName.c_str(), executionStream, executeCount_);
        dspPropagateSlotError(
            stepIdx, slot,
            (std::string("value-dependent shape producer stream synchronization failed: stream=") +
             std::to_string(reinterpret_cast<uintptr_t>(executionStream)) +
             ", executionCount=" + std::to_string(executeCount_)).c_str(),
            "", "", "");
        return Status::KERNEL_FAILURE;
      }
      DSP_DIAG_SLOT(STREAM_SYNC, stepIdx,
          "VALUE_SHAPE_PRODUCER_SYNC: slot=%d op=%s stream=%p exec=%d",
          stepIdx, slot.ident.opName.c_str(), executionStream, executeCount_);
#ifdef SD_CUDA
      // Now that executionStream has drained through all steps < stepIdx, batch-prefetch
      // small device-resident shape-control buffers produced before stepIdx for this slot
      // and all subsequent value-dependent slots in a single D2H stream sync. Eliminates
      // repeated per-slot cudaStreamSynchronize + waitForDspStreamsBeforeHostRead stalls
      // across cascades like 64 Vision strided_slices reading controls from an earlier graph.
      if (executeCount_ >= 1 && !hasControlFlow_ && slotLiveness_ != nullptr &&
          slotLiveness_->producerStep != nullptr &&
          slotLiveness_->totalOutputSlots == totalOutputSlots_ &&
          !dspGetReplayActive()) {
        struct PlanBatchControlCache {
          const NativeDynamicShapePlan* plan = nullptr;
          const NativeSlot* slotsPtr = nullptr;
          int numSlots = 0;
          int totalOut = 0;
          // Each entry: (srcOutputSlot, producerStep) for immutable-after-production
          // internal shape-control slots consumed by value-dependent slots.
          std::vector<std::pair<int, int>> controls;
        };
        static thread_local std::vector<PlanBatchControlCache> tl_batchCtrlCache;
        const PlanBatchControlCache* cachePtr = nullptr;
        for (const auto& c : tl_batchCtrlCache) {
          if (c.plan == this && c.slotsPtr == slots_ &&
              c.numSlots == numSlots_ && c.totalOut == totalOutputSlots_) {
            cachePtr = &c;
            break;
          }
        }
        if (cachePtr == nullptr) {
          PlanBatchControlCache entry;
          entry.plan = this;
          entry.slotsPtr = slots_;
          entry.numSlots = numSlots_;
          entry.totalOut = totalOutputSlots_;
          // Track any output slot written more than once or mutated in place.
          std::vector<uint8_t> multiOrMutated(static_cast<size_t>(totalOutputSlots_), 0);
          std::vector<int> seenWriter(static_cast<size_t>(totalOutputSlots_), -1);
          for (int s = 0; s < numSlots_; ++s) {
            const NativeSlot& sl = slots_[s];
            for (int o = 0; o < sl.wiring.numOutputs; ++o) {
              const int outIdx = sl.wiring.outputSlotIndices[o];
              if (outIdx < 0 || outIdx >= totalOutputSlots_) continue;
              if (seenWriter[static_cast<size_t>(outIdx)] >= 0 &&
                  seenWriter[static_cast<size_t>(outIdx)] != s) {
                multiOrMutated[static_cast<size_t>(outIdx)] = 1;
              }
              seenWriter[static_cast<size_t>(outIdx)] = s;
            }
            const auto* desc = sl.ident.op != nullptr ? sl.ident.op->getOpDescriptor() : nullptr;
            if (desc != nullptr) {
              for (int inp = 0; inp < sl.wiring.numInputs; ++inp) {
                if (!desc->mayWriteInput(inp, sl.wiring.numInputs, sl.args.iArgs, sl.args.numIArgs)) continue;
                const int srcIdx = sl.wiring.inputSourceIndices[inp];
                if (srcIdx >= 0 && srcIdx < totalOutputSlots_) {
                  multiOrMutated[static_cast<size_t>(srcIdx)] = 1;
                }
              }
            }
          }
          std::vector<uint8_t> added(static_cast<size_t>(totalOutputSlots_), 0);
          for (int s = 0; s < numSlots_; ++s) {
            const NativeSlot& sl = slots_[s];
            if (!sl.flags.outputShapeDependsOnInputValues || sl.hasDynamicOutputSize()) continue;
            for (int inp = 0; inp < sl.wiring.numInputs; ++inp) {
              const int srcIdx = sl.wiring.inputSourceIndices[inp];
              if (srcIdx < 0 || srcIdx >= totalOutputSlots_) continue;
              if (added[static_cast<size_t>(srcIdx)] ||
                  multiOrMutated[static_cast<size_t>(srcIdx)]) {
                continue;
              }
              const int prod = slotLiveness_->producerStep[srcIdx];
              if (prod < 0 || prod >= s) continue;
              NDArray* candArr = outputSlots_[srcIdx];
              if (candArr == nullptr || !isShapeValueControlInput(sl, inp, candArr)) continue;
              added[static_cast<size_t>(srcIdx)] = 1;
              entry.controls.emplace_back(srcIdx, prod);
            }
          }
          if (tl_batchCtrlCache.size() >= 64) tl_batchCtrlCache.clear();
          tl_batchCtrlCache.push_back(std::move(entry));
          cachePtr = &tl_batchCtrlCache.back();
        }
        if (!cachePtr->controls.empty()) {
          std::vector<DataBuffer*> batchBufs;
          batchBufs.reserve(cachePtr->controls.size());
          for (const auto& cp : cachePtr->controls) {
            if (cp.second >= stepIdx) continue;
            NDArray* arr = outputSlots_[cp.first];
            if (arr == nullptr || arr->isEmpty()) continue;
            DataBuffer* db = arr->dataBuffer();
            if (db == nullptr || db->isClosed() || db->isConstant ||
                db->isPrimaryActual() || !db->isSpecialActual()) {
              continue;
            }
            const LongType lenBytes = db->getLenInBytes();
            if (lenBytes <= 0 || lenBytes > 4096) continue;
            if (std::find(batchBufs.begin(), batchBufs.end(), db) == batchBufs.end()) {
              batchBufs.push_back(db);
            }
          }
          if (!batchBufs.empty()) {
            ::sd::dspBatchSyncBuffersToPrimary(batchBufs.data(), batchBufs.size());
          }
        }
      }
#endif
    }
  }

  // ── Step 2: Shape inference ──────────────────────────────────────────────
  LongType shapeKey = 0;
  bool cacheHit;
  if (!planLifecycle_.isSlotBySlot() && executeCount_ > 0 && slot.shapeCacheValid() &&
      !slot.flags.outputShapeDependsOnInputValues) {
    // ALWAYS compute the shape key — skipping this masks shape drift and
    // hides corruption. The +1 byte _shapeInfoBuffer corruption was invisible
    // because forced cache hits prevented shape mismatch detection.
    shapeKey = computeShapeKey(slot, shapeValueInputs, slot.wiring.numInputs);
    cacheHit = (slot.shapeCache.cachedShapeKey == shapeKey);

    // View-capable ops: check for stale empty cached shapes.
    // During Step 0 (first execution), KV cache inputs are empty, so shape
    // inference produces empty output shapes that get cached. On subsequent
    // executions the inputs become non-empty (concat grows KV), but
    // planLifecycle_.isShapesFrozen() prevents re-inference. Detect this and force a cache miss.
    if (cacheHit && slot.isViewCapableOp() && !slot.shapeCache.cachedOutputShapes.empty()) {
      bool allCachedEmpty = true;
      for (const auto& s : slot.shapeCache.cachedOutputShapes) {
        if (!shape::isEmpty(const_cast<LongType*>(s))) {
          allCachedEmpty = false;
          break;
        }
      }
      if (allCachedEmpty && slot.wiring.numInputs > 0 && inputs[0] != nullptr &&
          !inputs[0]->isEmpty() && inputs[0]->lengthOf() > 0) {
        DSP_DIAG_SLOT(SHAPE, stepIdx,
            "view-capable slot %d (%s): cached shapes ALL empty but input[0] "
            "non-empty (len=%lld) — forcing shape re-inference",
            stepIdx, slot.ident.opName.c_str(), inputs[0]->lengthOf());
        cacheHit = false;
      }
    }
  } else {
    shapeKey = computeShapeKey(slot, shapeValueInputs, slot.wiring.numInputs);
    cacheHit = slot.shapeCacheValid() && (slot.shapeCache.cachedShapeKey == shapeKey);
    // Diagnostic-only: attribute value-shape gap cost. These slots take the
    // full Step 3/4/5 path when the shape cache misses; name the exact reason
    // (cache never valid vs. key mismatch) and show the key delta. Zero cost
    // when SHAPE diagnostics are disabled (production default).
    if (!cacheHit && slot.flags.outputShapeDependsOnInputValues &&
        DSP_DIAG_ENABLED(SHAPE) && executeCount_ >= 4 && executeCount_ <= 8) {
      DSP_DIAG_SLOT(SHAPE, stepIdx,
          "VALUE_SHAPE_MISS: slot=%d op=%s cacheValid=%d cachedKey=0x%llx "
          "newKey=0x%llx executeCount=%d",
          stepIdx, slot.ident.opName.c_str(),
          slot.shapeCacheValid() ? 1 : 0,
          static_cast<unsigned long long>(slot.shapeCache.cachedShapeKey),
          static_cast<unsigned long long>(shapeKey), executeCount_);
    }

    // View-capable ops: even with matching shape key, check for stale empty
    // cached shapes. computeShapeKey does NOT include the ARRAY_EMPTY flag,
    // so an input that transitions from empty (ARRAY_EMPTY) to non-empty with
    // the same dimensions produces an identical key but needs re-inference.
    if (cacheHit && slot.isViewCapableOp() && !slot.shapeCache.cachedOutputShapes.empty()) {
      bool allCachedEmpty = true;
      for (const auto& s : slot.shapeCache.cachedOutputShapes) {
        if (!shape::isEmpty(const_cast<LongType*>(s))) {
          allCachedEmpty = false;
          break;
        }
      }
      if (allCachedEmpty && slot.wiring.numInputs > 0 && inputs[0] != nullptr &&
          !inputs[0]->isEmpty() && inputs[0]->lengthOf() > 0) {
        DSP_DIAG_SLOT(SHAPE, stepIdx,
            "view-capable slot %d (%s): cache hit but shapes ALL empty while "
            "input[0] non-empty (len=%lld) — forcing re-inference (key match)",
            stepIdx, slot.ident.opName.c_str(), inputs[0]->lengthOf());
        cacheHit = false;
      }
    }
  }

  // Runtime-sized outputs (for example one-input Where/NonZero) must run
  // shape inference on every invocation. Their controlling tensor can be much
  // larger than the bounded control arrays included in computeShapeKey(), so a
  // key match does not prove that the cached output extent is still valid.
  if (cacheHit && slot.hasDynamicOutputSize()) {
    DSP_DIAG_SLOT(SHAPE, stepIdx,
        "DYNAMIC_OUTPUT_SHAPE_REFRESH: slot=%d op=%s executeCount=%d",
        stepIdx, slot.ident.opName.c_str(), executeCount_);
    cacheHit = false;
  }

  std::vector<const LongType*> outputShapes;
  if (cacheHit) {
    outputShapes = slot.shapeCache.cachedOutputShapes;
    // Validate cached output shapes: UNKNOWN/INHERIT dtype means the cache
    // was poisoned (view-chain use-after-free with zeroed DataBuffer).
    // Force a cache miss so shape re-inference runs and fixes the dtype.
    for (int i = 0; i < static_cast<int>(outputShapes.size()); i++) {
      if (outputShapes[i] != nullptr) {
        DataType dt = ArrayOptions::dataType(outputShapes[i]);
        if (dt == DataType::UNKNOWN || dt == DataType::INHERIT) {
          DSP_DIAG_SLOT(SHAPE, stepIdx,
              "CACHE_HIT_DTYPE_POISON: slot %d (%s) cached output[%d] has UNKNOWN/INHERIT dtype "
              "— forcing cache miss for re-inference",
              stepIdx, slot.ident.opName.c_str(), i);
          cacheHit = false;
          break;
        }
      }
    }
    if (cacheHit) {
      // Cache hit is clean — keep outputShapes as assigned
    } else {
      outputShapes.clear();
    }
  }

  // Zero-copy SEALED:VIEW fast exit on shapeKey cache hit (e.g. dynamic-control
  // strided_slice views in Vision): when the installed output NDArray already
  // shares input[0]'s exact DataBuffer, cached shapeInfo, and verified relative
  // view offset for this exact shapeKey, the view is already live in place (0 GPU
  // work, 0 bytes copied — strided_slice.cpp returns immediately on sharesStorage).
  // Skip PRE-SYNC / SlotSyncGuard / op->execute().
  if (cacheHit && !shapeOnlyMode_ && !hasControlFlow_ &&
      !planLifecycle_.isSlotBySlot() && executeCount_ >= 2 &&
      slot.isViewCapableOp() && slot.slotPhase.isViewProducer &&
      !slot.isListOp() && !slot.isIdentityOp() && !slot.hasDynamicOutputSize() &&
      !slot.frozenConstantSlot() && slot.wiring.numInputs >= 1 &&
      slot.wiring.numOutputs == 1 && !outputShapes.empty() &&
      outputShapes[0] != nullptr && !ArrayOptions::needsCopy(outputShapes[0])) {
    const int outSi = slot.wiring.outputSlotIndices[0];
    NDArray* in0Arr = inputs[0];
    NDArray* outArr = (outSi >= 0 && outSi < totalOutputSlots_) ? outputSlots_[outSi] : nullptr;
    if (in0Arr != nullptr && outArr != nullptr && !in0Arr->isEmpty() && !outArr->isEmpty()) {
      DataBuffer* in0Db = in0Arr->dataBuffer();
      DataBuffer* outDb = outArr->dataBuffer();
      if (in0Db != nullptr && outDb == in0Db && outDb->isValid() && !outDb->isClosed() &&
          outArr->dataType() == in0Arr->dataType() &&
          outArr->shapeInfo() == outputShapes[0]) {
        struct SealedViewOffsetKey {
          const NativeDynamicShapePlan* plan;
          const NativeSlot* slotsPtr;
          int stepIdx;
          LongType shapeKey;
          bool operator==(const SealedViewOffsetKey& o) const {
            return plan == o.plan && slotsPtr == o.slotsPtr &&
                   stepIdx == o.stepIdx && shapeKey == o.shapeKey;
          }
        };
        struct SealedViewOffsetHash {
          size_t operator()(const SealedViewOffsetKey& k) const {
            size_t h = reinterpret_cast<uintptr_t>(k.plan);
            h ^= reinterpret_cast<uintptr_t>(k.slotsPtr) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
            h ^= (static_cast<size_t>(k.stepIdx) * 2654435761ULL) + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.shapeKey) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
            return h;
          }
        };
        static thread_local std::unordered_map<SealedViewOffsetKey, LongType, SealedViewOffsetHash>
            tl_sealedViewRelOffsetCache;
        const SealedViewOffsetKey vk{this, slots_, stepIdx, shapeKey};
        bool exactOffsetOk = false;
        auto vit = tl_sealedViewRelOffsetCache.find(vk);
        if (vit != tl_sealedViewRelOffsetCache.end()) {
          exactOffsetOk = (outArr->offset() == in0Arr->offset() + vit->second);
        } else {
          LongType expectedAbsOffset = 0;
          if (isExactExistingViewForSlot(slot, in0Arr, outputShapes[0],
                                         shapeValueInputs, slot.wiring.numInputs,
                                         outArr, &expectedAbsOffset)) {
            if (tl_sealedViewRelOffsetCache.size() >= 4096) tl_sealedViewRelOffsetCache.clear();
            tl_sealedViewRelOffsetCache.emplace(vk, expectedAbsOffset - in0Arr->offset());
            exactOffsetOk = true;
          }
        }
        if (exactOffsetOk) {
          if (static_cast<size_t>(outSi) < dirtySlotGenerations_.size()) {
            dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
          }
          slot.bumpGeneration();
          return Status::OK;
        }
      }
    }
  }

  // Composite replay must re-check value-dependent control tensors on every
  // invocation, but an exact shape-key hit proves that the current control
  // values describe the already-validated output shapes. In steady state, avoid
  // rerunning the full allocation/lifecycle tail after that proof. Validate all
  // installed output wrappers (and view aliasing) before entering the lean GAP
  // executor; any mismatch stays on the full path below.
  // Diagnostic-only attribution (zero cost when SHAPE diag off): name which
  // sub-condition declines the fast path for value-shape gap slots.
  if (slot.flags.outputShapeDependsOnInputValues && DSP_DIAG_ENABLED(SHAPE) &&
      executeCount_ >= 5 && executeCount_ <= 8) {
    bool gateCache = cacheHit;
    bool gateReplay = dspGetReplayActive();
    bool gateCtx = contextPool_[stepIdx] != nullptr;
    bool gateFp = gateCtx &&
        static_cast<int>(contextPool_[stepIdx]->fastpath_in().size()) >=
            slot.wiring.numInputs;
    bool wrappersOk = gateCache && gateReplay && gateCtx && gateFp;
    bool gateViewsOk = false;
    if (wrappersOk) {
      wrappersOk = static_cast<int>(outputShapes.size()) >= slot.wiring.numOutputs;
      for (int i = 0; wrappersOk && i < slot.wiring.numOutputs; i++) {
        const int outSi = slot.wiring.outputSlotIndices[i];
        wrappersOk = outSi >= 0 && outSi < totalOutputSlots_ &&
                     outputWrapperMatchesExpectedShape(outputSlots_[outSi],
                                                       outputShapes[i]);
      }
      gateViewsOk = wrappersOk;
    }
    if (!(gateCache && gateReplay && gateCtx && gateFp && gateViewsOk)) {
      NDArray* dbgIn0 = nullptr;
      if (gateCtx && slot.wiring.numInputs > 0) {
        dbgIn0 = resolveInputSourceArray(slot.wiring.inputSourceIndices[0],
                                         outputSlots_, totalOutputSlots_,
                                         externalArrays, numExt);
      }
      const int dbgOutSi = slot.wiring.numOutputs > 0
                               ? slot.wiring.outputSlotIndices[0] : -1;
      NDArray* dbgOut = (dbgOutSi >= 0 && dbgOutSi < totalOutputSlots_)
                            ? outputSlots_[dbgOutSi] : nullptr;
      const LongType* dbgExpect = outputShapes.empty() ? nullptr : outputShapes[0];
      DSP_DIAG_SLOT(SHAPE, stepIdx,
          "VALUE_SHAPE_GATE: slot=%d op=%s cache=%d replay=%d ctx=%d fp=%d "
          "wrappers=%d outSi=%d installed=%s expected=%s inDb=%p outDb=%p "
          "executeCount=%d",
          stepIdx, slot.ident.opName.c_str(), gateCache ? 1 : 0,
          gateReplay ? 1 : 0, gateCtx ? 1 : 0, gateFp ? 1 : 0,
          gateViewsOk ? 1 : 0, dbgOutSi,
          (dbgOut != nullptr && dbgOut->hasValidShapeInfo())
              ? ShapeUtils::shapeAsString(dbgOut->shapeInfo()).c_str() : "null",
          dbgExpect != nullptr ? ShapeUtils::shapeAsString(dbgExpect).c_str()
                               : "null",
          dbgIn0 != nullptr ? (void*)dbgIn0->dataBuffer() : nullptr,
          dbgOut != nullptr ? (void*)dbgOut->dataBuffer() : nullptr,
          executeCount_);
    }
  }
  const bool replayOrCpuSteady =
      dspGetReplayActive()
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
      || (!planLifecycle_.isSlotBySlot() && planLifecycle_.pointersStable() && !hasControlFlow_ && !shapeOnlyMode_)
#endif
      ;
  if (!tl_inGapFastFallback && cacheHit && slot.hasValueDependentShape() &&
      executeCount_ >=
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
          4
#else
          5
#endif
      &&
      slot.flags.ltEpilogueType <= 0 &&  // epilogue chains stay on executeSlot (executeSlotGapFast)
      !slot.flags.isDynamicShape && !slot.hasDynamicOutputSize() &&
      !slot.frozenConstantSlot() && !slot.isListOp() && !slot.isIdentityOp() &&
      !slot.fusedChain.isFusedChainHead && !slot.fusedChain.isFusedChainTail &&
      !slot.flags.parallelMatmul.isHead && !slot.flags.parallelMatmul.isMember &&
      slot.cf.controlFlowType == CF_NONE &&
      replayOrCpuSteady && contextPool_[stepIdx] != nullptr &&
      contextPool_[stepIdx]->shapeFunctionOverride() && slot.slotPhase.isSealed() &&
      static_cast<int>(contextPool_[stepIdx]->fastpath_in().size()) >=
          slot.wiring.numInputs) {
    bool stableOutputWrappers =
        static_cast<int>(outputShapes.size()) >= slot.wiring.numOutputs;
    for (int i = 0; stableOutputWrappers && i < slot.wiring.numOutputs; i++) {
      const int outSi = slot.wiring.outputSlotIndices[i];
      stableOutputWrappers =
          outSi >= 0 && outSi < totalOutputSlots_ &&
          outputWrapperMatchesExpectedShape(outputSlots_[outSi], outputShapes[i]);
    }

    if (stableOutputWrappers && slot.isViewCapableOp()) {
      const int inputSrc = slot.wiring.numInputs > 0
                               ? slot.wiring.inputSourceIndices[0]
                               : totalOutputSlots_;
      NDArray* input0 = resolveInputSourceArray(
          inputSrc, outputSlots_, totalOutputSlots_, externalArrays, numExt);
      const int outSi = slot.wiring.numOutputs > 0
                            ? slot.wiring.outputSlotIndices[0]
                            : -1;
      NDArray* output0 =
          outSi >= 0 && outSi < totalOutputSlots_ ? outputSlots_[outSi] : nullptr;
      stableOutputWrappers =
          input0 != nullptr && output0 != nullptr &&
          input0->dataBuffer() != nullptr &&
          output0->dataBuffer() == input0->dataBuffer();
    }

    if (stableOutputWrappers) {
      DSP_DIAG_SLOT(SHAPE, stepIdx,
          "VALUE_SHAPE_CACHE_FAST: slot=%d op=%s key=0x%llx executeCount=%d",
          stepIdx, slot.ident.opName.c_str(),
          static_cast<unsigned long long>(shapeKey), executeCount_);
      return executeSlotGapFast(stepIdx, externalArrays, numExt);
    }
    // Diagnostic-only attribution: when the fast path is declined, name the
    // exact sub-condition that failed so steady-state gap costs stay visible.
    // Zero cost when SHAPE diagnostics are disabled (the production default).
    if (DSP_DIAG_ENABLED(SHAPE) && executeCount_ <= 8) {
      NDArray* input0Db = nullptr;
      if (slot.wiring.numInputs > 0) {
        input0Db = resolveInputSourceArray(slot.wiring.inputSourceIndices[0],
                                           outputSlots_, totalOutputSlots_,
                                           externalArrays, numExt);
      }
      const int outSi0 = slot.wiring.numOutputs > 0
                             ? slot.wiring.outputSlotIndices[0] : -1;
      NDArray* outArr = (outSi0 >= 0 && outSi0 < totalOutputSlots_)
                            ? outputSlots_[outSi0] : nullptr;
      const LongType* expect0 = outputShapes.empty() ? nullptr : outputShapes[0];
      DSP_DIAG_SLOT(SHAPE, stepIdx,
          "VALUE_SHAPE_FAST_DECLINED: slot=%d op=%s cacheHit=%d wrapperOk=%d "
          "outSi=%d installed=%s expected=%s inDb=%p outDb=%p executeCount=%d",
          stepIdx, slot.ident.opName.c_str(), cacheHit ? 1 : 0,
          stableOutputWrappers ? 1 : 0, outSi0,
          (outArr != nullptr && outArr->hasValidShapeInfo())
              ? ShapeUtils::shapeAsString(outArr->shapeInfo()).c_str() : "null",
          expect0 != nullptr ? ShapeUtils::shapeAsString(expect0).c_str() : "null",
          input0Db != nullptr ? (void*)input0Db->dataBuffer() : nullptr,
          outArr != nullptr ? (void*)outArr->dataBuffer() : nullptr,
          executeCount_);
    }
  }

  if (!cacheHit) {
    // A value-dependent op may reveal its recurring output-shape behavior only
    // on the first SHAPES_FROZEN execution (the first value change after the
    // slot-by-slot pass).  Step 3 below owns wrapper replacement and marks the
    // slot permanently dynamic.  Permit exactly that pre-replay observation;
    // replay-time shape drift remains a hard lifecycle error.
    const bool allowWarmupValueShapeClassification =
        planLifecycle_.isShapesFrozen() && executeCount_ == 1 &&
        slot.shapeCacheValid() && slot.flags.outputShapeDependsOnInputValues &&
        !slot.flags.isDynamicShape;
    bool allowRestabilization =
        allowWarmupValueShapeClassification ||
        (!planLifecycle_.isSlotBySlot() && executeCount_ > 0 && slot.shapeCacheValid() &&
         allowFrozenShapeRestabilization(stepIdx, slot, getPlanPhase(),
                                         slots_, numSlots_,
                                         outputSlots_, totalOutputSlots_,
                                         externalArrays, numExt));

    // ── Phase violation: shape change during SHAPES_FROZEN ──
    // If shapes are frozen and we get a cache miss (shape changed), this is
    // a phase contract violation. Return a hard error — the caller's frozen
    // assumption is broken and continuing would produce wrong results or crash.
    if (!planLifecycle_.isSlotBySlot() && executeCount_ > 0 && slot.shapeCacheValid()) {
      // For value-dependent ops, shape key changes are EXPECTED because the key
      // hashes input VALUES (which change per step). But the OUTPUT SHAPE should
      // stay the same (shapes are frozen). Recompute shapes and verify they match.
      if (slot.flags.outputShapeDependsOnInputValues) {
        // Value-dep op: key changed but shapes may be the same. Recompute and check.
        // Update the cached key to the new value so subsequent checks don't re-fire.
        slot.shapeCache.cachedShapeKey = shapeKey;
        DSP_DIAG(SHAPE, "VALUE_DEP_KEY_UPDATE: slot %d (%s) shape key updated "
                 "(value-dep op, input values changed but shapes frozen)",
                 stepIdx, slot.ident.opName.c_str());
        // Fall through to shape recomputation below — it will verify actual shapes match
      } else if (allowRestabilization) {
        DSP_DIAG(SHAPE,
                 "FROZEN_RESTABILIZE: slot %d (%s) cache miss during SHAPES_FROZEN "
                 "is allowed because the shape-control chain is plan-internal and "
                 "planPhase=%s (< SEALED)",
                 stepIdx, slot.ident.opName.c_str(), planLifecycle_.displayName());
      } else if (hasTransitiveDynamicUpstream(slots_, numSlots_, stepIdx)) {
        // Slot transitively depends on external placeholder inputs whose
        // shapes/dtypes change between prefill and decode. Shape key change
        // is expected — update key and allow shape recomputation. The output
        // shapes will be updated below after calculateOutputShape runs.
        slot.shapeCache.cachedShapeKey = shapeKey;
        // Allow restabilization so the recomputed shapes replace the stale
        // cached shapes (which may have a different dtype due to type
        // promotion with mixed-dtype inputs during prefill).
        allowRestabilization = true;
        DSP_DIAG(SHAPE,
                 "EXT_INPUT_SHAPE_CHANGE: slot %d (%s) shape key changed because "
                 "slot transitively depends on external inputs (execCount=%d) — "
                 "allowing shape restabilization",
                 stepIdx, slot.ident.opName.c_str(), executeCount_);
      } else if (planLifecycle_.compilationDone) {
        // Post-seal shape change: external input shapes changed after the plan
        // was sealed. This is a mid-execution compile event — the sealed
        // assumption is broken, but we can recover by re-running shape inference
        // and letting the allocation path below replace the stale cached output
        // arrays. Record the event in the counter so benchmarks can detect it,
        // then fall through to shape recomputation.
        recordMidExecutionCompile(stepIdx, stepIdx,
                                  "slot-by-slot shape change after seal");
        DSP_DIAG(COMPILE,
                 "POST_SEAL_SHAPE_CHANGE: slot %d (%s) shape key changed after "
                 "compilation seal (oldKey=0x%llx newKey=0x%llx). Recomputing "
                 "shapes and reallocating outputs.",
                 stepIdx, slot.ident.opName.c_str(),
                 (long long)slot.shapeCache.cachedShapeKey, (long long)shapeKey);
      } else {
        // Non-value-dep op: shape key change means actual shapes changed → violation
        char errBuf[512];
        snprintf(errBuf, sizeof(errBuf),
                 "LIFECYCLE_ERROR: shape changed at slot %d (%s) during SHAPES_FROZEN phase "
                 "(execCount=%d). Shapes were assumed constant but input shapes changed. "
                 "oldKey=0x%llx newKey=0x%llx. Unfreeze shapes before changing input shapes.",
                 stepIdx, slot.ident.opName.c_str(), executeCount_,
                 (long long)slot.shapeCache.cachedShapeKey, (long long)shapeKey);
        DSP_DIAG(SHAPE, "%s", errBuf);
        sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(
            static_cast<int>(Status::KERNEL_FAILURE));
        sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(errBuf);
        return Status::KERNEL_FAILURE;
      }
    }

    auto& ctx = *contextPool_[stepIdx];

    // These are framework-owned results from the previous execution, not
    // caller-specified outputs. Shape functions such as linear_copy honor a
    // prewired output descriptor, so retaining it here hides changed shape
    // controls. Infer with inputs only; Step 4 binds the newly resolved outputs.
    ctx.fastpath_out().clear();
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      ctx.setInputArray(i, shapeValueInputs[i]);
    }

    setSlotArguments(ctx, slot.args, slot.legacy.legacyOpType);
    admitSlotInputs(stepIdx, ctx);

    ShapeList inputShapes;
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      if (shapeValueInputs[i] != nullptr) {
        inputShapes.push_back(shapeValueInputs[i]->shapeInfo());
      }
    }

    // Validate: no input shape may carry UNKNOWN or INHERIT dtype into calculateOutputShape.
    // UNKNOWN (255) is numerically larger than all real types, so ops that infer
    // output dtype via max(dtypeX, dtypeY) (e.g. matmul) silently inherit the
    // poison.  INHERIT (0) is the zero-init value of freed memory and indicates a
    // use-after-free of a DataBuffer whose memory was reclaimed by Java GC.
    // Catching it here gives a clear diagnostic instead of a cryptic
    // "Unknown data type requested DataTypeUtils" from elementSize().
    for (int i = 0; i < static_cast<int>(inputShapes.size()); i++) {
      const LongType* inShape = inputShapes.at(i);
      if (inShape != nullptr &&
          (ArrayOptions::dataType(inShape) == DataType::UNKNOWN ||
           ArrayOptions::dataType(inShape) == DataType::INHERIT)) {
        int srcIdx = (i < slot.wiring.numInputs) ? slot.wiring.inputSourceIndices[i] : -9999;
        int producerStep = -1;
        std::string producerName = "?";
        if (srcIdx >= 0) {
          producerStep = findProducingStepForOutputSlot(slots_, numSlots_, srcIdx);
          if (producerStep >= 0) producerName = slots_[producerStep].ident.opName;
        } else if (srcIdx < 0 && srcIdx != -9999) {
          producerName = "ext[" + std::to_string(-(srcIdx + 1)) + "]";
        }
        std::string msg = "UNKNOWN dtype on input[" + std::to_string(i)
            + "] of slot " + std::to_string(stepIdx) + " (" + slot.ident.opName
            + "). Producer: step " + std::to_string(producerStep)
            + " (" + producerName + "), srcIdx=" + std::to_string(srcIdx)
            + ". Shape: " + ShapeUtils::shapeAsString(inShape);
        DSP_DIAG_SLOT(SHAPE, stepIdx,
            "UNKNOWN_DTYPE_INPUT: %s", msg.c_str());
        sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(
            static_cast<int>(Status::KERNEL_FAILURE));
        sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(msg.c_str());
        return Status::KERNEL_FAILURE;
      }
    }

    ShapeList* shapeList = nullptr;
    try {
      if (!slot.shapeCache.staticOutputShapeInfos.empty()) {
        shapeList = new ShapeList();
        for (auto& shapeInfo : slot.shapeCache.staticOutputShapeInfos) {
          shapeList->push_back(shapeInfo.data());
        }
      } else if (slot.isListOp()) {
        // ADR-0152: DeclarableListOp::calculateOutputShape() always throws by
        // design (a list has no static shape function). A dense list-op output
        // (read_list/gather_list/stack_list/pick_list/size_list) is only
        // knowable from the list's CURRENT CONTENTS, after executeListSlot()
        // actually runs the op -- never from input shapes alone, so there is
        // nothing useful to pre-compute here. Push one placeholder scalar shape
        // per declared output; executeListSlot() installs the op's own,
        // correctly-shaped result directly into outputSlots_ after execution,
        // so this placeholder's exact value is never observed downstream.
        //
        // Every list op has a dtype source: create_list (no inputs) carries its
        // declared element dtype as D_ARG(0) (TensorArray.java), every other
        // list op takes the list/inputs. ctx.dataType() throws when neither
        // exists, which is a real graph-construction error -- never defaulted.
        // The one exception is the create_list contract itself: without a D_ARG
        // the list is typed by its writes (create_list.cpp adopts the first
        // written element's dtype; Java TensorArray#isElementTypeFromWrites), so
        // at creation there is no element dtype to give. Its outputs are the
        // list handle and the INT32 counter scalar create_list publishes, and
        // the placeholder takes the counter's INT32 for both.
        const bool listTypedByWrites =
            slot.ident.opName == "create_list" && ctx.numD() == 0 && ctx.width() == 0;
        const DataType listPlaceholderDtype = listTypedByWrites ? DataType::INT32 : ctx.dataType();
        shapeList = new ShapeList();
        for (int o = 0; o < slot.wiring.numOutputs; o++) {
          shapeList->push_back(
              ConstantShapeHelper::getInstance().createShapeInfo(listPlaceholderDtype, 'c', {1, 1}));
        }
      } else {
        shapeList = slot.ident.op->calculateOutputShape(&inputShapes, ctx);
      }

      // ── Diagnostic: log shape inference results for reduce ops ──────────
      // This catches concurrency bugs where keepDims=true produces wrong rank.
      if (shapeList != nullptr && shapeList->size() > 0 && DSP_DIAG_ENABLED(SHAPE)) {
        std::string outShapeStr;
        for (int si = 0; si < static_cast<int>(shapeList->size()); si++) {
          if (si > 0) outShapeStr += ", ";
          if (shapeList->at(si) != nullptr) {
            outShapeStr += ShapeUtils::shapeAsString(shapeList->at(si));
            outShapeStr += "{order=";
            outShapeStr.push_back(shape::order(shapeList->at(si)));
            outShapeStr += ",strides=[";
            const auto rank = shape::rank(shapeList->at(si));
            const auto* strides = shape::stride(shapeList->at(si));
            for (int d = 0; d < rank; d++) {
              if (d > 0) outShapeStr += ",";
              outShapeStr += std::to_string(strides[d]);
            }
            outShapeStr += "]}";
          } else {
            outShapeStr += "null";
          }
        }
        std::string inShapeStr;
        for (int si = 0; si < static_cast<int>(inputShapes.size()); si++) {
          if (si > 0) inShapeStr += ", ";
          inShapeStr += inputShapes.at(si) ? ShapeUtils::shapeAsString(inputShapes.at(si)) : "null";
        }
        DSP_DIAG_SLOT(SHAPE, stepIdx,
            "SHAPE_INFER_RESULT: slot %d (%s) bArgs=%d iArgs=%d width=%lu "
            "inputs=[%s] -> outputs=[%s] tid=%lu exec=%d",
            stepIdx, slot.ident.opName.c_str(),
            slot.args.numBArgs, slot.args.numIArgs,
            (unsigned long)ctx.width(),
            inShapeStr.c_str(), outShapeStr.c_str(),
            (unsigned long)std::hash<std::thread::id>{}(std::this_thread::get_id()),
            executeCount_);
      }
    } catch (const std::exception& e) {
      DSP_DIAG_SLOT(SHAPE, stepIdx, "shape inference EXCEPTION at slot %d (%s): %s",
                stepIdx, slot.ident.opName.c_str(), e.what());
      // Propagate the root shape-inference detail; KERNEL_FAILURE (50) is only
      // the transport status and must never be the sole Java-visible message.
      std::string inputShapeStr;
      for (int ii = 0; ii < slot.wiring.numInputs; ii++) {
        if (ii > 0) inputShapeStr += ", ";
        inputShapeStr += inputs[ii] ? ShapeUtils::shapeAsString(inputs[ii]) : "null";
      }
      // Build a short srcIdx summary FIRST (won't be truncated)
      std::string srcIdxSummary;
      for (int ii = 0; ii < slot.wiring.numInputs; ii++) {
        if (ii > 0) srcIdxSummary += ",";
        int srcIdx = slot.wiring.inputSourceIndices[ii];
        srcIdxSummary += "i" + std::to_string(ii) + "=";
        if (srcIdx < 0) {
          int extIdx = -(srcIdx + 1);
          srcIdxSummary += "ext" + std::to_string(extIdx);
        } else {
          int producerStep = findProducingStepForOutputSlot(slots_, numSlots_, srcIdx);
          if (producerStep >= 0) {
            srcIdxSummary += "s" + std::to_string(producerStep);
            srcIdxSummary += "(";
            srcIdxSummary += slots_[producerStep].ident.opName;
            srcIdxSummary += slots_[producerStep].frozenConstantSlot() ? ",FR" : "";
            srcIdxSummary += slots_[producerStep].flags.isDynamicShape ? ",DYN" : "";
            srcIdxSummary += ")";
          } else {
            srcIdxSummary += "slot" + std::to_string(srcIdx);
          }
        }
      }

      std::string smallInputValueStr;
      for (int ii = 0; ii < slot.wiring.numInputs; ii++) {
        if (inputs[ii] == nullptr) continue;
        auto dt = inputs[ii]->dataType();
        auto len = inputs[ii]->lengthOf();
        if ((dt == INT32 || dt == INT64 || dt == BOOL) && len > 0 && len <= 16) {
          if (!smallInputValueStr.empty()) smallInputValueStr += " | ";
          smallInputValueStr += "input[";
          smallInputValueStr += std::to_string(ii);
          smallInputValueStr += "]=";
          smallInputValueStr += dspDumpHostDeviceValues(inputs[ii], 16);
        }
      }
      std::string upstreamTraceStr;
      for (int ii = 0; ii < slot.wiring.numInputs; ii++) {
        if (ii > 0) upstreamTraceStr += " | ";
        upstreamTraceStr += "input[";
        upstreamTraceStr += std::to_string(ii);
        upstreamTraceStr += "]=>";
        std::vector<int> seenSlotSteps;
        appendUpstreamControlTrace(upstreamTraceStr, slot.wiring.inputSourceIndices[ii], 3,
                                   slots_, numSlots_, outputSlots_, totalOutputSlots_,
                                   externalArrays, numExt, externalInputNames_,
                                   seenSlotSteps);
      }
      // Compose via std::string: the previous fixed snprintf buffer truncated
      // exactly the src=/vals= fields needed to diagnose value-dependent
      // shape failures (observed cut mid-token at "src").
      std::string errMsg = "slot " + std::to_string(stepIdx) + " (" +
          slot.ident.opName + ") shape inference failed: " + e.what() +
          " | inputs=[" + inputShapeStr + "] iArgs=" +
          std::to_string(slot.args.numIArgs) +
          " frozenConst=" + std::to_string(slot.frozenConstantSlot() ? 1 : 0) +
          " state=" + slot.slotPhase.displayName() +
          " execCount=" + std::to_string(executeCount_) +
          " src=[" + srcIdxSummary + "]";
      // Append actual iArgs values for reshape/shape debugging
      if (slot.args.numIArgs > 0) {
        errMsg += " iArgValues=[";
        for (int ia = 0; ia < slot.args.numIArgs; ia++) {
          if (ia > 0) errMsg += ",";
          errMsg += std::to_string(slot.args.iArgs[ia]);
        }
        errMsg += "]";
      }
      if (!smallInputValueStr.empty()) {
        errMsg += " vals=[";
        errMsg += smallInputValueStr;
        errMsg += "]";
      }
      if (!upstreamTraceStr.empty()) {
        errMsg += " upstream=[";
        errMsg += upstreamTraceStr;
        errMsg += "]";
      }
      // Mirror the fields into the diagnostics stream as separate lines so
      // they survive any downstream error-message plumbing limits.
      DSP_DIAG_SLOT(SHAPE, stepIdx, "SHAPE_FAIL_SRC: slot=%d src=[%s]",
                    stepIdx, srcIdxSummary.c_str());
      DSP_DIAG_SLOT(SHAPE, stepIdx, "SHAPE_FAIL_VALS: slot=%d %s",
                    stepIdx, smallInputValueStr.c_str());
      DSP_DIAG_SLOT(SHAPE, stepIdx, "SHAPE_FAIL_UPSTREAM: slot=%d %s",
                    stepIdx, upstreamTraceStr.c_str());
      // Post-mortem deep probe (cold error path only): for each small control
      // input dump the parent buffer's host-mirror contents, the actual flags
      // and the wrapper's view offset. Observation only (INC-a446361bea71): no
      // forced D2H and no buffer() (which allocates + syncs on CUDA and can
      // throw on host backends); pAct/sAct separate device-side staleness from
      // host staleness, and the offset-applied host pointer catches a wrapper
      // whose live pointer diverges from db->primary().
      if (DSP_DIAG_ENABLED(SHAPE)) {
        for (int ii = 0; ii < slot.wiring.numInputs; ii++) {
          NDArray* in = inputs[ii];
          if (in == nullptr || in->dataBuffer() == nullptr) continue;
          const auto dt = in->dataType();
          if (dt != INT32 && dt != INT64 && dt != BOOL) continue;
          auto* db = in->dataBuffer();
          const auto dbElems = db->getNumElements();
          if (dbElems <= 0 || dbElems > 64) continue;
          const int dumpN = static_cast<int>(dbElems < 4 ? dbElems : 4);
          float hostVals[16];
          const int nh = dspReadHostValues(db, dt, dbElems, hostVals, dumpN);
          // The offset-applied host pointer NDArray::e() would read, read only
          // when the host mirror is already actual.
          const void* hostReadPtr = DSP_HOST_BUF(in);
          long long hostReadVal = 0;
          if (hostReadPtr != nullptr && db->isPrimaryActual() && dt == INT64) {
            hostReadVal = static_cast<long long>(
                reinterpret_cast<const sd::LongType*>(hostReadPtr)[0]);
          } else if (hostReadPtr != nullptr && db->isPrimaryActual() && dt == INT32) {
            hostReadVal = static_cast<long long>(
                reinterpret_cast<const int*>(hostReadPtr)[0]);
          }
          DSP_DIAG_SLOT(SHAPE, stepIdx,
              "SHAPE_FAIL_DEEP: slot=%d input=%d wrapperOffset=%lld dbElems=%lld "
              "hostMirror=%s pAct=%d sAct=%d "
              "hostReadPtr=%p hostReadVal=%lld dbPrimary=%p special=%p",
              stepIdx, ii, static_cast<long long>(in->offset()),
              static_cast<long long>(dbElems),
              dspFormatValues(hostVals, nh).c_str(),
              db->isPrimaryActual() ? 1 : 0, db->isSpecialActual() ? 1 : 0,
              hostReadPtr, hostReadVal, db->primary(), db->special());
        }
      }
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(
          static_cast<int>(Status::KERNEL_FAILURE));
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(errMsg.c_str());
      return Status::KERNEL_FAILURE;
    }
    if (shapeList == nullptr || shapeList->size() == 0) {
      DSP_DIAG_SLOT(SHAPE, stepIdx, "shape inference returned null for slot %d (%s)",
                stepIdx, slot.ident.opName.c_str());
      char errBuf[512];
      snprintf(errBuf, sizeof(errBuf), "slot %d (%s) shape inference returned null/empty",
               stepIdx, slot.ident.opName.c_str());
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(
          static_cast<int>(Status::KERNEL_FAILURE));
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(errBuf);
      return Status::KERNEL_FAILURE;
    }

    outputShapes.resize(shapeList->size());
    for (int i = 0; i < static_cast<int>(shapeList->size()); i++) {
      try {
        auto& shapeHelper = ConstantShapeHelper::getInstance();
        auto* rawShape = const_cast<LongType*>(shapeList->at(i));
        // Preserve ARRAY_IS_VIEW for trait-declared view outputs so later
        // logical materialization honors this shape's strides. Every other
        // output is a new array: it is interned as the dense array the plan
        // allocates for it, not with the strides and flags of the input its
        // shape function copied.
        auto cached = i == 0 && slot.isViewCapableOp()
                          ? shapeHelper.bufferForShapeInfoWithView(rawShape)->primary()
                          : shapeHelper.createFromExisting(denseOutputShapeInfo(rawShape));
        outputShapes[i] = cached;
      } catch (const std::exception& e) {
        safeSetErrorContext(1, e.what());
        DSP_DIAG_SLOT(SHAPE, stepIdx, "shape cache interning EXCEPTION at slot %d (%s) output[%d]: %s",
                  stepIdx, slot.ident.opName.c_str(), i, e.what());
        delete shapeList;
        dspPropagateSlotError(
            stepIdx, slot,
            (std::string("shape cache interning failed for output ") +
             std::to_string(i) + ": " + e.what()).c_str(),
            "", "", "");
        return Status::KERNEL_FAILURE;
      }
    }

    // Validate output shapes: UNKNOWN dtype in any output is a bug.
    // The pre-calculateOutputShape input validation above should have caught
    // UNKNOWN inputs before they poison shape inference.  If we still see
    // UNKNOWN here, a new code path is leaking it — fail hard so we find it.
    for (int i = 0; i < static_cast<int>(outputShapes.size()); i++) {
      if (ArrayOptions::dataType(outputShapes[i]) == DataType::UNKNOWN) {
        std::string msg = "calculateOutputShape produced UNKNOWN dtype for output["
            + std::to_string(i) + "] of slot " + std::to_string(stepIdx)
            + " (" + slot.ident.opName + "). Input dtypes:";
        for (int ii = 0; ii < slot.wiring.numInputs; ii++) {
          msg += " i" + std::to_string(ii) + "=";
          msg += inputs[ii] ? DataTypeUtils::asString(inputs[ii]->dataType()) : "null";
        }
        DSP_DIAG_SLOT(SHAPE, stepIdx, "UNKNOWN_DTYPE_OUTPUT: %s", msg.c_str());
        sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(
            static_cast<int>(Status::KERNEL_FAILURE));
        sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(msg.c_str());
        delete shapeList;
        return Status::KERNEL_FAILURE;
      }
    }

    if (!planLifecycle_.isSlotBySlot() && executeCount_ > 0 && slot.shapeCacheValid() &&
        slot.flags.outputShapeDependsOnInputValues && !slot.flags.isDynamicShape &&
        !slot.shapeCache.cachedOutputShapes.empty()) {
      bool sameOutputShapeCount = slot.shapeCache.cachedOutputShapes.size() == outputShapes.size();
      bool outputShapesMatch = sameOutputShapeCount;
      if (outputShapesMatch) {
        for (size_t i = 0; i < outputShapes.size(); i++) {
          const LongType* oldShape = slot.shapeCache.cachedOutputShapes[i];
          const LongType* newShape = outputShapes[i];
          // Compare shapes (dimensions) and data type only — NOT the full extras field.
          // reshape_no_copy can produce identical shapes with different flags
          // (ARRAY_NEEDS_COPY vs ARRAY_COPY_OFFSET_INPUT_0) depending on whether
          // reshapeNoAlloc succeeds, and those flag differences are not shape changes.
          if (oldShape == nullptr || newShape == nullptr ||
              !shape::equalsSoft(const_cast<LongType*>(oldShape),
                                 const_cast<LongType*>(newShape)) ||
              ArrayOptions::dataType(oldShape) != ArrayOptions::dataType(newShape)) {
            // Before reporting mismatch, double-check it's a real shape/type change
            // and not just a flags-only difference (e.g. ARRAY_NEEDS_COPY toggle)
            if (oldShape != nullptr && newShape != nullptr &&
                shape::equalsSoft(const_cast<LongType*>(oldShape),
                                   const_cast<LongType*>(newShape)) &&
                ArrayOptions::dataType(oldShape) == ArrayOptions::dataType(newShape)) {
              // Shapes and dtype match — this is a flags-only difference, not a shape change.
              // Update cached shape info to pick up new flags but don't error.
              continue;
            }
            outputShapesMatch = false;
            break;
          }
        }
      }

      if (!outputShapesMatch) {
        if (allowRestabilization) {
          if (allowWarmupValueShapeClassification) {
            DSP_DIAG(SHAPE,
                     "VALUE_DEP_WARMUP_SHAPE_DRIFT: slot %d (%s) output shape changed "
                     "on first SHAPES_FROZEN execution (execCount=%d phase=%s). "
                     "Updating cached shapes so Step 3 can reclassify the slot as dynamic.",
                     stepIdx, slot.ident.opName.c_str(), executeCount_,
                     planLifecycle_.displayName());
          } else {
            DSP_DIAG(SHAPE,
                     "FROZEN_RESTABILIZE: slot %d (%s) output shape changed during SHAPES_FROZEN "
                     "but the controlling value-shape chain is plan-internal and "
                     "planPhase=%s (< SEALED). Updating cached shapes.",
                     stepIdx, slot.ident.opName.c_str(), planLifecycle_.displayName());
          }
        } else {
          std::string oldShapesStr;
          std::string newShapesStr;
          for (size_t i = 0; i < std::max(slot.shapeCache.cachedOutputShapes.size(), outputShapes.size()); i++) {
            if (i > 0) {
              oldShapesStr += ", ";
              newShapesStr += ", ";
            }
            oldShapesStr += (i < slot.shapeCache.cachedOutputShapes.size() && slot.shapeCache.cachedOutputShapes[i] != nullptr)
                ? ShapeUtils::shapeAsString(slot.shapeCache.cachedOutputShapes[i])
                : "null";
            newShapesStr += (i < outputShapes.size() && outputShapes[i] != nullptr)
                ? ShapeUtils::shapeAsString(outputShapes[i])
                : "null";
          }

          std::string inputShapeStr;
          for (int ii = 0; ii < slot.wiring.numInputs; ii++) {
            if (ii > 0) inputShapeStr += ", ";
            inputShapeStr += inputs[ii] ? ShapeUtils::shapeAsString(inputs[ii]) : "null";
          }

          std::string smallInputValueStr;
          for (int ii = 0; ii < slot.wiring.numInputs; ii++) {
            if (inputs[ii] == nullptr) continue;
            auto dt = inputs[ii]->dataType();
            auto len = inputs[ii]->lengthOf();
            if ((dt == INT32 || dt == INT64 || dt == BOOL) && len > 0 && len <= 16) {
              if (!smallInputValueStr.empty()) smallInputValueStr += " | ";
              smallInputValueStr += "input[";
              smallInputValueStr += std::to_string(ii);
              smallInputValueStr += "]=";
              smallInputValueStr += dspDumpHostDeviceValues(inputs[ii], 16);
            }
          }

          std::string upstreamTraceStr;
          for (int ii = 0; ii < slot.wiring.numInputs; ii++) {
            if (ii > 0) upstreamTraceStr += " | ";
            upstreamTraceStr += "input[";
            upstreamTraceStr += std::to_string(ii);
            upstreamTraceStr += "]=>";
            std::vector<int> seenSlotSteps;
            appendUpstreamControlTrace(upstreamTraceStr, slot.wiring.inputSourceIndices[ii], 3,
                                       slots_, numSlots_, outputSlots_, totalOutputSlots_,
                                       externalArrays, numExt, externalInputNames_,
                                       seenSlotSteps);
          }

          std::string errMsg = "LIFECYCLE_ERROR: value-dependent output shape changed at slot " +
              std::to_string(stepIdx) + " (" + slot.ident.opName + ") during SHAPES_FROZEN phase "
              "(execCount=" + std::to_string(executeCount_) + "). oldShapes=[" + oldShapesStr +
              "] newShapes=[" + newShapesStr + "] inputs=[" + inputShapeStr + "]";
          if (!smallInputValueStr.empty()) {
            errMsg += " smallInputs=[" + smallInputValueStr + "]";
          }
          if (!upstreamTraceStr.empty()) {
            errMsg += " upstream=[" + upstreamTraceStr + "]";
          }

          DSP_DIAG(SHAPE, "%s", errMsg.c_str());
          if (DspDiagnostics::getInstance().isEnabled(DSP_DIAG_VERIFY)) {
            dspDumpSlotInputs(stepIdx, slot.ident.opName.c_str(),
                              slot.wiring.numInputs, slot.wiring.inputSourceIndices, slot.wiring.inputSourceTypes,
                              outputSlots_, totalOutputSlots_,
                              externalArrays, numExt, externalInputNames_,
                              "value-shape-mismatch", 8);
          }
          sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(
              static_cast<int>(Status::KERNEL_FAILURE));
          sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(errMsg.c_str());
          delete shapeList;
          return Status::KERNEL_FAILURE;
        }
      }

      // Shapes are still frozen-stable. Update only the key, keep the original
      // cached shape-info pointers to avoid churn during steady-state replay.
      if (allowRestabilization && !outputShapesMatch) {
        slot.shapeCache.cachedShapeKey = shapeKey;
        slot.shapeCache.cachedOutputShapes = outputShapes;
        sanitizeCachedOutputShapes(slot, outputSlots_, totalOutputSlots_,
                                   externalArrays, numExt);
        if (!slot.slotPhase.shapeCacheValid) {
          slot.slotPhase.markShapeCached();  // PRIMARY
        }
      } else {
        slot.shapeCache.cachedShapeKey = shapeKey;
        outputShapes = slot.shapeCache.cachedOutputShapes;
      }
    } else {
      slot.shapeCache.cachedShapeKey = shapeKey;
      slot.shapeCache.cachedOutputShapes = outputShapes;
      sanitizeCachedOutputShapes(slot, outputSlots_, totalOutputSlots_,
                                 externalArrays, numExt);
      if (!slot.slotPhase.shapeCacheValid) {
        slot.slotPhase.markShapeCached();  // PRIMARY
      }
    }

    delete shapeList;
  }

  // ── Capture probe: after Step 2 (shape inference) ────────────────────────
  {
    bool _capInvalid = false;
    void* _capStream = dspGetExecutionStream();
    DSP_CAPTURE_PROBE(_capStream,
                      stepIdx, "AFTER_SHAPE_INFERENCE",
                      slot.ident.opName.c_str(), _capInvalid);
  }

  // ── Step 3: Allocate/reuse outputs ───────────────────────────────────────
  // Use the shape function's output count (not the graph wiring count) so the
  // op sees the same outputWidth() as InferenceSession. Extra outputs beyond
  // numWiredOutputs are untracked scratch arrays.
  int numShapeFnOutputs = static_cast<int>(outputShapes.size());
  int numWiredOutputs = slot.wiring.numOutputs;
  int numActualOutputs = numShapeFnOutputs;
  static thread_local std::vector<NDArray*> outputs;
  outputs.resize(numActualOutputs);
  // Zero-init all entries (resize doesn't zero for pointers)
  for (int i = 0; i < numActualOutputs; i++) outputs[i] = nullptr;
  bool outputsReady = false;
  // Some ops (notably inference-only flash attention and ONNX multi-head
  // attention) keep their logical output positions for ABI compatibility
  // while explicitly opting out of materialization. Optional masks/cache
  // placeholders are runtime values, so re-check them after input binding
  // instead of treating every extra input position as live -- via the SAME
  // shared predicate AttentionContract.cpp's admission-time check uses
  // (kernelspec::attentionAuxOutputsElided, AttentionContract.h), so the
  // op-name list and the mask/cache rank thresholds can never drift between
  // admission time and this runtime recheck.
  bool elisionInputsBuilt = false;
  std::vector<LongType> inputLengths;
  std::vector<int> inputRanks;
  const kernelspec::KernelSpec* elisionRow = nullptr;
  auto isOptionalOutput = [&](int outputIndex) -> bool {
    const bool overflow = outputIndex > 0 && outputIndex >= slot.wiring.numOutputs;
    if (!overflow) {
      if (slot.wiring.optionalOutputMask == nullptr || outputIndex < 0 ||
          outputIndex >= slot.wiring.numOutputs || slot.wiring.optionalOutputMask[outputIndex] == 0) {
        return false;
      }
    }
    if (!elisionInputsBuilt) {
      inputLengths.reserve(inputs.size());
      inputRanks.reserve(inputs.size());
      for (NDArray* array : inputs) {
        inputLengths.push_back(array != nullptr && !array->isEmpty() ? array->lengthOf() : 0);
        inputRanks.push_back(array != nullptr ? array->rankOf() : 0);
      }
      elisionRow = kernelspec::metaOpRow(slot);
      elisionInputsBuilt = true;
    }
    if (!overflow) {
      return kernelspec::planOutputElided(slot.wiring.optionalOutputMask, slot.wiring.numOutputs,
                                          outputIndex, elisionRow, inputLengths, inputRanks);
    }
    return kernelspec::attentionAuxOutputsElided(elisionRow, inputLengths, inputRanks);
  };
  auto makeOptionalOutputPlaceholder = [&](int outputIndex) -> NDArray* {
    const LongType* expectedShape = outputShapes[outputIndex];
    int outputSlot = (outputIndex < numWiredOutputs)
                         ? slot.wiring.outputSlotIndices[outputIndex]
                         : -1;
    if (outputSlot >= 0 && outputSlot < totalOutputSlots_) {
      NDArray* existing = outputSlots_[outputSlot];
      if (existing != nullptr && existing->hasValidShapeInfo() &&
          kernelspec::elidedOutputPlaceholder(existing) &&
          shape::equalsSoft(existing->shapeInfo(), expectedShape) &&
          ArrayOptions::dataType(existing->shapeInfo()) ==
              ArrayOptions::dataType(expectedShape)) {
        return existing;
      }
    } else if (outputSlot < 0) {
      const int cacheIdx = stepIdx * MAX_OUTPUTS_PER_SLOT + outputIndex;
      if (cacheIdx >= 0 && cacheIdx < untrackedOutputCacheSize_) {
        NDArray* cached = untrackedOutputCache_[cacheIdx];
        if (cached != nullptr && cached->hasValidShapeInfo() &&
            kernelspec::elidedOutputPlaceholder(cached) &&
            shape::equalsSoft(cached->shapeInfo(), expectedShape) &&
            ArrayOptions::dataType(cached->shapeInfo()) ==
                ArrayOptions::dataType(expectedShape)) {
          return cached;
        }
        if (cached != nullptr) {
          deferredSlotDeletes_.push_back(cached);
          untrackedOutputCache_[cacheIdx] = nullptr;
        }
      }
    }
    // Keep the logical output shape and dtype visible to DeclarableOp while
    // marking the array empty (kernelspec::makeElidedOutputPlaceholder, the one
    // constructor of the flagged form). This lets fastpath validation and
    // tracing run without allocating the quadratic scores/logits buffers.
    NDArray* placeholder = kernelspec::makeElidedOutputPlaceholder(expectedShape);
    if (outputSlot >= 0 && outputSlot < totalOutputSlots_) {
      writeOutputSlot(outputSlot, placeholder, "optional-output-placeholder");
      outputSlots_[outputSlot] = placeholder;
      DSP_DIAG_SLOT_WRITE(outputSlot, slot.ident.opName.c_str(), 0, stream,
                          "optional-output-placeholder");
    } else if (outputSlot < 0) {
      const int cacheIdx = stepIdx * MAX_OUTPUTS_PER_SLOT + outputIndex;
      if (cacheIdx >= 0 && cacheIdx < untrackedOutputCacheSize_) {
        untrackedOutputCache_[cacheIdx] = placeholder;
      }
    }
    return placeholder;
  };

  // ── In-place fusion: reuse input buffer as output ──
  // Guard on the input *index* (always non-negative for valid in-place ops),
  // NOT inPlaceSourceSlot() which returns negative for external-sourced inputs.
  // External inputs are valid in-place sources — they're in the inputs[] array.
  if (slot.isInPlaceFused() && slot.inPlaceFusedInputIdx() >= 0 &&
      slot.inPlaceFusedInputIdx() < slot.wiring.numInputs && numActualOutputs >= 1) {
    NDArray* inPlaceBuffer = inputs[slot.inPlaceFusedInputIdx()];
    if (inPlaceBuffer != nullptr) {
      const LongType* expectedShape = outputShapes[0];
      if (shape::equalsSoft(inPlaceBuffer->shapeInfo(), expectedShape) &&
          ArrayOptions::dataType(inPlaceBuffer->shapeInfo()) == ArrayOptions::dataType(expectedShape)) {
        outputs[0] = inPlaceBuffer;
        int slotIdx = slot.wiring.outputSlotIndices[0];
        if (slotIdx >= 0 && slotIdx < totalOutputSlots_) {
          NDArray* prevOut = outputSlots_[slotIdx];
          if (prevOut != nullptr && prevOut != inPlaceBuffer) {
            bool hasDynamicUpstream = hasTransitiveDynamicUpstream(slots_, numSlots_, stepIdx);
            if (executeCount_ <= 1 || hasDynamicUpstream || inShapeChangeWarmup_) {
              // Upstream dynamic-shape op reassigned its output (e.g., to empty on a zeroed
              // input frame); retire this slot's stale alias before publishing the new buffer
              // so writeOutputSlot does not misclassify the follow-through as a frozen violation.
              invalidateSnapshotForSlot(slotIdx);
              discardCachedSlotArray(slotIdx, prevOut, "in-place-fused-reassign");
              slot.slotPhase.reset();
              if (hasDynamicUpstream && slot.markDynamicShape()) {
                refreshDynamicSegmentBoundaryAnalysis();
              }
            }
          }
          writeOutputSlot(slotIdx, inPlaceBuffer, "in-place-fused");
          DSP_DIAG_SLOT_WRITE(slotIdx, slot.ident.opName.c_str(),
                              inPlaceBuffer != nullptr && inPlaceBuffer->dataBuffer() != nullptr
                                  ? inPlaceBuffer->dataBuffer()->getLenInBytes()
                                  : 0,
                              stream, "in-place-fused");
        }

        for (int i = 1; i < numActualOutputs; i++) {
          if (isOptionalOutput(i)) {
            outputs[i] = makeOptionalOutputPlaceholder(i);
            continue;
          }
          int si = (i < numWiredOutputs) ? slot.wiring.outputSlotIndices[i] : -1;
          if (si < 0) {
            int cacheIdx = stepIdx * MAX_OUTPUTS_PER_SLOT + i;
            if (cacheIdx < untrackedOutputCacheSize_) {
              NDArray* cached = untrackedOutputCache_[cacheIdx];
              if (cached != nullptr && cached->hasValidShapeInfo() &&
                  shape::equalsSoft(cached->shapeInfo(), outputShapes[i]) &&
                  ArrayOptions::dataType(cached->shapeInfo()) == ArrayOptions::dataType(outputShapes[i])) {
                size_t requiredBytes = static_cast<size_t>(shape::length(outputShapes[i])) *
                                       DataTypeUtils::sizeOf(ArrayOptions::dataType(outputShapes[i]));
                auto* cachedDb = cached->dataBuffer();
                size_t availableBytes = (cachedDb != nullptr) ? cachedDb->getLenInBytes() : 0;
                if (requiredBytes <= availableBytes) {
                  outputs[i] = cached;
                  continue;
                }
                DSP_DIAG(MEMORY,
                         "UNTRACKED_CACHE_SKIP: step %d output %d buffer too small "
                         "(required=%zu available=%zu) — reallocating",
                         stepIdx, i, requiredBytes, availableBytes);
              }
              deferredSlotDeletes_.push_back(cached);
              untrackedOutputCache_[cacheIdx] = nullptr;
              if (sd::Environment::getInstance().isDebug()) {
                scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
                    "AFTER_untrackedCache1_delete", executeCount_);
              }
            }
            outputs[i] = new NDArray(denseOutputShapeInfo(outputShapes[i]), true);
            if (cacheIdx < untrackedOutputCacheSize_) {
              untrackedOutputCache_[cacheIdx] = outputs[i];
            }
            continue;
          }
          const LongType* shapeInfo = outputShapes[i];
          auto dt = ArrayOptions::dataType(shapeInfo);
          outputs[i] = new NDArray(denseOutputShapeInfo(shapeInfo), dt, true);
          writeOutputSlot(si, outputs[i], "alloc-output");
          DSP_DIAG_SLOT_WRITE(si, slot.ident.opName.c_str(),
                              outputs[i]->dataBuffer() != nullptr
                                  ? outputs[i]->dataBuffer()->getLenInBytes()
                                  : 0,
                              stream, "alloc-output");
          outputSlots_[si] = outputs[i];
        }

        outputsReady = true;
      }
    }
  }

  // ── In-place view assign: assign(viewTarget, src) writes into input 0's view ──
  // Matches InferenceSession.java:4017 & :6919: SDVariable.put assigns each slice
  // through a create_view of the target array; allocating a fresh output slot would
  // leave the target array untouched. Never mutates a caller-owned external input.
  if (!outputsReady && slot.ident.opName == "assign" && slot.wiring.numInputs >= 2 &&
      numActualOutputs >= 1 && slot.wiring.inputSourceIndices[0] >= 0 &&
      inputs[0] != nullptr && inputs[0]->isView() &&
      outputShapes[0] != nullptr &&
      ArrayOptions::dataType(outputShapes[0]) == inputs[0]->dataType() &&
      shape::shapeEquals(inputs[0]->shapeInfo(), outputShapes[0])) {
    int si = slot.wiring.outputSlotIndices[0];
    outputs[0] = inputs[0];
    if (si >= 0 && si < totalOutputSlots_) {
      outputSlots_[si] = outputs[0];
    }
    outputsReady = true;
  }

  // ── View-capable ops: share input 0's DataBuffer for output 0 ──────────
  if (!outputsReady && slot.isViewCapableOp() && slot.wiring.numInputs >= 1 && numActualOutputs >= 1) {
    NDArray* input0 = inputs[0];
    if (input0 != nullptr) {
      // VIEW-INPUT0-DEV: the device buffer this view op reads (input0) vs the current array at its
      // source slot. slotMatch=0 means the resolved input diverged from the producer's slot install
      // (the GQA K/V dead-attention signature: consumer reads a fresh/zero buffer, not the producer view).
      if (input0->dataBuffer() != nullptr) {
        int __src0 = slot.wiring.inputSourceIndices[0];
        NDArray* __slotArr = (__src0 >= 0 && __src0 < totalOutputSlots_) ? outputSlots_[__src0] : nullptr;
        DSP_DIAG_SLOT(MEMORY, stepIdx,
            "VIEW-INPUT0-DEV: op=%s src0=%d input0Dev=%p slotArrDev=%p slotMatch=%d len=%lld",
            slot.ident.opName.c_str(), __src0,
            (void*)input0->dataBuffer()->special(),
            (void*)(__slotArr != nullptr && __slotArr->dataBuffer() != nullptr ? __slotArr->dataBuffer()->special() : nullptr),
            (input0 == __slotArr) ? 1 : 0, (long long)input0->lengthOf());
      }
      int slotIdx = slot.wiring.outputSlotIndices[0];
      NDArray* view = nullptr;
      LongType viewOffset = 0;
      NDArray* installedView =
          slotIdx >= 0 && slotIdx < totalOutputSlots_ ? outputSlots_[slotIdx] : nullptr;
      const LongType* exactViewShape = outputShapes[0];
      if (tl_graphExecutionActive && slot.shapeCacheValid() &&
          !slot.shapeCache.cachedOutputShapes.empty() &&
          slot.shapeCache.cachedOutputShapes[0] != nullptr) {
        // Capture must consume the shape sealed during warmup. Re-evaluating a
        // value-dependent reshape target while capture is active can observe a
        // device-only update through stale host shape data.
        exactViewShape = slot.shapeCache.cachedOutputShapes[0];
      }

      ViewCreateResult vcr;
      if (isExactExistingViewForSlot(
              slot, input0, exactViewShape, inputs.data(), slot.wiring.numInputs,
              installedView, &viewOffset)) {
        view = installedView;
        vcr = VIEW_CREATED;
        DSP_DIAG_SLOT(EXECUTE, stepIdx,
            "EXACT_VIEW_REUSE: slot=%d op=%s capture=%d offset=%lld",
            stepIdx, slot.ident.opName.c_str(), tl_graphExecutionActive ? 1 : 0,
            static_cast<long long>(viewOffset));
      } else if (tl_graphExecutionActive && slot.slotPhase.isViewProducer) {
        // A sealed view producer must reuse the exact wrapper established during
        // warmup. Re-running shape resolution or constructing a
        // ConstantShapeBuffer here can invalidate CUDA capture.
        DSP_DIAG_SLOT(EXECUTE, stepIdx,
            "CAPTURE_VIEW_REUSE_REQUIRED: slot=%d op=%s installed=%p input=%p",
            stepIdx, slot.ident.opName.c_str(), (void*)installedView, (void*)input0);
        dspPropagateSlotError(
            stepIdx, slot,
            "CUDA graph capture required a warmup-installed view wrapper, but none was reusable",
            "", "", "");
        return Status::KERNEL_FAILURE;
      } else if (tl_graphExecutionActive) {
        // Some view-capable ops legitimately materialize an owned output. A
        // reshape after a non-contiguous permute is one example. Warmup already
        // classified this slot as owned, so skip view construction during
        // capture and let the normal cached-output path record the copy kernel.
        vcr = VIEW_OFFSET_FN_FAIL;
        DSP_DIAG_SLOT(EXECUTE, stepIdx,
            "CAPTURE_OWNED_VIEW_CAPABLE_EXEC: slot=%d op=%s installed=%p input=%p",
            stepIdx, slot.ident.opName.c_str(), (void*)installedView, (void*)input0);
      } else {
        vcr = tryCreateViewForSlot(
            stepIdx, slot, input0, outputShapes[0],
            inputs.data(), slot.wiring.numInputs,
            &view, &viewOffset);
      }

      if (vcr == VIEW_OFFSET_FN_FAIL) {
        // The op's own ViewOffsetFn reported no view is possible for this call — fall through to allocate
      } else if (vcr == VIEW_CREATED) {
        outputs[0] = view;
        if (slotIdx >= 0 && slotIdx < totalOutputSlots_) {
          // DIAGNOSTIC: trace view-op-install buffer stability for lifecycle debugging
          NDArray* oldCached = outputSlots_[slotIdx];
          NDArray* oldOutput = outputSlots_[slotIdx];
          auto* newDb = view->dataBuffer();
          int srcIdx0 = slot.wiring.inputSourceIndices[0];
          // Trace every view-producing op's installed buffer once execution repeats
          if (DSP_DIAG_ENABLED(MEMORY) && executeCount_ >= 2) {
            auto* oldCachedDb = oldCached != nullptr ? oldCached->dataBuffer() : nullptr;
            auto* oldOutputDb = oldOutput != nullptr ? oldOutput->dataBuffer() : nullptr;
            DSP_DIAG_SLOT(MEMORY, stepIdx,
                "VIEW-BUF-TRACE: slot %d (%s) oldCachedDb=%p oldOutputDb=%p newDb=%p "
                "srcIdx0=%d exec=%d phase=%s cacheNull=%d outputNull=%d",
                stepIdx, slot.ident.opName.c_str(), (void*)oldCachedDb, (void*)oldOutputDb, (void*)newDb,
                srcIdx0, executeCount_, planLifecycle_.displayName(),
                oldCached == nullptr ? 1 : 0, oldOutput == nullptr ? 1 : 0);
            if (oldOutputDb != newDb) {
              DSP_DIAG_SLOT(MEMORY, stepIdx,
                  "VIEW-BUF-CHANGE: slot %d (%s) outputSlot db changed! oldOutputDb=%p newDb=%p srcIdx0=%d exec=%d",
                  stepIdx, slot.ident.opName.c_str(), (void*)oldOutputDb, (void*)newDb, srcIdx0, executeCount_);
            }
          }
          if (oldCached != nullptr) {
            auto* oldDb = oldCached->dataBuffer();
            int srcIdx0 = slot.wiring.inputSourceIndices[0];
            if (DSP_DIAG_ENABLED(MEMORY) && executeCount_ >= 2) {
              if (srcIdx0 >= 0) {
                NDArray* srcArr = outputSlots_[srcIdx0];
                auto* srcDb = srcArr != nullptr ? srcArr->dataBuffer() : nullptr;
                const int srcProducerStep =
                    dsp::findProducingStepForOutputSlot(slots_, numSlots_, srcIdx0);
                DSP_DIAG_SLOT(MEMORY, stepIdx,
                    "VIEW-BUF-INPUT: producerSlot=%d (%s) from outputSlot=%d producerSlot=%d (%s) "
                    "srcDb=%p oldDb=%p newDb=%p exec=%d phase=%s dbMatch=%d",
                    stepIdx, slot.ident.opName.c_str(), srcIdx0, srcProducerStep,
                    srcProducerStep >= 0 ? slots_[srcProducerStep].ident.opName.c_str() : "?",
                    (void*)srcDb, (void*)oldDb, (void*)newDb, executeCount_, planLifecycle_.displayName(),
                    oldDb == newDb ? 1 : 0);
              } else {
                int extIdx = -(srcIdx0 + 1);
                auto* extDb = (extIdx < numExt && externalArrays[extIdx] != nullptr)
                    ? externalArrays[extIdx]->dataBuffer() : nullptr;
                DSP_DIAG_SLOT(MEMORY, stepIdx,
                    "VIEW-BUF-INPUT: slot %d (%s) from ext[%d] extDb=%p oldDb=%p newDb=%p exec=%d phase=%s dbMatch=%d",
                    stepIdx, slot.ident.opName.c_str(), extIdx,
                    (void*)extDb, (void*)oldDb, (void*)newDb, executeCount_, planLifecycle_.displayName(),
                    oldDb == newDb ? 1 : 0);
              }
            }
            if (oldDb != newDb && planLifecycle_.isReplaying() && executeCount_ > 1) {
              // Buffer is changing — trace the source
              if (srcIdx0 >= 0) {
                NDArray* srcArr = outputSlots_[srcIdx0];
                auto* srcDb = srcArr != nullptr ? srcArr->dataBuffer() : nullptr;
                const int srcProducerStep =
                    dsp::findProducingStepForOutputSlot(slots_, numSlots_, srcIdx0);
                DSP_DIAG_SLOT(MEMORY, stepIdx,
                    "VIEW-BUF-CHANGE: producerSlot=%d (%s) input from outputSlot=%d "
                    "producerSlot=%d (%s) srcDb=%p oldDb=%p newDb=%p exec=%d phase=%s",
                    stepIdx, slot.ident.opName.c_str(), srcIdx0, srcProducerStep,
                    srcProducerStep >= 0 ? slots_[srcProducerStep].ident.opName.c_str() : "?",
                    (void*)srcDb, (void*)oldDb, (void*)newDb, executeCount_, planLifecycle_.displayName());
              } else {
                int extIdx = -(srcIdx0 + 1);
                auto* extDb = (extIdx < numExt && externalArrays[extIdx] != nullptr)
                    ? externalArrays[extIdx]->dataBuffer() : nullptr;
                DSP_DIAG_SLOT(MEMORY, stepIdx,
                    "VIEW-BUF-CHANGE: slot %d (%s) input from ext[%d] "
                    "extDb=%p oldDb=%p newDb=%p exec=%d phase=%s",
                    stepIdx, slot.ident.opName.c_str(), extIdx,
                    (void*)extDb, (void*)oldDb, (void*)newDb, executeCount_, planLifecycle_.displayName());
              }
              // ── Stale-CUDA-graph guard ───────────────────────────────────
              // A SEALED:VIEW slot's underlying DataBuffer changed between
              // replays (e.g. external placeholder 'x' was replaced with a
              // new NDArray). Any capturable segment that was graph-captured
              // with this view's device address baked into its node arguments
              // will silently read freed/garbage GPU memory on replay (→ err700).
              //
              // Bump argTableGeneration on every capturable segment so that
              // needsArgRefresh() returns true. platformTryFrozenFastPath
              // checks needsArgRefresh() before replayMonolithicGraph and
              // returns MAYBE when it is set, causing the caller to fall back
              // to the normal execute() path which invalidates and recaptures
              // the segment with the correct (stable) device addresses.
              //
              // Performance: we only enter this branch when oldDb != newDb
              // (i.e. the DataBuffer pointer actually changed), which is rare
              // in steady-state execution with staging buffers in place.  In
              // normal frozen replay, the staging buffer address is stable so
              // oldDb == newDb and this block never executes.
              for (size_t _bumpSi = 0; _bumpSi < segments_.size(); _bumpSi++) {
                GraphSegment& _bumpSeg = segments_[_bumpSi];
                if (_bumpSeg.def.isCapturable && !isTerminalOutcome(_bumpSeg.exec.outcome)) {
                  if (!_bumpSeg.exec.needsArgRefresh()) {
                    _bumpSeg.exec.bumpArgGeneration();
                    DSP_DIAG_SLOT(MEMORY, stepIdx,
                        "VIEW-BUF-CHANGE-BUMP: seg[%d-%d] argGen bumped (capturable, stale baked addr guard)",
                        _bumpSeg.def.startSlot, _bumpSeg.def.endSlot);
                  }
                }
              }
            }
          }

          // ── Frozen-phase reuse ──
          // If we already have a slot array whose DataBuffer matches this freshly
          // created view's DataBuffer (and offset/shape match), reuse the existing
          // wrapper instead of installing a new pointer. The first slot-by-slot
          // pass installed a view here pointing at the same input0 buffer; on the
          // second execute() (post-AUTO_SEAL) the upstream input0 buffer is still
          // the same (frozen shapes), so the new view's backing buffer is
          // identical. Replacing the slot pointer in this case is the sole cause
          // of the LIFECYCLE VIOLATION at writeOutputSlot's frozen-phase guard.
          //
          // This mirrors the existing fast-path checks at line ~1067 (very fast
          // path) and ~1593 (frozen view fast path), but applies in the heavy
          // path that runs on the FIRST frozen replay (executeCount_ == 1, before
          // slot.state_ has been promoted to FROZEN).
          NDArray* existing = outputSlots_[slotIdx];
          if (existing != nullptr && existing != view &&
              existing->hasValidShapeInfo() &&
              existing->dataBuffer() == view->dataBuffer() &&
              existing->offset() == view->offset() &&
              shape::shapeEquals(existing->shapeInfo(), view->shapeInfo()) &&
              shape::strideEquals(existing->shapeInfo(), view->shapeInfo()) &&
              existing->dataType() == view->dataType()) {
            // The freshly minted view is an exact duplicate of the wrapper
            // already living at this slot. Drop the new wrapper and reuse the
            // existing one — that keeps the slot pointer (and the snapshot
            // identity captured later in execute()) stable across replays.
            deferredSlotDeletes_.push_back(view);  // Defer: inline delete during slot execution causes heap corruption
            view = existing;
            outputs[0] = existing;
            // outputSlots_[slotIdx] already == existing; no write needed.
            // writeOutputSlot still called with old==new so the frozen guard
            // is satisfied AND the WRITE_SLOT diagnostics fire as usual.
            writeOutputSlot(slotIdx, existing, "view-op-reuse");
            DSP_DIAG_SLOT_WRITE(slotIdx, slot.ident.opName.c_str(),
                                existing->dataBuffer() != nullptr
                                    ? existing->dataBuffer()->getLenInBytes()
                                    : 0,
                                stream, "view-op-reuse");
            markViewProducer(stepIdx, "view-op-reuse");
          } else {
            // Note: writeOutputSlot handles ownership and deferred cleanup safely.
            // It deletes the old array when safe (not referenced by other slots,
            // not a protected weight buffer, plan-owned).
            writeOutputSlot(slotIdx, view, "view-op-install");
            DSP_DIAG_SLOT_WRITE(slotIdx, slot.ident.opName.c_str(),
                                view != nullptr && view->dataBuffer() != nullptr
                                    ? view->dataBuffer()->getLenInBytes()
                                    : 0,
                                stream, "view-op-install");
            markViewProducer(stepIdx, "view-op-install");
            // Device-buffer identity of the installed view, keyed by output slot + its source
            // slot. Pairs with INPUT-BIND-DEV below to trace whether a view-producer's device
            // buffer actually reaches its downstream consumer's input slot (the GQA K/V chain).
            if (view != nullptr && view->dataBuffer() != nullptr) {
              DSP_DIAG_SLOT(MEMORY, stepIdx,
                  "VIEW-INSTALL-DEV: outSlot=%d op=%s srcSlot0=%d viewDev=%p len=%lld exec=%d",
                  slotIdx, slot.ident.opName.c_str(), slot.wiring.inputSourceIndices[0],
                  (void*)view->dataBuffer()->special(), (long long)view->lengthOf(), (int)executeCount_);
            }
          }
        }

        for (int i = 1; i < numActualOutputs; i++) {
          if (isOptionalOutput(i)) {
            outputs[i] = makeOptionalOutputPlaceholder(i);
            continue;
          }
          int si = (i < numWiredOutputs) ? slot.wiring.outputSlotIndices[i] : -1;
          const LongType* shapeInfo = outputShapes[i];
          auto dt = ArrayOptions::dataType(shapeInfo);
          // A secondary output is a new array: the dense array a shape function's
          // descriptor allocates, whose layout the cached wrapper is compared with.
          LongType* const secondaryShapeInfo = denseOutputShapeInfo(shapeInfo);
          // Frozen-phase reuse: if the slot already has a compatible cached
          // wrapper (same shape + dtype) reuse it instead of allocating a fresh
          // NDArray, which would trip the frozen-phase pointer-replacement
          // guard at writeOutputSlot.
          if (si >= 0 && si < totalOutputSlots_) {
            NDArray* existingSecondary = outputSlots_[si];
            if (existingSecondary != nullptr &&
                existingSecondary->hasValidShapeInfo() &&
                shape::shapeEquals(existingSecondary->shapeInfo(), secondaryShapeInfo) &&
                shape::strideEquals(existingSecondary->shapeInfo(), secondaryShapeInfo) &&
                existingSecondary->dataType() == dt) {
              outputs[i] = existingSecondary;
              writeOutputSlot(si, existingSecondary, "view-secondary-reuse");
              DSP_DIAG_SLOT_WRITE(si, slot.ident.opName.c_str(),
                                  existingSecondary->dataBuffer() != nullptr
                                      ? existingSecondary->dataBuffer()->getLenInBytes()
                                      : 0,
                                  stream, "view-secondary-reuse");
              continue;
            }
          }
          // The dense descriptor keeps the standard path's order and gives the array strides that
          // address exactly its own buffer
          outputs[i] = new NDArray(secondaryShapeInfo, dt, true);
          if (si >= 0 && si < totalOutputSlots_) {
            writeOutputSlot(si, outputs[i], "view-secondary-alloc");
            DSP_DIAG_SLOT_WRITE(si, slot.ident.opName.c_str(),
                                outputs[i]->dataBuffer() != nullptr
                                    ? outputs[i]->dataBuffer()->getLenInBytes()
                                    : 0,
                                stream, "view-secondary-alloc");
            outputSlots_[si] = outputs[i];
          } else if (si < 0) {
            // Overflow output (shape function returned more than graph wires) —
            // cache as untracked so it can be reused across steps.
            // NULL GUARD: push_back(nullptr) here poisons deferredSlotDeletes_;
            // flushDeferredSlotDeletes skips nulls on retire but the plan dtor's
            // deferredSlotDeletes_ gather would double-count entries across
            // passes. Null entries are skipped at flush; skip at enqueue too.
            int cacheIdx = stepIdx * MAX_OUTPUTS_PER_SLOT + i;
            if (cacheIdx < untrackedOutputCacheSize_) {
              if (untrackedOutputCache_[cacheIdx] != nullptr) {
                deferredSlotDeletes_.push_back(untrackedOutputCache_[cacheIdx]);  // Defer: inline delete during slot execution causes heap corruption
              }
              untrackedOutputCache_[cacheIdx] = outputs[i];
            }
          }
        }
        outputsReady = true;
      }
      // VIEW_NOT_POSSIBLE or VIEW_STALE_EMPTY_SHAPE — fall through to allocate
    }
  }

  // ── Step 3: Allocate outputs (skip if in-place or view already set them) ──
  // Track which outputs were freshly allocated on CPU from zeroed non-workspace storage (calloc /
  // anonymous mmap) so Step 4 can skip redundant page-faulting prezero per output.
  uint64_t freshZeroedCpuMask = 0;
  if (!outputsReady)
  for (int i = 0; i < numActualOutputs; i++) {
    if (isOptionalOutput(i)) {
      outputs[i] = makeOptionalOutputPlaceholder(i);
      if (i < 64) freshZeroedCpuMask |= (1ULL << i);
      continue;
    }
    // Guard: outputSlotIndices only has numWiredOutputs entries.
    // Overflow outputs (from shape function returning more than graph wires)
    // are treated as untracked (slotIdx = -1).
    int slotIdx = (i < numWiredOutputs) ? slot.wiring.outputSlotIndices[i] : -1;
    if (slotIdx < 0) {
      int cacheIdx = stepIdx * MAX_OUTPUTS_PER_SLOT + i;
      if (cacheIdx < untrackedOutputCacheSize_) {
        NDArray* cached = untrackedOutputCache_[cacheIdx];
        if (cached != nullptr) {
          if (!cached->hasValidShapeInfo()) {
            deferredSlotDeletes_.push_back(cached);
            untrackedOutputCache_[cacheIdx] = nullptr;
            if (sd::Environment::getInstance().isDebug()) {
              scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
                  "AFTER_untrackedCache2a_delete", executeCount_);
            }
          } else {
            const LongType* cachedShape = cached->shapeInfo();
            if (shape::equalsSoft(cachedShape, outputShapes[i]) &&
                ArrayOptions::dataType(cachedShape) == ArrayOptions::dataType(outputShapes[i])) {
              size_t requiredBytes = static_cast<size_t>(shape::length(outputShapes[i])) *
                                     DataTypeUtils::sizeOf(ArrayOptions::dataType(outputShapes[i]));
              auto* cachedDb = cached->dataBuffer();
              size_t availableBytes = (cachedDb != nullptr) ? cachedDb->getLenInBytes() : 0;
              if (requiredBytes <= availableBytes) {
                outputs[i] = cached;
                continue;
              }
              DSP_DIAG(MEMORY,
                       "UNTRACKED_CACHE_SKIP: step %d output %d buffer too small "
                       "(required=%zu available=%zu) — reallocating",
                       stepIdx, i, requiredBytes, availableBytes);
            }
            deferredSlotDeletes_.push_back(cached);
            untrackedOutputCache_[cacheIdx] = nullptr;
            if (sd::Environment::getInstance().isDebug()) {
              scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
                  "AFTER_untrackedCache2b_delete", executeCount_);
            }
          }
        }
      }
      outputs[i] = new NDArray(denseOutputShapeInfo(outputShapes[i]), true);
      if (cacheIdx < untrackedOutputCacheSize_) {
        untrackedOutputCache_[cacheIdx] = outputs[i];
      }
      continue;
    }

    const LongType* shapeInfo = outputShapes[i];
    auto dt = ArrayOptions::dataType(shapeInfo);
    auto order = shape::order(shapeInfo);
    LongType rank = shape::rank(shapeInfo);

    NDArray* cached = validateReusableSlotArray(slotIdx, outputSlots_[slotIdx],
                                                "step3-reuse-validate");
    if (cached != nullptr) {
      if (!cached->hasValidShapeInfo()) {
        outputSlots_[slotIdx] = nullptr;
        cached = nullptr;
      } else if (slot.isListOp()) {
        // A list op's inferred output is only a placeholder (see the list-op branch of
        // shape inference): its real result exists after executeListSlot() runs, which
        // copies that result into this held array when shape, type and order match, or
        // publishes the new result in its place. Keeping the held array here is what
        // gives the slot's consumers one address across executions.
        outputs[i] = cached;
        continue;
      } else {
        const LongType* cachedShape = cached->shapeInfo();
        auto cachedDt = ArrayOptions::dataType(cachedShape);
        if (cachedDt != dt) {
          DSP_DIAG(SHAPE,
              "DTYPE_MISMATCH: slot %d (%s) outSlotIdx=%d cached dtype=%s inferred dtype=%s — will reassign",
              slotIdx, slot.ident.opName.c_str(), slotIdx,
              DataTypeUtils::asString(cachedDt).c_str(),
              DataTypeUtils::asString(dt).c_str());
        }
        // Runtime-sized outputs (OP_TRAIT_DYNAMIC_OUTPUT_SIZE) narrow their own shape after
        // execution while the data buffer keeps the capacity the shape function asked for.
        // Restore the inferred capacity shape before the reuse check so the slot keeps its
        // buffer across steps instead of being discarded and reallocated.
        if (slot.hasDynamicOutputSize() && cachedDt == dt &&
            !shape::isEmpty(const_cast<LongType*>(shapeInfo)) && shape::length(shapeInfo) > 0 &&
            !shape::equalsSoft(cachedShape, shapeInfo)) {
          auto* cachedDb = cached->dataBuffer();
          const size_t capacityBytes = static_cast<size_t>(shape::length(shapeInfo)) * DataTypeUtils::sizeOf(dt);
          if (cachedDb != nullptr && capacityBytes <= cachedDb->getLenInBytes()) {
            DSP_DIAG_SLOT(SHAPE, slotIdx,
                "DYNAMIC_OUTPUT_REWIDEN: slot %d (%s) output %d restored from %lld to capacity %lld elements "
                "(execCount=%d)",
                slotIdx, slot.ident.opName.c_str(), i, static_cast<long long>(cached->lengthOf()),
                static_cast<long long>(shape::length(shapeInfo)), executeCount_);
            cached->setShapeInfo(const_cast<LongType*>(shapeInfo));
            cachedShape = cached->shapeInfo();
          }
        }
        if (shape::equalsSoft(cachedShape, shapeInfo) &&
            cachedDt == dt) {
          // Buffer capacity guard: verify the cached DataBuffer is large enough
          // to hold the current output shape before reusing it.  If the shape
          // changed between prefill and decode (e.g. sequence-length growth),
          // equalsSoft may still return true while the DataBuffer is too small,
          // leading to a silent out-of-bounds write inside the op.
          size_t requiredBytes = static_cast<size_t>(shape::length(shapeInfo)) *
                                 DataTypeUtils::sizeOf(dt);
          auto* cachedDb = cached->dataBuffer();
          size_t availableBytes = (cachedDb != nullptr) ? cachedDb->getLenInBytes() : 0;
          if (requiredBytes > availableBytes) {
            // Buffer too small — release the under-sized cached array and fall
            // through to fresh allocation below.
            DSP_DIAG(MEMORY,
                     "CACHED_REUSE_SKIP: slot %d (%s) buffer too small for current shape "
                     "(required=%zu available=%zu) — allocating fresh array",
                     slotIdx, slot.ident.opName.c_str(), requiredBytes, availableBytes);
            // Plan-managed replacement: retire the stale snapshot address.
            invalidateSnapshotForSlot(slotIdx);
            discardCachedSlotArray(slotIdx, cached, "cached-reuse-too-small");
            cached = nullptr;
          } else {
            outputs[i] = cached;
            writeOutputSlot(slotIdx, cached, "cached-reuse");
            // Slot-identity reconciliation: if this step has a
            // pooled/frozen op context whose output binding differs from the
            // wrapper we just installed, rebind the context to the wrapper.
            // Otherwise the kernel writes the context's array while readback
            // materializes from this wrapper's (possibly stale, cross-test
            // recycled) device pointer — host reads content this exec never
            // wrote. Covers all exec flavors that reuse pooled contexts,
            // including frozenSlotBySlot (where the frozen-op-exec install
            // loop is skipped).
            if (contextPool_ != nullptr && contextPool_[stepIdx] != nullptr) {
              auto& poolCtxOuts = contextPool_[stepIdx]->fastpath_out();
              if (i < (int)poolCtxOuts.size() && poolCtxOuts[i] != nullptr &&
                  poolCtxOuts[i]->dataBuffer() != cached->dataBuffer()) {
                DSP_DIAG(FALLBACK,
                         "CACHED_REUSE_CTX_REBIND: slot=%d op=%s outIdx=%d "
                         "pooled-ctx out db=%p != reused wrapper db=%p — "
                         "rebinding ctx so kernel-write and readback share one buffer",
                         stepIdx, slot.ident.opName.c_str(), i,
                         (void*)poolCtxOuts[i]->dataBuffer(),
                         (void*)cached->dataBuffer());
                contextPool_[stepIdx]->setOutputArray(i, cached);
              }
            }
            DSP_DIAG_SLOT_WRITE(slotIdx, slot.ident.opName.c_str(),
                                cachedDb != nullptr ? cachedDb->getLenInBytes() : 0,
                                stream, "cached-reuse");
            continue;
          }
        }
      }
    }
    if (cached != nullptr) {
        // Check if this slot TRANSITIVELY depends on any external input or
        // isDynamicShape/outputShapeDependsOnInputValues slot. A one-hop check
        // misses chains like rms_norm <- add <- ext[N] because during warmup
        // (execCount 0) all outputSlots_ are nullptr so isDynamicShape is never
        // set on intermediate slots. BFS through the full dependency graph.
        bool hasDynamicUpstream = hasTransitiveDynamicUpstream(
            slots_, numSlots_, stepIdx);

        if (executeCount_ <= 1 || hasDynamicUpstream || inShapeChangeWarmup_) {
          // During warmup (execCount 0 = prefill, 1 = first decode) OR for
          // dynamic-shape slots: shape drift is expected. The prefill→decode
          // transition changes external placeholder shapes (seq_len=N → 1),
          // which propagates through all downstream slots. Allow reassignment
          // during this window without marking slots dynamic (they stabilize
          // after the first decode step).
          DSP_DIAG_SLOT(SHAPE, slotIdx,
              "step3-shape-reassign: slot %d (%s) shape changed "
              "(execCount=%d dynamicUpstream=%d shapeChangeWarmup=%d) — replacing cached array",
              slotIdx, slot.ident.opName.c_str(), executeCount_,
              hasDynamicUpstream ? 1 : 0, inShapeChangeWarmup_ ? 1 : 0);
          // Use discardCachedSlotArray instead of raw delete — raw delete
          // leaves a ghost pointer in planOwnedArrays_ which causes
          // "corrupted double-linked list" when malloc reuses the freed
          // chunk and planOwnedArrays_ hash table operates on stale entries.
          // Plan-managed replacement: retire the stale snapshot address.
          invalidateSnapshotForSlot(slotIdx);
          discardCachedSlotArray(slotIdx, cached, "step3-shape-reassign");
          cached = nullptr;
          // Invalidate the slot phase so a frozen context sized for the old
          // array is not reused. The shape record stays: Step 2 of this call
          // set cachedOutputShapes (and cachedShapeKey) to the shapes the
          // replacement array is allocated with, and segment re-admission and
          // re-lowering after a shape change read that record
          // (planSourceShapeInfo), not the live array. Clearing it here left a
          // sealed slot with no recorded shape, so the backend that had been
          // executing the segment rejected its own recompile.
          slot.slotPhase.reset();  // PRIMARY
          // Only mark as permanently dynamic if there's a genuinely dynamic
          // upstream (value-dependent ops like range/fill). Shape changes from
          // the prefill→decode transition are one-time events, not recurring.
          if (hasDynamicUpstream && slot.markDynamicShape()) {
            refreshDynamicSegmentBoundaryAnalysis();
            DSP_DIAG_SLOT(SHAPE, slotIdx,
                "DYNAMIC_SHAPE_CLASSIFIED: slot %d (%s) became dynamic after "
                "observed output-shape drift (execCount=%d)",
                slotIdx, slot.ident.opName.c_str(), executeCount_);
          }
        } else {
          DSP_THROW(SHAPE,
                   "NativeDynamicShapePlan: slot reassignment on shape drift is forbidden "
                   "post-warmup at slot %d (%s) — output shape changed but slot has no "
                   "dynamic upstream (execCount=%d hasDynamicUpstream=%d). This indicates "
                   "heap corruption or a missing isDynamicShape flag. Fix the upstream "
                   "corruption or mark the slot dynamic during warmup.",
                   slotIdx, slot.ident.opName.c_str(), executeCount_,
                   hasDynamicUpstream ? 1 : 0);
        }
    }

    // Empty arrays: use full-shapeInfo constructor to preserve ARRAY_EMPTY.
    // Also check for zero-length shapes (any dim == 0) even if the flag
    // isn't set, since calculateOutputShape may not always set it.
    bool hasZeroDim = false;
    for (int d = 0; d < rank; d++) {
      if (shapeInfo[d + 1] == 0) { hasZeroDim = true; break; }
    }
    if (shape::isEmpty(const_cast<LongType*>(shapeInfo)) || hasZeroDim) {
      NDArray* emptyOut = new NDArray(const_cast<LongType*>(shapeInfo), true);
      outputs[i] = emptyOut;
      writeOutputSlot(slotIdx, emptyOut, "empty-output-alloc");
      DSP_DIAG_SLOT_WRITE(slotIdx, slot.ident.opName.c_str(),
                          emptyOut->dataBuffer() != nullptr
                              ? emptyOut->dataBuffer()->getLenInBytes()
                              : 0,
                          stream, "empty-output-alloc");
      outputSlots_[slotIdx] = emptyOut;
      if (i < 64) freshZeroedCpuMask |= (1ULL << i);
      continue;
    }

    std::vector<LongType> shape(rank);
    for (int d = 0; d < rank; d++) {
      shape[d] = shapeInfo[d + 1];
    }

    // Check if this slot has a max-allocation size configured
    auto maxIt = outputSlotMaxSizes_.find(slotIdx);
    if (maxIt != outputSlotMaxSizes_.end() && maxIt->second > 0) {
      if (maxAllocatedSlots_.find(slotIdx) == maxAllocatedSlots_.end()) {
        LongType currentElements = 1;
        for (int d = 0; d < rank; d++) currentElements *= shape[d];
        LongType maxElements = std::max(maxIt->second, currentElements);
        size_t requiredBytes = static_cast<size_t>(currentElements) * DataTypeUtils::sizeOf(dt);
        size_t maxBytes = static_cast<size_t>(maxElements) * DataTypeUtils::sizeOf(dt);

        DSP_DIAG_SLOT(MEMORY, slotIdx, "max-allocating slot %d, current shape=[%lld,%lld,%lld,%lld], currentBytes=%zu maxBytes=%zu",
                  slotIdx, shape[0], rank>1?shape[1]:0, rank>2?shape[2]:0, rank>3?shape[3]:0,
                  requiredBytes, maxBytes);

        const bool ctorNullify = sd::graph::dspHasDeviceMemory();
        NDArray* maxOut = nullptr;
        try {
          if (rank == 0) {
            maxOut = new NDArray(denseOutputShapeInfo(shapeInfo), dt, true, LaunchContext::defaultContext(), ctorNullify);
          } else if (!slot.isViewCapableOp()) {
            if (!ctorNullify) {
              maxOut = new NDArray(denseOutputShapeInfo(shapeInfo), dt, false, LaunchContext::defaultContext(), false);
            } else {
              std::vector<LongType> contigShape(rank);
              for (int d = 0; d < rank; d++) contigShape[d] = shape[d];
              maxOut = new NDArray(order, contigShape, dt);
            }
          } else {
            maxOut = new NDArray(denseOutputShapeInfo(shapeInfo), dt, true, LaunchContext::defaultContext(), ctorNullify);
          }
          auto* maxDb = maxOut != nullptr ? maxOut->dataBuffer() : nullptr;
          if (maxDb != nullptr && maxBytes > maxDb->getLenInBytes()) {
            maxDb->expand(maxBytes);
          }
        } catch (const std::exception& e) {
          safeSetErrorContext(1, e.what());
          DSP_DIAG_SLOT(MEMORY, stepIdx, "max-allocation FAILED at slot %d (%s): %s",
                    stepIdx, slot.ident.opName.c_str(), e.what());
          // Fallback to original shape — use shapeInfo-preserving constructor
          maxOut = new NDArray(denseOutputShapeInfo(shapeInfo), dt, true, LaunchContext::defaultContext(), ctorNullify);
        }

        outputs[i] = maxOut;
        writeOutputSlot(slotIdx, maxOut, "max-alloc-output");
        DSP_DIAG_SLOT_WRITE(slotIdx, slot.ident.opName.c_str(),
                            maxOut != nullptr && maxOut->dataBuffer() != nullptr
                                ? maxOut->dataBuffer()->getLenInBytes()
                                : 0,
                            stream, "max-alloc-output");
        outputSlots_[slotIdx] = maxOut;
        maxAllocatedSlots_.insert(slotIdx);
        continue;
      }
      NDArray* cached2 = validateReusableSlotArray(slotIdx, outputSlots_[slotIdx],
                                                   "maxalloc-reuse-validate");
      if (cached2 != nullptr) {
        outputs[i] = cached2;
        writeOutputSlot(slotIdx, cached2, "cached2-reuse");
        DSP_DIAG_SLOT_WRITE(slotIdx, slot.ident.opName.c_str(),
                            cached2->dataBuffer() != nullptr
                                ? cached2->dataBuffer()->getLenInBytes()
                                : 0,
                            stream, "cached2-reuse");
        continue;
      }
    }

    NDArray* out = nullptr;
    const bool firstPassColor = executeCount_ == 0 &&
        (planLifecycle_.isSlotBySlot() || planLifecycle_.isShapesFrozen()) &&
        !tl_graphExecutionActive && !dspGetReplayActive() && colorMap_.warmupEligible(slotIdx)
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
        && !isCpuSbsReusePoolActive()
#endif
        ;
    const int allocationDevice = firstPassColor ? dspGetCurrentDevice() : -1;
    void* allocationStream = firstPassColor ? dspGetExecutionStream() : nullptr;
    if (firstPassColor && allocationStream == nullptr) allocationStream = dspStreamPtrToValue(stream);
    if (firstPassColor) {
      out = colorMap_.reuseWarmup(slotIdx, stepIdx, shapeInfo, allocationDevice, allocationStream,
                                  warmupAncestors(stepIdx), outputSlots_);
    }
    try {
      // Non-view ops get a fresh C-contiguous buffer. Force C-contiguous shape
      // info so strides match the physical layout (legacy COPY_SHAPE ops can
      // inherit non-contiguous strides from permuted inputs, which would be
      // wrong on a fresh buffer). View ops keep original strides/offsets.
      // On CPU, DataBuffer::allocatePrimary() already returns zeroed storage, so passing
      // nullify=false avoids a redundant single-threaded memset + eager page faults.
      const bool ctorNullify = sd::graph::dspHasDeviceMemory();
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
      // On Vulkan, new NDArray(order, contigShape, dt) invokes setToZeroBuffers() ->
      // VulkanExecutionStream::enqueueFill(), submitting a separate vkCmdFillBuffer +
      // vkQueueSubmit per dynamic output tensor (~400 submits/sentence in Piper).
      // For dense non-view, non-empty, non-string, non-dynamic-output-size outputs of
      // ops proven to overwrite every output element, Constructor 7 with nullify=false
      // allocates the exact dense device buffer with _writeSpecial stamped and zero
      // redundant GPU fills.
      const bool skipVulkanNullify =
          ctorNullify && !slot.isViewCapableOp() && rank > 0 && !DataTypeUtils::isS(dt) &&
          !slot.hasDynamicOutputSize() &&
          !shape::isEmpty(const_cast<LongType*>(shapeInfo)) &&
          isKnownFullOverwriteDenseOp(slot.ident.opName, i);
#else
      const bool skipVulkanNullify = false;
#endif
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
      if (out == nullptr && !firstPassColor && !DataTypeUtils::isS(dt) &&
          !shape::isEmpty(const_cast<LongType*>(shapeInfo))) {
        const LongType* wantShape = denseOutputShapeInfo(shapeInfo);
        if (wantShape != nullptr && ArrayOptions::dataType(wantShape) == dt) {
          const bool needZero = ctorNullify || !isKnownFullOverwriteCpuOp(slot.ident.opName, i);
          out = takeFromCpuSbsReusePool(wantShape, dt, needZero);
        }
      }
#endif
      const bool wasReusedOutput = (out != nullptr);
      if (out != nullptr) {
        // Existing color storage is ordered after its previous last consumer.
      } else if (rank == 0) {
        // Scalar output: use shapeInfo-preserving constructor so the exact
        // cached shape info (dtype, ews, order from calculateOutputShape) is kept.
        // The empty-vector NDArray constructor creates a fresh scalar shape via
        // scalarDescriptor which may not match the cached shapeInfo exactly.
        out = new NDArray(denseOutputShapeInfo(shapeInfo), dt, true, LaunchContext::defaultContext(), ctorNullify);
      } else if (!slot.isViewCapableOp()) {
        if (!ctorNullify || skipVulkanNullify) {
          out = new NDArray(denseOutputShapeInfo(shapeInfo), dt, false, LaunchContext::defaultContext(), false);
        } else {
          std::vector<LongType> contigShape(rank);
          for (int d = 0; d < rank; d++) contigShape[d] = shapeInfo[d + 1];
          out = new NDArray(order, contigShape, dt);
        }
      } else {
        // Use the shapeInfo-preserving constructor to match the standard path
        // (prepareOutputs: new NDArray(out, true, ...)). This preserves the
        // exact strides, ordering, and EWS from calculateOutputShape.
        out = new NDArray(denseOutputShapeInfo(shapeInfo), dt, true, LaunchContext::defaultContext(), ctorNullify);
      }
      if (!wasReusedOutput && !ctorNullify && out != nullptr && !out->isView() && !out->isS() &&
          !out->isAttached() && out->dataBuffer() != nullptr) {
        if (i < 64) freshZeroedCpuMask |= (1ULL << i);
      }
    } catch (const std::exception& e) {
      // The owning device's MemoryCounter rejected the allocation (device full —
      // typically failover pressure). This is a capacity circumstance, not a plan
      // defect: REACT by retrying once on an alternate device with free budget.
      // The framework reports the shift transparently; scheduling remains the
      // caller's responsibility.
      const bool capacityLike = std::string(e.what()).find("exceeds device limits") != std::string::npos ||
                                std::string(e.what()).find("out of memory") != std::string::npos ||
                                std::string(e.what()).find("OOM") != std::string::npos;
      if (capacityLike) {
        const int numDevs = dspGetDeviceCount();
        const int ownerDevice = dspGetCurrentDevice();
        int altDevice = -1;
        // Pick the alternate device with the most free capacity (honoring both
        // MemoryCounter deviceLimit and physical free+pool memory for uncapped devices);
        // require enough headroom for this output plus working room.
        const size_t elemCount = rank > 0 ? static_cast<size_t>(shape::length(shapeInfo)) : 1u;
        const size_t needBytes = elemCount * static_cast<size_t>(DataTypeUtils::sizeOf(dt)) * 2u;
        const LongType deviceBudget = Environment::getInstance().maxDeviceMemory();
        const bool enforceBudget = deviceBudget > 0 && ::isMemoryPoolEnabled();
        size_t bestFree = 0;
        for (int d = 0; d < numDevs; d++) {
          if (d == ownerDevice) continue;
          auto& counter = memory::MemoryCounter::getInstance();
          const LongType dLimit = counter.deviceLimit(d);
          const LongType dUsed = counter.allocatedDevice(d);
          const LongType physTotal = ::getDeviceTotalMemory(d);
          LongType poolUsed = 0;
          LongType poolReserved = 0;
          size_t physAvail = 0;
          if (physTotal > 0) {
            const LongType physFree = ::getDeviceFreeMemory(d);
            try {
              ::getMemoryPoolStats(d, &poolUsed, &poolReserved);
            } catch (...) {
              poolUsed = 0;
              poolReserved = 0;
            }
            const size_t reusable = poolReserved > poolUsed ? static_cast<size_t>(poolReserved - poolUsed) : 0;
            physAvail = (physFree > 0 ? static_cast<size_t>(physFree) : 0) + reusable;
          }
          size_t dFree = (dLimit > 0)
              ? (dUsed < dLimit ? static_cast<size_t>(dLimit - dUsed) : 0)
              : (physTotal > 0 ? physAvail : 0);
          if (physTotal > 0 && dFree > physAvail) {
            dFree = physAvail;
          }
          if (enforceBudget) {
            const size_t budgetRem = deviceBudget > poolUsed ? static_cast<size_t>(deviceBudget - poolUsed) : 0;
            if (dFree > budgetRem) dFree = budgetRem;
          }
          const size_t headroom = (dLimit > 0)
              ? std::min<size_t>(64u << 20, static_cast<size_t>(dLimit / 8))
              : (64u << 20);
          if (dFree > needBytes + headroom && dFree > bestFree) {
            bestFree = dFree;
            altDevice = d;
          }
        }
        if (altDevice >= 0) {
          DSP_DIAG_SLOT(MEMORY, stepIdx,
                    "CAPACITY_SHIFT: slot %d (%s) output[%d] relocating to device %d "
                    "(owner device %d full — execution continues on alternate device; "
                    "scheduling note for caller)",
                    stepIdx, slot.ident.opName.c_str(), i, altDevice, ownerDevice);
          const int savedDev = dspGetCurrentDevice();
          try {
            dspSetCurrentDevice(altDevice);
            if (out != nullptr) { delete out; out = nullptr; }
            out = new NDArray(denseOutputShapeInfo(shapeInfo), dt, true);
          } catch (const std::exception& e2) {
            safeSetErrorContext(1, e2.what());
            DSP_DIAG_SLOT(MEMORY, stepIdx,
                      "CAPACITY_SHIFT FAILED: slot %d output[%d] alt device %d: %s",
                      stepIdx, i, altDevice, e2.what());
            if (out != nullptr) { delete out; out = nullptr; }
          }
          dspSetCurrentDevice(savedDev);
          if (out != nullptr) {
            outputs[i] = out;
            writeOutputSlot(slotIdx, out, "capacity-shift-output");
            DSP_DIAG_SLOT_WRITE(slotIdx, slot.ident.opName.c_str(),
                                out->dataBuffer() != nullptr
                                    ? out->dataBuffer()->getLenInBytes() : 0,
                                stream, "capacity-shift-output");
            outputSlots_[slotIdx] = out;
            continue;
          }
        }
      }
      safeSetErrorContext(1, e.what());
      DSP_DIAG_SLOT(MEMORY, stepIdx, "output ALLOC EXCEPTION at slot %d (%s) output[%d]: %s",
                stepIdx, slot.ident.opName.c_str(), i, e.what());
      dspPropagateSlotError(
          stepIdx, slot,
          (std::string("output allocation failed for output ") +
           std::to_string(i) + ": " + e.what()).c_str(),
          "", "", "");
      return Status::KERNEL_FAILURE;
    }

    if (firstPassColor) {
      colorMap_.recordWarmup(slotIdx, out, allocationDevice, allocationStream);
      // A narrowed-eligibility master may have been re-published as a zero-copy
      // view within the same warmup pass (borrowing its input's buffer).
      // Retire the shared-buffer reference immediately — otherwise the color's
      // masterSlotIdx keeps an abandoned wrapper whose buffer no longer belongs
      // to the plan, and reuseWarmup would hand that stale storage to later
      // writers. Later executions re-classify such slots and the debug-only
      // validate()/eject path recovers if a stale view survives.
      colorMap_.forgetReplacedMaster(slotIdx, out);
    }
    outputs[i] = out;
    writeOutputSlot(slotIdx, out, "normal-alloc-output");
    DSP_DIAG(STREAM_SYNC,
             "STREAM_ROUTE site=slotWrite slot=%d op=%s out=%p streamValue=%p streamPtrArg=%p",
             slotIdx, slot.ident.opName.c_str(), (void*)DSP_BUF(out),
             (void*)stream, (void*)&stream);
    DSP_DIAG_SLOT_WRITE(slotIdx, slot.ident.opName.c_str(),
                        out != nullptr && out->dataBuffer() != nullptr
                            ? out->dataBuffer()->getLenInBytes()
                            : 0,
                        stream, "normal-alloc-output");
    outputSlots_[slotIdx] = out;
  }

  // ADR-0141: every output the mask marks is bound to exactly what the authority decided -- the
  // payload-less placeholder iff planOutputElided -- whichever allocation path above bound it.
  if (slot.wiring.optionalOutputMask != nullptr) {
    for (int i = 0; i < numActualOutputs && i < slot.wiring.numOutputs; ++i)
      if (slot.wiring.optionalOutputMask[i] != 0)
        kernelspec::requireElidedOutputAgreement(isOptionalOutput(i), outputs[i], "slot executor", i);
  }

  // ── Capture probe: after Step 3 (output allocation) ──────────────────────
  {
    bool _capInvalid = false;
    void* _capStream = dspGetExecutionStream();
    DSP_CAPTURE_PROBE(_capStream,
                      stepIdx, "AFTER_OUTPUT_ALLOC",
                      slot.ident.opName.c_str(), _capInvalid);
  }

  // ── Step 4: Execute ──

  // Skip execution if all outputs are empty arrays — nothing to compute.
  // This prevents CUDA kernel launches on zero-element arrays which cause
  // illegal memory access errors (e.g., set_scalar on [1,3,3,0,64]).
  // EXCEPTION: view-capable ops (reshape, permute, etc.) should NOT be skipped
  // when their primary input is non-empty — the empty output is from stale shape
  // inference, and the op needs to execute to create a correct view.
  // The rule is shared with graph capture (DspSlotWork.h): a segment made only of
  // slots skipped here has nothing to record on any backend.
  {
    NDArray* primaryInput = slot.wiring.numInputs > 0 ? inputs[0] : nullptr;
    if (slotOutputsAllEmpty(outputs.data(), numActualOutputs)) {
      // For view-capable ops, check if primary input is non-empty.
      // If so, the output shape is stale — re-derive from input and execute.
      if (!slotLaunchesNoDeviceWork(slot.isViewCapableOp(), outputs.data(), numActualOutputs,
                                    primaryInput)) {
        DSP_DIAG_SLOT(EXECUTE, stepIdx,
                  "view-capable slot %d (%s): outputs empty but input[0] non-empty "
                  "(length=%lld) — forcing execution instead of skip",
                  stepIdx, slot.ident.opName.c_str(), inputs[0]->lengthOf());
        // Invalidate shape cache so next execution re-derives shapes
        slot.slotPhase.reset();  // PRIMARY
      } else {
        DSP_DIAG_SLOT(EXECUTE, stepIdx, "skipping slot %d (%s): all %d outputs are empty",
                  stepIdx, slot.ident.opName.c_str(), numActualOutputs);
        return Status::OK;
      }
    }
  }

  // ── Step 4: Configure context and execute ────────────────────────────────
  auto& ctx = *contextPool_[stepIdx];

  for (int i = 0; i < slot.wiring.numInputs; i++) {
    ctx.setInputArray(i, inputs[i]);
  }

  // All output entries remain non-null: optional attention auxiliaries use
  // shape-preserving empty placeholders so the normal context validation and
  // tracing paths stay intact.
  for (int i = 0; i < numActualOutputs; i++) {
    ctx.setOutputArray(i, outputs[i]);
  }

  setSlotArguments(ctx, slot.args, slot.legacy.legacyOpType);

  ctx.setShapeFunctionOverride(true);

  // Shape-key computation and shape functions may sync control tensors to host
  // in order to read value-dependent shape inputs. Re-sync those inputs before
  // execution so the kernel does not read stale device-side shape values.
  if (slot.isDataDependent() || slot.flags.outputShapeDependsOnInputValues) {
    std::vector<NDArray*> deviceReads;
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      NDArray* in = inputs[i];
      if (in == nullptr || in->isEmpty()) continue;
      auto* db = in->dataBuffer();
      if (db == nullptr || db->isClosed()) continue;

      const bool syncAllInputs = slot.isDataDependent();
      // Same declared-shape-value-input rule as computeShapeKey: only a
      // genuine shape control needs this pre-execution device re-sync when
      // the op isn't already fully data-dependent (see
      // isShapeValueControlInput above).
      const bool isControlInput = isShapeValueControlInput(slot, i, in);
      if (!syncAllInputs && !isControlInput) continue;

      if (isControlInput && DSP_DIAG_ENABLED(SHAPE)) {
        DSP_DIAG_SLOT(SHAPE, stepIdx,
            "PRE-SYNC-TRACE: slot %d (%s) input[%d] dtype=%d len=%lld pAct=%d sAct=%d "
            "values=[%s]",
            stepIdx, slot.ident.opName.c_str(), i, (int)in->dataType(), (long long)in->lengthOf(),
            db->isPrimaryActual() ? 1 : 0, db->isSpecialActual() ? 1 : 0,
            dspDumpHostDeviceValues(in, 16).c_str());
      }

      deviceReads.push_back(in);
    }
    if (!deviceReads.empty()) {
      NDArray::prepareSpecialUse({}, deviceReads);
      NDArray::registerSpecialUse({}, deviceReads);
    }
  }



  // Log shapes for matmul gap slots to diagnose capture shape mismatches
  if (DSP_DIAG_ENABLED(EXECUTE) && slot.ident.op && slot.ident.op->getOpDescriptor() &&
      slot.ident.op->getOpDescriptor()->hasAnyTrait(sd::ops::OP_TRAIT_MATMUL)) {
    std::string inStr, outStr, cachedStr;
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      if (i > 0) inStr += ", ";
      inStr += inputs[i] ? ShapeUtils::shapeAsString(inputs[i]) : "null";
    }
    for (int i = 0; i < numActualOutputs; i++) {
      if (i > 0) outStr += ", ";
      outStr += outputs[i] ? ShapeUtils::shapeAsString(outputs[i]) : "null";
    }
    for (size_t i = 0; i < outputShapes.size(); i++) {
      if (i > 0) cachedStr += ", ";
      cachedStr += outputShapes[i] ? ShapeUtils::shapeAsString(outputShapes[i]) : "null";
    }
    DSP_DIAG(EXECUTE, "MATMUL PRE-EXEC: slot %d inputs=[%s] outputs=[%s] cachedShapes=[%s] "
              "cacheHit=%d frozen=%d execCount=%d",
              stepIdx, inStr.c_str(), outStr.c_str(), cachedStr.c_str(),
              (int)cacheHit, (int)planLifecycle_.isShapesFrozen(), executeCount_);
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      if (inputs[i] != nullptr) {
        auto* db = inputs[i]->dataBuffer();
        DSP_DIAG(EXECUTE, "MATMUL INPUT[%d]: slot %d srcIdx=%d addr=%p special=%p len=%lld "
                  "db=%p closed=%d const=%d pAct=%d sAct=%d",
                  i, stepIdx, slot.wiring.inputSourceIndices[i],
                  (void*)inputs[i], db ? db->special() : nullptr,
                  (long long)inputs[i]->lengthOf(),
                  (void*)db, db ? db->isClosed() : -1,
                  db ? (int)db->isConstant : -1,
                  db ? (int)db->isPrimaryActual() : -1,
                  db ? (int)db->isSpecialActual() : -1);
      }
    }
  }

  // Offer this producer's fused bias(+activation) epilogue to the vendor
  // primitive that executes it (kernelspec/MatmulEpilogueBinding.h). The
  // offer closes when this function returns; members skip only what a
  // consumer recorded.
  kernelspec::EpilogueOffer epilogueOffer;
  if (!shapeOnlyMode_) {
    kernelspec::EpilogueProducer producer = kernelspec::EpilogueProducer::MATMUL;
    kernelspec::EpilogueDescriptor offered;
    NDArray* epilogueOutput = ctx.fastpath_out().empty() ? nullptr : ctx.fastpath_out()[0];
    completePendingEpilogueActivation(slots_, numSlots_, stepIdx, epilogueOutput);
    if (producerEpilogueOfferOf(slot, producer, offered) &&
        epilogueMembersRunNatively(slots_, numSlots_, segments_, stepIdx, kernelspec::epilogueChainMembers(offered))) {
      NDArray* biasArray = producerEpilogueBias(slot, offered, outputSlots_, externalArrays, numExt);
      NDArray* residualArray = producerEpilogueResidual(slot, offered, outputSlots_, externalArrays, numExt);
      epilogueOffer.open(producer, offered, biasArray, epilogueOutput, this, executeCount_, residualArray);
      if (epilogueOffer.active())
        DSP_DIAG(FUSION, "offered producer epilogue %s bias=%p for slot %d (%s)",
                 kernelspec::epilogueDescriptorText(offered).c_str(), (void*)biasArray, stepIdx,
                 slot.ident.opName.c_str());
    }
  }

  // ── DSP debug: mirror standard path's isDebugAndVerbose output + slot info (warmup path) ──
  if (Environment::getInstance().isDebugAndVerbose()) {
    DSP_DIAG_SLOT(EXECUTE, stepIdx,
                  "DSP_SLOT_WU op=%s numInputs=%d numOutputs=%d",
                  slot.ident.opName.c_str(), slot.wiring.numInputs, numActualOutputs);
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      auto* array = inputs[i];
      int srcIdx = slot.wiring.inputSourceIndices[i];
      if (array != nullptr) {
        auto shape = ShapeUtils::shapeAsString(array);
        auto type = DataTypeUtils::asString(array->dataType());
        DSP_DIAG_SLOT(EXECUTE, stepIdx,
                      "  input[%d] shape=%s dtype=%s src=%d",
                      i, shape.c_str(), type.c_str(), srcIdx);
      } else {
        DSP_DIAG_SLOT(EXECUTE, stepIdx, "  input[%d] NULL src=%d", i, srcIdx);
      }
    }
  }

  // Ensure CUDA host↔device coherency (warmup path).
  // Sync policy is contract-driven via needsSync().
  // SlotSyncGuard: prepareSpecialUse now, registerSpecialUse on scope exit.
  bool syncNeeded2 = needsSync();
  if (DSP_DIAG_ENABLED(STREAM_SYNC)) {
    DSP_DIAG_SLOT(STREAM_SYNC, stepIdx,
                  "warmupSlot sync=%s reason=%s exec=%d mode=%s",
                  syncNeeded2 ? "YES" : "NO", syncReason(),
                  executeCount_, ModeContract::modeName(static_cast<int>(graphExecutionMode_)));
  }
  ModelOptPreAmaxGuard warmupPreAmaxGuard;
  SlotSyncGuard warmupSyncGuard(syncNeeded2, ctx.fastpath_out(), ctx.fastpath_in(),
                                 stepIdx, slot.ident.opName.c_str(), executeCount_);

  Status status;
  if (shapeOnlyMode_) {
    DSP_DIAG(EXECUTE,
             "SHAPE_ONLY: skipping op execution for slot %d (%s) [warmup path]",
             stepIdx, slot.ident.opName.c_str());
    status = Status::OK;
  } else {
  // Pre-execute corruption scan (warmup path)
  for (int i = 0; i < numActualOutputs; i++) {
    if (outputs[i] != nullptr) {
      if (!validateSlotShapeBufferAlignment(outputs[i],
              slot.wiring.outputSlotIndices[i < slot.wiring.numOutputs ? i : 0],
              "BEFORE_warmup_op_execute", executeCount_)) {
        char msg[512];
        snprintf(msg, sizeof(msg),
                 "CORRUPTION_BEFORE_EXEC_WU: slot %d (%s) output[%d] "
                 "already corrupt BEFORE warmup op->execute. execCount=%d",
                 stepIdx, slot.ident.opName.c_str(), i, executeCount_);
        THROW_EXCEPTION(msg);
      }
    }
  }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
  if (!outputsReady && !sd::graph::dspHasDeviceMemory() && slot.needsPrezero() &&
      (freshZeroedCpuMask != 0 || slot.ident.opName == "causal_conv1d_with_prefix")) {
    // Per-output CPU prezero: skip redundant page-faulting memset for outputs freshly allocated
    // from zero-initialized OS memory (calloc / anonymous mmap) and for outputs known to be 100%
    // overwritten by the op (e.g. causal_conv1d_with_prefix output[0] and stateOut[1]), while
    // still zeroing any reused partial-write output (e.g. reused prefixOut[2]).
    bool didMark = false;
    for (int o = 0; o < slot.wiring.numOutputs; ++o) {
      int outIdx = slot.wiring.outputSlotIndices[o];
      if (outIdx < 0 || outIdx >= totalOutputSlots_) continue;
      if (slot.slotPhase.isViewProducer) continue;
      NDArray* arr = outputSlots_[outIdx];
      if (arr == nullptr || arr->isView() || arr->dataBuffer() == nullptr) continue;
      const bool isFreshZeroed = (o < 64) && ((freshZeroedCpuMask & (1ULL << o)) != 0);
      const bool isFullOverwriteOut =
          (slot.ident.opName == "causal_conv1d_with_prefix" && (o == 0 || o == 1));
      if (isFreshZeroed || isFullOverwriteOut) {
        arr->tickWriteHost();
        didMark = true;
      } else {
        cpuZeroSingleOutputArray(arr);
        didMark = true;
      }
    }
    if (didMark) slot.bumpGeneration();
  } else {
    prezeroThisSlot();
  }
#else
  prezeroThisSlot();
#endif

  // ── Capture probe: immediately before op->execute() ──────────────────────
  {
    bool _capInvalid = false;
    void* _capStream = dspGetExecutionStream();
    DSP_CAPTURE_PROBE(_capStream,
                      stepIdx, "BEFORE_OP_EXECUTE",
                      slot.ident.opName.c_str(), _capInvalid);
  }

  // PRE-EXEC input metadata for variable-input slots (exec 2-4 only to limit noise).
  if (DSP_DIAG_ENABLED(VERIFY) && executeCount_ >= 2 && executeCount_ <= 4 && !tl_graphExecutionActive) {
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      int srcIdx = slot.wiring.inputSourceIndices[i];
      if (srcIdx < 0) {  // external input
        NDArray* inp = ctx.fastpath_in().size() > (size_t)i ? ctx.fastpath_in()[i] : nullptr;
        if (inp != nullptr && inp->dataBuffer() != nullptr && DSP_BUF(inp) != nullptr) {
          size_t bytes = dspSafeByteCount(inp);
          DSP_DIAG(VERIFY, "PRE_EXEC_INPUT: slot=%d op=%s input[%d] extIdx=%d "
                   "specialBuf=%p bytes=%zu dtype=%s pAct=%d sAct=%d exec=%d",
                   stepIdx, slot.ident.opName.c_str(), i, -(srcIdx + 1),
                   DSP_BUF(inp), bytes,
                   DataTypeUtils::asString(inp->dataType()).c_str(),
                   inp->dataBuffer()->isPrimaryActual() ? 1 : 0,
                   inp->dataBuffer()->isSpecialActual() ? 1 : 0,
                   executeCount_);
        }
      }
    }
  }

  try {
    flushPendingGgmlActMulIfNeeded_(slot, ctx);
    if (tryDeferActMulForGgmlQMatMul_(slots_, numSlots_, segments_,
                                      requestedOutputSlotIndices_, numRequestedOutputs_,
                                      stepIdx, slot, ctx)) {
      status = Status::OK;
    } else {
      NDArray* armedPreAmax = tryArmModelOptPreAmax_(slots_, numSlots_, segments_, stepIdx, slot, ctx);
      warmupPreAmaxGuard.arm(ctx, armedPreAmax);
      warmupPreAmaxGuard.armViewPassthrough(ctx, slot);
      if (!tryExecuteOutputAxis1SlicedMatmul_(slots_, numSlots_, stepIdx, slot, ctx, status,
                                              [&](Context& c) { return platformExecuteSlot(slot, c); })) {
        status = platformExecuteSlot(slot, ctx);
      }
      warmupPreAmaxGuard.finish(status);
    }
    flushPendingGgmlActMulAfterConsumer_(slot);
    // Debug diagnostics inspect immediate launch errors without changing GPU
    // scheduling. Deferred faults belong to the existing completion/readback
    // boundary, not a diagnostic-only wait after every slot on both streams.
    if (sd::env_isDebugAndVerbose()) {
      const int launchError = dspPeekLastCudaError();
      if (launchError != 0) {
        char msg[512];
        snprintf(msg, sizeof(msg),
                 "DSP_DEBUG_SLOT_LAUNCH_FAILED: slot=%d op=%s execCount=%d error=%d",
                 stepIdx, slot.ident.opName.c_str(), executeCount_, launchError);
        THROW_EXCEPTION(msg);
      }
    }
  } catch (const std::exception& e) {
    // POLICY (device-shift react): a capacity rejection during input sync means
    // this op's data lives on another device and the consumer's device is full.
    // The op itself is sound — its chosen device is simply out of budget.
    // Re-run this slot from scratch on the device that holds the biggest input;
    // the framework reports the shift transparently. One retry only.
    const std::string what = e.what();
    const bool capacityShift = what.find("exceeds device or DEVICE-group memory limits") != std::string::npos ||
                               what.find("requested target exceeds device") != std::string::npos;
    if (capacityShift) {
      int altDevice = -1;
      NDArray* biggestInput = nullptr;
      for (int i = 0; i < slot.wiring.numInputs; ++i) {
        NDArray* candidate = i < slot.wiring.numInputs ? inputs[i] : nullptr;
        if (candidate == nullptr || candidate->dataBuffer() == nullptr) continue;
        auto* candDb = candidate->dataBuffer();
        const int candDevice = candDb->deviceId();
        if (candDevice < 0 || candDevice == dspGetCurrentDevice()) continue;
        if (biggestInput == nullptr ||
            candidate->lengthOf() > biggestInput->lengthOf()) {
          biggestInput = candidate;
          altDevice = candDevice;
        }
      }
      if (altDevice >= 0 && biggestInput != nullptr) {
        DSP_DIAG(EXECUTE,
                 "CAPACITY_SHIFT_EXEC: slot %d (%s) retrying on device %d where its "
                 "input resides (consumer device full — transparent shift, exec=%d)",
                 stepIdx, slot.ident.opName.c_str(), altDevice, executeCount_);
        const int savedDev = dspGetCurrentDevice();
        Status retryStatus = Status::KERNEL_FAILURE;
        // The failed attempt applied nothing the members may skip.
        epilogueOffer.reopen();
        try {
          dspSetCurrentDevice(altDevice);
          retryStatus = platformExecuteSlot(slot, ctx);
        } catch (const std::exception& e2) {
          safeSetErrorContext(1, e2.what());
          DSP_DIAG(EXECUTE,
                   "CAPACITY_SHIFT_EXEC RETRY FAILED: slot %d on device %d: %s",
                   stepIdx, altDevice, e2.what());
        }
        dspSetCurrentDevice(savedDev);
        if (retryStatus == Status::OK) {
          return Status::OK;
        }
      }
    }
    // Reshape failures and other exceptions land here — log with DSP_DIAG
    safeSetErrorContext(1, e.what());
    std::string inputShapes, outputShapesStr, iArgsStr;
    dspFormatSlotExecContext(slot, inputs.data(), slot.wiring.numInputs,
                             outputs.data(), numActualOutputs,
                             inputShapes, outputShapesStr, iArgsStr);
    DSP_DIAG(EXECUTE, "SLOT EXEC EXCEPTION: slot %d (%s) exception='%s', inputs=[%s], outputs=[%s], "
              "iArgs=[%s], cacheHit=%d executeCount=%d shapesFrozen=%d",
              stepIdx, slot.ident.opName.c_str(), e.what(),
              inputShapes.c_str(), outputShapesStr.c_str(), iArgsStr.c_str(),
              (int)cacheHit, executeCount_, (int)planLifecycle_.isShapesFrozen());
    // Propagate error detail to Java via errorReference
    dspPropagateSlotError(stepIdx, slot,
                           (std::string("exec exception: ") + e.what()).c_str(),
                           inputShapes, outputShapesStr, iArgsStr);
    return Status::KERNEL_FAILURE;
  }
  }  // end else (!shapeOnlyMode_)

  // POST-EXEC output metadata for debugging stale output (exec 2-4 only).
  if (DSP_DIAG_ENABLED(VERIFY) && executeCount_ >= 2 && executeCount_ <= 4 && !tl_graphExecutionActive) {
    for (int i = 0; i < numActualOutputs; i++) {
      NDArray* out = ctx.fastpath_out().size() > (size_t)i ? ctx.fastpath_out()[i] : nullptr;
      if (out != nullptr && out->dataBuffer() != nullptr && DSP_BUF(out) != nullptr) {
        size_t bytes = dspSafeByteCount(out);
        int si = i < slot.wiring.numOutputs ? slot.wiring.outputSlotIndices[i] : -1;
        // First element from the host mirror only when it is already actual
        // (observation only: e<float>() would preparePrimaryUse + D2H on CUDA).
        float __fv = -999.0f;
        const void* hostFirst = DSP_HOST_BUF(out);
        if (out->dataType() == DataType::FLOAT32 && !out->isEmpty() && out->lengthOf() > 0 &&
            hostFirst != nullptr && out->dataBuffer()->isPrimaryActual())
          __fv = static_cast<const float*>(hostFirst)[0];
        DSP_DIAG(VERIFY, "POST_EXEC_OUTPUT: slot=%d op=%s output[%d] outSlot=%d "
                 "specialBuf=%p bytes=%zu dtype=%s first=%.5f exec=%d",
                 stepIdx, slot.ident.opName.c_str(), i, si,
                 DSP_BUF(out), bytes,
                 DataTypeUtils::asString(out->dataType()).c_str(), (double)__fv, executeCount_);
      }
    }
  }

  // ── Capture probe: after Step 4 (op execution) ──────────────────────────
  {
    bool _capInvalid = false;
    void* _capStream = dspGetExecutionStream();
    DSP_CAPTURE_PROBE(_capStream,
                      stepIdx, "AFTER_OP_EXECUTE",
                      slot.ident.opName.c_str(), _capInvalid);
  }

#ifdef SD_CUDA
  // BUF_FP_RING slot-output fingerprints: async XOR fingerprint of each wired
  // output, enqueued on the SAME stream the op's kernels used. Native outputs
  // produced inside the outer composite region use the post-capture step; the
  // actual CUDA stream capture check still suppresses graph-baked probes.
  // Env-gated (BUF_FP_RING=1); dumped at releaseGpuIntermediates/teardown.
  if (fpRingEnabled_ && status == Status::OK) {
    auto* fpLc = ctx.launchContext() != nullptr ? ctx.launchContext()
                                                : LaunchContext::defaultContext();
    auto* fpStreamPtr = fpLc != nullptr ? fpLc->getCudaStream() : nullptr;
    if (fpStreamPtr != nullptr) {
      const bool fpInCompositeRegion = tl_compositeCaptureStream != nullptr;
      int fpStep = execCtx != nullptr ? execCtx->fpStep : executeCount_;
      if (fpInCompositeRegion) fpStep += BUF_FP_POST_CAPTURE_STEP_OFFSET;
      for (int i = 0; i < numActualOutputs && i < slot.wiring.numOutputs; i++) {
        int fpSi = slot.wiring.outputSlotIndices[i];
        NDArray* fpOut = outputs[i];
        int fpTrack = numExternalInputs_ + fpSi;
        bool fpRequested = numRequestedOutputs_ > 0 && requestedOutputSlotIndices_ != nullptr &&
                           requestedOutputSlotIndices_[0] == fpSi;
        if (fpRequested && fpOut != nullptr && DSP_BUF(fpOut) != nullptr &&
            !fpOut->isEmpty()) {
          recordBufFingerprintPublic(*fpStreamPtr, fpStep, BUF_FP_REQUESTED_OUTPUT_TRACK,
                                     DSP_BUF(fpOut), dspSafeByteCount(fpOut));
          if (fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].tag[0] == '\0') {
            snprintf(fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].tag,
                     sizeof(fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].tag), "req.writer");
            fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].extIdx = -1;
            fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].groupIdx = -1;
            fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].whichAB = -1;
          }
          DSP_DIAG(MEMORY, "BUF_FP_STREAM plan=%p step=%d slot=%d path=warmup writer=%p dsp=%p lc=%p",
                   (void*)this, fpStep, fpSi, (void*)*fpStreamPtr,
                   execCtx != nullptr ? execCtx->dspStream : nullptr,
                   execCtx != nullptr ? execCtx->lcDefaultStream : nullptr);
        }
        if (fpOut != nullptr && fpSi >= 0 && fpTrack < BUF_FP_TRACE_TRACK &&
            DSP_BUF(fpOut) != nullptr && !fpOut->isEmpty()) {
          recordBufFingerprintPublic(*fpStreamPtr, fpStep, fpTrack,
                                     DSP_BUF(fpOut), dspSafeByteCount(fpOut));
          if (fpLabels_[fpTrack].tag[0] == '\0') {
            snprintf(fpLabels_[fpTrack].tag, sizeof(fpLabels_[fpTrack].tag), "s%d", fpSi);
            fpLabels_[fpTrack].extIdx = -1;
            fpLabels_[fpTrack].groupIdx = -1;
            fpLabels_[fpTrack].whichAB = -1;
          }
        }
      }
    }
  }
#endif

  // Post-execute corruption scan (warmup path)
  for (int i = 0; i < numActualOutputs; i++) {
    if (outputs[i] != nullptr) {
      int si = i < slot.wiring.numOutputs ? slot.wiring.outputSlotIndices[i] : -1;
      if (!validateSlotShapeBufferAlignment(outputs[i], si,
              "AFTER_warmup_op_execute", executeCount_)) {
        DSP_DIAG(MEMORY,
                 "CORRUPTION_AFTER_EXEC_WU: slot %d (%s) output[%d] outSlot=%d "
                 "corrupted BY warmup op->execute. execCount=%d",
                 stepIdx, slot.ident.opName.c_str(), i, si, executeCount_);
      }
    }
  }

  // Full slot scan after warmup execute — catch cross-slot heap overruns
  if (sd::Environment::getInstance().isDebug()) {
    char wuLabel[256];
    snprintf(wuLabel, sizeof(wuLabel),
             "AFTER_warmup_exec_step%d_%s", stepIdx, slot.ident.opName.c_str());
    scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
        wuLabel, executeCount_);
  }

  if (status != Status::OK) {
    std::string inputShapes, outputShapesStr, iArgsStr;
    dspFormatSlotExecContext(slot, inputs.data(), slot.wiring.numInputs,
                             outputs.data(), numActualOutputs,
                             inputShapes, outputShapesStr, iArgsStr);
    // Propagate error detail to Java via errorReference
    dspPropagateSlotError(stepIdx, slot,
                           (std::string("execution returned ") +
                            dsp::dspStatusName(status) + " (" +
                            std::to_string(static_cast<int>(status)) + ")").c_str(),
                           inputShapes, outputShapesStr, iArgsStr);
    DSP_DIAG(EXECUTE, "SLOT EXEC FAIL: slot %d (%s) status=%s (%d), inputs=[%s], outputs=[%s], iArgs=[%s], "
              "cacheHit=%d executeCount=%d shapesFrozen=%d",
              stepIdx, slot.ident.opName.c_str(), dsp::dspStatusName(status),
              static_cast<int>(status),
              inputShapes.c_str(), outputShapesStr.c_str(), iArgsStr.c_str(),
              (int)cacheHit, executeCount_, (int)planLifecycle_.isShapesFrozen());
  }

  // registerSpecialUse + anomaly detection handled by warmupSyncGuard destructor

  for (int i = 0; i < numActualOutputs; i++) {
    if (outputs[i] != nullptr) {
      // Post-execution output integrity check (warmup/normal path)
      auto* postSib = outputs[i]->shapeInfoConstBuffer();
      if (postSib != nullptr) {
        uintptr_t postSibAddr = reinterpret_cast<uintptr_t>(postSib);
        if (postSibAddr % alignof(ConstantShapeBuffer) != 0) {
          char msg[512];
          snprintf(msg, sizeof(msg),
                   "DSP CORRUPTION DETECTED: slot %d (%s) output[%d] _shapeInfoBuffer=%p "
                   "is misaligned AFTER op execution (alignOffset=%zu). "
                   "The op itself corrupted this output's shape buffer. "
                   "execCount=%d shapesFrozen=%d",
                   stepIdx, slot.ident.opName.c_str(), i, (void*)postSib,
                   static_cast<size_t>(postSibAddr % alignof(ConstantShapeBuffer)),
                   executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0);
          THROW_EXCEPTION(msg);
        }
      }
      platformReconcileOutputActuality("normal-op-exec", stepIdx, slot, outputs[i]);
    }
  }

  if (status == Status::OK) {
    NDArray* tracedInput0 = slot.wiring.numInputs > 0 && !inputs.empty() ? inputs[0] : nullptr;
    NDArray* tracedOutput0 = numActualOutputs > 0 ? outputs[0] : nullptr;
    traceSmallControlSlotIO("normal-op-exec", stepIdx, slot,
                            tracedInput0, tracedOutput0,
                            executeCount_, planLifecycle_.displayName());
    traceSmallControlSlotTensors("normal-op-exec", stepIdx, slot,
                                 inputs.data(), slot.wiring.numInputs,
                                 outputs.data(), numActualOutputs,
                                 executeCount_, planLifecycle_.displayName());
  }

  // ── Step 5: View producer handling ────────────────────────────────────────
  {
    auto& ctxOutputs = ctx.fastpath_out();
    for (int i = 0; i < numActualOutputs && i < static_cast<int>(ctxOutputs.size()); i++) {
      int si = (i < slot.wiring.numOutputs) ? slot.wiring.outputSlotIndices[i] : -1;
      if (si < 0) continue;
      if (ctxOutputs[i] == nullptr) continue;

      // Accept the view-producer's actual output on dtype+shape match WITHOUT requiring
      // strideEquals: permute/transpose/slice legitimately emit a VIEW whose strides
      // differ from the contiguous strides reported by the op's shape-fn. Rejecting on a
      // stride mismatch left this slot's unwritten (zero) array installed -> GQA K/V=0 ->
      // dead attention -> decode garbage (firstToken=11126). Only a true dtype/shape
      // mismatch is rejected here; the strideEquals gate stays on the frozen/refresh paths.
      if (!outputWrapperShapeAndTypeMatch(ctxOutputs[i], outputShapes[i])) {
        DSP_DIAG(SHAPE,
                 "CTX_OUTPUT_REJECT(view-producer-shape/dtype): slot=%d op=%s outIdx=%d expected=%s actual=%s",
                 stepIdx, slot.ident.opName.c_str(), i,
                 ShapeUtils::shapeAsString(outputShapes[i]).c_str(),
                 ShapeUtils::shapeAsString(ctxOutputs[i]).c_str());
        continue;
      }

      if (!viewProducerDetectionDone_) {
        if (ctxOutputs[i] != outputs[i]) {
          markViewProducer(stepIdx, "view-producer-detect");
          // writeOutputSlot handles safe deletion of old arrays
          writeOutputSlot(si, ctxOutputs[i], "view-producer-detect");
          DSP_DIAG_SLOT_WRITE(si, slot.ident.opName.c_str(),
                              ctxOutputs[i] != nullptr && ctxOutputs[i]->dataBuffer() != nullptr
                                  ? ctxOutputs[i]->dataBuffer()->getLenInBytes()
                                  : 0,
                              stream, "view-producer-detect");
          outputSlots_[si] = ctxOutputs[i];
        }
      } else if (slot.slotPhase.isViewProducer) {
        // writeOutputSlot handles safe deletion of old arrays
        writeOutputSlot(si, ctxOutputs[i], "view-producer-update");
        DSP_DIAG_SLOT_WRITE(si, slot.ident.opName.c_str(),
                            ctxOutputs[i] != nullptr && ctxOutputs[i]->dataBuffer() != nullptr
                                ? ctxOutputs[i]->dataBuffer()->getLenInBytes()
                                : 0,
                            stream, "view-producer-update");
        outputSlots_[si] = ctxOutputs[i];
      } else if (ctxOutputs[i] != outputs[i]) {
        // Late-detection: slot is in a later segment (viewProducerDetectionDone_=true)
        // and was never detected in segment 0, OR was demoted by refreshStaleViewWrappers
        // (isViewProducer=false) but the op still produced a view this execution.
        // Without this branch the view is ORPHANED: outputSlots_[si] keeps a stale/zero
        // pre-allocated array while the actual view lives in ctxOutputs[i].
        // This is the root of GQA K/V=0 → dead attention → firstToken=11126 garbage.
        markViewProducer(stepIdx, "view-producer-detect-late");
        writeOutputSlot(si, ctxOutputs[i], "view-producer-detect-late");
        DSP_DIAG_SLOT_WRITE(si, slot.ident.opName.c_str(),
                            ctxOutputs[i] != nullptr && ctxOutputs[i]->dataBuffer() != nullptr
                                ? ctxOutputs[i]->dataBuffer()->getLenInBytes()
                                : 0,
                            stream, "view-producer-detect-late");
        outputSlots_[si] = ctxOutputs[i];
      }
    }
  }

  // ── DSP debug: post-execute output fingerprint (warmup path) ──
  if (executeCount_ >= 2 && Environment::getInstance().isDebugAndVerbose() && status == Status::OK) {
    for (int i = 0; i < numActualOutputs; i++) {
      auto* array = outputs[i];
      if (array != nullptr && !array->isEmpty() && array->lengthOf() > 0) {
        DSP_DIAG(VERIFY,
                 "DSP_FINGERPRINT exec=%d slot=%d out=%d op=%s shape=%s dtype=%s len=%lld asyncValues=true",
                 executeCount_, stepIdx, i, slot.ident.opName.c_str(),
                 ShapeUtils::shapeAsString(array).c_str(),
                 DataTypeUtils::asString(array->dataType()).c_str(),
                 (long long)array->lengthOf());
      }
    }
  }



  // Promote slots to FROZEN on the first frozen execution so subsequent
  // steps can use the frozen fast path (frozenContextReady requires FROZEN).
  // Skip sealing when syncOverride is active (post-markVariable warmup):
  // the segment has been invalidated and needs fresh execution, not frozen
  // context. Re-sealing during warmup causes the frozen path to fire with
  // stale cached inputs on the next step.
  if (!planLifecycle_.isSlotBySlot() && executeCount_ >= 0 && status == Status::OK
      && syncOverrideDepth_ <= 0) {
    if (!slot.slotPhase.isSealed()) {
      slot.slotPhase.seal(false);  // PRIMARY: freeze (not constant)
    }
  }

  if (status == Status::OK) {
    platformLogSlotOutput(stepIdx, slot.ident.opName.c_str(), "OP_EXEC",
                          slot.wiring.outputSlotIndices, slot.wiring.numOutputs);
  }

  // Slot-write site: normal (non-fast-frozen) heavy path end. Covers all
  // alloc/reuse → kernel execute → view-producer handling paths above. Bump
  // only on success so failure paths don't create spurious generation drift.
  if (status == Status::OK) {
    slot.bumpGeneration();
    for (int i = 0; i < slot.wiring.numOutputs; i++) {
      int si = slot.wiring.outputSlotIndices[i];
      if (si >= 0 && si < totalOutputSlots_) dirtySlotGenerations_[si] = currentDirtyGeneration_;
    }
  }

  return status;
}

// ─── Control Flow Slot Execution ─────────────────────────────────────────────
//
// Handles Switch/Merge/Enter/Exit/NextIteration/LoopCond ops.
// These ops manipulate the output slot array and dead-slot flags
// without calling any CUDA/C++ kernel.
//
// Returns:
//   Status::OK — normal completion
//   Status::EQ_TRUE — NextIteration, caller should jump back to loopBackTarget
//   Negative int via KERNEL_FAILURE — error
//
// Note: This method is called from executeSegmentSlotBySlot (in _segments.cpp)
// which has been updated to handle backward jumps for loops.

// ─── Gap fast-path execution ─────────────────────────────────────────────────
// Ultra-fast slot execution for steady-state cached gap path.
// Preconditions (caller must guarantee):
//   - executeCount_ >= 5 (well past warmup)
//   - planLifecycle_.pointersStable() (no pointer changes)
//   - slot is classified as EXECUTE in gap cache (not identity/view/batched/constant)
//   - needsSync() == false (no H2D/D2H needed)
//
// Bypasses: DeferredDeleteGuard, input validation, frozen fast-path attempt,
//   view checks, sync, prezero, corruption scans, diagnostics, output reconciliation.
// This eliminates ~20µs of per-slot overhead in the gap execution hot loop.

Status NativeDynamicShapePlan::executeSlotGapFast(
    int slotIdx, NDArray** externalArrays, int numExt) {
  NativeSlot& slot = slots_[slotIdx];

  auto fallbackToExecuteSlot = [&]() -> Status {
    struct Scope {
      bool prev;
      Scope() : prev(tl_inGapFastFallback) { tl_inGapFastFallback = true; }
      ~Scope() { tl_inGapFastFallback = prev; }
    } guard;
    return executeSlot(slotIdx, externalArrays, numExt, nullptr);
  };

  // A matmul epilogue chain (FusionCandidate::MATMUL_BIAS_ACTIVATION) offers
  // its epilogue and consults what was applied in executeSlot only; every
  // slot of such a chain takes that one path so the offer and the member
  // skips can never disagree. Also refuse dynamic-shape, frozen-constant,
  // list, identity, fused-chain, and control-flow slots here as defense-in-depth.
  if (slot.flags.ltEpilogueType > 0 || slot.flags.isDynamicShape ||
      slot.hasDynamicOutputSize() || slot.frozenConstantSlot() ||
      slot.requiresLiveHostExecution() ||
      (slot.hasOpTrait(sd::ops::OP_TRAIT_SLICE) && slot.hasValueDependentShape()) ||
      slot.isListOp() || slot.isIdentityOp() ||
      slot.fusedChain.isFusedChainHead || slot.fusedChain.isFusedChainTail ||
      slot.flags.parallelMatmul.isHead || slot.flags.parallelMatmul.isMember ||
      slot.cf.controlFlowType != CF_NONE) {
    return fallbackToExecuteSlot();
  }

  if (contextPool_[slotIdx] == nullptr) {
    // Context not initialized — fall back to full executeSlot
    DSP_DIAG_SLOT(EXECUTE, slotIdx,
        "GAP_FAST_FALLBACK: slot=%d op=%s no contextPool entry — using full executeSlot path executeCount=%d",
        slotIdx, slot.ident.opName.c_str(), executeCount_);
    return fallbackToExecuteSlot();
  }
  auto& ctx = *contextPool_[slotIdx];
  if (!ctx.shapeFunctionOverride() || !slot.slotPhase.isSealed()) {
    return fallbackToExecuteSlot();
  }

  // Direct input pointer assignment — bypasses Context::setInputArray validation.
  // Safe because: (1) shapes are frozen and slot is sealed,
  // (2) vector already sized from prior executions, (3) null inputs fall back below.
  auto& fpIn = ctx.fastpath_in();
  if (static_cast<int>(fpIn.size()) < slot.wiring.numInputs) {
    // Vector not sized from prior executions — fall back to full path
    DSP_DIAG_SLOT(EXECUTE, slotIdx,
        "GAP_FAST_FALLBACK: slot=%d op=%s fpIn.size()=%zu < numInputs=%d — using full executeSlot path executeCount=%d",
        slotIdx, slot.ident.opName.c_str(), fpIn.size(), slot.wiring.numInputs, executeCount_);
    return fallbackToExecuteSlot();
  }
  for (int i = 0; i < slot.wiring.numInputs; i++) {
    int srcIdx = slot.wiring.inputSourceIndices[i];
    NDArray* resolved = nullptr;
    if (srcIdx < 0) {
      int extIdx = -(srcIdx + 1);
      if (extIdx < numExt) {
        resolved = externalArrays[extIdx];
      }
    } else if (srcIdx < totalOutputSlots_) {
      resolved = outputSlots_[srcIdx];
    }
    if (resolved == nullptr) {
      return fallbackToExecuteSlot();
    }
    fpIn[i] = resolved;
  }

  for (int i = 0; i < slot.wiring.numOutputs; ++i) {
    const int outSi = slot.wiring.outputSlotIndices[i];
    if (outSi < 0 || outSi >= totalOutputSlots_ || outputSlots_[outSi] == nullptr) {
      return fallbackToExecuteSlot();
    }
  }

  // The gap fast path was added after the task-#54 cached-plan output-identity
  // repair. It must preserve the same invariant before calling the op directly.
  reconcileContextOutputsWithInstalledSlots(
      slot, ctx, outputSlots_, totalOutputSlots_, slotIdx, "gap-fast");

  // Shape override already set from prior frozen-context path (executeCount_ >= 3).
  // Prezero: handled by batch prezero pass in compositeReplay before gap loop.
  // Sync not needed: device-resident in steady state.

  // ── View-op fast path ──────────────────────────────────────────────────
  // For view-capable ops (reshape, reshape_no_copy, permute, etc.) in steady state,
  // if the output already shares the input's data buffer, the op is a metadata-only
  // no-op. Advance logical dependency generations without claiming a device write:
  // the view aliases data produced by its input and this branch launches no kernel.
  // The first executeSlotGapFast call goes through execute() which establishes
  // the view; all subsequent calls hit this fast path.
  if (slot.ident.opName == "assign" && slot.wiring.numInputs >= 2 &&
      slot.wiring.inputSourceIndices != nullptr && slot.wiring.inputSourceIndices[0] >= 0 &&
      fpIn[0] != nullptr && fpIn[0]->isView()) {
    return fallbackToExecuteSlot();
  }
  if (slot.isViewCapableOp() && !slot.hasValueDependentShape() && slot.wiring.numInputs >= 1 && slot.wiring.numOutputs >= 1) {
    NDArray* input0 = fpIn[0];
    int outSi = slot.wiring.outputSlotIndices[0];
    if (input0 != nullptr && outSi >= 0 && outSi < totalOutputSlots_) {
      NDArray* output = outputSlots_[outSi];
      if (output != nullptr && input0->dataBuffer() != nullptr &&
          output->dataBuffer() == input0->dataBuffer()) {
        dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
        slot.bumpGeneration();
        DSP_DIAG_SLOT(EXECUTE, slotIdx,
            "GAP_FAST_VIEW_REUSE: slot=%d op=%s outSi=%d buffer already shared with input — metadata reuse executeCount=%d",
            slotIdx, slot.ident.opName.c_str(), outSi, executeCount_);
        return Status::OK;
      }
      // View buffer mismatch means this slot may produce a fresh view/wrapper.
      // The fast path cannot safely adopt replacement wrappers; use the normal
      // executeSlot path so view-producer detection and output ownership run.
      DSP_DIAG_SLOT(EXECUTE, slotIdx,
          "GAP_FAST_VIEW_MISMATCH: slot=%d op=%s outSi=%d "
          "outDb=%p inDb=%p — using full executeSlot path executeCount=%d",
          slotIdx, slot.ident.opName.c_str(), outSi,
          output != nullptr ? (void*)output->dataBuffer() : nullptr,
          input0->dataBuffer() != nullptr ? (void*)input0->dataBuffer() : nullptr,
          executeCount_);
      return fallbackToExecuteSlot();
    }
  }

#if !defined(SD_CUDA) && !defined(SD_VULKAN)
  // Ultra-fast inline CPU metadata handlers for tiny shape-computation ops in steady-state
  // replay (shape_of, size_at, 1D scalar stack, 1D shape-index gather). Bypasses ~5-8us of
  // per-call DeclarableOp::execute + KernelDispatchHelper overhead for 8-32 byte copies
  // while preserving exact semantics, error fallback, coverage ledger, and timing tracker.
  if (slot.wiring.numOutputs == 1 && !slot.ident.opName.empty() &&
      !sd::coverage::ledgerEnabled() &&
      !graph::OpTimingTracker::getInstance().isEnabled()) {
    const int outSi = slot.wiring.outputSlotIndices[0];
    NDArray* outArr = (outSi >= 0 && outSi < totalOutputSlots_) ? outputSlots_[outSi] : nullptr;
    const char c0 = slot.ident.opName[0];
    if (outArr != nullptr && !outArr->isEmpty() && outArr->buffer() != nullptr && (c0 == 's' || c0 == 'g')) {
      const DataType outDt = outArr->dataType();
      const bool outI64OrI32 = (outDt == DataType::INT64 || outDt == DataType::INT32);
      if (outI64OrI32) {
        if (slot.ident.opName == "shape_of" && slot.wiring.numInputs == 1 && fpIn[0] != nullptr) {
          NDArray* in0 = fpIn[0];
          const int rank = in0->rankOf();
          if (rank > 0 && outArr->rankOf() == 1 && outArr->lengthOf() == rank && outArr->strideAt(0) == 1) {
            if (outDt == DataType::INT64) {
              LongType* dst = outArr->bufferAsT<LongType>();
              for (int d = 0; d < rank; ++d) dst[d] = in0->sizeAt(d);
            } else {
              int32_t* dst = outArr->bufferAsT<int32_t>();
              for (int d = 0; d < rank; ++d) dst[d] = static_cast<int32_t>(in0->sizeAt(d));
            }
            outArr->tickWriteHost();
            dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
            slot.bumpGeneration();
            return Status::OK;
          }
        } else if (slot.ident.opName == "size_at" && slot.wiring.numInputs == 1 &&
                   fpIn[0] != nullptr && ctx.numI() >= 1 && outArr->lengthOf() == 1) {
          NDArray* in0 = fpIn[0];
          const int rank = in0->rankOf();
          LongType dim = ctx.getIArguments()->at(0);
          if (dim < 0) dim += rank;
          if (dim >= 0 && dim < rank) {
            const LongType sz = in0->sizeAt(static_cast<int>(dim));
            if (outDt == DataType::INT64) {
              *outArr->bufferAsT<LongType>() = sz;
            } else {
              *outArr->bufferAsT<int32_t>() = static_cast<int32_t>(sz);
            }
            outArr->tickWriteHost();
            dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
            slot.bumpGeneration();
            return Status::OK;
          }
        } else if (slot.ident.opName == "stack" && slot.wiring.numInputs >= 1 &&
                   slot.wiring.numInputs <= 8 && outArr->rankOf() == 1 &&
                   outArr->lengthOf() == slot.wiring.numInputs && outArr->strideAt(0) == 1 &&
                   (ctx.numI() == 0 || ctx.getIArguments()->at(0) == 0 || ctx.getIArguments()->at(0) == -1)) {
          bool allOk = true;
          for (int k = 0; k < slot.wiring.numInputs; ++k) {
            NDArray* ink = fpIn[k];
            if (ink == nullptr || ink->isEmpty() || ink->buffer() == nullptr ||
                ink->rankOf() > 1 || ink->lengthOf() != 1 || ink->dataType() != outDt) {
              allOk = false;
              break;
            }
          }
          if (allOk) {
            if (outDt == DataType::INT64) {
              LongType* dst = outArr->bufferAsT<LongType>();
              for (int k = 0; k < slot.wiring.numInputs; ++k) dst[k] = *fpIn[k]->bufferAsT<LongType>();
            } else {
              int32_t* dst = outArr->bufferAsT<int32_t>();
              for (int k = 0; k < slot.wiring.numInputs; ++k) dst[k] = *fpIn[k]->bufferAsT<int32_t>();
            }
            outArr->tickWriteHost();
            dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
            slot.bumpGeneration();
            return Status::OK;
          }
        } else if (slot.ident.opName == "gather" && slot.wiring.numInputs == 2 &&
                   fpIn[0] != nullptr && fpIn[1] != nullptr && outArr->lengthOf() == 1 &&
                   ctx.numI() <= 1 &&
                   (ctx.numI() == 0 || ctx.getIArguments()->at(0) == 0 || ctx.getIArguments()->at(0) == -1)) {
          NDArray* data = fpIn[0];
          NDArray* idxArr = fpIn[1];
          if (!data->isEmpty() && !idxArr->isEmpty() && data->buffer() != nullptr &&
              idxArr->buffer() != nullptr && data->rankOf() == 1 && data->strideAt(0) == 1 &&
              data->dataType() == outDt && idxArr->lengthOf() == 1 &&
              outArr->rankOf() == idxArr->rankOf() &&
              (idxArr->dataType() == DataType::INT64 || idxArr->dataType() == DataType::INT32)) {
            LongType idx = (idxArr->dataType() == DataType::INT64)
                               ? *idxArr->bufferAsT<LongType>()
                               : static_cast<LongType>(*idxArr->bufferAsT<int32_t>());
            const LongType len = data->lengthOf();
            if (idx < 0) idx += len;
            if (idx >= 0 && idx < len) {
              if (outDt == DataType::INT64) {
                *outArr->bufferAsT<LongType>() = data->bufferAsT<LongType>()[idx];
              } else {
                *outArr->bufferAsT<int32_t>() = data->bufferAsT<int32_t>()[idx];
              }
              outArr->tickWriteHost();
              dirtySlotGenerations_[outSi] = currentDirtyGeneration_;
              slot.bumpGeneration();
              return Status::OK;
            }
          }
        }
      }
    }
  }
#endif

  // A steady-state GAP slot dispatches exactly as its warmup execution and the
  // eager op do, platform helpers included: the oneDNN/ACL/Accelerate primitive
  // a CPU op selects is both its performance and its bits, so dropping it here
  // made a frozen plan's output differ from its own warmup calls. Helper
  // selection is a hash-set lookup for a native-only op
  // (KernelDispatchHelper::dispatchWithAutoTune).
  Status result = Status::OK;
  flushPendingGgmlActMulIfNeeded_(slot, ctx);
  if (tryDeferActMulForGgmlQMatMul_(slots_, numSlots_, segments_,
                                    requestedOutputSlotIndices_, numRequestedOutputs_,
                                    slotIdx, slot, ctx)) {
    result = Status::OK;
  } else {
    NDArray* armedPreAmax = tryArmModelOptPreAmax_(slots_, numSlots_, segments_, slotIdx, slot, ctx);
    if (!tryExecuteOutputAxis1SlicedMatmul_(slots_, numSlots_, slotIdx, slot, ctx, result,
                                            [&](Context& c) { return platformExecuteSlot(slot, c); })) {
      result = platformExecuteSlot(slot, ctx);
    }
    finishModelOptPreAmax_(ctx, armedPreAmax, result);
  }
  flushPendingGgmlActMulAfterConsumer_(slot);

  if (result != Status::OK) {
    if (DSP_DIAG_ENABLED(EXECUTE)) {
      DSP_DIAG_SLOT(EXECUTE, slotIdx,
          "GAP_FAST_EXEC_FAIL: slot=%d op=%s status=%s (%d) executeCount=%d",
          slotIdx, slot.ident.opName.c_str(), dsp::dspStatusName(result),
          static_cast<int>(result), executeCount_);
    }
    dspPropagateSlotError(
        slotIdx, slot,
        (std::string("gap fast execution returned ") +
         dsp::dspStatusName(result) + " (" +
         std::to_string(static_cast<int>(result)) + ")").c_str(),
        "", "", "");
  }
  if (result == Status::OK) {
    auto& fpOut = ctx.fastpath_out();
    for (int i = 0; i < slot.wiring.numOutputs; i++) {
      int si = slot.wiring.outputSlotIndices[i];
      if (si < 0 || si >= totalOutputSlots_) continue;
      NDArray* out = (i < static_cast<int>(fpOut.size()) && fpOut[i] != nullptr)
                         ? fpOut[i]
                         : outputSlots_[si];
      if (out != nullptr) {
        platformReconcileOutputActuality("gap-fast", slotIdx, slot, out);
#ifdef SD_CUDA
        // BUF_FP_RING slot-output fingerprint (gap-fast path); native composite
        // gaps land in the shared post-capture step.
        if (fpRingEnabled_) {
          auto* fpLc = ctx.launchContext() != nullptr ? ctx.launchContext()
                                                      : LaunchContext::defaultContext();
          auto* fpStreamPtr = fpLc != nullptr ? fpLc->getCudaStream() : nullptr;
          const bool fpInCompositeRegion = tl_compositeCaptureStream != nullptr;
          int fpStep = executeCount_;
          if (fpStreamPtr != nullptr && fpInCompositeRegion) fpStep += BUF_FP_POST_CAPTURE_STEP_OFFSET;
          int fpTrack = numExternalInputs_ + si;
          bool fpRequested = numRequestedOutputs_ > 0 && requestedOutputSlotIndices_ != nullptr &&
                             requestedOutputSlotIndices_[0] == si;
          if (fpRequested && fpStreamPtr != nullptr && DSP_BUF(out) != nullptr &&
              !out->isEmpty()) {
            recordBufFingerprintPublic(*fpStreamPtr, fpStep, BUF_FP_REQUESTED_OUTPUT_TRACK,
                                       DSP_BUF(out), dspSafeByteCount(out));
            if (fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].tag[0] == '\0') {
              snprintf(fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].tag,
                       sizeof(fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].tag), "req.writer");
              fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].extIdx = -1;
              fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].groupIdx = -1;
              fpLabels_[BUF_FP_REQUESTED_OUTPUT_TRACK].whichAB = -1;
            }
            auto* fpExecCtx = static_cast<PlanExecutionContext*>(activeExecutionContext());
            DSP_DIAG(MEMORY, "BUF_FP_STREAM plan=%p step=%d slot=%d path=gap-fast writer=%p dsp=%p lc=%p",
                     (void*)this, fpStep, si, (void*)*fpStreamPtr,
                     fpExecCtx != nullptr ? fpExecCtx->dspStream : nullptr,
                     fpExecCtx != nullptr ? fpExecCtx->lcDefaultStream : nullptr);
          }
          if (fpStreamPtr != nullptr && fpTrack < BUF_FP_TRACE_TRACK &&
              DSP_BUF(out) != nullptr && !out->isEmpty()) {
            recordBufFingerprintPublic(*fpStreamPtr, fpStep, fpTrack,
                                       DSP_BUF(out), dspSafeByteCount(out));
            if (fpLabels_[fpTrack].tag[0] == '\0') {
              snprintf(fpLabels_[fpTrack].tag, sizeof(fpLabels_[fpTrack].tag), "s%d", si);
              fpLabels_[fpTrack].extIdx = -1;
              fpLabels_[fpTrack].groupIdx = -1;
              fpLabels_[fpTrack].whichAB = -1;
            }
          }
        }
#endif
      }
      dirtySlotGenerations_[si] = currentDirtyGeneration_;
    }
    slot.bumpGeneration();
  }
  return result;
}

void NativeDynamicShapePlan::clearParallelMatmulCache() {
  for (auto& kv : parallelMatmulCache_) {
    delete kv.second.packedWeights;
    kv.second.packedWeights = nullptr;
    delete kv.second.mergedOutput;
    kv.second.mergedOutput = nullptr;
  }
  parallelMatmulCache_.clear();
}

bool NativeDynamicShapePlan::tryExecuteParallelMatmulHead(
    int stepIdx, NDArray** externalArrays, int numExt, Status& outStatus) {
  outStatus = Status::OK;
  if (stepIdx < 0 || stepIdx >= numSlots_ || invocationGeneration_ == 0) return false;
  auto& slot = slots_[stepIdx];
  const auto& pm = slot.flags.parallelMatmul;
  if (!pm.isHead || pm.numMembers < 2 || pm.numMembers > MAX_PARALLEL_MATMUL) return false;

  auto& entry = parallelMatmulCache_[stepIdx];
  entry.headSlot = stepIdx;
  entry.lastInvocation = invocationGeneration_;
  entry.lastSucceeded = false;

  kernelspec::MatmulGemmFlags gemmFlags;
  if (!kernelspec::matmulGemmFlags(slot, gemmFlags) || gemmFlags.serialFma || gemmFlags.transposeZ ||
      gemmFlags.alpha != 1.0 || gemmFlags.beta != 0.0) {
    return false;
  }
  const bool transA = gemmFlags.transposeA;
  const bool transB = gemmFlags.transposeB;

  auto resolveSrc = [&](int srcIdx) -> NDArray* {
    if (srcIdx >= 0) {
      return (srcIdx < totalOutputSlots_) ? outputSlots_[srcIdx] : nullptr;
    }
    const int extIdx = -(srcIdx + 1);
    return (externalArrays != nullptr && extIdx >= 0 && extIdx < numExt) ? externalArrays[extIdx] : nullptr;
  };

  auto hasLiveStorage = [](NDArray* arr) -> bool {
    if (arr == nullptr || arr->isEmpty()) return false;
    auto* db = arr->dataBuffer();
    if (db == nullptr || !db->isValid()) return false;
    return db->primary() != nullptr || db->special() != nullptr;
  };

  if (slot.wiring.numInputs != 2) return false;
  NDArray* lhs = resolveSrc(slot.wiring.inputSourceIndices[0]);
  if (!hasLiveStorage(lhs) || lhs->rankOf() < 2 || !DataTypeUtils::isR(lhs->dataType())) {
    return false;
  }
  const DataType dtype = lhs->dataType();
  const int rank = lhs->rankOf();
  const LongType K_lhs = transA ? lhs->sizeAt(-2) : lhs->sizeAt(-1);
  if (K_lhs <= 0) return false;

  std::vector<NDArray*> weightArrs;
  weightArrs.reserve(static_cast<size_t>(pm.numMembers));
  std::vector<const void*> curPtrs;
  curPtrs.reserve(static_cast<size_t>(pm.numMembers));
  std::vector<std::vector<LongType>> curShapes;
  curShapes.reserve(static_cast<size_t>(pm.numMembers));
  std::vector<LongType> curCols;
  curCols.reserve(static_cast<size_t>(pm.numMembers));

  bool allWeightsStatic = true;
  LongType totalCols = 0;
  const size_t elemBytes = DataTypeUtils::sizeOf(dtype);
  for (int m = 0; m < pm.numMembers; ++m) {
    const int mSlot = pm.memberSlots[m];
    if (mSlot < 0 || mSlot >= numSlots_) return false;
    const NativeSlot& ms = slots_[mSlot];
    if (ms.wiring.numInputs != 2 || ms.wiring.numOutputs != 1) return false;
    const int rhsSrc = ms.wiring.inputSourceIndices[1];
    NDArray* rhs = resolveSrc(rhsSrc);
    // TVM PR #21407 runtime guard: RHS must be a rank-2 tensor matching LHS dtype & K.
    if (!hasLiveStorage(rhs) || rhs->rankOf() != 2 || rhs->dataType() != dtype) {
      return false;
    }
    const LongType K_m = transB ? rhs->sizeAt(1) : rhs->sizeAt(0);
    const LongType N_m = transB ? rhs->sizeAt(0) : rhs->sizeAt(1);
    if (K_m != K_lhs || N_m <= 0) return false;

    const int rhsExtIdx = rhsSrc < 0 ? -(rhsSrc + 1) : -1;
    const bool isMutableExt =
        rhsExtIdx >= 0 &&
        rhsExtIdx < static_cast<int>(externalInputIsVariable_.size()) &&
        externalInputIsVariable_[static_cast<size_t>(rhsExtIdx)];
    const bool isStaticWeight =
        rhsSrc < 0 && !isMutableExt && ms.wiring.inputSourceTypes != nullptr &&
        (ms.wiring.inputSourceTypes[1] == SOURCE_CONSTANT ||
         ms.wiring.inputSourceTypes[1] == SOURCE_VARIABLE);
    if (!isStaticWeight) allWeightsStatic = false;

    const void* basePtr = rhs->specialBuffer() != nullptr ? rhs->specialBuffer() : rhs->buffer();
    const void* effPtr = basePtr != nullptr
                             ? static_cast<const void*>(static_cast<const uint8_t*>(basePtr) +
                                                        static_cast<size_t>(rhs->offset()) * elemBytes)
                             : nullptr;
    weightArrs.push_back(rhs);
    curPtrs.push_back(effPtr);
    curShapes.push_back({rhs->sizeAt(0), rhs->sizeAt(1)});
    curCols.push_back(N_m);
    totalCols += N_m;
  }

  std::vector<LongType> mergedShape(static_cast<size_t>(rank));
  for (int d = 0; d < rank; ++d) mergedShape[static_cast<size_t>(d)] = lhs->sizeAt(d);
  mergedShape[static_cast<size_t>(rank - 2)] = transA ? lhs->sizeAt(-1) : lhs->sizeAt(-2);
  mergedShape[static_cast<size_t>(rank - 1)] = totalCols;

  int concatOutSlot = -1;
  if (pm.trailingConcatSlot >= 0) {
    if (pm.trailingConcatSlot >= numSlots_) return false;
    const NativeSlot& cs = slots_[pm.trailingConcatSlot];
    if (cs.wiring.numOutputs != 1 || cs.args.numIArgs < 1) return false;
    LongType axis = cs.args.iArgs[0];
    if (axis < 0) axis += rank;
    if (axis != rank - 1) return false;
    concatOutSlot = cs.wiring.outputSlotIndices[0];
    if (concatOutSlot < 0 || concatOutSlot >= totalOutputSlots_) return false;
  }

  std::vector<LongType> packedShape =
      transB ? std::vector<LongType>{totalCols, K_lhs} : std::vector<LongType>{K_lhs, totalCols};
  bool needAllocPacked =
      !hasLiveStorage(entry.packedWeights) ||
      entry.packedWeights->dataType() != dtype ||
      !entry.packedWeights->isSameShape(packedShape);
  bool needConcatPacked =
      needAllocPacked || !allWeightsStatic ||
      entry.numMembers != pm.numMembers ||
      entry.transB != transB ||
      entry.dtype != dtype ||
      entry.weightPtrs != curPtrs ||
      entry.weightShapes != curShapes;

  // Never allocate memory while a CUDA graph stream is actively capturing.
  if (tl_graphExecutionActive) {
    if (needAllocPacked) return false;
    if (concatOutSlot >= 0) {
      NDArray* existingCat = outputSlots_[concatOutSlot];
      if (!hasLiveStorage(existingCat) || existingCat->dataType() != dtype || !existingCat->isSameShape(mergedShape)) {
        return false;
      }
    } else if (!hasLiveStorage(entry.mergedOutput) || entry.mergedOutput->dataType() != dtype ||
               !entry.mergedOutput->isSameShape(mergedShape)) {
      return false;
    }
    if (!pm.elideBranchOutputs) {
      for (int m = 0; m < pm.numMembers; ++m) {
        const int outSlot = slots_[pm.memberSlots[m]].wiring.outputSlotIndices[0];
        if (outSlot < 0 || outSlot >= totalOutputSlots_) return false;
        std::vector<LongType> bShape = mergedShape;
        bShape.back() = curCols[static_cast<size_t>(m)];
        NDArray* existingB = outputSlots_[outSlot];
        if (!hasLiveStorage(existingB) || existingB->dataType() != dtype || !existingB->isSameShape(bShape)) {
          return false;
        }
      }
    }
  }

  LaunchContext* lc = LaunchContext::defaultContext();
  if (needAllocPacked) {
    delete entry.packedWeights;
    entry.packedWeights = new NDArray('c', packedShape, dtype, lc);
  }
  if (needConcatPacked) {
    sd::ops::helpers::concat(lc, weightArrs, *entry.packedWeights, transB ? 0 : 1);
    entry.numMembers = pm.numMembers;
    entry.transB = transB;
    entry.dtype = dtype;
    entry.weightPtrs = std::move(curPtrs);
    entry.weightShapes = std::move(curShapes);
    entry.memberCols = curCols;
  }

  NDArray* mergedOut = nullptr;
  if (concatOutSlot >= 0) {
    NDArray* existingCat = outputSlots_[concatOutSlot];
    if (!hasLiveStorage(existingCat) || existingCat->dataType() != dtype || !existingCat->isSameShape(mergedShape)) {
      existingCat = new NDArray('c', mergedShape, dtype, lc);
      writeOutputSlot(concatOutSlot, existingCat, "parallel-matmul-merged-concat");
    }
    mergedOut = existingCat;
  } else {
    if (!hasLiveStorage(entry.mergedOutput) || entry.mergedOutput->dataType() != dtype ||
        !entry.mergedOutput->isSameShape(mergedShape)) {
      delete entry.mergedOutput;
      entry.mergedOutput = new NDArray('c', mergedShape, dtype, lc);
      entry.mergedOutputShape = mergedShape;
    }
    mergedOut = entry.mergedOutput;
  }

  std::vector<NDArray*> branchOuts;
  if (!pm.elideBranchOutputs) {
    branchOuts.resize(static_cast<size_t>(pm.numMembers), nullptr);
    for (int m = 0; m < pm.numMembers; ++m) {
      const int outSlot = slots_[pm.memberSlots[m]].wiring.outputSlotIndices[0];
      if (outSlot < 0 || outSlot >= totalOutputSlots_) return false;
      std::vector<LongType> bShape = mergedShape;
      bShape.back() = curCols[static_cast<size_t>(m)];
      NDArray* bArr = outputSlots_[outSlot];
      if (!hasLiveStorage(bArr) || bArr->dataType() != dtype || !bArr->isSameShape(bShape)) {
        bArr = new NDArray('c', bShape, dtype, lc);
        writeOutputSlot(outSlot, bArr, "parallel-matmul-branch-out");
      }
      branchOuts[static_cast<size_t>(m)] = bArr;
    }
  }

  // Execute ONE combined horizontal GEMM through the slot's own DeclarableOp
  // (works identically across CPU, CUDA, and Vulkan without MmulHelper link coupling).
  if (slot.ident.op == nullptr) return false;
  std::vector<double> tArgVec(slot.args.tArgs, slot.args.tArgs + slot.args.numTArgs);
  std::vector<LongType> iArgVec(slot.args.iArgs, slot.args.iArgs + slot.args.numIArgs);
  std::vector<bool> bArgVec;
  bArgVec.reserve(static_cast<size_t>(slot.args.numBArgs));
  for (int bi = 0; bi < slot.args.numBArgs; ++bi) {
    bArgVec.push_back(slot.args.bArgs[bi]);
  }
  const Status mmStatus = slot.ident.op->execute({lhs, entry.packedWeights}, {mergedOut}, tArgVec, iArgVec, bArgVec);
  if (mmStatus != Status::OK) {
    outStatus = mmStatus;
    return true;
  }

  // Distribute branch slices along the trailing axis unless split+concat was fully elided.
  if (!pm.elideBranchOutputs) {
    LongType colOffset = 0;
    std::vector<LongType> indices(static_cast<size_t>(2 * rank), 0);
    for (int m = 0; m < pm.numMembers; ++m) {
      const LongType cSize = curCols[static_cast<size_t>(m)];
      indices[static_cast<size_t>(2 * (rank - 1))] = colOffset;
      indices[static_cast<size_t>(2 * (rank - 1) + 1)] = colOffset + cSize;
      NDArray* sub = (*mergedOut)(indices, true);
      branchOuts[static_cast<size_t>(m)]->assign(sub);
      delete sub;
      const int outSlot = slots_[pm.memberSlots[m]].wiring.outputSlotIndices[0];
      if (outSlot >= 0 && static_cast<size_t>(outSlot) < dirtySlotGenerations_.size()) {
        dirtySlotGenerations_[static_cast<size_t>(outSlot)] = currentDirtyGeneration_;
      }
      colOffset += cSize;
    }
  }

  if (concatOutSlot >= 0 && static_cast<size_t>(concatOutSlot) < dirtySlotGenerations_.size()) {
    dirtySlotGenerations_[static_cast<size_t>(concatOutSlot)] = currentDirtyGeneration_;
  }

  entry.lastSucceeded = true;
  slot.bumpGeneration();
  backfillCachedOutputShapes(slot, outputSlots_, totalOutputSlots_);
  DSP_DIAG(FUSION,
           "PARALLEL_MATMUL_EXEC: head=%d members=%d N_total=%lld absorbedConcat=%d elidedSplit=%d repacked=%d",
           stepIdx, pm.numMembers, static_cast<long long>(totalCols), pm.trailingConcatSlot,
           pm.elideBranchOutputs ? 1 : 0, needConcatPacked ? 1 : 0);
  outStatus = Status::OK;
  return true;
}

}  // namespace graph
}  // namespace sd
