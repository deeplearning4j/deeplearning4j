/* ******************************************************************************
 *
 * Copyright (c) 2024-2026 Contributors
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

#include <config.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/impl/AttentionWriteContract.h>
// ADR-0145 runtime guards: computeGuardedSlotsForRange below classifies each
// slot's checkIndices/cache-position/band-bound guard membership at buildSegments() time,
// and checkExternalInputRuntimeGuardsForReplay (also below) evaluates those
// guards on every call, for every backend, using the same central,
// backend-neutral decoders every backend's own admission check uses.
#include <graph/dispatch/CachePositionSlot.h>
#include <graph/dispatch/ConstantSourceInput.h>
#include <graph/dispatch/DynamicOutputExtents.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/IndexMovement.h>
#include <graph/dispatch/IndexMovementSlot.h>
#include <graph/kernelspec/LayoutContract.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/NumericsPermission.h>
#include <graph/ModeContract.h>
#include <graph/DspSegmentLifecycle.h>
#include <graph/FrozenConstantBufferRegistry.h>
#include <graph/DspSegmentHelpers.h>
#include <graph/DspExecutionTrace.h>
#include <graph/DspLoopStructure.h>
#include <graph/PlanExecutionContext.h>
#include <graph/RoutingPolicySegmentHelpers.h>
#include <system/config/RoutingPolicy.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/dispatch/RuntimeStateStaging.h>
#include <graph/kernelspec/VendorTensorLayout.h>
// Portable hardware-replay lane (LZ replay report §5.3, plan-side hook #3):
// the Level Zero replay handle is included behind the same guard pattern
// GraphReplayFactory.cpp uses. The dispatch path below is gated FIRST on
// GraphReplayFactory::capabilities().canExecute(backend) — true only on a
// host whose Level Zero device the lane admission accepts
// (levelZeroLaneAvailable: MLIR producer compiled in, a measured canonical
// tier and SPIR-V target, a compute queue group, the tier registered in the
// DeviceProfile registry) — so the capture path is never skipped-mid-capture:
// no handle is created and no capture begins unless the capability matrix
// reports the lane executable.
//
// Metal has no portable ICB-replay lane here: Apple GPU execution is
// produced by the MLX KernelSpec lane (kernelspec::kEngineMlx,
// graph/cpu/MlxGraphBackend.cpp) through the compiled/JIT-backend path
// (ModeContract.h GEM_METAL now shares GEM_MLX's contract), not through a
// hand-recorded MTLIndirectCommandBuffer. See ADR-0141's lane-retirement
// entry and ADR-0139 §8/§12 Open Question 2 (resolved: delete).
#include <graph/DspHashUtils.h>
#if defined(HAVE_LEVELZERO)
#include <graph/levelzero/LevelZeroReplayHandle.h>
#endif

#ifdef SD_CUDA
#include <graph/gpu/NvrtcGraphBackend.h>
#include <graph/gpu/PtxGraphBackend.h>
#if HAVE_TRITON
#include <graph/gpu/TritonGraphBackend.h>
#endif
#endif
#include <graph/NativePlanCompiler.h>
#include <system/op_boilerplate.h>
#include <graph/DspStreamGuard.h>
#include <graph/DspThreadState.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspSegmentOutputUtils.h>
#include <graph/DspPhaseUtils.h>
#include <sstream>
#include <graph/gpu/SymbolicShapeRanges.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspVerifyUtils.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/dispatch/KernelLaneCoverage.h>

namespace sd {
namespace graph {
void beginBuildSegmentsAdmissionMemo(const NativeSlot* slots);
void endBuildSegmentsAdmissionMemo();
void resetBuildSegmentsLiveMemoEntries();
bool isPlanPureConstantSeeded(const NativeDynamicShapePlan* plan);
bool isPlanSeededPureConstantSlot(const NativeDynamicShapePlan* plan, int slotIdx, bool* outIsDead = nullptr);
void detachPlanFromPureConstantStore(const NativeDynamicShapePlan* plan);
void unseedPlanPureConstants(const NativeDynamicShapePlan* plan, NativeSlot* slots, int numSlots,
                             NDArray** outputSlots, int totalOutputSlots, SlotBufferInfo* slotOwnership,
                             const std::unordered_set<NDArray*>& planOwnedArrays);
bool invalidatePlanPureConstantsIfExtUsed(const NativeDynamicShapePlan* plan, int extIdx, NativeSlot* slots,
                                          int numSlots, NDArray** outputSlots, int totalOutputSlots,
                                          SlotBufferInfo* slotOwnership,
                                          const std::unordered_set<NDArray*>& planOwnedArrays);
bool seedPlanPureConstantsFromStore(const NativeDynamicShapePlan* plan, NativeSlot* slots, int numSlots,
                                    NDArray** outputSlots, int totalOutputSlots, SlotBufferInfo* slotOwnership,
                                    Context** contextPool, uint32_t* dirtySlotGenerations,
                                    uint32_t currentDirtyGeneration,
                                    const std::vector<bool>& externalInputIsVariable,
                                    const std::vector<bool>& externalInputWrittenInPlace,
                                    NDArray** externalInputs, int numExternalInputs);
}  // namespace graph
namespace kernelspec {
void beginBuildSegmentsConstSourceMemo(const graph::NativeSlot* slots, int numSlots);
void endBuildSegmentsConstSourceMemo();
}  // namespace kernelspec
}  // namespace sd
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/kernelspec/LegacyIdentityKeys.h>
#include <graph/profiling/OpTimingTracker.h>
#include <graph/dispatch/OpCoverageLedger.h>
#include <graph/gpu/DspCudaDispatch.h>
#include <graph/FusionPass.h>
#include <ops/declarable/helpers/fusedElementwiseChain.h>
#include <graph/GraphBackend.h>
#include <graph/GraphBackendResolver.h>
#include <array/DataBuffer.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/DenseOutputShape.h>
#include <helpers/MmulHelper.h>
#include <helpers/helper_hash.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/OpTraitArity.h>
#include <ops/declarable/OwnedOutputShapes.h>
#include <graph/NativeSlotRegion.h>
#include <ops/declarable/helpers/kv_scatter.h>
#include <ops/declarable/helpers/kv_window.h>
#include <execution/KernelStatusRecord.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#if (defined(SD_CUDA) || (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN)) && \
    (defined(__GLIBC__) || defined(__ANDROID__))
#include <malloc.h>
#if defined(__ANDROID__)
#include <dlfcn.h>
#endif
#endif
#include <exception>
#include <future>
#include <memory>
#include <numeric>
#include <climits>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <system/Environment.h>
#include <system/common.h>
#include <memory/MemoryCounter.h>
#include <memory/DeviceFailoverPolicy.h>
#include <graph/DspBufferColorMap.h>
#include <legacy/NativeOps.h>


/*
 * Concrete graph backends are composed by platform catalog translation units.
 * This lifecycle implementation depends only on the GraphBackend contract.
 */

namespace sd {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
namespace detail {
uint64_t beginFlashAttnReadOnlyBiasEpoch();
void endFlashAttnReadOnlyBiasEpoch(uint64_t prev);
}  // namespace detail
#endif
namespace graph {

#ifdef SD_CUDA
// CUDA-only, synchronous diagnostic; no shared header/ABI change.
void probePhaseCompileOutputs(NDArray** outputs, const int* slots, int count,
                              void* stream, int execCount, const char* boundary);
#endif

// ── Frozen-pin liveness registry ─────────────────────────────────────────────
// frozenProtectedRefBuffers_/frozenOutputRefBuffers_ hold RAW DataBuffer*, and
// addFrozenRef()/removeFrozenRef() WRITE an atomic counter inside the object.
// Nothing native owns those objects: Java teardown can delete them at any time
// (freeModelArrays before close), after which removeFrozenRef() is a write to
// freed memory — heap corruption that crashed teardown's local unordered_set
// lookups (hs_err_pid1286526 / hs_err_pid927393, SEGV in _M_find_before_node).
// This registry records every pinned buffer; ~DataBuffer erases itself, so the
// release paths can tell live pins from dead pointers WITHOUT dereferencing.
// The map counts pins per buffer AND per plan. The allocator readily hands a
// destroyed buffer's address to its successor (a cross-device constant replica
// freed and re-created between pages comes back at the same DataBuffer*,
// NDArray* and device address), so "some plan pins this address" cannot tell
// whether the buffer THIS plan pinned still lives there. Keyed per plan,
// untrack answers only for the caller's own pins: a plan never takes its dead
// pin for a live one, and its teardown never releases a pin that another plan
// placed on the successor.
namespace {
// Compilation-audit reasons carry compiler/exception text (quotes, backslashes,
// newlines); emit them as valid JSON string literals.
std::string auditJsonQuote(const std::string& value) {
  std::string result = "\"";
  constexpr char hex[] = "0123456789abcdef";
  for (unsigned char c : value) {
    if (c == '\\' || c == '"') {
      result += '\\';
      result += static_cast<char>(c);
    } else if (c < 0x20) {
      result += "\\u00";
      result += hex[c >> 4];
      result += hex[c & 0xf];
    } else {
      result += static_cast<char>(c);
    }
  }
  return result + '"';
}

// Staging tables own these exact wrappers; publishing them as slot aliases
// must not introduce a second owner. Distinct views over their buffers are
// still independently owned by the slot machinery.
bool isStagingOwnedWrapper(
    NDArray* array, NDArray* const* primary, int count,
    const std::unordered_map<int, std::vector<NDArray*>>& devices) {
  if (array == nullptr) return false;
  if (primary != nullptr) {
    for (int i = 0; i < count; ++i) {
      if (primary[i] == array) return true;
    }
  }
  for (const auto& entry : devices) {
    if (std::find(entry.second.begin(), entry.second.end(), array) != entry.second.end())
      return true;
  }
  return false;
}

std::mutex g_frozenPinMtx;
// Pins are counted per buffer AND per pinning plan. A buffer destroyed while
// pinned drops every plan's entry; a new buffer the allocator places at the
// same address is a different pin under whichever plan pins it. Keyed by
// address alone, a plan releasing a dead buffer's pin would consume the new
// owner's entry, call removeFrozenRef() on the new buffer and treat it as
// its own.
std::unordered_map<DataBuffer*, std::unordered_map<const void*, int>> g_frozenPinCounts;
// Advances whenever a destroyed buffer leaves the registry. A plan looks for
// its own dead pins only when this moved since it last looked, so an execute
// that follows no destruction pays one atomic load.
std::atomic<uint64_t> g_frozenPinDestructions{0};
// Advances whenever any plan drops/releases tracked frozen refs. Combined with
// g_frozenPinDestructions, guarantees that a plan's frozenProtectedRefBuffers_
// entries still hold this plan's own addFrozenRef() pin (making their special
// buffer pointer and byte length immutable via DataBuffer::throwIfFrozen()).
std::atomic<uint64_t> g_frozenRefReleaseEpoch{1};
// Buffers whose OWNER released them (DataBuffer::releaseForOwner() deferred
// the real free because a frozen plan still pinned them — see DataBuffer.h/
// DataBuffer.cpp) while still tracked here. Unlike a destroyed buffer, the
// DataBuffer object stays alive (frozenRefCount keeps the eventual
// performRelease()+`delete this` pending inside removeFrozenRef()), so it
// cannot be erased from g_frozenPinCounts the way
// notifyFrozenPinTrackerOfDestruction() erases a truly destroyed one — some
// plan may still legitimately drop its own pin first. But no plan may trust
// this buffer's identity/content for replay again, so every consumer of
// g_frozenPinDestructions (executeSteadyState's gate, refreshProtectedWeight-
// Buffers) must treat an owner-released buffer exactly like a destroyed one.
// Entries are removed the moment g_frozenPinCounts' entry for the buffer is
// fully untracked (every pinning plan has dropped it) or the buffer is
// actually destroyed, so a reused address never inherits a stale flag.
std::unordered_set<DataBuffer*> g_frozenPinOwnerReleased;

void trackFrozenPin(const void* plan, DataBuffer* db) {
  std::lock_guard<std::mutex> lk(g_frozenPinMtx);
  g_frozenPinCounts[db][plan]++;
}

// Returns true when the buffer object is still alive and pinned by this plan —
// only then may the caller touch it. Dead/never-tracked pointers, and a
// successor at a recycled address that only another plan pinned, return false.
bool untrackFrozenPin(const void* plan, DataBuffer* db) {
  std::lock_guard<std::mutex> lk(g_frozenPinMtx);
  auto it = g_frozenPinCounts.find(db);
  if (it == g_frozenPinCounts.end()) return false;
  auto pin = it->second.find(plan);
  if (pin == it->second.end()) return false;
  if (--pin->second <= 0) it->second.erase(pin);
  if (it->second.empty()) {
    g_frozenPinCounts.erase(it);
    // Last pinning plan dropped it: the released flag (if any) no longer
    // refers to a live, still-tracked pin and must not leak onto whatever
    // DataBuffer the allocator hands this address to next.
    g_frozenPinOwnerReleased.erase(db);
  }
  return true;
}

// Whether `pinOwner` currently holds a registered pin on `db`, which proves
// the buffer object is alive (destruction drops every entry for its
// address). Read-only — does not mutate the registry or touch any buffer
// field, so it is safe to call on a caller's possibly-closed buffer.
bool holdsFrozenPin(const DataBuffer* db, const void* pinOwner) {
  std::lock_guard<std::mutex> lk(g_frozenPinMtx);
  auto it = g_frozenPinCounts.find(const_cast<DataBuffer*>(db));
  return it != g_frozenPinCounts.end() && it->second.count(pinOwner) != 0;
}

// Removes this plan's pins on buffers destroyed OR owner-released while
// pinned from both the pin list and the protected set, and returns how many
// it removed. Whatever lives at such an address now (or will be freshly
// bound by the caller) is a successor, which the caller must treat as a
// rebind: pin it, and discard captures and snapshots taken over the dead one.
//
// Two distinct cases are both treated as "destroyed" here:
//  1. The buffer was actually destroyed (~DataBuffer ran): it is no longer in
//     g_frozenPinCounts at all (erased wholesale by
//     notifyFrozenPinTrackerOfDestruction). Nothing to untrack or release —
//     touching it would be use-after-free.
//  2. The buffer's owner released it but releaseForOwner() deferred the real
//     free because this (or another) plan still pins it
//     (g_frozenPinOwnerReleased contains it). The object is still alive, so
//     this plan's own pin must be dropped explicitly and removeFrozenRef()
//     must run — but NEVER while holding g_frozenPinMtx: draining the count
//     to zero runs performRelease() + `delete this`, and ~DataBuffer() (via
//     notifyFrozenPinTrackerOfDestruction) takes this same non-recursive
//     mutex, so calling removeFrozenRef() under the lock would deadlock.
//     Collect such buffers into needRemoveFrozenRef and let the caller call
//     removeFrozenRef() on each AFTER this function returns (lock released).
//     The caller must not touch any such buffer again afterward: the
//     drain-to-zero may delete it.
int dropDestroyedFrozenPins(const void* plan, std::vector<DataBuffer*>& pinned,
                            std::unordered_set<DataBuffer*>& protectedWeightBuffers,
                            std::vector<DataBuffer*>* needRemoveFrozenRef = nullptr) {
  std::lock_guard<std::mutex> lk(g_frozenPinMtx);
  int dropped = 0;
  auto destroyed = [&](DataBuffer* db) {
    if (db == nullptr) return false;
    auto it = g_frozenPinCounts.find(db);
    const bool trackedHereByThisPlan = it != g_frozenPinCounts.end() && it->second.count(plan) > 0;
    if (!trackedHereByThisPlan) {
      // Genuinely destroyed (or never tracked for this plan to begin with).
      protectedWeightBuffers.erase(db);
      dropped++;
      return true;
    }
    if (g_frozenPinOwnerReleased.count(db) > 0) {
      // Still alive, but its owner released it: drop this plan's pin inline
      // (cannot call untrackFrozenPin() here — it would re-lock g_frozenPinMtx)
      // and queue removeFrozenRef() for after the lock is released.
      auto& perPlan = it->second;
      auto pinIt = perPlan.find(plan);
      if (--(pinIt->second) <= 0) perPlan.erase(pinIt);
      if (perPlan.empty()) {
        g_frozenPinCounts.erase(it);
        g_frozenPinOwnerReleased.erase(db);
      }
      protectedWeightBuffers.erase(db);
      if (needRemoveFrozenRef != nullptr) needRemoveFrozenRef->push_back(db);
      dropped++;
      return true;
    }
    return false;
  };
  pinned.erase(std::remove_if(pinned.begin(), pinned.end(), destroyed), pinned.end());
  return dropped;
}

// Teardown releases address pins before replacing weight storage. Retain object
// lifetime across that handoff so an owner closing concurrently cannot delete
// a buffer still being inspected or migrated. No normal execution uses this.
class ProtectedBufferLifetime {
 public:
  ProtectedBufferLifetime(const void* plan, const std::vector<DataBuffer*>& pinned,
                          std::unordered_set<DataBuffer*>& protectedBuffers)
      : protectedBuffers_(protectedBuffers) {
    buffers_.reserve(pinned.size());
    std::lock_guard<std::mutex> lock(g_frozenPinMtx);
    for (auto* buffer : pinned) {
      const auto entry = g_frozenPinCounts.find(buffer);
      if (entry == g_frozenPinCounts.end() || entry->second.count(plan) == 0 ||
          std::find(buffers_.begin(), buffers_.end(), buffer) != buffers_.end()) continue;
      // A tracked pin still owns this object, including pending owner release.
      buffer->addLifetimeRef();
      buffers_.push_back(buffer);
    }
  }
  ~ProtectedBufferLifetime() {
    for (auto* buffer : buffers_) {
      protectedBuffers_.erase(buffer);
      buffer->removeLifetimeRef();  // May delete it; never touch it again.
    }
  }
  ProtectedBufferLifetime(const ProtectedBufferLifetime&) = delete;
  ProtectedBufferLifetime& operator=(const ProtectedBufferLifetime&) = delete;
 private:
  std::unordered_set<DataBuffer*>& protectedBuffers_;
  std::vector<DataBuffer*> buffers_;
};

// Set while this thread tears down the plans of a cache whose owning graph was
// collected (NativePlanCache::releaseOrphanedLeasesAndClear).
thread_local bool tl_teardownForCollectedOwner = false;
}  // namespace

// Seam for NativePlanCache::releaseOrphanedLeasesAndClear(), declared there to keep NativeDynamicShapePlan.h
// unchanged. A collected graph's arrays are being freed by other deallocator threads
// while its plans are torn down, so a pin-proven buffer may be freed right after its
// pin is released: teardown then migrates no external buffer.
SD_LIB_EXPORT void setPlanTeardownForCollectedOwner(bool collected) {
  tl_teardownForCollectedOwner = collected;
}

}  // namespace graph

// Called from DataBuffer::~DataBuffer() (fast-gated on isFrozenPlanRegistered)
// so a buffer destroyed while pinned drops out of the registry and teardown
// skips it instead of writing through the dangling pointer. Lives in sd:: (not
// sd::graph::) so the DataBuffer.cpp seam declaration stays one line.
SD_LIB_EXPORT void notifyFrozenPinTrackerOfDestruction(DataBuffer* db) {
  std::string pinnedBy;
  {
    std::lock_guard<std::mutex> lk(sd::graph::g_frozenPinMtx);
    // A buffer can reach actual destruction after an owner-release defer (the
    // deferred performRelease()+`delete this` inside removeFrozenRef()) or
    // through an entirely separate path; either way the released flag must not
    // survive the object (and must not leak onto whatever reuses its address).
    sd::graph::g_frozenPinOwnerReleased.erase(db);
    auto it = sd::graph::g_frozenPinCounts.find(db);
    if (it != sd::graph::g_frozenPinCounts.end()) {
      std::ostringstream out;
      bool first = true;
      for (const auto& pin : it->second) {
        if (!first) out << ", ";
        first = false;
        out << pin.first << " (" << pin.second << ")";
      }
      pinnedBy = out.str();
      sd::graph::g_frozenPinCounts.erase(it);
      sd::graph::g_frozenPinDestructions.fetch_add(1, std::memory_order_release);
    }
  }
  // Emitted after g_frozenPinMtx is released. Every pin a plan still tracks at destruction is one
  // its teardown later counts as "released externally while pinned": the owner's release went
  // around DataBuffer::releaseForOwner (which defers a pinned buffer), so the preceding events
  // name the deleter.
  if (!pinnedBy.empty()) {
    DSP_DIAG(MEMORY,
             "PINNED_BUFFER_DESTROYED: db=%p pinnedBy=[%s] -- destroyed while pinned, not through releaseForOwner",
             (void*)db, pinnedBy.c_str());
  }
}

// Called from DataBuffer::releaseForOwner() (array/DataBuffer.h) exactly when
// it defers the real free because a frozen plan still pins the buffer. The
// buffer stays alive — only notes, under g_frozenPinMtx, that no plan may
// trust it again, and bumps g_frozenPinDestructions so both
// executeSteadyState()'s gate and refreshProtectedWeightBuffers() (which
// already poll that counter for actual destructions) also catch this case.
// Must never dereference `db`: by the time this runs, a racing
// removeFrozenRef() on another thread may already be draining the count to
// zero and deleting it. Lives in sd:: (not sd::graph::) so DataBuffer.h's
// forward declaration stays a single line, mirroring
// notifyFrozenPinTrackerOfDestruction.
SD_LIB_EXPORT void notifyFrozenPinTrackerOfOwnerRelease(DataBuffer* db) {
  std::lock_guard<std::mutex> lk(sd::graph::g_frozenPinMtx);
  // A racing drain may already have deleted db, and its destructor erased the
  // pin entry. Flagging it now would leave a stale entry that forces a rebind
  // on whichever buffer next lands at this address.
  if (sd::graph::g_frozenPinCounts.count(db) == 0) return;
  if (sd::graph::g_frozenPinOwnerReleased.insert(db).second) {
    sd::graph::g_frozenPinDestructions.fetch_add(1, std::memory_order_release);
  }
}

// Names the plans pinning `db` ("NativeDynamicShapePlan@0x... (N pin(s))",
// comma separated), or "" when no plan in the registry pins it. Used by the
// Vulkan suspend sweep (array/vulkan/DataBuffer.cpp) so a suspend that a
// still-pinned buffer aborts reports WHICH plan holds it. Never dereferences
// `db` or a plan: it only reads the registry's keys under g_frozenPinMtx.
// Callers may hold the Vulkan special-holder mutex: nothing under
// g_frozenPinMtx takes that mutex, so the nesting cannot invert.
SD_LIB_EXPORT std::string describeFrozenPinOwners(DataBuffer* db) {
  std::lock_guard<std::mutex> lk(sd::graph::g_frozenPinMtx);
  auto it = sd::graph::g_frozenPinCounts.find(db);
  if (it == sd::graph::g_frozenPinCounts.end() || it->second.empty()) return std::string();
  std::ostringstream out;
  bool first = true;
  for (const auto& pin : it->second) {
    if (!first) out << ", ";
    first = false;
    out << "NativeDynamicShapePlan@" << pin.first << " (" << pin.second << " pin(s))";
  }
  if (sd::graph::g_frozenPinOwnerReleased.count(db) > 0) {
    out << "; the buffer's owner already released it";
  }
  return out.str();
}

namespace graph {

// MSVC binds block-scope `extern` inside member functions to the global
// namespace instead of `sd::graph`, producing LNK2019 against definitions in
// `namespace sd::graph`. Declare cross-TU `sd::graph` helpers at namespace scope.
#if defined(SD_CUDA) || (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN)
extern void dspBumpPlacementEpoch();
#endif
#ifdef SD_CUDA
extern void dspBumpManagedExtAddrMapEpoch();
#endif

void NativeDynamicShapePlan::recordPlanFailureIfMissing(
    Status status, const std::string& detail) {
  auto* errorReference = LaunchContext::defaultContext()->errorReference();
  const char* existing = errorReference->errorMessage();
  if (existing == nullptr || existing[0] == '\0') {
    errorReference->setErrorMessage(detail);
  }
  errorReference->setErrorCode(static_cast<int>(status));
}

Status NativeDynamicShapePlan::refuseConcurrentExecution(const char* entry, std::thread::id owner) const {
  const std::hash<std::thread::id> threadHash;
  std::ostringstream detail;
  detail << "NativeDynamicShapePlan::" << entry << ": plan " << static_cast<const void*>(this)
         << " is already executing on thread 0x" << std::hex << threadHash(owner) << " (entered from thread 0x"
         << threadHash(std::this_thread::get_id())
         << "); a plan runs on one thread at a time, so callers sharing one must serialize its executions";
  DSP_DIAG(EXECUTE, "%s", detail.str().c_str());
  recordPlanFailureIfMissing(Status::VALIDATION, detail.str());
  return Status::VALIDATION;
}

static void releasePlanFrozenRefsForTeardown(
    const void* plan,
    const char* owner,
    bool shouldRelease,
    std::vector<DataBuffer*>& frozenProtectedRefBuffers,
    std::vector<DataBuffer*>& frozenOutputRefBuffers,
    std::unordered_set<DataBuffer*>* protectedWeightBuffers = nullptr,
    std::unordered_set<DataBuffer*>* pinProvenProtectedBuffers = nullptr) {
  if (!shouldRelease) return;
  g_frozenRefReleaseEpoch.fetch_add(1, std::memory_order_acq_rel);

  int protectedRemoved = 0;
  int protectedDead = 0;
  if (protectedWeightBuffers != nullptr) {
    // Owner release can make the final removeFrozenRef() delete the object.
    // Retire that identity from the migration index while its pin is still
    // tracked; the existing helper releases the registry mutex before draining.
    std::vector<DataBuffer*> pendingOwnerReleases;
    protectedDead = dropDestroyedFrozenPins(
        plan, frozenProtectedRefBuffers, *protectedWeightBuffers, &pendingOwnerReleases);
    for (auto* db : pendingOwnerReleases) {
      db->removeFrozenRef();
      protectedRemoved++;
    }
  }
  for (auto* db : frozenProtectedRefBuffers) {
    if (db != nullptr) {
      if (untrackFrozenPin(plan, db)) {
        db->removeFrozenRef();
        protectedRemoved++;
        // The registry still held the pin, so the buffer was alive at its release.
        if (pinProvenProtectedBuffers != nullptr) pinProvenProtectedBuffers->insert(db);
      } else {
        protectedDead++;  // destroyed externally while pinned — must not touch
        // The same raw pointer also participates in teardown weight migration.
        // Removing its frozen ref is not enough: the migration pass reads its byte
        // length and device pointer. Retire the dead identity from both indexes
        // before releasing the liveness evidence (Gemma repeated-call teardown).
        if (protectedWeightBuffers != nullptr) protectedWeightBuffers->erase(db);
      }
    }
  }
  frozenProtectedRefBuffers.clear();

  int outputRemoved = 0;
  int outputDead = 0;
  for (auto* db : frozenOutputRefBuffers) {
    if (db != nullptr) {
      if (untrackFrozenPin(plan, db)) {
        db->removeFrozenRef();
        outputRemoved++;
      } else {
        outputDead++;
      }
    }
  }
  frozenOutputRefBuffers.clear();
  if (protectedDead > 0 || outputDead > 0) {
    DSP_DIAG(MEMORY,
             "%s: retired %d protected + %d output buffer identities "
             "released externally while pinned (Java freed model arrays before close)",
             owner, protectedDead, outputDead);
  }

  DSP_DIAG(MEMORY,
           "%s: removed tracked frozen refs before identity teardown — protectedRefs=%d outputSlotRefs=%d",
           owner, protectedRemoved, outputRemoved);
}

static bool hasTrackedPlanFrozenRefs(const std::vector<DataBuffer*>& frozenProtectedRefBuffers,
                                     const std::vector<DataBuffer*>& frozenOutputRefBuffers) {
  return !frozenProtectedRefBuffers.empty() || !frozenOutputRefBuffers.empty();
}

// The index of the segment that starts at slot, or -1: a restarted loop resumes there.
static int segmentStartingAt(const std::vector<GraphSegment>& segments, int slot) {
  for (size_t i = 0; i < segments.size(); i++) {
    if (segments[i].def.startSlot == slot) return static_cast<int>(i);
  }
  return -1;
}

static int disableFusedChainsAcrossSegmentBoundaries(
    NativeSlot* slots,
    int numSlots,
    const std::vector<GraphSegment>& segments,
    const char* stage) {
  if (slots == nullptr || numSlots <= 0 || segments.empty()) return 0;

  std::vector<int> slotToSegment(static_cast<size_t>(numSlots), -1);
  for (size_t segmentIndex = 0; segmentIndex < segments.size(); ++segmentIndex) {
    const int first = std::max(0, segments[segmentIndex].def.startSlot);
    const int last = std::min(numSlots - 1, segments[segmentIndex].def.endSlot);
    for (int slotIndex = first; slotIndex <= last; ++slotIndex) {
      slotToSegment[slotIndex] = static_cast<int>(segmentIndex);
    }
  }

  int disabled = 0;
  for (int headSlot = 0; headSlot < numSlots; ++headSlot) {
    auto& head = slots[headSlot];
    const int chainLength = head.fusedChain.fusedChainLength;
    if (!head.fusedChain.isFusedChainHead || chainLength < 2) continue;

    const int headSegment = slotToSegment[headSlot];
    bool crossesBoundary = false;
    int boundarySlot = -1;
    int boundarySegment = headSegment;
    for (int chainIndex = 0;
         chainIndex < chainLength && chainIndex < MAX_FUSED_CHAIN;
         ++chainIndex) {
      const int chainSlot = head.fusedChain.fusedChainSlots[chainIndex];
      if (chainSlot < 0 || chainSlot >= numSlots ||
          slotToSegment[chainSlot] != headSegment) {
        crossesBoundary = true;
        boundarySlot = chainSlot;
        boundarySegment =
            chainSlot >= 0 && chainSlot < numSlots
                ? slotToSegment[chainSlot]
                : -1;
        break;
      }
    }
    if (!crossesBoundary) continue;

    DSP_DIAG(
        FUSION,
        "FUSION_SEGMENT_BOUNDARY stage=%s head=%d head_segment=%d "
        "boundary_slot=%d boundary_segment=%d chain_length=%d — "
        "disabling fused-kernel tail skips",
        stage != nullptr ? stage : "unknown", headSlot, headSegment,
        boundarySlot, boundarySegment, chainLength);

    for (int chainIndex = 0;
         chainIndex < chainLength && chainIndex < MAX_FUSED_CHAIN;
         ++chainIndex) {
      const int chainSlot = head.fusedChain.fusedChainSlots[chainIndex];
      if (chainSlot >= 0 && chainSlot < numSlots) {
        slots[chainSlot].fusedChain.isFusedChainTail = false;
      }
    }
    head.fusedChain.clearHead();
    disabled++;
  }

  return disabled;
}

// phaseFreeze publishes each in-place-fused slot's source NDArray in its output
// slot, while replacement is still legal, so SHAPES_FROZEN starts with the
// wrapper/DataBuffer identity executeSlot's in-place path ("in-place-fused") will
// reuse. phaseFreeze may: its compilation is invalidated and every segment
// re-warms after it, so nothing still holds the array the alias replaces (and
// writeOutputSlot deletes). A source that is not a stable buffer its producer
// owns, or whose shape or dtype differ from the slot's output, keeps the slot's
// own buffer instead.
static void bindInPlaceAliasesBeforeFreeze(NativeDynamicShapePlan* plan, NativeSlot* slots, int numSlots,
                                           NDArray** outputSlots, int totalOutputSlots,
                                           const std::unordered_set<DataBuffer*>& protectedWeightBuffers,
                                           const char* stage) {
  int boundInPlaceAliases = 0;
  int disabledInPlaceAliases = 0;
  for (int stepIdx = 0; stepIdx < numSlots; stepIdx++) {
    NativeSlot& slot = slots[stepIdx];
    if (!slot.isInPlaceFused() || slot.wiring.numOutputs < 1) continue;

    const int sourceSlotIdx = slot.inPlaceSourceSlot();
    const int outputSlotIdx = slot.wiring.outputSlotIndices[0];
    const int producerStep =
        dsp::findProducingStepForOutputSlot(slots, numSlots, sourceSlotIdx);
    NDArray* alias =
        sourceSlotIdx >= 0 && sourceSlotIdx < totalOutputSlots
            ? outputSlots[sourceSlotIdx]
            : nullptr;
    NDArray* existing =
        outputSlotIdx >= 0 && outputSlotIdx < totalOutputSlots
            ? outputSlots[outputSlotIdx]
            : nullptr;
    const LongType* expectedShape =
        !slot.shapeCache.cachedOutputShapes.empty()
            ? slot.shapeCache.cachedOutputShapes[0]
            : (existing != nullptr && existing->hasValidShapeInfo()
                   ? existing->shapeInfo()
                   : nullptr);
    const bool stableOwnedSource =
        sourceSlotIdx >= 0 && outputSlotIdx >= 0 &&
        outputSlotIdx < totalOutputSlots && producerStep >= 0 &&
        !slots[producerStep].aliasesInput() &&
        !slots[producerStep].frozenConstantSlot() &&
        alias != nullptr && alias->dataBuffer() != nullptr &&
        protectedWeightBuffers.count(alias->dataBuffer()) == 0;
    const bool compatible =
        stableOwnedSource && alias->hasValidShapeInfo() &&
        expectedShape != nullptr &&
        shape::equalsSoft(alias->shapeInfo(), expectedShape) &&
        alias->dataType() == ArrayOptions::dataType(expectedShape);
    if (!compatible) {
      slot.disableInPlaceFusion();
      disabledInPlaceAliases++;
      DSP_DIAG(
          FUSION,
          "FREEZE_IN_PLACE_DISABLED: stage=%s slot %d (%s) sourceSlotIdx=%d "
          "outputSlotIdx=%d producerStep=%d stable=%d compatible=%d",
          stage, stepIdx, slot.ident.opName.c_str(), sourceSlotIdx, outputSlotIdx,
          producerStep, stableOwnedSource ? 1 : 0, compatible ? 1 : 0);
      continue;
    }

    plan->writeOutputSlot(outputSlotIdx, alias, "freeze-in-place-alias");
    boundInPlaceAliases++;
    DSP_DIAG(
        FUSION,
        "FREEZE_IN_PLACE_ALIAS: stage=%s slot %d (%s) sourceSlotIdx=%d "
        "outputSlotIdx=%d array=%p db=%p",
        stage, stepIdx, slot.ident.opName.c_str(), sourceSlotIdx, outputSlotIdx,
        (void*)alias, (void*)alias->dataBuffer());
  }
  if (boundInPlaceAliases > 0 || disabledInPlaceAliases > 0) {
    DSP_DIAG(FUSION,
             "freeze in-place aliases: stage=%s bound=%d disabled=%d",
             stage, boundInPlaceAliases, disabledInPlaceAliases);
  }
}

// execute()'s auto-seal freezes the plan in place after the slot-by-slot pass
// that just ran, with no re-warmup: the op contexts, argument tables and buffer
// colors that pass built stay live, so the frozen identities are the ones it
// produced and no slot array may be replaced (writeOutputSlot would delete one
// those caches still reference). An in-place-fused slot whose output slot does
// not hold its source's array ran out of place during that pass -- a fused-chain
// member writes an array of its own, and the auto-seal resegment can dissolve the
// chain at a new segment boundary (disableFusedChainsAcrossSegmentBoundaries), so
// the slot would first execute in place only after the freeze. Such a slot keeps
// the buffer it ran in: its in-place fusion is withdrawn. A slot that did run in
// place keeps it.
static void settleInPlaceFusionToWarmup(NativeSlot* slots, int numSlots, NDArray** outputSlots,
                                        int totalOutputSlots, const char* stage) {
  int kept = 0;
  int withdrawn = 0;
  for (int stepIdx = 0; stepIdx < numSlots; stepIdx++) {
    NativeSlot& slot = slots[stepIdx];
    if (!slot.isInPlaceFused() || slot.wiring.numOutputs < 1) continue;
    const int sourceSlotIdx = slot.inPlaceSourceSlot();
    const int outputSlotIdx = slot.wiring.outputSlotIndices[0];
    NDArray* source =
        sourceSlotIdx >= 0 && sourceSlotIdx < totalOutputSlots ? outputSlots[sourceSlotIdx] : nullptr;
    NDArray* output =
        outputSlotIdx >= 0 && outputSlotIdx < totalOutputSlots ? outputSlots[outputSlotIdx] : nullptr;
    // Never executed (no output yet): nothing to keep, the first execution publishes the alias.
    if (output == nullptr) continue;
    const bool ranInPlace =
        source != nullptr &&
        (output == source || (output->dataBuffer() != nullptr && output->dataBuffer() == source->dataBuffer()));
    if (ranInPlace) {
      kept++;
      continue;
    }
    slot.disableInPlaceFusion();
    withdrawn++;
    DSP_DIAG(FUSION,
             "FREEZE_IN_PLACE_WITHDRAWN: stage=%s slot %d (%s) sourceSlotIdx=%d outputSlotIdx=%d "
             "output=%p source=%p -- ran out of place before the freeze, keeps its own buffer",
             stage, stepIdx, slot.ident.opName.c_str(), sourceSlotIdx, outputSlotIdx, (void*)output,
             (void*)source);
  }
  if (kept > 0 || withdrawn > 0) {
    DSP_DIAG(FUSION, "freeze in-place aliases: stage=%s kept=%d withdrawn=%d", stage, kept, withdrawn);
  }
}

// Applies detected FusionPass candidates with the guards every pre-freeze
// detection site needs: an in-place op whose source is a requested output keeps
// its own buffer, and a fused-kernel chain never crosses a segment boundary.
// applyFusions rebuilds every slot's fused-chain metadata from `fusions`
// (FusionPass.cpp's applyFusions), so applying the same candidates again yields
// the same slot state. Returns the number of candidates applied.
static int applyPlanFusions(NativeSlot* slots, int numSlots, const std::vector<FusionCandidate>& fusions,
                            const int* requestedOutputSlotIndices, int numRequestedOutputs,
                            const std::vector<GraphSegment>& segments, const char* stage) {
  DSP_DIAG(FUSION, "detected %d fusion candidates", static_cast<int>(fusions.size()));
  for (const auto& f : fusions) {
    DSP_DIAG_SLOT(FUSION, f.startSlot, "fusion: slots %d-%d, type=%d, chain=%d",
                  f.startSlot, f.endSlot, static_cast<int>(f.type), f.chainLength);
  }
  const int applied = FusionPass::applyFusions(slots, numSlots, fusions, requestedOutputSlotIndices,
                                               numRequestedOutputs);
  DSP_DIAG(FUSION, "applied %d of %d fusion candidates (in-place execution)",
           applied, static_cast<int>(fusions.size()));

  // Post-fusion guard: disable in-place when the source slot is a requested output.
  // FusionPass doesn't know about requested outputs, so we must check here.
  if (requestedOutputSlotIndices != nullptr && numRequestedOutputs > 0) {
    std::unordered_set<int> reqOutSet;
    for (int ri = 0; ri < numRequestedOutputs; ri++) {
      const int si = requestedOutputSlotIndices[ri];
      if (si >= 0) reqOutSet.insert(si);
    }
    int disabledForReqOutput = 0;
    for (int s = 0; s < numSlots; s++) {
      auto& sl = slots[s];
      const int srcSlot = sl.inPlaceSourceSlot();
      if (srcSlot >= 0 && reqOutSet.count(srcSlot)) {
        sl.disableInPlaceFusion();
        disabledForReqOutput++;
      }
    }
    if (disabledForReqOutput > 0) {
      DSP_DIAG(FUSION, "post-fusion: disabled %d in-place ops (source is requested output)",
               disabledForReqOutput);
    }
  }
  disableFusedChainsAcrossSegmentBoundaries(slots, numSlots, segments, stage);
  return applied;
}

// The DataBuffers of this call's placeholder inputs. The caller owns them and
// may free or replace them between calls, so a slot holding one (the caller's
// wrapper itself, or a plan view over it) borrows storage the plan must not
// pin: a pin would defer the caller's release and turn its next reallocation
// into a frozen-phase mutation error. A changed input re-points and re-mints
// such slots in recordExternalInputs() before any slot is read, so replay
// never depends on a pin keeping the caller's buffer alive.
template <typename ExternalInputRecords>
static std::unordered_set<const DataBuffer*> callerPlaceholderBuffers(
    const ExternalInputRecords& records, const std::vector<bool>& isPlaceholder,
    NDArray* const* placeholderStagingBuffers, int numExternalInputs,
    const std::unordered_map<int, std::vector<NDArray*>>& deviceStagingBuffers) {
  std::unordered_set<const DataBuffer*> buffers;
  const size_t count = std::min(records.size(), isPlaceholder.size());
  for (size_t e = 0; e < count; e++) {
    if (!isPlaceholder[e]) continue;
    if (records[e].buffer != nullptr) buffers.insert(records[e].buffer);
    if (placeholderStagingBuffers != nullptr && static_cast<int>(e) < numExternalInputs &&
        placeholderStagingBuffers[e] != nullptr && placeholderStagingBuffers[e]->dataBuffer() != nullptr) {
      buffers.insert(placeholderStagingBuffers[e]->dataBuffer());
    }
    for (const auto& entry : deviceStagingBuffers) {
      if (e < entry.second.size() && entry.second[e] != nullptr && entry.second[e]->dataBuffer() != nullptr) {
        buffers.insert(entry.second[e]->dataBuffer());
      }
    }
  }
  return buffers;
}

static void replacePlanFrozenRefsForCurrentState(
    const void* plan,
    const char* owner,
    const NativeSlot* slots,
    int numSlots,
    const std::unordered_set<DataBuffer*>& protectedWeightBuffers,
    const std::unordered_set<const DataBuffer*>& callerPlaceholderBuffers,
    NDArray** outputSlots,
    int totalOutputSlots,
    std::vector<DataBuffer*>& frozenProtectedRefBuffers,
    std::vector<DataBuffer*>& frozenOutputRefBuffers) {
  releasePlanFrozenRefsForTeardown(
      plan, owner, hasTrackedPlanFrozenRefs(frozenProtectedRefBuffers, frozenOutputRefBuffers),
      frozenProtectedRefBuffers, frozenOutputRefBuffers);

  // Dynamic-shape slots (and views over them) intentionally replace their output
  // buffers as runtime extents vary (NativeSlotValues.h:92, captureFrozenSnapshotIfReady),
  // so they must never receive a frozen ref pin at seal time.
  std::vector<bool> dynOutputSlot(totalOutputSlots > 0 ? static_cast<size_t>(totalOutputSlots) : 0, false);
  if (slots != nullptr && numSlots > 0 && totalOutputSlots > 0) {
    for (int s = 0; s < numSlots; s++) {
      if (!slots[s].flags.isDynamicShape || slots[s].frozenConstantSlot()) continue;
      for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
        const int oi = slots[s].wiring.outputSlotIndices[o];
        if (oi >= 0 && oi < totalOutputSlots) {
          dynOutputSlot[static_cast<size_t>(oi)] = true;
        }
      }
    }
    for (int s = 0; s < numSlots; s++) {
      const auto& slot = slots[s];
      if (!slot.slotPhase.isViewProducer || slot.frozenConstantSlot()) continue;
      if (slot.wiring.numInputs < 1 || slot.wiring.inputSourceIndices == nullptr) continue;
      const int src = slot.wiring.inputSourceIndices[0];
      if (src < 0 || src >= totalOutputSlots || !dynOutputSlot[static_cast<size_t>(src)]) continue;
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        const int oi = slot.wiring.outputSlotIndices[o];
        if (oi >= 0 && oi < totalOutputSlots) {
          dynOutputSlot[static_cast<size_t>(oi)] = true;
        }
      }
    }
  }

  int protectedAdded = 0;
  for (auto* db : protectedWeightBuffers) {
    if (db != nullptr) {
      db->addFrozenRef();
      trackFrozenPin(plan, db);
      frozenProtectedRefBuffers.push_back(db);
      protectedAdded++;
    }
  }

  int outputAdded = 0;
  int callerPlaceholderSkipped = 0;
  int storagelessSkipped = 0;
  int dynamicShapeSkipped = 0;
  if (outputSlots != nullptr) {
    for (int i = 0; i < totalOutputSlots; i++) {
      if (i < static_cast<int>(dynOutputSlot.size()) && dynOutputSlot[static_cast<size_t>(i)]) {
        dynamicShapeSkipped++;
        continue;
      }
      if (outputSlots[i] != nullptr && outputSlots[i]->dataBuffer() != nullptr) {
        DataBuffer* db = outputSlots[i]->dataBuffer();
        if (callerPlaceholderBuffers.count(db) != 0) {
          callerPlaceholderSkipped++;
          continue;
        }
        // A pin protects the storage addresses frozen contexts and replay handles baked. A
        // shape-only placeholder (no primary, no special) has none: nothing has executed into
        // it -- a Switch branch still dead when the plan froze -- and its slot gives it storage
        // in place on its first execution (validateReusableSlotArray), which a pin would forbid.
        if (db->primary() == nullptr && db->special() == nullptr && !outputSlots[i]->isEmpty()) {
          storagelessSkipped++;
          continue;
        }
        db->addFrozenRef();
        trackFrozenPin(plan, db);
        frozenOutputRefBuffers.push_back(db);
        outputAdded++;
      }
    }
  }

  DSP_DIAG(MEMORY,
           "%s: added tracked frozen refs for current state — protectedRefs=%d "
           "outputSlotRefs=%d callerPlaceholderSlots=%d storagelessSlots=%d dynamicShapeSlots=%d totalOutputSlots=%d",
           owner, protectedAdded, outputAdded, callerPlaceholderSkipped, storagelessSkipped,
           dynamicShapeSkipped, totalOutputSlots);
}

// Execution continues past a shape pre-pass that failed, or that tolerated a
// slot it could not resolve, so that failure is handled and its recorded cause
// must not outlive it: plan failure recording keeps an existing message, and a
// secondary device's failure reaches the primary only while the primary has no
// error code. A stale cause would replace the cause of any later failure.
static void clearHandledShapePrePassError(const char* site) {
  auto* errors = sd::LaunchContext::defaultContext()->errorReference();
  const int code = errors->errorCode();
  const char* message = errors->errorMessage();
  if (code == 0 && (message == nullptr || message[0] == '\0')) return;
  DSP_DIAG(SHAPE, "%s: clearing handled shape prepass error (code=%d): %s",
           site, code, message != nullptr ? message : "");
  errors->setErrorCode(0);
  errors->setErrorMessage("");
}

// ── Per-device warmup serialization ──────────────────────────────────────
// During warmup and CUDA graph capture, legacy host-blocking CUDA API calls
// on the legacy stream poison any active
// capture on the same device (error 906 → cascade 901).
//
// The existing DeviceCaptureGuard (in _gpubackend.cu) only blocks during
// the actual capture sub-phase. But other threads can still execute
// warmup ops concurrently, making sync calls that poison the capture.
//
// This mutex serializes ALL plan execution on a device while ANY plan is
// in a non-steady-state (warmup or capture). Once a plan reaches REPLAYING
// (SEALED phase), it no longer acquires this mutex — replay is lock-free
// and uses only async APIs. CPU uses a single global mutex (index 0).
//
// Timeline with 8 concurrent threads:
//   Thread A: warmup → capture → REPLAYING (mutex held)
//   Thread B: (waits) → warmup → capture → REPLAYING (mutex held)
//   ...
//   After all reach REPLAYING: full parallel execution, no mutex.
static constexpr int kMaxDevices = 16;
static std::mutex g_warmupSerializationMtx[kMaxDevices];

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
      return;
    }
  }
}

// ─── Deferred slot-array deletion ───────────────────────────────────────────
// Every path that retires a plan-owned NDArray queues it here. Calling
// `delete old` during a slot or segment traversal can corrupt allocator metadata
// beside the active Workspace allocations. Drain only after the whole plan
// execution is complete, immediately before platformEndExecution(). Keeping the
// queue on the plan also prevents one plan switch from draining another plan's
// wrappers on the same thread.
void NativeDynamicShapePlan::flushDeferredSlotDeletes() {
  if (deferredSlotDeletes_.empty()) return;
  // Swap into a local vector so that a re-entrant retirement during deletion
  // accumulates into a fresh queue rather than invalidating this traversal.
  std::vector<NDArray*> pending;
  pending.swap(deferredSlotDeletes_);
  // Snapshot live wrapper and DataBuffer identities once. The previous drain
  // rescanned every output slot for every retired wrapper, then retained even
  // borrowed/view wrappers whose destructor cannot close the shared buffer.
  // In decode workloads that made the queue grow monotonically and turned each
  // step into O(retired-wrappers × output-slots) work.
  std::unordered_map<NDArray*, int> liveArraySlots;
  std::unordered_map<DataBuffer*, int> liveBufferSlots;
  const size_t liveSlotCapacity = totalOutputSlots_ > 0
                                      ? static_cast<size_t>(totalOutputSlots_)
                                      : 0;
  liveArraySlots.reserve(liveSlotCapacity);
  liveBufferSlots.reserve(liveSlotCapacity);
  // A slot can hold a caller's identity-alias wrapper that the caller has since
  // deleted (releaseGpuIntermediates flushes between executes), so the buffers
  // of recorded external wrappers come from the record.
  std::unordered_map<NDArray*, DataBuffer*> recordedExternalBuffers;
  const size_t recordedCount = std::min(lastExternalInputsCopy_.size(), lastExternalInputRecords_.size());
  for (size_t e = 0; e < recordedCount; e++) {
    if (lastExternalInputsCopy_[e] != nullptr) {
      recordedExternalBuffers.emplace(lastExternalInputsCopy_[e], lastExternalInputRecords_[e].buffer);
    }
  }
  if (outputSlots_ != nullptr) {
    for (int slot = 0; slot < totalOutputSlots_; slot++) {
      NDArray* live = outputSlots_[slot];
      if (live == nullptr) continue;
      liveArraySlots.emplace(live, slot);
      auto recorded = recordedExternalBuffers.find(live);
      DataBuffer* liveBuffer = recorded != recordedExternalBuffers.end() ? recorded->second : live->dataBuffer();
      if (liveBuffer != nullptr) liveBufferSlots.emplace(liveBuffer, slot);
    }
  }

  for (const auto& entry : migrationBuffers_) {
    NDArray* live = entry.second;
    if (live == nullptr) continue;
    liveArraySlots.emplace(live, -1);
    if (live->dataBuffer() != nullptr) liveBufferSlots.emplace(live->dataBuffer(), -1);
  }

  // Exact live wrappers must survive. For distinct wrappers sharing a
  // DataBuffer, retain only an owning non-view wrapper: deleting borrowed or
  // view wrappers is safe and prevents transient aliases accumulating forever.
  // Classify deletions so non-owning/view wrappers are destroyed before owners,
  // matching the plan destructor. A migrated owner may precede a dependent view
  // in the queue; deleting it first invalidates the view's DataBuffer metadata.
  std::unordered_set<NDArray*> seenPending;
  std::vector<NDArray*> nonOwningDeletes;
  std::vector<NDArray*> owningDeletes;
  nonOwningDeletes.reserve(pending.size());
  owningDeletes.reserve(pending.size());
  size_t retained = 0;
  for (NDArray* arr : pending) {
    if (arr == nullptr) continue;
    if (!seenPending.insert(arr).second) continue;
    DataBuffer* retiringBuffer = arr->dataBuffer();
    const auto exactIt = liveArraySlots.find(arr);
    const auto sharedIt = retiringBuffer == nullptr
                              ? liveBufferSlots.end()
                              : liveBufferSlots.find(retiringBuffer);
    const bool exactWrapperLive = exactIt != liveArraySlots.end();
    const bool sharedBufferLive = sharedIt != liveBufferSlots.end();
    if (shouldRetainDeferredSlotArray(arr, exactWrapperLive,
                                      sharedBufferLive)) {
      deferredSlotDeletes_.push_back(arr);
      retained++;
      DSP_DIAG(MEMORY,
               "DEFERRED_DELETE_RETAIN_ALIASED: arr=%p db=%p exactSlot=%d sharedBufferSlot=%d ownsBuffer=%d isView=%d",
               (void*)arr, (void*)retiringBuffer,
               exactWrapperLive ? exactIt->second : -1,
               sharedBufferLive ? sharedIt->second : -1,
               arr->ownsDataBuffer() ? 1 : 0, arr->isView() ? 1 : 0);
      continue;
    }
    // Ownership, as ~NDArray decides it: the raw ARRAY_IS_VIEW bit, not NDArray::isView (which
    // also reads the ARRAY_HAS_PADDED_BUFFER layout flag).
    if (ArrayOptions::isView(arr->shapeInfo()) || !arr->ownsDataBuffer()) {
      nonOwningDeletes.push_back(arr);
    } else {
      owningDeletes.push_back(arr);
    }
  }
  // Teardown bracketing (permanent DSP_DIAG MEMORY events): the '(out)'
  // abort fires at plan dtor's delete[] outputSlots_ AFTER this flush,
  // meaning an earlier free inside one of these loops corrupted a neighboring
  // heap chunk. Each deletion group brackets itself so a future abort's ring
  // names the group (glibc reports at the detecting free, so the last COMPLETED
  // bracket identifies the corruptor). At DSP_DIAG level=full these stream to
  // the surefire dumpstream in real time; at detailed they land in the ring
  // and the failure summary.
  DSP_DIAG(MEMORY, "FLUSH: BEGIN plan=%p nonOwning=%zu owning=%zu retained=%zu",
           this, nonOwningDeletes.size(), owningDeletes.size(), retained);
  for (NDArray* arr : nonOwningDeletes) {
    DSP_DIAG(MEMORY, "FLUSH: DEL-NONOWNING arr=%p", (void*)arr);
    delete arr;
  }
  DSP_DIAG(MEMORY, "FLUSH: DEL-NONOWNING DONE");
  for (NDArray* arr : owningDeletes) {
    DSP_DIAG(MEMORY, "FLUSH: DEL-OWNING arr=%p db=%p", (void*)arr,
             (void*)arr->dataBuffer());
    delete arr;
  }
  DSP_DIAG(MEMORY, "FLUSH: DEL-OWNING DONE");
  const size_t deleted = nonOwningDeletes.size() + owningDeletes.size();
  DSP_DIAG(MEMORY,
           "DEFERRED_DELETE_FLUSH: plan=%p queued=%zu unique=%zu deleted=%zu retained=%zu reentrant=%zu",
           (void*)this, pending.size(), seenPending.size(), deleted, retained,
           deferredSlotDeletes_.size());
}

namespace {
std::string normalizeOpName(const std::string& opName) {
  std::string normalized = opName;
  std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return normalized;
}

bool segmentBlocksPlanPhase(const GraphSegment& seg) {
  // An all-frozen-constant segment has no runtime work: dispatch skips it and
  // its warmup output is already final. Requiring an emulated replay handle or
  // refreshed argument table for that segment can hold the whole plan in
  // SHAPES_FROZEN forever even while every executable segment is sealed.
  return seg.def.isCapturable && !seg.def.allFrozenConstants &&
         !seg.exec.compilationFailed;
}

// Check if a segment has at least one ready composite replay handle.
// Composite replay handles are per-island CUDA graph handles used by Triton
// GPU segments. Unlike the monolithic seg.exec.replayHandle, these are stored
// in the ReplaySchedule and represent a captured composite (island+gap) replay.
// This is the standalone equivalent of NativeDynamicShapePlan::hasCompositeHandles().
bool segmentHasReadyCompositeHandles(const GraphSegment& seg) {
  auto& sched = seg.exec.compositeReplaySchedule;
  if (sched.units.empty()) return false;
  std::vector<bool> requiredMerged(sched.mergedReplayHandles.size(), false);
  std::vector<bool> mergedLeader(sched.mergedReplayHandles.size(), false);
  bool hasIsland = false;
  for (auto& u : sched.units) {
    if (u.kind == REPLAY_UNIT_TRITON_ISLAND) hasIsland = true;
    // A merged group is led by an island or, in a schedule without islands, by a gap.
    if (u.mergedGroupId >= 0) {
      if (u.mergedGroupId >= static_cast<int>(requiredMerged.size())) return false;
      requiredMerged[u.mergedGroupId] = true;
      if (u.isMergedLeader) mergedLeader[u.mergedGroupId] = true;
      continue;
    }
    if (u.kind != REPLAY_UNIT_TRITON_ISLAND) continue;
    int idx = u.islandIndex;
    if (idx < 0 || idx >= static_cast<int>(sched.compositeReplayHandles.size()) ||
        sched.compositeReplayHandles[idx] == nullptr ||
        !sched.compositeReplayHandles[idx]->isReady()) return false;
  }
  bool hasReadyGroup = false;
  for (size_t group = 0; group < requiredMerged.size(); group++) {
    if (!requiredMerged[group]) continue;
    if (!mergedLeader[group] || sched.mergedReplayHandles[group] == nullptr ||
        !sched.mergedReplayHandles[group]->isReady()) return false;
    hasReadyGroup = true;
  }
  if (hasIsland || hasReadyGroup) return true;
  if (seg.exec.segPhase.isSealed() &&
      seg.exec.replayUnitCount == static_cast<int>(sched.units.size())) {
    for (const auto& unit : sched.units) {
      if (unit.kind != REPLAY_UNIT_GAP || unit.mergedGroupId >= 0) return false;
    }
    return true;
  }
  return false;
}

}  // anonymous namespace

bool NativeDynamicShapePlan::anySegmentNeedsWarmup() const {
  for (const auto& seg : segments_) {
    if (seg.exec.executionCount < 2) return true;
  }
  return false;
}

namespace {
bool frozenSegmentNeedsCompiledExecution(const GraphSegment& seg) {
  if (!seg.def.allFrozenConstants || seg.resolvedGraphBackend == nullptr || !seg.exec.compiledByBackend.empty()) {
    return false;
  }
  for (const auto& entry : seg.compilationAudit) {
    if (entry.wasCompiled) return true;
  }
  return false;
}
}  // namespace

bool NativeDynamicShapePlan::allSegmentsReplayReady() const {
  bool hasReplayableSegment = false;
  int segIdx = 0;
  for (auto& seg : segments_) {
    // All-frozen-constant segments need no replay once their compiled backend (if any)
    // has executed at least once to populate the frozen output from the compiled lane.
    if (seg.def.allFrozenConstants) {
      if (frozenSegmentNeedsCompiledExecution(seg)) {
        DSP_DIAG(GRAPH_REPLAY,
                 "allSegmentsReplayReady: seg[%d-%d] idx=%d NOT READY "
                 "(allFrozenConstants awaits initial compiled-lane execution on %s)",
                 seg.def.startSlot, seg.def.endSlot, segIdx, seg.resolvedGraphBackend->name());
        return false;
      }
      DSP_DIAG(GRAPH_REPLAY, "allSegmentsReplayReady: seg[%d-%d] idx=%d SKIP (allFrozenConstants)",
               seg.def.startSlot, seg.def.endSlot, segIdx);
      segIdx++;
      continue;
    }
    // Terminal-outcome segments (ZERO_KERNEL_SBS, NOT_FUSIBLE, COMPILE_FAILED)
    // and non-capturable segments execute slot-by-slot — no replay needed
    if (isTerminalOutcome(seg.exec.outcome) || !seg.def.isCapturable) {
      DSP_DIAG(GRAPH_REPLAY, "allSegmentsReplayReady: seg[%d-%d] idx=%d SKIP (terminal=%d capturable=%d outcome=%d)",
               seg.def.startSlot, seg.def.endSlot, segIdx,
               isTerminalOutcome(seg.exec.outcome) ? 1 : 0, seg.def.isCapturable ? 1 : 0,
               static_cast<int>(seg.exec.outcome));
      segIdx++;
      continue;
    }
    // Functional replay needs the current plan invocation and must execute via
    // replayWithContext(). It is ready for ordered segment dispatch, but it is
    // never a monolithic/composite platform replay handle.
    if (seg.def.selectedBackend == SelectedBackend::EMULATED_REPLAY) {
      DSP_DIAG(GRAPH_REPLAY,
               "allSegmentsReplayReady: seg[%d-%d] idx=%d NOT PLATFORM READY "
               "(functional replay requires invocation context)",
               seg.def.startSlot, seg.def.endSlot, segIdx);
      return false;
    }
    // This is a capturable segment — it must have a ready replay handle
    // Monolithic replay handle
    if (seg.exec.replayHandle != nullptr && seg.exec.replayHandle->isReady()) {
      DSP_DIAG(GRAPH_REPLAY, "allSegmentsReplayReady: seg[%d-%d] idx=%d READY (monolithic handle)",
               seg.def.startSlot, seg.def.endSlot, segIdx);
      hasReplayableSegment = true;
      segIdx++;
      continue;
    }
    // Composite replay handles
    if (segmentHasReadyCompositeHandles(seg)) {
      DSP_DIAG(GRAPH_REPLAY, "allSegmentsReplayReady: seg[%d-%d] idx=%d READY (composite handles)",
               seg.def.startSlot, seg.def.endSlot, segIdx);
      hasReplayableSegment = true;
      segIdx++;
      continue;
    }
    // This segment has no replay handle — fast path cannot be used
    DSP_DIAG(GRAPH_REPLAY, "allSegmentsReplayReady: seg[%d-%d] idx=%d NOT READY "
             "(capturable but no handle: phase=%s replayHandle=%p)",
             seg.def.startSlot, seg.def.endSlot, segIdx,
             seg.exec.segPhase.displayName(), (void*)seg.exec.replayHandle.get());
    return false;
  }
  // At least one segment must have an actual replay handle for the fast path
  // to be meaningful. If all segments were skipped (frozen/non-capturable/0-node),
  // there's nothing to replay — fall through to normal execution.
  DSP_DIAG(GRAPH_REPLAY, "allSegmentsReplayReady: result=%d (segCount=%d)",
           (int)hasReplayableSegment, segIdx);
  return hasReplayableSegment;
}

bool NativeDynamicShapePlan::allFrozenDispatchUnitsReady() const {
  bool hasReadyUnit = false;
  for (const auto& seg : segments_) {
    if (seg.def.allFrozenConstants) continue;

    if (seg.exec.outcome == SegmentExecOutcome::DIRECT_COMPILED) {
      const bool directReady =
          seg.def.selectedBackend == SelectedBackend::GRAPH_BACKEND &&
          seg.resolvedGraphBackend != nullptr &&
          seg.resolvedGraphBackendPolicy.artifactKind ==
              GraphBackendArtifactKind::DIRECT_COMPILED &&
          seg.compiledGraphBackendArtifactOwner == seg.resolvedGraphBackend &&
          seg.compiledGraphBackendArtifact &&
          seg.compiledGraphBackendArtifactShapeKey ==
              seg.def.shapeKeyState.compiledShapeKey &&
          seg.exec.segPhase.isSealed();
      if (!directReady) return false;
      hasReadyUnit = true;
      continue;
    }

    if (seg.exec.outcome == SegmentExecOutcome::GRAPH_REPLAY) {
      const bool replayReady =
          (seg.exec.replayHandle && seg.exec.replayHandle->isReady()) ||
          segmentHasReadyCompositeHandles(seg);
      if (!seg.exec.segPhase.isSealed() || !replayReady) return false;
      hasReadyUnit = true;
      continue;
    }

    // Frozen fast dispatch must never silently become slot-by-slot execution.
    // Unsupported ranges must be assigned an explicit FunctionalReplay artifact
    // before the plan enters steady state.
    return false;
  }
  return hasReadyUnit;
}

namespace {

// A graph-backend segment is in compiled steady state once its backend artifact
// has been produced (any post-compile phase: CAPTURING for backends whose
// artifact never seals, or SEALED once a capture/handle was committed) and it
// has executed past the compile call. Gating this on needsCapture() alone made a
// SEALED segment whose replay handle was not (yet) ready report "not compiled",
// so its pointer stability was decided by its lifecycle phase instead of by the
// address comparison the plan records — the plan then never confirmed
// pointersStable for a segment whose bound addresses had not moved.
bool segmentIsCompiledSteadyState(const GraphSegment& seg, int minExecutionCountExclusive) {
  const auto& phase = seg.exec.segPhase;
  if (phase.isFailed()) return false;
  if (!phase.needsCapture() && !phase.isSealed()) return false;
  if (seg.exec.executionCount <= minExecutionCountExclusive) return false;

  switch (seg.def.selectedBackend) {
    case SelectedBackend::GRAPH_BACKEND:
      return seg.resolvedGraphBackend != nullptr;
    default:
      return false;
  }
}

// Delegate to shared utilities in DspAnalysisUtils.h
uint64_t resolvePlanPhaseTraits(const NativeSlot& slot) {
  return dsp::resolveSlotTraits(slot);
}

int findProducerStepInSegment(const GraphSegment& seg, NativeSlot* slots, int outputSlotIdx) {
  return dsp::findProducerStepInSegment(seg, slots, outputSlotIdx);
}

bool segmentHasInternalValueShapeInputs(const GraphSegment& seg, NativeSlot* slots) {
  return dsp::segmentHasInternalValueShapeInputs(seg, slots);
}

bool segmentHasReadyDirectArtifact(const GraphSegment& seg) {
  return dsp::segmentHasReadyDirectArtifact(seg);
}

// ── Live shape controls ──────────────────────────────────────────────────────
//
// A declared shape-value control of a value-dependent op (reshape's target, slice's
// begin/size, affine_grid's size, ...) fixes an extent inside a compiled segment. It is
// LIVE when its value can change between two calls of one plan: the VALUE of a
// SOURCE_PLACEHOLDER reaches it, directly or through any chain of ops (an identity or
// cast wrapper, `sub(actual_sequence_length, 1)` into a `stack`, ...). Every other
// control is a function of graph constants and of placeholder SHAPES. The placeholder
// shapes already key the plan, so such a control is invariant for the plan's life and
// contributes nothing a segment key has to re-read.
//
// The walk back from a control stops at
//   - a value-independent shape reader (size_at, shape_of, rank:
//     NativeSlot::isValueIndependentShapeOutput) whose own extent does not follow a
//     runtime value (the dynamic-output-size and external-shape-control closures DSP
//     already seeds isDynamicShape from): it sees extents only, never placeholder values;
//   - a constant, or a Java-managed slot no op produces: neither is a placeholder.
// It passes through every other op, including OP_TRAIT_CAST and OP_TRAIT_IDENTITY ones
// and arithmetic. Wiring and slot flags only: no arrays, no device reads, no sync.
struct LiveShapeControls {
  // Per step: some declared control of the slot is live. An op that does not declare
  // which operands are controls cannot be proven invariant, so it is live too.
  std::vector<char> liveSlot;
  // Per external input: its value reaches a plan-internal live control through a chain
  // (a direct placeholder control is not a chain root: dsp::isExternalShapeControlInput).
  std::vector<char> chainRoot;
};

LiveShapeControls analyzeLiveShapeControls(const NativeSlot* slots, int numSlots, int totalOutputSlots,
                                           int numExternalInputs) {
  LiveShapeControls result;
  result.liveSlot.assign(numSlots > 0 ? static_cast<size_t>(numSlots) : 0, 0);
  result.chainRoot.assign(numExternalInputs > 0 ? static_cast<size_t>(numExternalInputs) : 0, 0);
  if (slots == nullptr || numSlots <= 0) return result;

  std::vector<int> producerStep(totalOutputSlots > 0 ? static_cast<size_t>(totalOutputSlots) : 0, -1);
  for (int s = 0; s < numSlots; ++s) {
    for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
      const int index = slots[s].wiring.outputSlotIndices[o];
      if (index >= 0 && index < static_cast<int>(producerStep.size())) producerStep[index] = s;
    }
  }
  const std::vector<bool> dynamicOutputSizeTainted =
      dsp::computeDynamicOutputSizeTaintedSlots(slots, numSlots, totalOutputSlots);
  const std::vector<bool> externalControlTainted =
      dsp::computeExternalShapeControlTaintedSlots(slots, numSlots, totalOutputSlots);

  std::vector<int> visitedEpoch(producerStep.size(), -1);
  std::vector<int> pending;
  int epoch = 0;
  for (int s = 0; s < numSlots; ++s) {
    const NativeSlot& slot = slots[s];
    if (!slot.flags.outputShapeDependsOnInputValues) continue;
    const auto* descriptor = slot.ident.op != nullptr ? slot.ident.op->getOpDescriptor() : nullptr;
    if (descriptor == nullptr || !descriptor->declaresShapeValueInputs()) {
      result.liveSlot[s] = 1;
      continue;
    }
    for (int i = 0; i < slot.wiring.numInputs; ++i) {
      if (!descriptor->usesInputValuesForShape(i, slot.wiring.numInputs, slot.args.numIArgs, slot.args.bArgs,
                                               slot.args.numBArgs)) {
        continue;
      }
      const int source = slot.wiring.inputSourceIndices[i];
      if (source < 0) {
        if (dsp::isExternalShapeControlInput(slot, i)) result.liveSlot[s] = 1;
        continue;
      }
      ++epoch;
      pending.assign(1, source);
      while (!pending.empty()) {
        const int output = pending.back();
        pending.pop_back();
        if (output < 0 || output >= static_cast<int>(producerStep.size()) || visitedEpoch[output] == epoch) continue;
        visitedEpoch[output] = epoch;
        const int step = producerStep[output];
        if (step < 0) continue;
        const NativeSlot& producer = slots[step];
        if (producer.isValueIndependentShapeOutput() && !dynamicOutputSizeTainted[step] &&
            !externalControlTainted[step]) {
          continue;
        }
        for (int k = 0; k < producer.wiring.numInputs; ++k) {
          const int input = producer.wiring.inputSourceIndices[k];
          if (input >= 0) {
            pending.push_back(input);
            continue;
          }
          if (producer.wiring.inputSourceTypes != nullptr && producer.wiring.inputSourceTypes[k] != SOURCE_PLACEHOLDER) {
            continue;
          }
          result.liveSlot[s] = 1;
          const int external = -(input + 1);
          if (external < static_cast<int>(result.chainRoot.size())) result.chainRoot[external] = 1;
        }
      }
    }
  }
  return result;
}

using dsp::isShapeValueControlInput;
using dsp::isSmallIntegralControlArray;

bool segmentHasStablePointersForPlanPhase(const GraphSegment& seg, NativeSlot* slots) {
  // Single debuggable decision (mirrors segmentIsFullyReplayingForPlanPhase): compute
  // pointer stability for the backend, log it, return it. One exit point so an
  // unstable segment is traceable in DSP_DIAG. Logic preserved from the prior
  // per-case early returns.
  bool stable;
  const char* why;

  if (!segmentBlocksPlanPhase(seg)) {
    stable = true;  why = "non_blocking";
  } else if (isTerminalOutcome(seg.exec.outcome)) {
    // Terminal (ZERO_KERNEL_SBS / NOT_FUSIBLE / COMPILE_FAILED): permanently
    // slot-by-slot, never participates in graph replay → don't block stability.
    stable = true;  why = "terminal";
  } else {
    switch (seg.def.selectedBackend) {
      case SelectedBackend::EMULATED_REPLAY:
        stable = !seg.exec.needsArgRefresh();  why = "emulated";
        break;
      case SelectedBackend::GRAPH_BACKEND: {
        // Address verdict: the arg-generation counter is the plan's recorded
        // comparison of the bound addresses against the captured ones. Platform
        // replay paths keep it in sync for value-shape / dynamic-boundary
        // segments (gpubackend recordReplayStability); the remaining graph
        // backends either bind the current arrays on every call (direct and
        // backend-managed artifacts) or replay against plan-owned staging
        // buffers, so their bound addresses cannot drift.
        const bool argStable =
            !segmentHasInternalValueShapeInputs(seg, slots) || !seg.exec.needsArgRefresh();
        const bool hasReadyReplay =
            (seg.exec.replayHandle && seg.exec.replayHandle->isReady()) ||
            segmentHasReadyCompositeHandles(seg);
        if (seg.resolvedGraphBackendPolicy.artifactKind ==
            GraphBackendArtifactKind::DIRECT_COMPILED) {
          stable = segmentHasReadyDirectArtifact(seg);
          why = "direct_graph_backend";
        } else {
          // Artifact readiness (a ready replay graph, or a compiled backend
          // artifact in any post-compile phase) says WHAT is bound; the address
          // verdict says WHETHER it moved. Neither is derived from the
          // CAPTURING sub-phase.
          const bool artifactReady = hasReadyReplay || segmentIsCompiledSteadyState(seg, 1);
          stable = artifactReady && argStable;
          why = seg.resolvedGraphBackendPolicy.artifactKind == GraphBackendArtifactKind::UNSPECIFIED
                    ? "legacy_backend_managed"
                    : (hasReadyReplay ? "backend_replay_ready" : "backend_compiled");
        }
        break;
      }
      case SelectedBackend::DEVICE_REPLAY:
      case SelectedBackend::SLOT_BY_SLOT:
        // (Vulkan's lane is a GRAPH_BACKEND: VulkanGraphBackend re-resolves
        // every binding on each replay and marks the arg generation current
        // itself, so the GRAPH_BACKEND verdict above covers it.)
        stable = seg.exec.replayHandle && seg.exec.replayHandle->isReady();
        why = "hardware_replay_handle";
        break;
      default:
        stable = false;  why = "unknown_backend";
        break;
    }
  }

  DSP_DIAG(EXECUTE,
           "segmentHasStablePointersForPlanPhase: seg[%d-%d] backend=%d phase=%s outcome=%d "
           "-> %s (%s)",
           seg.def.startSlot, seg.def.endSlot, (int)seg.def.selectedBackend,
           seg.exec.displayPhaseName(), (int)seg.exec.outcome,
           stable ? "STABLE" : "UNSTABLE", why);
  return stable;
}

bool segmentIsFullyReplayingForPlanPhase(const GraphSegment& seg) {
  // Single debuggable decision: compute "is this segment in steady-state replay" for
  // its backend, then log it and return it. One exit point so a stuck segment is
  // visible in DSP_DIAG (backend, phase/outcome/execCount, and the verdict + reason)
  // — never a scattered set of early returns that can't be traced.
  bool replaying;
  const char* why;

  if (!segmentBlocksPlanPhase(seg)) {
    replaying = true;  why = "non_blocking";
  } else if (isTerminalOutcome(seg.exec.outcome)) {
    // Terminal (ZERO_KERNEL_SBS / FAILED): permanently in its final state.
    replaying = true;  why = "terminal";
  } else {
    const bool sealed = seg.exec.segPhase.isSealed();
    // A ready replay graph: monolithic handle OR ready composite (Triton island+gap)
    // handles. Composite is a no-op for non-composite backends.
    const bool graphReady =
        (seg.exec.replayHandle && seg.exec.replayHandle->isReady()) ||
        segmentHasReadyCompositeHandles(seg);
    switch (seg.def.selectedBackend) {
      case SelectedBackend::EMULATED_REPLAY:
        // Re-executes every slot fresh each step (no baked graph); sealed == replaying.
        replaying = sealed;  why = "emulated_sealed";
        break;
      case SelectedBackend::GRAPH_BACKEND:
        if (dsp::segmentIsDataDependentExtentDirectSteadyState(seg)) {
          // ADR-0144: compiled and invoked directly on every call; no replay graph
          // can ever exist for this range, so the compiled artifact IS its steady state.
          replaying = true;
          why = "data_dependent_extent_direct";
        } else if (seg.resolvedGraphBackendPolicy.artifactKind ==
            GraphBackendArtifactKind::DIRECT_COMPILED) {
          replaying = segmentHasReadyDirectArtifact(seg);
          why = "direct_graph_backend";
        } else if (seg.resolvedGraphBackendPolicy.artifactKind ==
                   GraphBackendArtifactKind::UNSPECIFIED) {
          replaying = segmentIsCompiledSteadyState(seg, 2);
          why = "legacy_backend_managed";
        } else {
          replaying = sealed && graphReady;
          why = "backend_replay_ready";
        }
        break;
      case SelectedBackend::DEVICE_REPLAY:
      case SelectedBackend::SLOT_BY_SLOT:
        // Replaying ⟺ SEALED AND a ready graph. A merely-"compiled steady state"
        // segment (still CAPTURING, no graph) is NOT replaying — that desync let the
        // seal-gate block mid-capture and froze executeCount, forcing slot-by-slot.
        replaying = sealed && graphReady;  why = "gpu_graph_ready";
        break;
      default:
        replaying = false;  why = "unknown_backend";
        break;
    }
  }

  DSP_DIAG(EXECUTE,
           "segmentIsFullyReplayingForPlanPhase: seg[%d-%d] backend=%d phase=%s outcome=%d "
           "execCount=%d -> %s (%s)",
           seg.def.startSlot, seg.def.endSlot, (int)seg.def.selectedBackend,
           seg.exec.displayPhaseName(), (int)seg.exec.outcome, seg.exec.executionCount,
           replaying ? "REPLAYING" : "NOT_REPLAYING", why);
  return replaying;
}

// Never drop a compiled segment's
// execution evidence because its backend's display name doesn't match one of
// the registered kEngineXxx lanes -- fall back to the raw name so the
// reporter's UNKNOWN_LANE / UNLISTED_EXECUTION rule can flag it instead of
// the evidence silently vanishing. nativeCoverageLaneNameForBackend() itself
// stays a pure "empty if unresolved" predicate; this is the one place that
// decides what a caller recording ledger evidence does with that empty result.
// An EMPTY compiledByBackend means no backend compiled the segment (it declined
// through markZeroKernel/markNotFusible and its slots ran through
// DeclarableOp::execute(), which already records them as native cells). There
// is no lane to credit, so return "" and the callers record nothing for it --
// inventing an "UNKNOWN_BACKEND" lane would credit an execution no lane made.
std::string resolveLedgerLane(const std::string& compiledByBackend) {
  if (compiledByBackend.empty()) return std::string();
  const std::string lane = kernelspec::nativeCoverageLaneNameForBackend(compiledByBackend);
  if (!lane.empty()) return lane;
  return compiledByBackend;
}

// Shared by every call site that
// credits a segment's slots to the op-coverage execution ledger -- the
// per-segment dispatch loop in phaseReplay() AND the frozen/monolithic
// fast-path early returns in execute()/executeSteadyState(), which bypass
// dispatchSegment() (and the phaseReplay() hook) entirely once a captured
// graph already covers the whole plan. One function means a fix to the
// crediting logic applies at every call site, not just the one it was first
// written for.
void recordSegmentLedgerCells(NativeDynamicShapePlan* plan, const NativeSlot* slots, int startSlot,
                               int endSlot, const std::string& lane, bool segmentFailed,
                               const std::string& failureMessage, NDArray** externalInputs,
                               int numExternalInputs,
                               const std::vector<CompilationAuditEntry>& compilationAudit) {
  // Mode comes from the compiled
  // artifact's OWN per-slot record of what it did -- GraphBackend::getLastCompilationAudit()'s
  // CompilationAuditEntry::isNativeHandled, copied onto this segment at compile time
  // (GraphBackendResolver::lowerSegment(), "segment.compilationAudit = backend->getLastCompilationAudit()")
  // -- never nativeSlotRegionRejection(), which only answers "could a native region back this
  // slot", not "did this lane's compiled island actually use one". Each supplier-capable lane
  // sets isNativeHandled at its own per-slot decision point: OpenVinoGraphBackend.cpp:5338-5340
  // (fed by island.nativeRegionSlots, built at OpenVinoGraphBackend.cpp:2628/4437 from
  // emitOpenVinoNativeRegion's NativeSlotRegionOp construction, OpenVinoKernelExprLane.cpp:2892);
  // AclGraphBackend.cpp:610-612 (aclSuppliedOp(slot) != nullptr); MlxGraphBackend.cpp:327-330
  // (trialGraph.suppliedSlots.find(i)); OneDnnGraphBackend.cpp:1436-1441/1519-1523 (native-slot-
  // executor / producer-fusion demotion paths). Triton marks each slot its planner runs natively
  // between compiled ranges (TritonSegmentPlanner's dispatchAndAdmitSlots rejections). NVRTC/PTX
  // explicitly clear it (NvrtcGraphBackend.cu:646, PtxGraphBackend.cu:845) and CPU-MLIR keeps the
  // struct's own `false` default. VulkanGraphBackend writes one audit entry per slot onto the
  // segment it compiled, like every catalog lane. A slot with no matching audit entry falls
  // through to EMIT below exactly as a lane with no supply mechanism should.
  std::unordered_set<int> nativeHandledSlots;
  for (const auto& entry : compilationAudit) {
    if (entry.isNativeHandled) nativeHandledSlots.insert(entry.slotIndex);
  }
  for (int s = startSlot; s <= endSlot; s++) {
    const NativeSlot& ledgerSlot = slots[s];
    if (ledgerSlot.cf.controlFlowType != CF_NONE) continue;
    std::string identity;
    if (ledgerSlot.legacy.legacyOpType > 0 && ledgerSlot.legacy.legacyOpNum >= 0) {
      const auto& legacyIndex = kernelspec::nativeCoverageLegacyKeyIndex();
      const auto found =
          legacyIndex.find(std::make_pair(ledgerSlot.legacy.legacyOpType, ledgerSlot.legacy.legacyOpNum));
      if (found == legacyIndex.end()) continue;
      identity = found->second;
    } else if (!ledgerSlot.ident.opName.empty()) {
      identity = kernelspec::nativeCoverageDeclarableKey(ledgerSlot.ident.opName);
    } else {
      continue;
    }
    DataType probeDtype = DataType::UNKNOWN;
    NDArray* probe = nullptr;
    const auto inputArray = [&](int index) -> NDArray* {
      if (ledgerSlot.wiring.numInputs <= index || ledgerSlot.wiring.inputSourceIndices == nullptr) return nullptr;
      const int src = ledgerSlot.wiring.inputSourceIndices[index];
      return src >= 0 ? plan->getSlotOutputArray(src)
                      : (externalInputs != nullptr && numExternalInputs > 0 && -(src + 1) < numExternalInputs
                             ? externalInputs[-(src + 1)] : nullptr);
    };
    const auto outputArray = [&](int index) -> NDArray* {
      if (ledgerSlot.wiring.numOutputs <= index || ledgerSlot.wiring.outputSlotIndices == nullptr) return nullptr;
      return plan->getSlotOutputArray(ledgerSlot.wiring.outputSlotIndices[index]);
    };
    // The census identity's row: a declarable's descriptor-hash row (nativeCoverageIdentities). A
    // legacy tuple's row is never keyed (the census refuses one that is), so it needs none here.
    const kernelspec::KernelSpec* row = nullptr;
    const bool legacySlot = ledgerSlot.legacy.legacyOpType > 0 && ledgerSlot.legacy.legacyOpNum >= 0;
    if (!legacySlot && ledgerSlot.ident.op != nullptr && ledgerSlot.ident.op->getOpDescriptor() != nullptr) {
      sd::ops::OpDescriptor* descriptor = ledgerSlot.ident.op->getOpDescriptor();
      row = kernelspec::KernelSpecRegistry::getInstance().find(descriptor->getHash());
      // The declarable's dtype cell is the one the census and opCoverageProbeDtype key it by
      // (resolveCoverageDtypeCell: random_gamma/random_poisson name input 1, a generator output 0).
      const kernelspec::KernelDtypeCell cell = kernelspec::resolveCoverageDtypeCell(descriptor, row);
      probe = cell.isOutput ? outputArray(cell.index) : inputArray(cell.index);
    } else if (ledgerSlot.legacy.legacyOpType == LEGACY_RANDOM) {
      // Legacy RANDOM dispatch is selected from its output dtype (LegacyRandomOp::validateAndExecute
      // dispatches on OUTPUT_VARIABLE(0)); its first input is commonly only the shape tensor.
      probe = outputArray(0);
    } else {
      // Every other legacy family is keyed by its first runtime input, or output 0 without one.
      probe = ledgerSlot.wiring.numInputs > 0 ? inputArray(0) : outputArray(0);
    }
    if (probe != nullptr) probeDtype = probe->dataType();
    NDArray* output = outputArray(0);
    // nativeCoverageCellKey: the census's and the native ledger's one key function, so a keyed row
    // (cast, bitcast, ggml_dequantize) names its (input, output) pair here as there.
    const std::string dtype = kernelspec::nativeCoverageCellKey(
        row, probeDtype, output != nullptr ? output->dataType() : DataType::UNKNOWN);
    // EMIT vs SUPPLY is derived per slot from this segment's own compilation audit
    // (see the function-level comment above) -- never hardcoded to one mode for every
    // cell, and never derived from a static eligibility predicate the lane may or may
    // not have actually used.
    const std::string mode =
        nativeHandledSlots.count(s) > 0 ? sd::coverage::kModeSupply : sd::coverage::kModeEmit;
    sd::coverage::recordLaneCell(lane.c_str(), identity.c_str(), dtype.c_str(), mode.c_str(), segmentFailed,
                                  failureMessage.c_str());
  }
}
}  // namespace

// getSegmentReplayMode lives with the other segment replay introspection queries in
// NativeDynamicShapePlan_gpubackend.cpp.

// NativeSlot move operations removed: sub-structs manage their own memory.
// NativeSlot is now non-movable (deleted in header).

// ─── Broad pre-replay sync flag (weight rebind on cached-plan reuse) ─────────
// All transitions of needsBroadPreReplaySync_ go through these DSP_DIAG-logged
// accessors — never poke the field directly (same consolidation contract as the
// GraphSegmentExec state methods).

void NativeDynamicShapePlan::markWeightRebindNeedsBroadSync(const char* reason) {
  needsBroadPreReplaySync_ = true;
  DSP_DIAG(EXECUTE,
           "BROAD_SYNC_MARK: %s — weight DataBuffer rebind detected; next ext-input "
           "H2D prepare will cover ALL inputs (phase=%s execCount=%d)",
           reason, planLifecycle_.displayName(), executeCount_);
}

bool NativeDynamicShapePlan::consumeBroadPreReplaySync(const char* site) {
  if (!needsBroadPreReplaySync_) return false;
  needsBroadPreReplaySync_ = false;
  DSP_DIAG(EXECUTE,
           "BROAD_SYNC_CONSUME: %s — broad ext-input H2D prepare for weight rebind; "
           "flag cleared (phase=%s execCount=%d)",
           site, planLifecycle_.displayName(), executeCount_);
  return true;
}

// ─── NativeDynamicShapePlan ─────────────────────────────────────────────────

NativeDynamicShapePlan::NativeDynamicShapePlan()
    : slots_(nullptr), numSlots_(0), totalOutputSlots_(0), numExternalInputs_(0),
      releaseAtStep_(nullptr), releaseAtStepCounts_(nullptr),
      requestedOutputSlotIndices_(nullptr), numRequestedOutputs_(0),
      outputSlots_(nullptr),
      contextPool_(nullptr), viewProducerDetectionDone_(false), frozenConstantDetectionDone_(false),
      gpuGraphCaptureEnabled_(false), totalGraphReplays_(0), jitMode_(JitMode::GRAPH_ONLY), graphExecutionMode_(GraphExecutionMode::GEM_AUTO),
      executeCount_(0), syncOverrideDepth_(0), shapePrePassDone_(false), shapePrePassComplete_(false), executionTimingEnabled_(false), traceEnabled_(false),
      untrackedOutputCache_(nullptr), untrackedOutputCacheSize_(0),
      hasControlFlow_(false), loopRegions_(nullptr), numLoopRegions_(0),
      cfLoopBackStep_(-1),
      slotIsDead_(nullptr), slotIsDeadSize_(0),
      slotOwnership_(nullptr),
      dirtySlotGenerations_(),
      currentDirtyGeneration_(1) {
  trace_ = DspDiagnostics::getInstance().isEnabled(DSP_DIAG_ALL)
             ? new DspExecutionTrace()
             : nullptr;
  if (const char* envTiming = std::getenv("ND4J_DSP_EXECUTION_TIMING")) {
    if (std::strcmp(envTiming, "1") == 0 || std::strcmp(envTiming, "true") == 0 ||
        std::strcmp(envTiming, "TRUE") == 0 || std::strcmp(envTiming, "yes") == 0) {
      executionTimingEnabled_ = true;
      DspDiagnostics::getInstance().enableCategories(DSP_DIAG_TIMING);
    }
  }
#ifdef SD_CUDA
  initKernelStatusDevices();
#endif
}

void NativeDynamicShapePlan::pinSegmentGraphBakedSlots(GraphSegment& seg, NDArray** externalArrays,
                                                       int numExt, bool pinOwnedOutputs,
                                                       std::vector<std::uintptr_t>* watchOut) {
  // CONTRACT: every device buffer a sealed segment will re-read on a later replay/re-exec MUST
  // outlive that replay. A buffer dangles (→ err700 illegal access, surfacing downstream e.g. at
  // add_scalar's stream sync) when a caller close()/rebind/pool-reuse frees it while the segment
  // still references its baked/cached device address. Pin each such address at SEAL so
  // CudaMemoryPool::free() DEFERS it (isGraphBakedPinned); released as deferred cudaFreeAsync at
  // teardown (platformFlushGraphBakedPins). Two distinct hazard classes, both covered here:
  //   • VIEW slot outputs + SOURCE_VARIABLE inputs — their device buffer is owned EXTERNALLY (a
  //     weight/variable or a prior slot the user may close()/rebind). Pinned in EVERY mode,
  //     except refreshed migration-temporary inputs in noncaptured execution (see below).
  //   • OWNED (non-view) intermediate outputs — pinned ONLY when a captured graph baked their
  //     raw address (pinOwnedOutputs). In slot-by-slot they are recomputed each exec and MUST
  //     stay freeable, so pinOwnedOutputs=false skips them (no transient-buffer leak).
  // Idempotent (dedup by address and segment). GENERALIZES the prior lazy WRITE_SLOT-only pin.
  const int safeNumExt = (externalArrays != nullptr) ? numExt : 0;  // guard null external table
  auto pinOne = [&](NDArray* slotArr, int slotForDiag, bool externalOwned) {
    if (slotArr == nullptr) return;
    DataBuffer* db = slotArr->dataBuffer();
    if (db == nullptr || !db->isValid() || db->special() == nullptr) return;  // closed/garbage → skip
    void* addr = db->special();                          // for a VIEW this is its base buffer's addr
    // Collect mode (D4): report the address this call WOULD pin and stop. Same filters as the pin path, so the watch
    // set is exactly the pin set. No dedup against graphPinnedAddrs_, no pool call, no diagnostics. The pin path pins
    // an address once per segment (the loop below), and one buffer can reach this lambda twice (an in-place output
    // over its input's buffer, a view slot over a source variable), so collect mode keeps each address once as well:
    // the reported candidate count is the size of the set the window watches and the pin pass pins.
    if (watchOut != nullptr) {
      const auto candidate = reinterpret_cast<std::uintptr_t>(addr);
      for (const std::uintptr_t collected : *watchOut) {
        if (collected == candidate) return;
      }
      watchOut->push_back(candidate);
      return;
    }
    for (const auto& pa : graphPinnedAddrs_) {
      // The CUDA pool pin is reference-counted per graph/segment. The same
      // address may be baked into multiple sealed segments, so deduplicate only
      // within this segment rather than plan-wide.
      if (pa.ptr == addr && pa.segStartSlot == seg.def.startSlot) return;
    }
    int dbDev = db->deviceId();
    platformPinGraphBakedAddress(addr, dbDev);
    graphPinnedAddrs_.push_back({addr, dbDev, seg.def.startSlot, externalOwned});
    DSP_DIAG(MEMORY, "SEAL_PIN: seg[%d-%d] slot=%d pinned baked addr=%p dev=%d extOwned=%d",
             seg.def.startSlot, seg.def.endSlot, slotForDiag, addr, dbDev, externalOwned ? 1 : 0);
  };
  // (1) Slot outputs. A VIEW shares an externally-owned base buffer (a weight/variable or prior
  // slot) — pin it ALWAYS (this is the close-weight dangling buffer: a reshape view over a
  // weight, reached as outputSlots_[slot]). An OWNED intermediate is pinned only when its raw
  // address was baked into the captured graph (pinOwnedOutputs).
  dsp::forEachSegmentOutputSlot(
      slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
      totalOutputSlots_, [&](int opIndex, int outputSlot, int) {
        NDArray* out = outputSlots_[outputSlot];
        if (out == nullptr) return;
        // A VIEW shares an externally-owned base (externalOwned=true → defer
        // free to teardown). An OWNED graph-baked intermediate is plan-owned.
        if (out->isView() || pinOwnedOutputs) {
          pinOne(out, outputSlot, /*externalOwned=*/out->isView());
        }
        (void)opIndex;
      });
  // (2) SOURCE_VARIABLE input buffers (trainable weights) and device-managed external state.
  // The graph bakes their RAW device address (vs staged addresses for ordinary placeholders).
  // A weight/state buffer is reached through
  // inputSourceIndices that may be a prior-slot ref (>=0) OR the external encoding -(extIdx+1)
  // (<0) — the SAME resolution the slot executor uses (resolveInputSourceArray). The old code
  // only handled >=0 and indexed outputSlots_, silently dropping EVERY external-encoded weight;
  // resolve canonically so a direct (non-view) weight input is pinned too.
  for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
    const SlotWiring& w = slots_[s].wiring;
    if (w.inputSourceTypes == nullptr || w.inputSourceIndices == nullptr) continue;
    for (int i = 0; i < w.numInputs; i++) {
      const int sourceIndex = w.inputSourceIndices[i];
      NDArray* srcArr = dsp::resolveInputSourceArray(
          sourceIndex, outputSlots_, totalOutputSlots_, externalArrays, safeNumExt);
      int extIdx = sourceIndex < 0 ? -(sourceIndex + 1) : -1;
      const bool rawBakedWeight = w.inputSourceTypes[i] == SOURCE_VARIABLE;
      const bool rawBakedState = extIdx >= 0 && extIdx < safeNumExt &&
          isDeviceManagedExternalInput(extIdx, srcArr);
      if (!rawBakedWeight && !rawBakedState) continue;
      if (!pinOwnedOutputs && srcArr != nullptr) {
        // Functional/slot execution refreshes inputs from the current publication
        // tables on every invocation. Migration replicas are restored and retired
        // at segment cleanup, not cached weights requiring plan-lifetime pins.
        // Match ownership records, not SOURCE_VARIABLE alone: genuine weights and
        // state still need protection. Include wrappers sharing the replica buffer.
        const DataBuffer* srcBuffer = srcArr->dataBuffer();
        bool migrationTemporary = false;
        for (const auto& mi : migratedInputs_) {
          if (mi.migrated != nullptr &&
              (mi.migrated == srcArr ||
               (srcBuffer != nullptr && mi.migrated->dataBuffer() == srcBuffer))) {
            migrationTemporary = true;
            break;
          }
        }
        // Output views were pinned independently above; their base ownership is
        // unchanged. Captured graphs bypass this exclusion because they bake the
        // replica's raw address even after the migration wrapper is retired.
        if (migrationTemporary) continue;
      }
      pinOne(srcArr, sourceIndex, /*externalOwned=*/true);
    }
  }
}

void NativeDynamicShapePlan::writeOutputSlot(int slotIdx, NDArray* value, const char* tag) {
  if (slotIdx < 0 || slotIdx >= totalOutputSlots_) {
    DSP_THROW(EXECUTE, "writeOutputSlot: index %d out of range [0, %d)", slotIdx, totalOutputSlots_);
  }

  // Lifecycle check: catch stale/freed NDArray pointers BEFORE storing them
  if (value != nullptr) {
    uintptr_t addr = reinterpret_cast<uintptr_t>(value);
    if (addr < 0x10000) {
      char msg[512];
      snprintf(msg, sizeof(msg),
               "DSP LIFECYCLE ERROR: writeOutputSlot(%d, tag=%s) — value pointer %p "
               "is a stale/freed NDArray. This indicates a kernel or allocation "
               "returned a corrupted pointer. execCount=%d planPhase=%s",
               slotIdx, tag, (void*)value, executeCount_, planLifecycle_.displayName());
      THROW_EXCEPTION(msg);
    }
  }

  NDArray* old = outputSlots_[slotIdx];

  // DIAGNOSTIC: trace writes to the configured trace slot (ND4J_DSP_TRACE_SLOT)
  // across all phases, not just frozen execution. The warmup path is where
  // shared-session vision failures currently manifest, so restricting this to
  // frozen phases hides the relevant slot lineage.
  if (DSP_DIAG_ENABLED(MEMORY)) {
    int ts = sd::graph::DspDiagnostics::getInstance().traceSlot();
    if (ts >= 0 && slotIdx == ts) {
      auto* oldDb = old != nullptr ? old->dataBuffer() : nullptr;
      auto* newDb = value != nullptr ? value->dataBuffer() : nullptr;
      DSP_DIAG(MEMORY,
               "WOS_%d: tag=%s old=%p new=%p oldDb=%p newDb=%p oldShape=%s newShape=%s exec=%d phase=%s",
               slotIdx, tag, (void*)old, (void*)value, (void*)oldDb, (void*)newDb,
               old != nullptr ? ShapeUtils::shapeAsString(old).c_str() : "null",
               value != nullptr ? ShapeUtils::shapeAsString(value).c_str() : "null",
               executeCount_, planLifecycle_.displayName());
    }
  }

  if (planLifecycle_.isShapesFrozen() || planLifecycle_.isReplaying()) {
    if (old != nullptr && value != nullptr && old != value) {
      // A pure wrapper swap — same underlying DataBuffer, identical
      // offset/shape/stride/dtype — is NOT a lifecycle violation.  View ops
      // like reshape/permute/slice routinely mint a fresh NDArray wrapper over
      // the same input buffer on every execution; the slot pointer differs but
      // no memory actually changes hands.  Only reject swaps that would
      // install a different DataBuffer (or a differently-shaped view of the
      // same buffer), which is a real lifecycle violation.
      const bool sameBuffer =
          old->dataBuffer() != nullptr &&
          value->dataBuffer() != nullptr &&
          old->dataBuffer() == value->dataBuffer();
      // Old view may have been destructed (use-after-free from stale view
      // refresh) — _shapeInfo is nullptr after destructor.
      // Check alignment first to catch +1 byte corruption before hasValidShapeInfo
      // tries to dereference the corrupted pointer.
      auto* oldSib = old->shapeInfoConstBuffer();
      bool oldShapeValid = false;
      if (oldSib != nullptr) {
        uintptr_t oldSibAddr = reinterpret_cast<uintptr_t>(oldSib);
        if (oldSibAddr % alignof(ConstantShapeBuffer) != 0) {
          DSP_DIAG(MEMORY,
                   "WRITE_SLOT_CORRUPTION: slot=%d tag=%s old=%p has misaligned "
                   "_shapeInfoBuffer=%p (alignOffset=%zu) — heap corruption detected",
                   slotIdx, tag, (void*)old, (void*)oldSib,
                   static_cast<size_t>(oldSibAddr % alignof(ConstantShapeBuffer)));
          // Treat as invalid — don't try to read shape info
        } else {
          oldShapeValid = old->hasValidShapeInfo();
        }
      } else {
        // _shapeInfoBuffer is null — check raw _shapeInfo
        oldShapeValid = old->hasValidShapeInfo();
      }
      const bool sameView = sameBuffer && oldShapeValid &&
          old->offset() == value->offset() &&
          old->dataType() == value->dataType() &&
          shape::shapeEquals(old->shapeInfo(), value->shapeInfo()) &&
          shape::strideEquals(old->shapeInfo(), value->shapeInfo());
      const bool isViewOpTag = tag != nullptr &&
          (strcmp(tag, "view-op-install") == 0 ||
           strcmp(tag, "view-op-reuse") == 0 ||
           strcmp(tag, "ff-view-install") == 0 ||
           strcmp(tag, "view-install") == 0 ||
           // View-producer publication paths: shape/dtype-validated wrapper
           // publications from view-op execution code (ctx outputs that alias an
           // input buffer). Same deterministically-regenerated wrapper class as
           // the install/reuse tags above.
           strcmp(tag, "view-producer-detect") == 0 ||
           strcmp(tag, "view-producer-update") == 0 ||
           strcmp(tag, "view-producer-detect-late") == 0 ||
           strcmp(tag, "view-secondary-reuse") == 0 ||
           strcmp(tag, "view-secondary-alloc") == 0 ||
           // identity publishes an alias wrapper over its input's current buffer
           // (slot-level "identity-alias", outer fast-skip "outer-identity"). When
           // an upstream view legitimately re-wraps during SHAPES_FROZEN (before
           // pointer stability), the downstream alias must follow the moved buffer.
           strcmp(tag, "identity-alias") == 0 ||
           strcmp(tag, "outer-identity") == 0);
      const bool newDbValid = value->dataBuffer() != nullptr &&
          !value->dataBuffer()->isClosed();
      // A view-op tag with the SAME underlying DataBuffer is always a legitimate
      // wrapper swap, regardless of whether the slot was pre-flagged as a view
      // producer. View ops deterministically regenerate their output NDArray
      // wrapper each call (fresh metadata descriptor over the same memory); the
      // new wrapper may differ in offset/shape/stride details but no memory
      // changes hands, so this is safe.
      const bool allowSameBufferViewSwap = sameBuffer && isViewOpTag && newDbValid;
      // First-level view producers over external inputs (placeholders) legitimately
      // have a NEW DataBuffer every call: the upstream placeholder is fresh, and
      // the view wrapper is minted over that fresh input buffer.  Allow such swaps
      // when the tag proves this write comes from the view-op execution code
      // (view-op-install / view-op-reuse / ff-view-install / view-install).
      // The tag is authoritative — refreshStaleViewWrappersInSegment may have
      // demoted isViewProducer during pre-execution cleanup (e.g., placeholder
      // closed between calls), but the view-op code is about to re-set it.
      const bool allowViewProducerDbSwap = isViewOpTag && newDbValid;
      // Control flow ops (merge, switch, enter, exit, etc.) legitimately
      // produce different output pointers on each execution depending on
      // which branch is active. CF slots are already non-capturable (never
      // included in CUDA/Triton graph capture) and always execute slot-by-slot,
      // so pointer replacement is safe.
      const bool isCfTag = tag != nullptr &&
          (strcmp(tag, "cf-merge") == 0 ||
           strcmp(tag, "cf-merge-carried") == 0 ||
           strcmp(tag, "cf-switch-live") == 0 ||
           strcmp(tag, "cf-switch-dead") == 0 ||
           strcmp(tag, "cf-enter") == 0 ||
           strcmp(tag, "cf-exit") == 0 ||
           strcmp(tag, "cf-loop-cond") == 0 ||
           strcmp(tag, "cf-next-iter") == 0 ||
           // List ops (ADR-0152) are host orchestration over an NDArrayList:
           // every execution mints a fresh dense result whose shape depends on
           // the list's CURRENT contents (read/gather/stack/pick/size), so the
           // slot pointer legitimately changes per execution, exactly like the
           // control-flow publications above.
           strcmp(tag, "list-op-result") == 0);
      // Demand-aware inference outputs intentionally transition between a
      // shape-only placeholder and a materialized array when runtime masks or
      // KV-cache inputs select the fallback attention path. This is safe before
      // the op executes because the placeholder has no device buffer to capture.
      const bool isOptionalOutputTag =
          tag != nullptr && strcmp(tag, "optional-output-placeholder") == 0;
      const bool isFunctionalReplayAliasTag =
          inShapeChangeWarmup_ && tag != nullptr &&
          strcmp(tag, "functional-replay-identity") == 0 && newDbValid;
      // During executeCount_ == 0 warmup on a frozen plan (e.g. second cached shape),
      // phaseShapeInferenceOnly() leaves payload-less metadata-only placeholders
      // (primary == nullptr && special == nullptr). Replacing such a placeholder with
      // the slot's first real storage is identical to executeSlot()'s cache-miss path.
      const bool isShapePrepassPlaceholderSwap =
          executeCount_ == 0 && planLifecycle_.isShapesFrozen() && newDbValid &&
          oldShapeValid && !old->isEmpty() && !old->isView() && old->offset() == 0 &&
          old->dataBuffer() != nullptr && old->dataBuffer()->isValid() &&
          old->dataBuffer()->primary() == nullptr && old->dataBuffer()->special() == nullptr;
      if (!sameView && !allowSameBufferViewSwap && !allowViewProducerDbSwap &&
          !isCfTag && !isOptionalOutputTag && !isFunctionalReplayAliasTag &&
          !isShapePrepassPlaceholderSwap) {
        DSP_THROW(EXECUTE,
                 "LIFECYCLE VIOLATION: NDArray pointer replacement at slot %d (tag=%s) "
                 "during frozen phase (phase=%s execCount=%d). old=%p new=%p "
                 "oldDb=%p newDb=%p",
                 slotIdx, tag, planLifecycle_.displayName(), executeCount_,
                 (void*)old, (void*)value,
                 (void*)(old->dataBuffer()), (void*)(value->dataBuffer()));
      }
      if (!sameView && allowViewProducerDbSwap) {
        DSP_DIAG(MEMORY,
                 "WRITE_SLOT_VIEW_DB_SWAP: slot=%d tag=%s oldDb=%p newDb=%p "
                 "(view-producer wrapper updated for fresh external input)",
                 slotIdx, tag, (void*)(old->dataBuffer()), (void*)(value->dataBuffer()));
      }
      // Wrapper-swap accepted — fall through to normal slot update logic,
      // which will free the old wrapper and install the new one.  The
      // underlying DataBuffer is refcounted, so neither wrapper owns it
      // exclusively.
      DSP_DIAG(MEMORY,
               "WRITE_SLOT_WRAPPER_SWAP: slot=%d tag=%s same DataBuffer %p "
               "(old=%p new=%p execCount=%d)",
               slotIdx, tag, (void*)(old->dataBuffer()),
               (void*)old, (void*)value, executeCount_);
    }
  }

  // Phase assertion: during REPLAYING, output slots that belong to a captured
  // Triton island should only be written by the graph itself (via kernel output).
  // Writing from the host indicates a phase violation (e.g., a slot-by-slot op
  // overwriting a graph-owned buffer). Gated behind DSP_DIAG_ENABLED to avoid
  // O(segments * units) iteration overhead per write in the hot decode loop.
  if (DSP_DIAG_ENABLED(EXECUTE) &&
      planLifecycle_.isReplaying() && executeCount_ > 2 &&
      old != nullptr && value != nullptr && old != value) {
    // Segment ranges are operation-slot ranges. Resolve this output slot to its
    // producing operation before comparing it with a segment or replay unit.
    const int producerStep =
        dsp::findProducingStepForOutputSlot(slots_, numSlots_, slotIdx);
    if (producerStep >= 0) {
      for (const auto& seg : segments_) {
        if (seg.exec.segPhase.isSealed() &&
            producerStep >= seg.def.startSlot && producerStep <= seg.def.endSlot) {
          bool isIslandSlot = false;
          for (const auto& unit : seg.exec.compositeReplaySchedule.units) {
            if (unit.kind == REPLAY_UNIT_TRITON_ISLAND &&
                producerStep >= unit.startSlot && producerStep <= unit.endSlot) {
              isIslandSlot = true;
              break;
            }
          }
          if (isIslandSlot) {
            DSP_DIAG(EXECUTE,
                     "PHASE_VIOLATION: outputSlot=%d producerSlot=%d tag=%s writes to "
                     "a Triton island during REPLAYING phase — graph owns this buffer. "
                     "seg[%d-%d] execCount=%d",
                     slotIdx, producerStep, tag, seg.def.startSlot, seg.def.endSlot,
                     executeCount_);
            REQUIRE_TRUE(false, 0,
                         "DSP phase contract violation: outputSlot=%d producerSlot=%d "
                         "writes to Triton island during REPLAYING phase for seg[%d-%d].",
                         slotIdx, producerStep, seg.def.startSlot, seg.def.endSlot);
          }
          break;
        }
      }
    }
  }

  // Array validity check: catch closed, destroyed, corrupt, or null-GPU arrays
  // at the moment they enter the slot system — not later when a kernel crashes.
  if (value != nullptr && value->hasValidShapeInfo() && !value->isEmpty()) {
    ArrayInvalidReason reason = validateArrayForExecution(value);
    if (reason != ArrayInvalidReason::VALID) {
      DataBuffer* db = value->dataBuffer();
      DSP_THROW(MEMORY,
               "ARRAY_INVALID in writeOutputSlot: slot=%d tag=%s reason=%s "
               "DataBuffer=%p exec=%d phase=%s — "
               "invalid array being installed into slot system",
               slotIdx, tag, arrayInvalidReasonName(reason),
               (void*)db, executeCount_, planLifecycle_.displayName());
    }
  }

  const bool isOptionalOutputPlaceholder =
      tag != nullptr && strcmp(tag, "optional-output-placeholder") == 0;
  // Direct identity/control-flow/in-place publication can hand the plan the
  // caller's exact external wrapper. A new wrapper does not imply ownership:
  // only arrays allocated/materialized by this plan may enter planOwnedArrays_.
  const bool isBorrowedExternal = value != nullptr && isBorrowedExternalWrapper(value);
  // View wrappers minted by the plan are owned even when their backing buffer
  // is a protected weight. The wrapper itself must be retired; only the exact
  // caller-provided external wrapper is borrowed.
  const bool isPlanCreatedViewWrapper =
      value != nullptr && !isBorrowedExternal && value->isView();
  const bool hasProtectedBacking =
      value != nullptr && value->dataBuffer() != nullptr &&
      protectedWeightBuffers_.count(value->dataBuffer()) != 0;
  if (value != nullptr && value != old && !isBorrowedExternal &&
      planOwnedArrays_.count(value) == 0 &&
      (value->dataBuffer() != nullptr || isOptionalOutputPlaceholder) &&
      (value->dataBuffer() == nullptr || !hasProtectedBacking ||
       isPlanCreatedViewWrapper)) {
    planOwnedArrays_.insert(value);
  }

  DSP_DIAG(MEMORY, "WRITE_SLOT: slot=%d tag=%s phase=%s execCount=%d plan=%p value=%p",
           slotIdx, tag, planLifecycle_.displayName(), executeCount_,
           (void*)this, (void*)value);

  // Capture old buffer address BEFORE any deletion — specialBuffer() calls
  // shapeInfo() internally (via sizeOfT→dataType), so calling DSP_BUF_SAFE
  // after delete is use-after-free on the destroyed NDArray's _shapeInfo.
  //
  // MUST be a raw special() peek behind an isValid() gate, NOT
  // dspBufferSafe→NDArray::specialBuffer(): specialBuffer() SELF-HEALS a
  // device-null buffer by calling allocateSpecial(). When this plan came from
  // the shape-keyed plan cache and the previous borrower's test closed its
  // inputs, `old` is a stale view over a closed/freed DataBuffer — the
  // self-heal then runs allocateSpecial on the dead object and reads its
  // freed _workspace field (Workspace::allocateBytes SIGSEGV with poisoned
  // `this`; MALLOC_PERTURB_ shows ws=0xaaaa...). Same isValid() contract as
  // the delete-guard below: closed, destroyed, and reused-garbage buffers
  // all fail the magic check and are never touched.
  uint64_t oldBufAddr = 0;
  if (old != nullptr) {
    auto* oldDbPeek = old->dataBuffer();
    if (oldDbPeek != nullptr && oldDbPeek->isValid()) {
      oldBufAddr = reinterpret_cast<uint64_t>(oldDbPeek->special());
    }
  }

  // Free the OLD plan-owned array when it's being replaced, unless its
  // DataBuffer is a protected weight or shared with another slot.
  if (old != nullptr && old != value) {
    bool isPlanOwned = planOwnedArrays_.count(old) > 0;
    if (isPlanOwned) {
      auto* oldDb = old->dataBuffer();
      bool isProtected = oldDb != nullptr && protectedWeightBuffers_.count(oldDb) > 0;
      if (!isProtected) {
        // Check that no OTHER slot still references this exact NDArray pointer.
        // View ops can share the same NDArray across slots.
        bool referencedElsewhere = false;
        for (int i = 0; i < totalOutputSlots_; i++) {
          if (i != slotIdx && outputSlots_[i] == old) {
            referencedElsewhere = true;
            break;
          }
        }
        if (!referencedElsewhere) {
          planOwnedArrays_.erase(old);
          outputSlots_[slotIdx] = nullptr;  // Null slot BEFORE delete to prevent dangling pointer window
          // Guard: if the DataBuffer was closed from the Java side (e.g. a placeholder closed
          // between DSP calls), the C++ DataBuffer object still exists (JavaCPP doesn't immediately
          // free it) but its memory has been released. Deleting a view NDArray that references
          // a closed DataBuffer would access freed memory → heap corruption → DataType::UNKNOWN.
          //
          // A slot that VIEWS an external input can also have its DataBuffer C++ object fully
          // DESTROYED (magic → MAGIC_DESTROYED) by JavaCPP GC after the test closes + re-supplies
          // that input — not merely closed. isClosed() alone reads the `closed` field out of the
          // freed object (garbage) and lets us go on to read special()/deviceId() (the ~DataBuffer
          // poison) → pin/free a bogus address (CUDA err700), then delete the NDArray whose
          // ~NDArray poison is later reused by a cached op-context as a Workspace `this` →
          // Workspace::allocateBytes SIGSEGV. isValid() (magic == MAGIC_NUMBER && !closed) rejects
          // closed, destroyed, AND reused-garbage buffers in one check, so treat any non-valid
          // DataBuffer as unsafe-to-touch: skip the pin/deviceId reads AND the delete (leaking the
          // small view NDArray), exactly as the closed-db path already does.
          bool oldDbUnsafe = (oldDb != nullptr && !oldDb->isValid());
          if (!oldDbUnsafe) {
            // Defer deletion until after the full execute() step completes.
            // Deleting inline while plan execution is still iterating slots can
            // corrupt heap metadata: the allocator's free-list update overwrites
            // adjacent allocations (seen as Workspace::allocateBytes SIGSEGV with
            // a garbage `this` pointer full of ASCII string data).
            // flushDeferredSlotDeletes() is called at every platformEndExecution
            // site in execute(), by which point slot iteration is finished and the
            // heap is in a consistent state.
            //
            // Graph-baked address protection: if any segment is SEALED (has a live
            // captured CUDA graph with this slot's GPU address baked in), pin that
            // address in CudaMemoryPool to prevent pool reuse. The pool would
            // otherwise re-hand this address to a subsequent allocation (e.g., a
            // ref-SD weight during testBufferAliasVaryingInput), and the CUDA graph
            // replay would then read the wrong memory → CUDA err700 (illegal access).
            // The pin is released by platformCleanupSegmentForRebuild /
            // platformFreePlanResources / releaseGpuIntermediates when the graph is
            // destroyed — at which point the deferred cudaFreeAsync is issued.
            // Only pin if the NDArray owns its GPU buffer (~NDArray calls deleteSpecial
            // only when !isView). Pinning a view's pointer would cause a spurious
            // cudaFreeAsync when we unpin — the view never issued a cudaFreeAsync via
            // CudaMemoryPool::free() in the first place.
            void* oldSpecial = (oldDb != nullptr && !old->isView() && oldDb->special() != nullptr)
                                ? oldDb->special() : nullptr;
            // Find the sealed segment that covers this slot — only that segment's
            // CUDA graph has this address baked in. segStartSlot=-1 means none found.
            int sealedSegStart = -1;
            if (oldSpecial != nullptr) {
              for (const auto& seg : segments_) {
                const int producerOp = dsp::findSegmentOutputProducer(
                    slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
                    totalOutputSlots_, slotIdx);
                if (seg.exec.segPhase.isSealed() && producerOp >= 0) {
                  sealedSegStart = seg.def.startSlot;
                  break;
                }
              }
            }
            if (sealedSegStart >= 0 && oldSpecial != nullptr) {
              int dbDev = oldDb->deviceId();
              platformPinGraphBakedAddress(oldSpecial, dbDev);
              graphPinnedAddrs_.push_back({oldSpecial, dbDev, sealedSegStart, /*externalOwned=*/false});  // overwritten non-view intermediate
              DSP_DIAG(MEMORY, "WRITE_SLOT_FREE_DEFERRED: slot=%d pinned graph-baked addr=%p dev=%d seg[start=%d] old=%p (db=%p)",
                       slotIdx, oldSpecial, dbDev, sealedSegStart, (void*)old, (void*)oldDb);
            } else {
              DSP_DIAG(MEMORY, "WRITE_SLOT_FREE_DEFERRED: slot=%d deferred delete of old=%p (db=%p)",
                       slotIdx, (void*)old, (void*)oldDb);
            }
            deferredSlotDeletes_.push_back(old);
          } else {
            DSP_DIAG(MEMORY,
                     "WRITE_SLOT_SKIP_FREE_UNSAFE: slot=%d old array %p has invalid (closed or "
                     "GC-destroyed) db=%p — skipping delete to avoid use-after-free (view of freed input)",
                     slotIdx, (void*)old, (void*)oldDb);
          }
          old = nullptr;  // Prevent any further access to freed memory
        }
      } else {
        DSP_DIAG(MEMORY, "WRITE_SLOT_SKIP_FREE: slot=%d old array %p has protected weight db=%p — not freed",
                 slotIdx, (void*)old, (void*)oldDb);
      }
    } else {
      // NOT plan-owned but being replaced — this is a potential leak. The old
      // wrapper may be a caller's array that is already deleted, so it is only
      // reported by address.
      DSP_DIAG(MEMORY, "WRITE_SLOT_LEAK: slot=%d tag=%s old=%p NOT plan-owned planOwned=%d",
               slotIdx, tag, (void*)old, (int)planOwnedArrays_.size());
    }
  }

  // Structured trace: record every slot write with buffer identity.
  // When the buffer address changes (replacement), emit BUFFER_REPLACED so
  // post-mortem analysis can distinguish genuine replacements from same-buffer
  // re-writes (e.g. in-place ops that reuse the same allocation).
  // Uses pre-captured oldBufAddr — old NDArray may have been queued for deferred deletion above.
  // Short-circuit when trace_ is null (the common case in production) to avoid
  // computing newAddr and the two DSP_BUF_SAFE() calls on every write.
  if (trace_ != nullptr) {
    // Same raw, isValid()-gated special() peek as oldBufAddr: the trace must
    // compare like with like, and must never route through
    // NDArray::specialBuffer(), whose device sync would migrate (or, for a
    // frozen buffer, reject migrating) a slot that lives on another device's
    // segment while the caller's device is current.
    uint64_t newAddr = 0;
    if (value != nullptr) {
      auto* newDbPeek = value->dataBuffer();
      if (newDbPeek != nullptr && newDbPeek->isValid()) {
        newAddr = reinterpret_cast<uint64_t>(newDbPeek->special());
      }
    }
    if (oldBufAddr != 0 && oldBufAddr != newAddr) {
      // Buffer REPLACED — record both old and new addresses.
      trace_->recordBufferReplaced(-1, slotIdx,
                                   static_cast<uint32_t>(executeCount_),
                                   oldBufAddr, newAddr);
    } else {
      DSP_TRACE_SLOT_WRITTEN(trace_, -1, slotIdx,
                             static_cast<uint32_t>(executeCount_), newAddr);
    }
  }

  if (value == nullptr && slotOwnership_ != nullptr) {
    resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, slotIdx);
  }
  outputSlots_[slotIdx] = value;
}

// ═══════════════════════════════════════════════════════════════════════════════
// clearOutputSlot — the ONLY way to null an output slot
//
// Self-contained: inspects the array currently at slotIdx and decides how to
// clean it up (deferred delete, ownership removal, etc.) based on its state.
// The caller just names the slot and the reason — no external boolean flags.
// ═══════════════════════════════════════════════════════════════════════════════
void NativeDynamicShapePlan::clearOutputSlot(int slotIdx, const char* tag, bool deferDelete) {
  if (slotIdx < 0 || slotIdx >= totalOutputSlots_) return;

  NDArray* old = outputSlots_[slotIdx];
  if (old == nullptr) {
    if (slotOwnership_ != nullptr) {
      resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, slotIdx);
    }
    return;
  }

  // Inspect the array's current state for the diagnostic record
  DataBuffer* db = old->dataBuffer();
  bool dbNull = (db == nullptr);
  bool dbClosed = (!dbNull && db->isClosed());
  bool dbInvalid = (!dbNull && !db->isValid());
  bool isPlanOwned = planOwnedArrays_.count(old) > 0;
  bool hasValidShape = (old->shapeInfo() != nullptr && old->hasValidShapeInfo());

  DSP_DIAG(MEMORY, "CLEAR_SLOT: slot=%d tag=%s old=%p "
           "planOwned=%d dbNull=%d dbClosed=%d dbInvalid=%d hasValidShape=%d "
           "deferDelete=%d phase=%s exec=%d",
           slotIdx, tag, (void*)old,
           (int)isPlanOwned, (int)dbNull, (int)dbClosed, (int)dbInvalid,
           (int)hasValidShape, (int)deferDelete,
           planLifecycle_.displayName(), executeCount_);

  if (isPlanOwned) {
    planOwnedArrays_.erase(old);
    // Only defer-delete if the DataBuffer is still live — deleting an array
    // whose DataBuffer was closed or GC-destroyed from Java causes use-after-free.
    // isValid() checks both the magic number (MAGIC_NUMBER, not MAGIC_DESTROYED)
    // AND the closed flag in one call, covering the case where a DataBuffer has
    // been fully freed (magic overwritten) but `closed` reads as false from the
    // freed memory (UB/garbage). Prior guard checked only !dbClosed && !dbNull,
    // missing the MAGIC_DESTROYED-but-closed-reads-false path that produced
    // Workspace::allocateBytes SIGSEGV with this=0xDEADBEEFCAFEBABE.
    if (deferDelete && !dbNull && db->isValid()) {
      deferredSlotDeletes_.push_back(old);
    }
  }

  if (slotOwnership_ != nullptr) {
    resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, slotIdx);
  }

  outputSlots_[slotIdx] = nullptr;
}

// ═══════════════════════════════════════════════════════════════════════════════
// resizeDynamicOutputSlotForBackend — backend-facing counterpart of the native
// slot-by-slot path's DYNAMIC_OUTPUT_REWIDEN handling (see step 3 in
// NativeDynamicShapePlan_slotexec.cpp). A compiled-lane backend whose
// GraphBackendPlanningPolicy sets supportsDataDependentExtents (ADR-0144, e.g.
// OpenVinoGraphBackend lowering where_np/NonZero) calls this through the
// GraphBackend::DynamicOutputResizer callback after it has determined the real
// output extent, so it can report the shape without ever new/delete-ing an
// outputSlots_ entry itself — only clearOutputSlot/writeOutputSlot do that
// safely (plan ownership + deferred delete bookkeeping).
//
// Same two-path contract as the native path: reuse the existing DataBuffer
// in place (zero-copy logical-shape narrow/widen) when it already has the
// capacity for the newly reported extent, otherwise retire it and allocate
// fresh. newShapeInfo must be a complete ShapeInfo (dtype + order + rank +
// dims), not a bare descriptor.
// ═══════════════════════════════════════════════════════════════════════════════
namespace {
struct StashedDdeSlotRegistry {
  std::mutex mutex;
  std::unordered_map<const NativeDynamicShapePlan*, std::unordered_map<int, NDArray*>> byPlan;
};

StashedDdeSlotRegistry& stashedDdeSlots() {
  static auto* reg = new StashedDdeSlotRegistry();
  return *reg;
}

NDArray* stashDdeGrownArray(const NativeDynamicShapePlan* plan, int slotIdx, NDArray* arr) {
  auto& reg = stashedDdeSlots();
  std::lock_guard<std::mutex> lock(reg.mutex);
  auto& perSlot = reg.byPlan[plan];
  NDArray* replaced = nullptr;
  auto it = perSlot.find(slotIdx);
  if (it != perSlot.end()) {
    replaced = it->second;
    it->second = arr;
  } else {
    perSlot.emplace(slotIdx, arr);
  }
  return replaced;
}

NDArray* takeStashedDdeGrownArray(const NativeDynamicShapePlan* plan, int slotIdx) {
  auto& reg = stashedDdeSlots();
  std::lock_guard<std::mutex> lock(reg.mutex);
  auto planIt = reg.byPlan.find(plan);
  if (planIt == reg.byPlan.end()) return nullptr;
  auto slotIt = planIt->second.find(slotIdx);
  if (slotIt == planIt->second.end()) return nullptr;
  NDArray* arr = slotIt->second;
  planIt->second.erase(slotIt);
  if (planIt->second.empty()) reg.byPlan.erase(planIt);
  return arr;
}

std::vector<NDArray*> drainStashedDdeGrownArrays(const NativeDynamicShapePlan* plan) {
  std::vector<NDArray*> drained;
  auto& reg = stashedDdeSlots();
  std::lock_guard<std::mutex> lock(reg.mutex);
  auto planIt = reg.byPlan.find(plan);
  if (planIt == reg.byPlan.end()) return drained;
  drained.reserve(planIt->second.size());
  for (const auto& kv : planIt->second) {
    if (kv.second != nullptr) drained.push_back(kv.second);
  }
  reg.byPlan.erase(planIt);
  return drained;
}
}  // namespace

NDArray* NativeDynamicShapePlan::resizeDynamicOutputSlotForBackend(int slotIdx, const LongType* newShapeInfo) {
  if (slotIdx < 0 || slotIdx >= totalOutputSlots_) {
    DSP_THROW(EXECUTE, "resizeDynamicOutputSlotForBackend: index %d out of range [0, %d)",
              slotIdx, totalOutputSlots_);
  }
  if (newShapeInfo == nullptr) {
    DSP_THROW(SHAPE, "resizeDynamicOutputSlotForBackend: slot %d received a null shapeInfo", slotIdx);
  }

  auto dt = ArrayOptions::dataType(newShapeInfo);
  NDArray* cached = outputSlots_[slotIdx];
  const bool newIsEmpty = shape::isEmpty(const_cast<LongType*>(newShapeInfo));

  auto syncProducerCachedShape = [&](NDArray* arr) {
    if (arr == nullptr || slots_ == nullptr) return;
    const LongType* liveShape = ConstantShapeHelper::getInstance().bufferForShapeInfo(arr->shapeInfo())->primary();
    for (int p = 0; p < numSlots_; ++p) {
      NativeSlot& prod = slots_[p];
      if (prod.wiring.outputSlotIndices == nullptr) continue;
      for (int o = 0; o < prod.wiring.numOutputs; ++o) {
        if (prod.wiring.outputSlotIndices[o] == slotIdx) {
          if (o >= static_cast<int>(prod.shapeCache.cachedOutputShapes.size())) {
            prod.shapeCache.cachedOutputShapes.resize(static_cast<size_t>(o + 1), nullptr);
          }
          prod.shapeCache.cachedOutputShapes[static_cast<size_t>(o)] = liveShape;
          if (!prod.slotPhase.shapeCacheValid) prod.slotPhase.markShapeCached();
          return;
        }
      }
    }
  };

  // Zero-copy reuse: the existing buffer already has capacity for the newly
  // reported extent. Mirrors DYNAMIC_OUTPUT_REWIDEN exactly (same guard
  // order: dtype match, valid live buffer, capacity check, non-empty).
  if (cached != nullptr && cached->hasValidShapeInfo() &&
      ArrayOptions::dataType(cached->shapeInfo()) == dt &&
      !newIsEmpty) {
    auto* cachedDb = cached->dataBuffer();
    if (cachedDb != nullptr && cachedDb->isValid() && !cachedDb->isClosed()) {
      const size_t requiredBytes =
          static_cast<size_t>(shape::length(newShapeInfo)) * DataTypeUtils::sizeOf(dt);
      if (requiredBytes <= cachedDb->getLenInBytes()) {
        DSP_DIAG_SLOT(SHAPE, slotIdx,
            "OV_DYNAMIC_OUTPUT_REWIDEN: slot %d restored from %lld to %lld elements (execCount=%d)",
            slotIdx, static_cast<long long>(cached->lengthOf()),
            static_cast<long long>(shape::length(newShapeInfo)), executeCount_);
        cached->setShapeInfo(const_cast<LongType*>(newShapeInfo));
        syncProducerCachedShape(cached);
        return cached;
      }
    }
  }

  // Empty-result shrink: preserve the plan-owned grown NDArray (and its device
  // allocation identity) in a plan-local stash while installing a genuine
  // ARRAY_EMPTY array in outputSlots_[slotIdx]. On the next grow back to
  // non-empty bounds, restoring the stashed NDArray keeps the exact same
  // DataBuffer* and special() device token so Vulkan DDE replay handles reuse
  // without re-recording every invocation.
  if (newIsEmpty && cached != nullptr && cached->hasValidShapeInfo() &&
      !cached->isEmpty() && !cached->isView() && cached->offset() == 0 &&
      ArrayOptions::dataType(cached->shapeInfo()) == dt &&
      planOwnedArrays_.count(cached) > 0) {
    auto* cachedDb = cached->dataBuffer();
    if (cachedDb != nullptr && cachedDb->isValid() && !cachedDb->isClosed() &&
        cachedDb->getLenInBytes() > 0 &&
        protectedWeightBuffers_.count(cachedDb) == 0) {
      planOwnedArrays_.erase(cached);
      if (slotOwnership_ != nullptr) {
        resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, slotIdx);
      }
      outputSlots_[slotIdx] = nullptr;
      if (NDArray* prevStashed = stashDdeGrownArray(this, slotIdx, cached)) {
        auto* prevDb = prevStashed->dataBuffer();
        if (prevDb != nullptr && prevDb->isValid()) {
          deferredSlotDeletes_.push_back(prevStashed);
        }
      }
      NDArray* emptyFresh = new NDArray(const_cast<LongType*>(newShapeInfo), true);
      writeOutputSlot(slotIdx, emptyFresh, "ov-dynamic-output-empty");
      syncProducerCachedShape(emptyFresh);
      DSP_DIAG_SLOT(SHAPE, slotIdx,
          "OV_DYNAMIC_OUTPUT_EMPTY_STASH: slot %d stashed grown buffer (%zu bytes) across empty shrink (execCount=%d)",
          slotIdx, static_cast<size_t>(cachedDb->getLenInBytes()), executeCount_);
      return emptyFresh;
    }
  }

  // Re-growing from an empty slot: restore the stashed grown NDArray zero-copy
  // if its dtype and capacity still cover newShapeInfo.
  if (!newIsEmpty) {
    if (NDArray* stashed = takeStashedDdeGrownArray(this, slotIdx)) {
      auto* stashedDb = stashed->hasValidShapeInfo() ? stashed->dataBuffer() : nullptr;
      const size_t requiredBytes =
          static_cast<size_t>(shape::length(newShapeInfo)) * DataTypeUtils::sizeOf(dt);
      if (stashedDb != nullptr && stashedDb->isValid() && !stashedDb->isClosed() &&
          ArrayOptions::dataType(stashed->shapeInfo()) == dt &&
          requiredBytes <= stashedDb->getLenInBytes()) {
        clearOutputSlot(slotIdx, "ov-dynamic-output-restore-grown", /*deferDelete=*/true);
        stashed->setShapeInfo(const_cast<LongType*>(newShapeInfo));
        writeOutputSlot(slotIdx, stashed, "ov-dynamic-output-restore-grown");
        syncProducerCachedShape(stashed);
        DSP_DIAG_SLOT(SHAPE, slotIdx,
            "OV_DYNAMIC_OUTPUT_RESTORE_GROWN: slot %d restored stashed buffer to %lld elements (execCount=%d)",
            slotIdx, static_cast<long long>(shape::length(newShapeInfo)), executeCount_);
        return stashed;
      }
      if (stashedDb != nullptr && stashedDb->isValid()) {
        deferredSlotDeletes_.push_back(stashed);
      }
    }
  }

  // No reusable buffer with enough capacity (or an empty-result transition,
  // which must come from the full-shapeInfo constructor to preserve
  // ARRAY_EMPTY, exactly like step 3's empty-output branch): retire the old
  // array through clearOutputSlot — the ONLY safe way to null a slot — and
  // allocate fresh through writeOutputSlot — the ONLY safe way to install one.
  clearOutputSlot(slotIdx, "ov-dynamic-output-resize", /*deferDelete=*/true);
  NDArray* fresh = newIsEmpty
                       ? new NDArray(const_cast<LongType*>(newShapeInfo), true)
                       : new NDArray(denseOutputShapeInfo(newShapeInfo), true);
  writeOutputSlot(slotIdx, fresh, "ov-dynamic-output-realloc");
  syncProducerCachedShape(fresh);
  DSP_DIAG_SLOT(SHAPE, slotIdx,
      "OV_DYNAMIC_OUTPUT_REALLOC: slot %d reallocated to %lld elements (execCount=%d)",
      slotIdx, static_cast<long long>(shape::length(newShapeInfo)), executeCount_);
  return fresh;
}

// ═══════════════════════════════════════════════════════════════════════════════
// markViewProducer — set the structural view-producer flag on an operation slot
//
// This is a STRUCTURAL property of the op (permute/reshape always produce
// views). Operation-slot and output-slot indices are separate domains whenever
// an op has multiple outputs.
// ═══════════════════════════════════════════════════════════════════════════════
void NativeDynamicShapePlan::markViewProducer(int producerSlotIdx, const char* tag) {
  if (producerSlotIdx < 0 || producerSlotIdx >= numSlots_) return;
  bool was = slots_[producerSlotIdx].slotPhase.isViewProducer;
  slots_[producerSlotIdx].slotPhase.isViewProducer = true;
  if (!was) {
    DSP_DIAG(LIFECYCLE, "MARK_VIEW_PRODUCER: producerSlot=%d tag=%s phase=%s exec=%d",
             producerSlotIdx, tag, planLifecycle_.displayName(), executeCount_);
  }
}

// ═══════════════════════════════════════════════════════════════════════════════
// demoteViewProducer — clear the producer flag and inspect one output wrapper
//
// producerSlotIdx addresses slots_[]; outputSlotIdx addresses outputSlots_[]. They
// must never be interchanged: multi-output ops make totalOutputSlots_ > numSlots_.
// ═══════════════════════════════════════════════════════════════════════════════
void NativeDynamicShapePlan::demoteViewProducer(
    int producerSlotIdx, int outputSlotIdx, const char* tag, bool forceClear) {
  if (producerSlotIdx < 0 || producerSlotIdx >= numSlots_) return;
  if (outputSlotIdx < 0 || outputSlotIdx >= totalOutputSlots_) return;

  bool wasViewProducer = slots_[producerSlotIdx].slotPhase.isViewProducer;
  slots_[producerSlotIdx].slotPhase.isViewProducer = false;

  NDArray* cached = outputSlots_[outputSlotIdx];

  if (cached == nullptr) {
    if (slotOwnership_ != nullptr) {
      resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, outputSlotIdx);
    }
    DSP_DIAG(LIFECYCLE,
             "DEMOTE_VIEW_PRODUCER: producerSlot=%d outputSlot=%d tag=%s wasView=%d "
             "output=null (flag and ownership cleared) phase=%s exec=%d",
             producerSlotIdx, outputSlotIdx, tag, (int)wasViewProducer,
             planLifecycle_.displayName(), executeCount_);
    return;
  }

  bool hasValidShape = (cached->shapeInfo() != nullptr && cached->hasValidShapeInfo());
  DataBuffer* db = hasValidShape ? cached->dataBuffer() : nullptr;
  bool dbValid = (db != nullptr && db->isValid() && !db->isClosed());

  bool needsClear = forceClear || !hasValidShape || !dbValid;

  DSP_DIAG(LIFECYCLE,
           "DEMOTE_VIEW_PRODUCER: producerSlot=%d outputSlot=%d tag=%s wasView=%d "
           "cached=%p hasValidShape=%d dbValid=%d forceClear=%d needsClear=%d phase=%s exec=%d",
           producerSlotIdx, outputSlotIdx, tag, (int)wasViewProducer,
           (void*)cached, (int)hasValidShape, (int)dbValid, (int)forceClear, (int)needsClear,
           planLifecycle_.displayName(), executeCount_);

  if (needsClear) {
    if (slots_[producerSlotIdx].frozenConstantSlot()) {
      slots_[producerSlotIdx].slotPhase.unseal();
      slots_[producerSlotIdx].frozenOutputPtrs.clear();
      slots_[producerSlotIdx].deadFrozenIntermediate = false;
    }
    clearOutputSlot(outputSlotIdx, tag, /*deferDelete=*/hasValidShape);
  }
}

// ═══════════════════════════════════════════════════════════════════════════════
// materializeViewSlot — replace a view with an independent deep copy
//
// Self-contained: inspects the slot, verifies it holds a valid view, creates
// an independent copy, and swaps ownership. No external conditions needed.
// ═══════════════════════════════════════════════════════════════════════════════
void NativeDynamicShapePlan::materializeViewSlot(int slotIdx, const char* tag) {
  if (slotIdx < 0 || slotIdx >= totalOutputSlots_) return;

  NDArray* viewArr = outputSlots_[slotIdx];
  if (viewArr == nullptr) return;

  DataBuffer* viewDb = viewArr->dataBuffer();
  if (viewDb == nullptr) {
    DSP_DIAG(LIFECYCLE, "MATERIALIZE_VIEW: slot=%d tag=%s SKIP — null DataBuffer",
             slotIdx, tag);
    return;
  }
  if (!viewDb->isValid() || viewDb->isClosed()) {
    DSP_DIAG(LIFECYCLE, "MATERIALIZE_VIEW: slot=%d tag=%s SKIP — DataBuffer invalid/closed "
             "(valid=%d closed=%d)",
             slotIdx, tag, (int)viewDb->isValid(), (int)viewDb->isClosed());
    return;
  }

  // Multi-GPU: a view output produced on a secondary device MUST be materialized ON that
  // device. dup() allocates the copy on the current device and reads the view's (device-N)
  // buffer; running it on the primary device (the current device at output extraction) would
  // copy across the non-peer boundary and silently produce garbage. Use the PRODUCING slot's
  // targetDeviceId — the DataBuffer's deviceId() metadata can be stale (0) when a device-0
  // pre-pass array had its data migrated to a secondary device. Single-GPU: producer <= 0.
  int viewDev = -1;
  int producerStep = -1;
  for (int s = 0; s < numSlots_ && producerStep < 0; s++) {
    for (int o = 0; o < slots_[s].wiring.numOutputs; o++) {
      if (slots_[s].wiring.outputSlotIndices[o] == slotIdx) {
        viewDev = slots_[s].targetDeviceId;
        producerStep = s;
        break;
      }
    }
  }
  // Re-enter the producer's existing device/stream scope for output copying.
  // Clearing stream TLS here would enqueue dup on an unrelated context stream
  // and race the producer's asynchronous capture/replay writes.
  NDArray* dup = nullptr;
  if (viewDev > 0) {
    auto producer = std::find_if(segments_.begin(), segments_.end(), [&](const GraphSegment& seg) {
      return producerStep >= seg.def.startSlot && producerStep <= seg.def.endSlot;
    });
    if (producer == segments_.end() || !platformBindSegmentDevice(*producer))
      THROW_EXCEPTION("requested view materialization cannot bind its producer segment");
    struct RestoreProducerScope {
      NativeDynamicShapePlan* plan;
      ~RestoreProducerScope() { plan->platformRestoreSegmentDevice(); }
    } restoreProducerScope{this};
    dup = viewArr->dup(viewArr->ordering());
  } else {
    dup = viewArr->dup(viewArr->ordering());
  }

  DSP_DIAG(LIFECYCLE, "MATERIALIZE_VIEW: slot=%d tag=%s "
           "oldArr=%p oldDb=%p newArr=%p newDb=%p shape=%s "
           "oldOrder=%c newOrder=%c phase=%s exec=%d",
           slotIdx, tag,
           (void*)viewArr, (void*)viewDb,
           (void*)dup, (void*)dup->dataBuffer(),
           ShapeUtils::shapeAsString(dup).c_str(),
           viewArr->ordering(), dup->ordering(),
           planLifecycle_.displayName(), executeCount_);

  // Swap: remove old, install new
  planOwnedArrays_.erase(viewArr);
  planOwnedArrays_.insert(dup);
  if (slotOwnership_ != nullptr) {
    slotOwnership_[slotIdx].dataBuffer = dup->dataBuffer();
  }
  outputSlots_[slotIdx] = dup;

  // Retire only plan-created wrappers. A requested output may be the caller's
  // exact external view wrapper; materializing it must not transfer ownership
  // or delete the caller's array during teardown.
  const bool borrowedExternal = isBorrowedExternalWrapper(viewArr);
  if (!borrowedExternal) {
    deferredSlotDeletes_.push_back(viewArr);
  }
}

void NativeDynamicShapePlan::setGraphExecutionMode(GraphExecutionMode mode) {
  if (graphExecutionMode_ == mode) return;  // idempotent: no-op if unchanged
  // Mode is set once at plan creation (part of cache key). Phase guard ensures
  // this is never called after the plan has advanced — one flow, no reclassification.
  DSP_REQUIRE_PLAN_PHASE_AT_MOST(PlanPhase::SLOT_BY_SLOT, "setGraphExecutionMode");
  DSP_DIAG(EXECUTE, "setGraphExecutionMode: %d -> %d", static_cast<int>(graphExecutionMode_), static_cast<int>(mode));
  graphExecutionMode_ = mode;
  // Any mode change invalidates preparation state. ModeContract and the
  // resolved backend policy decide whether a new shape pre-pass is required.
  shapePrePassDone_ = false;
  shapePrePassComplete_ = false;
  // Reset cached backends so buildSegments() uses the correct mode.
  graphBackendCandidatesBuilt_ = false;
  graphBackendCandidates_.clear();
  // Enable GPU graph capture for modes that use hardware graph capture.
  // EMULATED_REPLAY and SLOT_BY_SLOT do not use graph capture, so leave
  // gpuGraphCaptureEnabled_ false for those.
  if (ModeContract::forMode(mode).usesGraphCapture) {
    gpuGraphCaptureEnabled_ = true;
  }
  // Clear GPU backend failed-compilation cache so segments that failed with
  // incomplete shapes (e.g., attention with seqK=0 before KV setup)
  // can retry when called again with correct external input shapes.
  clearGpuBackendFailedCache();
}

// List-op execution (ADR-0152). DeclarableListOp's execution API
// (INPUT_LIST/setupResult/setupResultList -- impl/DeclarableListOp.cpp,
// system/op_boilerplate.h's INPUT_LIST macro) requires a real VariableSpace.
// DSP's pooled per-slot Context (contextPool_, built with variableSpace=nullptr
// at plan construction above) never has one: every ordinary op instead reads/
// writes through context.fastpath_in()/fastpath_out()/setOutputArray(), which
// bypass VariableSpace entirely. List ops predate that fastpath convention and
// were never ported to it, so this builds the same minimal VariableSpace+Context
// harness DeclarableListOp::execute(NDArrayList*, vector<NDArray*>&, ...) already
// uses to run a list op outside the graph, reusing context.fastpath_in() (already
// populated by the plan's ordinary, op-agnostic input-wiring step) for every dense
// argument position and listSlots_ (this plan's parallel side-table) for the list
// argument position when this op takes one. Called identically from every
// backend's platformExecuteSlot when slot.isListOp() -- see the declaration in
// NativeDynamicShapePlan.h.
// ADR-0152 list identity. A TensorArray "flow" reaches a list op either
// straight from a list-producing slot (listSlots_ entry) or through
// pass-through slots -- control flow (Enter/Merge/Switch/NextIteration/Exit/
// LoopCond) and identity -- which forward (or, for loop-carried merges, copy)
// only the flow's dense placeholder. The list is the one the pass-through
// chain started from, exactly how InferenceSession resolves a TensorArray
// (TensorArray.getTensorArray walks back through Enter). `visited` breaks the
// Merge <-> NextIteration cycle.
static NDArrayList* resolveFlowList(const NativeSlot* slots, int numSlots, NDArrayList** lists,
                                    int totalOutputSlots, int srcIdx, std::vector<char>& visited) {
  if (lists == nullptr || srcIdx < 0 || srcIdx >= totalOutputSlots) return nullptr;
  if (lists[srcIdx] != nullptr) return lists[srcIdx];
  if (visited[static_cast<size_t>(srcIdx)] != 0) return nullptr;
  visited[static_cast<size_t>(srcIdx)] = 1;
  const int producer = dsp::findProducingStepForOutputSlot(slots, numSlots, srcIdx);
  if (producer < 0) return nullptr;
  const NativeSlot& p = slots[producer];
  if (p.cf.controlFlowType == CF_NONE && !p.isIdentityOp()) return nullptr;
  for (int k = 0; k < p.wiring.numInputs; k++) {
    NDArrayList* list =
        resolveFlowList(slots, numSlots, lists, totalOutputSlots, p.wiring.inputSourceIndices[k], visited);
    if (list != nullptr) return list;
  }
  return nullptr;
}

// Whether any list slot still references `list` (in-place list ops forward
// their input list, so one NDArrayList may back several slots).
static bool isListReferenced(NDArrayList** lists, int numSlots, const NDArrayList* list) {
  if (lists == nullptr || list == nullptr) return false;
  for (int k = 0; k < numSlots; k++) {
    if (lists[k] == list) return true;
  }
  return false;
}

Status NativeDynamicShapePlan::executeListSlot(NativeSlot& slot, Context& context) {
  VariableSpace varSpace;
  const int nodeId = 1;
  std::vector<int> in;
  in.reserve(slot.wiring.numInputs);
  int cnt = -1;
  auto& fastIn = context.fastpath_in();
  for (int i = 0; i < slot.wiring.numInputs; i++) {
    const int srcIdx = slot.wiring.inputSourceIndices[i];
    NDArrayList* listArr =
        (srcIdx >= 0 && srcIdx < totalOutputSlots_) ? listSlots_[srcIdx] : nullptr;
    if (listArr == nullptr && srcIdx >= 0 && srcIdx < totalOutputSlots_) {
      // A flow that reached this op through control flow / identity.
      std::vector<char> visited(static_cast<size_t>(totalOutputSlots_), 0);
      listArr = resolveFlowList(slots_, numSlots_, listSlots_, totalOutputSlots_, srcIdx, visited);
    }
    Variable* var = nullptr;
    if (listArr != nullptr) {
      // Matches the precedent in DeclarableListOp::execute(NDArrayList*, ...)
      // (impl/DeclarableListOp.cpp): Variable::~Variable only ever frees _ndarray,
      // never _list, so this transient Variable can safely wrap a listSlots_-owned
      // NDArrayList without taking ownership of it.
      var = new Variable(nullptr, nullptr, cnt, 0);
      var->setNDArrayList(listArr);
    } else {
      NDArray* denseArr = (i < static_cast<int>(fastIn.size())) ? fastIn[i] : nullptr;
      var = new Variable(denseArr);
      var->markRemovable(false);  // plan-owned (outputSlots_/external), never this Variable's to free
    }
    varSpace.putVariable(cnt, var);
    in.push_back(cnt);
    cnt--;
  }

  Context block(nodeId, &varSpace, false);
  block.fillInputs(in);
  // Same argument contract as every other slot (iArgs/tArgs/bArgs/dArgs/sArgs):
  // list ops read their declared dtype (create_list D_ARG) and boolean flags
  // through the ordinary accessors, so none of them may be dropped here.
  setSlotArguments(block, slot.args, slot.legacy.legacyOpType);

  Status status = slot.ident.op->execute(&block);

  if (status == Status::OK) {
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      if (!varSpace.hasVariable(nodeId, o)) continue;
      Variable* outVar = varSpace.getVariable(nodeId, o);
      if (outVar == nullptr) continue;
      const int outSlotIdx = slot.wiring.outputSlotIndices[o];
      if (outSlotIdx < 0 || outSlotIdx >= totalOutputSlots_) continue;
      if (outVar->hasNDArrayList()) {
        // create_list always allocates a fresh NDArrayList on every call (see
        // create_list.cpp); write_list/scatter_list/etc. may instead return the
        // SAME list they received, mutated in place. Free the previous entry
        // only when it is being replaced, never self-delete.
        // In-place list ops (write/scatter/split/delete) forward their input
        // list, so several slots legitimately share one NDArrayList: the old
        // entry is freed only once no other slot still references it.
        NDArrayList* newList = outVar->getNDArrayList();
        NDArrayList* oldList = listSlots_[outSlotIdx];
        if (oldList != newList) {
          // A list no slot references yet is FRESH (create/clone/unstack/split/
          // scatter without a list): it supersedes the list this root produced
          // last execution, so every slot still aliasing that old list (the
          // forwarded outputs of in-place ops on it) now denotes the new one --
          // otherwise a flow traced through a loop-carried merge could reach the
          // previous execution's list. A forwarded list just takes the slot.
          const bool fresh = !isListReferenced(listSlots_, totalOutputSlots_, newList);
          if (fresh && oldList != nullptr) {
            for (int k = 0; k < totalOutputSlots_; k++) {
              if (listSlots_[k] == oldList) listSlots_[k] = newList;
            }
          }
          listSlots_[outSlotIdx] = newList;
          if (oldList != nullptr && !isListReferenced(listSlots_, totalOutputSlots_, oldList)) {
            delete oldList;
          }
        }
      } else if (outVar->hasNDArray()) {
        // Dense list-op output (read_list/gather_list/stack_list/pick_list/
        // size_list): install into outputSlots_ and this context's own
        // fastpath_out() exactly where the plan's ordinary per-slot output path
        // (unchanged, identical to every other op) already expects to find it.
        NDArray* result = outVar->getNDArray();
        // setupResult()/pushNDArrayToVariableSpace() registers the result as
        // removable (Context.h default), so ~VariableSpace() below would delete
        // the array just published to the slot. Transfer ownership to the plan
        // exactly like DeclarableListOp::execute() does for its ResultSet, and
        // publish through writeOutputSlot() so planOwnedArrays_ owns it and the
        // previous entry is retired through the deferred-delete queue.
        outVar->markRemovable(false);
        // A list op mints a new dense result on every call. While the result keeps
        // the shape, type and order of the array the slot already owns, the value
        // is copied into that array, so the slot's consumers (a captured graph
        // among them) read one address across executions. The fresh result is
        // retired through the deferred-delete queue, drained after the execution's
        // stream completion point, so the copy reading it is never outrun by a free.
        NDArray* held = outputSlots_[outSlotIdx];
        const bool reuseHeld =
            held != nullptr && held != result && !held->isView() && !result->isEmpty() &&
            planOwnedArrays_.count(held) != 0 && held->dataBuffer() != nullptr &&
            held->dataBuffer()->isValid() && held->dataBuffer() != result->dataBuffer() &&
            protectedWeightBuffers_.count(held->dataBuffer()) == 0 &&
            held->dataType() == result->dataType() && held->ordering() == result->ordering() &&
            shape::equalsSoft(held->shapeInfo(), result->shapeInfo());
        if (reuseHeld) {
          held->assign(result);
          deferredSlotDeletes_.push_back(result);
          auto& fastOut = context.fastpath_out();
          if (o < static_cast<int>(fastOut.size())) fastOut[o] = held;
          continue;
        }
        writeOutputSlot(outSlotIdx, result, "list-op-result");
        auto& fastOut = context.fastpath_out();
        if (o < static_cast<int>(fastOut.size())) fastOut[o] = result;
      }
    }

    // setupResultList()/pushNDArrayListToVariableSpace() tracks every new list it
    // creates into this call's local varSpace (default track=true -- Context.h),
    // and ~VariableSpace() deletes everything it tracks. Every list this op
    // created was just promoted into listSlots_ above (the only output index
    // setupResultList ever targets is 0, which the loop above always visits), so
    // without this, varSpace's destructor below frees the exact pointer just
    // stored in listSlots_, leaving every later consumer of this slot (same
    // execution's downstream steps, and every subsequent plan execution) reading
    // a dangling NDArrayList* -- the double-free/use-after-free root of the
    // gather_list "list is empty" + heap-corruption-on-REQUIRE_TRUE-failure crash.
    varSpace.releaseTrackedLists();
  }
  return status;
}

namespace {
std::atomic<uint64_t> g_deviceManagedExternalEpoch{1};
}  // namespace

NativeDynamicShapePlan::~NativeDynamicShapePlan() {
  g_deviceManagedExternalEpoch.fetch_add(1, std::memory_order_release);
  clearSealedFrozenConstantBuffers(this);
  // Double-destruction canary: a second entry means an owner deleted an
  // already-torn-down plan (glibc "double free or corruption (out)" source).
  if (destructed_) {
    DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: CANARY double-destruction on plan=%p", (void*)this);
  }
  destructed_ = true;
  DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: START plan=%p numSlots=%d totalOutputSlots=%d planOwned=%zu",
           this, numSlots_, totalOutputSlots_, planOwnedArrays_.size());
  // Permanent dtor phase brackets as DSP_DIAG MEMORY events (level-gated like
  // all diagnostics; full level streams them to the run's captured stdout).
#define DSP_DTOR_PHASE(label) \
  do { DSP_DIAG(MEMORY, "DTOR: %s plan=%p", label, (void*)this); } while (0)
  DSP_DTOR_PHASE("START");
  // BUF_FP_RING: final fingerprint dump for this plan (covers execs since the
  // last releaseGpuIntermediates dump). Same completion-boundary reasoning as
  // there: the caller's output readback host-synced the recording stream.
  if (fpRingEnabled_) {
    fpRingDrained_ = false;
    drainFingerprintRingPublic();
  }
  const bool hadFrozenRefsOnEntry =
      planLifecycle_.isInFrozenOrReplayState() ||
      hasTrackedPlanFrozenRefs(frozenProtectedRefBuffers_, frozenOutputRefBuffers_);

  // ── Phase 1: Free GPU resources FIRST ─────────────────────────────────
  // Platform GPU resources (replay handles, JIT kernels, cuBLAS workspace,
  // batch-zero) may hold direct references into outputSlots_. Clean them
  // BEFORE freeing slot arrays to avoid dangling pointer access during teardown.
  DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: freeing platform GPU resources");
  DSP_DTOR_PHASE("PHASE-GPU-RESOURCES-BEGIN");
  platformFreePlanResources();
  DSP_DTOR_PHASE("PHASE-GPU-RESOURCES-DONE");

  // Release KV scatter config (clears entry list, nulls position pointer).
  // kvPositionDevice_ is NOT freed here — it's owned by the Java caller.
  releaseKvScatterResources();
  DSP_DTOR_PHASE("PHASE-KV-SCATTER-DONE");

  // Remove frozen reference counts before deleting or nulling slot arrays.
  // Frozen sealing adds one output-slot ref per non-null slot, so release exactly
  // the recorded list; do not dedupe shared DataBuffers.
  releasePlanFrozenRefsForTeardown(this, "~NativeDynamicShapePlan", hadFrozenRefsOnEntry,
                                   frozenProtectedRefBuffers_, frozenOutputRefBuffers_);

  // Free symbolic shape range profiles from all segments
  for (auto& seg : segments_) {
    if (seg.exec.symbolicRangeData != nullptr) {
      freeSegmentShapeProfile(static_cast<SegmentShapeProfile*>(seg.exec.symbolicRangeData));
      seg.exec.symbolicRangeData = nullptr;
    }
  }

  // ── Phase 2: Free slot data ───────────────────────────────────────────
  // Free slots metadata (nulled after free: insurance against any second
  // destruction path re-entering these delete[]s)
  DSP_DTOR_PHASE("PHASE-SLOTS-BEGIN");
  if (slots_) {
    delete[] slots_;
    slots_ = nullptr;
  }
  DSP_DTOR_PHASE("PHASE-SLOTS-DONE");

  // Free release schedule
  DSP_DTOR_PHASE("PHASE-RELEASE-AT-STEP-BEGIN");
  if (releaseAtStep_) {
    for (int i = 0; i < numSlots_; i++) {
      delete[] releaseAtStep_[i];
      releaseAtStep_[i] = nullptr;
    }
    delete[] releaseAtStep_;
    releaseAtStep_ = nullptr;
  }
  delete[] releaseAtStepCounts_;
  releaseAtStepCounts_ = nullptr;
  DSP_DTOR_PHASE("PHASE-RELEASE-AT-STEP-DONE");

  // Free slot liveness data
  delete slotLiveness_;
  slotLiveness_ = nullptr;

  // Free requested output mapping
  delete[] requestedOutputSlotIndices_;
  requestedOutputSlotIndices_ = nullptr;

  // Gather every plan-owned wrapper before touching any DataBuffer.  Distinct
  // NDArray wrappers can share one DataBuffer, so deletion must be ordered:
  // views/borrowers first, owning wrappers last.  Calling deleteBuffers() on
  // each slot is incorrect because it closes the shared allocation even when
  // the NDArray itself is a view.
  std::unordered_set<NDArray*> gathered;
  std::vector<NDArray*> ownedArrays;
  auto gatherOwned = [&](NDArray* arr) {
    if (arr != nullptr && gathered.insert(arr).second) ownedArrays.push_back(arr);
  };

  // Free slot arrays. Only delete arrays that the plan created (in
  // planOwnedArrays_). Arrays from external inputs or model variables are NOT
  // plan-owned and must survive.
  DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: freeing outputSlots_ (%d slots, %zu plan-owned)",
           totalOutputSlots_, planOwnedArrays_.size());
  DSP_DTOR_PHASE("PHASE-OUTSLOTS-BEGIN");
  // Corruption tripwire (permanent DSP_DIAG): if glibc later aborts AT this plan's
  // PHASE-OUTSLOTS-ARRAY-DELETE with 'corruption (out)', the size field AFTER this
  // array was already smashed BEFORE the dtor ran — the corruptor is whatever was
  // allocated adjacent to it (another plan's allocations included). Emit the array
  // bounds while the pointer is still valid so cross-plan adjacency can be computed
  // by address arithmetic from two plans' DTOR_OUTSLOTS_BOUNDS rows.
  DSP_DIAG(MEMORY, "DTOR_OUTSLOTS_BOUNDS: plan=%p array=%p bytes=%zu ptrs=%d",
           (void*)this, (void*)outputSlots_,
           (size_t)totalOutputSlots_ * sizeof(NDArray*), (int)totalOutputSlots_);
  int skippedExternal = 0;
  if (outputSlots_) {
    for (int i = 0; i < totalOutputSlots_; i++) {
      if (outputSlots_[i] == nullptr) continue;
      if (planOwnedArrays_.count(outputSlots_[i]) > 0) {
        gatherOwned(outputSlots_[i]);
      } else {
        skippedExternal++;
      }
      outputSlots_[i] = nullptr;
    }
    DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: about to delete[] outputSlots_ array (%p)", (void*)outputSlots_);
  DSP_DIAG(MEMORY, "DTOR: PHASE-OUTSLOTS-ARRAY-DELETE plan=%p", (void*)this);
    // REDZONE GUARD: check both redzones before freeing. If either was clobbered,
    // report the offending bytes and free the raw block WITHOUT touching the
    // corrupted-neighbor state — the guard has already captured the evidence.
    if (outputSlotsRedzoneRaw_ != nullptr) {
      constexpr size_t kRedzone = 64;
      constexpr uint8_t kMagic = 0xA5;
      const uint8_t* front = outputSlotsRedzoneRaw_;
      const uint8_t* back = outputSlotsRedzoneRaw_ + kRedzone + outputSlotsRedzoneBytes_;
      int frontBad = 0, backBad = 0;
      for (size_t i = 0; i < kRedzone; i++) {
        if (front[i] != kMagic) frontBad++;
        if (back[i] != kMagic) backBad++;
      }
      if (frontBad != 0 || backBad != 0) {
        DSP_DIAG(MEMORY,
                 "REDZONE_VIOLATION: plan=%p array=%p frontBad=%d backBad=%d "
                 "front[0..7]=%02x %02x %02x %02x %02x %02x %02x %02x "
                 "back[0..7]=%02x %02x %02x %02x %02x %02x %02x %02x lastOkExec=%d",
                 (void*)this, (void*)outputSlots_, frontBad, backBad,
                 front[0], front[1], front[2], front[3],
                 front[4], front[5], front[6], front[7],
                 back[0], back[1], back[2], back[3],
                 back[4], back[5], back[6], back[7],
                 outputSlotsRedzoneLastOkExec_);
      } else {
        DSP_DIAG(MEMORY, "REDZONE_OK: plan=%p array=%p exec=%d",
                 (void*)this, (void*)outputSlots_, executeCount_);
      }
      delete[] outputSlotsRedzoneRaw_;
      outputSlotsRedzoneRaw_ = nullptr;
    } else {
      delete[] outputSlots_;
    }
    outputSlots_ = nullptr;
    DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: delete[] outputSlots_ done");
  }
  // List-valued DSP slots (ADR-0152): free every NDArrayList* this plan still
  // owns, then the side-table array itself.
  if (listSlots_ != nullptr) {
    // Slots may share one forwarded NDArrayList: clear every alias of a list
    // before deleting it so each list is freed exactly once.
    for (int i = 0; i < totalOutputSlots_; i++) {
      NDArrayList* list = listSlots_[i];
      if (list == nullptr) continue;
      for (int k = i; k < totalOutputSlots_; k++) {
        if (listSlots_[k] == list) listSlots_[k] = nullptr;
      }
      delete list;
    }
    delete[] listSlots_;
    listSlots_ = nullptr;
  }
  DSP_DTOR_PHASE("PHASE-OUTSLOTS-DONE");

  // Retired owners are deliberately absent from planOwnedArrays_; the deferred
  // queue is their ownership record.  Include it so a buffer retained for a
  // live alias is reclaimed when the plan itself is destroyed. Wrappers that
  // a drain already deleted were removed from BOTH tables at delete time
  // (retireRequestedOutput/drainRetiredRequestedOutputOwners), so gathering
  // here cannot resurrect a freed pointer (double-free guard).
  for (NDArray* arr : planOwnedArrays_) gatherOwned(arr);
  for (NDArray* arr : deferredSlotDeletes_) gatherOwned(arr);
  for (NDArray* arr : drainStashedDdeGrownArrays(this)) gatherOwned(arr);
  for (NDArray* arr : outputDeliveryBuffers_) gatherOwned(arr);
  for (NDArray* arr : retiredRequestedOutputOwners_) {
    if (arr != nullptr && retiredRequestedOutputOwnersSet_.count(arr) != 0) {
      gatherOwned(arr);
    }
  }
  retiredRequestedOutputOwners_.clear();
  retiredRequestedOutputOwnersSet_.clear();
  for (const auto& entry : migrationBuffers_) gatherOwned(entry.second);
  migrationBuffers_.clear();
  frozenMigrationSources_.clear();
  outputDeliveryBuffers_.clear();

  // Classify every live wrapper exactly once before deleting any of them.
  // A two-pass loop over ownedArrays is unsafe: after deleting a view in the
  // first pass, the second pass would call isView() through that freed pointer.
  std::vector<NDArray*> viewArrays;
  std::vector<NDArray*> owningArrays;
  viewArrays.reserve(ownedArrays.size());
  owningArrays.reserve(ownedArrays.size());
  for (NDArray* arr : ownedArrays) {
    // A view by ownership (the raw ARRAY_IS_VIEW bit ~NDArray asks), not by layout.
    if (ArrayOptions::isView(arr->shapeInfo())) {
      viewArrays.push_back(arr);
    } else {
      owningArrays.push_back(arr);
    }
  }

  DSP_DTOR_PHASE("PHASE-OWNED-CLASSIFY");
  // Per-wrapper teardown events (permanent DSP_DIAG): the '(out)'
  // abort fires at PHASE-OUTSLOTS-ARRAY-DELETE with a pointer-sized value in the
  // chunk header BEFORE the array — the stomp happens during one of the wrapper
  // deletes in THIS loop (glibc reports at the next free of the corrupted
  // region, which is exactly delete[] outputSlots_). Emit one event per delete
  // so the last completed event before an abort names the exact wrapper whose
  // destructor corrupts its heap neighbor.
  for (NDArray* arr : viewArrays) {
    DSP_DIAG(MEMORY, "DTOR_DEL: view arr=%p", (void*)arr);
    delete arr;
  }
  for (NDArray* arr : owningArrays) {
    DSP_DIAG(MEMORY, "DTOR_DEL: owner arr=%p db=%p", (void*)arr,
             (void*)(arr->dataBuffer()));
    delete arr;
  }
  DSP_DTOR_PHASE("PHASE-OWNED-DELETE-DONE");
  const int freedOwned =
      static_cast<int>(viewArrays.size() + owningArrays.size());
  planOwnedArrays_.clear();
  deferredSlotDeletes_.clear();
  DSP_DIAG(MEMORY,
           "~NativeDynamicShapePlan: freed %d plan-owned wrappers in view-before-owner order, skipped %d external",
           freedOwned, skippedExternal);
  // outputSlots_ owns the NDArray* array — do NOT delete[] separately

  // Free plan-owned staging buffers on every CUDA device. Secondary-device
  // vectors are distinct from the legacy device-0 raw array; freeing only the
  // active array would leak one device's pool allocations whenever execution
  // alternates between graph islands.
  DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: stagingBuffers=%p numExtInputs=%d secondaryDevices=%zu",
           (void*)placeholderStagingBuffers_, numExternalInputs_, deviceStagingBuffers_.size());
  DSP_DTOR_PHASE("PHASE-STAGING-BEGIN");
  int freedStaging = 0;
  auto freeStagingArray = [&](NDArray** buffers, const char* label) {
    if (buffers == nullptr) return;
    for (int i = 0; i < numExternalInputs_; i++) {
      NDArray* staging = buffers[i];
      if (staging == nullptr) continue;
      DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: %s staging[%d] ptr=%p",
               label, i, (void*)staging);
      // Staging owns its buffer even when it mirrors a view's shapeInfo, whose view
      // flag would make ~NDArray skip the delete. Same order as releaseGpuIntermediates.
      staging->setShapeInfo((sd::LongType*)nullptr);
      delete staging;
      buffers[i] = nullptr;
      freedStaging++;
    }
  };
  freeStagingArray(placeholderStagingBuffers_, "device0");
  if (placeholderStagingBuffers_ != nullptr) delete[] placeholderStagingBuffers_;
  for (auto& entry : deviceStagingBuffers_) {
    auto& buffers = entry.second;
    freeStagingArray(buffers.empty() ? nullptr : buffers.data(), "secondary");
    buffers.clear();
  }
  deviceStagingBuffers_.clear();
  placeholderStagingBuffers_ = nullptr;
  activeStagingBuffers_ = nullptr;
  activeStagingDevice_ = -1;
  DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: freed %d staging buffers", freedStaging);
  DSP_DTOR_PHASE("PHASE-STAGING-DONE");
  DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: staging done, freeing effectiveExternals");
  DSP_DTOR_PHASE("PHASE-EFFECT-EXT-BEGIN");
  delete[] effectiveExternals_;
  effectiveExternals_ = nullptr;
  DSP_DTOR_PHASE("PHASE-EFFECT-EXT-DONE");
  cachedVariableExtIndices_.clear();

  // View producer flags are now stored in slots_[].slotPhase.isViewProducer — no separate array to free.

  // Free context pool
  DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: freeing contextPool (%p, numSlots=%d)", (void*)contextPool_, numSlots_);
  DSP_DTOR_PHASE("PHASE-CTX-POOL-BEGIN");
  if (contextPool_) {
    for (int i = 0; i < numSlots_; i++) {
      delete contextPool_[i];
    }
    delete[] contextPool_;
  }
  DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: contextPool done");
  DSP_DTOR_PHASE("PHASE-CTX-POOL-DONE");

  // The plan generator's device copies: freed in stream order after their last use, or kept
  // (orphaned) until the last graph exec that baked them is destroyed.
  try {
    randomStateRelease(&planRandomState_);
  } catch (const std::exception& e) {
    sd_printf("~NativeDynamicShapePlan: random state release failed plan=%p: %s\n", (void*)this, e.what());
  }

  // Free owned legacy ops (created during deserialization for ops
  // not registered in OpRegistrator, like exp, log, abs, etc.)
  DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: freeing %zu legacy ops", ownedLegacyOps_.size());
  for (auto* legacyOp : ownedLegacyOps_) {
    delete legacyOp;
  }
  DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: legacy ops done");

  // Free untracked output cache
  DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: untrackedCache=%p size=%d",
           (void*)untrackedOutputCache_, untrackedOutputCacheSize_);
  DSP_DTOR_PHASE("PHASE-UNTRACKED-BEGIN");
  if (untrackedOutputCache_) {
    for (int i = 0; i < untrackedOutputCacheSize_; i++) {
      if (untrackedOutputCache_[i] != nullptr) {
        auto* udb = untrackedOutputCache_[i]->dataBuffer();
        // isValid() checks MAGIC_NUMBER + !closed in one call (same fix as outputSlots_
        // and stagingBuffers above — isClosed() alone reads garbage from freed memory).
        bool udbSafe = (udb != nullptr && udb->isValid() && !udb->isClosed());
        DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: untracked[%d]=%p db=%p dbSafe=%d",
                 i, (void*)untrackedOutputCache_[i], (void*)udb, (int)udbSafe);
        if (udbSafe) {
          udb->deleteBuffers();
        }
        untrackedOutputCache_[i]->setShapeInfo((sd::LongType*)nullptr);
        delete untrackedOutputCache_[i];
      }
    }
    delete[] untrackedOutputCache_;
  }
  DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: untracked cache done");
  DSP_DTOR_PHASE("PHASE-UNTRACKED-DONE");

  // ── Deferred workspace free (CUDA only) ───────────────────────────────────
  // The capture workspace is freed HERE — after all plan-owned DataBuffers have
  // been destroyed — so that DataBuffer::deleteSpecial() can use
  // CudaMemoryPool::isInCaptureWorkspace() to skip invalid cudaFreeAsync calls
  // on workspace-interior pointers. Handled in platform-specific destructor code.
  platformFreeCaptureWorkspace();
  DSP_DTOR_PHASE("PHASE-CAPTURE-WS-DONE");

  DSP_DTOR_PHASE("PHASE-CTRLFLOW-BEGIN");
  delete[] loopRegions_;
  loopRegions_ = nullptr;
  delete[] slotIsDead_;
  slotIsDead_ = nullptr;
  DSP_DTOR_PHASE("PHASE-CTRLFLOW-DONE");

  // Free slot buffer ownership metadata
  delete[] slotOwnership_;
  slotOwnership_ = nullptr;

  // Clear protected weight buffer set so stale DataBuffer pointers don't
  // linger. These are external (caller-owned) — we never freed them, but
  // holding stale pointers after plan destruction is a hazard.
  protectedWeightBuffers_.clear();
  frozenProtectedRefBuffers_.clear();
  frozenOutputRefBuffers_.clear();

  // Free Phase 3/4 structures
  if (planDef_ != nullptr) {
    planDef_->release();
    planDef_ = nullptr;
  }
  delete execState_;
  execState_ = nullptr;

  // Free the structured execution trace ring buffer.
  // Do this last so trace recording is valid throughout destruction.
  delete trace_;
  trace_ = nullptr;

  DSP_DTOR_PHASE("PHASE-DONE");
  DSP_DIAG(MEMORY, "~NativeDynamicShapePlan: DONE plan=%p", this);
#undef DSP_DTOR_PHASE

  // Finalize diagnostics AFTER all cleanup so destructor logging is captured
  detachPlanFromPureConstantStore(this);
  DspDiagnostics::getInstance().endPlanExecution();
  DspDiagnostics::getInstance().printPlanReport();
  DspDiagnostics::getInstance().flushJsonReport();
}

// ─── Deserialization from binary plan ─────────────────────────────────────────

static const uint32_t DSP_MAGIC = 0x44535031;  // "DSP1"
static const int32_t DSP_VERSION_MAX = 7;  // Max supported version

/**
 * Helper to read typed values from a byte stream.
 */
class BinaryReader {
 public:
  BinaryReader(const uint8_t* data, LongType size)
      : data_(data), size_(size), pos_(0) {}

  template <typename T>
  T read() {
    if (pos_ + sizeof(T) > static_cast<size_t>(size_)) {
      THROW_EXCEPTION("BinaryReader: read past end of buffer");
    }
    T val;
    std::memcpy(&val, data_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return val;
  }

  template <typename T>
  void readArray(T* dest, int count) {
    size_t bytes = count * sizeof(T);
    if (pos_ + bytes > static_cast<size_t>(size_)) {
      THROW_EXCEPTION("BinaryReader: readArray past end of buffer");
    }
    std::memcpy(dest, data_ + pos_, bytes);
    pos_ += bytes;
  }

  std::string readString() {
    size_t lenPos = pos_;
    int32_t len = read<int32_t>();
    if (len < 0 || pos_ + len > static_cast<size_t>(size_)) {
      DSP_THROW(COMPILE,
                "BinaryReader: invalid string length %d at pos %zu (bufSize=%zu, lenFieldPos=%zu)",
                static_cast<int>(len), pos_, static_cast<size_t>(size_), lenPos);
    }
    std::string s(reinterpret_cast<const char*>(data_ + pos_), len);
    pos_ += len;
    return s;
  }

  size_t remaining() const { return size_ - pos_; }

 private:
  const uint8_t* data_;
  LongType size_;
  size_t pos_;
};

NativeDynamicShapePlan* NativeDynamicShapePlan::fromSerializedPlan(
    const void* data, LongType size, GraphExecutionMode mode) {
  BinaryReader reader(static_cast<const uint8_t*>(data), size);

  // Read header
  uint32_t magic = reader.read<uint32_t>();
  if (magic != DSP_MAGIC) {
    DSP_DIAG(COMPILE, "NativeDynamicShapePlan: invalid magic 0x%08x (expected 0x%08x)", magic, DSP_MAGIC);
    char errbuf[128];
    snprintf(errbuf, sizeof(errbuf),
             "DSP fromSerializedPlan: invalid magic 0x%08x (expected 0x%08x, planSize=%lld)",
             magic, DSP_MAGIC, (long long)size);
    THROW_EXCEPTION(errbuf);
  }

  int32_t version = reader.read<int32_t>();
  if (version < 1 || version > DSP_VERSION_MAX) {
    DSP_DIAG(COMPILE, "NativeDynamicShapePlan: unsupported version %d (expected 1-%d)", version, DSP_VERSION_MAX);
    char errbuf[128];
    snprintf(errbuf, sizeof(errbuf),
             "DSP fromSerializedPlan: unsupported version %d (accepted 1-%d, planSize=%lld)",
             version, DSP_VERSION_MAX, (long long)size);
    THROW_EXCEPTION(errbuf);
  }

  auto* plan = new NativeDynamicShapePlan();
  plan->serializedPlanBytes_.assign(
      static_cast<const uint8_t*>(data),
      static_cast<const uint8_t*>(data) + size);
  plan->numSlots_ = reader.read<int32_t>();
  plan->totalOutputSlots_ = reader.read<int32_t>();
  plan->dirtySlotGenerations_.resize(plan->totalOutputSlots_, 0);
  plan->numExternalInputs_ = reader.read<int32_t>();
  plan->numRequestedOutputs_ = reader.read<int32_t>();

  REQUIRE_TRUE(plan->numSlots_ > 0 && plan->numSlots_ < 100000, 0,
               "NativeDynamicShapePlan::fromSerializedPlan: invalid numSlots %d", plan->numSlots_);
  REQUIRE_TRUE(plan->totalOutputSlots_ >= plan->numSlots_ && plan->totalOutputSlots_ < 500000, 0,
               "NativeDynamicShapePlan::fromSerializedPlan: invalid totalOutputSlots %d (numSlots=%d)",
               plan->totalOutputSlots_, plan->numSlots_);
  REQUIRE_TRUE(plan->numExternalInputs_ >= 0 && plan->numExternalInputs_ < 100000, 0,
               "NativeDynamicShapePlan::fromSerializedPlan: invalid numExternalInputs %d", plan->numExternalInputs_);
  // Native requested outputs must all be produced by a plan slot. External
  // passthrough outputs are resolved before native serialization/execution and
  // therefore must never appear as -1 entries in this array.
  REQUIRE_TRUE(plan->numRequestedOutputs_ >= 0 && plan->numRequestedOutputs_ < 500000, 0,
               "NativeDynamicShapePlan::fromSerializedPlan: invalid numRequestedOutputs %d (totalOutputSlots=%d)",
               plan->numRequestedOutputs_, plan->totalOutputSlots_);

  // Allocate slots
  plan->slots_ = new NativeSlot[plan->numSlots_];

  // Read per-slot data
  for (int s = 0; s < plan->numSlots_; s++) {
    NativeSlot& slot = plan->slots_[s];
    slot.ident.opHash = reader.read<int64_t>();
    slot.ident.opName = reader.readString();
    slot.wiring.numInputs = reader.read<int32_t>();
    slot.wiring.numOutputs = reader.read<int32_t>();

    REQUIRE_TRUE(slot.wiring.numInputs >= 0 && slot.wiring.numInputs < 10000, 0,
                 "NativeDynamicShapePlan::fromSerializedPlan: slot %d has invalid numInputs %d", s, slot.wiring.numInputs);
    REQUIRE_TRUE(slot.wiring.numOutputs >= 0 && slot.wiring.numOutputs < 10000, 0,
                 "NativeDynamicShapePlan::fromSerializedPlan: slot %d has invalid numOutputs %d", s, slot.wiring.numOutputs);

    // Input wiring
    slot.wiring.inputSourceIndices = new int[slot.wiring.numInputs];
    reader.readArray(slot.wiring.inputSourceIndices, slot.wiring.numInputs);

    // Validate each inputSourceIndex is in valid range
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      REQUIRE_TRUE(slot.wiring.inputSourceIndices[i] >= -(plan->numExternalInputs_ + 1) &&
                   slot.wiring.inputSourceIndices[i] < plan->totalOutputSlots_, 0,
                   "NativeDynamicShapePlan::fromSerializedPlan: slot %d inputSourceIndices[%d]=%d out of range [%d, %d)",
                   s, i, slot.wiring.inputSourceIndices[i], -(plan->numExternalInputs_ + 1), plan->totalOutputSlots_);
    }

    slot.wiring.inputSourceTypes = new int8_t[slot.wiring.numInputs];
    reader.readArray(slot.wiring.inputSourceTypes, slot.wiring.numInputs);

    // Output wiring
    slot.wiring.outputSlotIndices = new int[slot.wiring.numOutputs];
    reader.readArray(slot.wiring.outputSlotIndices, slot.wiring.numOutputs);
    // V7: demand mask for logically declared outputs. Older plans materialize every output.
    slot.wiring.optionalOutputMask = new uint8_t[slot.wiring.numOutputs]();
    if (version >= 7) {
      reader.readArray(slot.wiring.optionalOutputMask, slot.wiring.numOutputs);
    }

    // iArgs
    slot.args.numIArgs = reader.read<int32_t>();
    if (slot.args.numIArgs > 0) {
      slot.args.iArgs = new LongType[slot.args.numIArgs];
      reader.readArray(slot.args.iArgs, slot.args.numIArgs);
    }

    // tArgs
    slot.args.numTArgs = reader.read<int32_t>();
    if (slot.args.numTArgs > 0) {
      slot.args.tArgs = new double[slot.args.numTArgs];
      reader.readArray(slot.args.tArgs, slot.args.numTArgs);
    }

    // bArgs
    slot.args.numBArgs = reader.read<int32_t>();
    if (slot.args.numBArgs > 0) {
      slot.args.bArgs = new bool[slot.args.numBArgs];
      reader.readArray(slot.args.bArgs, slot.args.numBArgs);
    }

    // dArgs
    slot.args.numDArgs = reader.read<int32_t>();
    if (slot.args.numDArgs > 0) {
      slot.args.dArgs = new DataType[slot.args.numDArgs];
      // dArgs are serialized as int32
      for (int i = 0; i < slot.args.numDArgs; i++) {
        slot.args.dArgs[i] = static_cast<DataType>(reader.read<int32_t>());
      }
    }

    slot.args.numSArgs = 0;
    if (version >= 5) {
      slot.args.numSArgs = reader.read<int32_t>();
      if (slot.args.numSArgs > 0) {
        slot.args.sArgs = new std::string[slot.args.numSArgs];
        for (int i = 0; i < slot.args.numSArgs; i++) {
          slot.args.sArgs[i] = reader.readString();
        }
      }
    }

    // Flags — read serialized bytes for format compatibility (Java writes placeholders
    // for needsZeroedOutput and isDataDependent; only outputShapeDependsOnInputValues
    // carries a real value). Trait-derived flags come from opTraits_ set below.
    reader.read<uint8_t>();  // needsZeroedOutput placeholder (derived from opTraits_)
    reader.read<uint8_t>();  // isDataDependent placeholder (derived from opTraits_)
    slot.flags.outputShapeDependsOnInputValues = reader.read<uint8_t>() != 0;
    slot.flags.needsIntLongSync = reader.read<uint8_t>() != 0;
    slot.flags.isCustomOp = reader.read<uint8_t>() != 0;
    slot.targetDeviceId = reader.read<int32_t>();

    // V2: legacy op type and opNum for ops not registered as DeclarableOp
    slot.legacy.legacyOpType = 0;
    slot.legacy.legacyOpNum = -1;
    if (version >= 2) {
      slot.legacy.legacyOpType = reader.read<int32_t>();
      slot.legacy.legacyOpNum = reader.read<int32_t>();
    }

    // V3: control flow metadata
    slot.cf.controlFlowType = CF_NONE;
    slot.cf.loopBackTarget = -1;
    slot.cf.loopRegionIndex = -1;
    if (version >= 3) {
      slot.cf.controlFlowType = static_cast<ControlFlowType>(reader.read<uint8_t>());
      slot.cf.loopBackTarget = reader.read<int32_t>();
      slot.cf.loopRegionIndex = reader.read<int32_t>();
    }

    // V6: plan-owned full shape-info buffers declared by zero-input ops.
    if (version >= 6) {
      const int32_t numStaticOutputShapes = reader.read<int32_t>();
      REQUIRE_TRUE(numStaticOutputShapes == 0 ||
                       numStaticOutputShapes == slot.wiring.numOutputs,
                   0,
                   "NativeDynamicShapePlan::fromSerializedPlan: slot %d has %d static output shapes for %d outputs",
                   s, numStaticOutputShapes, slot.wiring.numOutputs);
      slot.shapeCache.staticOutputShapeInfos.resize(numStaticOutputShapes);
      for (int output = 0; output < numStaticOutputShapes; output++) {
        const int32_t shapeInfoLength = reader.read<int32_t>();
        REQUIRE_TRUE(shapeInfoLength >= 4 && shapeInfoLength < 10000, 0,
                     "NativeDynamicShapePlan::fromSerializedPlan: slot %d static output %d has invalid shape-info length %d",
                     s, output, shapeInfoLength);
        auto& shapeInfo = slot.shapeCache.staticOutputShapeInfos[output];
        shapeInfo.resize(shapeInfoLength);
        reader.readArray(shapeInfo.data(), shapeInfoLength);
        const LongType rank = shapeInfo[0];
        REQUIRE_TRUE(rank >= 0 && rank <= 64 &&
                         shape::shapeInfoLength(rank) == shapeInfoLength,
                     0,
                     "NativeDynamicShapePlan::fromSerializedPlan: slot %d static output %d has malformed shape info (rank=%lld length=%d)",
                     s, output, static_cast<long long>(rank), shapeInfoLength);
      }
    }

    // Resolve op. A slot the Java compiler classified as legacy (family + opNum) is the
    // legacy op, so build its wrapper, as NativePlanCompiler does. Its name can also name a
    // registered declarable op with a different contract: reduce_sum reduces everything for
    // an empty runtime axes input where legacy Sum returns its input, and DECLARE_SYN(dot,
    // matmul) shadows legacy reduce3 "dot". Only non-legacy slots resolve by name.
    const bool legacySlot = slot.legacy.legacyOpType != LEGACY_NOT_SET && slot.legacy.legacyOpNum >= 0;
    slot.ident.op = legacySlot ? nullptr : sd::ops::OpRegistrator::getInstance().getOperation(slot.ident.opName);
    if (legacySlot) {
      sd::ops::DeclarableOp* legacyOp = newLegacySlotOp(slot.legacy.legacyOpType, slot.legacy.legacyOpNum);
      if (legacyOp == nullptr) {
        DSP_DIAG(COMPILE, "unknown legacy op type %d for '%s'",
                  slot.legacy.legacyOpType, slot.ident.opName.c_str());
      } else {
        plan->ownedLegacyOps_.push_back(legacyOp);
        slot.ident.op = legacyOp;
        sd_debug("NativeDynamicShapePlan: created legacy op type=%d num=%d for '%s'\n",
                 slot.legacy.legacyOpType, slot.legacy.legacyOpNum, slot.ident.opName.c_str());
      }
    }
    if (!slot.ident.op && slot.cf.controlFlowType != CF_NONE) {
      // Control flow ops dont need a DeclarableOp — dispatched by CF engine
      sd_debug("NativeDynamicShapePlan: CF op '%s' (type=%d) — no DeclarableOp needed\n",
               slot.ident.opName.c_str(), static_cast<int>(slot.cf.controlFlowType));
    } else if (!slot.ident.op) {
      DSP_DIAG(COMPILE, "NativeDynamicShapePlan: op not found for name '%s' (serialized hash: %lld, legacyType: %d, legacyNum: %d)",
                slot.ident.opName.c_str(), slot.ident.opHash, slot.legacy.legacyOpType, slot.legacy.legacyOpNum);
      char errbuf[512];
      snprintf(errbuf, sizeof(errbuf),
               "DSP fromSerializedPlan: op not found for name '%s' (slot %d/%d, "
               "serializedHash=%lld, legacyType=%d, legacyNum=%d). "
               "Ensure the op is compiled with SD_ALL_OPS and registered via CUSTOM_OP_IMPL.",
               slot.ident.opName.c_str(), s, plan->numSlots_,
               (long long)slot.ident.opHash,
               slot.legacy.legacyOpType, slot.legacy.legacyOpNum);
      delete plan;
      THROW_EXCEPTION(errbuf);
    }


    // Internal identity comes from the resolved operation descriptor. opName is
    // retained only for diagnostics and may be an imported synonym.
    slot.ident.opHash = slot.ident.op != nullptr
                            ? slot.ident.op->getOpDescriptor()->getHash()
                            : 0;
    // Copy intrinsic classification from the resolved operation. The descriptor
    // is the single source of truth; opName remains diagnostics-only.
    if (slot.ident.op != nullptr && slot.ident.op->getOpDescriptor() != nullptr) {
      slot.opTraits_ = slot.ident.op->getOpDescriptor()->getTraits64();
    }
    // matmul's descriptor declares FULLY_WRITING unconditionally -- it cannot know beta
    // at descriptor-registration time, only once this slot's args are bound. A slot whose
    // args make it read its output (beta != 0, the KernelSpec row's GEMM contract) is NOT
    // fully-writing: resolve per-slot, from the args, never from the op name.
    if (slot.hasOpTrait(sd::ops::OP_TRAIT_FULLY_WRITING) && dsp::matmulReadsOutputBuffer(slot)) {
      slot.clearOpTrait(sd::ops::OP_TRAIT_FULLY_WRITING);
    }
    // causal_conv1d_with_prefix's only partially-written output is output 2 (prefixOut);
    // outputs 0 (y) and 1 (stateOut) are unconditionally overwritten. When output 2 is
    // elided by the plan's optional-output mask, the slot is fully writing (skips prezero
    // and enables warmup buffer coloring for output 0).
    if (slot.ident.opName == "causal_conv1d_with_prefix" &&
        slot.wiring.optionalOutputMask != nullptr && slot.wiring.numOutputs > 2 &&
        slot.wiring.optionalOutputMask[2] != 0) {
      slot.addOpTrait(sd::ops::OP_TRAIT_FULLY_WRITING);
    }
    // The traits this call carries at its wired arity (a 3-input ternary-elementwise op is not
    // data-dependent / dynamic-output-size, whatever its lower-arity form declares): the one
    // shared rule, OpTraitArity.h.
    slot.opTraits_ = sd::ops::opTraitsAtArity(slot.opTraits_, slot.wiring.numInputs);
    // The T/B arguments were read above: an argument-gated random op keeps
    // OP_TRAIT_STATEFUL only when they draw from the context generator.
    slot.resolveArgumentGatedRandomState();
    // Serialized flags are an optimization hint, not semantic authority. Re-derive
    // runtime-sized output behavior from the resolved descriptor so older cache
    // entries and non-Java producers cannot freeze a stale output extent.
    if (slot.hasDynamicOutputSize()) {
      slot.flags.outputShapeDependsOnInputValues = true;
      slot.markDynamicShape();
    }
    // Serialized Java plans fall back to hasIntLongInputs for ops absent from Java's
    // OpTraits registry (e.g. legacy random ops with scalar INT/LONG parameter tensors).
    // Once the native descriptor is resolved, it is authoritative: clear the stale flag
    // whenever neither the descriptor nor the tensor-controlled forms depend on values.
    if (slot.flags.outputShapeDependsOnInputValues &&
        slot.ident.op != nullptr && slot.ident.op->getOpDescriptor() != nullptr &&
        !slot.hasOpTrait(sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) &&
        !slot.hasDynamicOutputSize()) {
      const bool tensorAxisConcat =
          slot.hasOpTrait(sd::ops::OP_TRAIT_CONCAT) &&
          slot.args.numBArgs > 0 && slot.args.bArgs[0];
      const bool tensorControlledView =
          slot.isViewCapableOp() && slot.isDataDependent() &&
          slot.wiring.numInputs > 1 && slot.args.numIArgs == 0;
      const bool tensorControlledReduction =
          slot.hasOpTrait(sd::ops::OP_TRAIT_REDUCTION) &&
          slot.isDataDependent() && slot.wiring.numInputs > 1;
      if (!tensorAxisConcat && !tensorControlledView && !tensorControlledReduction) {
        slot.flags.outputShapeDependsOnInputValues = false;
      }
    }

    // Structural argument metadata belongs to the resolved operation.
    slot.flags.structuralIArgCount =
        slot.ident.op != nullptr
            ? slot.ident.op->getOpDescriptor()->getNumberOfStructuralIArgs()
            : -1;

    // Resolve argument-driven tile and slice forms at native plan admission.
    // Their intrinsic VALUE_DEPENDENT_SHAPE trait describes tensor controls;
    // with one payload input the shape functions consume only frozen IArgs
    // (slice begin/size or strided_slice masks/begin/end/strides). This form
    // derives its output from shapes and arguments only, not payload values,
    // so it must not pay the value-dependent shape path
    // (host D2H key mixing, shape re-inference, shapeAware gap execution)
    // every replay step. Guarded by TILE/SLICE traits, one tensor input,
    // frozen iArgs, and no runtime-sized output.
    if (slot.flags.outputShapeDependsOnInputValues &&
        (slot.hasOpTrait(sd::ops::OP_TRAIT_TILE) ||
         slot.hasOpTrait(sd::ops::OP_TRAIT_SLICE)) &&
        !slot.hasDynamicOutputSize() &&
        slot.wiring.numInputs == 1 &&
        slot.args.numIArgs > 0) {
      slot.flags.outputShapeDependsOnInputValues = false;
      DSP_DIAG(COMPILE,
               "ARGUMENT_SHAPED_CONTROL: slot %d (%s) width=1 with %d frozen iArgs — "
               "outputShapeDependsOnInputValues=false (argument-driven form)",
               s, slot.ident.opName.c_str(), slot.args.numIArgs);
    }

    // Operation-owned control metadata resolves optional tensor controls and frozen
    // argument precedence (slice/onehot/resize_* and any future op that declares
    // shape-value inputs), including plans produced before this metadata existed.
    // Supersedes the old per-trait special cases (ARGUMENT_SHAPED_SLICE/ONEHOT/
    // OPTIONAL_TENSOR): those required a new hardcoded branch per op; this reads
    // the op's own descriptor instead.
    if (!slot.flags.outputShapeDependsOnInputValues &&
        slot.hasOpTrait(sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) &&
        slot.ident.op != nullptr &&
        slot.ident.op->getOpDescriptor()->declaresShapeValueInputs() &&
        slot.ident.op->getOpDescriptor()->hasShapeValueInputs(slot.wiring.numInputs, slot.args.numIArgs,
                                                              slot.args.bArgs, slot.args.numBArgs)) {
      slot.flags.outputShapeDependsOnInputValues = true;
    }
    if (slot.flags.outputShapeDependsOnInputValues && !slot.hasDynamicOutputSize() &&
        slot.ident.op != nullptr &&
        !slot.ident.op->getOpDescriptor()->hasShapeValueInputs(slot.wiring.numInputs, slot.args.numIArgs,
                                                               slot.args.bArgs, slot.args.numBArgs)) {
      slot.flags.outputShapeDependsOnInputValues = false;
    }

    // Initialize fusion fields (will be set by FusionPass::applyFusions later)
    slot.disableInPlaceFusion();
    slot.fusedChain.clearHead();
    slot.fusedChain.isFusedChainTail = false;
  }

  // ═══════════════════════════════════════════════════════════════════════
  // Structural integrity validation — catch corruption BEFORE execution.
  // These checks are O(slots × max_outputs) and run once at deserialization.
  // ═══════════════════════════════════════════════════════════════════════
  {
    // Track which step produces each output slot (for ordering + uniqueness checks).
    std::vector<int> outputSlotProducer(plan->totalOutputSlots_, -1);
    for (int s = 0; s < plan->numSlots_; s++) {
      auto& slot = plan->slots_[s];
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        int si = slot.wiring.outputSlotIndices[o];
        if (si < 0 || si >= plan->totalOutputSlots_) continue;
        if (outputSlotProducer[si] != -1 && outputSlotProducer[si] != s) {
          DSP_DIAG(COMPILE,
                   "DSP VALIDATION ERROR: output slot %d produced by BOTH step %d (%s) "
                   "and step %d (%s) — duplicate output slot assignment",
                   si, outputSlotProducer[si],
                   plan->slots_[outputSlotProducer[si]].ident.opName.c_str(),
                   s, slot.ident.opName.c_str());
          REQUIRE_TRUE(false, 0,
                       "NativeDynamicShapePlan::fromSerializedPlan: output slot %d assigned "
                       "to multiple steps (%d and %d) — plan wiring is corrupt", si,
                       outputSlotProducer[si], s);
        }
        outputSlotProducer[si] = s;
      }
    }

    // Check for self-references and dependency ordering violations.
    int selfRefCount = 0;
    int forwardRefCount = 0;
    for (int s = 0; s < plan->numSlots_; s++) {
      auto& slot = plan->slots_[s];
      // Collect this step's output slots for self-reference detection
      for (int i = 0; i < slot.wiring.numInputs; i++) {
        int srcIdx = slot.wiring.inputSourceIndices[i];
        if (srcIdx < 0) continue;  // external input — always valid
        if (srcIdx >= plan->totalOutputSlots_) continue;  // range-checked above

        // Self-reference: input reads from a slot produced by THIS step
        bool isSelfRef = false;
        for (int o = 0; o < slot.wiring.numOutputs; o++) {
          if (slot.wiring.outputSlotIndices[o] == srcIdx) {
            isSelfRef = true;
            break;
          }
        }
        if (isSelfRef) {
          selfRefCount++;
          DSP_DIAG(COMPILE,
                   "DSP VALIDATION ERROR: step %d (%s) input[%d] srcIdx=%d is a "
                   "SELF-REFERENCE (reads its own output slot) — plan wiring corrupt",
                   s, slot.ident.opName.c_str(), i, srcIdx);
        }

        // Forward reference: input reads from a slot produced by a LATER step.
        // (Control flow ops with loop-back are exempt — they legitimately read
        // from later steps via NextIteration→Merge cycles.)
        int producerStep = outputSlotProducer[srcIdx];
        if (producerStep > s && slot.cf.controlFlowType == CF_NONE) {
          forwardRefCount++;
          DSP_DIAG(COMPILE,
                   "DSP VALIDATION WARNING: step %d (%s) input[%d] srcIdx=%d is produced "
                   "by LATER step %d (%s) — forward reference (may indicate wiring bug)",
                   s, slot.ident.opName.c_str(), i, srcIdx,
                   producerStep, plan->slots_[producerStep].ident.opName.c_str());
        }
      }
    }

    if (selfRefCount > 0) {
      REQUIRE_TRUE(false, 0,
                   "NativeDynamicShapePlan::fromSerializedPlan: %d self-referencing input(s) "
                   "detected — plan wiring is corrupt. An op cannot read its own output slot "
                   "as input. This typically indicates a bug in the Java DynamicShapePlanCompiler.",
                   selfRefCount);
    }

    if (forwardRefCount > 0) {
      DSP_DIAG(COMPILE,
               "NativeDynamicShapePlan: %d forward reference(s) in non-CF ops — "
               "execution ordering may cause NULL inputs", forwardRefCount);
    }
  }

  // ── Seed isDynamicShape for every slot transitively downstream of a
  // hasDynamicOutputSize() producer — mirrors NativePlanCompiler::compile()'s
  // seeding above the per-slot loop that just closed. Wiring is fully
  // populated for every slot by this point (validated just above via the
  // self-ref/forward-ref checks), so the closure can run safely here. See
  // NativePlanCompiler.cpp's matching block for the full rationale: this is
  // the single other construction path (fromSerializedPlan) that must apply
  // the same seed, since isDynamicShape otherwise only reaches the direct
  // producer and whichever downstream slots the runtime drift detector
  // happens to promote during warmup — silent for a consumer whose own shape
  // is stable across warmup and only changes later. One-way only: this
  // closure seeds isDynamicShape; isDynamicShape never feeds the closure.
  {
    const std::vector<bool> dynOutputSizeTainted =
        dsp::computeDynamicOutputSizeTaintedSlots(plan->slots_, plan->numSlots_,
                                                    plan->totalOutputSlots_);
    for (int s = 0; s < plan->numSlots_; s++) {
      if (dynOutputSizeTainted[s] && plan->slots_[s].markDynamicShape()) {
        DSP_DIAG(SHAPE,
                 "DYN_OUTPUT_SIZE_CLOSURE: slot %d (%s) marked isDynamicShape (static closure)",
                 s, plan->slots_[s].ident.opName.c_str());
      }
    }
    // Same seed as NativePlanCompiler::compile(): slots whose extent follows an
    // external placeholder's value, and their consumers.
    const std::vector<bool> externalShapeControlTainted =
        dsp::computeExternalShapeControlTaintedSlots(plan->slots_, plan->numSlots_,
                                                     plan->totalOutputSlots_);
    for (int s = 0; s < plan->numSlots_; s++) {
      if (externalShapeControlTainted[s] && plan->slots_[s].markDynamicShape()) {
        DSP_DIAG(SHAPE,
                 "EXTERNAL_SHAPE_CONTROL_CLOSURE: slot %d (%s) marked isDynamicShape (static closure)",
                 s, plan->slots_[s].ident.opName.c_str());
      }
    }
  }

  // Read release schedule
  plan->releaseAtStep_ = new int*[plan->numSlots_];
  plan->releaseAtStepCounts_ = new int[plan->numSlots_];
  for (int s = 0; s < plan->numSlots_; s++) {
    int count = reader.read<int32_t>();
    plan->releaseAtStepCounts_[s] = count;
    if (count > 0) {
      plan->releaseAtStep_[s] = new int[count];
      reader.readArray(plan->releaseAtStep_[s], count);
    } else {
      plan->releaseAtStep_[s] = nullptr;
    }
  }

  // V3: Read loop regions
  plan->loopRegions_ = nullptr;
  plan->numLoopRegions_ = 0;
  plan->hasControlFlow_ = false;
  plan->cfLoopBackStep_ = -1;
  if (version >= 3) {
    plan->numLoopRegions_ = reader.read<int32_t>();
    if (plan->numLoopRegions_ > 0) {
      plan->loopRegions_ = new LoopRegion[plan->numLoopRegions_];
      for (int i = 0; i < plan->numLoopRegions_; i++) {
        plan->loopRegions_[i].mergeSlot = reader.read<int32_t>();
        plan->loopRegions_[i].switchSlot = reader.read<int32_t>();
        plan->loopRegions_[i].nextIterSlot = reader.read<int32_t>();
        plan->loopRegions_[i].exitSlot = reader.read<int32_t>();
        plan->loopRegions_[i].bodyStartSlot = reader.read<int32_t>();
        plan->loopRegions_[i].bodyEndSlot = reader.read<int32_t>();
      }
    }
    // Check if any slot has control flow
    for (int s = 0; s < plan->numSlots_; s++) {
      if (plan->slots_[s].cf.controlFlowType != CF_NONE) {
        plan->hasControlFlow_ = true;
        break;
      }
    }
    if (plan->hasControlFlow_) {
      // The plan runs loops by the regions the wiring defines, whatever the serializer sent
      std::vector<LoopRegion> regions;
      std::string loopError;
      const bool loopsRunnable = dspBuildLoopRegions(plan->slots_, plan->numSlots_,
                                                     plan->totalOutputSlots_, &regions, &loopError);
      REQUIRE_TRUE(loopsRunnable, 0, "NativeDynamicShapePlan::fromSerializedPlan: %s", loopError.c_str());
      delete[] plan->loopRegions_;
      plan->numLoopRegions_ = static_cast<int>(regions.size());
      plan->loopRegions_ = regions.empty() ? nullptr : new LoopRegion[regions.size()];
      std::copy(regions.begin(), regions.end(), plan->loopRegions_);
      DSP_DIAG(COMPILE, "control flow detected (%d loop regions)",
               plan->numLoopRegions_);
    }
  }

  // Allocate dead-slot tracking for control flow
  plan->slotIsDeadSize_ = plan->totalOutputSlots_;
  plan->slotIsDead_ = new bool[plan->slotIsDeadSize_];
  std::memset(plan->slotIsDead_, 0, sizeof(bool) * plan->slotIsDeadSize_);

  // Read requested output slot indices
  plan->requestedOutputSlotIndices_ = new int[plan->numRequestedOutputs_];
  reader.readArray(plan->requestedOutputSlotIndices_, plan->numRequestedOutputs_);
  for (int i = 0; i < plan->numRequestedOutputs_; ++i) {
    const int slotIdx = plan->requestedOutputSlotIndices_[i];
    REQUIRE_TRUE(slotIdx >= 0 && slotIdx < plan->totalOutputSlots_, 0,
                 "NativeDynamicShapePlan::fromSerializedPlan: requested output %d "
                 "has unresolved slot index %d (valid range [0,%d))",
                 i, slotIdx, plan->totalOutputSlots_);
  }

  // Read external input names (v4+)
  if (version >= 4) {
    plan->externalInputNames_.resize(plan->numExternalInputs_);
    for (int i = 0; i < plan->numExternalInputs_; i++) {
      plan->externalInputNames_[i] = reader.readString();
    }
  }

  // Build external input classification by scanning slot input source types.
  // externalInputIsVariable_ is the replay/staging class: PLACEHOLDER inputs
  // need value refresh before CUDA graph replay. externalInputIsPlaceholder_
  // is the lifecycle class: placeholders are caller-owned feeds and must not
  // be tracked as protected model weights.
  plan->externalInputIsVariable_.resize(plan->numExternalInputs_, false);
  plan->externalInputIsPlaceholder_.resize(plan->numExternalInputs_, false);
  for (int s = 0; s < plan->numSlots_; s++) {
    auto& slot = plan->slots_[s];
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      int srcIdx = slot.wiring.inputSourceIndices[i];
      if (srcIdx < 0) {
        int extIdx = -(srcIdx + 1);
        if (extIdx < plan->numExternalInputs_) {
          if (slot.wiring.inputSourceTypes[i] == SOURCE_PLACEHOLDER) {
            plan->externalInputIsVariable_[extIdx] = true;
            plan->externalInputIsPlaceholder_[extIdx] = true;
          }
          // NOTE: SOURCE_VARIABLE inputs (trainable weights) are NOT marked
          // variable here. During inference, weights are constants — they never
          // change between decode steps. Marking weights as variable prevents
          // detectFrozenConstants() from freezing any weight-dependent slot and
          // adds unnecessary D2D staging copies per step. For training, the
          // Java side calls markPlanExternalInputVariable() selectively.
          // See NativePlanCompiler.cpp lines 630-641 for the canonical rationale.
        }
      }
    }
  }

  // In-place attention state is not an input-only placeholder. Classify it
  // AFTER all readers, so a later read-only consumer cannot undo the writer's
  // classification. Reuse the device-managed external ABI used by ONNX MHA.
  for (int s = 0; s < plan->numSlots_; s++) {
    const auto& slot = plan->slots_[s];
    // writesCallerOwnedAttentionState (AttentionWriteContract.h) is the one
    // predicate shared with NativePlanCompiler.cpp's classification and
    // NativeDynamicShapePlan_multidevice.cpp's homeWritableStateOnConsumerDevices,
    // so the op's declared caller-owned-state ABI cannot drift between them.
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      if (!writesCallerOwnedAttentionState(slot, i)) continue;
      const int srcIdx = slot.wiring.inputSourceIndices[i];
      if (srcIdx >= 0) continue;
      const int extIdx = -(srcIdx + 1);
      if (extIdx >= plan->numExternalInputs_) continue;
      plan->externalInputIsVariable_[extIdx] = true;
      plan->externalInputIsPlaceholder_[extIdx] = false;
    }
  }

  // Compute transitive variable dependency for the frozen fast-path gate.
  plan->computeSlotVariableDependency();

  // Allocate execution state
  // REDZONE GUARD (permanent diagnostics): the '(out)' aborts fired at
  // delete[] outputSlots_ with a corrupted chunk header — a neighbor allocation
  // overflowing into this array's malloc header. Allocate the array with a 64-byte
  // front redzone filled with a magic pattern; verifyRedzones() checks it before
  // delete[] and after every execute, so the clobbering exec is identified and the
  // stomp is caught regardless of which (possibly uninstrumented) writer did it.
  static constexpr size_t DSP_REDZONE_BYTES = 64;
  static constexpr uint8_t DSP_REDZONE_BYTE = 0xA5;
  auto allocWithRedzone = [](size_t bytes) -> uint8_t* {
    uint8_t* raw = new uint8_t[bytes + 2 * DSP_REDZONE_BYTES];
    std::memset(raw, DSP_REDZONE_BYTE, DSP_REDZONE_BYTES);
    std::memset(raw + DSP_REDZONE_BYTES + bytes, DSP_REDZONE_BYTE, DSP_REDZONE_BYTES);
    return raw;
  };
  const size_t outSlotsBytes = sizeof(NDArray*) * plan->totalOutputSlots_;
  uint8_t* outSlotsRaw = allocWithRedzone(outSlotsBytes);
  plan->outputSlotsRedzoneRaw_ = outSlotsRaw;
  plan->outputSlotsRedzoneBytes_ = outSlotsBytes;
  plan->outputSlots_ = reinterpret_cast<NDArray**>(outSlotsRaw + DSP_REDZONE_BYTES);
  std::memset(plan->outputSlots_, 0, sizeof(NDArray*) * plan->totalOutputSlots_);

  // outputSlots_ owns all slot arrays

  // List-valued DSP slots (ADR-0152): parallel to outputSlots_, same size,
  // all-null until a list op's slot executes. No redzone of its own -- see
  // the member declaration in NativeDynamicShapePlan.h for why.
  plan->listSlots_ = new NDArrayList*[plan->totalOutputSlots_];
  std::memset(plan->listSlots_, 0, sizeof(NDArrayList*) * plan->totalOutputSlots_);

  // slotIsViewProducer_ replaced by slots_[i].slotPhase.isViewProducer (value-initialized to false with slots_)

  // Allocate slot buffer ownership metadata (value-initialized to UNSET)
  plan->slotOwnership_ = new SlotBufferInfo[plan->totalOutputSlots_]();

  // Allocate untracked output cache (for outputs with outputSlotIndices[i] < 0).
  // These are temporary buffers needed by ops but not referenced downstream.
  // Cached here so they can be reused during GPU graph capture (where allocs fail).
  plan->untrackedOutputCacheSize_ = plan->numSlots_ * MAX_OUTPUTS_PER_SLOT;
  plan->untrackedOutputCache_ = new NDArray*[plan->untrackedOutputCacheSize_];
  std::memset(plan->untrackedOutputCache_, 0, sizeof(NDArray*) * plan->untrackedOutputCacheSize_);

  // Pre-allocate context pool
  plan->contextPool_ = new Context*[plan->numSlots_];
  for (int i = 0; i < plan->numSlots_; i++) {
    plan->contextPool_[i] = new Context(1);
  }

  // ── Shape static analysis: classify each slot as shape-static or shape-dynamic ──
  // A slot is shape-dynamic if it transitively depends on any placeholder input
  // or is data-dependent. Everything else is shape-static (constants/variables
  // never change shape between executions).
  // Slots are in topological order, so predecessors are already classified.
  {
    // Build reverse mapping: outputSlotIndex -> stepIndex (which slot produced it)
    std::vector<int> outputSlotToStepIndex(plan->totalOutputSlots_, -1);
    for (int s = 0; s < plan->numSlots_; s++) {
      NativeSlot& slot = plan->slots_[s];
      for (int i = 0; i < slot.wiring.numOutputs; i++) {
        int si = slot.wiring.outputSlotIndices[i];
        if (si >= 0 && si < plan->totalOutputSlots_) {
          outputSlotToStepIndex[si] = s;
        }
      }
    }

    int staticCount = 0, dynamicCount = 0;
    for (int s = 0; s < plan->numSlots_; s++) {
      NativeSlot& slot = plan->slots_[s];
      slot.shapeCache.shapeStatic = true;  // assume static

      // Value-dependent shape ops are dynamic (output shape depends on runtime values)
      if (slot.hasValueDependentShape()) {
        slot.shapeCache.shapeStatic = false;
        dynamicCount++;
        continue;
      }

      for (int i = 0; i < slot.wiring.numInputs; i++) {
        int srcIdx = slot.wiring.inputSourceIndices[i];
        if (srcIdx < 0) {
          // External input: placeholders are dynamic, constants/variables are static
          if (slot.wiring.inputSourceTypes[i] == SOURCE_PLACEHOLDER) {
            slot.shapeCache.shapeStatic = false;
            break;
          }
        } else {
          // From prior slot output — check if producer is dynamic
          if (srcIdx < plan->totalOutputSlots_) {
            int producerStep = outputSlotToStepIndex[srcIdx];
            if (producerStep >= 0 && !plan->slots_[producerStep].shapeCache.shapeStatic) {
              slot.shapeCache.shapeStatic = false;
              break;
            }
          }
        }
      }

      if (slot.shapeCache.shapeStatic) staticCount++;
      else dynamicCount++;
    }

    DSP_DIAG(SHAPE, "shape analysis: %d static, %d dynamic out of %d slots",
             staticCount, dynamicCount, plan->numSlots_);

    // Count identity ops for diagnostics
    int identityCount = 0;
    for (int i = 0; i < plan->numSlots_; i++) {
      if (plan->slots_[i].isIdentityOp()) identityCount++;
    }
    if (identityCount > 0) {
      DSP_DIAG(SHAPE, "%d identity ops (will use fast-path)", identityCount);
    }
  }

  // Set mode BEFORE buildSegments() so segments get the correct selectedBackend.
  // buildSegments() calls resolveBackendForSegment() which reads graphExecutionMode_.
  if (mode != GraphExecutionMode::GEM_AUTO) {
    plan->setGraphExecutionMode(mode);
  }

  // Build graph segments for GPU graph capture.
  plan->buildSegments();

  // Detect and apply fusion candidates. No external input exists yet, so
  // FusionPass pass 5 (MATMUL_BIAS_ACTIVATION, which needs every input's rank)
  // cannot fire here; execute() re-detects once the ranks are known.
  if (plan->numSlots_ > 1) {
    auto fusions = FusionPass::detectFusions(plan->slots_, plan->numSlots_, {},
                                              plan->requestedOutputSlotIndices_, plan->numRequestedOutputs_);
    if (!fusions.empty()) {
      applyPlanFusions(plan->slots_, plan->numSlots_, fusions, plan->requestedOutputSlotIndices_,
                       plan->numRequestedOutputs_, plan->segments_, "initial-fusion");
    }
  }

  {
    const auto request = plan->makeGraphBackendRequest();
    const auto calibrationOutputs =
        dsp::collectPrecommitCalibrationOutputSlots(
            request, plan->getGraphBackendCandidates(), plan->slots_,
            plan->numSlots_, plan->totalOutputSlots_);
    const int disabledForCalibration =
        dsp::disableInPlaceConsumersOfSlots(
            plan->slots_, plan->numSlots_, calibrationOutputs);
    if (disabledForCalibration > 0) {
      DSP_DIAG(
          FUSION,
          "precommit calibration: preserved %zu backend outputs by disabling "
          "%d in-place consumers",
          calibrationOutputs.size(), disabledForCalibration);
    }
  }

  // ── Build shared immutable PlanDefinition ───────────────────────────────
  {
    auto builder = PlanDefinition::Builder();
    builder.setNumSlots(plan->numSlots_)
           .setTotalOutputSlots(plan->totalOutputSlots_)
           .setNumExternalInputs(plan->numExternalInputs_)
           .setNumRequestedOutputs(plan->numRequestedOutputs_)
           .setRequestedOutputSlotIndices(plan->requestedOutputSlotIndices_,
                                          plan->numRequestedOutputs_)
           .setExternalInputNames(plan->externalInputNames_)
           .setExternalInputIsVariable(plan->externalInputIsVariable_)
           .setHasControlFlow(plan->hasControlFlow_)
           .setNumLoopRegions(plan->numLoopRegions_)
           .setBackendPriority(plan->backendPriority_);
    plan->planDef_ = builder.build();
  }

  // ── Create per-instance ExecutionState ──────────────────────────────────
  plan->execState_ = new ExecutionState(plan->totalOutputSlots_);

  // Notify diagnostics that a plan was compiled
  DspDiagnostics::getInstance().beginPlanExecution(
      plan->numSlots_, static_cast<int>(plan->segments_.size()));

  // Compute plan identity fingerprint: FNV-1a hash over (numSlots, all opNames in order).
  // Logged at creation and on every cache hit to detect plan-swap mismatches where
  // different plans have the same cache key.
  {
    uint64_t fp = 14695981039346656037ULL;  // FNV offset basis
    auto mixByte = [&](uint8_t b) { fp ^= b; fp *= 1099511628211ULL; };
    auto mixInt = [&](int v) {
      for (int shift = 0; shift < 32; shift += 8) mixByte(static_cast<uint8_t>((v >> shift) & 0xFF));
    };
    mixInt(plan->numSlots_);
    for (int s = 0; s < plan->numSlots_; s++) {
      const auto& name = plan->slots_[s].ident.opName;
      for (char c : name) mixByte(static_cast<uint8_t>(c));
      mixByte(0);  // NUL separator
      // Also mix output slot indices to catch wiring differences
      for (int o = 0; o < plan->slots_[s].wiring.numOutputs; o++) {
        mixInt(plan->slots_[s].wiring.outputSlotIndices[o]);
      }
    }
    plan->identityFingerprint_ = fp;
    DSP_DIAG(COMPILE, "plan identity fingerprint: 0x%016llx (addr=%p slots=%d segs=%d)",
             (unsigned long long)fp, (void*)plan, plan->numSlots_,
             static_cast<int>(plan->segments_.size()));
  }

  DSP_DIAG(COMPILE, "plan compiled: %d slots, %d segments, planDef refCount=%d",
           plan->numSlots_, static_cast<int>(plan->segments_.size()),
           plan->planDef_ ? plan->planDef_->refCount() : -1);

  return plan;
}

// ─── Capacity-aware device placement ────────────────────────────────────────
//
// The plan's device placement is decided at compile time, before any slot shape
// is known. The first execute's shape pre-pass resolves every slot's output
// shape without allocating payloads; this pass then checks, BEFORE anything is
// allocated, that each device can hold what the plan will place on it, and moves
// slots that would not fit to a device that can. Every device is a candidate,
// peer or not (cross-device inputs are staged by migrateSlotInputsToTargetDevice).
// A plan that fits nowhere keeps its placement: allocation then fails over to
// another device, then host memory, and throws out-of-memory when nothing fits.
namespace {

struct CapacityPlacementModel {
  int numSlots = 0;
  std::vector<int> assigned;                 // per step: current target device
  std::vector<std::vector<int>> outputs;     // per step: output slots it allocates
  std::vector<std::vector<int>> opInputs;    // per step: op-output slots it reads
  std::vector<std::vector<int>> extInputs;   // per step: external inputs it reads
  std::vector<int64_t> ownedBytes;           // per output slot: bytes it allocates
  std::vector<int64_t> shapeBytes;           // per output slot: bytes of its value
  std::vector<int> producer;                 // per output slot: producing step
  std::vector<int> releaseStep;              // per output slot: last live step (-1 escapes)
  std::vector<int64_t> extBytes;             // per external input
  std::vector<int> extDevice;                // per external input (-1 unknown)
};

// Bytes a device can still take before allocating: driver-free plus reusable
// pool memory, less the failover floor every device keeps, and never past the
// configured per-device cap. -1 when the device cannot be queried.
int64_t placementCapacity(int device) {
  auto& counter = memory::MemoryCounter::getInstance();
  const LongType limit = counter.deviceLimit(device);
  const LongType total = getDeviceTotalMemory(device);
  if (total <= 0) {
    // A backend that reports no device size (the CPU backend's host device) still
    // enforces the device's cap at allocation (DataBuffer's MemoryCounter::validate),
    // so the cap is the capacity; with no cap there is nothing to check against.
    return limit > 0 ? std::max<int64_t>(limit - counter.allocatedDevice(device), 0) : -1;
  }
  const LongType freeBytes = getDeviceFreeMemory(device);
  LongType poolUsed = 0;
  LongType poolReserved = 0;
  try {
    getMemoryPoolStats(device, &poolUsed, &poolReserved);
  } catch (...) {
    poolUsed = 0;
    poolReserved = 0;
  }
  const int64_t reusable = poolReserved > poolUsed ? static_cast<int64_t>(poolReserved - poolUsed) : 0;
  int64_t available = static_cast<int64_t>(std::max<LongType>(freeBytes, 0)) + reusable -
                      static_cast<int64_t>(memory::failoverFloorBytes(static_cast<size_t>(total)));
  if (limit > 0) available = std::min<int64_t>(available, limit - counter.allocatedDevice(device));
  const LongType deviceBudget = Environment::getInstance().maxDeviceMemory();
  if (deviceBudget > 0 && isMemoryPoolEnabled()) {
    const int64_t budgetRemaining =
        deviceBudget > poolUsed ? static_cast<int64_t>(deviceBudget - poolUsed) : 0;
    available = std::min<int64_t>(available, budgetRemaining);
  }
  return std::max<int64_t>(available, 0);
}

// The first step of a pinned placement that its own device cannot hold.
struct PinnedOverflow {
  int step = -1;
  int device = -1;
  int64_t stepBytes = 0;  // what the step adds on its device
  int64_t liveBytes = 0;  // what the plan already holds there at that step
};

// Walk the steps in order, simulating per-device live bytes (outputs live from
// their producer to their last consumer; external inputs consumed on another
// device are copied there once and stay). A step stays on its assigned device
// while it fits; a step that does not fit moves to the device with the most
// headroom that can take it, and the rest of its band follows it.
//
// A pinned placement (the caller chose every slot's device) never moves: the
// walk keeps each step on its assigned device and reports, in *overflow, the
// first step that device cannot hold.
std::vector<int> placeByCapacity(const CapacityPlacementModel& model,
                                 const std::vector<int64_t>& capacity,
                                 bool pinned, PinnedOverflow* overflow) {
  const int numDevices = static_cast<int>(capacity.size());
  std::vector<int> chosen(model.assigned);
  std::vector<int64_t> live(numDevices, 0);
  std::vector<int64_t> resident(numDevices, 0);
  std::vector<std::unordered_set<int>> extCopied(numDevices);
  std::vector<std::vector<int>> releaseAt(model.numSlots);
  for (size_t si = 0; si < model.releaseStep.size(); si++) {
    const int step = model.releaseStep[si];
    if (step >= 0 && step < model.numSlots) releaseAt[step].push_back(static_cast<int>(si));
  }

  auto need = [&](int step, int device) {
    int64_t bytes = 0;
    for (int si : model.outputs[step]) bytes += model.ownedBytes[si];
    for (int si : model.opInputs[step]) {
      const int p = model.producer[si];
      if (p >= 0 && p < step && chosen[p] != device) bytes += model.shapeBytes[si];
    }
    for (int e : model.extInputs[step]) {
      const int home = model.extDevice[e];
      if (home >= 0 && home != device && extCopied[device].count(e) == 0) bytes += model.extBytes[e];
    }
    return bytes;
  };
  auto headroom = [&](int step, int device) {
    return capacity[device] - live[device] - resident[device] - need(step, device);
  };

  for (int step = 0; step < model.numSlots; step++) {
    int device = model.assigned[step];
    if (!pinned && step > 0 && model.assigned[step] == model.assigned[step - 1]) device = chosen[step - 1];
    if (device < 0 || device >= numDevices || capacity[device] < 0) {
      chosen[step] = model.assigned[step];
      continue;
    }
    if (pinned && headroom(step, device) < 0) {
      overflow->step = step;
      overflow->device = device;
      overflow->stepBytes = need(step, device);
      overflow->liveBytes = live[device] + resident[device];
      return chosen;
    }
    if (!pinned && headroom(step, device) < 0) {
      int best = -1;
      int64_t bestHeadroom = -1;
      for (int d = 0; d < numDevices; d++) {
        if (d == device || capacity[d] < 0) continue;
        const int64_t room = headroom(step, d);
        if (room >= 0 && room > bestHeadroom) {
          best = d;
          bestHeadroom = room;
        }
      }
      if (best >= 0) device = best;
    }
    chosen[step] = device;
    for (int si : model.outputs[step]) live[device] += model.ownedBytes[si];
    for (int e : model.extInputs[step]) {
      const int home = model.extDevice[e];
      if (home >= 0 && home != device && extCopied[device].insert(e).second) resident[device] += model.extBytes[e];
    }
    for (int si : releaseAt[step]) {
      const int p = model.producer[si];
      if (p >= 0) live[chosen[p]] -= model.ownedBytes[si];
    }
  }
  return chosen;
}

// Producer and last-consumer step of every output slot, derived from the plan's
// wiring. Plans loaded from Java's serialized form carry no SlotLivenessData;
// requested outputs live past the last step.
void livenessFromWiring(SlotLivenessData& liveness, const NativeSlot* slots, int numSlots,
                        int totalOutputSlots, const int* requestedOutputSlots,
                        int numRequestedOutputs) {
  liveness.totalOutputSlots = totalOutputSlots;
  liveness.producerStep = new int[totalOutputSlots];
  liveness.lastConsumerStep = new int[totalOutputSlots];
  std::fill(liveness.producerStep, liveness.producerStep + totalOutputSlots, -1);
  std::fill(liveness.lastConsumerStep, liveness.lastConsumerStep + totalOutputSlots, -1);
  for (int step = 0; step < numSlots; ++step) {
    const auto& wiring = slots[step].wiring;
    for (int o = 0; o < wiring.numOutputs; ++o) {
      const int si = wiring.outputSlotIndices[o];
      if (si >= 0 && si < totalOutputSlots) liveness.producerStep[si] = step;
    }
    for (int i = 0; i < wiring.numInputs; ++i) {
      const int si = wiring.inputSourceIndices[i];
      if (si >= 0 && si < totalOutputSlots) liveness.lastConsumerStep[si] = step;
    }
  }
  for (int i = 0; i < numRequestedOutputs; ++i) {
    const int si = requestedOutputSlots[i];
    if (si >= 0 && si < totalOutputSlots) liveness.lastConsumerStep[si] = numSlots;
  }
}

int64_t shapeInfoBytes(const LongType* shapeInfo) {
  if (shapeInfo == nullptr || shape::isEmptyConst(shapeInfo)) return 0;
  return static_cast<int64_t>(shape::length(shapeInfo)) *
         static_cast<int64_t>(DataTypeUtils::sizeOfElement(ArrayOptions::dataType(shapeInfo)));
}

std::string mebibytes(int64_t bytes) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%lld bytes (%.1f MiB)", static_cast<long long>(bytes),
                static_cast<double>(bytes) / (1024.0 * 1024.0));
  return buffer;
}

// The out-of-memory report for a pinned placement that its device cannot hold.
std::string pinnedPlacementOutOfMemory(const NativeSlot* slots, const PinnedOverflow& overflow,
                                       int64_t capacity) {
  const int device = overflow.device;
  auto& counter = memory::MemoryCounter::getInstance();
  const LongType limit = counter.deviceLimit(device);
  std::string message = "Out of memory: cannot allocate the pinned device placement on device " +
                        std::to_string(device) + ". Step " + std::to_string(overflow.step) + " (" +
                        slots[overflow.step].ident.opName + ") needs " + mebibytes(overflow.stepBytes) +
                        " on device " + std::to_string(device) + " while the plan already holds " +
                        mebibytes(overflow.liveBytes) + " there, but device " + std::to_string(device) +
                        " can take only " + mebibytes(capacity);
  if (limit > 0) {
    message += " (memory cap " + mebibytes(limit) + ", already charged " +
               mebibytes(counter.allocatedDevice(device)) + ")";
  }
  message += ". The plan's slots are pinned to their devices, so nothing was moved to another "
             "device or to host memory. Raise device " + std::to_string(device) +
             "'s memory cap, free memory on it, or pin these slots to a device that can hold them.";
  return message;
}

// Re-places slots[*].targetDeviceId from the shape pre-pass's resolved output
// shapes. Returns true when any slot moved (the caller rebuilds segments).
//
// A pinned placement is checked, never moved: when a slot's device cannot hold
// it, *pinnedOutOfMemory receives the report and nothing changes.
bool placeSlotsByCapacity(NativeSlot* slots, int numSlots, int totalOutputSlots,
                          const SlotLivenessData* liveness,
                          const int* requestedOutputSlots, int numRequestedOutputs,
                          NDArray** externalInputs, int numExternalInputs,
                          bool pinned, std::string* pinnedOutOfMemory) {
  const int numDevices = getAvailableDevices();
  // With one device there is nowhere to move an automatic placement; a pinned
  // one is still checked against that device.
  if (numSlots == 0 || numDevices <= 0 || (numDevices == 1 && !pinned)) return false;
  SlotLivenessData derivedLiveness;
  if (liveness == nullptr || liveness->producerStep == nullptr || liveness->lastConsumerStep == nullptr) {
    livenessFromWiring(derivedLiveness, slots, numSlots, totalOutputSlots, requestedOutputSlots,
                       numRequestedOutputs);
    liveness = &derivedLiveness;
  }

  CapacityPlacementModel model;
  model.numSlots = numSlots;
  model.assigned.resize(numSlots);
  model.outputs.resize(numSlots);
  model.opInputs.resize(numSlots);
  model.extInputs.resize(numSlots);
  model.ownedBytes.assign(totalOutputSlots, 0);
  model.shapeBytes.assign(totalOutputSlots, 0);
  model.producer.assign(totalOutputSlots, -1);
  model.releaseStep.assign(totalOutputSlots, -1);
  model.extBytes.assign(numExternalInputs > 0 ? numExternalInputs : 0, 0);
  model.extDevice.assign(numExternalInputs > 0 ? numExternalInputs : 0, -1);

  for (int e = 0; e < numExternalInputs; e++) {
    NDArray* input = externalInputs != nullptr ? externalInputs[e] : nullptr;
    if (input == nullptr || input->dataBuffer() == nullptr) continue;
    model.extBytes[e] = static_cast<int64_t>(input->lengthOf()) *
                        static_cast<int64_t>(DataTypeUtils::sizeOfElement(input->dataType()));
    model.extDevice[e] = input->dataBuffer()->deviceId();
  }

  for (int si = 0; si < totalOutputSlots && si < liveness->totalOutputSlots; si++) {
    model.producer[si] = liveness->producerStep[si];
    const int last = liveness->lastConsumerStep[si];
    // A value consumed past the last step, or requested by the caller, never
    // returns to the pool during this execution.
    if (last >= numSlots) continue;
    model.releaseStep[si] = std::max(last, model.producer[si]);
  }
  for (int i = 0; i < numRequestedOutputs; i++) {
    const int si = requestedOutputSlots[i];
    if (si >= 0 && si < totalOutputSlots) model.releaseStep[si] = -1;
  }

  int64_t knownBytes = 0;
  for (int step = 0; step < numSlots; step++) {
    const NativeSlot& slot = slots[step];
    model.assigned[step] = slot.targetDeviceId;
    // Identity, in-place and view results share their input's storage.
    const bool allocatesOutputs = !slot.isIdentityOp() && !slot.isInPlaceFused() &&
                                  !(slot.isViewCapableOp() && slot.slotPhase.isViewProducer);
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      const int si = slot.wiring.outputSlotIndices[o];
      if (si < 0 || si >= totalOutputSlots) continue;
      const int64_t bytes = o < static_cast<int>(slot.shapeCache.cachedOutputShapes.size())
                                ? shapeInfoBytes(slot.shapeCache.cachedOutputShapes[o])
                                : 0;
      model.shapeBytes[si] = bytes;
      if (allocatesOutputs) {
        model.ownedBytes[si] = bytes;
        model.outputs[step].push_back(si);
        knownBytes += bytes;
      }
    }
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      const int source = slot.wiring.inputSourceIndices[i];
      if (source >= 0) {
        if (source < totalOutputSlots) model.opInputs[step].push_back(source);
      } else {
        const int e = -(source + 1);
        if (e < numExternalInputs) model.extInputs[step].push_back(e);
      }
    }
  }
  if (knownBytes == 0) return false;

  std::vector<int64_t> capacity(numDevices, -1);
  for (int d = 0; d < numDevices; d++) capacity[d] = placementCapacity(d);

  PinnedOverflow overflow;
  const std::vector<int> chosen = placeByCapacity(model, capacity, pinned, &overflow);
  if (pinned) {
    DSP_DIAG(MULTI_DEVICE, "CAPACITY_PLACEMENT: pinned slots=%d knownOutputBytes=%lldMB overflowStep=%d device=%d",
             numSlots, static_cast<long long>(knownBytes / (1024 * 1024)), overflow.step, overflow.device);
    if (overflow.step >= 0) {
      *pinnedOutOfMemory = pinnedPlacementOutOfMemory(slots, overflow, capacity[overflow.device]);
    }
    return false;
  }
  int moved = 0;
  for (int step = 0; step < numSlots; step++) {
    if (chosen[step] != slots[step].targetDeviceId) moved++;
  }
  if (DSP_DIAG_ENABLED(MULTI_DEVICE)) {
    std::string capacities;
    for (int d = 0; d < numDevices; d++) {
      capacities += " dev" + std::to_string(d) + "=" +
                    std::to_string(capacity[d] < 0 ? -1 : capacity[d] / (1024 * 1024)) + "MB";
    }
    DSP_DIAG(MULTI_DEVICE,
             "CAPACITY_PLACEMENT: slots=%d knownOutputBytes=%lldMB capacity[%s ] moved=%d",
             numSlots, static_cast<long long>(knownBytes / (1024 * 1024)), capacities.c_str(), moved);
  }
  if (moved == 0) return false;
  for (int step = 0; step < numSlots; step++) slots[step].targetDeviceId = chosen[step];
  return true;
}

}  // namespace

// The kernel status records (execution/KernelStatusRecord.h) of every device the plan launched on, at a plan
// boundary. Entry (platformConsumeKernelStatus): a refusal published since the last consumer fails this execution
// with the producer named (non-blocking: event queries). Exit (this publication): publish the records, so a refusal
// recorded by this execution, replayed graphs included (their producers' host code does not run), reaches the next
// consumer without a host wait.
NativeDynamicShapePlan::KernelStatusPublication::~KernelStatusPublication() {
  try {
    plan->platformPublishKernelStatus(stream);
  } catch (const std::exception& error) {
    DSP_DIAG(EXECUTE, "kernel status publication at plan exit failed: %s", error.what());
  } catch (...) {
    DSP_DIAG(EXECUTE, "kernel status publication at plan exit failed: non-standard exception");
  }
}

// ─── Execution ──────────────────────────────────────────────────────────────

#if defined(SD_CUDA) || (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN)
// Evict redundant host primary copies of large (>= 256 KiB) immutable GPU-resident
// model weights once a CUDA/ZLUDA/Vulkan plan reaches steady-state REPLAYING. On unified-memory
// APUs (e.g. GB10 Spark, AMD Strix Halo / Ryzen AI Max) this avoids holding two copies of a
// 20+ GB model in the same physical LPDDR5X pool, and on discrete GPUs it reclaims host RSS.
// Any rare subsequent host read lazily re-allocates primary in DataBuffer::syncToPrimary().
static void evictFrozenWeightPrimaryBuffers(
    NDArray** externalInputs, int numExternalInputs,
    const std::vector<bool>& externalInputIsVariable,
    const std::vector<bool>& externalInputIsPlaceholder,
    const std::unordered_set<DataBuffer*>& protectedWeightBuffers) {
  static const bool keepWeightPrimary = []() {
    const char* env = std::getenv("ND4J_DSP_KEEP_WEIGHT_PRIMARY");
    return env != nullptr && env[0] == '1';
  }();
  if (keepWeightPrimary || externalInputs == nullptr || numExternalInputs <= 0) return;

  int evictedCount = 0;
  size_t evictedBytes = 0;
  for (int i = 0; i < numExternalInputs; ++i) {
    if (i < static_cast<int>(externalInputIsVariable.size()) && externalInputIsVariable[i]) continue;
    if (i < static_cast<int>(externalInputIsPlaceholder.size()) && externalInputIsPlaceholder[i]) continue;
    NDArray* arr = externalInputs[i];
    if (arr == nullptr || arr->isEmpty() || arr->isView() || arr->isAttached() || arr->offset() != 0) continue;
    const DataType dt = arr->dataType();
    const bool isWeightDtype =
        dt == DataType::FLOAT32 || dt == DataType::HALF || dt == DataType::BFLOAT16 ||
        dt == DataType::UINT8 || dt == DataType::INT8
#ifdef HAS_FLOAT8
        || dt == DataType::FLOAT8 || dt == DataType::FLOAT8_E5M2
#endif
        ;
    if (!isWeightDtype) continue;
    DataBuffer* db = arr->dataBuffer();
    if (db == nullptr || !db->isValid() || db->isClosed() || !db->_isOwnerPrimary) continue;
    if (!protectedWeightBuffers.empty() && protectedWeightBuffers.count(db) == 0) continue;
    const size_t lenBytes = db->getLenInBytes();
    if (lenBytes < (256ULL * 1024ULL)) continue;
    if (db->primary() == nullptr || db->special() == nullptr || !db->isSpecialActual()) continue;
    const size_t elemSize = DataTypeUtils::sizeOf(db->getDataType());
    if (elemSize == 0 || (lenBytes % elemSize) != 0) continue;
    db->setPrimaryBuffer(nullptr, lenBytes / elemSize);
    db->writeSpecial();
    ++evictedCount;
    evictedBytes += lenBytes;
  }
  if (evictedCount > 0) {
#ifdef __GLIBC__
    malloc_trim(0);
#elif defined(__ANDROID__) && defined(M_PURGE)
    using MalloptFunction = int (*)(int, int);
    static auto malloptFn =
        reinterpret_cast<MalloptFunction>(dlsym(RTLD_DEFAULT, "mallopt"));
    if (malloptFn != nullptr) {
      malloptFn(M_PURGE, 0);
    }
#endif
    DSP_DIAG(MEMORY, "FROZEN_WEIGHT_PRIMARY_EVICT: evicted=%d bytes=%zuMB",
             evictedCount, evictedBytes / (1024ULL * 1024ULL));
  }
}
#endif

Status NativeDynamicShapePlan::execute(
    NDArray** externalInputs, int numExternalInputs,
    NDArray** requestedOutputs, int numRequestedOutputs,
    void* stream) {

  // First: a second thread must be refused before anything below touches plan state.
  ExecutionOwnerScope executionOwner(this);
  if (!executionOwner.admitted()) return refuseConcurrentExecution("execute", executionOwner.owner());

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
  struct FlashAttnReadOnlyBiasEpochScope {
    bool active = false;
    uint64_t prev = 0;
    explicit FlashAttnReadOnlyBiasEpochScope(bool enable) : active(enable) {
      if (active) prev = sd::detail::beginFlashAttnReadOnlyBiasEpoch();
    }
    ~FlashAttnReadOnlyBiasEpochScope() {
      if (active) sd::detail::endFlashAttnReadOnlyBiasEpoch(prev);
    }
  } flashAttnBiasEpochScope(!hasControlFlow_);
#endif

  DSP_DIAG(EXECUTE, "NativeDynamicShapePlan::execute ENTER addr=%p fingerprint=0x%016llx "
           "slots=%d extIn=%d/%d execCount=%d frozen=%d",
           (void*)this, (unsigned long long)identityFingerprint_,
           numSlots_, numExternalInputs, numExternalInputs_,
           executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0);

  // Every exit (status return or exception) from the outermost execute() publishes the plan
  // generator's stream to the framework generator and clears the binding.
  RandomBindingScope randomBindingScope(this);
  // This existing execution-nesting scope also distinguishes a steady-state
  // call delegated to execute(). Failed entry validation must stale old receipts,
  // while a nested delegate must not manufacture a second invocation.
  if (randomBindingDepth_ == 1) ++invocationGeneration_;
  requireRandomBindingForExecution();
  noteExecutionEntryRandomState(Environment::getInstance().tritonVerifyKernels());

  // Publish the footprint for other threads (the plan cache's budget pass over
  // pinned plans) on every path out: only the executing thread may walk the
  // plan's containers. Steady-state replay allocates nothing and skips this.
  struct OwnedBytesPublisher {
    NativeDynamicShapePlan* plan;
    ~OwnedBytesPublisher() {
      try {
        plan->publishOwnedBytesSnapshot(plan->estimatedOwnedBytes());
      } catch (...) {
      }
    }
  } ownedBytesPublisher{this};

  // Clear any sticky CUDA error that accumulated from a previous plan execution
  // (e.g., Triton compilation capture errors, ContextBuffers init errors, or
  // cross-plan errors from a shared thread). Without this, error 906/901 from
  // a previous capture attempt causes all cudaMemsetAsync / kernel launches in
  // THIS execution to fail with 901, even though this plan is NOT capturing.
  sd::graph::dspClearLastCudaError();

  // Additionally verify the default LaunchContext stream and the execution stream
  // aren't stuck in capture mode. During Triton compilation, beginCapture may capture
  // on the plan's execution stream; if capture is aborted but endCapture wasn't called,
  // all subsequent kernel launches on that stream fail with 901.
  {
    void* defaultStream = sd::graph::dspGetLcDefaultStream();
    if (defaultStream != nullptr) {
      sd::graph::dspEndStaleCapture(defaultStream, "default");
    }
  }
  if (stream != nullptr) {
    // `stream` is a STREAM-POINTER (cudaStream_t*); dspEndStaleCapture consumes a
    // STREAM-VALUE (see the convention block in DspCudaDispatch.h) — convert first, else
    // cudaStreamGetCaptureInfo() is handed a host address and SIGSEGVs inside libcuda.
    sd::graph::dspEndStaleCapture(sd::graph::dspStreamPtrToValue(stream), "execution");
  }
  sd::graph::dspEndStaleCapture(sd::graph::dspGetGraphCaptureStream(), "tl_graphCaptureStream");
  // A composite capture region names the stream it began on in tl_compositeCaptureStream.
  // When a missed teardown left a capture running on that stream and it is none of the
  // streams swept above, end it with the same helper the sweep already uses (no new
  // synchronization call; dspEndStaleCapture only queries and ends a capture).
  {
    void* compositeStream = tl_compositeCaptureStream;
    if (compositeStream != nullptr) {
      void* lcDefaultStream = sd::graph::dspGetLcDefaultStream();
      void* executionStream = stream != nullptr ? sd::graph::dspStreamPtrToValue(stream) : nullptr;
      if (compositeStream != lcDefaultStream && compositeStream != executionStream &&
          compositeStream != sd::graph::dspGetGraphCaptureStream()) {
        sd::graph::dspEndStaleCapture(compositeStream, "tl_compositeCaptureStream");
      }
    }
  }
  // Clear graph execution TLS state so that downstream slot-by-slot operations
  // do not mistakenly use the capture stream. The stale capture has already been
  // ended above, but the TLS flag persists and causes DataBuffer::setToZeroBuffers
  // to issue cudaMemsetAsync on pool-allocated memory with the capture stream,
  // producing error 901.
  if (tl_graphExecutionActive) {
    tl_graphExecutionActive = false;
    sd::graph::dspSetGraphCaptureStream(nullptr);
  }
  // The composite-capture region marker is cleared by the capture teardown scope
  // (commit / abortCapture) on every exit. A non-null value here means a teardown was
  // missed: clear it so non-capture consumers (inCaptureRegion, captureSafeStream) stop
  // treating this thread as capturing, and report the miss.
  if (tl_compositeCaptureStream != nullptr) {
    DSP_DIAG(EXECUTE, "execute-entry sweep: tl_compositeCaptureStream=%p was left set - a capture "
             "teardown was missed; clearing", tl_compositeCaptureStream);
    tl_compositeCaptureStream = nullptr;
  }

  {
    std::string kernelStatusDetail;
    if (platformConsumeKernelStatus(stream, kernelStatusDetail)) {
      recordPlanFailureIfMissing(Status::KERNEL_FAILURE, kernelStatusDetail);
      return Status::KERNEL_FAILURE;
    }
  }
  KernelStatusPublication kernelStatusPublisher{this, stream};

  // ── Warmup serialization gate ──────────────────────────────────────────
  // Serialize execute() calls across threads while any plan on this device
  // is in warmup or capture phase. This prevents concurrent synchronous
  // CUDA calls from poisoning an active capture on another thread.
  //
  // Once a plan reaches REPLAYING (SEALED phase), it skips the mutex
  // entirely — replay uses only async APIs and is fully thread-safe.
  // This means the mutex is only held during the first ~7 steps per
  // thread (warmup + capture), then execution is lock-free.
  struct WarmupSerializationGuard {
    std::mutex* mtx;
    WarmupSerializationGuard(std::mutex* m) : mtx(m) { if (mtx) mtx->lock(); }
    ~WarmupSerializationGuard() { if (mtx) mtx->unlock(); }
    WarmupSerializationGuard(const WarmupSerializationGuard&) = delete;
    WarmupSerializationGuard& operator=(const WarmupSerializationGuard&) = delete;
  };

  if (numExternalInputs != numExternalInputs_) {
    DSP_DIAG(EXECUTE, "NativeDynamicShapePlan::execute: expected %d external inputs, got %d",
              numExternalInputs_, numExternalInputs);
    return Status::BAD_ARGUMENTS;
  }

  if (numRequestedOutputs != numRequestedOutputs_) {
    DSP_DIAG(EXECUTE, "NativeDynamicShapePlan::execute: expected %d requested outputs, got %d",
              numRequestedOutputs_, numRequestedOutputs);
    return Status::BAD_ARGUMENTS;
  }

  // Clear dirty bitmap.
  std::fill(dirtySlotGenerations_.begin(), dirtySlotGenerations_.end(), 0);

  // Record the inputs while the caller's arrays are guaranteed live (this call).
  // Callers pass fresh wrappers each step and may delete the old ones, so code
  // that runs between executes reads the records, never these NDArray*.
  // Recording also rebinds slot aliases of the previous wrappers, so it runs
  // before anything reads the slots, and before the warmup-lock decision
  // because a rebind may unseal the plan.
  recordExternalInputs(externalInputs, numExternalInputs);

  auto countNonNullOutputSlots = [&]() -> int {
    if (outputSlots_ == nullptr) return 0;
    int count = 0;
    for (int si = 0; si < totalOutputSlots_; ++si) {
      if (outputSlots_[si] != nullptr) ++count;
    }
    return count;
  };
  const int nonNullOutputsBeforeReacquire = externalViewReacquirePending_ ? countNonNullOutputSlots() : 0;
  processPendingExternalViewReacquire(externalInputs, numExternalInputs);
  const bool clearedExternalViews =
      nonNullOutputsBeforeReacquire > 0 && countNonNullOutputSlots() < nonNullOutputsBeforeReacquire;
  int warmupDeviceIdx = sd::graph::dspGetCurrentDevice();
  if (warmupDeviceIdx < 0 || warmupDeviceIdx >= kMaxDevices) warmupDeviceIdx = 0;
  // Plans with dynamic segment boundaries can discover a shape-key transition
  // while nominally replaying. Serialize that ordered validation/rebuild path
  // with ordinary warmup/capture work.
  bool needsWarmupLock = !planLifecycle_.isReplaying() ||
                         hasDynamicSegmentBoundaries_;
  WarmupSerializationGuard warmupGuard(needsWarmupLock ? &g_warmupSerializationMtx[warmupDeviceIdx] : nullptr);

#if defined(SD_CUDA) || (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN)
  // Writable state lives on the device that writes it: home it there before
  // this call records input addresses, captures bake them or the freeze pins
  // them. Steady state is a per-external device comparison (no copy, no wait).
  homeWritableStateOnConsumerDevices(externalInputs, numExternalInputs);
  // Homing migrates storage inside the same DataBuffer, so the addresses recorded
  // above can name freed memory: record the ones homing left.
  recordLastExternalInputAddresses(externalInputs, numExternalInputs);
#endif

  // Capture external input ranks on first call — used by FusionPass pass 5
  // to distinguish 1D bias vectors from N-D residual operands.
  bool externalRanksCapturedThisCall = false;
  if (externalInputRanks_.empty() && numExternalInputs > 0) {
    externalInputRanks_.resize(numExternalInputs, -1);
    for (int i = 0; i < numExternalInputs; i++) {
      if (externalInputs[i] != nullptr)
        externalInputRanks_[i] = externalInputs[i]->rankOf();
    }
    externalRanksCapturedThisCall = true;
  }

  // ADR-0141 case-4 (extended for KernelExpr internal-producer admission):
  // the catch-up used to run right here, immediately after
  // recordExternalInputs() made lastExternalInputs_ live. But the
  // admission-safe KernelExpr lanes (Triton/NVRTC/PTX, all routed through
  // tritonKernelExprAdmission/resolveTensors -> kernelspec::planSourceShapeInfo)
  // resolve an INTERNAL producer's operand shape only from
  // slots[s].shapeCache.cachedOutputShapes, which the automatic shape
  // pre-pass below (phaseShapeInferenceOnly) populates -- recordExternalInputs()
  // never touches it. Calling the catch-up here saw a live external table but
  // an EMPTY internal shape cache for every producer-fed slot (e.g. `add`
  // consuming `mul_scalar`'s output), so its one-time forced resegment
  // (resegmentForFreeze(..., forceRebuild=true)) declined those slots again
  // and then unconditionally cleared segmentsAdmittedWithoutSources_,
  // permanently baking in whatever native/non-lane backend placeSegmentBackend
  // chose at compile time -- no later caller forces another rebuild
  // (resegmentForFreeze's non-forceRebuild callers, AUTO_SEAL and phaseFreeze,
  // early-return as a no-op for a plan with <=1 segment and no capture-memory
  // budget, which is exactly a small fused_elementwise_chain graph). Moved to
  // run once the shape pre-pass has populated the cache (see the call right
  // after the "Automatic shape pre-pass" block below) so the forced rebuild
  // sees every live slot's resolved internal shape too, matching the order
  // precompilePlan() already uses (shape pre-pass -> phaseFreeze ->
  // resolveProvisionalAdmissionIfNeeded()). Still runs under the same
  // warmupGuard lock and strictly before any phaseCompile/backend compile or
  // capture: neither happens between here and the pre-pass block.

  // ── PlanExecutionContext: consolidates all per-execute() state ─────────
  const int diagnosticExecCount = diagnosticExecuteCount();
  // Created by platformBeginExecution (CUDA: stream guard + cross-stream sync,
  // CPU: minimal struct). Destroyed by platformEndExecution at end of execute().
  // Cast from void* to typed pointer — header keeps void* to avoid rebuild cascade.
  const bool frozenOrReplayAtEntry = planLifecycle_.isInFrozenOrReplayState();
  void* executionStatePtr = platformBeginExecution(stream, frozenOrReplayAtEntry, executeCount_);
  auto* execCtx = static_cast<PlanExecutionContext*>(executionStatePtr);
  activeExecCtx_ = executionStatePtr;  // Expose to _gpubackend.cpp methods
#ifdef SD_CUDA
  // The async fingerprint ring must exist before the first slot-by-slot pass so
  // fresh and replay values have a numeric comparator. Allocation happens once,
  // before any segment capture; recording remains stream-ordered and sync-free.
  maybeInitFingerprintRing();
#endif
  // Per-exec reset: staging is only "current" if this exec's pre-replay sync
  // refreshes it (ensureAndSyncStagingBuffers sets it back to true). Direct-SBS
  // execs skip staging, so views must alias RAW externals, not stale staging.
  stagingMaintainedThisExec_ = false;

  // RAII guard to ensure platformEndExecution is called even if an exception
  // is thrown (e.g., from reportCaptureError or DSP_THROW_SEG). Without this,
  // a thrown exception leaks g_execCount — the next capture attempt on the same
  // device waits forever for the phantom execution to drain (deadlock).
  struct PlatformEndGuard {
    NativeDynamicShapePlan* plan;
    void*& statePtr;
    void* stream;
    bool frozen;
    int execCount;
    bool dismissed;
    PlatformEndGuard(NativeDynamicShapePlan* p, void*& sp, void* s, bool f, int e)
      : plan(p), statePtr(sp), stream(s), frozen(f), execCount(e), dismissed(false) {}
    ~PlatformEndGuard() noexcept {
      if (!dismissed && statePtr != nullptr) {
        plan->activeExecCtx_ = nullptr;
        void* state = statePtr;
        statePtr = nullptr;
        try {
          plan->platformEndExecution(state, stream, frozen, execCount);
        } catch (const std::exception& cleanupError) {
          // This guard runs during exception unwinding. Preserve the execution
          // failure; platformEndExecution owns an independent finalizer for its
          // stream guard and per-device execution count.
          try {
            DSP_DIAG(EXECUTE,
                     "PlatformEndGuard: platformEndExecution also failed during unwinding: %s",
                     cleanupError.what());
          } catch (...) {
          }
        } catch (...) {
          try {
            DSP_DIAG(EXECUTE,
                     "PlatformEndGuard: platformEndExecution also failed during unwinding with a non-standard exception");
          } catch (...) {
          }
        }
      }
    }
    void dismiss() { dismissed = true; }
    PlatformEndGuard(const PlatformEndGuard&) = delete;
    PlatformEndGuard& operator=(const PlatformEndGuard&) = delete;
  };
  PlatformEndGuard platformEndGuard(this, executionStatePtr, stream, frozenOrReplayAtEntry, executeCount_);

  const GraphBackendExecutionPolicy backendExecutionPolicy =
      getResolvedGraphBackendExecutionPolicy();

  // A backend may request a transient portable-execution override for
  // verification or debugging. Force GEM_SLOT_BY_SLOT so that:
  //   1. phaseCompile is skipped (no pointless backend compilation)
  //   2. phaseSlotBySlot is used (no phaseReplay differences)
  //   3. AUTO_SEAL is skipped (no premature shape freezing)
  //   4. Segments behave as SLOT_BY_SLOT (no graph capture state changes)
  const bool bypassCompiledExecution =
      backendExecutionPolicy.bypassCompiledExecution;
  // Apply the override transiently via execCtx — do NOT mutate plan-level state.
  // Permanently overwriting graphExecutionMode_/gpuGraphCaptureEnabled_ corrupts
  // the plan if backend policy later changes.
  auto effectiveMode = graphExecutionMode_;
  auto effectiveGpuCapture = gpuGraphCaptureEnabled_;
  if (bypassCompiledExecution &&
      effectiveMode != GraphExecutionMode::GEM_SLOT_BY_SLOT) {
    effectiveMode = GraphExecutionMode::GEM_SLOT_BY_SLOT;
    effectiveGpuCapture = false;
  }

  // Rank-aware fusion before the first warmup. FusionPass passes 5/5b
  // (MATMUL_BIAS_ACTIVATION, CONVOLUTION_BIAS_ACTIVATION) admit a bias only
  // once they know every external input's rank (FusionPass.cpp's rank checks;
  // 5b also needs the convolution's own rank), and plan creation
  // (fromSerializedPlan) detects before any input exists. phaseFreeze re-detects
  // with the ranks, but AUTO_SEAL below freezes a plan without phaseFreeze, so a
  // plan sealed by its first execute never formed the chain. Detect once more,
  // for exactly the plans AUTO_SEAL freezes, now that the ranks are known and
  // before any slot of this call runs. Candidates are applied only when a
  // producer epilogue chain is not already formed: a plan cold-reset by
  // releaseGpuIntermediates() (ranks cleared, lifecycle back to SLOT_BY_SLOT)
  // keeps its slots' fused chains, so for it this detects and applies nothing.
  const bool autoSealEligible =
      !bypassCompiledExecution &&
      graphExecutionMode_ != GraphExecutionMode::GEM_SLOT_BY_SLOT &&
      graphExecutionMode_ != GraphExecutionMode::GEM_SHAPE_INFERENCE_ONLY;
  if (externalRanksCapturedThisCall && autoSealEligible && numSlots_ > 1 &&
      planLifecycle_.isSlotBySlot() && !planLifecycle_.compilationDone) {
    auto fusions = FusionPass::detectFusions(slots_, numSlots_, externalInputRanks_,
                                              requestedOutputSlotIndices_, numRequestedOutputs_);
    int unformedProducerChains = 0;
    for (const auto& f : fusions) {
      if ((f.type != FusionCandidate::MATMUL_BIAS_ACTIVATION &&
           f.type != FusionCandidate::CONVOLUTION_BIAS_ACTIVATION) ||
          f.slotIndices.size() < 2)
        continue;
      const NativeSlot& producerSlot = slots_[f.slotIndices[0]];
      const NativeSlot& memberSlot = slots_[f.slotIndices[1]];
      const bool formed =
          producerSlot.flags.ltEpilogueType > 0 ||
          (producerSlot.wiring.numOutputs > 0 &&
           memberSlot.inPlaceSourceSlot() == producerSlot.wiring.outputSlotIndices[0]);
      if (!formed) unformedProducerChains++;
    }
    DSP_DIAG(FUSION, "external-ranks fusion: %d candidates, %d unformed producer epilogue chains",
             static_cast<int>(fusions.size()), unformedProducerChains);
    if (unformedProducerChains > 0) {
      applyPlanFusions(slots_, numSlots_, fusions, requestedOutputSlotIndices_, numRequestedOutputs_,
                       segments_, "external-ranks");
      const auto request = makeGraphBackendRequest();
      const auto calibrationOutputs = dsp::collectPrecommitCalibrationOutputSlots(
          request, getGraphBackendCandidates(), slots_, numSlots_, totalOutputSlots_);
      const int disabledForCalibration =
          dsp::disableInPlaceConsumersOfSlots(slots_, numSlots_, calibrationOutputs);
      if (disabledForCalibration > 0) {
        DSP_DIAG(FUSION,
                 "external-ranks calibration: preserved %zu backend outputs by disabling "
                 "%d in-place consumers",
                 calibrationOutputs.size(), disabledForCalibration);
      }
    }
  }

  // Populate all derived state once — every method reads from the context,
  // not from scattered plan fields. This eliminates re-derivation of the same
  // conditions across execute(), platform methods, and segment dispatch.
  // Use isInFrozenOrReplayState() — not isShapesFrozen() — because the plan
  // may have already transitioned to REPLAYING (SEALED). isShapesFrozen() returns
  // false for REPLAYING, which would incorrectly route to phaseSlotBySlot.
  const bool frozenOrReplay = planLifecycle_.isInFrozenOrReplayState();
  execCtx->populateDerivedState(
      frozenOrReplay, executeCount_,
      static_cast<int>(effectiveMode),
      bypassCompiledExecution,
      backendExecutionPolicy.allowPlatformGraphReplay,
      backendExecutionPolicy.verifyCompiledExecution,
      !externalInputIsVariable_.empty(),
      executionTimingEnabled_,
      planLifecycle_.compilationDone,
      anySegmentNeedsWarmup(), diagnosticExecCount);
  execCtx->beginSegmentAccounting(static_cast<int>(segments_.size()));
  execCtx->recordFlow(PlanExecutionContext::FlowEventType::EXECUTE_ENTRY,
                       executeCount_, frozenOrReplay ? 1 : 0);

  // Begin DSP diagnostic step tracking (endDiag called at end of execute,
  // including early return paths via the context's lifecycle tracking).
  execCtx->beginDiag(executeCount_);

  DSP_DIAG(EXECUTE, "step %d: mode=%s frozen=%d segs=%d graphCapture=%d ext=%d "
           "steadyState=%d fullSync=%d graphReplay=%d varFilter=%d",
           executeCount_, execCtx->dispatchModeName(),
           static_cast<int>(planLifecycle_.isShapesFrozen()),
           static_cast<int>(segments_.size()),
           static_cast<int>(effectiveGpuCapture), numExternalInputs,
           execCtx->isFrozenSteadyState ? 1 : 0,
           execCtx->needsFullSync ? 1 : 0,
           execCtx->allowGraphCaptureReplay ? 1 : 0,
           execCtx->useVariableFilter ? 1 : 0);

  auto isProtectedExternalInput = [&](int extIdx) -> bool {
    if (extIdx < 0 || extIdx >= numExternalInputs) return false;
    bool isPlaceholder = extIdx < static_cast<int>(externalInputIsPlaceholder_.size()) &&
                         externalInputIsPlaceholder_[extIdx];
    return !isPlaceholder;
  };

  auto buildCurrentProtectedWeightBuffers = [&]() {
    std::unordered_set<DataBuffer*> current;
    current.reserve(static_cast<size_t>(numExternalInputs));
    for (int i = 0; i < numExternalInputs; i++) {
      NDArray* arr = externalInputs[i];
      if (arr == nullptr || !isProtectedExternalInput(i)) continue;
      DataBuffer* db = arr->dataBuffer();
      if (db != nullptr && !db->isClosed() && db->isValid()) {
        current.insert(db);
      }
    }
    return current;
  };

  auto refreshProtectedWeightBuffers = [&]() {
    // A pinned external destroyed since the last execute is a rebind even when
    // its successor came back at the same DataBuffer*, which the pointer diff
    // below cannot see. Drop the dead pin first: the successor then reads as
    // added and gets pinned, and the captures and snapshot taken over the dead
    // buffer are discarded instead of replayed.
    int destroyed = 0;
    const uint64_t pinDestructions =
        g_frozenPinDestructions.load(std::memory_order_acquire);
    if (pinDestructions != frozenPinDestructionsSeen_) {
      std::vector<DataBuffer*> needRemoveFrozenRef;
      destroyed = dropDestroyedFrozenPins(this, frozenProtectedRefBuffers_,
                                          protectedWeightBuffers_, &needRemoveFrozenRef);
      frozenPinDestructionsSeen_ = pinDestructions;
      // Outside g_frozenPinMtx (dropDestroyedFrozenPins already released it):
      // draining to zero here may run performRelease()+`delete this`, which
      // must never happen while that mutex is held (see dropDestroyedFrozenPins).
      if (!needRemoveFrozenRef.empty()) {
        g_frozenRefReleaseEpoch.fetch_add(1, std::memory_order_acq_rel);
      }
      for (auto* db : needRemoveFrozenRef) {
        db->removeFrozenRef();  // may delete db -- never touch it again after this
      }
    }

    // Fast zero-allocation steady-state check: when no frozen pin was destroyed
    // and every external slot holds the exact same valid non-closed DataBuffer*
    // as the last verified snapshot for this plan, protectedWeightBuffers_ is
    // unchanged without allocating a 500-entry std::unordered_set every token.
    struct ProtectedWeightSnap {
      const NativeDynamicShapePlan* plan = nullptr;
      const NativeSlot* slotsPtr = nullptr;
      int numExt = 0;
      size_t protectedCount = 0;
      DataBuffer* firstDb = nullptr;
      std::vector<DataBuffer*> dbs;
    };
    static thread_local std::vector<ProtectedWeightSnap> tl_protectedWeightSnaps;
    ProtectedWeightSnap* snap = nullptr;
    for (auto& entry : tl_protectedWeightSnaps) {
      if (entry.plan == this && entry.slotsPtr == slots_ && entry.numExt == numExternalInputs) {
        snap = &entry;
        break;
      }
    }
    if (destroyed == 0 && executeCount_ > 0 && snap != nullptr &&
        snap->protectedCount == protectedWeightBuffers_.size() &&
        static_cast<int>(snap->dbs.size()) == numExternalInputs &&
        (snap->firstDb == nullptr || protectedWeightBuffers_.count(snap->firstDb) > 0)) {
      bool allMatch = true;
      for (int i = 0; i < numExternalInputs; i++) {
        NDArray* arr = externalInputs[i];
        DataBuffer* curDb = nullptr;
        if (arr != nullptr && isProtectedExternalInput(i)) {
          DataBuffer* db = arr->dataBuffer();
          if (db != nullptr && !db->isClosed() && db->isValid()) {
            curDb = db;
          }
        }
        if (curDb != snap->dbs[static_cast<size_t>(i)]) {
          allMatch = false;
          break;
        }
      }
      if (allMatch) {
        return;
      }
    }

    std::unordered_set<DataBuffer*> current = buildCurrentProtectedWeightBuffers();

    auto updateProtectedSnap = [&]() {
      if (snap == nullptr) {
        if (tl_protectedWeightSnaps.size() >= 16) tl_protectedWeightSnaps.clear();
        tl_protectedWeightSnaps.push_back(ProtectedWeightSnap{});
        snap = &tl_protectedWeightSnaps.back();
        snap->plan = this;
        snap->slotsPtr = slots_;
        snap->numExt = numExternalInputs;
      }
      snap->protectedCount = protectedWeightBuffers_.size();
      snap->firstDb = nullptr;
      snap->dbs.resize(static_cast<size_t>(std::max(0, numExternalInputs)));
      for (int i = 0; i < numExternalInputs; i++) {
        NDArray* arr = externalInputs[i];
        DataBuffer* curDb = nullptr;
        if (arr != nullptr && isProtectedExternalInput(i)) {
          DataBuffer* db = arr->dataBuffer();
          if (db != nullptr && !db->isClosed() && db->isValid()) {
            curDb = db;
            if (snap->firstDb == nullptr) snap->firstDb = db;
          }
        }
        snap->dbs[static_cast<size_t>(i)] = curDb;
      }
    };

    bool changed = destroyed > 0 || current.size() != protectedWeightBuffers_.size();
    if (!changed) {
      for (auto* db : current) {
        if (protectedWeightBuffers_.count(db) == 0) {
          changed = true;
          break;
        }
      }
    }

    if (!changed) {
      updateProtectedSnap();
      return;
    }

    int added = 0;
    int removed = destroyed;
    int changedExternalIndices = 0;
    for (auto* db : current) {
      if (protectedWeightBuffers_.count(db) == 0) added++;
    }
    for (auto* db : protectedWeightBuffers_) {
      if (current.count(db) == 0) removed++;
    }
    for (int i = 0; i < numExternalInputs; i++) {
      NDArray* arr = externalInputs[i];
      if (arr == nullptr || !isProtectedExternalInput(i)) continue;
      DataBuffer* db = arr->dataBuffer();
      if (db != nullptr && !db->isClosed() && protectedWeightBuffers_.count(db) == 0) {
        changedExternalIndices++;
      }
    }

    // REPLAY_BLOCKED is still a frozen cache state: terminal/non-fusible
    // segments retain SEALED slot phases and may skip constant view producers.
    // A protected-weight rebind must therefore invalidate those cached slots
    // just as it does in SHAPES_FROZEN or REPLAYING.
    const bool establishedFrozenState =
        (planLifecycle_.isInFrozenOrReplayState() || planLifecycle_.isReplayBlocked()) &&
        executeCount_ > 0;
    if (establishedFrozenState) {
      for (auto* db : protectedWeightBuffers_) {
        if (db != nullptr && current.count(db) == 0) {
          auto it = std::find(frozenProtectedRefBuffers_.begin(),
                              frozenProtectedRefBuffers_.end(), db);
          if (it != frozenProtectedRefBuffers_.end()) {
            // Liveness-gated: a replaced external may already have been
            // destroyed by Java (weight close between replays).
            g_frozenRefReleaseEpoch.fetch_add(1, std::memory_order_acq_rel);
            if (untrackFrozenPin(this, db)) {
              db->removeFrozenRef();
            }
            frozenProtectedRefBuffers_.erase(it);
          } else {
            DSP_DIAG(MEMORY,
                     "PROTECTED_EXT_REFRESH: old protected db=%p had no tracked "
                     "frozen ref during removal",
                     (void*)db);
          }
        }
      }
      for (auto* db : current) {
        if (db != nullptr && protectedWeightBuffers_.count(db) == 0) {
          db->addFrozenRef();
          trackFrozenPin(this, db);
          frozenProtectedRefBuffers_.push_back(db);
        }
      }
    }

    protectedWeightBuffers_.swap(current);
    updateProtectedSnap();

    DSP_DIAG(MEMORY,
             "PROTECTED_EXT_REFRESH: protected=%d added=%d removed=%d destroyed=%d "
             "changedExtIdx=%d establishedFrozen=%d phase=%s execCount=%d",
             static_cast<int>(protectedWeightBuffers_.size()), added, removed, destroyed,
             changedExternalIndices, establishedFrozenState ? 1 : 0,
             planLifecycle_.displayName(), executeCount_);

    if (!establishedFrozenState || (added == 0 && removed == 0)) {
      return;
    }

    if (planLifecycle_.isReplaying()) {
      planLifecycle_.unseal();
    } else {
      planLifecycle_.recordPointersUnstable();
    }
    frozenSnapshot_.clear();
    frozenConstantDetectionDone_ = false;
    clearSealedFrozenConstantBuffers(this);
    unseedPlanPureConstants(this, slots_, numSlots_, outputSlots_, totalOutputSlots_,
                            slotOwnership_, planOwnedArrays_);
    planLifecycle_.invalidateCompilation(
        "protected external buffers rebound (added=" + std::to_string(added) +
        " removed=" + std::to_string(removed) + ")");
    // Weight DataBuffers were rebound (new executor borrowed this cached plan):
    // the next ext-input H2D prepare must cover ALL inputs — the executeCount_>0
    // fast path would otherwise skip the new weight buffers (batch-only wrong
    // results). Consumed by performPreReplaySync's broad branch.
    markWeightRebindNeedsBroadSync("protected_external_rebind");

    int invalidatedSegments = 0;
    for (auto& seg : segments_) {
      // DIRECT_COMPILED artifacts (OpenVINO, OneDNN Graph, MLX, CPU MLIR, etc.)
      // do not bake raw external buffer pointers into a platform graph capture;
      // they bind live buffers per call and detect layout/shape drift via
      // computeSegmentShapeKey() -> hasDrifted() -> shape_change_warmup. Keep
      // their compiledShapeKey and resolvedGraphBackend intact so a variable
      // rebind with a new layout triggers shape-key-changed re-admission rather
      // than a full backend-identity reset, and a same-layout rebind reuses the
      // compiled artifact without recompiling.
      if (seg.resolvedGraphBackendPolicy.artifactKind == GraphBackendArtifactKind::DIRECT_COMPILED &&
          seg.compiledGraphBackendArtifact != nullptr) {
        seg.exec.markArgsStale();
        continue;
      }
      SegmentLifecycle::invalidateSegmentCaptures(this, seg, "protected_external_rebind");
      invalidatedSegments++;
    }
    clearGpuBackendFailedCache();
    platformClearCastCache();

    execCtx->populateDerivedState(
        !planLifecycle_.isSlotBySlot(), executeCount_,
        static_cast<int>(effectiveMode),
        bypassCompiledExecution,
        backendExecutionPolicy.allowPlatformGraphReplay,
        backendExecutionPolicy.verifyCompiledExecution,
        !externalInputIsVariable_.empty(),
        executionTimingEnabled_,
        planLifecycle_.compilationDone,
        anySegmentNeedsWarmup(), diagnosticExecCount);
    execCtx->recordFlow(PlanExecutionContext::FlowEventType::DERIVED_STATE_REFRESH,
                         executeCount_, invalidatedSegments);

    DSP_DIAG(EXECUTE,
             "PROTECTED_EXT_REBIND: invalidated %d segment captures and cleared "
             "frozen snapshot for recapture (phase=%s execCount=%d)",
             invalidatedSegments, planLifecycle_.displayName(), executeCount_);
  };

  refreshProtectedWeightBuffers();

  // Lifecycle validation must only track protected weight/constant external
  // inputs — placeholders are supplied fresh per call and legitimately get a
  // new DataBuffer every execution. Always build the filtered view from the
  // refreshed protected set so rebound variables replace stale closed buffers.
  std::vector<NDArray*> lifecycleExternalInputs;
  NDArray** lifecycleExternalInputPtrs = externalInputs;
  auto refreshLifecycleExternalInputs = [&]() {
    if (numExternalInputs <= 0) return;
    lifecycleExternalInputs.assign(externalInputs, externalInputs + numExternalInputs);
    for (int i = 0; i < numExternalInputs; i++) {
      NDArray* arr = externalInputs[i];
      DataBuffer* db = arr != nullptr ? arr->dataBuffer() : nullptr;
      bool trackForLifecycle = db != nullptr && protectedWeightBuffers_.count(db) > 0;
      if (!trackForLifecycle) {
        lifecycleExternalInputs[i] = nullptr;
      }
    }
    lifecycleExternalInputPtrs = lifecycleExternalInputs.data();
  };

  platformDumpExternalInputDiagnostics(externalInputs, numExternalInputs, executeCount_);

  // External inputs cross the Java/native boundary as already-bound NDArrays.
  // Java only binds wrappers; data readiness is owned here through the normal
  // prepare/register contract on the DSP execution stream.
  struct ExternalInputSpecialUseGuard {
    std::vector<NDArray*> reads;
    bool active;

    explicit ExternalInputSpecialUseGuard(std::vector<NDArray*>&& readList)
        : reads(std::move(readList)), active(!reads.empty()) {
      if (active) {
        NDArray::prepareSpecialUse({}, reads);
      }
    }

    ~ExternalInputSpecialUseGuard() {
      if (active) {
        NDArray::registerSpecialUse({}, reads);
      }
    }

    ExternalInputSpecialUseGuard(const ExternalInputSpecialUseGuard&) = delete;
    ExternalInputSpecialUseGuard& operator=(const ExternalInputSpecialUseGuard&) = delete;
  };

  auto buildExternalReadList = [&]() {
    std::vector<NDArray*> reads;
    reads.reserve(static_cast<size_t>(numExternalInputs));
    int skippedDevicePending = 0;
    int skippedAlreadyDeviceActual = 0;
    int skippedEmpty = 0;
    // weightRebindBroadSyncPending: read-only peek — a cached-plan reuse rebound
    // the weight DataBuffers, so this prepare must be broad even in steady state.
    // Consumption (flag clear) is owned by performPreReplaySync's broad branch.
    // On steady-state frozen/replay steps, prepare every variable input plus any
    // non-variable input whose device copy is not already actual; skip immutable
    // weights that are already device-actual instead of preparing/registering
    // hundreds of static weights every token.
    const bool broadPrepare = !frozenOrReplayAtEntry || executeCount_ <= 1
                              || anySegmentNeedsWarmup()
                              || weightRebindBroadSyncPending();

    for (int i = 0; i < numExternalInputs; i++) {
      NDArray* arr = externalInputs[i];
      if (arr == nullptr || arr->isEmpty() || arr->lengthOf() == 0) {
        skippedEmpty++;
        continue;
      }
      if (i < static_cast<int>(deviceWritePending_.size()) && deviceWritePending_[i]) {
        skippedDevicePending++;
        continue;
      }

      DataBuffer* db = arr->dataBuffer();
      if (db == nullptr || db->isClosed() || !db->isValid()) {
        continue;
      }

      // prepareSpecialUse calls syncToDevice, which relocates the caller's
      // DataBuffer. Cross-device writable state must instead pass through the
      // segment's bidirectional replica boundary, preserving caller storage.
      const bool isVar = i < static_cast<int>(externalInputIsVariable_.size()) &&
                         externalInputIsVariable_[i];
      if (isVar && !externalInputIsPlaceholder_[i] &&
          db->deviceId() != execCtx->deviceId) {
        continue;
      }

      if (broadPrepare || isVar || !db->isSpecialActual()) {
        reads.push_back(arr);
      } else {
        skippedAlreadyDeviceActual++;
      }
    }

    DSP_DIAG(STREAM_SYNC,
             "EXT_INPUT_PREPARE: prepared=%d skippedDevicePending=%d "
             "skippedDeviceActual=%d skippedEmpty=%d broad=%d execTarget=%s",
             static_cast<int>(reads.size()), skippedDevicePending,
             skippedAlreadyDeviceActual, skippedEmpty, broadPrepare ? 1 : 0,
             execCtx->execTargetName());
    return reads;
  };

  ExternalInputSpecialUseGuard externalInputUseGuard(buildExternalReadList());
  // JNI device writes owed to the caller's ext arrays (writeDeviceBuffer*):
  // applied now, while this call's inputs are live and after the prepare,
  // which skipped those inputs, so the write is the device-authoritative copy.
  applyPendingExternalDeviceWrites(externalInputs, numExternalInputs);
  // On CPU there are no CUDA streams, so cross-stream sync is trivially done.
  // Mark it here so the phase machine reaches CROSS_STREAM_DONE before we
  // advance to EXT_INPUTS_DONE.
  if (!execCtx->isCrossStreamSynced()) {
    execCtx->markCrossStreamSynced();
  }
  execCtx->markExtInputsSynced();

  // Debug: dump external input at a configured index (ND4J_DSP_TRACE_EXT_INPUT)
  // useful for diagnosing forced-H2D-sync issues where device-authoritative buffers get overwritten
  {
    int traceExt = sd::graph::DspDiagnostics::getInstance().traceExtInput();
    if (traceExt >= 0 && traceExt < numExternalInputs && DSP_DIAG_ENABLED(VERIFY)) {
      NDArray* extArr = externalInputs[traceExt];
      if (extArr != nullptr) {
        DSP_DIAG(VERIFY, "EXT_INPUT_START: exec=%d extIdx=%d dtype=%d shape=[%lld] len=%lld "
                 "specialBuf=%p primaryBuf=%p dbPtr=%p pAct=%d sAct=%d",
                 executeCount_, traceExt, (int)extArr->dataType(),
                 (long long)(extArr->rankOf() > 0 ? extArr->sizeAt(0) : 0),
                 (long long)extArr->lengthOf(),
                 DSP_BUF(extArr), DSP_HOST_BUF(extArr),
                 static_cast<void*>(extArr->dataBuffer()),
                 extArr->dataBuffer() ? (extArr->dataBuffer()->isPrimaryActual() ? 1 : 0) : -1,
                 extArr->dataBuffer() ? (extArr->dataBuffer()->isSpecialActual() ? 1 : 0) : -1);
        platformDumpExtInputGpuValues(extArr, traceExt, executeCount_, stream);
      }
      // Check if the traced external input shares a buffer with any output slot in the cache.
      // Slots are matched by DataBuffer identity, never read: a slot runs before the
      // refresh that repoints stale views; the address is observed (DSP_BUF), never synced.
      if (extArr != nullptr && extArr->dataBuffer() != nullptr && outputSlots_ != nullptr) {
        DataBuffer* extBuffer = extArr->dataBuffer();
        void* extAddr = DSP_BUF(extArr);
        int aliasCount = 0;
        for (int si = 0; si < totalOutputSlots_; si++) {
          if (outputSlots_[si] != nullptr && outputSlots_[si]->dataBuffer() == extBuffer) {
            DSP_DIAG(VERIFY, "EXT_INPUT_ALIAS: extIdx=%d addr=%p == slotArrayCache[%d] (len=%lld)",
                     traceExt, extAddr, si, (long long)outputSlots_[si]->lengthOf());
            aliasCount++;
          }
        }
        if (aliasCount == 0) {
          DSP_DIAG(VERIFY, "EXT_INPUT_ALIAS: extIdx=%d addr=%p NO alias found in %d output slots",
                   traceExt, extAddr, totalOutputSlots_);
        }
      }
    }
  }

  // Frozen graph fast path: if shapes are frozen and a single captured GPU graph
  // covers the entire plan, skip all per-slot/per-segment abstractions.
  // Returns OK if fast path handled execution, MAYBE to fall through.
  // A plan with while loops runs segment by segment: a loop restarts between its segments,
  // and a pass that leaves ops dead skips them (dispatchSegment).
#ifdef SD_CUDA
  if (!hasControlFlow_) refreshFrozenRuntimeValues(stream, false);
  const auto replayCountBeforeFastPath = totalGraphReplays_;
#endif
  auto fastPathResult = hasControlFlow_ ? Status::MAYBE : platformTryFrozenFastPath(
      externalInputs, numExternalInputs, requestedOutputs, numRequestedOutputs, stream);
#ifdef SD_CUDA
  if (fastPathResult == Status::OK && totalGraphReplays_ > replayCountBeforeFastPath)
    refreshFrozenRuntimeValues(stream, true);
#endif
  if (fastPathResult != Status::MAYBE) {
    // A successful frozen replay owns the same post-exec KV step as the
    // ordinary phase path; do not skip it when taking this early return.
    if (fastPathResult == Status::OK && kvScatterConfigured_) {
      fastPathResult = executeKvScatterPostExec(stream);
    }
    if (fastPathResult == Status::OK && planLifecycle_.isInFrozenOrReplayState()) {
      // Keep phase accounting in sync with the normal execute() path. Without this,
      // a successful frozen fast-path return can bypass advancePlanPhase(), leaving
      // the plan stuck at SHAPES_FROZEN even while replay is already stable.
      if (planLifecycle_.isShapesFrozen()) {
        planLifecycle_.recordPostFreezeExec();
        advancePlanPhase();
#if defined(SD_CUDA) || (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN)
        if (planLifecycle_.isReplaying()) {
          evictFrozenWeightPrimaryBuffers(
              externalInputs, numExternalInputs,
              externalInputIsVariable_, externalInputIsPlaceholder_,
              protectedWeightBuffers_);
        }
#endif
      }
    }
    // This early return bypasses
    // dispatchSegment() (and its own ledger hook) entirely, so without this
    // every op the frozen monolithic fast path runs would be missing from the
    // ledger. One captured graph covers the whole plan here, so credit every
    // non-SLOT_BY_SLOT segment (SLOT_BY_SLOT ones already run their ops
    // through DeclarableOp::execute(), which records them as native).
    // EMULATED_REPLAY is the same case: "slot-by-slot with replay lifecycle
    // tracking" (SelectedBackend doc comment) re-runs executeSlot() ->
    // DeclarableOp::execute() every call just like SLOT_BY_SLOT, so it is
    // ALREADY recorded as native. It has no compiled-lane entry in
    // laneBackendNames() (only a real GraphBackend registers one), so
    // resolveLedgerLane() would otherwise fall through to inventing an
    // unregistered "emulated_replay" pseudo-lane the census never builds a
    // cell matrix for (ADR-0151 section 3) -- skip it here exactly like
    // SLOT_BY_SLOT.
    if (sd::coverage::ledgerEnabled()) {
      const bool fastPathFailed = fastPathResult != Status::OK && fastPathResult != Status::MAYBE;
      const std::string failureMessage = !fastPathFailed ? std::string()
          : ("frozen fast path dispatch failed with status " +
             std::to_string(static_cast<int>(fastPathResult)));
      for (auto& seg : segments_) {
        if (seg.def.selectedBackend == SelectedBackend::SLOT_BY_SLOT ||
            seg.def.selectedBackend == SelectedBackend::EMULATED_REPLAY) continue;
        const std::string lane = resolveLedgerLane(seg.exec.compiledByBackend);
        if (lane.empty()) continue;  // declined segment: its slots recorded as native
        recordSegmentLedgerCells(this, slots_, seg.def.startSlot, seg.def.endSlot, lane, fastPathFailed,
                                  failureMessage, externalInputs, numExternalInputs, seg.compilationAudit);
      }
    }
    execCtx->endDiag(executeCount_);
    snapshotExecStats(execCtx);
    activeExecCtx_ = nullptr;
    flushDeferredSlotDeletes();
    platformEndGuard.dismiss();
    platformEndExecution(executionStatePtr, stream, planLifecycle_.isInFrozenOrReplayState(), executeCount_);
    return fastPathResult;
  }

  refreshLifecycleExternalInputs();

  // ── Phase-aware lifecycle validation ─────────────────────────────────────
  // Hard errors (not logs) when buffer lifecycle is violated during frozen execution.
  // This catches: freed buffers, pointer drift, stale ownership, dangling views.
  // When freezeMergeSegments is active, merged segments contain value-dependent ops
  // (reshape, gather, broadcast_to) whose output DataBuffers are re-created on each
  // execution by initializeOutputs. This is correct behavior — shapes are frozen but
  // the allocation path creates fresh arrays. The lifecycle validation (designed for
  // the non-merged case where each segment's slots have stable buffers) incorrectly
  // rejects these buffer replacements as "stale ownership".
  // Non-frozen execution also retains view publications across calls. Refresh
  // those aliases before segment-input migration can inspect the old backing
  // storage after a caller rebind. The helper only refreshes established views.
  if (!planLifecycle_.isInFrozenOrReplayState()) {
    for (auto& seg : segments_) {
      refreshStaleViewWrappersInSegment(seg, externalInputs, numExternalInputs);
    }
  }
  if ((planLifecycle_.isShapesFrozen() || planLifecycle_.isReplaying()) && executeCount_ > 0) {
    // Refresh stale view wrappers BEFORE lifecycle validation.
    // View-producer slots (squeeze, reshape, expand_dims, permute) share their
    // input's DataBuffer. When the input array is replaced between calls (e.g.,
    // a new placeholder), the view wrapper becomes stale — its DataBuffer pointer
    // no longer matches slotOwnership_[].dataBuffer. Refreshing here ensures the
    // lifecycle validator sees consistent ownership for view slots.
    if (planLifecycle_.isInFrozenOrReplayState()) {
      if (sd::Environment::getInstance().isDebug()) {
        scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
                                  "BEFORE_refreshStaleViewWrappers", executeCount_);
      }
      for (int segIdx = 0; segIdx < (int)segments_.size(); segIdx++) {
        auto& seg = segments_[segIdx];
        refreshStaleViewWrappersInSegment(seg, externalInputs, numExternalInputs);
      }
      if (sd::Environment::getInstance().isDebug()) {
        scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
                                  "AFTER_refreshStaleViewWrappers", executeCount_);
      }
    }

    // Reconcile slotOwnership_ with actual outputSlots_ before validation.
    // Dynamic-shape slots and view ops replace output arrays via direct
    // outputSlots_[] assignment (not writeOutputSlot), leaving stale
    // DataBuffer pointers in slotOwnership_. Sync here so the validator
    // sees consistent state.
    if (slotOwnership_ != nullptr) {
      for (int i = 0; i < totalOutputSlots_; i++) {
        auto& info = slotOwnership_[i];
        if (info.ownership == BufferOwnership::UNSET) continue;
        NDArray* arr = outputSlots_[i];
        if (arr == nullptr) {
          resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, i);
          continue;
        }
        DataBuffer* actualDb = arr->dataBuffer();
        if (actualDb != info.dataBuffer) {
          info.dataBuffer = actualDb;
        }
      }
    }

    char errMsg[512] = {};
    bool lifecycleOk = validateLifecycleForPhase(
        planLifecycle_.toLegacyCode(),
        slotOwnership_, totalOutputSlots_,
        outputSlots_,
        lifecycleExternalInputPtrs, numExternalInputs,
        protectedWeightBuffers_,
        frozenSnapshot_.valid ? &frozenSnapshot_ : nullptr,
        errMsg, sizeof(errMsg));
    if (!lifecycleOk) {
      execCtx->endDiag(executeCount_);
      activeExecCtx_ = nullptr;
      flushDeferredSlotDeletes();
      platformEndGuard.dismiss();
      platformEndExecution(executionStatePtr, stream, planLifecycle_.isInFrozenOrReplayState(), executeCount_);
      DSP_THROW(VERIFY, "LIFECYCLE_VALIDATION_FAILED: %s", errMsg);
    }

    if (frozenSnapshot_.valid) {
      frozenSnapshot_.detectStaleActualityTransitions(
          outputSlots_, totalOutputSlots_,
          lifecycleExternalInputPtrs, numExternalInputs,
          planLifecycle_.toLegacyCode());
    }

    // ── Buffer coloring validation (debug mode only) ────────────────────
    if (colorMap_.isApplied() && sd::env_isDebug()) {
      try {
        colorMap_.validate(outputSlots_, slotOwnership_, totalOutputSlots_);
      } catch (const std::exception& e) {
        safeSetErrorContext(1, e.what());
        DSP_DIAG(MEMORY, "COLORING_EJECTED reason=RUNTIME_DRIFT: %s", e.what());
        auto& pool = DspBufferPool::forCurrentDevice();
        colorMap_.eject(outputSlots_, slotOwnership_, planOwnedArrays_, pool,
                        deferredSlotDeletes_);
        colorMap_.reset();
      }
    }
  }

  if (planLifecycle_.isReplaying()) {
    // In REPLAYING phase, every replay-eligible segment must still be in
    // backend-specific steady state. If any segment drops out, throw.
    for (size_t si = 0; si < segments_.size(); si++) {
      auto& seg = segments_[si];
      if (!segmentIsFullyReplayingForPlanPhase(seg)) {
        // demotePlanPhase throws — include segment details in the reason
        char reason[512];
        snprintf(reason, sizeof(reason),
                 "segment no longer satisfies replay steady state: seg[%d-%d] "
                 "backend=%d execPhase=%s segExecCount=%d handleReady=%d "
                 "compositeReady=%d argStable=%d execCount=%d",
                 seg.def.startSlot, seg.def.endSlot,
                 static_cast<int>(seg.def.selectedBackend),
                 seg.exec.displayPhaseName(),
                 seg.exec.executionCount,
                 seg.exec.replayHandle && seg.exec.replayHandle->isReady() ? 1 : 0,
                 segmentHasReadyCompositeHandles(seg) ? 1 : 0,
                 !seg.exec.needsArgRefresh() ? 1 : 0,
                 executeCount_);
        demotePlanPhase(PlanPhase::SHAPES_FROZEN, reason);
      }
    }
  }

  // Pre-execute setup: clear stale errors, manage attention workspace,
  // flush pending close, invalidate stale cached graphs.
  sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(0);
  sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("");
  platformPreExecuteSetup(externalInputs, numExternalInputs, stream);

  // Step 1: Initialize output slots
  // When shapes are frozen (after warmup), pre-populate from outputSlots_ so
  // downstream ops can read inputs without each slot individually setting outputSlots_.
  // View-producer slots will be overwritten during execution.
  //
  // Non-capturable (and permanently capture-failed) segments execute slot-by-slot
  // across decode steps. Their shape-driving scalar tensors often keep the same
  // shape while values change (KV length growth), so cross-execution shape cache
  // reuse can become stale and cause later broadcast mismatches. Invalidate these
  // segment-local caches each execute; capturable graph-replay segments keep caches.

  // replayManagedSlots REMOVED: arrays persist (one array per slot), no protection needed.

  // ── Always-on pre-execution array validity scan ─────────────────────────
  // Catch closed/destroyed/corrupt DataBuffers BEFORE any op runs.
  // NOT gated behind diagnostics — these are cheap field reads and catching
  // invalid state here prevents mysterious crashes deep in kernel execution.
  if (slotOwnership_ != nullptr) {
    int closed = detectClosedBuffers(slotOwnership_, totalOutputSlots_,
                                     outputSlots_, externalInputs, numExternalInputs,
                                     protectedWeightBuffers_);
    if (closed > 0) {
      DSP_THROW(MEMORY,
               "LIFECYCLE_ERROR: %d closed DataBuffer(s) found at execute() entry "
               "(execCount=%d phase=%s) — use-after-free imminent. "
               "Enable DSP_DIAG_MEMORY for per-slot details.",
               closed, executeCount_, planLifecycle_.displayName());
    }
  }

  // Validate ALL external inputs — these cross the JNI boundary and can go
  // stale between Java and C++ execution (GC, session cleanup, etc.).
  {
    char extErr[512] = {};
    int extInvalid = 0;
    for (int i = 0; i < numExternalInputs; i++) {
      if (externalInputs[i] == nullptr) continue;
      ArrayInvalidReason reason = validateArrayForExecution(externalInputs[i]);
      if (reason != ArrayInvalidReason::VALID) {
        extInvalid++;
        if (extInvalid == 1) {
          DataBuffer* db = (reason != ArrayInvalidReason::NULL_ARRAY &&
                            reason != ArrayInvalidReason::NULL_SHAPE_INFO)
              ? externalInputs[i]->dataBuffer() : nullptr;
          snprintf(extErr, sizeof(extErr),
                   "ARRAY_INVALID external input %d: reason=%s DataBuffer=%p "
                   "exec=%d phase=%s",
                   i, arrayInvalidReasonName(reason), (void*)db,
                   executeCount_, planLifecycle_.displayName());
        }
        DSP_DIAG(MEMORY,
                 "ARRAY_INVALID_EXT_INPUT: idx=%d reason=%s exec=%d phase=%s",
                 i, arrayInvalidReasonName(reason),
                 executeCount_, planLifecycle_.displayName());
      }
    }
    if (extInvalid > 0) {
      DSP_THROW(MEMORY,
               "LIFECYCLE_ERROR: %d invalid external input(s) at execute() entry: %s",
               extInvalid, extErr);
    }
  }

  // External inputs may have had device actuality updated by prepare/register.
  // Rebuild the filtered lifecycle view from the already-refreshed protected set.
  refreshLifecycleExternalInputs();

  // Arrays allocated on first execution, reused for all subsequent executions.
  // View ops create lightweight wrappers deleted inline when replaced.
  DSP_DIAG(MEMORY, "execute: arrays persist (exec=%d, frozen=%d, slots=%d)",
           executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0, totalOutputSlots_);

  // Non-frozen first execution only: reset segment state for warmup.
  // compilationFailed is managed by lifecycle (markFailed/reset) — not set here.
  if (executeCount_ == 0 && planLifecycle_.isSlotBySlot()) {
    for (auto& segment : segments_) {
      segment.exec.resetForWarmup();
      if (segment.exec.replayHandle) {
        platformCleanupSegmentForRebuild(segment);
      }
    }
  }

  if (planLifecycle_.isSlotBySlot()) {
    // Reset cast-cache INDEX only — do NOT call clearCastCache() here.
    //
    // clearCastCache() deletes the cached FP32-upcast NDArray objects (slot 0 of
    // the A/B sides etc.) from the thread-local cast cache. This is unsafe when another
    // plan's CUDA graph is live on the same thread: that graph has cuBLAS kernel nodes
    // with device pointers BAKED AT CAPTURE TIME pointing to these same cast buffers.
    // Deleting the buffers leaves the baked pointers dangling → cuBLAS reads freed
    // GPU memory → NaN on the very first replay call (frozen multi-plan switch return).
    //
    // Concrete case: {{seqLen=1, 5 steps}, {seqLen=16, 3 steps}} —
    //   Phase 1: seqLen=16 plan warms up, castWithPersistentCache creates cache[0]
    //            (FP32 upcast of HALF proj_weight), CUDA graph captures cache[0]->specialBuffer().
    //   {1,5}: seqLen=1 runs SBS. Old clearCastCache() deleted cache[0]. GPU buffer freed.
    //   {16,3}: seqLen=16 CUDA graph replays — cuBLAS reads freed cache[0] ptr → NaN.
    //
    // resetCastCacheIndices() resets the index to 0 so castWithPersistentCache starts
    // fresh each SBS execution, while keeping the underlying NDArray buffers alive so
    // any sibling plan's captured CUDA graph pointers remain valid.
    // The same safe pattern is used at phaseFreeze/phaseWarmup boundaries (lines 4020, 4102).
    MmulHelper::resetCastCacheIndices();
  }


  // Timing instrumentation — record start via execution context
  execCtx->t0 = execCtx->now();
  PhaseExecutionStats phaseStats;

  // ── Automatic shape pre-pass ──────────────────────────────────────────
  // On the first execution, run a lean shape-inference-only pass to
  // pre-populate all slot shape caches BEFORE any op kernels execute, then
  // place slots by capacity (prepareShapesAndPlacement). This eliminates
  // calculateOutputShape calls from the hot execution path; subsequent slot
  // execution or graph capture hits the shape cache and skips redundant shape
  // inference.
  //
  // Slot-by-slot execution needs this pre-pass before its first kernel. Forced
  // Vulkan capture also needs it because Vulkan records immediately instead of
  // running a slot-by-slot warmup; its operands are allocated after placement,
  // executing no CPU op kernels and preserving the all-hardware capture contract.
  auto modeContract = ModeContract::forMode(graphExecutionMode_);
  const GraphBackendPlanningPolicy backendPlanningPolicy =
      getResolvedGraphBackendPlanningPolicy();
  bool hasListOps = false;
  bool hasDeferredShapeOps = false;
  for (int i = 0; i < numSlots_; ++i) {
    if (slots_[i].isListOp()) {
      hasListOps = true;
    }
    if ((slots_[i].hasOpTrait(ops::OP_TRAIT_STATEFUL) &&
         slots_[i].hasOpTrait(ops::OP_TRAIT_NATIVE_HOST_LOOP)) ||
        slots_[i].hasValueDependentShape() ||
        slots_[i].hasDynamicOutputSize()) {
      hasDeferredShapeOps = true;
    }
  }
  const bool requiresSuccessfulShapePrePass =
      (modeContract.requiresSuccessfulShapePrePass ||
       backendPlanningPolicy.requiresSuccessfulShapePrePass) &&
      !hasControlFlow_ && !hasListOps && !hasDeferredShapeOps;
  // Cross-plan pure-constant seeding (CPU): before shape prepass / exec=0 on a new
  // shape bucket plan, inherit verified shape-independent constant outputs (weight
  // dequantizations, WeightNorm, LSTM weight transforms) from a sibling plan of the
  // same graph + identical constant external buffers.
  if (executeCount_ == 0 && !isPlanPureConstantSeeded(this) && !modeContract.isShapeInferenceOnly &&
      graphExecutionMode_ != GraphExecutionMode::GEM_SLOT_BY_SLOT &&
      Environment::getInstance().dspFrozenConstantFolding()) {
    seedPlanPureConstantsFromStore(
        this, slots_, numSlots_, outputSlots_, totalOutputSlots_, slotOwnership_, contextPool_,
        dirtySlotGenerations_.empty() ? nullptr : dirtySlotGenerations_.data(), currentDirtyGeneration_,
        externalInputIsVariable_, externalInputWrittenInPlace_, externalInputs, numExternalInputs);
  }

  // Every execution mode admits bound input contracts before executing or
  // compiling kernels, including modes that never call DeclarableOp::execute.
  if (!shapePrePassDone_ && !modeContract.isShapeInferenceOnly) {
    const Status prepared = prepareShapesAndPlacement(externalInputs, numExternalInputs, stream,
                                                      requiresSuccessfulShapePrePass, "AUTO_SHAPE_PREPASS");
    if (prepared != Status::OK) return prepared;
  }

  // ADR-0141 case-4 (moved here from right after recordExternalInputs() --
  // see the comment at that former call site above): the shape pre-pass just
  // populated every live slot's shapeCache.cachedOutputShapes, so a
  // provisional admission from buildSegments() at compile time
  // (segmentsAdmittedWithoutSources_) can now be re-resolved with both live
  // external shapes and resolved internal producer shapes in the same forced
  // rebuild. No-op when the flag is already clear, which is the common case
  // once a plan has run this once.
  //
  // ADR-0167: this is also where a nd4j.dsp.opBackendPriority rule that excludes `native` is proven
  // against final admission (shapes known), strictly before any compile or capture. A rule no listed
  // backend can honor is a KERNEL_FAILURE at this admission point -- the detail (already recorded by
  // the throwing site) names the rule, the op and every listed backend's reason -- never a switch to
  // native slots.
  // Keep static producer index, constant-source memo, and content-keyed structural
  // probe verdicts warm across exec0 (provisional buildSegments -> exec0 segment
  // admission/lowering -> AUTO_SEAL resegment -> phaseCompile). Live slot/shape
  // entries are reset after every warmup/segment dispatch so newly populated
  // outputSlots_ and host-keyed values are always freshly observed.
  struct Exec0AdmissionMemoGuard {
    bool active = false;
    Exec0AdmissionMemoGuard(const NativeSlot* s, int nSlots, bool enable)
        : active(enable && s != nullptr && nSlots > 0) {
      if (active) {
        beginBuildSegmentsAdmissionMemo(s);
        kernelspec::beginBuildSegmentsConstSourceMemo(s, nSlots);
      }
    }
    ~Exec0AdmissionMemoGuard() {
      if (active) {
        kernelspec::endBuildSegmentsConstSourceMemo();
        endBuildSegmentsAdmissionMemo();
      }
    }
  } exec0AdmissionMemo(slots_, numSlots_,
                       executeCount_ == 0 && !hasControlFlow_ && !modeContract.isShapeInferenceOnly);

  try {
    resolveProvisionalAdmissionIfNeeded();
  } catch (const sd::graph::GraphLanePolicyViolation& violation) {
    recordPlanFailureIfMissing(Status::KERNEL_FAILURE, violation.what());
    return Status::KERNEL_FAILURE;
  }

  // A backend may require compilation before the first value-producing
  // dispatch. The plan applies that lifecycle uniformly from backend policy.
  // Re-run it after lifecycle invalidation too: a rebound external buffer can
  // leave the plan SHAPES_FROZEN with compilationDone=false, and the old
  // SLOT_BY_SLOT-only gate sent that state directly into compiled replay.
  if (backendPlanningPolicy.precompileBeforeFirstExecution &&
      !backendPlanningPolicy.deferCompilationUntilPlanFreeze &&
      shapePrePassDone_ && shapePrePassComplete_ && !planLifecycle_.compilationDone) {
    DSP_DIAG(COMPILE,
             "BACKEND_PRECOMPILE_FASTPATH: starting before first functional dispatch");
    Status backendPrecompileStatus =
        precompilePlan(externalInputs, numExternalInputs, stream);
    if (backendPrecompileStatus != Status::OK) {
      DSP_DIAG(COMPILE, "BACKEND_PRECOMPILE_FASTPATH: failed status=%s (%d)",
               dsp::dspStatusName(backendPrecompileStatus),
               static_cast<int>(backendPrecompileStatus));
      return backendPrecompileStatus;
    }
    execCtx->populateDerivedState(
        !planLifecycle_.isSlotBySlot(), executeCount_,
        static_cast<int>(graphExecutionMode_),
        backendExecutionPolicy.bypassCompiledExecution,
        backendExecutionPolicy.allowPlatformGraphReplay,
        backendExecutionPolicy.verifyCompiledExecution,
        !externalInputIsVariable_.empty(),
        executionTimingEnabled_, planLifecycle_.compilationDone,
        anySegmentNeedsWarmup(), diagnosticExecCount);
    DSP_DIAG(COMPILE,
             "BACKEND_PRECOMPILE_FASTPATH: complete segments=%d executeCount=%d",
             static_cast<int>(segments_.size()), executeCount_);
  }

  // ── SHAPE_INFERENCE_ONLY: lean shape-only path ──────────────────────────
  // When mode is GEM_SHAPE_INFERENCE_ONLY, skip compilation, graph capture,
  // phase advancement, and all post-execution lifecycle management. Just
  // propagate shapes through the graph and return output arrays with correct
  // shapes (buffers allocated but not computed).
  if (modeContract.isShapeInferenceOnly) {
    DSP_DIAG(SHAPE, "SHAPE_INFERENCE_ONLY: entering shape-only path (slots=%d)", numSlots_);
    execCtx->recordFlow(PlanExecutionContext::FlowEventType::PHASE_DISPATCH,
                         static_cast<int>(GraphExecutionMode::GEM_SHAPE_INFERENCE_ONLY));
    Status siStatus = phaseShapeInferenceOnly(
        externalInputs, numExternalInputs, stream, false);
    if (siStatus != Status::OK) {
      DSP_DIAG(SHAPE, "SHAPE_INFERENCE_ONLY: phase failed status=%s (%d)",
               dsp::dspStatusName(siStatus), static_cast<int>(siStatus));
      execCtx->endDiag(executeCount_);
      snapshotExecStats(execCtx);
      activeExecCtx_ = nullptr;
      flushDeferredSlotDeletes();
      platformEndGuard.dismiss();
      platformEndExecution(executionStatePtr, stream, planLifecycle_.isInFrozenOrReplayState(), executeCount_);
      return siStatus;
    }
    // Extract outputs — shape-only arrays are in outputSlots_
    for (int i = 0; i < numRequestedOutputs_; i++) {
      int slotIdx = requestedOutputSlotIndices_[i];
      if (slotIdx < 0 || slotIdx >= totalOutputSlots_ ||
          outputSlots_[slotIdx] == nullptr) {
        sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
            "DSP shape-only output publication rejected");
        DSP_DIAG(SHAPE,
                 "SHAPE_INFERENCE_ONLY: required output unpublished index=%d slot=%d",
                 i, slotIdx);
        snapshotExecStats(execCtx);
        activeExecCtx_ = nullptr;
        flushDeferredSlotDeletes();
        platformEndGuard.dismiss();
        platformEndExecution(executionStatePtr, stream,
                             planLifecycle_.isInFrozenOrReplayState(), executeCount_);
        return Status::BAD_OUTPUT;
      }
      requestedOutputs[i] = outputSlots_[slotIdx];
    }
    DSP_DIAG(SHAPE, "SHAPE_INFERENCE_ONLY: done, %d outputs populated", numRequestedOutputs_);
    execCtx->endDiag(executeCount_);
    snapshotExecStats(execCtx);
    activeExecCtx_ = nullptr;
    flushDeferredSlotDeletes();
    platformEndGuard.dismiss();
    platformEndExecution(executionStatePtr, stream, planLifecycle_.isInFrozenOrReplayState(), executeCount_);
    return Status::OK;
  }

  // Step 1b: Parallel precompilation of all GPU-compilable segments.
  // Skip the first frozen warmup because shapes are still being populated.
  // Also defer when processPendingExternalViewReacquire() just nulled external-fed
  // view output slots on this call: precompiling before warmup repopulates them
  // hashes nullptr outputs into SegmentEmissionIdentity, creating a second cache
  // entry for the same segment instance once warmup restores those outputs.
  // phaseCompile() itself checks planLifecycle_.compilationDone and returns immediately if already done.
  if (!planLifecycle_.compilationDone && !execCtx->isFirstFrozenWarmup && !clearedExternalViews &&
      !execCtx->forcedSlotBySlot && !ModeContract::forMode(execCtx->graphExecutionMode).isSlotBySlot) {
    phaseCompile(externalInputs, numExternalInputs);
  } else if (clearedExternalViews && !planLifecycle_.compilationDone) {
    DSP_DIAG(COMPILE,
             "phaseCompile: deferred (clearedExternalViews=1, awaiting warmup repopulation of nulled view slots)");
  }

  // Pre-dispatch corruption scan — if corruption exists before any segment
  // runs, it was introduced by external input sync, shape pre-pass, or
  // refreshStaleViewWrappers.
  if (sd::Environment::getInstance().isDebug()) {
    scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
        "BEFORE_PHASE_DISPATCH", executeCount_);
  }

  // Phase dispatch — resolved ONCE by PlanExecutionContext::resolveExecPhase(), the
  // single source of truth shared with dispatchModeName(). No scattered booleans or
  // ternaries here. WARMUP persists for the whole capture window (isFirstFrozenWarmup ==
  // shapesFrozen && anySegmentNeedsWarmup()), REPLAY once every segment has captured,
  // SLOT_BY_SLOT otherwise (forced/explicit slot-by-slot mode, or not yet frozen).
  Status phaseStatus = Status::OK;
  const PlanExecutionContext::ExecPhase execPhase = execCtx->resolveExecPhase();
  execCtx->recordFlow(PlanExecutionContext::FlowEventType::PHASE_DISPATCH,
                       execCtx->graphExecutionMode);
  DSP_DIAG(EXECUTE,
           "PHASE_RESOLVE: plan=%p %s (mode=%d inWarmup=%d replay=%d execCount=%d "
           "anySegWarmup=%d frozen=%d)",
           (void*)this, PlanExecutionContext::execPhaseName(execPhase),
           execCtx->graphExecutionMode, (int)execCtx->isFirstFrozenWarmup,
           (int)execCtx->isReplay, executeCount_, (int)anySegmentNeedsWarmup(),
           (int)planLifecycle_.isShapesFrozen());
  const bool profileExec0 = DSP_DIAG_ENABLED(TIMING) && executeCount_ == 0;
  const auto exec0DispatchT0 = profileExec0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  switch (execPhase) {
    case PlanExecutionContext::ExecPhase::WARMUP:
      phaseStatus = phaseWarmup(externalInputs, numExternalInputs, stream, &phaseStats);
      resetBuildSegmentsLiveMemoEntries();
      break;
    case PlanExecutionContext::ExecPhase::REPLAY:
      if (executeCount_ >= 1 && !frozenConstantDetectionDone_ && !planLifecycle_.isSlotBySlot()) {
        detectFrozenConstants();
        for (auto& seg : segments_) {
          seg.def.allFrozenConstants = true;
          for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
            if (!slots_[s].frozenConstantSlot()) {
              seg.def.allFrozenConstants = false;
              break;
            }
          }
        }
      }
      phaseStatus = phaseReplay(externalInputs, numExternalInputs, stream, &phaseStats);
      break;
    case PlanExecutionContext::ExecPhase::SLOT_BY_SLOT:
      phaseStatus = phaseSlotBySlot(externalInputs, numExternalInputs, stream, &phaseStats);
      break;
  }
  const auto exec0DispatchT1 = profileExec0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  DSP_DIAG(EXECUTE, "PHASE_DISPATCH: phase returned status=%s (%d)",
           dsp::dspStatusName(phaseStatus), static_cast<int>(phaseStatus));
  // Scatter is part of this execution: publish a setup/status failure through
  // the same cleanup path as a failed segment, never report a successful step.
  if (phaseStatus == Status::OK && kvScatterConfigured_) {
    phaseStatus = executeKvScatterPostExec(stream);
  }
  if (phaseStatus != Status::OK) {
    recordPlanFailureIfMissing(
        phaseStatus,
        std::string("DSP ") + PlanExecutionContext::execPhaseName(execPhase) +
            " phase returned " + dsp::dspStatusName(phaseStatus) + " (" +
            std::to_string(static_cast<int>(phaseStatus)) +
            ") without a slot or backend failure detail [planPhase=" +
            planLifecycle_.displayName() + ", executionCount=" +
            std::to_string(executeCount_) + "]");
    // Structured trace: record the error and dump the last 128 events for diagnostics.
    DSP_TRACE_ERROR(trace_, -1, -1,
                    static_cast<uint32_t>(executeCount_),
                    static_cast<uint64_t>(phaseStatus));
    dumpTrace(stderr, 128);
    execCtx->endDiag(executeCount_);
    snapshotExecStats(execCtx);
    activeExecCtx_ = nullptr;
    flushDeferredSlotDeletes();
    platformEndGuard.dismiss();
    platformEndExecution(executionStatePtr, stream, planLifecycle_.isInFrozenOrReplayState(), executeCount_);
    // Lifecycle (error-path reclamation): a failed execution leaves every
    // intermediate it allocated charged against its device's MemoryCounter.
    // Without releasing them the counters stay wedged — every later admit
    // (e.g. the lm_logits cast) fails for the rest of the process, and the
    // failing plan keeps hitting the cache so insert-time budget enforcement
    // never runs again. Passivate via the same proven release path the cache
    // eviction uses; the next cache hit reactivates and re-warms automatically.
    //
    // The one failure that must not passivate is an ADR-0145 runtime-guard
    // rejection during REPLAY. Every per-call host guard (CPU-MLIR, MLX,
    // OpenVINO, Triton's arg-table refresh, Vulkan's binding refresh) reports
    // it as BAD_PARAMS after reading this call's operand values and before the
    // compiled artifact runs: the fault is the call's data, nothing was
    // allocated, and the artifact stays valid for the next call. passivate()
    // would reset every segment's compiled state and demote the plan to
    // SLOT_BY_SLOT, turning a one-call rejection into a recompile. REPLAY
    // bounds the signal: the only other DSP source of BAD_PARAMS is
    // DeclarableOp::validateArguments' slot-structure verdict, which a plan
    // cannot first reach after every segment has already executed. Every
    // other failure, including a genuine replay fault, is reclaimed below.
    const bool replayGuardRejection = execPhase == PlanExecutionContext::ExecPhase::REPLAY &&
                                      phaseStatus == Status::BAD_PARAMS;
    if (replayGuardRejection) {
      DSP_DIAG(MEMORY,
               "EXEC_ERROR_RECLAIM SKIPPED: plan=%p exec=%d status=%d — REPLAY runtime-guard rejection "
               "of this call's operands; compiled artifacts and frozen state preserved (ADR-0145)",
               (void*)this, executeCount_, static_cast<int>(phaseStatus));
    } else {
      try {
        // Counter accounting brackets (permanent telemetry): passivate() frees the
        // plan's intermediates; the device counters MUST drop by the same amount.
        // A mismatch here is the signature of a release path that frees storage
        // without countOut — the wedge that starves every later admission.
        auto& reclaimCounter = sd::memory::MemoryCounter::getInstance();
        const LongType devBefore = reclaimCounter.allocatedDevice(0);
        const LongType dev1Before = reclaimCounter.allocatedDevice(1);
        const LongType groupBefore = reclaimCounter.allocatedGroup(sd::memory::MemoryType::DEVICE);
        const size_t reclaimed = passivate();
        const LongType devAfter = reclaimCounter.allocatedDevice(0);
        const LongType dev1After = reclaimCounter.allocatedDevice(1);
        const LongType groupAfter = reclaimCounter.allocatedGroup(sd::memory::MemoryType::DEVICE);
        DSP_DIAG(MEMORY,
                 "EXEC_ERROR_RECLAIM: plan=%p exec=%d status=%d — passivated, reclaimed ~%zuMB; "
                 "counter dev0 %lld->%lldMB dev1 %lld->%lldMB group %lld->%lldMB (freed=%zuMB)",
                 (void*)this, executeCount_, static_cast<int>(phaseStatus), reclaimed / (1024 * 1024),
                 (long long)(devBefore / (1024 * 1024)), (long long)(devAfter / (1024 * 1024)),
                 (long long)(dev1Before / (1024 * 1024)), (long long)(dev1After / (1024 * 1024)),
                 (long long)(groupBefore / (1024 * 1024)), (long long)(groupAfter / (1024 * 1024)),
                 (size_t)((devBefore - devAfter + dev1Before - dev1After) / (1024 * 1024)));
      } catch (const std::exception& reclaimErr) {
        // Never mask the original phase failure; report and continue with the
        // counters as they are (the owner of the failure already saw its detail).
        DSP_DIAG(MEMORY,
                 "EXEC_ERROR_RECLAIM FAILED: plan=%p exec=%d status=%d — passivation error, counters unchanged: %s",
                 (void*)this, executeCount_, static_cast<int>(phaseStatus), reclaimErr.what());
      }
    }
    return phaseStatus;
  }

  execCtx->tSegsDone = execCtx->now();

  platformPostSegmentPoolManagement(execCtx->frozen, execCtx->execCount);

  // ── Consistency assertions: verify slot reuse and replay integrity ───
  // These checks run after every execution to catch lifecycle bugs early.
  if (execCtx->diagVerifyEnabled) {
    int nullSlots = 0, liveSlots = 0, viewSlots = 0;
    int replaySegs = 0, slotBySlotSegsCount = 0, compilationFailedSegs = 0;
    int frozenSegs = 0, directSegs = 0, pendingSegs = 0;
    for (int i = 0; i < totalOutputSlots_; i++) {
      if (outputSlots_[i] == nullptr) { nullSlots++; }
      else {
        liveSlots++;
        auto* db = outputSlots_[i]->dataBuffer();
        if (db != nullptr && protectedWeightBuffers_.count(db) > 0) viewSlots++;
      }
    }
    for (int i = 0; i < static_cast<int>(segments_.size()); i++) {
      switch (getSegmentReplayMode(i)) {
        case REPLAY_MODE_MONOLITHIC:
        case REPLAY_MODE_COMPOSITE: replaySegs++; break;
        case REPLAY_MODE_FROZEN_CONSTANT: frozenSegs++; break;
        case REPLAY_MODE_DIRECT_COMPILED: directSegs++; break;
        case REPLAY_MODE_SLOT_BY_SLOT:
          if (segments_[i].exec.compilationFailed) compilationFailedSegs++;
          else slotBySlotSegsCount++;
          break;
        default: pendingSegs++; break;
      }
    }
    DSP_DIAG(VERIFY, "POST_EXEC exec=%d frozen=%d: slots(live=%d null=%d weightView=%d/%d) "
             "segs(replay=%d sbs=%d capFail=%d frozenConst=%d direct=%d pending=%d/%d) "
             "graphReplays=%d slotBySlot=%d",
             executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0,
             liveSlots, nullSlots, viewSlots, totalOutputSlots_,
             replaySegs, slotBySlotSegsCount, compilationFailedSegs,
             frozenSegs, directSegs, pendingSegs, (int)segments_.size(),
             phaseStats.graphReplaySegs, phaseStats.slotBySlotSegs);
  }

  // Delivery must not replace internal views: capture may already own their
  // producer addresses. platformGetOutputForDevice0 detaches requested views
  // into plan-owned delivery storage, leaving outputSlots_ replay-stable.
  for (int i = 0; i < numRequestedOutputs_; i++) {
    int slotIdx = requestedOutputSlotIndices_[i];
    if (slotIdx < 0 || slotIdx >= totalOutputSlots_) {
      const char* message =
          "DSP output publication rejected: requested output has no valid native slot";
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(message);
      DSP_DIAG(EXECUTE,
               "OUTPUT_UNRESOLVED: requestedOutput[%d] slotIdx=%d "
               "execCount=%d planPhase=%s",
               i, slotIdx, executeCount_, planLifecycle_.displayName());
      return Status::BAD_OUTPUT;
    }

    NDArray* outArr = outputSlots_[slotIdx];
    if (outArr == nullptr) {
      if (hasControlFlow_ && slotIsDead_ != nullptr &&
          slotIdx < slotIsDeadSize_ && slotIsDead_[slotIdx]) {
        requestedOutputs[i] = nullptr;
        continue;
      }
      const char* message =
          "DSP output publication rejected: required output slot was not populated";
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(message);
      DSP_DIAG(EXECUTE,
               "OUTPUT_UNPUBLISHED: requestedOutput[%d] slot=%d "
               "execCount=%d planPhase=%s",
               i, slotIdx, executeCount_, planLifecycle_.displayName());
      return Status::BAD_OUTPUT;
    }

    // Lifecycle validation: catch corrupted output slots before returning to Java
    uintptr_t addr = reinterpret_cast<uintptr_t>(outArr);
    if (addr < 0x10000) {
      char msg[512];
      snprintf(msg, sizeof(msg),
               "DSP LIFECYCLE ERROR: requestedOutput[%d] from outputSlots_[%d] "
               "is a stale/freed pointer %p. execCount=%d planPhase=%s",
               i, slotIdx, (void*)outArr, executeCount_, planLifecycle_.displayName());
      THROW_EXCEPTION(msg);
    }
    // Validate the array's shape info is not corrupted
    if (!outArr->hasValidShapeInfo()) {
      char msg[512];
      snprintf(msg, sizeof(msg),
               "DSP LIFECYCLE ERROR: requestedOutput[%d] from outputSlots_[%d] "
               "has invalid shapeInfo (use-after-free or corruption). "
               "NDArray=%p execCount=%d planPhase=%s",
               i, slotIdx, (void*)outArr, executeCount_, planLifecycle_.displayName());
      THROW_EXCEPTION(msg);
    }

    // Detach requested views and migrate secondary-device outputs for delivery.
    // Keep the original internal buffer in outputSlots_ for the next execution;
    // Java borrows the plan-owned delivery copy while filling its own result array.
    requestedOutputs[i] = platformGetOutputForDevice0(outArr, slotIdx, i);
    if (requestedOutputs[i] == nullptr) {
      const char* message =
          "DSP output publication rejected: device output migration returned null";
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(message);
      DSP_DIAG(EXECUTE, "OUTPUT_MIGRATION_FAILED: requestedOutput[%d] slot=%d", i, slotIdx);
      return Status::BAD_OUTPUT;
    }
  }

  // Diagnostic: dump requested output slot info and argmax for logits comparison.
  // Uses execCtx->diagVerifyEnabled (precomputed at entry) instead of re-checking
  // DSP_DIAG_ENABLED(VERIFY) && withinExecLimit() at every diagnostic site.
  if (execCtx->diagVerifyEnabled) {
    for (int i = 0; i < numRequestedOutputs_; i++) {
      int slotIdx = requestedOutputSlotIndices_[i];
      if (requestedOutputs[i] != nullptr) {
        auto* arr = requestedOutputs[i];
        DSP_DIAG_SLOT(VERIFY, slotIdx,
            "reqOut[%d] len=%lld dt=%d rank=%d order=%c",
            i, (long long)arr->lengthOf(), (int)arr->dataType(), arr->rankOf(),
            arr->ordering());
        // Only inspect an existing host mirror; VERIFY diagnostics must not
        // materialize primary storage on frozen replay buffers.
        if (arr->dataType() == FLOAT32 && arr->lengthOf() > 0) {
          auto* db = arr->dataBuffer();
          auto* primary = db != nullptr ? db->primary() : nullptr;
          if (primary != nullptr) {
            auto* buf = reinterpret_cast<float*>(primary);
            auto len = arr->lengthOf();
            float vMin = buf[0];
            for (sd::LongType vi = 1; vi < len; vi++) { if (buf[vi] < vMin) vMin = buf[vi]; }
            DSP_DIAG_SLOT(VERIFY, slotIdx,
                "reqOut[%d] VALUES min=%.6f first4=[%.4f,%.4f,%.4f,%.4f]",
                i, vMin,
                len > 0 ? buf[0] : 0.f, len > 1 ? buf[1] : 0.f,
                len > 2 ? buf[2] : 0.f, len > 3 ? buf[3] : 0.f);
          } else {
            DSP_DIAG_SLOT(VERIFY, slotIdx,
                "reqOut[%d] VALUES skipped (no host primary; special=%p frozen=%d)",
                i,
                db != nullptr ? db->special() : nullptr,
                db != nullptr && db->isFrozenPlanRegistered() ? 1 : 0);
          }
        }
        platformDumpLogitsArgmax(executeCount_, stream);
      } else {
        DSP_DIAG_SLOT(VERIFY, slotIdx, "reqOut[%d] nullptr", i);
      }
    }
  }

  // Log execution summary with segment dispatch breakdown and sync state
  execCtx->logExecutionSummary(executeCount_);

  execCtx->tOutputsDone = execCtx->now();

  // Step 4: No flush needed — arrays persist (one array per slot)
  execCtx->tFlushDone = execCtx->now();

  // Log plan-owned array count and total GPU allocation
  DSP_DIAG(MEMORY, "DSP_EXEC_END execCount=%d: planOwnedArrays=%d totalSlots=%d",
            executeCount_, (int)planOwnedArrays_.size(), totalOutputSlots_);

  // Track execution count for shapes-frozen optimization.
  //
  // Assertion 5: Execution count monotonicity.
  // executeCount_ must only increase during active execution. A value that is
  // not strictly greater than the pre-increment value indicates corruption —
  // either a race (two threads executing the same plan), an integer overflow,
  // or a bug that resets the count mid-execution without going through the
  // intentional reset path (releaseGpuIntermediates teardown path).
  //
  // NOTE: intentional resets (executeCount_ = 0) happen in
  // releaseGpuIntermediates() (teardown) BEFORE execute() is called, so this
  // assertion NEVER fires at that site. It only fires if the count goes backward
  // DURING a call to execute(), which is always a bug.
  if (planLifecycle_.isShapesFrozen() || planLifecycle_.isReplaying()) {
    int prevCount = executeCount_;
    incrementExecuteCount("execute");
    // Post-increment sanity: new value must be exactly prevCount+1.
    // If not, something corrupted the field during this execute() call.
    if (executeCount_ != prevCount + 1) {
      DSP_DIAG(EXECUTE,
               "EXEC_COUNT_MONOTONICITY_VIOLATION: expected %d got %d "
               "(shapesFrozen=%d planPhase=%s) — possible concurrent execution or "
               "mid-execute reset",
               prevCount + 1, executeCount_,
               planLifecycle_.isShapesFrozen() ? 1 : 0, planLifecycle_.displayName());
      REQUIRE_TRUE(false, 0,
                   "EXEC_COUNT_MONOTONICITY: executeCount_ expected %d but got %d.",
                   prevCount + 1, executeCount_);
    }
    DSP_DIAG(EXECUTE, "EXEC_COUNT_INCREMENT: %d -> %d shapesFrozen=%d",
             prevCount, executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0);
    execCtx->recordFlow(PlanExecutionContext::FlowEventType::EXEC_COUNT_INC,
                         prevCount, executeCount_);
  }

  // Re-classify slot ownership after the first frozen execution (capture step).
  // Capture execution may replace slot arrays, invalidating compile-time
  // ownership classification. Re-classify so lifecycle validation passes.
  if ((planLifecycle_.isShapesFrozen() || planLifecycle_.isReplaying()) && executeCount_ == 2 && slotOwnership_ != nullptr && outputSlots_ != nullptr) {
    // Drop the complete old relation graph first. Resetting and rebuilding one
    // slot at a time can decrement a parent's freshly rebuilt viewRefCount when
    // a later child still carries its previous parent relation.
    for (int i = 0; i < totalOutputSlots_; i++) {
      slotOwnership_[i].reset();
    }
    for (int i = 0; i < totalOutputSlots_; i++) {
      if (outputSlots_[i] == nullptr) continue;
      classifyAndUpdateOwnership(
          slotOwnership_[i], outputSlots_[i], i,
          externalInputs, numExternalInputs,
          outputSlots_, totalOutputSlots_,
          slotOwnership_);
    }
  }

  auto captureFrozenSnapshotIfReady = [&]() {
    if (!planLifecycle_.isReplaying()) return;
    if (frozenSnapshot_.valid) return;
    snapshotInvalidatedSlots_.clear();

#if defined(SD_CUDA) || (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN)
    evictFrozenWeightPrimaryBuffers(
        lifecycleExternalInputPtrs, numExternalInputs,
        externalInputIsVariable_, externalInputIsPlaceholder_,
        protectedWeightBuffers_);
#endif

    frozenSnapshot_.capture(outputSlots_, totalOutputSlots_,
                             lifecycleExternalInputPtrs, numExternalInputs);
    // Null out snapshot entries for transient VIEW_OF_WEIGHT slots whose
    // underlying DataBuffer is a placeholder (not in protectedWeightBuffers_).
    // These views are refreshed each call by slot-exec, so the captured
    // pointers/identity are not authoritative and must be skipped in validate().
    // Pass the RAW externalInputs (not lifecycleExternalInputPtrs) because
    // lifecycleExternalInputPtrs has placeholder entries nulled out by
    // refreshLifecycleExternalInputs(). pruneTransientViewSlots needs to
    // see placeholder DataBuffers to detect slots that alias them.
    frozenSnapshot_.pruneTransientViewSlots(slotOwnership_, protectedWeightBuffers_,
                                              externalInputs, numExternalInputs);

    // Dynamic output slots are intentionally mutable during frozen execution:
    // their buffers may be replaced by plan-internal control/value-shape
    // updates, and they are excluded from addFrozenRef()/frozen fast-path
    // assumptions. Skip them in the frozen snapshot so lifecycle validation
    // continues to enforce pointer stability only for replay-stable outputs.
    if (frozenSnapshot_.slotDataBuffers != nullptr && outputSlots_ != nullptr) {
      std::vector<bool> dynOutputSlot(totalOutputSlots_, false);
      for (int s = 0; s < numSlots_; s++) {
        // FROZEN_CONSTANT slots are never dynamic for snapshot purposes —
        // their buffers must remain stable since they're skipped during execution.
        if (!slots_[s].flags.isDynamicShape || slots_[s].frozenConstantSlot()) continue;
        for (int o = 0; o < slots_[s].wiring.numOutputs; o++) {
          const int oi = slots_[s].wiring.outputSlotIndices[o];
          if (oi >= 0 && oi < totalOutputSlots_) {
            dynOutputSlot[oi] = true;
          }
        }
      }

      // A view aliases its source's storage, so a view over a dynamic slot is
      // as mutable as that slot. When the upstream count changes, the source
      // buffer is replaced, or on a cross-device consumer its migrated copy is
      // (migrationBuffers_ allocates a new copy for each new length), and the
      // view is re-minted over the new storage. Treat such views as dynamic
      // too, so validation does not report the re-mint as ownership drift.
      // Slots are in execution order, so one forward pass covers view chains.
      int viewOfDynamicSlots = 0;
      for (int s = 0; s < numSlots_; s++) {
        const auto& slot = slots_[s];
        if (!slot.slotPhase.isViewProducer || slot.frozenConstantSlot()) continue;
        if (slot.wiring.numInputs < 1 || slot.wiring.inputSourceIndices == nullptr) continue;
        const int src = slot.wiring.inputSourceIndices[0];
        if (src < 0 || src >= totalOutputSlots_ || !dynOutputSlot[src]) continue;
        for (int o = 0; o < slot.wiring.numOutputs; o++) {
          const int oi = slot.wiring.outputSlotIndices[o];
          if (oi >= 0 && oi < totalOutputSlots_ && !dynOutputSlot[oi]) {
            dynOutputSlot[oi] = true;
            viewOfDynamicSlots++;
          }
        }
      }

      if (viewOfDynamicSlots > 0) {
        DSP_DIAG(MEMORY,
            "LIFECYCLE: %d view output slot(s) over dynamic sources treated as dynamic",
            viewOfDynamicSlots);
      }

      // A fused elementwise chain writes only the LAST chain slot's output.
      // Earlier members keep private buffers the fused kernel never writes
      // (see fused-chain-member in slotexec), and the fused path replaces one
      // an unfused run left in its eager shape. They are not stable storage:
      // snapshotting them as frozen outputs reports that replacement as drift.
      // Keep lifecycle validation on the canonical tail output slot and prune
      // the member outputs.
      std::vector<bool> fusedChainAliasOutputSlot(totalOutputSlots_, false);
      for (int s = 0; s < numSlots_; s++) {
        const auto& slot = slots_[s];
        if (slot.fusedChain.fusedChainLength <= 1) continue;

        const int lastChainIdx = slot.fusedChain.fusedChainLength - 1;
        const int lastSlotIdx = slot.fusedChain.fusedChainSlots[lastChainIdx];
        if (lastSlotIdx < 0 || lastSlotIdx >= numSlots_) continue;
        const int lastOutputSlotIdx = slots_[lastSlotIdx].wiring.numOutputs > 0
                                          ? slots_[lastSlotIdx].wiring.outputSlotIndices[0]
                                          : -1;

        for (int ci = 0; ci < lastChainIdx; ci++) {
          const int memberSlotIdx = slot.fusedChain.fusedChainSlots[ci];
          if (memberSlotIdx < 0 || memberSlotIdx >= numSlots_) continue;
          if (slots_[memberSlotIdx].wiring.numOutputs <= 0) continue;
          const int oi = slots_[memberSlotIdx].wiring.outputSlotIndices[0];
          if (oi >= 0 && oi < totalOutputSlots_ && oi != lastOutputSlotIdx) {
            fusedChainAliasOutputSlot[oi] = true;
          }
        }
      }

      auto clearSnapshotSlot = [&](int i) {
        if (frozenSnapshot_.slotGpuAddresses != nullptr) frozenSnapshot_.slotGpuAddresses[i] = nullptr;
        frozenSnapshot_.slotDataBuffers[i] = nullptr;
        if (frozenSnapshot_.slotDeviceIds != nullptr) frozenSnapshot_.slotDeviceIds[i] = -1;
        if (frozenSnapshot_.slotPrimaryAddresses != nullptr) frozenSnapshot_.slotPrimaryAddresses[i] = nullptr;
        if (frozenSnapshot_.slotShapeInfoAddresses != nullptr) frozenSnapshot_.slotShapeInfoAddresses[i] = nullptr;
        if (frozenSnapshot_.slotNDArrayIdentity != nullptr) frozenSnapshot_.slotNDArrayIdentity[i] = nullptr;
        if (frozenSnapshot_.slotBufferOffsets != nullptr) frozenSnapshot_.slotBufferOffsets[i] = 0;
        if (frozenSnapshot_.slotLengths != nullptr) frozenSnapshot_.slotLengths[i] = 0;
        if (frozenSnapshot_.slotActualityFlags != nullptr) frozenSnapshot_.slotActualityFlags[i] = 0;
        if (frozenSnapshot_.slotOrderings != nullptr) frozenSnapshot_.slotOrderings[i] = 0;
      };

      int prunedDynamicSlots = 0;
      for (int i = 0; i < totalOutputSlots_; i++) {
        if (!dynOutputSlot[i] || frozenSnapshot_.slotDataBuffers[i] == nullptr) continue;
        clearSnapshotSlot(i);
        prunedDynamicSlots++;
      }

      if (prunedDynamicSlots > 0) {
        DSP_DIAG(MEMORY,
            "LIFECYCLE: pruned %d dynamic output slot(s) from frozen snapshot",
            prunedDynamicSlots);
      }

      int prunedFusedAliasSlots = 0;
      for (int i = 0; i < totalOutputSlots_; i++) {
        if (!fusedChainAliasOutputSlot[i] || frozenSnapshot_.slotDataBuffers[i] == nullptr) continue;
        clearSnapshotSlot(i);
        prunedFusedAliasSlots++;
      }

      if (prunedFusedAliasSlots > 0) {
        DSP_DIAG(MEMORY,
            "LIFECYCLE: pruned %d fused-chain alias output slot(s) from frozen snapshot",
            prunedFusedAliasSlots);
      }

      // Delivery copies are separate from outputSlots_. Keep their actual
      // internal producer/view bindings under snapshot validation.
    }

    DSP_DIAG(EXECUTE, "LIFECYCLE: captured buffer pointer snapshot (%d slots, %d extInputs)",
             totalOutputSlots_, numExternalInputs);
    {
      int ts = sd::graph::DspDiagnostics::getInstance().traceSlot();
      if (ts >= 0 && ts < totalOutputSlots_ && outputSlots_[ts] != nullptr) {
        // Read-only inspection: specialBuffer() may sync/migrate on CUDA; the
        // snapshot capture itself must not perturb buffer residency.
        auto* snapDb = outputSlots_[ts]->dataBuffer();
        void* snapBase = snapDb != nullptr ? snapDb->special() : nullptr;
        void* snapBuf = snapBase != nullptr
            ? static_cast<void*>(static_cast<int8_t*>(snapBase)
                                 + outputSlots_[ts]->offset() * outputSlots_[ts]->sizeOfT())
            : nullptr;
        DSP_DIAG(MEMORY, "SNAPSHOT_SLOT_%d: arr=%p db=%p special=%p len=%lld",
                 ts, (void*)outputSlots_[ts], (void*)snapDb,
                 snapBuf,
                 (long long)outputSlots_[ts]->lengthOf());
      }
    }
  };

  // ── Plan-level phase advancement ───────────────────────────────────────────
  // Phase transitions are automatic based on observed stability.
  // postFreezeExecCount increments here and advancePlanPhase() handles the
  // transitions. Snapshot capture is deferred until the END of the execution,
  // after post-warmup compile/fusion has finished mutating slot buffers.
  if (planLifecycle_.isShapesFrozen() || planLifecycle_.isReplaying()) {
    planLifecycle_.recordPostFreezeExec();
    advancePlanPhase();
  }

  // Auto-seal: after a successful slot-by-slot pass with no explicit freeze,
  // transition the plan in-place to SHAPES_FROZEN. No re-warmup — the slot-by-slot
  // pass we just finished populated slot shape caches and segment execution counts,
  // so platformPrecompileSegments can run directly against the current state. This
  // seals compilation exactly once per plan lifetime so the mid-execution compile
  // counter reflects real post-seal Triton compiles going forward. The eager
  // precompile gate below then calls phaseCompile.
  //
  // Applies to every mode EXCEPT GEM_SLOT_BY_SLOT and GEM_SHAPE_INFERENCE_ONLY.
  // For explicit modes like GEM_TRITON / GEM_NVRTC_JIT / GEM_CUDA_GRAPHS, the Java
  // side does NOT propagate shapesFrozen (see DynamicShapePlanExecutor.applySettingsIfNewHandle
  // comment at line 1248+) — the C++ plan owns its own frozen-state transition. Without
  // this seal, planLifecycle_.isShapesFrozen() stays false, executeCount_ never increments (guarded at
  // line 1476), phaseCompile defers (requires executeCount_>=1), and
  // platformShouldUseGraph returns false — forcing every segment to run slot-by-slot
  // for the life of the plan.
  //
  // GEM_EMULATED_REPLAY (CPU without graph backends) has isSlotBySlot=true in its
  // ModeContract for execution dispatch, but MUST still participate in auto-seal so
  // the plan lifecycle advances to SHAPES_FROZEN. The old guard (!explicitSlotBySlot)
  // conflated "slot-by-slot execution" with "never advance lifecycle" — the check
  // below distinguishes them by testing the actual mode, not the contract property.
  const bool neverAutoSeal = execCtx->forcedSlotBySlot ||
      graphExecutionMode_ == GraphExecutionMode::GEM_SLOT_BY_SLOT ||
      graphExecutionMode_ == GraphExecutionMode::GEM_SHAPE_INFERENCE_ONLY;
  // Set when AUTO_SEAL kept the warmup segments (and whatever the warmup
  // dispatch compiled into them); checked once frozen constants are known.
  bool autoSealKeptSegments = false;
  const auto exec0AutoSealT0 = profileExec0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (!planLifecycle_.compilationDone && !planLifecycle_.isShapesFrozen() &&
      !planLifecycle_.isReplaying() && !neverAutoSeal &&
      planLifecycle_.isSlotBySlot()) {
    int oldExecCount = executeCount_;
    int oldSegCount = static_cast<int>(segments_.size());
    DSP_DIAG(COMPILE,
             "AUTO_SEAL: in-place transition SLOT_BY_SLOT -> SHAPES_FROZEN "
             "(mode=%d segs=%d extInputs=%d executeCount=%d)",
             static_cast<int>(graphExecutionMode_),
             oldSegCount, numExternalInputs, executeCount_);
    execCtx->recordFlow(PlanExecutionContext::FlowEventType::PHASE_TRANSITION,
                         planLifecycle_.toLegacyCode(), static_cast<int>(PlanPhase::SHAPES_FROZEN));
    // legacy sync
    // An unchanged segmentation keeps the warmup segments: the graph-backend
    // artifact the warmup dispatch compiled for these shapes stays usable, so
    // phaseCompile does not build the same segment a second time.
    const bool resegmented = resegmentForFreeze(/*allowCaptureMemoryBudget=*/true,
                                                /*forceRebuild=*/false,
                                                &autoSealKeptSegments);
    int newSegCount = static_cast<int>(segments_.size());
    execCtx->recordFlow(PlanExecutionContext::FlowEventType::RESEGMENT, oldSegCount, newSegCount);
    // The resegment may have dissolved a fused chain whose in-place members wrote
    // arrays of their own during warmup (settleInPlaceFusionToWarmup).
    settleInPlaceFusionToWarmup(slots_, numSlots_, outputSlots_, totalOutputSlots_, "AUTO_SEAL");
    planLifecycle_.freezeShapes();
    if (executeCount_ < 1) executeCount_ = 1;

    // A post-warmup rebuild creates fresh GraphSegment records whose execution
    // counters start at zero, even though this execute() just warmed the plan
    // for the current shapes. Restore that readiness before the eager compiler
    // seal; otherwise newly split capture segments are skipped. Shared with
    // phaseFreeze() and the ADR-0141 case-4 provisional catch-up so every
    // resegment-after-freeze site performs the identical fixup (including
    // disableFusedChainsAcrossSegmentBoundaries, which this call site did not
    // previously run).
    if (resegmented) {
      applyPostResegmentRestoration(/*warmupAlreadyRanThisCall=*/true, "AUTO_SEAL");
    }

    replacePlanFrozenRefsForCurrentState(
        this, "AUTO_SEAL", slots_, numSlots_, protectedWeightBuffers_,
        callerPlaceholderBuffers(lastExternalInputRecords_, externalInputIsPlaceholder_,
                                 placeholderStagingBuffers_, numExternalInputs_,
                                 deviceStagingBuffers_),
        outputSlots_, totalOutputSlots_, frozenProtectedRefBuffers_, frozenOutputRefBuffers_);
    execCtx->recordFlow(PlanExecutionContext::FlowEventType::AUTO_SEAL_FIRED,
                         oldExecCount, executeCount_);

    // Auto-seal mutated planLifecycle_ and executeCount_ — the derived state
    // snapshot taken at execute() entry is now stale. Re-derive so downstream
    // phase dispatch, sync gates, and diagnostic checks see the sealed state.
    execCtx->populateDerivedState(
        !planLifecycle_.isSlotBySlot(), executeCount_,
        static_cast<int>(graphExecutionMode_),
        backendExecutionPolicy.bypassCompiledExecution,
        backendExecutionPolicy.allowPlatformGraphReplay,
        backendExecutionPolicy.verifyCompiledExecution,
        !externalInputIsVariable_.empty(),
        executionTimingEnabled_,
        planLifecycle_.compilationDone,
        anySegmentNeedsWarmup(), diagnosticExecCount);
    execCtx->recordFlow(PlanExecutionContext::FlowEventType::DERIVED_STATE_REFRESH,
                         executeCount_, planLifecycle_.isShapesFrozen() ? 1 : 0);
  }

  // Frozen constant detection MUST run AFTER auto-seal (which sets planLifecycle_.isShapesFrozen()
  // and executeCount_) but BEFORE Triton precompilation. detectFrozenConstants()
  // gates on executeCount_ >= 1 (at least one warmup has populated slot outputs) and
  // !frozenConstantDetectionDone_ (so it runs exactly once per markExternalInputVariable epoch).
  // It marks shape_of and other constant-producing slots as FROZEN_CONSTANT. The
  // Triton IR builder checks frozenConstantSlot() and skips these slots —
  // preventing the compiled kernel from overwriting frozen constant device buffers
  // during graph replay. If precompilation runs first, the Triton kernel includes
  // frozen constant ops, and replay corrupts their device data.
  detectFrozenConstants();
  if (autoSealKeptSegments) {
    dropSegmentsCompiledBeforeFrozenConstants("AUTO_SEAL");
  }

  // Update allFrozenConstants flag on each segment now that frozen constant
  // detection has run. Segments where EVERY slot is a frozen constant need no
  // capture or execution — their outputs are already populated from warmup.
  {
    int frozenConstSegCount = 0;
    for (auto& seg : segments_) {
      seg.def.allFrozenConstants = true;
      for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
        if (!slots_[s].frozenConstantSlot()) {
          seg.def.allFrozenConstants = false;
          break;
        }
      }
      if (seg.def.allFrozenConstants) frozenConstSegCount++;
    }
    if (frozenConstSegCount > 0) {
      DSP_DIAG(SEGMENT, "Post-freeze: %d of %d segments are all-frozen-constants "
               "(will skip capture and execution)",
               frozenConstSegCount, static_cast<int>(segments_.size()));
    }
  }

  // Eager precompilation: after warmup (executeCount_ just became 1), all shapes
  // are populated in outputSlots_. Compile all Triton modules now so the 2nd
  // execute() goes straight to replay instead of blocking on compilation.
  // planLifecycle_.compilationDone gate ensures this only happens once per plan lifecycle.
  //
  // GEM_EMULATED_REPLAY has isSlotBySlot=true in ModeContract (for execution dispatch)
  // but must still receive a compilation seal so isCompilationSealed() returns true.
  // The old guard (!explicitSlotBySlot) conflated "slot-by-slot execution" with
  // "never seal" — use !neverAutoSeal instead, which only excludes true GEM_SLOT_BY_SLOT
  // and GEM_SHAPE_INFERENCE_ONLY.
  const auto exec0PreCompileT0 = profileExec0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (!planLifecycle_.compilationDone && !planLifecycle_.isSlotBySlot() && executeCount_ == 1 && !neverAutoSeal) {
    execCtx->recordFlow(PlanExecutionContext::FlowEventType::PHASE_COMPILE,
                         static_cast<int>(segments_.size()));
#ifdef SD_CUDA
    probePhaseCompileOutputs(requestedOutputs, requestedOutputSlotIndices_, numRequestedOutputs_,
                             stream, executeCount_, "before-phaseCompile");
#endif
    phaseCompile(externalInputs, numExternalInputs);
#ifdef SD_CUDA
    probePhaseCompileOutputs(requestedOutputs, requestedOutputSlotIndices_, numRequestedOutputs_,
                             stream, executeCount_, "after-phaseCompile");
#endif

    // Triton compilation internally captures CUDA graphs on DSP-managed
    // streams (tl_dspExecutionStream, tl_dspGapStream). If the capture was
    // aborted or endCapture was not called, the stream remains in capture
    // mode. Subsequent operations on OTHER streams that access pool-allocated
    // memory from the capturing stream's pool will fail with
    // cudaErrorStreamCaptureImplicit (901). Check ALL DSP streams and end
    // any stale capture before entering the replay phase.
    {
      // Check execution stream (passed by Java). `stream` is a STREAM-POINTER
      // (cudaStream_t*); dspEndStaleCapture consumes a STREAM-VALUE — convert first.
      if (stream != nullptr) sd::graph::dspEndStaleCapture(sd::graph::dspStreamPtrToValue(stream), "execution");
      // Check default LaunchContext stream
      {
        void* defaultStream = sd::graph::dspGetLcDefaultStream();
        if (defaultStream != nullptr) sd::graph::dspEndStaleCapture(defaultStream, "default");
      }
      // Check DSP-managed streams (Triton compilation targets)
      sd::graph::dspEndStaleCapture(sd::graph::dspGetExecutionStream(), "tl_dspExecutionStream");
      sd::graph::dspEndStaleCapture(sd::graph::dspGetGapStream(), "tl_dspGapStream");
      sd::graph::dspEndStaleCapture(sd::graph::dspGetGraphCaptureStream(), "tl_graphCaptureStream");
    }
  }

  if (profileExec0) {
    const auto exec0End = std::chrono::steady_clock::now();
    const double dispatchMs = std::chrono::duration<double, std::milli>(exec0DispatchT1 - exec0DispatchT0).count();
    const double midMs = std::chrono::duration<double, std::milli>(exec0AutoSealT0 - exec0DispatchT1).count();
    const double autoSealMs = std::chrono::duration<double, std::milli>(exec0PreCompileT0 - exec0AutoSealT0).count();
    const double compileMs = std::chrono::duration<double, std::milli>(exec0End - exec0PreCompileT0).count();
    const double totalMs = std::chrono::duration<double, std::milli>(exec0End - exec0DispatchT0).count();
    DSP_DIAG(TIMING,
             "exec0_profile slots=%d segs=%d total_ms=%.2f dispatch_ms=%.2f mid_ms=%.2f autoSeal_ms=%.2f compile_ms=%.2f",
             numSlots_, static_cast<int>(segments_.size()), totalMs, dispatchMs, midMs, autoSealMs, compileMs);
  }
  platformDetectAndPrepareBatchedGemm(externalInputs, numExternalInputs, stream);

  // Adaptive segment splitting (GPU only): if a segment's shape key
  // changes for consecutive executions, split it at the midpoint.
  platformMaybeSplitIfEnabled();

  // Capture the frozen snapshot only after ALL post-warmup mutation has
  // completed AND the plan has reached REPLAYING. SHAPES_FROZEN still
  // allows legitimate pointer churn while segments converge on steady-state
  // allocations, so the baseline must be taken only once pointer stability is
  // actually observed.
  captureFrozenSnapshotIfReady();

  // Print timing breakdown via execution context timing points
  if (execCtx->timingEnabled) {
    auto segMs = std::chrono::duration_cast<std::chrono::microseconds>(execCtx->tSegsDone - execCtx->t0).count();
    auto outMs = std::chrono::duration_cast<std::chrono::microseconds>(execCtx->tOutputsDone - execCtx->tSegsDone).count();
    auto flushMs = std::chrono::duration_cast<std::chrono::microseconds>(execCtx->tFlushDone - execCtx->tOutputsDone).count();
    auto totalMs = std::chrono::duration_cast<std::chrono::microseconds>(execCtx->tFlushDone - execCtx->t0).count();
    DSP_DIAG(TIMING, "segments=%lldus outputs=%lldus flush=%lldus total=%lldus (%d segs, %d slots) | graph=%lldus(%d segs/%d slots) sbs=%lldus(%d segs/%d slots)",
             segMs, outMs, flushMs, totalMs,
             static_cast<int>(segments_.size()), numSlots_,
             phaseStats.graphReplayUs, phaseStats.graphReplaySegs, phaseStats.graphReplaySlots,
             phaseStats.slotBySlotUs, phaseStats.slotBySlotSegs, phaseStats.slotBySlotSlots);
  }

  // End DSP diagnostic step + cross-stream sync + DspStreamGuard cleanup.
  // execCtx->endDiag() is safe to call even if already ended by an early return path.
  execCtx->endDiag(executeCount_);

  // Snapshot per-execution stats from PlanExecutionContext before clearing it.
  snapshotExecStats(execCtx);

  activeExecCtx_ = nullptr;
  flushDeferredSlotDeletes();

  // REDZONE GUARD: verify outputSlots_ redzones after every execution. The first
  // exec whose check fails brackets the corrupting write to the exec that just
  // ran; lastOkExec pins the last clean boundary. Permanent diagnostics.
  if (outputSlotsRedzoneRaw_ != nullptr) {
    constexpr size_t kRedzone = 64;
    constexpr uint8_t kMagic = 0xA5;
    const uint8_t* front = outputSlotsRedzoneRaw_;
    const uint8_t* back = outputSlotsRedzoneRaw_ + kRedzone + outputSlotsRedzoneBytes_;
    bool ok = true;
    for (size_t i = 0; i < kRedzone && ok; i++) {
      if (front[i] != kMagic || back[i] != kMagic) ok = false;
    }
    if (!ok) {
      DSP_DIAG(MEMORY,
               "REDZONE_VIOLATION_MIDRUN: plan=%p exec=%d lastOkExec=%d — "
               "outputSlots_ redzone clobbered during THIS execution",
               (void*)this, executeCount_, outputSlotsRedzoneLastOkExec_);
    } else {
      outputSlotsRedzoneLastOkExec_ = executeCount_;
    }
  }

  platformEndGuard.dismiss();  // Normal exit — call manually, don't double-call from destructor
  platformEndExecution(executionStatePtr, stream, planLifecycle_.isInFrozenOrReplayState(), executeCount_);
  executionStatePtr = nullptr;

  return Status::OK;
}

// ─── Steady-State Fast Path ─────────────────────────────────────────────────
//
// executeSteadyState() is the hot-path replacement for execute() during
// autoregressive decode. It eliminates ~200ms of per-step CPU overhead by
// skipping ALL validation, lifecycle checks, and diagnostic instrumentation.
//
// The full execute() performs per step:
//   - detectClosedBuffers (scans all 2700+ slots)
//   - External input validation (per-array DataBuffer checks)
//   - Lifecycle external inputs filtering (vector alloc + scan)
//   - refreshStaleViewWrappersInSegment (all segments x slots)
//   - validateLifecycleForPhase (scans all slots)
//   - frozenSnapshot transitions (scans all slots)
//   - REPLAYING segment validation (checks all segments)
//   - Post-exec consistency assertions (scans all slots)
//   - Ownership reclassification (only useful at execCount==2)
//   - Phase advancement (only useful during transitions)
//
// executeSteadyState() skips ALL of the above and goes directly to:
//   platformBeginExecution -> phaseReplay -> outputs -> executeCount_++ -> platformEndExecution
//
// SAFETY: The caller (autoregressive_decode.cu) ensures the plan has been
// through full execute() for the first few steps, validating correctness.
// By step 4+, if the plan had any lifecycle issues, they would have been
// caught. The steady-state path trusts that the plan is healthy.

// executeSteadyState() gates, shared with steadyStateFastPathReady() so the
// in-place commit guarantee cannot drift from the path actually taken.
static bool steadyStateDelegatesToOrderedExecuteFor(GraphExecutionMode mode,
                                                    const GraphBackendExecutionPolicy& policy,
                                                    bool dynamicSegmentBoundaries) {
  return ModeContract::forMode(mode).isSlotBySlot || policy.bypassCompiledExecution ||
         dynamicSegmentBoundaries;
}

bool NativeDynamicShapePlan::steadyStateDelegatesToOrderedExecute(
    const GraphBackendExecutionPolicy& policy) const {
  return steadyStateDelegatesToOrderedExecuteFor(graphExecutionMode_, policy,
                                                 hasDynamicSegmentBoundaries_);
}

bool NativeDynamicShapePlan::steadyStateReplayEligible(
    const GraphBackendExecutionPolicy& policy) const {
  const bool opSanityActive =
      Environment::getInstance().dsp().diagnosticsNativeDump() &&
      DspDiagnostics::getInstance().isEnabled(DSP_DIAG_VERIFY);
  return planLifecycle_.isReplaying() && executeCount_ >= 4 &&
         !policy.verifyCompiledExecution && !opSanityActive;
}

bool NativeDynamicShapePlan::steadyStateFastPathReady() {
  const GraphBackendExecutionPolicy policy = getResolvedGraphBackendExecutionPolicy();
  return !steadyStateDelegatesToOrderedExecute(policy) && steadyStateReplayEligible(policy);
}

Status NativeDynamicShapePlan::executeSteadyState(
    NDArray** externalInputs, int numExternalInputs,
    NDArray** requestedOutputs, int numRequestedOutputs,
    void* stream, const std::vector<bool>* deliverOutputs) {

  // First: a second thread must be refused before anything below touches plan state. The
  // delegated execute() below nests on this thread and is admitted.
  ExecutionOwnerScope executionOwner(this);
  if (!executionOwner.admitted())
    return refuseConcurrentExecution("executeSteadyState", executionOwner.owner());

  // Outermost exit publishes and clears the random generator binding; the delegated
  // execute() below nests inside this scope.
  RandomBindingScope randomBindingScope(this);
  // This existing execution-nesting scope also distinguishes a steady-state
  // call delegated to execute(). Failed entry validation must stale old receipts,
  // while a nested delegate must not manufacture a second invocation.
  if (randomBindingDepth_ == 1) ++invocationGeneration_;
  requireRandomBindingForExecution();
  noteExecutionEntryRandomState(Environment::getInstance().tritonVerifyKernels());

  // The fast replay below does not pass through execute(); it owns the same kernel status boundary. A
  // delegation to execute() repeats the entry query (nothing landed twice) and the exit publication (skipped
  // while this one is in flight).
  {
    std::string kernelStatusDetail;
    if (platformConsumeKernelStatus(stream, kernelStatusDetail)) {
      recordPlanFailureIfMissing(Status::KERNEL_FAILURE, kernelStatusDetail);
      return Status::KERNEL_FAILURE;
    }
  }
  KernelStatusPublication kernelStatusPublisher{this, stream};

  // One-shot consolidated state for the native-decode hot path. Tagged with plan=%p
  // so it correlates with the Java-side redispatchForCurrentShapes multi-plan switch
  // (which identifies plans by handle). Without this the native decode is invisible in
  // the log and indistinguishable from the slot-by-slot Java reference path.
  dumpPlanPhaseState("executeSteadyState");

  const GraphBackendExecutionPolicy backendExecutionPolicy =
      getResolvedGraphBackendExecutionPolicy();
  if (steadyStateDelegatesToOrderedExecute(backendExecutionPolicy)) {
    DSP_DIAG(EXECUTE, "[DSP_GATE] executeSteadyState delegates to ordered execute() "
                      "(slotBySlot=%d bypassCompiled=%d dynamicBoundary=%d)",
             ModeContract::forMode(graphExecutionMode_).isSlotBySlot ? 1 : 0,
             backendExecutionPolicy.bypassCompiledExecution ? 1 : 0,
             hasDynamicSegmentBoundaries_ ? 1 : 0);
    return execute(externalInputs, numExternalInputs,
                   requestedOutputs, numRequestedOutputs, stream);
  }

  // Quick argument count validation (cheap)
  if (numExternalInputs != numExternalInputs_) {
    return Status::BAD_ARGUMENTS;
  }
  if (numRequestedOutputs != numRequestedOutputs_) {
    return Status::BAD_ARGUMENTS;
  }
  if (deliverOutputs != nullptr &&
      deliverOutputs->size() != static_cast<size_t>(numRequestedOutputs)) {
    return Status::BAD_ARGUMENTS;
  }

  // Record first: recording rebinds slot aliases of the previous call's wrappers,
  // so it runs before anything reads the slots, and before the eligibility check
  // because a rebind may unseal the plan.
  recordExternalInputs(externalInputs, numExternalInputs);

  const bool hadPendingExternalViewReacquire = externalViewReacquirePending_;
  processPendingExternalViewReacquire(externalInputs, numExternalInputs);

  // Precondition check: fall back to full execute() if not in steady state.
  // steadyStateReplayEligible() covers the shared replaying/executeCount/
  // verifyCompiled/opSanity checks (also reused by steadyStateFastPathReady());
  // it does not know about this plan's frozen-pin bookkeeping, so that check
  // stays local. A pinned buffer destroyed since this plan last checked its
  // pins voids the trust this path places in the plan: if the pin was ours,
  // the captures replayed below read freed memory, or an unpinned successor
  // at the same address. execute() finds out and rebinds.
  const bool pinDestroyed =
      g_frozenPinDestructions.load(std::memory_order_acquire) != frozenPinDestructionsSeen_;
  if (!steadyStateReplayEligible(backendExecutionPolicy) || pinDestroyed) {
    DSP_DIAG(EXECUTE, "[DSP_GATE] FALLBACK execute() — shapesFrozen=%d executeCount=%d planPhase=%s verifyCompiled=%d pinDestroyed=%d",
             (int)planLifecycle_.isShapesFrozen(), (int)executeCount_, planLifecycle_.displayName(),
             (int)backendExecutionPolicy.verifyCompiledExecution, pinDestroyed ? 1 : 0);
    return execute(externalInputs, numExternalInputs,
                   requestedOutputs, numRequestedOutputs, stream);
  }
  DSP_DIAG(EXECUTE, "[DSP_GATE] FAST executeSteadyState() — executeCount=%d planPhase=%s",
           (int)executeCount_, planLifecycle_.displayName());
  // Per-exec reset, as in execute(): staging is current only if this exec's
  // pre-replay sync refreshes it, so nothing may read last call's passthroughs.
  stagingMaintainedThisExec_ = false;

  // Advance dirty generation instead of clearing the entire bitmap.
  // The compositeReplay loop marks active slots with currentDirtyGeneration_,
  // and tickWriteDevice skips slots where generation != current.
  // This replaces O(totalOutputSlots_) memset with O(1) increment.
  // Wrap around at UINT32_MAX-1 to avoid collision with the 0 sentinel;
  // on wrap, do a full reset so stale generation values can't alias.
  if (currentDirtyGeneration_ < UINT32_MAX - 1) {
    currentDirtyGeneration_++;
  } else {
    currentDirtyGeneration_ = 1;
    std::fill(dirtySlotGenerations_.begin(), dirtySlotGenerations_.end(), 0);
  }

  // Reuse cached PlanExecutionContext — avoid heap alloc/free per step.
  // On first call, create the context and a reusable cross-stream event.
  // On subsequent calls, just reset the dedup flags.
  PlanExecutionContext* execCtx;
  if (steadyStateExecCtx_ != nullptr) {
    execCtx = static_cast<PlanExecutionContext*>(steadyStateExecCtx_);
    // Reset per-step sync state machine (fresh contexts start at UNSYNCED)
    execCtx->resetSyncPhase();
    execCtx->flowEventCount = 0;
    execCtx->streamSyncCount = 0;
    execCtx->eventSyncCount = 0;
    DSP_LIFECYCLE_CLEAR();
  } else {
    execCtx = new PlanExecutionContext();
    steadyStateExecCtx_ = static_cast<void*>(execCtx);
  }

  // Save previous DSP stream for RAII-style restore at all exit points.
  // On CPU builds dspGetExecutionStream() returns nullptr — no-op on all DSP calls below.
  void* prevDspStream = sd::graph::dspGetExecutionStream();

  // CUDA-only: device capture, cross-stream events, deterministic cuBLAS.
  // No-op on CPU builds.
  platformSetupSteadyStateCuda(static_cast<void*>(execCtx), stream);

  // Populate derived state for steady state.
  // Use anySegmentNeedsWarmup() — the SINGLE source of truth for warmup state.
  bool segWarmup = anySegmentNeedsWarmup();
  execCtx->execCount = executeCount_;
  execCtx->frozen = true;
  execCtx->isFrozenSteadyState = !segWarmup;
  execCtx->isFirstFrozenWarmup = false;
  execCtx->needsFullSync = segWarmup;
  execCtx->forcedSlotBySlot = false;
  execCtx->graphExecutionMode = static_cast<int>(graphExecutionMode_);
  const ModeContract steadyModeContract =
      ModeContract::forMode(graphExecutionMode_);
  execCtx->allowGraphCaptureReplay =
      (backendExecutionPolicy.allowPlatformGraphReplay ||
       steadyModeContract.usesGraphCapture) &&
      !steadyModeContract.isSlotBySlot;
  execCtx->useVariableFilter = !externalInputIsVariable_.empty();
  execCtx->verifyCompiledExecutionEnabled = false;
  execCtx->diagAnyEnabled = false;
  execCtx->diagVerifyEnabled = false;
  execCtx->timingEnabled = executionTimingEnabled_;
  execCtx->isReplay = true;
  execCtx->beginSegmentAccounting(static_cast<int>(segments_.size()));

  activeExecCtx_ = static_cast<void*>(execCtx);

  // Clear stale CUDA errors — only reset message when an error was actually set
  // (avoids heap delete+new of std::string on every decode step)
  auto* errRef = sd::LaunchContext::defaultContext()->errorReference();
  if (errRef->errorCode() != 0) {
    errRef->setErrorCode(0);
    errRef->setErrorMessage("");
  }

  // Re-run frozen constant detection if markExternalInputVariable() cleared the done
  // flag since the last detection pass. This covers the autoregressive_decode pattern:
  //   1. Java warms up the plan (execute() runs detectFrozenConstants() at executeCount_==1,
  //      but KV inputs are SOURCE_VARIABLE → externalInputIsVariable_[kvIdx]=false → any
  //      slot reading only from KV with no placeholder-chain is incorrectly FROZEN_CONSTANT)
  //   2. C++ autoregressive_decode calls markExternalInputVariable(kvIdx) before the loop,
  //      which: (a) sets externalInputIsVariable_[kvIdx]=true, (b) calls
  //      invalidateSegmentCaptures which calls resetSlotStatesForSegment, which calls
  //      slotPhase.reset() for all slots — clearing the incorrect FROZEN_CONSTANT flags,
  //      (c) sets frozenConstantDetectionDone_=false to request re-detection.
  //   3. The decode loop calls executeSteadyState() (NOT execute()), so detectFrozenConstants()
  //      would never be re-called without this explicit call here.
  //   4. On the first executeSteadyState() call after markExternalInputVariable(), this
  //      re-runs detectFrozenConstants() with all KV inputs correctly marked as variable,
  //      producing correct FROZEN_CONSTANT classifications before any CUDA graph capture.
  //
  // The guard in detectFrozenConstants() ensures it only runs when:
  //   - Not slot-by-slot mode
  //   - executeCount_ >= 1 (at least one warmup has run, slot outputs are populated)
  //   - frozenConstantDetectionDone_ is false (cleared by markExternalInputVariable)
  // So this call is a fast no-op (single branch check) when re-detection is not needed.
  bool ranDetectFrozen = false;
  if (!frozenConstantDetectionDone_ && !planLifecycle_.isSlotBySlot() && executeCount_ >= 1) {
    ranDetectFrozen = true;
    detectFrozenConstants();
    // After re-detection, update allFrozenConstants on each segment to reflect
    // the corrected slot classifications.
    for (auto& seg : segments_) {
      seg.def.allFrozenConstants = true;
      for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
        if (!slots_[s].frozenConstantSlot()) {
          seg.def.allFrozenConstants = false;
          break;
        }
      }
    }
  }

  // Use platformTryFrozenFastPath — this is the SAME fast path that execute()
  // uses in steady state. It handles ext input H2D sync, cross-stream ordering,
  // arg table refresh, and single-graph replay in one tight function.
  // phaseReplay is heavier (segment iteration, lifecycle checks) and was causing
  // accuracy issues because the ext input sync flow differs from the frozen fast path.
  bool usedFrozenFastPath = false;
  // A plan with while loops runs segment by segment (see execute()).
#ifdef SD_CUDA
  if (!hasControlFlow_) refreshFrozenRuntimeValues(stream, false);
  const auto replayCountBeforeFastPath = totalGraphReplays_;
#endif
  extern void armSteadyStateExternalSurfaceToken(const NativeDynamicShapePlan* plan,
                                                 NDArray* const* externalInputs,
                                                 int numExternalInputs, bool allow);
  armSteadyStateExternalSurfaceToken(this, externalInputs, numExternalInputs,
                                     !hasControlFlow_ && !hadPendingExternalViewReacquire && !ranDetectFrozen);
  auto result = hasControlFlow_ ? Status::MAYBE : platformTryFrozenFastPath(
      externalInputs, numExternalInputs, requestedOutputs, numRequestedOutputs, stream,
      deliverOutputs);
  armSteadyStateExternalSurfaceToken(nullptr, nullptr, 0, false);
#ifdef SD_CUDA
  if (result == Status::OK && totalGraphReplays_ > replayCountBeforeFastPath)
    refreshFrozenRuntimeValues(stream, true);
#endif

  if (result == Status::MAYBE) {
    // Frozen fast path not applicable — fall back to full phaseReplay.
    // This shouldn't happen in steady state, but handle gracefully.
    int callerPopulatedBefore = 0;
    if (requestedOutputs != nullptr) {
      for (int i = 0; i < numRequestedOutputs; i++) {
        if (requestedOutputs[i] != nullptr) callerPopulatedBefore++;
      }
    }

    PhaseExecutionStats phaseStats;
    result = phaseReplay(externalInputs, numExternalInputs,
                         stream, &phaseStats);

    // phaseReplay updates the plan-owned outputSlots_ cache, but unlike the full
    // execute() path it does not publish those mapped slots to the caller's output
    // array. This fallback is reached after capture invalidation (for example when
    // autoregressive decode first marks device-managed inputs variable), so returning
    // OK without this boundary leaves every requested output null.
    if (result == Status::OK && requestedOutputs != nullptr) {
      for (int i = 0; i < numRequestedOutputs; i++) {
        int slotIdx = requestedOutputSlotIndices_[i];
        if (slotIdx < 0 || slotIdx >= totalOutputSlots_) {
          sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
              "DSP steady-state output publication rejected");
          DSP_DIAG(EXECUTE,
                   "STEADY_FALLBACK_OUTPUT_UNPUBLISHED: requestedOutput[%d] slot=%d",
                   i, slotIdx);
          // The failure exit below restores the stream and execution context.
          result = Status::BAD_OUTPUT;
          break;
        }
        if (outputSlots_[slotIdx] == nullptr) {
          if (hasControlFlow_ && slotIsDead_ != nullptr &&
              slotIdx < slotIsDeadSize_ && slotIsDead_[slotIdx]) {
            requestedOutputs[i] = nullptr;
            continue;
          }
          sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
              "DSP steady-state output publication rejected");
          DSP_DIAG(EXECUTE,
                   "STEADY_FALLBACK_OUTPUT_UNPUBLISHED: requestedOutput[%d] slot=%d",
                   i, slotIdx);
          // The failure exit below restores the stream and execution context.
          result = Status::BAD_OUTPUT;
          break;
        }
        if (deliverOutputs != nullptr && !(*deliverOutputs)[i]) {
          requestedOutputs[i] = nullptr;
          continue;
        }
#if defined(SD_VULKAN)
        if (outputSlots_[slotIdx]->isView()) {
          materializeViewSlot(slotIdx, "plan-output-view-boundary-steady-fallback");
        }
#endif
        requestedOutputs[i] = platformGetOutputForDevice0(
            outputSlots_[slotIdx], slotIdx, i);
        if (requestedOutputs[i] == nullptr) {
          sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
              "DSP steady-state output migration returned null");
          result = Status::BAD_OUTPUT;
          break;
        }
      }
    }

    int callerPopulatedAfter = 0;
    int mappedSlotsLive = 0;
    int mappedPointerMismatches = 0;
    int undelivered = 0;
    for (int i = 0; i < numRequestedOutputs; i++) {
      NDArray* callerOutput = requestedOutputs != nullptr ? requestedOutputs[i] : nullptr;
      if (callerOutput != nullptr) callerPopulatedAfter++;

      int slotIdx = requestedOutputSlotIndices_ != nullptr ? requestedOutputSlotIndices_[i] : -1;
      NDArray* mappedOutput = (slotIdx >= 0 && slotIdx < totalOutputSlots_)
                                 ? outputSlots_[slotIdx] : nullptr;
      if (deliverOutputs != nullptr && !(*deliverOutputs)[i]) {
        undelivered++;
        if (mappedOutput != nullptr) mappedSlotsLive++;
        continue;
      }
      if (mappedOutput != nullptr) {
        mappedSlotsLive++;
        if (callerOutput != mappedOutput) mappedPointerMismatches++;
      }
    }
    DSP_DIAG(EXECUTE,
             "STEADY_FALLBACK_OUTPUTS: plan=%p exec=%d requested=%d undelivered=%d "
             "callerBefore=%d callerAfter=%d mappedLive=%d mismatched=%d status=%s (%d)",
             (void*)this, executeCount_, numRequestedOutputs, undelivered,
             callerPopulatedBefore, callerPopulatedAfter, mappedSlotsLive,
             mappedPointerMismatches, dsp::dspStatusName(result),
             static_cast<int>(result));
  } else if (result == Status::OK) {
    usedFrozenFastPath = true;
  }

  if (result == Status::OK && kvScatterConfigured_) {
    result = executeKvScatterPostExec(stream);
  }

  // usedFrozenFastPath means this
  // call never reached phaseReplay()/dispatchSegment() (and its own ledger
  // hook) -- the SAME frozen-fast-path bypass execute() has, reached from its
  // own steady-state entry point. One captured graph covers the whole plan
  // here, so credit every non-SLOT_BY_SLOT segment (SLOT_BY_SLOT ones already
  // run their ops through DeclarableOp::execute(), recorded as native).
  // EMULATED_REPLAY gets the same skip as SLOT_BY_SLOT (see the matching
  // comment in the frozen fast-path early return above, ADR-0151 section 3):
  // it is native slot-by-slot execution already recorded, with no registered
  // compiled lane to credit it under.
  if (usedFrozenFastPath && sd::coverage::ledgerEnabled()) {
    const bool fastPathFailed = result != Status::OK;
    const std::string failureMessage = !fastPathFailed ? std::string()
        : ("frozen fast path steady-state dispatch failed with status " +
           std::to_string(static_cast<int>(result)));
    for (auto& seg : segments_) {
      if (seg.def.selectedBackend == SelectedBackend::SLOT_BY_SLOT ||
          seg.def.selectedBackend == SelectedBackend::EMULATED_REPLAY) continue;
      const std::string lane = resolveLedgerLane(seg.exec.compiledByBackend);
      if (lane.empty()) continue;  // declined segment: its slots recorded as native
      recordSegmentLedgerCells(this, slots_, seg.def.startSlot, seg.def.endSlot, lane, fastPathFailed,
                                failureMessage, externalInputs, numExternalInputs, seg.compilationAudit);
    }
  }

  if (result != Status::OK) {
    recordPlanFailureIfMissing(
        result,
        std::string("DSP steady-state execution returned ") +
            dsp::dspStatusName(result) + " (" +
            std::to_string(static_cast<int>(result)) +
            ") without a slot/backend detail [executionCount=" +
            std::to_string(executeCount_) + ", planPhase=" +
            planLifecycle_.displayName() + "]");
    snapshotExecStats(execCtx);
    activeExecCtx_ = nullptr;
    // Retire wrappers only after the complete steady-state traversal. This is
    // the same safe boundary used by execute() immediately before its platform
    // teardown, and it prevents failed native-decode steps from retaining every
    // wrapper queued earlier in the traversal.
    flushDeferredSlotDeletes();
    if (sd::graph::dspHasDeviceMemory() && stream != nullptr) {
      sd::graph::dspSetExecutionStream(prevDspStream);
    }
    // Deterministic cuBLAS state is CUDA-specific, unlike stream ownership.
    if (sd::graph::dspIsCudaBuild() &&
        ModeContract::forMode(graphExecutionMode_).requiresDeterministicCublas) {
      platformSetDeterministicCublas(false);
    }
    return result;
  }

  // platformTryFrozenFastPath increments executeCount_ internally when OK.
  // Only increment here if phaseReplay was used instead.
  if (!usedFrozenFastPath) {
    // Dump lifecycle trail at end of every execute (before incrementing count)
    DSP_LIFECYCLE_DUMP("EXEC_COMPLETE");
    incrementExecuteCount("exec_complete");
  }

  snapshotExecStats(execCtx);
  activeExecCtx_ = nullptr;

  // The native autoregressive loop calls executeSteadyState() once per token.
  // Slot/view/coloring replacements retire wrappers into the per-plan queue,
  // so omitting this boundary makes host memory grow with generated-token
  // count even though the same DSP plan is reused. Drain at the same lifecycle
  // point as execute(): after the complete plan traversal and immediately
  // before platform teardown publishes completion/restores stream state.
  flushDeferredSlotDeletes();

  // Low-overhead steady-state memory telemetry. Native autoregressive decode
  // executes this path once per token, so sample densely only during initial
  // convergence and then every 64 executions. Report bytes as well as object
  // counts so a retained plan can be distinguished from allocator-pool retention.
  if (DSP_DIAG_ENABLED(MEMORY) &&
      (executeCount_ <= 8 || (executeCount_ % 64) == 0)) {
    int untrackedLive = 0;
    if (untrackedOutputCache_ != nullptr) {
      for (int i = 0; i < untrackedOutputCacheSize_; i++) {
        if (untrackedOutputCache_[i] != nullptr) untrackedLive++;
      }
    }
    const size_t totalRetainedBytes = estimatedOwnedBytes();
    size_t captureWorkspaceBytes = 0;
    size_t cublasWorkspaceBytes = 0;
#ifdef SD_CUDA
    captureWorkspaceBytes =
        sharedCaptureWorkspace_ != nullptr ? sharedCaptureWorkspaceBytes_ : 0;
    cublasWorkspaceBytes =
        cublasWorkspaceBuffer_ != nullptr ? cublasWorkspaceSize_ : 0;
#endif
    auto poolReport = DspBufferPool::forCurrentDevice().report();
    DSP_DIAG(
        MEMORY,
        "DSP_STEADY_MEMORY: plan=%p exec=%d planOwned=%zu totalRetainedBytes=%zuMB "
        "captureWorkspace=%zuMB cublasWorkspace=%zuMB deferred=%zu "
        "untrackedLive=%d untrackedCapacity=%d poolDevice=%d poolBytes=%zuMB "
        "poolCount=%d totalAcquired=%zu totalReused=%zu",
        (void*)this, executeCount_, planOwnedArrays_.size(),
        totalRetainedBytes / (1024 * 1024),
        captureWorkspaceBytes / (1024 * 1024),
        cublasWorkspaceBytes / (1024 * 1024),
        deferredSlotDeletes_.size(), untrackedLive, untrackedOutputCacheSize_,
        poolReport.deviceId, poolReport.pooledBytes / (1024 * 1024),
        poolReport.pooledCount, poolReport.totalAcquired, poolReport.totalReused);
  }

  // CUDA-only: completion event, stream restore, cuBLAS restore.
  // No-op on CPU builds.
  platformTeardownSteadyStateCuda(static_cast<void*>(execCtx), stream, prevDspStream);

  return Status::OK;
}

// ─── Statistics ─────────────────────────────────────────────────────────────

int NativeDynamicShapePlan::getNumCapturedGraphSegments() const {
  return platformCountCapturedGraphSegments();
}

int NativeDynamicShapePlan::getTotalGraphReplays() const {
  return totalGraphReplays_;
}

void NativeDynamicShapePlan::recordBackendExecution(GraphSegment& seg) {
  if (invocationGeneration_ == 0) return;
  const char* owner = seg.resolvedGraphBackend != nullptr
      ? seg.resolvedGraphBackend->name() : seg.exec.compiledByBackend.c_str();
  if (owner == nullptr || owner[0] == '\0') return;
  const bool firstThisInvocation = seg.backendExecutionGeneration != invocationGeneration_;
  if (firstThisInvocation) {
    ++seg.backendExecutionCount;
  }
  seg.backendExecutionGeneration = invocationGeneration_;
  if (seg.executedByBackend != owner) seg.executedByBackend = owner;
  if (firstThisInvocation) {
    auto& timingTracker = graph::OpTimingTracker::getInstance();
    if (timingTracker.isEnabled() && slots_ != nullptr) {
      const sd::LongType ts = timingTracker.getTraceTimestamp();
      const auto tid = std::this_thread::get_id();
      const int startIdx = std::max(0, seg.def.startSlot);
      const int endIdx = std::min(numSlots_ - 1, seg.def.endSlot);
      for (int si = startIdx; si <= endIdx; ++si) {
        const NativeSlot& slot = slots_[si];
        const std::string* namePtr = nullptr;
        sd::LongType recHash = slot.ident.opHash;
        if (slot.legacy.legacyOpType != LEGACY_NOT_SET && slot.legacy.legacyOpNum >= 0) {
          namePtr = sd::kernelspec::nativeCoverageLegacyLabelFor(slot.legacy.legacyOpType, slot.legacy.legacyOpNum);
          if (namePtr != nullptr) {
            recHash = static_cast<sd::LongType>(
                sd::graph::legacyOpIdentityHash(slot.legacy.legacyOpType, slot.legacy.legacyOpNum));
          }
        }
        if (namePtr == nullptr && slot.ident.op != nullptr) {
          const std::string* legacyLabel = nullptr;
          sd::LongType legacyHash = 0;
          if (sd::coverage::legacyOpTimingIdentity(slot.ident.op, slot.legacy.legacyOpNum, legacyLabel, legacyHash)) {
            namePtr = legacyLabel;
            recHash = legacyHash;
          }
        }
        if (namePtr == nullptr && !slot.ident.opName.empty()) {
          namePtr = &slot.ident.opName;
        }
        if (namePtr == nullptr || namePtr->empty()) continue;
        graph::OpTimingRecord rec;
        rec.hash = recHash;
        const size_t copyLen = std::min(namePtr->length(), graph::OP_NAME_MAX_LEN - 1);
        std::memcpy(rec.name, namePtr->c_str(), copyLen);
        rec.name[copyLen] = '\0';
        rec.threadId = tid;
        rec.timestampNanos = ts;
        timingTracker.record(rec);
      }
    }
  }
}

std::string NativeDynamicShapePlan::getSegmentCompilationAudit(int segIdx) const {
  if (segIdx < 0 || segIdx >= static_cast<int>(segments_.size())) return "{}";
  auto& seg = segments_[segIdx];
  const bool backendExecutedThisInvocation = invocationGeneration_ != 0 &&
      seg.backendExecutionGeneration == invocationGeneration_ &&
      !seg.executedByBackend.empty() &&
      seg.executedByBackend == seg.exec.compiledByBackend;
  std::ostringstream ss;
  ss << "{\"segmentIdx\":" << segIdx
     << ",\"startSlot\":" << seg.def.startSlot
     << ",\"endSlot\":" << seg.def.endSlot
     << ",\"compiledByBackend\":" << auditJsonQuote(seg.exec.compiledByBackend)
     << ",\"capturable\":" << (seg.def.isCapturable ? "true" : "false")
     << ",\"compilationFailed\":" << (seg.exec.compilationFailed ? "true" : "false")
     << ",\"executionCount\":" << seg.exec.executionCount
     << ",\"invocationGeneration\":" << invocationGeneration_
     << ",\"backendExecutionGeneration\":" << seg.backendExecutionGeneration
     << ",\"backendExecutionCount\":" << seg.backendExecutionCount
     << ",\"backendExecutedThisInvocation\":" << (backendExecutedThisInvocation ? "true" : "false")
     << ",\"executedByBackend\":" << auditJsonQuote(seg.executedByBackend)
     // ADR-0167 per-op routing policy observability: the nd4j.dsp.opBackendPriority
     // rule (if any) that applied to this segment's representative (first)
     // slot, or "DEFAULT" when none did -- the "which backend won and why"
     // receipt the ADR calls out as missing. Recomputed here rather than
     // cached on GraphSegment: a pure function of (op, dtype, device, active
     // policy), and this accessor is a diagnostics/test query path, not a
     // hot one.
     << ",\"routingPolicyRule\":"
     << auditJsonQuote(seg.def.startSlot <= seg.def.endSlot
                            ? sd::graph::graphLaneRoutingPolicyRuleOrDefault(
                                  slots_[seg.def.startSlot],
                                  sd::graph::representativeOutputDtype(slots_[seg.def.startSlot], outputSlots_,
                                                                       totalOutputSlots_))
                            : "DEFAULT")
     << ",\"operations\":[";
  for (size_t auditIndex = 0; auditIndex < seg.compilationAudit.size(); ++auditIndex) {
    const auto& entry = seg.compilationAudit[auditIndex];
    if (auditIndex > 0) ss << ",";
    ss << "{\"slotIndex\":" << entry.slotIndex
       << ",\"opName\":" << auditJsonQuote(entry.opName)
       << ",\"wasCompiled\":" << (entry.wasCompiled ? "true" : "false")
       << ",\"registerPressureCuts\":" << entry.registerPressureCuts
       << ",\"isNativeHandled\":" << (entry.isNativeHandled ? "true" : "false")
       << ",\"emittedExecutedThisInvocation\":"
       << (backendExecutedThisInvocation && entry.wasCompiled && !entry.isNativeHandled ? "true" : "false")
       << ",\"reason\":" << auditJsonQuote(entry.reason) << "}";
  }
  ss << "]}";
  return ss.str();
}

void NativeDynamicShapePlan::setBackendPriority(const std::vector<std::string>& priority) {
  // Executors re-apply their priority to every plan handle they adopt, so an
  // unchanged priority must not invalidate a plan's compiled segments.
  if (priority == backendPriority_) return;
  const std::vector<std::string> previousPriority = backendPriority_;
  backendPriority_ = priority;
  // Reset cached backends so new priority takes effect
  graphBackendCandidatesBuilt_ = false;
  graphBackendCandidates_.clear();
  for (size_t i = 0; i < segments_.size(); ++i) {
    const auto& segment = segments_[i];
    if (segment.def.backendOverride.empty() ||
        !segmentGraphBackendCandidates(segment).empty()) {
      continue;
    }
    const std::string droppedOverride = segment.def.backendOverride;
    backendPriority_ = previousPriority;
    graphBackendCandidatesBuilt_ = false;
    graphBackendCandidates_.clear();
    DSP_THROW(BACKEND, "backend priority drops segment %d [%d-%d] override '%s' "
              "from the plan's graph backend candidates",
              static_cast<int>(i), segment.def.startSlot, segment.def.endSlot,
              droppedOverride.c_str());
  }
  // A lane named "explicit-only" (e.g. MLIR CPU JIT -- never part of the
  // plan's default/AUTO candidate chain) was not a buildSegments() candidate
  // the first time segments were formed, so its own requiresCapabilityPartitioning
  // policy (GraphBackendResolver::aggregatePlanningPolicy's OR-combine,
  // read by buildSegments() as segmentBackendPolicy.requiresCapabilityPartitioning)
  // never influenced where those segment boundaries were drawn. An existing
  // segment can therefore span a range this newly-named lane's own admission
  // (canResolveSegment -> laneSegmentRejection -> admitRangeOnRegisteredLane
  // -> planDispatchRange, RowDispatchRange.cpp) rejects as one kernel even
  // though each of its slots admits alone -- the exact ADR-0141 defect a
  // later setSegmentBackendOverride(..., laneName) call cannot fix by
  // itself (it can only pin or decline the segment's EXISTING range, never
  // redraw it). Re-run segmentation now, against the real new candidate set,
  // the same way phaseFreeze()/resolveProvisionalAdmissionIfNeeded() already
  // re-derive segments_ from scratch when their own admission inputs change
  // -- never a bespoke split of one segment, so planDispatchRange (via
  // buildSegments()'s rangeCapabilityCheck/resolveRangeLead) stays the one
  // source of truth for every lane, not just the one a caller happens to be
  // overriding. buildSegments() already reseeds each freshly-built segment's
  // backendOverride from the persisted, range-keyed segmentBackendOverrides_
  // table (see its "Seed this freshly-built segment's backendOverride..."
  // comment below) and places a backend on it, so a later
  // setSegmentBackendOverride call against the correctly-narrowed segment
  // need not change at all. forceRebuild=true: unlike the merge-only default,
  // every priority change already invalidates every segment's captures and
  // execution count below regardless of boundaries, so re-deriving
  // boundaries too is the same existing invalidation contract, not a new
  // cost tier.
  if (!segments_.empty()) {
    // true: the same allowCaptureMemoryBudget this function's two other
    // non-freeze callers (phaseFreeze's own resegment, the provisional
    // admission catch-up) already pass -- a no-op off the CUDA_GRAPHS path
    // (modeContract.usesGraphCapture is false for CPU/JIT modes), and
    // correct if this priority change ever adds a CUDA_GRAPHS candidate.
    const bool resegmented = resegmentForFreeze(/*allowCaptureMemoryBudget=*/true,
                                                /*forceRebuild=*/true);
    if (resegmented) {
      applyPostResegmentRestoration(/*warmupAlreadyRanThisCall=*/false, "backend_priority_changed");
      DSP_DIAG(BACKEND, "backend priority changed: segmentation re-derived for the new "
               "candidate set (%d segment(s))", static_cast<int>(segments_.size()));
    }
  }
  // Placement was decided against the previous candidate chain; re-place every
  // segment so the new priority owns compilation from the next execution on.
  for (auto& segment : segments_) {
    SegmentLifecycle::invalidateSegmentCaptures(this, segment, "backend_priority_changed");
    segment.exec.executionCount = 0;
    placeSegmentBackend(segment, makeSegmentGraphBackendRequest(segment),
                        segmentGraphBackendCandidates(segment));
  }
  DSP_DIAG(BACKEND, "backend priority changed: %d segment(s) re-placed",
           static_cast<int>(segments_.size()));
}

// ─── Memory management ─────────────────────────────────────────────────────

// Retired slot/view wrappers are drained at plan-execution boundaries by
// flushDeferredSlotDeletes(); never delete them during slot traversal.

namespace {
// Rank, dtype, emptiness, order, shape and strides. Buffers and offsets are
// compared separately by the callers.
bool sameSemanticLayout(const LongType* a, const LongType* b) {
  if (a == nullptr || b == nullptr) return a == b;
  return shape::rank(a) == shape::rank(b) &&
         ArrayOptions::dataType(a) == ArrayOptions::dataType(b) &&
         shape::isEmptyConst(a) == shape::isEmptyConst(b) &&
         shape::order(a) == shape::order(b) &&
         shape::haveSameShapeAndStrides(a, b);
}

// Whether an array owns the storage it wraps: the test the NDArray destructor
// applies before deleting its buffer. Reads only the wrapper's own fields, so it
// is safe on a plan wrapper whose borrowed buffer (a caller's input, another
// slot's allocation) may already be gone. Only an owner's buffer may be probed,
// counted as plan memory, or freed by the plan.
bool ownsItsStorage(NDArray* array) {
  // The raw ARRAY_IS_VIEW bit, as ~NDArray decides what it frees.
  return array != nullptr && array->ownsDataBuffer() && array->shapeInfo() != nullptr &&
         !ArrayOptions::isView(array->shapeInfo());
}
}  // namespace

bool NativeDynamicShapePlan::isPlanControlledWrapper(NDArray* array) const {
  if (array == nullptr) return false;
  if (planOwnedArrays_.count(array) != 0) return true;
  // releaseGpuIntermediates leaves retired requested outputs in their slots for readers.
  if (retiredRequestedOutputOwnersSet_.count(array) != 0) return true;
  if (isStagingOwnedWrapper(array, placeholderStagingBuffers_, numExternalInputs_,
                            deviceStagingBuffers_)) {
    return true;
  }
  for (const auto& entry : migrationBuffers_) {
    if (entry.second == array) return true;
  }
  return std::find(outputDeliveryBuffers_.begin(), outputDeliveryBuffers_.end(), array) !=
         outputDeliveryBuffers_.end();
}

NDArray* NativeDynamicShapePlan::getIntrospectableSlotArray(int slotIdx) const {
  NDArray* value = getSlotOutputArray(slotIdx);
  if (!isPlanControlledWrapper(value)) return nullptr;
  // A plan view over a caller's input reads the caller's storage, which the
  // caller may have freed since the last execute; it is withheld like the
  // caller's own wrapper, unless this plan's frozen pin proves the buffer
  // alive (constants and weights of a frozen plan; placeholders are never
  // pinned). Only the caller's own recorded storage is withheld: a view over
  // this plan's staging replica of an input reads storage the plan owns (it
  // survives an ordinary release), which no caller can free.
  DataBuffer* db = value->dataBuffer();
  if (!ownsItsStorage(value) && db != nullptr && !holdsFrozenPin(db, this)) {
    for (const ExternalInputRecord& record : lastExternalInputRecords_) {
      if (record.buffer == db) return nullptr;
    }
  }
  return value;
}

bool NativeDynamicShapePlan::isRecordedExternalBuffer(const DataBuffer* buffer) const {
  if (buffer == nullptr) return false;
  for (const ExternalInputRecord& record : lastExternalInputRecords_) {
    if (record.buffer == buffer) return true;
  }
  // A view-producing op's input is resolved through resolveViewInput(), which
  // substitutes the plan's staging buffer for a maintained external input
  // (performPreReplaySync / ensureAndSyncStagingBuffers) instead of the raw
  // caller array recorded above. A plan view installed over that staging
  // buffer's DataBuffer is still, logically, a view over the caller's external
  // input: the staging buffer is a plan-owned stand-in refreshed from the
  // caller's buffer on every execute(), not independently stable storage. It
  // must be withheld the same way a view over the caller's own buffer is,
  // unless a frozen pin proves it stable (checked by the caller).
  if (placeholderStagingBuffers_ != nullptr) {
    for (int i = 0; i < numExternalInputs_; i++) {
      NDArray* staging = placeholderStagingBuffers_[i];
      if (staging != nullptr && staging->dataBuffer() == buffer) return true;
    }
  }
  for (const auto& entry : deviceStagingBuffers_) {
    for (NDArray* staging : entry.second) {
      if (staging != nullptr && staging->dataBuffer() == buffer) return true;
    }
  }
  return false;
}

void NativeDynamicShapePlan::resetSlotStatesForSegment(int startSlot, int endSlot) {
  DSP_DIAG(EXECUTE, "resetSlotStatesForSegment: resetting slots [%d-%d] back to BUILDING",
           startSlot, endSlot);
  int clearedClosedOutputs = 0;
  for (int i = startSlot; i <= endSlot && i < numSlots_; i++) {
    // SlotPhase::reset() emits DSP_DIAG(LIFECYCLE) with old->new state per slot.
    slots_[i].slotPhase.reset();
    // Clear frozen buffer pointer snapshot so detectFrozenConstants re-snapshots
    // fresh pointers when the slot is re-frozen after re-warmup.
    slots_[i].frozenOutputPtrs.clear();
    for (int o = 0; o < slots_[i].wiring.numOutputs; o++) {
      int outSi = slots_[i].wiring.outputSlotIndices[o];
      if (outSi < 0 || outSi >= totalOutputSlots_ || outputSlots_ == nullptr) continue;
      NDArray* arr = outputSlots_[outSi];
      // An identity slot holds the caller's wrapper and a view can wrap a
      // caller's buffer; between executes either may be deleted, and the next
      // execute rebinds both. Only the plan's own wrappers over storage the
      // caller did not lend are probed.
      if (arr == nullptr || !isPlanControlledWrapper(arr)) continue;
      DataBuffer* db = arr->dataBuffer();
      if (db == nullptr || (!ownsItsStorage(arr) && isRecordedExternalBuffer(db))) continue;
      if (db->isClosed()) {
        outputSlots_[outSi] = nullptr;
        planOwnedArrays_.erase(arr);
        if (slotOwnership_ != nullptr) {
          slotOwnership_[outSi].reset();
        }
        clearedClosedOutputs++;
      }
    }
  }
  if (clearedClosedOutputs > 0) {
    DSP_DIAG(MEMORY,
             "resetSlotStatesForSegment: cleared %d closed cached output slot(s) "
             "inside invalidated range [%d-%d]",
             clearedClosedOutputs, startSlot, endSlot);
  }
}

size_t NativeDynamicShapePlan::estimatedOwnedBytes(bool includeWorkspaces) const {
  size_t total = 0;
  std::vector<std::pair<uintptr_t, size_t>> captureWorkspaceRanges;
  auto addReplayWorkspace = [&total, &captureWorkspaceRanges](
                                const auto& handle) {
    if (handle == nullptr || handle->getWorkspacePtr() == nullptr ||
        handle->getWorkspaceBytes() == 0) {
      return;
    }
    captureWorkspaceRanges.emplace_back(
        reinterpret_cast<uintptr_t>(handle->getWorkspacePtr()),
        handle->getWorkspaceBytes());
    if (!handle->isWorkspaceExternal()) {
      total += handle->getWorkspaceBytes();
    }
  };
  if (includeWorkspaces) {
    for (const auto& segment : segments_) {
      total += segment.compiledGraphBackendArtifactOwnedBytes;
      addReplayWorkspace(segment.exec.replayHandle);
      for (const auto& handle :
           segment.exec.compositeReplaySchedule.mergedReplayHandles) {
        addReplayWorkspace(handle);
      }
      for (const auto& handle :
           segment.exec.compositeReplaySchedule.compositeReplayHandles) {
        addReplayWorkspace(handle);
      }
    }
#ifdef SD_CUDA
    for (const auto& entry : captureWorkspacesByDevice_) {
      if (entry.second.first == nullptr) continue;
      captureWorkspaceRanges.emplace_back(
          reinterpret_cast<uintptr_t>(entry.second.first), entry.second.second);
      total += entry.second.second;
    }
    for (const auto& workspace : cublasWorkspaces_) total += workspace.second.second;
#endif
  }

  // Plan-owned views over a caller's input share the caller's DataBuffer. It is
  // not plan memory, and between executes the caller may have closed or freed
  // it, so it is matched by pointer and never probed.
  std::unordered_set<const DataBuffer*> externalBuffers;
  for (const ExternalInputRecord& record : lastExternalInputRecords_) {
    if (record.buffer != nullptr) externalBuffers.insert(record.buffer);
  }

  // Count every unique plan-owned DataBuffer once, through the array that owns
  // it: a view's buffer belongs to its owner (counted there) or to a caller
  // (not plan memory, and possibly freed — teardown clears the records above
  // before it re-measures, so the pointer match alone cannot protect a retired
  // view). Capture-workspace interior pointers are already represented by their
  // arena above and must not be charged again. Include staging and untracked
  // caches in addition to slot outputs so the plan-cache budget reflects the
  // complete retained footprint.
  std::unordered_set<DataBuffer*> countedBuffers;
  auto addArray = [&total, &captureWorkspaceRanges, &countedBuffers, &externalBuffers](
                      NDArray* arr) {
    if (!ownsItsStorage(arr)) return;
    DataBuffer* db = arr->dataBuffer();
    if (db == nullptr || externalBuffers.count(db) != 0 || !db->isValid() ||
        !countedBuffers.insert(db).second) {
      return;
    }
    const uintptr_t special = reinterpret_cast<uintptr_t>(db->special());
    for (const auto& range : captureWorkspaceRanges) {
      if (special >= range.first && special - range.first < range.second) {
        return;
      }
    }
    total += static_cast<size_t>(arr->memoryFootprint());
  };
  for (NDArray* arr : planOwnedArrays_) addArray(arr);
  // Owners already retired from the slots but not yet deleted still hold their storage.
  for (NDArray* arr : deferredSlotDeletes_) addArray(arr);
  for (NDArray* arr : outputDeliveryBuffers_) addArray(arr);
  for (NDArray* arr : retiredRequestedOutputOwners_) addArray(arr);
  for (const auto& entry : migrationBuffers_) addArray(entry.second);
  if (placeholderStagingBuffers_ != nullptr) {
    for (int i = 0; i < numExternalInputs_; ++i) {
      addArray(placeholderStagingBuffers_[i]);
    }
  }
  for (const auto& entry : deviceStagingBuffers_) {
    for (NDArray* arr : entry.second) addArray(arr);
  }
  if (untrackedOutputCache_ != nullptr) {
    for (int i = 0; i < untrackedOutputCacheSize_; ++i) {
      addArray(untrackedOutputCache_[i]);
    }
  }
  return total;
}

bool NativeDynamicShapePlan::isBorrowedExternalWrapper(NDArray* array) const {
  if (array == nullptr) return false;
  return std::find(lastExternalInputsCopy_.begin(), lastExternalInputsCopy_.end(), array) !=
             lastExternalInputsCopy_.end() ||
         isStagingOwnedWrapper(array, placeholderStagingBuffers_, numExternalInputs_,
                               deviceStagingBuffers_);
}

long long NativeDynamicShapePlan::getEffectiveExternalAddress(int extIdx) const {
  if (extIdx < 0 || extIdx >= numExternalInputs_) return 0;
  NDArray* effective = effectiveExternals_ != nullptr ? effectiveExternals_[extIdx] : nullptr;
  if (effective != nullptr && isPlanControlledWrapper(effective)) {
    return reinterpret_cast<long long>(effective->specialBuffer());
  }
  if (effective != nullptr) {
    // A caller's wrapper may already be deleted: answer from what execute recorded.
    const size_t recorded = std::min(lastExternalInputsCopy_.size(), lastExternalInputRecords_.size());
    for (size_t j = 0; j < recorded; j++) {
      if (lastExternalInputsCopy_[j] != effective) continue;
      const ExternalInputRecord& record = lastExternalInputRecords_[j];
      if (record.special == nullptr || record.shapeInfo.empty()) return 0;
#if defined(SD_VULKAN)
      // Vulkan's specialBuffer() is the allocation identity and carries no offset.
      return reinterpret_cast<long long>(record.special);
#else
      const size_t elementBytes = DataTypeUtils::sizeOf(record.shapeInfo.data());
      return reinterpret_cast<long long>(static_cast<int8_t*>(record.special) +
                                         record.offset * static_cast<LongType>(elementBytes));
#endif
    }
  }
  NDArray** stagingBuffers = activeStagingBuffers_ != nullptr
      ? activeStagingBuffers_ : placeholderStagingBuffers_;
  if (stagingBuffers != nullptr && stagingBuffers[extIdx] != nullptr) {
    return reinterpret_cast<long long>(stagingBuffers[extIdx]->specialBuffer());
  }
  return 0;
}

void NativeDynamicShapePlan::rebindExternalInputAliases(NDArray** externalInputs, int count) {
  const int prevCount = std::min({static_cast<int>(lastExternalInputsCopy_.size()),
                                  static_cast<int>(lastExternalInputRecords_.size()),
                                  static_cast<int>(lastExternalInputAddrs_.size()), count});
  if (prevCount <= 0 || externalInputs == nullptr || outputSlots_ == nullptr ||
      slots_ == nullptr || totalOutputSlots_ <= 0) {
    return;
  }

  // Which inputs differ from the previous call. The previous wrappers and buffers
  // are compared, never dereferenced: the caller may already have deleted them.
  struct Change {
    int ext;
    NDArray* prev;
    NDArray* next;
    DataBuffer* nextBuffer;
    LongType nextOffset;
    bool addressChanged;
    bool layoutChanged;
  };
  std::vector<Change> changes;
  for (int e = 0; e < prevCount; e++) {
    NDArray* prev = lastExternalInputsCopy_[e];
    if (prev == nullptr) continue;
    NDArray* next = externalInputs[e];
    DataBuffer* nextBuffer = next != nullptr ? next->dataBuffer() : nullptr;
    void* nextSpecial = nextBuffer != nullptr ? nextBuffer->special() : nullptr;
    void* nextAddress = nextSpecial != nullptr
        ? nextSpecial : (nextBuffer != nullptr ? nextBuffer->primary() : nullptr);
    const LongType nextOffset = next != nullptr ? next->offset() : 0;
    const ExternalInputRecord& prevRecord = lastExternalInputRecords_[e];
    const bool addressChanged = nextBuffer != prevRecord.buffer ||
                                reinterpret_cast<long long>(nextAddress) != lastExternalInputAddrs_[e] ||
                                nextOffset != prevRecord.offset;
    const bool layoutChanged = !sameSemanticLayout(
        prevRecord.shapeInfo.empty() ? nullptr : prevRecord.shapeInfo.data(),
        next != nullptr ? next->shapeInfo() : nullptr);
    if (next == prev && !addressChanged && !layoutChanged) continue;
    changes.push_back({e, prev, next, nextBuffer, nextOffset, addressChanged, layoutChanged});
  }
  if (changes.empty()) return;

  // derived[slot] = the external input a chain of identity/view steps aliases;
  // steps run in order, so a producer is classified before its consumers.
  std::vector<int> derived(static_cast<size_t>(totalOutputSlots_), -1);
  std::vector<int> producerStep(static_cast<size_t>(totalOutputSlots_), -1);
  for (int s = 0; s < numSlots_; s++) {
    const NativeSlot& slot = slots_[s];
    int root = -1;
    if (slot.aliasesInput() && slot.wiring.numInputs >= 1) {
      const int src = slot.wiring.inputSourceIndices[0];
      if (src < 0) {
        const int ext = -(src + 1);
        if (ext < count) root = ext;
      } else if (src < totalOutputSlots_) {
        root = derived[src];
      }
    }
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      const int out = slot.wiring.outputSlotIndices[o];
      if (out < 0 || out >= totalOutputSlots_) continue;
      producerStep[out] = s;
      if (root >= 0) derived[out] = root;
    }
  }

  auto invalidateAnchoredSnapshotSlot = [this](int si) {
    if (!frozenSnapshot_.valid || si < 0 || si >= frozenSnapshot_.totalSlots) return;
    const bool anchored =
        (frozenSnapshot_.slotDataBuffers != nullptr && frozenSnapshot_.slotDataBuffers[si] != nullptr) ||
        (frozenSnapshot_.slotGpuAddresses != nullptr && frozenSnapshot_.slotGpuAddresses[si] != nullptr);
    if (anchored) invalidateSnapshotForSlot(si);
  };
  auto isMigrationBuffer = [this](NDArray* array) {
    for (const auto& entry : migrationBuffers_) {
      if (entry.second == array) return true;
    }
    return false;
  };
  auto replaceInContexts = [this](NDArray* from, NDArray* to) {
    if (contextPool_ == nullptr) return;
    for (int s = 0; s < numSlots_; s++) {
      if (contextPool_[s] == nullptr) continue;
      for (auto*& arr : contextPool_[s]->fastpath_in()) if (arr == from) arr = to;
      for (auto*& arr : contextPool_[s]->fastpath_out()) if (arr == from) arr = to;
    }
  };
  auto retargetOwnership = [this](int si, DataBuffer* from, DataBuffer* to) {
    if (slotOwnership_ == nullptr || slotOwnership_[si].dataBuffer != from) return;
    slotOwnership_[si].dataBuffer = to;
    if (to != nullptr) slotOwnership_[si].deviceId = to->deviceId();
  };

  // Slots whose value changed address (args stale) or could not be re-expressed
  // (captures and slot states invalid); consumers are added below.
  std::vector<uint8_t> staleSlots(static_cast<size_t>(totalOutputSlots_), 0);
  std::vector<uint8_t> rewarmSlots(static_cast<size_t>(totalOutputSlots_), 0);
  int repointed = 0, reminted = 0, dropped = 0;

  for (const Change& change : changes) {
    const int e = change.ext;
    const ExternalInputRecord& prevRecord = lastExternalInputRecords_[e];
    // A caller may feed the plan's own output back in. Then only slots wired to
    // this input alias it; the producer keeps its wrapper.
    const bool prevPlanControlled = isPlanControlledWrapper(change.prev);

    // Pass (a): the previous wrapper itself, published by identity steps.
    for (int si = 0; si < totalOutputSlots_; si++) {
      if (outputSlots_[si] != change.prev) continue;
      if (prevPlanControlled && derived[si] != e) continue;
      if (change.next == nullptr) {
        outputSlots_[si] = nullptr;
        resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, si);
        invalidateAnchoredSnapshotSlot(si);
        rewarmSlots[si] = 1;
        dropped++;
        continue;
      }
      outputSlots_[si] = change.next;
      retargetOwnership(si, prevRecord.buffer, change.nextBuffer);
      if (change.addressChanged || change.layoutChanged) {
        invalidateAnchoredSnapshotSlot(si);
        staleSlots[si] = 1;
        if (change.layoutChanged) rewarmSlots[si] = 1;
      } else if (frozenSnapshot_.valid && si < frozenSnapshot_.totalSlots) {
        if (frozenSnapshot_.slotNDArrayIdentity != nullptr &&
            frozenSnapshot_.slotNDArrayIdentity[si] == change.prev) {
          frozenSnapshot_.slotNDArrayIdentity[si] = change.next;
        }
        if (frozenSnapshot_.slotShapeInfoAddresses != nullptr &&
            frozenSnapshot_.slotShapeInfoAddresses[si] != nullptr) {
          frozenSnapshot_.slotShapeInfoAddresses[si] = change.next->specialShapeInfo();
        }
      }
      repointed++;
    }
    if (contextPool_ != nullptr) {
      for (int s = 0; s < numSlots_; s++) {
        Context* ctx = contextPool_[s];
        if (ctx == nullptr) continue;
        bool wired = !prevPlanControlled;
        for (int i = 0; !wired && i < slots_[s].wiring.numInputs; i++) {
          const int src = slots_[s].wiring.inputSourceIndices[i];
          wired = src == -(e + 1) || (src >= 0 && src < totalOutputSlots_ && derived[src] == e);
        }
        for (int o = 0; !wired && o < slots_[s].wiring.numOutputs; o++) {
          const int out = slots_[s].wiring.outputSlotIndices[o];
          wired = out >= 0 && out < totalOutputSlots_ && derived[out] == e;
        }
        if (!wired) continue;
        for (auto*& arr : ctx->fastpath_in()) if (arr == change.prev) arr = change.next;
        for (auto*& arr : ctx->fastpath_out()) if (arr == change.prev) arr = change.next;
      }
    }
    if (effectiveExternals_ != nullptr && e < numExternalInputs_ &&
        effectiveExternals_[e] == change.prev) {
      effectiveExternals_[e] = change.next;
    }

    // Pass (b): plan-owned views minted over the previous input's buffer. The
    // alias chain (derived) finds the views of identity and view steps. A view
    // under any other producer (an in-place fused step, a control-flow
    // publication) wraps that buffer as well, and the plan owns nothing in it,
    // so such a view is matched by the buffer itself: left on it, it would be
    // probed and refreshed over storage the caller may have freed. Not when the
    // plan fed its own output back in (that buffer stays with its producer) or
    // another input shares the buffer (its offset would be ambiguous).
    if (!change.addressChanged && !change.layoutChanged) continue;
    bool matchByBuffer = !prevPlanControlled && prevRecord.buffer != nullptr;
    for (int other = 0; matchByBuffer && other < prevCount; other++) {
      if (other != e && lastExternalInputRecords_[other].buffer == prevRecord.buffer) {
        matchByBuffer = false;
      }
    }
    for (int si = 0; si < totalOutputSlots_; si++) {
      if (derived[si] != e && !(matchByBuffer && derived[si] < 0)) continue;
      NDArray* view = outputSlots_[si];
      if (view == nullptr || view == change.next) continue;
      if (planOwnedArrays_.count(view) == 0 ||
          isStagingOwnedWrapper(view, placeholderStagingBuffers_, numExternalInputs_,
                                deviceStagingBuffers_) ||
          isMigrationBuffer(view)) {
        continue;
      }
      if (view->dataBuffer() != prevRecord.buffer) continue;
      if (view->ownsDataBuffer() && !ArrayOptions::isView(view->shapeInfo())) continue;

      NDArray* fresh = nullptr;
      const LongType relativeOffset = view->offset() - prevRecord.offset;
      if (!change.layoutChanged && change.next != nullptr && relativeOffset >= 0) {
        const LongType nextViewOffset = relativeOffset + change.nextOffset;
        // The shared view-span contract (ShapeUtils::viewSpanRejection, bytes of the view's dtype);
        // an empty view or a missing buffer is not rebased.
        if (change.nextBuffer != nullptr && !shape::isEmptyConst(view->shapeInfo()) && view->lengthOf() > 0 &&
            ShapeUtils::viewSpanRejection(view->shapeInfo(), nextViewOffset,
                                          static_cast<LongType>(change.nextBuffer->getLenInBytes()))
                .empty()) {
          fresh = registerOwned(new NDArray(change.nextBuffer, const_cast<LongType*>(view->shapeInfo()),
                                            view->getContext(), nextViewOffset));
        }
      }
      planOwnedArrays_.erase(view);
      deferredSlotDeletes_.push_back(view);
      for (int sj = 0; sj < totalOutputSlots_; sj++) {
        if (outputSlots_[sj] != view) continue;
        outputSlots_[sj] = fresh;
        invalidateAnchoredSnapshotSlot(sj);
        if (fresh != nullptr) {
          retargetOwnership(sj, prevRecord.buffer, change.nextBuffer);
          staleSlots[sj] = 1;
        } else {
          resetSlotBufferOwnership(slotOwnership_, totalOutputSlots_, sj);
          rewarmSlots[sj] = 1;
        }
      }
      replaceInContexts(view, fresh);
      if (fresh != nullptr) {
        reminted++;
        DSP_DIAG(MEMORY, "EXT_REBIND_VIEW: ext=%d slot=%d old=%p new=%p offset=%lld",
                 e, si, (void*)view, (void*)fresh, (long long)fresh->offset());
      } else {
        dropped++;
      }
    }
  }

  // Producers and consumers of every changed slot; segments are invalidated only
  // after all repointing, since invalidation reads the slots.
  std::vector<uint8_t> staleSteps(static_cast<size_t>(numSlots_), 0);
  std::vector<uint8_t> rewarmSteps(static_cast<size_t>(numSlots_), 0);
  for (int si = 0; si < totalOutputSlots_; si++) {
    const int producer = producerStep[si];
    if (producer < 0) continue;
    if (staleSlots[si] || rewarmSlots[si]) slots_[producer].bumpGeneration();
    if (staleSlots[si]) staleSteps[producer] = 1;
    if (rewarmSlots[si]) rewarmSteps[producer] = 1;
  }
  // Direct external consumers (a slot input wired straight to an external
  // input, inputSourceIndices[i] < 0) are NOT covered by the staleSlots/
  // rewarmSlots output-slot tracking above -- that only tracks slots whose
  // OWN output IS the external input or a view of it (identity/view chains).
  // A slot that simply reads the external input as an operand (e.g. a matmul
  // taking it directly as A/B) was invisible to the propagation loop below,
  // so its owning segment's argTableGeneration never bumped on an address or
  // layout change. This used to be patched locally for batched-GEMM groups
  // only (a hand-rolled walk over batchedGemmGroups_ clearing a group-local
  // ptrStable flag); fixed here instead, generically, so every consumer of
  // GraphSegmentExec::markArgsStale() -- CUDA graph capture args, Triton
  // compiled kernel args, and the batched-GEMM pointer-array cache alike --
  // observes it through the one argTableGeneration primitive.
  std::vector<uint8_t> addrChangedExternal(static_cast<size_t>(count), 0);
  std::vector<uint8_t> layoutChangedExternal(static_cast<size_t>(count), 0);
  for (const Change& change : changes) {
    if (change.ext < 0 || change.ext >= count) continue;
    if (change.addressChanged) addrChangedExternal[static_cast<size_t>(change.ext)] = 1;
    if (change.layoutChanged) layoutChangedExternal[static_cast<size_t>(change.ext)] = 1;
  }
  for (int s = 0; s < numSlots_; s++) {
    for (int i = 0; i < slots_[s].wiring.numInputs; i++) {
      const int src = slots_[s].wiring.inputSourceIndices[i];
      if (src < 0) {
        const int ext = -(src + 1);
        if (ext < 0 || ext >= count) continue;
        if (addrChangedExternal[static_cast<size_t>(ext)]) staleSteps[s] = 1;
        if (layoutChangedExternal[static_cast<size_t>(ext)]) rewarmSteps[s] = 1;
        continue;
      }
      if (src >= totalOutputSlots_) continue;
      if (staleSlots[src]) staleSteps[s] = 1;
      if (rewarmSlots[src]) rewarmSteps[s] = 1;
    }
  }
  // A batched-GEMM group's trigger/member slots are ordinary slots inside
  // one or more owning segments (detectBatchedGemmGroups only ever groups
  // slots drawn from a single segment's own [startSlot, endSlot] range;
  // reconcileSlotDispatchAfterMerge's post-merge orphan re-grouping can
  // later union members from a few different original segments -- see
  // BatchedGemmGroup::ownerSegmentIndices). The direct-external-read
  // propagation above already marks staleSteps/rewarmSteps for those slots
  // when their operand moves, so the generic per-segment loop below (which
  // calls seg.exec.markArgsStale()) already covers every owning segment of
  // every batched-GEMM group -- no separate batchedGemmGroups_ walk or
  // group-local staleness flag is needed. The CUDA batched-GEMM hot path
  // (NativeDynamicShapePlan_batchgemm.cu) compares group.resolvedArgGeneration
  // against the live sum of segments_[idx].exec.argTableGeneration over
  // group.ownerSegmentIndices and re-resolves its A/B/C pointer arrays
  // whenever they no longer match.
  std::vector<uint8_t> coveredSteps(static_cast<size_t>(numSlots_), 0);
  int staleSegments = 0, rewarmedSegments = 0;
  // Invalidating a capture tears down process-wide state (Triton cache entries,
  // graphs, workspaces, pool pins). execute() takes the warmup mutex only after
  // this rebind, so take it here, as every other invalidation does, whenever a
  // segment must re-warm. Unchanged replays stay lock-free.
  int lockDevice = sd::graph::dspGetCurrentDevice();
  if (lockDevice < 0 || lockDevice >= kMaxDevices) lockDevice = 0;
  std::unique_lock<std::mutex> rewarmLock(g_warmupSerializationMtx[lockDevice], std::defer_lock);
  if (std::find(rewarmSteps.begin(), rewarmSteps.end(), 1) != rewarmSteps.end()) rewarmLock.lock();
  for (auto& seg : segments_) {
    bool stale = false, rewarm = false;
    for (int s = std::max(0, seg.def.startSlot); s <= seg.def.endSlot && s < numSlots_; s++) {
      coveredSteps[s] = 1;
      stale = stale || staleSteps[s];
      rewarm = rewarm || rewarmSteps[s];
    }
    if (rewarm) {
      if (seg.resolvedGraphBackendPolicy.artifactKind == GraphBackendArtifactKind::DIRECT_COMPILED &&
          seg.compiledGraphBackendArtifact != nullptr) {
        // DIRECT_COMPILED segments detect the drifted external layout through
        // computeSegmentShapeKey() -> hasDrifted() -> shape_change_warmup in
        // executeSegmentWithSpecificBackend; wiping compiledShapeKey and
        // resolvedGraphBackend here would erase the drift signal.
        seg.exec.markArgsStale();
        staleSegments++;
      } else {
        SegmentLifecycle::invalidateSegmentCaptures(this, seg, "external_alias_rebind");
        seg.exec.resetForWarmup();
        seg.exec.markArgsStale();
        rewarmedSegments++;
      }
    } else if (stale) {
      seg.exec.markArgsStale();
      staleSegments++;
    }
  }
  for (int s = 0; s < numSlots_; s++) {
    if (rewarmSteps[s] && !coveredSteps[s]) resetSlotStatesForSegment(s, s);
  }
  if (rewarmedSegments > 0 && planLifecycle_.isReplaying()) planLifecycle_.unseal();

  DSP_DIAG(MEMORY, "EXT_REBIND: changedInputs=%d repointed=%d reminted=%d dropped=%d "
           "staleSegments=%d rewarmedSegments=%d phase=%s execCount=%d",
           (int)changes.size(), repointed, reminted, dropped, staleSegments,
           rewarmedSegments, planLifecycle_.displayName(), executeCount_);
}

// The most elements a keyed external input's values are recorded for: the bound a
// slot descriptor keys values under (RowDispatchDescribe.cpp kMaxDescribedValues).
static constexpr LongType kMaxKeyedExternalValues = LongType{1} << 16;

// Single-pass typed extraction of host-current array elements into double vector.
// Replaces per-element arr->e<double>(j) (~0.23 us/elem across hundreds of constant
// weight tensors -> ~380 ms on every new-shape plan) with a tight typed loop (~1 ns/elem).
static void copyExternalValuesAsDouble_(NDArray* arr, std::vector<double>& out, LongType length) {
  out.resize(static_cast<size_t>(length));
  if (length <= 0) return;
  double* dst = out.data();
  if (shape::isDenseRowMajor(arr->shapeInfo())) {
    const void* buf = arr->buffer();
    switch (arr->dataType()) {
      case DataType::FLOAT32: {
        const auto* src = static_cast<const float*>(buf);
        for (LongType j = 0; j < length; ++j) dst[j] = static_cast<double>(src[j]);
        return;
      }
      case DataType::DOUBLE: {
        const auto* src = static_cast<const double*>(buf);
        std::memcpy(dst, src, static_cast<size_t>(length) * sizeof(double));
        return;
      }
      case DataType::INT64: {
        const auto* src = static_cast<const int64_t*>(buf);
        for (LongType j = 0; j < length; ++j) dst[j] = static_cast<double>(src[j]);
        return;
      }
      case DataType::INT32: {
        const auto* src = static_cast<const int32_t*>(buf);
        for (LongType j = 0; j < length; ++j) dst[j] = static_cast<double>(src[j]);
        return;
      }
      case DataType::INT16: {
        const auto* src = static_cast<const int16_t*>(buf);
        for (LongType j = 0; j < length; ++j) dst[j] = static_cast<double>(src[j]);
        return;
      }
      case DataType::INT8: {
        const auto* src = static_cast<const int8_t*>(buf);
        for (LongType j = 0; j < length; ++j) dst[j] = static_cast<double>(src[j]);
        return;
      }
      case DataType::UINT8: {
        const auto* src = static_cast<const uint8_t*>(buf);
        for (LongType j = 0; j < length; ++j) dst[j] = static_cast<double>(src[j]);
        return;
      }
      case DataType::BOOL: {
        const auto* src = static_cast<const bool*>(buf);
        for (LongType j = 0; j < length; ++j) dst[j] = src[j] ? 1.0 : 0.0;
        return;
      }
      default:
        break;
    }
  }
  for (LongType j = 0; j < length; ++j) dst[j] = arr->e<double>(j);
}

namespace {
struct ArmedSteadyStateExternalSurface {
  const NativeDynamicShapePlan* plan = nullptr;
  NDArray* const* externalInputs = nullptr;
  int numExternalInputs = 0;
  uint64_t token = 0;
  bool armed = false;
};
struct ExtHotEntry {
  NDArray* arr = nullptr;
  DataBuffer* db = nullptr;
  const ConstantShapeBuffer* shapeBuf = nullptr;
  LongType offset = 0;
};
struct ExtColdEntry {
  void* special = nullptr;
  long long addr = 0;
  size_t bufBytes = 0;
  const LongType* shapeInfo = nullptr;
  bool pinnedSpecialImmutable = false;
};
struct UnpinnedExtCheck {
  int extIdx = 0;
  DataBuffer* db = nullptr;
  void* special = nullptr;
  long long addr = 0;
  size_t bufBytes = 0;
  const ConstantShapeBuffer* shapeBuf = nullptr;
  const LongType* shapeInfo = nullptr;
  bool checkSpecial = false;
};
struct RecordExtSnap {
  const NativeDynamicShapePlan* plan = nullptr;
  const NativeSlot* slotsPtr = nullptr;
  int count = 0;
  uint64_t surfaceToken = 0;
  const void* recordsData = nullptr;
  bool hasPinnedEntries = false;
  bool allShapeBufsNonNull = false;
  bool allArrsNonNull = false;
  uint64_t frozenPinDestructions = 0;
  uint64_t frozenRefReleaseEpoch = 0;
  std::vector<ExtHotEntry> hot;
  std::vector<ExtColdEntry> cold;
  std::vector<UnpinnedExtCheck> unpinnedChecks;
  std::vector<int> refreshValueIndices;
};
struct DeviceManagedMemoEntry {
  const NDArray* arr = nullptr;
  const DataBuffer* db = nullptr;
  void* special = nullptr;
  LongType offset = 0;
  const ConstantShapeBuffer* shapeBuf = nullptr;
  uint8_t state = 0;  // 0 = unset, 1 = false, 2 = true
};
struct DeviceManagedPlanMemo {
  const NativeDynamicShapePlan* plan = nullptr;
  uint64_t epoch = 0;
  size_t addrCount = 0;
  std::vector<DeviceManagedMemoEntry> entries;
};
enum class CachePosOpKind : uint8_t { OTHER = 0, DPA_V2 = 1, ONNX_MHA = 2 };
struct CachedCachePosSlot {
  int slotIdx = -1;
  CachePosOpKind kind = CachePosOpKind::OTHER;
  LongType opHash = 0;
  LongType kvQuantFormat = 0;
  int qSrc = 0;
  int kSrc = 0;
  int vSrc = 0;
  int kcSrc = 0;
  int vcSrc = 0;
  int posSrc = 0;
};
struct CachedCachePosList {
  const NativeDynamicShapePlan* plan = nullptr;
  const NativeSlot* slotsPtr = nullptr;
  int numSlots = 0;
  int startSlot = 0;
  int endSlot = 0;
  size_t count = 0;
  int firstSlot = -1;
  int lastSlot = -1;
  std::vector<CachedCachePosSlot> items;
};
struct CachePosListKey {
  const NativeDynamicShapePlan* plan = nullptr;
  const NativeSlot* slotsPtr = nullptr;
  int numSlots = 0;
  int startSlot = 0;
  int endSlot = 0;
  size_t count = 0;
  int firstSlot = -1;
  int lastSlot = -1;
  bool operator==(const CachePosListKey& o) const {
    return plan == o.plan && slotsPtr == o.slotsPtr && numSlots == o.numSlots &&
           startSlot == o.startSlot && endSlot == o.endSlot && count == o.count &&
           firstSlot == o.firstSlot && lastSlot == o.lastSlot;
  }
};
struct CachePosListKeyHash {
  size_t operator()(const CachePosListKey& k) const noexcept {
    size_t h = reinterpret_cast<uintptr_t>(k.plan);
    h ^= (reinterpret_cast<uintptr_t>(k.slotsPtr) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
    h ^= (static_cast<size_t>(k.numSlots) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
    h ^= ((static_cast<size_t>(static_cast<uint32_t>(k.startSlot)) << 32) |
          static_cast<size_t>(static_cast<uint32_t>(k.endSlot)));
    h ^= (k.count + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
    h ^= ((static_cast<size_t>(static_cast<uint32_t>(k.firstSlot)) << 32) |
          static_cast<size_t>(static_cast<uint32_t>(k.lastSlot)));
    return h;
  }
};
struct CachePosListCacheTls {
  CachePosListKey lastKey{};
  const CachedCachePosList* lastVal = nullptr;
  std::unordered_map<CachePosListKey, CachedCachePosList, CachePosListKeyHash> map;
};

// Single TLS block for recordExternalInputs + armed surface token + device-managed
// external input memo + cache-position replay guard cache: one __emutls_get_address
// lookup per call on Android (minSdk=28) instead of separate TLS lookups, plus O(1) MRU.
struct RecordExtTls {
  ArmedSteadyStateExternalSurface armedSurface;
  std::vector<RecordExtSnap> snaps;
  size_t lastSnapIdx = 0;
  DeviceManagedPlanMemo dmMemo;
  CachePosListCacheTls cachePosListCache;
};
thread_local RecordExtTls tl_recordExt;
std::atomic<uint64_t> g_nextExternalSurfaceToken{1};
}  // namespace

uint64_t dspDeviceManagedExternalEpoch() noexcept {
  return g_deviceManagedExternalEpoch.load(std::memory_order_acquire);
}

void armSteadyStateExternalSurfaceToken(const NativeDynamicShapePlan* plan,
                                        NDArray* const* externalInputs,
                                        int numExternalInputs, bool allow) {
  auto& armedSurface = tl_recordExt.armedSurface;
  if (!allow || plan == nullptr || externalInputs == nullptr || numExternalInputs <= 0 ||
      armedSurface.plan != plan ||
      armedSurface.externalInputs != externalInputs ||
      armedSurface.numExternalInputs != numExternalInputs ||
      armedSurface.token == 0) {
    armedSurface.armed = false;
    return;
  }
  armedSurface.armed = true;
}

uint64_t consumeArmedSteadyStateExternalSurfaceToken(const NativeDynamicShapePlan* plan,
                                                     NDArray* const* externalInputs,
                                                     int numExternalInputs) {
  auto& armedSurface = tl_recordExt.armedSurface;
  const ArmedSteadyStateExternalSurface cur = armedSurface;
  armedSurface.armed = false;
  if (!cur.armed || cur.token == 0 || plan == nullptr || externalInputs == nullptr ||
      numExternalInputs <= 0 || cur.plan != plan || cur.externalInputs != externalInputs ||
      cur.numExternalInputs != numExternalInputs) {
    return 0;
  }
  return cur.token;
}

void NativeDynamicShapePlan::recordExternalInputs(NDArray** externalInputs, int numExternalInputs) {
  const int count = (externalInputs != nullptr && numExternalInputs > 0) ? numExternalInputs : 0;
  auto& tls = tl_recordExt;
  tls.armedSurface = {};

  // Fast steady-state path: split snapshot into an L1-resident 32-byte hot array
  // (2 entries per 64B cache line -> ~28 KB for 870 externals vs ~63 KB previously)
  // plus cold fields checked only for the ~10-30 unpinned dynamic inputs when
  // frozen pins are valid.
  RecordExtSnap* snap = nullptr;
  if (tls.lastSnapIdx < tls.snaps.size()) {
    auto& mru = tls.snaps[tls.lastSnapIdx];
    if (mru.plan == this && mru.slotsPtr == slots_ && mru.count == count) {
      snap = &mru;
    }
  }
  if (snap == nullptr) {
    for (size_t i = 0; i < tls.snaps.size(); ++i) {
      auto& entry = tls.snaps[i];
      if (entry.plan == this && entry.slotsPtr == slots_ && entry.count == count) {
        snap = &entry;
        tls.lastSnapIdx = i;
        break;
      }
    }
  }
  auto stampPinnedEntries = [&](RecordExtSnap* target) {
    target->hasPinnedEntries = false;
    target->unpinnedChecks.clear();
    if (!planLifecycle_.isInFrozenOrReplayState() || frozenProtectedRefBuffers_.empty()) {
      return;
    }
    const uint64_t destr = g_frozenPinDestructions.load(std::memory_order_acquire);
    const uint64_t rel = g_frozenRefReleaseEpoch.load(std::memory_order_acquire);
    std::unordered_set<const DataBuffer*> pinnedSet;
    pinnedSet.reserve(frozenProtectedRefBuffers_.size() * 2);
    for (const DataBuffer* pdb : frozenProtectedRefBuffers_) {
      if (pdb != nullptr) pinnedSet.insert(pdb);
    }
    bool anyPinned = false;
    const size_t n = target->hot.size();
    for (size_t i = 0; i < n; ++i) {
      const auto& h = target->hot[i];
      auto& c = target->cold[i];
      const bool pinned =
          h.arr != nullptr && h.db != nullptr && c.special != nullptr && pinnedSet.count(h.db) != 0;
      c.pinnedSpecialImmutable = pinned;
      if (pinned) {
        anyPinned = true;
        if (h.shapeBuf == nullptr) {
          target->unpinnedChecks.push_back(
              {static_cast<int>(i), h.db, c.special, c.addr, c.bufBytes, h.shapeBuf, c.shapeInfo, false});
        }
      } else {
        target->unpinnedChecks.push_back(
            {static_cast<int>(i), h.db, c.special, c.addr, c.bufBytes, h.shapeBuf, c.shapeInfo, true});
      }
    }
    if (anyPinned &&
        g_frozenPinDestructions.load(std::memory_order_acquire) == destr &&
        g_frozenRefReleaseEpoch.load(std::memory_order_acquire) == rel) {
      target->frozenPinDestructions = destr;
      target->frozenRefReleaseEpoch = rel;
      target->hasPinnedEntries = true;
    } else {
      target->unpinnedChecks.clear();
      for (auto& c : target->cold) c.pinnedSpecialImmutable = false;
    }
  };
  if (count > 0 && snap != nullptr &&
      snap->recordsData == lastExternalInputRecords_.data() &&
      static_cast<int>(lastExternalInputsCopy_.size()) == count &&
      static_cast<int>(lastExternalInputRecords_.size()) == count &&
      static_cast<int>(lastExternalInputAddrs_.size()) == count &&
      static_cast<int>(lastExternalInputShapeInfoPtrs_.size()) == count &&
      static_cast<int>(lastExternalInputOffsets_.size()) == count &&
      static_cast<int>(keyedExternalInputs_.size()) == count &&
      static_cast<int>(lastExternalInputValuePtrs_.size()) == count &&
      static_cast<int>(lastExternalInputValueCounts_.size()) == count &&
      static_cast<int>(snap->hot.size()) == count &&
      static_cast<int>(snap->cold.size()) == count) {
    bool allIdentical = true;
    const bool pinsValid =
        snap->hasPinnedEntries &&
        g_frozenPinDestructions.load(std::memory_order_acquire) == snap->frozenPinDestructions &&
        g_frozenRefReleaseEpoch.load(std::memory_order_acquire) == snap->frozenRefReleaseEpoch;
    const auto* hotData = snap->hot.data();
    const auto* coldData = snap->cold.data();
    if (pinsValid) {
      if (snap->allArrsNonNull && snap->allShapeBufsNonNull) {
        // NDArray hot fields (_buffer, _shapeInfoBuffer, _offset) all reside in
        // Cache Line 0 (sizeof(NDArray) == 64), and 870 NDArray headers = ~55 KB
        // which fits cleanly in L2 cache across consecutive decode tokens. Use
        // temporal prefetch (locality=3 -> ARM64 prfm pldl1keep) rather than
        // non-temporal streaming (pldl1strm), which evicts headers between tokens.
        constexpr int kPfDist = 16;
        const int n = count;
        const int primeEnd = n < kPfDist ? n : kPfDist;
#if defined(__GNUC__) || defined(__clang__)
        for (int p = 0; p < primeEnd; ++p) {
          __builtin_prefetch(externalInputs[p], 0, 3);
        }
#endif
        const int pfLimit = n > kPfDist ? (n - kPfDist) : 0;
        int e = 0;
        for (; e + 4 <= pfLimit; e += 4) {
#if defined(__GNUC__) || defined(__clang__)
          __builtin_prefetch(externalInputs[e + kPfDist], 0, 3);
          __builtin_prefetch(externalInputs[e + kPfDist + 1], 0, 3);
          __builtin_prefetch(externalInputs[e + kPfDist + 2], 0, 3);
          __builtin_prefetch(externalInputs[e + kPfDist + 3], 0, 3);
#endif
          const auto& h0 = hotData[e];
          const auto& h1 = hotData[e + 1];
          const auto& h2 = hotData[e + 2];
          const auto& h3 = hotData[e + 3];
          NDArray* const arr0 = externalInputs[e];
          NDArray* const arr1 = externalInputs[e + 1];
          NDArray* const arr2 = externalInputs[e + 2];
          NDArray* const arr3 = externalInputs[e + 3];
          const uintptr_t ptrDiff =
              (reinterpret_cast<uintptr_t>(arr0) ^ reinterpret_cast<uintptr_t>(h0.arr)) |
              (reinterpret_cast<uintptr_t>(arr1) ^ reinterpret_cast<uintptr_t>(h1.arr)) |
              (reinterpret_cast<uintptr_t>(arr2) ^ reinterpret_cast<uintptr_t>(h2.arr)) |
              (reinterpret_cast<uintptr_t>(arr3) ^ reinterpret_cast<uintptr_t>(h3.arr));
          if (ptrDiff != 0) {
            allIdentical = false;
            break;
          }
          const uintptr_t fieldDiff =
              (reinterpret_cast<uintptr_t>(arr0->dataBuffer()) ^ reinterpret_cast<uintptr_t>(h0.db)) |
              (reinterpret_cast<uintptr_t>(arr0->shapeInfoConstBuffer()) ^ reinterpret_cast<uintptr_t>(h0.shapeBuf)) |
              static_cast<uintptr_t>(arr0->offset() ^ h0.offset) |
              (reinterpret_cast<uintptr_t>(arr1->dataBuffer()) ^ reinterpret_cast<uintptr_t>(h1.db)) |
              (reinterpret_cast<uintptr_t>(arr1->shapeInfoConstBuffer()) ^ reinterpret_cast<uintptr_t>(h1.shapeBuf)) |
              static_cast<uintptr_t>(arr1->offset() ^ h1.offset) |
              (reinterpret_cast<uintptr_t>(arr2->dataBuffer()) ^ reinterpret_cast<uintptr_t>(h2.db)) |
              (reinterpret_cast<uintptr_t>(arr2->shapeInfoConstBuffer()) ^ reinterpret_cast<uintptr_t>(h2.shapeBuf)) |
              static_cast<uintptr_t>(arr2->offset() ^ h2.offset) |
              (reinterpret_cast<uintptr_t>(arr3->dataBuffer()) ^ reinterpret_cast<uintptr_t>(h3.db)) |
              (reinterpret_cast<uintptr_t>(arr3->shapeInfoConstBuffer()) ^ reinterpret_cast<uintptr_t>(h3.shapeBuf)) |
              static_cast<uintptr_t>(arr3->offset() ^ h3.offset);
          if (fieldDiff != 0) {
            allIdentical = false;
            break;
          }
        }
        if (allIdentical) {
          for (; e < pfLimit; ++e) {
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(externalInputs[e + kPfDist], 0, 3);
#endif
            const auto& h = hotData[e];
            NDArray* const arr = externalInputs[e];
            if (arr != h.arr) {
              allIdentical = false;
              break;
            }
            const uintptr_t fieldDiff =
                (reinterpret_cast<uintptr_t>(arr->dataBuffer()) ^ reinterpret_cast<uintptr_t>(h.db)) |
                (reinterpret_cast<uintptr_t>(arr->shapeInfoConstBuffer()) ^ reinterpret_cast<uintptr_t>(h.shapeBuf)) |
                static_cast<uintptr_t>(arr->offset() ^ h.offset);
            if (fieldDiff != 0) {
              allIdentical = false;
              break;
            }
          }
        }
        if (allIdentical) {
          for (; e < n; ++e) {
            const auto& h = hotData[e];
            NDArray* const arr = externalInputs[e];
            if (arr != h.arr) {
              allIdentical = false;
              break;
            }
            const uintptr_t fieldDiff =
                (reinterpret_cast<uintptr_t>(arr->dataBuffer()) ^ reinterpret_cast<uintptr_t>(h.db)) |
                (reinterpret_cast<uintptr_t>(arr->shapeInfoConstBuffer()) ^ reinterpret_cast<uintptr_t>(h.shapeBuf)) |
                static_cast<uintptr_t>(arr->offset() ^ h.offset);
            if (fieldDiff != 0) {
              allIdentical = false;
              break;
            }
          }
        }
      } else if (snap->allShapeBufsNonNull) {
        for (int e = 0; e < count; e++) {
#if defined(__GNUC__) || defined(__clang__)
          if (e + 16 < count && externalInputs[e + 16] != nullptr) {
            __builtin_prefetch(externalInputs[e + 16], 0, 3);
          }
#endif
          const auto& h = hotData[e];
          NDArray* arr = externalInputs[e];
          if (arr != h.arr) {
            allIdentical = false;
            break;
          }
          if (arr != nullptr &&
              ((reinterpret_cast<uintptr_t>(arr->dataBuffer()) ^ reinterpret_cast<uintptr_t>(h.db)) |
               (reinterpret_cast<uintptr_t>(arr->shapeInfoConstBuffer()) ^ reinterpret_cast<uintptr_t>(h.shapeBuf)) |
               static_cast<uintptr_t>(arr->offset() ^ h.offset)) != 0) {
            allIdentical = false;
            break;
          }
        }
      } else {
        for (int e = 0; e < count; e++) {
#if defined(__GNUC__) || defined(__clang__)
          if (e + 16 < count && externalInputs[e + 16] != nullptr) {
            __builtin_prefetch(externalInputs[e + 16], 0, 3);
          }
#endif
          const auto& h = hotData[e];
          NDArray* arr = externalInputs[e];
          if (arr != h.arr) {
            allIdentical = false;
            break;
          }
          if (arr != nullptr &&
              (arr->dataBuffer() != h.db ||
               (h.shapeBuf != nullptr && arr->shapeInfoConstBuffer() != h.shapeBuf) ||
               arr->offset() != h.offset)) {
            allIdentical = false;
            break;
          }
        }
      }
      if (allIdentical) {
        for (const UnpinnedExtCheck& u : snap->unpinnedChecks) {
          NDArray* arr = externalInputs[u.extIdx];
          if (arr != nullptr) {
            DataBuffer* db = u.db;
            if (db != nullptr) {
              if (u.checkSpecial) {
                void* sp = db->special();
                if (sp != u.special ||
                    (sp == nullptr && reinterpret_cast<long long>(db->primary()) != u.addr) ||
                    static_cast<size_t>(db->getLenInBytes()) != u.bufBytes) {
                  allIdentical = false;
                  break;
                }
              }
            } else if (u.special != nullptr || u.addr != 0 || u.bufBytes != 0) {
              allIdentical = false;
              break;
            }
            if (u.shapeBuf == nullptr && arr->shapeInfo() != u.shapeInfo) {
              allIdentical = false;
              break;
            }
          } else if (u.db != nullptr || u.special != nullptr || u.addr != 0 || hotData[u.extIdx].offset != 0 ||
                     u.bufBytes != 0 || u.shapeInfo != nullptr) {
            allIdentical = false;
            break;
          }
        }
      }
    } else {
      for (int e = 0; e < count; e++) {
        const auto& h = hotData[e];
        const auto& c = coldData[e];
        NDArray* arr = externalInputs[e];
        if (arr != h.arr) {
          allIdentical = false;
          break;
        }
        if (arr != nullptr) {
          DataBuffer* db = arr->dataBuffer();
          if (db != h.db) {
            allIdentical = false;
            break;
          }
          if (db != nullptr) {
            void* sp = db->special();
            if (sp != c.special ||
                (sp == nullptr && reinterpret_cast<long long>(db->primary()) != c.addr) ||
                static_cast<size_t>(db->getLenInBytes()) != c.bufBytes) {
              allIdentical = false;
              break;
            }
          } else if (c.special != nullptr || c.addr != 0 || c.bufBytes != 0) {
            allIdentical = false;
            break;
          }
          if (arr->offset() != h.offset) {
            allIdentical = false;
            break;
          }
          if (h.shapeBuf == nullptr || arr->shapeInfoConstBuffer() != h.shapeBuf) {
            if (arr->shapeInfo() != c.shapeInfo) {
              allIdentical = false;
              break;
            }
          }
        } else if (h.db != nullptr || c.special != nullptr || c.addr != 0 || h.offset != 0 ||
                   c.bufBytes != 0 || c.shapeInfo != nullptr) {
          allIdentical = false;
          break;
        }
      }
    }
    if (allIdentical) {
      if (!pinsValid && planLifecycle_.isInFrozenOrReplayState() &&
          !frozenProtectedRefBuffers_.empty()) {
        stampPinnedEntries(snap);
      }
      lastExternalInputs_ = lastExternalInputsCopy_.data();
      lastNumExternalInputs_ = count;
      const bool noGraphCompile = graphExecutionMode_ == GraphExecutionMode::GEM_SLOT_BY_SLOT ||
                                  getGraphBackendCandidates().empty();
      for (int e : snap->refreshValueIndices) {
        ExternalInputRecord& record = lastExternalInputRecords_[e];
        NDArray* arr = externalInputs[e];
        const DataBuffer* source = arr != nullptr ? arr->dataBuffer() : nullptr;
        const LongType offset = arr != nullptr ? arr->offset() : 0;
        const bool unchangedConstant = keyedExternalInputs_[e] == 1 && record.valuesRecorded &&
                                       record.valuesSource == source && record.valuesOffset == offset;
        if (!unchangedConstant) {
          record.values.clear();
          record.valuesRecorded = false;
          record.valuesSource = nullptr;
          record.valuesOffset = 0;
          if (!(keyedExternalInputs_[e] == 1 && noGraphCompile)) {
            const bool isEmptyArr = arr != nullptr && (arr->isEmpty() || arr->lengthOf() == 0);
            const bool keyable = keyedExternalInputs_[e] != 0 && arr != nullptr &&
                                 (isEmptyArr || arr->dataBuffer() != nullptr) &&
                                 arr->lengthOf() <= kMaxKeyedExternalValues && !DataTypeUtils::isS(arr->dataType());
            const bool hostConsumed = keyable && !isEmptyArr && keyedExternalInputs_[e] == 2;
            if (hostConsumed) NDArray::preparePrimaryUse({}, {arr});
            if (keyable && (isEmptyArr || hostConsumed || kernelspec::hostCurrentValues(arr))) {
              const LongType length = isEmptyArr ? 0 : arr->lengthOf();
              copyExternalValuesAsDouble_(arr, record.values, length);
              record.valuesRecorded = true;
              record.valuesSource = source;
              record.valuesOffset = offset;
            }
            if (hostConsumed) NDArray::registerPrimaryUse({}, {arr});
          }
        }
        if (record.valuesRecorded) {
          lastExternalInputValuePtrs_[e] = record.values.data();
          lastExternalInputValueCounts_[e] = static_cast<LongType>(record.values.size());
        } else {
          lastExternalInputValuePtrs_[e] = nullptr;
          lastExternalInputValueCounts_[e] = -1;
        }
      }
      tls.armedSurface = {this, externalInputs, count, snap->surfaceToken, false};
      return;
    }
  }

  rebindExternalInputAliases(externalInputs, count);
  // The array-of-pointers may be stack-allocated by the caller, so keep a copy.
  lastExternalInputsCopy_.assign(externalInputs, externalInputs + count);
  lastExternalInputs_ = count > 0 ? lastExternalInputsCopy_.data() : nullptr;
  lastNumExternalInputs_ = count;
  // The caller only guarantees its arrays for this call, so record what later
  // queries need now. Raw DataBuffer pointers only: no specialBuffer() side effects.
  lastExternalInputRecords_.resize(count);
  for (int e = 0; e < count; e++) {
    NDArray* arr = externalInputs[e];
    DataBuffer* db = arr != nullptr ? arr->dataBuffer() : nullptr;
    ExternalInputRecord& record = lastExternalInputRecords_[e];
    record.buffer = db;
    record.offset = arr != nullptr ? arr->offset() : 0;
    record.bufferBytes = db != nullptr ? db->getLenInBytes() : 0;
    const LongType* shapeInfo = arr != nullptr ? arr->shapeInfo() : nullptr;
    if (shapeInfo != nullptr) {
      const size_t siLen = static_cast<size_t>(shape::shapeInfoLength(shapeInfo));
      if (record.shapeInfo.size() != siLen ||
          (siLen > 0 && std::memcmp(record.shapeInfo.data(), shapeInfo, siLen * sizeof(LongType)) != 0)) {
        record.shapeInfo.assign(shapeInfo, shapeInfo + siLen);
      }
    } else {
      record.shapeInfo.clear();
    }
  }
  // ADR-0141 case-4 (single-writer fix): rebuild the GraphBackendRequest-facing
  // pointer table HERE, on the same thread and immediately after
  // lastExternalInputRecords_ is fully assigned above -- not inside
  // makeGraphBackendRequest(). makeGraphBackendRequest() is called from many
  // const, read-only call sites (buildSegments(), resegmentForFreeze(), every
  // per-segment compile/execute dispatch); rebuilding lastExternalInputShapeInfoPtrs_
  // there made it a hidden mutation of a shared vector with no single writer. This
  // function is the plan's one recorder of external-input state (see its own
  // contract above), so it is the only place that may reallocate this vector.
  lastExternalInputShapeInfoPtrs_.assign(count, nullptr);
  lastExternalInputOffsets_.assign(count, 0);
  for (int e = 0; e < count; e++) {
    const auto& shapeInfoRecord = lastExternalInputRecords_[e].shapeInfo;
    lastExternalInputShapeInfoPtrs_[e] = shapeInfoRecord.empty() ? nullptr : shapeInfoRecord.data();
    lastExternalInputOffsets_[e] = lastExternalInputRecords_[e].offset;
  }
  // Keyed values for admission (GraphBackendRequest::externalInputValues). The keyed set
  // is the wiring's own: a constant source, an external shape control, or a variable a
  // value-dependent slot declares as a shape value.
  if (static_cast<int>(keyedExternalInputs_.size()) != count) {
    keyedExternalInputs_.assign(count, 0);
    // The declared shape-value input of a value-dependent slot whose source is a VARIABLE
    // (concat's axis tensor held in a variable): describeSlot keys that operand
    // (kernelspec::describeSlot, `shapeValue`) and the slot's shape function reads its values
    // on the host each execution, exactly as it reads an external shape control's. Admission
    // describes the slot from this record, so the record holds those values too; a slot whose
    // record lacked them described its control as unavailable.
    const auto variableShapeValueInput = [](const NativeSlot& slot, int input) {
      if (!slot.hasValueDependentShape() || slot.ident.op == nullptr || slot.wiring.inputSourceTypes == nullptr ||
          slot.wiring.inputSourceTypes[input] != SOURCE_VARIABLE) {
        return false;
      }
      const auto* descriptor = slot.ident.op->getOpDescriptor();
      return descriptor != nullptr && descriptor->declaresShapeValueInputs() &&
             descriptor->usesInputValuesForShape(input, slot.wiring.numInputs, slot.args.numIArgs, slot.args.bArgs,
                                                 slot.args.numBArgs);
    };
    for (int s = 0; s < numSlots_; s++) {
      const NativeSlot& slot = slots_[s];
      if (slot.wiring.inputSourceIndices == nullptr) continue;
      for (int i = 0; i < slot.wiring.numInputs; i++) {
        const int src = slot.wiring.inputSourceIndices[i];
        if (src >= 0 || -(src + 1) >= count) continue;
        char& keyed = keyedExternalInputs_[-(src + 1)];
        const bool declaredControlInput =
            slot.ident.op != nullptr && slot.ident.op->getOpDescriptor() != nullptr &&
            slot.ident.op->getOpDescriptor()->inputRole(i, slot.wiring.numInputs, slot.args.numIArgs, slot.args.bArgs,
                                                        slot.args.numBArgs) == sd::ops::InputRole::CONTROL;
        if (dsp::isExternalShapeControlInput(slot, i) || variableShapeValueInput(slot, i) || declaredControlInput) {
          keyed = 2;
        } else if (keyed == 0 && slot.wiring.inputSourceTypes != nullptr &&
                   slot.wiring.inputSourceTypes[i] == SOURCE_CONSTANT) {
          keyed = 1;
        }
      }
    }
  }
  lastExternalInputValuePtrs_.assign(count, nullptr);
  lastExternalInputValueCounts_.assign(count, -1);
  const bool noGraphCompile = graphExecutionMode_ == GraphExecutionMode::GEM_SLOT_BY_SLOT ||
                              getGraphBackendCandidates().empty();
  for (int e = 0; e < count; e++) {
    ExternalInputRecord& record = lastExternalInputRecords_[e];
    NDArray* arr = externalInputs[e];
    const DataBuffer* source = arr != nullptr ? arr->dataBuffer() : nullptr;
    const LongType offset = arr != nullptr ? arr->offset() : 0;
    const bool unchangedConstant = keyedExternalInputs_[e] == 1 && record.valuesRecorded &&
                                   record.valuesSource == source && record.valuesOffset == offset;
    if (!unchangedConstant) {
      record.values.clear();
      record.valuesRecorded = false;
      record.valuesSource = nullptr;
      record.valuesOffset = 0;
      if (!(keyedExternalInputs_[e] == 1 && noGraphCompile)) {
        // Keyed, small, non-string arrays only: the same bound a slot descriptor keys values
        // under. An external shape control (2) is host-consumed by definition (shape functions
        // read its values), so it declares a host read through the tick system: prepare moves
        // the values only when the host side is stale, register records the read. This runs at
        // execute entry, never inside a capture. A constant source (1) is keyed only when its
        // host side is already current and a graph compilation backend can consume it.
        const bool isEmptyArr = arr != nullptr && (arr->isEmpty() || arr->lengthOf() == 0);
        const bool keyable = keyedExternalInputs_[e] != 0 && arr != nullptr &&
                             (isEmptyArr || arr->dataBuffer() != nullptr) &&
                             arr->lengthOf() <= kMaxKeyedExternalValues && !DataTypeUtils::isS(arr->dataType());
        const bool hostConsumed = keyable && !isEmptyArr && keyedExternalInputs_[e] == 2;
        if (hostConsumed) NDArray::preparePrimaryUse({}, {arr});
        if (keyable && (isEmptyArr || hostConsumed || kernelspec::hostCurrentValues(arr))) {
          const LongType length = isEmptyArr ? 0 : arr->lengthOf();
          copyExternalValuesAsDouble_(arr, record.values, length);
          record.valuesRecorded = true;
          record.valuesSource = source;
          record.valuesOffset = offset;
        }
        if (hostConsumed) NDArray::registerPrimaryUse({}, {arr});
      }
    }
    if (record.valuesRecorded) {
      lastExternalInputValuePtrs_[e] = record.values.data();
      lastExternalInputValueCounts_[e] = static_cast<LongType>(record.values.size());
    }
  }
  recordLastExternalInputAddresses(externalInputs, count);
  if (count > 0) {
    if (snap == nullptr) {
      if (tls.snaps.size() >= 16) tls.snaps.clear();
      tls.snaps.push_back(RecordExtSnap{});
      tls.lastSnapIdx = tls.snaps.size() - 1;
      snap = &tls.snaps.back();
      snap->plan = this;
      snap->slotsPtr = slots_;
      snap->count = count;
    }
    snap->surfaceToken = g_nextExternalSurfaceToken.fetch_add(1, std::memory_order_relaxed);
    snap->recordsData = lastExternalInputRecords_.data();
    snap->hot.resize(static_cast<size_t>(count));
    snap->cold.resize(static_cast<size_t>(count));
    snap->refreshValueIndices.clear();
    bool allShapeBufs = true;
    bool allArrs = true;
    for (int e = 0; e < count; e++) {
      NDArray* arr = externalInputs[e];
      if (arr == nullptr) allArrs = false;
      DataBuffer* db = arr != nullptr ? arr->dataBuffer() : nullptr;
      void* sp = db != nullptr ? db->special() : nullptr;
      const ConstantShapeBuffer* sbuf = arr != nullptr ? arr->shapeInfoConstBuffer() : nullptr;
      if (arr != nullptr && sbuf == nullptr) allShapeBufs = false;
      const ExternalInputRecord& rec = lastExternalInputRecords_[e];
      snap->hot[static_cast<size_t>(e)] = {arr, db, sbuf, rec.offset};
      snap->cold[static_cast<size_t>(e)] = {
          sp,
          lastExternalInputAddrs_[e],
          rec.bufferBytes,
          arr != nullptr ? arr->shapeInfo() : nullptr,
          false};
      const char keyedKind = keyedExternalInputs_[e];
      if (keyedKind == 2) {
        snap->refreshValueIndices.push_back(e);
      } else if (keyedKind == 1 && !rec.valuesRecorded && arr != nullptr) {
        // Large constant weights (> kMaxKeyedExternalValues) and string constants
        // remain permanently unkeyable while allIdentical holds, so exclude them
        // from per-token refreshValueIndices scanning.
        const bool isEmptyArr = arr->isEmpty() || arr->lengthOf() == 0;
        if ((isEmptyArr || db != nullptr) &&
            arr->lengthOf() <= kMaxKeyedExternalValues &&
            !DataTypeUtils::isS(arr->dataType())) {
          snap->refreshValueIndices.push_back(e);
        }
      }
    }
    snap->allShapeBufsNonNull = allShapeBufs;
    snap->allArrsNonNull = allArrs;
    stampPinnedEntries(snap);
    tls.armedSurface = {this, externalInputs, count, snap->surfaceToken, false};
  }
}

NDArray* NativeDynamicShapePlan::ensurePlaceholderStagingFromRecord(int extIdx) {
  if (extIdx < 0 || extIdx >= numExternalInputs_) return nullptr;
  if (placeholderStagingBuffers_ != nullptr && placeholderStagingBuffers_[extIdx] != nullptr) {
    return placeholderStagingBuffers_[extIdx];
  }
  if (extIdx >= static_cast<int>(lastExternalInputRecords_.size())) return nullptr;
  ExternalInputRecord& record = lastExternalInputRecords_[extIdx];
  if (record.shapeInfo.empty() || record.bufferBytes == 0) return nullptr;
  LongType* shapeInfo = record.shapeInfo.data();
  if (shape::isEmptyConst(shapeInfo) || shape::length(shapeInfo) <= 0) return nullptr;

  if (placeholderStagingBuffers_ == nullptr) {
    placeholderStagingBuffers_ = new NDArray*[numExternalInputs_]();
  }
  if (effectiveExternals_ == nullptr) {
    effectiveExternals_ = new NDArray*[numExternalInputs_]();
  }
  // Preserve the backing layout and offset, not just the logical shape: offset
  // views and quantized caches can have storage outside lengthOf(). Writable state
  // is checked against this complete storage contract, including singleton
  // strides, padding and offset, on the next execution.
  const DataType dtype = ArrayOptions::dataType(shapeInfo);
  auto* storage = new DataBuffer(static_cast<LongType>(record.bufferBytes), dtype, nullptr, false);
  NDArray* staging = nullptr;
  try {
    // Built with the record's real descriptor and offset, so the constructor's span check sees the
    // layout the replica serves: a dense stand-in at record.offset can overrun storage the real
    // strides fit. The staging array owns the storage.
    staging = new NDArray(storage, shapeInfo, LaunchContext::defaultContext(), record.offset,
                          /*ownsBuffer=*/true);
  } catch (...) {
    if (staging != nullptr) delete staging;
    else delete storage;
    throw;
  }
  placeholderStagingBuffers_[extIdx] = staging;
  return staging;
}

void NativeDynamicShapePlan::markExternalInputVariable(int extIdx) {
  DSP_DIAG(EXECUTE, "markExternalInputVariable: CALLED extIdx=%d numExt=%d",
           extIdx, numExternalInputs_);
  if (extIdx < 0 || extIdx >= numExternalInputs_) return;

  // Resize if needed (covers plans loaded from binary that didn't populate this vector).
  if (externalInputIsVariable_.empty()) {
    externalInputIsVariable_.resize(numExternalInputs_, false);
  }
  if (extIdx >= static_cast<int>(externalInputIsVariable_.size())) {
    externalInputIsVariable_.resize(numExternalInputs_, false);
  }

  bool wasAlreadyVariable = externalInputIsVariable_[extIdx];
  DSP_DIAG(EXECUTE, "markExternalInputVariable: ext[%d] %s", extIdx,
           wasAlreadyVariable ? "ALREADY variable" : "marking as variable NOW");

  externalInputIsVariable_[extIdx] = true;

  if (!wasAlreadyVariable) {
    // ── Update variable index caches ──────────────────────────────────────────
    // Rebuild cachedVariableExtIndices_ from the authoritative
    // externalInputIsVariable_ vector so sync paths and introspection APIs
    // reflect the new variable set immediately.
    cachedVariableExtIndices_.clear();
    variableExternalInputIndices_.clear();
    variableIndicesCached_ = false;
    for (int i = 0; i < static_cast<int>(externalInputIsVariable_.size()); i++) {
      if (externalInputIsVariable_[i]) {
        cachedVariableExtIndices_.push_back(i);
      }
    }

    // Recompute transitive variable dependency since the variable set changed.
    computeSlotVariableDependency();
  }

  // Only invalidate captures when the variable status actually changed.
  // Redundant marks (ext already variable) must NOT invalidate — each
  // invalidation resets segment execution counts and forces re-warmup +
  // re-capture of CUDA graphs, which in a 60-KV-cache model means 60+
  // redundant invalidations that prevent the graph from ever stabilizing.
  if (!wasAlreadyVariable && !planLifecycle_.isSlotBySlot()) {
    DSP_DIAG(EXECUTE, "markExternalInputVariable: ext[%d] invalidating captures "
             "after explicit variable mark (segments=%d phase=%s)",
             extIdx, (int)segments_.size(), planLifecycle_.displayName());
    if (planLifecycle_.isReplaying()) {
      planLifecycle_.unseal();
    } else if (planLifecycle_.isInFrozenOrReplayState()) {
      planLifecycle_.recordPointersUnstable();
    }
    frozenSnapshot_.clear();
    frozenConstantDetectionDone_ = false;
    clearSealedFrozenConstantBuffers(this);
    planLifecycle_.invalidateCompilation(
        "external input " + std::to_string(extIdx) + " marked variable");
    for (auto& seg : segments_) {
      SegmentLifecycle::invalidateSegmentCaptures(this, seg, "mark_external_input_variable");
    }
    clearGpuBackendFailedCache();
    platformClearCastCache();
  } else if (wasAlreadyVariable) {
    DSP_DIAG(EXECUTE, "markExternalInputVariable: ext[%d] name='%s' ALREADY variable — "
             "skipping invalidation (captures remain valid)",
             extIdx,
             (extIdx < static_cast<int>(externalInputNames_.size()))
                 ? externalInputNames_[extIdx].c_str() : "?");
  }

  // ── Staging buffer cleanup (only when variable status actually changed) ───
  // If staging buffers exist, the CUDA graph was captured reading from staging
  // addresses. The staging buffer for the newly-variable input may not exist
  // yet (it was a weight before). Pre-allocate it so ensureAndSyncStagingBuffers
  // can D2D-copy into it before the next replay.
  if (!wasAlreadyVariable &&
      (effectiveExternals_ != nullptr || placeholderStagingBuffers_ != nullptr)) {
    // Clear stale staging address records so frozenFastPath CHECK 3 doesn't
    // compare new staging addresses against old (potentially freed) ones.
    prevStagingAddresses_.clear();
  }

  // Pre-allocate staging buffer for the marked input so getStagingBufferAddress()
  // returns non-zero immediately after markVariable (before the plan re-enters
  // composite replay where ensureAndSyncStagingBuffers normally allocates).
  // Build it from the layout recorded at the last execute, never from the array
  // that execute was given: its owner may already have deleted that wrapper (an
  // execution binding deletes its wrappers when its lease closes). With nothing
  // recorded, ensureAndSyncStagingBuffers allocates staging from the next
  // execute's array.
  // A variable that is not a placeholder, or an input whose recorded address is
  // registered device-managed state (in-place KV, recurrent state, a decode loop's
  // own inputs), is passed through by staging, which never reads a staging copy:
  // allocating one only duplicates the caller's buffer (a full KV cache per input).
  void* recordedResident = extIdx < static_cast<int>(lastExternalInputRecords_.size())
      ? lastExternalInputRecords_[extIdx].residentDeviceAddress : nullptr;
  if (isDeviceManagedExternalAddress(extIdx, recordedResident)) {
    DSP_DIAG(EXECUTE, "markExternalInputVariable: ext[%d] is device-managed; no staging "
             "pre-allocation (its live buffer is passed through)", extIdx);
  } else {
    ensurePlaceholderStagingFromRecord(extIdx);
  }

  // Re-detect frozen constants ONLY when the variable set actually changed —
  // redundant marks (wasAlreadyVariable == true) from per-prompt prefill/decode
  // entry must not wipe frozenConstantDetectionDone_ and trigger full re-scans.
  if (!wasAlreadyVariable) {
    frozenConstantDetectionDone_ = false;
    clearSealedFrozenConstantBuffers(this);
    if (invalidatePlanPureConstantsIfExtUsed(this, extIdx, slots_, numSlots_, outputSlots_,
                                             totalOutputSlots_, slotOwnership_, planOwnedArrays_)) {
      shapePrePassDone_ = false;
    }
  }

  const char* name = (extIdx < static_cast<int>(externalInputNames_.size()))
                     ? externalInputNames_[extIdx].c_str() : "?";
  DSP_DIAG(EXECUTE, "markExternalInputVariable: ext[%d] name='%s' now variable. "
           "wasAlready=%d segments=%d",
           extIdx, name, wasAlreadyVariable ? 1 : 0, (int)segments_.size());
}

void NativeDynamicShapePlan::markExternalInputPlaceholder(int extIdx) {
  if (extIdx < 0 || extIdx >= numExternalInputs_) return;
  if (externalInputIsPlaceholder_.empty()) {
    externalInputIsPlaceholder_.resize(numExternalInputs_, false);
  }
  externalInputIsPlaceholder_[extIdx] = true;
  // Also mark as variable (placeholders are a subset of variables)
  markExternalInputVariable(extIdx);
}

void NativeDynamicShapePlan::setShapesFrozen(bool frozen) {
  // ── Lifecycle enforcement: phases are LINEAR and IMMUTABLE ───────────────
  // Once a plan is frozen it stays frozen forever. Backwards transitions are
  // architectural errors — the plan cache manages separate entries for each
  // distinct shape key, so there is NEVER a valid reason to unfreeze an
  // existing plan. If shapes change, the caller must destroy this plan and let
  // the cache produce a fresh entry for the new shape.
  if (!frozen) {
    DSP_THROW(EXECUTE,
              "LIFECYCLE VIOLATION: setShapesFrozen(false) called on plan %p (phase=%s). "
              "Phases are strictly linear: SLOT_BY_SLOT → SHAPES_FROZEN → REPLAYING. "
              "Backwards transitions are illegal. Destroy this plan and let the plan cache create "
              "a fresh entry for the new shape.",
              this, planLifecycle_.displayName());
  }

  bool wasFrozen = !planLifecycle_.isSlotBySlot();
  // Idempotent: if already frozen and caller wants to freeze again, no-op.
  // This handles the case where the plan auto-advanced to SHAPES_FROZEN
  // during execute() and Java tries to freeze afterward.
  if (wasFrozen) {
    return;
  }

  DSP_REQUIRE_PLAN_PHASE_AT_MOST(PlanPhase::SLOT_BY_SLOT, "setShapesFrozen(true)");

  // ── LIFECYCLE VIOLATION: freezing after execute ────────────────────────
  // If executeCount_ > 0, the plan has already executed N times unfrozen.
  // After freeze, isFirstFrozenWarmup = (executeCount == 0) will be FALSE,
  // meaning the warmup/capture phase is skipped entirely. The plan jumps
  // straight to replay without ever capturing CUDA graphs or establishing
  // baseline output buffers. This causes stale buffer reuse and
  // non-deterministic results.
  //
  // Correct lifecycle: compile → freeze → warmup execute → replay.
  // Freezing after execute violates this ordering.
  REQUIRE_TRUE(executeCount_ == 0, 0,
               "LIFECYCLE VIOLATION in setShapesFrozen(true): executeCount=%d > 0. "
               "The plan has already executed %d times without being frozen. "
               "Freezing now means isFirstFrozenWarmup will never be true — "
               "the warmup/capture phase will be skipped, causing stale buffers "
               "and non-deterministic replay. "
               "Fix: freeze the plan BEFORE the first execute(), or let auto-seal "
               "handle the transition (auto-seal fires during execute).",
               executeCount_, executeCount_);

  auto status = phaseFreeze();
  if (status != Status::OK) {
    DSP_THROW(COMPILE,
             "setShapesFrozen(true): phaseFreeze failed with %s (%d) — "
             "plan NOT frozen (would leave partially-frozen inconsistent state)",
             dsp::dspStatusName(status), static_cast<int>(status));
  }
}

// ─── Phase lifecycle methods ──────────────────────────────────────────────
// Each method encapsulates ALL work for its phase. No scattered logic.

// One-shot DSP state dump: the COMPLETE plan + per-segment picture in a single
// DSP_DIAG block. Each per-segment line carries the RAW inputs that drive every
// plan-phase decision (phase/outcome/execCount/sealed/handleReady/composite/
// compiledBy) so an odd/stuck state (frozen-not-advancing, never-captures,
// premature-block) is diagnosable from ONE place — the replay verdict
// (sealed && (handleReady||composite)) and the seal-gate outcome are both readable.
void NativeDynamicShapePlan::dumpPlanPhaseState(const char* context) const {
  DSP_DIAG(EXECUTE,
           "DSP_STATE[%s]: plan=%p mode=%d phase=%s execCount=%d postFreezeExec=%d pointersStable=%d segs=%zu",
           context, (void*)this, (int)graphExecutionMode_, planLifecycle_.displayName(), executeCount_,
           planLifecycle_.postFreezeExecCount, (int)planLifecycle_.pointersStable(),
           segments_.size());
  for (size_t i = 0; i < segments_.size(); i++) {
    const auto& s = segments_[i];
    DSP_DIAG(EXECUTE,
             "  DSP_STATE seg[%zu] %d-%d backend=%d phase=%s outcome=%d execCount=%d blocks=%d "
             "capturable=%d sealed=%d handleReady=%d composite=%d compiledBy=%s",
             i, s.def.startSlot, s.def.endSlot, (int)s.def.selectedBackend,
             s.exec.displayPhaseName(), (int)s.exec.outcome, s.exec.executionCount,
             (int)segmentBlocksPlanPhase(s), (int)s.def.isCapturable,
             (int)s.exec.segPhase.isSealed(),
             (int)(s.exec.replayHandle != nullptr && s.exec.replayHandle->isReady()),
             (int)segmentHasReadyCompositeHandles(s),
             s.exec.compiledByBackend.empty() ? "-" : s.exec.compiledByBackend.c_str());
  }
}

void NativeDynamicShapePlan::advancePlanPhase() {
  // ── Plan-level phase advancement ───────────────────────────────────────────
  // Phase transitions are automatic based on observed stability:
  //   SHAPES_FROZEN → REPLAYING: after 2+ frozen executions with every
  //                              replay-eligible segment pointer-stable AND
  //                              in backend-specific replay steady state.
  //
  // Caller is responsible for: calling planLifecycle_.recordPostFreezeExecution(),
  // capturing frozenSnapshot_ on first frozen execution.
  if (!planLifecycle_.isShapesFrozen()) return;

  // One-shot state snapshot at every frozen-plan advancement (DSP_DIAG-gated).
  dumpPlanPhaseState("advancePlanPhase");

  // Check pointer stability across all replay-eligible segments.
  // Requires stability to be observed on 2 CONSECUTIVE steps before confirming.
  // This replaces the old POINTERS_STABLE intermediate phase — without it, the plan
  // could advance to REPLAYING on the same step as capture, causing the frozen fast
  // path to skip address verification (pointersStable_=true skips hash checks) while
  // placeholder input addresses haven't yet been validated across steps.
  if (planLifecycle_.isShapesFrozen() && planLifecycle_.postFreezeExecCount >= 2) {
    bool allStable = true;
    for (auto& seg : segments_) {
      if (!segmentHasStablePointersForPlanPhase(seg, slots_)) {
        allStable = false;
        break;
      }
    }
    if (allStable) {
      planLifecycle_.recordPointersStable();
    } else {
      planLifecycle_.recordPointersUnstable();
    }
  }

  // Promote to REPLAYING only once pointers are stable AND every replay-eligible
  // segment has reached steady-state replay.
  if (planLifecycle_.pointersStable() && planLifecycle_.isShapesFrozen()) {
    bool hasReplayEligibleSegment = false;
    bool allReplaying = true;
    for (size_t si = 0; si < segments_.size(); si++) {
      auto& seg = segments_[si];
      if (!segmentBlocksPlanPhase(seg)) continue;
      hasReplayEligibleSegment = true;
      if (!segmentIsFullyReplayingForPlanPhase(seg)) {
        allReplaying = false;
        DSP_DIAG(EXECUTE, "[PHASE_BLOCK] seg[%d] (%d-%d) blocks REPLAYING: backend=%d lifecycle=%s "
                 "execCount=%d handleReady=%d compositeReady=%d argStable=%d frozenExec=%d",
                 (int)si, seg.def.startSlot, seg.def.endSlot,
                 (int)seg.def.selectedBackend, seg.exec.displayPhaseName(),
                 seg.exec.executionCount,
                 (int)(seg.exec.replayHandle != nullptr && seg.exec.replayHandle->isReady()),
                 (int)segmentHasReadyCompositeHandles(seg),
                 (int)!seg.exec.needsArgRefresh(), planLifecycle_.postFreezeExecCount);

        // ── HARD ERROR: mode contract violation after sufficient executions ──
        // If CUDA_GRAPHS or TRITON mode hasn't reached replay after 10 frozen
        // executions, something is fundamentally broken. Throw instead of
        // silently running slot-by-slot forever.
        if (planLifecycle_.postFreezeExecCount >= 10 &&
            !ModeContract::forMode(graphExecutionMode_).allowsPhaseStall) {
          dumpPlanPhaseState("phase_stall_10x");
          REQUIRE_TRUE(false, 0,
                       "DSP MODE VIOLATION: seg[%d-%d] (backend=%d) still not replaying after "
                       "%d frozen executions in mode=%d. handleReady=%d compilationFailed=%d "
                       "lifecycle=%s. The execution mode requires ALL capturable segments to "
                       "reach replay state. Silent slot-by-slot fallback is banned.",
                       seg.def.startSlot, seg.def.endSlot,
                       static_cast<int>(seg.def.selectedBackend),
                       planLifecycle_.postFreezeExecCount,
                       static_cast<int>(graphExecutionMode_),
                       static_cast<int>(seg.exec.replayHandle != nullptr && seg.exec.replayHandle->isReady()),
                       static_cast<int>(seg.exec.compilationFailed),
                       seg.exec.displayPhaseName());
        }
        break;
      }
    }
    if (hasReplayEligibleSegment && allReplaying && !planLifecycle_.isReplaying()) {
      // Count explicit steady-state artifacts. PlanPhase::REPLAYING is the
      // ABI-compatible name for optimized steady state; SegmentExecOutcome
      // distinguishes direct compilation from actual replay.
      //
      // EMULATED_REPLAY segments (CPU without graph backends) are sealed with
      // ZERO_KERNEL_SBS outcome by markEmulatedSealed() — they re-execute ops
      // slot-by-slot on each step rather than replaying a baked CUDA graph.
      // Despite the ZERO_KERNEL_SBS label, sealed EMULATED_REPLAY segments ARE
      // performing their intended replay: the lifecycle (WARMUP → CAPTURING →
      // SEALED) completed successfully and totalGraphReplays_ is incremented
      // per step.  Count them as replay-capable so the plan can advance to
      // REPLAYING (SEALED) and assertFrozenExecCountAtLeast / assertPointersStable
      // work correctly on CPU.
      int steadyStateSegCount = 0;
      for (auto& s : segments_) {
        if (s.exec.outcome == SegmentExecOutcome::GRAPH_REPLAY) {
          steadyStateSegCount++;
        } else if (s.exec.outcome == SegmentExecOutcome::DIRECT_COMPILED &&
                   segmentHasReadyDirectArtifact(s)) {
          steadyStateSegCount++;
        } else if (dsp::segmentIsDataDependentExtentDirectSteadyState(s)) {
          // ADR-0144 compiled-but-not-replayed lane: a compiled artifact runs every call.
          steadyStateSegCount++;
        } else if (s.def.selectedBackend == SelectedBackend::EMULATED_REPLAY &&
                   s.exec.segPhase.isSealed()) {
          // Sealed EMULATED_REPLAY = CPU replay steady state: counts as replay.
          steadyStateSegCount++;
        }
      }
      const char* oldPhase = planLifecycle_.displayName();
      if (steadyStateSegCount == 0) {
        // All eligible segments reached steady state but none has a real CUDA graph
        // (genuinely graphless: terminal / 0-kernel). This can no longer fire
        // mid-capture: segmentIsFullyReplayingForPlanPhase only reports a segment
        // "fully replaying" once it actually has a ready graph, so a still-capturing
        // segment keeps allReplaying=false and this gate is not reached until every
        // segment has truly resolved. Block instead of falsely sealing as REPLAYING.
        DSP_DIAG(EXECUTE, "[PHASE_TRANSITION] plan %s -> REPLAY_BLOCKED reason=zero_graph_replay_segments frozenExec=%d",
                 oldPhase, planLifecycle_.postFreezeExecCount);
        planLifecycle_.blockReplay("zero_graph_replay_segments");
      } else {
        DSP_TRACE_PHASE(trace_, -1,
                        static_cast<uint8_t>(getPlanPhase()),
                        static_cast<uint8_t>(PlanPhase::REPLAYING),
                        static_cast<uint32_t>(executeCount_));
        planLifecycle_.seal();
        DSP_DIAG(EXECUTE, "[PHASE_TRANSITION] plan %s -> REPLAYING reason=all_segments_fully_replaying frozenExec=%d",
                 oldPhase, planLifecycle_.postFreezeExecCount);

        // ── Compilation summary at warmup→replay transition ─────────────────
        // Emitted exactly once when all segments reach steady-state replay.
        // This marks the end of compilation/capture overhead.
        {
          int compiledSegs = 0, capturedSegs = 0, failedSegs = 0, slotBySlotSegs = 0;
          for (auto& s : segments_) {
            if (s.exec.compilationFailed) {
              failedSegs++;
            } else if (!s.exec.compiledByBackend.empty()) {
              compiledSegs++;
            }
            if (s.exec.replayHandle != nullptr && s.exec.replayHandle->isReady()) {
              capturedSegs++;
            }
            if (!s.def.isCapturable) {
              slotBySlotSegs++;
            }
          }
          int totalIslandHandles = 0;
          int totalMergedGroups = 0;
          for (auto& s : segments_) {
            totalIslandHandles += static_cast<int>(s.exec.compositeReplaySchedule.compositeReplayHandles.size());
            totalMergedGroups += static_cast<int>(s.exec.compositeReplaySchedule.mergedReplayHandles.size());
          }
          DSP_DIAG_BANNER(COMPILE, "WARMUP COMPLETE",
                   "segs=%d compiled=%d captured=%d failed=%d sbs=%d "
                   "islands=%d mergedGroups=%d replays=%d warmupExec=%d",
                   static_cast<int>(segments_.size()), compiledSegs, capturedSegs,
                   failedSegs, slotBySlotSegs,
                   totalIslandHandles, totalMergedGroups,
                   totalGraphReplays_, planLifecycle_.postFreezeExecCount);
        }
      }  // end else (steadyStateSegCount > 0)
    }
  }
}

void NativeDynamicShapePlan::demotePlanPhase(PlanPhase targetPhase, const char* reason) {
  DSP_THROW(FALLBACK,
           "[PHASE_TRANSITION] plan %s -> %s reason=%s frozenExec=%d kind=demotion — "
           "phase demotion is an error, not a fallback",
           planLifecycle_.displayName(), dsp::planPhaseName(targetPhase),
           reason, planLifecycle_.postFreezeExecCount);
}

Status NativeDynamicShapePlan::phaseFreeze() {
  DSP_REQUIRE_PLAN_PHASE_EXACT(PlanPhase::SLOT_BY_SLOT, "phaseFreeze");
  const bool profileFreeze = DSP_DIAG_ENABLED(TIMING);
  const auto tFreeze0 = profileFreeze ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto& env = Environment::getInstance();
  bool mergeSegments = env.dspFreezeMergeSegments();
  frozenSnapshot_.clear();

  // ── Fusion pass (slot-by-slot → freeze transition) ──────────────────
  if (numSlots_ > 1) {
    auto fusions = FusionPass::detectFusions(slots_, numSlots_, externalInputRanks_,
                                              requestedOutputSlotIndices_, numRequestedOutputs_);
    // Rebuilds every slot's fused-chain metadata, also when nothing is detected now:
    // a chain formed at compile time must not outlive the post-warmup detection.
    int applied = FusionPass::applyFusions(slots_, numSlots_, fusions,
                                           requestedOutputSlotIndices_, numRequestedOutputs_);
    if (!fusions.empty()) {
      DSP_DIAG(FUSION, "detected %d fusion candidates (post-warmup)",
               (int)fusions.size());
      DSP_DIAG(FUSION, "applied %d of %d fusion candidates",
               applied, (int)fusions.size());

      // Post-fusion guard: disable in-place when the source slot is a requested output.
      if (requestedOutputSlotIndices_ != nullptr && numRequestedOutputs_ > 0) {
        std::unordered_set<int> reqOutSet;
        for (int ri = 0; ri < numRequestedOutputs_; ri++) {
          int si = requestedOutputSlotIndices_[ri];
          if (si >= 0) reqOutSet.insert(si);
        }
        int disabledForReqOutput = 0;
        for (int s = 0; s < numSlots_; s++) {
          auto& sl = slots_[s];
          int srcSlot = sl.inPlaceSourceSlot();
          if (srcSlot >= 0 && reqOutSet.count(srcSlot)) {
            sl.disableInPlaceFusion();
            disabledForReqOutput++;
          }
        }
        if (disabledForReqOutput > 0) {
          DSP_DIAG(FUSION, "post-fusion: disabled %d in-place ops (source is requested output)",
                   disabledForReqOutput);
        }
      }
    }
  }

  {
    const auto request = makeGraphBackendRequest();
    const auto calibrationOutputs =
        dsp::collectPrecommitCalibrationOutputSlots(
            request, getGraphBackendCandidates(), slots_, numSlots_,
            totalOutputSlots_);
    const int disabledForCalibration =
        dsp::disableInPlaceConsumersOfSlots(
            slots_, numSlots_, calibrationOutputs);
    if (disabledForCalibration > 0) {
      DSP_DIAG(
          FUSION,
          "freeze calibration: preserved %zu backend outputs by disabling "
          "%d in-place consumers",
          calibrationOutputs.size(), disabledForCalibration);
    }
  }

  // Fusion can be enabled by the compiler before shape inference or by the
  // freeze-time FusionPass above: publish the aliases while replacement is legal.
  bindInPlaceAliasesBeforeFreeze(this, slots_, numSlots_, outputSlots_, totalOutputSlots_,
                                 protectedWeightBuffers_, "phaseFreeze");

  DSP_DIAG(SEGMENT, "SEGMENT_MAP_BEFORE_FREEZE: %d segments", (int)segments_.size());
  for (int i = 0; i < (int)segments_.size(); i++) {
    auto& s = segments_[i];
    DSP_DIAG(SEGMENT, "  seg[%d]: slots[%d-%d] capturable=%d hasReplay=%d "
             "compilationFailed=%d execCount=%d",
             i, s.def.startSlot, s.def.endSlot, s.def.isCapturable,
             s.exec.replayHandle != nullptr, s.exec.compilationFailed, s.exec.executionCount);
  }

  // Resegment: merge data-dependent ops into capturable segments now that
  // shapes are frozen. This collapses hundreds of fragments into a few large
  // segments, enabling monolithic graph capture/replay.
  const auto tFreezeReseg0 = profileFreeze ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  resegmentForFreeze(true);
  const auto tFreezeReseg1 = profileFreeze ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  // Shared with execute()'s auto-seal and the ADR-0141 case-4 provisional
  // catch-up so every post-resegment-after-freeze site does the identical
  // disableFusedChainsAcrossSegmentBoundaries + per-segment reset sequence.
  // `false`: no warmup has run yet this call, so the freeze-style
  // resetForWarmup()/markArgsStale() reset is correct here (not the
  // auto-seal-style executionCount restore).
  applyPostResegmentRestoration(/*warmupAlreadyRanThisCall=*/false, "freeze-fusion");

  planLifecycle_.freezeShapes();

  // Validate view reference count consistency at freeze boundary.
  // Mismatched refcounts indicate missed addViewRef/removeViewRef calls
  // during warmup execution — catch these before they cause leaked buffers.
  if (slotOwnership_ != nullptr && outputSlots_ != nullptr) {
    int staleCount = detectStaleOwnership(slotOwnership_, totalOutputSlots_, outputSlots_);
    if (staleCount > 0) {
      DSP_DIAG(MEMORY, "phaseFreeze: WARNING: %d stale ownership entries detected — "
               "re-classifying before freeze", staleCount);
    }
    if (!validateViewRefCounts(slotOwnership_, totalOutputSlots_, outputSlots_)) {
      DSP_DIAG(MEMORY, "phaseFreeze: WARNING: viewRefCount inconsistency detected — "
               "view reference tracking may be corrupted");
    }
  }

  DSP_DIAG(EXECUTE, "[PHASE_TRANSITION] plan SLOT_BY_SLOT -> SHAPES_FROZEN reason=phaseFreeze "
            "segments=%d slots=%d extInputs=%d mergeSegments=%d recompile=%d",
            (int)segments_.size(), numSlots_, numExternalInputs_,
            mergeSegments ? 1 : 0, env.dspFreezeRecompile() ? 1 : 0);

  // Reset cast-cache indices instead of clearing. clearCastCache() deletes
  // the thread-local FP32-upcast NDArrays whose device addresses are baked
  // into other plans' CUDA graph nodes (captured during compositeReplay).
  // When phaseFreeze() is invoked externally via setPlanShapesFrozen(true)
  // on a brand-new plan (from the Java frozen multi-plan switch, line 1669),
  // clearing destroys entries that the ORIGINAL plan's CUDA graph depends on.
  // Replaying that graph then reads freed GPU memory → NaN in rms_norm_linear.
  //
  // resetCastCacheIndices() achieves the same goal (new plan warmup starts
  // from slot 0) without freeing the NDArrays. This is the same pattern used
  // in compositeReplay pre-capture warmup (NativeDynamicShapePlan_gpubackend.cu
  // line 3079) and is safe for multi-plan CUDA graph scenarios.
  MmulHelper::resetCastCacheIndices();

  resetExecuteCount("phase_freeze");
  planLifecycle_.invalidateCompilation("shapes frozen; compilation reruns after the frozen warmup");
  // Preserve a completed shape prepass only when the selected mode contract
  // or resolved backend policy requires it across freeze/warmup. The plan does
  // not identify the backend that supplied the requirement.
  const ModeContract freezeModeContract =
      ModeContract::forMode(graphExecutionMode_);
  const GraphBackendPlanningPolicy freezeBackendPolicy =
      getResolvedGraphBackendPlanningPolicy();
  if (!freezeModeContract.requiresShapePrePass &&
      !freezeBackendPolicy.requiresShapePrePass) {
    shapePrePassDone_ = false;
    shapePrePassComplete_ = false;
  }

  // Buffer coloring requires the concrete output arrays and ownership
  // classifications produced by the functional warmup. A newly frozen plan has
  // null outputSlots_ here, so computing now permanently records an empty color
  // map and leaves every transformer intermediate resident. phaseWarmup computes
  // and applies coloring after all slots have executed and before buffers freeze.

  // NOTE: Neither protectedWeightBuffers_ nor outputSlots_ DataBuffers are
  // frozen here. ALL freezing happens at the end of phaseWarmup() after warmup
  // execution completes. Freezing before warmup prevents warmup from executing
  // correctly: reshape ops create zero-copy views of weight buffers and call
  // z->buffer() which triggers allocatePrimary on device-only buffers. The
  // frozen refs protect against mutation during graph capture/replay — warmup
  // is internal execution that needs full write access to everything.

  if (profileFreeze) {
    const auto tFreezeEnd = std::chrono::steady_clock::now();
    DSP_DIAG(TIMING,
             "phase_freeze_profile slots=%d segments=%d total_ms=%.2f pre_reseg_ms=%.2f reseg_ms=%.2f post_reseg_ms=%.2f",
             numSlots_, (int)segments_.size(),
             std::chrono::duration<double, std::milli>(tFreezeEnd - tFreeze0).count(),
             std::chrono::duration<double, std::milli>(tFreezeReseg0 - tFreeze0).count(),
             std::chrono::duration<double, std::milli>(tFreezeReseg1 - tFreezeReseg0).count(),
             std::chrono::duration<double, std::milli>(tFreezeEnd - tFreezeReseg1).count());
  }
  return Status::OK;
}

// Shape-only outputs and value-shaped constant generators (range, create,
// lin_space) stay out of a native-only CUDA graph: replay runs them before each
// launch (slotHasOnlyTransparentAliasOutputs). Coloring passes storage between
// slots in program order, so such a slot must not take an earlier captured
// slot's storage: that slot would overwrite the value written before the launch.
// The full coloring keeps its outputs protected; first-pass coloring lets it
// hold a color but never borrow one (warmupAncestors). Keep this in sync with
// that classification.
static bool runsOutsideNativeOnlyGraph(const NativeSlot& slot) {
  return slot.hasOpTrait(sd::ops::OP_TRAIT_SHAPE_ONLY_OUTPUT) ||
         (slot.hasOpTrait(sd::ops::OP_TRAIT_CONSTANT_GENERATION) &&
          slot.hasOpTrait(sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE));
}

// Defined with warmupAncestors(), the other buffer-coloring ordering site.
template <typename Units>
static void widenLivenessToUnits(const Units& units,
                                 const std::vector<bool>& nonMaterializingStep,
                                 const std::unordered_set<int>& protectedSlots,
                                 SlotLivenessData& liveness);

namespace dsp {
struct WarmupAncestorsTable {
  const NativeDynamicShapePlan* plan = nullptr;
  const NativeSlot* slots = nullptr;
  const int* producerStep = nullptr;
  int numSlots = 0;
  int totalOutputSlots = 0;
  int wordsPerSlot = 0;
  bool built = false;
  bool failed = false;
  std::vector<uint64_t> bits;
};

static thread_local WarmupAncestorsTable* tl_activeWarmupAncestors = nullptr;

WarmupAncestorsTable* activeWarmupAncestors() {
  return tl_activeWarmupAncestors;
}

WarmupAncestorsTable* swapActiveWarmupAncestors(WarmupAncestorsTable* next) {
  WarmupAncestorsTable* prev = tl_activeWarmupAncestors;
  tl_activeWarmupAncestors = next;
  return prev;
}

static void ensureWarmupAncestorsTableBuilt(WarmupAncestorsTable& table) {
  if (table.built || table.failed) return;
  if (table.plan == nullptr || table.slots == nullptr || table.producerStep == nullptr ||
      table.numSlots <= 0 || table.totalOutputSlots <= 0) {
    table.failed = true;
    return;
  }
  const int wps = (table.numSlots + 63) >> 6;
  table.wordsPerSlot = wps;
  table.bits.assign(static_cast<size_t>(table.numSlots) * static_cast<size_t>(wps), 0ULL);
  for (int step = 0; step < table.numSlots; ++step) {
    uint64_t* dst = table.bits.data() + static_cast<size_t>(step) * static_cast<size_t>(wps);
    const auto& slot = table.slots[step];
    for (int i = 0; i < slot.wiring.numInputs; ++i) {
      const int si = slot.wiring.inputSourceIndices[i];
      if (si < 0 || si >= table.totalOutputSlots) continue;
      const int producer = table.producerStep[si];
      if (producer < 0) continue;
      if (producer >= step) {
        // Non-topological edge (e.g. loop back-edge): abort fast table and fall back to exact DFS.
        table.bits.clear();
        table.failed = true;
        return;
      }
      const int pWord = producer >> 6;
      dst[pWord] |= (1ULL << (producer & 63));
      const uint64_t* src = table.bits.data() + static_cast<size_t>(producer) * static_cast<size_t>(wps);
      for (int w = 0; w <= pWord; ++w) {
        dst[w] |= src[w];
      }
    }
  }
  table.built = true;
}

struct PlanWarmupAncestorsGuard {
  WarmupAncestorsTable table;
  WarmupAncestorsTable* prev = nullptr;
  bool active = false;

  PlanWarmupAncestorsGuard(const NativeDynamicShapePlan* plan, const NativeSlot* slots, int numSlots,
                           const int* producerStep, int totalOutputSlots, bool enable) {
    if (!enable || plan == nullptr || slots == nullptr || numSlots <= 0 || producerStep == nullptr ||
        totalOutputSlots <= 0) {
      return;
    }
    if (tl_activeWarmupAncestors != nullptr &&
        tl_activeWarmupAncestors->plan == plan &&
        tl_activeWarmupAncestors->numSlots == numSlots) {
      return;
    }
    table.plan = plan;
    table.slots = slots;
    table.producerStep = producerStep;
    table.numSlots = numSlots;
    table.totalOutputSlots = totalOutputSlots;
    prev = swapActiveWarmupAncestors(&table);
    active = true;
  }

  ~PlanWarmupAncestorsGuard() {
    if (active) swapActiveWarmupAncestors(prev);
  }
};
}  // namespace dsp

Status NativeDynamicShapePlan::phaseWarmup(NDArray** externalInputs, int numExternalInputs,
                                           void* stream, PhaseExecutionStats* stats) {
  DSP_DIAG(EXECUTE, "phaseWarmup: BEGIN segments=%d extInputs=%d", (int)segments_.size(), numExternalInputs);

  long long slotBySlotUs = 0;
  int slotBySlotSegs = 0;
  int slotBySlotSlots = 0;
  using Clock = std::chrono::high_resolution_clock;

  // Reset segment state for warmup.
  // compilationFailed is managed by lifecycle (markFailed/reset) — not reset here.
  for (auto& segment : segments_) {
    segment.exec.resetForWarmup();
    if (segment.exec.replayHandle) {
      platformCleanupSegmentForRebuild(segment);
    }
  }

  // Reset cast-cache indices (NOT full clear) before warmup.
  // phaseWarmup() is called exclusively for externally-frozen plans
  // (setPlanShapesFrozen/frozen multi-plan switch). The thread-local cast
  // cache may contain FP32-upcast NDArrays whose device addresses are already
  // baked into another plan's CUDA graph nodes. clearCastCache() would delete
  // those NDArrays, causing the OTHER plan's graph replay to read freed GPU
  // memory → NaN in rms_norm_linear (the VLM lm_logits NaN after plan swap).
  //
  // resetCastCacheIndices() resets the slot counter to 0 so this warmup
  // builds its cast entries from slot 0 — either reusing matching existing
  // entries or appending new ones — without freeing any NDArray that another
  // plan's CUDA graph may depend on. This mirrors the pre-capture warmup
  // pattern in NativeDynamicShapePlan_gpubackend.cu (line 3079) and
  // compositeReplay (line 2945) which deliberately avoid clearCastCache().
  MmulHelper::resetCastCacheIndices();

  // A backend may declare that a complete shape prepass is sufficient for
  // warmup. Value-dependent shape slots are eligible when the prepass resolved
  // them from actual external control tensors; incomplete/internal-control
  // chains remain ineligible and a required preparation contract fails closed.
  const GraphBackendPlanningPolicy warmupBackendPolicy =
      getResolvedGraphBackendPlanningPolicy();
  const bool shapeOnlyWarmupRequested =
      warmupBackendPolicy.allowsShapeOnlyWarmup && shapePrePassDone_;
  bool warmupHasListOps = false;
  for (int i = 0; i < numSlots_; ++i) {
    if (slots_[i].isListOp()) {
      warmupHasListOps = true;
      break;
    }
  }
  if (shapeOnlyWarmupRequested &&
      warmupBackendPolicy.requiresSuccessfulShapePrePass &&
      !hasControlFlow_ && !warmupHasListOps &&
      !shapePrePassComplete_) {
    DSP_DIAG(SHAPE,
             "phaseWarmup: required backend shape prepass incomplete");
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
        "required backend shape prepass is incomplete before warmup");
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(
        static_cast<int>(Status::KERNEL_FAILURE));
    return Status::KERNEL_FAILURE;
  }

  bool backendShapeOnlyWarmup =
      shapeOnlyWarmupRequested && shapePrePassComplete_ && !hasControlFlow_;
  if (backendShapeOnlyWarmup) {
    for (int i = 0; i < numSlots_ && backendShapeOnlyWarmup; i++) {
      auto& slot = slots_[i];
      if (slot.fusedChain.isFusedChainTail && !slot.fusedChain.isFusedChainHead) {
        continue;
      }
      if (slot.wiring.numOutputs > 0 &&
          (!slot.slotPhase.shapeCacheValid ||
           slot.shapeCache.cachedOutputShapes.size() <
               static_cast<size_t>(slot.wiring.numOutputs))) {
        backendShapeOnlyWarmup = false;
        break;
      }
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        const int outputSlot = slot.wiring.outputSlotIndices[o];
        if (outputSlot >= 0 && outputSlot < totalOutputSlots_ &&
            outputSlots_[outputSlot] == nullptr) {
          backendShapeOnlyWarmup = false;
          break;
        }
      }
    }
  }
  DSP_DIAG(SHAPE,
           "phaseWarmup: backend shape-only=%d "
           "(prepass=%d complete=%d controlFlow=%d)",
           backendShapeOnlyWarmup ? 1 : 0, shapePrePassDone_ ? 1 : 0,
           shapePrePassComplete_ ? 1 : 0, hasControlFlow_ ? 1 : 0);

  // Reset ALL slot states to WARMUP and clear shape caches. The unfrozen
  // pass left slots in various states (SHAPE_CACHED, FROZEN, FROZEN_CONSTANT)
  // with cached shapes from prefill execution. Warmup re-executes with
  // decode-time inputs so shapes may differ. Without this reset, slots with
  // frozenContextReady()=true would use stale cached output shapes/types
  // from the unfrozen pass. Preserve shape-only caches only when the resolved
  // backend policy explicitly allows the shape-only lifecycle.
  const bool preserveSeededPure = isPlanPureConstantSeeded(this);
  for (int i = 0; i < numSlots_; i++) {
    if (preserveSeededPure && isPlanSeededPureConstantSlot(this, i)) {
      continue;
    }
    if (!backendShapeOnlyWarmup &&
        (slots_[i].slotPhase.shapeCacheValid || slots_[i].slotPhase.isSealed())) {
      slots_[i].slotPhase.reset();  // PRIMARY
      slots_[i].shapeCache.cachedOutputShapes.clear();
    }
  }

  if (backendShapeOnlyWarmup) {
    DSP_DIAG(EXECUTE,
             "phaseWarmup: skipping %d-op functional warmup; marking segments ready for precompile",
             numSlots_);
    int shapeOnlySegIdx = 0;
    for (auto& segment : segments_) {
      SegmentLifecycle::initSegmentPhase(segment.exec, segment.def.startSlot, segment.def.endSlot);
      segment.exec.executionCount = 1;
      DSP_DIAG(EXECUTE, "phaseWarmup: shape-only seg[%d] slots=[%d-%d] ready",
               shapeOnlySegIdx++, segment.def.startSlot, segment.def.endSlot);
    }
  } else {
  // A released plan may be externally frozen again before its first call.
  // Share dead intermediates during functional warmup, not after its peak.
  prepareFirstExecutionColoring();
  const bool usePlanWarmupAncestors =
      executeCount_ == 0 && !hasControlFlow_ && slotLiveness_ != nullptr &&
      slotLiveness_->producerStep != nullptr &&
      slotLiveness_->totalOutputSlots == totalOutputSlots_ && numSlots_ >= 16;
  dsp::PlanWarmupAncestorsGuard planWarmupAncestorsGuard(
      this, slots_, numSlots_,
      usePlanWarmupAncestors ? slotLiveness_->producerStep : nullptr,
      totalOutputSlots_, usePlanWarmupAncestors);
  // Execute all segments slot-by-slot to populate shapes. A loop whose predicate held
  // restarts at its first Merge, as in phaseReplay.
  cfLoopBackStep_ = -1;
  int cfLoopIterations = 0;
  if (hasControlFlow_) dspResetDeadFlags(slots_, numSlots_, slotIsDead_, slotIsDeadSize_);
  auto* runAccounting = static_cast<PlanExecutionContext*>(activeExecCtx_);
  auto countRun = [runAccounting](PlanExecutionContext::SegmentRun run) {
    if (runAccounting != nullptr) runAccounting->countSegmentRun(run);
  };
  for (size_t segIdx = 0; segIdx < segments_.size(); segIdx++) {
    auto& segment = segments_[segIdx];
    DSP_DIAG(EXECUTE, "phaseWarmup: seg[%zu] slots=[%d-%d] capturable=%d starting...",
             segIdx, segment.def.startSlot, segment.def.endSlot,
             static_cast<int>(segment.def.isCapturable));
    if (!platformBindSegmentDevice(segment)) {
      countRun(PlanExecutionContext::SegmentRun::FAILED);
      recordPlanFailureIfMissing(
          Status::KERNEL_FAILURE,
          "phaseWarmup could not bind segment [" +
              std::to_string(segment.def.startSlot) + "-" +
              std::to_string(segment.def.endSlot) + "] to its target device");
      return Status::KERNEL_FAILURE;
    }
    MmulHelper::CastCacheScopeGuard castScope(this, segment.def.startSlot);
    auto migrationStatus = platformMigrateSegmentInputs(segment, externalInputs, numExternalInputs);
    if (migrationStatus != Status::OK) {
      // ErrorReference is device-context-local. Preserve the target-device cause
      // before cleanup restores the primary device and hides that reference.
      const char* message = LaunchContext::defaultContext()->errorReference()->errorMessage();
      const std::string detail = message != nullptr && message[0] != '\0'
          ? message : "Segment input migration failed without backend detail";
      platformCleanupMigratedInputs();
      platformRestoreSegmentDevice();
      recordPlanFailureIfMissing(migrationStatus, detail);
      countRun(PlanExecutionContext::SegmentRun::FAILED);
      return migrationStatus;
    }

    SegmentLifecycle::initSegmentPhase(segment.exec, segment.def.startSlot, segment.def.endSlot);

    auto tSegStart = executionTimingEnabled_ ? Clock::now() : Clock::time_point{};
    auto status = executeSegmentSlotBySlot(segment, externalInputs, numExternalInputs, stream);
    DSP_DIAG(EXECUTE,
             "phaseWarmup: seg[%zu] slots=[%d-%d] completed status=%s (%d)",
             segIdx, segment.def.startSlot, segment.def.endSlot,
             dsp::dspStatusName(status), static_cast<int>(status));
    if (status != Status::OK) {
      // Mirrors the migration-failure cleanup above: a slot-by-slot execution
      // failure mid-warmup must not leave this segment's migrated inputs or
      // device binding behind for the next call to trip over.
      platformCleanupMigratedInputs();
      platformRestoreSegmentDevice();
      countRun(PlanExecutionContext::SegmentRun::FAILED);
      return status;
    }
    countRun(PlanExecutionContext::SegmentRun::WARMUP);

    // Increment executionCount so that executeSegmentWithGraph sees exec >= 1
    // and proceeds to graph capture instead of repeating warmup.
    segment.exec.executionCount = 1;

    // Capture baseline shape and address keys for EMULATED_REPLAY segments.
    // Without these baselines, the first frozen replay computes keys and compares
    // against zeros — keys never match, needsArgRefresh() stays true, and the plan
    // is permanently stuck at SHAPES_FROZEN (postFreezeExecCount >= 2 but
    // segmentHasStablePointersForPlanPhase always returns false).
    // Note: computeSegmentShapeKey hashes small input values (<=32 elements) which
    // requires D2H sync, but this only happens once during warmup.
    if (segment.def.selectedBackend == SelectedBackend::EMULATED_REPLAY) {
      segment.exec.recordReplayBaselineKeys(
          computeSegmentShapeKey(segment, externalInputs, numExternalInputs),
          computeSegmentInputAddrKeyPortable(segment, externalInputs, numExternalInputs),
          "phase_warmup_emulated_replay");
    }

    // Note: We intentionally do NOT call computeSegmentShapeKey for non-EMULATED_REPLAY
    // segments here. It is extremely expensive (per-element D2H sync for small inputs)
    // and unnecessary during warmup. executeSegmentWithGraph will compute the
    // key when it actually needs it for graph capture.

    if (executionTimingEnabled_) {
      auto segUs = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - tSegStart).count();
      slotBySlotUs += segUs;
      slotBySlotSegs++;
      slotBySlotSlots += segment.def.endSlot - segment.def.startSlot + 1;
    }

    platformCleanupMigratedInputs();
    auto postStatus = platformCheckPostSegment(segment);
    // Multi-GPU sharding: restore the plan-primary device + execution TLS after a secondary
    // segment (no-op for single-GPU / primary segments). Must run before the next segment binds.
    platformRestoreSegmentDevice();
    if (postStatus != Status::OK) return postStatus;

    if (cfLoopBackStep_ >= 0) {
      if (++cfLoopIterations >= MAX_LOOP_ITERATIONS) {
        DSP_DIAG(EXECUTE, "phaseWarmup: loop iteration limit (%d) reached at cfLoopBackStep_=%d",
                 MAX_LOOP_ITERATIONS, cfLoopBackStep_);
        return Status::VALIDATION;
      }
      const int restartSegment = segmentStartingAt(segments_, cfLoopBackStep_);
      if (restartSegment < 0) {
        recordPlanFailureIfMissing(
            Status::BAD_GRAPH,
            "no segment starts at the restarted loop's first Merge (slot " +
                std::to_string(cfLoopBackStep_) + ")");
        return Status::BAD_GRAPH;
      }
      cfLoopBackStep_ = -1;
      segIdx = static_cast<size_t>(restartSegment) - 1; // incremented by the for-loop
    }
  }
  }

  if (stats != nullptr) {
    stats->slotBySlotUs = slotBySlotUs;
    stats->slotBySlotSegs = slotBySlotSegs;
    stats->slotBySlotSlots = slotBySlotSlots;
  }

  // ── Dynamic-shape transitive propagation ─────────────────────────────────
  // After warmup execution, some slots may have been marked isDynamicShape=true
  // by the step3-warmup-reassign or fused-chain-warmup-reassign paths (shape
  // drift detected during this warmup execution vs. the prior SLOT_BY_SLOT pass).
  //
  // Propagate transitively: if slot S is dynamic, any downstream slot T whose
  // input comes from one of S's output slot indices is also dynamic. This handles
  // cases like slot 347 being a view of slot 346 (dynamic KV cache slice).
  //
  // Algorithm: build a set of "dynamic output slot indices" from direct markings,
  // then iterate slots in topological order (they are already topologically sorted
  // by construction) and propagate. One forward pass is sufficient.
  if (numSlots_ > 0) {
    // Build set of output slot indices produced by already-dynamic slots.
    // Using a flat bool array indexed by output slot index for O(1) lookup.
    std::vector<bool> isDynamicOutputSlot(totalOutputSlots_, false);
    for (int s = 0; s < numSlots_; s++) {
      if (slots_[s].flags.isDynamicShape) {
        for (int o = 0; o < slots_[s].wiring.numOutputs; o++) {
          int oi = slots_[s].wiring.outputSlotIndices[o];
          if (oi >= 0 && oi < totalOutputSlots_) {
            isDynamicOutputSlot[oi] = true;
          }
        }
      }
    }

    // Forward pass: mark downstream slots dynamic if any of their inputs
    // comes from a dynamic output slot index.
    int propagatedCount = 0;
    for (int s = 0; s < numSlots_; s++) {
      auto& sl = slots_[s];
      if (sl.flags.isDynamicShape) {
        // Already dynamic — just keep its output slots flagged.
        for (int o = 0; o < sl.wiring.numOutputs; o++) {
          int oi = sl.wiring.outputSlotIndices[o];
          if (oi >= 0 && oi < totalOutputSlots_) {
            isDynamicOutputSlot[oi] = true;
          }
        }
        continue;
      }
      // Check if any input comes from a dynamic output slot.
      bool inputIsDynamic = false;
      for (int i = 0; i < sl.wiring.numInputs && !inputIsDynamic; i++) {
        int src = sl.wiring.inputSourceIndices[i];
        if (src >= 0 && src < totalOutputSlots_ && isDynamicOutputSlot[src]) {
          inputIsDynamic = true;
        }
      }
      if (inputIsDynamic) {
        if (sl.markDynamicShape()) {
          propagatedCount++;
          DSP_DIAG(SHAPE,
              "phaseWarmup: slot %d (%s) marked isDynamicShape=true (transitive propagation)",
              s, sl.ident.opName.c_str());
        }
        // Mark this slot's outputs as dynamic too for downstream propagation.
        for (int o = 0; o < sl.wiring.numOutputs; o++) {
          int oi = sl.wiring.outputSlotIndices[o];
          if (oi >= 0 && oi < totalOutputSlots_) {
            isDynamicOutputSlot[oi] = true;
          }
        }
      }
    }

    // Some value-dependent shape ops are driven by a small plan-internal
    // control chain (for example equals/cast/concat feeding Where). Those
    // upstream control producers can legitimately rotate their buffers across
    // frozen executions even when the large downstream payload tensors remain
    // shape-stable. Mark the upstream control chain dynamic AFTER the forward
    // pass so we do not flood the dynamic flag into the large downstream data
    // path.
    int controlAncestorCount = 0;
    std::vector<uint8_t> visited(numSlots_, 0);
    std::vector<int> worklist;
    for (int s = 0; s < numSlots_; s++) {
      if (slots_[s].flags.outputShapeDependsOnInputValues) {
        worklist.push_back(s);
        visited[s] = 1;
      }
    }

    while (!worklist.empty()) {
      const int consumerStep = worklist.back();
      worklist.pop_back();
      const auto& consumer = slots_[consumerStep];

      for (int i = 0; i < consumer.wiring.numInputs; i++) {
        const int srcIdx = consumer.wiring.inputSourceIndices[i];
        NDArray* srcArr = dsp::resolveInputSourceArray(srcIdx, outputSlots_, totalOutputSlots_,
                                                       externalInputs, numExternalInputs);
        if (!isShapeValueControlInput(consumer, i, srcArr)) continue;
        if (srcIdx < 0) continue;  // external control tensors are tracked separately

        const int producerStep = dsp::findProducingStepForOutputSlot(slots_, numSlots_, srcIdx);
        if (producerStep < 0 || producerStep >= numSlots_) continue;

        if (slots_[producerStep].markDynamicShape()) {
          controlAncestorCount++;
          DSP_DIAG(SHAPE,
              "phaseWarmup: slot %d (%s) marked isDynamicShape=true "
              "(plan-internal control ancestor of value-dependent slot %d (%s))",
              producerStep, slots_[producerStep].ident.opName.c_str(),
              consumerStep, consumer.ident.opName.c_str());
        }

        if (!visited[producerStep]) {
          visited[producerStep] = 1;
          worklist.push_back(producerStep);
        }
      }
    }

    int dynamicCount = 0;
    for (int s = 0; s < numSlots_; s++) {
      if (slots_[s].flags.isDynamicShape) dynamicCount++;
    }
    DSP_DIAG(SHAPE,
        "phaseWarmup: dynamic-shape classification done — %d slots total "
        "(%d direct + %d propagated + %d upstream-control) out of %d slots",
        dynamicCount,
        dynamicCount - propagatedCount - controlAncestorCount,
        propagatedCount, controlAncestorCount, numSlots_);
  }

  // Warmup can discover dynamic producers that were not known when the plan
  // was initially segmented. Refresh the derived boundary contract before any
  // segment is allowed to enter compiled replay.
  refreshDynamicSegmentBoundaryAnalysis();

  // ── Post-warmup dtype consistency validation ────────────────────────────
  // Verify that output slot array dtypes match their cached shape dtypes.
  // A mismatch here means shape inference produced one dtype but the actual
  // execution allocated/reused an array with a different dtype — typically
  // FLOAT32 placeholder contamination surviving through warmup, or a stale
  // output array from a prior lifecycle being reused via a dtype-blind check.
  if (DSP_DIAG_ENABLED(SHAPE)) {
    int dtypeMismatches = 0;
    for (int s = 0; s < numSlots_; s++) {
      auto& sl = slots_[s];
      if (sl.shapeCache.cachedOutputShapes.empty()) continue;
      for (int o = 0; o < sl.wiring.numOutputs && o < static_cast<int>(sl.shapeCache.cachedOutputShapes.size()); o++) {
        int oi = sl.wiring.outputSlotIndices[o];
        if (oi < 0 || oi >= totalOutputSlots_) continue;
        NDArray* arr = outputSlots_[oi];
        const LongType* cachedShape = sl.shapeCache.cachedOutputShapes[o];
        if (arr == nullptr || cachedShape == nullptr) continue;
        auto arrDt = arr->dataType();
        auto cachedDt = ArrayOptions::dataType(cachedShape);
        if (arrDt != cachedDt) {
          DSP_DIAG(SHAPE,
              "WARMUP_DTYPE_MISMATCH: slot %d (%s) output[%d] slotIdx=%d "
              "array dtype=%s != cached shape dtype=%s — output will have wrong type",
              s, sl.ident.opName.c_str(), o, oi,
              DataTypeUtils::asString(arrDt).c_str(),
              DataTypeUtils::asString(cachedDt).c_str());
          dtypeMismatches++;
        }
      }
    }
    if (dtypeMismatches > 0) {
      DSP_DIAG(SHAPE, "WARMUP_DTYPE_AUDIT: %d dtype mismatches detected between "
               "output arrays and cached shapes — these will cause StrictOps failures",
               dtypeMismatches);
    } else {
      DSP_DIAG(SHAPE, "WARMUP_DTYPE_AUDIT: all output dtypes consistent with cached shapes");
    }
  }

  // Ensure DataBuffers have the allocations they need BEFORE freezing.
  // Once frozen, allocatePrimary/allocateSpecial will throw.
  //
  // Weight buffers: need both primary+special (host-side access patterns).
  // Requested output slots: need both (Java reads primary via syncToPrimary).
  // Intermediate output slots: ONLY need special (device) — they are never
  //   read on host during graph replay. Skipping primary allocation for these
  //   saves ~50% of warmup GPU memory overhead (host mirrors waste address space
  //   and prevent the pool from reclaiming device memory).
  if (sd::graph::dspHasDeviceMemory()) {
    std::vector<NDArray*> allocationPrepareReads;

    auto ensureFullAllocation = [&](NDArray* arr) {
      if (arr == nullptr) return;
      DataBuffer* db = arr->dataBuffer();
      if (db == nullptr || !db->isValid()) return;
      if (db->special() != nullptr && db->primary() == nullptr) {
        db->allocatePrimary();
      }
      if (db->primary() != nullptr && db->special() == nullptr) {
        allocationPrepareReads.push_back(arr);
      }
    };

    // Device-only: ensure special exists but do NOT allocate primary.
    auto ensureDeviceOnly = [&](NDArray* arr) {
      if (arr == nullptr) return;
      DataBuffer* db = arr->dataBuffer();
      if (db == nullptr || !db->isValid()) return;
      if (db->primary() != nullptr && db->special() == nullptr) {
        allocationPrepareReads.push_back(arr);
      }
      // If neither exists, nothing to do — slot wasn't used in warmup.
    };

    int weightEnsuredCount = 0;
    for (auto* arr : lastExternalInputsCopy_) {
      DataBuffer* db = arr != nullptr ? arr->dataBuffer() : nullptr;
      if (db != nullptr && protectedWeightBuffers_.count(db) > 0) {
        ensureFullAllocation(arr);
        weightEnsuredCount++;
      }
    }

    // Build set of requested output slot indices for O(1) lookup.
    std::unordered_set<int> requestedOutputSet;
    if (requestedOutputSlotIndices_ != nullptr) {
      for (int i = 0; i < numRequestedOutputs_; i++) {
        int si = requestedOutputSlotIndices_[i];
        if (si >= 0 && si < totalOutputSlots_) {
          requestedOutputSet.insert(si);
        }
      }
    }

    int outputEnsuredFull = 0;
    int outputEnsuredDeviceOnly = 0;
    if (outputSlots_ != nullptr) {
      for (int i = 0; i < totalOutputSlots_; i++) {
        if (outputSlots_[i] != nullptr && outputSlots_[i]->dataBuffer() != nullptr) {
          if (requestedOutputSet.count(i) > 0) {
            // Requested output — Java will syncToPrimary, need both allocations.
            ensureFullAllocation(outputSlots_[i]);
            outputEnsuredFull++;
          } else {
            // Intermediate — only device buffer needed for graph replay.
            ensureDeviceOnly(outputSlots_[i]);
            outputEnsuredDeviceOnly++;
          }
        }
      }
    }
    if (!allocationPrepareReads.empty()) {
      NDArray::prepareSpecialUse({}, allocationPrepareReads);
      NDArray::registerSpecialUse({}, allocationPrepareReads);
    }
    DSP_DIAG(MEMORY,
        "phaseWarmup: ensured allocations before freeze — "
        "weights=%d outputSlots(full)=%d outputSlots(deviceOnly)=%d",
        weightEnsuredCount, outputEnsuredFull, outputEnsuredDeviceOnly);
  }

  // ── Buffer coloring: compute and apply after functional warmup ──────────
  // This is the first lifecycle point where every live slot has a concrete
  // output array and final shape. Rebuild ownership from the final publications
  // before coloring: several fast paths write outputSlots_ directly, so their
  // earlier ownership record can no longer be treated as deletion authority.
  // If incremental first-pass coloring actually shared storage (isApplied()),
  // keep those live shared buffers; otherwise (no incremental reuse happened,
  // e.g. independent constant casts ordered only topologically), run post-warmup
  // interval graph coloring now.
  if ((!colorMap_.isIncremental() || !colorMap_.isApplied()) && slotLiveness_ != nullptr &&
      slotOwnership_ != nullptr && outputSlots_ != nullptr) {
    for (int i = 0; i < totalOutputSlots_; i++) {
      slotOwnership_[i].reset();
    }
    for (int i = 0; i < totalOutputSlots_; i++) {
      if (outputSlots_[i] == nullptr) continue;
      classifyAndUpdateOwnership(
          slotOwnership_[i], outputSlots_[i], i,
          externalInputs, numExternalInputs,
          outputSlots_, totalOutputSlots_, slotOwnership_);
    }

    // Coloring's ownership scan observes the wrappers published by this warmup.
    // A view-capable op can legitimately publish a dedicated array during the
    // functional warmup, then republish a zero-copy view once frozen execution
    // selects its metadata-only path. Protect potential aliases structurally so
    // coloring cannot reuse either side before that identity transition settles.
    // This supplements (rather than replaces) the actual DataBuffer/ref-count
    // checks in DspBufferColorMap and preserves its invariant that views and view
    // parents are never colored.
    //
    // Narrowing: the protection is INPUT-side permanent, OUTPUT-side conditional.
    // A republished zero-copy view points at the still-protected source buffer,
    // so the view-capable op's warmup DEDICATED output storage is abandoned at
    // that instant and may be shared. A plain identity or in-place-fused reuse
    // keeps publishing the source wrapper itself, so its output stays protected.
    std::unordered_set<int> coloringProtectedSlots;
    if (requestedOutputSlotIndices_ != nullptr) {
      for (int i = 0; i < numRequestedOutputs_; i++) {
        const int slotIdx = requestedOutputSlotIndices_[i];
        if (slotIdx >= 0 && slotIdx < totalOutputSlots_) {
          coloringProtectedSlots.insert(slotIdx);
        }
      }
    }
    const size_t requestedProtectedCount = coloringProtectedSlots.size();
    size_t viewCapableOutputsNarrowed = 0;
    size_t outOfGraphOutputs = 0;
    for (int stepIdx = 0; stepIdx < numSlots_; stepIdx++) {
      const NativeSlot& slot = slots_[stepIdx];
      if (runsOutsideNativeOnlyGraph(slot)) {
        for (int output = 0; output < slot.wiring.numOutputs; output++) {
          const int outputSlot = slot.wiring.outputSlotIndices[output];
          if (outputSlot >= 0 && outputSlot < totalOutputSlots_ &&
              coloringProtectedSlots.insert(outputSlot).second) {
            ++outOfGraphOutputs;
          }
        }
      }
      if (!slot.aliasesInput() && !slot.isInPlaceFused()) continue;

      // View/identity ops alias their data input (input 0). In-place fusion
      // records the exact reused input, which may differ for binary chains.
      const int sourceSlot = slot.isInPlaceFused()
          ? slot.inPlaceSourceSlot()
          : (slot.wiring.numInputs > 0 ? slot.wiring.inputSourceIndices[0] : -1);
      if (sourceSlot >= 0 && sourceSlot < totalOutputSlots_) {
        coloringProtectedSlots.insert(sourceSlot);
      }
      if (!slot.isViewCapableOp()) {
        for (int output = 0; output < slot.wiring.numOutputs; output++) {
          const int outputSlot = slot.wiring.outputSlotIndices[output];
          if (outputSlot >= 0 && outputSlot < totalOutputSlots_) {
            coloringProtectedSlots.insert(outputSlot);
          }
        }
      } else {
        for (int output = 0; output < slot.wiring.numOutputs; output++) {
          const int outputSlot = slot.wiring.outputSlotIndices[output];
          if (outputSlot >= 0 && outputSlot < totalOutputSlots_) ++viewCapableOutputsNarrowed;
        }
      }
    }
    // Protect tiny shape-only derivation chains (e.g. shape_of -> gather -> stack)
    // from buffer coloring so detectFrozenConstants() can seal them instead of
    // bailing out via FREEZE_SKIP_TRANSIENT_STORAGE. Only chains rooted at a
    // value-independent shape op are excluded — weight casts and activation
    // buffers remain fully colorable.
    if (slots_ != nullptr && numSlots_ > 0 && totalOutputSlots_ > 0) {
      std::vector<bool> pureConstant(static_cast<size_t>(totalOutputSlots_), false);
      std::vector<bool> shapeDerived(static_cast<size_t>(totalOutputSlots_), false);
      const std::vector<bool> dynOutputSizeTainted =
          dsp::computeDynamicOutputSizeTaintedSlots(slots_, numSlots_, totalOutputSlots_);
      for (int s = 0; s < numSlots_; ++s) {
        const auto& sl = slots_[s];
        if (sl.flags.isDynamicShape || dynOutputSizeTainted[static_cast<size_t>(s)]) continue;
        const auto* descriptor = sl.ident.op != nullptr ? sl.ident.op->getOpDescriptor() : nullptr;
        if (descriptor != nullptr &&
            (sl.hasOpTrait(sd::ops::OP_TRAIT_STATEFUL) ||
             descriptor->mayWriteAnyInput(sl.wiring.numInputs, sl.args.iArgs, sl.args.numIArgs))) {
          continue;
        }
        bool isPureConst = false;
        bool isDerived = false;
        if (sl.isValueIndependentShapeOutput()) {
          isPureConst = true;
          isDerived = true;
        } else if (sl.wiring.numInputs > 0) {
          bool hasShapeInput = false;
          bool allConstOrShape = true;
          for (int i = 0; i < sl.wiring.numInputs; ++i) {
            const int srcIdx = sl.wiring.inputSourceIndices[i];
            if (srcIdx < 0) {
              const int extIdx = -(srcIdx + 1);
              if (externalInputIsVariable_.empty() ||
                  (extIdx < static_cast<int>(externalInputIsVariable_.size()) &&
                   externalInputIsVariable_[static_cast<size_t>(extIdx)]) ||
                  (extIdx < static_cast<int>(externalInputWrittenInPlace_.size()) &&
                   externalInputWrittenInPlace_[static_cast<size_t>(extIdx)])) {
                allConstOrShape = false;
                break;
              }
            } else if (srcIdx < totalOutputSlots_ && pureConstant[static_cast<size_t>(srcIdx)]) {
              if (shapeDerived[static_cast<size_t>(srcIdx)]) hasShapeInput = true;
            } else {
              allConstOrShape = false;
              break;
            }
          }
          isPureConst = allConstOrShape;
          isDerived = hasShapeInput && allConstOrShape;
        }
        if (isPureConst || isDerived) {
          for (int o = 0; o < sl.wiring.numOutputs; ++o) {
            const int si = sl.wiring.outputSlotIndices[o];
            if (si >= 0 && si < totalOutputSlots_) {
              if (isPureConst) pureConstant[static_cast<size_t>(si)] = true;
              if (isDerived) shapeDerived[static_cast<size_t>(si)] = true;
            }
          }
        }
      }
      // Pull in pure-constant helper inputs (e.g. negative-index lessthan_scalar -> cast)
      // that feed a shape-derived chain so coloring never taints them with transientStorage.
      for (int s = numSlots_ - 1; s >= 0; --s) {
        const auto& sl = slots_[s];
        bool anyOutShape = false;
        for (int o = 0; o < sl.wiring.numOutputs; ++o) {
          const int si = sl.wiring.outputSlotIndices[o];
          if (si >= 0 && si < totalOutputSlots_ && shapeDerived[static_cast<size_t>(si)]) {
            anyOutShape = true;
            break;
          }
        }
        if (!anyOutShape || sl.isValueIndependentShapeOutput()) continue;
        for (int i = 0; i < sl.wiring.numInputs; ++i) {
          const int srcIdx = sl.wiring.inputSourceIndices[i];
          if (srcIdx >= 0 && srcIdx < totalOutputSlots_ && pureConstant[static_cast<size_t>(srcIdx)]) {
            shapeDerived[static_cast<size_t>(srcIdx)] = true;
          }
        }
      }
      for (int si = 0; si < totalOutputSlots_; ++si) {
        if (shapeDerived[static_cast<size_t>(si)]) coloringProtectedSlots.insert(si);
      }
    }

    DSP_DIAG(MEMORY,
             "phaseWarmup: coloring protected slots requested=%zu structuralAliases=%zu "
             "outOfGraphOutputs=%zu viewCapableOutputsNarrowed=%zu total=%zu",
             requestedProtectedCount,
             coloringProtectedSlots.size() - requestedProtectedCount - outOfGraphOutputs,
             outOfGraphOutputs,
             viewCapableOutputsNarrowed,
             coloringProtectedSlots.size());

    try {
      SlotLivenessData unitLiveness;
      unitLiveness.totalOutputSlots = slotLiveness_->totalOutputSlots;
      unitLiveness.producerStep = new int[unitLiveness.totalOutputSlots];
      unitLiveness.lastConsumerStep = new int[unitLiveness.totalOutputSlots];
      std::copy(slotLiveness_->producerStep, slotLiveness_->producerStep + unitLiveness.totalOutputSlots,
                unitLiveness.producerStep);
      std::copy(slotLiveness_->lastConsumerStep,
                slotLiveness_->lastConsumerStep + unitLiveness.totalOutputSlots,
                unitLiveness.lastConsumerStep);
      std::vector<bool> nonMaterializingStep(static_cast<size_t>(std::max(0, numSlots_)), false);
      {
        struct ColoringAdmissionMemoGuard {
          bool active = false;
          ColoringAdmissionMemoGuard(const NativeSlot* slots, int numSlots, bool enable) : active(enable) {
            if (active) {
              beginBuildSegmentsAdmissionMemo(slots);
              kernelspec::beginBuildSegmentsConstSourceMemo(slots, numSlots);
            }
          }
          ~ColoringAdmissionMemoGuard() {
            if (active) {
              kernelspec::endBuildSegmentsConstSourceMemo();
              endBuildSegmentsAdmissionMemo();
            }
          }
        } memoGuard(slots_, numSlots_, segments_.size() > 1);
        for (auto& seg : segments_) {
          const int first = seg.def.startSlot;
          const int last = seg.def.endSlot;
          if (seg.def.selectedBackend != SelectedBackend::GRAPH_BACKEND || !seg.def.isCapturable ||
              seg.def.allFrozenConstants || last <= first) continue;
          const GraphBackendRequest request = makeSegmentGraphBackendRequest(seg);
          const GraphBackend* backend = seg.resolvedGraphBackend;
          if (backend == nullptr) {
            backend = GraphBackendResolver::resolveFirstAdmitted(
                request, segmentGraphBackendCandidates(seg), slots_, first, last, seg.resolvedGraphBackend);
          }
          if (backend != nullptr && !backend->planningPolicy(request).materializesAllFrameworkSlots) {
            const int clampedFirst = std::max(first, 0);
            const int clampedLast = std::min(last, numSlots_ - 1);
            for (int step = clampedFirst; step <= clampedLast; ++step) {
              nonMaterializingStep[static_cast<size_t>(step)] = true;
            }
          }
        }
        widenLivenessToUnits(executionUnits(), nonMaterializingStep, coloringProtectedSlots, unitLiveness);
      }
      colorMap_.compute(unitLiveness, outputSlots_, totalOutputSlots_,
                        slotOwnership_, planOwnedArrays_, coloringProtectedSlots);
      if (colorMap_.numColoredSlots() > 0) {
        DSP_DIAG(MEMORY, "phaseWarmup: buffer coloring computed: %d slots -> %d colors, "
                 "estimated saving %zuMB",
                 colorMap_.numColoredSlots(), colorMap_.numColors(),
                 colorMap_.estimatedBytesSaved() / (1024 * 1024));

        auto& pool = DspBufferPool::forCurrentDevice();
        int consolidated = colorMap_.apply(outputSlots_, slotOwnership_,
                                           planOwnedArrays_, pool,
                                           deferredSlotDeletes_);
        DSP_DIAG(MEMORY, "phaseWarmup: buffer coloring applied: consolidated=%d buffers, "
                 "saved %zuMB", consolidated,
                 colorMap_.estimatedBytesSaved() / (1024 * 1024));
      }
    } catch (const std::exception& e) {
      safeSetErrorContext(1, e.what());
      DSP_DIAG(MEMORY, "phaseWarmup: buffer coloring failed: %s — ejecting", e.what());
      if (colorMap_.isApplied()) {
        auto& pool = DspBufferPool::forCurrentDevice();
        colorMap_.eject(outputSlots_, slotOwnership_, planOwnedArrays_, pool,
                        deferredSlotDeletes_);
      }
      colorMap_.reset();
    }
  }

  // Freeze the final, possibly-colored DataBuffers now that warmup execution has
  // fully allocated them. Track exactly the refs owned by this plan so teardown
  // and rebind never guess from state that predates coloring.
  replacePlanFrozenRefsForCurrentState(
      this, "phaseWarmup", slots_, numSlots_, protectedWeightBuffers_,
      callerPlaceholderBuffers(lastExternalInputRecords_, externalInputIsPlaceholder_,
                                 placeholderStagingBuffers_, numExternalInputs_,
                                 deviceStagingBuffers_),
      outputSlots_, totalOutputSlots_, frozenProtectedRefBuffers_, frozenOutputRefBuffers_);

  return Status::OK;
}

void NativeDynamicShapePlan::phaseCompile(NDArray** externalInputs, int numExternalInputs) {
  DSP_REQUIRE_PLAN_PHASE_AT_MOST(PlanPhase::SHAPES_FROZEN, "phaseCompile");
  if (planLifecycle_.compilationDone) return;
  // Require at least one warmup execution so slot shape caches are populated.
  // Without shapes, Triton IR builds fail on cross-segment inputs.
  if (executeCount_ < 1) {
    DSP_DIAG(COMPILE, "phaseCompile: deferred (executeCount=%d, shapes not yet populated)", executeCount_);
    return;
  }
  DSP_DIAG(COMPILE, "phaseCompile: BEGIN segments=%d extInputs=%d", (int)segments_.size(), numExternalInputs);
  // A failed compile leaves compilationDone=false. Record why, so a later dispatch
  // that requires compilation reports this failure instead of "never run".
  try {
    compileAndSealSegments(externalInputs, numExternalInputs);
  } catch (const std::exception& e) {
    planLifecycle_.invalidateCompilation(std::string("compile phase failed: ") + e.what());
    throw;
  }
}

// Forward declaration: defined just above placeSegmentBackend() further down
// this file. compileAndSealSegments() (here), setSegmentBackendOverride(), and
// placeSegmentBackend() all call this one function so "does a graph backend
// admit this segment" is computed by a single predicate everywhere a caller
// asks that question, instead of three independent reimplementations that can
// silently drift apart.
static bool graphBackendAdmitsSegment(
    const GraphSegmentDef& def, const GraphBackendRequest& request,
    const std::vector<GraphBackend*>& candidates, NativeSlot* slots,
    std::vector<GraphBackend*>* resolvedOut = nullptr,
    std::string* rejectionOut = nullptr);

// ADR-0144: true when any slot in [start,end] carries
// OP_TRAIT_DYNAMIC_OUTPUT_SIZE (where_np/NonZero-style data-dependent output
// extent). Computed here (full NativeSlot definition available) and passed
// as a plain bool into GraphBackendResolver so that header stays decoupled
// from NativeSlot's layout.
static bool rangeHasDataDependentExtent(NativeSlot* slots, int start, int end) {
  for (int i = start; i <= end; ++i) {
    if (slots[i].hasDynamicOutputSize()) return true;
  }
  return false;
}

// ADR-0168 section 8: a slot the native op cannot run inside a device capture
// (NativeSlot::isCapturable() is false: its op body reads device data on the
// host, drives a host loop, or takes runtime slice controls) but a compiler
// lane may still take (NativeSlot::isCompilerBackendEligible(): no control
// flow, no data-dependent output extent). Those traits describe the NATIVE op
// body. A lane that compiles the slot from its kernel spec program never runs
// that body, so they are not a reason to keep the call away from the lane; the
// lane's own admission answers whether it takes the call. This is exactly the
// difference between the two eligibility predicates buildSegments() chooses
// between, and it is the one place that difference is named.
static bool isLaneProgramSlot(const NativeSlot& slot) {
  return !slot.isListOp() && !slot.isCapturable() && slot.isCompilerBackendEligible();
}

static bool rangeHoldsLaneProgramSlot(NativeSlot* slots, int start, int end) {
  for (int i = start; i <= end; ++i) {
    if (isLaneProgramSlot(slots[i])) return true;
  }
  return false;
}

// Why a range is not capturable, for an admission decline. A slot no compiler
// may take (control flow, a data-dependent output extent) is named first. A
// range whose only uncapturable slots are lane-program slots was left out of
// capture because no lane took the first of them, so each candidate's own
// reason for that slot is quoted.
static std::string segmentUncapturableReason(const GraphBackendRequest& request,
                                             const std::vector<GraphBackend*>& candidates,
                                             NativeSlot* slots, int start, int end) {
  int laneProgramSlot = -1;
  for (int i = start; i <= end; ++i) {
    const NativeSlot& slot = slots[i];
    if (slot.isCapturable()) continue;
    if (isLaneProgramSlot(slot)) {
      if (laneProgramSlot < 0) laneProgramSlot = i;
      continue;
    }
    std::string reason = "slot " + std::to_string(i) + " op '" + slot.ident.opName + "': " +
                         (slot.cf.controlFlowType != CF_NONE ? "it is a control-flow slot"
                                                             : "its output extent depends on data");
    for (GraphBackend* backend : candidates) {
      if (backend == nullptr) continue;
      const std::string laneReason = backend->slotRejection(request, slots, i);
      reason += "; slot " + std::to_string(i) + " op '" + slot.ident.opName + "' " +
                std::string(backend->name()) + ": " +
                (laneReason.empty() ? std::string("admits the slot") : laneReason);
    }
    return reason;
  }
  if (laneProgramSlot < 0) {
    // A mode that must compile every capturable range takes a slot no candidate admits out of capture
    // (unadmittedSlotsLeaveCapture in buildSegments), so the lane's own answer for each slot is what decided
    // it: each candidate's reason is quoted, as the lane-program branch below quotes it for its slot.
    std::string reason =
        "no slot of the range is uncapturable by itself; a plan rule took the range out of capture (the taint "
        "of a data-dependent extent, or a lane that admits none of its slots)";
    for (int i = start; i <= end; ++i) {
      for (GraphBackend* backend : candidates) {
        if (backend == nullptr) continue;
        const std::string laneReason = backend->slotRejection(request, slots, i);
        reason += "; slot " + std::to_string(i) + " op '" + slots[i].ident.opName + "' " +
                  std::string(backend->name()) + ": " +
                  (laneReason.empty() ? std::string("admits the slot") : laneReason);
      }
    }
    return reason;
  }
  std::string reason = "slot " + std::to_string(laneProgramSlot) + " op '" +
                       slots[laneProgramSlot].ident.opName +
                       "': its native op cannot run inside a capture (it reads device data on the "
                       "host, drives a host loop or takes run-time slice controls)";
  for (GraphBackend* backend : candidates) {
    if (backend == nullptr) continue;
    const std::string laneReason = backend->slotRejection(request, slots, laneProgramSlot);
    reason += "; " + std::string(backend->name()) + ": " +
              (laneReason.empty() ? std::string("admits the slot") : laneReason);
  }
  return reason;
}

// ADR-0145 fast-replay guard chokepoint cost fix (coordinator review):
// NativeDynamicShapePlan::checkExternalInputRuntimeGuardsForReplay
// (defined below) used to walk every slot in
// [start,end] on every replay call, paying a metaOpRow/resolveKernelSpec
// lookup per slot even for the near-universal case where the segment has no
// guarded op at all -- a real decode-step tax. Guard membership is
// structural (row category + wiring, fixed once a segment's slot range is
// fixed), so it is computed exactly once here, in buildSegments(), and
// stored on GraphSegmentDef as plain slot indices. The per-call check then
// loops only over these three (almost always empty) lists.
//
// Deliberately does NOT cache the IndexCheckGuard/LayoutContract struct
// itself -- only slot indices. describeIndexCheckGuard needs no live array
// (pure row+wiring decode), so re-deriving it per call for the few flagged
// slots is free; describeLayoutContract's runtimeGuards resolution takes the
// call's own live outputSlots/externalInputs, so there is nothing
// build-time-only to cache there beyond "this slot is a BAND_MASK tensor-
// bound candidate worth asking again."
//
// Every caller that mutates a segment's [startSlot,endSlot] after this
// function has already run for it (the small-transparent merge's
// prev.def.endSlot widening, buildSegments() below) must union in the
// absorbed range's own lists rather than drop them; PlanTopology.cpp's
// manual GraphSegmentDef copy must carry all three fields too.
//
// Index and cache-position guards are listed for two ADR-0145 source classes:
//   - EXTERNAL_INPUT (case ii): a placeholder or variable. Its value can
//     change between calls of the same compiled plan.
//   - FROZEN_CONSTANT (case i): a constant operand, or gather indices given
//     literally in iArgs. The value never changes; it is still checked on
//     every call, because this is the one check every backend shares and no
//     lane runs its own pre-capture check.
// Every listed operand is held to one rule on every call
// (kernelspec::HostGuardVerdict): a value whose host copy is current
// (NDArray::isActualOnHostSide()) is checked on the host, with no coherence
// call; a device-resident value is never read here, and the device kernel
// that consumes it validates it and records a refusal in the kernel status
// record (execution/KernelStatusRecord.h), surfaced at the next op or the
// plan exit. Neither path syncs.
// DEVICE_PRODUCED (case iii) is not listed: the operand is produced in the
// plan, so a pre-dispatch host read would see the previous call's value.
// Admission declines such an index slot; a device-produced cache position is
// the KV writers' device record.
static void computeGuardedSlotsForRange(NativeSlot* slots, int start, int end,
                                         std::vector<int>* indexGuardSlotsOut,
                                         std::vector<int>* cachePositionGuardSlotsOut,
                                         std::vector<int>* bandGuardSlotsOut) {
  for (int i = start; i <= end; ++i) {
    const kernelspec::IndexCheckGuard guard = kernelspec::describeIndexCheckGuard(slots[i]);
    if (guard.guardCase == kernelspec::IndexCheckGuardCase::EXTERNAL_INPUT ||
        guard.guardCase == kernelspec::IndexCheckGuardCase::FROZEN_CONSTANT) {
      indexGuardSlotsOut->push_back(i);
    }
    // The KV in-place attention ops' cache position: an op+wiring decode
    // (kernelspec::describeCachePositionGuard), no live array needed.
    const kernelspec::CachePositionGuard positionGuard = kernelspec::describeCachePositionGuard(slots[i]);
    if (positionGuard.guardCase == kernelspec::IndexCheckGuardCase::EXTERNAL_INPUT ||
        positionGuard.guardCase == kernelspec::IndexCheckGuardCase::FROZEN_CONSTANT) {
      cachePositionGuardSlotsOut->push_back(i);
    }
    // BAND_MASK membership is decided from the row and the wiring alone
    // (row->layoutExpansion + wiring.numInputs == 3): pure row+wiring, no
    // live array needed to decide CANDIDACY. Whether describeLayoutContract
    // ultimately reports a non-empty runtimeGuards for this slot's bound
    // source type is re-checked per call, not here.
    const kernelspec::KernelSpec* row = kernelspec::metaOpRow(slots[i]);
    if (row != nullptr && row->layoutExpansion == kernelspec::LayoutExpansion::BAND_MASK &&
        slots[i].wiring.numInputs == 3) {
      bandGuardSlotsOut->push_back(i);
    }
  }
}

// ADR-0145 per-call runtime guards: the evaluating half of the pair whose
// structural half is computeGuardedSlotsForRange above. Defined in this TU,
// which every build compiles, so the check runs on every backend.
// NativeDynamicShapePlan.h's declaration comment has the full rationale.
// Callers:
//   - executeSegmentWithSpecificBackend (NativeDynamicShapePlan_segments.cpp),
//     the one dispatch path that runs before every GRAPH_BACKEND segment's
//     compiled backend->executeSegment(), on every build: CPU-MLIR, Hexagon,
//     MLX, OpenVINO, oneDNN, ACL, NNAPI, TPU, and the eager lanes of Triton,
//     NVRTC and PTX.
//   - CUDA graph replay: compositeReplay and the direct-exec branch
//     (NativeDynamicShapePlan_gpubackend.cu) and replayMonolithicGraph
//     (NativeDynamicShapePlan_cudagraph.cu). A replay never re-enters
//     executeSegment.
// The guards are evaluated once per call. They never reduce to a backend's
// own admission-time check: a placeholder can keep a stable buffer address
// while its value changes every call.
//
// One rule for every operand a guard reads (kernelspec::HostGuardVerdict): a
// value whose host copy is current is checked on the host, with no coherence
// call; a device-resident one is not read (DEVICE_RESIDENT, a DSP_DIAG line)
// and the device kernel that consumes it records a refusal in the kernel
// status record, surfaced at the next op or the plan exit. `externalArrays` is
// always the caller's own raw parameter, never a post-sync staging substitute:
// a staging buffer may have no current host copy at all.
//
// A violation is reported as BAD_PARAMS through the launch context's error
// reference. It rejects this call's operand values. It does not reject the
// compiled program.
}  // namespace graph
namespace kernelspec {
HostGuardVerdict checkSlotRuntimeGuardsOnHostBatch(const graph::NativeSlot* slots, const int* slotIndices,
                                                   int numSlotIndices, int totalSlots, NDArray** outputSlots,
                                                   int totalOutputSlots, NDArray** externalInputs,
                                                   int numExternalInputs);
}  // namespace kernelspec
namespace graph {
Status NativeDynamicShapePlan::checkExternalInputRuntimeGuardsForReplay(
    GraphSegment& seg, NDArray** externalArrays, int numExt) {
  if (seg.def.externalInputIndexGuardSlots.empty() &&
      seg.def.cachePositionGuardSlots.empty() &&
      seg.def.bandBoundGuardCandidateSlots.empty()) {
    return Status::OK;
  }
  // The three lists were computed ONCE in buildSegments()
  // (computeGuardedSlotsForRange above) from row/op + wiring alone:
  //   - externalInputIndexGuardSlots: gather/scatter checkIndices and segment
  //     ids. Despite its name it lists both EXTERNAL_INPUT (case ii) and
  //     FROZEN_CONSTANT (case i) operands;
  //   - cachePositionGuardSlots: the cache position of
  //     onnx_multi_head_attention and dot_product_attention_v2, held to the KV
  //     writers' whole-window rule;
  //   - bandBoundGuardCandidateSlots: matrix_band_part's tensor-bound form.
  //     describeLayoutContract still decides, every call, whether this bound's
  //     source type carries a runtimeGuard; a member whose contract does not
  //     resolve fails closed rather than skipping the check.
  // They are empty for almost every segment of an LLM decode graph, so these
  // loops cost nothing on the common decode hot path. Each listed slot goes
  // through the one per-slot host check (kernelspec::checkSlotRuntimeGuardsOnHost),
  // which eager lanes call too; its decoders cannot disagree with the
  // classification that listed the slot.
  //
  // Every listed slot is checked, the natively run members of a mixed
  // lowered/native segment included. A CUDA-graph replay re-runs no op body,
  // so a native member's own operand checks run only on the calls that execute
  // it slot by slot; there the host check reads the same host-actual values
  // the op reads, and adds no sync.
  auto checkSlots = [&](const std::vector<int>& slotList, const char* family) -> Status {
    if (slotList.empty()) return Status::OK;
    if (!DSP_DIAG_ENABLED(EXECUTE)) {
      const kernelspec::HostGuardVerdict verdict = kernelspec::checkSlotRuntimeGuardsOnHostBatch(
          slots_, slotList.data(), static_cast<int>(slotList.size()), numSlots_, outputSlots_,
          totalOutputSlots_, externalArrays, numExt);
      if (!verdict.violated()) return Status::OK;
      auto* errorRef = LaunchContext::defaultContext()->errorReference();
      errorRef->setErrorCode(static_cast<int>(Status::BAD_PARAMS));
      errorRef->setErrorMessage(verdict.message);
      return Status::BAD_PARAMS;
    }
    for (int slotIdx : slotList) {
      const kernelspec::HostGuardVerdict verdict = kernelspec::checkSlotRuntimeGuardsOnHost(
          slots_, slotIdx, numSlots_, outputSlots_, totalOutputSlots_, externalArrays, numExt);
      if (verdict.deviceResident()) {
        DSP_DIAG(EXECUTE,
                 "REPLAY_GUARD: seg[%d-%d] slot %d %s guard left to the device record: %s",
                 seg.def.startSlot, seg.def.endSlot, slotIdx, family, verdict.message.c_str());
        continue;
      }
      if (!verdict.violated()) continue;
      DSP_DIAG(EXECUTE,
               "REPLAY_GUARD: seg[%d-%d] slot %d %s violation: %s",
               seg.def.startSlot, seg.def.endSlot, slotIdx, family, verdict.message.c_str());
      auto* errorRef = LaunchContext::defaultContext()->errorReference();
      errorRef->setErrorCode(static_cast<int>(Status::BAD_PARAMS));
      errorRef->setErrorMessage(verdict.message);
      return Status::BAD_PARAMS;
    }
    return Status::OK;
  };
  Status status = checkSlots(seg.def.externalInputIndexGuardSlots, "checkIndices");
  if (status != Status::OK) return status;
  // Many transformer layers share the exact same cache_position tensor and identical
  // K/V/cache shape descriptors. Cache the static op-kind/source-index classification
  // per segment so steady-state replays avoid 30+ virtual getOpName() + std::string
  // comparisons, and deduplicate identical (op, position, kvQuantFormat, queryRank,
  // key/value/cache shapeInfos) within a single replay check.
  if (seg.def.cachePositionGuardSlots.size() > 1) {
    CachePosListCacheTls& cacheTls = tl_recordExt.cachePosListCache;
    const size_t nGuardSlots = seg.def.cachePositionGuardSlots.size();
    const int firstGuardSlot = seg.def.cachePositionGuardSlots.front();
    const int lastGuardSlot = seg.def.cachePositionGuardSlots.back();
    const CachePosListKey cachePosLookupKey{
        this, slots_, numSlots_, seg.def.startSlot, seg.def.endSlot,
        nGuardSlots, firstGuardSlot, lastGuardSlot};
    const CachedCachePosList* cachedList = nullptr;
    if (cacheTls.lastVal != nullptr && cacheTls.lastKey == cachePosLookupKey) {
      cachedList = cacheTls.lastVal;
    } else {
      auto cpIt = cacheTls.map.find(cachePosLookupKey);
      if (cpIt != cacheTls.map.end()) {
        cachedList = &cpIt->second;
        cacheTls.lastKey = cachePosLookupKey;
        cacheTls.lastVal = cachedList;
      }
    }
    if (cachedList == nullptr) {
      CachedCachePosList fresh;
      fresh.plan = this;
      fresh.slotsPtr = slots_;
      fresh.numSlots = numSlots_;
      fresh.startSlot = seg.def.startSlot;
      fresh.endSlot = seg.def.endSlot;
      fresh.count = nGuardSlots;
      fresh.firstSlot = firstGuardSlot;
      fresh.lastSlot = lastGuardSlot;
      fresh.items.reserve(nGuardSlots);
      for (int slotIdx : seg.def.cachePositionGuardSlots) {
        CachedCachePosSlot item;
        item.slotIdx = slotIdx;
        if (slotIdx >= 0 && slotIdx < numSlots_) {
          const NativeSlot& s = slots_[slotIdx];
          const std::string* opName = s.ident.op != nullptr ? s.ident.op->getOpName() : &s.ident.opName;
          if (opName != nullptr && s.wiring.inputSourceIndices != nullptr) {
            if (*opName == "dot_product_attention_v2" && s.wiring.numInputs >= 8) {
              item.kind = CachePosOpKind::DPA_V2;
              item.opHash = s.ident.opHash;
              item.kvQuantFormat =
                  (s.args.iArgs != nullptr && s.args.numIArgs > sd::ops::helpers::DPA_V2_KV_QUANT_FORMAT_IARG)
                      ? s.args.iArgs[sd::ops::helpers::DPA_V2_KV_QUANT_FORMAT_IARG]
                      : 0;
              item.qSrc = s.wiring.inputSourceIndices[sd::ops::helpers::DPA_V2_QUERY_INPUT];
              item.kSrc = s.wiring.inputSourceIndices[sd::ops::helpers::DPA_V2_KEY_INPUT];
              item.vSrc = s.wiring.inputSourceIndices[sd::ops::helpers::DPA_V2_VALUE_INPUT];
              item.kcSrc = s.wiring.inputSourceIndices[sd::ops::helpers::DPA_V2_KEY_CACHE_INPUT];
              item.vcSrc = s.wiring.inputSourceIndices[sd::ops::helpers::DPA_V2_VALUE_CACHE_INPUT];
              item.posSrc = s.wiring.inputSourceIndices[sd::ops::helpers::DPA_V2_CACHE_POSITION_INPUT];
            } else if (*opName == "onnx_multi_head_attention" &&
                       s.wiring.numInputs > sd::ops::helpers::ONNX_MHA_CACHE_POSITION_INPUT) {
              item.kind = CachePosOpKind::ONNX_MHA;
              item.opHash = s.ident.opHash;
              item.kvQuantFormat = -1;
              item.kSrc = s.wiring.inputSourceIndices[sd::ops::helpers::ONNX_MHA_KEY_INPUT];
              item.vSrc = s.wiring.inputSourceIndices[sd::ops::helpers::ONNX_MHA_VALUE_INPUT];
              item.kcSrc = s.wiring.inputSourceIndices[sd::ops::helpers::ONNX_MHA_PAST_KEY_INPUT];
              item.vcSrc = s.wiring.inputSourceIndices[sd::ops::helpers::ONNX_MHA_PAST_VALUE_INPUT];
              item.posSrc = s.wiring.inputSourceIndices[sd::ops::helpers::ONNX_MHA_CACHE_POSITION_INPUT];
            }
          }
        }
        fresh.items.push_back(item);
      }
      if (cacheTls.map.size() >= 512) {
        cacheTls.map.clear();
        cacheTls.lastVal = nullptr;
      }
      auto inserted = cacheTls.map.emplace(cachePosLookupKey, std::move(fresh));
      cachedList = &inserted.first->second;
      cacheTls.lastKey = cachePosLookupKey;
      cacheTls.lastVal = cachedList;
    }

    struct VerifiedCachePosSig {
      LongType opHash = 0;
      const NDArray* position = nullptr;
      LongType kvQuantFormat = 0;
      const void* queryShapeId = nullptr;
      const void* keyShapeId = nullptr;
      const void* valShapeId = nullptr;
      const void* kCacheShapeId = nullptr;
      const void* vCacheShapeId = nullptr;
      bool operator==(const VerifiedCachePosSig& o) const {
        return opHash == o.opHash && position == o.position && kvQuantFormat == o.kvQuantFormat &&
               queryShapeId == o.queryShapeId && keyShapeId == o.keyShapeId && valShapeId == o.valShapeId &&
               kCacheShapeId == o.kCacheShapeId && vCacheShapeId == o.vCacheShapeId;
      }
    };
    auto fastShapeId = [](NDArray* arr) -> const void* {
      const ConstantShapeBuffer* csb = arr->shapeInfoConstBuffer();
      return csb != nullptr ? static_cast<const void*>(csb) : static_cast<const void*>(arr->shapeInfo());
    };
    VerifiedCachePosSig verifiedSigs[8];
    int numVerifiedSigs = 0;
    auto resolveSrc = [&](int src) -> NDArray* {
      if (src < 0) {
        const int extIdx = -(src + 1);
        return (externalArrays != nullptr && extIdx < numExt) ? externalArrays[extIdx] : nullptr;
      }
      return (outputSlots_ != nullptr && src < totalOutputSlots_) ? outputSlots_[src] : nullptr;
    };
    for (const auto& item : cachedList->items) {
      const int slotIdx = item.slotIdx;
      bool canDedup = false;
      VerifiedCachePosSig sig;
      if (item.kind == CachePosOpKind::DPA_V2) {
        NDArray* q = resolveSrc(item.qSrc);
        NDArray* k = resolveSrc(item.kSrc);
        NDArray* v = resolveSrc(item.vSrc);
        NDArray* kc = resolveSrc(item.kcSrc);
        NDArray* vc = resolveSrc(item.vcSrc);
        NDArray* pos = resolveSrc(item.posSrc);
        if (q != nullptr && k != nullptr && v != nullptr && kc != nullptr && vc != nullptr && pos != nullptr) {
          sig.opHash = item.opHash;
          sig.position = pos;
          sig.kvQuantFormat = item.kvQuantFormat;
          sig.queryShapeId = fastShapeId(q);
          sig.keyShapeId = fastShapeId(k);
          sig.valShapeId = fastShapeId(v);
          sig.kCacheShapeId = fastShapeId(kc);
          sig.vCacheShapeId = fastShapeId(vc);
          canDedup = true;
        }
      } else if (item.kind == CachePosOpKind::ONNX_MHA) {
        NDArray* k = resolveSrc(item.kSrc);
        NDArray* v = resolveSrc(item.vSrc);
        NDArray* pk = resolveSrc(item.kcSrc);
        NDArray* pv = resolveSrc(item.vcSrc);
        NDArray* pos = resolveSrc(item.posSrc);
        if (k != nullptr && v != nullptr && pk != nullptr && pv != nullptr && pos != nullptr) {
          sig.opHash = item.opHash;
          sig.position = pos;
          sig.kvQuantFormat = -1;
          sig.queryShapeId = nullptr;
          sig.keyShapeId = fastShapeId(k);
          sig.valShapeId = fastShapeId(v);
          sig.kCacheShapeId = fastShapeId(pk);
          sig.vCacheShapeId = fastShapeId(pv);
          canDedup = true;
        }
      }
      if (canDedup && numVerifiedSigs > 0) {
        if (verifiedSigs[0] == sig) continue;
        bool alreadyVerified = false;
        for (int vi = 1; vi < numVerifiedSigs; ++vi) {
          if (verifiedSigs[vi] == sig) {
            alreadyVerified = true;
            break;
          }
        }
        if (alreadyVerified) continue;
      }
      const kernelspec::HostGuardVerdict verdict = kernelspec::checkSlotRuntimeGuardsOnHost(
          slots_, slotIdx, numSlots_, outputSlots_, totalOutputSlots_, externalArrays, numExt);
      if (verdict.deviceResident()) {
        DSP_DIAG(EXECUTE,
                 "REPLAY_GUARD: seg[%d-%d] slot %d cache-position guard left to the device record: %s",
                 seg.def.startSlot, seg.def.endSlot, slotIdx, verdict.message.c_str());
        if (canDedup && numVerifiedSigs < 8) verifiedSigs[numVerifiedSigs++] = sig;
        continue;
      }
      if (verdict.violated()) {
        DSP_DIAG(EXECUTE,
                 "REPLAY_GUARD: seg[%d-%d] slot %d cache-position violation: %s",
                 seg.def.startSlot, seg.def.endSlot, slotIdx, verdict.message.c_str());
        auto* errorRef = LaunchContext::defaultContext()->errorReference();
        errorRef->setErrorCode(static_cast<int>(Status::BAD_PARAMS));
        errorRef->setErrorMessage(verdict.message);
        return Status::BAD_PARAMS;
      }
      if (canDedup && numVerifiedSigs < 8) verifiedSigs[numVerifiedSigs++] = sig;
    }
  } else {
    status = checkSlots(seg.def.cachePositionGuardSlots, "cache-position");
    if (status != Status::OK) return status;
  }
  return checkSlots(seg.def.bandBoundGuardCandidateSlots, "band-bound");
}

// Shared by compileAndSealSegments' seal-time DEVICE_REPLAY reroutes below
// and buildSegments' recorder-topology post-pass ("Recorder topology for
// compiler-rejected ranges" further down in this file): true when the
// plan's integrated raw recorder (CUDA graph capture; never the Vulkan
// lowering recorder, which has no host-body re-run gap) cannot capture
// this slot. A slot is recorder-uncapturable when it is not capturable at
// all (e.g. requiresLiveHostExecution), or when it is dynamic-output-size
// tainted and not a frozen constant (its byte count depends on a live
// value, so capture cannot bake a fixed-size copy). Publishing a range
// that holds such a slot whole to the recorder bakes the host op's setup
// into the graph; postReplayFixupRange() only re-runs its live body AFTER
// the launch, so every in-graph consumer reads a stale value for one call.
static bool isRecorderUncapturableSlot(const NativeSlot& slot, bool dynOutputSizeTainted) {
  return !(slot.isCapturable() && !(dynOutputSizeTainted && !slot.frozenConstantSlot()));
}

// True if any slot in [startSlot, endSlot] is recorder-uncapturable per
// isRecorderUncapturableSlot above. When it returns true, *slotOut (if
// non-null) names the first offending slot so a fail-closed caller can
// report it.
static bool segmentHoldsRecorderUncapturableSlot(NativeSlot* slots,
                                                  const std::vector<bool>& dynOutputSizeTainted,
                                                  int startSlot, int endSlot, int* slotOut = nullptr) {
  for (int s = startSlot; s <= endSlot; ++s) {
    if (isRecorderUncapturableSlot(slots[s], dynOutputSizeTainted[s])) {
      if (slotOut != nullptr) *slotOut = s;
      return true;
    }
  }
  return false;
}

thread_local bool tl_inExplicitPrecompilePlan = false;

bool dspIsSegmentDriftDeferred(const NativeDynamicShapePlan* plan, const GraphSegment& seg,
                               NativeSlot* slots, int numSlots, int totalOutputSlots,
                               const int* reqSlots, int numReq);

void NativeDynamicShapePlan::compileAndSealSegments(NDArray** externalInputs, int numExternalInputs) {
  platformPrecompileSegments(externalInputs, numExternalInputs);

  // Compilation is an atomic lifecycle transition.  A compiler-required mode
  // may seal only after every capturable GRAPH_BACKEND segment has a concrete
  // lowered backend.  Previously the platform hook was void and this seal was
  // unconditional, so an unresolved segment reached replay and its execution
  // fallback invalidated the plan in the middle of the replay loop.
  const ModeContract modeContract = ModeContract::forMode(graphExecutionMode_);
  if (modeContract.requiresCompilation && !modeContract.isSlotBySlot) {
    int unresolvedSegments = 0;
    std::ostringstream unresolvedDetail;
    bool firstUnresolved = true;
    auto hasDeadOrUnpopulatedInternalInput = [&](const GraphSegment& candidate) -> bool {
      if (!hasControlFlow_) return false;
      for (int s = candidate.def.startSlot; s <= candidate.def.endSlot; ++s) {
        const NativeSlot& slot = slots_[s];
        if (slot.wiring.inputSourceIndices == nullptr) continue;
        for (int i = 0; i < slot.wiring.numInputs; ++i) {
          const int src = slot.wiring.inputSourceIndices[i];
          if (src < 0) continue;
          if ((slotIsDead_ != nullptr && src < slotIsDeadSize_ && slotIsDead_[src]) ||
              outputSlots_ == nullptr || src >= totalOutputSlots_ || outputSlots_[src] == nullptr) {
            return true;
          }
        }
      }
      return false;
    };
    for (auto& seg : segments_) {
      if (seg.def.selectedBackend != SelectedBackend::GRAPH_BACKEND ||
          !seg.def.isCapturable || seg.def.allFrozenConstants) {
        continue;
      }
      if (hasDeadOrUnpopulatedInternalInput(seg)) {
        DSP_DIAG(COMPILE,
                 "phaseCompile: seg[%d-%d] has dead/unpopulated control-flow inputs at seal; deferring lowering until live dispatch",
                 seg.def.startSlot, seg.def.endSlot);
        continue;
      }
      if (!tl_inExplicitPrecompilePlan &&
          dspIsSegmentDriftDeferred(this, seg, slots_, numSlots_, totalOutputSlots_,
                                    requestedOutputSlotIndices_, numRequestedOutputs_)) {
        DSP_DIAG(COMPILE,
                 "phaseCompile: seg[%d-%d] dynamic-boundary precompile deferred until shape repeats",
                 seg.def.startSlot, seg.def.endSlot);
        continue;
      }
      if (seg.resolvedGraphBackend == nullptr) {
        const GraphBackendRequest unresolvedRequest = makeSegmentGraphBackendRequest(seg);
        const auto unresolvedCandidates = segmentGraphBackendCandidates(seg);
        // seg.def.isCapturable is already guaranteed true by the `continue` guard
        // above, and seg.resolvedGraphBackend (the `preferred` resolveSegment
        // argument) is nullptr by this branch's own condition, so routing through
        // the shared predicate is behavior-preserving: same candidates, same
        // slots/range, same (absent) preferred backend.
        const bool anyAdmitted = graphBackendAdmitsSegment(
            seg.def, unresolvedRequest, unresolvedCandidates, slots_, nullptr);

        // Compiler backends deliberately admit only the ranges they can lower.
        // On a platform with an integrated recorder, a range rejected by every
        // compiler is not a lowering failure: it is a portable-replay range.
        // Make that decision before sealing so replay never discovers it
        // mid-loop. If a backend admitted the range but failed to lower it,
        // retain the fail-closed contract below — that is a genuine compiler
        // defect. A segment override pins its backend, so neither reroute
        // applies to it.
        //
        // Which replay backend is asked of the platform, not hardcoded:
        // SelectedBackend::DEVICE_REPLAY used to be hardcoded here, but it is
        // a real, dispatchable backend only where a native graph-capture
        // handle exists (CUDA). Vulkan's own platformResolveBackend() never
        // produces DEVICE_REPLAY and nothing in
        // graph/vulkan/NativeDynamicShapePlan.cpp ever builds a DEVICE_REPLAY
        // replay handle, so a Vulkan segment mislabeled DEVICE_REPLAY here
        // never got a replay artifact built for it, yet the seal above still
        // let the plan reach SHAPES_FROZEN/replaying — the silent
        // "no JIT, no resolved backend, correct values anyway" admission bug
        // traced in ADR-0115. platformResolvePortableReplayBackend()
        // is the existing per-platform query for exactly this question and
        // already guarantees a backend this platform actually implements
        // (CUDA: DEVICE_REPLAY when native graph capture is available, else
        // EMULATED_REPLAY; CPU: EMULATED_REPLAY) — every one of those is a
        // real, already-dispatched backend elsewhere in this codebase, never a
        // label with nothing behind it.
        if (!anyAdmitted && modeContract.usesGraphCapture &&
            !unresolvedRequest.explicitSegmentOverride) {
          const SelectedBackend replayBackend = platformResolvePortableReplayBackend();
          if (replayBackend == SelectedBackend::GRAPH_BACKEND) {
            // The platform's replay implementation is itself a catalog lane
            // (Vulkan: VulkanGraphBackend), and that lane just declined this
            // range. Fail closed rather than admit a segment whose promised
            // artifact nothing would ever build (ADR-0141: admission ==
            // build, never a silent fallback after admission).
            const std::string noReplayMsg =
                "compileAndSealSegments: seg[" + std::to_string(seg.def.startSlot) + "-" +
                std::to_string(seg.def.endSlot) + "] admitted by no compiler and the "
                "platform's own portable replay backend resolved to GRAPH_BACKEND -- "
                "no implementation would ever build this segment's artifact; no silent fallback";
            sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(noReplayMsg.c_str());
            REQUIRE_TRUE(false, 0, "%s", noReplayMsg.c_str());
          }
          DSP_DIAG(COMPILE,
                   "phaseCompile: seg[%d-%d] admitted by no compiler; "
                   "publishing backend=%d before compilation seal",
                   seg.def.startSlot, seg.def.endSlot, static_cast<int>(replayBackend));
          seg.def.selectedBackend = replayBackend;
          seg.setResolvedGraphBackend(nullptr, unresolvedRequest);
          continue;
        }

        // Fresh compiler-required plans reach the seal with executionCount==0:
        // platformPrecompileSegments defers to the first execution (its shape
        // caches and stream wiring are only stable after a warmup pass) and
        // warmup does not increment executeCount_. The seal is therefore the
        // first — and only — site that can lower the segment before replay
        // demands a concrete backend. Warmup has already completed by this
        // point (phaseWarmup runs before phaseCompile and classifies slot
        // shapes), so lowering here is a legitimate compile-phase activity,
        // not a mid-replay compile. Attempt the full resolver cascade; only a
        // genuine lowering failure stays fail-closed below.
        if (graphExecutionMode_ == GraphExecutionMode::GEM_PORTABLE_REPLAY &&
            modeContract.allowsFallback &&
            !unresolvedRequest.explicitSegmentOverride) {
          bool hasDeviceWorkSlot = false;
          for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
            if (slotRecordsDeviceWork(slots_[s])) {
              hasDeviceWorkSlot = true;
              break;
            }
          }
          if (!hasDeviceWorkSlot) {
            seg.def.selectedBackend = SelectedBackend::EMULATED_REPLAY;
            seg.setResolvedGraphBackend(nullptr, unresolvedRequest);
            SegmentLifecycle::prepareFunctionalReplayHandoff(seg.exec, seg.def.startSlot, seg.def.endSlot);
            DSP_DIAG(COMPILE,
                     "phaseCompile: seg[%d-%d] has zero device-work slots under GEM_PORTABLE_REPLAY; "
                     "handing off to FunctionalReplay (EMULATED_REPLAY)",
                     seg.def.startSlot, seg.def.endSlot);
            continue;
          }
        }

        const LongType sealShapeKey =
            computeSegmentShapeKey(seg, externalInputs, numExternalInputs);
        const auto lowering = GraphBackendResolver::lowerSegment(
            unresolvedRequest, unresolvedCandidates, /*preferred=*/nullptr,
            seg, slots_, seg.def.startSlot, seg.def.endSlot, externalInputs,
            numExternalInputs, outputSlots_, totalOutputSlots_, sealShapeKey,
            numSlots_, requestedOutputSlotIndices_, numRequestedOutputs_);
        if (lowering.succeeded()) {
          seg.setResolvedGraphBackend(lowering.backend, unresolvedRequest);
          seg.compilationAudit = lowering.attempts.back().audit;
          lastCompilationAudit_ = seg.compilationAudit;
          // The artifact bakes this key's extents and shape-control values (a slice's runtime begin). Recording it as
          // the compiled key is what lets executeSegmentWithSpecificBackend's hasDrifted() see a later call whose key
          // differs: left at 0 the segment counts as never compiled, so a sealed replay handle ran with another
          // call's baked values (DspExtInputDecoderPatternTest#testFrozenMultiPlanMutableScalarSliceRefresh).
          seg.def.shapeKeyState.markCompiled(sealShapeKey);
          DSP_DIAG(COMPILE,
                   "phaseCompile: seg[%d-%d] lowered at seal by %s "
                   "(precompile was deferred past the first execution)",
                   seg.def.startSlot, seg.def.endSlot,
                   lowering.backend->name());
          continue;
        }
        // Preserve the concrete audit trail for the fail-closed error
        // contract so a genuine lowering defect is actionable.
        if (!lowering.attempts.empty()) {
          seg.compilationAudit = lowering.attempts.back().audit;
          lastCompilationAudit_ = seg.compilationAudit;
        }
        if (lowering.prerequisiteBlocked() && modeContract.usesGraphCapture &&
            !unresolvedRequest.explicitSegmentOverride) {
          // A backend admitted the range but its compile prerequisites are
          // not ready yet (e.g. a JIT backend that needs one executed pass
          // to seed its shape caches). In a capture mode the integrated
          // recorder can execute this range natively, so — exactly like the
          // admitted-empty branch above — this is normally a DEVICE_REPLAY
          // range, not a lowering defect. But unlike the admitted-empty
          // branch, buildSegments()'s recorder-topology post-pass did NOT
          // pre-split this range: that pass only fires when no compiler
          // admits the range at all, and admission succeeded here — it is
          // lowering that failed, only discovered at seal time. If this
          // range still holds a slot the raw recorder cannot capture,
          // publishing it to DEVICE_REPLAY would bake that slot's host
          // setup into the graph; postReplayFixupRange() would only re-run
          // its live body AFTER the launch, so every in-graph consumer
          // reads a stale value (the DspFrozenConstantInvariantTest
          // failure this closes). Segment indices, resolved-backend state
          // and output-slot bookkeeping are already load-bearing by seal
          // time, so resegmenting here (as buildSegments() can before
          // placement) is not safe — fail closed instead of silently
          // capturing a stale value.
          const std::vector<bool> prereqBlockedDynTainted =
              dsp::computeDynamicOutputSizeTaintedSlots(slots_, numSlots_, totalOutputSlots_);
          int uncapturableSlot = -1;
          if (segmentHoldsRecorderUncapturableSlot(slots_, prereqBlockedDynTainted,
                                                    seg.def.startSlot, seg.def.endSlot,
                                                    &uncapturableSlot)) {
            DSP_THROW(BACKEND,
                      "compileAndSealSegments: seg[%d-%d] admitted by %s but "
                      "prerequisite-blocked (%s); slot %d (%s) is not "
                      "recorder-capturable, so DEVICE_REPLAY would capture "
                      "its host setup and replay a stale value — no silent "
                      "fallback",
                      seg.def.startSlot, seg.def.endSlot,
                      lowering.prerequisiteBlockedBackend->name(),
                      lowering.prerequisiteFailureReason.c_str(),
                      uncapturableSlot, slots_[uncapturableSlot].ident.opName.c_str());
          }
          DSP_DIAG(COMPILE,
                   "phaseCompile: seg[%d-%d] prerequisite-blocked by %s (%s); "
                   "publishing DEVICE_REPLAY before compilation seal",
                   seg.def.startSlot, seg.def.endSlot,
                   lowering.prerequisiteBlockedBackend->name(),
                   lowering.prerequisiteFailureReason.c_str());
          seg.def.selectedBackend = SelectedBackend::DEVICE_REPLAY;
          seg.setResolvedGraphBackend(nullptr, unresolvedRequest);
          continue;
        }


        unresolvedSegments++;
        DSP_DIAG(COMPILE,
                 "phaseCompile: unresolved compiler segment [%d-%d] "
                 "outcome=%s compilationFailed=%d noFusibleOps=%d",
                 seg.def.startSlot, seg.def.endSlot,
                 segmentExecOutcomeName(seg.exec.outcome),
                 seg.exec.compilationFailed ? 1 : 0,
                 seg.exec.noFusibleOps ? 1 : 0);

        // Preserve the fail-closed seal, but include the concrete segment
        // topology and currently admissible backend candidates in the error
        // contract. This makes a device-side lowering defect actionable without
        // allowing an unresolved compiler segment to reach replay.
        if (firstUnresolved) {
          unresolvedDetail << " [";
          firstUnresolved = false;
        } else {
          unresolvedDetail << "; ";
        }
        unresolvedDetail << seg.def.startSlot << "-" << seg.def.endSlot << " ops=";
        for (int slot = seg.def.startSlot; slot <= seg.def.endSlot; ++slot) {
          if (slot != seg.def.startSlot) unresolvedDetail << ",";
          unresolvedDetail << slots_[slot].ident.opName;
        }
        // ADR-0167: a segment governed by a rule that excludes `native` is never rerouted to a replay
        // tier (its request is explicitSegmentOverride), so it lands here; name the rule.
        const std::string unresolvedPinRule = sd::graph::graphLaneRoutingSegmentPinRule(
            slots_[seg.def.startSlot],
            sd::graph::representativeOutputDtype(slots_[seg.def.startSlot], outputSlots_, totalOutputSlots_));
        if (!unresolvedPinRule.empty()) {
          unresolvedDetail << " pinnedBy=nd4j.dsp.opBackendPriority rule '" << unresolvedPinRule << "'";
        }
        std::vector<GraphBackend*> admitted;
        if (anyAdmitted) {
          graphBackendAdmitsSegment(seg.def, unresolvedRequest, unresolvedCandidates, slots_, &admitted);
        }
        unresolvedDetail << " admitted=";
        if (admitted.empty()) {
          unresolvedDetail << "none";
          if (unresolvedCandidates.empty()) {
            unresolvedDetail << " ("
                             << describeEmptyGraphBackendChain(unresolvedRequest, getGraphBackendCandidates(),
                                                               seg.def.backendOverride)
                             << ")";
          }
          // No candidate admitted the range: name each candidate's own per-slot rejection, so the
          // seal error says why the lowering was never attempted, not only that it was not.
          for (GraphBackend* candidate : unresolvedCandidates) {
            if (candidate == nullptr) continue;
            for (int slot = seg.def.startSlot; slot <= seg.def.endSlot; ++slot) {
              const std::string reason = candidate->slotRejection(unresolvedRequest, slots_, slot);
              if (reason.empty()) continue;
              unresolvedDetail << " rejected-by=" << candidate->name() << "(" << slots_[slot].ident.opName << "@"
                               << slot << ": " << reason << ")";
            }
          }
        } else {
          for (size_t i = 0; i < admitted.size(); ++i) {
            if (i != 0) unresolvedDetail << ",";
            unresolvedDetail << admitted[i]->name();
          }
        }
        unresolvedDetail << " outcome=" << segmentExecOutcomeName(seg.exec.outcome);
        // Each admitted backend's own decline reason, so the seal error names
        // why the lowering failed and not only that it did.
        for (const auto& attempt : lowering.attempts) {
          unresolvedDetail << " attempt=" << (attempt.backend != nullptr ? attempt.backend->name() : "null");
          if (!attempt.prerequisitesReady) {
            unresolvedDetail << "(prerequisites: " << attempt.prerequisiteFailureReason << ")";
            continue;
          }
          bool anyReason = false;
          for (const auto& entry : attempt.audit) {
            if (entry.wasCompiled || entry.reason.empty()) continue;
            unresolvedDetail << (anyReason ? ", " : "(") << entry.opName << "@" << entry.slotIndex << ": "
                             << entry.reason;
            anyReason = true;
          }
          unresolvedDetail << (anyReason ? ")" : "(declined without an audit reason)");
        }
      }
    }
    if (unresolvedSegments > 0) {
      if (!firstUnresolved) unresolvedDetail << "]";
      const std::string message =
          "compiler-required phase cannot seal with " +
          std::to_string(unresolvedSegments) +
          " unresolved GRAPH_BACKEND segment(s)" + unresolvedDetail.str();
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(message.c_str());
      REQUIRE_TRUE(false, 0, "%s", message.c_str());
    }
  }

  planLifecycle_.sealCompilation();
  DSP_DIAG(COMPILE, "phaseCompile: END (compilationDone=true sealed=1)");
}

void NativeDynamicShapePlan::recordMidExecutionCompile(int startSlot, int endSlot, const char* reason) {
  const int64_t count = midExecutionCompileCount_.fetch_add(1, std::memory_order_relaxed) + 1;
  DSP_DIAG(COMPILE,
           "COMPILE_VIOLATION seg[%d-%d]: %s "
           "(totalMidExecCompiles=%lld, executionCount=%d)",
           startSlot, endSlot, reason ? reason : "(no reason)",
           (long long)count, executeCount_);
}

Status NativeDynamicShapePlan::precompilePlan(NDArray** externalInputs, int numExternalInputs,
                                              void* stream) {
  struct ExplicitPrecompileGuard {
    bool prev;
    ExplicitPrecompileGuard() : prev(tl_inExplicitPrecompilePlan) { tl_inExplicitPrecompilePlan = true; }
    ~ExplicitPrecompileGuard() { tl_inExplicitPrecompilePlan = prev; }
  } explicitPrecompileGuard;
  // precompilePlan can execute identity/control-flow/in-place paths before
  // execute() has populated the persistent external-wrapper snapshot. Publish
  // the current borrowed wrappers first so warmup never enrolls caller arrays
  // in planOwnedArrays_.
  // recordExternalInputs() is the canonical recorder: it does everything the
  // old inline copy here did (lastExternalInputsCopy_/lastExternalInputs_/
  // lastNumExternalInputs_), plus rebindExternalInputAliases() and populating
  // lastExternalInputRecords_ (the ExternalInputRecord staging/device-write
  // machinery), so warmup/identity/control-flow paths get the same recorded
  // state execute() relies on instead of a partial hand-rolled duplicate.
  recordExternalInputs(externalInputs, numExternalInputs);

  DSP_DIAG(COMPILE,
           "precompilePlan: BEGIN segments=%d extInputs=%d frozen=%d executeCount=%d sealed=%d",
           (int)segments_.size(), numExternalInputs,
           planLifecycle_.isShapesFrozen() ? 1 : 0, executeCount_, planLifecycle_.compilationDone ? 1 : 0);

  if (planLifecycle_.compilationDone) {
    // Already sealed — the caller's contract is that precompilePlan resets the
    // mid-execution compile counter so the next measurement window starts at 0.
    resetMidExecutionCompileCount();
    DSP_DIAG(COMPILE,
             "precompilePlan: already sealed (compilationDone=1) — counter reset");
    return Status::OK;
  }

  // Populate external input ranks before phaseFreeze() — needed by FusionPass pass 5
  if (externalInputRanks_.empty() && numExternalInputs > 0) {
    externalInputRanks_.resize(numExternalInputs, -1);
    for (int i = 0; i < numExternalInputs; i++) {
      if (externalInputs[i] != nullptr)
        externalInputRanks_[i] = externalInputs[i]->rankOf();
    }
  }

  // Prepare internal producer shapes before admission, including AUTO and plans
  // frozen by the caller before their first execution. Backend policy alone is
  // insufficient: provisional segmentation also needs the shared shape pass.
  const ModeContract precompileModeContract = ModeContract::forMode(graphExecutionMode_);
  const GraphBackendPlanningPolicy precompileBackendPolicy =
      getResolvedGraphBackendPlanningPolicy();
  bool precompileHasDeferredShapeOps = false;
  for (int i = 0; i < numSlots_; ++i) {
    if (slots_[i].isListOp() ||
        (slots_[i].hasOpTrait(ops::OP_TRAIT_STATEFUL) &&
         slots_[i].hasOpTrait(ops::OP_TRAIT_NATIVE_HOST_LOOP)) ||
        slots_[i].hasValueDependentShape() ||
        slots_[i].hasDynamicOutputSize()) {
      precompileHasDeferredShapeOps = true;
      break;
    }
  }
  const bool requiresSuccessfulPrecompileShapePass =
      (precompileModeContract.requiresSuccessfulShapePrePass ||
       precompileBackendPolicy.requiresSuccessfulShapePrePass) &&
      !hasControlFlow_ && !precompileHasDeferredShapeOps;
  if (!shapePrePassDone_ &&
      (planLifecycle_.isSlotBySlot() || precompileModeContract.requiresShapePrePass ||
       precompileBackendPolicy.requiresShapePrePass || segmentsAdmittedWithoutSources_)) {
    // The same preparation execute() runs: a precompiled plan is placed by
    // capacity before it is compiled, and its payloads (where the backend
    // preallocates them) land on the placed devices.
    const Status prepared = prepareShapesAndPlacement(externalInputs, numExternalInputs, stream,
                                                      requiresSuccessfulPrecompileShapePass, "precompilePlan");
    if (prepared != Status::OK) return prepared;
  }

  // Resolve while preparation is current. phaseFreeze() may reset the pre-pass
  // bookkeeping for its later functional warmup, and may skip rebuilding a
  // single segment; neither may consume or postpone provisional admission.
  // ADR-0167: a routing-policy pin no listed backend can honor fails here, at admission (see execute()).
  try {
    resolveProvisionalAdmissionIfNeeded();
  } catch (const sd::graph::GraphLanePolicyViolation& violation) {
    recordPlanFailureIfMissing(Status::KERNEL_FAILURE, violation.what());
    return Status::KERNEL_FAILURE;
  }

  if (planLifecycle_.isSlotBySlot()) {
    DSP_DIAG(COMPILE, "precompilePlan: auto-freezing plan (phaseFreeze)");
    auto freezeStatus = phaseFreeze();
    if (freezeStatus != Status::OK) {
      DSP_DIAG(COMPILE, "precompilePlan: phaseFreeze FAILED status=%s (%d)",
               dsp::dspStatusName(freezeStatus), static_cast<int>(freezeStatus));
      return freezeStatus;
    }
  }

  if (executeCount_ < 1) {
    DSP_DIAG(COMPILE, "precompilePlan: running phaseWarmup to populate shape caches");
    auto warmupStatus = phaseWarmup(externalInputs, numExternalInputs, stream, nullptr);
    if (warmupStatus != Status::OK) {
      DSP_DIAG(COMPILE, "precompilePlan: phaseWarmup FAILED status=%s (%d)",
               dsp::dspStatusName(warmupStatus), static_cast<int>(warmupStatus));
      return warmupStatus;
    }
    incrementExecuteCount("warmup_done");  // phaseCompile's guard passes once counted.
  }

  phaseCompile(externalInputs, numExternalInputs);
  if (!planLifecycle_.compilationDone) {
    DSP_DIAG(COMPILE,
             "precompilePlan: phaseCompile did not reach sealed state "
             "(segments=%d executeCount=%d)",
             (int)segments_.size(), executeCount_);
    recordPlanFailureIfMissing(
        Status::KERNEL_FAILURE,
        "precompilePlan failed: phaseCompile did not seal every segment "
        "[segments=" + std::to_string(segments_.size()) +
        ", executionCount=" + std::to_string(executeCount_) + "]");
    return Status::KERNEL_FAILURE;
  }

  // Reset the violation counter so callers get a clean baseline for the
  // measured window that follows precompile. Any mid-execution compile from
  // here on will increment it and fire a loud [COMPILE_VIOLATION] log.
  resetMidExecutionCompileCount();

  DSP_DIAG(COMPILE,
           "precompilePlan: END (sealed=1 segments=%d midExecCompiles=0 reset)",
           (int)segments_.size());
  return Status::OK;
}

void NativeDynamicShapePlan::prepareFirstExecutionColoring() {
  // Color the first slot-by-slot pass on device backends with an ordered
  // execution stream (CUDA/Vulkan) AND on synchronous CPU host execution
  // (where steps execute sequentially in topological order and
  // DspBufferColorMap's host-aware warmup helpers reuse primary buffers,
  // avoiding gigabytes of cold page faults during first-pass prefill).
  if (executeCount_ != 0 ||
      (!planLifecycle_.isSlotBySlot() && !planLifecycle_.isShapesFrozen()) ||
      tl_graphExecutionActive || dspGetReplayActive() || hasControlFlow_ ||
      colorMap_.isComputed()) return;
  if (slotLiveness_ == nullptr) {
    // Java's serialized-plan path predates SlotLivenessData. Reconstruct from
    // the loaded wiring rather than changing the on-disk format or trusting
    // release schedules that may not encode all requested-output lifetimes.
    auto* liveness = new SlotLivenessData();
    livenessFromWiring(*liveness, slots_, numSlots_, totalOutputSlots_,
                       requestedOutputSlotIndices_, numRequestedOutputs_);
    slotLiveness_ = liveness;
  }
  // Exclude tiny shape-only derivation chains (shape_of -> gather -> stack)
  // from first-pass warmup coloring so their dedicated buffers remain intact
  // for detectFrozenConstants() instead of hitting FREEZE_SKIP_TRANSIENT_STORAGE.
  std::vector<bool> shapeDerivedConstantSlots(static_cast<size_t>(std::max(0, totalOutputSlots_)), false);
  if (slots_ != nullptr && numSlots_ > 0 && totalOutputSlots_ > 0) {
    std::vector<bool> pureConstantSlots(static_cast<size_t>(totalOutputSlots_), false);
    const std::vector<bool> dynOutputSizeTainted =
        dsp::computeDynamicOutputSizeTaintedSlots(slots_, numSlots_, totalOutputSlots_);
    for (int s = 0; s < numSlots_; ++s) {
      const auto& sl = slots_[s];
      if (sl.flags.isDynamicShape || dynOutputSizeTainted[static_cast<size_t>(s)]) continue;
      const auto* descriptor = sl.ident.op != nullptr ? sl.ident.op->getOpDescriptor() : nullptr;
      if (descriptor != nullptr &&
          (sl.hasOpTrait(sd::ops::OP_TRAIT_STATEFUL) ||
           descriptor->mayWriteAnyInput(sl.wiring.numInputs, sl.args.iArgs, sl.args.numIArgs))) {
        continue;
      }
      bool isPureConst = false;
      bool isDerived = false;
      if (sl.isValueIndependentShapeOutput()) {
        isPureConst = true;
        isDerived = true;
      } else if (sl.wiring.numInputs > 0) {
        bool hasShapeInput = false;
        bool allConstOrShape = true;
        for (int i = 0; i < sl.wiring.numInputs; ++i) {
          const int srcIdx = sl.wiring.inputSourceIndices[i];
          if (srcIdx < 0) {
            const int extIdx = -(srcIdx + 1);
            if (externalInputIsVariable_.empty() ||
                (extIdx < static_cast<int>(externalInputIsVariable_.size()) &&
                 externalInputIsVariable_[static_cast<size_t>(extIdx)]) ||
                (extIdx < static_cast<int>(externalInputWrittenInPlace_.size()) &&
                 externalInputWrittenInPlace_[static_cast<size_t>(extIdx)])) {
              allConstOrShape = false;
              break;
            }
          } else if (srcIdx < totalOutputSlots_ &&
                     pureConstantSlots[static_cast<size_t>(srcIdx)]) {
            if (shapeDerivedConstantSlots[static_cast<size_t>(srcIdx)]) hasShapeInput = true;
          } else {
            allConstOrShape = false;
            break;
          }
        }
        isPureConst = allConstOrShape;
        isDerived = hasShapeInput && allConstOrShape;
      }
      if (isPureConst || isDerived) {
        for (int o = 0; o < sl.wiring.numOutputs; ++o) {
          const int si = sl.wiring.outputSlotIndices[o];
          if (si >= 0 && si < totalOutputSlots_) {
            if (isPureConst) pureConstantSlots[static_cast<size_t>(si)] = true;
            if (isDerived) shapeDerivedConstantSlots[static_cast<size_t>(si)] = true;
          }
        }
      }
    }
    for (int s = numSlots_ - 1; s >= 0; --s) {
      const auto& sl = slots_[s];
      bool anyOutShape = false;
      for (int o = 0; o < sl.wiring.numOutputs; ++o) {
        const int si = sl.wiring.outputSlotIndices[o];
        if (si >= 0 && si < totalOutputSlots_ && shapeDerivedConstantSlots[static_cast<size_t>(si)]) {
          anyOutShape = true;
          break;
        }
      }
      if (!anyOutShape || sl.isValueIndependentShapeOutput()) continue;
      for (int i = 0; i < sl.wiring.numInputs; ++i) {
        const int srcIdx = sl.wiring.inputSourceIndices[i];
        if (srcIdx >= 0 && srcIdx < totalOutputSlots_ && pureConstantSlots[static_cast<size_t>(srcIdx)]) {
          shapeDerivedConstantSlots[static_cast<size_t>(srcIdx)] = true;
        }
      }
    }
    // Disable in-place fusion on shape-derived constant slots (e.g. negative-index
    // multiply -> add feeding gather/concat) so each tiny intermediate keeps its
    // own dedicated DataBuffer instead of overwriting its predecessor and hitting
    // FREEZE_SKIP_TRANSIENT_STORAGE in detectFrozenConstants().
    for (int s = 0; s < numSlots_; ++s) {
      auto& sl = slots_[s];
      const int inPlaceSrc = sl.inPlaceSourceSlot();
      if (inPlaceSrc >= 0 && inPlaceSrc < totalOutputSlots_ &&
          shapeDerivedConstantSlots[static_cast<size_t>(inPlaceSrc)]) {
        sl.disableInPlaceFusion();
      }
    }
  }

  // Admit the final output slot of a fused elementwise chain into first-pass
  // warmup coloring. During warmup, the chain head executes fusedElementwiseChain()
  // into lastOutputSlotIdx (a full dense C-order non-aliasing write) while all
  // tail steps skip via FUSED_TAIL_SKIP. If a chain is defused at runtime, an
  // in-place tail runs through the in-place path without touching reuseWarmup/
  // recordWarmup, so marking lastOutputSlotIdx eligible remains safe either way.
  std::vector<int> fusedChainHeadOfLastStep(numSlots_, -1);
  std::vector<bool> fusedChainColorableMember(numSlots_, false);
  for (int step = 0; step < numSlots_; ++step) {
    const auto& head = slots_[step];
    if (!head.fusedChain.isFusedChainHead || head.fusedChain.fusedChainLength < 2 ||
        head.fusedChain.fusedChainLength > MAX_FUSED_CHAIN ||
        head.hasValueDependentShape() || head.flags.ltEpilogueType != 0) {
      continue;
    }
    const int lastStep = head.fusedChain.fusedChainSlots[head.fusedChain.fusedChainLength - 1];
    if (lastStep < 0 || lastStep >= numSlots_ || lastStep == step) continue;
    const auto& lastSlot = slots_[lastStep];
    if (!lastSlot.fusedChain.isFusedChainTail || lastSlot.wiring.numOutputs != 1 ||
        !lastSlot.isFullyWriting() || lastSlot.needsPrezero() || lastSlot.isIdentityOp() ||
        lastSlot.hasValueDependentShape() || lastSlot.flags.ltEpilogueType != 0) {
      continue;
    }
    bool sameDevice = true;
    for (int ci = 0; ci < head.fusedChain.fusedChainLength; ++ci) {
      const int memberStep = head.fusedChain.fusedChainSlots[ci];
      if (memberStep < 0 || memberStep >= numSlots_ ||
          slots_[memberStep].targetDeviceId != head.targetDeviceId) {
        sameDevice = false;
        break;
      }
    }
    if (sameDevice) {
      fusedChainHeadOfLastStep[lastStep] = step;
      for (int ci = 0; ci < head.fusedChain.fusedChainLength - 1; ++ci) {
        const int memberStep = head.fusedChain.fusedChainSlots[ci];
        const auto& memberSlot = slots_[memberStep];
        if (memberSlot.wiring.numOutputs == 1 && memberSlot.isFullyWriting() &&
            !memberSlot.needsPrezero() && !memberSlot.isIdentityOp() &&
            !memberSlot.hasValueDependentShape() && memberSlot.flags.ltEpilogueType == 0) {
          fusedChainColorableMember[memberStep] = true;
        }
      }
    }
  }

  std::vector<bool> eligible(totalOutputSlots_, false);
  int eligibleWriters = 0, alreadyAllocated = 0, maxSized = 0;
  const bool skipSeededPureColoring = isPlanPureConstantSeeded(this);
  for (int step = 0; step < numSlots_; ++step) {
    if (skipSeededPureColoring && isPlanSeededPureConstantSlot(this, step)) continue;
    const auto& slot = slots_[step];
    // Narrowing: view-capable producers (reshape/transpose/squeeze/expand_dims)
    // seed their outputs for first-pass coloring. A zero-copy view of the input
    // never enters the color system (recordWarmup rejects views), and a frozen
    // republish abandons the dedicated storage it would have colored, pointing
    // instead at the still-protected input buffer. Identity keeps its output
    // exclusion (it republishes the input wrapper itself); slice-class views
    // stay dedicated (runtime offset selection).
    const bool viewCapableProducer =
        slot.isViewCapableOp() && !slot.hasOpTrait(sd::ops::OP_TRAIT_SLICE);
    const bool isFusedChainFinalTail = (fusedChainHeadOfLastStep[step] >= 0);
    const bool isFusedChainMember = fusedChainColorableMember[step];
    // isDynamicShape does not exclude a writer: a colored slot whose shape changes
    // on a later execution takes fresh dedicated storage in the shape-reassign
    // path (executeSlot step 3), and a master still lent to borrowers is kept
    // alive there (isSlotArrayShared compares DataBuffers). Steps replay runs
    // outside a native-only graph are colorable too; warmupAncestors keeps them
    // from borrowing.
    if (!slot.isFullyWriting() || slot.needsPrezero() || slot.isIdentityOp() ||
        (!isFusedChainFinalTail && !isFusedChainMember && slot.isInPlaceFused()) ||
        (!viewCapableProducer && slot.hasValueDependentShape()) ||
        (!isFusedChainMember && slot.fusedChain.isFusedChainHead) ||
        (!isFusedChainFinalTail && !isFusedChainMember && slot.fusedChain.isFusedChainTail) ||
        slot.flags.ltEpilogueType != 0) {
      DSP_DIAG(MEMORY, "WARMUP_COLOR_WRITER_REJECT: step=%d op=%s partialWrite=%d prezero=%d identity=%d "
               "inPlace=%d valueDependentShape=%d fusedHead=%d fusedTail=%d ltEpilogue=%d",
               step, slot.ident.opName.c_str(), slot.isFullyWriting() ? 0 : 1, slot.needsPrezero() ? 1 : 0,
               slot.isIdentityOp() ? 1 : 0, slot.isInPlaceFused() ? 1 : 0,
               (!viewCapableProducer && slot.hasValueDependentShape()) ? 1 : 0,
               slot.fusedChain.isFusedChainHead ? 1 : 0,
               slot.fusedChain.isFusedChainTail ? 1 : 0, static_cast<int>(slot.flags.ltEpilogueType));
      continue;
    }
    ++eligibleWriters;
    for (int o = 0; o < slot.wiring.numOutputs; ++o) {
      int si = slot.wiring.outputSlotIndices[o];
      if (si >= 0 && si < totalOutputSlots_) {
        if (outputSlots_[si] != nullptr) ++alreadyAllocated;
        if (outputSlotMaxSizes_.count(si) != 0) ++maxSized;
      }
      // Automatic shape inference publishes metadata-only NDArrays. They do
      // not own payload storage and the functional allocator replaces them;
      // their presence must not disable first-pass coloring.
      if (si < 0 || si >= totalOutputSlots_) continue;
      auto* existing = outputSlots_[si];
      bool noPayload = existing == nullptr;
      if (existing != nullptr && planOwnedArrays_.count(existing) != 0) {
        auto* db = existing->dataBuffer();
        noPayload = db == nullptr ||
                    (db->isValid() && !db->isClosed() &&
                     db->primary() == nullptr && db->special() == nullptr);
      }
      if (noPayload && outputSlotMaxSizes_.count(si) == 0 &&
          !shapeDerivedConstantSlots[static_cast<size_t>(si)] &&
          slotLiveness_->producerStep[si] == step &&
          (slotLiveness_->lastConsumerStep[si] >= step || slotLiveness_->lastConsumerStep[si] < 0)) {
        eligible[si] = true;
      } else if (outputSlots_[si] != nullptr && slot.isViewCapableOp()) {
        DSP_DIAG(MEMORY, "WARMUP_COLOR_SEED_REJECT: slot=%d op=%s noPayload=%d maxSized=%d "
                 "producerStep=%d expectProducer=%d lastConsumer=%d step=%d",
                 si, slot.ident.opName.c_str(), noPayload ? 1 : 0,
                 outputSlotMaxSizes_.count(si) != 0 ? 1 : 0,
                 slotLiveness_->producerStep[si], step,
                 slotLiveness_->lastConsumerStep[si], step);
      }
    }
  }
  DSP_DIAG(MEMORY, "WARMUP_COLOR_WRITERS: eligible=%d preallocated=%d maxSized=%d",
           eligibleWriters, alreadyAllocated, maxSized);
  const auto eligibleBeforeAliases = std::count(eligible.begin(), eligible.end(), true);
  // Storage readers: every step that may read a slot's storage, directly or
  // through a view, identity or in-place result that aliases it. reuseWarmup
  // lets a writer take the storage only when all of them are its graph
  // ancestors, so sibling readers (a norm feeding q/k/v) need no mutual order
  // and a view's source stays colorable. Storage that escapes the plan through
  // any alias (requested outputs, lifetimes past the last step) never does.
  std::vector<std::vector<int>> storageReaders(totalOutputSlots_);
  std::vector<int> aliasSource(totalOutputSlots_, -1);
  std::vector<bool> escapes(totalOutputSlots_, false);
  for (int step = 0; step < numSlots_; ++step) {
    for (int i = 0; i < slots_[step].wiring.numInputs; ++i) {
      int si = slots_[step].wiring.inputSourceIndices[i];
      if (si >= 0 && si < totalOutputSlots_) storageReaders[si].push_back(step);
    }
  }
  for (int si = 0; si < totalOutputSlots_; ++si) {
    const int last = slotLiveness_->lastConsumerStep[si];
    if (last >= numSlots_) escapes[si] = true;
    else if (last >= 0) storageReaders[si].push_back(last);
  }
  for (int i = 0; i < numRequestedOutputs_; ++i) {
    int si = requestedOutputSlotIndices_[i];
    if (si >= 0 && si < totalOutputSlots_) escapes[si] = true;
  }
  auto sortUnique = [](std::vector<int>& steps) {
    std::sort(steps.begin(), steps.end());
    steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
  };
  // Consumers follow producers in step order, so the reverse pass completes an
  // alias's reader list before charging it to the storage it aliases.
  for (int step = numSlots_ - 1; step >= 0; --step) {
    const auto& slot = slots_[step];
    if (!slot.aliasesInput() && !slot.isInPlaceFused()) continue;
    const auto& wiring = slot.wiring;
    for (int o = 0; o < wiring.numOutputs; ++o) {
      const int out = wiring.outputSlotIndices[o];
      if (out < 0 || out >= totalOutputSlots_) continue;
      sortUnique(storageReaders[out]);
      for (int i = 0; i < wiring.numInputs; ++i) {
        const int src = wiring.inputSourceIndices[i];
        if (src < 0 || src >= totalOutputSlots_ || src == out) continue;
        storageReaders[src].insert(storageReaders[src].end(), storageReaders[out].begin(),
                                   storageReaders[out].end());
        if (escapes[out]) escapes[src] = true;
      }
      int source = -1;
      if (slot.isInPlaceFused()) source = slot.inPlaceSourceSlot();
      else if (slot.isIdentityOp() && wiring.numInputs == wiring.numOutputs) source = wiring.inputSourceIndices[o];
      else if (wiring.numInputs > 0) source = wiring.inputSourceIndices[0];
      if (source >= 0 && source < totalOutputSlots_ && source != out) aliasSource[out] = source;
    }
  }
  for (auto& steps : storageReaders) sortUnique(steps);
  // Every zero-copy view is cut from input 0; a view's later inputs are
  // shape-control values read on the host and stay dedicated. Identity and
  // in-place results keep publishing their source wrapper, so both sides of
  // those aliases stay dedicated. A view's dedicated OUTPUT storage stays
  // colorable: a frozen republish abandons it for a view of the source, whose
  // readers were charged above.
  for (int step = 0; step < numSlots_; ++step) {
    const auto& slot = slots_[step];
    if (!slot.aliasesInput() && !slot.isInPlaceFused() && !slot.hasValueDependentShape()) continue;
    const bool fusedTailInPlaceOnly =
        slot.fusedChain.isFusedChainTail && slot.isInPlaceFused() &&
        !slot.aliasesInput() && !slot.hasValueDependentShape();
    if (fusedTailInPlaceOnly) {
      // A fused-chain tail only aliases its in-place source if the chain is
      // defused at runtime; its read-only secondary inputs stay colorable, and
      // both internal chain members and the final tail output keep full reader
      // propagation from the reverse pass above.
      const int inPlaceSrc = slot.inPlaceSourceSlot();
      const bool inPlaceSrcIsChainMember =
          inPlaceSrc >= 0 && inPlaceSrc < totalOutputSlots_ &&
          slotLiveness_->producerStep[inPlaceSrc] >= 0 &&
          slotLiveness_->producerStep[inPlaceSrc] < numSlots_ &&
          fusedChainColorableMember[slotLiveness_->producerStep[inPlaceSrc]];
      if (inPlaceSrc >= 0 && inPlaceSrc < totalOutputSlots_ && !inPlaceSrcIsChainMember) {
        eligible[inPlaceSrc] = false;
      }
      if (fusedChainHeadOfLastStep[step] < 0 && !fusedChainColorableMember[step]) {
        for (int o = 0; o < slot.wiring.numOutputs; ++o) {
          int si = slot.wiring.outputSlotIndices[o];
          if (si >= 0 && si < totalOutputSlots_) eligible[si] = false;
        }
      }
      continue;
    }
    const bool viewOnly = slot.isViewCapableOp() && !slot.isIdentityOp() && !slot.isInPlaceFused();
    for (int i = viewOnly ? 1 : 0; i < slot.wiring.numInputs; ++i) {
      int si = slot.wiring.inputSourceIndices[i];
      if (si >= 0 && si < totalOutputSlots_) eligible[si] = false;
    }
    if (!slot.isViewCapableOp() && fusedChainHeadOfLastStep[step] < 0 && !fusedChainColorableMember[step]) {
      for (int o = 0; o < slot.wiring.numOutputs; ++o) {
        int si = slot.wiring.outputSlotIndices[o];
        if (si >= 0 && si < totalOutputSlots_) eligible[si] = false;
      }
    }
  }
  const auto eligibleBeforeReaders = std::count(eligible.begin(), eligible.end(), true);
  int aliasCovered = 0;
  for (int si = 0; si < totalOutputSlots_; ++si) {
    if (!eligible[si]) continue;
    const int producer = slotLiveness_->producerStep[si];
    const int last = slotLiveness_->lastConsumerStep[si];
    const auto& readers = storageReaders[si];
    // An unconsumed, non-escaping output (e.g. gated_delta_rule_with_prefix's
    // prefixOut when prefix capture is disabled) has last < 0 and readers.empty();
    // once its producer precedes a later writer, its storage is dead and safe to reuse.
    const bool deadNonEscaping = !escapes[si] && last < 0 && readers.empty();
    if (escapes[si] || producer < 0 || producer >= numSlots_ || last >= numSlots_ ||
        (!deadNonEscaping && (last < 0 || readers.empty()))) {
      DSP_DIAG(MEMORY, "WARMUP_COLOR_READER_REJECT: slot=%d producer=%d last=%d readers=%zu escapes=%d",
               si, producer, last, readers.size(), escapes[si] ? 1 : 0);
      eligible[si] = false; continue;
    }
    for (int reader : readers) {
      if (slots_[reader].targetDeviceId != slots_[producer].targetDeviceId) { eligible[si] = false; break; }
    }
    if (eligible[si] && !readers.empty() && readers.back() > last) ++aliasCovered;
  }
  DSP_DIAG(MEMORY, "WARMUP_COLOR_ELIGIBILITY: slots=%d beforeAliases=%lld beforeReaders=%lld final=%lld "
           "aliasCovered=%d", totalOutputSlots_, static_cast<long long>(eligibleBeforeAliases),
           static_cast<long long>(eligibleBeforeReaders),
           static_cast<long long>(std::count(eligible.begin(), eligible.end(), true)), aliasCovered);
  warmupUnits_ = executionUnits();
  colorMap_.beginWarmup(*slotLiveness_, eligible, std::move(storageReaders), std::move(aliasSource));
}

// Storage reuse is ordered per execution unit: the steps one program reads and
// writes concurrently. Every step is its own unit except inside a capturable
// multi-step GRAPH_BACKEND segment (the segments compileAndSealSegments()
// lowers):
//   - once lowered, each run of steps its compilation audit reports compiled is
//     one unit and each step it runs natively is its own (adjacent compiled
//     ranges join, which only widens); a lowered segment without an audit is
//     one unit;
//   - before lowering, the backend lowerSegment() will select (the first one
//     resolveSegment admits) decides: one that partitions its ranges against
//     the live slot storage (GraphBackendPlanningPolicy::
//     partitionsRangesByLiveStorage) cuts any range the storage shared here
//     would make hazardous, so its steps stay separate units; any other backend
//     lowers the segment as one program, so the segment is one unit.
NativeDynamicShapePlan::ExecutionUnits NativeDynamicShapePlan::executionUnits() {
  ExecutionUnits units;
  units.start.resize(numSlots_);
  units.end.resize(numSlots_);
  for (int step = 0; step < numSlots_; ++step) units.start[step] = units.end[step] = step;
  struct ExecutionUnitsMemoGuard {
    bool active = false;
    ExecutionUnitsMemoGuard(const NativeSlot* slots, int numSlots, bool enable) : active(enable) {
      if (active) {
        beginBuildSegmentsAdmissionMemo(slots);
        kernelspec::beginBuildSegmentsConstSourceMemo(slots, numSlots);
      }
    }
    ~ExecutionUnitsMemoGuard() {
      if (active) {
        kernelspec::endBuildSegmentsConstSourceMemo();
        endBuildSegmentsAdmissionMemo();
      }
    }
  } memoGuard(slots_, numSlots_, segments_.size() > 1);
  auto join = [&](int first, int last) {
    first = std::max(first, 0);
    last = std::min(last, numSlots_ - 1);
    for (int step = first; step <= last; ++step) {
      units.start[step] = first;
      units.end[step] = last;
    }
  };
  for (auto& seg : segments_) {
    const int first = seg.def.startSlot;
    const int last = seg.def.endSlot;
    if (seg.def.selectedBackend != SelectedBackend::GRAPH_BACKEND || !seg.def.isCapturable ||
        seg.def.allFrozenConstants || last <= first) continue;
    if (seg.resolvedGraphBackend != nullptr || seg.compiledGraphBackendArtifact != nullptr) {
      if (seg.compilationAudit.empty()) {
        join(first, last);
        continue;
      }
      std::unordered_set<int> nativeSteps;
      for (const auto& entry : seg.compilationAudit) {
        if (entry.isNativeHandled && !entry.wasCompiled) nativeSteps.insert(entry.slotIndex);
      }
      int runStart = -1;
      for (int step = first; step <= last + 1; ++step) {
        const bool inProgram = step <= last && nativeSteps.count(step) == 0;
        if (inProgram && runStart < 0) runStart = step;
        if (!inProgram && runStart >= 0) {
          join(runStart, step - 1);
          runStart = -1;
        }
      }
      continue;
    }
    const GraphBackendRequest request = makeSegmentGraphBackendRequest(seg);
    GraphBackend* const firstAdmitted = GraphBackendResolver::resolveFirstAdmitted(
        request, segmentGraphBackendCandidates(seg), slots_, first, last, seg.resolvedGraphBackend);
    const bool partitioned =
        firstAdmitted != nullptr && firstAdmitted->planningPolicy(request).partitionsRangesByLiveStorage;
    DSP_DIAG(MEMORY, "COLOR_UNITS: seg[%d-%d] lowering backend=%s partitionsByLiveStorage=%d", first, last,
             firstAdmitted == nullptr ? "<none>" : firstAdmitted->name(), partitioned ? 1 : 0);
    if (!partitioned) join(first, last);
  }
  return units;
}

// Liveness widened to whole execution units: a slot is produced when its unit
// starts and stays live until the unit of its last consumer ends.
// Exception: a slot strictly internal to one non-materializing graph-backend
// unit (materializesAllFrameworkSlots == false, e.g. OpenVINO) and not in
// protectedSlots is never read or written by the compiled backend (only during
// sequential slot-by-slot warmup/fallback), so keeping its exact sequential
// [producer, last] lifetime lets buffer coloring reuse dead warmup storage.
template <typename Units>
static void widenLivenessToUnits(const Units& units,
                                 const std::vector<bool>& nonMaterializingStep,
                                 const std::unordered_set<int>& protectedSlots,
                                 SlotLivenessData& liveness) {
  const int numSteps = static_cast<int>(units.start.size());
  for (int si = 0; si < liveness.totalOutputSlots; ++si) {
    int& producer = liveness.producerStep[si];
    int& last = liveness.lastConsumerStep[si];
    if (producer >= 0 && producer < numSteps && last >= 0 && last < numSteps &&
        protectedSlots.count(si) == 0 &&
        static_cast<size_t>(producer) < nonMaterializingStep.size() &&
        nonMaterializingStep[static_cast<size_t>(producer)] &&
        units.start[producer] == units.start[last] &&
        units.end[producer] == units.end[last]) {
      continue;
    }
    if (producer >= 0 && producer < numSteps) producer = units.start[producer];
    if (last >= 0 && last < numSteps) last = units.end[last];
  }
}

std::vector<bool> NativeDynamicShapePlan::warmupAncestors(int stepIdx) const {
  // Earlier steps of the writer's own unit run in the writer's program; they
  // have not finished reading when it stores.
  if (static_cast<int>(warmupUnits_.start.size()) != numSlots_) {
    THROW_EXCEPTION(("warmupAncestors: the first-execution coloring units cover " +
                     std::to_string(warmupUnits_.start.size()) + " steps, the plan has " +
                     std::to_string(numSlots_)).c_str());
  }
  std::vector<bool> ancestors(numSlots_, false);
  // Replay runs a step outside a native-only graph before the launch, ahead of
  // every captured step, so no step is ordered before its store: it may hold a
  // color (its readers still precede any later borrower) but never borrow one.
  if (runsOutsideNativeOnlyGraph(slots_[stepIdx])) return ancestors;
  const int unitStart = warmupUnits_.start[stepIdx];
  const int limit = std::min(unitStart, stepIdx);
  if (limit <= 0) return ancestors;

  if (auto* tbl = dsp::tl_activeWarmupAncestors;
      tbl != nullptr && tbl->plan == this && tbl->numSlots == numSlots_ &&
      stepIdx >= 0 && stepIdx < numSlots_) {
    dsp::ensureWarmupAncestorsTableBuilt(*tbl);
    if (tbl->built) {
      const uint64_t* row = tbl->bits.data() + static_cast<size_t>(stepIdx) * static_cast<size_t>(tbl->wordsPerSlot);
      const int maxWord = (limit + 63) >> 6;
      for (int w = 0; w < maxWord; ++w) {
        uint64_t word = row[w];
        if (word == 0) continue;
        const int base = w << 6;
        if (base + 64 > limit) {
          const int rem = limit - base;
          word &= (1ULL << rem) - 1ULL;
        }
#if defined(__GNUC__) || defined(__clang__)
        while (word != 0) {
          ancestors[base + __builtin_ctzll(word)] = true;
          word &= word - 1;
        }
#else
        const int endBit = std::min(64, limit - base);
        for (int b = 0; b < endBit; ++b) {
          if ((word >> b) & 1ULL) ancestors[base + b] = true;
        }
#endif
      }
      return ancestors;
    }
  }

  std::vector<int> pending{stepIdx};
  while (!pending.empty()) {
    int step = pending.back();
    pending.pop_back();
    const auto& slot = slots_[step];
    for (int i = 0; i < slot.wiring.numInputs; ++i) {
      int si = slot.wiring.inputSourceIndices[i];
      if (si < 0 || si >= totalOutputSlots_) continue;
      int producer = slotLiveness_->producerStep[si];
      if (producer < 0 || producer >= stepIdx || ancestors[producer]) continue;
      ancestors[producer] = true;
      pending.push_back(producer);
    }
  }
  for (int step = warmupUnits_.start[stepIdx]; step < stepIdx; ++step) ancestors[step] = false;
  return ancestors;
}

// phaseSlotBySlot is now a thin wrapper around phaseReplay — the segment loop
// is shared. platformShouldUseGraph returns false for slot-by-slot modes, so
// phaseReplay routes all segments through executeSegmentSlotBySlot identically.
Status NativeDynamicShapePlan::phaseSlotBySlot(NDArray** externalInputs, int numExternalInputs,
                                               void* stream, PhaseExecutionStats* stats) {
  DSP_DIAG(EXECUTE, "phaseSlotBySlot: delegating to phaseReplay (unified segment loop)");
  prepareFirstExecutionColoring();
  return phaseReplay(externalInputs, numExternalInputs, stream, stats);
}

// Input admission is shared by metadata propagation and functional shape-cache
// misses. Neither frozen slot execution nor backend replay calls this method.
void NativeDynamicShapePlan::admitSlotInputs(int stepIdx, Context& context) {
  auto& slot = slots_[stepIdx];
  if (slot.ident.op == nullptr) return;  // Control-flow nodes have no declarable op.
  std::vector<DataType> types;
  types.reserve(context.fastpath_in().size());
  for (auto* input : context.fastpath_in()) {
    types.push_back(input == nullptr ? DataType::UNKNOWN : input->dataType());
  }
  auto& cache = slot.shapeCache;
  if (cache.inputsValidated && cache.validatedInputTypes == types) return;

  struct AdmissionOutputs {
    Context& context;
    std::vector<NDArray*> arrays;
    ~AdmissionOutputs() {
      if (!arrays.empty()) context.fastpath_out().clear();
      for (auto* array : arrays) delete array;
    }
  } outputs{context, {}};

  try {
    // Zero-input generators identify their fastpath through output metadata.
    // Bind the plan's declared descriptors just as eager execution does, without
    // allocating tensor payloads or drawing random values during admission.
    if (types.empty() && context.fastpath_out().empty()) {
      outputs.arrays.reserve(cache.staticOutputShapeInfos.size());
      for (auto& shapeInfo : cache.staticOutputShapeInfos) {
        auto* output = new NDArray(nullptr, shapeInfo.data(), LaunchContext::defaultContext(), false, 0);
        outputs.arrays.push_back(output);
        context.setOutputArray(static_cast<int>(outputs.arrays.size()) - 1, output);
      }
    }
    Status status = slot.ident.op->validateNonEmptyInput(context);
    if (status == Status::OK) status = slot.ident.op->validateArguments(context);
    if (status == Status::OK) status = slot.ident.op->validateDataTypes(context);
    if (status != Status::OK) {
      auto* error = LaunchContext::defaultContext()->errorReference();
      const char* rawDetail = error->errorMessage();
      const std::string detail = rawDetail == nullptr ? "" : rawDetail;
      const std::string message = detail.empty()
          ? "Op: [" + slot.ident.opName + "] input admission returned " + dsp::dspStatusName(status)
          : detail;
      THROW_EXCEPTION(message.c_str());
    }
  } catch (const std::exception& error) {
    cache.inputsValidated = false;
    for (auto& segment : segments_) {
      if (stepIdx >= segment.def.startSlot && stepIdx <= segment.def.endSlot) {
        SegmentLifecycle::markFailed(segment.exec, error.what(),
                                     segment.def.startSlot, segment.def.endSlot);
      }
    }
    recordPlanFailureIfMissing(Status::BAD_INPUT, error.what());
    DSP_DIAG_SLOT(VERIFY, stepIdx, "INPUT_ADMISSION_FAILED: op=%s reason=%s",
                  slot.ident.opName.c_str(), error.what());
    throw;
  }
  cache.validatedInputTypes = std::move(types);
  cache.inputsValidated = true;
  if (DSP_DIAG_ENABLED(VERIFY)) {
    std::string integers;
    for (int i = 0; i < slot.args.numIArgs; ++i) {
      if (i > 0) integers += ",";
      integers += std::to_string(slot.args.iArgs[i]);
    }
    DSP_DIAG_SLOT(VERIFY, stepIdx, "INPUT_ADMISSION_VALIDATED: op=%s inputs=%d iArgs=[%s]",
                  slot.ident.opName.c_str(), slot.wiring.numInputs, integers.c_str());
  }
}

// isSmallIntegralControlArray (DspAnalysisUtils.h) is deliberately integral/BOOL-only:
// it also backs the SameDiff shape-cache key and diagnostics tracing, which must agree
// with OpDescriptor::isSmallIntegralControl's documented contract. But
// OpDescriptor::isShapeValueControlInput additionally accepts a tiny REAL array at a
// DECLARED shape-value index (range's floating start/limit/delta) -- the consumer-side
// check at this phase's value-dependent-shape block already honors that. The producer
// side of bounded-control materialization below asks the same declaration through its
// consumers instead: `realControl` is true only for a producer whose outputs flow into a
// consumer's DECLARED shape-value input (directly or through other control producers;
// shapeValueControlFeeds below). Only then does a small REAL output/input count, with
// isShapeValueControlInput's length cap. An unconsumed tiny float op (an attention or a
// matmul over a few elements) is ordinary data, never a control: materializing it would
// run a numeric kernel in a shape pass, which a device lane may not offer eagerly.
static bool isSmallBoundedControlArray(NDArray* arr, bool realControl) {
  if (dsp::isSmallIntegralControlArray(arr)) return true;
  if (arr == nullptr || !realControl) return false;
  // 32: OpDescriptor.cpp's kShapeValueControlMaxLength (isShapeValueControlInput's cap).
  return DataTypeUtils::isR(arr->dataType()) && arr->lengthOf() > 0 && arr->lengthOf() <= 32;
}

// The output slots whose values some consumer's shape function reads: a consumer's
// declared shape-value input (OpDescriptor::declaresShapeValueInputs +
// usesInputValuesForShape, the declaration isShapeValueControlInput answers from), and,
// transitively, every input of a producer whose output is already one. Iterated to a
// fixpoint so a loop-carried edge (NextIteration) is covered too.
static std::vector<uint8_t> shapeValueControlFeeds(const NativeSlot* slots, int numSlots, int totalOutputSlots) {
  std::vector<uint8_t> feeds(static_cast<size_t>(std::max(0, totalOutputSlots)), 0);
  bool changed = true;
  while (changed) {
    changed = false;
    for (int s = numSlots - 1; s >= 0; --s) {
      const NativeSlot& consumer = slots[s];
      bool outputFeeds = false;
      for (int o = 0; o < consumer.wiring.numOutputs && !outputFeeds; o++) {
        const int out = consumer.wiring.outputSlotIndices[o];
        outputFeeds = out >= 0 && out < totalOutputSlots && feeds[static_cast<size_t>(out)] != 0;
      }
      const auto* descriptor = consumer.ident.op != nullptr ? consumer.ident.op->getOpDescriptor() : nullptr;
      const bool declares = descriptor != nullptr && descriptor->declaresShapeValueInputs();
      for (int i = 0; i < consumer.wiring.numInputs; i++) {
        const int src = consumer.wiring.inputSourceIndices[i];
        if (src < 0 || src >= totalOutputSlots || feeds[static_cast<size_t>(src)] != 0) continue;
        const bool declared =
            declares && descriptor->usesInputValuesForShape(i, consumer.wiring.numInputs, consumer.args.numIArgs,
                                                            consumer.args.bArgs, consumer.args.numBArgs);
        if (declared || outputFeeds) {
          feeds[static_cast<size_t>(src)] = 1;
          changed = true;
        }
      }
    }
  }
  return feeds;
}

// ─── Logical restage of a variable external into its bound replica ───────────
// See the declaration. A raw-byte transport (LayoutStorageAction::BUFFER_BYTES:
// bitcast, linear_copy) reads buffer-start bytes whose meaning is the storage
// itself, so a plan where such a program can read this external keeps the
// storage contract and fails closed. An output of another slot may be a view of
// the external (reshape, ...), so a raw-byte program fed by any slot output
// counts as a reader too.
const char* NativeDynamicShapePlan::restageExternalLogically(int extIdx, NDArray* staging, NDArray* ext,
                                                             int currentDevice) {
  const bool logicalMatch = staging != nullptr && ext != nullptr && staging->dataBuffer() != nullptr &&
      ext->dataBuffer() != nullptr && staging->dataBuffer()->isValid() && ext->dataBuffer()->isValid() &&
      staging->dataType() == ext->dataType() && shape::shapeEquals(staging->shapeInfo(), ext->shapeInfo());
  if (!logicalMatch) return "staging_storage_contract_changed";
  for (int s = 0; s < numSlots_; ++s) {
    const auto& slot = slots_[s];
    if (slot.wiring.inputSourceIndices == nullptr) continue;
    if (kernelspec::layoutStorageActionForRow(kernelspec::metaOpRow(slot)) !=
        kernelspec::LayoutStorageAction::BUFFER_BYTES) {
      continue;
    }
    for (int k = 0; k < slot.wiring.numInputs; ++k) {
      const int source = slot.wiring.inputSourceIndices[k];
      if (source >= 0 || -(source + 1) == extIdx) return "staging_storage_contract_changed_raw_byte_reader";
    }
  }
  if (ext->dataBuffer()->deviceId() != currentDevice) return "staging_storage_contract_changed_cross_device";
  try {
    staging->assign(ext);
  } catch (const std::exception&) {
    return "staging_logical_restage_failed";
  }
  staging->dataBuffer()->writeSpecial();

  // The host mirror: ops that read an input value on the host run between
  // replayed segments, and syncToPrimary skips D2H while replay is active. When
  // the caller's host copy is authoritative, place the same logical elements
  // through each array's own offset and strides (never a storage-length memcpy,
  // which would misplace bytes across the two storage contracts); readPrimary()
  // keeps the equally-current device copy valid.
  auto* srcData = ext->dataBuffer();
  auto* dstData = staging->dataBuffer();
  if (!ext->isEmpty() && srcData->isPrimaryActual() && srcData->primary() != nullptr) {
    dstData->allocatePrimary();
    auto* dstPrimary = static_cast<int8_t*>(dstData->primary());
    if (dstPrimary != nullptr) {
      const auto* srcPrimary = static_cast<const int8_t*>(srcData->primary());
      const LongType elementBytes = DataTypeUtils::sizeOfElement(ext->dataType());
      const int srcRank = ext->rankOf();
      const int dstRank = staging->rankOf();
      const LongType* srcShape = ext->shapeOf();
      const LongType* srcStrides = ext->stridesOf();
      const LongType* dstShape = staging->shapeOf();
      const LongType* dstStrides = staging->stridesOf();
      const LongType srcBase = ext->offset();
      const LongType dstBase = staging->offset();
      const LongType length = ext->lengthOf();
      LongType srcCoords[SD_MAX_RANK];
      LongType dstCoords[SD_MAX_RANK];
      for (LongType linearIndex = 0; linearIndex < length; ++linearIndex) {
        LongType srcOffset;
        LongType dstOffset;
        INDEX2COORDS(linearIndex, srcRank, srcShape, srcCoords);
        COORDS2INDEX(srcRank, srcStrides, srcCoords, srcOffset);
        INDEX2COORDS(linearIndex, dstRank, dstShape, dstCoords);
        COORDS2INDEX(dstRank, dstStrides, dstCoords, dstOffset);
        std::memcpy(dstPrimary + (dstBase + dstOffset) * elementBytes,
                    srcPrimary + (srcBase + srcOffset) * elementBytes, static_cast<size_t>(elementBytes));
      }
      dstData->readPrimary();
      DSP_DIAG(STREAM_SYNC, "STAGING_CONTROL_HOST_LOGICAL[%lld]: refreshed %lld logical elements dtype=%d",
               (long long)length, (long long)length, static_cast<int>(ext->dataType()));
    }
  }
  DSP_DIAG(MEMORY,
           "STAGING_LOGICAL_RESTAGE[%d]: storage contract changed (bytes %lld -> %lld, offset %lld -> %lld); "
           "staged %lld logical elements into the bound replica",
           extIdx, (long long)staging->dataBuffer()->getLenInBytes(), (long long)ext->dataBuffer()->getLenInBytes(),
           (long long)staging->offset(), (long long)ext->offset(), (long long)ext->lengthOf());
  return nullptr;
}

// ─── First-execution shape preparation and capacity placement ─────────────────
// The one preparation execute() and precompilePlan() both run before anything
// is compiled, captured or executed:
//   1. a metadata-only shape pre-pass on every backend -- shapes, never
//      payloads, so placement below sees the plan before anything is allocated;
//   2. capacity placement: slots that cannot fit move to a device that can and
//      the segments are rebuilt around the new placement (a pinned plan that
//      its devices cannot hold fails as OUT_OF_MEMORY);
//   3. when the plan records before any functional slot pass (forced Vulkan
//      capture: not SLOT_BY_SLOT here), an allocating pre-pass that gives every
//      placeholder its payload on the device it was finally placed on. A
//      SLOT_BY_SLOT first execution allocates through the functional
//      allocator, as CPU and CUDA always do: preallocating every inferred
//      output defeats last-use reclamation, including large views.
// Sets shapePrePassDone_. A failed pre-pass is fatal only when
// requiresSuccessfulShapePrePass; otherwise functional execution derives the
// shapes while executing kernels.
Status NativeDynamicShapePlan::prepareShapesAndPlacement(NDArray** externalInputs, int numExternalInputs,
                                                         void* stream, bool requiresSuccessfulShapePrePass,
                                                         const char* site) {
  if (executeCount_ == 0 && !isPlanPureConstantSeeded(this) &&
      graphExecutionMode_ != GraphExecutionMode::GEM_SLOT_BY_SLOT &&
      graphExecutionMode_ != GraphExecutionMode::GEM_SHAPE_INFERENCE_ONLY &&
      Environment::getInstance().dspFrozenConstantFolding()) {
    seedPlanPureConstantsFromStore(
        this, slots_, numSlots_, outputSlots_, totalOutputSlots_, slotOwnership_, contextPool_,
        dirtySlotGenerations_.empty() ? nullptr : dirtySlotGenerations_.data(), currentDirtyGeneration_,
        externalInputIsVariable_, externalInputWrittenInPlace_, externalInputs, numExternalInputs);
  }
  DSP_DIAG(SHAPE, "%s: running shape pre-pass before first execution (slots=%d extInputs=%d)", site, numSlots_,
           numExternalInputs);
  const Status prePassStatus =
      phaseShapeInferenceOnly(externalInputs, numExternalInputs, stream, /*metadataOnlyOutputs=*/true);
  if (prePassStatus != Status::OK) {
    DSP_DIAG(SHAPE, "%s: shape pre-pass failed status=%s (%d) required=%d", site, dsp::dspStatusName(prePassStatus),
             static_cast<int>(prePassStatus), requiresSuccessfulShapePrePass ? 1 : 0);
    if (requiresSuccessfulShapePrePass) return prePassStatus;
    // Functional execution can still derive shapes while executing kernels.
    shapePrePassDone_ = true;
    clearHandledShapePrePassError(site);
    return Status::OK;
  }
  shapePrePassDone_ = true;
  if (requiresSuccessfulShapePrePass && !shapePrePassComplete_) {
    DSP_DIAG(SHAPE, "%s: required preparation was incomplete", site);
    std::string prePassError = "required shape prepass did not resolve every live slot output";
    if (shapePrePassFirstIncompleteSlot_ >= 0) {
      prePassError += " at slot " + std::to_string(shapePrePassFirstIncompleteSlot_) + " (" +
                      slots_[shapePrePassFirstIncompleteSlot_].ident.opName + ")";
    }
    if (!shapePrePassIncompleteReason_.empty()) prePassError += ": " + shapePrePassIncompleteReason_;
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(prePassError.c_str());
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
    return Status::KERNEL_FAILURE;
  }
  DSP_DIAG(SHAPE, "%s: shape pre-pass completed (complete=%d)", site, shapePrePassComplete_ ? 1 : 0);
  clearHandledShapePrePassError(site);

  if (executeCount_ == 0 && !planLifecycle_.compilationDone && !planLifecycle_.isReplaying()) {
    std::string pinnedOutOfMemory;
    const bool moved = placeSlotsByCapacity(slots_, numSlots_, totalOutputSlots_, slotLiveness_,
                                            requestedOutputSlotIndices_, numRequestedOutputs_, externalInputs,
                                            numExternalInputs, explicitPlacement_, &pinnedOutOfMemory);
    if (!pinnedOutOfMemory.empty()) {
      DSP_DIAG(MULTI_DEVICE, "CAPACITY_PLACEMENT: %s", pinnedOutOfMemory.c_str());
      recordPlanFailureIfMissing(Status::OUT_OF_MEMORY, pinnedOutOfMemory);
      return Status::OUT_OF_MEMORY;
    }
    if (moved) {
      try {
        if (resegmentForFreeze(true, /*forceRebuild=*/true)) {
          applyPostResegmentRestoration(/*warmupAlreadyRanThisCall=*/false, "CAPACITY_PLACEMENT");
        }
      } catch (const sd::graph::GraphLanePolicyViolation& violation) {
        recordPlanFailureIfMissing(Status::KERNEL_FAILURE, violation.what());
        return Status::KERNEL_FAILURE;
      }
    }
  }

#if !defined(SD_CUDA) && !defined(SD_BACKEND_TYPE_CPU)
  // Only a plan that records before any functional slot pass (forced capture:
  // the plan is no longer SLOT_BY_SLOT here) needs the payloads now. A
  // SLOT_BY_SLOT first execution replaces every placeholder through the
  // functional allocator (step3-reuse-validate drops it, first-pass buffer
  // coloring gives the slot its storage), so payloads allocated here would only
  // be dropped and held until the post-plan flush -- a whole extra set of
  // activations at peak.
  if (!planLifecycle_.isSlotBySlot()) {
    // Re-running the pass republishes every placeholder with its payload: plan-
    // owned placeholders are replaced through the deferred-delete boundary.
    const Status payloadStatus =
        phaseShapeInferenceOnly(externalInputs, numExternalInputs, stream, /*metadataOnlyOutputs=*/false);
    if (payloadStatus != Status::OK || (requiresSuccessfulShapePrePass && !shapePrePassComplete_)) {
      DSP_DIAG(SHAPE, "%s: payload allocation after placement failed status=%s (%d) complete=%d", site,
               dsp::dspStatusName(payloadStatus), static_cast<int>(payloadStatus), shapePrePassComplete_ ? 1 : 0);
      if (requiresSuccessfulShapePrePass) {
        const Status failure = payloadStatus != Status::OK ? payloadStatus : Status::KERNEL_FAILURE;
        recordPlanFailureIfMissing(failure, "shape prepass payload allocation after capacity placement failed");
        return failure;
      }
    }
    clearHandledShapePrePassError(site);
  }
#endif
  return Status::OK;
}

// ─── Shape inference only phase ───────────────────────────────────────────────
// Propagates shapes through the graph without executing any op kernels.
// For each slot: gather inputs → calculateOutputShape → publish outputs → cache shapes.
// Skips: op execution, host/device sync, frozen detection, phase advancement,
// context pool management, view sharing, fused chain handling, KV scatter.

Status NativeDynamicShapePlan::phaseShapeInferenceOnly(
    NDArray** externalInputs, int numExternalInputs, void* stream,
    bool metadataOnlyOutputs) {
  DSP_DIAG(SHAPE,
           "phaseShapeInferenceOnly: BEGIN numSlots=%d extInputs=%d metadataOnly=%d",
           numSlots_, numExternalInputs, metadataOnlyOutputs ? 1 : 0);
  shapePrePassComplete_ = false;
  shapePrePassFirstIncompleteSlot_ = -1;
  shapePrePassIncompleteReason_.clear();

  // A prepass placeholder carries only a shape. Tiny integral outputs become
  // trustworthy shape controls only after their bounded producer executes below.
  // This provenance prevents downstream shape functions from reading fabricated
  // zero-filled placeholders while still allowing real shape-control subgraphs.
  std::vector<uint8_t> materializedControlOutputs(totalOutputSlots_, 0);
  // Lazy allocation: 100% of successful shape pre-passes record zero incomplete
  // slots, so avoid default-constructing/destroying numSlots_ (~1,700) std::strings.
  struct LazyReasons {
    int count;
    std::vector<std::string> items;
    explicit LazyReasons(int n) : count(n) {}
    std::string& operator[](int idx) {
      if (items.empty()) items.resize(static_cast<size_t>(count));
      return items[static_cast<size_t>(idx)];
    }
    bool emptyAt(int idx) const {
      return items.empty() || items[static_cast<size_t>(idx)].empty();
    }
    const char* cstrAt(int idx) const {
      return items.empty() ? "" : items[static_cast<size_t>(idx)].c_str();
    }
  };
  LazyReasons incompleteReasons(numSlots_);
  // Which outputs a consumer's shape function reads (isSmallBoundedControlArray's REAL gate).
  const std::vector<uint8_t> controlFeeds = shapeValueControlFeeds(slots_, numSlots_, totalOutputSlots_);

  // A backend whose resolved planning policy sizes data-dependent extents
  // (GraphBackendPlanningPolicy::supportsDataDependentExtents, ADR-0144)
  // resolves a data-dependent output when its segment launches, through the
  // DynamicOutputResizer. This pass can shape neither such a slot nor a slot
  // computed from one of its outputs. Under a required pre-pass those slots
  // are accounted as resolved at launch rather than leaving the pass
  // incomplete; a slot the pass cannot resolve for any other reason still
  // leaves it incomplete, with that reason.
  const GraphBackendPlanningPolicy prePassBackendPolicy = getResolvedGraphBackendPlanningPolicy();
  const bool launchResolvesDataDependentExtents =
      (ModeContract::forMode(graphExecutionMode_).requiresSuccessfulShapePrePass ||
       prePassBackendPolicy.requiresSuccessfulShapePrePass) &&
      prePassBackendPolicy.supportsDataDependentExtents;
  std::vector<uint8_t> resolvedAtLaunch(numSlots_, 0);
  std::vector<uint8_t> resolvedAtLaunchOutputs(totalOutputSlots_, 0);
  auto markResolvedAtLaunch = [&](int stepIdx, const char* why) {
    const NativeSlot& launchSlot = slots_[stepIdx];
    resolvedAtLaunch[stepIdx] = 1;
    for (int o = 0; o < launchSlot.wiring.numOutputs; o++) {
      const int outputSlot = launchSlot.wiring.outputSlotIndices[o];
      if (outputSlot >= 0 && outputSlot < totalOutputSlots_) resolvedAtLaunchOutputs[outputSlot] = 1;
    }
    DSP_DIAG(SHAPE, "SHAPE_INFER_ONLY: slot %d (%s) is resolved when its segment launches: %s",
             stepIdx, launchSlot.ident.opName.c_str(), why);
  };

  // Thread-local scratch vectors to avoid per-slot heap allocation.
  static thread_local std::vector<NDArray*> siInputs;
  static thread_local std::vector<const LongType*> siOutputShapes;
  const bool hasSeededPure = isPlanPureConstantSeeded(this);

  for (int stepIdx = 0; stepIdx < numSlots_; stepIdx++) {
    NativeSlot& slot = slots_[stepIdx];

    if (hasSeededPure) {
      bool seededDead = false;
      if (isPlanSeededPureConstantSlot(this, stepIdx, &seededDead)) {
        if (!seededDead) {
          for (int o = 0; o < slot.wiring.numOutputs; ++o) {
            const int si = slot.wiring.outputSlotIndices[o];
            if (si >= 0 && si < totalOutputSlots_ && outputSlots_[si] != nullptr) {
              materializedControlOutputs[si] = 1;
            }
          }
        }
        continue;
      }
    }

    // ── Step 1: Gather inputs ────────────────────────────────────────────
    siInputs.resize(slot.wiring.numInputs);
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      int srcIdx = slot.wiring.inputSourceIndices[i];
      if (srcIdx < 0) {
        int extIdx = -(srcIdx + 1);
        siInputs[i] = (extIdx >= 0 && extIdx < numExternalInputs)
                           ? externalInputs[extIdx] : nullptr;
      } else if (srcIdx >= 0 && srcIdx < totalOutputSlots_) {
        siInputs[i] = outputSlots_[srcIdx];
      } else {
        siInputs[i] = nullptr;
      }
    }

    // Validate inputs.  Three cases cause a skip:
    // 1. All inputs are null (op has no usable input at all).
    // 2. Any input sourced from an internal slot is null — that upstream slot
    //    was either data-dependent (skipped above) or itself downstream of one.
    //    Feeding a null input to calculateOutputShape would either crash (out-of-
    //    bounds on ShapeList) or produce a wrong shape.  Skip the whole slot so
    //    the null propagates cleanly to every consumer.
    // 3. Any input sourced from an external array is null — the caller did not
    //    provide the required input.  CRITICAL: phaseShapeInferenceOnly null-pads
    //    _fastpath_in to slot.wiring.numInputs so that block.width() reflects the
    //    full wired count.  If an EXTERNAL input[i] is null, _fastpath_in[i] is
    //    nullptr after padding.  An op's DECLARE_SHAPE_FN may then do:
    //      if (block.width() > i) INPUT_VARIABLE(i)->someMethod()
    //    which dereferences nullptr → NDArray::shapeInfo() with this=0x0 → SIGSEGV
    //    (si_addr=0x10 = offsetof(NDArray, _shapeInfoBuffer)).  Skip the slot when
    //    any external input is null to prevent reaching DECLARE_SHAPE_FN with a
    //    null fastpath entry.  Affected ops: reduce_mean_bp (INPUT_VARIABLE(2) →
    //    adjustAxis), gather (INPUT_VARIABLE(2)->e<LongType>(0)), and any op that
    //    checks block.width() > i before reading an optional tensor input.
    if (slot.wiring.numInputs > 0) {
      bool hasAnyInput = false;
      bool hasNullInternalInput = false;
      bool hasNullExternalInput = false;
      // Every null internal input is an output the backend sizes at launch.
      bool nullInternalInputsAwaitLaunch = true;
      for (int i = 0; i < slot.wiring.numInputs; i++) {
        if (siInputs[i] != nullptr) {
          hasAnyInput = true;
        } else {
          int srcIdx = slot.wiring.inputSourceIndices[i];
          if (srcIdx >= 0) {
            // A null from an internal slot source means an upstream data-dependent
            // (or otherwise un-inferrable) op was skipped — propagate the skip.
            hasNullInternalInput = true;
            if (srcIdx >= totalOutputSlots_ || resolvedAtLaunchOutputs[srcIdx] == 0) {
              nullInternalInputsAwaitLaunch = false;
            }
          } else {
            // A null from an external source means the caller did not provide this
            // input.  The null-padded _fastpath_in[i] would make INPUT_VARIABLE(i)
            // return nullptr, and any op that dereferences it crashes (see case 3).
            hasNullExternalInput = true;
          }
        }
      }
      if (launchResolvesDataDependentExtents && hasNullInternalInput && !hasNullExternalInput &&
          nullInternalInputsAwaitLaunch) {
        markResolvedAtLaunch(stepIdx, "it consumes an output whose extent the backend sizes at launch");
        continue;
      }
      if (!hasAnyInput) {
        incompleteReasons[stepIdx] = "all wired inputs are null";
        DSP_DIAG(SHAPE, "SHAPE_INFER_ONLY: slot %d (%s) has %d inputs but all are null — skipping",
                 stepIdx, slot.ident.opName.c_str(), slot.wiring.numInputs);
        continue;
      }
      if (hasNullInternalInput && slot.cf.controlFlowType != CF_MERGE) {
        incompleteReasons[stepIdx] = "an upstream internal output was not resolved";
        DSP_DIAG(SHAPE, "SHAPE_INFER_ONLY: slot %d (%s) has null internal input (upstream data-dep skipped) — skipping",
                 stepIdx, slot.ident.opName.c_str());
        continue;
      }
      if (hasNullExternalInput) {
        incompleteReasons[stepIdx] = "a required external input was not provided";
        DSP_DIAG(SHAPE, "SHAPE_INFER_ONLY: slot %d (%s) has null external input (not provided by caller) — skipping"
                 " to prevent null INPUT_VARIABLE dereference in DECLARE_SHAPE_FN",
                 stepIdx, slot.ident.opName.c_str());
        continue;
      }
    }

    // ── Control flow: the slot moves an array, it computes none ─────────
    // A control-flow slot has no declarable op and executes in the segment walk
    // (NativeDynamicShapePlan_segments.cpp's CF dispatch). Handle it before building
    // Context ctx because CF_MERGE legitimately has a null back-edge input on the
    // first pass and Context::setInputArray rejects null entries. Its outputs are an
    // input's array: a Switch publishes its data input on whichever output the
    // predicate makes live, so each output, if live, has the data's shape, and the pass shapes
    // both branch bodies from it; Enter, Exit, LoopCond and NextIteration forward input 0. A
    // Merge publishes its first live input. When its inputs agree on shape and type that is the
    // Merge's shape whichever branch is live; when they differ the live branch is chosen by a
    // value this pass does not read, so the pass is incomplete rather than guessing.
    if (slot.cf.controlFlowType != CF_NONE) {
      NDArray* forwarded = slot.wiring.numInputs > 0 ? siInputs[0] : nullptr;
      std::string cfIncomplete;
      if (slot.cf.controlFlowType == CF_MERGE) {
        int forwardedIdx = 0;
        for (int i = 0; i < slot.wiring.numInputs && forwarded == nullptr; i++) {
          if (siInputs[i] != nullptr) {
            forwarded = siInputs[i];
            forwardedIdx = i;
          }
        }
        for (int i = forwardedIdx + 1; i < slot.wiring.numInputs && forwarded != nullptr; i++) {
          NDArray* alternative = siInputs[i];
          if (alternative == nullptr) continue;
          if (alternative->dataType() != forwarded->dataType() ||
              !shape::equalsSoft(alternative->shapeInfo(), forwarded->shapeInfo())) {
            cfIncomplete = "merge input " + std::to_string(i) + " is " +
                           ShapeUtils::shapeAsString(alternative) + " " +
                           DataTypeUtils::asString(alternative->dataType()) + ", input " +
                           std::to_string(forwardedIdx) + " is " +
                           ShapeUtils::shapeAsString(forwarded) + " " +
                           DataTypeUtils::asString(forwarded->dataType()) +
                           ": the live input is chosen by value";
            break;
          }
        }
      }
      if (forwarded == nullptr && cfIncomplete.empty()) cfIncomplete = "control-flow slot has no forwarded input";
      if (!cfIncomplete.empty()) {
        incompleteReasons[stepIdx] = cfIncomplete;
        DSP_DIAG(SHAPE, "SHAPE_INFER_ONLY: slot %d (%s) cf=%d unresolved: %s", stepIdx,
                 slot.ident.opName.c_str(), static_cast<int>(slot.cf.controlFlowType), cfIncomplete.c_str());
        continue;
      }
      slot.shapeCache.cachedOutputShapes.assign(static_cast<size_t>(std::max(0, slot.wiring.numOutputs)),
                                                forwarded->shapeInfo());
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        const int outputSlot = slot.wiring.outputSlotIndices[o];
        if (outputSlot >= 0 && outputSlot < totalOutputSlots_) outputSlots_[outputSlot] = forwarded;
      }
      slot.shapeCache.cachedShapeKey = computeShapeKey(slot, siInputs.data(), slot.wiring.numInputs);
      if (!slot.slotPhase.shapeCacheValid) slot.slotPhase.markShapeCached();
      DSP_DIAG(SHAPE, "SHAPE_PRE_PASS: slot %d (%s) CONTROL_FLOW cf=%d forwards %s %s", stepIdx,
               slot.ident.opName.c_str(), static_cast<int>(slot.cf.controlFlowType),
               DataTypeUtils::asString(forwarded->dataType()).c_str(),
               ShapeUtils::shapeAsString(forwarded).c_str());
      continue;
    }

    Context ctx(stepIdx);
    for (int i = 0; i < slot.wiring.numInputs; ++i) ctx.setInputArray(i, siInputs[i]);
    setSlotArguments(ctx, slot.args, slot.legacy.legacyOpType);
    admitSlotInputs(stepIdx, ctx);

    // Fused members still own input/argument contracts even though their
    // outputs are published by the head and their kernels never run alone.
    if (slot.fusedChain.isFusedChainTail && !slot.fusedChain.isFusedChainHead) continue;

    // Value-dependent shapes may read only bounded integral controls whose
    // values have real provenance: either the caller supplied the array, or a
    // preceding bounded control producer materialized it in this pass. Merely
    // allocated internal placeholders are never trusted. Dynamic-size outputs
    // (Where 1-arg, Unique, NMS, etc.) still require functional execution, or a
    // backend that sizes them at launch (launchResolvesDataDependentExtents).
    //
    // INC-6ca1b5cf4e0e (ADR-0144): a host-shaped data-dependent extent (segment_sum/prod/
    // max/min/mean: one past the last id) is the op's own shape function over the operands
    // its guard holds on the host: a frozen constant or a caller-staged external input
    // (kernelspec::hostShapesDataDependentExtent), values with real provenance, never a
    // fabricated placeholder. This pass records it through the same
    // kernelspec::hostShapedOutputShapeInfo that describeSlot (RowDispatchDescribe.cpp) and
    // growDataDependentOutputs (DynamicOutputExtents.cpp) use, so admission from shape
    // records describes the slot by that record and computeSegmentShapeKey's
    // mixHostShapedExtents keys it. Only a compaction extent (where_np, unique: no
    // host-computable extent) is left to launch below.
    const bool hostShapedExtent = kernelspec::hostShapesDataDependentExtent(slot);
    if (slot.hasValueDependentShape() && !hostShapedExtent) {
      bool canInferFromMaterializedControls =
          slot.flags.outputShapeDependsOnInputValues &&
          !slot.hasDynamicOutputSize();
      bool foundControl = false;
      int unresolvedSource = -1;
      for (int i = 0;
           i < slot.wiring.numInputs && canInferFromMaterializedControls; i++) {
        if (!isShapeValueControlInput(slot, i, siInputs[i])) continue;
        foundControl = true;
        const int srcIdx = slot.wiring.inputSourceIndices[i];
        if (srcIdx >= 0 &&
            (srcIdx >= totalOutputSlots_ ||
             materializedControlOutputs[srcIdx] == 0)) {
          unresolvedSource = srcIdx;
          canInferFromMaterializedControls = false;
        }
      }
      const auto* descriptor =
          slot.ident.op != nullptr ? slot.ident.op->getOpDescriptor() : nullptr;
      const bool declaredShapeControls =
          descriptor != nullptr && descriptor->declaresShapeValueInputs();
      canInferFromMaterializedControls =
          canInferFromMaterializedControls &&
          (foundControl || declaredShapeControls);
      if (!canInferFromMaterializedControls) {
        if (launchResolvesDataDependentExtents && slot.hasDynamicOutputSize()) {
          markResolvedAtLaunch(stepIdx, "its output extent comes from its input values, which the backend reads at launch");
          continue;
        }
        incompleteReasons[stepIdx] =
            slot.hasDynamicOutputSize()
                ? "dynamic output size requires functional execution"
                : unresolvedSource >= 0
                      ? "internal shape control output " +
                            std::to_string(unresolvedSource) +
                            " was not materialized"
                      : "no bounded materialized shape control was available";
        DSP_DIAG(
            SHAPE,
            "SHAPE_INFER_ONLY: slot %d (%s) has unresolved value-dependent "
            "shape controls (source=%d) — skipping",
            stepIdx, slot.ident.opName.c_str(), unresolvedSource);
        continue;
      }
      DSP_DIAG(
          SHAPE,
          "SHAPE_INFER_ONLY: slot %d (%s) resolving value-dependent shape "
          "from materialized controls",
          stepIdx, slot.ident.opName.c_str());
    }

    // ── Identity ops: output shape = input[0] shape ─────────────────────
    if (slot.isIdentityOp() && slot.wiring.numInputs >= 1 && siInputs[0] != nullptr) {
      DSP_DIAG(SHAPE, "SHAPE_PRE_PASS: slot %d (%s) IDENTITY — input[0] dtype=%s shape=%s",
               stepIdx, slot.ident.opName.c_str(),
               DataTypeUtils::asString(siInputs[0]->dataType()).c_str(),
               ShapeUtils::shapeAsString(siInputs[0]).c_str());
      for (int i = 0; i < slot.wiring.numOutputs; i++) {
        int slotIdx = slot.wiring.outputSlotIndices[i];
        if (slotIdx >= 0 && slotIdx < totalOutputSlots_) {
          outputSlots_[slotIdx] = siInputs[0];
        }
      }
      // Cache the identity shape + shape key for executeSlot cache hits
      slot.shapeCache.cachedShapeKey = computeShapeKey(slot, siInputs.data(), slot.wiring.numInputs);
      slot.shapeCache.cachedOutputShapes.resize(1);
      slot.shapeCache.cachedOutputShapes[0] = siInputs[0]->shapeInfo();
      if (!slot.slotPhase.shapeCacheValid) {
        slot.slotPhase.markShapeCached();  // PRIMARY
      }
      continue;
    }

    // ── Diagnostic: dump input dtypes for this slot ────────────────────
    DSP_DIAG(SHAPE, "SHAPE_PRE_PASS: slot %d (%s) numInputs=%d",
             stepIdx, slot.ident.opName.c_str(), slot.wiring.numInputs);
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      if (siInputs[i] != nullptr) {
        int srcIdx = slot.wiring.inputSourceIndices[i];
        DSP_DIAG(SHAPE, "  input[%d] srcIdx=%d dtype=%s shape=%s",
                 i, srcIdx,
                 DataTypeUtils::asString(siInputs[i]->dataType()).c_str(),
                 ShapeUtils::shapeAsString(siInputs[i]).c_str());
      } else {
        DSP_DIAG(SHAPE, "  input[%d] srcIdx=%d NULL", i, slot.wiring.inputSourceIndices[i]);
      }
    }

    // ── Step 3: Calculate output shapes ──────────────────────────────────
    // Maintain positional alignment: every input index must have an entry so
    // that inputShape->at(i) in DECLARE_SHAPE_FN maps to the correct input.
    // Null inputs (optional, e.g. KV cache) get an empty shape info placeholder
    // whose dtype matches the first non-null input.
    DataType placeholderDtype = DataType::FLOAT32;
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      if (siInputs[i] != nullptr) {
        placeholderDtype = siInputs[i]->dataType();
        break;
      }
    }
    ShapeList inputShapes;
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      if (siInputs[i] != nullptr) {
        inputShapes.push_back(siInputs[i]->shapeInfo());
      } else {
        inputShapes.push_back(
            ConstantShapeHelper::getInstance().emptyShapeInfo(placeholderDtype));
      }
    }

    ShapeList* shapeList = nullptr;
    if (hostShapedExtent) {
      // One routine for the record, the description and the launch size (see above). A
      // shape it cannot state leaves the pass incomplete with its reason: never a launch
      // deferral, which is exactly what admission from shape records cannot describe.
      // The shapes are ConstantShapeHelper-owned and this ShapeList does not free its
      // entries, the same contract as the declared static shapes below.
      shapeList = new ShapeList();
      std::string hostShapedReason;
      bool hostShapedResolved = true;
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        std::string outputReason;
        const LongType* info = kernelspec::hostShapedOutputShapeInfo(slot, siInputs, {}, o, outputReason);
        if (info == nullptr) {
          hostShapedResolved = false;
          hostShapedReason = "output " + std::to_string(o) + ": " + outputReason;
          break;
        }
        shapeList->push_back(const_cast<LongType*>(info));
      }
      if (!hostShapedResolved) {
        delete shapeList;
        incompleteReasons[stepIdx] = "host-shaped data-dependent extent unresolved: " + hostShapedReason;
        DSP_DIAG(SHAPE, "SHAPE_INFER_ONLY: slot %d (%s) host-shaped extent unresolved: %s",
                 stepIdx, slot.ident.opName.c_str(), hostShapedReason.c_str());
        continue;
      }
      DSP_DIAG(SHAPE,
               "SHAPE_INFER_ONLY: slot %d (%s) recorded its host-shaped data-dependent extent from the "
               "guard-held ids",
               stepIdx, slot.ident.opName.c_str());
    } else if (!slot.shapeCache.staticOutputShapeInfos.empty()) {
      shapeList = new ShapeList();
      for (auto& shapeInfo : slot.shapeCache.staticOutputShapeInfos) {
        shapeList->push_back(shapeInfo.data());
      }
      DSP_DIAG(SHAPE,
               "SHAPE_INFER_ONLY: slot %d (%s) using %d declared static output shapes",
               stepIdx, slot.ident.opName.c_str(),
               static_cast<int>(slot.shapeCache.staticOutputShapeInfos.size()));
    } else {
      try {
        shapeList = slot.ident.op->calculateOutputShape(&inputShapes, ctx);
      } catch (const std::exception& e) {
        DSP_DIAG(SHAPE, "SHAPE_INFER_ONLY: slot %d (%s) calculateOutputShape EXCEPTION: %s",
                 stepIdx, slot.ident.opName.c_str(), e.what());
        std::string errMsg = "shape inference failed at slot " + std::to_string(stepIdx) +
            " (" + slot.ident.opName + "): " + e.what();
        sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(
            static_cast<int>(Status::KERNEL_FAILURE));
        sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(errMsg.c_str());
        return Status::KERNEL_FAILURE;
      }
    }
    if (shapeList == nullptr || shapeList->size() == 0) {
      DSP_DIAG(SHAPE, "SHAPE_INFER_ONLY: slot %d (%s) returned null/empty shape list",
               stepIdx, slot.ident.opName.c_str());
      std::string errMsg = "shape inference returned null at slot " + std::to_string(stepIdx) +
          " (" + slot.ident.opName + ")";
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(
          static_cast<int>(Status::KERNEL_FAILURE));
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(errMsg.c_str());
      return Status::KERNEL_FAILURE;
    }

    // calculateOutputShape owns the output dtype contract. Every null
    // external/internal input is rejected above, so the placeholder branch used
    // to preserve ShapeList positional alignment cannot contaminate this result.
    // Never infer an output dtype from the input dtypes here: cast, promotion,
    // reductions, comparisons, and shape ops intentionally change dtype.

    // ── Diagnostic: dump computed output shapes + dtypes ────────────────
    for (int i = 0; i < static_cast<int>(shapeList->size()); i++) {
      const LongType* outShape = shapeList->at(i);
      auto outDt = ArrayOptions::dataType(outShape);
      int outSlotIdx = (i < slot.wiring.numOutputs) ? slot.wiring.outputSlotIndices[i] : -1;
      DSP_DIAG(SHAPE, "  output[%d] outSlotIdx=%d dtype=%s rank=%d dims=[%s]",
               i, outSlotIdx,
               DataTypeUtils::asString(outDt).c_str(),
               shape::rank(outShape),
               ShapeUtils::shapeAsString(outShape).c_str());
    }

    // ── Step 4: Cache shapes + shape key ───────────────────────────────
    // Compute and cache the shape key so that executeSlot's cache-hit check
    // (cachedShapeKey == computeShapeKey) succeeds on the first real execution,
    // allowing it to skip redundant calculateOutputShape calls.
    slot.shapeCache.cachedShapeKey = computeShapeKey(slot, siInputs.data(), slot.wiring.numInputs);
    int numShapeOutputs = static_cast<int>(shapeList->size());
    siOutputShapes.resize(numShapeOutputs);
    slot.shapeCache.cachedOutputShapes.resize(numShapeOutputs);
    for (int i = 0; i < numShapeOutputs; i++) {
      const LongType* rawShape = shapeList->at(i);

      auto& shapeHelper = ConstantShapeHelper::getInstance();
      auto* shapeToCache = const_cast<LongType*>(rawShape);
      // The trait, not an op-name list, defines which primary output aliases
      // storage and therefore requires ARRAY_IS_VIEW in the cached shape. Every
      // other output is a new array: its cached shape is the dense array the plan
      // allocates for it (see the matching denseOutputShapeInfo() call at the
      // actual allocation below), not the strides and flags of the input its
      // shape function copied.
      auto cached = i == 0 && slot.isViewCapableOp()
                        ? shapeHelper.bufferForShapeInfoWithView(shapeToCache)->primary()
                        : shapeHelper.createFromExisting(denseOutputShapeInfo(shapeToCache));
      siOutputShapes[i] = cached;
      slot.shapeCache.cachedOutputShapes[i] = cached;
    }
    if (!slot.slotPhase.shapeCacheValid) {
      slot.slotPhase.markShapeCached();  // PRIMARY
    }
    delete shapeList;

    // ── Step 5: Publish output shape wrappers (payload optional) ─────────
    int numWiredOutputs = slot.wiring.numOutputs;
    for (int i = 0; i < numShapeOutputs; i++) {
      int slotIdx = (i < numWiredOutputs) ? slot.wiring.outputSlotIndices[i] : -1;
      if (slotIdx < 0 || slotIdx >= totalOutputSlots_) continue;

      // An in-place op's output is the selected input array by contract.
      // Establish that alias during the shape-only pass, before the plan freezes
      // pointer identities. Allocating an independent placeholder here and
      // replacing it on the first real execution is a genuine frozen-lifecycle
      // violation (and was observed for sqrt on Android/NNAPI).
      if (i == 0 && slot.isInPlaceFused()) {
        const int fusedInputIdx = slot.inPlaceFusedInputIdx();
        const int sourceSlotIdx = slot.inPlaceSourceSlot();
        const int producerStep =
            dsp::findProducingStepForOutputSlot(slots_, numSlots_, sourceSlotIdx);
        NDArray* alias =
            fusedInputIdx >= 0 && fusedInputIdx < slot.wiring.numInputs
                ? siInputs[fusedInputIdx]
                : nullptr;
        const bool stableOwnedSource =
            sourceSlotIdx >= 0 && producerStep >= 0 &&
            !slots_[producerStep].aliasesInput() &&
            !slots_[producerStep].frozenConstantSlot();
        const bool compatible =
            alias != nullptr && alias->hasValidShapeInfo() &&
            shape::equalsSoft(alias->shapeInfo(), siOutputShapes[i]) &&
            alias->dataType() == ArrayOptions::dataType(siOutputShapes[i]);
        auto* aliasBuffer = alias != nullptr ? alias->dataBuffer() : nullptr;
        const bool aliasHasPayload =
            aliasBuffer != nullptr &&
            (aliasBuffer->primary() != nullptr || aliasBuffer->special() != nullptr);
        // Device-memory backends admit a non-empty slot array only with its
        // device payload (writeOutputSlot rejects a null special buffer), and
        // their reusable-slot validators replace a metadata-only wrapper rather
        // than materialize it in place. There the alias is published by the
        // first functional execution ("in-place-fused") and confirmed at freeze
        // ("freeze-in-place-alias"), both before pointer identities freeze.
        const bool awaitingDevicePayload =
            compatible && sd::graph::dspHasDeviceMemory() &&
            aliasBuffer != nullptr && aliasBuffer->special() == nullptr &&
            !alias->isEmpty();
        // Alias identity is a shape/ownership contract, not a payload property.
        // On host-memory backends the source's valid metadata-only DataBuffer
        // is materialized in place by its producer. Publish the shared wrapper
        // before any backend freezes the plan; deferring this until execution
        // replaces a frozen pointer.
        if (stableOwnedSource && compatible && !awaitingDevicePayload &&
            aliasBuffer != nullptr && aliasBuffer->isValid()) {
          writeOutputSlot(slotIdx, alias, "shape-prepass-in-place-alias");
          DSP_DIAG(SHAPE,
                   "SHAPE_PRE_PASS_IN_PLACE_ALIAS: slot %d (%s) outSlotIdx=%d "
                   "sourceSlotIdx=%d array=%p db=%p",
                   stepIdx, slot.ident.opName.c_str(), slotIdx, sourceSlotIdx,
                   (void*)alias, (void*)alias->dataBuffer());
          continue;
        }

        if (stableOwnedSource && awaitingDevicePayload && aliasBuffer->isValid()) {
          DSP_DIAG(SHAPE,
                   "SHAPE_PRE_PASS_IN_PLACE_DEFERRED: slot %d (%s) outSlotIdx=%d "
                   "sourceSlotIdx=%d device payload pending",
                   stepIdx, slot.ident.opName.c_str(), slotIdx, sourceSlotIdx);
        } else {
          // In-place execution is an optimization, but stable ownership is a
          // correctness requirement. Keep the ordinary independently-owned
          // output when the source is borrowed/view-producing, missing, or
          // incompatible.
          slot.disableInPlaceFusion();
          DSP_DIAG(FUSION,
                   "SHAPE_PRE_PASS_IN_PLACE_DISABLED: slot %d (%s) sourceSlotIdx=%d "
                   "producerStep=%d stable=%d compatible=%d payload=%d",
                   stepIdx, slot.ident.opName.c_str(), sourceSlotIdx, producerStep,
                   stableOwnedSource ? 1 : 0, compatible ? 1 : 0,
                   aliasHasPayload ? 1 : 0);
        }
      }

      // ADR-0141: an output the plan elided (kernelspec::planOutputElided over
      // this slot's inferred input shapes, the authority the slot executor and
      // every compiled backend read) is published as the elided placeholder,
      // never as a shape wrapper or a payload, so a backend or recorder that
      // runs before any functional pass binds what the slot executor binds. A
      // published array of the other form is retired below like a shape change.
      std::vector<LongType> elisionLengths;
      std::vector<int> elisionRanks;
      for (int k = 0; k < slot.wiring.numInputs; ++k) {
        NDArray* input = siInputs[k];
        elisionLengths.push_back(input != nullptr && !input->isEmpty() ? input->lengthOf() : 0);
        elisionRanks.push_back(input != nullptr ? input->rankOf() : 0);
      }
      const bool elidedOutput =
          kernelspec::planOutputElided(slot.wiring.optionalOutputMask, slot.wiring.numOutputs, i,
                                       kernelspec::metaOpRow(slot), elisionLengths, elisionRanks);

      // Reuse existing array if shape already matches
      NDArray* existing = outputSlots_[slotIdx];
      if (existing != nullptr && existing->hasValidShapeInfo()) {
        if (kernelspec::elidedOutputPlaceholder(existing) == elidedOutput &&
            shape::equalsSoft(existing->shapeInfo(), siOutputShapes[i]) &&
            ArrayOptions::dataType(existing->shapeInfo()) ==
                ArrayOptions::dataType(siOutputShapes[i])) {
          continue;  // Shape and elided form match — no reallocation needed
        }
        // Shape changed — delete old array if plan-owned AND not aliased into
        // another output slot (identity/alias publications share pointers; the
        // slot that drops the last reference performs the delete).
        if (planOwnedArrays_.count(existing) > 0) {
          bool aliasedElsewhere = false;
          for (int s = 0; s < totalOutputSlots_; s++) {
            if (s != slotIdx && outputSlots_[s] == existing) {
              aliasedElsewhere = true;
              break;
            }
          }
          DSP_DIAG(MEMORY, "SHAPE_INFER_DELETE: slot=%d arr=%p aliasedElsewhere=%d",
                   slotIdx, (void*)existing, aliasedElsewhere ? 1 : 0);
          if (!aliasedElsewhere) {
            planOwnedArrays_.erase(existing);
            // Shape inference is itself a slot traversal. Null the publication
            // immediately, but defer wrapper destruction to the same post-plan
            // boundary used by normal slot writes and view materialization.
            outputSlots_[slotIdx] = nullptr;
            deferredSlotDeletes_.push_back(existing);
            if (sd::Environment::getInstance().isDebug()) {
              char siLabel[256];
              snprintf(siLabel, sizeof(siLabel),
                       "AFTER_shapeInference_retire_slot%d", slotIdx);
              scanAllSlotsForCorruption(outputSlots_, totalOutputSlots_,
                  siLabel, executeCount_);
            }
          }
        }
        outputSlots_[slotIdx] = nullptr;
      }

      if (elidedOutput) {
        NDArray* placeholder = kernelspec::makeElidedOutputPlaceholder(siOutputShapes[i]);
        outputSlots_[slotIdx] = placeholder;
        planOwnedArrays_.insert(placeholder);
        DSP_DIAG(SHAPE, "SHAPE_PRE_PASS_ELIDED: slot %d (%s) outSlotIdx=%d output=%d published as the elided placeholder",
                 stepIdx, slot.ident.opName.c_str(), slotIdx, i);
        continue;
      }

      // Publish an owned placeholder for downstream shape inference. For every
      // output except a view-capable op's primary one, it owns a newly allocated
      // DataBuffer of exactly the output's length, so it is a new array without
      // the view flag a view-capable op's cached shape carries: ARRAY_IS_VIEW makes
      // the NDArray destructor treat the owned buffer as borrowed storage and leaks
      // one full set of view-output placeholders every plan warmup.
      //
      // The primary output of a view-capable op is the exception: at run time it
      // is a real view of the op's input with the strides its shape function
      // describes, and the shape functions of the ops after it read those strides
      // off whatever stands in for it here -- tryCreateViewForSlot later installs
      // the cached descriptor those downstream shape functions produced over the
      // REAL input's buffer, trusting its strides completely. The placeholder must
      // therefore ALWAYS carry the descriptor's own strides, never strides
      // recomputed as if the output were dense, or a downstream view-producing op
      // infers its own strides from the wrong basis and installs a real, silently
      // wrong view over the real buffer at runtime (see viewCapableStandInShapeInfo
      // in DenseOutputShape.h). When this placeholder needs real storage
      // (allocatePayload below), it is sized to the descriptor's strided element
      // span (kernelspec::stridedSpanOf, VendorTensorLayout.h) and offset so every
      // address those strides can reach lands inside its buffer -- never to
      // length(), which is narrower than that span whenever the strides are not
      // dense. The cached/runtime shape stays as it is either way.
      const auto outputType = ArrayOptions::dataType(siOutputShapes[i]);
      const auto outputLength = shape::length(siOutputShapes[i]);
      const bool boundedIntegralControl =
          (outputType == INT32 || outputType == INT64 || outputType == BOOL) &&
          outputLength > 0 && outputLength <= 32;
      const bool allocatePayload =
          !metadataOnlyOutputs || boundedIntegralControl;
      const bool primaryViewCapableOutput = i == 0 && slot.isViewCapableOp();

      // Device placement is already part of the serialized slot contract. Tiny
      // controls and explicit shape-only outputs allocate on their target device.
      // Automatic CUDA preparation publishes metadata-only wrappers for all large
      // tensors so shape propagation cannot consume both GPUs before the first
      // functional slot has executed and liveness reuse can begin.
      const int allocationDevice = slot.targetDeviceId;
      NDArray* outArr = nullptr;
      bool installedPrePassView = false;
      {
        // Device-only switching leaves the plan-primary stream in DSP TLS.
        // Shape constants then allocate on that stream's device but copy on the
        // target device. Use the same device+stream scope as functional execution.
        GraphSegment allocationSegment;
        allocationSegment.def.startSlot = stepIdx;
        allocationSegment.def.endSlot = stepIdx;
        if (!platformBindSegmentDevice(allocationSegment))
          THROW_EXCEPTION("shape prepass cannot bind output allocation device");
        struct RestoreShapeAllocationScope {
          NativeDynamicShapePlan* plan;
          ~RestoreShapeAllocationScope() { plan->platformRestoreSegmentDevice(); }
        } restoreShapeAllocationScope{this};
        // Install real zero-copy views during shape pre-pass whenever input0 already
        // has live backing storage (e.g. an external input, frozen constant, or
        // payload-allocated upstream slot) and the op's ViewOffsetFn (if any) yields
        // a valid offset inside that buffer. This matches tryCreateViewForSlot() so
        // view-only ops (create_view, strided_slice, reshape, permute, ...) are marked
        // isViewProducer=true BEFORE resolveProvisionalAdmissionIfNeeded()/buildSegments()
        // and never emit copy kernels or fail admission for having no primitive program.
        if (primaryViewCapableOutput &&
            !ArrayOptions::needsCopy(siOutputShapes[i]) && slot.wiring.numInputs > 0 &&
            siInputs[0] != nullptr && siInputs[0]->dataBuffer() != nullptr &&
            siInputs[0]->dataBuffer()->isValid() &&
            (siInputs[0]->dataBuffer()->primary() != nullptr || siInputs[0]->dataBuffer()->special() != nullptr) &&
            !shape::isEmptyConst(siOutputShapes[i])) {
          auto* opDescriptor = slot.ident.op != nullptr ? slot.ident.op->getOpDescriptor() : nullptr;
          sd::ops::ViewOffsetFn viewOffsetFn =
              opDescriptor != nullptr ? opDescriptor->getViewOffsetFn() : nullptr;
          bool auxInputsReady = true;
          if (viewOffsetFn != nullptr) {
            for (int aIdx = 1; aIdx < slot.wiring.numInputs; ++aIdx) {
              if (siInputs[aIdx] == nullptr) {
                auxInputsReady = false;
                break;
              }
              const int aSrc = slot.wiring.inputSourceIndices[aIdx];
              if (aSrc >= 0) {
                const int aProd = dsp::findProducingStepForOutputSlot(slots_, numSlots_, aSrc);
                if (aProd < 0 || !slots_[aProd].frozenConstantSlot()) {
                  auxInputsReady = false;
                  break;
                }
              }
            }
          }
          if (auxInputsReady) {
            LongType viewOffset = 0;
            if (viewOffsetFn != nullptr) {
              viewOffset = viewOffsetFn(slot, siInputs[0], siInputs.data(), slot.wiring.numInputs);
            }
            if (viewOffset >= 0) {
              const LongType absoluteOffset = siInputs[0]->offset() + viewOffset;
              const LongType outLen = shape::length(siOutputShapes[i]);
              const LongType inLen = siInputs[0]->lengthOf();
              if (outLen > 0 && outLen <= inLen &&
                  ShapeUtils::viewSpanRejection(
                      siOutputShapes[i], absoluteOffset,
                      static_cast<LongType>(siInputs[0]->dataBuffer()->getLenInBytes()))
                      .empty()) {
                outArr = new NDArray(siInputs[0]->dataBuffer(),
                                     const_cast<LongType*>(siOutputShapes[i]),
                                     LaunchContext::defaultContext(),
                                     absoluteOffset);
                installedPrePassView = true;
              }
            }
          }
        }
        // The shape constant is interned inside the device+stream scope, like the array it describes.
        if (!installedPrePassView) {
        LongType* allocationShape = primaryViewCapableOutput
                                        ? viewCapableStandInShapeInfo(siOutputShapes[i])
                                        : denseOutputShapeInfo(siOutputShapes[i]);
        const bool allocationShapeIsEmpty =
            shape::isEmptyConst(allocationShape) || shape::length(allocationShape) == 0;
        if (primaryViewCapableOutput && !allocationShapeIsEmpty) {
          // A view-capable primary output's placeholder keeps its real (possibly
          // non-dense) strides, so a buffer sized to length() can be narrower than
          // the storage those strides address. Size it to the full span the
          // strides reach and place logical index 0 at the matching offset
          // (nonzero only when a stride is negative) so every address lands
          // inside the buffer -- never past it. Compute the same base offset in
          // metadata-only mode too so NDArray constructor 16's reach check accepts
          // negative-stride stand-in descriptors without allocating payload.
          const LongType standInRank = shape::rank(allocationShape);
          const LongType* standInExtents = shape::shapeOf(allocationShape);
          const LongType* standInStrides = shape::stride(allocationShape);
          std::vector<LongType> standInShapeVec(standInExtents, standInExtents + standInRank);
          const std::vector<LongType> standInStridesVec(standInStrides, standInStrides + standInRank);
          const kernelspec::StridedSpan standInReach = kernelspec::stridedSpanOf(standInShapeVec, standInStridesVec);
          constexpr LongType kStandInSpanLongMax = std::numeric_limits<LongType>::max();
          if (!standInReach.valid || standInReach.low == std::numeric_limits<LongType>::min() ||
              standInReach.high > kStandInSpanLongMax + standInReach.low - 1)
            THROW_EXCEPTION("shape prepass: view-capable output's strided span overflows a 64-bit element offset");
          const LongType standInBaseOffset = -standInReach.low;
          if (allocatePayload) {
            const LongType standInSpan = standInReach.high - standInReach.low + 1;
            // A broadcast (stride 0) dimension reaches less than length(); the
            // buffer never holds fewer than length() elements.
            const LongType standInElements = std::max(standInSpan, shape::length(allocationShape));
            const auto standInType = ArrayOptions::dataType(allocationShape);
            auto* standInBuffer = new DataBuffer(static_cast<size_t>(standInElements) * DataTypeUtils::sizeOf(standInType),
                                                  standInType, LaunchContext::defaultContext()->getWorkspace());
            // Built with the real strided descriptor at the matching offset, so the span the
            // constructor checks is the one these strides address (a dense stand-in at this
            // offset can overrun the buffer even though the real layout fits). The array owns
            // the buffer.
            try {
              outArr = new NDArray(standInBuffer, allocationShape, LaunchContext::defaultContext(),
                                   standInBaseOffset, /*ownsBuffer=*/true);
            } catch (...) {
              delete standInBuffer;
              throw;
            }
          } else {
            outArr = new NDArray(nullptr, allocationShape, LaunchContext::defaultContext(),
                                 false, standInBaseOffset);
          }
        } else {
          outArr = allocatePayload
                       ? new NDArray(allocationShape, true)
                       : new NDArray(nullptr, allocationShape,
                                     LaunchContext::defaultContext(), false, 0);
        }
        }
      }
      outputSlots_[slotIdx] = outArr;
      planOwnedArrays_.insert(outArr);
      if (installedPrePassView) {
        markViewProducer(stepIdx, "shape-prepass-view");
      }
      DSP_DIAG(SHAPE, "SHAPE_PRE_PASS_ALLOC: slot %d (%s) outSlotIdx=%d device=%d payload=%d view=%d dtype=%s shape=%s",
               stepIdx, slot.ident.opName.c_str(), slotIdx,
               allocationDevice,
               allocatePayload ? 1 : 0,
               installedPrePassView ? 1 : 0,
               DataTypeUtils::asString(outArr->dataType()).c_str(),
               ShapeUtils::shapeAsString(outArr).c_str());
    }

    // ── Fused-chain tail aliasing ────────────────────────────────────────
    // A fused elementwise chain's real kernel writes only the LAST chain
    // slot's output (see the "canonical tail output slot" comment near
    // fusedChainAliasOutputSlot in phaseFreeze); every other member,
    // including the head processed above, keeps whatever private buffer it
    // had before fusion and is never written again. The loop at the top of
    // this function skips every pure tail ("isFusedChainTail &&
    // !isFusedChainHead") so it is never visited here, which left its own
    // outputSlots_ entry permanently null for backends (Vulkan) that depend
    // on this shape-only prepass instead of a real slot-by-slot warmup to
    // populate every live slot — any consumer wired to the tail's own slot
    // index (e.g. a view op reading the chain's activation output) then saw
    // a null input and failed with "all wired inputs are null"
    // (status 50) even though the chain head completed its own shape
    // inference above with no error. Elementwise fusion requires every
    // member to share the chain's shape/dtype, so the head's own newly
    // published output array/placeholder (outputSlots_[slotIdx0] above) is
    // exactly what the tail's slot must also publish. Alias it directly
    // instead of re-running shape inference for the tail op.
    if (slot.fusedChain.isFusedChainHead && slot.fusedChain.fusedChainLength > 1 &&
        slot.wiring.numOutputs > 0) {
      // fusedElementwiseChain only supports floating storage types (fusedChainUnsupportedReason).
      // Defuse non-floating chains before stamping the head's shape onto tail members (e.g.,
      // mul_scalar(I8) -> sqrt, where LegacyTransformFloatOp promotes output to FLOAT32).
      if (!slot.shapeCache.cachedOutputShapes.empty() && slot.shapeCache.cachedOutputShapes[0] != nullptr &&
          !sd::ops::helpers::isFusedChainStorageType(ArrayOptions::dataType(slot.shapeCache.cachedOutputShapes[0]))) {
        const int chainLen = slot.fusedChain.fusedChainLength;
        for (int ci = 0; ci < chainLen && ci < MAX_FUSED_CHAIN; ++ci) {
          const int cs = slot.fusedChain.fusedChainSlots[ci];
          if (cs >= 0 && cs < numSlots_) slots_[cs].fusedChain.isFusedChainTail = false;
        }
        slot.fusedChain.clearHead();
      }
    }
    if (slot.fusedChain.isFusedChainHead && slot.fusedChain.fusedChainLength > 1 &&
        slot.wiring.numOutputs > 0) {
      const int headOutputSlotIdx = slot.wiring.outputSlotIndices[0];
      const int lastChainIdx = slot.fusedChain.fusedChainLength - 1;
      const int lastSlotIdx = slot.fusedChain.fusedChainSlots[lastChainIdx];
      if (headOutputSlotIdx >= 0 && headOutputSlotIdx < totalOutputSlots_ &&
          lastSlotIdx >= 0 && lastSlotIdx < numSlots_ && lastSlotIdx != stepIdx) {
        const NativeSlot& tailSlot = slots_[lastSlotIdx];
        if (tailSlot.wiring.numOutputs > 0) {
          const int tailOutputSlotIdx = tailSlot.wiring.outputSlotIndices[0];
          // When the head has a recorded shape, the member loop below publishes every member's
          // slot, the tail's included: the head's array for a member of the head's shape, and for
          // a widened chain's tail its own chain-shaped buffer (kept across pre-pass re-runs). An
          // alias here would be replaced by that buffer in the same pass, and a plan frozen before
          // its first execution runs this pass in SHAPES_FROZEN, where writeOutputSlot rejects
          // replacing a pointer. Alias here only when the member loop cannot run.
          const bool memberLoopPublishes =
              !slot.shapeCache.cachedOutputShapes.empty() && slot.shapeCache.cachedOutputShapes[0] != nullptr;
          if (!memberLoopPublishes && tailOutputSlotIdx >= 0 && tailOutputSlotIdx < totalOutputSlots_ &&
              tailOutputSlotIdx != headOutputSlotIdx &&
              outputSlots_[headOutputSlotIdx] != nullptr) {
            outputSlots_[tailOutputSlotIdx] = outputSlots_[headOutputSlotIdx];
            DSP_DIAG(SHAPE,
                     "SHAPE_PRE_PASS_FUSED_TAIL_ALIAS: head slot %d (%s) "
                     "outSlotIdx=%d -> tail slot %d outSlotIdx=%d",
                     stepIdx, slot.ident.opName.c_str(), headOutputSlotIdx,
                     lastSlotIdx, tailOutputSlotIdx);
          }
        }
      }
      // The skipped members' shape records: slot-level admission
      // (dispatchLaneSlot) describes every member of a segment from
      // shapeCache alone, so a member this traversal never visits would
      // otherwise have no recorded output shape. For a shape-uniform chain the
      // record is the head's shape -- but chains are NOT guaranteed uniform:
      // FusionPass admits binary members whose secondary operand is produced
      // before the chain (FUSED_SECONDARY_BROADCAST), and GeluAndMul.doDiff is
      // exactly that case. Its head is rsqrt(constant(2.0)) -- a genuine scalar
      // ([]) -- while its next member multiplies by a [3] tensor, so erf's real
      // output is [3]. Stamping the head's [] onto such a member made the
      // emitter reject it ("transform_strict/Erf input 0 [3] read as [3] does
      // not broadcast into []") and every backend then declined the segment
      // (proc-11781 diagnostics, quoted in the 22:25 handoff block).
      //
      // So each member gets the shape its own position in the chain produces:
      // start from the head's shape and, for each member, broadcast in its
      // wired secondary. The secondary source uses FusionPass.h:126-129's three
      // encodings -- >= 0 internal slot, -(extIdx+1) external, INT32_MIN none --
      // and a plain >= 0 test here dropped every external source (attempt 1's
      // silent no-op, proven by byte-identical failure output in proc-11784).
      //
      // The composed shape is mandatory, not cosmetic: a fused member runs no
      // kernel of its own, so this pass is the only place its output shape can
      // come from. FusionPass cannot do it -- it runs before any slot has a
      // populated shapeCache (AUTO_SEAL note, FusionPass.cpp:653).
      if (!slot.shapeCache.cachedOutputShapes.empty() && slot.shapeCache.cachedOutputShapes[0] != nullptr) {
        // fusedElementwiseChain always materializes its tail output in dense C-order
        // (NativeDynamicShapePlan_slotexec.cpp:4176-4184). Publish that exact dense
        // C-order descriptor onto chain members in shapePrePass so downstream view ops
        // (e.g. expand_dims/squeeze) infer and cache C-order strides on exec=0 rather
        // than stale F-order strides from an F-order head input.
        auto toDenseCOrder = [](const LongType* shapeInfo) -> const LongType* {
          if (shapeInfo == nullptr) return nullptr;
          const int rank = shape::rank(shapeInfo);
          std::vector<LongType> dims(shape::shapeOf(shapeInfo), shape::shapeOf(shapeInfo) + rank);
          if (shape::isEmptyConst(shapeInfo) || shape::length(shapeInfo) == 0) {
            return ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(
                ArrayOptions::dataType(shapeInfo), dims);
          }
          if (shape::order(shapeInfo) == 'c' && !shape::isViewConst(shapeInfo) &&
              shape::strideDescendingCAscendingF(const_cast<LongType*>(shapeInfo))) {
            return shapeInfo;
          }
          return ConstantShapeHelper::getInstance().createShapeInfo(
              ArrayOptions::dataType(shapeInfo), 'c', dims);
        };
        const LongType* runningShape = toDenseCOrder(slot.shapeCache.cachedOutputShapes[0]);
        bool chainWidened = false;
        for (int c = 1; c < slot.fusedChain.fusedChainLength; ++c) {
          const int memberIdx = slot.fusedChain.fusedChainSlots[c];
          if (memberIdx < 0 || memberIdx >= numSlots_ || memberIdx == stepIdx) continue;
          NativeSlot& member = slots_[memberIdx];
          if (member.wiring.numOutputs < 1) continue;
          NDArray* secondaryArr = nullptr;
          if (c < MAX_FUSED_CHAIN) {
            const int secondary = slot.fusedChain.fusedChainSecondaryInputSources[c];
            if (secondary != FusionPass::FUSED_NO_SECONDARY_SOURCE) {
              if (secondary >= 0) {
                if (secondary < totalOutputSlots_) secondaryArr = outputSlots_[secondary];
              } else {
                const int extIdx = -(secondary + 1);
                if (externalInputs != nullptr && extIdx >= 0 && extIdx < numExternalInputs) {
                  secondaryArr = externalInputs[extIdx];
                }
              }
            }
          }
          if (secondaryArr != nullptr && secondaryArr->hasValidShapeInfo()) {
            // evalBroadcastShapeInfo allocates through ConstantShapeHelper, so the
            // descriptor outlives this pre-pass -- the same lifetime every other
            // cached shape record here relies on.
            LongType* widened = nullptr;
            if (ShapeUtils::evalBroadcastShapeInfo(const_cast<LongType*>(runningShape),
                                                   secondaryArr->shapeInfo(), true, widened,
                                                   LaunchContext::defaultContext()->getWorkspace()) &&
                widened != nullptr) {
              runningShape = toDenseCOrder(widened);
              chainWidened = true;
            }
          }
          member.shapeCache.cachedOutputShapes.assign(1, const_cast<LongType*>(runningShape));
          // Every member must expose its input dtype to the admission walk,
          // including middle members whose outputs have no standalone kernel.
          const int memberOutput = member.wiring.outputSlotIndices[0];
          if (memberOutput >= 0 && memberOutput < totalOutputSlots_ &&
              headOutputSlotIdx >= 0 && headOutputSlotIdx < totalOutputSlots_) {
            const LongType* headShape = slot.shapeCache.cachedOutputShapes[0];
            const bool isChainTail = (c == slot.fusedChain.fusedChainLength - 1);
            // The fused kernel writes only the chain's tail output. When the
            // chain widened past its head, or normalized an F-order/strided head
            // into dense C-order, the head's array has the wrong shape or strides --
            // sharing it would either overrun a smaller buffer or publish stale
            // non-C strides to downstream views. Give the member its own REAL
            // buffer of the dense C-order chain shape (ctor 7), installed through
            // writeOutputSlot per this file's ownership contract.
            NDArray* heldTail = outputSlots_[memberOutput];
            const bool runningEmpty =
                shape::isEmptyConst(runningShape) || shape::length(runningShape) == 0;
            const bool layoutDiffersFromHead =
                !shape::equalsSoft(runningShape, headShape) ||
                (!runningEmpty && (shape::order(runningShape) != shape::order(headShape) ||
                                   !shape::strideEquals(runningShape, headShape)));
            const bool needsOwnMemberArray =
                (chainWidened && !shape::equalsSoft(runningShape, headShape)) || layoutDiffersFromHead;
            if (needsOwnMemberArray && heldTail != nullptr && heldTail != outputSlots_[headOutputSlotIdx] &&
                planOwnedArrays_.count(heldTail) > 0 && heldTail->hasValidShapeInfo() &&
                shape::equalsSoft(heldTail->shapeInfo(), runningShape) &&
                (runningEmpty || (heldTail->ordering() == shape::order(runningShape) &&
                                  shape::strideEquals(heldTail->shapeInfo(), runningShape))) &&
                heldTail->dataType() == ArrayOptions::dataType(runningShape)) {
              // An earlier pass already gave this member its dense C-order chain-shaped buffer: keep it.
              DSP_DIAG(SHAPE, "SHAPE_PRE_PASS_FUSED_TAIL_WIDENED_REUSE: member slot %d (%s) outSlotIdx=%d tail=%d keeps %s",
                       memberIdx, member.ident.opName.c_str(), memberOutput, isChainTail ? 1 : 0,
                       ShapeUtils::shapeAsString(runningShape).c_str());
            } else if (needsOwnMemberArray) {
              auto* memberArr = new NDArray(const_cast<LongType*>(runningShape),
                                            ArrayOptions::dataType(runningShape),
                                            /*copyStrides=*/false, LaunchContext::defaultContext(),
                                            /*nullify=*/true);
              writeOutputSlot(memberOutput, memberArr, isChainTail ? "fused-chain-widened-tail" : "fused-chain-widened-member");
              DSP_DIAG(SHAPE,
                       "SHAPE_PRE_PASS_FUSED_TAIL_WIDENED: member slot %d (%s) outSlotIdx=%d tail=%d owns "
                       "chainShape=%s (head slot %d (%s) was %s)",
                       memberIdx, member.ident.opName.c_str(), memberOutput, isChainTail ? 1 : 0,
                       ShapeUtils::shapeAsString(runningShape).c_str(), stepIdx,
                       slot.ident.opName.c_str(), ShapeUtils::shapeAsString(headShape).c_str());
            } else {
              outputSlots_[memberOutput] = outputSlots_[headOutputSlotIdx];
            }
          }
          DSP_DIAG(SHAPE,
                   "SHAPE_PRE_PASS_FUSED_MEMBER_SHAPE: head slot %d (%s) -> member slot %d (%s) "
                   "chainShape=%s",
                   stepIdx, slot.ident.opName.c_str(), memberIdx, member.ident.opName.c_str(),
                   ShapeUtils::shapeAsString(runningShape).c_str());
        }
      }
    }

    // Materialize only a closed, bounded shape-control subgraph whose outputs
    // actually feed a downstream declared shape-value input (controlFeeds). This is
    // not a numeric model warmup: every output must be a tiny bounded tensor
    // (integral/BOOL, or REAL on a controlFeeds path -- range's floating
    // start/limit/delta), the op must be deterministic and fully writing, and every
    // value-bearing internal input must already have materialized provenance.
    // Shape-only producers such as shape_of/rank/size may inspect arbitrary tensor
    // metadata, never payloads. Unconsumed tiny integral/REAL ops (e.g.
    // evaluate_reduction_shape graph outputs or token indices) are ordinary model
    // data: nothing in the shape prepass reads their payloads, and executing them
    // eagerly during shape inference fails device lanes that do not support eager
    // execution on unpopulated runtime inputs.
    bool feedsShapeControl = false;
    for (int o = 0; o < slot.wiring.numOutputs && !feedsShapeControl; o++) {
      const int outputSlot = slot.wiring.outputSlotIndices[o];
      feedsShapeControl = outputSlot >= 0 && outputSlot < totalOutputSlots_ &&
                          controlFeeds[static_cast<size_t>(outputSlot)] != 0;
    }
    bool allOutputsAreBoundedControls =
        feedsShapeControl &&
        slot.wiring.numOutputs > 0 &&
        numShapeOutputs >= slot.wiring.numOutputs;
    for (int o = 0; o < slot.wiring.numOutputs && allOutputsAreBoundedControls; o++) {
      const int outputSlot = slot.wiring.outputSlotIndices[o];
      allOutputsAreBoundedControls =
          outputSlot >= 0 && outputSlot < totalOutputSlots_ &&
          isSmallBoundedControlArray(outputSlots_[outputSlot], feedsShapeControl);
    }

    const bool metadataOnlyProducer =
        slot.hasOpTrait(sd::ops::OP_TRAIT_SHAPE_ONLY_OUTPUT) &&
        !slot.isDataDependent() &&
        !slot.flags.outputShapeDependsOnInputValues;
    bool closedTinyControlTransform = feedsShapeControl;
    for (int i = 0;
         i < slot.wiring.numInputs && closedTinyControlTransform; i++) {
      if (!isSmallBoundedControlArray(siInputs[i], feedsShapeControl)) {
        closedTinyControlTransform = false;
        break;
      }
      const int srcIdx = slot.wiring.inputSourceIndices[i];
      if (srcIdx >= 0 &&
          (srcIdx >= totalOutputSlots_ ||
           materializedControlOutputs[srcIdx] == 0)) {
        closedTinyControlTransform = false;
      }
    }

    const auto* materializeDescriptor =
        slot.ident.op != nullptr ? slot.ident.op->getOpDescriptor() : nullptr;
    const bool canMaterializeControl =
        feedsShapeControl &&
        allOutputsAreBoundedControls && slot.isFullyWriting() &&
        !slot.aliasesInput() && !slot.hasDynamicOutputSize() &&
        !slot.hasOpTrait(sd::ops::OP_TRAIT_STATEFUL) &&
        !(materializeDescriptor != nullptr &&
          materializeDescriptor->mayWriteAnyInput(slot.wiring.numInputs, slot.args.iArgs,
                                                  slot.args.numIArgs)) &&
        (metadataOnlyProducer || closedTinyControlTransform);
    if (canMaterializeControl) {
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        const int outputSlot = slot.wiring.outputSlotIndices[o];
        ctx.setOutputArray(o, outputSlots_[outputSlot]);
      }
      ctx.setShapeFunctionOverride(true);

      // The outputs were allocated on the slot's device above. Their kernels and
      // host read must run there too: on another device the op migrates them, and
      // functional execution then stages copies around the misplaced originals.
      GraphSegment materializeSegment;
      materializeSegment.def.startSlot = stepIdx;
      materializeSegment.def.endSlot = stepIdx;
      if (!platformBindSegmentDevice(materializeSegment))
        THROW_EXCEPTION("shape prepass cannot bind control materialization device");
      struct RestoreMaterializeScope {
        NativeDynamicShapePlan* plan;
        ~RestoreMaterializeScope() { plan->platformRestoreSegmentDevice(); }
      } restoreMaterializeScope{this};

      // The producer below executes these wrappers directly (platformExecuteSlot
      // hands them to the op lane as-is). A plan-owned prepass placeholder --
      // allocated without payload when this pass runs metadata-only
      // (SHAPE_PRE_PASS_ALLOC prints payload=0; ctor 16 builds a DataBuffer with
      // a null primary) -- has no storage, and every execution lane, vendor or
      // native, writes the output through its buffer. OneDNN's binary lanes
      // SIGSEGV'd writing exactly that NULL dst. Materialize the payload first,
      // inside the slot's device scope bound above, through the same plan-owned
      // lazy contract platformValidateReusableSlotBuffer applies on reuse:
      // borrowed wrappers, views and offset!=0 arrays never acquire fabricated
      // storage.
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        const int outputSlot = slot.wiring.outputSlotIndices[o];
        if (outputSlot < 0 || outputSlot >= totalOutputSlots_) continue;
        NDArray* controlOutput = outputSlots_[outputSlot];
        if (controlOutput == nullptr || controlOutput->isEmpty()) continue;
        auto* db = controlOutput->dataBuffer();
        if (db == nullptr || !db->isValid() || db->isClosed()) continue;
        if (planOwnedArrays_.count(controlOutput) == 0 || controlOutput->isView() ||
            controlOutput->offset() != 0)
          continue;
#if defined(SD_BACKEND_TYPE_CPU)
        if (db->primary() != nullptr) continue;
        db->allocatePrimary();
#else
        // CUDA (the only other caller that runs this pass metadata-only): the
        // op writes through the device buffer, and the stable-output host read
        // below syncs through primary.
        if (db->special() != nullptr) continue;
        db->allocateSpecial();
        if (db->primary() == nullptr) db->allocatePrimary();
#endif
      }

      // Inputs on another device are staged exactly as functional execution stages
      // a segment's inputs: without peer access a kernel here cannot read them (CUDA
      // error 700), and access-time migration never moves a constant buffer.
      // Shape-only producers read metadata only, so they stage nothing. Without an
      // execution stream (a direct precompile outside execution) the staged copies
      // cannot be ordered and restored, so inputs are read in place as before.
      const bool hasExecutionStream = dspGetExecutionStream() != nullptr;
      const bool stageInputs = !metadataOnlyProducer && hasExecutionStream;
      if (!metadataOnlyProducer && !hasExecutionStream) {
        DSP_DIAG(SHAPE,
                 "SHAPE_CONTROL_MATERIALIZE_UNSTAGED: slot=%d op=%s has no execution "
                 "stream; inputs are read on their current devices",
                 stepIdx, slot.ident.opName.c_str());
      }
      Status materializeStatus = Status::KERNEL_FAILURE;
      const char* materializeStep = "input staging";
      try {
        materializeStatus = stageInputs
            ? platformMigrateSegmentInputs(materializeSegment, externalInputs, numExternalInputs)
            : Status::OK;
        if (materializeStatus != Status::OK) {
          const char* stagingError =
              LaunchContext::defaultContext()->errorReference()->errorMessage();
          incompleteReasons[stepIdx] =
              std::string("bounded control input staging failed: ") +
              (stagingError != nullptr ? stagingError : "");
        } else {
          // Staging republishes each moved input in the output-slot or external table.
          for (int i = 0; stageInputs && i < slot.wiring.numInputs; i++) {
            NDArray* staged = dsp::resolveInputSourceArray(
                slot.wiring.inputSourceIndices[i], outputSlots_, totalOutputSlots_,
                externalInputs, numExternalInputs);
            if (staged != nullptr) ctx.setInputArray(i, staged);
          }
          materializeStep = "materialization";
          materializeStatus = platformExecuteSlot(slot, ctx);
          if (materializeStatus != Status::OK) {
            // platformExecuteSlot (e.g. Vulkan's eager-execution admission/
            // binding rejection) publishes its detailed cause to the bound
            // device's error reference rather than returning it directly.
            // Capture it here instead of falling through to the generic
            // "materialization failed with <status>" below, which otherwise
            // discards the real reject reason.
            const char* materializeError =
                LaunchContext::defaultContext()->errorReference()->errorMessage();
            if (materializeError != nullptr && materializeError[0] != '\0') {
              incompleteReasons[stepIdx] =
                  std::string("bounded control materialization failed: ") +
                  materializeError;
            }
          }
        }
      } catch (const std::exception& e) {
        safeSetErrorContext(1, e.what());
        materializeStatus = Status::KERNEL_FAILURE;
        incompleteReasons[stepIdx] =
            std::string("bounded control ") + materializeStep + " threw: " + e.what();
      }

      if (materializeStatus == Status::OK) {
        // The producer ran on the plan's non-blocking execution stream, or on the
        // segment stream bound above. syncToHost copies on the legacy stream, which
        // does not order either, and DSP records no per-buffer write events. Complete
        // the producer before the host read, as functional execution does for
        // value-dependent shape producers (VALUE_SHAPE_PRODUCER_SYNC).
        void* materializeStream = dspGetExecutionStream();
        if (materializeStream != nullptr) noteHostWait();
        if (materializeStream != nullptr && !dspSynchronizeStream(materializeStream)) {
          materializeStatus = Status::KERNEL_FAILURE;
          incompleteReasons[stepIdx] =
              std::string("bounded control producer stream synchronization failed: ") +
              dspCudaErrorString(dspPeekLastCudaError());
        }
      }
      // Every staging is paired with a cleanup, as in functional execution, while
      // this slot's device is still bound: it restores the original publications.
      if (stageInputs) {
        try {
          platformCleanupMigratedInputs();
        } catch (const std::exception& e) {
          if (materializeStatus == Status::OK) {
            safeSetErrorContext(1, e.what());
            incompleteReasons[stepIdx] =
                "bounded control input staging cleanup threw: " + std::string(e.what());
          }
          materializeStatus = Status::KERNEL_FAILURE;
        }
      }
      if (materializeStatus != Status::OK) {
        if (incompleteReasons.emptyAt(stepIdx)) {
          incompleteReasons[stepIdx] =
              "bounded control materialization failed with " +
              std::string(dsp::dspStatusName(materializeStatus)) + " (" +
              std::to_string(static_cast<int>(materializeStatus)) + ")";
        }
        DSP_DIAG(SHAPE,
                 "SHAPE_CONTROL_MATERIALIZE_FAILED: slot=%d op=%s status=%s (%d) reason=%s",
                 stepIdx, slot.ident.opName.c_str(),
                 dsp::dspStatusName(materializeStatus),
                 static_cast<int>(materializeStatus),
                 incompleteReasons.cstrAt(stepIdx));
        // The failure is handled: execution resolves this control. ErrorReference is
        // per device, so clear the bound device's before the scope restores the primary.
        clearHandledShapePrePassError("phaseShapeInferenceOnly: bounded control materialization");
        continue;
      }

      bool stableOutputs = true;
      for (int o = 0; o < slot.wiring.numOutputs; o++) {
        const int outputSlot = slot.wiring.outputSlotIndices[o];
        NDArray* materialized =
            o < static_cast<int>(ctx.fastpath_out().size())
                ? ctx.fastpath_out()[o]
                : nullptr;
        if (materialized == nullptr || materialized != outputSlots_[outputSlot] ||
            !isSmallBoundedControlArray(materialized, feedsShapeControl)) {
          stableOutputs = false;
          incompleteReasons[stepIdx] =
              "bounded control producer replaced or invalidated its output wrapper";
          break;
        }
        try {
          materialized->syncToHost();
        } catch (const std::exception& e) {
          safeSetErrorContext(1, e.what());
          stableOutputs = false;
          incompleteReasons[stepIdx] =
              "bounded control output host sync threw: " + std::string(e.what());
          break;
        }
        materializedControlOutputs[outputSlot] = 1;
      }
      if (!stableOutputs) {
        for (int o = 0; o < slot.wiring.numOutputs; o++) {
          const int outputSlot = slot.wiring.outputSlotIndices[o];
          if (outputSlot >= 0 && outputSlot < totalOutputSlots_) {
            materializedControlOutputs[outputSlot] = 0;
          }
        }
        DSP_DIAG(SHAPE,
                 "SHAPE_CONTROL_MATERIALIZE_UNSTABLE: slot=%d op=%s reason=%s",
                 stepIdx, slot.ident.opName.c_str(),
                 incompleteReasons.cstrAt(stepIdx));
        continue;
      }
      DSP_DIAG(SHAPE,
               "SHAPE_CONTROL_MATERIALIZED: slot=%d op=%s outputs=%d kind=%s",
               stepIdx, slot.ident.opName.c_str(), slot.wiring.numOutputs,
               metadataOnlyProducer ? "metadata" : "tiny-control-transform");
    }
  }

  bool complete = true;
  int firstIncompleteSlot = -1;
  for (int stepIdx = 0; stepIdx < numSlots_ && complete; stepIdx++) {
    const NativeSlot& slot = slots_[stepIdx];
    if (slot.fusedChain.isFusedChainTail && !slot.fusedChain.isFusedChainHead) {
      continue;
    }
    if (!incompleteReasons.emptyAt(stepIdx)) {
      complete = false;
      firstIncompleteSlot = stepIdx;
      break;
    }
    // The backend sizes this slot's outputs when its segment launches.
    if (resolvedAtLaunch[stepIdx] != 0) continue;
    if (slot.wiring.numOutputs > 0 &&
        (!slot.slotPhase.shapeCacheValid ||
         slot.shapeCache.cachedOutputShapes.size() <
             static_cast<size_t>(slot.wiring.numOutputs))) {
      complete = false;
      firstIncompleteSlot = stepIdx;
      break;
    }
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      const int outputSlot = slot.wiring.outputSlotIndices[o];
      if (outputSlot >= 0 && outputSlot < totalOutputSlots_ &&
          outputSlots_[outputSlot] == nullptr) {
        complete = false;
        firstIncompleteSlot = stepIdx;
        break;
      }
    }
  }
  shapePrePassComplete_ = complete;
  shapePrePassFirstIncompleteSlot_ = firstIncompleteSlot;
  if (firstIncompleteSlot >= 0) {
    const NativeSlot& incompleteSlot = slots_[firstIncompleteSlot];
    shapePrePassIncompleteReason_ =
        incompleteReasons.emptyAt(firstIncompleteSlot)
            ? "shape cache or output allocation was not resolved"
            : incompleteReasons[firstIncompleteSlot];
    DSP_DIAG(SHAPE,
             "phaseShapeInferenceOnly: INCOMPLETE slot=%d op=%s reason=%s "
             "shapeCached=%d cachedOutputs=%zu wiredOutputs=%d",
             firstIncompleteSlot, incompleteSlot.ident.opName.c_str(),
             shapePrePassIncompleteReason_.c_str(),
             incompleteSlot.slotPhase.shapeCacheValid ? 1 : 0,
             incompleteSlot.shapeCache.cachedOutputShapes.size(),
             incompleteSlot.wiring.numOutputs);
  }
  DSP_DIAG(SHAPE,
           "phaseShapeInferenceOnly: END numSlots=%d complete=%d "
           "firstIncompleteSlot=%d reason=%s",
           numSlots_, complete ? 1 : 0, firstIncompleteSlot,
           shapePrePassIncompleteReason_.empty()
               ? "none"
               : shapePrePassIncompleteReason_.c_str());
  return Status::OK;
}

// ═══════════════════════════════════════════════════════════════════════════════
// dispatchSegment — consolidated segment execution dispatch
// ═══════════════════════════════════════════════════════════════════════════════
//
// Single entry point for ALL segment execution. Uses three state dimensions:
//   1. selectedBackend  — HOW the segment was classified at build time
//   2. segPhase         — WHERE in the lifecycle (BUILDING/SEALED/FAILED)
//   3. outcome          — WHY it executes this way (result of build process)
//
// Decision tree:
//   frozen constants → skip
//   terminal outcome (ZERO_KERNEL_SBS, NOT_FUSIBLE, COMPILE_FAILED) → slot-by-slot
//   GRAPH_REPLAY + SEALED → graph replay via backend
//   OOM_DEFERRED → retry check or slot-by-slot
//   PENDING → forward to backend-specific build/capture path

#ifdef SD_CUDA
void NativeDynamicShapePlan::refreshSegmentRuntimeValues(GraphSegment& segment, void* stream, bool submitted) {
  if (segment.exec.compiledByBackend.empty() || segment.resolvedGraphBackend == nullptr) return;
  // Selection is by the framework backend object, never by native op names or
  // formulas. Each backend resolves CURRENT slots against its retained artifact.
  auto refresh = [&](auto* backend) {
    if (backend == nullptr) return false;
    if (submitted) backend->recordSegmentReplay(segment, stream);
    else if (backend->refreshSegmentRuntimeValues(segment, slots_, stream) != Status::OK)
      THROW_EXCEPTION("live runtime values failed before GPU replay");
    return true;
  };
  if (refresh(dynamic_cast<NvrtcGraphBackend*>(segment.resolvedGraphBackend))) return;
  if (refresh(dynamic_cast<PtxGraphBackend*>(segment.resolvedGraphBackend))) return;
#if HAVE_TRITON
  refresh(dynamic_cast<TritonGraphBackend*>(segment.resolvedGraphBackend));
#endif
}

void NativeDynamicShapePlan::refreshFrozenRuntimeValues(void* stream, bool submitted) {
  if (!planLifecycle_.isInFrozenOrReplayState() || !allSegmentsReplayReady()) return;
  // Match platformTryFrozenFastPath's primary execution TLS and its per-segment
  // device binding exactly, including secondary-device streams. This is outside
  // capture and independent of the pointer table's needsArgRefresh fast path.
  // Pre-launch value refresh runs only for a segment whose runtime-state
  // values changed since its last refresh (updateRuntimeIArgs bumps the
  // segment's runtime-value generation only on a real change): an unchanged
  // invocation issues no host work, device binding or stream operation here.
  // A pending segment's values are written on its own replay stream ahead of
  // the launch (stream order, never a sync); its pointer generation, arg
  // table and captured graph are untouched, so the fast path stays taken.
  bool pending = submitted;
  for (const auto& segment : segments_)
    pending = pending || (!segment.def.allFrozenConstants && segment.exec.needsRuntimeValueRefresh());
  if (!pending) return;
  cudaStream_t primary = reinterpret_cast<cudaStream_t>(dspGetExecutionStream());
  if (primary == nullptr && stream != nullptr) primary = *static_cast<cudaStream_t*>(stream);
  DspThreadState primaryState(primary, primary, tl_graphExecutionActive, tl_dspReplayActive, /*replayOwner=*/this);
  for (auto& segment : segments_) {
    if (segment.def.allFrozenConstants) continue;
    if (!submitted && !segment.exec.needsRuntimeValueRefresh()) continue;
    if (segment.exec.compiledByBackend.empty() || segment.resolvedGraphBackend == nullptr) {
      // No backend artifact holds runtime-state words; its next ordered
      // dispatch compiles from the live IArgs, so nothing is outstanding.
      if (!submitted) segment.exec.markRuntimeValuesCurrent();
      continue;
    }
    if (!platformBindSegmentDevice(segment)) THROW_EXCEPTION("runtime-value refresh cannot bind replay segment device");
    struct Restore {
      NativeDynamicShapePlan* plan;
      ~Restore() { plan->platformRestoreSegmentDevice(); }
    } restore{this};
    cudaStream_t actual = reinterpret_cast<cudaStream_t>(dspGetExecutionStream());
    refreshSegmentRuntimeValues(segment, &actual, submitted);
    if (!submitted) segment.exec.markRuntimeValuesCurrent();
  }
}
#endif

// ═════════════════════════════════════════════════════════════════════════════
// Hook #4 helpers: portable (LEVEL_ZERO) runtime-state refresh
// ═════════════════════════════════════════════════════════════════════════════
//
// The Vulkan lane's VulkanSegmentRecorder owns this lifecycle internally
// (refreshRuntimeStateBindings → prepareReplayInputs uploads → markReplayOutputs).
// The portable lanes' record APIs stage the words but live behind handles the
// plan owns, so the same lifecycle runs here, plan-side, per lane:
//
//   1. BEFORE every replay: re-materialize each drawing command's words from
//      the slot's CURRENT live values — central kernelspec::runtimeStateBytes
//      over the re-derived RowDispatch (described by the same
//      kernelspec::describeSlot the capture used) and the plan-bound
//      generator (contextPool_[slot]->randomGenerator()). Generators stage
//      through an ordered per-generator copy so consecutive drawing slots in
//      one recording see sequential state, exactly like Vulkan's
//      stagedGenerators map; the LIVE generator advances only after a
//      successful replay (the markReplayOutputs call below), never mid-refresh.
//   2. A source-class/immutable-policy drift (runtimeStateBindingRejection)
//      or a word-size change invalidates the capture by name and declines
//      this call — a different canonical descriptor ABI, never a
//      reinterpretation of the recorded words.
//   3. Replays never run on stale staging: both handles gate replay on
//      refreshed words (the replay call declines by name), so a caller that
//      skips the refresh cannot replay old draws.
//
// Both helpers are lambdas INSIDE dispatchSegment's portable block: they use
// this plan's slots_/contextPool_ and the block's laneEngineName/deviceId
// exactly as the capture loop does (NativeDynamicShapePlan.h declares no
// member for them — hook #4 is internal to this TU).

Status NativeDynamicShapePlan::dispatchSegment(
    GraphSegment& seg, NDArray** externalArrays, int numExt,
    void* stream, bool& usedGraph) {
#ifdef SD_CUDA
  // Segment binding has already selected the device and its execution stream.
  // TLS stores a stream HANDLE; downstream plan APIs take ADDRESS OF handle.
  // Keep that storage alive across staging, warmup, capture and replay rather
  // than forwarding the original (possibly primary-device) plan stream.
  cudaStream_t segmentStream = reinterpret_cast<cudaStream_t>(dspGetExecutionStream());
  if (segmentStream == nullptr && stream != nullptr)
    segmentStream = *static_cast<cudaStream_t*>(stream);
  stream = &segmentStream;
  // Kernels resolving LaunchContext/TLS must use the same stream as capture.
  // Restore the incoming thread state before the caller restores its device.
  DspThreadState segmentState(segmentStream, segmentStream,
                              tl_graphExecutionActive, tl_dspReplayActive, /*replayOwner=*/this);
#endif
  // Mixed-precision matmuls cast into this segment's own slots: a captured graph
  // bakes their addresses, so no other segment may re-cast or migrate them.
  MmulHelper::CastCacheScopeGuard castScope(this, seg.def.startSlot);
  usedGraph = false;
  const auto executeBackend = [&]() {
#ifdef SD_CUDA
    // Ordered (non-frozen) dispatch may compile, recompile or capture here,
    // so it always resolves the live values against the current artifact;
    // a newly prepared artifact is initialized from the same live IArgs.
    refreshSegmentRuntimeValues(seg, stream, false);
    const auto before = totalGraphReplays_;
#endif
    const Status status = platformExecuteSegmentWithBackends(seg, externalArrays, numExt, stream, usedGraph);
#ifdef SD_CUDA
    if (status == Status::OK) seg.exec.markRuntimeValuesCurrent();
    if (status == Status::OK && totalGraphReplays_ > before) refreshSegmentRuntimeValues(seg, stream, true);
#endif
    return status;
  };
  const GraphCompilationPolicy compilationPolicy =
      makeGraphBackendRequest().compilationPolicy();
  const bool precompiledExecutionRequired =
      compilationPolicy.requiresPrecompiledArtifact();
  const ModeContract modeContract =
      ModeContract::forMode(graphExecutionMode_);
  const GraphBackendPlanningPolicy backendPolicy =
      getResolvedGraphBackendPlanningPolicy();
  const bool completeLoweringRequired =
      backendPolicy.requiresCompleteLowering;
  auto rejectUnloweredExecution = [&](const char* reason) {
    DSP_DIAG(EXECUTE,
             "dispatchSegment: backend request requires complete lowering; "
             "seg[%d-%d] backend=%d outcome=%s reason=%s — top-level "
             "slot execution is forbidden",
             seg.def.startSlot, seg.def.endSlot,
             static_cast<int>(seg.def.selectedBackend),
             segmentExecOutcomeName(seg.exec.outcome), reason);
    recordPlanFailureIfMissing(
        Status::KERNEL_FAILURE,
        "complete graph lowering required but segment [" +
            std::to_string(seg.def.startSlot) + "-" +
            std::to_string(seg.def.endSlot) + "] reached outcome=" +
            segmentExecOutcomeName(seg.exec.outcome) + ", reason=" + reason);
    return Status::KERNEL_FAILURE;
  };

  DSP_DIAG(EXECUTE,
           "dispatchSegment: seg[%d-%d] backend=%d phase=%s outcome=%s execCount=%d",
           seg.def.startSlot, seg.def.endSlot,
           static_cast<int>(seg.def.selectedBackend),
           seg.exec.segPhase.displayName(),
           segmentExecOutcomeName(seg.exec.outcome),
           seg.exec.executionCount);

  // ── Loud sync-override diagnostic ────────────────────────────────────────
  // If syncOverrideDepth_ > 0 while shapes are frozen or replaying, this
  // segment is forced slot-by-slot and CUDA graph replay cannot happen.
  if ((planLifecycle_.isShapesFrozen() || planLifecycle_.isReplaying()) && syncOverrideDepth_ > 0) {
    DSP_DIAG(EXECUTE, "DSP ERROR: syncOverrideDepth=%d during %s phase — segment [%d-%d] forced "
             "slot-by-slot, blocking CUDA graph replay",
             syncOverrideDepth_, planLifecycle_.displayName(),
             seg.def.startSlot, seg.def.endSlot);
  }

  // ── VALIDATION: detect invalid state combinations ──────────────────────
  // These throw hard errors — invalid states are bugs, not edge cases.

  // V1: SEALED + GRAPH_REPLAY but no replay handle = broken lifecycle.
  if (seg.exec.outcome == SegmentExecOutcome::GRAPH_REPLAY &&
      seg.exec.segPhase.isSealed() &&
      !seg.exec.replayHandle &&
      !hasCompositeHandles(seg)) {
    DSP_THROW_SEG(EXECUTE, seg.def.startSlot,
                  "DISPATCH VALIDATION: seg[%d-%d] outcome=GRAPH_REPLAY and phase=SEALED "
                  "but no replay handle (monolithic or composite). Broken lifecycle — "
                  "replay ownership was lost without invalidation.",
                  seg.def.startSlot, seg.def.endSlot);
  }

  // V2: SLOT_BY_SLOT backend should never have GRAPH_REPLAY outcome
  if (seg.def.selectedBackend == SelectedBackend::SLOT_BY_SLOT &&
      seg.exec.outcome == SegmentExecOutcome::GRAPH_REPLAY) {
    DSP_THROW_SEG(EXECUTE, seg.def.startSlot,
                  "DISPATCH VALIDATION: seg[%d-%d] backend=SLOT_BY_SLOT but outcome=GRAPH_REPLAY. "
                  "SLOT_BY_SLOT segments never capture graphs — outcome is inconsistent.",
                  seg.def.startSlot, seg.def.endSlot);
  }

  // V3: Mode contract violation — requires compilation but none was done
  {
    auto* execCtx = static_cast<PlanExecutionContext*>(activeExecCtx_);
    bool dispatchedAsSlotBySlot = execCtx && (execCtx->forcedSlotBySlot || !execCtx->isReplay);
    if (!planLifecycle_.compilationDone && !modeContract.isSlotBySlot &&
        !dispatchedAsSlotBySlot && modeContract.requiresCompilation) {
      const std::string& dropped = planLifecycle_.compilationInvalidReason;
      const std::string cause = dropped.empty()
          ? std::string("The compile phase was never run.")
          : "Compilation was dropped or failed during this plan's lifetime: " + dropped;
      REQUIRE_TRUE(false, 0,
                   "DSP MODE VIOLATION: seg[%d-%d] dispatchSegment entered with compilationDone=false "
                   "and mode=%d which requires compilation. %s",
                   seg.def.startSlot, seg.def.endSlot,
                   static_cast<int>(graphExecutionMode_), cause.c_str());
    }
  }

  // ── 1. Frozen constants — skip after initial compiled-lane execution (if compiled) ──
  if (seg.def.allFrozenConstants && !planLifecycle_.isSlotBySlot()) {
    if (frozenSegmentNeedsCompiledExecution(seg)) {
      DspExecutionResult backendResult = executeSegmentWithSpecificBackend(
          seg, seg.resolvedGraphBackend, externalArrays, numExt, stream);
      if (backendResult.status == Status::OK) {
        if (seg.exec.compiledByBackend.empty()) {
          seg.exec.compiledByBackend = seg.resolvedGraphBackend->name();
        }
        seg.exec.executionCount++;
        DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                     "FROZEN_CONST_COMPILED_EXEC: seg[%d-%d] populated frozen output via %s",
                     seg.def.startSlot, seg.def.endSlot, seg.exec.compiledByBackend.c_str());
        return Status::OK;
      }
      return backendResult.status;
    }
    seg.exec.executionCount++;
    if (auto* execCtx = static_cast<PlanExecutionContext*>(activeExecCtx_)) {
      execCtx->segmentDispatchSkipped = true;
    }
    DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                 "FROZEN_CONST_SKIP: seg[%d-%d] all %d slots are frozen constants — skipping",
                 seg.def.startSlot, seg.def.endSlot,
                 seg.def.endSlot - seg.def.startSlot + 1);
    return Status::OK;
  }

  // ── 1-bis. FAILED is terminal and fails closed ───────────────────────────────
  // markFailed writes outcome=COMPILE_FAILED, which isTerminalOutcome() lumps with the legitimate permanent-SBS outcomes, so
  // without this gate the terminal branch below (step 2) silently ran a FAILED segment slot-by-slot under every mode that does not set
  // precompiledExecutionRequired/completeLoweringRequired. The GPU executors' own gates (EXEC_SEG_FAILED_GATE, the capture-path
  // FAILED throw) are reached only after that return. Before the EMULATED_REPLAY dispatch (step 1b) on purpose: it must not execute a
  // FAILED segment either. Warmup executes segments through executeSegmentSlotBySlot directly (phaseWarmup), not through here, and is
  // untouched. No recapture, no mode change, no cache clear.
  if (seg.exec.segPhase.isFailed()) {
    const char* failedReason = seg.exec.terminalReason != nullptr ? seg.exec.terminalReason : "unspecified";
    DSP_DIAG(EXECUTE,
             "dispatchSegment: seg[%d-%d] is FAILED (reason=%s execCount=%d) — rejected: a failed segment never executes slot-by-slot and never recaptures",
             seg.def.startSlot, seg.def.endSlot, failedReason, seg.exec.executionCount);
    recordPlanFailureIfMissing(
        Status::KERNEL_FAILURE,
        "segment [" + std::to_string(seg.def.startSlot) + "-" + std::to_string(seg.def.endSlot) +
            "] is FAILED (reason=" + failedReason + "); a failed segment is terminal and does not execute again");
    return Status::KERNEL_FAILURE;
  }

  // Runs the segment slot by slot on the launch context's stream: host-to-device input sync
  // only, no staging, no cross-stream ordering.
  auto runSlotBySlotOnLaunchStream = [&](const char* what, const char* syncReason,
                                         const char* overrideReason) -> Status {
    auto* execCtx = static_cast<PlanExecutionContext*>(activeExecCtx_);
    if (execCtx != nullptr) {
      execCtx->execTarget = ExecTarget::SBS_ON_LC_STREAM;
    }
    // A plan without external inputs stages nothing: its input array may be null.
    DspStagingSyncResult syncResult =
        performPreReplaySync(externalArrays, numExt, stream, syncReason);
    if (!syncResult.ok() || (numExt > 0 && syncResult.effectiveExternals == nullptr)) {
      DSP_DIAG(EXECUTE,
               "dispatchSegment: %s SBS input preparation failed status=%d cudaError=%d",
               what, static_cast<int>(syncResult.status), syncResult.cudaError);
      recordPlanFailureIfMissing(
          Status::KERNEL_FAILURE,
          std::string(what) + " slot-by-slot input preparation failed for segment [" +
              std::to_string(seg.def.startSlot) + "-" +
              std::to_string(seg.def.endSlot) + "]: syncStatus=" +
              std::to_string(static_cast<int>(syncResult.status)) +
              ", deviceError=" + std::to_string(syncResult.cudaError));
      return Status::KERNEL_FAILURE;
    }
    SyncOverride slotBySlotSync(*this, overrideReason);
    return executeSegmentSlotBySlot(seg, syncResult.effectiveExternals, numExt, stream);
  };

  // ── 1a. Control flow: ops dead at loop end ────────────────────────────
  // A loop body is dead in the pass that ends the loop. A captured graph or compiled kernel
  // would still run every op of the segment, and an op writing into the buffer a Merge
  // forwards would change the loop's result. A segment whose ops are all dead is skipped
  // (dspSegmentLiveness marked their outputs dead); one with some dead ops runs slot by slot,
  // which skips those. Neither counts as an execution of the segment.
  if (hasControlFlow_) {
    const DspSegmentLiveness liveness = dspSegmentLiveness(
        slots_, seg.def.startSlot, seg.def.endSlot, slotIsDead_, slotIsDeadSize_);
    if (liveness == DspSegmentLiveness::ALL_DEAD) {
      if (auto* execCtx = static_cast<PlanExecutionContext*>(activeExecCtx_)) {
        execCtx->segmentDispatchSkipped = true;
      }
      DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                   "DEAD_SEGMENT_SKIP: seg[%d-%d] reads only dead values in this pass",
                   seg.def.startSlot, seg.def.endSlot);
      return Status::OK;
    }
    if (liveness == DspSegmentLiveness::MIXED) {
      DSP_DIAG_SEG(EXECUTE, seg.def.startSlot,
                   "PARTLY_DEAD_SEGMENT: seg[%d-%d] runs slot by slot in this pass",
                   seg.def.startSlot, seg.def.endSlot);
      const int executions = seg.exec.executionCount;
      const Status status = runSlotBySlotOnLaunchStream(
          "partly dead", "partly_dead_sbs", "partly_dead_segment_sbs");
      seg.exec.executionCount = executions;
      return status;
    }
  }

  // ── 1a2. LEVEL_ZERO portable-replay capture + replay (hook #3) ──────────
  // Mirrors graph/vulkan/NativeDynamicShapePlan.cpp's recorder path: create →
  // beginCapture → per-slot kernelspec::describeSlot + dispatchSlot with
  // recordSlotProgram → endCapture → finalize → first replay. Gated FIRST on
  // GraphReplayFactory::capabilities().canExecute(backend): the capability
  // matrix reports LEVEL_ZERO executable only when the handle's translation
  // unit is compiled AND its producer surface can populate it
  // (recorderAvailable, which levelZeroLaneAvailable() measures: a device
  // that meets a canonical tier, accepts a SPIR-V version this build can
  // target and has a compute queue group, with its tier registered where
  // findDeviceProfile below reads it). A host without such a device skips
  // this block: a non-executable lane never creates a handle, never begins a
  // capture, and falls through to the exact pre-existing dispatch below (the
  // host lane the placement already selected).
  //
  // Metal is NOT a member of this family: GEM_METAL shares GEM_MLX's
  // ModeContract (requiresCompilation/needsJitBackend), so Apple GPU segments
  // are placed on MlxGraphBackend (kernelspec::kEngineMlx) through the normal
  // compiled-backend admission path, never through this ICB-style recorder.
  // A prior "metal" portable-replay lane here consumed a declining
  // kEngineMetal KernelSpec registration that had no real MSL producer and
  // was retired (ADR-0139 §8/§12 Open Question 2; ADR-0141).
  //
  // Every record call is transactional on the handle side (staged commands
  // commit only in endCapture), so ANY capture-stage failure resets the
  // segment to warmup (markCaptureErrorRetry) and runs slot-by-slot for THIS
  // call — the segment re-attempts capture on a later call and never
  // publishes a half-recorded command list.
  {
    const ReplayBackend portableBackend =
        graphExecutionMode_ == GraphExecutionMode::GEM_LEVELZERO
            ? ReplayBackend::LEVEL_ZERO
            : ReplayBackend::NONE;
    const bool portableReplayLane =
        portableBackend != ReplayBackend::NONE &&
        GraphReplayFactory::capabilities().canExecute(portableBackend);
    if (portableReplayLane && seg.def.isCapturable &&
        !isTerminalOutcome(seg.exec.outcome) &&
        seg.exec.outcome != SegmentExecOutcome::OOM_DEFERRED) {
#if defined(HAVE_LEVELZERO)
      GraphSegment& segment = seg;
      // The lane-engine registry identity: LevelZeroLaneTables registers the
      // central CPU-MLIR tables under kernelspec::kEngineLevelZero; the
      // registry keys on the engine NAME, so this is the same string the
      // lane tables registered with.
      const char* laneEngineName = kernelspec::kEngineLevelZero;
      // The compiled-by display name a segment of this lane carries: the
      // handle's own backendName(), the name ensureLevelZeroKernelLaneMetadata
      // pairs with the lane engine so the coverage ledger credits the
      // execution to kEngineLevelZero.
      const char* laneBackendName = "Level Zero";
      const int deviceId = AffinityManager::currentDeviceId();

      DSP_DIAG(EXECUTE,
               "dispatchSegment: %s lane seg[%d-%d] selected (backend=%d "
               "canExecute=true) execCount=%d",
               laneBackendName, segment.def.startSlot, segment.def.endSlot,
               static_cast<int>(portableBackend), seg.exec.executionCount);

      // Transactional capture failure: the handle publishes nothing, the
      // segment resets to warmup, and THIS call runs slot-by-slot (with the
      // standard SBS input sync) via the shared fallback lambda above.
      auto portableFail = [&](const char* stage,
                              const std::string& detail) -> Status {
        DSP_DIAG(EXECUTE,
                 "dispatchSegment: %s seg[%d-%d] %s failed: %s — transactional "
                 "fallback to slot-by-slot",
                 laneBackendName, segment.def.startSlot, segment.def.endSlot,
                 stage, detail.c_str());
        SegmentLifecycle::markCaptureErrorRetry(this, segment, stage);
        return runSlotBySlotOnLaunchStream("portable_replay_capture_fallback",
                                           "portable_replay_capture_sbs",
                                           "portable_replay_capture_fallback_sbs");
      };

      // Hook #4, step 1: re-arm the recording's RUNTIME_STATE words with
      // THIS call's live values before its replay (Vulkan
      // refreshRuntimeStateBindings contract, plan-side). Level Zero
      // refreshes through its central resolver; a drift declines the lane
      // by name via portableFail (capture re-attempt on a later call); a
      // plain refresh failure declines for THIS call only.
      auto portableRefreshRuntimeState = [&]() -> Status {
        GraphReplayHandle* refreshHandle = segment.exec.replayHandle.get();
        if (refreshHandle == nullptr) {
          return portableFail("record_runtime_state_refresh_failed",
                              "no replay handle");
        }
#if defined(HAVE_LEVELZERO)
        if (portableBackend == ReplayBackend::LEVEL_ZERO) {
          auto* laneHandle = dynamic_cast<LevelZeroReplayHandle*>(refreshHandle);
          if (laneHandle == nullptr) {
            return portableFail("record_runtime_state_refresh_failed",
                                "no Level Zero replay handle");
          }
          // Also re-resolves every tagged tensor operand binding against
          // THIS call's live externalArrays/outputSlots_ (Vulkan
          // refreshExternalInputBindings contract, folded into Level
          // Zero's single refresh pass) and rebinds any drifted device
          // pointer via the mutable command list before replay -- an
          // external input's DataBuffer arrives fresh on every execute()
          // call, and an internal producer-slot output can likewise be
          // replaced between calls, so the address captured at
          // recordSlotProgram() time is never assumed stable here.
          if (!laneHandle->refreshRuntimeStateValues(
                  [&](int slotIndex, bool needsGenerator,
                      LevelZeroReplayHandle::RuntimeStateValues& values)
                      -> bool {
                    if (slotIndex < segment.def.startSlot ||
                        slotIndex > segment.def.endSlot || slotIndex < 0 ||
                        slotIndex >= numSlots_)
                      return false;
                    values.iArgs = slots_[slotIndex].args.runtimeIArgs();
                    values.tArgs = slots_[slotIndex].args.runtimeTArgs();
                    if (needsGenerator) {
                      if (contextPool_ == nullptr ||
                          contextPool_[slotIndex] == nullptr)
                        return false;
                      values.generator =
                          &contextPool_[slotIndex]->randomGenerator();
                    }
                    return true;
                  },
                  externalArrays, numExt, outputSlots_, totalOutputSlots_)) {
            if (laneHandle->needsRecaptureAfterFailedRefresh()) {
              SegmentLifecycle::invalidateSegmentCaptures(
                  this, segment, "portable_runtime_state_descriptor_drift");
              platformResetGapCaches();
              platformResetBatchD2D();
            }
            return portableFail(
                laneHandle->needsRecaptureAfterFailedRefresh()
                    ? "record_runtime_state_descriptor_drift"
                    : "record_runtime_state_refresh_failed",
                laneHandle->lastRecordFailureReason());
          }
          return Status::OK;
        }
#endif
        return portableFail("record_runtime_state_refresh_failed",
                            "no lane handle for the selected backend");
      };

      // Step 3: publish a successful replay. Level Zero advances its
      // consumers' live generators internally (in record order); a drift or
      // failed refresh above returns before replay ever runs, so a
      // successful replay is always correctly bound.
      auto portableMarkReplayOutputs = [&]() {
        GraphReplayHandle* publishHandle = segment.exec.replayHandle.get();
        if (publishHandle == nullptr) return;
#if defined(HAVE_LEVELZERO)
        if (portableBackend == ReplayBackend::LEVEL_ZERO) {
          if (auto* laneHandle =
                  dynamic_cast<LevelZeroReplayHandle*>(publishHandle)) {
            laneHandle->markReplayOutputs();
          }
          return;
        }
#endif
      };

      // ADR-0145: the plan's runtime operand guards over THIS call's operands,
      // ahead of both the steady replay and the capture below: a host-actual
      // value is checked on the host, a device-resident one by the consuming
      // kernel's device record. A violation rejects this call's values, not
      // the capture.
      {
        const Status guardStatus = checkExternalInputRuntimeGuardsForReplay(
            segment, externalArrays, numExt);
        if (guardStatus != Status::OK) return guardStatus;
      }

      const LongType segmentShapeKey =
          computeSegmentShapeKey(segment, externalArrays, numExt);
      segment.def.shapeKeyState.recordComputed(segmentShapeKey);
      // A shape change invalidates the recorded command list exactly like a
      // captured CUDA graph: the recording is keyed on the shape it was
      // recorded with (markCaptured stamped cachedShapeKey below).
      if (segment.exec.replayHandle != nullptr &&
          segment.exec.cachedShapeKey != segmentShapeKey) {
        SegmentLifecycle::invalidateSegmentCaptures(
            this, segment, "portable_replay_boundary_shape_change");
        platformResetGapCaches();
        platformResetBatchD2D();
      }

      // ── Steady state: replay the finalized command list ────────────────
      if (segment.exec.replayHandle != nullptr) {
        GraphReplayHandle* readyHandle = segment.exec.replayHandle.get();
        if (!readyHandle->isReady() ||
            (readyHandle->getDeviceId() >= 0 &&
             readyHandle->getDeviceId() != deviceId)) {
          return portableFail(
              "replay_handle_invalid",
              "command list not ready or bound to another device");
        }
        if (!readyHandle->externalAddressesMatch(externalArrays, numExt)) {
          // These handles re-record rather than rebind: a fresh external
          // array address breaks the snapshot taken at capture, so drop the
          // recording and re-record against THIS call's arrays (correct —
          // never a stale-pointer read — at the cost of a re-capture).
          SegmentLifecycle::invalidateSegmentCaptures(
              this, segment, "portable_replay_input_address_changed");
          platformResetGapCaches();
          platformResetBatchD2D();
        } else {
          // Hook #4: re-arm the recording's RUNTIME_STATE words with THIS
          // call's live values before every replay (Vulkan
          // refreshRuntimeStateBindings contract), then publish the post-
          // success generator advance after the replay succeeds. A descriptor
          // drift declines the lane by name below (portableRefreshRuntimeState
          // already invalidated the capture in that case).
          const Status portableRuntimeStatus = portableRefreshRuntimeState();
          if (portableRuntimeStatus != Status::OK) return portableRuntimeStatus;
          if (!readyHandle->replay(stream)) {
            return portableFail("replay", "command list replay failed");
          }
          portableMarkReplayOutputs();
          recordBackendExecution(segment);
          segment.exec.lastReplayExecCount = executeCount_;
          totalGraphReplays_++;
          dspSegIncrementExecCount(segment, "portable-command-list-replay");
          usedGraph = true;
          // ADR-0145: no device-status-word re-read here on every replay —
          // the runtime operand guards above validated this call's values
          // from the host before submission.
          return Status::OK;
        }
      }

      // Match the shared GPU lifecycle: the first execution is the normal
      // slot-by-slot warmup that materializes output arrays and
      // value-dependent shape metadata; recording operates on those resolved
      // arrays on the following NEEDS_COMPILE execution.
      if (segment.exec.segPhase.needsWarmup()) {
        return segDispatchWarmup(segment, externalArrays, numExt, stream);
      }
      if (!segment.exec.segPhase.needsCompile() &&
          !segment.exec.segPhase.needsCapture()) {
        return portableFail("invalid_compile_or_capture_phase", "");
      }

      // ── Central admission, per device-work slot, BEFORE any handle exists
      // (mirror of the Vulkan recorder's admission sweep): the KernelSpec-
      // derived lane tables decide, never a backend op list. ──
      const GraphBackendRequest backendRequest = makeGraphBackendRequest();
      // Resolved views and forward identity slots are zero-compute metadata
      // nodes: slotRecordsDeviceWork is the shared definition
      // (RoutingPolicySegmentHelpers.h) the Vulkan recorder also uses.
      bool segmentRecordsDeviceWork = false;
      for (int slotIndex = segment.def.startSlot;
           slotIndex <= segment.def.endSlot; ++slotIndex) {
        if (slotRecordsDeviceWork(slots_[slotIndex])) {
          segmentRecordsDeviceWork = true;
          break;
        }
      }
      // Level Zero's recordSlotProgram consumes the descriptor/dispatch
      // VALUES only, sized from the slot's own wiring.
      std::vector<NDArray*> slotInputs;
      std::vector<NDArray*> slotOutputs;
      std::vector<kernelspec::DeviceProfile> slotDevices(
          static_cast<size_t>(segment.def.endSlot - segment.def.startSlot + 1));
      for (int slotIndex = segment.def.startSlot;
           slotIndex <= segment.def.endSlot; ++slotIndex) {
        NativeSlot& slot = slots_[slotIndex];
        if (!slotRecordsDeviceWork(slot)) continue;
        kernelspec::DeviceProfile& device =
            slotDevices[static_cast<size_t>(slotIndex - segment.def.startSlot)];
        std::string rejectReason = kernelspec::findDeviceProfile(
            laneEngineName, slot.targetDeviceId, device);
        if (rejectReason.empty() && device.ordinal != deviceId) {
          rejectReason = "the slot is placed on " + std::string(laneEngineName) +
                         " device " + std::to_string(device.ordinal) +
                         " but its segment records on device " +
                         std::to_string(deviceId);
        }
        if (rejectReason.empty()) {
          rejectReason = kernelLaneSlotRejection(laneEngineName, device,
                                                 backendRequest, slots_, slotIndex);
        }
        if (!rejectReason.empty()) {
          return portableFail("segment_contains_unrecordable_op",
                              "slot " + std::to_string(slotIndex) + " op '" +
                                  slot.ident.opName + "': " + rejectReason);
        }
      }

      // ── Capture: create → beginCapture → record per slot ───────────────
      segment.exec.replayHandle =
          GraphReplayFactory::create(portableBackend, deviceId);
      GraphReplayHandle* handle = segment.exec.replayHandle.get();
      if (handle == nullptr) {
        return portableFail("begin_capture_failed",
                            std::string("no ") + laneEngineName +
                                " replay handle");
      }
      if (!handle->beginCapture(stream)) {
        return portableFail("begin_capture_failed",
                            std::string(laneEngineName) +
                                " beginCapture failed");
      }
      auto recordFailureDetail = [&]() -> std::string {
#if defined(HAVE_LEVELZERO)
        if (portableBackend == ReplayBackend::LEVEL_ZERO) {
          auto* laneHandle = dynamic_cast<LevelZeroReplayHandle*>(handle);
          return laneHandle != nullptr
                     ? laneHandle->lastRecordFailureReason()
                     : std::string("no Level Zero replay handle");
        } else
#endif
        {
          return std::string("lane handle unavailable for the selected backend");
        }
      };
      // Committed-command count is per-handle (not on the shared base): the
      // lane exposes getNumCommands() for the post-commit emptiness check.
      auto committedCommandCount = [&]() -> int {
#if defined(HAVE_LEVELZERO)
        if (portableBackend == ReplayBackend::LEVEL_ZERO) {
          auto* laneHandle = dynamic_cast<LevelZeroReplayHandle*>(handle);
          return laneHandle != nullptr ? laneHandle->getNumCommands() : -1;
        } else
#endif
        {
          return -1;
        }
      };
      // Operand arrays sized from the slot's own wiring.
      auto collectOperands = [&](const NativeSlot& slot) {
        if (slot.wiring.numInputs < 0 || slot.wiring.numOutputs < 0) {
          return false;
        }
        const int numInputs = slot.wiring.numInputs;
        const int numOutputs = slot.wiring.numOutputs;
        slotInputs.assign(static_cast<size_t>(numInputs), nullptr);
        slotOutputs.assign(static_cast<size_t>(numOutputs), nullptr);
        for (int input = 0; input < numInputs; ++input) {
          const int source = slot.wiring.inputSourceIndices[input];
          if (source >= 0) {
            slotInputs[input] = getSlotOutputArray(source);
          } else {
            const int external = -(source + 1);
            slotInputs[input] =
                externalArrays != nullptr && external >= 0 && external < numExt
                    ? externalArrays[external]
                    : nullptr;
          }
          if (slotInputs[input] == nullptr) return false;
        }
        for (int output = 0; output < numOutputs; ++output) {
          const int outSlot = slot.wiring.outputSlotIndices[output];
          slotOutputs[output] =
              outSlot >= 0 ? getSlotOutputArray(outSlot) : nullptr;
          if (slotOutputs[output] == nullptr) return false;
        }
        return true;
      };
      std::vector<CompilationAuditEntry> recordedAudit;
      for (int slotIndex = segment.def.startSlot;
           slotIndex <= segment.def.endSlot; ++slotIndex) {
        NativeSlot& slot = slots_[slotIndex];
        CompilationAuditEntry entry;
        entry.slotIndex = slotIndex;
        entry.opName = slot.ident.opName;
        if (!slotRecordsDeviceWork(slot)) {
          entry.isNativeHandled = true;
          entry.reason = "metadata alias; no emitted device dispatch";
          recordedAudit.push_back(std::move(entry));
          continue;
        }
        // The plan-wide descriptor: the central kernelspec describes THIS
        // call's live slot wiring once; both lanes consume the same value.
        kernelspec::SlotDescriptor described = kernelspec::describeSlot(
            slotDevices[static_cast<size_t>(slotIndex - segment.def.startSlot)],
            slots_, slotIndex, numSlots_, outputSlots_, totalOutputSlots_,
            externalArrays, numExt);
        // The plan's artifact policy, as describeLaneSlot stamps it for central admission.
        described.compilation = GraphCompilationPolicy{runtimeCompilationAllowed_, runtimeArtifactDirectory_,
                                                       artifactOutputDirectory_};
        const kernelspec::RowDispatch runtime = kernelspec::dispatchSlot(described);
        if (!described.rejection.empty()) {
          return portableFail("record_slot_undescribed",
                              "slot " + std::to_string(slotIndex) + " op '" +
                                  slot.ident.opName + "': " + described.rejection);
        }
        if (!runtime.hasProgram()) {
          return portableFail("record_native_row",
                              "slot " + std::to_string(slotIndex) + " op '" +
                                  slot.ident.opName + "': " + runtime.nativeReason);
        }
        // Hook #4: the slot's live RandomGenerator when the central dispatch
        // declares GENERATOR runtime-state content (the same plan-bound
        // source the Vulkan recorder path passes to recordOp). The lane
        // stages the words from it at record time and re-arms them before
        // every replay; the generator advances only after a successful
        // replay (portableMarkReplayOutputs below). A drawing slot without a
        // bound generator still declines — by name, per lane.
        graph::RandomGenerator* slotRandomState = nullptr;
        for (size_t state = 0; state < runtime.runtimeState.size(); ++state) {
          if (kernelspec::runtimeStateContent(runtime, state) ==
              kernelspec::RuntimeStateContent::GENERATOR) {
            if (contextPool_ == nullptr || contextPool_[slotIndex] == nullptr) {
              return portableFail(
                  "record_runtime_state_generator_unbound",
                  "slot " + std::to_string(slotIndex) + " op '" +
                      slot.ident.opName +
                      "' declares GENERATOR content but no plan-bound "
                      "RandomGenerator exists for it");
            }
            slotRandomState = &contextPool_[slotIndex]->randomGenerator();
            break;
          }
        }
#if defined(HAVE_LEVELZERO)
        if (portableBackend == ReplayBackend::LEVEL_ZERO) {
          auto* laneHandle = dynamic_cast<LevelZeroReplayHandle*>(handle);
          if (laneHandle == nullptr) {
            return portableFail("begin_capture_failed",
                                "no Level Zero replay handle");
          }
          // Collect the live slot inputs/outputs before recording so the
          // Level Zero producer can bind the same central DispatchKernel ABI
          // that Vulkan uses; retaining these pointers in the recorder also
          // enables address/descriptor validation across refresh and replay.
          if (!collectOperands(slot)) {
            return portableFail("record_operand_collection_failed",
                                "slot " + std::to_string(slotIndex) + " op '" +
                                    slot.ident.opName + "'");
          }
          // Hook #4: the record call stages this slot's RUNTIME_STATE words
          // from the slot's live generator/IArgs (central
          // kernelspec::runtimeStateBytes inside the handle) and binds the
          // staged device buffer at the central DispatchKernel ABI index
          // (tensor inputs, then RUNTIME_STATE operands).
          // slot.wiring.inputSourceIndices/outputSlotIndices are index-
          // aligned with slotInputs/slotOutputs above (collectOperands()
          // fills slotInputs[input]/slotOutputs[output] by iterating these
          // SAME wiring arrays in order): recordSlotProgram() retains them
          // as each operand's plan-origin tag so a later
          // refreshRuntimeStateValues() can re-resolve the live array
          // instead of trusting the NDArray* captured here, which can
          // dangle once this call returns.
          if (!laneHandle->recordSlotProgram(
                  described, runtime, slotIndex, slotRandomState,
                  slotInputs.data(), static_cast<int>(slotInputs.size()),
                  slotOutputs.data(), static_cast<int>(slotOutputs.size()),
                  slot.wiring.inputSourceIndices, slot.wiring.outputSlotIndices)) {
            return portableFail("record_slot_program_failed",
                                "slot " + std::to_string(slotIndex) + ": " +
                                    laneHandle->lastRecordFailureReason());
          }
        } else
#endif
        {
          return portableFail("begin_capture_failed",
                              "no lane recorder for the selected backend");
        }
        entry.wasCompiled = true;
        entry.reason = "recorded Level Zero mutable-command program";
        recordedAudit.push_back(std::move(entry));
      }

      // Once every slot has been recorded, advance through the same
      // NEEDS_COMPILE -> CAPTURE_PENDING transition used by CUDA/Vulkan.
      if (segment.exec.segPhase.needsCompile()) {
        SegmentLifecycle::markCompiled(segment.exec, laneBackendName,
                                       segmentShapeKey);
        segment.def.shapeKeyState.markCompiled(segmentShapeKey);
      }
      if (!segment.exec.segPhase.needsCapture()) {
        return portableFail("invalid_capture_phase", "");
      }

      if (!handle->endCapture(stream) || !handle->finalize()) {
        return portableFail("capture_finalize_or_submit_failed",
                            "commit: " + recordFailureDetail());
      }
      // A segment whose device-work slots all had empty outputs records no
      // command on purpose; only an unexplained empty recording fails.
      const int committedCommands = committedCommandCount();
      if (segmentRecordsDeviceWork && committedCommands <= 0) {
        return portableFail("capture_finalize_or_submit_failed",
                            "segment recorded " +
                                std::to_string(committedCommands) +
                                " commands");
      }
      // First replay: the capture executes THIS call's work, exactly like the
      // Vulkan capture's immediate replay.
      if (!handle->replay(stream)) {
        return portableFail("capture_finalize_or_submit_failed",
                            "first replay failed");
      }
      // Hook #4: the capture's first replay just drew with the words staged
      // at record time; publish the post-success generator advance so the
      // NEXT replay requires a fresh refresh (never a stale draw).
      portableMarkReplayOutputs();
      handle->snapshotExternalAddresses(externalArrays, numExt);

      const LongType inputAddressKey = computeSegmentInputAddrKeyPortable(
          segment, externalArrays, numExt);
      const LongType slotAddressHash = static_cast<LongType>(
          dsp::computeSegmentSlotAddrHash(
              slots_, numSlots_, outputSlots_, segment.def.startSlot,
              segment.def.endSlot, totalOutputSlots_,
              [](NDArray* array) -> void* {
                return array != nullptr && array->dataBuffer() != nullptr
                           ? array->dataBuffer()->special()
                           : nullptr;
              }));
      SegmentLifecycle::markCaptured(segment.exec, inputAddressKey, 0,
                                     slotAddressHash, laneBackendName);
      segment.compilationAudit = std::move(recordedAudit);
      recordBackendExecution(segment);
      segment.exec.cachedShapeKey = segmentShapeKey;
      segment.exec.lastReplayExecCount = executeCount_;
      totalGraphReplays_++;
      dspSegIncrementExecCount(segment,
                               "portable-command-list-capture-replay");
      usedGraph = true;
      return Status::OK;
#else
      // The capability matrix cannot report an executable LEVEL_ZERO lane
      // without the handle's translation unit (the factory gates
      // handleAvailable on these same macros), so this branch is unreachable
      // in a consistent build; execute slot-by-slot rather than guess.
      (void)portableBackend;
      return runSlotBySlotOnLaunchStream("portable_replay_lane_unavailable",
                                         "portable_replay_lane_sbs",
                                         "portable_replay_lane_unavailable_sbs");
#endif
    }
  }

  // ── 1b. EMULATED_REPLAY backend — dispatch BEFORE terminal outcome check.
  // EMULATED_REPLAY manages its own lifecycle (WARMUP → CAPTURING → SEALED)
  // and sets outcome=ZERO_KERNEL_SBS when sealing. If the terminal outcome
  // check fires first, it bypasses executeSegmentEmulatedReplay entirely,
  // routing through executeSegmentSlotBySlot with SBS_ON_LC_STREAM (no staging,
  // raw ext arrays). This causes view-producer slots to wrap the raw
  // placeholder DataBuffer instead of the staging buffer. When the placeholder
  // is closed between executions, the view's DataBuffer becomes invalid and
  // getSlotOutput returns null.
  if (seg.def.selectedBackend == SelectedBackend::EMULATED_REPLAY) {
    auto status = executeSegmentEmulatedReplay(seg, externalArrays, numExt, stream);
    usedGraph = (status == Status::OK);
    return status;
  }

  // ── 2. Terminal outcomes — permanent slot-by-slot ───────────────────────
  // V4: ZERO_KERNEL_SBS must only appear on SEALED segments — lifecycle methods
  // enforce this invariant. If we see it on a non-sealed segment, the lifecycle
  // was bypassed somewhere.
  if (seg.exec.outcome == SegmentExecOutcome::ZERO_KERNEL_SBS && !seg.exec.segPhase.isSealed()) {
    DSP_THROW_SEG(EXECUTE, seg.def.startSlot,
        "DISPATCH VALIDATION: seg[%d-%d] outcome=ZERO_KERNEL_SBS but phase=%s",
        seg.def.startSlot, seg.def.endSlot, seg.exec.segPhase.displayName());
  }

  // Terminal outcomes (ZERO_KERNEL_SBS, NOT_FUSIBLE, COMPILE_FAILED) will
  // NEVER do graph replay. Route through performPreReplaySync with
  // SBS_ON_LC_STREAM — H2D only, no staging, no cross-stream.
  if (isTerminalOutcome(seg.exec.outcome)) {
    if ((precompiledExecutionRequired || completeLoweringRequired) &&
        seg.exec.outcome != SegmentExecOutcome::ZERO_KERNEL_SBS) {
      return rejectUnloweredExecution("terminal_backend_outcome");
    }
    DSP_DIAG(EXECUTE,
             "dispatchSegment: seg[%d-%d] terminal outcome=%s — direct SBS (no staging)",
             seg.def.startSlot, seg.def.endSlot,
             segmentExecOutcomeName(seg.exec.outcome));
    return runSlotBySlotOnLaunchStream("terminal", "terminal_sbs", "terminal_outcome_sbs");
  }

  // ── 0. Unified sync + staging — for graph-capable paths only ───────────
  // Set ExecTarget to GRAPH_REPLAY for all graph-capable segments. The
  // specific target may be refined downstream (GRAPH_CAPTURE for pending
  // segments), but GRAPH_REPLAY is the correct default for sealed segments
  // entering graph replay, and for PENDING segments the staging is still
  // needed in case capture fires this step.
  {
    auto* execCtx = static_cast<PlanExecutionContext*>(activeExecCtx_);
    if (execCtx != nullptr) {
      execCtx->execTarget = ExecTarget::GRAPH_REPLAY;
    }
  }

  if (!externalInputIsVariable_.empty()) {
    for (int i : cachedVariableExtIndices_) {
      if (i >= 0 && i < numExt && externalArrays[i] != nullptr) {
        DSP_LIFECYCLE_EVENT(executeCount_, seg.def.startSlot, "DISPATCH_EXT_PRE_SYNC", externalArrays[i]);
      }
    }
  }

  // ADR-0145: validate EXTERNAL_INPUT runtime guards (index bounds, band bounds, KV window)
  // on the caller's raw externalArrays BEFORE performPreReplaySync substitutes staging buffers
  // (whose host copies remain at capture/warmup values while STAGING_D2D updates only device
  // memory). Refuses host-actual violations before any H2D/staging/launch work occurs.
  if (seg.exec.outcome == SegmentExecOutcome::GRAPH_REPLAY && seg.exec.segPhase.isSealed()) {
    const Status guardStatus = checkExternalInputRuntimeGuardsForReplay(seg, externalArrays, numExt);
    if (guardStatus != Status::OK) return guardStatus;
  }

  DspStagingSyncResult syncResult =
      performPreReplaySync(externalArrays, numExt, stream, "dispatchSegment");
  // A segment fed only by constants or in-plan producers (eye, zeros, ...) has
  // no external inputs; NOT_REQUIRED then hands back the caller's null array.
  if (!syncResult.ok() ||
      (numExt > 0 && syncResult.effectiveExternals == nullptr)) {
    DSP_DIAG(EXECUTE,
             "dispatchSegment: input staging failed status=%d cudaError=%d — aborting",
             static_cast<int>(syncResult.status), syncResult.cudaError);
    recordPlanFailureIfMissing(
        Status::KERNEL_FAILURE,
        "graph input staging failed for segment [" +
            std::to_string(seg.def.startSlot) + "-" +
            std::to_string(seg.def.endSlot) + "]: syncStatus=" +
            std::to_string(static_cast<int>(syncResult.status)) +
            ", deviceError=" + std::to_string(syncResult.cudaError));
    return Status::KERNEL_FAILURE;
  }
  externalArrays = syncResult.effectiveExternals;

  if (!externalInputIsVariable_.empty()) {
    for (int i : cachedVariableExtIndices_) {
      if (i >= 0 && i < numExt && externalArrays[i] != nullptr) {
        DSP_LIFECYCLE_EVENT(executeCount_, seg.def.startSlot, "DISPATCH_EXT_POST_SYNC", externalArrays[i]);
      }
    }
  }

  // ── 3. Sealed with GRAPH_REPLAY — steady-state replay ──────────────────
  if (seg.exec.outcome == SegmentExecOutcome::GRAPH_REPLAY &&
      seg.exec.segPhase.isSealed()) {
    usedGraph = true;
    return executeBackend();
  }

  // ── 4. OOM deferred — check retry window ───────────────────────────────
  if (seg.exec.outcome == SegmentExecOutcome::OOM_DEFERRED) {
    if (precompiledExecutionRequired || completeLoweringRequired) {
      return rejectUnloweredExecution("oom_deferred");
    }
    if (seg.exec.segPhase.oomRetryPending &&
        seg.exec.executionCount >= seg.exec.segPhase.oomRetryAfterExec) {
      SegmentLifecycle::markOomRetryFiring(seg.exec, seg.def.startSlot, seg.def.endSlot);
      // Fall through to PENDING handling below
    } else {
      DSP_DIAG(EXECUTE,
               "dispatchSegment: seg[%d-%d] OOM deferred, waiting for retry (exec=%d retryAfter=%d)",
               seg.def.startSlot, seg.def.endSlot,
               seg.exec.executionCount, seg.exec.segPhase.oomRetryAfterExec);

      // Some graph backends request an additional platform replay handle.
      // Preserve and execute their lowered artifact while capture is deferred.
      if (seg.def.selectedBackend == SelectedBackend::GRAPH_BACKEND &&
          seg.resolvedGraphBackendPolicy.requiresPlatformReplayHandle &&
          seg.resolvedGraphBackend != nullptr) {
        DSP_DIAG(EXECUTE,
                 "dispatchSegment: seg[%d-%d] using compiled backend=%s while graph capture is deferred",
                 seg.def.startSlot, seg.def.endSlot,
                 seg.exec.compiledByBackend.c_str());
        return executeBackend();
      }

      SyncOverride oomSync(*this, "oom_deferred_sbs");
      return executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
    }
  }

  // ── 5. PENDING — still building (warmup/compile/capture) ───────────────
  // Note: EMULATED_REPLAY is handled above in step 1b, before terminal outcomes.

  if (platformShouldUseGraph(seg)) {
    return executeBackend();
  }

  // ADR-0144: a GRAPH_BACKEND segment carrying a data-dependent output
  // extent (where/where_np 1-input coordinate form, unique,
  // unique_with_counts, listdiff, ...) is permanently excluded from real
  // CUDA-graph capture by platformShouldUseGraph() above
  // (rangeHasDataDependentExtent), but an opted-in backend
  // (GraphBackendPlanningPolicy::supportsDataDependentExtents, e.g. Triton)
  // can still execute it directly, uncaptured, every call -- the same
  // compiled-but-not-replayed lane OpenVINO already uses on CPU via
  // executeSegmentWithGraphBackend()/executeSegmentWithSpecificBackend().
  // Without this branch the segment falls through to native slot-by-slot
  // below, silently bypassing the compiled backend this ADR exists to use.
  // Only a segment a backend admitted (isCapturable, set by buildSegments
  // from isSlotBackendEligible) is such a segment. A live gap no candidate
  // admits (an op with no lane program, e.g. non_max_suppression) is
  // uncapturable by construction and runs natively below like every other
  // uncapturable segment; the strict-mode fallback check there exempts it
  // for the same reason.
  if (seg.def.selectedBackend == SelectedBackend::GRAPH_BACKEND &&
      seg.def.isCapturable && seg.def.rangeHasDataDependentExtent) {
    DspExecutionResult ddExtentResult = executeSegmentWithGraphBackend(
        seg, externalArrays, numExt, stream);
    if (ddExtentResult.ok()) {
      usedGraph = (seg.resolvedGraphBackend != nullptr);
      return Status::OK;
    }
    DSP_DIAG(BACKEND,
             "dispatchSegment: data-dependent-extent GRAPH_BACKEND seg[%d-%d] "
             "failed status=%d (ADR-0144); post-start failover is forbidden",
             seg.def.startSlot, seg.def.endSlot,
             static_cast<int>(ddExtentResult.status));
    return ddExtentResult.status;
  }

  // Slot-by-slot fallback — SyncOverride for warmup sync. Backends that require
  // complete lowering may still execute backend-owned native ranges, but an
  // unresolved plan segment must never escape through this top-level path.
  // A backend's verification bypass (tritonSkipKernels) is not such an escape:
  // execute() already made slot-by-slot this execute's mode on purpose, while
  // modeContract still describes the plan's strict mode.
  const bool strictGraphFallbackViolation =
      !modeContract.allowsFallback &&
      planLifecycle_.isInFrozenOrReplayState() && seg.def.isCapturable &&
      !isTerminalOutcome(seg.exec.outcome) &&
      !getResolvedGraphBackendExecutionPolicy().bypassCompiledExecution;
  if (strictGraphFallbackViolation && !completeLoweringRequired) {
    return rejectUnloweredExecution("strict_graph_mode_fallback");
  }
  if (completeLoweringRequired) {
    // Each candidate's own decline reason, from the one admission predicate (graphBackendAdmitsSegment) every
    // placement asks -- as the post-start cascade records its `reasons` -- so the failure names why each lane declined
    // (a lane-program slot's slotRejection, a RowGraph's own decline) instead of the bare category.
    std::string declined;
    graphBackendAdmitsSegment(seg.def, makeSegmentGraphBackendRequest(seg), segmentGraphBackendCandidates(seg),
                              slots_, nullptr, &declined);
    const std::string reason = declined.empty() ? std::string("no_backend_admitted_segment")
                                                : "no_backend_admitted_segment: " + declined;
    return rejectUnloweredExecution(reason.c_str());
  }
  SegmentLifecycle::initSegmentPhase(seg.exec, seg.def.startSlot, seg.def.endSlot);
  {
    SyncOverride warmupSync(*this, "sbs_warmup");
    return executeSegmentSlotBySlot(seg, externalArrays, numExt, stream);
  }
}

Status NativeDynamicShapePlan::phaseReplay(NDArray** externalInputs, int numExternalInputs,
                                           void* stream, PhaseExecutionStats* stats) {
  DSP_DIAG(EXECUTE, "phaseReplay: BEGIN segments=%d extInputs=%d frozen=%d phase=%s execCount=%d",
           (int)segments_.size(), numExternalInputs, planLifecycle_.isShapesFrozen() ? 1 : 0,
           planLifecycle_.displayName(), executeCount_);

  // Sync policy is contract-driven via needsSync() — no mutable state to set.
  // ModeContract.forcesSyncOnFrozen is checked by needsSync() at each slot.
  {
    auto contract = ModeContract::forMode(graphExecutionMode_);
    DSP_DIAG(STREAM_SYNC,
             "phaseReplay sync policy: needsSync=%s reason=%s "
             "contract[forcesSyncOnFrozen=%d forceSyncDuringCapture=%d] "
             "mode=%s frozen=%d overrideDepth=%d execCount=%d",
             needsSync() ? "YES" : "NO", syncReason(),
             (int)contract.forcesSyncOnFrozen, (int)contract.forceSyncDuringCapture,
             ModeContract::modeName(static_cast<int>(graphExecutionMode_)), (int)planLifecycle_.isShapesFrozen(),
             syncOverrideDepth_, executeCount_);
  }

  // Mode contract validation moved to dispatchSegment() — checked per-segment.

  long long graphReplayUs = 0, slotBySlotUs = 0;
  int graphReplaySegs = 0, slotBySlotSegs = 0, graphReplaySlots = 0, slotBySlotSlots = 0;
  int cfLoopIterations = 0;
  cfLoopBackStep_ = -1;  // Reset at start of execution
  // Dead flags are reset once per execution, here and in phaseWarmup, not per segment: a Switch's
  // dead branch in one segment must reach the ops of later segments. Every execution runs one of
  // the two, the steady-state path (executeSteadyState) included.
  if (hasControlFlow_) dspResetDeadFlags(slots_, numSlots_, slotIsDead_, slotIsDeadSize_);

  using Clock = std::chrono::high_resolution_clock;
  auto* runAccounting = static_cast<PlanExecutionContext*>(activeExecCtx_);
  const bool profileReplaySegs =
      DSP_DIAG_ENABLED(TIMING) && dspDiagLevel() == DSP_LEVEL_FULL &&
      (executeCount_ == 1 || executeCount_ == 4);
  struct ReplaySegSample {
    int startSlot = 0;
    int endSlot = 0;
    const char* backend = "sbs";
    bool usedGraph = false;
    long long us = 0;
  };
  std::vector<ReplaySegSample> replaySegSamples;
  if (profileReplaySegs) replaySegSamples.reserve(segments_.size());

  const bool usePlanWarmupAncestors =
      executeCount_ == 0 && !hasControlFlow_ && slotLiveness_ != nullptr &&
      slotLiveness_->producerStep != nullptr &&
      slotLiveness_->totalOutputSlots == totalOutputSlots_ && numSlots_ >= 16;
  dsp::PlanWarmupAncestorsGuard planWarmupAncestorsGuard(
      this, slots_, numSlots_,
      usePlanWarmupAncestors ? slotLiveness_->producerStep : nullptr,
      totalOutputSlots_, usePlanWarmupAncestors);

  for (size_t segIdx = 0; segIdx < segments_.size(); segIdx++) {
    auto& segment = segments_[segIdx];
    const SegmentRunProbe runProbe(segment, totalGraphReplays_);
    if (runAccounting != nullptr) runAccounting->segmentDispatchSkipped = false;
    // One run per dispatch of this segment; a dispatch that skipped it is none.
    auto countDispatch = [&](Status status) {
      if (runAccounting == nullptr) return;
      if (status == Status::OK && runAccounting->segmentDispatchSkipped) return;
      runProbe.count(runAccounting, segment, totalGraphReplays_, status);
    };
    if (!platformBindSegmentDevice(segment)) {
      recordPlanFailureIfMissing(
          Status::KERNEL_FAILURE,
          "phaseReplay could not bind segment [" +
              std::to_string(segment.def.startSlot) + "-" +
              std::to_string(segment.def.endSlot) + "] to its target device");
      countDispatch(Status::KERNEL_FAILURE);
      return Status::KERNEL_FAILURE;
    }
    auto migrationStatus = platformMigrateSegmentInputs(segment, externalInputs, numExternalInputs);
    if (migrationStatus != Status::OK) {
      // ErrorReference is device-context-local. Preserve the target-device cause
      // before cleanup restores the primary device and hides that reference.
      const char* message = LaunchContext::defaultContext()->errorReference()->errorMessage();
      const std::string detail = message != nullptr && message[0] != '\0'
          ? message : "Segment input migration failed without backend detail";
      platformCleanupMigratedInputs();
      platformRestoreSegmentDevice();
      recordPlanFailureIfMissing(migrationStatus, detail);
      countDispatch(migrationStatus);
      return migrationStatus;
    }

    auto tSegStart = (executionTimingEnabled_ || profileReplaySegs) ? Clock::now() : Clock::time_point{};
    bool segUsedGraph = false;
    int segSlots = segment.def.endSlot - segment.def.startSlot + 1;

    // Consolidated dispatch — single entry point for all segment execution.
    Status dispatchStatus = Status::OK;
    try {
      dispatchStatus = dispatchSegment(segment, externalInputs, numExternalInputs,
                                       stream, segUsedGraph);
      if (executeCount_ == 0) {
        resetBuildSegmentsLiveMemoEntries();
      }
    } catch (...) {
      const std::exception_ptr dispatchFailure = std::current_exception();
      try {
        platformCleanupMigratedInputs();
      } catch (const std::exception& error) {
        DSP_DIAG(MEMORY,
                 "phaseReplay dispatch cleanup failed for seg[%d-%d]: %s",
                 segment.def.startSlot, segment.def.endSlot, error.what());
      } catch (...) {
        DSP_DIAG(MEMORY,
                 "phaseReplay dispatch cleanup failed for seg[%d-%d]",
                 segment.def.startSlot, segment.def.endSlot);
      }
      platformRestoreSegmentDevice();
      std::rethrow_exception(dispatchFailure);
    }

    // ADR-0151 section 3: compiled-lane execution ledger. Fires once per segment
    // dispatch, covering both the first (build/capture) execution and every
    // later CUDA-graph replay of this same segment -- replay re-runs no host op
    // code (see memory note "Replay has no host side-channels"), so this
    // host-side dispatch site is the only place that can credit a replayed op.
    // SLOT_BY_SLOT segments run every op through DeclarableOp::execute()
    // directly, which already records it as a native-lane cell; skip them here
    // so the same execution is never counted twice. The frozen/monolithic fast
    // path in execute()/executeSteadyState() bypasses dispatchSegment() (and
    // this hook) entirely when one captured graph covers the whole plan --
    // that early return credits every segment itself, via the same shared
    // recordSegmentLedgerCells()/resolveLedgerLane() this call site uses.
    // EMULATED_REPLAY gets the identical skip: it re-runs executeSlot() ->
    // DeclarableOp::execute() every call (already native-recorded) and has no
    // registered compiled lane (laneBackendNames() only ever learns a real
    // GraphBackend's display name), so resolveLedgerLane() would otherwise
    // invent an unregistered "emulated_replay" pseudo-lane the census never
    // builds a cell matrix for (ADR-0151 section 3).
    const std::string ledgerLane =
        (sd::coverage::ledgerEnabled() && segment.def.selectedBackend != SelectedBackend::SLOT_BY_SLOT &&
         segment.def.selectedBackend != SelectedBackend::EMULATED_REPLAY)
            ? resolveLedgerLane(segment.exec.compiledByBackend)
            : std::string();
    // Empty lane == the segment declined and its slots ran (and recorded) as native.
    if (!ledgerLane.empty()) {
      const std::string& lane = ledgerLane;
      const bool segmentFailed = dispatchStatus != Status::OK && dispatchStatus != Status::MAYBE;
      const std::string failureMessage = !segmentFailed ? std::string()
          : ("segment [" + std::to_string(segment.def.startSlot) + "-" +
             std::to_string(segment.def.endSlot) +
             "] dispatch failed with status " + std::to_string(static_cast<int>(dispatchStatus)));
      recordSegmentLedgerCells(this, slots_, segment.def.startSlot, segment.def.endSlot, lane,
                                segmentFailed, failureMessage, externalInputs, numExternalInputs,
                                segment.compilationAudit);
    }

    if (dispatchStatus == Status::MAYBE &&
        !segment.exec.captureRehomePending &&
        segment.exec.captureRehomeSourceDevice >= 0 &&
        segment.exec.captureRehomeTargetDevice >= 0) {
      // The source-device capture preflight requested a different runtime
      // ordinal. The source dispatch has returned, so it is now safe to change
      // the segment placement and install the target device's own stream/TLS.
      const int sourceDevice = segment.exec.captureRehomeSourceDevice;
      const int targetDevice = segment.exec.captureRehomeTargetDevice;
      std::vector<int> originalTargets;
      originalTargets.reserve(static_cast<size_t>(segSlots));
      for (int s = segment.def.startSlot; s <= segment.def.endSlot; s++) {
        originalTargets.push_back(slots_[s].targetDeviceId);
      }

      // Retire only the source dispatch's transient input copies before switching.
      try {
        platformCleanupMigratedInputs();
      } catch (...) {
        segment.exec.captureRehomeSourceDevice = -1;
        segment.exec.captureRehomeTargetDevice = -1;
        platformRestoreSegmentDevice();
        throw;
      }
      platformRestoreSegmentDevice();

      for (int s = segment.def.startSlot; s <= segment.def.endSlot; s++) {
        slots_[s].targetDeviceId = targetDevice;
      }
#if defined(SD_CUDA) || (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN)
      dspBumpPlacementEpoch();
#endif
      segment.exec.captureRehomePending = true;
      segment.exec.captureRehomeCommitted = false;

      auto rollbackRehome = [&]() noexcept {
        try {
          // First synchronize the candidate stream and restore slot publications.
          // Migration retirement is deferred; destroying the graph next releases
          // its address pins before those staged buffers can be drained.
          platformCleanupMigratedInputs();
          if (segment.exec.replayHandle != nullptr)
            platformCleanupSegmentForRebuild(segment);
        } catch (const std::exception& error) {
          safeSetErrorContext(1, error.what());
          DSP_DIAG(MEMORY,
                   "CAPTURE_DEVICE_REHOME_ROLLBACK: cleanup failed for seg[%d-%d]: %s",
                   segment.def.startSlot, segment.def.endSlot, error.what());
        } catch (...) {
          safeSetErrorContext(1, "DSP capture device rehome: rollback cleanup failed");
          DSP_DIAG(MEMORY,
                   "CAPTURE_DEVICE_REHOME_ROLLBACK: cleanup failed for seg[%d-%d]",
                   segment.def.startSlot, segment.def.endSlot);
        }
        for (int i = 0; i < segSlots && i < static_cast<int>(originalTargets.size()); i++) {
          slots_[segment.def.startSlot + i].targetDeviceId = originalTargets[i];
        }
#if defined(SD_CUDA) || (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN)
        dspBumpPlacementEpoch();
#endif
        segment.exec.captureRehomePending = false;
        segment.exec.captureRehomeCommitted = false;
        segment.exec.captureRehomeSourceDevice = -1;
        segment.exec.captureRehomeTargetDevice = -1;
        platformRestoreSegmentDevice();
      };

      if (!platformBindSegmentDevice(segment)) {
        rollbackRehome();
        recordPlanFailureIfMissing(
            Status::KERNEL_FAILURE,
            "phaseReplay could not bind capture-rehome candidate runtime device " +
                std::to_string(targetDevice) + " for segment [" +
                std::to_string(segment.def.startSlot) + "-" +
                std::to_string(segment.def.endSlot) + "]");
        countDispatch(Status::KERNEL_FAILURE);
        return Status::KERNEL_FAILURE;
      }
      Status rehomeMigrationStatus = Status::KERNEL_FAILURE;
      try {
        rehomeMigrationStatus =
            platformMigrateSegmentInputs(segment, externalInputs, numExternalInputs);
      } catch (...) {
        rollbackRehome();
        throw;
      }
      if (rehomeMigrationStatus != Status::OK) {
        rollbackRehome();
        countDispatch(rehomeMigrationStatus);
        return rehomeMigrationStatus;
      }

      DSP_DIAG(MULTI_DEVICE,
               "CAPTURE_DEVICE_REHOME_DISPATCH: seg[%d-%d] runtimeDevice %d -> %d",
               segment.def.startSlot, segment.def.endSlot, sourceDevice, targetDevice);
      try {
        dispatchStatus = dispatchSegment(segment, externalInputs, numExternalInputs,
                                         stream, segUsedGraph);
      } catch (...) {
        rollbackRehome();
        throw;
      }
      if (dispatchStatus != Status::OK || !segment.exec.captureRehomeCommitted) {
        const Status failure = dispatchStatus == Status::OK ||
                                       dispatchStatus == Status::MAYBE
            ? Status::KERNEL_FAILURE : dispatchStatus;
        rollbackRehome();
        if (failure == Status::KERNEL_FAILURE) {
          recordPlanFailureIfMissing(
              failure,
              "capture rehome did not commit for segment [" +
                  std::to_string(segment.def.startSlot) + "-" +
                  std::to_string(segment.def.endSlot) + "] on runtime device " +
                  std::to_string(targetDevice));
        }
        countDispatch(failure);
        return failure;
      }
    }

    countDispatch(dispatchStatus);
    if (dispatchStatus != Status::OK) {
      platformCleanupMigratedInputs();
      platformRestoreSegmentDevice();
      return dispatchStatus;
    }

    if (executionTimingEnabled_ || profileReplaySegs) {
      auto segUs = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - tSegStart).count();
      if (executionTimingEnabled_) {
        if (segUsedGraph) {
          graphReplayUs += segUs;
          graphReplaySegs++;
          graphReplaySlots += segSlots;
        } else {
          slotBySlotUs += segUs;
          slotBySlotSegs++;
          slotBySlotSlots += segSlots;
        }
      }
      if (profileReplaySegs) {
        const char* bName = "sbs";
        if (segUsedGraph) {
          bName = !segment.exec.compiledByBackend.empty() ? segment.exec.compiledByBackend.c_str() : "graph";
        }
        replaySegSamples.push_back(
            ReplaySegSample{segment.def.startSlot, segment.def.endSlot, bName, segUsedGraph, segUs});
      }
    }

    platformCleanupMigratedInputs();
    if (segment.exec.captureRehomeCommitted) {
      // Capture committed target-device publications. Rebuild the complete
      // ownership relation graph before the next segment can consume these
      // outputs, then move frozen pins/snapshots off the source allocations.
      if (slotOwnership_ != nullptr && outputSlots_ != nullptr) {
        for (int i = 0; i < totalOutputSlots_; i++) slotOwnership_[i].reset();
        for (int i = 0; i < totalOutputSlots_; i++) {
          if (outputSlots_[i] == nullptr) continue;
          classifyAndUpdateOwnership(
              slotOwnership_[i], outputSlots_[i], i,
              externalInputs, numExternalInputs,
              outputSlots_, totalOutputSlots_, slotOwnership_);
        }
      }
      for (int s = segment.def.startSlot; s <= segment.def.endSlot && s < numSlots_; s++) {
        NativeSlot& slot = slots_[s];
        if (slot.frozenOutputPtrs.empty()) continue;
        for (int o = 0; o < slot.wiring.numOutputs &&
                        o < static_cast<int>(slot.frozenOutputPtrs.size()); o++) {
          const int outputSlot = slot.wiring.outputSlotIndices[o];
          if (outputSlot < 0 || outputSlot >= totalOutputSlots_) continue;
          NDArray* output = outputSlots_[outputSlot];
          slot.frozenOutputPtrs[o] =
              output != nullptr && output->dataBuffer() != nullptr
                  ? output->dataBuffer()->primary() : nullptr;
        }
      }
      if (planLifecycle_.isInFrozenOrReplayState() ||
          hasTrackedPlanFrozenRefs(frozenProtectedRefBuffers_, frozenOutputRefBuffers_)) {
        // executeSteadyState reaches here without refreshing the protected set,
        // which can still name a previous call's buffer that the caller has
        // freed. Pin only the protected buffers this call passed in.
        std::unordered_set<DataBuffer*> currentProtected;
        for (DataBuffer* db : protectedWeightBuffers_) {
          if (isRecordedExternalBuffer(db)) currentProtected.insert(db);
        }
        replacePlanFrozenRefsForCurrentState(
            this, "phaseReplayCaptureRehome", slots_, numSlots_, currentProtected,
            callerPlaceholderBuffers(lastExternalInputRecords_, externalInputIsPlaceholder_,
                                 placeholderStagingBuffers_, numExternalInputs_,
                                 deviceStagingBuffers_),
            outputSlots_, totalOutputSlots_, frozenProtectedRefBuffers_, frozenOutputRefBuffers_);
      }
      if (frozenSnapshot_.valid) frozenSnapshot_.clear();
      segment.exec.captureRehomeCommitted = false;
      segment.exec.captureRehomeSourceDevice = -1;
      segment.exec.captureRehomeTargetDevice = -1;
    }
    auto postStatus = platformCheckPostSegment(segment);
    // Multi-GPU sharding: restore the plan-primary device + execution TLS after a secondary
    // segment (no-op for single-GPU / primary segments). Must run before the next segment binds.
    platformRestoreSegmentDevice();
    if (postStatus != Status::OK) return postStatus;

    // ── Control flow loop restart ───────────────────────────────────────
    // executeSegmentSlotBySlot stops after a loop's last NextIteration when the loop's
    // predicate held, prepares the dead flags for its next pass, and records the loop's first
    // Merge. That Merge starts a segment (buildSegments); the pass resumes there.
    if (cfLoopBackStep_ >= 0) {
      cfLoopIterations++;
      if (cfLoopIterations >= MAX_LOOP_ITERATIONS) {
        DSP_DIAG(EXECUTE, "loop iteration limit (%d) reached at cfLoopBackStep_=%d",
                 MAX_LOOP_ITERATIONS, cfLoopBackStep_);
        return Status::VALIDATION;
      }
      const int restartSegment = segmentStartingAt(segments_, cfLoopBackStep_);
      if (restartSegment < 0) {
        recordPlanFailureIfMissing(
            Status::BAD_GRAPH,
            "no segment starts at the restarted loop's first Merge (slot " +
                std::to_string(cfLoopBackStep_) + ")");
        return Status::BAD_GRAPH;
      }
      cfLoopBackStep_ = -1;
      segIdx = static_cast<size_t>(restartSegment) - 1; // incremented by the for-loop
      continue;
    }

    // Trace slot reporting (GPU only)
    platformTraceSlotValues(segment, stream, executeCount_);

    // NaN detection follows the backend-neutral compiled-execution verify gate.
    auto* activeExecutionContext =
        static_cast<PlanExecutionContext*>(activeExecCtx_);
    if ((planLifecycle_.isShapesFrozen() || planLifecycle_.isReplaying()) &&
        activeExecutionContext != nullptr &&
        activeExecutionContext->verifyCompiledExecutionEnabled) {
      bool nanDetected = false;
      for (int stepIdx = segment.def.startSlot; stepIdx <= segment.def.endSlot && !nanDetected; stepIdx++) {
        auto& slot = slots_[stepIdx];
        for (int o = 0; o < slot.wiring.numOutputs && !nanDetected; o++) {
          int si = slot.wiring.outputSlotIndices[o];
          if (si < 0 || si >= totalOutputSlots_ || outputSlots_[si] == nullptr) continue;
          auto* arr = outputSlots_[si];
          auto* db = arr->dataBuffer();
          if (db == nullptr || sd::graph::dspBuffer(arr) == nullptr || arr->lengthOf() == 0) continue;
          bool dbClosed = db->isClosed();
          if (dbClosed) {
            DSP_DIAG_SLOT(VERIFY, stepIdx, slot.ident.opName.c_str(),
                    "NaN_CLOSED_DB seg[%d-%d] outSlot=%d DataBuffer CLOSED! "
                    "frozenConst=%d shapeStatic=%d execCount=%d",
                    segment.def.startSlot, segment.def.endSlot, si,
                    slot.frozenConstantSlot() ? 1 : 0, slot.shapeCache.shapeStatic ? 1 : 0, executeCount_);
            continue;
          }
          DSP_DIAG_SLOT(VERIFY, stepIdx, slot.ident.opName.c_str(),
                  "NaN_CHECK_METADATA seg[%d-%d] output[%d]=%d usedGraph=%d "
                  "execCount=%d len=%lld hasReplay=%d frozenConst=%d shapeStatic=%d "
                  "asyncValues=true",
                  segment.def.startSlot, segment.def.endSlot, o, si,
                  segUsedGraph ? 1 : 0, executeCount_, (long long)arr->lengthOf(),
                  segment.exec.replayHandle != nullptr ? 1 : 0,
                  slot.frozenConstantSlot() ? 1 : 0, slot.shapeCache.shapeStatic ? 1 : 0);
        }
      }
    }
  }

  // Pool management and output copying are handled by execute() — no duplication here.

  // Timing breakdown
  if (executionTimingEnabled_) {
    DSP_DIAG(TIMING, "replay: graph=%lldus(%d segs/%d slots) sbs=%lldus(%d segs/%d slots)",
             graphReplayUs, graphReplaySegs, graphReplaySlots,
             slotBySlotUs, slotBySlotSegs, slotBySlotSlots);
  }
  if (profileReplaySegs && !replaySegSamples.empty()) {
    long long totalUs = 0;
    std::unordered_map<std::string, std::pair<long long, int>> byBackend;
    for (const auto& s : replaySegSamples) {
      totalUs += s.us;
      auto& agg = byBackend[s.backend];
      agg.first += s.us;
      agg.second += 1;
    }
    std::string bSummary;
    for (const auto& kv : byBackend) {
      if (!bSummary.empty()) bSummary += " ";
      char buf[96];
      std::snprintf(buf, sizeof(buf), "%s=%.2fms(%d)", kv.first.c_str(), kv.second.first / 1000.0, kv.second.second);
      bSummary += buf;
    }
    DSP_DIAG(TIMING, "replay_seg_profile SUMMARY exec=%d segs=%zu total_ms=%.2f | %s",
             executeCount_, replaySegSamples.size(), totalUs / 1000.0, bSummary.c_str());
    std::sort(replaySegSamples.begin(), replaySegSamples.end(),
              [](const ReplaySegSample& a, const ReplaySegSample& b) { return a.us > b.us; });
    const size_t topN = std::min<size_t>(replaySegSamples.size(), 20);
    for (size_t i = 0; i < topN; ++i) {
      const auto& s = replaySegSamples[i];
      const char* firstOp = (s.startSlot >= 0 && s.startSlot < numSlots_) ? slots_[s.startSlot].ident.opName.c_str() : "?";
      const char* lastOp = (s.endSlot >= 0 && s.endSlot < numSlots_) ? slots_[s.endSlot].ident.opName.c_str() : "?";
      DSP_DIAG(TIMING, "replay_seg_profile TOP[%zu] seg=[%d-%d] (%d ops) backend=%s ms=%.3f (%s..%s)",
               i, s.startSlot, s.endSlot, s.endSlot - s.startSlot + 1, s.backend, s.us / 1000.0, firstOp, lastOp);
    }
  }

  if (stats != nullptr) {
    stats->graphReplayUs = graphReplayUs;
    stats->slotBySlotUs = slotBySlotUs;
    stats->graphReplaySegs = graphReplaySegs;
    stats->slotBySlotSegs = slotBySlotSegs;
    stats->graphReplaySlots = graphReplaySlots;
    stats->slotBySlotSlots = slotBySlotSlots;
  }

  // No mutable sync state to reset — needsSync() is computed from contract + state.

  return Status::OK;
}

void NativeDynamicShapePlan::updateRuntimeIArgs(int slotIndex, const std::vector<LongType>& liveIArgs) {
  if (liveIArgs.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
    THROW_EXCEPTION("runtime IArgs exceed the native invocation count range");
  const int offsets[] = {0, static_cast<int>(liveIArgs.size())};
  updateRuntimeIArgs(nullptr, 1, &slotIndex, offsets, offsets[1], liveIArgs.data());
}

void NativeDynamicShapePlan::updateRuntimeIArgs(Context* invocation, int count, const int* slotIndices,
                                                const int* offsets, int valueCount, const LongType* values) {
  if (activeExecCtx_ != nullptr || randomBindingDepth_ != 0)
    THROW_EXCEPTION("runtime IArgs may only be updated between plan invocations");
  if (count < 0 || count > numSlots_ || valueCount < 0 ||
      (count > 0 && (slotIndices == nullptr || offsets == nullptr)) || (valueCount > 0 && values == nullptr))
    THROW_EXCEPTION("invalid runtime IArgs invocation packet");
  if (count == 0) {
    if (valueCount != 0) THROW_EXCEPTION("runtime IArgs packet has values without slots");
    return;
  }
  if (slots_ == nullptr || offsets[0] != 0 || offsets[count] != valueCount)
    THROW_EXCEPTION("runtime IArgs packet has invalid slot storage or offsets");
  struct Update {
    int slotIndex;
    std::vector<LongType> args;
    std::vector<LongType> contextArgs;
  };
  std::vector<Update> updates;
  std::vector<NDArray*> inputs;
  for (int i = 0; i < count; ++i) {
    const int slotIndex = slotIndices[i];
    const int begin = offsets[i], end = offsets[i + 1];
    if (slotIndex < 0 || slotIndex >= numSlots_ || (i > 0 && slotIndex <= slotIndices[i - 1]) ||
        begin < 0 || end < begin || end > valueCount)
      THROW_EXCEPTION("runtime IArgs packet has invalid or repeated slot ordinals/offsets");
    const auto& before = slots_[slotIndex].args;
    if (before.numIArgs != end - begin || (before.numIArgs > 0 && before.iArgs == nullptr))
      THROW_EXCEPTION("runtime IArgs changed the compiled argument count");
    if (begin == end || std::equal(values + begin, values + end, before.iArgs)) continue;
    // Delay metadata/allocation work until a value changes. Current invocation
    // arrays supply shape information, never a previous checkout's Context.
    if (inputs.empty() && invocation != nullptr) {
      inputs.reserve(invocation->fastpath_in().size());
      for (size_t j = 0; j < invocation->fastpath_in().size(); ++j)
        inputs.push_back(invocation->array(j));
    }
    auto dispatch = kernelspec::dispatchSlot(kernelspec::DeviceProfile{}, slots_, slotIndex, numSlots_,
        outputSlots_, totalOutputSlots_, inputs.data(), static_cast<int>(inputs.size()),
        lastExternalInputShapeInfoPtrs_.data(), static_cast<int>(lastExternalInputShapeInfoPtrs_.size()));
    Update update{slotIndex, std::vector<LongType>(values + begin, values + end), {}};
    const std::string why = kernelspec::runtimeStateBindingRejection(dispatch, update.args);
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
    if (kernelspec::compilationIArgs(dispatch, update.args) != kernelspec::compilationSlotDescriptor(dispatch).iArgs)
      THROW_EXCEPTION("runtime IArgs changed the compiled source class or immutable argument schema");
    // Allocate before commit. Swapping the Context's IArgs below cannot throw
    // and does not disturb its native structural args, RNG or tensor bindings.
    if (contextPool_ != nullptr && contextPool_[slotIndex] != nullptr) update.contextArgs = update.args;
    updates.push_back(std::move(update));
  }
  // Each checkout owns SlotArgs/Contexts. Never mutate PlanDefinition, recording
  // slot metadata, a peer plan's values, pointer generations or captured graphs.
  for (auto& update : updates) {
    auto& slot = slots_[update.slotIndex];
    std::copy(update.args.begin(), update.args.end(), slot.args.iArgs);
    if (contextPool_ != nullptr && contextPool_[update.slotIndex] != nullptr)
      contextPool_[update.slotIndex]->getIArguments()->swap(update.contextArgs);
    // Only a changed value reaches here. Its segment's runtime-state storage
    // is stale; addresses, arg tables and captured graphs are not.
    for (auto& segment : segments_)
      if (segment.def.startSlot <= update.slotIndex && update.slotIndex <= segment.def.endSlot)
        segment.exec.bumpRuntimeValueGeneration();
  }
}

void NativeDynamicShapePlan::clearShapeCaches() {
  // When shapes are frozen, skip clearing entirely after first execution.
  // All cached shapes remain valid since external input shapes are constant.
  if (!planLifecycle_.isSlotBySlot() && executeCount_ > 0) return;

  for (int i = 0; i < numSlots_; i++) {
    if (!slots_[i].shapeCache.shapeStatic) {
      slots_[i].shapeCache.cachedShapeKey = 0;
      slots_[i].shapeCache.cachedOutputShapes.clear();
      // Demote to WARMUP if currently beyond warmup (non-static slots need re-inference)
      if (slots_[i].slotPhase.shapeCacheValid || slots_[i].slotPhase.isSealed()) {
        slots_[i].slotPhase.reset();  // PRIMARY
      }
    }
  }
}

void NativeDynamicShapePlan::clearAllShapeCachesForce() {
  DSP_REQUIRE_PLAN_PHASE_AT_MOST(PlanPhase::SHAPES_FROZEN, "clearAllShapeCachesForce");
  for (int i = 0; i < numSlots_; i++) {
    slots_[i].shapeCache.cachedShapeKey = 0;
    slots_[i].shapeCache.cachedOutputShapes.clear();
    // Force demote all slots to WARMUP
    if (slots_[i].slotPhase.shapeCacheValid || slots_[i].slotPhase.isSealed()) {
      slots_[i].slotPhase.reset();  // PRIMARY
    }
  }
}

// ─── Reset segment execution state ──────────────────────────────────────────

void NativeDynamicShapePlan::resetSegmentExecutionState() {
  // Phase demotion is an architectural violation — destroy the plan and create
  // a fresh one instead. This method exists only as a hard error sentinel.
  DSP_THROW(FALLBACK,
           "[PHASE_VIOLATION] resetSegmentExecutionState called — "
           "phase demotion is prohibited. Destroy the plan and recreate.");
}

bool NativeDynamicShapePlan::invalidateSegmentCache(int segmentIndex,
                                                    const char* reason) {
  if (segmentIndex < 0 || segmentIndex >= static_cast<int>(segments_.size())) {
    return false;
  }
  // An explicit caller-named invalidation is a legitimate retry of a FAILED segment; the caller's reason is the reason.
  SegmentLifecycle::clearFailedForRetry(segments_[static_cast<size_t>(segmentIndex)].exec, reason,
                                        segments_[static_cast<size_t>(segmentIndex)].def.startSlot,
                                        segments_[static_cast<size_t>(segmentIndex)].def.endSlot);
  SegmentLifecycle::invalidateSegmentCaptures(
      this, segments_[static_cast<size_t>(segmentIndex)], reason);
  segments_[static_cast<size_t>(segmentIndex)].exec.executionCount = 0;
  return true;
}

int NativeDynamicShapePlan::invalidateBackendCaches(
    const std::string& backendName, const char* reason) {
  int invalidated = 0;
  for (auto& segment : segments_) {
    if (!backendName.empty() && segment.exec.compiledByBackend != backendName) {
      continue;
    }
    // Same: an explicit backend-cache invalidation names its reason. (A FAILED segment keeps compiledByBackend, so the name filter still selects it.)
    SegmentLifecycle::clearFailedForRetry(segment.exec, reason, segment.def.startSlot, segment.def.endSlot);
    SegmentLifecycle::invalidateSegmentCaptures(this, segment, reason);
    segment.exec.executionCount = 0;
    ++invalidated;
  }
  return invalidated;
}

// graphBackendAdmitsSegment() is forward-declared above compileAndSealSegments()
// earlier in this file; see that comment for the rationale.

// Whether a lane of the plan lowers every slot it owns to its own device kernel
// (GraphBackendPlanningPolicy::lowersEverySlotOnDevice). Such a lane never runs a
// slot's host helper body, so its ranges keep compiler topology: no recorder
// pre-split and no lane-program capture widening. A backend property, never a
// backend-name or platform check.
static bool candidatesLowerEverySlotOnDevice(const GraphBackendRequest& request,
                                             const std::vector<GraphBackend*>& candidates) {
  for (GraphBackend* backend : candidates) {
    if (backend != nullptr && backend->planningPolicy(request).lowersEverySlotOnDevice) return true;
  }
  return false;
}

bool NativeDynamicShapePlan::setSegmentBackendOverride(
    int segmentIndex, const std::string& backendName, const char* reason) {
  if (segmentIndex < 0 || segmentIndex >= static_cast<int>(segments_.size())) {
    return false;
  }
  auto& segment = segments_[static_cast<size_t>(segmentIndex)];
  const std::string previousOverride = segment.def.backendOverride;
  const bool previousCapturable = segment.def.isCapturable;
  segment.def.backendOverride = backendName;
  // ADR-0168 section 8. In a mode that places compilers on capture topology (AUTO: the same
  // condition buildSegments() names autoPlacementLanePrograms) a range is left uncapturable when it
  // holds a slot whose NATIVE op body cannot be captured. That says nothing about a lane that
  // compiles the slot from its kernel spec program, so the pinned lane is asked for such a range
  // instead of being refused before it is asked. The range stays uncapturable when any slot is
  // outside what a compiler may take (control flow, a data-dependent extent or its taint), and
  // NativeSlot::isCapturable() is untouched, so a slot the lane does not compile still never
  // enters a device capture.
  const ModeContract placementContract = ModeContract::forMode(graphExecutionMode_);
  bool laneProgramRange =
      placementContract.needsJitBackend && !placementContract.requiresCompilation &&
      !candidatesLowerEverySlotOnDevice(makeGraphBackendRequest(), getGraphBackendCandidates()) &&
      rangeHoldsLaneProgramSlot(slots_, segment.def.startSlot, segment.def.endSlot);
  if (laneProgramRange) {
    const std::vector<bool> dynOutputSizeTainted =
        dsp::computeDynamicOutputSizeTaintedSlots(slots_, numSlots_, totalOutputSlots_);
    for (int s = segment.def.startSlot; s <= segment.def.endSlot && laneProgramRange; ++s) {
      const NativeSlot& slot = slots_[s];
      laneProgramRange = (slot.isCapturable() || isLaneProgramSlot(slot)) &&
                         !(dynOutputSizeTainted[s] && !slot.frozenConstantSlot());
    }
  }
  if (laneProgramRange) segment.def.isCapturable = true;
  // The segment now carries the override, so the shared per-segment request marks it explicit
  // exactly as every later admission/compile/execute of this segment will (see
  // GraphBackendRequest::explicitSegmentOverride's comment, GraphBackend.h).
  GraphBackendRequest request = makeSegmentGraphBackendRequest(segment);
  if (outputSlots_ != nullptr && totalOutputSlots_ > 0) {
    for (int s = segment.def.startSlot; s <= segment.def.endSlot; ++s) {
      const NativeSlot& slot = slots_[s];
      if (slot.flags.outputShapeDependsOnInputValues || slot.hasOpTrait(sd::ops::OP_TRAIT_HOST_READBACK) ||
          slot.hasDynamicOutputSize()) {
        request.liveOutputSlots = outputSlots_;
        request.numLiveOutputSlots = totalOutputSlots_;
        break;
      }
    }
  }
  const auto candidates = segmentGraphBackendCandidates(segment);
  if (backendName.empty() && laneProgramRange) {
    // Clearing a pin: the range keeps lane topology only while a lane of the plan still takes it;
    // otherwise its host-reading slots go back to live native execution.
    segment.def.isCapturable = graphBackendAdmitsSegment(segment.def, request, candidates, slots_);
  }
  if (!backendName.empty()) {
    std::string rejection;
    if (candidates.empty()) {
      rejection = "is not a graph backend candidate of this plan (MLIR CPU "
                  "backends must first be named in setBackendPriority)";
    } else {
      std::vector<GraphBackend*> resolved;
      std::string laneRejection;
      const bool admitted = graphBackendAdmitsSegment(segment.def, request, candidates,
                                                      slots_, &resolved, &laneRejection);
      if (!admitted) {
        rejection = "does not admit the segment's slot range: " + laneRejection;
      }
      if (DspDiagnostics::getInstance().isEnabled(DSP_DIAG_BACKEND)) {
        const ModeContract diagModeContract = ModeContract::forMode(graphExecutionMode_);
        std::string candidateNames, resolvedNames;
        for (auto* b : candidates) { candidateNames += b->name(); candidateNames += ","; }
        for (auto* b : resolved) { resolvedNames += b->name(); resolvedNames += ","; }
        DSP_DIAG(BACKEND,
                 "setSegmentBackendOverride diag: seg[%d-%d] target='%s' isCapturable=%d "
                 "candidates=[%s] resolved=[%s] mode.requiresCompilation=%d "
                 "mode.needsJitBackend=%d mode.allowsFallback=%d selectedBackend=%d",
                 segment.def.startSlot, segment.def.endSlot, backendName.c_str(),
                 segment.def.isCapturable ? 1 : 0, candidateNames.c_str(),
                 resolvedNames.c_str(), diagModeContract.requiresCompilation ? 1 : 0,
                 diagModeContract.needsJitBackend ? 1 : 0,
                 diagModeContract.allowsFallback ? 1 : 0,
                 static_cast<int>(segment.def.selectedBackend));
      }
    }
    if (!rejection.empty()) {
      segment.def.backendOverride = previousOverride;
      segment.def.isCapturable = previousCapturable;
      DSP_THROW(BACKEND, "segment %d [%d-%d] backend override '%s' %s",
                segmentIndex, segment.def.startSlot, segment.def.endSlot,
                backendName.c_str(), rejection.c_str());
    }
  }
  // A backend pin changes the compilation contract, not just capture addresses.
  // Capture-only invalidation retains the plan's compilation seal, leaving the
  // reset segment uncompiled forever after its next warmup.
  // A new pin changes the cause of an earlier failure (a different backend), so it is a legitimate retry of a FAILED segment, with its own reason.
  SegmentLifecycle::clearFailedForRetry(segment.exec, reason, segment.def.startSlot, segment.def.endSlot);
  SegmentLifecycle::invalidateForRebuild(this, segment, reason);
  placeSegmentBackend(segment, request, candidates);
  // Persist (or clear) the override in the plan-owned, range-keyed table so it
  // survives segments_.clear() + buildSegments() rebuilds (resegmentForFreeze). The
  // table, not segment.def.backendOverride alone, is what buildSegments() consults
  // when it re-derives segments after a freeze/auto-seal/provisional-catch-up rebuild.
  const int overrideStart = segment.def.startSlot;
  const int overrideEnd = segment.def.endSlot;
  // A rebuilt segment may be only part of an earlier pinned range. Replace
  // exactly its slots, retaining the left/right pieces. Overlapping keys would
  // otherwise make pin lookup depend on unordered_map iteration order, and
  // erasing only the new (narrower) key would resurrect a cleared parent pin.
  std::vector<std::pair<uint64_t, std::string>> retainedOverrides;
  for (auto it = segmentBackendOverrides_.begin(); it != segmentBackendOverrides_.end();) {
    const int start = static_cast<int>(it->first >> 32);
    const int end = static_cast<int>(it->first & 0xFFFFFFFFu);
    if (end < overrideStart || start > overrideEnd) {
      ++it;
      continue;
    }
    if (start < overrideStart) {
      retainedOverrides.emplace_back(nativeRangeKey(start, overrideStart - 1), it->second);
    }
    if (end > overrideEnd) {
      retainedOverrides.emplace_back(nativeRangeKey(overrideEnd + 1, end), it->second);
    }
    it = segmentBackendOverrides_.erase(it);
  }
  for (const auto& entry : retainedOverrides) {
    segmentBackendOverrides_[entry.first] = entry.second;
  }
  if (!backendName.empty()) {
    segmentBackendOverrides_[nativeRangeKey(overrideStart, overrideEnd)] = backendName;
  }
  DSP_DIAG(BACKEND, "segment %d [%d-%d] backend override '%s' selectedBackend=%d",
           segmentIndex, segment.def.startSlot, segment.def.endSlot,
           backendName.c_str(), static_cast<int>(segment.def.selectedBackend));
  return true;
}

// ─── Passivation ────────────────────────────────────────────────────────────

size_t NativeDynamicShapePlan::passivate() {
  if (passivated_) return 0;
  size_t bytesBefore = estimatedOwnedBytes();
  DSP_DIAG(MEMORY, "CACHE_PASSIVATE plan=%p freeing %zuMB to pool", this,
           bytesBefore / (1024 * 1024));
  releaseGpuIntermediates();
  passivated_ = true;
  return bytesBefore;
}

void NativeDynamicShapePlan::reactivate() {
  if (!passivated_) return;
  DSP_DIAG(MEMORY, "CACHE_REACTIVATE plan=%p", this);
  passivated_ = false;
}

void NativeDynamicShapePlan::invalidateExternalViewSlotsOnReacquire() {
  externalViewReacquirePending_ = true;
  // NOTE: the retained lastExternalInputs_/lastExternalInputRecords_ records are
  // intentionally KEPT across borrower switches — live records feed staging
  // pre-allocation for legitimate reacquires (wholesale clearing here regressed
  // mixed-gaps capture). A previous borrower's binding may already have deleted
  // its NDArray wrappers, so the between-execute consumers (markExternalInputVariable
  // pre-alloc, JNI staging writes, JIT staging copies) read the owned
  // lastExternalInputRecords_ copies, taken while the arrays were live, and never
  // dereference the recorded NDArray pointers — probing a dead NDArray, including
  // via hasValidShapeInfo(), would itself be a use-after-free.
  DSP_DIAG(EXECUTE,
           "NEW_BORROWER: queued external-fed view validation plan=%p phase=%s execCount=%d",
           (void*)this, planLifecycle_.displayName(), executeCount_);
}

void NativeDynamicShapePlan::processPendingExternalViewReacquire(NDArray** externalInputs, int numExternalInputs) {
  if (!externalViewReacquirePending_) return;
  externalViewReacquirePending_ = false;
  if (slots_ == nullptr || outputSlots_ == nullptr) return;

  int checked = 0;
  int kept = 0;
  int cleared = 0;
  int invalidCurrent = 0;
  std::vector<char> touchedSegments(segments_.size(), 0);

  for (int s = 0; s < numSlots_; s++) {
    NativeSlot& slot = slots_[s];
    if (!slot.isViewCapableOp()) continue;
    if (slot.wiring.numInputs < 1 || slot.wiring.numOutputs < 1) continue;

    int srcIdx = slot.wiring.inputSourceIndices[0];
    if (srcIdx >= 0) continue;
    int extIdx = -srcIdx - 1;
    if (extIdx < 0 || extIdx >= numExternalInputs) continue;

    int si = slot.wiring.outputSlotIndices[0];
    if (si < 0 || si >= totalOutputSlots_) continue;

    NDArray* oldView = outputSlots_[si];
    if (oldView == nullptr) continue;
    checked++;

    // The rebind at execute start moved the plan's views of a changed input onto
    // its new buffer, so a plan view wrapping the current buffer is kept as is,
    // by pointer comparison, without probing anything.
    NDArray* currentInput = externalInputs != nullptr ? externalInputs[extIdx] : nullptr;
    if (currentInput != nullptr && currentInput->dataBuffer() != nullptr &&
        isPlanControlledWrapper(oldView) && oldView->dataBuffer() == currentInput->dataBuffer()) {
      kept++;
      continue;
    }

    // The old view can be a wrapper the previous borrower's flow already
    // destructed (dtor nulls _shapeInfo) or whose donor buffer died with the
    // previous borrower. This walk IS the cleanup for such wrappers — probe
    // with the non-throwing validity check before any member dereference.
    bool oldWrapperValid = oldView->hasValidShapeInfo();
    DSP_DIAG(EXECUTE,
             "NEW_BORROWER_SLOT: step=%d outSlot=%d ext=%d oldView=%p wrapperValid=%d",
             s, si, extIdx, (void*)oldView, oldWrapperValid ? 1 : 0);

    NDArray* currentExt = externalInputs != nullptr ? externalInputs[extIdx] : nullptr;
    DataBuffer* oldDb = oldWrapperValid ? oldView->dataBuffer() : nullptr;
    DataBuffer* currentDb = currentExt != nullptr ? currentExt->dataBuffer() : nullptr;
    bool oldDbValid = oldWrapperValid && oldDb != nullptr && oldDb->isValid();
    bool currentDbValid = currentDb != nullptr && currentDb->isValid();

    // JNI may recreate the NDArray/DataBuffer wrapper each time Java switches between
    // cached prefill and decode plans, even when the caller deliberately reuses the
    // same fixed backing allocation. Comparing DataBuffer object identity therefore
    // misclassifies stable external inputs as a new borrower, invalidates the segment's
    // captures, and makes the plan allocate its warmup intermediates again on every
    // A -> B -> A switch. Compare the actual backing addresses as well: the special
    // pointer is authoritative on CUDA and the primary pointer covers CPU execution.
    void* oldPrimary = oldDbValid ? oldDb->primary() : nullptr;
    void* currentPrimary = currentDbValid ? currentDb->primary() : nullptr;
    void* oldSpecial = oldDbValid ? oldDb->special() : nullptr;
    void* currentSpecial = currentDbValid ? currentDb->special() : nullptr;
    bool sameBacking = oldDbValid && currentDbValid &&
                       (oldDb == currentDb ||
                        (oldSpecial != nullptr && oldSpecial == currentSpecial) ||
                        (oldPrimary != nullptr && oldPrimary == currentPrimary));

    if (sameBacking) {
      kept++;
      continue;
    }

    if (!currentDbValid) invalidCurrent++;

    // Null value passes the frozen-phase guard and runs the guarded old-array
    // disposal (isValid()-gated delete, graph-baked address pinning).
    writeOutputSlot(si, nullptr, "new-borrower-ext-view-invalidate");
    cleared++;

    for (size_t segIdx = 0; segIdx < segments_.size(); segIdx++) {
      auto& seg = segments_[segIdx];
      if (s >= seg.def.startSlot && s <= seg.def.endSlot) {
        touchedSegments[segIdx] = 1;
        break;
      }
    }
  }

  if (cleared > 0) {
    // Runs before execute() takes the warmup mutex; invalidation tears down
    // process-wide capture state, so serialize it like every other invalidation.
    int lockDevice = sd::graph::dspGetCurrentDevice();
    if (lockDevice < 0 || lockDevice >= kMaxDevices) lockDevice = 0;
    std::lock_guard<std::mutex> rewarmLock(g_warmupSerializationMtx[lockDevice]);
    for (size_t segIdx = 0; segIdx < segments_.size(); segIdx++) {
      if (!touchedSegments[segIdx]) continue;
      auto& seg = segments_[segIdx];
      SegmentLifecycle::invalidateSegmentCaptures(this, seg, "new_borrower_ext_view");
      seg.exec.resetForWarmup();
      seg.exec.markArgsStale();
    }

    if (planLifecycle_.isReplaying()) {
      planLifecycle_.unseal();
    }
  }

  DSP_DIAG(EXECUTE,
           "NEW_BORROWER: external-fed view validation plan=%p checked=%d kept=%d cleared=%d invalidCurrent=%d phase=%s execCount=%d",
           (void*)this, checked, kept, cleared, invalidCurrent,
           planLifecycle_.displayName(), executeCount_);
}

// ─── Release GPU intermediates ───────────────────────────────────────────────


int NativeDynamicShapePlan::drainRetiredRequestedOutputOwners() {
  std::unordered_set<NDArray*> owners;
  owners.insert(retiredRequestedOutputOwners_.begin(), retiredRequestedOutputOwners_.end());
  retiredRequestedOutputOwners_.clear();
  int freed = 0;
  std::vector<NDArray*> bufferOwners;
  for (auto* array : owners) {
    if (array == nullptr) continue;
    // A wrapper already drained (and deleted) by a previous teardown path is
    // no longer in retiredRequestedOutputOwnersSet_; skipping here prevents a
    // second delete of a pointer another path already retired.
    if (retiredRequestedOutputOwnersSet_.erase(array) == 0) continue;
    // Also drop the plan-ownership record in the same step as the delete so
    // ~NativeDynamicShapePlan cannot re-gather (and re-delete) this pointer.
    planOwnedArrays_.erase(array);
    if (array->ownsDataBuffer() && !ArrayOptions::isView(array->shapeInfo())) {
      bufferOwners.push_back(array);
    } else {
      delete array;
      ++freed;
    }
  }
  for (auto* owner : bufferOwners) {
    delete owner;
    ++freed;
  }
  return freed;
}

int NativeDynamicShapePlan::releaseGpuIntermediatesAfterOutputCopy() {
  // Retire replay resources and native pooled contexts before producer storage.
  // Ordinary release keeps its borrowed-output lifetime guarantee unchanged.
  int freed = releaseGpuIntermediates();
  freed += drainRetiredRequestedOutputOwners();
  return freed;
}

int NativeDynamicShapePlan::releaseGpuIntermediates() {
  clearSealedFrozenConstantBuffers(this);
  const size_t totalOwnedBytesBeforeRelease = estimatedOwnedBytes();
  size_t captureWorkspaceBytesBeforeRelease = 0;
  size_t cublasWorkspaceBytesBeforeRelease = 0;
#ifdef SD_CUDA
  captureWorkspaceBytesBeforeRelease =
      sharedCaptureWorkspace_ != nullptr ? sharedCaptureWorkspaceBytes_ : 0;
  cublasWorkspaceBytesBeforeRelease =
      cublasWorkspaceBuffer_ != nullptr ? cublasWorkspaceSize_ : 0;
#endif
  DSP_DIAG(MEMORY,
           "releaseGpuIntermediates: START plan=%p numSlots=%d totalOutputSlots=%d "
           "planOwned=%zu totalRetainedBytes=%zuMB sharedCaptureWorkspace=%zuMB "
           "cublasWorkspace=%zuMB",
           this, numSlots_, totalOutputSlots_, planOwnedArrays_.size(),
           totalOwnedBytesBeforeRelease / (1024 * 1024),
           captureWorkspaceBytesBeforeRelease / (1024 * 1024),
           cublasWorkspaceBytesBeforeRelease / (1024 * 1024));

  // Teardown is a host-side ownership boundary. The plan executes kernels, graph
  // replays, and async copies on its own stream, while the deletion code below
  // destroys graphs and DataBuffers from the calling thread. Waiting only on the
  // LaunchContext streams does not cover the plan-owned stream and allowed the
  // following standard SameDiff execution to observe freed shape/value buffers
  // (the first blocking CUDA call then surfaced error 700). Drain this plan's
  // producer stream before touching any resource whose address it may still use.
  void* teardownStreamStorage = getExecutionStream();
  // Execute/copy entry points use a stream-pointer representation while
  // synchronization consumes the canonical backend stream value.
  void* teardownStream = dspStreamPtrToValue(teardownStreamStorage);
  if (teardownStream != nullptr && !dspSynchronizeStream(teardownStream)) {
    char msg[320];
    snprintf(msg, sizeof(msg),
             "DSP teardown failed to synchronize plan-owned execution stream "
             "(plan=%p streamStorage=%p stream=%p execCount=%d phase=%s)",
             static_cast<void*>(this), teardownStreamStorage, teardownStream,
             executeCount_, planLifecycle_.displayName());
    THROW_EXCEPTION(msg);
  }

  // BUF_FP_RING: dump per-exec fingerprints accumulated so far, BEFORE this
  // teardown resets executeCount_ (later execs reuse ring step indices). The
  // Java output readback that preceded this call already host-synced the LC
  // stream the fingerprint kernels ride, so the drain copies completed data.
  // Reset the drained flag first so repeated release/teardown boundaries can
  // each report the current ring state.
  if (fpRingEnabled_) {
    fpRingDrained_ = false;
    drainFingerprintRingPublic();
  }
  // Capture this before the teardown lifecycle reset below. Frozen refs are an
  // ownership fact established by the previous frozen/replay execution; after
  // reset(), planLifecycle_ can no longer answer whether refs were added.
  const bool hadFrozenRefsOnEntry =
      planLifecycle_.isInFrozenOrReplayState() ||
      hasTrackedPlanFrozenRefs(frozenProtectedRefBuffers_, frozenOutputRefBuffers_);

  // Destroy graph executables and invalidate plan-owned compiler cache entries
  // before any wrapper deletion, buffer-color ejection, or graph-pin release.
  // Replay handles and registered capture arenas remain alive until the later
  // DataBuffer retirement boundary, so workspace-interior frees are still gated.
  platformReleaseSegmentGpuResources();

  // The batched-GEMM group table is backend-neutral state
  // (NativeDynamicShapePlan_batchgemm_common.cpp builds it); each backend's
  // freeBatchedGemmResources frees only its device resources. Every backend's
  // executeBatchedGemmGroup reaches its members through slot state this release
  // tears down (CPU/Vulkan: the pooled Contexts, cleared below; CUDA: the
  // output slots). A group that survived would fire at its trigger slot in the
  // cold re-warm before any member is bound again. Dropping the table here lets
  // platformDetectAndPrepareBatchedGemm re-detect once the plan leaves
  // slot-by-slot with every member warm.
  batchedGemmGroups_.clear();
  slotToBatchedGemmGroup_.clear();

  // ── Buffer coloring: eject before teardown ─────────────────────────────
  // Undo coloring so each slot gets its own buffer before the deletion loop.
  // This prevents the deletion loop from double-freeing shared buffers.
  if (colorMap_.isIncremental()) {
    // Segment resources are already retired. View-first cleanup below owns the
    // borrowing wrappers and masters; expanding dead colors here recreates the
    // entire first-pass memory peak solely to destroy it.
    colorMap_.reset();
  } else if (colorMap_.isApplied()) {
    auto& pool = DspBufferPool::forCurrentDevice();
    int restored = colorMap_.eject(outputSlots_, slotOwnership_, planOwnedArrays_, pool,
                                   deferredSlotDeletes_);
    DSP_DIAG(MEMORY, "releaseGpuIntermediates: ejected coloring, restored %d slots", restored);
    colorMap_.reset();
  }

  // ── Flush deferred slot deletes BEFORE any direct deletion ────────────────
  // writeOutputSlot() defers old-array deletes into deferredSlotDeletes_ to
  // prevent heap corruption during active slot iteration. If the session is
  // torn down (destroySession → releaseGpuIntermediates) before the next
  // execute() flushes them, the deferred list still holds live pointers.
  // releaseGpuIntermediates then deletes those same arrays from outputSlots_,
  // and any later flush of the deferred list double-frees them (SIGSEGV on
  // 0xdeadbeefcafebabe poison value in ~NDArray).
  // Flush here so releaseGpuIntermediates is the sole owner of all deletions.
  flushDeferredSlotDeletes();

  // ── Flush graph-baked address pins ────────────────────────────────────────
  // Addresses pinned by writeOutputSlot to prevent pool reuse while baked into
  // live CUDA graphs must be released now that all segment GPU resources are
  // about to be destroyed. Use nullptr stream (stream 0) for the deferred free
  // since the plan-owned stream may already be scheduled for teardown.
  platformFlushGraphBakedPins(nullptr);

  // ── Phase demotion: demote to SLOT_BY_SLOT BEFORE freeing any arrays ──────
  // This ensures no code path can observe REPLAYING phase
  // while buffers are being freed, which would violate the phase contract
  // (those phases guarantee stable buffer pointers).
  {
    const char* oldPhaseName = planLifecycle_.displayName();
    static const char* reasonNames[] = {"NORMAL_CLOSE", "SESSION_RESET", "OOM_RECOVERY",
                                         "DEVICE_SWITCH", "CAPTURE_FAILURE", "SHAPE_CHANGE", "ERROR_RECOVERY"};
    const char* reasonName = reasonNames[static_cast<int>(destructionReason_)];
    if (!planLifecycle_.isSlotBySlot()) {
      DSP_DIAG(MEMORY, "[PHASE_TRANSITION] plan %s -> SLOT_BY_SLOT reason=releaseGpuIntermediates "
               "kind=teardown destructionReason=%s", oldPhaseName, reasonName);
      planLifecycle_.reset();
      frozenSnapshot_.clear();
    }
  }

  // ── Step 2: Free non-weight NDArrays from outputSlots_ ─────────────────
  // Only free SLOT_OWNED buffers. Views and weights are externally owned.
  //
  //  Re-classify ownership before freeing. After CUDA graph capture,
  // outputSlots_[] is restored to warmup arrays (line 2716 in gpubackend.cpp)
  // but slotOwnership_[] still reflects capture-time classification. The warmup
  // arrays may have different ownership than the capture arrays:
  //   - Warmup array has unique buffer → should be SLOT_OWNED → must be freed
  //   - Capture array shared buffer with weight → was VIEW_OF_WEIGHT
  // Without re-classification, warmup arrays with unique buffers are skipped
  // (classified as VIEW_OF_WEIGHT from capture), leaking ~1.7 GB per page cycle.
  int freedCount = 0;
  std::unordered_set<NDArray*> deleted;
  ProtectedBufferLifetime weightLifetimes(this, frozenProtectedRefBuffers_, protectedWeightBuffers_);
  bool frozenRefsReleasedForTeardown = false;
  std::unordered_set<DataBuffer*> pinProvenProtectedBuffers;
  auto releaseFrozenRefsForTeardown = [&]() {
    if (frozenRefsReleasedForTeardown) return;
    frozenRefsReleasedForTeardown = true;
    releasePlanFrozenRefsForTeardown(this, "releaseGpuIntermediates", hadFrozenRefsOnEntry,
                                     frozenProtectedRefBuffers_, frozenOutputRefBuffers_,
                                     &protectedWeightBuffers_, &pinProvenProtectedBuffers);
  };

  std::unordered_set<DataBuffer*> requestedOutputDataBuffers;
  if (outputSlots_) {
    // ── Build requested output protection set ────────────────────────────
    // Requested output slots (logits, etc.) must NEVER be freed during
    // releaseGpuIntermediates — Java may still hold references to their
    // DataBuffers via zeroCopyOutputCache or direct pointers. Also protect
    // any slot whose DataBuffer is shared with a requested output (views).
    std::unordered_set<int> requestedOutputSlotSet;
    if (requestedOutputSlotIndices_ != nullptr) {
      for (int i = 0; i < numRequestedOutputs_; i++) {
        int si = requestedOutputSlotIndices_[i];
        if (si >= 0 && si < totalOutputSlots_) {
          requestedOutputSlotSet.insert(si);
          // Only dereference arrays whose object lifetime the plan controls.
          // Slots can alias externally-owned NDArrays (pass-through ops store
          // siInputs[0] directly); Java teardown may already have deleted those
          // objects, so ->dataBuffer() on them reads freed memory (SEGV_MAPERR
          // when the freed pages were returned to the OS — hs_err_pid1286526).
          // Staging-owned wrappers also have a known lifetime. An identity
          // output can publish the staging wrapper itself without a slot owner.
          if (outputSlots_[si] != nullptr &&
              (planOwnedArrays_.count(outputSlots_[si]) > 0 ||
               isStagingOwnedWrapper(outputSlots_[si], placeholderStagingBuffers_,
                                     numExternalInputs_, deviceStagingBuffers_)) &&
              outputSlots_[si]->dataBuffer() != nullptr) {
            requestedOutputDataBuffers.insert(outputSlots_[si]->dataBuffer());
          }
        }
      }
      DSP_DIAG(MEMORY, "releaseGpuIntermediates: protecting %zu requested output slots "
               "(%zu unique DataBuffers)",
               requestedOutputSlotSet.size(), requestedOutputDataBuffers.size());
    }

    // Re-classify ownership for ALL slots based on the CURRENT outputSlots_[] arrays.
    // protectedWeightBuffers_ contains DataBuffers from the NON-placeholder external
    // inputs (built during execute()). Any slot whose DataBuffer matches one is
    // BORROWED (model-owned, never freed by the plan). Everything else is classified
    // an intermediate, including a minted view of a placeholder; the free passes
    // below release only storage the plan allocated (planAllocatedBuffers).
    if (slotOwnership_) {
      for (int i = 0; i < totalOutputSlots_; i++) {
        slotOwnership_[i].reset();
        if (outputSlots_[i] == nullptr) continue;
        // Externally-owned arrays (not created by this plan) may already have been
        // deleted by the Java session teardown — dereferencing them is a UAF read.
        // Classify as VIEW_OF_WEIGHT (borrowed, never freed) WITHOUT touching the
        // object; pass 3 nulls the pointer. This is the same doctrine as pass 3's
        // "do NOT delete externally-owned wrappers" but applied to READS as well.
        if (planOwnedArrays_.count(outputSlots_[i]) == 0) {
          slotOwnership_[i].ownership = BufferOwnership::VIEW_OF_WEIGHT;
          continue;
        }
        auto* db = outputSlots_[i]->dataBuffer();
        if (db == nullptr) {
          slotOwnership_[i].ownership = BufferOwnership::UNSET;
          continue;
        }
        // Requested output DataBuffers are protected just like weight buffers.
        if (protectedWeightBuffers_.count(db) > 0 ||
            requestedOutputDataBuffers.count(db) > 0) {
          slotOwnership_[i].ownership = BufferOwnership::VIEW_OF_WEIGHT;
          slotOwnership_[i].dataBuffer = db;
          continue;
        }
        bool isViewOfSlot = false;
        for (int j = 0; j < i; j++) {
          // Same non-deref rule for the comparison target: borrowed slot arrays
          // may already be deleted externally — only read plan-owned ones.
          if (outputSlots_[j] != nullptr &&
              planOwnedArrays_.count(outputSlots_[j]) > 0 &&
              outputSlots_[j]->dataBuffer() == db) {
            slotOwnership_[i].ownership = BufferOwnership::VIEW_OF_SLOT;
            slotOwnership_[i].parentSlotIdx = j;
            slotOwnership_[i].dataBuffer = db;
            isViewOfSlot = true;
            break;
          }
        }
        if (!isViewOfSlot) {
          slotOwnership_[i].ownership = BufferOwnership::SLOT_OWNED;
          slotOwnership_[i].dataBuffer = db;
        }
      }
      DSP_DIAG(MEMORY, "releaseGpuIntermediates: re-classified ownership for %d slots "
               "(%zu protected external buffers, %zu protected output buffers)",
               totalOutputSlots_, protectedWeightBuffers_.size(),
               requestedOutputDataBuffers.size());
    }

    // Segment GPU resources are gone, so baked graph/slot addresses are no
    // longer live. Drop frozen refs before any identity-mutating cleanup below
    // (slot deletion, staging deletion, weight migration).
    releaseFrozenRefsForTeardown();
    unseedPlanPureConstants(this, slots_, numSlots_, outputSlots_, totalOutputSlots_,
                            slotOwnership_, planOwnedArrays_);

    // Incremental colors can retain an owning master outside outputSlots_ when
    // a later shape replaces its publication. Retire the whole owned group,
    // borrowers first, before the legacy slot-based passes lose those identities.
    std::unordered_set<DataBuffer*> warmupRetiringBuffers;
    for (auto* arr : colorMap_.warmupArrays()) {
      if (planOwnedArrays_.count(arr) == 0) continue;
      auto* db = arr->dataBuffer();
      if (db != nullptr && protectedWeightBuffers_.count(db) == 0 &&
          requestedOutputDataBuffers.count(db) == 0) warmupRetiringBuffers.insert(db);
    }
    std::vector<NDArray*> warmupBorrowers;
    std::vector<NDArray*> warmupOwners;
    std::unordered_set<NDArray*> warmupRetiringArrays;
    for (auto* arr : planOwnedArrays_) {
      if (arr == nullptr || warmupRetiringBuffers.count(arr->dataBuffer()) == 0) continue;
      warmupRetiringArrays.insert(arr);
      (ownsItsStorage(arr) ? warmupOwners : warmupBorrowers).push_back(arr);
    }
    for (int si = 0; si < totalOutputSlots_; ++si) {
      if (warmupRetiringArrays.count(outputSlots_[si]) == 0) continue;
      outputSlots_[si] = nullptr;
      if (slotOwnership_) slotOwnership_[si].reset();
    }
    deferredSlotDeletes_.erase(std::remove_if(deferredSlotDeletes_.begin(), deferredSlotDeletes_.end(),
        [&](NDArray* arr) { return warmupRetiringArrays.count(arr) != 0; }), deferredSlotDeletes_.end());
    for (auto* arr : warmupRetiringArrays) planOwnedArrays_.erase(arr);
    // Teardown bracketing: permanent DSP_DIAG events — same rationale as FLUSH
    // above — pin the exact deleting sub-phase inside the release window.
    DSP_DIAG(MEMORY, "WARMUP_RETIRE: BEGIN plan=%p borrowers=%zu owners=%zu",
             this, warmupBorrowers.size(), warmupOwners.size());
    for (auto* arr : warmupBorrowers) {
      DSP_DIAG(MEMORY, "WARMUP_RETIRE: DEL-BORROWER arr=%p", (void*)arr);
      deleted.insert(arr);
      delete arr;
      ++freedCount;
    }
    DSP_DIAG(MEMORY, "WARMUP_RETIRE: DEL-BORROWERS DONE");
    for (auto* arr : warmupOwners) {
      DSP_DIAG(MEMORY, "WARMUP_RETIRE: DEL-OWNER arr=%p db=%p", (void*)arr,
               (void*)arr->dataBuffer());
      deleted.insert(arr);
      auto* db = arr->dataBuffer();
      if (db != nullptr && db->isValid() && !db->isClosed()) db->deleteBuffers();
      arr->setShapeInfo(static_cast<LongType*>(nullptr));
      delete arr;
      ++freedCount;
    }
    DSP_DIAG(MEMORY, "WARMUP_RETIRE: DEL-OWNERS DONE");
    colorMap_.clearWarmupTracking();

    // Storage the plan allocated: DataBuffers owned by plan-created wrappers,
    // including owners no longer published in outputSlots_ and owners still
    // queued for deferred deletion. A retiring wrapper frees only this storage.
    // A minted view (reshape of a placeholder) borrows the caller's DataBuffer:
    // the caller may still use it, or may already have closed it, in which case
    // the same address can hold the NEXT call's live input. Freeing it there
    // closes that input (executePlanContext status 5, "stale buffer").
    // Staging and untracked outputs are freed by their own owners below.
    // Reads wrapper fields only; a borrowed DataBuffer may already be destroyed.
    std::unordered_set<DataBuffer*> planAllocatedBuffers;
    auto notePlanAllocated = [&](NDArray* arr) {
      if (arr != nullptr && arr->ownsDataBuffer() && arr->dataBuffer() != nullptr)
        planAllocatedBuffers.insert(arr->dataBuffer());
    };
    for (auto* arr : planOwnedArrays_) notePlanAllocated(arr);
    for (auto* arr : deferredSlotDeletes_) notePlanAllocated(arr);
    // Pre-clean (mirror the destructor guard at ~1226-1233) so a GC-freed buffer
    // (MAGIC_DESTROYED) doesn't reach deleteBuffers() → Workspace::allocateBytes
    // SIGSEGV (this=0xDEADBEEFCAFEBABE). The caller deletes the wrapper next; an
    // owner's DataBuffer goes with it, so later borrowers must not touch it.
    auto freePlanAllocatedStorage = [&](int slot, NDArray* arr) {
      auto* db = arr->dataBuffer();
      if (db == nullptr) return;
      if (planAllocatedBuffers.count(db) == 0) {
        DSP_DIAG(MEMORY, "releaseGpuIntermediates: slot %d borrows storage the plan did not "
                 "allocate (db=%p ownsBuffer=%d) — retiring the wrapper only",
                 slot, (void*)db, arr->ownsDataBuffer() ? 1 : 0);
        return;
      }
      if (db->isValid() && !db->isClosed()) db->deleteBuffers();
      if (arr->ownsDataBuffer()) planAllocatedBuffers.erase(db);
    };

    if (slotOwnership_) {
      // First pass: null out all VIEW_OF_SLOT entries (they'll be invalidated
      // when their parent SLOT_OWNED buffer is freed).
      // SKIP requested output slots — their DataBuffer must persist.
      for (int i = 0; i < totalOutputSlots_; i++) {
        if (outputSlots_[i] != nullptr &&
            slotOwnership_[i].ownership == BufferOwnership::VIEW_OF_SLOT) {
          // Protect requested output slots and any slot sharing their DataBuffer.
          if (requestedOutputSlotSet.count(i) > 0 ||
              requestedOutputDataBuffers.count(outputSlots_[i]->dataBuffer()) > 0) {
            DSP_DIAG(MEMORY,
                     "releaseGpuIntermediates: PROTECTING VIEW_OF_SLOT slot %d "
                     "(requested output or shares DataBuffer with requested output)",
                     i);
            continue;
          }
          // Don't delete — the parent owns the buffer. Just null out.
          outputSlots_[i] = nullptr;
          slotOwnership_[i].reset();
        }
      }
      // Second pass: free SLOT_OWNED buffers that are plan-owned.
      // Only delete arrays the plan created (in planOwnedArrays_).
      // SKIP requested output slots — their DataBuffer must persist for Java.
      for (int i = 0; i < totalOutputSlots_; i++) {
        if (outputSlots_[i] != nullptr &&
            slotOwnership_[i].ownership == BufferOwnership::SLOT_OWNED) {
          // Protect requested output slots
          if (requestedOutputSlotSet.count(i) > 0) {
            DSP_DIAG(MEMORY,
                     "releaseGpuIntermediates: PROTECTING SLOT_OWNED slot %d "
                     "(requested output — DataBuffer %p must persist for Java)",
                     i, (void*)outputSlots_[i]->dataBuffer());
            continue;
          }
          // Also protect any slot whose DataBuffer is shared with a requested output
          if (requestedOutputDataBuffers.count(outputSlots_[i]->dataBuffer()) > 0) {
            DSP_DIAG(MEMORY,
                     "releaseGpuIntermediates: PROTECTING SLOT_OWNED slot %d "
                     "(DataBuffer %p shared with requested output)",
                     i, (void*)outputSlots_[i]->dataBuffer());
            continue;
          }
          slotOwnership_[i].viewRefCount = 0;
          if (planOwnedArrays_.count(outputSlots_[i]) > 0 &&
              deleted.insert(outputSlots_[i]).second) {
            planOwnedArrays_.erase(outputSlots_[i]);
            freePlanAllocatedStorage(i, outputSlots_[i]);
            outputSlots_[i]->setShapeInfo((sd::LongType*)nullptr);
            delete outputSlots_[i];
            freedCount++;
          }
          outputSlots_[i] = nullptr;
          slotOwnership_[i].reset();
        }
      }
    } else {
      // Fallback: no ownership info — only free plan-owned arrays.
      // Still protect requested output slots.
      for (int i = 0; i < totalOutputSlots_; i++) {
        if (outputSlots_[i] != nullptr && planOwnedArrays_.count(outputSlots_[i]) > 0) {
          // Protect requested output slots
          if (requestedOutputSlotSet.count(i) > 0) {
            DSP_DIAG(MEMORY,
                     "releaseGpuIntermediates: PROTECTING slot %d (requested output, fallback path)",
                     i);
            continue;
          }
          if (requestedOutputDataBuffers.count(outputSlots_[i]->dataBuffer()) > 0) {
            continue;
          }
          if (deleted.insert(outputSlots_[i]).second) {
            planOwnedArrays_.erase(outputSlots_[i]);
            freePlanAllocatedStorage(i, outputSlots_[i]);
            outputSlots_[i]->setShapeInfo((sd::LongType*)nullptr);
            delete outputSlots_[i];
            freedCount++;
          }
          outputSlots_[i] = nullptr;
        }
      }
    }

    // ── Pass 3: Null all remaining non-null outputSlots_ entries ──────────
    // After passes 1 and 2, any remaining non-null entries are VIEW_OF_WEIGHT
    // or UNSET-ownership arrays that reference external DataBuffers (model
    // weights, constants). These NDArray wrappers are valid NOW but become
    // dangling when the Java session destroys its weight arrays and the
    // plan is reused from cache for a new session. Null them here so the
    // next session starts with a clean slate — warmup will recreate all
    // arrays from scratch via op execution.
    // We do NOT delete these arrays: their DataBuffers are externally owned,
    // and the NDArray destructor would decrement a refcount that may belong
    // to a DataBuffer being freed concurrently by the Java session teardown.
    // The NDArray wrapper leak is negligible (~200 bytes each).
    {
      int nulledRemaining = 0;
      int firstNulled = -1;
      for (int i = 0; i < totalOutputSlots_; i++) {
        if (outputSlots_[i] != nullptr) {
          outputSlots_[i] = nullptr;
          if (firstNulled < 0) firstNulled = i;
          nulledRemaining++;
          if (slotOwnership_) {
            slotOwnership_[i].reset();
          }
        }
      }
      if (nulledRemaining > 0) {
        DSP_DIAG(MEMORY, "releaseGpuIntermediates: pass 3 nulled %d remaining "
                 "slots (VIEW_OF_WEIGHT / residual, first=%d plan=%p execCount=%d) "
                 "to prevent dangling pointers on plan cache reuse",
                 nulledRemaining, firstNulled, (void*)this, executeCount_);
      }
    }

    // Requested outputs are intentionally still live for external readers.
    // Java readback may own a COPY, not the native producer allocation. Preserve
    // native owners until plan destruction, even though their slots were reset.
    // Never adopt external inputs or views of protected model weights.
    {
      std::vector<NDArray*> toAdopt;
      for (NDArray* arr : planOwnedArrays_) {
        if (arr == nullptr) continue;
        auto* db = arr->dataBuffer();
        if (db != nullptr && requestedOutputDataBuffers.count(db) != 0 &&
            protectedWeightBuffers_.count(db) == 0) {
          toAdopt.push_back(arr);
        }
      }
      // Retire AFTER iteration: retireRequestedOutput erases from
      // planOwnedArrays_, which must not be mutated while iterating it.
      for (NDArray* arr : toAdopt) retireRequestedOutput(arr);
    }
    for (NDArray* arr : drainStashedDdeGrownArrays(this)) {
      if (arr == nullptr || !deleted.insert(arr).second) continue;
      auto* db = arr->dataBuffer();
      if (db != nullptr && requestedOutputDataBuffers.count(db) != 0 &&
          protectedWeightBuffers_.count(db) == 0) {
        retireRequestedOutput(arr);
      } else {
        if (db != nullptr && db->isValid()) {
          arr->setShapeInfo((sd::LongType*)nullptr);
          delete arr;
          freedCount++;
        }
      }
    }
    planOwnedArrays_.clear();
  }
  // If there were no output slots, protected external refs still need to be
  // dropped before platformMigrateWeightsAndClearCaches() replaces pointers.
  releaseFrozenRefsForTeardown();
  // Teardown runs between executes, so every protected input is the caller's
  // object and may already be deleted: a generation closes its in-place KV
  // caches when it ends while this plan stays cached, and a rebound variable's
  // previous array may be closed. Only a frozen pin tells a live buffer from a
  // deleted one without reading it, so weight migration may touch only the
  // buffers whose pins were released above. A plan that never pinned
  // (slot-by-slot execution) migrates nothing.
  // A collected graph's buffers are being freed concurrently (see
  // setPlanTeardownForCollectedOwner): none is migrated.
  const size_t protectedBeforePinFilter = protectedWeightBuffers_.size();
  for (auto it = protectedWeightBuffers_.begin(); it != protectedWeightBuffers_.end();) {
    if (tl_teardownForCollectedOwner || pinProvenProtectedBuffers.count(*it) == 0) {
      it = protectedWeightBuffers_.erase(it);
    } else {
      ++it;
    }
  }
  DSP_DIAG(MEMORY,
           "releaseGpuIntermediates: weight migration limited to %zu pin-proven of %zu "
           "protected buffers",
           protectedWeightBuffers_.size(), protectedBeforePinFilter);
  platformMigrateWeightsAndClearCaches();

  // ── Step 4b: Clear context pool input AND output pointers ───────────────
  // The context pool stores NDArray* in _fastpath_out that reference the
  // outputSlots_ arrays freed above, and NDArray* in _fastpath_in that
  // reference both those freed slot outputs and Java-owned external inputs
  // that become invalid once the session resets (see Step 4c). Clear both so
  // no re-use of this plan (from cache or otherwise) can dereference stale
  // pointers via the frozen fast-path, and so a later setInputArray() on the
  // pooled Context does not resize a vector still holding dangling entries.
  if (contextPool_ != nullptr) {
    int clearedCtxOutputs = 0;
    int clearedCtxInputs = 0;
    for (int si = 0; si < numSlots_; si++) {
      if (contextPool_[si] != nullptr && !contextPool_[si]->fastpath_out().empty()) {
        contextPool_[si]->fastpath_out().clear();
        clearedCtxOutputs++;
      }
      if (contextPool_[si] != nullptr && !contextPool_[si]->fastpath_in().empty()) {
        contextPool_[si]->fastpath_in().clear();
        clearedCtxInputs++;
      }
    }
    if (clearedCtxOutputs > 0 || clearedCtxInputs > 0) {
      DSP_DIAG(MEMORY,
               "releaseGpuIntermediates: cleared context pool outputs for %d/%d and inputs for %d/%d slots",
               clearedCtxOutputs, numSlots_, clearedCtxInputs, numSlots_);
    }
  }

  // Graphs and pooled context references are gone. Retire each retained
  // migration wrapper once; ordinary NDArray deletion preserves live aliases.
  // An identity on the target device publishes the migration copy itself
  // (writeOutputSlot "identity-alias" makes it plan-owned), so a requested
  // output can BE this wrapper (already queued by the adoption above) or borrow
  // its storage. Transfer such owners to the requested-output retirement queue,
  // as Step 4d does for staging: deleting one here leaves the queue (drain or
  // destructor) to delete the same wrapper again.
  int transferredMigration = 0;
  for (const auto& entry : migrationBuffers_) {
    NDArray* copy = entry.second;
    deferredSlotDeletes_.erase(std::remove(deferredSlotDeletes_.begin(), deferredSlotDeletes_.end(),
                                          copy), deferredSlotDeletes_.end());
    if (copy == nullptr || deleted.count(copy) != 0) continue;
    if (retiredRequestedOutputOwnersSet_.count(copy) != 0 ||
        (copy->dataBuffer() != nullptr &&
         requestedOutputDataBuffers.count(copy->dataBuffer()) != 0)) {
      retireRequestedOutput(copy);
      transferredMigration++;
      continue;
    }
    deleted.insert(copy);
    delete copy;
    freedCount++;
  }
  if (transferredMigration > 0) {
    DSP_DIAG(MEMORY, "releaseGpuIntermediates: transferred %d migration wrapper(s) backing "
             "requested outputs to the retirement queue", transferredMigration);
  }
  migrationBuffers_.clear();
  frozenMigrationSources_.clear();

  // ── Step 4c: Clear ext input pointer caches ─────────────────────────────
  // The NDArray* pointers target Java-owned arrays that become invalid once
  // the Java session resets. They are rebuilt on the next execute() call.
  lastExternalInputsCopy_.clear();
  lastExternalInputs_ = nullptr;
  lastNumExternalInputs_ = 0;
  lastExternalInputAddrs_.clear();
  lastExternalInputDeviceAddrs_.clear();
  // lastExternalInputShapeInfoPtrs_ points into each record's owned shapeInfo
  // copy, so it is cleared in the same step as the records. Left behind, a
  // released plan that is frozen again (the Java frozen multi-plan switch back
  // to a lease it ejected) hands GraphBackendRequest freed shapeInfo, and
  // admission in phaseFreeze reads it. Empty, the plan is in the same state
  // as a new plan before its first execute().
  lastExternalInputRecords_.clear();
  lastExternalInputShapeInfoPtrs_.clear();
  externalInputRanks_.clear();

  // ── Step 4d: Free placeholder staging buffers ──────────────────────────
  // These are plan-owned stable device buffers for variable external inputs,
  // allocated by ensureAndSyncStagingBuffers(). They survive across decode
  // steps but must be freed on session reset to reclaim GPU memory. They are
  // re-allocated lazily on the next executeSteadyState() / execute() call.
  DSP_DIAG(MEMORY, "releaseGpuIntermediates: Step 4d staging buffers=%p numExtInputs=%d secondaryDevices=%zu",
           (void*)placeholderStagingBuffers_, numExternalInputs_, deviceStagingBuffers_.size());
  // A requested identity output can be the staging array itself; a requested
  // view can also borrow its allocation. Transfer that owner to the requested
  // output retirement queue rather than deleting it from a second owner table.
  // Ordinary release preserves borrowed outputs; AfterOutputCopy drains this
  // queue only after all native consumers have retired.
  // Include exact staging outputs even when no separate slot-owned view was
  // adopted above; ordinary release must preserve their borrowed storage too.
  std::unordered_set<DataBuffer*> retainedOutputBuffers(requestedOutputDataBuffers);
  std::unordered_set<NDArray*> retainedOutputArrays;
  for (auto* arr : retiredRequestedOutputOwners_) {
    if (arr == nullptr) continue;
    retainedOutputArrays.insert(arr);
    if (arr->dataBuffer() != nullptr) retainedOutputBuffers.insert(arr->dataBuffer());
  }
  int freedStaging = 0;
  auto freeStagingArray = [&](NDArray** buffers, const char* label) {
    if (buffers == nullptr) return;
    for (int i = 0; i < numExternalInputs_; i++) {
      NDArray* staging = buffers[i];
      if (staging == nullptr) continue;
      auto* db = staging->dataBuffer();
      bool dbSafe = (db != nullptr && db->isValid() && !db->isClosed());
      DSP_DIAG(MEMORY, "releaseGpuIntermediates: %s staging[%d] ptr=%p dbSafe=%d",
               label, i, (void*)staging, (int)dbSafe);
      if (retainedOutputBuffers.count(db) != 0) {
        if (retainedOutputArrays.insert(staging).second) {
          // Transfer ownership to the requested-output retirement queue WITH
          // registry bookkeeping: if this staging wrapper was also plan-owned,
          // the registry record lets the drain erase it from planOwnedArrays_
          // at delete time instead of leaving a dangling entry the destructor
          // would gather again (double-free).
          retireRequestedOutput(staging);
        }
        buffers[i] = nullptr;
        continue;
      }
      if (dbSafe) db->deleteBuffers();
      staging->setShapeInfo((sd::LongType*)nullptr);
      delete staging;
      buffers[i] = nullptr;
      freedStaging++;
    }
  };
  freeStagingArray(placeholderStagingBuffers_, "device0");
  if (placeholderStagingBuffers_ != nullptr) delete[] placeholderStagingBuffers_;
  for (auto& entry : deviceStagingBuffers_) {
    auto& buffers = entry.second;
    freeStagingArray(buffers.empty() ? nullptr : buffers.data(), "secondary");
    buffers.clear();
  }
  deviceStagingBuffers_.clear();
  placeholderStagingBuffers_ = nullptr;
  activeStagingBuffers_ = nullptr;
  activeStagingDevice_ = -1;
  DSP_DIAG(MEMORY, "releaseGpuIntermediates: freed %d staging buffers", freedStaging);
  if (effectiveExternals_ != nullptr) {
    delete[] effectiveExternals_;
    effectiveExternals_ = nullptr;
  }
  cachedVariableExtIndices_.clear();
  variableExternalInputIndices_.clear();
  variableIndicesCached_ = false;

  // Delivery copies are not producer slots and have no capture aliases. The
  // caller has completed output readback, and the release completion boundary
  // above precedes this retirement. Count/reclaim them even on passivation.
  for (NDArray*& delivery : outputDeliveryBuffers_) {
    if (delivery != nullptr) {
      delete delivery;
      delivery = nullptr;
      freedCount++;
    }
  }
  outputDeliveryBuffers_.clear();

  // ── Step 4e: Free untracked output cache ────────────────────────────────
  // The untrackedOutputCache_ holds NDArrays created during slot execution
  // that are NOT tracked in planOwnedArrays_ (e.g., multi-output ops).
  // Without cleaning them here, the destructor (called later from
  // NativePlanCache::clear) will try to delete NDArrays whose DataBuffers
  // may have already been closed by Java's destroySession() → SIGSEGV.
  if (untrackedOutputCache_ != nullptr) {
    int freedUntracked = 0;
    for (int i = 0; i < untrackedOutputCacheSize_; i++) {
      if (untrackedOutputCache_[i] != nullptr) {
        auto* db = untrackedOutputCache_[i]->dataBuffer();
        if (db != nullptr && db->isValid() && !db->isClosed()) {
          db->deleteBuffers();
        }
        untrackedOutputCache_[i]->setShapeInfo((sd::LongType*)nullptr);
        delete untrackedOutputCache_[i];
        untrackedOutputCache_[i] = nullptr;
        freedUntracked++;
      }
    }
    // Preserve the pointer table and capacity. A passivated/session-reset plan
    // reuses its deserialized structure; negative/overflow outputs need this
    // cache again during re-warmup and CUDA graph capture. Only the entries own
    // GPU buffers, and every entry is null now. The destructor deletes the table.
    std::memset(untrackedOutputCache_, 0,
                sizeof(NDArray*) * untrackedOutputCacheSize_);
    DSP_DIAG(MEMORY, "releaseGpuIntermediates: freed %d untracked output cache entries", freedUntracked);
  }

  // The shared capture arena remains registered while output, staging, compiled
  // backend, and untracked DataBuffers are retired above. Some of those buffers
  // can be interior pointers into this arena; CudaMemoryPool uses the registration
  // to suppress invalid per-buffer frees. Only now is it safe to unregister and
  // release the plan-owned arena. This is the same ordering used by the destructor.
  platformFreeCaptureWorkspace();

  // The staging allocation generation ended above. All graph executables and
  // their deferred replay handles are now retired, so their address baseline
  // must not be compared with the next generation's lazily allocated staging.
  // Keep verifyStagingNotStale strict while any captured graph remains live.
  prevStagingAddresses_.clear();

  // ── Step 5: Reset execution state so plan re-warms on next execute() ────
  viewProducerDetectionDone_ = false;
  frozenConstantDetectionDone_ = false;
  resetExecuteCount("release_gpu_intermediates");
  planLifecycle_.invalidateCompilation("GPU intermediates released");
  shapePrePassDone_ = false;
  shapePrePassComplete_ = false;
  // Frozen refs were released before identity-mutating teardown. Keep this call
  // as an idempotent guard for future releaseGpuIntermediates() edits.
  releaseFrozenRefsForTeardown();
  // ── Teardown-only lifecycle reset ──────────────────────���─────────────────
  // This is the ONLY legitimate place that resets planLifecycle_ to its initial state.
  // It is NOT an "unfreeze" — it is a cold reset after full GPU resource teardown.
  // The public setShapesFrozen(false) API is BANNED (throws LIFECYCLE VIOLATION).
  // After this reset, the plan is cold and can be re-warmed by the plan cache for
  // the same shape. Without this, stale segment state (shapeKey, cachedShapeKey)
  // causes Triton recompilation to be skipped, and the plan tries to replay
  // CUDA graphs that were destroyed, leading to error 700.
  planLifecycle_.reset();
  // Reset CUDA-only gap caches (no-op on CPU)
  platformResetGapCaches();

  // Staging buffers were freed above, so any recorded device addresses from
  // the previous plan lifetime are stale. CHECK 3 (verifyStagingNotStale)
  // compares against this baseline on the first execution of the next
  // lifetime and would fail closed on freshly allocated staging that never
  // participated in a capture with the old addresses. This is the same
  // epoch-boundary reset used at device switch (cudagraph.cu) and on the
  // frozen fast path: the baseline must belong to the current capture epoch.
  prevStagingAddresses_.clear();
#ifdef SD_CUDA
  // Captures and staging replicas were released above; baked baselines would
  // name freed or recycled storage in the next lifetime.
  managedExtBakedAddrs_.clear();
  managedExtLastLiveAddrs_.clear();
  dspBumpManagedExtAddrMapEpoch();
#endif

  // Clear protected weight buffers so they're rebuilt from the next session's
  // external inputs. Stale DataBuffer pointers from the old session would cause
  // incorrect ownership classification and lifecycle filtering on reuse.
  protectedWeightBuffers_.clear();
  frozenProtectedRefBuffers_.clear();
  frozenOutputRefBuffers_.clear();

  // Clear shape caches so shapes are re-inferred
  clearAllShapeCachesForce();

  // Clear GPU backend failed-segment cache
  clearGpuBackendFailedCache();

  const size_t totalOwnedBytesAfterRelease = estimatedOwnedBytes();
  publishOwnedBytesSnapshot(totalOwnedBytesAfterRelease);
  size_t captureWorkspaceBytesAfterRelease = 0;
  size_t cublasWorkspaceBytesAfterRelease = 0;
#ifdef SD_CUDA
  captureWorkspaceBytesAfterRelease =
      sharedCaptureWorkspace_ != nullptr ? sharedCaptureWorkspaceBytes_ : 0;
  cublasWorkspaceBytesAfterRelease =
      cublasWorkspaceBuffer_ != nullptr ? cublasWorkspaceSize_ : 0;
#endif
  DSP_DIAG(MEMORY,
           "releaseGpuIntermediates: DONE plan=%p freed=%d planOwned=%zu "
           "totalOwnedBytes=%zuMB captureWorkspace=%zuMB cublasWorkspace=%zuMB. "
           "Plan is now cold — next execute() will re-warm.",
           this, freedCount, planOwnedArrays_.size(),
           totalOwnedBytesAfterRelease / (1024 * 1024),
           captureWorkspaceBytesAfterRelease / (1024 * 1024),
           cublasWorkspaceBytesAfterRelease / (1024 * 1024));

  return freedCount;
}

void NativeDynamicShapePlan::setOutputSlotMaxSizes(const int* slotIndices, const LongType* maxSizes, int numSlots) {
  if (slotIndices == nullptr || maxSizes == nullptr || numSlots <= 0) return;

  outputSlotMaxSizes_.clear();
  maxAllocatedSlots_.clear();

  int configuredCount = 0;
  int expandedCount = 0;
  for (int i = 0; i < numSlots; i++) {
    if (slotIndices[i] >= 0 && slotIndices[i] < totalOutputSlots_ && maxSizes[i] > 0) {
      int slotIdx = slotIndices[i];
      LongType maxElements = maxSizes[i];
      outputSlotMaxSizes_[slotIdx] = maxElements;
      configuredCount++;

      NDArray* existing = outputSlots_ != nullptr ? outputSlots_[slotIdx] : nullptr;
      if (existing != nullptr && existing->dataBuffer() != nullptr) {
        LongType currentElements = existing->lengthOf();
        LongType effectiveMaxElements = std::max(maxElements, currentElements);
        outputSlotMaxSizes_[slotIdx] = effectiveMaxElements;

        size_t maxBytes = static_cast<size_t>(effectiveMaxElements) * existing->sizeOfT();
        auto* db = existing->dataBuffer();
        // A plan view over a caller's input borrows storage the caller owns and may
        // already have freed, so it is neither probed nor grown here: expand() would
        // reallocate the caller's buffer underneath it. Like a frozen slot it stays OUT
        // of maxAllocatedSlots_, so the creation path sizes the slot if it ever
        // allocates one.
        if (!ownsItsStorage(existing) && isRecordedExternalBuffer(db)) {
          DSP_DIAG_SLOT(MEMORY, slotIdx,
                        "setOutputSlotMaxSizes: slot=%d views a caller input (maxBytes=%zu) — "
                        "deferring grow to next slot-buffer creation",
                        slotIdx, maxBytes);
          continue;
        }
        size_t beforeBytes = db->getLenInBytes();
        if (maxBytes > beforeBytes) {
          // Frozen buffers must not be grown in place: their addresses are baked into frozen
          // slot contexts / CUDA graph replay handles. Record outputSlotMaxSizes_ (done above)
          // and leave the slot OUT of maxAllocatedSlots_: the per-step creation path's
          // max-allocation branch then performs the grow ONCE — it creates a fresh
          // max-sized buffer for the slot and inserts the marker itself (slotexec). New-buffer
          // creation is not a frozen-identity mutation, and that creation path runs during
          // frozen decode for shape-varying slots. Inserting the marker HERE would make the
          // creation path skip its max-allocation branch entirely, so per-step shape growth
          // would fall through to the general fresh-allocation path — recreating the churn.
          if (db->isFrozenPlanRegistered()) {
            DSP_DIAG_SLOT(MEMORY, slotIdx,
                      "setOutputSlotMaxSizes: slot=%d frozen (bytes=%zu < maxBytes=%zu) — "
                      "deferring grow to next slot-buffer creation",
                      slotIdx, beforeBytes, maxBytes);
          } else {
            db->expand(maxBytes);
            expandedCount++;
            maxAllocatedSlots_.insert(slotIdx);
          }
        } else {
          maxAllocatedSlots_.insert(slotIdx);
        }

        DSP_DIAG(MEMORY,
                 "setOutputSlotMaxSizes: slot=%d currentElements=%lld maxElements=%lld "
                 "bytesBefore=%zu bytesAfter=%zu",
                 slotIdx,
                 static_cast<long long>(currentElements),
                 static_cast<long long>(effectiveMaxElements),
                 beforeBytes,
                 db->getLenInBytes());
      }
    }
  }
  DSP_DIAG(MEMORY,
           "setOutputSlotMaxSizes: configured=%d expandedExisting=%d totalOutputSlots=%d",
           configuredCount, expandedCount, totalOutputSlots_);
}

// ─── Native KV scatter post-execution ───────────────────────────────────────

void NativeDynamicShapePlan::registerDeviceManagedExternalInput(NDArray* input) {
  if (input == nullptr || input->isEmpty() || input->dataBuffer() == nullptr) return;
  void* devAddr = input->specialBuffer();
  if (devAddr == nullptr) return;
  for (size_t slot = 0; slot < deviceManagedExternalInputAddrs_.size(); ++slot) {
    if (deviceManagedExternalInputAddrs_[slot] == devAddr) return;
  }
  // Re-registration with a DIFFERENT address means a logical state input moved
  // to a new allocation (predictor slot drift: classification stays true, but
  // any CUDA graph captured against the old address now reads stale bytes).
  // The list stays append-only (entries are plain resident addresses, keyed by
  // nothing; erasing one could silently strip a DIFFERENT live input's fallback
  // classification and flip an already-captured raw-baked slot to staging).
  // Observability is the contract here: the staging passthrough no longer trusts
  // classification alone — it verifies the live address against the baked capture
  // baseline (managedExtBakedAddrs_) on EVERY call, so a relocation can no longer
  // silently skip the refresh. Graph recapture is NOT triggered from here; the
  // D2D refresh of the captured (pinned) address is the in-flight repair.
  if (!deviceManagedExternalInputAddrs_.empty()) {
    DSP_DIAG(EXECUTE,
             "registerDeviceManagedExternalInput: NEW addr=%p (total=%d) — "
             "relocated managed state suspected; staging passthrough will "
             "verify capture-address identity per call",
             devAddr, static_cast<int>(deviceManagedExternalInputAddrs_.size() + 1));
  }
  deviceManagedExternalInputAddrs_.push_back(devAddr);
  DSP_DIAG(EXECUTE,
           "registerDeviceManagedExternalInput: addr=%p total=%d",
           devAddr, static_cast<int>(deviceManagedExternalInputAddrs_.size()));
}

bool NativeDynamicShapePlan::isDeviceManagedExternalInput(NDArray* input) const {
  return isDeviceManagedExternalInput(-1, input);
}

void* NativeDynamicShapePlan::residentDeviceAddress(NDArray* array) {
  auto* db = array != nullptr ? array->dataBuffer() : nullptr;
  void* base = db != nullptr ? db->special() : nullptr;
  if (base == nullptr) return nullptr;
  const LongType off = array->offset();
  return off == 0
      ? base
      : static_cast<void*>(static_cast<int8_t*>(base) + off * array->sizeOfT());
}

// Records the ext-input addresses while the caller's arrays are guaranteed live (the
// duration of the JNI call). Address queries read these records later and must NOT
// dereference the stored NDArray*: callers pass fresh inputs each step and free the old
// ones (query-time deref = UAF: garbage magic number → DataBuffer integrity-check throw).
// Raw db pointers only — no specialBuffer() self-heal side effects at record time.
// The layout fields of each record come from recordExternalInputs; this fills the
// address fields only, so a refresh after homing keeps the buffer identities the
// next call's rebindExternalInputAliases compares against.
void NativeDynamicShapePlan::recordLastExternalInputAddresses(NDArray** externalInputs,
                                                              int numExternalInputs) {
  const int requested = externalInputs != nullptr && numExternalInputs > 0 ? numExternalInputs : 0;
  const int count = std::min(requested, static_cast<int>(lastExternalInputRecords_.size()));
  lastExternalInputAddrs_.resize(count);
  lastExternalInputDeviceAddrs_.resize(count);
  for (int e = 0; e < count; e++) {
    NDArray* array = externalInputs[e];
    DataBuffer* db = array != nullptr ? array->dataBuffer() : nullptr;
    void* special = db != nullptr ? db->special() : nullptr;
    void* address = special != nullptr ? special : (db != nullptr ? db->primary() : nullptr);
    lastExternalInputAddrs_[e] = reinterpret_cast<long long>(address);
    lastExternalInputDeviceAddrs_[e] = deviceAddressWithoutMigration(array);

    ExternalInputRecord& record = lastExternalInputRecords_[e];
    record.special = special;
    record.residentDeviceAddress = residentDeviceAddress(array);
  }
}

bool NativeDynamicShapePlan::isDeviceManagedExternalInput(int extIdx, NDArray* input) const {
  if (extIdx >= 0 && extIdx < static_cast<int>(externalInputIsVariable_.size()) &&
      extIdx < static_cast<int>(externalInputIsPlaceholder_.size()) &&
      externalInputIsVariable_[extIdx] && !externalInputIsPlaceholder_[extIdx]) {
    return true;
  }
  if (input == nullptr) return false;
  if (deviceManagedExternalInputAddrs_.empty() &&
      (!kvScatterConfigured_ || kvScatterEntries_.empty())) {
    return false;
  }
  DataBuffer* db = input->dataBuffer();
  void* const sp = db != nullptr ? db->special() : nullptr;
  if (sp == nullptr) return false;
  // O(1) steady-state memo when only deviceManagedExternalInputAddrs_ is active
  // (no kvScatterEntries_): avoids O(N) linear scans of ~48 KV addresses and 48
  // NDArray::isEmpty() -> ConstantShapeBuffer::primary() @plt calls per token step.
  const size_t kvCount = kvScatterConfigured_ ? kvScatterEntries_.size() : 0;
  const ConstantShapeBuffer* const sbuf = (extIdx >= 0 && kvCount == 0) ? input->shapeInfoConstBuffer() : nullptr;
  if (sbuf != nullptr) {
    auto& dmMemo = tl_recordExt.dmMemo;
    const uint64_t epoch = g_deviceManagedExternalEpoch.load(std::memory_order_acquire);
    const size_t addrCount = deviceManagedExternalInputAddrs_.size();
    const LongType off = input->offset();
    if (dmMemo.plan != this || dmMemo.epoch != epoch || dmMemo.addrCount != addrCount) {
      dmMemo.plan = this;
      dmMemo.epoch = epoch;
      dmMemo.addrCount = addrCount;
      dmMemo.entries.clear();
    }
    const size_t idx = static_cast<size_t>(extIdx);
    if (idx < dmMemo.entries.size()) {
      const auto& e = dmMemo.entries[idx];
      if (e.state != 0 && e.arr == input && e.db == db && e.special == sp &&
          e.offset == off && e.shapeBuf == sbuf) {
        return e.state == 2;
      }
    }
    const bool managed = isDeviceManagedExternalAddress(-1, residentDeviceAddress(input)) && !input->isEmpty();
    if (idx >= dmMemo.entries.size()) {
      dmMemo.entries.resize(idx + 1);
    }
    dmMemo.entries[idx] = {input, db, sp, off, sbuf, static_cast<uint8_t>(managed ? 2 : 1)};
    return managed;
  }
  // Classification must inspect resident addresses without synchronizing or
  // migrating inputs belonging to another segment's device. Check address match
  // before input->isEmpty() so non-managed placeholder inputs skip NDArray::shapeInfo()
  // -> ConstantShapeBuffer::primary() on every step.
  if (!isDeviceManagedExternalAddress(-1, residentDeviceAddress(input))) return false;
  return !input->isEmpty();
}

bool NativeDynamicShapePlan::isDeviceManagedExternalAddress(int extIdx, void* devAddr) const {
  if (extIdx >= 0 && extIdx < static_cast<int>(externalInputIsVariable_.size()) &&
      extIdx < static_cast<int>(externalInputIsPlaceholder_.size()) &&
      externalInputIsVariable_[extIdx] && !externalInputIsPlaceholder_[extIdx]) {
    return true;
  }
  if (devAddr == nullptr) return false;
  for (void* existing : deviceManagedExternalInputAddrs_) {
    if (existing == devAddr) return true;
  }
  if (kvScatterConfigured_) {
    for (const auto& entry : kvScatterEntries_) {
      if (residentDeviceAddress(entry.staticBuf) == devAddr) {
        return true;
      }
    }
  }
  return false;
}

bool NativeDynamicShapePlan::hasDeviceManagedExternalInputs(
    NDArray** externalInputs, int numExternalInputs) const {
  if (externalInputs == nullptr) return false;
  for (int extIdx : cachedVariableExtIndices_) {
    if (extIdx >= 0 && extIdx < numExternalInputs &&
        isDeviceManagedExternalInput(extIdx, externalInputs[extIdx])) {
      return true;
    }
  }
  return false;
}

#ifdef SD_CUDA
void NativeDynamicShapePlan::recordManagedExtBakedAddrsForCapture(
    GraphSegment& seg, NDArray** externalArrays, int numExt) {
  if (externalArrays == nullptr || numExt <= 0) return;
  const int safeNumExt = numExt;
  // The segment was captured on the bound device; its staging passthrough checks
  // identity on that same device.
  const int device = AffinityManager::currentDeviceId();
  auto& deviceBaked = managedExtBakedAddrs_[device];
  int recorded = 0, updated = 0, cleared = 0;
  std::vector<int> rebakedExternals;
  for (int s = seg.def.startSlot; s <= seg.def.endSlot && s < numSlots_; s++) {
    const SlotWiring& w = slots_[s].wiring;
    if (w.inputSourceTypes == nullptr || w.inputSourceIndices == nullptr) continue;
    for (int i = 0; i < w.numInputs; i++) {
      const int sourceIndex = w.inputSourceIndices[i];
      if (sourceIndex >= 0) continue;  // prior-slot refs are not external inputs
      const int extIdx = -(sourceIndex + 1);
      if (extIdx < 0 || extIdx >= safeNumExt) continue;
      auto it = deviceBaked.find(extIdx);
      if (!isDeviceManagedExternalInput(extIdx, externalArrays[extIdx])) {
        // This capture did NOT bake extIdx raw (it staged it). Any stale
        // baseline from an earlier capture on this device is dead: keeping it
        // would produce false drift signals and route the slot away from its
        // staging refresh. Classification flags only change through
        // all-segment invalidations, so no live capture on this device can
        // still bake this index raw.
        if (it != deviceBaked.end()) {
          deviceBaked.erase(it);
          cleared++;
        }
        continue;
      }
      // The capture baked the resident allocation; specialBuffer() could
      // migrate a buffer that is resident elsewhere.
      void* devAddr = residentDeviceAddress(externalArrays[extIdx]);
      if (devAddr == nullptr) continue;
      if (it == deviceBaked.end()) {
        deviceBaked[extIdx] = devAddr;
        recorded++;
      } else if (it->second != devAddr) {
        // Re-capture against a NEW address — the new address becomes the baked
        // baseline for identity checks (recapture is the repair, not drift).
        // Captured-copy writes still pending against the old address would
        // become unidentifiable; publishDirtyReboundWritebacksBeforeCapture
        // runs before every capture, so one here is a broken invariant.
        for (const PendingReboundWriteback& pending : pendingReboundWritebacks_) {
          if (!pending.dirty || pending.device != device || pending.extIdx != extIdx) continue;
          const std::string detail =
              "DSP managed external " + std::to_string(extIdx) + " re-baked on device " +
              std::to_string(device) + " by seg[" + std::to_string(seg.def.startSlot) + "-" +
              std::to_string(seg.def.endSlot) + "] while its captured-copy writes were unpublished";
          DSP_DIAG(MEMORY, "MANAGED_EXT_BAKED: %s", detail.c_str());
          recordPlanFailureIfMissing(Status::KERNEL_FAILURE, detail);
          break;
        }
        it->second = devAddr;
        updated++;
        if (std::find(rebakedExternals.begin(), rebakedExternals.end(), extIdx) == rebakedExternals.end()) {
          rebakedExternals.push_back(extIdx);
        }
      }
    }
  }
  // The baseline is per device, not per segment: another sealed segment on
  // this device still bakes the OLD address of a re-baked external, and the
  // identity check (now comparing against the new address) would no longer
  // refresh or write back its captured copy. Re-capture those segments.
  int invalidatedPeers = 0;
  if (!rebakedExternals.empty()) {
    for (auto& other : segments_) {
      if (&other == &seg) continue;
      if (!other.exec.replayHandle && !other.exec.segPhase.isSealed()) continue;
      const int otherStart = other.def.startSlot;
      if (otherStart < 0 || otherStart >= numSlots_) continue;
      int otherDevice = slotLaunchDevice(otherStart);
      if (otherDevice < 0) otherDevice = slots_[otherStart].targetDeviceId;
      if (otherDevice >= 0 && otherDevice != device) continue;
      bool readsRebaked = false;
      for (int s = otherStart; s <= other.def.endSlot && s < numSlots_ && !readsRebaked; s++) {
        const SlotWiring& w = slots_[s].wiring;
        if (w.inputSourceIndices == nullptr) continue;
        for (int i = 0; i < w.numInputs; i++) {
          const int sourceIndex = w.inputSourceIndices[i];
          if (sourceIndex >= 0) continue;
          const int extIdx = -(sourceIndex + 1);
          if (std::find(rebakedExternals.begin(), rebakedExternals.end(), extIdx) != rebakedExternals.end()) {
            readsRebaked = true;
            break;
          }
        }
      }
      if (!readsRebaked) continue;
      SegmentLifecycle::invalidateSegmentCaptures(this, other, "managed_ext_rebaked");
      invalidatedPeers++;
    }
  }
  if (recorded > 0 || updated > 0 || cleared > 0) {
    DSP_DIAG(MEMORY,
             "MANAGED_EXT_BAKED: seg[%d-%d] device=%d recorded=%d updated=%d "
             "cleared=%d bakedBaselineEntries=%d invalidatedPeers=%d",
             seg.def.startSlot, seg.def.endSlot, device, recorded, updated, cleared,
             static_cast<int>(deviceBaked.size()), invalidatedPeers);
  }
}

bool NativeDynamicShapePlan::isDeviceManagedExternalInputIdentityChecked(
    int device, int extIdx, NDArray* input, bool& drifted, void*& bakedAddr,
    bool& reboundEvent) const {
  drifted = false;
  bakedAddr = nullptr;
  reboundEvent = false;
  const bool classified = isDeviceManagedExternalInput(extIdx, input);
  // Table-driven identity: a baseline entry means the most recent capture on
  // this device of a segment reading extIdx baked its raw device address. The
  // captured graph reads that address DIRECTLY, so identity must hold
  // regardless of how the live input classifies now (classification can lag a
  // relocation that re-registration has not yet mirrored).
  if (input == nullptr) return classified;
  void* live = residentDeviceAddress(input);
  if (live == nullptr && !input->isEmpty()) {
    // No device allocation yet: materialize it on this device, as before. A
    // resident buffer is never migrated by this check.
    live = input->specialBuffer();
  }
  if (live == nullptr || extIdx < 0) return classified;
  // Writable state resident on another device is served by the segment-bound
  // replica protocol (platformMigrateSegmentInputs), under this same predicate:
  // it refreshes the replica this device's captures baked before any launch and
  // writes it back at cleanup. Plan-level staging runs before that swap, so a
  // refresh here would repeat the migration's copy on every call.
  if (isExternalInputVariable(extIdx) && !isExternalInputPlaceholder(extIdx) &&
      input->dataBuffer()->deviceId() != device) {
    return classified;
  }
  auto deviceBaked = managedExtBakedAddrs_.find(device);
  if (deviceBaked == managedExtBakedAddrs_.end()) return classified;
  auto baked = deviceBaked->second.find(extIdx);
  if (baked == deviceBaked->second.end()) return classified;
  if (baked->second != live) {
    drifted = true;
    bakedAddr = baked->second;
  }
  // REBOUND observability is event-gated: the diagnostic fires only when the
  // live address changed relative to the previous call (the drift EVENT),
  // never per call while a drift persists. The refresh copy is the
  // correctness mechanism and still runs on every drifted call.
  auto& deviceLive = managedExtLastLiveAddrs_[device];
  auto previous = deviceLive.find(extIdx);
  if (previous == deviceLive.end() || previous->second != live) {
    if (drifted) reboundEvent = true;
    deviceLive[extIdx] = live;
  }
  // A baked raw address always routes through the passthrough branch — the
  // captured graph reads it directly, so the ordinary staging path cannot
  // refresh it.
  return true;
}
#endif

void NativeDynamicShapePlan::configureKvScatter(const int* presentSlotIndices,
                                                 NDArray** staticKvBuffers,
                                                 int numPairs,
                                                 DataType dtype,
                                                 LongType heads,
                                                 LongType srcSeqLen,
                                                 LongType dstSeqLen,
                                                 LongType dim,
                                                 LongType* kvPositionDevice) {
  if (presentSlotIndices == nullptr || staticKvBuffers == nullptr ||
      numPairs <= 0 || kvPositionDevice == nullptr || heads <= 0 ||
      srcSeqLen <= 0 || dstSeqLen <= 0 || dim <= 0 || !DataTypeUtils::isR(dtype)) {
    THROW_EXCEPTION("configureKvScatter: missing KV buffers/position or invalid shape/dtype");
  }

  // Validate the complete set before replacing an existing configuration.
  std::vector<NativeKvScatterEntry> entries;
  entries.reserve(numPairs);

  for (int i = 0; i < numPairs; i++) {
    int slotIdx = presentSlotIndices[i];
    if (slotIdx < 0 || slotIdx >= totalOutputSlots_) {
      THROW_EXCEPTION("configureKvScatter: present output slot is out of range");
    }
    NDArray* destination = staticKvBuffers[i];
    if (destination == nullptr || destination->dataBuffer() == nullptr ||
        destination->rankOf() != 4 || destination->dataType() != dtype ||
        destination->sizeAt(0) <= 0 || destination->sizeAt(1) != heads ||
        destination->sizeAt(2) != dstSeqLen || destination->sizeAt(3) != dim) {
      THROW_EXCEPTION("configureKvScatter: missing or incompatible static KV buffer");
    }
    for (const auto& prior : entries) {
      if (prior.presentSlotIdx == slotIdx || prior.staticBuf == destination) {
        THROW_EXCEPTION("configureKvScatter: duplicate present slot or static KV buffer");
      }
    }

    NativeKvScatterEntry entry;
    entry.presentSlotIdx = slotIdx;
    entry.staticBuf = staticKvBuffers[i];
    entry.heads = heads;
    entry.srcSeqLen = srcSeqLen;
    entry.dstSeqLen = dstSeqLen;
    entry.dim = dim;
    entries.push_back(entry);
  }

  std::string error;
  auto* runtime = sd::ops::helpers::kvScatterRuntimeCreate(
      kvPositionDevice, LaunchContext::defaultContext(), error, makeGraphBackendRequest().compilationPolicy());
  if (runtime == nullptr) {
    THROW_EXCEPTION(("configureKvScatter: " + error).c_str());
  }
  sd::ops::helpers::KvScatterStatusReport report;
  try {
    const LongType position = sd::ops::helpers::kvScatterRuntimeRead(
        runtime, LaunchContext::defaultContext(), report);
    if (position < 0 || position >= dstSeqLen) {
      THROW_EXCEPTION("configureKvScatter: position is outside the static KV capacity");
    }
  } catch (...) {
    sd::ops::helpers::kvScatterRuntimeDestroy(runtime);
    throw;
  }
  sd::ops::helpers::kvScatterRuntimeDestroy(kvScatterRuntime_);
  kvScatterRuntime_ = runtime;
  kvScatterEntries_.swap(entries);
  kvScatterDtype_ = dtype;
  kvPositionDevice_ = kvPositionDevice;
  kvScatterConfigured_ = true;

  DSP_DIAG(EXECUTE, "configureKvScatter: %d entries configured dtype=%d heads=%lld srcSeq=%lld dstSeq=%lld dim=%lld",
           (int)kvScatterEntries_.size(), (int)dtype,
           (long long)heads, (long long)srcSeqLen, (long long)dstSeqLen, (long long)dim);
}

void NativeDynamicShapePlan::resetKvCachePosition(LongType position) {
  if (!kvScatterConfigured_ || kvScatterRuntime_ == nullptr) {
    THROW_EXCEPTION("resetKvCachePosition: plan KV scatter is not configured");
  }
  for (const auto& entry : kvScatterEntries_) {
    if (position < 0 || position >= entry.dstSeqLen) {
      THROW_EXCEPTION("resetKvCachePosition: position is outside the static KV capacity");
    }
  }
  sd::ops::helpers::kvScatterRuntimeReset(kvScatterRuntime_, position, LaunchContext::defaultContext());
}

LongType NativeDynamicShapePlan::getKvCachePosition() const {
  if (!kvScatterConfigured_ || kvScatterRuntime_ == nullptr) return -1LL;
  sd::ops::helpers::KvScatterStatusReport report;
  const LongType position = sd::ops::helpers::kvScatterRuntimeRead(
      kvScatterRuntime_, LaunchContext::defaultContext(), report);
  if (report.code != sd::ops::helpers::KV_SCATTER_STATUS_OK) {
    const std::string detail = "plan KV scatter position " + std::to_string(report.position) +
        " is outside [0, " + std::to_string(report.limit) + ")";
    THROW_EXCEPTION(detail.c_str());
  }
  return position;
}

Status NativeDynamicShapePlan::checkKvScatterStatus() const {
  // The kernel status records of every device the plan launched on first: the KV in-place writers of the step
  // record on the device their segment ran on, and the caller's token readback has already retired the step,
  // including the publication at the plan exit (which orders the exit stream after every device's publication).
  try {
    std::string kernelStatusDetail;
    if (platformConsumeKernelStatus(nullptr, kernelStatusDetail)) {
      recordPlanFailureIfMissing(Status::KERNEL_FAILURE, kernelStatusDetail);
      return Status::KERNEL_FAILURE;
    }
  } catch (const std::exception& error) {
    recordPlanFailureIfMissing(Status::KERNEL_FAILURE, error.what());
    return Status::KERNEL_FAILURE;
  }
  if (!kvScatterConfigured_ || kvScatterRuntime_ == nullptr) return Status::OK;
  try {
    sd::ops::helpers::KvScatterStatusReport report;
    if (!sd::ops::helpers::kvScatterRuntimePoll(kvScatterRuntime_, report)) return Status::OK;
    const std::string detail = "plan KV scatter position " + std::to_string(report.position) +
        " is outside [0, " + std::to_string(report.limit) + ")";
    recordPlanFailureIfMissing(Status::KERNEL_FAILURE, detail);
  } catch (const std::exception& error) {
    recordPlanFailureIfMissing(Status::KERNEL_FAILURE, error.what());
  }
  return Status::KERNEL_FAILURE;
}

Status NativeDynamicShapePlan::executeKvScatterPostExec(void* stream) {
  try {
  if (!kvScatterConfigured_ || kvScatterEntries_.empty() || kvScatterRuntime_ == nullptr) {
    THROW_EXCEPTION("executeKvScatterPostExec: missing plan KV scatter configuration");
  }
#ifdef SD_CUDA
  // Both NDArray preparation and launches resolve this stream. Preserve the
  // caller's active stream, including the native decode loop's explicit stream.
  cudaStream_t scatterStream = stream != nullptr ? *static_cast<cudaStream_t*>(stream)
                                                 : *LaunchContext::defaultContext()->getCudaStream();
  DspThreadState scatterState(scatterStream, scatterStream, tl_graphExecutionActive, tl_dspReplayActive, /*replayOwner=*/this);
#endif
  sd::ops::helpers::KvScatterStatusReport report;
  if (sd::ops::helpers::kvScatterRuntimePoll(kvScatterRuntime_, report)) {
    const std::string detail = "plan KV scatter position " + std::to_string(report.position) +
        " is outside [0, " + std::to_string(report.limit) + ")";
    THROW_EXCEPTION(detail.c_str());
  }

  // Build dynamic scatter metadata and retain the NDArray owners so normal
  // prepare/registerSpecialUse bookkeeping surrounds the raw-pointer kernel.
  std::vector<NDArray*> scatterInputs;
  std::vector<NDArray*> scatterOutputs;
  scatterInputs.reserve(kvScatterEntries_.size());
  scatterOutputs.reserve(kvScatterEntries_.size());

  for (auto& entry : kvScatterEntries_) {
    NDArray* present = outputSlots_[entry.presentSlotIdx];
    NDArray* destination = entry.staticBuf;
    if (present == nullptr || destination == nullptr || present->dataBuffer() == nullptr ||
        destination->dataBuffer() == nullptr || present->rankOf() != 4 || destination->rankOf() != 4 ||
        present->dataType() != kvScatterDtype_ || destination->dataType() != kvScatterDtype_ ||
        present->sizeAt(0) != destination->sizeAt(0) || present->sizeAt(0) <= 0 ||
        present->sizeAt(1) != entry.heads || destination->sizeAt(1) != entry.heads ||
        present->sizeAt(2) <= 0 || destination->sizeAt(2) != entry.dstSeqLen ||
        present->sizeAt(3) != entry.dim || destination->sizeAt(3) != entry.dim) {
      THROW_EXCEPTION("executeKvScatterPostExec: missing or incompatible present/static KV buffer");
    }
    scatterInputs.push_back(present);
    scatterOutputs.push_back(entry.staticBuf);
  }

  auto* ctx = sd::LaunchContext::defaultContext();
#ifdef SD_CUDA
  // The scatter writes the live KV buffers eagerly, outside every replayed
  // graph. A drifted in-place external whose replayed writes still sit only
  // in a captured copy would otherwise be written back AFTER the scatter
  // (the exit flush) and overwrite the new entries, or be read stale. Publish
  // the write-backs of exactly the buffers the scatter touches first, ordered
  // into the scatter's stream by event - no host wait.
  if (!pendingReboundWritebacks_.empty()) {
    std::vector<const DataBuffer*> touched;
    touched.reserve(scatterOutputs.size() + scatterInputs.size());
    for (NDArray* array : scatterOutputs) {
      if (array != nullptr && array->dataBuffer() != nullptr) touched.push_back(array->dataBuffer());
    }
    for (NDArray* array : scatterInputs) {
      if (array != nullptr && array->dataBuffer() != nullptr) touched.push_back(array->dataBuffer());
    }
    cudaStream_t* scatterStream = ctx->getCudaStream();
    const std::string writebackError = flushDirtyReboundWritebacksForBuffers(
        touched, scatterStream != nullptr ? *scatterStream : nullptr);
    if (!writebackError.empty()) {
      const std::string detail = "executeKvScatterPostExec: REBOUND write-back before scatter failed: " +
                                 writebackError;
      DSP_DIAG(EXECUTE, "%s", detail.c_str());
      recordPlanFailureIfMissing(Status::KERNEL_FAILURE, detail);
      return Status::KERNEL_FAILURE;
    }
  }
#endif

  DSP_DIAG(EXECUTE, "executeKvScatterPostExec: checked scatter %d pairs, device-owned position",
           static_cast<int>(scatterInputs.size()));
  sd::ops::helpers::kvScatterRuntimeScatter(kvScatterRuntime_, scatterOutputs.data(),
      scatterInputs.data(), static_cast<int>(scatterInputs.size()), ctx);
  if (sd::ops::helpers::kvScatterRuntimePoll(kvScatterRuntime_, report)) {
    const std::string detail = "plan KV scatter position " + std::to_string(report.position) +
        " is outside [0, " + std::to_string(report.limit) + ")";
    THROW_EXCEPTION(detail.c_str());
  }
  return Status::OK;
  } catch (const std::exception& error) {
    const std::string detail = std::string("executeKvScatterPostExec: ") + error.what();
    recordPlanFailureIfMissing(Status::KERNEL_FAILURE, detail);
    return Status::KERNEL_FAILURE;
  }
}

void NativeDynamicShapePlan::releaseKvScatterResources() {
  // Note: kvPositionDevice_ is owned by the caller (Java side), not by the plan.
  // The plan does NOT free it — it's managed by the Java UnifiedKvCacheManager
  // or whoever called configureKvScatter. We just clear the pointer.
  sd::ops::helpers::kvScatterRuntimeDestroy(kvScatterRuntime_);
  kvScatterRuntime_ = nullptr;
  kvScatterEntries_.clear();
  deviceManagedExternalInputAddrs_.clear();
  g_deviceManagedExternalEpoch.fetch_add(1, std::memory_order_release);
  kvPositionDevice_ = nullptr;
  kvScatterConfigured_ = false;
}

// ─── Backend resolution (one-time, at segment build) ────────────────────────

SelectedBackend NativeDynamicShapePlan::resolveBackendForSegment(bool isBackendEligible) {
  if (!isBackendEligible) {
    // Segments that require plan-level execution (control flow or dynamic
    // output extent) cannot be handed to a graph recorder/compiler backend.
    // Strict modes reject this explicit path rather than silently falling back.
    return SelectedBackend::SLOT_BY_SLOT;
  }

  // Explicit replay modes are plan-level execution contracts, not graph-backend
  // implementations. Every compiler/recorder backend is resolved by the same
  // platform catalog path below.
  if (graphExecutionMode_ == GraphExecutionMode::GEM_EMULATED_REPLAY) {
    return SelectedBackend::EMULATED_REPLAY;
  }
  if (graphExecutionMode_ == GraphExecutionMode::GEM_PORTABLE_REPLAY) {
    return platformResolvePortableReplayBackend();
  }

  const ModeContract modeContract = ModeContract::forMode(graphExecutionMode_);
  if (modeContract.isSlotBySlot) {
    return SelectedBackend::SLOT_BY_SLOT;
  }

  // Compiler and recorder implementations share one resolver lane. Generic DSP
  // code asks the catalog whether the request is resolvable; it never classifies
  // a backend as CPU, GPU, TPU, NNAPI, or JIT.
  const bool hasResolvedGraphBackend = !getGraphBackendCandidates().empty();
  if (hasResolvedGraphBackend || modeContract.requiresCompilation) {
    return SelectedBackend::GRAPH_BACKEND;
  }
  if (modeContract.usesGraphCapture) {
    return platformResolveBackend(true);
  }
  return SelectedBackend::SLOT_BY_SLOT;
}

// Definition for the forward declaration above setSegmentBackendOverride().
// See that comment for the rationale (single shared admission predicate).
void beginBuildSegmentsAdmissionMemo(const NativeSlot* slots);
void endBuildSegmentsAdmissionMemo();
}  // namespace graph
namespace kernelspec {
void beginBuildSegmentsConstSourceMemo(const graph::NativeSlot* slots, int numSlots);
void endBuildSegmentsConstSourceMemo();
}  // namespace kernelspec
namespace graph {

static int backendAdmissionCostTier(const GraphBackend* backend) {
  if (backend == nullptr) return 1;
  const char* engine = backend->kernelLaneEngine();
  if (engine == nullptr || engine[0] == '\0') return 1;
  kernelspec::RegisteredLaneTables tables;
  if (!kernelspec::findLaneTables(engine, tables)) return 1;
  if (tables.hasProbeEmission) return 2;
  const kernelspec::LaneTableTraits& traits = tables.traits(tables.accessor);
  // Probe-free lowering lanes (e.g. Triton CPU/GPU) admit mixed segments on the first
  // admitted slot in O(1), whereas delegation lanes (OneDNN Graph, MLX) validate every
  // slot before declining. Checking tier 0 -> tier 1 -> tier 2 is an exact boolean OR.
  return traits.kind == kernelspec::LaneKind::LOWERING ? 0 : 1;
}

static bool backendHasEmissionProbe(const GraphBackend* backend) {
  return backendAdmissionCostTier(backend) == 2;
}

static bool graphBackendAdmitsSegment(
    const GraphSegmentDef& def, const GraphBackendRequest& request,
    const std::vector<GraphBackend*>& candidates, NativeSlot* slots,
    std::vector<GraphBackend*>* resolvedOut, std::string* rejectionOut) {
  std::vector<GraphBackend*> resolved;
  const bool dataDependentExtent =
      rangeHasDataDependentExtent(slots, def.startSlot, def.endSlot);
  if (def.isCapturable) {
    if (resolvedOut == nullptr) {
      // Boolean-only admission check: stop at the first admitting candidate
      // instead of probing every lower-priority fallback backend. Check
      // probe-free lowering lanes (O(1) mixed admission), then probe-free
      // delegation lanes, then lanes whose admission invokes vendor compile_model
      // emission probes (exact boolean OR).
      for (int tier = 0; tier < 3 && resolved.empty(); ++tier) {
        for (GraphBackend* backend : candidates) {
          if (backend == nullptr || !backend->isAvailable() || !backend->isResolvable(request)) continue;
          if (backendAdmissionCostTier(backend) != tier) continue;
          if (dataDependentExtent && !backend->planningPolicy(request).supportsDataDependentExtents) continue;
          if (backend->canResolveSegment(request, slots, def.startSlot, def.endSlot)) {
            resolved.push_back(backend);
            break;
          }
        }
      }
    } else {
      resolved = GraphBackendResolver::resolveSegment(request, candidates, slots,
                                                        def.startSlot, def.endSlot,
                                                        nullptr, dataDependentExtent);
    }
  }
  if (resolvedOut != nullptr) {
    *resolvedOut = resolved;
  }
  const bool admitted = def.isCapturable && !resolved.empty();
  if (rejectionOut != nullptr) {
    // Only on a decline: each candidate's own reason, so an explicit override
    // reports why its lane declined instead of a bare "does not admit".
    if (admitted) {
      rejectionOut->clear();
    } else if (!def.isCapturable) {
      *rejectionOut = "the segment is not capturable: " +
                      segmentUncapturableReason(request, candidates, slots, def.startSlot, def.endSlot);
    } else {
      *rejectionOut = GraphBackendResolver::segmentRejection(
          request, candidates, slots, def.startSlot, def.endSlot, dataDependentExtent);
    }
  }
  return admitted;
}

void NativeDynamicShapePlan::placeSegmentBackend(
    GraphSegment& seg, const GraphBackendRequest& request,
    const std::vector<GraphBackend*>& candidates) {
  const ModeContract modeContract = ModeContract::forMode(graphExecutionMode_);
  const bool compilerPlacement =
      modeContract.requiresCompilation || modeContract.needsJitBackend;
  bool allNativeHostLoop = seg.def.startSlot <= seg.def.endSlot;
  for (int s = seg.def.startSlot; allNativeHostLoop && s <= seg.def.endSlot; ++s) {
    if (!slots_[s].hasOpTrait(sd::ops::OP_TRAIT_NATIVE_HOST_LOOP)) {
      allNativeHostLoop = false;
    }
  }
  if (allNativeHostLoop &&
      graphExecutionMode_ != GraphExecutionMode::GEM_EMULATED_REPLAY &&
      !getResolvedGraphBackendPlanningPolicy().requiresCompleteLowering) {
    seg.def.isCapturable = false;
    seg.def.selectedBackend = SelectedBackend::SLOT_BY_SLOT;
    return;
  }
  if (!compilerPlacement) {
    // Recorder-only modes (CUDA_GRAPHS, SLOT_BY_SLOT, etc.) do not require a
    // GraphBackend candidate; platformResolveBackend owns their placement.
    seg.def.selectedBackend = resolveBackendForSegment(seg.def.isCapturable);
    return;
  }
  // Each candidate's decline reason is built only when BACKEND diagnostics
  // are on, so the EMULATED_REPLAY placement below can say why no graph
  // backend took the range (an all-native-region range, ADR-0168, otherwise
  // shows only as "backend=?").
  // A provisional build (buildSegments' ADR-0141 case 4: no external-input shape recorded or the shape pre-pass not
  // run) declines every reading slot at its first unrecorded operand and is re-placed by
  // resolveProvisionalAdmissionIfNeeded before the first compile, so its decline is no reason and is not built.
  const bool provisional = segmentsAdmittedWithoutSources_;
  const bool explainDecline = DSP_DIAG_ENABLED(BACKEND) && !provisional;
  std::string declineReason;
  const bool graphBackendAdmitted = graphBackendAdmitsSegment(
      seg.def, request, candidates, slots_, nullptr, explainDecline ? &declineReason : nullptr);
  auto emitDeclineDiag = [&](const char* placementLabel) {
    // The joined reason names every candidate and routinely exceeds one event's DSP_DIAG_MSG_LEN message, which
    // would cut later candidates off. It goes out in numbered parts that each fit, so a reader that concatenates
    // parts 1..n of one placement recovers the whole reason.
    constexpr size_t kReasonPart = 384;
    const size_t parts = declineReason.empty() ? 1 : (declineReason.size() + kReasonPart - 1) / kReasonPart;
    for (size_t part = 0; part < parts; part++) {
      const std::string piece = declineReason.substr(part * kReasonPart, kReasonPart);
      DSP_DIAG(BACKEND, "seg[%d-%d] placed on %s: no graph backend admitted the range [part %zu/%zu]: %s",
               seg.def.startSlot, seg.def.endSlot, placementLabel, part + 1, parts, piece.c_str());
    }
  };
  if (!graphBackendAdmitted && modeContract.allowsFallback) {
    // Placement is decided before execution: graph candidates have already
    // rejected this range, so its third-tier owner is the platform's own
    // replay. In a capturing mode a capturable range gets the platform's
    // portable replay backend, the same answer compileAndSealSegments gives a
    // range no compiler admitted: CUDA records the native slots into a real
    // device graph (DEVICE_REPLAY), which is what the capture admission
    // (capacity headroom, retry) governs. Where the platform's portable replay
    // is itself the catalog lane that just declined (Vulkan: GRAPH_BACKEND),
    // or the mode does not capture, or a pin forbids any tier absorbing its
    // lane's rejection, the owner is explicit replay. No backend execution
    // failure is involved.
    SelectedBackend thirdTier = SelectedBackend::EMULATED_REPLAY;
    if (seg.def.isCapturable && modeContract.usesGraphCapture && !request.explicitSegmentOverride) {
      const SelectedBackend portable = platformResolvePortableReplayBackend();
      if (portable != SelectedBackend::GRAPH_BACKEND) thirdTier = portable;
    }
    seg.def.selectedBackend = thirdTier;
    if (provisional) {
      DSP_DIAG(BACKEND,
               "seg[%d-%d] provisionally placed on %s: admission deferred until the external-input shapes and the "
               "shape pre-pass are recorded (ADR-0141 case 4); re-placed before the first compile",
               seg.def.startSlot, seg.def.endSlot,
               thirdTier == SelectedBackend::EMULATED_REPLAY ? "EMULATED_REPLAY" : "the portable replay backend");
    } else if (explainDecline) {
      emitDeclineDiag(thirdTier == SelectedBackend::EMULATED_REPLAY ? "EMULATED_REPLAY"
                                                                    : "the portable replay backend");
    }
  } else if (!graphBackendAdmitted && modeContract.requiresCompilation) {
    // Preserve strict mode semantics: dispatch reaches the graph lane and
    // reports the missing required lowering instead of silently selecting SBS.
    // Every platform's override returns GRAPH_BACKEND (Vulkan's GEM_TRITON
    // lane is the catalog's VulkanGraphBackend); the hook remains the one
    // place a platform could name another compiled replay backend.
    seg.def.selectedBackend =
        platformCompilerReplayBackend(graphExecutionMode_);
    // A capability-partitioned requiresCompilation mode without requiresCompleteLowering
    // (e.g. GEM_MLX, GEM_OPENVINO) takes unadmitted ranges out of capture and runs them
    // natively in dispatchSegment without invoking executeSegmentWithGraphBackend, so
    // emit the placement decline here whenever BACKEND diagnostics are enabled.
    if (explainDecline) {
      emitDeclineDiag(seg.def.isCapturable ? "GRAPH_BACKEND" : "native range");
    }
  } else {
    seg.def.selectedBackend = resolveBackendForSegment(graphBackendAdmitted);
  }
}

// ─── Freeze-time resegmentation ──────────────────────────────────────────────
//
// After shapes freeze, existing CUDA graph handles from warmup captures are
// invalid (pointer addresses may have changed). This cleans up GPU resources
// and rebuilds segments so fresh captures can occur with frozen shapes.

// Two segmentations are the same when every segment covers the same range
// with the same build-time admission and placement. Runtime state (shape keys,
// allFrozenConstants, which the post-freeze scan sets) is not compared.
static bool sameSegmentation(const std::vector<GraphSegment>& a, const std::vector<GraphSegment>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); i++) {
    const GraphSegmentDef& x = a[i].def;
    const GraphSegmentDef& y = b[i].def;
    if (x.startSlot != y.startSlot || x.endSlot != y.endSlot ||
        x.isCapturable != y.isCapturable ||
        x.isFunctionalReplayEligible != y.isFunctionalReplayEligible ||
        x.hasValueDepOps != y.hasValueDepOps ||
        x.hasDynamicBoundaryInputs != y.hasDynamicBoundaryInputs ||
        x.rangeHasDataDependentExtent != y.rangeHasDataDependentExtent ||
        x.externalInputIndexGuardSlots != y.externalInputIndexGuardSlots ||
        x.cachePositionGuardSlots != y.cachePositionGuardSlots ||
        x.bandBoundGuardCandidateSlots != y.bandBoundGuardCandidateSlots ||
        x.backendOverride != y.backendOverride ||
        x.selectedBackend != y.selectedBackend) {
      return false;
    }
  }
  return true;
}

bool NativeDynamicShapePlan::resegmentForFreeze(bool allowCaptureMemoryBudget, bool forceRebuild,
                                                bool* keptUnchangedSegments) {
  if (keptUnchangedSegments != nullptr) *keptUnchangedSegments = false;
  const ModeContract modeContract = ModeContract::forMode(graphExecutionMode_);
  const bool useCaptureMemoryBudget = allowCaptureMemoryBudget &&
      modeContract.usesGraphCapture && !modeContract.requiresCompilation &&
      platformEstimateCaptureBudget() != SIZE_MAX;
  const bool mergeSegments = Environment::getInstance().dspFreezeMergeSegments();
  // `forceRebuild` is set only by resolveProvisionalAdmissionIfNeeded()'s
  // ADR-0141 case-4 catch-up: that call MUST rebuild against the now-live
  // lastExternalInputs_ regardless of the merge-segments config or current
  // segment count, since the existing segmentation was admitted with no live
  // sources at all and may be wrong, not merely suboptimal. Every other
  // caller (normal freeze, auto-seal) leaves this false and keeps the
  // existing early-return behavior unchanged.
  if (!forceRebuild) {
    if (!mergeSegments && !useCaptureMemoryBudget) {
      if (keptUnchangedSegments != nullptr && !segments_.empty()) {
        for (auto& seg : segments_) seg.exec.markArgsStale();
        *keptUnchangedSegments = true;
      }
      return false;
    }
  }
  int oldSegCount = static_cast<int>(segments_.size());
  if (!forceRebuild) {
    // When there is already at most 1 segment and admission is still provisional
    // (no live shapes yet), memory-budget splitting has 0 bytes per slot and
    // resolveProvisionalAdmissionIfNeeded() will forceRebuild once shapes arrive.
    if (oldSegCount <= 1 && (!useCaptureMemoryBudget || segmentsAdmittedWithoutSources_)) {
      if (keptUnchangedSegments != nullptr && !segments_.empty()) {
        for (auto& seg : segments_) seg.exec.markArgsStale();
        *keptUnchangedSegments = true;
      }
      return false;
    }
  }

  // ADR-0167 fail-closed (Level 2), BEFORE any state is discarded: when this rebuild is a final
  // admission (the same non-provisional test buildSegments() applies), every slot pinned by a
  // nd4j.dsp.opBackendPriority rule that excludes `native` must be admitted by a backend the rule
  // lists. A violation throws with the previous segmentation untouched, so a retry repeats the same
  // failure instead of finding a plan with no segments.
  {
    const GraphBackendRequest admissionRequest = makeGraphBackendRequest();
    const bool externalSourcesPending =
        numExternalInputs_ > 0 &&
        (admissionRequest.externalInputShapeInfos == nullptr ||
         admissionRequest.numExternalInputShapeInfos < numExternalInputs_);
    if (shapePrePassDone_ && !externalSourcesPending) {
      const std::string pinFailure = sd::graph::graphLaneRoutingSlotFailure(
          slots_, numSlots_, outputSlots_, totalOutputSlots_, admissionRequest, getGraphBackendCandidates());
      if (!pinFailure.empty()) {
        recordPlanFailureIfMissing(Status::KERNEL_FAILURE, pinFailure);
        throw sd::graph::GraphLanePolicyViolation(pinFailure);
      }
    }
  }

  // Only a graph-backend artifact survives the seal. A segment that already
  // failed keeps no state worth preserving (the rebuild gives it the retry a
  // fresh segment gets), and a raw stream warmup capture (replayHandle without
  // a resolved GraphBackend) is invalid once shapes freeze (see above), so
  // either forces the rebuild.
  bool keepCandidate = keptUnchangedSegments != nullptr && !forceRebuild && !segments_.empty();
  for (const auto& seg : segments_) {
    const bool hasRawWarmupCapture =
        seg.exec.replayHandle != nullptr && seg.resolvedGraphBackend == nullptr;
    if (seg.exec.compilationFailed || hasRawWarmupCapture ||
        !seg.exec.compositeReplaySchedule.mergedReplayHandles.empty() ||
        !seg.exec.compositeReplaySchedule.compositeReplayHandles.empty()) {
      keepCandidate = false;
    }
  }

  if (keepCandidate) {
    // Fast path: when the plan already has a contiguous full-plan capturable
    // segmentation admitted on live sources (e.g. from resolveProvisionalAdmissionIfNeeded,
    // which already ran buildSegments(true) with shapePrePassDone_ == true and live
    // lastExternalInputRecords_, or any 1-segment full-plan cover), verify in O(numSlots)
    // that every live output matches its cached shape with zero offset, no slot has a
    // dynamic output size, and every segment's live output footprint still fits within
    // captureBudget. In that case re-running buildSegments() produces identical boundaries
    // only to discard the duplicate rebuild, so skip the full-plan re-description & admission.
    if (!segments_.empty() && (segments_.size() == 1 || numExternalInputs_ > 0) &&
        !segmentsAdmittedWithoutSources_ && shapePrePassDone_ && numSlots_ > 0) {
      bool contiguousResolvedCover =
          segments_.front().def.startSlot == 0 &&
          segments_.back().def.endSlot == numSlots_ - 1;
      for (size_t idx = 0; contiguousResolvedCover && idx < segments_.size(); ++idx) {
        const GraphSegment& seg = segments_[idx];
        if (!seg.def.isCapturable || seg.def.endSlot < seg.def.startSlot) {
          contiguousResolvedCover = false;
          break;
        }
        if (idx > 0 && segments_[idx - 1].def.endSlot + 1 != seg.def.startSlot) {
          contiguousResolvedCover = false;
          break;
        }
      }
      if (contiguousResolvedCover) {
        const size_t captureBudget =
            useCaptureMemoryBudget ? platformEstimateCaptureBudget() : SIZE_MAX;
        bool unchangedSegmentation = true;
        for (const GraphSegment& seg : segments_) {
          size_t segOutputBytes = 0;
          for (int s = seg.def.startSlot; s <= seg.def.endSlot; ++s) {
            const NativeSlot& slot = slots_[s];
            if (slot.hasDynamicOutputSize()) {
              unchangedSegmentation = false;
              break;
            }
            for (int k = 0; k < slot.wiring.numOutputs; ++k) {
              const int outIdx =
                  slot.wiring.outputSlotIndices != nullptr ? slot.wiring.outputSlotIndices[k] : -1;
              if (outIdx < 0 || outIdx >= totalOutputSlots_) continue;
              NDArray* liveOut = outputSlots_ != nullptr ? outputSlots_[outIdx] : nullptr;
              if (liveOut == nullptr) continue;
              if (liveOut->offset() < 0) {
                unchangedSegmentation = false;
                break;
              }
              const LongType* liveInfo = liveOut->shapeInfo();
              const LongType* cachedInfo =
                  static_cast<size_t>(k) < slot.shapeCache.cachedOutputShapes.size()
                      ? slot.shapeCache.cachedOutputShapes[static_cast<size_t>(k)]
                      : nullptr;
              if (liveInfo == nullptr || cachedInfo == nullptr) {
                unchangedSegmentation = false;
                break;
              }
              if (liveInfo != cachedInfo) {
                if (ArrayOptions::dataType(liveInfo) != ArrayOptions::dataType(cachedInfo) ||
                    shape::order(liveInfo) != shape::order(cachedInfo) ||
                    !shape::shapeEquals(liveInfo, cachedInfo) ||
                    !shape::strideEquals(liveInfo, cachedInfo)) {
                  unchangedSegmentation = false;
                  break;
                }
              }
              if (useCaptureMemoryBudget) {
                const size_t outBytes =
                    static_cast<size_t>(liveOut->lengthOf()) * liveOut->sizeOfT();
                if (outBytes > captureBudget || segOutputBytes > captureBudget - outBytes) {
                  unchangedSegmentation = false;
                  break;
                }
                segOutputBytes += outBytes;
              }
            }
            if (!unchangedSegmentation) break;
          }
          if (!unchangedSegmentation) break;
        }
        if (unchangedSegmentation) {
          refreshDynamicSegmentBoundaryAnalysis();
          for (auto& seg : segments_) {
            seg.exec.markArgsStale();
          }
          DSP_DIAG(SEGMENT,
                   "RESEGMENT: %d -> %d segments unchanged (O(N) fast-path resolved full-plan cover "
                   "within captureBudget); kept existing segments and their compiled state "
                   "(captureMemoryBudget=%d)",
                   oldSegCount, static_cast<int>(segments_.size()),
                   useCaptureMemoryBudget ? 1 : 0);
          *keptUnchangedSegments = true;
          return false;
        }
      }
    }

    // Build the candidate segmentation while the existing segments are parked.
    // Moving the vector keeps every parked GraphSegment at its address, so
    // backend runtime-cache entries keyed by that address stay valid whichever
    // set survives.
    std::vector<GraphSegment> existing = std::move(segments_);
    segments_.clear();
    try {
      buildSegments(useCaptureMemoryBudget);
    } catch (...) {
      for (auto& seg : existing) platformCleanupSegmentForRebuild(seg);
      nativeRangeSegments_.clear();
      throw;
    }
    if (sameSegmentation(existing, segments_)) {
      // buildSegments() already applied this boundary set's slot-side effects
      // (fused chains cut at the same boundaries). The candidates were only
      // admitted and placed; they get the same platform cleanup as any segment
      // leaving the plan.
      for (auto& seg : segments_) platformCleanupSegmentForRebuild(seg);
      segments_ = std::move(existing);
      refreshDynamicSegmentBoundaryAnalysis();
      for (auto& seg : segments_) {
        // AUTO_SEAL replaces frozen refs right after this; rebind arguments
        // before the next dispatch instead of trusting warmup-time addresses.
        seg.exec.markArgsStale();
      }
      DSP_DIAG(SEGMENT,
               "RESEGMENT: %d -> %d segments unchanged; kept existing segments and their "
               "compiled state (captureMemoryBudget=%d)",
               oldSegCount, static_cast<int>(segments_.size()),
               useCaptureMemoryBudget ? 1 : 0);
      *keptUnchangedSegments = true;
      return false;
    }
    for (auto& seg : existing) platformCleanupSegmentForRebuild(seg);
    existing.clear();
    nativeRangeSegments_.clear();
    DSP_DIAG(SEGMENT,
             "RESEGMENT: %d -> %d segments (shapes available; captureMemoryBudget=%d)",
             oldSegCount, static_cast<int>(segments_.size()),
             useCaptureMemoryBudget ? 1 : 0);
    return true;
  }

  // Cleanup every segment's platform-owned state before its identity is destroyed.
  // Composite-only/JIT segments may have no monolithic replayHandle but can still own
  // backend runtime-cache entries keyed by the GraphSegment address.
  for (auto& seg : segments_) {
    platformCleanupSegmentForRebuild(seg);
  }
  segments_.clear();
  nativeRangeSegments_.clear();

  buildSegments(useCaptureMemoryBudget);

  DSP_DIAG(SEGMENT,
           "RESEGMENT: %d -> %d segments (shapes available; captureMemoryBudget=%d)",
           oldSegCount, static_cast<int>(segments_.size()),
           useCaptureMemoryBudget ? 1 : 0);
  return true;
}

int NativeDynamicShapePlan::dropSegmentsCompiledBeforeFrozenConstants(const char* reason) {
  int dropped = 0;
  for (auto& seg : segments_) {
    bool holdsFrozenConstant = false;
    bool holdsLiveSlot = false;
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      if (slots_[s].frozenConstantSlot()) {
        holdsFrozenConstant = true;
      } else {
        holdsLiveSlot = true;
      }
    }
    // Only mixed segments (containing both frozen-constant and live slots) need
    // recompilation without the frozen-constant slots. An all-frozen-constant segment
    // (holdsLiveSlot == false) never executes its compiled kernel again (FROZEN_CONST_SKIP),
    // so keeping its pre-seal compiled state preserves its true compilation provenance.
    if (!holdsFrozenConstant || !holdsLiveSlot) continue;
    // The same reset a rebuilt segment starts from (resegmentForFreeze's
    // cleanup, then applyPostResegmentRestoration's warmup readiness), so
    // phaseCompile compiles it without the frozen-constant slots.
    platformCleanupSegmentForRebuild(seg);
    clearNativeRangeSegmentsForSlotRange(seg.def.startSlot, seg.def.endSlot);
    seg.def.shapeKeyState = ShapeKeyState{};
    SegmentLifecycle::initSegmentPhase(seg.exec, seg.def.startSlot, seg.def.endSlot);
    seg.exec.executionCount = 1;
    dropped++;
    DSP_DIAG(SEGMENT,
             "%s: seg[%d-%d] kept across the seal but holds a frozen-constant slot; "
             "dropped its pre-seal compiled state",
             reason, seg.def.startSlot, seg.def.endSlot);
  }
  return dropped;
}

// ─── Shared post-resegment restoration (ADR-0141 case-4) ───────────────────
//
// phaseFreeze(), execute()'s auto-seal, and the provisional catch-up below
// all call resegmentForFreeze() and then need the new segment boundaries put
// back into a consistent state. Factored into one helper so the provisional
// re-run is identical to a normal freeze rather than a hand-copied subset.
void NativeDynamicShapePlan::applyPostResegmentRestoration(bool warmupAlreadyRanThisCall,
                                                            const char* reason) {
  disableFusedChainsAcrossSegmentBoundaries(slots_, numSlots_, segments_, reason);

  if (warmupAlreadyRanThisCall) {
    // auto-seal style: a warmup already ran earlier THIS execute() call,
    // before the resegment fired. The freshly rebuilt GraphSegment records
    // start with zero-valued execution counters even though this execute()
    // just warmed the plan for the current shapes — restore that readiness
    // directly instead of resetForWarmup(), which would discard the
    // argument-table state the warmup already populated for these slots.
    int restoredWarmupSegments = 0;
    for (auto& seg : segments_) {
      SegmentLifecycle::initSegmentPhase(seg.exec, seg.def.startSlot, seg.def.endSlot);
      seg.exec.executionCount = 1;
      restoredWarmupSegments++;
    }
    DSP_DIAG(COMPILE, "%s: restored warmup readiness after resegment segments=%d",
             reason, restoredWarmupSegments);
  } else {
    // freeze style: no warmup has run yet this call (phaseFreeze's own
    // resegment, and the provisional catch-up below, both run before any
    // warmup this call).
    for (auto& seg : segments_) {
      seg.exec.resetForWarmup();
      seg.exec.markArgsStale();
      // compilationFailed is managed by lifecycle (markFailed/reset) — not reset here
    }
  }
}

// ─── ADR-0141 case-4: provisional admission catch-up ───────────────────────
//
// buildSegments() marks admission provisional until both external shape records
// and the initial internal-producer shape pass are available. Even a plan with
// no external inputs can under-admit a consumer of an internal producer.
// execute()/precompilePlan() prepare those sources before calling this catch-up,
// strictly before phaseCompile/backend compile or capture. Only buildSegments()
// sets the flag; execution never re-arms it after compilation.
//
// Keyed on segmentsAdmittedWithoutSources_ itself, not isShapesFrozen():
// a brand-new plan frozen via setShapesFrozen(true) already has
// isShapesFrozen()==true with no compiled artifacts and no captured graphs
// yet (phaseFreeze() unconditionally calls
// planLifecycle_.invalidateCompilation(...) at its end), so resegmenting
// here discards nothing.
void NativeDynamicShapePlan::resolveProvisionalAdmissionIfNeeded() {
  if (!segmentsAdmittedWithoutSources_) return;

  // Lifecycle bug guard: once replaying or compiled, segmentation is baked
  // into captured graphs / compiled kernels. Resegmenting here instead of
  // throwing would silently discard those artifacts without anyone knowing
  // admission had been provisional all along. Every path that can set the
  // flag (buildSegments()) runs strictly before the first compile/capture,
  // and every path that holds live externalInputs (execute(),
  // precompilePlan()) calls this before compiling — so reaching here with
  // either condition true means some call site skipped the catch-up.
  if (planLifecycle_.isReplaying() || planLifecycle_.compilationDone) {
    DSP_DIAG(SEGMENT,
             "LIFECYCLE_BUG: segmentsAdmittedWithoutSources_ still set while "
             "isReplaying=%d compilationDone=%d -- provisional admission was "
             "never resolved before compile/capture",
             planLifecycle_.isReplaying() ? 1 : 0, planLifecycle_.compilationDone ? 1 : 0);
    THROW_EXCEPTION(
        "NativeDynamicShapePlan::resolveProvisionalAdmissionIfNeeded: provisional "
        "segment admission (segmentsAdmittedWithoutSources_) was never resolved "
        "before compile/capture -- this is a lifecycle bug, not a data absence");
  }

  if (!shapePrePassDone_ ||
      (numExternalInputs_ > 0 && lastExternalInputRecords_.empty())) {
    // Do not consume the one-time catch-up before producer shapes are ready.
    // An empty external table is complete for a zero-external-input plan.
    return;
  }

  DSP_DIAG(SEGMENT,
           "PROVISIONAL_RESEGMENT: re-resolving segmentation with recorded "
           "externalInputShapeInfos (numExternalInputs=%zu) before first compile/capture",
           lastExternalInputRecords_.size());
  const bool resegmented = resegmentForFreeze(true, /*forceRebuild=*/true);
  if (resegmented) {
    applyPostResegmentRestoration(/*warmupAlreadyRanThisCall=*/false, "PROVISIONAL_RESEGMENT");
  }
  segmentsAdmittedWithoutSources_ = false;
}

// ─── Graph segmentation for GPU graph capture ───────────────────────────────

void NativeDynamicShapePlan::refreshDynamicSegmentBoundaryAnalysis() {
  hasDynamicSegmentBoundaries_ = false;
  for (auto& segment : segments_) {
    // An external shape control is a boundary input too: its value, not a
    // plan-internal producer, sets an extent inside the segment.
    segment.def.hasDynamicBoundaryInputs =
        dsp::segmentHasDynamicCrossSegmentInput(segment, slots_, numSlots_) ||
        dsp::segmentHasExternalShapeControl(segment, slots_, numSlots_);
    hasDynamicSegmentBoundaries_ =
        hasDynamicSegmentBoundaries_ || segment.def.hasDynamicBoundaryInputs;
    if (segment.def.hasDynamicBoundaryInputs) {
      DSP_DIAG_SEG(SHAPE, segment.def.startSlot,
                   "DYNAMIC_SEGMENT_BOUNDARY: seg[%d-%d] requires ordered shape-key validation",
                   segment.def.startSlot, segment.def.endSlot);
    }
  }
}

void NativeDynamicShapePlan::buildSegments(bool captureMemoryBudgetReady) {
  if (numSlots_ == 0) {
    hasDynamicSegmentBoundaries_ = false;
    DSP_DIAG(SEGMENT, "buildSegments: skipped (numSlots=0)");
    return;
  }
  const bool profileBuildSegs = DSP_DIAG_ENABLED(TIMING);
  const auto tBuildSegs0 = profileBuildSegs ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

  // Segmentation-level shape-variance classification (ADR-0135 S1/S2 data
  // point): a slot transitively downstream of a dynamic-output-size producer
  // (NonMaxSuppression, single-arg Where, Unique, NonZero) has a
  // runtime-varying shape even when the slot's own op carries no such trait
  // (gather/reduce_sum/size reading a kept-box count). Such a slot can never
  // be a member of a monolithic replaying range that bakes shapes at
  // capture/compile time — a later execution with a different upstream count
  // would replay a kernel compiled for the wrong shape and silently produce
  // wrong values. Computed once here via computeDynamicOutputSizeTaintedSlots
  // (DspAnalysisUtils.h, backend-generic, no CUDA-specific code involved) and
  // shared with detectFrozenConstants()'s freeze-eligibility check so the
  // propagation is not duplicated. Deliberately independent of the
  // persistent flags.isDynamicShape field, which also gets promoted by
  // runtime shape drift (e.g. KV-cache slices) that today's working capture
  // paths rely on — folding that broader, monotonic flag into capturability
  // would wrongly exclude already-correct capture ranges. A frozen-constant
  // slot is exempt: once sealed it is a one-time-baked, zero-compute value
  // (the capture audit already treats frozenConstantSlot() as transparent via
  // the FROZEN_CONSTANT CaptureOutputCoverage case — see classifyZeroNodeOutputs
  // in NativeDynamicShapePlan_cudagraph.cu), so excluding it here would only
  // cost a needless live gap, not fix a bug.
  // ADR-0144: a hard upstream exclusion of every dynamic-output-size-tainted
  // slot would permanently block where_np/NonZero-style ops from any compiled
  // lane, even on a backend whose GraphBackendPlanningPolicy sets
  // supportsDataDependentExtents and can report the real output shape back
  // after execution (currently OpenVinoGraphBackend). Only keep today's hard
  // exclusion when NO candidate backend in this execution mode's catalog has
  // the capability -- that preserves the exact current behavior (and exact
  // current CUDA-graph/Triton/replay safety) for every configuration that
  // does not have the capability compiled in or resolvable. This does not
  // touch NativeSlot::isCapturable() (the true CUDA-graph capturability
  // predicate): a capability-admitted range can still never be captured or
  // replayed, only compiler-topology-eligible (see isSlotBackendEligible
  // below and useCompilerTopologyEligibility). The real per-range admission
  // decision still goes through graphBackendAdmitsSegment ->
  // GraphBackendResolver::resolveSegment, which rejects a range no admitted
  // backend can actually lower.
  const auto& dynExtentProbeCandidates = getGraphBackendCandidates();
  const GraphBackendRequest dynExtentProbeRequest = makeGraphBackendRequest();
  bool anyCandidateSupportsDataDependentExtents = false;
  for (GraphBackend* backend : dynExtentProbeCandidates) {
    if (backend != nullptr &&
        backend->planningPolicy(dynExtentProbeRequest).supportsDataDependentExtents) {
      anyCandidateSupportsDataDependentExtents = true;
      break;
    }
  }

  const std::vector<bool> dynOutputSizeTainted =
      dsp::computeDynamicOutputSizeTaintedSlots(slots_, numSlots_, totalOutputSlots_);
  auto isDynOutputSizeExcluded = [&](int idx) {
    return dynOutputSizeTainted[idx] && !slots_[idx].frozenConstantSlot() &&
           !anyCandidateSupportsDataDependentExtents;
  };

  // Segmentation policy:
  //
  // Merge as many consecutive slots as possible into each capturable segment.
  // Each contiguous capturable run (with the same device) becomes ONE segment.
  // At runtime, if a segment's shapes are stable it gets captured once and
  // replayed every step. If shapes change, the segment recompiles via the
  // shape key cache — no physical splitting needed.
  //
  // Capturability: a slot is capturable iff:
  //   1. It is NOT data-dependent (where/unique/nms produce variable-length output)
  //   2. Value-dep-shape ops (reshape/concat/gather whose output SHAPE depends on
  //      runtime VALUES) are now capturable — computeSegmentShapeKey hashes actual
  //      data values of small inputs (≤32 elements), so value changes are detected.
  //      Segments containing these ops have hasValueDepOps=true, which forces shape
  //      key recomputation even when shapes are frozen.

  // Most ops are capturable. The shapeKey system handles dynamic shapes:
  // - computeSegmentShapeKey hashes input values for small arrays
  // - hasValueDepOps forces recomputation even when frozen
  // - cache miss triggers recompilation with correct shapes
  // EXCEPTION: Data-dependent ops (Where/1-input, unique, nms) require host
  // sync during execution to count/find variable-length elements. This host
  // sync invalidates CUDA graph capture (error 901). These ops must be in
  // their own non-capturable segment, executed slot-by-slot.
  // Segment topology is built ONCE and never changes. Only truly uncapturable
  // ops (data-dependent, control flow) create segment boundaries.
  // Segments are built once. A resolved backend may request a preferred
  // candidate size bound; the plan applies the same split mechanics without
  // knowing which backend supplied the policy.
  const GraphBackendPlanningPolicy segmentBackendPolicy =
      getResolvedGraphBackendPlanningPolicy();
  struct BuildSegmentsAdmissionMemoGuard {
    BuildSegmentsAdmissionMemoGuard(const NativeSlot* s, int n) {
      beginBuildSegmentsAdmissionMemo(s);
      kernelspec::beginBuildSegmentsConstSourceMemo(s, n);
    }
    ~BuildSegmentsAdmissionMemoGuard() {
      kernelspec::endBuildSegmentsConstSourceMemo();
      endBuildSegmentsAdmissionMemo();
    }
  } buildSegmentsMemoGuard(slots_, numSlots_);
  const bool separateMatrixMultiplySegments =
      segmentBackendPolicy.separateMatrixMultiplySegments;
  DSP_DIAG(SEGMENT,
           "buildSegments: BEGIN numSlots=%d separateMatrixMultiply=%d",
           numSlots_, separateMatrixMultiplySegments ? 1 : 0);
  const bool backendSegmentBound =
      segmentBackendPolicy.preferredMaxSegmentOps > 0;
  const int maxSegmentSize = backendSegmentBound
      ? segmentBackendPolicy.preferredMaxSegmentOps
      : 100000;
  const bool capabilityPartitioning =
      segmentBackendPolicy.requiresCapabilityPartitioning;
  const GraphBackendRequest segmentBackendRequest = makeGraphBackendRequest();
  // ADR-0141 case 4: admission needs internal producer shapes as well as
  // recorded external shapes. A newly constructed AUTO plan has neither; a
  // zero-external-input plan still needs its producer pre-pass. Reassign only
  // here, while building segments before compilation, never after a seal.
  const bool externalSourcesPending = numExternalInputs_ > 0 &&
      (segmentBackendRequest.externalInputShapeInfos == nullptr ||
       segmentBackendRequest.numExternalInputShapeInfos < numExternalInputs_);
  segmentsAdmittedWithoutSources_ = !shapePrePassDone_ || externalSourcesPending;
  if (segmentsAdmittedWithoutSources_) {
    DSP_DIAG(SEGMENT,
             "buildSegments: PROVISIONAL admission (prepass=%d externalSourcesPending=%d "
             "numExternalInputs_=%d) -- will re-resolve before first compile",
             shapePrePassDone_ ? 1 : 0, externalSourcesPending ? 1 : 0, numExternalInputs_);
  }
  const auto& segmentBackendCandidates = getGraphBackendCandidates();
  // ADR-0167 fail-closed backstop (Level 2): a nd4j.dsp.opBackendPriority rule that excludes `native`
  // forbids every path that would run its op anywhere but a listed graph backend. Final admission
  // (resolveProvisionalAdmissionIfNeeded -> resegmentForFreeze) proves that BEFORE it discards the
  // previous segmentation; this is the same proof for any other caller that reaches a final
  // (non-provisional) build, so no path forms segments for an unhonorable pin. A provisional build
  // has no live shapes to admit against and is proven when the catch-up re-resolves it.
  if (!segmentsAdmittedWithoutSources_) {
    const std::string pinFailure = sd::graph::graphLaneRoutingSlotFailure(
        slots_, numSlots_, outputSlots_, totalOutputSlots_, segmentBackendRequest, segmentBackendCandidates);
    if (!pinFailure.empty()) {
      // Keep admission unresolved so the next execute()/precompilePlan() repeats the catch-up and
      // this failure instead of running a plan that has no segments.
      segmentsAdmittedWithoutSources_ = true;
      recordPlanFailureIfMissing(Status::KERNEL_FAILURE, pinFailure);
      throw sd::graph::GraphLanePolicyViolation(pinFailure);
    }
  }
  // ADR-0167 per-op routing policy (Level 2, "graph lane"): the representative dtype of a slot's
  // output (cached output shape info first, so every consultation point agrees; see
  // representativeOutputDtype). UNKNOWN (nothing known yet) maps to the policy's own "no concrete
  // dtype" token and still matches a rule written without a ':dtype' clause.
  auto representativeDtypeForSlot = [this](int slotIdx) -> DataType {
    return sd::graph::representativeOutputDtype(slots_[slotIdx], outputSlots_, totalOutputSlots_);
  };
  // Hoist override/routing-policy absence check once for the whole buildSegments() pass.
  // When no per-segment override or DSP_GRAPH_LANE routing rule is active (the common case),
  // candidate lists and backend availability/resolvability are invariant across all slots,
  // avoiding per-slot std::vector allocations, cudaGetDevice() calls, and policy lookups.
  const bool noOverridesOrPolicyRules =
      segmentBackendOverrides_.empty() &&
      !sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::DSP_GRAPH_LANE);
  GraphBackendRequest capabilityRequest = segmentBackendRequest;
  capabilityRequest.capabilityOnly = true;
  std::vector<GraphBackend*> availSlotCandidates;
  std::vector<GraphBackend*> availCapCandidates;
  // Backends whose segment admission is strictly per-slot + same-device (currently
  // BACKEND_REPLAY_HANDLE lanes with lowersEverySlotOnDevice && requiresCapabilityPartitioning,
  // e.g. VulkanGraphBackend) can extend [start..end] incrementally in O(1) per slot instead of
  // re-scanning [start..end] in O(N^2) across hundreds of slots (e.g. 264k scans for 730 slots).
  struct CapPerSlotCache {
    bool conjunctive = false;
    std::vector<int8_t> slotAdmitted;  // 0 = unknown, 1 = admitted, -1 = rejected
    int prefixStart = -1;
    int prefixEnd = -1;
    bool prefixOk = false;
  };
  std::vector<CapPerSlotCache> availCapPerSlot;
  if (noOverridesOrPolicyRules) {
    availSlotCandidates.reserve(segmentBackendCandidates.size());
    availCapCandidates.reserve(segmentBackendCandidates.size());
    for (GraphBackend* backend : segmentBackendCandidates) {
      if (backend == nullptr || !backend->isAvailable()) continue;
      if (backend->isResolvable(segmentBackendRequest)) availSlotCandidates.push_back(backend);
      if (backend->isResolvable(capabilityRequest)) availCapCandidates.push_back(backend);
    }
    availCapPerSlot.resize(availCapCandidates.size());
    for (size_t b = 0; b < availCapCandidates.size(); ++b) {
      const GraphBackendPlanningPolicy bp = availCapCandidates[b]->planningPolicy(capabilityRequest);
      if (bp.artifactKind == GraphBackendArtifactKind::BACKEND_REPLAY_HANDLE &&
          bp.lowersEverySlotOnDevice && bp.requiresCapabilityPartitioning) {
        availCapPerSlot[b].conjunctive = true;
      }
    }
  }
  // A pinned slot (a rule that excludes `native`) is admitted on capability alone, like a segment
  // pinned by setSegmentBackendOverride: there is no competing native execution for a profitability
  // floor to lose to (makeSegmentGraphBackendRequest derives the same flags for the pinned segment).
  GraphBackendRequest pinnedSlotRequest = segmentBackendRequest;
  pinnedSlotRequest.capabilityOnly = true;
  pinnedSlotRequest.explicitSegmentOverride = true;
  auto resolveSlotCandidates = [&](int slotIndex) {
    if (!capabilityPartitioning) return std::vector<GraphBackend*>{};
    if (noOverridesOrPolicyRules) {
      std::vector<GraphBackend*> admitted;
      admitted.reserve(availSlotCandidates.size());
      for (GraphBackend* backend : availSlotCandidates) {
        if (backend->canResolveSlot(segmentBackendRequest, slots_, slotIndex)) {
          admitted.push_back(backend);
        }
      }
      if (admitted.empty() && DSP_DIAG_ENABLED(SEGMENT)) {
        for (GraphBackend* backend : segmentBackendCandidates) {
          if (backend == nullptr) continue;
          const std::string reason = backend->slotRejection(segmentBackendRequest, slots_, slotIndex);
          DSP_DIAG(SEGMENT, "slot %d op '%s' unadmitted by %s: %s", slotIndex,
                   slots_[slotIndex].ident.opName.c_str(), backend->name(), reason.c_str());
        }
      }
      return admitted;
    }
    const DataType slotDtype = representativeDtypeForSlot(slotIndex);
    const bool slotPinned = sd::graph::graphLaneRoutingPin(slots_[slotIndex], slotDtype).pinned;
    // ADR-0167: the slot's rule narrows the admission question to the backends it lists BEFORE any
    // backend is asked, exactly as resolveRangeLead below and graphLaneRoutingSlotFailure do. With no
    // rule this is the whole chain unchanged (applyGraphLaneRoutingPolicy returns its input), so an
    // unpinned plan still asks every candidate. Under a rule, a backend it excludes is never asked
    // canResolveSlot: its admission (and the ADR-0141 emission probe behind it, whose EMISSION_DEFECT
    // throws outside the census) cannot decide a slot the rule gave to another backend. resolveSlot is a
    // per-candidate order-preserving filter, so filtering first admits the same backends in the same
    // (rule) order as filtering after.
    const std::vector<GraphBackend*> allowed =
        sd::graph::applyGraphLaneRoutingPolicy(slots_[slotIndex], slotDtype, segmentBackendCandidates);
    std::vector<GraphBackend*> admitted = GraphBackendResolver::resolveSlot(
        slotPinned ? pinnedSlotRequest : segmentBackendRequest, allowed, slots_, slotIndex);
    // A slot no candidate admits leaves the lanes; name each allowed lane's own reason, and the rule for
    // the lanes it excluded (asking those would run their admission, which the rule forbids).
    if (admitted.empty() && DSP_DIAG_ENABLED(SEGMENT)) {
      for (GraphBackend* backend : allowed) {
        if (backend == nullptr) continue;
        const std::string reason = backend->slotRejection(segmentBackendRequest, slots_, slotIndex);
        DSP_DIAG(SEGMENT, "slot %d op '%s' unadmitted by %s: %s", slotIndex,
                 slots_[slotIndex].ident.opName.c_str(), backend->name(), reason.c_str());
      }
      if (allowed.size() != segmentBackendCandidates.size()) {
        const std::string rule = sd::graph::graphLaneRoutingPolicyKey(slots_[slotIndex], slotDtype);
        DSP_DIAG(SEGMENT, "slot %d op '%s': %zu of %zu graph backends excluded by rule '%s'", slotIndex,
                 slots_[slotIndex].ident.opName.c_str(), segmentBackendCandidates.size() - allowed.size(),
                 segmentBackendCandidates.size(), rule.c_str());
      }
    }
    return admitted;
  };
  // Short-circuiting variant of resolveSlotCandidates: returns true on the first
  // admitting candidate without probing lower-priority backends (e.g. OpenVINO/OneDNN).
  auto hasAnySlotCandidate = [&](int slotIndex) -> bool {
    if (!capabilityPartitioning) return false;
    if (noOverridesOrPolicyRules) {
      for (GraphBackend* backend : availSlotCandidates) {
        if (backend->canResolveSlot(segmentBackendRequest, slots_, slotIndex)) {
          return true;
        }
      }
      if (DSP_DIAG_ENABLED(SEGMENT)) {
        for (GraphBackend* backend : segmentBackendCandidates) {
          if (backend == nullptr) continue;
          const std::string reason = backend->slotRejection(segmentBackendRequest, slots_, slotIndex);
          DSP_DIAG(SEGMENT, "slot %d op '%s' unadmitted by %s: %s", slotIndex,
                   slots_[slotIndex].ident.opName.c_str(), backend->name(), reason.c_str());
        }
      }
      return false;
    }
    const DataType slotDtype = representativeDtypeForSlot(slotIndex);
    const bool slotPinned = sd::graph::graphLaneRoutingPin(slots_[slotIndex], slotDtype).pinned;
    const std::vector<GraphBackend*> allowed =
        sd::graph::applyGraphLaneRoutingPolicy(slots_[slotIndex], slotDtype, segmentBackendCandidates);
    const GraphBackendRequest& slotReq = slotPinned ? pinnedSlotRequest : segmentBackendRequest;
    for (GraphBackend* backend : allowed) {
      if (backend != nullptr && backend->isAvailable() && backend->isResolvable(slotReq) &&
          backend->canResolveSlot(slotReq, slots_, slotIndex)) {
        return true;
      }
    }
    if (DSP_DIAG_ENABLED(SEGMENT)) {
      for (GraphBackend* backend : allowed) {
        if (backend == nullptr) continue;
        const std::string reason = backend->slotRejection(segmentBackendRequest, slots_, slotIndex);
        DSP_DIAG(SEGMENT, "slot %d op '%s' unadmitted by %s: %s", slotIndex,
                 slots_[slotIndex].ident.opName.c_str(), backend->name(), reason.c_str());
      }
      if (allowed.size() != segmentBackendCandidates.size()) {
        const std::string rule = sd::graph::graphLaneRoutingPolicyKey(slots_[slotIndex], slotDtype);
        DSP_DIAG(SEGMENT, "slot %d op '%s': %zu of %zu graph backends excluded by rule '%s'", slotIndex,
                 slots_[slotIndex].ident.opName.c_str(), segmentBackendCandidates.size() - allowed.size(),
                 segmentBackendCandidates.size(), rule.c_str());
      }
    }
    return false;
  };
  // The backend lowerSegment would select for [start, end]: the first candidate
  // admitting the whole range, or nullptr when none does. Capability
  // partitioning keeps a capturable range on one lead backend. Comparing whole
  // per-slot candidate sets instead would split a chain at every slot that
  // merely admits more backends (an elementwise op inside a Triton-lowered
  // matmul chain also admits NVRTC and PTX), although one backend lowers it all.
  // The lead is a capability answer (GraphBackendRequest::capabilityOnly), like
  // resolveSlotCandidates: a profitability floor would make a floored lane never
  // lead a one-slot range, so its chains would split at every slot. Placement
  // still applies the floors when the segment is placed and lowered.
  // ADR-0167: routingPolicyBoundary guarantees every slot of [start, end] resolves the same rule, so
  // the first slot's rule narrows the lead question to the backends that rule lists (unchanged
  // candidates when no rule matches). Without it a pinned range could be led -- and therefore
  // chained and merged -- by a backend its rule excludes.
  auto resolveRangeLead = [&](int start, int end) -> GraphBackend* {
    if (noOverridesOrPolicyRules) {
      for (size_t b = 0; b < availCapCandidates.size(); ++b) {
        GraphBackend* backend = availCapCandidates[b];
        auto& cache = availCapPerSlot[b];
        if (cache.conjunctive && start >= 0 && end >= start && end < numSlots_) {
          auto evalSlot = [&](int slotIdx) -> bool {
            if (cache.slotAdmitted.empty()) {
              cache.slotAdmitted.assign(static_cast<size_t>(numSlots_), 0);
            }
            int8_t& cell = cache.slotAdmitted[static_cast<size_t>(slotIdx)];
            if (cell != 0) return cell > 0;
            const bool ok = backend->canResolveSlot(capabilityRequest, slots_, slotIdx);
            cell = ok ? 1 : -1;
            return ok;
          };
          if (start == end) {
            const bool ok = evalSlot(start);
            cache.prefixStart = start;
            cache.prefixEnd = start;
            cache.prefixOk = ok;
            if (ok) return backend;
            continue;
          }
          const int startDev = slots_[start].targetDeviceId;
          if (start == cache.prefixStart && end == cache.prefixEnd + 1 &&
              slots_[end].targetDeviceId == startDev) {
            const bool ok = cache.prefixOk && evalSlot(end);
            cache.prefixEnd = end;
            cache.prefixOk = ok;
            if (ok) return backend;
            continue;
          }
          bool sameDevice = true;
          for (int s = start + 1; s <= end; ++s) {
            if (slots_[s].targetDeviceId != startDev) {
              sameDevice = false;
              break;
            }
          }
          if (sameDevice) {
            bool ok = true;
            for (int s = start; s <= end; ++s) {
              if (!evalSlot(s)) {
                ok = false;
                break;
              }
            }
            cache.prefixStart = start;
            cache.prefixEnd = end;
            cache.prefixOk = ok;
            if (ok) return backend;
            continue;
          }
        }
        if (backend->canResolveSegment(capabilityRequest, slots_, start, end)) {
          return backend;
        }
      }
      return nullptr;
    }
    const std::vector<GraphBackend*> leadCandidates = sd::graph::applyGraphLaneRoutingPolicy(
        slots_[start], representativeDtypeForSlot(start), segmentBackendCandidates);
    for (GraphBackend* backend : leadCandidates) {
      if (backend == nullptr || !backend->isAvailable() || !backend->isResolvable(capabilityRequest)) continue;
      if (backend->canResolveSegment(capabilityRequest, slots_, start, end)) {
        return backend;
      }
    }
    return nullptr;
  };

  // ── Memory-budget-aware segment splitting for CUDA_GRAPHS ──────────────
  //
  // CUDA_GRAPHS mode captures the ENTIRE segment into a single CUDA graph.
  // All intermediate buffers must exist simultaneously during capture. For
  // large models (Qwen3.5 1.7B: 28 layers × ~50 ops = ~1400 slots), the
  // combined buffer footprint can exceed GPU free memory.
  //
  // Instead of a hard op-count limit, query actual GPU free memory and
  // track cumulative output buffer sizes per segment. Split when the
  // cumulative size exceeds the available budget. This adapts to:
  //   - Different GPU sizes (24GB, 48GB, 80GB)
  //   - Different model sizes (more/fewer weights → more/less free memory)
  //   - Runtime memory pressure (other processes consuming GPU memory)
  //
  // For TRITON/AUTO modes, composite capture handles islands internally
  // and doesn't require all buffers simultaneously, so memory-budget
  // splitting is not needed — the 100,000 op-count cap suffices.
  // Memory budget splitting is needed only for modes that use graph capture
  // without JIT compilation (CUDA_GRAPHS). JIT modes handle islands internally.
  const ModeContract modeContract = ModeContract::forMode(graphExecutionMode_);
  // Capability partitioning splits where lane admission changes. Only a strict
  // compilation mode that rejects fallback (!allowsFallback) takes a slot no
  // candidate admits out of capture. Modes that allow fallback onto the replay
  // lane (AUTO, PORTABLE_REPLAY, and GEM_ARM_HYBRID where unadmitted segments
  // are placed on EMULATED_REPLAY functional replay) keep unadmitted capturable
  // ranges capturable so cross-segment buffer pinning and plan-phase REPLAYING
  // convergence include them.
  const bool unadmittedSlotsLeaveCapture =
      capabilityPartitioning && modeContract.requiresCompilation &&
      !modeContract.allowsFallback;
  // ADR-0167 "native (slot region)": a rule routing a slot to native is an
  // explicit choice, not a capability absence. The modes above keep such a slot
  // capturable because a native replay lane captures it; a lane that lowers
  // every slot on the device (lowersEverySlotOnDevice) is the plan's only
  // recorder, so the slot would be placed on GRAPH_BACKEND with no candidate
  // its rule allows and fail at dispatch. It leaves capture and runs as a
  // native slot region, as under a requiresCompilation mode. A slot no
  // candidate admits without such a rule, and a pinned rule (no `native`
  // listed), keep their fail-closed paths.
  const bool ruleNativeSlotsLeaveCapture =
      capabilityPartitioning && !unadmittedSlotsLeaveCapture &&
      candidatesLowerEverySlotOnDevice(segmentBackendRequest, segmentBackendCandidates);
  auto isRuleNativeSlot = [&](int slotIndex) {
    const DataType slotDtype = representativeDtypeForSlot(slotIndex);
    if (sd::graph::graphLaneRoutingPolicyKey(slots_[slotIndex], slotDtype).empty()) return false;
    if (sd::graph::graphLaneRoutingPin(slots_[slotIndex], slotDtype).pinned) return false;
    return sd::graph::applyGraphLaneRoutingPolicy(slots_[slotIndex], slotDtype,
                                                  segmentBackendCandidates).empty();
  };
  const bool useMemoryBudget =
      (captureMemoryBudgetReady || !planLifecycle_.isSlotBySlot()) &&
      modeContract.usesGraphCapture &&
      !modeContract.requiresCompilation;

  const size_t captureBudget = useMemoryBudget
      ? platformEstimateCaptureBudget()
      : SIZE_MAX;
  DSP_DIAG(SEGMENT,
           "buildSegments: capture-memory-budget=%d warmupReady=%d budget=%zuMB",
           useMemoryBudget ? 1 : 0, captureMemoryBudgetReady ? 1 : 0,
           useMemoryBudget ? captureBudget / (1024 * 1024) : 0);

  // Helper: estimate the output buffer footprint of a single slot.
  // Uses the current outputSlots_ which are populated after warmup.
  auto estimateSlotOutputBytes = [this](int slotIdx) -> size_t {
    size_t bytes = 0;
    const NativeSlot& slot = slots_[slotIdx];
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      int outIdx = slot.wiring.outputSlotIndices[o];
      if (outIdx >= 0 && outIdx < totalOutputSlots_ && outputSlots_[outIdx] != nullptr) {
        bytes += static_cast<size_t>(outputSlots_[outIdx]->lengthOf()) *
                 outputSlots_[outIdx]->sizeOfT();
      }
    }
    return bytes;
  };

  // Running accumulator for the current segment's estimated buffer footprint.
  size_t currentSegmentBytes = 0;

  auto isMatmulOrAttention = [this](int idx) -> bool {
    auto* op = slots_[idx].ident.op;
    if (!op || !op->getOpDescriptor()) return false;
    return op->getOpDescriptor()->hasAnyTrait(
        sd::ops::OP_TRAIT_MATMUL | sd::ops::OP_TRAIT_ATTENTION);
  };

  // Graph recorders and compiler backends have different topology rules.
  // A pure recorder must split at an uncapturable slot because it has no other
  // execution lane. A compiler-backed mode can keep that slot in the candidate:
  // unsupported slots become ordered live gaps between compiled/captured islands.
  // The slot-level isCapturable() guard still decides whether a gap may enter a
  // graph, so slice-family host reads remain outside capture without fragmenting
  // the whole hybrid segment into separate plan lifecycles.
  // A lane that lowers every slot to its own device kernel (Vulkan's per-slot
  // recorder; GraphBackendPlanningPolicy::lowersEverySlotOnDevice) never runs
  // the slot's CPU/CUDA helper. A helper's host readback (OP_TRAIT_HOST_READBACK)
  // therefore does not constrain its topology; the lane's emitter validation
  // decides support and fails closed.
  const bool useCompilerTopologyEligibility =
      modeContract.requiresCompilation ||
      candidatesLowerEverySlotOnDevice(segmentBackendRequest, segmentBackendCandidates);
  // ADR-0144 under a compiler-placement mode that keeps capture topology
  // (AUTO, where OpenVINO leads on CPU): eligibility there is isCapturable(),
  // which a data-dependent extent always fails, so the compiler-topology
  // widening below never reached it. Such a slot is widened only when a
  // candidate declaring supportsDataDependentExtents admits the operation
  // itself, and the build loop and merge pass keep it out of any range no such
  // backend admits, so a widened slot never pulls its neighbors off their lane.
  const bool autoPlacementDataDependentExtents =
      !useCompilerTopologyEligibility && modeContract.needsJitBackend &&
      anyCandidateSupportsDataDependentExtents;
  int64_t profDdeUs = 0;
  int profDdeCalls = 0;
  auto dataDependentExtentLaneAdmitsSlot = [&](int slotIndex) {
    const auto t0 = profileBuildSegs ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    bool ok = false;
    for (int pass = 0; pass < 2 && !ok; ++pass) {
      const bool wantProbe = (pass == 1);
      for (GraphBackend* backend : segmentBackendCandidates) {
        if (backend != nullptr && backend->isAvailable() &&
            backend->isResolvable(segmentBackendRequest) &&
            backendHasEmissionProbe(backend) == wantProbe &&
            backend->planningPolicy(segmentBackendRequest).supportsDataDependentExtents &&
            backend->canResolveSlot(segmentBackendRequest, slots_, slotIndex)) {
          ok = true;
          break;
        }
      }
    }
    if (profileBuildSegs) {
      profDdeUs += std::chrono::duration_cast<std::chrono::microseconds>(
                       std::chrono::steady_clock::now() - t0).count();
      ++profDdeCalls;
    }
    return ok;
  };
  auto dataDependentExtentRangeAdmitted = [&](int start, int end) {
    const auto t0 = profileBuildSegs ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    bool ok = false;
    for (int pass = 0; pass < 2 && !ok; ++pass) {
      const bool wantProbe = (pass == 1);
      for (GraphBackend* backend : segmentBackendCandidates) {
        if (backend == nullptr || !backend->isAvailable() || !backend->isResolvable(segmentBackendRequest) ||
            backendHasEmissionProbe(backend) != wantProbe ||
            !backend->planningPolicy(segmentBackendRequest).supportsDataDependentExtents) {
          continue;
        }
        if (backend->canResolveSegment(segmentBackendRequest, slots_, start, end)) {
          ok = true;
          break;
        }
      }
    }
    if (profileBuildSegs) {
      profDdeUs += std::chrono::duration_cast<std::chrono::microseconds>(
                       std::chrono::steady_clock::now() - t0).count();
      ++profDdeCalls;
    }
    return ok;
  };

  // A caller-pinned segment backend override (setSegmentBackendOverride)
  // is a HARD segmentation boundary. The packed key returned here identifies
  // which override range (if any) a slot falls inside; UINT64_MAX means "no
  // override". Two consecutive slots with different keys (including the
  // no-override sentinel on one side) must never share a segment -- that is
  // what keeps resegmentForFreeze()'s rebuilds from silently re-merging an
  // overridden range into its neighbors.
  auto overrideKeyForSlot = [&](int slot) -> uint64_t {
    for (const auto& entry : segmentBackendOverrides_) {
      const int ovStart = static_cast<int>(entry.first >> 32);
      const int ovEnd = static_cast<int>(entry.first & 0xFFFFFFFFu);
      if (slot >= ovStart && slot <= ovEnd) return entry.first;
    }
    return UINT64_MAX;
  };

  // ADR-0168 section 8 under a compiler-placement mode that keeps capture
  // topology (AUTO): eligibility there is isCapturable(), which a slot whose
  // NATIVE op body reads device data on the host always fails, so a lane with a
  // kernel spec program for that slot was never asked. Such a slot
  // (isLaneProgramSlot) is eligible when a lane the range would be placed on
  // takes it, and the build loop, the demotion pass after it and the merge pass
  // keep it inside a range that placement admits. A range no lane takes keeps
  // the slot on live native execution exactly as before, and
  // NativeSlot::isCapturable() is never touched, so the slot can never enter a
  // device capture.
  const bool autoPlacementLanePrograms =
      !useCompilerTopologyEligibility && modeContract.needsJitBackend;
  std::vector<GraphBackend*> unpinnedRankedCandidates;
  std::vector<GraphBackend*> unpinnedAvailNoProbe;
  std::vector<GraphBackend*> unpinnedAvailProbe;
  GraphBackendRequest unpinnedProbeRequest = segmentBackendRequest;
  if (noOverridesOrPolicyRules) {
    GraphSegment dummyProbe;
    dummyProbe.def.startSlot = 0;
    dummyProbe.def.endSlot = 0;
    dummyProbe.def.isCapturable = true;
    unpinnedProbeRequest = makeSegmentGraphBackendRequest(dummyProbe);
    unpinnedRankedCandidates = segmentGraphBackendCandidates(dummyProbe);
    for (int tier = 0; tier < 3; ++tier) {
      for (GraphBackend* backend : unpinnedRankedCandidates) {
        if (backend == nullptr || !backend->isAvailable() || !backend->isResolvable(unpinnedProbeRequest)) continue;
        if (backendAdmissionCostTier(backend) != tier) continue;
        if (tier == 2) {
          unpinnedAvailProbe.push_back(backend);
        } else {
          unpinnedAvailNoProbe.push_back(backend);
        }
      }
    }
  }
  int64_t profLpSlotUs = 0;
  int64_t profLpRangeUs = 0;
  int profLpSlotCalls = 0;
  int profLpRangeCalls = 0;
  // The segment placement would form over [start, end]: the pinned lane of the
  // override range holding it, else the plan's own candidates and request.
  auto laneProgramProbe = [&](int start, int end) {
    GraphSegment probe;
    probe.def.startSlot = start;
    probe.def.endSlot = end;
    probe.def.isCapturable = true;
    if (!segmentBackendOverrides_.empty()) {
      const auto pinned = segmentBackendOverrides_.find(overrideKeyForSlot(start));
      if (pinned != segmentBackendOverrides_.end()) probe.def.backendOverride = pinned->second;
    }
    return probe;
  };
  // Placement's own question (placeSegmentBackend -> graphBackendAdmitsSegment)
  // for [start, end], so the topology built here and the placement that follows
  // cannot disagree. A range crossing an override boundary is never one segment.
  auto laneProgramRangeAdmitted = [&](int start, int end) {
    if (!segmentBackendOverrides_.empty() && overrideKeyForSlot(start) != overrideKeyForSlot(end)) return false;
    const auto t0 = profileBuildSegs ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    bool ok = false;
    if (noOverridesOrPolicyRules) {
      GraphSegmentDef def;
      def.startSlot = start;
      def.endSlot = end;
      def.isCapturable = true;
      ok = graphBackendAdmitsSegment(def, unpinnedProbeRequest, unpinnedRankedCandidates, slots_);
    } else {
      const GraphSegment probe = laneProgramProbe(start, end);
      ok = graphBackendAdmitsSegment(probe.def, makeSegmentGraphBackendRequest(probe),
                                     segmentGraphBackendCandidates(probe), slots_);
    }
    if (profileBuildSegs) {
      profLpRangeUs += std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - t0).count();
      ++profLpRangeCalls;
    }
    return ok;
  };
  auto laneProgramAdmitsSlot = [&](int slotIndex) {
    const auto t0 = profileBuildSegs ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    bool ok = false;
    if (noOverridesOrPolicyRules) {
      for (GraphBackend* backend : unpinnedAvailNoProbe) {
        if (backend->canResolveSlot(unpinnedProbeRequest, slots_, slotIndex)) {
          ok = true;
          break;
        }
      }
      if (!ok) {
        for (GraphBackend* backend : unpinnedAvailProbe) {
          if (backend->canResolveSlot(unpinnedProbeRequest, slots_, slotIndex)) {
            ok = true;
            break;
          }
        }
      }
    } else {
      const GraphSegment probe = laneProgramProbe(slotIndex, slotIndex);
      const GraphBackendRequest request = makeSegmentGraphBackendRequest(probe);
      const std::vector<GraphBackend*> probeCandidates = segmentGraphBackendCandidates(probe);
      for (int pass = 0; pass < 2 && !ok; ++pass) {
        const bool wantProbe = (pass == 1);
        for (GraphBackend* backend : probeCandidates) {
          if (backend != nullptr && backend->isAvailable() && backend->isResolvable(request) &&
              backendHasEmissionProbe(backend) == wantProbe &&
              backend->canResolveSlot(request, slots_, slotIndex)) {
            ok = true;
            break;
          }
        }
      }
    }
    if (profileBuildSegs) {
      profLpSlotUs += std::chrono::duration_cast<std::chrono::microseconds>(
                          std::chrono::steady_clock::now() - t0).count();
      ++profLpSlotCalls;
    }
    return ok;
  };
  auto isSlotBackendEligible = [&](int slotIndex) {
    const NativeSlot& slot = slots_[slotIndex];
    if (slot.isListOp()) return false;
    // assign(viewTarget, src) writes into input 0's view in place (matching
    // InferenceSession.java:4017 & :6919). A pure-functional graph backend writes
    // only to the op's own output slot and leaves the underlying buffer untouched,
    // so keep view-targeted assign on native slot execution.
    if (slot.ident.opName == "assign" && slot.wiring.numInputs >= 2 &&
        slot.wiring.inputSourceIndices != nullptr && slot.wiring.inputSourceIndices[0] >= 0) {
      const int targetSlot = slot.wiring.inputSourceIndices[0];
      for (int p = 0; p < numSlots_; ++p) {
        const NativeSlot& prod = slots_[p];
        if (!prod.isViewCapableOp()) continue;
        for (int oi = 0; oi < prod.wiring.numOutputs; ++oi) {
          if (prod.wiring.outputSlotIndices[oi] == targetSlot) return false;
        }
      }
    }
    bool genericEligible = useCompilerTopologyEligibility
        ? slot.isCompilerBackendEligible()
        : slot.isCapturable();
    // ADR-0144: NativeSlot::isCompilerBackendEligible() is deliberately never
    // relaxed in place -- OpTraitTableTests.cpp asserts it false for
    // OP_TRAIT_DYNAMIC_OUTPUT_SIZE and StableHloGraphLowering.cpp depends on
    // the same semantics. Widen eligibility at this call site instead, for
    // the compiler-topology path only (useCompilerTopologyEligibility),
    // reconstructing exactly the condition isCompilerBackendEligible() itself
    // would have relaxed (no control flow, dynamic output size the sole
    // reason), and only when some candidate backend actually declares
    // supportsDataDependentExtents. This is necessary-but-not-sufficient:
    // graphBackendAdmitsSegment -> GraphBackendResolver::resolveSegment still
    // rejects the concrete range unless the eventually-resolved backend for
    // THAT range has the capability. isCapturable() (used whenever
    // useCompilerTopologyEligibility is false, i.e. true CUDA-graph-capture
    // eligibility) is never touched: such a range can never be captured or
    // replayed regardless of backend capability.
    // ADR-0144: a slot admitted ONLY through the AUTO-placement widening right
    // below (dataDependentExtentLaneAdmitsSlot) is, by construction, headed
    // for a specific candidate backend whose own planningPolicy declares
    // supportsDataDependentExtents and whose canResolveSlot already agreed to
    // build it -- the exact predicate graphBackendAdmitsSegment ->
    // GraphBackendResolver::resolveSegment reruns at placement time, so
    // admission and build can never disagree. requiresCaptureSafeNativeRanges
    // exists to protect a single-captured-artifact backend (NVRTC/PTX) from
    // ordering live host work inside ITS OWN topology; it says nothing about
    // a different backend's (Triton's) own grow->launch->shrink lane for
    // THIS slot, which never enters capture at all -- NativeSlot::
    // isCapturable() below is never touched and stays false, so the range
    // still can never be captured or replayed by anyone. segmentBackendPolicy
    // is the AUTO-mode aggregate across every resolved candidate (OR-combined
    // in GraphBackendResolver::aggregatePlanningPolicy), so NVRTC/PTX's own
    // requirement would otherwise veto the one lane that can actually build
    // this slot purely because an unrelated candidate cannot. Skip the veto
    // exactly when the widening below is what made this slot eligible; every
    // ordinary slot (and the useCompilerTopologyEligibility widening, which
    // stays unconditional as before) keeps the original gate unchanged.
    bool dataDependentExtentWidened = false;
    if (!genericEligible && slot.cf.controlFlowType == CF_NONE &&
        slot.hasDynamicOutputSize() && anyCandidateSupportsDataDependentExtents) {
      if (useCompilerTopologyEligibility) {
        genericEligible = true;
      } else if (autoPlacementDataDependentExtents) {
        genericEligible = dataDependentExtentLaneAdmitsSlot(slotIndex);
        dataDependentExtentWidened = genericEligible;
      }
    }
    // ADR-0168 section 8 (see autoPlacementLanePrograms): the same reasoning as
    // the data-dependent-extent widening above applies to the two gates below. A
    // slot widened here is headed for a lane whose canResolveSlot agreed to
    // build it, so requiresCaptureSafeNativeRanges (one captured-artifact
    // backend's rule about ITS topology) and the capability-partitioning
    // candidate set (the plan's unpinned candidates, which do not include a
    // pinned lane) are not what decides it.
    bool laneProgramWidened = false;
    if (!genericEligible && autoPlacementLanePrograms && isLaneProgramSlot(slot)) {
      genericEligible = laneProgramAdmitsSlot(slotIndex);
      laneProgramWidened = genericEligible;
    }
    // Compiler topology (a pinned compiled mode: NVRTC_JIT, PTX_JIT, ...) runs
    // neither widening above -- every slot it admits is already eligible -- but
    // the fact they rest on holds there too. A slot the native op cannot capture
    // (a lane-program slot, or a data-dependent extent) that a candidate lane
    // builds from its own kernel spec program puts no live host work inside that
    // lane's topology, so requiresCaptureSafeNativeRanges is not what decides
    // it; the lane's canResolveSlot is. Without this, a pinned NVRTC/PTX plan
    // left every such slot native although the lane admits and compiles it.
    bool laneCompilesUncapturableSlot = false;
    if (genericEligible && useCompilerTopologyEligibility &&
        segmentBackendPolicy.requiresCaptureSafeNativeRanges && !slot.isCapturable()) {
      laneCompilesUncapturableSlot = slot.hasDynamicOutputSize()
          ? dataDependentExtentLaneAdmitsSlot(slotIndex)
          : isLaneProgramSlot(slot) && laneProgramAdmitsSlot(slotIndex);
    }
    return genericEligible &&
           (!segmentBackendPolicy.requiresCaptureSafeNativeRanges || slot.isCapturable() ||
            dataDependentExtentWidened || laneProgramWidened || laneCompilesUncapturableSlot) &&
           (!unadmittedSlotsLeaveCapture || laneProgramWidened || laneCompilesUncapturableSlot ||
            hasAnySlotCandidate(slotIndex)) &&
           !(ruleNativeSlotsLeaveCapture && isRuleNativeSlot(slotIndex));
  };

  // A while loop restarts at its first Merge (phaseReplay, phaseWarmup), so that Merge starts
  // a segment: nothing before it may run again with the loop.
  auto isLoopRestartSlot = [this](int slot) {
    for (int r = 0; r < numLoopRegions_; r++) {
      if (loopRegions_[r].mergeSlot == slot) return true;
    }
    return false;
  };

  // overrideKeyForSlot (the segment-override boundary key) is defined above,
  // ahead of the lane-program lambdas that read it.

  GraphSegment current;
  current.def.startSlot = 0;
  current.def.isCapturable =
      isSlotBackendEligible(0) &&
      !isDynOutputSizeExcluded(0);
  // Lazily populated only when !rangeCapabilityCheck needs full candidate-set equality
  // (non-capturable runs). Capturable runs only consult resolveRangeLead / hasAnySlotCandidate.
  std::vector<GraphBackend*> currentSlotCandidates;
  bool currentSlotCandidatesLoaded = false;
  auto getCurrentSlotCandidates = [&]() -> const std::vector<GraphBackend*>& {
    if (!currentSlotCandidatesLoaded) {
      currentSlotCandidates = resolveSlotCandidates(current.def.startSlot);
      currentSlotCandidatesLoaded = true;
    }
    return currentSlotCandidates;
  };
  // Lead backend of the open capturable range; see resolveRangeLead.
  GraphBackend* currentRangeLead =
      capabilityPartitioning && current.def.isCapturable ? resolveRangeLead(0, 0)
                                                         : nullptr;
  // Whether the open capturable range's start slot has any admitting candidate (only needed when
  // currentRangeLead == nullptr for nativeRunCheck).
  bool currentStartHasAnyCandidateLoaded = false;
  bool currentStartHasAnyCandidate = false;
  auto getCurrentStartHasAnyCandidate = [&]() -> bool {
    if (!currentStartHasAnyCandidateLoaded) {
      currentStartHasAnyCandidate = hasAnySlotCandidate(current.def.startSlot);
      currentStartHasAnyCandidateLoaded = true;
    }
    return currentStartHasAnyCandidate;
  };
  // Whether the open capturable range holds an AUTO-widened data-dependent extent.
  bool currentHasDataDependentExtent =
      autoPlacementDataDependentExtents && current.def.isCapturable &&
      slots_[0].hasDynamicOutputSize();
  // Whether the open capturable range holds a slot widened for a lane program
  // (ADR-0168 section 8): capturable in this topology although the native op
  // cannot capture it, which only the widening in isSlotBackendEligible yields.
  bool currentHasLaneProgram =
      autoPlacementLanePrograms && current.def.isCapturable && isLaneProgramSlot(slots_[0]);
  currentSegmentBytes = estimateSlotOutputBytes(0);
  // Precompute once per buildSegments(): which internal output slots can carry live
  // runtime values vs pure shape-and-constant-only derivations (e.g. shape_of -> gather ->
  // stack -> reshape). Pure shape derivations are invariant for fixed external shapes and
  // must not fragment a compiled/captured segment.
  const std::vector<uint8_t> liveValueOutputSlots =
      dsp::computeLiveValueOutputSlots(slots_, numSlots_, totalOutputSlots_);
  // O(1) incremental shape-control consumer check: precompute producer step per output slot
  // once so the main loop checks only slot `i` instead of O(N^2) scanning [startSlot..i].
  // If any shape-control consumer reads an output produced at or after its own step (loop
  // back-edge), fall back to the full range scan.
  std::vector<int> outputSlotProducerStep(totalOutputSlots_ > 0 ? static_cast<size_t>(totalOutputSlots_) : 0, -1);
  for (int s = 0; s < numSlots_; ++s) {
    if (slots_[s].wiring.outputSlotIndices == nullptr) continue;
    for (int o = 0; o < slots_[s].wiring.numOutputs; ++o) {
      const int outIdx = slots_[s].wiring.outputSlotIndices[o];
      if (outIdx >= 0 && outIdx < totalOutputSlots_ && outputSlotProducerStep[static_cast<size_t>(outIdx)] < 0) {
        outputSlotProducerStep[static_cast<size_t>(outIdx)] = s;
      }
    }
  }
  bool anyBackEdgeShapeControl = false;
  for (int s = 0; s < numSlots_ && !anyBackEdgeShapeControl; ++s) {
    const NativeSlot& sl = slots_[s];
    if (!sl.flags.outputShapeDependsOnInputValues || sl.ident.op == nullptr || sl.wiring.inputSourceIndices == nullptr)
      continue;
    const auto* desc = sl.ident.op->getOpDescriptor();
    if (desc == nullptr || !desc->declaresShapeValueInputs()) continue;
    for (int inp = 0; inp < sl.wiring.numInputs; ++inp) {
      if (!desc->usesInputValuesForShape(inp, sl.wiring.numInputs, sl.args.numIArgs, sl.args.bArgs, sl.args.numBArgs))
        continue;
      const int srcIdx = sl.wiring.inputSourceIndices[inp];
      if (srcIdx < 0 || srcIdx >= totalOutputSlots_) continue;
      if (srcIdx < static_cast<int>(liveValueOutputSlots.size()) && liveValueOutputSlots[srcIdx] == 0) continue;
      const int p = outputSlotProducerStep[static_cast<size_t>(srcIdx)];
      if (p >= s) {
        anyBackEdgeShapeControl = true;
        break;
      }
    }
  }
  const auto tBuildMain0 = profileBuildSegs ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

  for (int i = 1; i < numSlots_; i++) {
    bool thisCapturable =
        isSlotBackendEligible(i) &&
        !isDynOutputSizeExcluded(i);
    const bool thisDataDependentExtent =
        autoPlacementDataDependentExtents && thisCapturable && slots_[i].hasDynamicOutputSize();
    const bool dataDependentExtentBoundary =
        current.def.isCapturable && thisCapturable &&
        (currentHasDataDependentExtent || thisDataDependentExtent) &&
        !dataDependentExtentRangeAdmitted(current.def.startSlot, i);
    if (dataDependentExtentBoundary) {
      DSP_DIAG_SEG(SEGMENT, current.def.startSlot,
                   "data-dependent extent boundary before slot %d: no backend supporting "
                   "data-dependent extents admits range[%d-%d] (ADR-0144)",
                   i, current.def.startSlot, i);
    }
    // A range holding a lane-program slot stays inside what placement admits,
    // so the slot never drags its neighbors off their lane and never sits in a
    // capturable range no lane takes.
    const bool thisLaneProgram =
        autoPlacementLanePrograms && thisCapturable && isLaneProgramSlot(slots_[i]);
    const bool laneProgramBoundary =
        current.def.isCapturable && thisCapturable &&
        (currentHasLaneProgram || thisLaneProgram) &&
        !laneProgramRangeAdmitted(current.def.startSlot, i);
    if (laneProgramBoundary) {
      DSP_DIAG_SEG(SEGMENT, current.def.startSlot,
                   "lane-program boundary before slot %d: no lane admits range[%d-%d] holding a "
                   "slot the native op cannot capture (ADR-0168 section 8)",
                   i, current.def.startSlot, i);
    }
    bool deviceChange = (slots_[i].targetDeviceId != slots_[i - 1].targetDeviceId);
    int currentSize = i - current.def.startSlot;
    // Between capturable slots the range decides: split where no backend
    // admits [start, i] or where admitting slot i changes the range's lead
    // backend. A lone start slot no backend admits by itself has no lead to
    // keep, so the first admitted range sets it. A non-capturable range is
    // never lowered as a whole, so it keeps the per-slot candidate-set rule.
    // A capturable range whose start slot no candidate admits (possible only
    // when !unadmittedSlotsLeaveCapture) is a native replay run: it extends
    // over further unadmitted slots and ends where a slot some candidate admits
    // begins, so that slot can lead its own lowered range.
    const bool rangeCapabilityCheck =
        capabilityPartitioning && current.def.isCapturable && thisCapturable;
    const bool nativeRunCheck = rangeCapabilityCheck && currentRangeLead == nullptr &&
                                !getCurrentStartHasAnyCandidate();
    GraphBackend* extendedRangeLead =
        rangeCapabilityCheck && !nativeRunCheck ? resolveRangeLead(current.def.startSlot, i)
                                                : nullptr;
    const bool rangeCapabilityBoundary = nativeRunCheck
        ? hasAnySlotCandidate(i)
        : rangeCapabilityCheck && extendedRangeLead == nullptr;
    const bool rangeLeadBoundary = rangeCapabilityCheck && !rangeCapabilityBoundary &&
                                   currentRangeLead != nullptr &&
                                   extendedRangeLead != currentRangeLead;
    std::vector<GraphBackend*> thisSlotCandidates;
    bool thisSlotCandidatesLoaded = false;
    bool capabilityBoundary = false;
    if (capabilityPartitioning && !rangeCapabilityCheck) {
      thisSlotCandidates = resolveSlotCandidates(i);
      thisSlotCandidatesLoaded = true;
      capabilityBoundary = (thisSlotCandidates != getCurrentSlotCandidates());
    }
    if (rangeCapabilityBoundary && nativeRunCheck) {
      DSP_DIAG_SEG(SEGMENT, current.def.startSlot,
                   "backend capability boundary before slot %d: native replay run[%d-%d] "
                   "ends where an admitted slot begins",
                   i, current.def.startSlot, i - 1);
    } else if (rangeCapabilityBoundary) {
      DSP_DIAG_SEG(SEGMENT, current.def.startSlot,
                   "backend capability boundary before slot %d: "
                   "range[%d-%d] has no admitted lowering chain",
                   i, current.def.startSlot, i);
    }
    if (rangeLeadBoundary) {
      DSP_DIAG_SEG(SEGMENT, current.def.startSlot,
                   "backend capability boundary before slot %d: range[%d-%d] "
                   "lead backend would change from %s to %s",
                   i, current.def.startSlot, i, currentRangeLead->name(),
                   extendedRangeLead->name());
    }
    // A backend-requested bound applies even when a non-capturable prefix is
    // present, preventing an unbounded [0-N] candidate from bypassing the
    // generic split lifecycle.
    bool sizeLimit = backendSegmentBound
        ? currentSize >= maxSegmentSize
        : (current.def.isCapturable && currentSize >= maxSegmentSize);
    if (sizeLimit && backendSegmentBound) {
      DSP_DIAG_SEG(SEGMENT, current.def.startSlot,
                   "graph-backend segment bound reached at %d ops; "
                   "closing bounded candidate before slot %d",
                   currentSize, i);
    }

    // Memory-budget check: would adding this slot push the segment over budget?
    size_t slotBytes = estimateSlotOutputBytes(i);
    bool memoryBudgetExceeded = false;
    if (useMemoryBudget && current.def.isCapturable && currentSize >= 2) {
      // Only split if we already have at least 2 ops in the segment
      // (avoid degenerate 1-op segments) and the budget would be exceeded.
      if (currentSegmentBytes + slotBytes > captureBudget) {
        memoryBudgetExceeded = true;
        DSP_DIAG_SEG(SEGMENT, current.def.startSlot,
                     "memoryBudget SPLIT at slot %d: segment[%d-%d] accumBytes=%zuMB + nextSlot=%zuKB > budget=%zuMB",
                     i, current.def.startSlot, i - 1,
                     currentSegmentBytes / (1024*1024),
                     slotBytes / 1024,
                     captureBudget / (1024*1024));
      }
    }

    // Apply a backend-requested matrix-multiply/attention topology boundary.
    bool matmulBreak = false;
    if (separateMatrixMultiplySegments) {
      bool thisIsMatmul = isMatmulOrAttention(i);
      bool prevIsMatmul = isMatmulOrAttention(i - 1);
      if (thisIsMatmul != prevIsMatmul) {
        // Transition detected. Only break if:
        // 1. Going from elementwise→matmul AND the elementwise range has
        //    outputs consumed by slots AFTER the upcoming matmul range, OR
        // 2. Going from matmul→elementwise (always break — matmul is a natural
        //    compilation unit boundary).
        if (prevIsMatmul && !thisIsMatmul) {
          // matmul→elementwise: always break at the requested boundary.
          matmulBreak = true;
          DSP_DIAG_SEG(SEGMENT, current.def.startSlot,
                       "matmulBoundary BREAK prev=matmul->cur=elementwise startSlot=%d curSlot=%d",
                       current.def.startSlot, i);
        } else {
          // elementwise→matmul: check if any slot in the current elementwise
          // range [current.def.startSlot .. i-1] has outputs consumed by
          // slots beyond i (outside this matmul). If yes, break. If all
          // outputs feed only slot i (the matmul), defer the break.
          bool hasExternalConsumers = false;
          for (int s = current.def.startSlot; s < i; s++) {
            for (int o = 0; o < slots_[s].wiring.numOutputs; o++) {
              int outIdx = slots_[s].wiring.outputSlotIndices[o];
              // Check if any consumer of this output is beyond the matmul
              for (int c = i + 1; c < numSlots_; c++) {
                for (int ci = 0; ci < slots_[c].wiring.numInputs; ci++) {
                  if (slots_[c].wiring.inputSourceIndices[ci] == outIdx) {
                    hasExternalConsumers = true;
                    break;
                  }
                }
                if (hasExternalConsumers) break;
              }
              if (hasExternalConsumers) break;
            }
            if (hasExternalConsumers) break;
          }
          matmulBreak = hasExternalConsumers;
          DSP_DIAG_SEG(SEGMENT, current.def.startSlot,
                       "matmulBoundary %s prev=elementwise->cur=matmul startSlot=%d curSlot=%d hasExternalConsumers=%d",
                       matmulBreak ? "BREAK" : "DEFER",
                       current.def.startSlot, i, hasExternalConsumers ? 1 : 0);
        }
      }
    }

    bool cpuTraitBreak = platformShouldBreakSegmentAtTraitBoundary(i, i - 1);
    const bool loopRestartBoundary = isLoopRestartSlot(i);
    // Force a split at the edge of any caller-pinned override range so
    // the main loop never merges an overridden range into a neighboring,
    // differently-(un)overridden run of slots.
    const bool overrideBoundary =
        noOverridesOrPolicyRules ? false : (overrideKeyForSlot(i) != overrideKeyForSlot(i - 1));
    if (overrideBoundary) {
      DSP_DIAG_SEG(SEGMENT, current.def.startSlot,
                   "segmentBackendOverride HARD BOUNDARY before slot %d", i);
    }

    // ADR-0167 per-op routing policy: a change in which nd4j.dsp.opBackendPriority
    // rule (if any) applies between adjacent slots is its own hard capability
    // boundary, independent of whether the two slots' resolved candidate sets
    // happen to coincide -- otherwise a rule pinning one op could silently drag
    // a neighbour with no rule (or a different rule) into the same segment
    // whenever both happen to resolve to the same backend today. Empty on both
    // sides (the overwhelmingly common, unconfigured case) compares equal, so
    // this never forces a boundary when no routing policy is set.
    // Independent of capabilityPartitioning: a plan whose candidates need no capability partitioning
    // still lowers a segment by the rule of its first slot, so a rule must never share a segment with
    // a slot it does not govern.
    const bool routingPolicyBoundary =
        noOverridesOrPolicyRules
            ? false
            : (sd::graph::graphLaneRoutingPolicyKey(slots_[i], representativeDtypeForSlot(i)) !=
               sd::graph::graphLaneRoutingPolicyKey(slots_[i - 1], representativeDtypeForSlot(i - 1)));
    if (routingPolicyBoundary) {
      DSP_DIAG_SEG(SEGMENT, current.def.startSlot,
                   "routingPolicy HARD BOUNDARY before slot %d", i);
    }

    // A shape-value control produced INSIDE the current segment must not be
    // consumed by a later slot of that same segment: the segment would have to
    // know its own output before it exists, which no compiled/captured lane can
    // supply. Split before the consumer so the producer's segment finishes and
    // publishes the control first. Purely metadata -- this asks which slot
    // produces the control's input (wiring only), never what the value is, so it
    // costs no device read and cannot change replay-time behaviour.
    //
    // This boundary is load-bearing, proven by the percentileAll SIGABRT
    // (proc-11798/11799/11800, handoff 22:10+ blocks): without it, buildSegments
    // forms seg[2-14] containing range@slot12 whose producer is step 11; the
    // segment compiles as OneDNN DIRECT_COMPILED on execution 1, and execution 2
    // (GradCheck's perturbed re-run) then detects the violation in
    // executeSegmentWithGraphBackend's late intra-control check and calls
    // markNotFusible on an already-SEALED segment, whose sealNonCapture asserts
    // isBuilding() -> SIGABRT. The late check is correct; only this build-time
    // split prevents it from ever firing on a segment that already ran.
    bool shapeControlBoundary = false;
    if (i > current.def.startSlot) {
      int consumerInput = -1;
      int producerStep = -1;
      int consumer = -1;
      if (anyBackEdgeShapeControl) {
        consumer = dsp::firstIntraRangeShapeControlConsumer(slots_, current.def.startSlot, i,
                                                            &consumerInput, &producerStep,
                                                            &liveValueOutputSlots);
      } else {
        // [current.def.startSlot .. i-1] is already clean and no shape-control input reads a
        // later step, so only slot `i` itself can introduce an intra-range shape-control consumer.
        const NativeSlot& sl = slots_[i];
        if (sl.flags.outputShapeDependsOnInputValues && sl.ident.op != nullptr &&
            sl.wiring.inputSourceIndices != nullptr) {
          const auto* desc = sl.ident.op->getOpDescriptor();
          if (desc != nullptr && desc->declaresShapeValueInputs()) {
            for (int inp = 0; inp < sl.wiring.numInputs; ++inp) {
              if (!desc->usesInputValuesForShape(inp, sl.wiring.numInputs, sl.args.numIArgs,
                                                 sl.args.bArgs, sl.args.numBArgs))
                continue;
              const int srcIdx = sl.wiring.inputSourceIndices[inp];
              if (srcIdx < 0 || srcIdx >= totalOutputSlots_) continue;
              if (srcIdx < static_cast<int>(liveValueOutputSlots.size()) && liveValueOutputSlots[srcIdx] == 0)
                continue;
              const int p = outputSlotProducerStep[static_cast<size_t>(srcIdx)];
              if (p >= current.def.startSlot && p <= i) {
                consumer = i;
                consumerInput = inp;
                producerStep = p;
                break;
              }
            }
          }
        }
      }
      if (consumer < 0) {
        const NativeSlot& sl = slots_[i];
        if (sl.ident.op != nullptr && sl.wiring.inputSourceIndices != nullptr) {
          const auto* desc = sl.ident.op->getOpDescriptor();
          if (desc != nullptr) {
            for (int inp = 0; inp < sl.wiring.numInputs; ++inp) {
              if (desc->inputRole(inp, sl.wiring.numInputs, sl.args.numIArgs, sl.args.bArgs, sl.args.numBArgs) !=
                  sd::ops::InputRole::CONTROL)
                continue;
              const int srcIdx = sl.wiring.inputSourceIndices[inp];
              if (srcIdx < 0 || srcIdx >= totalOutputSlots_) continue;
              const int p = outputSlotProducerStep[static_cast<size_t>(srcIdx)];
              if (p >= current.def.startSlot && p <= i) {
                consumer = i;
                consumerInput = inp;
                producerStep = p;
                break;
              }
            }
          }
        }
      }
      shapeControlBoundary = consumer >= 0;
      if (shapeControlBoundary) {
        DSP_DIAG_SEG(SEGMENT, current.def.startSlot,
                     "shapeControlValue HARD BOUNDARY before slot %d: slot %d (input %d) reads a "
                     "shape-value control produced by step %d inside the same range",
                     i, consumer, consumerInput, producerStep);
      }
    }

    // ADR-0144 compaction boundary: a compaction op (Where 1-arg, Unique, NMS —
    // hasDynamicOutputSize() && !hostShapesDataDependentExtent) grows its output
    // to an upper bound before segment launch and shrinks it to the true runtime
    // count in Phase 3 AFTER the segment finishes. No later slot may execute in
    // the same segment while that output is still at its unshrunk upper bound.
    const bool compactionOutputBoundary =
        slots_[i - 1].hasDynamicOutputSize() &&
        !kernelspec::hostShapesDataDependentExtent(slots_[i - 1]);
    if (compactionOutputBoundary) {
      DSP_DIAG_SEG(SEGMENT, current.def.startSlot,
                   "compactionOutput HARD BOUNDARY after slot %d (%s): Phase-3 shrink must "
                   "publish the true compacted extent before slot %d runs (ADR-0144)",
                   i - 1, slots_[i - 1].ident.opName.c_str(), i);
    }

    if (thisCapturable != current.def.isCapturable || capabilityBoundary ||
        rangeCapabilityBoundary || rangeLeadBoundary || dataDependentExtentBoundary ||
        laneProgramBoundary ||
        deviceChange || sizeLimit || matmulBreak || cpuTraitBreak || memoryBudgetExceeded ||
        loopRestartBoundary || overrideBoundary || shapeControlBoundary ||
        compactionOutputBoundary || routingPolicyBoundary) {
      // End current segment
      current.def.endSlot = i - 1;
      // ADR-0144: persist the backend-neutral fact (not the AUTO-placement-
      // only currentHasDataDependentExtent tracker above, which stays false
      // under useCompilerTopologyEligibility / GEM_TRITON) so every later
      // dispatch/capture-eligibility call site can read it straight off the
      // segment instead of re-scanning slots_ or depending on which
      // widening path admitted it.
      current.def.rangeHasDataDependentExtent =
          rangeHasDataDependentExtent(slots_, current.def.startSlot, current.def.endSlot);
      // ADR-0145 fast-replay guard chokepoint cost fix: computed once here,
      // alongside rangeHasDataDependentExtent above -- see
      // computeGuardedSlotsForRange's own comment for the full rationale.
      computeGuardedSlotsForRange(slots_, current.def.startSlot, current.def.endSlot,
                                   &current.def.externalInputIndexGuardSlots,
                                   &current.def.cachePositionGuardSlots,
                                   &current.def.bandBoundGuardCandidateSlots);
      segments_.push_back(std::move(current));

      // Start new segment with this slot's bytes
      current = GraphSegment();
      current.def.startSlot = i;
      current.def.isCapturable = thisCapturable;
      if (thisSlotCandidatesLoaded) {
        currentSlotCandidates = std::move(thisSlotCandidates);
        currentSlotCandidatesLoaded = true;
        currentStartHasAnyCandidate = !currentSlotCandidates.empty();
        currentStartHasAnyCandidateLoaded = true;
      } else {
        currentSlotCandidates.clear();
        currentSlotCandidatesLoaded = false;
        currentStartHasAnyCandidateLoaded = false;
      }
      currentRangeLead = capabilityPartitioning && thisCapturable
                             ? resolveRangeLead(i, i)
                             : nullptr;
      currentHasDataDependentExtent = thisDataDependentExtent;
      currentHasLaneProgram = thisLaneProgram;
      currentSegmentBytes = slotBytes;
    } else {
      // Accumulate this slot's output bytes into the current segment
      currentSegmentBytes += slotBytes;
      if (rangeCapabilityCheck) currentRangeLead = extendedRangeLead;
      currentHasDataDependentExtent = currentHasDataDependentExtent || thisDataDependentExtent;
      currentHasLaneProgram = currentHasLaneProgram || thisLaneProgram;
    }
  }

  // Finalize last segment
  current.def.endSlot = numSlots_ - 1;
  current.def.rangeHasDataDependentExtent =
      rangeHasDataDependentExtent(slots_, current.def.startSlot, current.def.endSlot);
  // ADR-0145 fast-replay guard chokepoint cost fix: see the push_back site
  // above and computeGuardedSlotsForRange's own comment.
  computeGuardedSlotsForRange(slots_, current.def.startSlot, current.def.endSlot,
                               &current.def.externalInputIndexGuardSlots,
                               &current.def.cachePositionGuardSlots,
                               &current.def.bandBoundGuardCandidateSlots);
  segments_.push_back(std::move(current));
  const auto tBuildTopo0 = profileBuildSegs ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  // and appends one segment per run. Shared by the two topology passes below.
  auto splitRangeByCapturability = [&](int rangeStart, int rangeEnd, const auto& capturableAt,
                                       const char* what, std::vector<GraphSegment>& pieces) {
    int runStart = rangeStart;
    bool runCapturable = capturableAt(rangeStart);
    for (int s = rangeStart + 1; s <= rangeEnd + 1; s++) {
      const bool capturable = s <= rangeEnd && capturableAt(s);
      if (s <= rangeEnd && capturable == runCapturable) continue;
      GraphSegment piece;
      piece.def.startSlot = runStart;
      piece.def.endSlot = s - 1;
      piece.def.isCapturable = runCapturable;
      piece.def.rangeHasDataDependentExtent =
          rangeHasDataDependentExtent(slots_, piece.def.startSlot, piece.def.endSlot);
      computeGuardedSlotsForRange(slots_, piece.def.startSlot, piece.def.endSlot,
                                   &piece.def.externalInputIndexGuardSlots,
                                   &piece.def.cachePositionGuardSlots,
                                   &piece.def.bandBoundGuardCandidateSlots);
      DSP_DIAG_SEG(SEGMENT, rangeStart,
                   "%s topology: range[%d-%d] -> piece[%d-%d] capturable=%d",
                   what, rangeStart, rangeEnd, piece.def.startSlot, piece.def.endSlot,
                   runCapturable ? 1 : 0);
      pieces.push_back(std::move(piece));
      runStart = s;
      runCapturable = capturable;
    }
  };

  // ── Lane-program ranges no lane takes (ADR-0168 section 8) ────────────────
  // The build loop keeps every extension of a range holding a lane-program
  // slot inside what placement admits, so the only range it can leave
  // unadmitted is one that never grew: a widened slot whose lane takes the
  // operation but not this range by itself (a profitability floor, a rule that
  // lists another lane). Placement would put that range on the native replay
  // lane with a slot the native op cannot capture inside it. Return such a slot
  // to live native execution here, before placement: the range is split and the
  // lane-program slots become uncapturable pieces, exactly what they were
  // before the widening.
  if (autoPlacementLanePrograms) {
    std::vector<GraphSegment> laneTopology;
    laneTopology.reserve(segments_.size());
    for (auto& seg : segments_) {
      if (!seg.def.isCapturable ||
          !rangeHoldsLaneProgramSlot(slots_, seg.def.startSlot, seg.def.endSlot) ||
          laneProgramRangeAdmitted(seg.def.startSlot, seg.def.endSlot)) {
        laneTopology.push_back(std::move(seg));
        continue;
      }
      const int rangeStart = seg.def.startSlot;
      const int rangeEnd = seg.def.endSlot;
      DSP_DIAG_SEG(SEGMENT, rangeStart,
                   "lane-program topology: no lane admits range[%d-%d]; its host-reading "
                   "slots run on the native op",
                   rangeStart, rangeEnd);
      splitRangeByCapturability(
          rangeStart, rangeEnd, [&](int slotIndex) { return !isLaneProgramSlot(slots_[slotIndex]); },
          "lane-program", laneTopology);
    }
    segments_ = std::move(laneTopology);
  }

  // ── Recorder topology for compiler-rejected ranges ────────────────────────
  // Compiler topology keeps a live host slot (requiresLiveHostExecution, e.g.
  // a metadata op that reads placeholder VALUES on the host) inside a
  // capturable candidate, because a compiler that admits the range runs it as
  // an ordered live gap between its compiled/captured islands. When NO
  // compiler admits the range, compileAndSealSegments() reroutes the whole
  // range to the integrated recorder (DEVICE_REPLAY). A pure recorder has no
  // live-gap lane: capture bakes the host slot's setup copies into the graph
  // and postReplayFixupRange() re-runs its host body only AFTER the launch, so
  // every in-graph consumer reads the previous call's value (stale for one call
  // after an in-place value change at a fixed shape). Give such a range the
  // recorder topology here, before placement, exactly as recorder modes build
  // it: split at every slot the recorder cannot capture, so the host slot runs
  // live in its own segment ahead of its consumers. Ranges a compiler admits,
  // ranges pinned by a segment override (the seal never reroutes them) and a
  // lane that lowers every slot on the device (lowersEverySlotOnDevice: it
  // never runs a helper's host body) keep their compiler topology.
  const bool compilerRangesMayRerouteToRecorder =
      modeContract.requiresCompilation && modeContract.usesGraphCapture &&
      !candidatesLowerEverySlotOnDevice(segmentBackendRequest, segmentBackendCandidates);
  if (compilerRangesMayRerouteToRecorder) {
    // isRecorderUncapturableSlot / segmentHoldsRecorderUncapturableSlot
    // (declared above, before compileAndSealSegments) are the one shared
    // predicate for "the raw recorder cannot capture this slot" -- also
    // used by compileAndSealSegments' prerequisite-blocked DEVICE_REPLAY
    // reroute, which cannot pre-split a range the way this pre-split step does and
    // must fail closed instead when it finds the same hazard at seal time.
    auto recorderCapturable = [&](int slotIndex) {
      return !isRecorderUncapturableSlot(slots_[slotIndex], dynOutputSizeTainted[slotIndex]);
    };
    std::vector<GraphSegment> recorderTopology;
    recorderTopology.reserve(segments_.size());
    for (auto& seg : segments_) {
      bool holdsRecorderUncapturableSlot = false;
      if (seg.def.isCapturable && overrideKeyForSlot(seg.def.startSlot) == UINT64_MAX) {
        holdsRecorderUncapturableSlot = segmentHoldsRecorderUncapturableSlot(
            slots_, dynOutputSizeTainted, seg.def.startSlot, seg.def.endSlot);
      }
      // Same per-segment (ADR-0167 rule-filtered) question compileAndSealSegments' reroute asks,
      // so this pre-split predicts exactly the ranges the seal hands to the recorder.
      if (!holdsRecorderUncapturableSlot ||
          graphBackendAdmitsSegment(seg.def, makeSegmentGraphBackendRequest(seg),
                                    segmentGraphBackendCandidates(seg), slots_)) {
        recorderTopology.push_back(std::move(seg));
        continue;
      }
      const int rangeStart = seg.def.startSlot;
      const int rangeEnd = seg.def.endSlot;
      DSP_DIAG_SEG(SEGMENT, rangeStart,
                   "recorder topology: no compiler admits range[%d-%d] holding a live "
                   "host slot; splitting at recorder-uncapturable slots before placement",
                   rangeStart, rangeEnd);
      splitRangeByCapturability(rangeStart, rangeEnd, recorderCapturable, "recorder", recorderTopology);
    }
    segments_ = std::move(recorderTopology);
  }

  // Log segment structure
  int capturableCount = 0, totalCapturable = 0;
  int staticCapturableCount = 0, dynamicCapturableCount = 0;
  for (auto& seg : segments_) {
    if (seg.def.isCapturable) {
      capturableCount++;
      int sz = seg.def.endSlot - seg.def.startSlot + 1;
      totalCapturable += sz;
      // A segment is "static" if all its slots have stable shapes
      bool allStatic = true;
      for (int s = seg.def.startSlot; s <= seg.def.endSlot && allStatic; s++)
        allStatic = slots_[s].shapeCache.shapeStatic;
      if (allStatic) staticCapturableCount++;
      else dynamicCapturableCount++;
    }
  }
  DSP_DIAG(SEGMENT, "%d segments (%d capturable: %d static, %d dynamic; covering %d/%d slots)",
           (int)segments_.size(), capturableCount,
           staticCapturableCount, dynamicCapturableCount,
           totalCapturable, numSlots_);

  int maxLoggedSegments = 8;
  int logged = std::min(static_cast<int>(segments_.size()), maxLoggedSegments);
  for (int i = 0; i < logged; i++) {
    const auto& seg = segments_[i];
    int targetDevice = -1;
    if (seg.def.startSlot >= 0 && seg.def.startSlot < numSlots_) {
      targetDevice = slots_[seg.def.startSlot].targetDeviceId;
    }
    DSP_DIAG_SEG(SEGMENT, i, "segment[%d] [%d-%d] capturable=%d targetDeviceId=%d",
                 i, seg.def.startSlot, seg.def.endSlot, static_cast<int>(seg.def.isCapturable), targetDevice);
  }
  if ((int)segments_.size() > maxLoggedSegments) {
    DSP_DIAG(SEGMENT, "... %d additional segments not shown in device map",
             static_cast<int>(segments_.size()) - maxLoggedSegments);
  }

  // Propagate outputSlots_, resolve backend, and detect value-dep ops for all segments.
  const auto tBuildPlace0 = profileBuildSegs ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  for (auto& seg : segments_) {
    seg.slotArrayCache = outputSlots_;
    seg.def.isFunctionalReplayEligible = !hasControlFlow_;
    for (int slotIndex = seg.def.startSlot;
         slotIndex <= seg.def.endSlot && seg.def.isFunctionalReplayEligible;
         ++slotIndex) {
      // Functional replay re-executes every slot live, so host-readback slots
      // (requiresLiveHostExecution) stay eligible here even though they are
      // never device-capturable.
      seg.def.isFunctionalReplayEligible =
          slots_[slotIndex].isFunctionalReplayable();
    }
    // Seed this freshly-built segment's backendOverride from the
    // plan-owned, range-keyed table BEFORE placement. overrideBoundary above
    // guarantees [startSlot,endSlot] either lies entirely inside one override
    // range or entirely outside all of them -- including a capture-memory-
    // budget piece of a larger overridden range, which still falls entirely
    // inside the original (wider) override key and inherits it here. Re-admit
    // through the override-aware request/candidates (segmentGraphBackendCandidates/
    // makeSegmentGraphBackendRequest key off seg.def.backendOverride) exactly as
    // setSegmentBackendOverride() does; on rejection, fail closed with the
    // lane's own admission reason instead of silently falling back to a
    // different backend (no silent slot-by-slot fallback -- this also covers
    // any zero-gradient/zero-output segment that would otherwise have
    // been admitted without a real check).
    for (const auto& overrideEntry : segmentBackendOverrides_) {
      const int ovStart = static_cast<int>(overrideEntry.first >> 32);
      const int ovEnd = static_cast<int>(overrideEntry.first & 0xFFFFFFFFu);
      if (seg.def.startSlot >= ovStart && seg.def.endSlot <= ovEnd) {
        seg.def.backendOverride = overrideEntry.second;
        break;
      }
    }
    if (!seg.def.backendOverride.empty()) {
      const GraphBackendRequest overrideRequest = makeSegmentGraphBackendRequest(seg);
      const auto overrideCandidates = segmentGraphBackendCandidates(seg);
      std::vector<GraphBackend*> resolved;
      std::string laneRejection;
      const bool overrideAdmitted = graphBackendAdmitsSegment(
          seg.def, overrideRequest, overrideCandidates, slots_, &resolved, &laneRejection);
      if (!overrideAdmitted) {
        const std::string failedOverride = seg.def.backendOverride;
        SegmentLifecycle::markFailed(
            seg.exec, "segment backend override does not admit rebuilt range",
            seg.def.startSlot, seg.def.endSlot);
        DSP_THROW(BACKEND,
                  "segment [%d-%d] backend override '%s' does not admit this "
                  "rebuilt range; no silent fallback: %s",
                  seg.def.startSlot, seg.def.endSlot, failedOverride.c_str(),
                  overrideCandidates.empty() ? "it is not a graph backend candidate of this plan"
                                             : laneRejection.c_str());
      }
      placeSegmentBackend(seg, overrideRequest, overrideCandidates);
    } else {
      // Placement asks the question the cascade (executeSegmentWithGraphBackend), seal-time compile
      // and the pin proof below ask: the per-segment request over segmentGraphBackendCandidates(seg),
      // which applies the segment's ADR-0167 rule. A rule that lists `native` does not pin
      // (capabilityOnly stays off) but still limits the lanes to the ones it lists; placing against
      // the unfiltered chain let an unlisted lane's admission select GRAPH_BACKEND for a segment whose
      // listed lanes all decline, which the cascade then failed post-start instead of running the
      // listed native choice. With no matching rule the candidates and request are the plan's own.
      placeSegmentBackend(seg, makeSegmentGraphBackendRequest(seg),
                          noOverridesOrPolicyRules ? unpinnedRankedCandidates : segmentGraphBackendCandidates(seg));
    }
    // Scan slots for value-dependent ops — these require shape key recomputation
    // even when shapes are frozen, because input VALUES (not just shapes) affect output shape.
    seg.def.hasValueDepOps = false;
    for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
      if (slots_[s].flags.outputShapeDependsOnInputValues) {
        seg.def.hasValueDepOps = true;
        break;
      }
    }

    // allFrozenConstants is set later by the post-freeze scan (after
    // detectFrozenConstants runs). Default false here — safe conservative.
    seg.def.allFrozenConstants = false;

    DSP_DIAG_SEG(SEGMENT, seg.def.startSlot, "segment[%d-%d] selectedBackend=%d hasValueDepOps=%d",
                 seg.def.startSlot, seg.def.endSlot, static_cast<int>(seg.def.selectedBackend),
                 seg.def.hasValueDepOps ? 1 : 0);
  }

  // Initialize symbolic shape ranges if enabled
  if (Environment::getInstance().dspSymbolicShapes()) {
    int warmup = Environment::getInstance().dspSymbolicShapeWarmup();
    for (auto& seg : segments_) {
      seg.exec.symbolicShapeEnabled = true;
      seg.exec.symbolicWarmupRemaining = warmup;
      seg.exec.symbolicRangeData = createSegmentShapeProfile(warmup);
    }
  }

  // ── Post-pass: merge unprofitable small segments ──────────────────────────
  // Segments below MIN_PROFITABLE_SIZE that consist entirely of transparent ops
  // (views, shapes, identity, constants) are merged into the preceding segment.
  // This mirrors XLA's DeclusterNodes which removes trivially small clusters.
  static constexpr int MIN_PROFITABLE_SIZE = 4;
  const auto tBuildMerge0 = profileBuildSegs ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

  if (segments_.size() > 1) {
    std::vector<GraphSegment> merged;
    merged.reserve(segments_.size());
    merged.push_back(std::move(segments_[0]));

    for (size_t i = 1; i < segments_.size(); i++) {
      auto& seg = segments_[i];
      int sz = seg.def.endSlot - seg.def.startSlot + 1;

      // Check if segment is small AND all ops are transparent (non-materializing)
      bool isSmallTransparent = false;
      if (sz < MIN_PROFITABLE_SIZE && seg.def.isCapturable) {
        isSmallTransparent = true;
        for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
          // A slot is "transparent" if it's a view, identity, shape-only, or constant.
          // Uses the slot's opTraits_ bitmask directly — no separate trait lookup needed.
          bool isTransparent = slots_[s].aliasesInput() ||
                               slots_[s].hasOpTrait(sd::ops::OP_TRAIT_SHAPE_ONLY_OUTPUT) ||
                               slots_[s].hasOpTrait(sd::ops::OP_TRAIT_CONSTANT_GENERATION);
          if (!isTransparent) {
            isSmallTransparent = false;
            break;
          }
        }
      }

      // The profitability pass must not undo a backend-requested candidate
      // bound by absorbing small transparent segments into a bounded island.
      auto& prev = merged.back();
      const int mergedSize = prev.def.endSlot - prev.def.startSlot + 1 + sz;
      const bool backendMergeWithinBound =
          !backendSegmentBound || mergedSize <= maxSegmentSize;
      // The merge obeys the build loop's partitioning rule. Between capturable
      // segments the merged range must be admitted (a backend can admit each
      // slot independently while rejecting their combined range, for example a
      // quantized matrix island with fixed boundaries) and keep prev's lead
      // backend; otherwise the slot candidate sets must match.
      const bool rangeMergeCheck = isSmallTransparent && capabilityPartitioning &&
                                   prev.def.isCapturable && seg.def.isCapturable;
      GraphBackend* const mergedRangeLead =
          rangeMergeCheck ? resolveRangeLead(prev.def.startSlot, seg.def.endSlot)
                          : nullptr;
      const bool backendMergeRangeAdmitted =
          !rangeMergeCheck || mergedRangeLead != nullptr;
      GraphBackend* const prevRangeLead =
          mergedRangeLead != nullptr
              ? resolveRangeLead(prev.def.startSlot, prev.def.endSlot)
              : nullptr;
      const bool backendMergeWithinCapability =
          !capabilityPartitioning ||
          (rangeMergeCheck
               ? prevRangeLead == nullptr || mergedRangeLead == prevRangeLead
               : resolveSlotCandidates(prev.def.endSlot) ==
                     resolveSlotCandidates(seg.def.startSlot));
      // The build loop's ADR-0144 rule: a range holding an AUTO-widened
      // data-dependent extent stays inside what a supporting backend admits.
      const bool dataDependentExtentMergeAdmitted =
          !(isSmallTransparent && autoPlacementDataDependentExtents &&
            prev.def.isCapturable &&
            rangeHasDataDependentExtent(slots_, prev.def.startSlot, seg.def.endSlot)) ||
          dataDependentExtentRangeAdmitted(prev.def.startSlot, seg.def.endSlot);
      // The build loop's ADR-0168 section 8 rule: a capturable range holding a
      // lane-program slot stays inside what placement admits.
      const bool laneProgramMergeAdmitted =
          !(isSmallTransparent && autoPlacementLanePrograms && prev.def.isCapturable &&
            rangeHoldsLaneProgramSlot(slots_, prev.def.startSlot, seg.def.endSlot)) ||
          laneProgramRangeAdmitted(prev.def.startSlot, seg.def.endSlot);
      // A segment executes on its start slot's device, which is why the build
      // loop above splits on every device change. Absorbing a small segment
      // placed on another device would run its slots on the wrong device and
      // make their preallocated buffers look like cross-device migration
      // sources that were never written.
      const bool mergeSameDevice =
          slots_[prev.def.endSlot].targetDeviceId ==
          slots_[seg.def.startSlot].targetDeviceId;
      // The profitability pass must never undo the hard boundary the
      // main loop placed at the edge of a caller-pinned override range.
      const bool mergeOverrideCompatible =
          overrideKeyForSlot(prev.def.endSlot) == overrideKeyForSlot(seg.def.startSlot);
      // ... nor the shape-value-control boundary. That split exists because a
      // consumer inside the merged range would read a control the range has not
      // produced yet; absorbing seg back into prev recreates exactly the range
      // the main loop refused to seal, and the late intra-control check in
      // executeSegmentWithGraphBackend then fails the segment on every execution
      // after the first (see the percentileAll SIGABRT note at the main-loop
      // boundary above). Merging is allowed only when the combined range is clean.
      bool mergeShapeControlCompatible =
          dsp::firstIntraRangeShapeControlConsumer(slots_, prev.def.startSlot, seg.def.endSlot,
                                                   nullptr, nullptr, &liveValueOutputSlots) < 0;
      if (mergeShapeControlCompatible) {
        for (int s = prev.def.startSlot; s <= seg.def.endSlot && mergeShapeControlCompatible; ++s) {
          const NativeSlot& sl = slots_[s];
          if (sl.ident.op == nullptr || sl.wiring.inputSourceIndices == nullptr) continue;
          const auto* desc = sl.ident.op->getOpDescriptor();
          if (desc == nullptr) continue;
          for (int inp = 0; inp < sl.wiring.numInputs; ++inp) {
            if (desc->inputRole(inp, sl.wiring.numInputs, sl.args.numIArgs, sl.args.bArgs, sl.args.numBArgs) !=
                sd::ops::InputRole::CONTROL)
              continue;
            const int srcIdx = sl.wiring.inputSourceIndices[inp];
            if (srcIdx < 0 || srcIdx >= totalOutputSlots_) continue;
            const int p = outputSlotProducerStep[static_cast<size_t>(srcIdx)];
            if (p >= prev.def.startSlot && p <= seg.def.endSlot) {
              mergeShapeControlCompatible = false;
              break;
            }
          }
        }
      }
      // ... nor the ADR-0144 compaction boundary: absorbing a trailing segment
      // after a compaction op would execute its slots before Phase-3 shrink.
      bool mergeCompactionCompatible = true;
      for (int s = prev.def.startSlot; s <= prev.def.endSlot; s++) {
        if (slots_[s].hasDynamicOutputSize() && !kernelspec::hostShapesDataDependentExtent(slots_[s])) {
          mergeCompactionCompatible = false;
          break;
        }
      }
      // ADR-0167: nor may it undo the routing-policy boundary. A segment is lowered by the rule of
      // its first slot, so absorbing a slot into a segment governed by a different rule (or none)
      // would silently drop the rule for that slot.
      const bool mergePolicyCompatible =
          sd::graph::graphLaneRoutingPolicyKey(slots_[prev.def.endSlot],
                                               representativeDtypeForSlot(prev.def.endSlot)) ==
          sd::graph::graphLaneRoutingPolicyKey(slots_[seg.def.startSlot],
                                               representativeDtypeForSlot(seg.def.startSlot));

      if (isSmallTransparent && !merged.empty() &&
          backendMergeWithinBound && backendMergeWithinCapability &&
          backendMergeRangeAdmitted && dataDependentExtentMergeAdmitted &&
          laneProgramMergeAdmitted &&
          mergeSameDevice && mergeOverrideCompatible && mergeShapeControlCompatible &&
          mergeCompactionCompatible && mergePolicyCompatible) {
        // Absorb into preceding segment
        DSP_DIAG(FUSION,
                 "segmentMerge VERDICT=merged segA=[%d-%d] segB=[%d-%d] size=%d reason=small-transparent",
                 prev.def.startSlot, prev.def.endSlot,
                 seg.def.startSlot, seg.def.endSlot, sz);
        prev.def.endSlot = seg.def.endSlot;
        // Preserve hasValueDepOps
        if (seg.def.hasValueDepOps) prev.def.hasValueDepOps = true;
        // ADR-0145 fast-replay guard chokepoint cost fix: prev's range now
        // covers seg's slots too -- union seg's own already-computed guard
        // slot lists into prev's rather than recomputing (both lists were
        // built from the same slots_ backing array at their original
        // push_back site above) and rather than silently dropping any
        // guarded slot seg carried, which would reopen the coverage gap this
        // fix exists to close.
        prev.def.externalInputIndexGuardSlots.insert(
            prev.def.externalInputIndexGuardSlots.end(),
            seg.def.externalInputIndexGuardSlots.begin(),
            seg.def.externalInputIndexGuardSlots.end());
        prev.def.cachePositionGuardSlots.insert(
            prev.def.cachePositionGuardSlots.end(),
            seg.def.cachePositionGuardSlots.begin(),
            seg.def.cachePositionGuardSlots.end());
        prev.def.bandBoundGuardCandidateSlots.insert(
            prev.def.bandBoundGuardCandidateSlots.end(),
            seg.def.bandBoundGuardCandidateSlots.begin(),
            seg.def.bandBoundGuardCandidateSlots.end());
        DSP_DIAG(SEGMENT, "Merged small transparent segment [%d-%d] (%d slots) into [%d-%d]",
                 seg.def.startSlot, seg.def.endSlot, sz,
                 prev.def.startSlot, prev.def.endSlot);
      } else {
        const char* rejectReason =
            (isSmallTransparent && !mergeOverrideCompatible) ? "segment-backend-override-boundary" :
            (isSmallTransparent && !mergePolicyCompatible) ? "routing-policy-boundary" :
            (isSmallTransparent && !mergeSameDevice) ? "device-boundary" :
            (isSmallTransparent && backendSegmentBound &&
             !backendMergeWithinBound) ? "backend-size-bound" :
            (isSmallTransparent && capabilityPartitioning &&
             !backendMergeWithinCapability) ? "backend-capability-boundary" :
            (isSmallTransparent && capabilityPartitioning &&
             !backendMergeRangeAdmitted) ? "backend-range-rejected" :
            (isSmallTransparent && !dataDependentExtentMergeAdmitted)
                ? "data-dependent-extent-range-rejected" :
            (isSmallTransparent && !laneProgramMergeAdmitted)
                ? "lane-program-range-rejected" :
            (sz < MIN_PROFITABLE_SIZE && !seg.def.isCapturable) ? "non-capturable" :
            (sz >= MIN_PROFITABLE_SIZE) ? "above-min-profitable-size" :
            "materializing-op";
        DSP_DIAG(FUSION,
                 "segmentMerge VERDICT=rejected segB=[%d-%d] size=%d reason=%s",
                 seg.def.startSlot, seg.def.endSlot, sz, rejectReason);
        merged.push_back(std::move(seg));
      }
    }

    if (merged.size() < segments_.size()) {
      DSP_DIAG(SEGMENT, "Profitability post-pass: %d -> %d segments",
               (int)segments_.size(), (int)merged.size());
    }
    // Every element of segments_ was moved into merged above, emptying all
    // std::vector/std::string members (guard slot lists, backendOverride, etc.)
    // on the original elements. Always move merged back into segments_ even when
    // no merge occurred so moved-from segments are never retained.
    segments_ = std::move(merged);
  }
  // ADR-0167 segment-level proof (Level 2), over the FINAL segments (after the recorder-topology split,
  // placement and the merge pass above). Every segment whose rule excludes `native` must have been
  // placed on a graph backend AND be admitted, as a whole range, by a backend its rule lists. This is
  // what rejects the paths the slot-level proof cannot see: a range the listed lane admits slot by slot
  // but not as one kernel, a slot that is not capturable / compiler-eligible (control flow, data-
  // dependent extents, a device change), and a placement that fell to slot-by-slot or explicit replay.
  // Anything rejected here would otherwise run on native slots without the rule saying so. Provisional
  // admission (no live shapes yet) is re-derived before any compile, so it is proven on that rebuild.
  for (auto& seg : segments_) {
    if (segmentsAdmittedWithoutSources_) break;
    const GraphLanePolicyPin segPin = sd::graph::graphLaneRoutingPin(
        slots_[seg.def.startSlot], representativeDtypeForSlot(seg.def.startSlot));
    if (!segPin.pinned) continue;
    const GraphBackendRequest pinRequest = makeSegmentGraphBackendRequest(seg);
    const auto pinCandidates = segmentGraphBackendCandidates(seg);
    std::vector<GraphBackend*> pinResolved;
    std::string pinRejection;
    bool pinAdmitted = graphBackendAdmitsSegment(seg.def, pinRequest, pinCandidates, slots_, &pinResolved,
                                                 &pinRejection);
    if (pinCandidates.empty()) {
      pinAdmitted = false;
      pinRejection = "none of the rule's listed backends is a graph backend candidate of this plan";
    } else if (pinAdmitted && !seg.def.backendOverride.empty() &&
               !sd::graph::graphLaneRoutingPinLists(segPin, seg.def.backendOverride)) {
      // A caller's segment override and the routing rule name different backends; neither may silently
      // win over the other.
      pinAdmitted = false;
      pinRejection = "the segment's backend override '" + seg.def.backendOverride +
                     "' is not a backend the rule lists";
    }
    const std::string pinFailure = sd::graph::graphLaneRoutingSegmentFailure(
        slots_, seg.def.startSlot, seg.def.endSlot, segPin,
        seg.def.selectedBackend == SelectedBackend::GRAPH_BACKEND, pinAdmitted, pinRejection,
        static_cast<int>(seg.def.selectedBackend), static_cast<int>(graphExecutionMode_));
    if (pinFailure.empty()) continue;
    SegmentLifecycle::markFailed(seg.exec, "routing_policy_pin_not_honored", seg.def.startSlot, seg.def.endSlot);
    // Keep admission unresolved so a retry repeats the catch-up and this failure (see the slot-level
    // backstop above).
    segmentsAdmittedWithoutSources_ = true;
    recordPlanFailureIfMissing(Status::KERNEL_FAILURE, pinFailure);
    throw sd::graph::GraphLanePolicyViolation(pinFailure);
  }
  disableFusedChainsAcrossSegmentBoundaries(
      slots_, numSlots_, segments_, "segment-build");
  refreshDynamicSegmentBoundaryAnalysis();
  if (profileBuildSegs) {
    const auto tBuildEnd = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(tBuildEnd - tBuildSegs0).count();
    const double preMs = std::chrono::duration<double, std::milli>(tBuildMain0 - tBuildSegs0).count();
    const double mainMs = std::chrono::duration<double, std::milli>(tBuildTopo0 - tBuildMain0).count();
    const double topoMs = std::chrono::duration<double, std::milli>(tBuildPlace0 - tBuildTopo0).count();
    const double placeMs = std::chrono::duration<double, std::milli>(tBuildMerge0 - tBuildPlace0).count();
    const double mergeMs = std::chrono::duration<double, std::milli>(tBuildEnd - tBuildMerge0).count();
    DSP_DIAG(TIMING,
             "build_segments_profile slots=%d segments=%d total_ms=%.2f budgetReady=%d provisional=%d "
             "pre_ms=%.2f main_ms=%.2f topo_ms=%.2f place_ms=%.2f merge_ms=%.2f "
             "lpSlot_ms=%.2f(%d) lpRange_ms=%.2f(%d) dde_ms=%.2f(%d)",
             numSlots_, (int)segments_.size(), ms, captureMemoryBudgetReady ? 1 : 0,
             segmentsAdmittedWithoutSources_ ? 1 : 0, preMs, mainMs, topoMs, placeMs, mergeMs,
             static_cast<double>(profLpSlotUs) / 1000.0, profLpSlotCalls,
             static_cast<double>(profLpRangeUs) / 1000.0, profLpRangeCalls,
             static_cast<double>(profDdeUs) / 1000.0, profDdeCalls);
  }
}

// ─── fromFlatGraph (delegates to NativePlanCompiler) ─────────────────────────

NativeDynamicShapePlan* NativeDynamicShapePlan::fromFlatGraph(
    const ::graph::FlatGraph* graph,
    const std::unordered_map<std::string, NDArray*>& variables,
    const std::vector<std::string>& requestedOutputs,
    GraphExecutionMode mode,
    std::string* errorMessage,
    const NativePlanCompileOptions& compileOptions) {
  return NativePlanCompiler::compile(graph, variables, requestedOutputs, mode,
                                     errorMessage, compileOptions);
}

// ─── GPU graph capture audit and validation ─────────────────────────────────
// Moved to platform dispatch (getHostOnlyOps, printCaptureAudit,
// validateCapturedGraph). These methods are GPU-only and defined in the .cu file.

// ─── JNI introspection implementations ──────────────────────────────────────

void NativeDynamicShapePlan::snapshotExecStats(void* execCtxPtr) {
  if (execCtxPtr == nullptr) return;
  auto* ctx = static_cast<PlanExecutionContext*>(execCtxPtr);
  lastExecStats_.segmentsWarmup = ctx->segmentsWarmup;
  lastExecStats_.segmentsCaptured = ctx->segmentsCaptured;
  lastExecStats_.segmentsReplayed = ctx->segmentsReplayed;
  lastExecStats_.segmentsSlotBySlot = ctx->segmentsSlotBySlot;
  lastExecStats_.segmentsFailed = ctx->segmentsFailed;
  lastExecStats_.segmentsTotal = ctx->segmentsTotal;
  lastExecStats_.syncLevel = static_cast<int>(ctx->currentSyncLevel);
  lastExecStats_.streamSyncCount = ctx->streamSyncCount;
  // consecutiveUnchangedCount from prevStepFingerprints_ sentinel key -1
  auto it = prevStepFingerprints_.find(-1);
  lastExecStats_.consecutiveUnchangedCount = (it != prevStepFingerprints_.end())
      ? static_cast<int>(it->second) : 0;
  lastExecStats_.valid = true;
}

void NativeDynamicShapePlan::queuePendingExternalDeviceWrite(int extIdx, const void* srcHost,
                                                             long long numBytes) {
  if (extIdx < 0 || extIdx >= numExternalInputs_ || srcHost == nullptr || numBytes <= 0) return;
  if (static_cast<int>(pendingExtDeviceWrites_.size()) <= extIdx)
    pendingExtDeviceWrites_.resize(numExternalInputs_);
  const auto* bytes = static_cast<const uint8_t*>(srcHost);
  pendingExtDeviceWrites_[extIdx].assign(bytes, bytes + numBytes);
}

// Runs inside execute(), after the ext-input prepare: the caller's arrays are
// live for the whole call, so this is the only place the JNI device write may
// reach them. The upload is stream-ordered on the DSP execution stream ahead
// of every segment (the host bytes are snapshotted at enqueue), and the array
// is marked device-authoritative so no later host sync overwrites it.
void NativeDynamicShapePlan::applyPendingExternalDeviceWrites(NDArray** externalInputs,
                                                              int numExternalInputs) {
  if (pendingExtDeviceWrites_.empty() || externalInputs == nullptr) return;
  void* execStream = sd::graph::dspGetExecutionStream();
  const int count = std::min(numExternalInputs, static_cast<int>(pendingExtDeviceWrites_.size()));
  for (int i = 0; i < count; i++) {
    std::vector<uint8_t>& bytes = pendingExtDeviceWrites_[i];
    if (bytes.empty()) continue;
    NDArray* ext = externalInputs[i];
    void* dst = ext != nullptr ? sd::graph::dspBuffer(ext) : nullptr;
    const size_t capacity = ext != nullptr
        ? static_cast<size_t>(ext->lengthOf()) * static_cast<size_t>(ext->sizeOfT())
        : 0;
    if (dst != nullptr && bytes.size() <= capacity) {
      if (sd::graph::dspMemcpyH2DAsync(dst, bytes.data(), bytes.size(), execStream) == 0) {
        ext->dataBuffer()->writeSpecial();
      } else {
        DSP_DIAG(STREAM_SYNC, "EXT_DEVICE_WRITE_APPLY_FAILED: extIdx=%d bytes=%zu", i,
                 bytes.size());
      }
    } else {
      DSP_DIAG(STREAM_SYNC,
               "EXT_DEVICE_WRITE_SKIPPED: extIdx=%d bytes=%zu capacity=%zu device=%p", i,
               bytes.size(), capacity, dst);
    }
    bytes.clear();
  }
}

int NativeDynamicShapePlan::writeDeviceBufferOnDefaultStream(int extIdx, void* srcHost, long long numBytes) {
  return writeDeviceBufferOnStream(extIdx, srcHost, numBytes, nullptr);
}

int NativeDynamicShapePlan::writeDeviceBufferOnExplicitStream(int extIdx, void* srcHost, long long numBytes, void* stream) {
  return writeDeviceBufferOnStream(extIdx, srcHost, numBytes, stream);
}

int NativeDynamicShapePlan::writeDeviceBufferOnStream(int extIdx, void* srcHost, long long numBytes, void* stream) {
  if (extIdx < 0 || extIdx >= numExternalInputs_) return -1;
  // Lazily allocate staging if ensureAndSyncStagingBuffers hasn't run yet (the plan
  // may still be in warmup when the JNI write follows the first output()).
  const bool hadStagingTable = placeholderStagingBuffers_ != nullptr;
  NDArray* staging = ensurePlaceholderStagingFromRecord(extIdx);
  if (staging == nullptr) return hadStagingTable ? -2 : -1;
  void* stagingDevice = sd::graph::dspBuffer(staging);
  if (stagingDevice == nullptr) return -2;
  const size_t bytes = static_cast<size_t>(numBytes);
  if (srcHost == nullptr || numBytes <= 0 ||
      bytes > static_cast<size_t>(staging->lengthOf()) * staging->sizeOfT()) {
    return -3;
  }
  // Each write follows the DataBuffer::memcpy contract: wait for the buffer's last
  // recorded write, then record this one, so copies and host reads on other streams
  // are ordered after a write issued on an explicit stream.
  DataBuffer* stagingBuffer = staging->dataBuffer();
  stagingBuffer->waitForSpecialWriteEvent(stream);
  if (sd::graph::dspMemcpyH2DAsync(stagingDevice, srcHost, bytes, stream) != 0) return -3;
  stagingBuffer->recordSpecialWriteEvent(stream);

  // Also write the external array, because warmup execution reads the external
  // arrays directly rather than staging. Its wrapper may already be deleted, so
  // address it through the recorded buffer and layout; the caller still holds the
  // array, and an unchanged byte length means the record still describes it.
  if (extIdx < static_cast<int>(lastExternalInputRecords_.size())) {
    ExternalInputRecord& record = lastExternalInputRecords_[extIdx];
    DataBuffer* buffer = record.buffer;
    if (!record.shapeInfo.empty() && buffer != nullptr && buffer->isValid() &&
        static_cast<size_t>(buffer->getLenInBytes()) == record.bufferBytes) {
      NDArray target(buffer, record.shapeInfo.data(), LaunchContext::defaultContext(), record.offset);
      void* targetDevice = sd::graph::dspBuffer(&target);
      if (targetDevice != nullptr) {
        if (bytes > static_cast<size_t>(target.lengthOf()) * target.sizeOfT()) return -3;
        buffer->waitForSpecialWriteEvent(stream);
        if (sd::graph::dspMemcpyH2DAsync(targetDevice, srcHost, bytes, stream) != 0) return -3;
        buffer->recordSpecialWriteEvent(stream);
        // Mark the device authoritative so performPreReplaySync's H2D doesn't
        // overwrite this write with stale host data.
        buffer->writeSpecial();
      }
    }
  }
  // Mark staging as JNI-written so ensureAndSyncStagingBuffers skips its D2D overwrite.
  if (static_cast<int>(deviceWritePending_.size()) <= extIdx)
    deviceWritePending_.resize(numExternalInputs_, false);
  deviceWritePending_[extIdx] = true;
  return 0;
}

std::string NativeDynamicShapePlan::getSegmentsSummaryJson() const {
  std::string json = "[";
  for (int i = 0; i < static_cast<int>(segments_.size()); i++) {
    if (i > 0) json += ",";
    const auto& seg = segments_[i];
    json += "{\"idx\":" + std::to_string(i)
         + ",\"start\":" + std::to_string(seg.def.startSlot)
         + ",\"end\":" + std::to_string(seg.def.endSlot)
         + ",\"phase\":\"" + std::string(seg.exec.displayPhaseName()) + "\""
         + ",\"capturable\":" + (seg.def.isCapturable ? "true" : "false")
         + ",\"argGen\":" + std::to_string(seg.exec.argTableGeneration)
         + ",\"capArgGen\":" + std::to_string(seg.exec.capturedArgGeneration)
         + ",\"needsRefresh\":" + (seg.exec.needsArgRefresh() ? "true" : "false")
         + ",\"backend\":\"" + seg.exec.compiledByBackend + "\""
         + "}";
  }
  json += "]";
  return json;
}

// copyStagingToBuffer is platform-dispatched:
//   CUDA: NativeDynamicShapePlan_cuda.cu  (D2D + stream sync)
//   CPU:  NativeDynamicShapePlan_cuda_stubs.cpp  (H2H memcpy)

// drainFingerprintRingPublic and getFingerprintJson are platform-dispatched:
//   CUDA: NativeDynamicShapePlan_cudagraph.cu
//   CPU:  NativeDynamicShapePlan_cuda_stubs.cpp

}  // namespace graph
}  // namespace sd
